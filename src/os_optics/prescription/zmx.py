"""Read a sequential .zmx text prescription into the shared, millimetre-based IR."""
from __future__ import annotations

import hashlib
from contextlib import contextmanager
from dataclasses import dataclass, replace
from decimal import Context, Decimal, Inexact, InvalidOperation, ROUND_HALF_EVEN, localcontext

from .._vendor.shared_contracts.design_catalog.material_physics import AIR_MODEL_BAND_NM, STANDARD_PRESSURE_PA, STANDARD_TEMPERATURE_C
from .._vendor.shared_contracts.design_catalog.optical_catalog import MAX_ASPHERIC_TERMS, MAX_DIFFRACTIVE_ORDER, MAX_DIFFRACTIVE_TERMS
from .errors import ImportWarning, PrescriptionErrorCode as E, PrescriptionImportError, ProblemList, SourceLocation, refuse
from .ir import (
    CONVERSION_DIGITS, MM_PER_UNIT, NM_PER_UM, UNIT_SPELLINGS, VACUUM_WAVELENGTH_QUANTUM_NM, CoatingRef, IrBreak, IrDiffractive, IrSagShape,
    IrSurface, MaterialRef, ObjectSpace, Prescription, ReferenceEnvironment, WAVELENGTHS_AIR,
    air_to_vacuum_nm, power_to_mm, reciprocal, to_mm,
)

_DEFAULT_MODEL_ABBE = 40

FORMAT_ID = ".zmx"
# EVENASPH has eight PARM slots (A2 .. A16). The IR holds A4 .. A20 and an optional XY quadratic.
MAX_EVENASPH_TERMS = 7
#: The surface type of a rotationally symmetric diffractive phase on an even asphere.
BINARY_2 = "BINARY_2"
_MAX_RECORD_INDEX = 1_000_000
_MAX_DECIMAL_EXPONENT = 300
#: The largest clear-aperture deficit, as a fraction of the entrance pupil radius, a file may state and still be read
#: as a rounding step of the marginal-ray height it saved as that radius.
_APERTURE_FIT_TOLERANCE = Decimal("1e-3")
# ENVD supplies Celsius. The air model requires an absolute temperature above zero.
_ABSOLUTE_ZERO_C = Decimal('-273.15')
# File, drawing, optimization and analysis settings which do not change the frozen sequential geometry.
_HEADER_METADATA = set("VERS LANG NOTE PFIL SDMA OMMA ROPD PICB GLRS GSTD NSCD COFN HYPR LUID MAZH VOLF".split())
_SURFACE_METADATA = set("COMM HIDE MIRR SLAB POPS TCED TOLE MNET VPAR CHZH".split())
_FROZEN_SOLVES = {"MAZH", "PZUP", "VDSZ"}
# Explicit end-of-prescription records. Only known merit, tolerance and inactive configuration records can follow.
_ANALYSIS = set("BLNK TOL MOFF REAX REAY REAB DIFF OPDC OPDX EFFL RWCE APMN TRAR TRAD TRAE TRAC RAID PARB CONF DMFS OPER RMSW RSCE RSCH REAI REAR SUMM DIVI PROD DIFF MNCG MXCG MNEG MXEG MNCA MXCA MNCT MXCT MNDT MXDT MNGA MXGA MNEA MXEA MNCG MXCG MNAG MXAG MTFA MTFS REAA REAN RANG GLCM GLCX GLCY GLCZ GLCA GLCB GLCC GLCR CSUM ABSO SINE COSI TANG ASIN ACOS ATAN".split())
_GLOBAL = set("MODE NAME UNIT GCAT ENVD FTYP XFLN YFLN FWGN WAVM WAVL WWGT PWAV ENPD OBNA FNUM FLOA".split())
_ZERO_VIGNETTING = {"VDXN", "VDYN", "VCXN", "VCYN", "VANN"}
# Zemax 6-era names for the field records and the zero-vignetting declarations (same argument layout).
_LEGACY_ALIASES = {"XFLD": "XFLN", "YFLD": "YFLN", "FWGT": "FWGN"}
# Zemax 6-era vignetting factors. They set the pupil sampling of each field, not the prescription geometry, so a
# nonzero value is reported as a warning instead of being refused the way a nonzero VDXN/VCXN is.
_LEGACY_VIGNETTING = {"ZVDX", "ZVDY", "ZVCX", "ZVCY"}
_SURFACE = set("SURF TYPE CURV DISZ GLAS DIAM OEMA MEMA CONI PARM XDAT CLAP FLAP COAT STOP".split())
#: ``GLAS`` names the reader does not look up as a catalogue designation: media (AIR, MIRROR, the reserved VACUUM), the
#: unnamed model glass (``___``) and an explicit material id (``ID:``). A writer must not state a glass by such a name.
RESERVED_GLASS_NAMES = frozenset({"AIR", "MIRROR", "VACUUM"})
RESERVED_GLASS_PREFIXES = ("___", "ID:")


@dataclass(frozen=True)
class _Record:
    key: str
    args: tuple[str, ...]
    where: SourceLocation

    def word(self, index: int = 0) -> str:
        if index >= len(self.args):
            raise refuse(E.FIELD_MISSING, f"{self.key} requires a value at position {index + 1}", self.where)
        return self.args[index]

    def number(self, index: int = 0) -> Decimal:
        token = self.word(index)
        try:
            value = Decimal(token)
        except InvalidOperation:
            value = Decimal("NaN")
        if not value.is_finite() or value and abs(value.adjusted()) > _MAX_DECIMAL_EXPONENT:
            raise refuse(E.VALUE_INVALID, f"{self.key} expects a finite decimal, got {token!r}", self.where)
        return value

    def integer(self, index: int = 0) -> int:
        n = self.number(index)
        if n != n.to_integral_value() or abs(n) > _MAX_RECORD_INDEX:
            raise refuse(E.VALUE_INVALID, f"{self.key} expects an integer index or count", self.where)
        return int(n)

    def positive(self) -> Decimal:
        n = self.number()
        if n <= 0:
            raise refuse(E.VALUE_INVALID, f"{self.key} requires a positive value", self.where)
        return n

    def unsupported(self, detail: str):
        return refuse(E.UNSUPPORTED_FEATURE, f"{self.key} {detail}", self.where)


class _Block(dict[str, _Record]):
    def __init__(self):
        super().__init__()
        self.indexed: dict[str, dict[int, _Record]] = {}

    def add(self, record: _Record) -> None:
        if record.key in {"PARM", "WAVM", "XDAT"}:
            table = self.indexed.setdefault(record.key, {})
            key = record.integer()
            if key < (0 if record.key == "PARM" else 1) or key in table:
                raise refuse(E.ROW_INVALID, f"invalid or repeated {record.key} index {key}", record.where)
            table[key] = record
        else:
            if record.key in self:
                raise refuse(E.ROW_INVALID, f"repeated {record.key} record", record.where)
            self[record.key] = record

    def require(self, key: str) -> _Record:
        if key not in self:
            where = next((r.where for r in self.values()), None)
            raise refuse(E.FIELD_MISSING, f"missing {key} record", where)
        return self[key]


# Header records that state a system setting the sequential model does not carry: they are reported and skipped, because
# none of them changes a surface, a spacing or a material -- the layout is what the file states either way.
_UNMODELLED_HEADER = {
    "PUSH": "system push factors", "GFAC": "system global factors", "FNUM": "an f-number aperture definition",
    "PPAR": "paraxial surface data",
}


@contextmanager
def _collect(problems: ProblemList):
    """Keep reading independent records after a located error. Never return a partial prescription."""

    try:
        yield
    except PrescriptionImportError as exc:
        problems.items.extend(exc.problems)


def _check_records(problems: ProblemList) -> None:
    # A malformed record can be reached both by the lexical check and by a dependent calculation.
    problems.items[:] = list(dict.fromkeys(problems.items))
    problems.items.sort(key=lambda p: p.location.row if p.location and p.location.row else 0)
    problems.raise_if_any()


def _blocks(text: str, warnings: list[ImportWarning], problems: ProblemList) -> tuple[_Block, list[_Block]]:
    in_analysis = False
    header, surfaces = _Block(), []
    current = header
    lines = text.lstrip("\ufeff").splitlines()
    # The merit function can use XDAT after the image. Never discard a surface's XDAT
    # because a preceding keyword also occurs among the analysis records.
    last_surface = max((i for i, line in enumerate(lines, 1) if line.lstrip()[:4].upper() == "SURF"), default=0)
    for row, line in enumerate(lines, 1):
        words = line.split()
        if not words or words[0].startswith(("!", "#")):
            continue
        key = words[0].upper()
        written = key
        key = _LEGACY_ALIASES.get(key, key)
        surface = current["SURF"].where.surface if surfaces else None
        record = _Record(key, tuple(words[1:]), SourceLocation(row, written, surface, "surfaces" if surfaces else "system"))
        with _collect(problems):
            if key == "SURF":
                in_analysis = False
                index = record.integer()
                where = SourceLocation(row, key, str(index), "surfaces")
                if index != len(surfaces):
                    problems.add(E.SURFACE_ORDER_INVALID, f"expected SURF {len(surfaces)}, got {index}", where)
                current = _Block()
                surfaces.append(current)
                current.add(_Record(key, record.args, where))
            elif key == "COAT" and not record.args:
                # An empty COAT record states "no coating" on that surface.
                continue
            elif key == "PUPD" and not surfaces:
                # Zemax 6 wrote <entrance pupil position> <entrance pupil diameter>; ENPD repeats the diameter.
                current.add(record)
            elif key in _LEGACY_VIGNETTING and not surfaces:
                current.add(record)
            elif key in _ANALYSIS and surfaces:
                in_analysis = row > last_surface
            elif key == "XDAT" and in_analysis:
                # XDAT is also a merit operand in the analysis tail after the image.
                continue
            elif key in _GLOBAL and not surfaces or key in (_SURFACE | _FROZEN_SOLVES) and surfaces:
                current.add(record)
                if key == "OEMA":
                    if record.number() < 0:
                        raise refuse(E.VALUE_INVALID, "OEMA requires a nonnegative radial chip zone", record.where)
                    _fixed_data(record, 1, (0, 0, 0, 1))
                elif key in {"DIAM", "MEMA"} and record.number() < 0:
                    raise refuse(E.VALUE_INVALID, f"{key} cannot be negative", record.where)
                elif key == "XDAT":
                    # A phase coefficient marked as an optimization variable (flag 1) is saved at its value.
                    _fixed_data(record, 2, (1 if _kind(current) == BINARY_2 else 0, 0, 1, 0, 0))
            elif key in _ZERO_VIGNETTING and not surfaces:
                if any(record.number(i) for i in range(len(record.args))):
                    raise record.unsupported("specifies field-dependent pupil vignetting")
            elif key == "RAIM" and not surfaces:
                first = record.args[0] if record.args else ""
                legacy = "." in first or "e" in first.lower()
                if not legacy and record.integer() != 0:
                    raise record.unsupported("enables non-default ray aiming")
            elif key == "POLS" and not surfaces:
                # Zemax 6 wrote the first five of the seven polarization settings the current file states.
                expected = ("1", "0", "1", "0", "0", "1", "0")
                if not 5 <= len(record.args) <= len(expected) or record.args != expected[:len(record.args)]:
                    raise record.unsupported("declares a polarization state outside the supported source convention")
            elif key == "FIMP" and surfaces:
                if record.args:
                    raise record.unsupported("references an external surface file")
            elif key == "OBSC" and surfaces:
                raise record.unsupported("defines a central obscuration; the sequential model has no surface that blocks "
                                         "the centre of the pupil")
            elif key in {"OBDC", "SQAP"} and surfaces:
                current.add(record)
            elif key == "SQOB" and surfaces:
                raise record.unsupported("defines a rectangular obscuration; the sequential model has no surface that blocks "
                                         "part of the pupil")
            elif key in _UNMODELLED_HEADER:
                warnings.append(ImportWarning("SYSTEM_SETTING_NOT_MODELLED", f"{key} states {_UNMODELLED_HEADER[key]}, which the "
                                              "sequential model does not carry; the surfaces, spacings and materials are read as the "
                                              "file states them", record.where))
            elif key == "MNUM":
                count = record.integer()
                active = record.integer(1) if len(record.args) > 1 else 1
                if count != 1 or active != 1:
                    raise record.unsupported("has multiple configurations. Open the file with read_prescription_project to select all states")
            elif record.args and ((key == "NOTE" and not surfaces) or (key == "COMM" and surfaces)):
                warnings.append(ImportWarning("COMMENT_LOST", f"{key} text is not retained as an editable comment.",
                                              record.where))
            elif key in _HEADER_METADATA and not surfaces or key in _SURFACE_METADATA and surfaces:
                continue
            else:
                raise record.unsupported("is outside the supported sequential prescription records")
    if len(surfaces) < 3:
        problems.add(E.SURFACE_ORDER_INVALID, "the prescription needs an object, at least one optical surface, and an image")
        _check_records(problems)
    return header, surfaces


def _environment(header: _Block) -> ReferenceEnvironment:
    rec = header.get("ENVD")
    if rec is None:
        return ReferenceEnvironment(STANDARD_TEMPERATURE_C, STANDARD_PRESSURE_PA)
    temperature, pressure = rec.number(), rec.number(1) * STANDARD_PRESSURE_PA
    if temperature <= _ABSOLUTE_ZERO_C or pressure < 0:
        raise refuse(E.VALUE_INVALID, "invalid operating temperature or pressure", rec.where)
    if len(rec.args) > 2 and rec.number(2):
        raise rec.unsupported("requires thermal scaling of the source geometry")
    return ReferenceEnvironment(temperature, pressure, ("temperature_c", "pressure_pa"))


def _spectrum(header: _Block, count: int | None, env: ReferenceEnvironment):
    waves = header.indexed.get("WAVM", {})
    if waves:
        if "WAVL" in header or "WWGT" in header:
            raise refuse(E.ROW_INVALID, "use one wavelength record convention in a prescription", next(iter(waves.values())).where)
        count = len(waves) if count is None else count
        if not 1 <= count <= len(waves) or any(i not in waves for i in range(1, count + 1)):
            raise refuse(E.FIELD_MISSING, "the active wavelength rows do not match the declared count", next(iter(waves.values())).where)
        points = [(waves[i], waves[i].number(1), waves[i].number(2)) for i in range(1, count + 1)]
    else:
        wav = header.require("WAVL")
        count = len(wav.args) if count is None else count
        if not 1 <= count <= len(wav.args):
            raise refuse(E.FIELD_MISSING, "the active wavelengths must be present in WAVL", wav.where)
        weights = header.get("WWGT")
        points = [(wav, wav.number(i), weights.number(i) if weights else Decimal(1)) for i in range(count)]
    spectrum, weights = [], []
    for record, um, weight in points:
        nm = um * NM_PER_UM
        if not AIR_MODEL_BAND_NM[0] <= nm <= AIR_MODEL_BAND_NM[1] or weight < 0:
            raise refuse(E.VALUE_INVALID, "wavelength is outside the reference air model or its weight is negative", record.where)
        vacuum = air_to_vacuum_nm(nm, env.temperature_c, env.pressure_pa)
        spectrum.append(vacuum.quantize(VACUUM_WAVELENGTH_QUANTUM_NM))
        weights.append(weight)
    primary = header["PWAV"].integer() - 1 if "PWAV" in header else 0
    if not 0 <= primary < len(spectrum) or not any(weights):
        raise refuse(E.VALUE_INVALID, "the spectrum needs a valid primary index and nonzero total weight", points[0][0].where)
    air_waves = tuple(um * NM_PER_UM for _, um, _ in points)
    return tuple(spectrum), tuple(weights), primary, points[0][0].where, air_waves


def _fields(header: _Block, unit: str, warnings: list[ImportWarning] | None = None):
    ftyp = header.get("FTYP")
    kind = ftyp.integer() if ftyp else 0
    available = max((len(header[k].args) for k in ("XFLN", "YFLN") if k in header), default=1)
    # Zemax 6 wrote the field type alone; the count follows from the coordinates it supplied.
    declared = ftyp.integer(2) if ftyp and len(ftyp.args) >= 3 else None
    n = available if declared is None else declared
    if kind not in (0, 1):
        # A paraxial or real image height is a statement about the field definition, not about a surface: the layout,
        # its spacings and its materials are complete without it, so the file is opened on the axis and reported.
        if warnings is not None:
            warnings.append(ImportWarning("FIELD_TYPE_NOT_MODELLED",
                                          f"the file states its {n} field{'s' if n != 1 else ''} as "
                                          f"{'paraxial' if kind == 2 else 'real'} image height{'s' if kind != 2 else ''} (FTYP {kind}), "
                                          "which the sequential model does not carry; the surfaces are imported as written and the "
                                          "field definition is not", ftyp.where if ftyp else None))
        return ((Decimal(0), Decimal(0)),), "angle"
    if n < 1 or n > available:
        raise refuse(E.UNSUPPORTED_FEATURE, "FTYP requires a count matching the supplied field coordinates",
                     ftyp.where if ftyp else None)
    factor = MM_PER_UNIT[unit] if kind == 1 else 1
    fields = tuple(tuple(header[k].number(i) * factor if k in header else Decimal(0) for k in ("XFLN", "YFLN")) for i in range(n))
    return fields, "height" if kind else "angle"


def _distance(record: _Record, unit: str) -> Decimal | None:
    return None if record.word().upper() in {"INF", "INFINITY"} else to_mm(record.number(), unit)


def _check_end(block: _Block, *, image: bool = False, warnings: list[ImportWarning] | None = None) -> None:
    forbidden = ("GLAS", "COAT", "STOP") if image else ("GLAS", "COAT", "CLAP", "FLAP", "STOP")
    if "OEMA" in block:
        raise block["OEMA"].unsupported("requires a physical optical surface")
    if xdat := block.indexed.get("XDAT"):
        raise next(iter(xdat.values())).unsupported("requires an extended aspheric surface")
    decentre, square = block.get("OBDC"), block.get("SQAP")
    if decentre is not None and any(decentre.number(i) for i in range(len(decentre.args))):
        raise decentre.unsupported("decentres an aperture on the object or image")
    if square is not None and warnings is not None:
        warnings.append(ImportWarning("APERTURE_SHAPE_NOT_MODELLED", f"SQAP states a rectangular aperture on the {'image' if image else 'object'}, "
                                      "which is not read: the image observation records light beside it too", square.where))
    for key in forbidden:
        if key in block and not (key == "GLAS" and block[key].word().upper() == "AIR"):
            if key == "GLAS" and not image and block[key].word().upper() != "MIRROR":
                continue  # (the medium of the object space: ``read_zmx``)
            if key == "GLAS" and warnings is not None:
                # The image space is the medium after the last surface. A glass on the image row lies behind the image.
                warnings.append(ImportWarning("END_MEDIUM_NOT_MODELLED", f"the {'image' if image else 'object'} row names the medium "
                                              f"{block[key].word()!r}" + (", which lies behind the image plane: it is not modelled" if image else
                                                                          ": it is read as air"), block[key].where))
                continue
            raise block[key].unsupported("on the object or image requires a model for the external medium or aperture")
    diameter = block.get("DIAM")
    if not image and diameter and len(diameter.args) > 1 and diameter.integer(1) == 1 and diameter.number():
        raise diameter.unsupported("defines a clipped object plane. Export the object field positions and a separate physical aperture")
    if "TYPE" in block and block["TYPE"].word().upper() != "STANDARD":
        raise block["TYPE"].unsupported("on the object or image requires a nonplanar conjugate")
    for key in ("CURV", "CONI"):
        if key in block and block[key].number():
            # A curved object or image is a statement about where the object sits or where the field is evaluated. It is
            # not the profile of an optical surface: the surfaces and their spacings are complete without it.
            if warnings is not None:
                warnings.append(ImportWarning("END_PROFILE_NOT_MODELLED",
                                              f"the {'image' if image else 'object'} surface states {key} {block[key].word()}: a "
                                              "nonplanar conjugate is not carried, so the surfaces are imported as written and the "
                                              "conjugate is read on the plane through its vertex", block[key].where))
                continue
            raise block[key].unsupported("defines a nonplanar object or image")
    if any(p.number(1) for p in block.indexed.get("PARM", {}).values()):
        raise block["SURF"].unsupported("defines a profiled object or image")


def _section(block: _Block, unit: str) -> dict:
    """The rectangle (``SQAP``) and the decentre (``OBDC``) of the clear aperture of a mirror, a plane in air or a lens face, as
    ``IrSurface`` fields."""

    square, decentre = block.get("SQAP"), block.get("OBDC")
    moved = decentre is not None and any(decentre.number(i) for i in range(len(decentre.args)))
    if square is not None and ("CLAP" in block or "FLAP" in block):
        raise square.unsupported("conflicts with a second aperture record")
    if moved and square is None and "CLAP" not in block and "FLAP" not in block:
        raise decentre.unsupported("decentres an aperture the surface does not state")  # type: ignore[union-attr]
    found: dict = {}
    if square is not None:
        half = tuple(to_mm(square.number(i), unit) for i in (0, 1))
        if min(half) <= 0:
            raise refuse(E.VALUE_INVALID, "SQAP requires positive half widths in X and Y", square.where)
        found = {"clear_half_widths_mm": half, "clear_semi_diameter_mm": (half[0] ** 2 + half[1] ** 2).sqrt()}
    if moved:
        found["aperture_center_mm"] = tuple(to_mm(decentre.number(i), unit) for i in (0, 1))  # type: ignore[union-attr]
    return found


def _aperture(block: _Block, unit: str) -> tuple[Decimal, Decimal] | None:
    aperture = block.get("CLAP") or block.get("FLAP")
    if aperture is None:
        return None
    if "CLAP" in block and "FLAP" in block:
        raise aperture.unsupported("conflicts with a second aperture record")
    if len(aperture.args) > 3 or len(aperture.args) > 2 and aperture.number(2):
        raise aperture.unsupported("has an unsupported aperture flag")
    inner, outer = (to_mm(aperture.number(i), unit) for i in (0, 1))
    if not 0 <= inner < outer:
        raise refuse(E.VALUE_INVALID, "the circular aperture requires 0 <= inner < outer radius", aperture.where)
    return inner, outer


def _image_radius(block: _Block, unit: str) -> Decimal | None:
    aperture = _aperture(block, unit)
    if aperture:
        inner, outer = aperture
        if inner:
            raise (block.get("CLAP") or block["FLAP"]).unsupported("defines an annular image plane")
        return outer
    diameter = block.get("DIAM")
    if diameter and len(diameter.args) > 1 and diameter.integer(1) == 1:
        if diameter.number() < 0:
            raise refuse(E.VALUE_INVALID, "the image aperture radius must be nonnegative", diameter.where)
        return to_mm(diameter.number(), unit) or None
    return None


def _fixed_data(record: _Record, prefix: int, defaults: tuple[int, ...]) -> None:
    """Accept fixed values in short form or with the known inactive solve fields."""

    tail = record.args[prefix:]
    if tail and tail[-1] == '""':
        tail = tail[:-1]
    if len(tail) > len(defaults) or any(
        record.number(i + prefix) not in (0, defaults[i]) for i in range(len(tail))
    ):
        raise record.unsupported("contains an unrecognised flag or a solve. Export fixed values.")


def _profile_edge(block: _Block, unit: str, diameter: Decimal, clear: Decimal, mechanical: Decimal | None) -> Decimal | None:
    """A radial chip zone continues the profile past DIAM, without opening the clear aperture."""

    zone = block.get("OEMA")
    if diameter > 0 and clear > diameter:
        raise (block.get("CLAP") or block["FLAP"]).unsupported("extends beyond the saved DIAM")
    if zone is None:
        # With a stated mechanical outline, a missing chip zone means zero extension.
        # Keep the older no-outline dialect's existing edge inference.
        if not mechanical:
            return None
        zone = block["DIAM"]
        width = Decimal(0)
    else:
        width = to_mm(zone.number(), unit)
    if diameter <= 0:
        raise zone.unsupported("requires a positive saved DIAM to locate the profile end")
    edge = diameter + width
    if mechanical is not None and mechanical < edge:
        raise refuse(E.EDGE_INVALID, f"DIAM + OEMA ({edge} mm) exceeds the MEMA radius ({mechanical} mm)", zone.where)
    return edge


def _kind(block: _Block) -> str:
    return block["TYPE"].word().upper() if "TYPE" in block else "STANDARD"


def _diffractive(block: _Block, unit: str, warnings: list[ImportWarning]) -> IrDiffractive | None:
    """The phase of a ``BINARY_2`` surface: ``PARM 0`` is the diffraction order, ``XDAT 1`` the number of terms, ``XDAT 2`` the
    normalization radius in the file's length unit and ``XDAT 3, 4, ...`` the radians multiplying ``(r / R)^2, (r / R)^4, ...``
    (``None``: every term is zero). ``PARM 1`` to ``PARM 8`` are the even terms of its profile, as on ``EVENASPH``."""

    extra = block.indexed.get("XDAT", {})
    if 1 not in extra:
        raise refuse(E.FIELD_MISSING, f"{BINARY_2} requires XDAT 1 (term count)", block["TYPE"].where)
    count = extra[1].integer(1)
    if not 0 <= count <= MAX_DIFFRACTIVE_TERMS:
        raise extra[1].unsupported(f"declares {count} phase terms. A diffractive phase holds at most {MAX_DIFFRACTIVE_TERMS}")
    for index, record in extra.items():
        if index > count + 2 and record.number(1):
            raise record.unsupported(f"coefficient {index} lies beyond the declared term count {count}")
    missing = [str(i) for i in range(3, count + 3) if i not in extra]
    if missing:
        raise refuse(E.FIELD_MISSING, f"state every active {BINARY_2} term including zeros. Missing XDAT {', '.join(missing)}", extra[1].where)
    terms = [extra[i].number(1) for i in range(3, count + 3)]
    while terms and not terms[-1]:
        terms.pop()
    if not terms:
        return None
    if 2 not in extra or extra[2].number(1) <= 0:
        raise refuse(E.VALUE_INVALID, "XDAT 2 requires a positive normalization radius", (extra.get(2) or extra[1]).where)
    stated = block.indexed.get("PARM", {}).get(0)
    order = 1
    if stated is None:
        warnings.append(ImportWarning("DIFFRACTION_ORDER_ASSUMED", f"surface {block['SURF'].where.surface} states no diffraction order (PARM 0), "
                                      "as files older than that parameter do: order 1 is read", block["TYPE"].where))
    else:
        order = stated.integer(1)
        if abs(order) > MAX_DIFFRACTIVE_ORDER:
            raise stated.unsupported(f"states diffraction order {order}. Orders to +-{MAX_DIFFRACTIVE_ORDER} are read")
    return IrDiffractive(extra[3].where, to_mm(extra[2].number(1), unit), tuple(terms), order)


def _asphere(block: _Block, unit: str, kind: str, warnings: list[ImportWarning]):
    """Map standard and normalized radial encodings to the same physical millimetre coefficients."""

    params = block.indexed.get("PARM", {})
    extra = block.indexed.get("XDAT", {})
    norm = None
    mixed = kind in {"ODDASPHE", "XOSPHERE"}
    if kind in {"XASPHERE", "XOSPHERE"}:
        if params:
            raise next(iter(params.values())).unsupported(f"cannot be mixed with XDAT on {kind}")
        if 1 not in extra or 2 not in extra:
            raise refuse(E.FIELD_MISSING, f"{kind} requires XDAT 1 (term count) and 2 (normalization radius)", block["TYPE"].where)
        count = extra[1].integer(1)
        if not 0 <= count <= (1 + MAX_ASPHERIC_TERMS) * (2 if mixed else 1):
            raise extra[1].unsupported(f"declares {count} terms. The native profile holds at most A{2 + 2 * MAX_ASPHERIC_TERMS}.")
        norm = to_mm(extra[2].number(1), unit)
        if norm <= 0:
            raise refuse(E.VALUE_INVALID, "XDAT 2 requires a positive normalization radius", extra[2].where)
        for index, record in extra.items():
            if index > count + 2 and record.number(1):
                raise record.unsupported(f"coefficient {index} lies beyond the declared term count {count}")
        missing = [str(i) for i in range(3, count + 3) if i not in extra]
        if missing:
            raise refuse(E.FIELD_MISSING, f"state every active {kind} term including zeros. Missing XDAT {', '.join(missing)}",
                         extra[1].where)
        params = {i: extra[i + 2] for i in range(1, count + 1)}
    elif kind == BINARY_2:
        params = {i: param for i, param in params.items() if i}  # (PARM 0: its diffraction order)
    elif extra:
        raise next(iter(extra.values())).unsupported(f"has no supported mapping for {kind}")
    asphere = [Decimal(0)] * MAX_ASPHERIC_TERMS
    odd = [Decimal(0)] * MAX_ASPHERIC_TERMS
    linear = sag = None
    for i, param in params.items():
        value = param.number(1)
        if not value:
            continue
        power = i if mixed else 2 * i
        if norm is not None:
            # alpha_i * (r / R) ** power. Both alpha_i and R are lengths in the source unit.
            with localcontext(Context(prec=CONVERSION_DIGITS, rounding=ROUND_HALF_EVEN)) as ctx:
                coeff = to_mm(value, unit) / norm ** power
                exact = not ctx.flags[Inexact]
            if abs(coeff.adjusted()) > _MAX_DECIMAL_EXPONENT:
                raise refuse(E.VALUE_INVALID, f"normalized A{power} is outside the supported coefficient range", param.where)
        else:
            if kind not in {"EVENASPH", "ODDASPHE", BINARY_2} or not 1 <= i <= 1 + MAX_EVENASPH_TERMS:
                raise param.unsupported(f"parameter {i} has no supported mapping for {kind}")
            coeff, exact = power_to_mm(value, unit, 1 - power)
        if not exact:
            warnings.append(ImportWarning("CONVERSION_ROUNDED", "the asphere coefficient was rounded to 28 significant digits", param.where))
        if power == 1:
            linear = coeff
        elif power == 2:
            sag = IrSagShape.quadratic(coeff)
        elif power % 2:
            odd[(power - 3) // 2] = coeff
        else:
            asphere[power // 2 - 2] = coeff
    if linear and sag:
        raise block["TYPE"].unsupported("a cone term and a quadratic sag cannot be combined")
    while odd and not odd[-1]:
        odd.pop()
    while asphere and not asphere[-1]:
        asphere.pop()
    return tuple(asphere), tuple(odd), linear, sag


def _glass(block: _Block, warnings: list[ImportWarning]) -> tuple[str, MaterialRef | None]:
    """The medium after a surface as written, and as a material (``None``: air, or a mirror)."""

    glass = block.get("GLAS")
    name = glass.word().upper() if glass else "AIR"
    source_index = None
    catalog_required = False
    if glass is not None and len(glass.args) > 4:
        # GLAS <name> <kind> <flags> <index> <abbe> ...
        stated = glass.number(3)
        if stated > 1:
            source_index = stated
    if glass is not None and len(glass.args) > 1:
        kind = glass.integer(1)
        if kind not in (0, 1, 2, 3):
            raise glass.unsupported("states an unknown glass definition kind")
        if kind in (2, 3):
            warnings.append(ImportWarning("GLASS_SOLVE_NOT_MODELLED",
                                          f"{name} carries the source's glass solve flag {kind}; the saved index is used",
                                          glass.where))
        elif kind == 1 or name.startswith("___"):
            # A model glass states its index and Abbe number instead of naming a catalog material. Two surfaces that
            # state the same pair share one material, and the name keeps them apart from the catalog. A blank entry
            # (``___BLANK``, the unnamed model glass the source saved) is the same thing without a designation.
            if source_index is None:
                raise glass.unsupported("states a model glass without a usable index")
            stem = "MODEL" if name.startswith("___") else name
            name = f"{stem}-{glass.word(3)}-{glass.word(4)}"
        elif source_index == Decimal("1.5") and glass.number(4) == _DEFAULT_MODEL_ABBE:
            # Kind 0 stores these model defaults even for named glasses with very different dispersion.
            source_index = None
            catalog_required = True
    if name.startswith("___") and source_index is None:
        raise glass.unsupported("states no material: neither a catalog designation nor an index")
    return name, None if name in {"MIRROR", "AIR"} else MaterialRef(
        name, glass.where, source_index=source_index, catalog_required=catalog_required,
    )


def _surface(block: _Block, unit: str, warnings: list[ImportWarning], *, incident_glass: bool) -> IrSurface:
    where = block["SURF"].where
    kind = _kind(block)
    if kind not in {"STANDARD", "EVENASPH", "XASPHERE", "ODDASPHE", "XOSPHERE", BINARY_2}:
        raise block["TYPE"].unsupported(f"{kind} requires a different surface geometry")
    curvature = block["CURV"].number() if "CURV" in block else Decimal(0)
    radius = None
    if curvature:
        # Reciprocal in source units, followed by exact unit scaling.
        inverse, exact = reciprocal(curvature)
        radius = to_mm(inverse, unit)
        if not exact:
            warnings.append(ImportWarning("CONVERSION_ROUNDED", "the reciprocal curvature was rounded to 28 significant digits", block["CURV"].where))
    asphere, odd, linear, sag = _asphere(block, unit, kind, warnings)
    diffractive = _diffractive(block, unit, warnings) if kind == BINARY_2 else None
    if diffractive is not None and sag is not None:
        raise block.indexed["PARM"][1].unsupported(f"gives a {BINARY_2} surface a sag in r^2, which is not read together with its phase")
    name, material = _glass(block, warnings)
    mirror = name == "MIRROR"
    coating = block.get("COAT")
    diam = block.require("DIAM")
    clear = to_mm(diam.number(), unit)
    # Some legacy files save an uncomputed automatic aperture as DIAM 0 1.
    automatic = clear == 0 and len(diam.args) > 1 and diam.integer(1) == 1
    mechanical = to_mm(block["MEMA"].number(), unit) if "MEMA" in block else None
    diameter = clear
    hole = None
    aperture = _aperture(block, unit)
    if aperture:
        inner, outer = aperture
        if inner and not mirror:
            raise (block.get("CLAP") or block["FLAP"]).unsupported("specifies an annulus on a transmitting surface")
        hole, clear = inner or None, outer
        automatic = False
    profile = None
    if mirror and hole and mechanical is None and "OEMA" not in block:
        # A legacy annular mirror can specify both edges of its reflective area independently of the saved
        # beam semi-diameter. There is no declared profile end or solid rim to constrain that annulus.
        if clear > diameter > 0:
            warnings.append(ImportWarning("MIRROR_APERTURE_OVERRIDES_DIAM",
                                          f"the annular mirror aperture extends to {clear} mm beyond the saved "
                                          f"DIAM of {diameter} mm. The explicit annulus is used.",
                                          (block.get("CLAP") or block["FLAP"]).where))
    elif material or mirror or incident_glass:
        profile = _profile_edge(block, unit, diameter, clear, mechanical)
        if not mirror and mechanical is not None and mechanical > diameter and aperture is None and "OEMA" not in block:
            # Older OS Optics exports used MEMA for both the profile end and the outline. A NAME cannot
            # establish which convention applies. Preserve the ZMX default and make the choice visible.
            width = block["MEMA"].number() - diam.number()
            warnings.append(ImportWarning(
                "PROFILE_EXTENT_AMBIGUOUS",
                f"Surface {where.surface} has no OEMA, CLAP or FLAP. The profile ends at DIAM ({diameter} mm). "
                f"Set OEMA 0 to confirm this, or OEMA {width:f} (MEMA - DIAM in file units) to restore the profile "
                f"to MEMA ({mechanical} mm) as in older OS Optics exports.", block["MEMA"].where))
    elif "OEMA" in block:
        raise block["OEMA"].unsupported("requires a physical optical surface")
    if clear <= 0 and not automatic:
        raise refuse(E.VALUE_INVALID, "the optical surface requires a positive clear semi-diameter", diam.where)
    section = _section(block, unit)
    if section:
        clear, automatic = section.pop("clear_semi_diameter_mm", clear), False
        if mirror or not (material is not None or incident_glass):
            # the section's own size and place, not the beam's distance from the vertex or a round blank's edge, bound the mirror
            profile, mechanical = None, None
        # (a lens face keeps its round body, DIAM and MEMA, around the part of it that passes light)
    return IrSurface(where.surface, where, clear, **section, radius_mm=radius, conic=block["CONI"].number() if "CONI" in block else None,
                     aspheric_mm=asphere, odd_aspheric_mm=odd, linear_sag=linear, sag=sag, diffractive=diffractive,
                     thickness_mm=_distance(block.require("DISZ"), unit), material=material,
                     profile_semi_diameter_mm=profile, profile_location=block.get("OEMA", diam).where if profile is not None else None,
                     mechanical_location=block["MEMA"].where if "MEMA" in block else None,
                     mechanical_semi_diameter_mm=mechanical or None, is_stop="STOP" in block, is_mirror=mirror,
                     coating=CoatingRef(coating.word().upper(), coating.where) if coating else None, hole_radius_mm=hole,
                     has_clear_aperture=aperture is not None or bool(section), automatic_clear_aperture=automatic,
                     automatic_mechanical_edge="MEMA" in block and len(block["MEMA"].args) > 1 and block["MEMA"].integer(1) == 0)


#: ``PARM`` slots of a ``COORDBRK`` row: decentre X and Y (lens units), tilt about X, Y and Z (degrees), order flag.
_BREAK_PARAMETERS = 6


def _break(block: _Block, unit: str) -> IrBreak:
    """A coordinate break row (``ir.IrBreak``)."""

    where = block["SURF"].where
    glass = block.get("GLAS")
    for key in ("STOP", "COAT", "CLAP", "FLAP", "OEMA"):
        if key in block:
            raise block[key].unsupported("on a coordinate break has no surface to act on. State it on a surface row")
    if glass is not None and glass.word().upper() == "MIRROR":
        raise glass.unsupported("on a coordinate break has no surface to act on. State it on a surface row")
    if xdat := block.indexed.get("XDAT"):
        raise next(iter(xdat.values())).unsupported("has no supported mapping for COORDBRK")
    parameters = block.indexed.get("PARM", {})
    values = [Decimal(0)] * _BREAK_PARAMETERS
    for i, record in parameters.items():
        if 1 <= i <= _BREAK_PARAMETERS:
            values[i - 1] = record.number(1)
        elif record.number(1):
            raise record.unsupported(f"parameter {i} has no supported mapping for COORDBRK")
    spacing = _distance(block.require("DISZ"), unit)
    if spacing is None:
        raise refuse(E.THICKNESS_INVALID, "a coordinate break cannot be followed by infinite spacing", block["DISZ"].where)
    dx, dy, tilt_x, tilt_y, tilt_z, order = values
    return IrBreak(where.surface, where, to_mm(dx, unit), to_mm(dy, unit), tilt_x, tilt_y, tilt_z, order != 0, spacing)


def _is_break(block: _Block) -> bool:
    return "TYPE" in block and block["TYPE"].word().upper() == "COORDBRK"


def read_zmx(text: str, *, default_unit: str = "mm", requested_unit: str | None = None,
             ignore_columns: tuple[str, ...] = ()) -> Prescription:
    if ignore_columns:
        raise refuse(E.OPTIONS_INVALID, "ignore_columns applies to a table with column headers")
    warnings: list[ImportWarning] = []
    problems = ProblemList()
    header, blocks = _blocks(text, warnings, problems)
    # Zemax 6 files carry no MODE record; every file that states one must state sequential.
    mode = header.get("MODE")
    with _collect(problems):
        if mode is not None and mode.word().upper() != "SEQ":
            raise mode.unsupported("must be SEQ for a sequential prescription")
    unit = UNIT_SPELLINGS.get(header["UNIT"].word().lower()) if "UNIT" in header else default_unit
    if unit not in MM_PER_UNIT:
        problems.add(E.UNITS_INVALID, "unsupported length unit", header["UNIT"].where if "UNIT" in header else None)
        _check_records(problems)
    if requested_unit and requested_unit != unit:
        problems.add(E.UNITS_CONFLICT, f"the file states {unit}, the requested unit is {requested_unit}",
                     header["UNIT"].where if "UNIT" in header else None)
    with _collect(problems):
        env = _environment(header)
        pupd = header.get("PUPD")
        if pupd is not None:
            if len(pupd.args) < 2:
                raise refuse(E.FIELD_MISSING, "PUPD requires the entrance pupil position and diameter", pupd.where)
            diameter = pupd.number(1)
            if "ENPD" in header:
                if header["ENPD"].number() != diameter:
                    raise refuse(E.ROW_INVALID, "PUPD and ENPD state different entrance pupil diameters", pupd.where)
            elif any(key in header for key in ("FNUM", "OBNA", "FLOA")):
                # The system aperture is stated by its own record; the pupil diameter PUPD repeats is derived from it.
                pass
            elif diameter <= 0:
                raise refuse(E.VALUE_INVALID, "PUPD requires a positive entrance pupil diameter", pupd.where)
            else:
                header["ENPD"] = _Record("ENPD", (str(diameter),), pupd.where)
        for key in ("ENPD", "OBNA", "FNUM"):
            record = header.get(key)
            if record and any(record.number(i) for i in range(1, len(record.args))):
                raise record.unsupported("declares additional pupil or telecentricity settings")
        ftyp = header.get("FTYP")
        declared_waves = ftyp.integer(3) if ftyp and len(ftyp.args) >= 4 else None
        if declared_waves is not None and declared_waves < 1:
            raise refuse(E.VALUE_INVALID, "the active wavelength count must be positive", ftyp.where)
        waves, weights, primary, wave_location, air_waves = _spectrum(header, declared_waves, env)
        fields, field_type = _fields(header, unit, warnings)
        field_weights = ()
        if "FWGN" in header and not any(w.code == "FIELD_TYPE_NOT_MODELLED" for w in warnings):
            field_weights = tuple(header["FWGN"].number(i) for i in range(len(fields)))
            if any(w < 0 for w in field_weights):
                raise refuse(E.VALUE_INVALID, "expected nonnegative field merit weights", header["FWGN"].where)
    with _collect(problems):
        apertures = [header[k] for k in ("ENPD", "OBNA", "FNUM", "FLOA") if k in header]
        if len(apertures) > 1:
            raise refuse(E.ROW_INVALID, "the source declares conflicting system aperture definitions", apertures[-1].where)
        if "FLOA" in header and any(header["FLOA"].number(i) for i in range(len(header["FLOA"].args))):
            raise header["FLOA"].unsupported("includes additional stop settings. Export a fixed entrance pupil diameter.")
    obj, image = blocks[0], blocks[-1]
    with _collect(problems):
        _check_end(obj, warnings=warnings)
        object_distance = _distance(obj.require("DISZ"), unit)
        object_medium = _glass(obj, warnings)[1]
    with _collect(problems):
        _check_end(image, image=True, warnings=warnings)
        image_radius = _image_radius(image, unit)
    for key in sorted(_LEGACY_VIGNETTING & header.keys()):
        record = header[key]
        with _collect(problems):
            if any(record.number(i) for i in range(len(record.args))):
                warnings.append(ImportWarning("VIGNETTING_NOT_MODELLED",
                                              f"{key} samples each field through a vignetted pupil; the sequential model "
                                              "traces the full pupil, so the prescription is exact and the vignetting "
                                              "is not carried", record.where))
    for block in blocks:
        for key in sorted(_FROZEN_SOLVES & block.keys()):
            warnings.append(ImportWarning("FROZEN_SURFACE_SOLVE", f"{key} uses the saved numeric surface values. "
                                          "Edits in the Project use fixed geometry.", block[key].where))
    marked = [block["STOP"] for block in blocks[1:-1] if "STOP" in block]
    for extra in marked[1:]:
        problems.add(E.SURFACE_ORDER_INVALID, "the prescription declares multiple stops", extra.where)
    parsed: list[IrSurface] = []
    breaks: list[IrBreak] = []  # since the last surface
    previous = obj.get("GLAS")  # the medium record of the last surface (a coordinate break keeps the medium)
    for index, block in enumerate(blocks[1:-1], 1):
        with _collect(problems):
            if _is_break(block):
                item = _break(block, unit)
                if not item.moves_only_along_z:
                    breaks.append(item)
                elif breaks:
                    breaks[-1] = replace(breaks[-1], thickness_mm=breaks[-1].thickness_mm + item.thickness_mm)
                elif parsed:
                    parsed[-1] = replace(parsed[-1], thickness_mm=parsed[-1].thickness_mm + item.thickness_mm)
                elif object_distance is not None:
                    object_distance += item.thickness_mm
                continue
            incident_glass = bool(previous and previous.args and previous.args[0].upper() not in {"AIR", "MIRROR"})
            previous = block.get("GLAS")
            surf = _surface(block, unit, warnings, incident_glass=incident_glass)
            if surf.thickness_mm is None and index < len(blocks) - 2:
                raise refuse(E.THICKNESS_INVALID, "an interior surface cannot be followed by infinite spacing", block["DISZ"].where)
            parsed.append(replace(surf, breaks_before=tuple(breaks)) if breaks else surf)
            breaks = []
    if not parsed and not problems:
        problems.add(E.SURFACE_ORDER_INVALID, "the prescription needs at least one optical surface", obj["SURF"].where)
    _check_records(problems)
    surfaces = tuple(parsed)
    epd_record = header.get("ENPD")
    pupil_radius = to_mm(epd_record.positive(), unit) / 2 if epd_record is not None else None
    if pupil_radius is None and pupd is not None:
        # FNUM or OBNA states the system aperture, so PUPD's diameter did not become ENPD; it is still the entrance
        # pupil's size, which is what sizes an automatic semi-diameter.
        diameter = to_mm(pupd.number(1), unit)
        pupil_radius = diameter / 2 if diameter > 0 else None
    # An automatic semi-diameter the file never computed: the pupil is the only stated size for the beam there.
    if any(surf.automatic_clear_aperture for surf in surfaces):
        resolved = []
        for surf in surfaces:
            if not surf.automatic_clear_aperture:
                resolved.append(surf)
                continue
            if pupil_radius is None:
                raise refuse(E.VALUE_INVALID, "the surface's semi-diameter is automatic and the file states no entrance "
                             "pupil to size it; supply a fixed semi-diameter", surf.location)
            warnings.append(ImportWarning(
                "CLEAR_APERTURE_AUTOMATIC",
                f"surface {surf.label} states an automatic clear semi-diameter that the file saved as 0 (never computed); "
                f"the entrance pupil radius {pupil_radius} mm is used", surf.location))
            resolved.append(replace(surf, clear_semi_diameter_mm=pupil_radius))
        surfaces = tuple(resolved)
    # A file that saves the marginal ray height as the clear semi-diameter can state it a rounding step inside the
    # entrance pupil radius; the pupil then cannot reach the rim of that surface. The deficit is absorbed only when it
    # is a rounding-sized fraction of the pupil, and the import states it.
    if epd_record is not None:
        fit_radius = to_mm(epd_record.positive(), unit) / 2
        fitted = []
        for surf in surfaces:
            deficit = fit_radius - surf.clear_semi_diameter_mm
            if (not surf.has_clear_aperture and surf.profile_semi_diameter_mm is None
                    and 0 < deficit <= fit_radius * _APERTURE_FIT_TOLERANCE):
                warnings.append(ImportWarning(
                    "APERTURE_FITTED",
                    f"surface {surf.label} states a clear semi-diameter {surf.clear_semi_diameter_mm} mm, {deficit} mm "
                    f"inside the entrance pupil radius {fit_radius} mm; the pupil radius is used so the marginal ray "
                    "reaches every surface", surf.location))
                mechanical = surf.mechanical_semi_diameter_mm
                if mechanical is not None and surf.clear_semi_diameter_mm <= mechanical < fit_radius:
                    mechanical = fit_radius  # (the outline the file saved with the same rounding)
                surf = replace(surf, clear_semi_diameter_mm=fit_radius, mechanical_semi_diameter_mm=mechanical)
            fitted.append(surf)
        surfaces = tuple(fitted)
    return Prescription(
        FORMAT_ID, hashlib.sha256(text.encode("utf-8")).hexdigest(), unit, surfaces,
        name=" ".join(header["NAME"].args).strip('"') or None if "NAME" in header else None,
        object=ObjectSpace(obj["SURF"].where, object_distance, object_distance is None), image=image["SURF"].where,
        image_at_infinity=surfaces[-1].thickness_mm is None, warnings=tuple(warnings),
        band_nm=(min(waves), max(waves)), wavelengths_nm=waves, wavelength_weights=weights, primary_wavelength_index=primary,
        wavelengths_in=WAVELENGTHS_AIR, wavelengths_air_nm=air_waves, environment=env, glass_catalogs=header["GCAT"].args if "GCAT" in header else (),
        object_na=header["OBNA"].positive() if "OBNA" in header else None,
        entrance_pupil_diameter_mm=to_mm(header["ENPD"].positive(), unit) if "ENPD" in header else None,
        image_f_number=header["FNUM"].positive() if "FNUM" in header else None,
        image_semi_diameter_mm=image_radius, aperture_location=apertures[0].where if apertures else None,
        fields=fields, field_type=field_type, field_location=ftyp.where if ftyp else None, wavelength_location=wave_location,
        field_weights=field_weights,
        breaks_before_image=tuple(breaks), object_medium=object_medium,
    )
