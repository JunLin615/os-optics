"""Read a sequential .zmx text prescription into the shared, millimetre-based IR."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation

from .._vendor.shared_contracts.design_catalog.material_physics import AIR_MODEL_BAND_NM, STANDARD_PRESSURE_PA, STANDARD_TEMPERATURE_C
from .._vendor.shared_contracts.design_catalog.optical_catalog import MAX_ASPHERIC_TERMS
from .errors import ImportWarning, PrescriptionErrorCode as E, SourceLocation, refuse
from .ir import (
    MM_PER_UNIT, NM_PER_UM, UNIT_SPELLINGS, VACUUM_WAVELENGTH_QUANTUM_NM, CoatingRef, IrSagShape,
    IrSurface, MaterialRef, ObjectSpace, Prescription, ReferenceEnvironment, WAVELENGTHS_AIR,
    air_to_vacuum_nm, power_to_mm, reciprocal, to_mm,
)

FORMAT_ID = ".zmx"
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
_ANALYSIS = set("BLNK TOL MOFF REAX REAY REAB DIFF OPDC OPDX EFFL RWCE APMN TRAR TRAD TRAE TRAC RAID PARB CONF DMFS OPER RMSW RSCE RSCH REAI REAR SUMM DIVI PROD DIFF MNCG MXCG MNEG MXEG MNCA MXCA MNCT MXCT MNDT MXDT MNGA MXGA MNEA MXEA MNCG MXCG MNAG MXAG MTFA MTFS REAA REAN RANG GLCM GLCZ CSUM XDAT".split())
_GLOBAL = set("MODE NAME UNIT GCAT ENVD FTYP XFLN YFLN FWGN WAVM WAVL WWGT PWAV ENPD OBNA FNUM FLOA".split())
_ZERO_VIGNETTING = {"VDXN", "VDYN", "VCXN", "VCYN", "VANN"}
# Zemax 6-era names for the field records and the zero-vignetting declarations (same argument layout).
_LEGACY_ALIASES = {"XFLD": "XFLN", "YFLD": "YFLN", "FWGT": "FWGN"}
# Zemax 6-era vignetting factors. They set the pupil sampling of each field, not the prescription geometry, so a
# nonzero value is reported as a warning instead of being refused the way a nonzero VDXN/VCXN is.
_LEGACY_VIGNETTING = {"ZVDX", "ZVDY", "ZVCX", "ZVCY"}
_SURFACE = set("SURF TYPE CURV DISZ GLAS DIAM MEMA CONI PARM CLAP FLAP COAT STOP".split())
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
        if record.key in {"PARM", "WAVM"}:
            table = self.indexed.setdefault(record.key, {})
            key = record.integer()
            if key < 1 or key in table:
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
    "OBDC": "object-space distance solve", "SQOB": "object-space square", "SQAP": "aperture square",
    "PUSH": "system push factors", "GFAC": "system global factors", "FNUM": "an f-number aperture definition",
    "PPAR": "paraxial surface data",
}


def _blocks(text: str, warnings: list[ImportWarning] | None = None) -> tuple[_Block, list[_Block]]:
    header, surfaces = _Block(), []
    current = header
    for row, line in enumerate(text.lstrip("\ufeff").splitlines(), 1):
        words = line.split()
        if not words or words[0].startswith(("!", "#")):
            continue
        key = words[0].upper()
        written = key
        key = _LEGACY_ALIASES.get(key, key)
        surface = str(len(surfaces) - 1) if surfaces else None
        record = _Record(key, tuple(words[1:]), SourceLocation(row, written, surface, "surfaces" if surfaces else "system"))
        if key == "SURF":
            index = record.integer()
            if index != len(surfaces):
                raise refuse(E.SURFACE_ORDER_INVALID, f"expected SURF {len(surfaces)}, got {index}", record.where)
            current = _Block()
            surfaces.append(current)
            current.add(_Record(key, record.args, SourceLocation(row, key, str(index), "surfaces")))
        elif key == "COAT" and not record.args:
            # An empty COAT record states "no coating" on that surface.
            continue
        elif key == "PUPD" and not surfaces:
            # Zemax 6 wrote <entrance pupil position> <entrance pupil diameter>; ENPD repeats the diameter.
            current.add(record)
        elif key in _LEGACY_VIGNETTING and not surfaces:
            current.add(record)
        elif key in _GLOBAL and not surfaces or key in (_SURFACE | _FROZEN_SOLVES) and surfaces:
            current.add(record)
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
        elif key in _UNMODELLED_HEADER:
            if warnings is not None:
                warnings.append(ImportWarning("SYSTEM_SETTING_NOT_MODELLED", f"{key} states {_UNMODELLED_HEADER[key]}, which the "
                                              "sequential model does not carry; the surfaces, spacings and materials are read as the "
                                              "file states them", record.where))
        elif key == "MNUM":
            count = record.integer()
            active = record.integer(1) if len(record.args) > 1 else 1
            if count != 1 or active != 1:
                raise record.unsupported("has multiple configurations. Open the file with read_prescription_project to select all states")
        elif (key in _HEADER_METADATA and not surfaces or key in _SURFACE_METADATA and surfaces
              or key in _ANALYSIS and surfaces):
            continue
        else:
            raise record.unsupported("is outside the supported sequential prescription records")
    if len(surfaces) < 3:
        raise refuse(E.SURFACE_ORDER_INVALID, "the prescription needs an object, at least one optical surface, and an image")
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
    return tuple(spectrum), tuple(weights), primary, points[0][0].where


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
    for key in forbidden:
        if key in block and not (key == "GLAS" and block[key].word().upper() == "AIR"):
            if key == "GLAS" and warnings is not None:
                # The medium beyond the last surface is the space the image forms in. A glass stated there cannot be a
                # body of the prescription, and the image space has to be air for the native sequence: the surfaces stay
                # as written and the medium is reported.
                warnings.append(ImportWarning("END_MEDIUM_NOT_MODELLED", f"{'image' if image else 'object'} space names the medium "
                                              f"{block[key].word()!r}, which is not a body of the prescription; the optics are imported "
                                              "as written and the space is read as air", block[key].where))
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


def _surface(block: _Block, unit: str, warnings: list[ImportWarning]) -> IrSurface:
    where = block["SURF"].where
    kind = block["TYPE"].word().upper() if "TYPE" in block else "STANDARD"
    if kind not in {"STANDARD", "EVENASPH"}:
        raise block["TYPE"].unsupported(f"{kind} requires a different surface geometry")
    curvature = block["CURV"].number() if "CURV" in block else Decimal(0)
    radius = None
    if curvature:
        # Reciprocal in source units, followed by exact unit scaling.
        inverse, exact = reciprocal(curvature)
        radius = to_mm(inverse, unit)
        if not exact:
            warnings.append(ImportWarning("CONVERSION_ROUNDED", "the reciprocal curvature was rounded to 28 significant digits", block["CURV"].where))
    asphere = [Decimal(0)] * MAX_ASPHERIC_TERMS
    sag = None
    for i, param in block.indexed.get("PARM", {}).items():
        value = param.number(1)
        if not value:
            continue
        if kind != "EVENASPH" or not 1 <= i <= 1 + MAX_ASPHERIC_TERMS:
            raise param.unsupported(f"parameter {i} has no supported mapping for {kind}")
        coeff, exact = power_to_mm(value, unit, 1 - 2 * i)
        if not exact:
            warnings.append(ImportWarning("CONVERSION_ROUNDED", "the asphere coefficient was rounded to 28 significant digits", param.where))
        if i == 1:
            # A2*(x²+y²) is exactly an additive two-variable sag with a unit normalization radius.
            sag = IrSagShape("XY_POLYNOMIAL", normalization_radius_mm=Decimal(1), terms=((2, 0, coeff), (0, 2, coeff)))
        else:
            asphere[i - 2] = coeff
    while asphere and not asphere[-1]:
        asphere.pop()
    glass = block.get("GLAS")
    name = glass.word().upper() if glass else "AIR"
    source_index = None
    if glass is not None and len(glass.args) > 4:
        # GLAS <name> <kind> <flags> <index> <abbe> ...: the index the source computed for this medium.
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
    if name.startswith("___") and source_index is None:
        raise glass.unsupported("states no material: neither a catalog designation nor an index")
    mirror = name == "MIRROR"
    material = None if name in {"MIRROR", "AIR"} else MaterialRef(name, glass.where, source_index=source_index)
    coating = block.get("COAT")
    diam = block.require("DIAM")
    clear = to_mm(diam.number(), unit)
    # DIAM <semi-diameter> <solve> <...>: solve 1 is automatic, and Zemax saves the last value it computed beside it. A
    # file whose automatic semi-diameter was never computed saves 0, which is not a zero aperture but an unstated one.
    automatic = clear <= 0 and len(diam.args) > 1 and diam.integer(1) == 1
    mechanical = to_mm(block["MEMA"].number(), unit) if "MEMA" in block else None
    hole = None
    aperture = _aperture(block, unit)
    if aperture:
        inner, outer = aperture
        if inner and not mirror:
            raise (block.get("CLAP") or block["FLAP"]).unsupported("specifies an annulus on a transmitting surface")
        hole, clear = inner or None, outer
    if clear <= 0 and not automatic:
        raise refuse(E.VALUE_INVALID, "the optical surface requires a positive clear semi-diameter", diam.where)
    return IrSurface(where.surface, where, clear, radius_mm=radius, conic=block["CONI"].number() if "CONI" in block else None,
                     aspheric_mm=tuple(asphere), sag=sag, thickness_mm=_distance(block.require("DISZ"), unit), material=material,
                     mechanical_semi_diameter_mm=mechanical or None, is_stop="STOP" in block, is_mirror=mirror,
                     coating=CoatingRef(coating.word().upper(), coating.where) if coating else None, hole_radius_mm=hole,
                     has_clear_aperture=aperture is not None, automatic_clear_aperture=automatic,
                     automatic_mechanical_edge="MEMA" in block and len(block["MEMA"].args) > 1 and block["MEMA"].integer(1) == 0)


def read_zmx(text: str, *, default_unit: str = "mm", requested_unit: str | None = None,
             ignore_columns: tuple[str, ...] = ()) -> Prescription:
    if ignore_columns:
        raise refuse(E.OPTIONS_INVALID, "ignore_columns applies to a table with column headers")
    notes: list[ImportWarning] = []
    header, blocks = _blocks(text, notes)
    # Zemax 6 files carry no MODE record; every file that states one must state sequential.
    mode = header.get("MODE")
    if mode is not None and mode.word().upper() != "SEQ":
        raise mode.unsupported("must be SEQ for a sequential prescription")
    unit = UNIT_SPELLINGS.get(header["UNIT"].word().lower()) if "UNIT" in header else default_unit
    if unit not in MM_PER_UNIT:
        raise refuse(E.UNITS_INVALID, "unsupported length unit", header["UNIT"].where if "UNIT" in header else None)
    if requested_unit and requested_unit != unit:
        raise refuse(E.UNITS_CONFLICT, f"the file states {unit}, the requested unit is {requested_unit}",
                     header["UNIT"].where if "UNIT" in header else None)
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
    waves, weights, primary, wave_location = _spectrum(header, declared_waves, env)
    fields, field_type = _fields(header, unit, notes)
    obj, image = blocks[0], blocks[-1]
    _check_end(obj, warnings=notes)
    _check_end(image, image=True, warnings=notes)
    warnings = list(notes)
    for key in sorted(_LEGACY_VIGNETTING & header.keys()):
        record = header[key]
        if any(record.number(i) for i in range(len(record.args))):
            warnings.append(ImportWarning("VIGNETTING_NOT_MODELLED",
                                          f"{key} samples each field through a vignetted pupil; the sequential model "
                                          "traces the full pupil, so the prescription is exact and the vignetting "
                                          "is not carried", record.where))
    for block in blocks:
        for key in sorted(_FROZEN_SOLVES & block.keys()):
            warnings.append(ImportWarning("FROZEN_SURFACE_SOLVE", f"{key} uses the saved numeric surface values. "
                                          "Edits in the Project use fixed geometry.", block[key].where))
    surfaces = tuple(_surface(block, unit, warnings) for block in blocks[1:-1])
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
            if 0 < deficit <= fit_radius * _APERTURE_FIT_TOLERANCE:
                warnings.append(ImportWarning(
                    "APERTURE_FITTED",
                    f"surface {surf.label} states a clear semi-diameter {surf.clear_semi_diameter_mm} mm, {deficit} mm "
                    f"inside the entrance pupil radius {fit_radius} mm; the pupil radius is used so the marginal ray "
                    "reaches every surface", surf.location))
                surf = replace(surf, clear_semi_diameter_mm=fit_radius)
            fitted.append(surf)
        surfaces = tuple(fitted)
    for surf, block in zip(surfaces[:-1], blocks[1:-2]):
        if surf.thickness_mm is None:
            raise refuse(E.THICKNESS_INVALID, "an interior surface cannot be followed by infinite spacing", block["DISZ"].where)
    object_distance = _distance(obj.require("DISZ"), unit)
    apertures = [header[k] for k in ("ENPD", "OBNA", "FNUM", "FLOA") if k in header]
    if len(apertures) > 1:
        raise refuse(E.ROW_INVALID, "the source declares conflicting system aperture definitions", apertures[-1].where)
    if "FLOA" in header and any(header["FLOA"].number(i) for i in range(len(header["FLOA"].args))):
        raise header["FLOA"].unsupported("includes additional stop settings. Export a fixed entrance pupil diameter.")
    return Prescription(
        FORMAT_ID, hashlib.sha256(text.encode("utf-8")).hexdigest(), unit, surfaces,
        name=" ".join(header["NAME"].args).strip('"') or None if "NAME" in header else None,
        object=ObjectSpace(obj["SURF"].where, object_distance, object_distance is None), image=image["SURF"].where,
        image_at_infinity=surfaces[-1].thickness_mm is None, warnings=tuple(warnings),
        band_nm=(min(waves), max(waves)), wavelengths_nm=waves, wavelength_weights=weights, primary_wavelength_index=primary,
        wavelengths_in=WAVELENGTHS_AIR, environment=env, glass_catalogs=header["GCAT"].args if "GCAT" in header else (),
        object_na=header["OBNA"].positive() if "OBNA" in header else None,
        entrance_pupil_diameter_mm=to_mm(header["ENPD"].positive(), unit) if "ENPD" in header else None,
        image_f_number=header["FNUM"].positive() if "FNUM" in header else None,
        image_semi_diameter_mm=_image_radius(image, unit), aperture_location=apertures[0].where if apertures else None,
        fields=fields, field_type=field_type, field_location=ftyp.where if ftyp else None, wavelength_location=wave_location,
        field_weights=tuple(header["FWGN"].number(i) for i in range(len(fields))) if "FWGN" in header else (),
    )
