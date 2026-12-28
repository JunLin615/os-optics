"""Write a ``SurfaceTable`` as a CODE V-style sequential ``.seq`` text (format ``codev-seq/1``, a documented subset).

The writer emits only the commands the engine's ``.seq`` reader (``seq.py``) reads, so every file it returns opens again
with that reader. It states no compatibility with any vendor program beyond that.

Commands, in order: ``RDM`` (radii, not curvatures), ``LEN``, ``TITLE``, ``DIM M`` (millimetres), one pupil command
(``EPD`` entrance pupil diameter, ``NAO`` object-space NA, ``FNO`` image-space f-number; none for an aperture that floats
with the stop), ``WL`` (air wavelengths in nm at 20 C and 101325 Pa), ``WTW``, ``REF``, ``TEM 20``, ``XAN`` / ``YAN``
(field angles in degrees) or ``XOB`` / ``YOB`` (object heights in mm), a private glass block when one is needed (``PRV``,
``PWL`` air wavelengths, one ``'NAME'`` row of indices relative to air per glass, ``END``), ``SO 0`` with the object
distance (``1e13`` for an object at infinity: the reader takes a distance of 1e10 or more as infinite), one ``S radius
thickness [glass]`` per table surface (``0`` radius for a plane; the last thickness places the image) with ``SLB``
element/surface, ``STO``, ``CIR`` (clear semi-diameter), ``CIR EDG`` (the surface's edge), ``CON`` or ``ASP`` with ``K``
and ``A`` .. ``H`` (the ``r^4`` .. ``r^18`` coefficients, every stated term written), then ``SI 0 0`` and ``GO``.

Conversions, each checked against the reader:

* Wavelengths: ``l_air = l_vac / n_air(l_vac)`` in the standard air (20 C, 101325 Pa), written in nm with the fewest
  digits whose conversion back (``air_to_vacuum_nm``, quantized to 1e-6 nm) is the table's vacuum wavelength
  (``WAVELENGTH_AIR_ROUNDED`` when none up to 40 digits is). The format has no other temperature or pressure: a Project in
  another environment is refused (``ENVIRONMENT_UNREPRESENTABLE``).
* Glass: ``name`` (default) writes a public catalog copy as ``DESIGNATION_MAKER`` (its designation and its manufacturer,
  or its first catalogue tag when the manufacturer does not single it out; the reader splits a glass name at its last
  ``_``), when that maker holds only that record under the designation (``GLASS_CATALOG_NAME``). Every other material,
  and every material under ``model``, is a private glass (``PRV``): the table of indices relative to standard air at air
  wavelengths that the reader rebuilds as a PCHIP table (``PRIVATE_GLASS``). A material that already is such a table on
  one shared grid is written verbatim (EXACT); any other law is sampled on one grid holding the design wavelengths and
  every node of a tabulated source law inside the file's band (where the index agrees to the reader's 28 significant
  digits: a table node that does not is refused), the band's ends and nodes evenly spaced in wavenumber (DEGRADED);
  wavelengths the reader cannot tell apart (the same binary float) are one node. The report states the largest index
  difference *observed* between the law and the reread table at a stated set of comparison wavelengths (the nodes, the
  midpoints between neighbouring nodes and ``CHECK_POINTS`` wavelengths evenly spaced in wavenumber): an observation at those wavelengths, not a bound over the band, since the difference can be
  larger between them (a feature of the law narrower than their spacing, or the interpolation's error peaking between
  two of them). No absorption, scattering or thermo-optic data are written (``MATERIAL_DETAIL_NOT_EXPORTED``).

Refused (no text): no system aperture, stop, wavelength or field (as for ``.zmx``); no image plane (``IMAGE_NOT_STATED``:
the last thickness places the image); a spacing or object distance that is not positive (``SPACING_UNREPRESENTABLE``);
an ``r^2`` term or more than eight aspheric terms, a conic on a plane, or a surface with air on both sides that is not the
stop (``SURFACE_TYPE_UNREPRESENTABLE`` / ``APERTURE_UNREPRESENTABLE``); a wavelength outside the reader's air range
(``WAVELENGTH_UNREPRESENTABLE``); a private glass the format cannot name or tabulate (``MATERIAL_UNREPRESENTABLE``).
"""

from __future__ import annotations

from decimal import ROUND_CEILING, ROUND_FLOOR, Context, Decimal, localcontext
from typing import Any

from .._vendor.shared_contracts.design_catalog.material_physics import (
    AIR_MODEL_BAND_NM,
    BAND_QUANTUM_NM,
    STANDARD_PRESSURE_PA,
    STANDARD_REFERENCE_AIR,
    STANDARD_TEMPERATURE_C,
)
from .csv_table import MATERIAL_ID_MAX, MATERIAL_ID_PATTERN, NUMBER_PATTERN
from .errors import PrescriptionImportError
from .export_report import DEGRADED, EXACT, REFUSED, ExportCode as C, ExportEntry
from .ir import NM_PER_UM
from .surface_table import SurfaceTable, TableMaterial
from .zmx_writer import GLASS_MODES, GlassName, _w, air_wavelength_um

FORMAT_ID = "codev-seq/1"
#: ``A`` .. ``H``: the ``r^4`` .. ``r^18`` coefficients.
ASPHERE_LETTERS = "ABCDEFGH"
#: The wavelengths a sampled private glass is tabulated at (the design wavelengths and the band's ends included), before
#: the nodes of tabulated source laws, which are added to them (``_source_nodes``).
PRIVATE_NODES = 41
#: The wavelengths evenly spaced in wavenumber over the band where a sampled glass's index difference is observed, beside
#: the table's nodes and the midpoints between neighbouring nodes. An observation there is not a bound between them.
CHECK_POINTS = 240
#: Words the format's reader takes as a medium or a command inside a private catalog, not as a private glass's name.
RESERVED_PRIVATE_NAMES = frozenset({"AIR", "REFL", "MIRROR", "PWL", "END"})
#: The most values written on one line (the rest continue with ``&``).
PER_LINE = 5
NEWLINE = "\n"
OBJECT_AT_INFINITY = "1e13"
#: The significant digits the reader keeps of a private glass's wavelengths and indices (``decimal_to_string``).
_DIGITS = Context(prec=28)
_UP = Context(prec=2, rounding=ROUND_CEILING)
#: The largest index difference a sampled private glass may have at a design wavelength or at a node of a tabulated source
#: law (the reader's rounding to 28 significant digits only); a larger one is refused.
DESIGN_INDEX_TOLERANCE = Decimal("1e-20")
#: The most fixed-point steps from a tabulated law's air wavelength to its vacuum one (n_air varies by about 1e-8 per nm,
#: so each step gains about five digits: the 40-digit working precision is reached in fewer).
_AIR_STEPS = 20
#: The most source-table nodes a refusal or a report lists by wavelength.
LISTED_NODES = 5
#: How far (air nm) the table's end nodes lie outside the band's ends.
END_MARGIN_NM = Decimal("1e-9")


def _line(command: str, values: list[str]) -> list[str]:
    """``command v1 v2 ...`` with at most ``PER_LINE`` values per line, continued with ``&``."""

    chunks = [values[i:i + PER_LINE] for i in range(0, len(values), PER_LINE)] or [[]]
    lines = []
    for index, chunk in enumerate(chunks):
        head = command if index == 0 else "   "
        lines.append(" ".join([head, *chunk]) + (" &" if index < len(chunks) - 1 else ""))
    return lines


def _title(name: str | None) -> str:
    text = name or "Exported from an OS Optics Project"
    if not all(" " <= ch <= "~" for ch in text) or ('"' in text and "'" in text):
        text = "Exported from an OS Optics Project"
    return f"'{text}'" if "'" not in text else f'"{text}"'


def _law_nm(vacuum_nm: Decimal) -> Decimal:
    """The air wavelength the reimported private glass's law is evaluated at for ``vacuum_nm`` (``absolute_index``)."""

    from ..native_library.materials import WORK_CONTEXT

    with localcontext(WORK_CONTEXT):
        return vacuum_nm / STANDARD_REFERENCE_AIR.index_exact(vacuum_nm)


def _source_nodes(material) -> list[Decimal]:
    """The vacuum wavelengths of the nodes of a tabulated law (none for another law): its own wavelengths, or the vacuum
    wavelengths they stand for when its ``index_reference`` takes air wavelengths (``absolute_index``'s law wavelength is
    ``vacuum / n_air(vacuum)``, solved here by fixed-point iteration to the working precision)."""

    from ..native_library.materials import WORK_CONTEXT

    if material.dispersion.kind != "TABULATED":
        return []
    knots = [Decimal(w) for w in material.dispersion.wavelength_nm]
    reference = material.index_reference
    if reference is None or not reference.air_wavelength:
        return knots
    found = []
    with localcontext(WORK_CONTEXT):
        for knot in knots:
            vacuum = knot
            for _ in range(_AIR_STEPS):
                step = knot * reference.reference_air.index_exact(vacuum)
                if step == vacuum:
                    break
                vacuum = step
            found.append(vacuum)
    return found


def _up(value: Decimal) -> str:
    """``value`` to two significant digits, rounded up (a stated observation is never below the observed value)."""

    return f"{float(_UP.plus(value)):.2g}"


def _listed(waves: list[Decimal]) -> str:
    shown = ", ".join(_w(w) for w in waves[:LISTED_NODES])
    return shown + (f" and {len(waves) - LISTED_NODES} more" if len(waves) > LISTED_NODES else "")


def _wavenumber_grid(low: Decimal, high: Decimal, count: int) -> list[Decimal]:
    step = (1 / low - 1 / high) / (count - 1)
    return [_DIGITS.divide(Decimal(1), 1 / high + step * k) for k in range(count)]


class _SeqWriter:
    def __init__(self, table: SurfaceTable, glass: str, identity, document) -> None:
        self.table = table
        self.glass = glass
        self.identity = identity
        self.document = document
        self.entries: list[ExportEntry] = []
        self.glasses: dict[str, str] = {}  # material id -> the S row's glass token
        self.private: list[TableMaterial] = []
        self.reasons: dict[str, str] = {}
        self.prv: list[str] = []

    def add(self, code: C, status: str, detail: str, where: str | None = None, field: str | None = None) -> None:
        self.entries.append(ExportEntry(code, status, detail, where, field))

    # --- what the reader cannot read is refused by name

    def check(self) -> None:
        t = self.table
        if t.aperture_kind is None:
            self.add(C.APERTURE_UNDEFINED, REFUSED, "a .seq file states its system aperture (EPD, NAO or FNO, or a marked stop "
                     "the aperture floats with); declare the Project's system_aperture", "system_aperture")
        if t.stop_index is None:
            self.add(C.STOP_UNDETERMINED, REFUSED, "a .seq file marks one stop surface (STO); the table has none", "system_aperture")
        if not t.wavelengths_vacuum_nm or t.primary_wavelength_index is None:
            self.add(C.WAVELENGTHS_UNDETERMINED, REFUSED, "a .seq file states at least one wavelength (WL) and the reference one "
                     "(REF)", "wavelengths")
        if t.field_type is None:
            self.add(C.FIELDS_UNDETERMINED, REFUSED, "a .seq file states the object conjugate and its fields; the Project's are not "
                     "known (declare a system aperture and field sources)", "fields")
        elif not t.field_weights:
            self.add(C.FIELD_WEIGHTS_UNKNOWN, DEGRADED, "the Project carries no field weights: the file states none (no WTF), so "
                     "the target applies its default (equal weights)", "fields", "weights")
        if t.image_observation is None:
            self.add(C.IMAGE_NOT_STATED, REFUSED, "the Project has no image plane: a .seq file places the image at a finite "
                     "distance after the last surface (its thickness), so an afocal system has no form in it", "observations")
        if t.image_semi_diameter_mm is not None:
            self.add(C.IMAGE_DETAIL_NOT_EXPORTED, DEGRADED, f"the image plane's circular aperture (radius "
                     f"{_w(t.image_semi_diameter_mm)} mm) is not written: the subset's SI command takes no aperture",
                     t.image_observation, "aperture")
        if (t.temperature_c, t.pressure_pa) != (STANDARD_TEMPERATURE_C, STANDARD_PRESSURE_PA):
            self.add(C.ENVIRONMENT_UNREPRESENTABLE, REFUSED, f"the Project's environment is {_w(t.temperature_c)} C and "
                     f"{_w(t.pressure_pa)} Pa; the format's reader reads TEM 20 and the standard pressure (101325 Pa) only, so the "
                     "air wavelengths and the indices relative to air would change", "environment", "temperature_c")
        if t.object_distance_mm is not None and not t.object_at_infinity and t.object_distance_mm <= 0:
            self.add(C.SPACING_UNREPRESENTABLE, REFUSED, f"the object distance {_w(t.object_distance_mm)} mm is not positive; the "
                     "format's reader reads a real object before the first surface (SO) only", "object", "distance_mm")
        surfaces = t.surfaces
        for i, s in enumerate(surfaces[:-1]):
            if s.thickness_mm is None or s.thickness_mm <= 0:
                self.add(C.SPACING_UNREPRESENTABLE, REFUSED, f"the spacing {'none' if s.thickness_mm is None else _w(s.thickness_mm)} "
                         f"mm to the next surface ({surfaces[i + 1].where}) is not positive; the format's reader reads positive "
                         "spacings between surfaces only, so the surface order or position would change", s.where, "thickness_mm")
        before = None
        for s in surfaces:
            if before is None and s.material is None and not s.stop:
                code = C.APERTURE_UNREPRESENTABLE if s.kind == "APERTURE" else C.SURFACE_TYPE_UNREPRESENTABLE
                self.add(code, REFUSED, "the surface has air on both sides and is not the stop: the format's reader opens such a "
                         "surface only as the aperture stop (STO)", s.where, "clear_radius_mm")
            before = s.material
            if s.odd_aspheric_mm:
                self.add(C.SURFACE_TYPE_UNREPRESENTABLE, REFUSED, "the SEQ subset holds only even polynomial terms",
                         s.where, "odd_aspheric_coefficients")
            if s.r2:
                self.add(C.SURFACE_TYPE_UNREPRESENTABLE, REFUSED, f"the surface has an r^2 term ({_w(s.r2)}); the format's "
                         "polynomial starts at r^4 (A)", s.where, "aspheric_coefficients")
            if s.diffractive is not None:
                self.add(C.SURFACE_TYPE_UNREPRESENTABLE, REFUSED, "the surface has a diffractive phase: this subset of the format "
                         "holds none. Export the design as .zmx or as a CSV surface table", s.where, "diffractive")
            if len(s.aspheric_mm) > len(ASPHERE_LETTERS):
                self.add(C.SURFACE_TYPE_UNREPRESENTABLE, REFUSED, f"the surface has {len(s.aspheric_mm)} aspheric terms (A4 .. "
                         f"A{2 + 2 * len(s.aspheric_mm)}); the format holds r^4 .. r^18 (A .. H)", s.where, "aspheric_coefficients")
            if s.radius_mm is None and (s.conic or s.aspheric_mm):
                self.add(C.SURFACE_TYPE_UNREPRESENTABLE, REFUSED, "a plane surface with a conic or aspheric terms: the format's "
                         "reader reads a conic and a polynomial on a curved surface only", s.where, "conic")
        if surfaces and surfaces[-1].material is not None:
            self.add(C.MATERIAL_UNREPRESENTABLE, REFUSED, "the image space is not air: the format's reader reads an image in air "
                     "only", surfaces[-1].where, "material")
        if any(s.kind == "REFRACTIVE" for s in surfaces):
            self.add(C.EDGE_AS_OPAQUE_RIM, DEGRADED, "the native elements block light between each clear aperture and the glass "
                     "outline; the file states the clear (CIR) and edge (CIR EDG) radii, which a sequential program need not apply "
                     "as apertures", "surfaces", "clear_radius_mm")
        for number, wave in enumerate(t.wavelengths_vacuum_nm, 1):
            air = _law_nm(wave)
            if not AIR_MODEL_BAND_NM[0] <= air <= AIR_MODEL_BAND_NM[1]:
                self.add(C.WAVELENGTH_UNREPRESENTABLE, REFUSED, f"the wavelength {_w(wave)} nm (vacuum) is outside the air "
                         f"wavelengths the format's reader reads ({AIR_MODEL_BAND_NM[0]} .. {AIR_MODEL_BAND_NM[1]} nm)",
                         f"wavelength {number}", "wavelength_nm")

    # --- glass

    def materials(self) -> None:
        for material in self.table.materials:
            mid = material.material_id
            if self.glass == "model":
                self.reasons[mid] = "the glass mode is 'model'"
            elif not material.catalog_material_id:
                self.reasons[mid] = "the material is not a public catalog copy"
            else:
                found = self.identity(material)
                if isinstance(found, GlassName):
                    token = f"{found.designation}_{found.tag}".upper()
                    if "_" in found.tag or not MATERIAL_ID_PATTERN.fullmatch(token) or len(token) > MATERIAL_ID_MAX:
                        self.reasons[mid] = (f"the name {token} is not one the format's reader splits into designation "
                                             f"{found.designation} and catalogue {found.tag}")
                    elif found.holders.get(found.tag, frozenset()) != {found.material_id}:
                        others = sorted(found.holders.get(found.tag, frozenset()) - {found.material_id})
                        self.reasons[mid] = (f"its designation {found.designation} also names {', '.join(others)} in catalogue "
                                             f"{found.tag}, so the name would not single it out")
                    else:
                        if found.pinned:
                            conflict = found.pinned.agf_name_conflict(found.designation, found.material_id, manufacturer=found.tag)
                            if conflict:
                                self.add(C.MATERIAL_UNREPRESENTABLE, REFUSED, conflict, mid, "material_id")
                                continue
                        self.glasses[mid] = token
                        self.add(C.GLASS_CATALOG_NAME, EXACT, f"written as {token}: the Project's material is the public catalog's "
                                 f"copy of that glass ({material.catalog_material_id}, catalog {material.catalog_version}, source "
                                 f"edition {material.source_edition}), and {found.tag} holds no other record under "
                                 f"{found.designation}; the target supplies the dispersion from its own catalogue", mid, "material_id")
                        lost = [f for f in material.loss_fields if f in ("scattering_coefficient_per_mm", "anisotropy_g")]
                        if lost:
                            self.lost(material, lost)
                        continue
                else:
                    self.reasons[mid] = found or f"the catalog here does not publish {material.catalog_material_id} with the Project's data"
            self.private.append(material)
        private_ids = {m.material_id for m in self.private}
        for mid, token in list(self.glasses.items()):  # (a private name is read before a catalogue name)
            if token in private_ids:
                material = next(m for m in self.table.materials if m.material_id == mid)
                del self.glasses[mid]
                self.entries = [e for e in self.entries if not (e.code == C.GLASS_CATALOG_NAME and e.where == mid)]
                self.reasons[mid] = f"its name {token} is also the id of a private glass of the file"
                self.private.append(material)
        if self.private:
            self.private_glasses()

    def lost(self, material: TableMaterial, lost: list[str]) -> None:
        self.add(C.MATERIAL_DETAIL_NOT_EXPORTED, DEGRADED, f"the material states {', '.join(lost)}, which the file's glass record "
                 "does not hold: the target traces it without them (transmitted power and, for thermo-optic data, the index away "
                 "from 20 C may differ)", material.material_id, lost[0])

    def private_glasses(self) -> None:
        from ..catalog_copy import physics_difference
        from ..native_library.materials import design_index
        from .glass import _inline_material
        from .seq import _commands, _private_materials

        by_id = {m.material_id: m for m in self.document.model_materials or ()}
        names = [m.material_id for m in self.private]
        bad = [n for n in names if n.upper() in RESERVED_PRIVATE_NAMES or NUMBER_PATTERN.fullmatch(n) or n != n.upper()]
        for name in bad:
            self.add(C.MATERIAL_UNREPRESENTABLE, REFUSED, f"the material id {name} cannot name a private glass: the format's reader "
                     "takes it as a medium, a command or a number", name, "material_id")
        if bad:
            return
        originals = [by_id[n] for n in names]
        verbatim = self.verbatim(originals)
        waves = self.table.wavelengths_vacuum_nm
        if verbatim is not None:
            nodes, rows = verbatim
            nodes_vacuum = _source_nodes(originals[0])  # (the shared grid's vacuum wavelengths)
            moved: set[Decimal] = set()
        else:
            grid = self.grid(originals)
            if grid is None:
                return
            nodes, targets, moved = grid  # (moved: written END_MARGIN_NM outside, compared and reported, not required exact)
            nodes_vacuum = targets
            rows = []
            for original in originals:
                values = []
                for target in targets:
                    try:
                        values.append(design_index(original, original.dispersion, target))
                    except (ValueError, ArithmeticError):  # (a table evaluated just past its end: its end value)
                        low, high = (Decimal(original.valid_band_nm.min_nm), Decimal(original.valid_band_nm.max_nm))
                        values.append(design_index(original, original.dispersion, min(max(target, low), high)))
                rows.append([_DIGITS.plus(v) for v in values])  # (the reader's digits)
        lines = ["PRV", *_line("  PWL", [_w(n) for n in nodes])]
        for name, values in zip(names, rows):
            lines += _line(f"  '{name}'", [_w(v) for v in values])
        lines.append("END")
        try:
            definitions = {d.name: _inline_material(d) for d in _private_materials([c for c in _commands("\n".join(lines[1:-1]))])}
        except PrescriptionImportError as exc:
            for name in names:
                self.add(C.MATERIAL_UNREPRESENTABLE, REFUSED, f"the format's reader refuses the private glass table: {exc}", name,
                         "dispersion")
            return
        for material, original in zip(self.private, originals):
            mid = material.material_id
            rebuilt = definitions[mid]
            low, high = Decimal(rebuilt.valid_band_nm.min_nm), Decimal(rebuilt.valid_band_nm.max_nm)
            outside = [w for w in waves if not low <= w <= high]
            if outside:
                self.add(C.MATERIAL_UNREPRESENTABLE, REFUSED, f"the private glass table's band ({_w(low)}-{_w(high)} nm, vacuum, as the "
                         f"reader rounds it) leaves out the design wavelength(s) {', '.join(_w(w) for w in outside)} nm", mid, "dispersion")
                continue
            reason = self.reasons[mid]
            if verbatim is not None:
                difference = physics_difference(original.model_copy(update={"absorption_coefficient_per_mm": None, "bulk_loss": None,
                                                                            "thermo_optic": None}), rebuilt)
                if difference is None:
                    self.add(C.PRIVATE_GLASS, EXACT, f"written as private glass {mid} ({reason}): the material is a table of indices "
                             "relative to standard air at air wavelengths, written node for node; the reader rebuilds the same "
                             "table and band", mid, "dispersion")
                    self.glasses[mid] = mid
                    if material.loss_fields:
                        self.lost(material, list(material.loss_fields))
                    continue
            def delta(w: Decimal, original=original, rebuilt=rebuilt) -> Decimal:
                return abs(design_index(original, original.dispersion, w) - design_index(rebuilt, rebuilt.dispersion, w))

            at_design = max(delta(w) for w in waves)
            if at_design > DESIGN_INDEX_TOLERANCE:
                self.add(C.MATERIAL_UNREPRESENTABLE, REFUSED, f"the private glass table does not reproduce the index of {mid} at the "
                         f"design wavelengths (it differs by {float(at_design):.2g})", mid, "dispersion")
                continue
            o_low, o_high = Decimal(original.valid_band_nm.min_nm), Decimal(original.valid_band_nm.max_nm)
            b_low, b_high = max(low, o_low), min(high, o_high)
            # Every node of a tabulated source law inside the file's band is a node of the file: the index there must be the
            # law's to the reader's rounding, or a measured feature (a narrow peak between other nodes) would be lost. (The
            # file's two end nodes lie END_MARGIN_NM outside their wavelength: there the difference is reported below.)
            own = sorted(w for w in set(_source_nodes(original)) if b_low <= w <= b_high)
            lost = [(w, d) for w, d in ((w, delta(w)) for w in own if w not in moved) if d > DESIGN_INDEX_TOLERANCE]
            if lost:
                self.add(C.MATERIAL_UNREPRESENTABLE, REFUSED, f"the private glass table does not reproduce the index of {mid} at "
                         f"{len(lost)} node(s) of its own table ({_listed([w for w, _ in sorted(lost, key=lambda item: -item[1])])} nm, vacuum, "
                         f"the largest differences first; it differs by up to "
                         f"{_up(max(d for _, d in lost))} there): the file would lose that part of the measured table",
                         mid, "dispersion")
                continue
            at_own = max((delta(w) for w in own), default=Decimal(0))
            inside = sorted({w for w in nodes_vacuum if b_low <= w <= b_high})
            middles = [(a + b) / 2 for a, b in zip(inside, inside[1:])]
            spaced = [min(max(w, b_low), b_high) for w in _wavenumber_grid(b_low, b_high, CHECK_POINTS)]
            compared = sorted({*waves, *own, *inside, *middles, *spaced})
            worst, worst_at = max(((delta(w), w) for w in compared), key=lambda item: item[0])
            beyond = max(o_low - low, high - o_high)
            band = "" if (low, high) == (o_low, o_high) else (
                f"; the file's table covers {_w(low)}-{_w(high)} nm (vacuum) where the material's band is {_w(o_low)}-{_w(o_high)} nm"
                + (f" (beyond it by at most {_up(beyond)} nm, where the index is the law's continuation)" if beyond > 0 else ""))
            if verbatim is not None:  # (a table on the shared grid whose band or detail the file does not state)
                written = (f"its {original.dispersion.kind} law of indices relative to standard air is written node for node at "
                           f"its {len(nodes)} air wavelengths (PRV), where the index is the table's to {_up(at_own)} (the reader "
                           f"keeps 28 significant digits; at the design wavelengths it is the law's to {float(at_design):.2g})")
            else:
                kept = (f", each of the {len(own)} nodes of its own table inside the file's band (where the index is the table's "
                        f"to {_up(at_own)}{'; the end nodes lie 1e-9 nm outside the band' if moved & set(own) else ''})" if own else "")
                written = (f"its {original.dispersion.kind} law is sampled as indices relative to standard air at {len(nodes)} air "
                           f"wavelengths (PRV): the design wavelengths (where the index is the law's to {float(at_design):.2g}: the "
                           f"reader keeps 28 significant digits){kept}, the band's ends and wavelengths evenly spaced in wavenumber")
            self.add(C.PRIVATE_GLASS, DEGRADED, f"written as private glass {mid} ({reason}): {written}; between the nodes the "
                     f"reader interpolates the table (PCHIP). The largest index difference observed between the law and the table "
                     f"the reader rebuilds is {_up(worst)} (at {_w(worst_at.quantize(BAND_QUANTUM_NM))} nm, vacuum), compared at "
                     f"{len(compared)} wavelengths: the {len(inside)} nodes, the {len(middles)} midpoints between neighbouring nodes "
                     f"and {CHECK_POINTS} wavelengths evenly spaced in wavenumber over {_w(b_low)}-{_w(b_high)} nm (vacuum). It is an "
                     f"observation at those wavelengths, not a bound over the band: between them the difference can be larger (a "
                     f"feature of the law narrower than their spacing, or the interpolation's error peaking between two of them, is "
                     f"not seen){band}; the file states nothing outside its band", mid, "dispersion")
            self.glasses[mid] = mid
            if material.loss_fields:
                self.lost(material, list(material.loss_fields))
        self.prv = lines

    @staticmethod
    def verbatim(originals) -> tuple[list[Decimal], list[list[Decimal]]] | None:
        """The shared nodes and rows when every private material is already a table relative to standard air on air
        wavelengths, on one grid."""

        grids = set()
        for m in originals:
            r = m.index_reference
            if (m.dispersion.kind != "TABULATED" or r is None or not (r.air_wavelength and r.relative_to_air)
                    or r.reference_air != STANDARD_REFERENCE_AIR):
                return None
            grids.add(tuple(Decimal(w) for w in m.dispersion.wavelength_nm))
        if len(grids) != 1:
            return None
        return list(grids.pop()), [[Decimal(v) for v in m.dispersion.refractive_index] for m in originals]

    def grid(self, originals) -> tuple[list[Decimal], list[Decimal], set[Decimal]] | None:
        """The air-wavelength nodes, the vacuum wavelengths they stand for and the vacuum wavelengths written at an end
        node (END_MARGIN_NM outside): the design wavelengths (exact nodes), the ends of the band the private materials
        share, every node of a tabulated private material's own table between them (exact nodes, so a narrow measured
        feature is kept), and nodes evenly spaced in wavenumber between (at least 0.001 nm from the others)."""

        waves = sorted(set(self.table.wavelengths_vacuum_nm))
        low = max(Decimal(m.valid_band_nm.min_nm) for m in originals)
        high = min(Decimal(m.valid_band_nm.max_nm) for m in originals)
        floor_air = AIR_MODEL_BAND_NM[0] * Decimal("1.001")
        low, high = max(low, floor_air), min(high, AIR_MODEL_BAND_NM[1] / Decimal("1.001"))
        if not low < high or (waves and not (low <= waves[0] and waves[-1] <= high)):
            for m in originals:
                self.add(C.MATERIAL_UNREPRESENTABLE, REFUSED, f"the private glasses share no band holding the design wavelengths "
                         f"in the reader's air range (their common band is {_w(low)}-{_w(high)} nm)", m.material_id, "valid_band_nm")
            return None
        # The band's ends on the reader's 0.001 nm grid, inward; outward (by less than 0.001 nm, or one step when the end is
        # on the grid) when a design wavelength is not strictly inside: the design wavelengths stay interior nodes.
        lo = low.quantize(BAND_QUANTUM_NM, rounding=ROUND_CEILING)
        if waves and waves[0] <= lo:
            lo = low.quantize(BAND_QUANTUM_NM, rounding=ROUND_FLOOR)
            lo -= BAND_QUANTUM_NM if waves[0] <= lo else 0
        hi = high.quantize(BAND_QUANTUM_NM, rounding=ROUND_FLOOR)
        if waves and waves[-1] >= hi:
            hi = high.quantize(BAND_QUANTUM_NM, rounding=ROUND_CEILING)
            hi += BAND_QUANTUM_NM if waves[-1] >= hi else 0
        targets = sorted({lo, hi, *waves})
        spaced = _wavenumber_grid(lo, hi, PRIVATE_NODES - len(targets) + 2)[1:-1]
        targets = sorted({*targets, *(w for m in originals for w in _source_nodes(m) if lo <= w <= hi)})
        for w in spaced:
            w = w.quantize(BAND_QUANTUM_NM)
            if all(abs(w - t) >= BAND_QUANTUM_NM for t in targets):
                targets.append(w)
        targets.sort()
        nodes = [_DIGITS.plus(_law_nm(t)) for t in targets]
        # Two wavelengths the reader does not tell apart are one node: it keeps 28 significant digits, and the engine holds
        # a table's wavelengths as binary floats that must increase strictly, so nodes with the same float are merged. A
        # merged group keeps a band end if it holds one, else a design wavelength if it holds one, else its first node; the
        # comparison of each material at the design wavelengths and at its own table's nodes then finds what is lost.
        groups: list[list[int]] = []
        for k in range(len(nodes)):
            if groups and float(nodes[k]) == float(nodes[groups[-1][0]]):
                groups[-1].append(k)
            else:
                groups.append([k])
        last, design = len(targets) - 1, set(waves)
        kept = [next((k for k in g if k in (0, last)), next((k for k in g if targets[k] in design), g[0])) for g in groups]
        # (a target merged into an end node is moved with it, as the end's own wavelength is)
        moved = {targets[k] for g in (groups[0], groups[-1]) for k in g}
        nodes, targets = [nodes[k] for k in kept], [targets[k] for k in kept]
        # The end nodes sit END_MARGIN_NM outside their grid wavelength, so the band the reader rounds inward keeps it and
        # the band's ends stay inside the table in floating point too.
        nodes[0], nodes[-1] = nodes[0] - END_MARGIN_NM, nodes[-1] + END_MARGIN_NM
        return nodes, targets, moved

    # --- the text

    def text(self) -> str:
        t = self.table
        lines = [f"! Exported from an OS Optics Project: the {FORMAT_ID} subset the os_optics .seq reader reads.", "RDM", "LEN",
                 f"TITLE {_title(t.name)}", "DIM M"]
        value = None if t.aperture_value is None else _w(t.aperture_value)
        pupil = {"ENTRANCE_PUPIL_DIAMETER": "EPD", "OBJECT_NA": "NAO", "IMAGE_F_NUMBER": "FNO"}.get(t.aperture_kind or "")
        if pupil is not None:
            lines.append(f"{pupil} {value}")
        converted, air_waves = [], []
        for number, wave in enumerate(t.wavelengths_vacuum_nm, 1):
            air_um, exact = air_wavelength_um(wave, STANDARD_TEMPERATURE_C, STANDARD_PRESSURE_PA)
            air = air_um * NM_PER_UM
            if not exact:
                self.add(C.WAVELENGTH_AIR_ROUNDED, DEGRADED, f"the vacuum wavelength {_w(wave)} nm is written as {_w(air)} nm in air, "
                         "which converts back within rounding only", f"wavelength {number}", "wavelength_nm")
            converted.append(f"{_w(wave)} nm -> {_w(air)} nm")
            air_waves.append(_w(air))
        self.add(C.WAVELENGTH_AIR_CONVERTED, EXACT, "the Project's vacuum wavelengths are written as wavelengths in standard air "
                 f"(20 C, 101325 Pa, {t.air_model}), the format's convention: {'; '.join(converted)}", "wavelengths", "wavelength_nm")
        lines += _line("WL", air_waves)
        lines += _line("WTW", [_w(w) for w in t.wavelength_weights])
        lines.append(f"REF {t.primary_wavelength_index + 1}")
        lines.append("TEM 20")
        x_key, y_key = ("XOB", "YOB") if t.field_type == "height" else ("XAN", "YAN")
        lines += _line(x_key, [_w(x) for x, _ in t.fields])
        lines += _line(y_key, [_w(y) for _, y in t.fields])
        if t.field_weights:
            lines += _line("WTF", list(t.field_weights))
        lines += self.prv
        distance = OBJECT_AT_INFINITY if t.object_at_infinity or t.object_distance_mm is None else _w(t.object_distance_mm)
        lines.append(f"SO 0 {distance}")
        for s in t.surfaces:
            row = f"S {'0' if s.radius_mm is None else _w(s.radius_mm)} {_w(s.thickness_mm)}"
            if s.material is not None:
                row += f" '{self.glasses[s.material]}'"
            lines.append(row)
            lines.append(f'  SLB "{s.element}/{s.element_surface}"')
            if s.stop:
                lines.append("  STO")
            lines.append(f"  CIR {_w(s.clear_semi_diameter_mm)}")
            lines.append(f"  CIR EDG {_w(s.profile_radius_mm)}")
            if s.radius_mm is not None and (s.conic is not None or s.aspheric_mm):
                lines.append("  ASP" if s.aspheric_mm else "  CON")
            if s.conic is not None:
                lines.append(f"  K {_w(s.conic)}")
            for letter, value in zip(ASPHERE_LETTERS, s.aspheric_mm):
                lines.append(f"  {letter} {_w(value)}")
        lines += ["SI 0 0", "GO"]
        return NEWLINE.join(lines) + NEWLINE

    def write(self) -> str | None:
        self.check()
        if not any(e.status == REFUSED for e in self.entries):
            self.materials()
        if any(e.status == REFUSED for e in self.entries):
            return None
        return self.text()


def write_seq(table: SurfaceTable, *, glass: str = "name", identity: Any, document: Any) -> tuple[str | None, list[ExportEntry]]:
    """The ``codev-seq/1`` text of ``table`` (module docstring) and the writer's report entries; ``None`` when an entry is
    ``REFUSED``. ``identity(material)``: the catalog name of a catalog copy (``GlassName``), or why it has none (as for
    ``write_zmx``); ``document``: the Project (its materials)."""

    if glass not in GLASS_MODES:
        raise ValueError(f"glass must be one of {', '.join(GLASS_MODES)}")
    writer = _SeqWriter(table, glass, identity, document)
    return writer.write(), writer.entries


__all__ = ["FORMAT_ID", "write_seq"]
