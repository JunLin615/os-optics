"""Write a ``SurfaceTable`` as a sequential Zemax-style ``.zmx`` text prescription (format ``zemax-zmx/1``, a subset).

The writer uses only the publicly documented structure of the text format, the same records the engine's ``.zmx`` reader
(``zmx.py``) reads, so every file it writes opens again with that reader. It states no compatibility with any vendor
program beyond that.

Records: ``MODE SEQ``, ``NAME``, ``UNIT MM``, one system aperture (``ENPD`` entrance pupil diameter, ``FNUM`` image-space
f-number, ``OBNA`` object-space NA, ``FLOA`` float by stop), ``ENVD`` (temperature in C, pressure in atm), ``GCAT`` (the
catalogues of the named glasses, first used first), ``FTYP`` with ``XFLN`` / ``YFLN`` (angles in degrees, or object
heights in mm), ``WAVM`` (air wavelengths in um at the system temperature and pressure, with weights) and ``PWAV``; then
``SURF 0`` (the object), one ``SURF`` per table surface (``COMM`` element/surface, ``STOP``, ``TYPE STANDARD`` or
``EVENASPH`` with ``PARM 1..8`` = the ``r^2 .. r^16`` coefficients, ``XASPHERE`` with ``XDAT`` through ``r^20`` or, with a
diffractive phase, ``BINARY_2`` with ``PARM 0`` the order, ``PARM 1..8`` the profile and ``XDAT`` the phase's radians,
``CURV``, ``CONI``, ``DISZ``, ``GLAS``, ``DIAM`` and ``CLAP`` the clear semi-diameter, ``OEMA`` the radial chip zone,
``MEMA`` the mechanical semi-diameter), and the
image surface.

Conversions, each checked against the reader so the read-back is exact:

* ``CURV`` is ``1 / radius`` written with the fewest significant digits (at least 28) whose reciprocal, rounded as the
  reader rounds it, is the table's radius.
* Wavelengths: ``l_air = l_vac / n_air(l_vac)`` with the Project's air model at its temperature and pressure, written in
  um with the fewest digits whose conversion back (``air_to_vacuum_nm``, quantized to 1e-6 nm) is the table's vacuum
  wavelength (``WAVELENGTH_AIR_ROUNDED`` when none up to 20 digits is).
* Glass: ``name`` (default) writes a catalog copy as its designation with its catalogue in ``GCAT``
  (``GLAS <designation> 0 0 <nd> <vd> ...``); the target looks the designation up in its own catalogue
  (``GLASS_CATALOG_NAME``). A designation is written only when no other record of the listed catalogues answers to it
  and both it and its catalogue tag are single tokens; otherwise the glass is a model glass that says why. A material without catalog provenance, and every material under ``model``, is written as a
  model glass from its catalogue n_d / V_d (``MODEL_GLASS``, DEGRADED: the target approximates the dispersion from n_d and
  V_d, and this engine's reader reads a model glass as a constant index). A material of constant index has no model-glass
  form (``MODEL_GLASS_CONSTANT``, REFUSED).
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Context, Decimal, Inexact, InvalidOperation, ROUND_HALF_EVEN, localcontext
from typing import Callable

from .._vendor.shared_contracts.design_catalog.material_physics import STANDARD_PRESSURE_PA, air_index_exact
from .._vendor.shared_contracts.design_catalog.optical_catalog import MAX_ASPHERIC_TERMS
from .export_report import DEGRADED, EXACT, REFUSED, ExportCode as C, ExportEntry
from .glass import _Catalog
from .ir import CONVERSION_DIGITS, NM_PER_UM, VACUUM_WAVELENGTH_QUANTUM_NM, air_to_vacuum_nm, reciprocal
from .surface_table import SurfaceTable, TableMaterial, TableSurface
from .zmx import BINARY_2, MAX_EVENASPH_TERMS

FORMAT_ID = "zemax-zmx/1"
GLASS_MODES = ("name", "model")
#: The most significant digits tried for a curvature or an air wavelength.
MAX_DIGITS = 40
_AIR = Context(prec=34, rounding=ROUND_HALF_EVEN)
NEWLINE = "\r\n"


def _w(value: Decimal) -> str:
    """The decimal in fixed-point notation with every digit kept (no context rounding; ``-0`` is written ``0``)."""
    if not value:
        return "0"
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


@dataclass(frozen=True)
class GlassName:
    """How a catalog copy is named in the file: its ``designation`` in catalogue ``tag``, and for every catalogue tag of
    the catalog the published records that answer to that designation (``holders``), so the writer can prove the name
    resolves to this glass under the file's ``GCAT`` list. With a pinned AGF selection the final name must also pass
    the import resolver, including explicit substitutions."""

    designation: str
    tag: str
    material_id: str
    holders: dict[str, frozenset[str]]
    pinned: _Catalog | None = None


def curvature_text(radius: Decimal) -> str:
    """``1 / radius`` with the fewest significant digits (from ``CONVERSION_DIGITS``) whose reciprocal, rounded as the reader
    rounds it, is ``radius``."""

    for digits in range(CONVERSION_DIGITS, MAX_DIGITS + 1):
        context = Context(prec=digits, rounding=ROUND_HALF_EVEN)
        curvature = context.divide(Decimal(1), radius)
        if reciprocal(curvature)[0] == radius:
            return _w(curvature)
    return _w(Context(prec=MAX_DIGITS).divide(Decimal(1), radius))


def air_wavelength_um(vacuum_nm: Decimal, temperature_c: Decimal, pressure_pa: Decimal) -> tuple[Decimal, bool]:
    """The air wavelength (um) the reader converts back to ``vacuum_nm`` exactly, and whether one was found."""

    def on_quantum(value: Decimal) -> bool:  # a value too large for the quantum's digits is not on it
        try:
            return value.quantize(VACUUM_WAVELENGTH_QUANTUM_NM) == vacuum_nm
        except InvalidOperation:
            return False

    if pressure_pa == 0:  # vacuum: the wavelength is written as it is, and the reader quantizes it as any other
        return vacuum_nm / NM_PER_UM, on_quantum(vacuum_nm)
    with localcontext(_AIR):
        air_nm = vacuum_nm / air_index_exact(vacuum_nm, temperature_c, pressure_pa)
    for digits in range(7, MAX_DIGITS + 1):
        candidate = Context(prec=digits, rounding=ROUND_HALF_EVEN).plus(air_nm / NM_PER_UM)
        if on_quantum(air_to_vacuum_nm(candidate * NM_PER_UM, temperature_c, pressure_pa)):
            return candidate, True
    return Context(prec=MAX_DIGITS).plus(air_nm / NM_PER_UM), False


def pressure_atm(pressure_pa: Decimal) -> tuple[Decimal, bool]:
    context = Context(prec=CONVERSION_DIGITS, rounding=ROUND_HALF_EVEN)
    context.clear_flags()
    value = context.divide(pressure_pa, STANDARD_PRESSURE_PA)
    return value, not context.flags[Inexact]


#: Material data no catalogue name carries.
_UNNAMED_LOSSES = ("scattering_coefficient_per_mm", "anisotropy_g")


class _Writer:
    def __init__(self, table: SurfaceTable, glass: str, identity: Callable[[TableMaterial], GlassName | str | None]) -> None:
        self.table = table
        self.glass = glass
        self.identity = identity
        self.entries: list[ExportEntry] = []
        self.lines: list[str] = []
        self.glasses: dict[str, str] = {}  # material id -> GLAS record arguments
        self.catalogues: list[str] = []

    def add(self, code: C, status: str, detail: str, where: str | None = None, field: str | None = None) -> None:
        self.entries.append(ExportEntry(code, status, detail, where, field))

    def materials(self) -> None:
        named: dict[str, GlassName] = {}
        reasons: dict[str, str] = {}
        valid = [m for m in self.table.materials if self.representable(m)]
        for material in valid:
            if self.glass == "model":
                reasons[material.material_id] = "the glass mode is 'model'"
                continue
            if not material.catalog_material_id:
                reasons[material.material_id] = "the material is not a public catalog copy"
                continue
            found = self.identity(material)
            if isinstance(found, GlassName):
                named[material.material_id] = found
            else:
                reasons[material.material_id] = found or f"the catalog here does not publish {material.catalog_material_id} with the Project's data"
        # The target resolves a designation through the GCAT catalogues: a name another listed catalogue also holds may
        # open that catalogue's glass. Such a glass is written as a model glass; the remaining names are then unique.
        while True:
            tags = list(dict.fromkeys(n.tag for n in named.values()))
            clashes = {mid: sorted({other for tag in tags for other in n.holders.get(tag, ())} - {n.material_id})
                       for mid, n in named.items()}
            clashes = {mid: others for mid, others in clashes.items() if others}
            if not clashes:
                break
            for mid, others in clashes.items():
                n = named.pop(mid)
                reasons[mid] = (f"its designation {n.designation} also names {', '.join(others)} in a catalogue the file lists "
                                f"(GCAT {' '.join(tags)}), so the name would not single it out")
        self.catalogues = list(dict.fromkeys(n.tag for n in named.values()))
        for material in valid:
            mid = material.material_id
            values = material.agf_constants if mid in named and material.agf_constants else (material.nd, material.vd)
            nd, vd = map(_w, values)
            if mid in named:
                n = named[mid]
                if n.pinned:
                    conflict = n.pinned.agf_name_conflict(n.designation, n.material_id, order=tuple(self.catalogues))
                    if conflict:
                        self.add(C.MATERIAL_UNREPRESENTABLE, REFUSED, conflict, mid, "material_id")
                        continue
                self.add(C.GLASS_CATALOG_NAME, EXACT, f"written as {n.tag} {n.designation}: the Project's material is the "
                         f"catalog's copy of that glass ({material.catalog_material_id}, catalog {material.catalog_version}, source "
                         f"edition {material.source_edition}), and no other record of the listed catalogues answers to the name; "
                         f"the target supplies its dispersion from its own {n.tag} catalogue (n_d {nd}, V_d {vd} here)",
                         mid, "material_id")
                self.glasses[mid] = f"{n.designation} 0 0 {nd} {vd} 0 0 0 0 0 0"
            else:
                self.add(C.MODEL_GLASS, DEGRADED, f"written as a model glass n_d {nd}, V_d {vd} ({reasons[mid]}): the target "
                         "approximates the dispersion from n_d and V_d, and this engine's .zmx reader reads a model glass as a "
                         "constant index", mid, "dispersion")
                self.glasses[mid] = f"___BLANK 1 0 {nd} {vd} 0 0 0 0 0 0"
            # A catalogue name carries the glass's own absorption and thermal data (the copy is identical in them); no
            # catalogue holds a Project's scattering, and a model glass holds none of them.
            lost = [f for f in material.loss_fields if mid not in named or f in _UNNAMED_LOSSES]
            if lost:
                self.add(C.MATERIAL_DETAIL_NOT_EXPORTED, DEGRADED, f"the material states {', '.join(lost)}, which the file's glass record "
                         "does not hold: the target traces it without them (transmitted power and, for thermo-optic data, the index "
                         "away from 20 C may differ)", mid, lost[0])

    def representable(self, material: TableMaterial) -> bool:
        mid = material.material_id
        if material.dispersion_kind == "CONSTANT_INDEX":
            self.add(C.MODEL_GLASS_CONSTANT, REFUSED, "a constant (dispersionless) index has no model-glass form in a .zmx file; it is "
                     "not approximated", mid, "dispersion")
            return False
        if material.nd is not None and material.vd is None and material.dispersionless:
            self.add(C.MODEL_GLASS_CONSTANT, REFUSED, f"the index is the same at the F and C lines (n_d {_w(material.nd)}): with no "
                     "dispersion V_d is undefined, so the material has no model-glass form in a .zmx file; it is not approximated",
                     mid, "dispersion")
            return False
        if material.nd is None or material.vd is None:
            self.add(C.MATERIAL_UNREPRESENTABLE, REFUSED, "the material's band does not hold the d, F and C lines: it has no n_d / V_d "
                     "for the file's glass record (a catalog designation is written with them)", mid, "valid_band_nm")
            return False
        return True

    def header(self) -> None:
        t = self.table
        emit = self.lines.append
        emit("MODE SEQ")
        emit(f"NAME {t.name or 'Exported from an OS Optics Project'}")
        emit("UNIT MM X W X CM MR CPMM")
        value = None if t.aperture_value is None else _w(t.aperture_value)
        if t.aperture_kind == "ENTRANCE_PUPIL_DIAMETER":
            emit(f"ENPD {value}")
        elif t.aperture_kind == "IMAGE_F_NUMBER":
            emit(f"FNUM {value} 0")
        elif t.aperture_kind == "OBJECT_NA":
            emit(f"OBNA {value} 0")
        elif t.aperture_kind == "FLOAT_BY_STOP":
            emit("FLOA")
        atm, exact = pressure_atm(t.pressure_pa)
        if not exact:
            self.add(C.ENVIRONMENT_ROUNDED, DEGRADED, f"the pressure {_w(t.pressure_pa)} Pa is written as {_w(atm)} atm, rounded to "
                     f"{CONVERSION_DIGITS} digits", "environment", "pressure_pa")
        emit(f"ENVD {_w(t.temperature_c)} {_w(atm)} 0")
        if self.catalogues:
            emit("GCAT " + " ".join(self.catalogues))
        fields = t.fields
        emit(f"FTYP {1 if t.field_type == 'height' else 0} 0 {len(fields)} {len(t.wavelengths_vacuum_nm)} 0 0 0")
        emit("XFLN " + " ".join(_w(x) for x, _ in fields))
        emit("YFLN " + " ".join(_w(y) for _, y in fields))
        if t.field_weights:
            emit("FWGN " + " ".join(t.field_weights))
        converted = []
        for number, (wave, weight) in enumerate(zip(t.wavelengths_vacuum_nm, t.wavelength_weights, strict=True), 1):
            air, exact = air_wavelength_um(wave, t.temperature_c, t.pressure_pa)
            if not exact:
                self.add(C.WAVELENGTH_AIR_ROUNDED, DEGRADED, f"the vacuum wavelength {_w(wave)} nm is written as {_w(air)} um in air, "
                         "which converts back within rounding only", f"wavelength {number}", "wavelength_nm")
            converted.append(f"{_w(wave)} nm -> {_w(air)} um")
            emit(f"WAVM {number} {_w(air)} {_w(weight)}")
        emit(f"PWAV {t.primary_wavelength_index + 1}")
        air = "vacuum (zero pressure): unchanged" if t.pressure_pa == 0 else (
            f"air of {t.air_model} at {_w(t.temperature_c)} C and {_w(t.pressure_pa)} Pa")
        self.add(C.WAVELENGTH_AIR_CONVERTED, EXACT, f"the Project's vacuum wavelengths are written as wavelengths in {air}, the "
                 f"format's convention: {'; '.join(converted)}", "wavelengths", "wavelength_nm")

    def surfaces(self) -> None:
        t = self.table
        emit = self.lines.append
        emit("SURF 0")
        emit("  TYPE STANDARD")
        emit('  CURV 0.0 0 0 0 0 ""')
        emit(f"  DISZ {'INFINITY' if t.object_at_infinity or t.object_distance_mm is None else _w(t.object_distance_mm)}")
        emit('  DIAM 0 0 0 0 1 ""')
        # A placed mirror train can start downstream of the design datum. Preserve the
        # datum so the reader reconstructs the incoming probes in the same frame.
        datum = bool(t.source_poses and t.origin_z_mm)
        if datum:
            emit("SURF 1")
            emit("  TYPE STANDARD")
            emit("  CURV 0")
            emit(f"  DISZ {_w(t.origin_z_mm)}")
            emit(f"  DIAM {_w(t.surfaces[0].clear_semi_diameter_mm)} 0")
        for number, s in enumerate(t.surfaces, 1 + datum):
            emit(f"SURF {number}")
            emit(f"  COMM {s.element}/{s.element_surface}")
            if s.stop:
                emit("  STOP")
            asphere = s.r2 is not None or bool(s.aspheric_mm)
            extended = bool(s.odd_aspheric_mm) or len(s.aspheric_mm) > MAX_EVENASPH_TERMS
            phase = s.diffractive
            kind = "XOSPHERE" if s.odd_aspheric_mm else "XASPHERE" if extended else "EVENASPH" if asphere else "STANDARD"
            emit(f"  TYPE {BINARY_2 if phase is not None else kind}")
            radius = s.radius_mm
            if s.pose and s.pose["quaternion_wxyz"][2] and radius is not None:
                radius = radius.copy_negate()
            emit(f"  CURV {curvature_text(radius) if radius is not None else '0.0'} 0 0 0 0 \"\"")
            if phase is not None:
                emit(f"  PARM 0 {phase.order}")
            if asphere or s.odd_aspheric_mm:
                terms = [s.r2 or Decimal(0), *s.aspheric_mm]
                if s.odd_aspheric_mm:
                    mixed = [Decimal(0)] * max(2 * len(terms), 1 + 2 * len(s.odd_aspheric_mm))
                    mixed[1:2 * len(terms):2] = terms
                    mixed[2:2 + 2 * len(s.odd_aspheric_mm):2] = s.odd_aspheric_mm
                    terms = mixed
                if extended:
                    # A 1 mm normalization radius leaves all physical coefficients numerically unchanged.
                    for index, value in enumerate([Decimal(len(terms)), Decimal(1), *terms], 1):
                        emit(f'  XDAT {index} {_w(value)} 0 0 1 0 0 ""')
                else:
                    for index, value in enumerate(terms, 1):
                        emit(f"  PARM {index} {_w(value)}")
            if phase is not None:
                values = [Decimal(len(phase.coefficients_rad)), phase.normalization_radius_mm, *phase.coefficients_rad]
                for index, value in enumerate(values, 1):
                    emit(f'  XDAT {index} {_w(value)} 0 0 1 0 0 ""')
            if s.conic is not None:
                emit(f"  CONI {_w(s.conic)}")
            emit(f"  DISZ {'INFINITY' if s.thickness_mm is None else _w(s.thickness_mm)}")
            if s.kind == "REFLECTIVE":
                emit("  GLAS MIRROR")
            elif s.material is not None:
                emit(f"  GLAS {self.glasses[s.material]}")
            emit(f'  DIAM {_w(s.clear_semi_diameter_mm)} 1 0 0 1 ""')
            if s.kind == "REFRACTIVE" and s.mechanical_semi_diameter_mm > s.clear_semi_diameter_mm:
                # State zero explicitly when the land starts at the clear aperture.
                zone = s.profile_radius_mm - s.clear_semi_diameter_mm
                emit(f'  OEMA {_w(zone)} 0 0 0 1 ""')
            emit(f"  MEMA {_w(s.mechanical_semi_diameter_mm)} 1")
            inner = s.holes[0]["radius_mm"] if s.holes else "0"
            emit(f"  CLAP {inner} {_w(s.clear_semi_diameter_mm)} 0")
        emit(f"SURF {len(t.surfaces) + 1 + datum}")
        emit("  TYPE STANDARD")
        emit('  CURV 0.0 0 0 0 0 ""')
        emit("  DISZ 0")
        semi = Decimal(str(t.image_aperture["radius_mm"])) if t.image_aperture else t.image_semi_diameter_mm
        if semi is not None:
            emit(f'  DIAM {_w(semi)} 1 0 0 1 ""')
        else:
            emit('  DIAM 0 0 0 0 1 ""')

    def check(self) -> None:
        t = self.table
        if t.source_poses:
            self.check_train()
        if t.aperture_kind is None:
            self.add(C.APERTURE_UNDEFINED, REFUSED, "a .zmx file states its system aperture (ENPD, FNUM, OBNA or FLOA); declare the "
                     "Project's system_aperture", "system_aperture")
        if t.stop_index is None:
            self.add(C.STOP_UNDETERMINED, REFUSED, "a .zmx file marks one stop surface; the table has none", "system_aperture")
        if not t.wavelengths_vacuum_nm or t.primary_wavelength_index is None:
            self.add(C.WAVELENGTHS_UNDETERMINED, REFUSED, "a .zmx file states at least one wavelength and a primary one", "wavelengths")
        if t.field_type is None:
            self.add(C.FIELDS_UNDETERMINED, REFUSED, "a .zmx file states the object conjugate and its fields; the Project's are not "
                     "known (declare a system aperture and field sources)", "fields")
        elif not t.field_weights:
            self.add(C.FIELD_WEIGHTS_UNKNOWN, DEGRADED, "the Project carries no field weights: the file states none, so the target "
                     "applies its default (equal weights)", "fields", "weights")
        if t.image_observation is None:
            self.add(C.IMAGE_NOT_STATED, DEGRADED, "the Project has no image plane: the file places the image at infinity "
                     "(DISZ INFINITY after the last surface), as for an afocal system", "observations")
        for s in t.surfaces:
            if len(s.odd_aspheric_mm) > MAX_ASPHERIC_TERMS:
                self.add(C.SURFACE_TYPE_UNREPRESENTABLE, REFUSED, f"the surface reaches A{1 + 2 * len(s.odd_aspheric_mm)}. "
                         f"Odd powers end at A{1 + 2 * MAX_ASPHERIC_TERMS}.", s.where, "odd_aspheric_coefficients")
            if len(s.aspheric_mm) > MAX_ASPHERIC_TERMS:
                self.add(C.SURFACE_TYPE_UNREPRESENTABLE, REFUSED, f"the surface reaches A{2 + 2 * len(s.aspheric_mm)}. "
                         f"The native XASPHERE subset holds through A{2 + 2 * MAX_ASPHERIC_TERMS}.", s.where, "aspheric_coefficients")
            if s.diffractive is not None:
                if s.odd_aspheric_mm:
                    self.add(C.SURFACE_TYPE_UNREPRESENTABLE, REFUSED, "BINARY_2 cannot encode odd powers",
                             s.where, "odd_aspheric_coefficients")
                self.phase(s)
            if not 0 < s.clear_semi_diameter_mm <= s.profile_radius_mm <= s.mechanical_semi_diameter_mm:
                self.add(C.APERTURE_UNREPRESENTABLE, REFUSED, "require 0 < clear radius <= profile radius <= mechanical radius",
                         s.where, "profile_semi_diameter_mm")
        if any(s.kind == "REFRACTIVE" for s in t.surfaces):
            self.add(C.EDGE_AS_OPAQUE_RIM, DEGRADED, "the native elements block light between each clear aperture and the glass "
                     "outline. The file states the clear aperture (DIAM and CLAP), profile extension (OEMA) and Project "
                     "outline (MEMA). It cannot recover source lands omitted during import or specify the rim's physical "
                     "interaction outside the clear aperture.", "surfaces", "clear_radius_mm")

    def check_train(self) -> None:
        """A centred, axial mirror train in air, without coordinate breaks."""
        t = self.table
        if not t.object_at_infinity:
            self.add(C.REFLECTION_UNSUPPORTED, REFUSED, "the mirror writer needs an object at infinity",
                     "object", "distance_mm")
        for i, s in enumerate(t.surfaces):
            q = [0, 0, 1, 0] if i % 2 == 0 else [1, 0, 0, 0]
            if s.kind != "REFLECTIVE" or s.material or s.diffractive or s.r2 or s.aspheric_mm or s.odd_aspheric_mm:
                self.add(C.REFLECTION_UNSUPPORTED, REFUSED, "only single-face conic mirrors in air can be reversed",
                         s.where, "kind")
            if not s.pose or s.pose["quaternion_wxyz"] != q or any(map(Decimal, s.pose["position_mm"][:2])):
                self.add(C.NON_COAXIAL_POSE, REFUSED, "this reflection requires a coordinate break", s.where, "pose")
            if s.holes and (len(s.holes) != 1 or not s.holes[0].get("radius_mm")
                            or any(map(Decimal, s.holes[0]["center_mm"]))):
                self.add(C.APERTURE_UNREPRESENTABLE, REFUSED, "CLAP requires a single centred circular hole", s.where, "holes")
        if t.image_aperture and t.image_aperture.get("shape") != "circle":
            self.add(C.APERTURE_UNREPRESENTABLE, REFUSED, "the image aperture must be circular", t.image_observation, "aperture")

    def phase(self, s: TableSurface) -> None:
        """What a ``BINARY_2`` surface does not hold of a diffractive one."""

        if s.r2 is not None or len(s.aspheric_mm) > MAX_EVENASPH_TERMS:
            held = "an r^2 term" if s.r2 is not None else f"terms to A{2 + 2 * len(s.aspheric_mm)}"
            self.add(C.SURFACE_TYPE_UNREPRESENTABLE, REFUSED, f"the surface has a diffractive phase and {held} in its profile. "
                     f"{BINARY_2} is read with A4 to A{2 + 2 * MAX_EVENASPH_TERMS}", s.where, "aspheric_coefficients")
        stated = s.diffractive.efficiency_text
        if stated is not None:
            self.add(C.DIFFRACTIVE_RELIEF_NOT_EXPORTED, DEGRADED, f"the Project states {stated}, and {BINARY_2} holds the phase and its "
                     "order only: the target traces the same rays and does not know how much light the order carries. A Project "
                     "opened from the file only bounds the transmitted power until its relief is stated again", s.where, "diffractive")

    def write(self) -> str | None:
        self.check()
        self.materials()
        if any(e.status == REFUSED for e in self.entries):
            return None
        self.header()
        self.surfaces()
        return NEWLINE.join(self.lines) + NEWLINE


def write_zmx(table: SurfaceTable, *, glass: str = "name",
              identity: Callable[[TableMaterial], GlassName | str | None] | None = None) -> tuple[str | None, list[ExportEntry]]:
    """The ``.zmx`` text of ``table`` (module docstring) and the writer's report entries; ``None`` when an entry is
    ``REFUSED``. ``identity(material)`` names a catalog copy (``GlassName``), or says why it is not named (a reason, or
    ``None``: the catalog here does not publish it with the Project's data); it is called only under ``glass="name"``."""

    if glass not in GLASS_MODES:
        raise ValueError(f"glass must be one of {', '.join(GLASS_MODES)}")
    writer = _Writer(table, glass, identity or (lambda _material: None))
    return writer.write(), writer.entries


__all__ = ["FORMAT_ID", "GLASS_MODES", "GlassName", "air_wavelength_um", "curvature_text", "write_zmx"]
