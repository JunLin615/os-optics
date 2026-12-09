"""Write a ``SurfaceTable`` as a sequential Zemax-style ``.zmx`` text prescription (format ``zemax-zmx/1``, a subset).

The writer uses only the publicly documented structure of the text format, the same records the engine's ``.zmx`` reader
(``zmx.py``) reads, so every file it writes opens again with that reader. It states no compatibility with any vendor
program beyond that.

Records: ``MODE SEQ``, ``NAME``, ``UNIT MM``, one system aperture (``ENPD`` entrance pupil diameter, ``FNUM`` image-space
f-number, ``OBNA`` object-space NA, ``FLOA`` float by stop), ``ENVD`` (temperature in C, pressure in atm), ``GCAT`` (the
catalogues of the named glasses, first used first), ``FTYP`` with ``XFLN`` / ``YFLN`` (angles in degrees, or object
heights in mm), ``WAVM`` (air wavelengths in um at the system temperature and pressure, with weights) and ``PWAV``; then
``SURF 0`` (the object), one ``SURF`` per table surface (``COMM`` element/surface, ``STOP``, ``TYPE STANDARD`` or
``EVENASPH`` with ``PARM 1..8`` = the ``r^2 .. r^16`` coefficients, ``CURV``, ``CONI``, ``DISZ``, ``GLAS``, ``DIAM`` the
clear semi-diameter, ``MEMA`` the mechanical semi-diameter, ``CLAP`` on an aperture plate that is not the stop), and the
image surface.

Conversions, each checked against the reader so the read-back is exact:

* ``CURV`` is ``1 / radius`` written with the fewest significant digits (at least 28) whose reciprocal, rounded as the
  reader rounds it, is the table's radius.
* Wavelengths: ``l_air = l_vac / n_air(l_vac)`` with the Project's air model at its temperature and pressure, written in
  um with the fewest digits whose conversion back (``air_to_vacuum_nm``, quantized to 1e-6 nm) is the table's vacuum
  wavelength (``WAVELENGTH_AIR_ROUNDED`` when none up to 20 digits is).
* Glass: ``name`` (default) writes a catalog copy as its designation with its catalogue in ``GCAT``
  (``GLAS <designation> 0 0 <nd> <vd> ...``); the target looks the designation up in its own catalogue
  (``GLASS_CATALOG_NAME``). A material without catalog provenance, and every material under ``model``, is written as a
  model glass from its catalogue n_d / V_d (``MODEL_GLASS``, DEGRADED: the target approximates the dispersion from n_d and
  V_d, and this engine's reader reads a model glass as a constant index). A material of constant index has no model-glass
  form (``MODEL_GLASS_CONSTANT``, REFUSED).
"""

from __future__ import annotations

from decimal import Context, Decimal, Inexact, ROUND_HALF_EVEN, localcontext
from typing import Any, Callable

from .._vendor.shared_contracts.common.decimal_string import decimal_to_string
from .._vendor.shared_contracts.design_catalog.material_physics import STANDARD_PRESSURE_PA, air_index_exact
from .export_report import DEGRADED, EXACT, REFUSED, ExportCode as C, ExportEntry
from .ir import CONVERSION_DIGITS, NM_PER_UM, VACUUM_WAVELENGTH_QUANTUM_NM, air_to_vacuum_nm, reciprocal
from .surface_table import SurfaceTable, TableMaterial

FORMAT_ID = "zemax-zmx/1"
GLASS_MODES = ("name", "model")
#: Zemax ``EVENASPH`` holds the ``r^2 .. r^16`` coefficients (``PARM 1 .. 8``): the table's A4 .. A16.
MAX_EVENASPH_TERMS = 7
#: The most significant digits tried for a curvature or an air wavelength.
MAX_DIGITS = 40
_AIR = Context(prec=34, rounding=ROUND_HALF_EVEN)
NEWLINE = "\r\n"


def _w(value: Decimal) -> str:
    return decimal_to_string(value + 0)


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

    if pressure_pa == 0:
        return vacuum_nm / NM_PER_UM, True
    with localcontext(_AIR):
        air_nm = vacuum_nm / air_index_exact(vacuum_nm, temperature_c, pressure_pa)
    for digits in range(7, MAX_DIGITS + 1):
        candidate = Context(prec=digits, rounding=ROUND_HALF_EVEN).plus(air_nm / NM_PER_UM)
        if air_to_vacuum_nm(candidate * NM_PER_UM, temperature_c, pressure_pa).quantize(VACUUM_WAVELENGTH_QUANTUM_NM) == vacuum_nm:
            return candidate, True
    return Context(prec=MAX_DIGITS).plus(air_nm / NM_PER_UM), False


def pressure_atm(pressure_pa: Decimal) -> tuple[Decimal, bool]:
    context = Context(prec=CONVERSION_DIGITS, rounding=ROUND_HALF_EVEN)
    context.clear_flags()
    value = context.divide(pressure_pa, STANDARD_PRESSURE_PA)
    return value, not context.flags[Inexact]


class _Writer:
    def __init__(self, table: SurfaceTable, glass: str, identity: Callable[[str], Any] | None) -> None:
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
        for material in self.table.materials:
            self.glasses[material.material_id] = self.material(material)

    def material(self, material: TableMaterial) -> str:
        mid = material.material_id
        if material.dispersion_kind == "CONSTANT_INDEX":
            self.add(C.MODEL_GLASS_CONSTANT, REFUSED, "a constant (dispersionless) index has no model-glass form in a .zmx file; it is "
                     "not approximated", mid, "dispersion")
            return ""
        if material.nd is not None and material.vd is None:
            self.add(C.MODEL_GLASS_CONSTANT, REFUSED, f"the index is the same at the F and C lines (n_d {_w(material.nd)}): with no "
                     "dispersion V_d is undefined, so the material has no model-glass form in a .zmx file; it is not approximated",
                     mid, "dispersion")
            return ""
        if material.nd is None or material.vd is None:
            self.add(C.MATERIAL_UNREPRESENTABLE, REFUSED, "the material's band does not hold the d, F and C lines: it has no n_d / V_d "
                     "for the file's glass record (a catalog designation is written with them)", mid, "valid_band_nm")
            return ""
        nd, vd = _w(material.nd), _w(material.vd)
        record = self.identity(material) if self.glass == "name" and material.catalog_material_id else None
        if record is not None:
            designation, tag = record
            if tag not in self.catalogues:
                self.catalogues.append(tag)
            self.add(C.GLASS_CATALOG_NAME, EXACT, f"written as {tag} {designation}: the Project's material is the public catalog's "
                     f"copy of that glass ({material.catalog_material_id}, catalog {material.catalog_version}, source edition "
                     f"{material.source_edition}); the target supplies its dispersion from its own {tag} catalogue "
                     f"(n_d {nd}, V_d {vd} here)", mid, "material_id")
            return f"{designation} 0 0 {nd} {vd} 0 0 0 0 0 0"
        why = ("the glass mode is 'model'" if self.glass == "model" else
               "the material is not a public catalog copy" if not material.catalog_material_id else
               f"the catalog here does not publish {material.catalog_material_id} with the Project's data")
        self.add(C.MODEL_GLASS, DEGRADED, f"written as a model glass n_d {nd}, V_d {vd} ({why}): the target approximates the "
                 "dispersion from n_d and V_d, and this engine's .zmx reader reads a model glass as a constant index", mid, "dispersion")
        return f"___BLANK 1 0 {nd} {vd} 0 0 0 0 0 0"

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
        for number, s in enumerate(t.surfaces, 1):
            emit(f"SURF {number}")
            emit(f"  COMM {s.element}/{s.element_surface}")
            if s.stop:
                emit("  STOP")
            asphere = s.r2 is not None or bool(s.aspheric_mm)
            emit(f"  TYPE {'EVENASPH' if asphere else 'STANDARD'}")
            emit(f"  CURV {curvature_text(s.radius_mm) if s.radius_mm is not None else '0.0'} 0 0 0 0 \"\"")
            if asphere:
                terms = [s.r2 or Decimal(0), *s.aspheric_mm]
                for index, value in enumerate(terms, 1):
                    emit(f"  PARM {index} {_w(value)}")
            if s.conic is not None:
                emit(f"  CONI {_w(s.conic)}")
            emit(f"  DISZ {'INFINITY' if s.thickness_mm is None else _w(s.thickness_mm)}")
            if s.material is not None:
                emit(f"  GLAS {self.glasses[s.material]}")
            emit(f'  DIAM {_w(s.clear_semi_diameter_mm)} 1 0 0 1 ""')
            emit(f"  MEMA {_w(s.mechanical_semi_diameter_mm)} 1")
            if s.kind == "APERTURE" and not s.stop:
                emit(f"  CLAP 0 {_w(s.clear_semi_diameter_mm)} 0")
        emit(f"SURF {len(t.surfaces) + 1}")
        emit("  TYPE STANDARD")
        emit('  CURV 0.0 0 0 0 0 ""')
        emit("  DISZ 0")
        if t.image_semi_diameter_mm is not None:
            emit(f'  DIAM {_w(t.image_semi_diameter_mm)} 1 0 0 1 ""')
        else:
            emit('  DIAM 0 0 0 0 1 ""')

    def check(self) -> None:
        t = self.table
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
        else:
            self.add(C.FIELD_WEIGHTS_UNKNOWN, DEGRADED, "the Project carries no field weights: the file states none, so the target "
                     "applies its default (equal weights)", "fields", "weights")
        if t.image_observation is None:
            self.add(C.IMAGE_NOT_STATED, DEGRADED, "the Project has no image plane: the file places the image at infinity "
                     "(DISZ INFINITY after the last surface), as for an afocal system", "observations")
        for s in t.surfaces:
            if len(s.aspheric_mm) > MAX_EVENASPH_TERMS:
                self.add(C.SURFACE_TYPE_UNREPRESENTABLE, REFUSED, f"the surface has {len(s.aspheric_mm)} aspheric terms (A4 .. "
                         f"A{2 + 2 * len(s.aspheric_mm)}); EVENASPH holds A4 .. A16", s.where, "aspheric_coefficients")
        if any(s.kind == "REFRACTIVE" for s in t.surfaces):
            self.add(C.EDGE_AS_OPAQUE_RIM, DEGRADED, "the native elements block light between each clear aperture and the glass "
                     "outline; the file states the clear (DIAM) and mechanical (MEMA) semi-diameters, which a sequential program "
                     "need not apply as apertures", "surfaces", "clear_radius_mm")

    def write(self) -> str | None:
        self.check()
        self.materials()
        if any(e.status == REFUSED for e in self.entries):
            return None
        self.header()
        self.surfaces()
        return NEWLINE.join(self.lines) + NEWLINE


def write_zmx(table: SurfaceTable, *, glass: str = "name",
              identity: Callable[[TableMaterial], tuple[str, str] | None] | None = None) -> tuple[str | None, list[ExportEntry]]:
    """The ``.zmx`` text of ``table`` (module docstring) and the writer's report entries; ``None`` when an entry is
    ``REFUSED``. ``identity(material) -> (designation, catalogue tag)`` names a catalog copy (``None``: the catalog
    here does not publish it with the Project's data)."""

    if glass not in GLASS_MODES:
        raise ValueError(f"glass must be one of {', '.join(GLASS_MODES)}")
    writer = _Writer(table, glass, identity or (lambda _material: None))
    return writer.write(), writer.entries


__all__ = ["FORMAT_ID", "GLASS_MODES", "air_wavelength_um", "curvature_text", "write_zmx"]
