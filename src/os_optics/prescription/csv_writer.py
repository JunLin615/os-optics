"""Write a ``SurfaceTable`` as the engine's own CSV surface table (format ``csv-surface-table/1``, ``csv_table.py``).

The file states what the format reads (``csv_table.py`` module docstring) and nothing else, so every file this writer
returns opens again with ``read_csv_surface_table`` and the import:

* directives: ``format``, ``units = mm``, ``wavelengths_in = VACUUM``, the environment (``temperature_c``,
  ``pressure_pa``) and, when every element states the same one, the models' wavelength band (``wavelength_min_nm`` /
  ``wavelength_max_nm``, vacuum nm);
* ``[surfaces]``: ``OBJ`` (the object distance, ``inf``, or blank when the table states none), one row per table
  surface in encounter order (``radius`` blank for a plane, the signed ``thickness`` to the next surface, ``material``,
  ``semi_diameter`` the clear semi-diameter, ``mech_semi_diameter`` the surface's edge, ``conic``, ``a4`` .. ``a20``, an
  ``r^2`` term as the rotationally symmetric ``XY_POLY`` it was imported as, a diffractive phase as ``DIFFRACTIVE`` with its
  order and relief, ``stop``, ``coating``, and
  ``element/surface`` in ``comment``), then ``IMA``; the last thickness places the image (``inf`` with no image plane);
* ``[materials]``: each material the file defines itself, exactly: a three-term Sellmeier law, source table, Cauchy model glass or constant index, on
  vacuum wavelengths or (``index_reference AIR``) on the glass catalogues' standard air, with its band and bulk
  absorption (``MATERIAL_DEFINED_IN_FILE``);
* ``[coatings]``: each coating the file defines itself, as the tabulated rows the reader rebuilds it from
  (``COATING_DEFINED_IN_FILE``).

Glass: ``name`` (default) writes a public catalog copy as ``ID:<stable id>`` (``GLASS_CATALOG_NAME``), which the
reader resolves to that record alone; any other material, and every material under ``model``, is defined in
``[materials]`` when that law reproduces it exactly (the writer reads its own row back with the reader to prove it), and
is refused otherwise (``MATERIAL_UNREPRESENTABLE``: a power series, a tabulated or temperature law, a Sellmeier law of
another number of terms). Spectral bulk loss, thermo-optic data and scattering have no column
(``MATERIAL_DETAIL_NOT_EXPORTED``). A coating is written by its published id when the catalog publishes it unchanged
(``COATING_CATALOG_NAME``), else defined in ``[coatings]`` when the reader rebuilds it exactly, else the surface is bare
(``COATING_NOT_EXPORTED``).

The format holds no field points, spectrum or system aperture: ``FIELDS_NOT_EXPORTED``, ``WAVELENGTHS_NOT_EXPORTED`` and
``SYSTEM_APERTURE_NOT_EXPORTED`` (DEGRADED) say what a Project reopened from the file has instead. The reader reads
positive spacings only (``SPACING_UNREPRESENTABLE``), and a surface with air on both sides only as the stop.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from .._vendor.shared_contracts.design_catalog.material_physics import STANDARD_REFERENCE_AIR
from .csv_table import (
    ASPHERIC_COLUMNS,
    FORMAT_ID,
    MATERIAL_COLUMNS,
    SOURCE_COLUMNS,
    MIRROR_NAMES,
    NAME_MAX,
    PHASE_COLUMNS,
    PUBLIC_TEXT_PATTERN,
    TEXT_MAX,
    VACUUM_NAME,
    _coatings,
    _materials,
    _Reader,
)
from .export_report import DEGRADED, EXACT, REFUSED, ExportCode as C, ExportEntry
from .glass import _inline_material, inline_coating
from .surface_table import SurfaceTable, TableMaterial, TablePhase
from .zmx_writer import GLASS_MODES, _w

#: The even-asphere columns: ``a4`` .. ``a20``.
MAX_ASPHERE_TERMS = len(ASPHERIC_COLUMNS)
NEWLINE = "\n"
#: Material data the format has no column for.
_NO_COLUMN = ("bulk_loss", "thermo_optic", "scattering_coefficient_per_mm", "anisotropy_g")
_COATING_HEADER = ("name", "wavelength_nm", "aoi_deg", "reflectance", "transmittance", "reflectance_s", "reflectance_p",
                   "transmittance_s", "transmittance_p", "reflection_phase_s", "reflection_phase_p", "transmission_phase_s",
                   "transmission_phase_p", "kind", "min_aoi_deg", "max_aoi_deg", "aoi_reference", "status", "display_name", "basis")
_POLARIZED = ("reflectance_s", "reflectance_p", "transmittance_s", "transmittance_p")
_PHASES = {"reflection_s_rad": "reflection_phase_s", "reflection_p_rad": "reflection_phase_p",
           "transmission_s_rad": "transmission_phase_s", "transmission_p_rad": "transmission_phase_p"}


def _cell(value: str) -> str:
    """A CSV cell: quoted when it holds a comma, a quote or surrounding spaces (``""`` writes a quote)."""

    if any(ch in value for ch in ',"') or value != value.strip():
        return '"' + value.replace('"', '""') + '"'
    return value


def _row(cells) -> str:
    return ",".join(_cell(c) for c in cells)


def _text(value: str | None, limit: int) -> str:
    """A display name or basis the format holds (printable ASCII within its limit), else blank."""

    return value if value and PUBLIC_TEXT_PATTERN.match(value) and len(value) <= limit else ""


def _holds_relief(phase: TablePhase) -> bool:
    """Whether the format's relief columns state the light in the phase's order (they mean a relief blazed for that order)."""

    return phase.states_relief and phase.relief_blaze_order is None


def _phase_cells(phase: TablePhase) -> dict[str, str]:
    """The cells of a ``DIFFRACTIVE`` row."""

    cells = {"type": "DIFFRACTIVE", "norm_radius": _w(phase.normalization_radius_mm), "diffraction_order": str(phase.order),
             "phase_terms": "; ".join(f"A{i}={_w(a)}" for i, a in enumerate(phase.coefficients_rad, 1))}
    if _holds_relief(phase):
        if phase.relief_design_nm is not None:
            cells["relief_design_nm"] = _w(phase.relief_design_nm)
        if phase.relief_depth_um is not None:
            cells["relief_depth_um"] = _w(phase.relief_depth_um)
        if phase.relief_levels is not None:
            cells["relief_levels"] = str(phase.relief_levels)
    return cells


def _read_section(header: tuple[str, ...], rows: list[list[str]], section: str):
    """The engine's CSV reader on one written section: (its parsed definitions, its problems)."""

    lines = [f"[{section}]", _row(header), *(_row(r) for r in rows)]
    reader = _Reader("\n".join(lines), "mm")
    reader.split()
    reader.ignored_names()
    parsed = _materials(reader) if section == "materials" else _coatings(reader)
    return parsed, reader.problems


class _CsvWriter:
    def __init__(self, table: SurfaceTable, glass: str, names, document) -> None:
        self.table = table
        self.glass = glass
        self.names = names
        self.document = document
        self.entries: list[ExportEntry] = []
        self.media: dict[str, str] = {}  # material id -> material cell
        self.material_rows: list[list[str]] = []
        self.coatings: dict[str, str] = {}  # coating id -> coating cell
        self.coating_rows: list[list[str]] = []

    def add(self, code: C, status: str, detail: str, where: str | None = None, field: str | None = None) -> None:
        self.entries.append(ExportEntry(code, status, detail, where, field))

    # --- checks: what the reader cannot read is refused by name

    def check(self) -> None:
        t = self.table
        surfaces = t.surfaces
        for i, s in enumerate(surfaces[:-1]):
            if s.thickness_mm is not None and s.thickness_mm <= 0:
                self.add(C.SPACING_UNREPRESENTABLE, REFUSED, f"the spacing {_w(s.thickness_mm)} mm to the next surface "
                         f"({surfaces[i + 1].where}) is not positive; the format's reader reads positive spacings between surfaces "
                         "only, so the surface order or position would change", s.where, "thickness_mm")
        if t.object_distance_mm is not None and t.object_distance_mm <= 0:
            self.add(C.SPACING_UNREPRESENTABLE, REFUSED, f"the object distance {_w(t.object_distance_mm)} mm is not positive; the "
                     "format's reader reads a real object before the first surface only", "object", "distance_mm")
        before = None
        for s in surfaces:
            if before is None and s.material is None and not s.stop:
                code = C.APERTURE_UNREPRESENTABLE if s.kind == "APERTURE" else C.SURFACE_TYPE_UNREPRESENTABLE
                self.add(code, REFUSED, "the surface has air on both sides and is not the stop: the format's reader opens such a "
                         "surface only as the aperture stop (any other is a dummy surface it drops), so its aperture would be "
                         "lost", s.where, "clear_radius_mm")
            before = s.material
            if len(s.odd_aspheric_mm) > MAX_ASPHERE_TERMS:
                self.add(C.SURFACE_TYPE_UNREPRESENTABLE, REFUSED, f"the surface reaches A{1 + 2 * len(s.odd_aspheric_mm)}. "
                         f"Odd powers end at A{1 + 2 * MAX_ASPHERE_TERMS}.", s.where, "odd_aspheric_coefficients")
            if len(s.aspheric_mm) > MAX_ASPHERE_TERMS:
                self.add(C.SURFACE_TYPE_UNREPRESENTABLE, REFUSED, f"the surface has {len(s.aspheric_mm)} aspheric terms (A4 .. "
                         f"A{2 + 2 * len(s.aspheric_mm)}); the format holds A4 .. A20", s.where, "aspheric_coefficients")
            phase = s.diffractive
            if phase is not None and s.r2 is not None:
                self.add(C.SURFACE_TYPE_UNREPRESENTABLE, REFUSED, "the surface has a diffractive phase and an r^2 term in its profile; "
                         "a row holds one of the two", s.where, "aspheric_coefficients")
            if phase is not None and phase.efficiency_text is not None and not _holds_relief(phase):
                self.add(C.DIFFRACTIVE_RELIEF_NOT_EXPORTED, DEGRADED, f"the Project states {phase.efficiency_text}, for which the format "
                         "has no column: the phase and its order are written alone, and a Project opened from the file only bounds the "
                         "transmitted power until this is stated again", s.where, "diffractive")
        if t.field_type is not None or t.fields:
            self.add(C.FIELDS_NOT_EXPORTED, DEGRADED, f"the {len(t.fields)} field point(s) are not written: a CSV surface table "
                     "states no fields, so a Project opened from it has one on-axis field probe", "fields", "fields")
        if t.wavelengths_vacuum_nm:
            self.add(C.WAVELENGTHS_NOT_EXPORTED, DEGRADED, f"the spectrum ({', '.join(_w(w) for w in t.wavelengths_vacuum_nm)} nm "
                     "in vacuum, its weights and primary line) is not written: a CSV surface table states no wavelengths, so a "
                     "Project opened from it probes at 550 nm (or the nearest wavelength of its band)", "wavelengths",
                     "wavelength_nm")
        if t.aperture_kind is not None:
            self.add(C.SYSTEM_APERTURE_NOT_EXPORTED, DEGRADED, f"the system aperture ({t.aperture_kind}"
                     f"{'' if t.aperture_value is None else ' ' + _w(t.aperture_value)}) is not written: a CSV surface table "
                     "states only which surface is the stop, so a Project opened from it floats its aperture at that stop "
                     "(FLOAT_BY_STOP)", "system_aperture", "kind")
        if t.image_semi_diameter_mm is not None:
            self.add(C.IMAGE_DETAIL_NOT_EXPORTED, DEGRADED, f"the image plane's circular aperture (radius "
                     f"{_w(t.image_semi_diameter_mm)} mm) is not written: the format's IMA row has no aperture", t.image_observation,
                     "aperture")
        if t.image_observation is None:
            self.add(C.IMAGE_NOT_STATED, DEGRADED, "the Project has no image plane: the last surface's thickness is written inf "
                     "(an image at infinity), as for an afocal system", "observations")

    # --- materials

    def materials(self) -> None:
        by_id = {m.material_id: m for m in self.document.model_materials or ()}
        for material in self.table.materials:
            mid = material.material_id
            if mid.upper() in MIRROR_NAMES or mid.upper() == VACUUM_NAME:
                self.add(C.MATERIAL_UNREPRESENTABLE, REFUSED, f"the material id {mid} is a word the format's reader takes as a "
                         "mirror or a vacuum gap, not as a material", mid, "material_id")
                continue
            reason = None
            if self.glass == "model":
                reason = "the glass mode is 'model'"
            elif not material.catalog_material_id:
                reason = "the material is not a public catalog copy"
            else:
                found = self.names.record(material)
                if found is not None and not isinstance(found, str):
                    _published, record = found
                    self.media[mid] = f"ID:{record.material_id}"
                    self.add(C.GLASS_CATALOG_NAME, EXACT, f"written as ID:{record.material_id}: the Project's material is the public "
                             f"catalog's copy of that record (catalog {material.catalog_version}, source edition "
                             f"{material.source_edition}), which the reader copies again by its stable id", mid, "material_id")
                    self.losses(material, ("scattering_coefficient_per_mm", "anisotropy_g"))
                    continue
                reason = found or f"the catalog here does not publish {material.catalog_material_id} with the Project's data"
            self.define(material, by_id[mid], reason)

    def losses(self, material: TableMaterial, names: tuple[str, ...]) -> None:
        lost = [f for f in material.loss_fields if f in names]
        if lost:
            self.add(C.MATERIAL_DETAIL_NOT_EXPORTED, DEGRADED, f"the material states {', '.join(lost)}, which the file's material "
                     "record does not hold: the target traces it without them (transmitted power and, for thermo-optic data, the "
                     "index away from the reference temperature may differ)", material.material_id, lost[0])

    def define(self, material: TableMaterial, project_material, reason: str) -> None:
        """Define the material in ``[materials]`` when the reader rebuilds its law exactly (checked by reading the row back)."""

        from ..catalog_copy import physics_difference

        mid = material.material_id
        dispersion = project_material.dispersion
        reference = project_material.index_reference
        refuse = None
        law = "VACUUM"
        low, high = project_material.valid_band_nm.min_nm, project_material.valid_band_nm.max_nm
        if reference is not None and (reference.air_wavelength or reference.relative_to_air):
            if not (reference.air_wavelength and reference.relative_to_air and reference.reference_air == STANDARD_REFERENCE_AIR):
                refuse = ("its law takes air wavelengths or gives an index relative to air in a convention other than the glass "
                          "catalogues' (air wavelengths and index relative to air at 20 C and 101325 Pa), which the format's "
                          "index_reference cannot state")
            law = "AIR"
            low, high = reference.source_band_nm
        kind = dispersion.kind
        values = [""] * 7
        waves = indices = nd = vd = ""
        source = project_material.material_source
        if dispersion.kind == "SELLMEIER" and len(dispersion.b) == 3:
            values = [*dispersion.b, *dispersion.c_um2, ""]
        elif dispersion.kind == "CONSTANT_INDEX":
            values[6] = dispersion.refractive_index
        elif dispersion.kind == "TABULATED" and dispersion.origin == "SOURCE_TABLE":
            waves = ";".join(dispersion.wavelength_nm)
            indices = ";".join(dispersion.refractive_index)
        elif project_material.model_glass is not None:
            model = project_material.model_glass
            kind, nd, vd = model.kind, model.nd, model.vd
        elif refuse is None:
            refuse = (f"its {dispersion.kind} law{f' of {len(dispersion.b)} terms' if dispersion.kind == 'SELLMEIER' else ''} has "
                      "no [materials] form (three-term Sellmeier, constant index, source table or Cauchy model glass)")
        if refuse is None:
            row = [mid, kind, *values, low, high,
                   "" if project_material.absorption_coefficient_per_mm is None else project_material.absorption_coefficient_per_mm,
                   _text(project_material.display_name, NAME_MAX), _text(project_material.basis, TEXT_MAX),
                   waves, indices, nd, vd, *(getattr(source, field, None) or "" for field in SOURCE_COLUMNS), law]
            parsed, problems = _read_section(MATERIAL_COLUMNS, [row], "materials")
            if problems or len(parsed) != 1:
                refuse = f"the format's reader refuses the row: {'; '.join(p.message for p in problems.items) or 'no material read'}"
            else:
                rebuilt = _inline_material(parsed[0])
                ours = project_material.model_copy(update={name: None for name in _NO_COLUMN})
                if law == "VACUUM" and reference is not None:
                    ours = ours.model_copy(update={"index_reference": None})  # (a vacuum law stated explicitly is the default)
                difference = physics_difference(ours, rebuilt)
                if source != rebuilt.material_source or project_material.model_glass != rebuilt.model_glass:
                    refuse = "the row loses source terms or model-glass assumptions"
                elif difference is not None:
                    refuse = f"the row the format's reader reads back differs in {difference}"
        if refuse is not None:
            self.add(C.MATERIAL_UNREPRESENTABLE, REFUSED, f"the material is not a catalog name here ({reason}), and {refuse}; it "
                     "is not approximated", mid, "dispersion")
            return
        self.material_rows.append(row)
        self.media[mid] = mid
        self.add(C.MATERIAL_DEFINED_IN_FILE, EXACT, f"defined in [materials] as its {dispersion.kind} law ({reason}): the reader "
                 f"rebuilds the same law (its parameters and index convention compared value for value, not sampled at wavelengths), "
                 f"band and bulk absorption{'; its catalog provenance (copied_from) is not written' if material.catalog_material_id else ''}",
                 mid, "dispersion")
        self.losses(material, _NO_COLUMN)

    # --- coatings

    def coatings_used(self) -> None:
        by_id = {c.coating_id: c for c in self.document.model_coatings or ()}
        used = list(dict.fromkeys(s.coating_id for s in self.table.surfaces if s.coating_id is not None))
        published = None
        for cid in used:
            where = ", ".join(s.where for s in self.table.surfaces if s.coating_id == cid)
            coating = by_id.get(cid)
            if coating is None:
                self.add(C.COATING_NOT_EXPORTED, DEGRADED, f"coating {cid!r} is not declared in the Project's model_coatings: the "
                         "surface is bare (Fresnel) in the file", where, "coating_id")
                continue
            # under 'name' a published coating is named; under 'model' the file defines what it can and names the rest
            for way in (("name", "define") if self.glass == "name" else ("define", "name")):
                if way == "name":
                    if published is None:
                        published = self.names.catalog.get() or False
                    catalog_copy = published.coating(cid) if published else None
                    if catalog_copy is not None and catalog_copy.model_dump(mode="json") == coating.model_dump(mode="json"):
                        self.coatings[cid] = cid
                        self.add(C.COATING_CATALOG_NAME, EXACT, f"written as coating {cid}: the public catalog publishes it "
                                 "unchanged, and the reader copies it again by its id", where, "coating_id")
                        break
                else:
                    rows, reason = self.coating_rows_of(coating)
                    if rows is not None:
                        parsed, problems = _read_section(_COATING_HEADER, rows, "coatings")
                        rebuilt = inline_coating(parsed[0], problems) if len(parsed) == 1 and not problems else None
                        if rebuilt is not None and rebuilt.model_dump(mode="json") == coating.model_dump(mode="json"):
                            self.coatings[cid] = cid
                            self.coating_rows += rows
                            self.add(C.COATING_DEFINED_IN_FILE, EXACT, f"coating {cid} is defined in [coatings]: the reader "
                                     "rebuilds the same coating from its rows", where, "coating_id")
                            break
            else:
                rows, reason = self.coating_rows_of(coating)
                if rows is not None:
                    reason = "the [coatings] rows the format's reader reads back give another coating"
                self.add(C.COATING_NOT_EXPORTED, DEGRADED, f"coating {cid!r} is not written ({reason}; the catalog here does not "
                         "publish it unchanged): the surface is bare (Fresnel) in the file", where, "coating_id")

    @staticmethod
    def coating_rows_of(coating) -> tuple[list[list[str]] | None, str]:
        """The ``[coatings]`` rows of a tabulated coating (a spectrum or an angle-resolved table, with its phases), or the
        reason it has none."""

        data = coating.model_dump(mode="json", exclude_none=True)
        extra = sorted(set(data) - {"coating_id", "kind", "display_name", "basis", "spectrum", "angular_spectrum", "phase",
                                    "valid_aoi_deg", "aoi_reference"})
        if extra:
            return None, f"it states {', '.join(extra)}, which [coatings] does not hold"
        valid = data["valid_aoi_deg"]
        attributes = {"kind": data["kind"], "min_aoi_deg": valid["min_deg"], "max_aoi_deg": valid["max_deg"],
                      "aoi_reference": data.get("aoi_reference", ""), "display_name": _text(data.get("display_name"), NAME_MAX),
                      "basis": _text(data.get("basis"), TEXT_MAX)}
        nodes: list[dict[str, str]] = []
        if "spectrum" in data:
            spectrum = data["spectrum"]
            attributes["status"] = spectrum.get("status", "")
            for i, wave in enumerate(spectrum["wavelength_nm"]):
                node = {"wavelength_nm": wave, "reflectance": spectrum["reflectance"][i], "transmittance": spectrum["transmittance"][i]}
                node.update({k: spectrum[k][i] for k in _POLARIZED if k in spectrum})
                nodes.append(node)
        elif "angular_spectrum" in data:
            table = data["angular_spectrum"]
            attributes["status"] = table.get("status", "")
            for i, wave in enumerate(table["wavelength_nm"]):
                for j, angle in enumerate(table["aoi_deg"]):
                    nodes.append({"wavelength_nm": wave, "aoi_deg": angle, **{k: table[k][i][j] for k in _POLARIZED}})
        else:
            return None, "it is not a tabulated spectrum"
        phase = data.get("phase")
        if phase is not None:
            for key, column in _PHASES.items():
                if key not in phase:
                    continue
                values = phase[key]
                if isinstance(values, list):
                    per_wave = dict(zip(phase["wavelength_nm"], values))
                    if set(per_wave) != {n["wavelength_nm"] for n in nodes}:
                        return None, "its phases are tabulated on other wavelengths than its powers"
                    for n in nodes:
                        n[column] = per_wave[n["wavelength_nm"]]
                else:
                    for n in nodes:
                        n[column] = values
        rows = []
        for index, node in enumerate(nodes):
            cells = {"name": coating.coating_id, **node, **(attributes if index == 0 else {})}
            rows.append([str(cells.get(column, "")) for column in _COATING_HEADER])
        return rows, ""

    # --- the text

    def band(self) -> tuple[str, str] | None:
        models = {m.model_id: m.model for m in self.document.optical_models or ()}
        components = {c.instance_id: c for c in self.document.components}
        elements = dict.fromkeys(s.element for s in self.table.surfaces if s.kind == "REFRACTIVE")
        bands = {(Decimal(b.min_nm), Decimal(b.max_nm)) for e in elements
                 if (b := getattr(models[components[e].optical_model_id], "valid_band_nm", None)) is not None}
        if len(bands) == 1:
            low, high = bands.pop()
            return _w(low), _w(high)
        if bands:
            self.add(C.VALID_BAND_NOT_EXPORTED, DEGRADED, "the elements state different wavelength bands; the format states one, "
                     "so none is written and a Project opened from the file takes the band its materials share", "optical_models",
                     "valid_band_nm")
        return None

    def text(self) -> str:
        t = self.table
        lines = [f"#! format = {FORMAT_ID}", "#! units = mm", "#! wavelengths_in = VACUUM", f"#! temperature_c = {_w(t.temperature_c)}",
                 f"#! pressure_pa = {_w(t.pressure_pa)}"]
        band = self.band()
        if band is not None:
            lines += [f"#! wavelength_min_nm = {band[0]}", f"#! wavelength_max_nm = {band[1]}"]
        lines.append("# Exported from an OS Optics Project. A CSV surface table states the optics only: no fields, spectrum or "
                     "system aperture.")
        terms = max((len(s.aspheric_mm) for s in t.surfaces), default=0)
        odd = max((len(s.odd_aspheric_mm) for s in t.surfaces), default=0)
        shaped = any(s.r2 is not None for s in t.surfaces)
        phases = [_phase_cells(s.diffractive) for s in t.surfaces if s.diffractive is not None]
        phase_columns = [c for c in PHASE_COLUMNS if any(c in cells for cells in phases)]
        header = ["surface", "radius", "thickness", "material", "semi_diameter", "mech_semi_diameter", "conic",
                  *(f"a{2 * k + 3}" for k in range(odd)),
                  *(f"a{2 * k + 4}" for k in range(terms)), *(("type", "norm_radius") if shaped or phases else ()),
                  *(("sag_terms",) if shaped else ()), *phase_columns, "stop", "coating", "comment"]
        lines += ["[surfaces]", _row(header)]
        width = len(header)

        def row(**cells: str) -> str:
            return _row([cells.get(name, "") for name in header] + [""] * (width - len(header)))

        obj = "inf" if t.object_at_infinity else "" if t.object_distance_mm is None else _w(t.object_distance_mm)
        lines.append(row(surface="OBJ", thickness=obj, comment="object"))
        for number, s in enumerate(t.surfaces, 1):
            cells = {"surface": str(number), "radius": "" if s.radius_mm is None else _w(s.radius_mm),
                     "thickness": "inf" if s.thickness_mm is None else _w(s.thickness_mm),
                     "material": "" if s.material is None else self.media[s.material],
                     "semi_diameter": _w(s.clear_semi_diameter_mm), "mech_semi_diameter": _w(s.profile_radius_mm),
                     "conic": "" if s.conic is None else _w(s.conic), "stop": "yes" if s.stop else "",
                     "coating": "" if s.coating_id is None else self.coatings.get(s.coating_id, ""), "comment": s.where}
            cells.update({f"a{2 * k + 3}": _w(a) for k, a in enumerate(s.odd_aspheric_mm)})
            cells.update({f"a{2 * k + 4}": _w(a) for k, a in enumerate(s.aspheric_mm)})
            if s.r2 is not None:
                cells.update(type="XY_POLY", norm_radius="1", sag_terms=f"X2Y0={_w(s.r2)}; X0Y2={_w(s.r2)}")
            if s.diffractive is not None:
                cells.update(_phase_cells(s.diffractive))
            lines.append(row(**cells))
        lines.append(row(surface="IMA", comment="image"))
        if self.material_rows:
            lines += ["", "[materials]", _row(MATERIAL_COLUMNS), *(_row(r) for r in self.material_rows)]
        if self.coating_rows:
            lines += ["", "[coatings]", _row(_COATING_HEADER), *(_row(r) for r in self.coating_rows)]
        return NEWLINE.join(lines) + NEWLINE

    def write(self) -> str | None:
        self.check()
        self.materials()
        if any(e.status == REFUSED for e in self.entries):
            return None
        self.coatings_used()
        return self.text()


def write_csv(table: SurfaceTable, *, glass: str = "name", names: Any, document: Any) -> tuple[str | None, list[ExportEntry]]:
    """The ``csv-surface-table/1`` text of ``table`` (module docstring) and the writer's report entries; ``None`` when an
    entry is ``REFUSED``. ``names``: the catalog lookup (``export.CatalogNames``); ``document``: the Project (its
    materials, coatings and models)."""

    if glass not in GLASS_MODES:
        raise ValueError(f"glass must be one of {', '.join(GLASS_MODES)}")
    writer = _CsvWriter(table, glass, names, document)
    return writer.write(), writer.entries


__all__ = ["FORMAT_ID", "write_csv"]
