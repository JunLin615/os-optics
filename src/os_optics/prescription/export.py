"""Export a Project's optics as a sequential prescription file, with a report of what the file holds.

``export_prescription(project, *, format, configuration_id=None, glass="name", catalog=None, read_back=True)`` extracts
the Project's ``SurfaceTable`` (``surface_table.py``), writes it in the target format and returns a ``PrescriptionExport``:
the text (``None`` when the report refuses the artifact) and the report.

Formats (``WRITE_FORMATS``, one ``Writer`` each in ``WRITERS``): ``zemax-zmx/1`` (``zmx_writer.py``),
``surface-table-json/1`` (the table itself, ``opensci.surface_table`` version 1, deterministic JSON), ``codev-seq/1``
(``seq_writer.py``, a documented CODE V ``.seq`` subset) and ``csv-surface-table/1`` (``csv_writer.py``, the engine's own
CSV surface table) and ``zemax-agf/1`` (the model glasses). ``FORMAT_ALIASES`` maps the short names (``zmx``, ``seq``, ``csv``, ...) to them.

Read-back: a prescription text is opened again with the engine's own reader of its format (``Writer.read``: ``zmx.py``,
``seq.py``, ``csv_table.py``) and import (the same catalog), and the reopened Project's surface table, materials (index at
every table wavelength), field sources, system aperture, image plane and environment are compared with the exported
Project's -- each as far as the format states it (``Writer.not_stated``: a CSV surface table states no fields, spectrum
or system aperture, which its writer reports). Every difference is a ``READBACK_DIFFERS`` entry; a text the reader
refuses is withheld (``READBACK_FAILED``). This checks the file against the engine's reading of the format, not against
any vendor program.

The report: ``{"format", "status" (the worst entry), "written", "configuration_id", "entries": [{code, status, where,
field, detail}], "refused": [codes], "counts", "surface_table", "read_back"}``.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Any

from pydantic import ValidationError

from ..catalog_copy import AGF_EDITION_PREFIX
from .agf import AgfCatalog
from .agf_writer import check_agf, write_agf
from .csv_table import FORMAT_ID as CSV_SURFACE_TABLE, read_csv_surface_table
from .errors import PrescriptionImportError
from .export_report import DEGRADED, REFUSED, ExportCode as C, ExportEntry, worst
from .glass import Catalog, CatalogSource, _Catalog
from .identity import _identity
from .ir import Prescription
from .seq import read_seq
from .surface_table import SurfaceTable, TableMaterial, extract_surface_table, load
from .zmx import RESERVED_GLASS_NAMES, RESERVED_GLASS_PREFIXES, read_zmx
from .zmx_writer import FORMAT_ID as ZEMAX_ZMX, GLASS_MODES, GlassName, write_zmx

_STRICT_PUPIL_RTOL = 1e-10

SURFACE_TABLE_JSON = "surface-table-json/1"
CODEV_SEQ = "codev-seq/1"
AGF = "zemax-agf/1"
#: Read-back agreement of the field-source poses (mm and quaternion components) and of the system aperture's pupil (mm).
POSE_TOLERANCE = 1e-12
PUPIL_TOLERANCE = 1e-9
#: The most read-back differences listed in one entry.
MAX_LISTED = 12
READER = "the engine's own .zmx reader and import (os_optics.prescription.zmx), not an independent program"


@dataclass(frozen=True)
class PrescriptionExport:
    """The export of one Project (module docstring): ``text`` is ``None`` when the report refuses the artifact."""

    format: str
    text: str | None
    report: dict[str, Any]
    table: SurfaceTable | None = None

    @property
    def ok(self) -> bool:
        return self.text is not None

    def as_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "format": self.format, "text": self.text, "report": self.report}


def _differences(a: Any, b: Any, path: str = "") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for key in sorted(set(a) | set(b)):
            out += _differences(a.get(key), b.get(key), f"{path}.{key}" if path else key)
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: {len(a)} items -> {len(b)}"]
        out = []
        for index, (x, y) in enumerate(zip(a, b)):
            out += _differences(x, y, f"{path}[{index}]")
        return out
    return [] if a == b else [f"{path}: {a!r} -> {b!r}"]


#: A designation or catalogue tag the file can hold: one token of the format's whitespace-separated records.
_TOKEN = re.compile(r"[!-~]+")


class CatalogNames:
    """The public catalog's records as a writer names them: ``record(material)`` is the published record a table material is
    an identical copy of (``(catalog, record)``), a reason it is not named (a string), or ``None`` (the catalog here does
    not publish it with the Project's data); ``holders(catalog)`` lists, per catalogue tag (upper case), the records that
    answer to each name (upper case) as the readers resolve names (stable id, designation, aliases)."""

    def __init__(self, catalog: _Catalog, project) -> None:
        self.catalog = catalog
        self.materials = {m.material_id: m for m in project.model_materials or ()}
        self._holders: dict[str, dict[str, set[str]]] = {}  # catalogue tag -> upper-case name -> material ids

    def holders(self, published) -> dict[str, dict[str, set[str]]]:
        if not self._holders:
            for record in published.materials:
                identity = record.identity
                if identity is None:
                    continue
                for tag in {*(identity.catalogue_tags or ()), identity.manufacturer} - {None}:
                    for name in (record.material_id, identity.designation, *(identity.aliases or ())):  # the reader's names
                        self._holders.setdefault(tag.upper(), {}).setdefault(name.upper(), set()).add(record.material_id)
        return self._holders

    def record(self, material: TableMaterial) -> tuple[Any, Any] | str | None:
        from ..catalog_copy import copy_catalog_material, physics_difference

        published = self.catalog.get()
        if published is None:
            return f"no catalog names it: {self.catalog.reason or 'no public optical catalog is available'}"
        record = next((m for m in published.materials if m.material_id == material.catalog_material_id), None)
        if record is None:
            return None
        copy = copy_catalog_material(record, published.catalog_version)
        if physics_difference(self.materials[material.material_id], copy) is not None:
            return None
        return published, record


def _catalog_identity(catalog: _Catalog, project) -> Any:
    names = CatalogNames(catalog, project)

    def identity(material: TableMaterial) -> GlassName | str | None:
        found = names.record(material)
        if found is None or isinstance(found, str):
            return found
        published, record = found
        if record.identity is None:
            return None
        tags = [t for t in (*(record.identity.catalogue_tags or ()), record.identity.manufacturer) if t]
        designation = record.identity.designation
        if not tags or not _TOKEN.fullmatch(tags[0]) or not designation or not _TOKEN.fullmatch(designation):
            return (f"its designation {designation!r} or catalogue {tags[0] if tags else None!r} is not a single token of the "
                    "format's glass and GCAT records")
        if designation.upper() in RESERVED_GLASS_NAMES or designation.upper().startswith(RESERVED_GLASS_PREFIXES):
            return (f"its designation {designation!r} is a word the format's reader takes as a medium, a model glass or a "
                    "material id, not as a catalogue name")
        holders = names.holders(published)
        return GlassName(designation, tags[0].upper(), record.material_id,
                         {tag: frozenset(by_name.get(designation.upper(), ())) for tag, by_name in holders.items()
                          if designation.upper() in by_name},
                         pinned=catalog if isinstance(published, AgfCatalog) else None)

    return identity


class _ReadBack:
    def __init__(self, project, table: SurfaceTable, catalog: _Catalog, configuration_id: str | None,
                 writer: "Writer | None" = None, *, strict: bool = False) -> None:
        self.project = project if configuration_id is None else project.configured(configuration_id)
        self.strict = strict
        self.table = table
        self.catalog = catalog
        self.writer = writer or WRITERS[ZEMAX_ZMX]
        self.entries: list[ExportEntry] = []
        self.summary: dict[str, Any] = {"reader": self.writer.reader, "independent": False}
        if self.writer.not_stated:
            self.summary["not_compared"] = list(self.writer.not_stated)

    def differ(self, what: str, items: list[str], field: str | None = None) -> None:
        if items:
            shown = "; ".join(items[:MAX_LISTED]) + (f"; and {len(items) - MAX_LISTED} more" if len(items) > MAX_LISTED else "")
            self.entries.append(ExportEntry(C.READBACK_DIFFERS, DEGRADED, f"read back, {what} differs: {shown}", what, field))

    def run(self, text: str) -> None:
        from . import _contract_text, _import_models
        from .project import _standalone

        try:
            reopened = _standalone(_import_models(self.writer.read(text), catalog=self.catalog))
        except (PrescriptionImportError, ValidationError) as exc:
            reason = _contract_text(exc) if isinstance(exc, ValidationError) else exc
            self.entries.append(ExportEntry(C.READBACK_FAILED, REFUSED, f"the engine's {self.writer.reader_short} reader refuses the "
                                            f"written text: {reason}"))
            self.summary["opened"] = False
            return
        self.compare(reopened)

    def compare(self, reopened) -> None:
        self.summary["opened"] = True
        table, entries = extract_surface_table(reopened)
        if table is None:
            self.differ("surface table", [f"{e.code.value}: {e.detail}" for e in entries if e.status == REFUSED])
            self.summary["surface_table_equal"] = False
            return
        self.summary["prescription_hash"] = _identity(table, reopened)["prescription_hash"]
        ours, theirs = (self.writer.stated(t.optics()) for t in (self.table, table))
        listed = _differences(ours, theirs)
        self.summary["surface_table_equal"] = not listed
        self.differ("surface table", listed)
        if not listed:
            self.descriptions(reopened, table)
        self.indices(reopened, table)
        if self.writer.system_data:
            self.sources(reopened, table)
        self.system(reopened)

    def descriptions(self, reopened, table: SurfaceTable) -> None:
        """Match elements by verified sequential surface order, never by the label being checked."""
        before = {c.instance_id: c for c in self.project.components}
        after = {c.instance_id: c for c in reopened.components}
        old_names = {m.model_id: m.display_name for m in self.project.optical_models or ()}
        new_names = {m.model_id: m.display_name for m in reopened.optical_models or ()}
        pairs = dict.fromkeys((a.element, b.element) for a, b in zip(self.table.surfaces, table.surfaces, strict=True))
        self.summary["element_correspondence"] = [{"project": a, "reopened": b} for a, b in pairs]
        for a, b in pairs:
            old, new = before[a], after[b]
            for field, original, replacement in (
                ("display_name", old_names.get(old.optical_model_id), new_names.get(new.optical_model_id)),
                ("custom_part.description", getattr(old.custom_part, "description", None), getattr(new.custom_part, "description", None)),
            ):
                if original and original != replacement:
                    self.entries.append(ExportEntry(C.DESCRIPTION_CHANGED, DEGRADED,
                                                    f"reopened element {b} replaces {original!r} with {replacement!r}", a, field))

    def indices(self, reopened, table: SurfaceTable) -> None:
        from ..native_library.materials import design_index

        before = {m.material_id: m for m in self.project.model_materials or ()}
        after = {m.material_id: m for m in reopened.model_materials or ()}
        worst_delta = 0.0
        listed = []
        for ours, theirs in zip(self.table.surfaces, table.surfaces):
            if ours.material is None or theirs.material is None:
                continue
            for wave in self.table.wavelengths_vacuum_nm:
                try:
                    delta = abs(float(design_index(before[ours.material], before[ours.material].dispersion, wave)
                                      - design_index(after[theirs.material], after[theirs.material].dispersion, wave)))
                except (ValueError, ArithmeticError) as exc:
                    listed.append(f"{ours.where} at {wave} nm: {exc}")
                    continue
                worst_delta = max(worst_delta, delta)
                if delta:
                    listed.append(f"{ours.where} at {wave} nm: index differs by {delta:.3g}")
        self.summary["max_index_difference"] = worst_delta
        self.differ("refractive index", sorted(set(listed)), "model_materials")

    def sources(self, reopened, table: SurfaceTable) -> None:
        ours = {c.instance_id: c for c in self.project.components}
        theirs = {c.instance_id: c for c in reopened.components}
        worst_delta = 0.0
        listed = []
        for a_id, b_id in zip(self.table.field_sources, table.field_sources):
            a, b = ours[a_id].nominal_pose, theirs[b_id].nominal_pose
            # (a reopened Project's origin is the file's first surface: compare in that frame)
            origin = 0 if self.table.source_poses else float(self.table.origin_z_mm)
            values_a = [a.position_mm[0], a.position_mm[1], float(a.position_mm[2]) - origin, *a.quaternion_wxyz]
            values_b = [*b.position_mm, *b.quaternion_wxyz]
            delta = max(abs(float(x) - float(y)) for x, y in zip(values_a, values_b))
            worst_delta = max(worst_delta, delta)
            if delta > POSE_TOLERANCE:
                listed.append(f"{a_id}: pose differs by {delta:.3g} (tolerance {POSE_TOLERANCE:g})")
            if ours[a_id].source_model != theirs[b_id].source_model:
                listed.append(f"{a_id}: the source model (waist, power or polarization) is not the one an import builds")
        self.summary["source_pose_max_difference"] = worst_delta
        self.differ("field sources", listed, "components")

    def system(self, reopened) -> None:
        a, b = self.project.system_aperture, reopened.system_aperture
        listed = []
        if not self.writer.system_data:
            pass  # (the format states no system aperture: its writer reports it, SYSTEM_APERTURE_NOT_EXPORTED)
        elif (a is None) != (b is None):
            listed.append(f"system_aperture: {a is not None} -> {b is not None}")
        elif a is not None:
            da, db = a.model_dump(mode="json", exclude_none=True), b.model_dump(mode="json", exclude_none=True)
            za, zb = da.pop("entrance_pupil_z_mm", None), db.pop("entrance_pupil_z_mm", None)
            da.pop("stop_surface_id", None)
            db.pop("stop_surface_id", None)  # (component ids are renamed; the stop's place is in the surface table)
            listed += _differences(da, db, "system_aperture")
            if za is not None and not self.table.source_poses:
                za -= float(self.table.origin_z_mm)
            relative, absolute = (_STRICT_PUPIL_RTOL, 0.0) if self.strict else (PUPIL_TOLERANCE, PUPIL_TOLERANCE)
            if (za is None) != (zb is None) or za is not None and not math.isclose(za, zb, rel_tol=relative, abs_tol=absolute):
                listed.append(f"system_aperture.entrance_pupil_z_mm: {za} -> {zb}")
        if self.table.source_poses:
            for original, target in zip(self.project.observations, reopened.observations):
                for field in ("absorbing", "medium", "acceptance_half_angle_deg", "detection"):
                    if getattr(original, field) != getattr(target, field):
                        listed.append(f"{original.observation_id}.{field} changes on read-back")
        ea, eb = self.project.effective_environment, reopened.effective_environment
        if (Decimal(ea.temperature_c), Decimal(ea.pressure_pa), ea.air_model) != (Decimal(eb.temperature_c), Decimal(eb.pressure_pa), eb.air_model):
            listed.append(f"environment: {ea.model_dump(mode='json')} -> {eb.model_dump(mode='json')}")
        self.differ("system data", listed)


def _merged(entries: list[ExportEntry]) -> list[ExportEntry]:
    """One entry per finding: the extraction and the writer can state the same code, the table as a fact and the writer
    as what the file then does. A ``REFUSED`` entry supersedes a ``DEGRADED`` one of the same code; of entries of the same
    code, status, place and field, the later (the writer's, which names the consequence in the file) is kept."""

    refused = {e.code for e in entries if e.status == REFUSED}
    kept = [e for e in entries if not (e.status == DEGRADED and e.code in refused)]
    last = {(e.code, e.status, e.where, e.field): index for index, e in enumerate(kept)}
    return [e for index, e in enumerate(kept) if last[(e.code, e.status, e.where, e.field)] == index]


def _report(format_id: str, configuration_id: str | None, entries: list[ExportEntry], table: SurfaceTable | None, written: bool,
            read_back: dict[str, Any] | None, document=None) -> dict[str, Any]:
    entries = _merged(entries)
    losses = getattr(document, "prescription_import_losses", None)
    return {
        **({"source_losses": [dict(loss.model_dump(), status=DEGRADED) for loss in losses]} if losses else {}),
        "format": format_id,
        "status": worst(entries),
        "written": written,
        "configuration_id": configuration_id,
        "entries": [e.as_dict() for e in entries],
        "refused": sorted({e.code.value for e in entries if e.status == REFUSED}),
        "counts": None if table is None else {
            "surfaces": len(table.surfaces), "elements": len({s.element for s in table.surfaces if s.kind != "APERTURE"}),
            "apertures": sum(s.kind == "APERTURE" for s in table.surfaces), "materials": len(table.materials),
            "fields": len(table.fields), "wavelengths": len(table.wavelengths_vacuum_nm)},
        "surface_table": None if table is None else table.as_dict(),
        "read_back": read_back,
    }


def _check_agf_export(table: SurfaceTable, catalog: AgfCatalog) -> list[ExportEntry]:
    """A named AGF copy must still be from the pinned file, even when only non-optical data changed."""
    from ..catalog_copy import copy_catalog_material, physics_difference

    entries = []
    for material in table.materials:
        if material.catalog_material_id is None:
            continue
        record = catalog.material(material.catalog_material_id)
        if record is None:
            reason = "no matching material id in the selected AGF records"
        elif material.source_edition != record.identity.source_edition or material.catalog_version != catalog.catalog_version:
            reason = (f"expected {material.catalog_version} {material.source_edition}, "
                      f"found {catalog.catalog_version} {record.identity.source_edition}")
        else:
            expected = copy_catalog_material(record, catalog.catalog_version, local_agf=True)
            reason = physics_difference(material.definition, expected)
        if reason:
            entries.append(ExportEntry(C.MATERIAL_UNREPRESENTABLE, REFUSED, f"pinned AGF mismatch: {reason}",
                                       material.material_id, "model_materials"))
    return entries


def _strict(entries, summary, configuration_id):
    # Even in its own reader, a glass can have the same indices at the sampled wavelengths
    # and a different dispersion law elsewhere. Also compare the entire prescription identity.
    if summary.get("prescription_hash_equal") is False:
        entries.append(ExportEntry(C.READBACK_DIFFERS, REFUSED,
                                   "the reopened prescription differs in its optical data, material or coating definitions",
                                   configuration_id or "prescription", "prescription_hash"))
    # Rim semantics can differ in other programs. The engine reconstructs its native rim
    # from the same clear and mechanical radii, verified in the read-back above.
    allowed = {C.DESCRIPTION_CHANGED, C.EDGE_AS_OPAQUE_RIM, C.TARGETS_NOT_EXPORTED, C.COMPONENT_NOT_OPTICAL}
    entries = [replace(e, status=REFUSED) if e.status == DEGRADED and e.code not in allowed else e for e in entries]
    return entries


def export_prescription(project: Any, *, format: str = ZEMAX_ZMX, configuration_id: str | None = None, glass: str = "name",
                        catalog: Catalog | CatalogSource | None = None, read_back: bool = True,
                        require_optical_match: bool = False, all_configurations: bool = False) -> PrescriptionExport:
    """Export ``project`` (a ``ProjectDocumentV2`` or its document) in ``format`` (module docstring).

    ``configuration_id``: the configuration to export. Alternatively ``all_configurations=True`` writes one
    multi-configuration ZMX with mandatory optical read-back of every state.
    ``glass``: ``name`` (a public catalog copy is written as its catalogue name) or ``model`` (every material in the format's
    own glass form: a .zmx model glass, a .seq private index table, a CSV ``[materials]`` law).
    ``catalog``: a public optical catalog, pinned local AGF selection or function returning one. The active public catalog
    is the default for public copies (loaded only when a glass name or the read-back needs it). ``read_back``: reopen a prescription text with the engine's reader of
    its format and report every difference (default on). With ``require_optical_match``, withhold the file if this
    engine cannot reproduce the selected prescription, including its field probes and material definitions."""

    format_id = FORMAT_ALIASES.get(format, format) if isinstance(format, str) else format
    writer = WRITERS.get(format_id) if isinstance(format_id, str) else None
    entries: list[ExportEntry] = []
    if not isinstance(require_optical_match, bool):
        entries.append(ExportEntry(C.OPTIONS_INVALID, REFUSED, "require_optical_match must be true or false", field="require_optical_match"))
    elif require_optical_match and (read_back is not True or format_id not in (ZEMAX_ZMX, CODEV_SEQ)):
        entries.append(ExportEntry(C.OPTIONS_INVALID, REFUSED, "an optical match requires .zmx or .seq with read-back enabled",
                                   field="require_optical_match"))
    if format_id not in WRITE_FORMATS:
        entries.append(ExportEntry(C.FORMAT_UNSUPPORTED, REFUSED, f"format {format!r} is not written; formats: {', '.join(WRITE_FORMATS)}"))
    if glass not in GLASS_MODES:
        entries.append(ExportEntry(C.OPTIONS_INVALID, REFUSED, f"glass must be one of {', '.join(GLASS_MODES)}, got {glass!r}", None, "glass"))
    if configuration_id is not None and not isinstance(configuration_id, str):
        entries.append(ExportEntry(C.OPTIONS_INVALID, REFUSED, "configuration_id must be a string", None, "configuration_id"))
    if not isinstance(all_configurations, bool) or (
        all_configurations and (format_id != ZEMAX_ZMX or configuration_id is not None or read_back is not True)
    ):
        entries.append(ExportEntry(C.OPTIONS_INVALID, REFUSED, "all_configurations must be boolean and requires ZMX "
                                   "with read-back and no single configuration selected", field="all_configurations"))
    if entries:
        return PrescriptionExport(str(format_id), None, _report(str(format_id), None, entries, None, False, None))
    assert writer is not None
    if all_configurations:
        from .zmx_states import export_states

        return export_states(project, glass, catalog)
    placed = format_id in (SURFACE_TABLE_JSON, AGF) or (format_id == ZEMAX_ZMX and require_optical_match)
    table, extracted = extract_surface_table(project, configuration_id=configuration_id, placed=placed)
    entries += [e for e in extracted if e.code not in writer.replaces]
    if table is None:
        return PrescriptionExport(format_id, None, _report(format_id, configuration_id, entries, None, False, None))
    original = load(project)
    identity = _identity(table, original)
    if format_id == AGF:
        text, written = writer.write(table, glass, None, original)
        entries += written
        summary = check_agf(text, table, original, entries) if text is not None and read_back else None
        if any(e.status == REFUSED for e in entries):
            text = None
        report = _report(format_id, configuration_id, entries, table, text is not None, summary, original)
        return PrescriptionExport(format_id, text, {**report, "identity": identity}, table)
    if writer.read is None:  # the surface table itself: no catalog, no reader
        text, written = writer.write(table, glass, None, None)
        report = _report(format_id, configuration_id, entries + written, table, True, None, original)
        return PrescriptionExport(format_id, text, {**report, "identity": identity}, table)
    pinned = glass == "name" and any((m.source_edition or "").startswith(AGF_EDITION_PREFIX) for m in table.materials)
    if catalog is None and not pinned:
        from ..local.catalog import load_public_catalog
        catalog = load_public_catalog
    materials = _Catalog(catalog, "catalog")
    document = original if configuration_id is None else original.configured(configuration_id)
    try:
        if glass == "name" and any(m.catalog_material_id for m in table.materials):
            active = materials.get()
            if isinstance(active, AgfCatalog):
                entries += _check_agf_export(table, active)
            elif pinned:
                entries.append(ExportEntry(C.MATERIAL_UNREPRESENTABLE, REFUSED, "supply the pinned local AGF catalog "
                                           "to write these materials by name", field="model_materials"))
        text, written = (None, []) if any(e.status == REFUSED for e in entries) else writer.write(table, glass, materials, document)
    except PrescriptionImportError as exc:
        text, written = None, [ExportEntry(C.MATERIAL_UNREPRESENTABLE, REFUSED, str(exc), field="model_materials")]
    entries += written
    summary = None
    if text is not None and read_back:
        check = _ReadBack(original, table, materials, configuration_id, writer, strict=require_optical_match)
        check.run(text)
        entries += check.entries
        summary = check.summary
        if "prescription_hash" in summary:
            summary["prescription_hash_equal"] = summary["prescription_hash"] == identity["prescription_hash"]
        if require_optical_match:
            entries = _strict(entries, summary, configuration_id)
    elif text is not None:
        summary = {"reader": None, "independent": False, "opened": None,
                   "note": "read-back not run (read_back=False): the file is not checked against the reader"}
    if any(e.status == REFUSED for e in entries):
        text = None
    report = _report(format_id, configuration_id, entries, table, text is not None, summary, original)
    return PrescriptionExport(format_id, text, {**report, "identity": identity}, table)




EXPORT_OPTION_KEYS = ("format", "configuration_id", "glass", "read_back", "require_optical_match", "all_configurations")


def export_prescription_json(document: Any, options: Any = None, catalog: Catalog | CatalogSource | None = None) -> dict[str, Any]:
    """JSON-in / JSON-out export (the body of ``local.json_api.export_prescription`` and of the CLI): ``{"ok", "format",
    "text", "report"}`` (``ok`` false and ``text`` null when the report refuses the artifact), or ``{"ok": False, "error":
    {"code": "PRESCRIPTION_EXPORT_INVALID", "problems": [{"code", "message"}]}}`` for options that are not an object or
    name an unknown key. Options: ``format`` (one of ``WRITE_FORMATS``, ``zemax-zmx/1`` default, or a short name of
    ``FORMAT_ALIASES``), ``configuration_id``, ``glass`` (``name`` default, or ``model``), ``read_back`` (default true),
    ``require_optical_match`` and ``all_configurations`` (default false)."""

    from .export_report import PRESCRIPTION_EXPORT_INVALID

    options = {} if options is None else options
    problems = []
    if not isinstance(options, dict):
        problems.append({"code": C.OPTIONS_INVALID.value, "message": "options must be an object"})
    else:
        unknown = sorted(set(options) - set(EXPORT_OPTION_KEYS))
        if unknown:
            problems.append({"code": C.OPTIONS_INVALID.value, "message": f"unknown option(s) {', '.join(map(repr, unknown))}; "
                             f"options: {', '.join(EXPORT_OPTION_KEYS)}"})
        for key in ("read_back", "require_optical_match", "all_configurations"):
            if key in options and not isinstance(options[key], bool):
                problems.append({"code": C.OPTIONS_INVALID.value, "message": f"{key} must be true or false"})
    if problems:
        return {"ok": False, "error": {"code": PRESCRIPTION_EXPORT_INVALID, "problems": problems}}
    result = export_prescription(document, format=options.get("format", ZEMAX_ZMX), configuration_id=options.get("configuration_id"),
                                 glass=options.get("glass", "name"), catalog=catalog, read_back=options.get("read_back", True),
                                 require_optical_match=options.get("require_optical_match", False),
                                 all_configurations=options.get("all_configurations", False))
    return result.as_dict()


@dataclass(frozen=True)
class Writer:
    """One export format: ``write(table, glass, catalog, document)`` -> (text or ``None``, report entries); ``read`` the
    engine's reader the read-back reopens the text with (``None``: no read-back, the surface table JSON); ``reader`` how
    the report names it; ``system_data``: the format states fields, spectrum and system aperture (compared on read-back);
    ``not_stated``: the surface-table keys (``section`` or ``section.key``) the format does not state, which its writer
    reports and the read-back does not compare; ``replaces``: extraction codes whose finding the writer states itself
    (what the file then does)."""

    format_id: str
    aliases: tuple[str, ...]
    write: Callable[[SurfaceTable, str, "_Catalog | None", Any], tuple[str | None, list[ExportEntry]]]
    read: Callable[[str], Prescription] | None = None
    reader: str | None = None
    reader_short: str = ""
    system_data: bool = True
    not_stated: tuple[str, ...] = ()
    replaces: frozenset[C] = frozenset()

    def stated(self, optics: dict[str, Any]) -> dict[str, Any]:
        """``optics`` (``SurfaceTable.optics()``) without what the format does not state."""

        for key in self.not_stated:
            section, _, name = key.partition(".")
            if name:
                optics.get(section, {}).pop(name, None)
            else:
                optics.pop(section, None)
        return optics


def _write_zmx(table: SurfaceTable, glass: str, catalog: _Catalog | None, document: Any) -> tuple[str | None, list[ExportEntry]]:
    return write_zmx(table, glass=glass, identity=_catalog_identity(catalog, document))  # type: ignore[arg-type]


def _write_table(table: SurfaceTable, glass: str, catalog: _Catalog | None, document: Any) -> tuple[str | None, list[ExportEntry]]:
    return json.dumps(table.as_dict(), indent=2, ensure_ascii=True) + "\n", []


def _write_seq(table: SurfaceTable, glass: str, catalog: _Catalog | None, document: Any) -> tuple[str | None, list[ExportEntry]]:
    from .seq_writer import write_seq

    names, identity = CatalogNames(catalog, document), _catalog_identity(catalog, document)  # type: ignore[arg-type]

    def maker_identity(material: TableMaterial) -> GlassName | str | None:
        """The .zmx naming, under the glass's manufacturer rather than its first catalogue tag when the manufacturer holds
        it alone under the designation (``DESIGNATION_MAKER``, the form .seq files name catalogue glasses in)."""

        found = identity(material)
        if isinstance(found, GlassName):
            record = names.record(material)
            maker = record[1].identity.manufacturer if isinstance(record, tuple) and record[1].identity is not None else None
            if maker and found.holders.get(maker.upper()) == {found.material_id}:
                return replace(found, tag=maker.upper())
        return found

    return write_seq(table, glass=glass, identity=maker_identity, document=document)


def _write_csv(table: SurfaceTable, glass: str, catalog: _Catalog | None, document: Any) -> tuple[str | None, list[ExportEntry]]:
    from .csv_writer import write_csv

    return write_csv(table, glass=glass, names=CatalogNames(catalog, document), document=document)  # type: ignore[arg-type]


#: The writers, by format id.
WRITERS: dict[str, Writer] = {w.format_id: w for w in (
    Writer(ZEMAX_ZMX, ("zmx",), _write_zmx, read_zmx, READER, ".zmx"),
    Writer(SURFACE_TABLE_JSON, ("surface-table-json",), _write_table, replaces=frozenset({C.EDGE_AS_OPAQUE_RIM})),
    Writer(CODEV_SEQ, ("seq", "codev-seq"), _write_seq, read_seq,
           "the engine's own .seq reader and import (os_optics.prescription.seq), not an independent program", ".seq",
           not_stated=("image.semi_diameter_mm",)),
    Writer(CSV_SURFACE_TABLE, ("csv", "csv-surface-table"), _write_csv, read_csv_surface_table,
           "the engine's own csv-surface-table/1 reader and import (os_optics.prescription.csv_table), not an independent program",
           "csv-surface-table/1", system_data=False, not_stated=("wavelengths", "fields", "aperture.kind", "aperture.value",
                                                                 "image.semi_diameter_mm"),
           replaces=frozenset({C.COATING_NOT_EXPORTED, C.FIELD_AIM_NOT_EXPORTED, C.FIELD_ANGLE_ROUNDED, C.PUPIL_CLIPPED})),
    Writer(AGF, ("agf",), write_agf),
)}
#: Prescription formats the export writes.
WRITE_FORMATS = tuple(WRITERS)
#: Short names the CLI and the JSON API accept for each format.
FORMAT_ALIASES = {alias: w.format_id for w in WRITERS.values() for alias in w.aliases}


__all__ = ["CODEV_SEQ", "CSV_SURFACE_TABLE", "EXPORT_OPTION_KEYS", "FORMAT_ALIASES", "SURFACE_TABLE_JSON", "WRITERS", "WRITE_FORMATS",
           "ZEMAX_ZMX", "CatalogNames", "PrescriptionExport", "Writer", "export_prescription", "export_prescription_json"]
