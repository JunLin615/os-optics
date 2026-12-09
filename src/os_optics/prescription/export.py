"""Export a Project's optics as a sequential prescription file, with a report of what the file holds.

``export_prescription(project, *, format, configuration_id=None, glass="name", catalog=None, read_back=True)`` extracts
the Project's ``SurfaceTable`` (``surface_table.py``), writes it in the target format and returns a ``PrescriptionExport``:
the text (``None`` when the report refuses the artifact) and the report.

Formats (``WRITE_FORMATS``): ``zemax-zmx/1`` (``zmx_writer.py``) and ``surface-table-json/1`` (the table itself,
``opensci.surface_table`` version 1, deterministic JSON).

Read-back: a ``.zmx`` text is opened again with the engine's own ``.zmx`` reader and import (the same catalog), and the
reopened Project's surface table, materials (index at every table wavelength), field sources, system aperture, image
plane and environment are compared with the exported Project's. Every difference is a ``READBACK_DIFFERS`` entry; a text
the reader refuses is withheld (``READBACK_FAILED``). This checks the file against the engine's reading of the format,
not against any vendor program.

The report: ``{"format", "status" (the worst entry), "written", "configuration_id", "entries": [{code, status, where,
field, detail}], "refused": [codes], "counts", "surface_table", "read_back"}``.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from .._vendor.shared_contracts.design_catalog import PublicOpticalCatalogV2
from .errors import PrescriptionImportError
from .export_report import DEGRADED, REFUSED, ExportCode as C, ExportEntry, worst
from .glass import CatalogSource, _Catalog
from .surface_table import SurfaceTable, TableMaterial, extract_surface_table, load
from .zmx import RESERVED_GLASS_NAMES, RESERVED_GLASS_PREFIXES
from .zmx_writer import FORMAT_ID as ZEMAX_ZMX, GLASS_MODES, GlassName, write_zmx

SURFACE_TABLE_JSON = "surface-table-json/1"
#: Prescription formats the export writes.
WRITE_FORMATS = (ZEMAX_ZMX, SURFACE_TABLE_JSON)
#: Short names the CLI and the JSON API accept for each format.
FORMAT_ALIASES = {"zmx": ZEMAX_ZMX, "surface-table-json": SURFACE_TABLE_JSON}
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


def _catalog_identity(catalog: _Catalog, project) -> Any:
    from ..catalog_copy import copy_catalog_material, physics_difference

    materials = {m.material_id: m for m in project.model_materials or ()}
    holders: dict[str, dict[str, set[str]]] = {}  # catalogue tag -> upper-case name -> material ids

    def index(published) -> dict[str, dict[str, set[str]]]:
        if not holders:
            for record in published.materials:
                identity = record.identity
                if identity is None:
                    continue
                for tag in {*(identity.catalogue_tags or ()), identity.manufacturer} - {None}:
                    for name in (record.material_id, identity.designation, *(identity.aliases or ())):  # the reader's names
                        holders.setdefault(tag.upper(), {}).setdefault(name.upper(), set()).add(record.material_id)
        return holders

    def identity(material: TableMaterial) -> GlassName | str | None:
        published = catalog.get()
        if published is None:
            return f"no catalog names it: {catalog.reason or 'no public optical catalog is available'}"
        record = next((m for m in published.materials if m.material_id == material.catalog_material_id), None)
        if record is None or record.identity is None:
            return None
        copy = copy_catalog_material(record, published.catalog_version)
        if physics_difference(materials[material.material_id], copy) is not None:
            return None
        tags = [t for t in (*(record.identity.catalogue_tags or ()), record.identity.manufacturer) if t]
        designation = record.identity.designation
        if not tags or not _TOKEN.fullmatch(tags[0]) or not designation or not _TOKEN.fullmatch(designation):
            return (f"its designation {designation!r} or catalogue {tags[0] if tags else None!r} is not a single token of the "
                    "format's glass and GCAT records")
        if designation.upper() in RESERVED_GLASS_NAMES or designation.upper().startswith(RESERVED_GLASS_PREFIXES):
            return (f"its designation {designation!r} is a word the format's reader takes as a medium, a model glass or a "
                    "material id, not as a catalogue name")
        names = index(published)
        return GlassName(designation, tags[0].upper(), record.material_id,
                         {tag: frozenset(by_name.get(designation.upper(), ())) for tag, by_name in names.items()
                          if designation.upper() in by_name})

    return identity


class _ReadBack:
    def __init__(self, project, table: SurfaceTable, catalog: _Catalog, configuration_id: str | None) -> None:
        self.project = project if configuration_id is None else project.configured(configuration_id)
        self.table = table
        self.catalog = catalog
        self.entries: list[ExportEntry] = []
        self.summary: dict[str, Any] = {"reader": READER, "independent": False}

    def differ(self, what: str, items: list[str], field: str | None = None) -> None:
        if items:
            shown = "; ".join(items[:MAX_LISTED]) + (f"; and {len(items) - MAX_LISTED} more" if len(items) > MAX_LISTED else "")
            self.entries.append(ExportEntry(C.READBACK_DIFFERS, DEGRADED, f"read back, {what} differs: {shown}", what, field))

    def run(self, text: str) -> None:
        from . import _import_models
        from .project import _standalone
        from .zmx import read_zmx

        try:
            reopened = _standalone(_import_models(read_zmx(text), catalog=self.catalog))
        except PrescriptionImportError as exc:
            self.entries.append(ExportEntry(C.READBACK_FAILED, REFUSED, f"the engine's .zmx reader refuses the written text: {exc}"))
            self.summary["opened"] = False
            return
        self.summary["opened"] = True
        table, entries = extract_surface_table(reopened)
        if table is None:
            self.differ("surface table", [f"{e.code.value}: {e.detail}" for e in entries if e.status == REFUSED])
            self.summary["surface_table_equal"] = False
            return
        ours, theirs = self.table.optics(), table.optics()
        listed = _differences(ours, theirs)
        self.summary["surface_table_equal"] = not listed
        self.differ("surface table", listed)
        self.indices(reopened, table)
        self.sources(reopened, table)
        self.system(reopened)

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
            values_a = [a.position_mm[0], a.position_mm[1], float(a.position_mm[2]) - float(self.table.origin_z_mm), *a.quaternion_wxyz]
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
        if (a is None) != (b is None):
            listed.append(f"system_aperture: {a is not None} -> {b is not None}")
        elif a is not None:
            da, db = a.model_dump(mode="json", exclude_none=True), b.model_dump(mode="json", exclude_none=True)
            za, zb = da.pop("entrance_pupil_z_mm", None), db.pop("entrance_pupil_z_mm", None)
            da.pop("stop_surface_id", None)
            db.pop("stop_surface_id", None)  # (component ids are renamed; the stop's place is in the surface table)
            listed += _differences(da, db, "system_aperture")
            if za is not None:
                za -= float(self.table.origin_z_mm)
            if (za is None) != (zb is None) or za is not None and not math.isclose(za, zb, rel_tol=PUPIL_TOLERANCE, abs_tol=PUPIL_TOLERANCE):
                listed.append(f"system_aperture.entrance_pupil_z_mm: {za} -> {zb}")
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
            read_back: dict[str, Any] | None) -> dict[str, Any]:
    entries = _merged(entries)
    return {
        "format": format_id,
        "status": worst(entries),
        "written": written,
        "configuration_id": configuration_id,
        "entries": [e.as_dict() for e in entries],
        "refused": sorted({e.code.value for e in entries if e.status == REFUSED}),
        "counts": None if table is None else {
            "surfaces": len(table.surfaces), "elements": len({s.element for s in table.surfaces if s.kind == "REFRACTIVE"}),
            "apertures": sum(s.kind == "APERTURE" for s in table.surfaces), "materials": len(table.materials),
            "fields": len(table.fields), "wavelengths": len(table.wavelengths_vacuum_nm)},
        "surface_table": None if table is None else table.as_dict(),
        "read_back": read_back,
    }


def export_prescription(project: Any, *, format: str = ZEMAX_ZMX, configuration_id: str | None = None, glass: str = "name",
                        catalog: PublicOpticalCatalogV2 | CatalogSource | None = None, read_back: bool = True) -> PrescriptionExport:
    """Export ``project`` (a ``ProjectDocumentV2`` or its document) in ``format`` (module docstring).

    ``configuration_id``: the configuration to export (required when the Project declares configurations).
    ``glass``: ``name`` (a public catalog copy is written as its designation) or ``model`` (every material as a model glass).
    ``catalog``: the public optical catalog, or a function returning it (default: the active local catalog, loaded only
    when a glass name or the read-back needs it). ``read_back``: reopen a ``.zmx`` text with the engine's reader and
    report every difference (default on)."""

    format_id = FORMAT_ALIASES.get(format, format) if isinstance(format, str) else format
    entries: list[ExportEntry] = []
    if format_id not in WRITE_FORMATS:
        entries.append(ExportEntry(C.FORMAT_UNSUPPORTED, REFUSED, f"format {format!r} is not written; formats: {', '.join(WRITE_FORMATS)}"))
    if glass not in GLASS_MODES:
        entries.append(ExportEntry(C.OPTIONS_INVALID, REFUSED, f"glass must be one of {', '.join(GLASS_MODES)}, got {glass!r}", None, "glass"))
    if configuration_id is not None and not isinstance(configuration_id, str):
        entries.append(ExportEntry(C.OPTIONS_INVALID, REFUSED, "configuration_id must be a string", None, "configuration_id"))
    if entries:
        return PrescriptionExport(str(format_id), None, _report(str(format_id), None, entries, None, False, None))
    table, extracted = extract_surface_table(project, configuration_id=configuration_id)
    entries += extracted
    if table is None:
        return PrescriptionExport(format_id, None, _report(format_id, configuration_id, entries, None, False, None))
    if format_id == SURFACE_TABLE_JSON:
        text = json.dumps(table.as_dict(), indent=2, ensure_ascii=True) + "\n"
        return PrescriptionExport(format_id, text, _report(format_id, configuration_id, entries, table, True, None), table)
    if catalog is None:
        from ..local.catalog import load_public_catalog
        catalog = load_public_catalog
    materials = _Catalog(catalog, "catalog")
    document = load(project)
    text, written = write_zmx(table, glass=glass, identity=_catalog_identity(materials, document))
    entries += written
    summary = None
    if text is not None and read_back:
        check = _ReadBack(document, table, materials, configuration_id)
        check.run(text)
        entries += check.entries
        summary = check.summary
    elif text is not None:
        summary = {"reader": None, "independent": False, "opened": None,
                   "note": "read-back not run (read_back=False): the file is not checked against the reader"}
    if any(e.status == REFUSED for e in entries):
        text = None
    return PrescriptionExport(format_id, text, _report(format_id, configuration_id, entries, table, text is not None, summary), table)




EXPORT_OPTION_KEYS = ("format", "configuration_id", "glass", "read_back")


def export_prescription_json(document: Any, options: Any = None, catalog: CatalogSource | None = None) -> dict[str, Any]:
    """JSON-in / JSON-out export (the body of ``local.json_api.export_prescription`` and of the CLI): ``{"ok", "format",
    "text", "report"}`` (``ok`` false and ``text`` null when the report refuses the artifact), or ``{"ok": False, "error":
    {"code": "PRESCRIPTION_EXPORT_INVALID", "problems": [{"code", "message"}]}}`` for options that are not an object or
    name an unknown key. Options: ``format`` (``zemax-zmx/1`` default, ``surface-table-json/1``, or ``zmx`` /
    ``surface-table-json``), ``configuration_id``, ``glass`` (``name`` default, or ``model``), ``read_back`` (default
    true)."""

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
        if not isinstance(options.get("read_back", True), bool):
            problems.append({"code": C.OPTIONS_INVALID.value, "message": "read_back must be true or false"})
    if problems:
        return {"ok": False, "error": {"code": PRESCRIPTION_EXPORT_INVALID, "problems": problems}}
    result = export_prescription(document, format=options.get("format", ZEMAX_ZMX), configuration_id=options.get("configuration_id"),
                                 glass=options.get("glass", "name"), catalog=catalog, read_back=options.get("read_back", True))
    return result.as_dict()


__all__ = ["EXPORT_OPTION_KEYS", "FORMAT_ALIASES", "SURFACE_TABLE_JSON", "WRITE_FORMATS", "ZEMAX_ZMX", "PrescriptionExport",
           "export_prescription", "export_prescription_json"]
