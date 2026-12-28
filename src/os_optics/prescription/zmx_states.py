"""Write a ZMX configuration table and check the actual combined file against every requested state."""
from __future__ import annotations

from dataclasses import replace

from pydantic import ValidationError

from .errors import PrescriptionImportError
from .export import READER, ZEMAX_ZMX, PrescriptionExport, _ReadBack, _report, _strict, export_prescription
from .export_report import DEGRADED, REFUSED, ExportCode as C, ExportEntry
from .glass import _Catalog
from .project import _read_project_text
from .surface_table import load
from .zmx_writer import NEWLINE, _w


def _combine(states, active):
    """Only vary the operands the reader supports. Read-back detects any other differences."""
    tables = [state.table for state in states]
    rows = [f"MNUM {len(states)} {active}"]

    def cells(operand, target, values):
        if len(set(values)) == 1:
            return
        for i, value in enumerate(values, 1):
            rows.append(f'{operand} {target} {i} {_w(value)} 0 0 0 1 1 1 0 0 "" 0')

    if all(t.aperture_value is not None for t in tables):
        cells("APER", 0, [t.aperture_value for t in tables])
    for i, points in enumerate(zip(*(t.fields for t in tables)), 1):
        cells("XFIE", i, [p[0] for p in points])
        cells("YFIE", i, [p[1] for p in points])
    for i, faces in enumerate(zip(*(t.surfaces for t in tables)), 1):
        if all(s.thickness_mm is not None for s in faces):
            cells("THIC", i, [s.thickness_mm for s in faces])
    if len(rows) == 1:
        # Even identical states must all be present, including their configuration numbers.
        rows.extend(f'MOFF 0 {i} "" 0 0 0 1 1 0 0.0 "" 0' for i in range(1, len(states) + 1))
    return states[active - 1].text + NEWLINE.join(rows) + NEWLINE


def export_states(project, glass, catalog):
    from ..local.catalog import load_public_catalog

    entries = []
    document = None
    summary = {"reader": READER, "independent": False, "opened": False, "configurations": {}}

    def result(text=None):
        report = _report(ZEMAX_ZMX, None, entries, None, text is not None, summary, document)
        return PrescriptionExport(ZEMAX_ZMX, text, report)

    try:
        document = load(project)
    except (ValidationError, TypeError, ValueError) as exc:
        entries.append(ExportEntry(C.PROJECT_INVALID, REFUSED, str(exc)))
        return result()
    configs = document.configurations or ()
    active = next((i for i, c in enumerate(configs, 1) if not (
        c.component_poses or c.source_models or c.observation_poses or c.system_aperture)), None)
    if len(configs) < 2 or active is None:
        entries.append(ExportEntry(C.CONFIGURATION_REQUIRED, REFUSED, "a zoom table needs at least two states, "
                                   "including the nominal Project without optical overrides", "configurations"))
        return result()
    materials = _Catalog(catalog if catalog is not None else load_public_catalog, "catalog")
    states = []
    for config in configs:
        cid = config.configuration_id
        state = export_prescription(document, configuration_id=cid, glass=glass, catalog=materials.get, read_back=False)
        states.append(state)
        for item in state.report["entries"]:
            if item["code"] != C.CONFIGURATION_SELECTED:
                entry = ExportEntry(**{**item, "code": C(item["code"])})
                where = f"{cid}/{entry.where}" if entry.where else cid
                entries.append(replace(entry, where=where))
        if config.numerical_settings or config.compute_budget:
            entries.append(ExportEntry(C.READBACK_DIFFERS, REFUSED, "ZMX cannot carry per-state numerical settings "
                                       "or computation budgets", cid, "configurations"))
    if any(e.status == REFUSED for e in entries):
        return result()
    text = _combine(states, active)
    try:
        reopened = _read_project_text(text, ".zmx", materials, "refuse")
    except (PrescriptionImportError, ValidationError) as exc:
        entries.append(ExportEntry(C.READBACK_FAILED, REFUSED, str(exc), "configurations"))
        return result()
    summary.update(opened=True, active_configuration=configs[active - 1].configuration_id)
    for config, state, other in zip(configs, states, reopened.configurations, strict=True):
        cid = config.configuration_id
        check = _ReadBack(document, state.table, materials, cid, strict=True)
        check.compare(reopened.configured(other.configuration_id))
        check.summary["reopened_configuration"] = other.configuration_id
        check.summary["prescription_hash_equal"] = (
            check.summary.get("prescription_hash") == state.report["identity"]["prescription_hash"])
        summary["configurations"][cid] = check.summary
        if (config.configuration_id, config.label) != (other.configuration_id, other.label):
            entries.append(ExportEntry(C.DESCRIPTION_CHANGED, DEGRADED,
                                       f"{config.label!r} reopens as {other.configuration_id} ({other.label!r})",
                                       cid, "configurations"))
        for entry in _strict(check.entries, check.summary, cid):
            entries.append(replace(entry, where=f"{cid}/{entry.where}" if entry.where else cid))
    entries = _strict(entries, {}, None)
    return result(None if any(e.status == REFUSED for e in entries) else text)
