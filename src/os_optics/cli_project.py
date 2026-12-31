"""``os-optics capabilities``, ``os-optics project check PROJECT``, ``os-optics project update PROJECT --ops
OPS.json`` and ``os-optics project get PROJECT ADDRESS``: what this runtime offers, a Project's identity and check
without a run, headless Project edit operations from the shell (``os_optics.local.project_ops``) and any value of a
Project by its stable-id address (``os_optics.local.project_address``)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

USAGE_ERROR = 64
LOCAL_INPUT_ERROR = 65
PROJECT_ACCESS_BITS = 0o777
CAPABILITIES_DESCRIPTION = (
    "Print what this runtime is and offers as JSON (the same document as os_optics.local.json_api.capabilities()): engine "
    "version and build id, json_api version, the active catalog release with product counts per category, form and model "
    "kind, optical roles, DOF axes, target metrics with their units, example kinds, Project features, result queries and "
    "export kinds, the composition vocabularies, the Project edit operations (project_ops), the advisory warning codes of a "
    "check and the run freshness states and reasons. No network; without a catalog, catalog and catalog_version are null."
)
CHECK_DESCRIPTION = (
    "Check a Project without running it: the Project contract, then the same lowering a run performs (catalog binding, "
    "declared models, source physics, metrics, optical solids). Prints its identity -- project_hash (osc1) and "
    "engine_input_hash, the values a run records and 'results freshness' compares --, the catalog release and design intent, "
    "the budgets and numerical settings in force (compute_budget, numerical_settings), the catalog parts, the declared models, the optical-solid status and the advisory warnings: "
    "TARGET_INVALID, TARGET_PARAMETER_INVALID, UNKNOWN_SOURCE_REFERENCE (a target that cannot be read as written: the run "
    "reports it UNKNOWN with that code and evaluates everything else), TARGET_UNIT_MISMATCH (a "
    "target whose unit is not its metric's; the run reports that target's value in the metric's unit and does not compare its "
    "bounds; its status is UNKNOWN, and a target the "
    "run cannot evaluate at all keeps that outcome), "
    "SOURCE_WAVELENGTH_OUTSIDE_COMPONENT_BAND (no source line of the Project lies inside a component's model band, or a "
    "tabulated thin lens's or Faraday rotator's table domain: every beam that meets the component is outside its model, "
    "and the run reports MODEL_WAVELENGTH_OUTSIDE_BAND in "
    "model_scope_issues (for those two also as an Engine issue in issues; details.reported_in is then engine_issues); a "
    "component some source line fits has no warning, and the run reports the other lines that reach it), "
    "FRAME_SYMMETRY_DERIVED and DESIGN_GEOMETRY_EXTENDED (a declared model's stated frame symmetry, or a stated "
    "design_geometry that does not hold its surfaces: the derived symmetry, or an extended body of that kind that holds "
    "both, is used), INPUT_NOT_SIMULATED (an input "
    "the simulation does not read: a selected parameter that is not an attenuator position, an entry of the Project's materials "
    "list; the run's results are those of the Project without it) and SYSTEM_APERTURE_AXIS_MISMATCH (a declared system "
    "aperture, whose entrance pupil is perpendicular to design Z, that a Gaussian-beam field source does not propagate "
    "along, as after the design was turned: the pupil analyses, the cold stop, prescription export and the thermal sweep "
    "do not describe it; remove it with set_value system_aperture null or declare one that fits). Warnings never "
    "refuse a Project."
)
UPDATE_DESCRIPTION = (
    "Apply Project edit operations, including rigid transform, and check "
    "the result like 'project check'. OPS.json holds a JSON array of operations (or {\"ops\": [...]}), each {\"op\": NAME, "
    "...}: set_component_pose, set_source_model {instance_id, changes}, set_observation_pose, set_observation, set_target "
    "{target_id, changes}, set_retained_dof(s), set_component_product, set_component_model, set_design_intent, "
    "set_compute_budget {compute_budget: {max_interactions_per_path, max_paths, max_trace_steps, max_interference_pairs, "
    "max_return_analysis_work, pupil_ring_count, pupil_points_per_ring, max_scatter_origins, max_mesh_patches, "
    "max_lower_boxes, max_region_boxes, max_path_boxes, max_deeper_passes, max_emitter_samples, max_density_lines, "
    "max_density_rows, max_source_grid_samples, max_speckle_grid_samples, max_speckle_realizations, "
    "max_scatter_samples, max_lens_live_rays, max_fold_cones, max_fold_widenings, max_fold_levels, "
    "max_fold_child_pairs, max_fold_rounds, "
    "max_shg_panels_1d, max_shg_panels_2d, max_spot_pixels, max_coherence_intervals, max_gradient_points, "
    "max_axial_panels, max_combined_panels, max_gradient_segments, max_probe_paths, max_probe_steps} | null}, "
    "set_numerical_settings {numerical_settings: {power_epsilon_W, negligible_power_fraction, gaussian_*, interference_*, "
    "nonlinear_*, rating_*, capture_min_power_fraction, aperture_quad_sector_nodes, design_point: {...}} | null} (the "
    "validity limits, levels and match windows; 'capabilities' lists each with its meaning, preflight cost, default, unit and direction under "
    "numerical_settings.fields; the ranges are the Project schema's, os-optics schema project), "
    "add_/remove_component, add_/remove_observation, add_/remove_target, add_/update_/remove_optical_model, "
    "add_/update_/remove_model_material, add_/remove_model_coating, transform {selector, translation_mm, rotation, frame, "
    "pivot} and set_value {address, value} (any JSON value at a stable-id address such as "
    "optical_models/MODEL/model/surfaces/S2/radius_mm or components/L1/nominal_pose/position_mm/0, for every model kind; "
    "'project get' reads one; a refused address names the candidate ids); in 'changes' a null value removes that field "
    "('capabilities' lists the operations under project_ops; "
    "os_optics.local.project_ops documents each). set_component_pose (instance_id) and set_observation_pose (observation_id) "
    "set position_mm, an absolute orientation, or both. Give either quaternion_wxyz or rotation {axis, angle_deg}. "
    "Use the design frame, or the device frame for an attached plane. Use transform for a relative turn. "
    "The operations apply together or not at all, and the edited document is a "
    "Project or nothing is written. The check is reported, not required: the report's check.ok says whether a run accepts "
    "the edited Project and check.problems lists what it refuses (engine_input_hash, catalog_version and compute_budget are "
    "then null), so a design is built and repaired one edit at a time. --require-check refuses the update when the check "
    "does not pass. Without "
    "-o the updated Project is printed with the report; with -o it is written to that file (atomically; the input file is "
    "rewritten only when -o names it, and not at all when nothing changed) and the report is printed. --expect-hash refuses "
    "the update (PROJECT_CHANGED) when the Project's project_hash is not the one the operations were written against. "
    "Retries: absolute operations applied again change nothing (changed: false); an add of an item identical to the one "
    "already present is listed in already_present. transform is relative, and a list that adds an item and then changes "
    "or removes it is refused when applied again to its own result (DUPLICATE_ID / NOT_FOUND), so retry with "
    "--expect-hash: PROJECT_CHANGED then reports the current project_hash."
)

GET_DESCRIPTION = (
    "Print the value at ADDRESS in a Project as JSON. ADDRESS is a '/'-separated path whose list segments are the items' "
    "stable ids, never their positions: optical_models/MODEL/model/surfaces/S2/radius_mm, "
    "optical_models/UNIT/model/members/L2/pose, components/L1/nominal_pose/position_mm/0, observations/OBS/aperture, "
    "targets/T/maximum, configurations/CFG/component_poses/L2/nominal_pose; a list without ids (a position, a table's rows) "
    "takes a zero-based index. Every model kind and every field it has is addressed the same way. "
    "components/ID/model/... reads the model the component is simulated with: its declared model (write_address names "
    "optical_models/MODEL/model/..., where set_value edits it) or its product's model in the catalog release the "
    "Project pins (read-only: copy it into the Project with 'project model-from-catalog' to edit it). The report holds "
    "address, value, source (PROJECT, DECLARED_MODEL or CATALOG_MODEL), writable, write_address and project_hash. "
    "Change a value with 'project update' and the operation {\"op\": \"set_value\", \"address\": ..., \"value\": ...}."
)


def _out(document: object) -> None:
    print(json.dumps(document, indent=2, ensure_ascii=True))


PATTERN_DIR_HELP = ("the directory holding the Project's FILE modulator patterns (.npy files named by modulator_pattern.file_name, "
                    "checked against their SHA-256; default: the Project file's directory)")


def add_pattern_dir_argument(parser: argparse.ArgumentParser) -> None:
    """Add ``--pattern-dir`` (``pattern_directory``)."""

    parser.add_argument("--pattern-dir", metavar="DIR", help=PATTERN_DIR_HELP)


def pattern_directory(args: argparse.Namespace) -> Path | None:
    """Where a command reads the Project's ``FILE`` modulator patterns: ``--pattern-dir``, else the directory of the Project
    file (``None`` for a Project read from standard input)."""

    if getattr(args, "pattern_dir", None):
        return Path(args.pattern_dir)
    project = getattr(args, "project", None)
    return None if project in (None, "-") else Path(project).parent


def project_folder(args: argparse.Namespace) -> Path | None:
    """The folder of the Project file a command reads (``None`` for a Project read from standard input): the
    ``origin_dir`` a host's monitor provider is given (``os_optics.monitor_providers``)."""

    project = getattr(args, "project", None)
    return None if project in (None, "-") else Path(project).parent


def _capabilities(args: argparse.Namespace) -> int:
    from .local import json_api

    _out({key: value for key, value in json_api.capabilities().items() if key != "ok"})
    return 0


def _read_bytes(path: str, what: str) -> bytes | None:
    try:
        return sys.stdin.buffer.read() if path == "-" else Path(path).read_bytes()
    except OSError as exc:
        print(f"error: cannot read the {what}: {exc}", file=sys.stderr)
        return None


def _check(args: argparse.Namespace) -> int:
    from .local import json_api

    project = _read_bytes(args.project, "project")
    catalog = _read_bytes(args.catalog, "catalog") if args.catalog else None
    if project is None or (args.catalog and catalog is None):
        return USAGE_ERROR
    reply = json_api.check_project(project, catalog=catalog, pattern_dir=pattern_directory(args))
    if not reply["ok"]:
        _out({"status": "ERROR", "problems": reply["error"]["problems"],
              **({"optical_solids": reply["optical_solids"]} if reply.get("optical_solids") is not None else {})})
        return LOCAL_INPUT_ERROR
    solids = reply["optical_solids"]
    _out({
        "status": "ACCEPTED",
        "project_hash": reply["project_hash"],
        "engine_input_hash": reply["engine_input_hash"],
        "catalog_version": reply["catalog_version"],
        "design_intent": reply["design_intent"],
        "compute_budget": reply["compute_budget"],
        "numerical_settings": reply["numerical_settings"],
        "simulated_parts": [{"instance_id": p["instance_id"], "optical_sku": p["optical_sku"]} for p in reply["simulated_parts"]],
        "declared_models": reply["declared_models"],
        "optical_solids": None if solids is None else {"status": solids.get("status"), "issues": solids.get("issues", [])},
        "warnings": reply["warnings"],
        **({"configurations": [{**{k: v for k, v in row.items() if k != "optical_solids"},
                                "optical_solids": None if row["optical_solids"] is None else
                                {"status": row["optical_solids"].get("status"), "issues": row["optical_solids"].get("issues", [])}}
                               for row in reply["configurations"]]} if "configurations" in reply else {}),
    })
    return 0


def _same_file(a: str, b: str) -> bool:
    try:
        return Path(a).samefile(b)
    except OSError:
        return False


def _write_atomically(path: str | Path, data: bytes, *, mode: int | None = None) -> None:
    """Write ``data`` to a temporary file beside ``path``, then rename it over ``path`` (a reader never sees a part)."""

    target = Path(path)
    from tempfile import NamedTemporaryFile

    stream = NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(data)
        if mode is not None:
            temporary.chmod(mode)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def _write_project(path: str, document: Any) -> None:
    """Replace the Project at the destination, keeping a symlink and the existing file's access bits."""
    try:
        target = Path(path).resolve()
    except RuntimeError as exc:  # symlink loop on older Python
        raise OSError(str(exc)) from exc
    try:
        mode = target.stat().st_mode & PROJECT_ACCESS_BITS
    except FileNotFoundError:
        mode = None
    else:
        if not target.is_file():
            raise OSError(f"{target} is not a regular file")
    data = (json.dumps(document, indent=2, ensure_ascii=True) + "\n").encode("utf-8")
    _write_atomically(target, data, mode=mode if sys.platform != "win32" else None)


def _ops(data: bytes) -> Any:
    document = json.loads(data)
    if isinstance(document, dict) and set(document) == {"ops"}:
        return document["ops"]
    return document


def _update(args: argparse.Namespace) -> int:
    from .local.project_ops import ProjectUpdateError, update_project

    if args.project == "-" and args.ops == "-":
        print("error: the Project and the operations cannot both come from standard input", file=sys.stderr)
        return USAGE_ERROR
    project = _read_bytes(args.project, "project")
    ops_data = _read_bytes(args.ops, "operations")
    if project is None or ops_data is None:
        return USAGE_ERROR
    try:
        ops = _ops(ops_data)
    except (ValueError, RecursionError) as exc:
        print(f"error: the operations file is not JSON: {exc}", file=sys.stderr)
        return USAGE_ERROR
    try:
        update = update_project(project, ops, expected_project_hash=args.expect_hash, require_check=args.require_check,
                                pattern_dir=pattern_directory(args))
    except ProjectUpdateError as exc:
        _out({"status": "ERROR", "error": exc.as_dict()})
        return LOCAL_INPUT_ERROR
    report = update.as_dict()
    project_doc = report.pop("project")
    report.pop("optical_solids", None)
    written = False
    if args.out:
        unchanged_in_place = not update.changed and args.project != "-" and _same_file(args.out, args.project)
        if not unchanged_in_place:
            try:
                _write_project(args.out, project_doc)
            except OSError as exc:
                print(f"error: cannot write the Project: {exc}", file=sys.stderr)
                return USAGE_ERROR
            written = True
    document: dict[str, Any] = {"status": "UPDATED" if update.changed else "UNCHANGED", **report, "out": args.out, "project_written": written}
    if not args.out:
        document["project"] = project_doc
    _out(document)
    return 0


def _get(args: argparse.Namespace) -> int:
    from .local import json_api

    project = _read_bytes(args.project, "project")
    catalog = _read_bytes(args.catalog, "catalog") if args.catalog else None
    if project is None or (args.catalog and catalog is None):
        return USAGE_ERROR
    reply = json_api.read_project_value(project, args.address, args.model_kind, catalog=catalog)
    if not reply["ok"]:
        _out({"status": "ERROR", "error": reply["error"]})
        return LOCAL_INPUT_ERROR
    _out({"status": "OK", **{key: value for key, value in reply.items() if key != "ok"}})
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    """Add ``os-optics capabilities``."""

    capabilities = subparsers.add_parser("capabilities", help="print what this runtime offers (JSON): versions, catalog counts, roles, "
                                                              "metrics with units, operations, result queries",
                                         description=CAPABILITIES_DESCRIPTION, epilog="exit codes: 0 = printed")
    capabilities.set_defaults(handler=_capabilities)


def register_project(project_commands: argparse._SubParsersAction) -> None:
    """Add ``os-optics project check``, ``os-optics project update`` and ``os-optics project get``."""

    check = project_commands.add_parser("check", help="check a Project without running it: identity, problems, advisory warnings",
                                        description=CHECK_DESCRIPTION,
                                        epilog="exit codes: 0 = accepted (warnings may be listed), 64 = unreadable file, 65 = refused "
                                               "(JSON with status ERROR and the problems)")
    check.add_argument("project", help="path to a Project JSON file ('-' = standard input)")
    check.add_argument("--catalog", help="check against this public optical catalog JSON instead of the release the Project pins")
    add_pattern_dir_argument(check)
    check.set_defaults(handler=_check)
    update = project_commands.add_parser("update", help="apply headless Project edit operations and report the check of the result",
                                         description=UPDATE_DESCRIPTION,
                                         epilog="exit codes: 0 = updated or unchanged (check.ok says whether a run accepts the "
                                                "Project), 64 = unreadable / unwritable file or operations "
                                                "that are not JSON, 65 = refused (JSON error: PROJECT_OP_INVALID with op_index and "
                                                "op_code, PROJECT_REJECTED with the problems of a document that is no Project or, with "
                                                "--require-check, of the check, PROJECT_CHANGED with the current "
                                                "project_hash); nothing is written on a refusal")
    update.add_argument("project", help="path to a Project JSON file ('-' = standard input)")
    update.add_argument("--ops", required=True, help="JSON file with the operations ('-' = standard input)")
    update.add_argument("--expect-hash", help="refuse unless the Project's project_hash is this one (PROJECT_CHANGED)")
    update.add_argument("--require-check", action="store_true", help="refuse the update (PROJECT_REJECTED) when the check does not "
                        "accept the edited Project")
    update.add_argument("-o", "--out", help="write the updated Project here (may be the input file) instead of printing it")
    add_pattern_dir_argument(update)
    update.set_defaults(handler=_update)
    get = project_commands.add_parser("get", help="print the value at a stable-id address of a Project (JSON)", description=GET_DESCRIPTION,
                                      epilog="exit codes: 0 = printed, 64 = unreadable file, 65 = refused (JSON with status ERROR: "
                                             "ADDRESS_INVALID, ADDRESS_NOT_FOUND with the candidates the container holds, or "
                                             "LOCAL_RUN_ERROR with the problems of the document or the catalog)")
    get.add_argument("project", help="path to a Project JSON file ('-' = standard input)")
    get.add_argument("address", help="e.g. optical_models/objective/model/surfaces/S2/radius_mm")
    get.add_argument("--catalog", help="read a catalog component's model from this public optical catalog JSON instead of the "
                                       "release the Project pins")
    get.add_argument("--model-kind", help="simulation model kind of a catalog component whose product publishes several")
    get.set_defaults(handler=_get)
