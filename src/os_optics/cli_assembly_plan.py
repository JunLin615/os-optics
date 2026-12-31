"""``os-optics assembly plan ...``: a local assembly plan of a Project, on this device, without a token or a network
connection (DESIGN 3.1). ``derive`` writes a plan directory, ``show`` / ``history`` read it, ``check`` re-checks a
revision, ``edit`` applies plan ops as one new revision, ``preview`` writes the LOCAL_PLAN Assembly Preview Package,
``draw`` the assembly drawing of your design, ``bom`` the design BOM or the purchase BOM (the body ``os-optics order
quote`` sends), ``run-optics`` runs the plan's Project and binds the run. A plan puts the Project's design +Z axis
along lab height. The plan of a Project with configurations mounts its base geometry (``CONFIGURATION_NOT_SELECTED``);
``derive`` prints the commands that plan one configuration from its own run, and ``derive --configuration ID`` plans one
directly. A plan of one configuration records it (``bindings.project.configuration_id``), and the summaries state it. Every printed command (``next``,
``next_argv``, ``next_commands``) comes from the recovery operation, ``cli_plan_recovery``.

Every command prints one JSON document. Exit codes: 0 = done, plan READY or READY_WITH_WARNINGS; 1 = done, plan
HAS_ERRORS (the revision / output is written); 2 = done, plan INCOMPLETE (written; ``draw``: the diagnostic sheet);
64 = usage error, an unreadable or unwritable file; 65 = input refused (an invalid Project or op, no mechanical
catalog; a plan of a Project with configurations to ``run-optics``; a run of a Project's configurations as ``--run``;
``draw``: ``PLAN_HAS_FINDINGS``, ``DRAWING_NOTHING_TO_DIMENSION``, a failed
layout check without ``--diagnostic``), nothing written; 66 = the plan directory is inconsistent; 70 = internal error;
130 = interrupted.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

USAGE_ERROR = 64
INPUT_REFUSED = 65
PLAN_DIR_INCONSISTENT = 66
STATE_EXIT = {"READY": 0, "READY_WITH_WARNINGS": 0, "HAS_ERRORS": 1, "INCOMPLETE": 2}
DEFAULT_TIME_LIMIT_S = 120.0
DEFAULT_TABLE_PITCH_MM = 25.0
DEFAULT_TABLE_EDGE_MM = 12.5
DEFAULT_TABLE_THREAD = "M6"
#: Mechanical codes of a file that cannot be read (a usage error, not a refused input).
UNREADABLE_CODES = ("MECHANICAL_FILE_UNREADABLE",)
SUMMARY_SEVERITIES = ("ERROR", "UNKNOWN", "WARNING")

PLAN_DESCRIPTION = (
    "A local assembly plan of a Project: which mount, post, holder and board hole hold each optic, who supplies each "
    "part and what you buy. Everything runs on this device from the public optical catalog and the public mechanical "
    "catalog ('os-optics catalog sync', or --mechanical FILE / OS_OPTICS_MECHANICAL_CATALOG for your own documents); no "
    "token, no network. A plan directory holds every revision (revisions/r0001.json ...), the Projects they bind, the "
    "journal (history.jsonl) and plan.json, a copy of the head. Typical flow: derive -> show -> edit (move an optic, swap "
    "hardware, set supply and purchase) -> check -> preview / draw -> bom --purchase -> 'os-optics order quote BOM.json'. "
    "The plan puts the Project's design +Z axis along lab height; parts you place yourself are checked against the board "
    "(PLACEMENT_* findings). A Project with configurations: the plan mounts its base geometry (finding "
    "CONFIGURATION_NOT_SELECTED) and run-optics refuses it; see run-optics --help. derive --configuration ID plans one "
    "configuration, and the plan records it (configuration_id). Why draw refuses a plan: see draw --help. "
    "The commands an output prints to run next (next) come as argument lists too (next_argv) and as the text for each shell "
    "(next_commands, next_shells); they name the --catalog and --mechanical files you gave and the settings the plan "
    "records (customer table, beam height, board-size limit), and next_note says what they cannot do."
)
PLAN_EPILOG = ("exit codes: 0 = done, plan READY or READY_WITH_WARNINGS; 1 = plan HAS_ERRORS (written); 2 = plan INCOMPLETE "
               "(written; draw: diagnostic sheet); 64 = usage / unreadable or unwritable file; 65 = refused, no new revision; "
               "66 = plan directory inconsistent; 70 = internal error; 130 = interrupted")
DRAW_EPILOG = ("exit codes: 0 = the Detailed drawing; 2 = a diagnostic sheet (--diagnostic, plan or layout checks did not pass); "
               "64 = usage / unreadable or unwritable file; 65 = refused, no drawing files written (opening the plan may "
               "restore plan.json). See error.code PLAN_HAS_FINDINGS "
               "(the plan has ERROR or UNKNOWN findings, listed in error.details.findings), "
               "DRAWING_NOTHING_TO_DIMENSION "
               "(only the board remains or no feature matches a drawing rule. See error.details.reason and "
               "error.details.remedy, which is null if there is no suggested change. "
               "error.details.mountable names the optics a re-derive with the same --mechanical catalog would mount. "
               "Follow error.details.next / error.details.next_argv / error.details.next_commands. They can offer an edit of the drawn plan (--expect-base its "
               "content_digest, --require-check) that lets OpenSci supply and mount them on the plan's own board, keeping "
               "the board, recorded derive settings, each optic's place and bound optics run, then the draw. With "
               "--revision N other than the head, only read-only commands for revision N and a draw of the head appear), "
               "DRAWING_REFUSED_VALIDATION_FAILED / DRAWING_REFUSED_VALIDATION_INCONCLUSIVE (the layout check, without "
               "--diagnostic); 66 = plan directory inconsistent; 70 = internal error; 130 = interrupted")


def _out(doc: Any) -> None:
    from .cli import _json_out

    _json_out(doc)


def _note(text: str) -> None:
    sys.stderr.write(text.rstrip("\n") + "\n")


def _error(exc: Any) -> int:
    from .assembly_plan.contract import AssemblyPlanErrorCode

    error = exc.as_dict()
    _out({"status": "ERROR", "error": error})
    if exc.code is AssemblyPlanErrorCode.PLAN_DIR_INCONSISTENT:
        return PLAN_DIR_INCONSISTENT
    if (exc.details or {}).get("mechanical_code") in UNREADABLE_CODES:
        return USAGE_ERROR
    return INPUT_REFUSED


def _state_exit(revision: Any) -> int:
    return STATE_EXIT[revision.status.state.value]


def _findings_summary(findings: Any) -> list[dict[str, Any]]:
    return [{"finding_id": f.finding_id, "code": f.code.value, "severity": f.severity.value, "item_ids": list(f.item_ids),
             **({"interface": f.interface.value} if f.interface is not None else {}),
             **({"rule": f.details["rule"]} if "rule" in f.details else {})}
            for f in findings if f.severity.value in SUMMARY_SEVERITIES]


def _collision_summary(revision: Any) -> dict[str, str]:
    pin = revision.derive_options.collision_sha256
    return {} if pin is None else {"collision_sha256": pin}


def _summary(revision: Any, plan_dir: Any, *, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    board = revision.item(revision.board_item_id)
    anchors = [i.design_instance_id for i in revision.items if i.design_instance_id and i.mounting
               and i.mounting.value == "ANCHOR" and i.identity.opensci_sku]
    discovery = {"support_search": {"instances": anchors,
                  "command": "os-optics assembly plan compose list --plan PLAN --instance ID",
                  "requires": "SYNCHRONIZED_ASSEMBLY_CATALOG"}} if anchors and plan_dir is not None else {}
    return {**_collision_summary(revision), "plan_dir": None if plan_dir is None else str(plan_dir), "plan_id": revision.plan_id, "revision": revision.revision,
            "origin": revision.origin.value, "content_digest": revision.content_digest, "status": revision.status.state.value,
            "optics_results": revision.status.optics_results.value,
            "layout_validation": None if revision.status.layout_validation is None else revision.status.layout_validation.status.value,
            "counts": revision.status.counts.model_dump(mode="json"), "findings": _findings_summary(revision.findings),
            "items": len(revision.items), "board": board.identity.opensci_sku if board is not None else None,
            **_configuration(revision), **discovery, **(extra or {})}


def _configuration(revision: Any) -> dict[str, Any]:
    """``{"configuration_id": ID}`` of a revision that mounts one configuration of a Project, else nothing."""

    configuration_id = revision.bindings.project.configuration_id
    return {} if configuration_id is None else {"configuration_id": configuration_id}


def _guard(work):
    def run(args: argparse.Namespace) -> int:
        from .assembly_plan.contract import AssemblyPlanError
        from .assembly_plan.mechanical import MechanicalCatalogError

        try:
            return work(args)
        except AssemblyPlanError as exc:
            return _error(exc)
        except MechanicalCatalogError as exc:
            _out({"status": "ERROR", "error": exc.as_dict()})
            return USAGE_ERROR if exc.code.value in UNREADABLE_CODES else INPUT_REFUSED
        except OSError as exc:
            _note(f"error: {exc}")
            return USAGE_ERROR

    return run


def _catalog(args: argparse.Namespace) -> Any:
    from .cli import _read

    if not getattr(args, "catalog", None):
        return None
    data = _read(args.catalog, "catalog")
    if data is None:
        raise OSError(f"cannot read the catalog file {args.catalog}")
    return data


def report_plan_recovery(number: int) -> None:
    _note(f"restored plan.json from the journal's head revision {number}")


def _open(args: argparse.Namespace) -> Any:
    from .assembly_plan import open_plan

    return open_plan(args.plan_dir, catalog=_catalog(args), mechanical=getattr(args, "mechanical", None),
                     on_recovery=report_plan_recovery)


# ------------------------------------------------------------------------------------------------ commands


def _recorded_options(args: argparse.Namespace) -> tuple[dict[str, Any] | None, list[str], int | None]:
    """The derive settings the ``--from`` plan's head records (none without ``--from``, with ``--no-inherit`` or when the
    plan does not open: the derive then reports that itself), an empty list for the names of those kept, and the revision.
    The customer-owned optics leave out those the head now supplies from OpenSci."""

    if not args.from_plan or args.no_inherit:
        return None, [], None
    from .assembly_plan import open_plan
    from .assembly_plan.contract import AssemblyPlanError

    try:
        head = open_plan(args.from_plan, mechanical=args.mechanical or None, on_recovery=report_plan_recovery).head
    except (AssemblyPlanError, OSError, ValueError):
        return None, [], None
    recorded = head.derive_options.model_dump(mode="json")
    # (an optic a later edit supplies from OpenSci is no longer the customer's: the same rule as the printed commands)
    opensci = {item.design_instance_id for item in head.items
               if item.role.value == "OPTIC" and item.supply.value == "OPENSCI" and item.design_instance_id is not None}
    recorded["customer_owned"] = [instance for instance in recorded.get("customer_owned") or () if instance not in opensci]
    return recorded, [], head.revision


def _derive(args: argparse.Namespace) -> int:
    from .assembly_plan import derive_plan
    from .assembly_plan.contract import AssemblyPlanErrorCode
    from .cli import _read

    data = _read(args.project, "project")
    if data is None:
        return USAGE_ERROR
    recorded, inherited, base_revision = _recorded_options(args)
    options: dict[str, Any] = {}
    if args.time_limit is not None:
        options["time_limit_s"] = args.time_limit if args.time_limit > 0 else None
    elif recorded is not None:
        options["time_limit_s"] = recorded["budget"].get("time_limit_s")
        if options["time_limit_s"] != DEFAULT_TIME_LIMIT_S:
            inherited.append("time limit")
    else:
        options["time_limit_s"] = DEFAULT_TIME_LIMIT_S
    for key, flag, label in (("max_board_size_mm", args.max_board_size_mm, "board-size limit"),
                             ("beam_height_mm", args.beam_height_mm, "beam height")):
        if flag is not None:
            options[key] = list(flag) if isinstance(flag, list) else flag
        elif recorded is not None and recorded.get(key) is not None:
            options[key] = recorded[key]
            inherited.append(label)
    table_flags = {"pitch_mm": args.table_pitch_mm, "edge_offset_mm": args.table_edge_offset_mm, "thread": args.table_thread,
                   "thickness_mm": args.table_thickness_mm}
    recorded_table = None if recorded is None else recorded.get("customer_table")
    if args.customer_table or recorded_table:
        # (a table flag overrides that one setting of the recorded table; a new table takes the defaults for the rest)
        base = dict(recorded_table or {})
        if not args.customer_table:
            inherited.append("customer table")
        elif not recorded_table:
            base = {"pitch_mm": DEFAULT_TABLE_PITCH_MM, "edge_offset_mm": DEFAULT_TABLE_EDGE_MM, "thread": DEFAULT_TABLE_THREAD}
        if args.customer_table:
            base.update(size_x_mm=args.customer_table[0], size_y_mm=args.customer_table[1])
        base.update({key: value for key, value in table_flags.items() if value is not None})
        options["customer_table"] = base
    elif args.table_thickness_mm is not None:
        _note("error: --table-thickness-mm requires --customer-table X Y")
        return USAGE_ERROR
    if args.translation_stage:
        from .assembly_plan.contract import StageRequestV1
        from .assembly_plan.translation_stage_plan import parse_stage_json

        try:
            options["translation_stage"] = StageRequestV1.model_validate(
                parse_stage_json(Path(args.translation_stage).read_bytes())).model_dump(mode="json", exclude_none=True)
        except (OSError, ValueError) as exc:
            _note(f"error: invalid --translation-stage: {exc}")
            return USAGE_ERROR
    if args.customer_owned:
        options["customer_owned"] = sorted(set(args.customer_owned))
    elif recorded is not None and recorded.get("customer_owned"):
        options["customer_owned"] = list(recorded["customer_owned"])
        inherited.append("customer-owned optics")
    if inherited:
        _note(f"derive --from: kept the settings of {args.from_plan} revision {base_revision}: {', '.join(inherited)} "
              "(a flag changes one; --no-inherit derives with only the flags given)")
    out = args.out if args.out else (args.from_plan if args.from_plan else None)
    if out is None:
        _note("error: give --out PLAN_DIR (or --from PLAN_DIR to derive that plan again)")
        return USAGE_ERROR
    from .assembly_plan.contract import AssemblyPlanError
    from .cli_plan_recovery import inputs_of, next_payload, recovery_argvs, run_directory_argvs, settings_argv, summary_tail

    inputs = inputs_of(args)
    try:
        collision = None
        if args.collision is not None:
            collision = _read(args.collision, "collision")
            if collision is None:
                return USAGE_ERROR
        result = derive_plan(data, collision=collision, collision_sha256=args.collision_sha256, out_dir=out,
                             run=args.run, from_plan=args.from_plan, mechanical=args.mechanical or None,
                             catalog=_catalog(args), options=options, plan_id=args.plan_id, on_recovery=report_plan_recovery,
                             configuration_id=args.configuration_id)
    except AssemblyPlanError as exc:
        if (exc.details or {}).get("location") == "customer_table.thread":
            _note(f"error: --table-thread {options['customer_table'].get('thread')!r}: {exc.message}")
            _error(exc)
            return USAGE_ERROR
        if exc.code is AssemblyPlanErrorCode.RUN_HAS_CONFIGURATIONS:
            own = list(dict.fromkeys(args.customer_owned or ()))
            recovery = run_directory_argvs(exc, args.run, "derive", inputs=inputs, from_plan=args.from_plan,
                                           settings=settings_argv(options, customer_owned=own), plan_id=args.plan_id,
                                           collision=args.collision, collision_sha256=args.collision_sha256)
            exc.details.update(next_payload(recovery.argvs, recovery.note))
        raise
    revision = result.revision
    if args.json:
        _out(revision.payload())
    else:
        recovery = recovery_argvs(result.plan_dir, head=revision, project=result.project, inputs=inputs, configurations=True)
        drawing = result.check.drawability
        recovery.extend(summary_tail(result.plan_dir, inputs, drawable=drawing["drawable"]))
        _out(_summary(revision, result.plan_dir, extra={**drawing, **next_payload(recovery.argvs, recovery.note)}))
    return _state_exit(revision)


def _items(revision: Any) -> list[dict[str, Any]]:
    from .assembly_plan.interfaces import chain_items

    rows = []
    for item in revision.items:
        row = {"item_id": item.item_id, "role": item.role.value, "identity": item.identity.opensci_sku or item.identity.kind.value,
               "display_name": item.identity.display_name, "supply": item.supply.value,
               "purchase": item.purchase.model_dump(mode="json"), "pinned": item.pinned}
        if item.design_instance_id is not None:
            row["design_instance_id"] = item.design_instance_id
        if item.mounting is not None:
            row["mounting"] = item.mounting.value
            chain = chain_items(revision, item.item_id)
            if chain:
                row["chain"] = [chain[r].item_id for r in sorted(chain, key=lambda r: ("MOUNT", "POST", "POST_HOLDER", "FORK_CLAMP").index(r.value))]
            if item.placement is not None and item.placement.ranges:
                row["ranges"] = [r.model_dump(mode="json", exclude_none=True) for r in item.placement.ranges]
        if item.stage is not None:
            row["stage"] = item.stage.model_dump(mode="json")
            row["ranges"] = [r.model_dump(mode="json", exclude_none=True) for r in item.placement.ranges]
        if item.placement is not None and item.placement.fixation is not None:
            row["hole"] = list(item.placement.fixation.board_holes[0])
        rows.append(row)
    return rows


def _show(args: argparse.Namespace) -> int:
    plan = _open(args)
    revision = plan.revision(args.revision)
    if args.json:
        _out(revision.payload())
    else:
        from .cli_plan_recovery import inputs_of, reopened_configurations

        recovery = reopened_configurations(plan, revision, inputs_of(args))
        doc = _summary(revision, plan.path, extra={"head": plan.head.revision, **recovery})
        if args.items:
            doc["items"] = _items(revision)
        _out(doc)
    return _state_exit(revision)


def _alternatives(args: argparse.Namespace) -> int:
    from .assembly_plan.alternatives import alternatives

    plan = _open(args)
    base = plan.head
    result = alternatives(base, plan.context(base), args.instance, fixations=args.fixations, mounts=args.mount or ())
    _out(result)
    return INPUT_REFUSED if "reason" in result else 0


def _check(args: argparse.Namespace) -> int:
    from .assembly import tolerances_with
    from .cli_plan_recovery import inputs_of, next_payload, reopened_configurations, run_directory_argvs

    plan = _open(args)
    try:
        tolerances = tolerances_with(dict(args.tolerance or ())) if args.tolerance else None
    except ValueError as exc:
        _note(f"error: --tolerance: {exc}")
        return USAGE_ERROR
    from .assembly_plan.contract import AssemblyPlanError, AssemblyPlanErrorCode

    target = plan.revision(args.revision)
    try:
        outcome = plan.check(target.revision, mechanical=args.mechanical or None, run=args.run, tolerances=tolerances)
    except AssemblyPlanError as exc:
        if exc.code is AssemblyPlanErrorCode.RUN_HAS_CONFIGURATIONS:
            recovery = run_directory_argvs(exc, args.run, "check", inputs=inputs_of(args), plan_dir=plan.path,
                                           revision=args.revision, tolerances=list(args.tolerance or ()))
            exc.details.update(next_payload(recovery.argvs, recovery.note))
        raise
    revision = outcome.revision(target)
    extra = {**outcome.drawability, **reopened_configurations(plan, revision, inputs_of(args))}
    document = {"plan": {**_collision_summary(revision), "plan_dir": str(plan.path), "plan_id": revision.plan_id, "revision": revision.revision,
                         "content_digest": revision.content_digest, **_configuration(revision)},
                "status": revision.status.model_dump(mode="json", exclude_none=True),
                "findings": [f.model_dump(mode="json", exclude_none=True) for f in revision.findings],
                "layout_validation": None if outcome.validation is None else outcome.validation.payload(),
                "optics_freshness": outcome.freshness, **extra}
    if args.out:
        Path(args.out).write_text(json.dumps(document, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")
    _out(document if args.json else _summary(revision, plan.path, extra={"recorded_status": target.status.state.value,
                                                                        "out": args.out, **extra}))
    return _state_exit(revision)


def _ops_of(args: argparse.Namespace) -> list[Any] | None:
    ops: list[Any] = []
    if args.ops:
        try:
            document = json.loads(Path(args.ops).read_bytes())
        except (OSError, ValueError) as exc:
            _note(f"error: cannot read --ops {args.ops}: {exc}")
            return None
        ops += document["ops"] if isinstance(document, dict) and "ops" in document else (document if isinstance(document, list) else [document])
    for text in args.op or ():
        try:
            ops.append(json.loads(text))
        except ValueError as exc:
            _note(f"error: --op is one JSON object: {exc}")
            return None
    if not ops:
        _note("error: give --ops OPS.json or --op JSON")
        return None
    return ops


def _edit(args: argparse.Namespace) -> int:
    ops = _ops_of(args)
    if ops is None:
        return USAGE_ERROR
    plan = _open(args)
    result = plan.edit(ops, op_id=args.op_id, expected_base=args.expect_base, require_check=args.require_check,
                       mechanical=args.mechanical or None)
    written = None
    if args.write_project and result.result.project_changed:
        Path(args.write_project).write_text(json.dumps(result.project.payload(), indent=2, sort_keys=True, ensure_ascii=True) + "\n",
                                            encoding="utf-8")
        written = args.write_project
    call = result.result.model_dump(mode="json", exclude_none=True)
    call["project_written"] = written
    if not args.json:
        call["findings"] = _findings_summary(result.revision.findings)
        call["status"] = result.revision.status.state.value
    _out(call)
    return _state_exit(result.revision)


def _history(args: argparse.Namespace) -> int:
    plan = _open(args)
    lines = plan.history(args.op_id, args.limit)
    _out({"plan_dir": str(plan.path), "head": plan.head.revision,
          "lines": [line.model_dump(mode="json", exclude_none=True) for line in lines]})
    return 0


def _preview(args: argparse.Namespace) -> int:
    from .assembly_plan import plan_preview

    plan = _open(args)
    revision = plan.revision(args.revision)
    outcome = plan.check(revision.revision, mechanical=args.mechanical or None)
    package = plan_preview(plan, revision=revision.revision, out=args.out, as_directory=args.dir, mechanical=args.mechanical or None)
    checked = outcome.revision(revision)
    _out({**_summary(checked, plan.path), "out": args.out, "package_content_hash": package.content_hash,
          "manifest_schema_version": package.manifest.schema_version, "parts": len(package.scene.parts)})
    return _state_exit(checked)


def _drawing_next(plan: Any, args: argparse.Namespace, details: dict[str, Any]) -> dict[str, Any]:
    """The printed commands after a ``DRAWING_NOTHING_TO_DIMENSION`` refusal (``cli_plan_recovery``): at the head, the
    guarded edit that mounts the ``mountable`` optics (rebinding the catalogs first when the head is bound to other ones
    than the draw's), applied in memory first (``pre_apply``) with the draw's own inputs; for a historical revision,
    read-only commands for it."""

    from .assembly_plan.interfaces import catalog_binding_changes
    from .cli_plan_recovery import (CommandInputs, bound_run_record, inputs_of, next_payload, policy_budget_of, pre_apply,
                                    recovery_argvs, recovery_ops)

    head = plan.head
    drawn = plan.revision(args.revision)
    mountable = list(details.get("mountable") or ())
    mechanical = args.mechanical or None
    inputs = inputs_of(args)
    pre_applied = record = budget = None
    rebind = False
    if drawn.revision == head.revision and mountable:
        rebind = bool(catalog_binding_changes(head, plan.context(head, mechanical=mechanical)))
        pre_applied = pre_apply(plan, head, recovery_ops(mountable, rebind=rebind), mechanical)
        if not pre_applied.applies:
            record = bound_run_record(plan, head)
            sources = plan.sources(head, mechanical)
            budget = policy_budget_of(sources)
            if sources.embedded_collision:
                # A separate plan has no --from binding. Repeat the resolved files even if the active release changed.
                inputs = CommandInputs(inputs.catalog, tuple(d.location for d in sources.documents if d.location))
    recovery = recovery_argvs(plan.path, head=head, project=None, inputs=inputs, drawn=drawn, mountable=mountable,
                              pre_applied=pre_applied, run_record=record, policy_budget=budget, rebind=rebind)
    return next_payload(recovery.argvs, recovery.note)


def _draw(args: argparse.Namespace) -> int:
    from .assembly_drawing import AssemblyDrawingError
    from .assembly_plan import plan_drawing
    from .assembly_plan.contract import AssemblyPlanError, AssemblyPlanErrorCode

    plan = _open(args)
    try:
        outcome = plan_drawing(plan, args.out, locale=args.locale, diagnostic=args.diagnostic, revision=args.revision,
                               mechanical=args.mechanical or None)
    except AssemblyDrawingError as exc:
        _out({"status": "ERROR", "error": exc.as_dict()})
        return INPUT_REFUSED
    except AssemblyPlanError as exc:
        if exc.code is not AssemblyPlanErrorCode.DRAWING_NOTHING_TO_DIMENSION:
            raise
        exc.details.update(_drawing_next(plan, args, exc.details))
        raise
    _out({**outcome.summary(), "out": args.out})
    return outcome.exit_code


def _bom(args: argparse.Namespace) -> int:
    from .assembly_plan import design_bom, purchase_bom

    plan = _open(args)
    if args.design:
        document, report = design_bom(plan, revision=args.revision), None
    else:
        document, report = purchase_bom(plan, revision=args.revision, schema_version=args.schema_version)
    text = json.dumps(document, indent=2, sort_keys=False, ensure_ascii=True) + "\n"
    for warning in (report or {}).get("warnings", ()):
        _note(f"warning: {warning}")
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    if args.report and report is not None:
        Path(args.report).write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    if args.out:
        _out({"out": args.out, "kind": "design" if args.design else "purchase",
              **({"report": report} if report is not None else {"lines": len(document["lines"]),
                                                                  "bom_digest": document["bom_digest"]}),
              **({"next_command": f"os-optics order quote {args.out}"} if not args.design else {})})
    else:
        _out(document if report is None else {"bom": document, "report": report})
    return 0


def _run_optics(args: argparse.Namespace) -> int:
    from .assembly_plan.contract import AssemblyPlanError, AssemblyPlanErrorCode
    from .assembly_plan.interfaces import configuration_details
    from .local import LocalRunError, run_optical_project
    from .run_control import RunStopped

    plan = _open(args)
    head = plan.head
    if args.revision is not None and args.revision != head.revision:
        _note("error: run-optics binds the run to the head revision; give no --revision or the head's number")
        return USAGE_ERROR
    project = plan.project(head)
    if project.configurations:
        from .assembly_plan.mechanical.model import MechanicalCatalogError
        from .cli_plan_recovery import inputs_of, next_payload, policy_budget_of, recovery_argvs

        try:  # the budget only words a note: the refusal does not wait for mechanical documents
            budget = policy_budget_of(plan.sources(head, args.mechanical or None))
        except (AssemblyPlanError, MechanicalCatalogError):
            budget = None
        recovery = recovery_argvs(plan.path, head=head, project=project, inputs=inputs_of(args), configurations=True,
                                  policy_budget=budget)
        raise AssemblyPlanError(AssemblyPlanErrorCode.CONFIGURATION_NOT_SELECTED,
                                "The plan's Project declares configurations and the plan mounts its base geometry, which is "
                                "the geometry of none of their runs; nothing was run. Plan one configuration (details.next): "
                                "run every configuration once, then derive the plan of each from its own Project and run.",
                                {**configuration_details(project), **next_payload(recovery.argvs, recovery.note)})
    context = plan.context(head, mechanical=args.mechanical or None)
    try:
        run = run_optical_project(project, catalog=context.catalog, output_dir=args.out, pattern_dir=args.pattern_dir)
    except LocalRunError as exc:
        _out(exc.as_dict())
        return INPUT_REFUSED
    except RunStopped:
        _note("the optics run stopped; the plan is unchanged")
        return INPUT_REFUSED
    result = plan.bind_run(args.out, mechanical=args.mechanical or None)
    revision = result.revision
    _out(_summary(revision, plan.path, extra={"run_dir": args.out, "run_status": run.status.value,
                                              "local_validation_hash": run.local_validation.record_hash()}))
    return _state_exit(revision)


# ------------------------------------------------------------------------------------------------ registration


def _common(parser: argparse.ArgumentParser, *, revision: bool = True) -> None:
    parser.add_argument("--mechanical", action="append", metavar="FILE",
                        help="a public mechanical catalog document to use (repeatable: one OPENSCI document and your USER "
                             "documents); default: OS_OPTICS_MECHANICAL_CATALOG, the plan's own copies, the local catalog store")
    parser.add_argument("--catalog", help="use this public optical catalog JSON instead of the release the plan binds")
    if revision:
        parser.add_argument("--revision", type=int, metavar="N", help="the revision to use (default: the head)")


def write_proposal(planner, request, out):
    """Stage a replayed proposal beside its requested destination."""
    from tempfile import TemporaryDirectory

    from .assembly_plan.board_bundle import stage_proposal
    from .assembly_plan.board_search import optimize
    from .assembly_plan.component_trials import TrialError

    if planner.path is None:
        raise TrialError("BASE_PLAN_REQUIRED")
    destination = Path(out).absolute()
    if destination.exists() or destination.is_symlink() or Path(planner.path).resolve() in destination.resolve().parents:
        raise TrialError("NEW_OUTPUT_DIRECTORY_REQUIRED")
    report, snapshot = optimize(planner, request)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        folder = Path(temporary) / "proposal"
        stage_proposal(planner, report, snapshot, request, folder)
        if destination.exists() or destination.is_symlink():
            raise TrialError("NEW_OUTPUT_DIRECTORY_REQUIRED")
        folder.rename(destination)
    return report


def _write_iris_files(files: dict[Path, bytes]) -> None:
    """Stage each output beside its destination. Never replace a concurrent writer's file."""
    from contextlib import ExitStack
    from tempfile import NamedTemporaryFile

    with ExitStack() as cleanup:
        staged = {}
        for path, data in files.items():
            with NamedTemporaryFile(dir=path.parent, delete=False) as output:
                temp = Path(output.name)
                cleanup.callback(temp.unlink, missing_ok=True)
                output.write(data)
                staged[path] = temp
        created = []
        try:
            for path, temp in staged.items():
                path.hardlink_to(temp)
                created.append(path)
        except BaseException:
            for path in created:
                if path.exists() and path.samefile(staged[path]):
                    path.unlink()
            raise


def _component_document(path: str | None, *, automatic: bool = True) -> bytes:
    """A component snapshot binds exactly one catalog, never a partial merge."""
    if path is not None:
        return Path(path).read_bytes()
    from .assembly_plan.mechanical import canonical_mechanical_bytes
    from .catalog.mechanical import resolve_sources

    documents = resolve_sources(automatic=automatic).require().documents
    if len(documents) != 1:
        raise ValueError("a component trial needs one catalog, pass --mechanical FILE")
    return canonical_mechanical_bytes(documents[0].document)


def _translation_stage(args: argparse.Namespace) -> int:
    from .assembly_plan.translation_stage_plan import TranslationStagePlanner, parse_stage_json
    from .local import LocalRunError

    paths = [Path(p) for p in (args.out, args.html, args.project_out) if p]
    if (len({p.resolve() for p in paths}) != len(paths)
            or any(p.exists() or p.is_symlink() or not p.parent.is_dir() for p in paths)):
        _note("error: use distinct new files for stage outputs")
        return USAGE_ERROR
    try:
        planner = TranslationStagePlanner(
            _component_document(args.mechanical, automatic=not args.reopen),
            Path(args.project).read_bytes() if args.project else None, args.observation,
        )
        request = parse_stage_json(Path(args.request).read_bytes())
        snapshot = (planner.reopen(parse_stage_json(Path(args.reopen).read_bytes()), request)
                    if args.reopen else planner.plan(request))
        files = {}
        if args.out:
            files[Path(args.out)] = (json.dumps(snapshot, indent=2, allow_nan=False) + "\n").encode()
        if args.project_out:
            trial = planner.optical_project(snapshot, request)
            files[Path(args.project_out)] = (json.dumps(trial, indent=2, allow_nan=False) + "\n").encode()
        if args.html:
            from .viewer.model import view_document
            from .viewer.page import standalone_html

            files[Path(args.html)] = standalone_html(view_document(planner.scene(snapshot, request)))
        _write_iris_files(files)
    except (ValueError, LocalRunError, OverflowError) as error:
        _out({"status": "ERROR", "error": str(error)})
        return INPUT_REFUSED
    _out(snapshot)
    return 0


def _laser_clamp(args: argparse.Namespace) -> int:
    from .assembly_plan.laser_clamp_plan import LaserClampPlanner, parse_laser_clamp_json
    from .local import LocalRunError

    if args.section and not args.html:
        _note("error: --section requires --html")
        return USAGE_ERROR
    if args.out and args.html and Path(args.out).resolve() == Path(args.html).resolve():
        _note("error: --out and --html require distinct new files")
        return USAGE_ERROR

    try:
        mechanical = _component_document(args.mechanical, automatic=not args.reopen)
        planner = LaserClampPlanner(mechanical, Path(args.project).read_bytes(), args.instance)
        fields = parse_laser_clamp_json(Path(args.request or args.reopen).read_bytes())
        snapshot = planner.plan(fields) if args.request else planner.reopen(fields)
        files = {}
        if args.out:
            files[Path(args.out)] = (json.dumps(snapshot, indent=2, allow_nan=False) + "\n").encode()
        if args.html:
            from .viewer.model import view_document
            from .viewer.page import standalone_html

            files[Path(args.html)] = standalone_html(view_document(planner.scene(snapshot, section=args.section)))
        _write_iris_files(files)
    except (ValueError, LocalRunError) as error:
        _out({"status": "ERROR", "error": str(error)})
        return INPUT_REFUSED
    _out(snapshot)
    return 0


def _iris(args: argparse.Namespace) -> int:
    from .assembly_plan.iris_plan import IrisPlanner, parse_iris_json
    from .local import LocalRunError

    resize = args.diameter_mm is not None
    if ((args.edit or resize) and not args.reopen or resize != bool(args.project_out)
            or args.section and not args.viewer):
        _note("error: edit or resize a reopened plan, pair --diameter-mm with --project-out, use --section with --viewer")
        return USAGE_ERROR
    outputs = [Path(p) for p in (args.out, args.project_out, args.viewer) if p]
    if (len({p.resolve() for p in outputs}) != len(outputs)
            or any(p.exists() or p.is_symlink() or not p.parent.is_dir() for p in outputs)):
        _note("error: use distinct new files in existing directories")
        return USAGE_ERROR
    try:
        mechanical = _component_document(args.mechanical, automatic=not args.reopen)
        planner = IrisPlanner(mechanical, Path(args.project).read_bytes(), args.instance)
        if args.request:
            plan = planner.derive(parse_iris_json(Path(args.request).read_bytes()))
        else:
            saved = parse_iris_json(Path(args.reopen).read_bytes())
            if resize:
                project, plan = planner.resize(saved, args.diameter_mm)
                planner = IrisPlanner(mechanical, project, args.instance)
            elif args.edit:
                plan = planner.edit(saved, parse_iris_json(Path(args.edit).read_bytes()))
            else:
                plan = planner.reopen(saved)
        if args.viewer:
            from .viewer.model import view_document
            from .viewer.page import standalone_html

            html = standalone_html(view_document(planner.scene(plan, section=args.section)))
        files = {}
        if resize:
            files[Path(args.project_out)] = project + b"\n"
        if args.out:
            files[Path(args.out)] = (json.dumps(plan, indent=2, allow_nan=False) + "\n").encode()
        if args.viewer:
            files[Path(args.viewer)] = html
        _write_iris_files(files)
    except (ValueError, LocalRunError) as error:
        _out({"status": "ERROR", "error": str(error)})
        return INPUT_REFUSED
    _out(plan)
    return 0


def _tube(args: argparse.Namespace) -> int:
    from .assembly_plan.tube_plan import TubePlanner

    if (args.edit and not args.reopen) or (args.section and not args.viewer):
        _note("error: --edit requires --reopen and --section requires --viewer")
        return USAGE_ERROR
    outputs = [Path(p) for p in (args.out, args.viewer) if p]
    if len({p.resolve() for p in outputs}) != len(outputs) or any(p.exists() for p in outputs):
        _note("error: use distinct, new output files")
        return USAGE_ERROR
    try:
        mechanical = _component_document(args.mechanical, automatic=not args.reopen and not args.catalog)
        planner = TubePlanner(mechanical, Path(args.catalog).read_bytes() if args.catalog else None,
                              project=Path(args.project).read_bytes() if args.project else None, instance=args.instance)
        if args.reopen:
            saved = json.loads(Path(args.reopen).read_bytes())
            plan = planner.edit(saved, json.loads(Path(args.edit).read_bytes())) if args.edit else planner.reopen(saved)
        else:
            plan = planner.derive(planner.request(json.loads(Path(args.request).read_bytes())))
        if args.viewer:
            from .viewer.model import view_document
            from .viewer.page import standalone_html

            html = standalone_html(view_document(planner.scene(plan, section=args.section)))
        if args.out:
            with Path(args.out).open("x", encoding="utf-8") as target:
                json.dump(plan, target, indent=2, allow_nan=False)
                target.write("\n")
        if args.viewer:
            with Path(args.viewer).open("xb") as page:
                page.write(html)
    except ValueError as error:
        _out({"status": "ERROR", "error": str(error)})
        return INPUT_REFUSED
    _out(plan)
    return 0


def register(assembly: Any) -> None:
    """Add ``assembly plan ...`` to the ``assembly`` subcommands."""

    from .cli import add_tolerance_argument

    p_plan = assembly.add_parser("plan", help="a local assembly plan: derive, show, check, edit, sequence, preview, draw, bom, run-optics "
                                              "(no token, no network)", description=PLAN_DESCRIPTION, epilog=PLAN_EPILOG)
    sub = p_plan.add_subparsers(dest="plan_command", required=True)

    def add(name: str, help_text: str, work, epilog: str = PLAN_EPILOG) -> argparse.ArgumentParser:
        parser = sub.add_parser(name, help=help_text, description=help_text, epilog=epilog)
        parser.set_defaults(handler=_guard(work))
        return parser

    from . import cli_component, cli_composition, cli_sequence
    cli_composition.register(add)
    cli_component.register(add)
    cli_sequence.register(add, _common)

    stage = add("translation-stage", "try a manual stage and a virtual payload on four board holes", _translation_stage)
    stage.add_argument("--mechanical", help="local 1.2 or 1.3 catalog (defaults to the synchronized catalog)")
    stage.add_argument("--request", required=True, help="original stage and motion choices JSON, also for reopen")
    stage.add_argument("--reopen", help="saved plan JSON to compare with a fresh solution")
    stage.add_argument("--project", help="reference Project with a sampling plane at the payload anchor")
    stage.add_argument("--observation", help="observation ID to move with the payload")
    stage.add_argument("--project-out", help="new trial Project JSON with the translated observation")
    stage.add_argument("--out", help="new plan JSON")
    stage.add_argument("--html", help="new standalone Viewer HTML")
    laser = add("laser-clamp", "bind one Project light source to a local dual-ring clamp (nominal trial only)", _laser_clamp)
    source = laser.add_mutually_exclusive_group(required=True)
    source.add_argument("--request", help="housing and mechanical choices JSON")
    source.add_argument("--reopen", help="saved laser clamp plan JSON to verify")
    laser.add_argument("--mechanical", help="local 1.2 or 1.3 catalog (defaults to the synchronized catalog)")
    laser.add_argument("--project", required=True, help="Project containing the light source")
    laser.add_argument("--instance", required=True, help="source instance in the Project")
    laser.add_argument("--out", help="new plan JSON file")
    laser.add_argument("--html", help="new standalone Viewer HTML file")
    laser.add_argument("--section", action="store_true", help="section the clamp assembly along the optical axis")
    iris = add("iris", "bind one circular Project aperture to a local iris support (nominal trial only)", _iris)
    source = iris.add_mutually_exclusive_group(required=True)
    source.add_argument("--request", help="mechanical choices JSON, without pose or opening")
    source.add_argument("--reopen", help="saved iris plan JSON to verify against its Project and catalog")
    iris.add_argument("--mechanical", help="local 1.2 or 1.3 catalog (defaults to the synchronized catalog)")
    iris.add_argument("--project", required=True, help="Project containing the aperture stop")
    iris.add_argument("--instance", required=True, help="aperture instance in the Project")
    change = iris.add_mutually_exclusive_group()
    change.add_argument("--edit", help="mechanical patch JSON applied to a verified plan")
    change.add_argument("--diameter-mm", help="resize the bound aperture in a new Project")
    iris.add_argument("--project-out", help="new Project file for --diameter-mm")
    iris.add_argument("--out", help="new plan JSON file")
    iris.add_argument("--viewer", help="new standalone Viewer HTML file")
    iris.add_argument("--section", action="store_true", help="section the iris, stud and support")
    tube = add("tube", "derive or recheck a local single-tube support plan (nominal trial only)", _tube)
    source = tube.add_mutually_exclusive_group(required=True)
    source.add_argument("--request", help="tube request JSON")
    source.add_argument("--reopen", help="saved 1.1 tube plan JSON to verify")
    tube.add_argument("--mechanical", help="local 1.2 or 1.3 catalog (defaults to the synchronized catalog)")
    tube.add_argument("--catalog", help="optical product catalog (defaults to the project or active release)")
    tube.add_argument("--project", help="Project containing the lens to hold")
    tube.add_argument("--instance", help="lens instance in --project, providing the frame and product")
    tube.add_argument("--edit", help="request fields to change after verification, as a JSON file")
    tube.add_argument("--out", help="new plan JSON file")
    tube.add_argument("--viewer", help="new standalone Viewer HTML file")
    tube.add_argument("--section", action="store_true", help="cut the tube and jaw open in the viewer")
    derive = add("derive", "derive a plan of a Project into a new plan directory (or again into --from PLAN_DIR)", _derive)
    derive.add_argument("project", help="the Project JSON file")
    derive.add_argument("--out", help="the plan directory to write (absent or empty)")
    derive.add_argument("--from", dest="from_plan", metavar="PLAN_DIR",
                        help="derive again from this plan: its item ids, supply, purchase and pinned hardware are kept "
                             "(written into PLAN_DIR itself unless --out names a new directory)")
    derive.add_argument("--run", metavar="RUN_DIR", help="bind this optics run (a 'project run --out-dir' directory); a run of "
                                                         "a Project's configurations holds one run per configuration in "
                                                         "RUN_DIR/configurations/ID: give that directory, with its project.json "
                                                         "as the Project (the plan records ID), or RUN_DIR with --configuration ID")
    derive.add_argument("--configuration", dest="configuration_id", metavar="ID",
                        help="plan this configuration of a Project that declares configurations (its component poses): the "
                             "plan records it; --run may then be the whole 'project run' directory (its "
                             "configurations/ID is bound) or that configuration's own run")
    derive.add_argument("--customer-owned", action="append", metavar="INSTANCE_ID", help="a design instance you supply (repeatable)")
    derive.add_argument("--max-board-size-mm", nargs=2, type=float, metavar=("X", "Y"),
                        help="the largest board the derive may choose")
    derive.add_argument("--translation-stage", metavar="FILE", help="local manual-stage request for a free observation")
    derive.add_argument("--collision", metavar="FILE",
                        help="verified collision geometry for older mechanical catalogs only. Schema 1.3 uses its own bodies automatically")
    derive.add_argument("--collision-sha256", metavar="SHA256", help="independently verified SHA-256 of --collision")
    derive.add_argument("--beam-height-mm", type=float,
                        help="the lab height of design z = 0 above the board (the Project's design +Z is lab height); "
                             "change it when a placement finding lists BEAM_HEIGHT in details.changes")
    derive.add_argument("--customer-table", nargs=2, type=float, metavar=("X", "Y"),
                        help="place the plan on your own optical table of this size instead of an OpenSci breadboard")
    derive.add_argument("--table-pitch-mm", type=float, help=f"customer table hole pitch (default {DEFAULT_TABLE_PITCH_MM:g} mm)")
    derive.add_argument("--table-edge-offset-mm", type=float,
                        help=f"customer table edge to first hole (default {DEFAULT_TABLE_EDGE_MM:g} mm)")
    derive.add_argument("--table-thread",
                        help="customer table thread (default M6). Write 1/4-20 for a 1-4-20 interface designation")
    derive.add_argument("--table-thickness-mm", type=float,
                        help="customer table thickness below the mounting surface at lab z = 0 (default 12.7 mm)")
    derive.add_argument("--time-limit", type=float, metavar="S",
                        help="stop the hardware search after S seconds with the best candidate (SEARCH_BUDGET_EXHAUSTED); "
                             "0 = only the work budget (default 120)")
    derive.add_argument("--no-inherit", action="store_true",
                        help="with --from: derive with only the flags given, not the base plan's recorded table, beam height, "
                             "board-size limit, time limit and customer-owned optics")
    derive.add_argument("--plan-id", help="the plan id (default: derived from the inputs)")
    derive.add_argument("--json", action="store_true", help="print the revision document. The default summary reports "
                        "drawable and offers draw only when true. See drawing_refusal and, for missing dimensions, remedy.")
    _common(derive, revision=False)

    show = add("show", "verify the plan directory and print a revision (default the head)", _show)
    show.add_argument("plan_dir")
    show.add_argument("--items", action="store_true", help="list every item with its supply, purchase, chain and ranges")
    show.add_argument("--json", action="store_true", help="print the whole revision document")
    _common(show)

    trial = add("alternatives", "check proposed mount swaps or fixing holes without editing the ordinary plan",
                _alternatives, "Each proposal starts at base_digest. Check overlays and user constraints separately.")
    trial.add_argument("plan_dir")
    trial.add_argument("--instance", required=True, help="Project instance of an optic on an ordinary support")
    options = trial.add_mutually_exclusive_group(required=True)
    options.add_argument("--fixations", action="store_true", help="try other reachable holes on the existing fork")
    options.add_argument("--mount", action="append", metavar="SKU", help="try this mount and refit its chain (repeatable)")
    _common(trial, revision=False)

    check = add("check", "re-check a revision with this Engine and the supplied catalogs (history is unchanged)", _check)
    check.add_argument("plan_dir")
    check.add_argument("--run", metavar="RUN_DIR", help="report the optics freshness against this run (a run of a Project's "
                                                        "configurations: give one configuration's RUN_DIR/configurations/ID)")
    check.add_argument("--out", help="write the check result to this file. Both outputs report drawable, with drawing_refusal "
                       "if false and remedy for missing dimensions.")
    check.add_argument("--json", action="store_true", help="print the whole check result")
    add_tolerance_argument(check)
    _common(check)

    edit = add("edit", "apply plan ops as one new revision (atomic; journaled with its op id)", _edit)
    edit.add_argument("plan_dir")
    edit.add_argument("--ops", metavar="OPS.json", help="a JSON list of ops (or {\"ops\": [...]})")
    edit.add_argument("--op", action="append", metavar="JSON", help="one op as JSON (repeatable), e.g. "
                      "'{\"op\": \"set_hardware\", \"item_id\": \"mnt-2\", \"opensci_sku\": \"OS-MECH-...\"}'")
    edit.add_argument("--op-id", help="the id of this edit: the same id with the same ops is answered from the journal")
    edit.add_argument("--expect-base", metavar="DIGEST", help="refuse the edit unless the head's content_digest is DIGEST")
    edit.add_argument("--require-check", action="store_true", help="refuse an edit that adds an ERROR or UNKNOWN finding")
    edit.add_argument("--write-project", metavar="FILE", help="write the edited Project here when the edit moved an optic")
    edit.add_argument("--json", action="store_true", help="print every finding in full")
    _common(edit, revision=False)

    history = add("history", "print the plan's journal (oldest first)", _history)
    history.add_argument("plan_dir")
    history.add_argument("--op-id", help="only the lines of this op id")
    history.add_argument("--limit", type=int, help="the last N lines")
    _common(history, revision=False)

    preview = add("preview", "write the LOCAL_PLAN Assembly Preview Package of a revision", _preview)
    preview.add_argument("plan_dir")
    preview.add_argument("--out", required=True, help="the package .zip (or, with --dir, a directory)")
    preview.add_argument("--dir", action="store_true", help="write the package files into a directory instead of a .zip")
    _common(preview)

    draw = add("draw", "draw the assembly drawing of your design (SVG, PDF, result, manifest; never uploaded): it "
                       "dimensions the OpenSci hardware that holds your optics on the board", _draw, DRAW_EPILOG)
    draw.add_argument("plan_dir")
    draw.add_argument("--out", required=True, help="the output directory (the four drawing files, preview.zip, assembly-detail.json)")
    draw.add_argument("--locale", choices=("en", "zh-CN"), default="en")
    draw.add_argument("--diagnostic", action="store_true",
                      help="draw a plan whose plan or layout checks did not pass as a diagnostic sheet (exit 2)")
    _common(draw)

    bom = add("bom", "write the design BOM or the purchase BOM ('os-optics order quote' sends the purchase BOM as it is)", _bom)
    bom.add_argument("plan_dir")
    kind = bom.add_mutually_exclusive_group(required=True)
    kind.add_argument("--design", action="store_true", help="every item of the plan, grouped into lines D1..Dn")
    kind.add_argument("--purchase", action="store_true", help="what you buy: PLAN and SPARE lines L1..Ln")
    bom.add_argument("--out", help="write the BOM here (default: print it)")
    bom.add_argument("--report", help="purchase: write the report (source revision, excluded items) here")
    bom.add_argument("--schema-version", choices=("2", "1"), default="2",
                     help="purchase: 2 (default) or 1 (spares merged, for a service that reads only version 1)")
    _common(bom)

    run = add("run-optics", "run the plan's Project on this device and bind the run (a new revision); a plan of a Project "
                            "with configurations mounts its base geometry and is refused (65, CONFIGURATION_NOT_SELECTED, "
                            "whose error.details.next / error.details.next_argv plan one configuration with the --catalog and --mechanical files "
                            "given and the plan's recorded derive settings)", _run_optics)
    run.add_argument("plan_dir")
    run.add_argument("--out", required=True, metavar="RUN_DIR", help="the run directory to write")
    run.add_argument("--pattern-dir", metavar="DIR", help="the directory holding the FILE modulator patterns of the Project (.npy files "
                     "named by modulator_pattern.file_name; a plan holds no pattern file)")
    _common(run)


__all__ = ["register"]
