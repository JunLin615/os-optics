"""Local CLI for digest-pinned, replayable board compositions."""

from pathlib import Path


def command(args):
    from .assembly_plan.component_trials import TrialError, encode, parse_object
    from .assembly_plan.composition import CompositionPlanner
    from .assembly_plan.contract import AssemblyPlanError
    from .catalog.errors import CatalogError
    from .cli_assembly_plan import INPUT_REFUSED, _component_document, _out, _write_iris_files
    from .local import LocalRunError

    try:
        planner = CompositionPlanner(
            _component_document(args.mechanical),
            Path(args.catalog).read_bytes(),
            Path(args.library).read_bytes(),
            trusted_sha256=args.library_sha256,
            plan=args.plan,
        )
        outputs = {}
        if args.action == "list":
            result = planner.candidates(args.sku)
        else:
            if args.action in ("edit", "reopen"):
                saved = parse_object(Path(args.snapshot).read_bytes())
            if args.action == "reopen":
                result = planner.reopen(saved)
            else:
                request = parse_object(Path(args.request).read_bytes())
                result = (
                    planner.edit(saved, request, expected_base=args.expected_base)
                    if args.action == "edit"
                    else planner.solve(request)
                )
                if args.out:
                    outputs[Path(args.out)] = encode(result) + b"\n"
            if args.html:
                from .viewer.model import view_document
                from .viewer.page import standalone_html

                if Path(args.html).resolve() in {p.resolve() for p in outputs}:
                    raise TrialError("DISTINCT_OUTPUTS_REQUIRED")
                outputs[Path(args.html)] = standalone_html(view_document(planner.scene(result)))
            if outputs:
                _write_iris_files(outputs)
    except TrialError as exc:
        _out({"status": "ERROR", "error": {"code": exc.code, "details": exc.details}})
        return INPUT_REFUSED
    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        OverflowError,
        RecursionError,
        AssemblyPlanError,
        CatalogError,
        LocalRunError,
    ) as exc:
        _out({"status": "ERROR", "error": {"code": "INVALID_COMPOSITION_INPUT", "message": str(exc)}})
        return INPUT_REFUSED
    _out(result)
    return 0


def register(add):
    root = add(
        "compose",
        "combine reviewed local assemblies on one board",
        command,
        "Compute an offline trial extension. No purchase or publication output.",
    )
    actions = root.add_subparsers(dest="action", required=True)
    for action in ("list", "solve", "edit", "reopen"):
        p = actions.add_parser(action)
        p.add_argument("--library", required=True, help="reviewed composition inputs")
        p.add_argument("--library-sha256", required=True, help="independent digest of the reviewed inputs")
        p.add_argument("--mechanical", help="mechanical catalog file (default active)")
        p.add_argument("--catalog", required=True, help="optical catalog file")
        p.add_argument("--plan", help="existing ordinary assembly plan directory")
        if action == "list":
            p.add_argument("--sku")
            continue
        if action in ("edit", "reopen"):
            p.add_argument("snapshot")
        if action == "edit":
            p.add_argument("--expected-base", required=True, help="digest of the composition being edited")
        if action != "reopen":
            p.add_argument("--request", required=True)
            p.add_argument("--out")
        p.add_argument("--html", help="write an offline Viewer page")
