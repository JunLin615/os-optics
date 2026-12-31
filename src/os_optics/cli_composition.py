"""Local CLI for digest-pinned, replayable board compositions."""

from pathlib import Path


def _require_catalog(stored):
    from .assembly_plan.component_trials import TrialError

    if stored is None:
        raise TrialError("ASSEMBLY_CATALOG_NOT_AVAILABLE", remedy="Sync matching catalogs with os-optics catalog sync.")
    return stored


def optical_bytes(path=None):
    """Use the locally active release. Reopening an assembly must not trigger an optical refresh."""
    from .assembly_plan.component_trials import TrialError
    from .catalog.store import CatalogStore

    if path is not None:
        return Path(path).read_bytes()
    store = CatalogStore.from_environment()
    active = store.read_state().active_release
    if active is None:
        raise TrialError("OPTICAL_CATALOG_REQUIRED", remedy="Run catalog sync or pass --catalog FILE.")
    return store.read_release(active)


def planner_for(mechanical, optical, *, library=None, pin=None, plan=None):
    from .assembly_plan.component_trials import TrialError
    from .assembly_plan.composition import CompositionPlanner

    if library is not None or pin is not None:
        if not library or not pin:
            raise TrialError("COMPOSITION_LIBRARY_REQUIRED", remedy="Supply both --library and --library-sha256.")
        raw = Path(library).read_bytes()
    else:
        from .catalog.assembly_catalog import load_assembly_catalog

        raw, pin = _require_catalog(load_assembly_catalog(mechanical, optical))
    return CompositionPlanner(mechanical, optical, raw, trusted_sha256=pin, plan=plan)


def replay_planner(mechanical, optical, saved, *, plan=None):
    """Only read-only replay may automatically select explicitly archived inputs."""
    from .assembly_plan.composition import CompositionPlanner
    from .catalog.assembly_catalog import load_replay_catalog

    bindings = saved.get("bindings")
    if not isinstance(bindings, dict) or not isinstance(bindings.get("library_sha256"), str):
        raise ValueError("STALE_OR_INCONSISTENT_COMPOSITION")
    raw, pin, archived = _require_catalog(load_replay_catalog(mechanical, optical, bindings["library_sha256"]))
    return CompositionPlanner(mechanical, optical, raw, trusted_sha256=pin, plan=plan), archived


def command(args):
    from .assembly_plan.component_trials import TrialError, encode, parse_object
    from .assembly_plan.contract import AssemblyPlanError
    from .catalog.errors import CatalogError
    from .cli_assembly_plan import INPUT_REFUSED, _component_document, _out, _write_iris_files
    from .local import LocalRunError

    planner = None
    try:
        automatic = args.action not in ("edit", "reopen") and not (args.plan or args.library or args.catalog)
        mechanical = _component_document(args.mechanical, automatic=automatic)
        optical = optical_bytes(args.catalog)
        if args.action in ("edit", "reopen"):
            saved = parse_object(Path(args.snapshot).read_bytes())
        if args.action == "reopen" and args.library is None and args.library_sha256 is None:
            planner, _ = replay_planner(mechanical, optical, saved, plan=args.plan)
        else:
            planner = planner_for(mechanical, optical, library=args.library, pin=args.library_sha256, plan=args.plan)
        outputs = {}
        if args.action == "list":
            result = planner.candidates(args.sku, instance=args.instance, geometry_only=args.geometry_only,
                                        observation=args.observation)
        elif args.action == "optimize":
            from .cli_assembly_plan import write_proposal

            result = write_proposal(planner, parse_object(Path(args.request).read_bytes()), args.out)
        else:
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
        error = {"code": exc.code, "details": exc.details}
        if exc.details.get("failures"):
            from .assembly_plan.composition_feedback import blockers

            base = planner.native[0] if planner and planner.native else None
            error["diagnosis"] = blockers(exc.code, exc.details, base)
        _out({"status": "ERROR", "error": error})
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
        "combine synchronized assembly choices on one board",
        command,
        "Compute an offline trial extension. No purchase or publication output.",
    )
    actions = root.add_subparsers(dest="action", required=True)
    for action in ("list", "solve", "edit", "reopen", "optimize"):
        p = actions.add_parser(action)
        p.add_argument("--library", help="override the synchronized choices with a reviewed file")
        p.add_argument("--library-sha256", help="independent digest required with --library")
        p.add_argument("--mechanical", help="mechanical catalog file (default active)")
        p.add_argument("--catalog", help="optical catalog file (default active)")
        p.add_argument("--plan", required=action == "optimize", help="existing ordinary assembly plan directory")
        if action == "optimize":
            p.add_argument("--request", required=True, help="bounded frame search and composition choices")
            p.add_argument("--out", required=True, help="new proposal directory including a replayed plan and snapshot")
            continue
        if action == "list":
            p.add_argument("--sku")
            p.add_argument("--instance", help="screen choices for an existing target in --plan without changing it")
            p.add_argument("--observation", help="locate a terminal observation and list screen and adapter choices in --plan")
            p.add_argument("--geometry-only", action="store_true",
                           help="limit --instance to explicit previews of orderable bare optics without supply claims")
            continue
        if action in ("edit", "reopen"):
            p.add_argument("snapshot")
        if action == "edit":
            p.add_argument("--expected-base", required=True, help="digest of the composition being edited")
        if action != "reopen":
            p.add_argument("--request", required=True)
            p.add_argument("--out")
        p.add_argument("--html", help="write an offline Viewer page")
