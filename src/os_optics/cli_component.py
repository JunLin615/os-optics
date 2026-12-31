"""Offline CLI for deciding between reviewed, explicitly bounded component trials."""

import json
import os
from pathlib import Path


def _inventory(args, saved=None):
    from .assembly_plan.component_trials import ComponentTrials, TrialError
    from .cli_assembly_plan import _component_document
    from .cli_composition import optical_bytes, planner_for

    library = args.library or os.environ.get("OS_OPTICS_COMPONENT_LIBRARY")
    pin = args.library_sha256 or os.environ.get("OS_OPTICS_COMPONENT_SHA256")
    if library is None and pin is None:
        planner = planner_for(_component_document(args.mechanical, automatic=saved is None and not args.catalog),
                              optical_bytes(args.catalog))
        if args.action == "list":
            return planner
        return planner.component(saved.get("sku") if saved is not None else args.sku)
    if not library or not pin:
        raise TrialError(
            "COMPONENT_LIBRARY_REQUIRED",
            remedy="Provide the reviewed --library file and its independent --library-sha256.",
        )
    mechanical = _component_document(args.mechanical, automatic=False)
    optical = optical_bytes(args.catalog)
    return ComponentTrials(mechanical, optical, Path(library).read_bytes(), trusted_sha256=pin)


def command(args):
    from .assembly_plan.component_trials import TrialError, encode, parse_object
    from .assembly_plan.composition import CompositionPlanner
    from .catalog.errors import CatalogError
    from .cli_assembly_plan import INPUT_REFUSED, _out, _write_iris_files
    from .local import LocalRunError

    try:
        for option, value in vars(args).items():
            if isinstance(value, str) and not value.strip():
                raise TrialError("EMPTY_COMPONENT_ARGUMENT", field=option)
        saved = parse_object(Path(args.snapshot).read_bytes()) if args.action == "reopen" else None
        trials = _inventory(args, saved)
        if args.action == "list":
            candidates = trials.component_candidates if isinstance(trials, CompositionPlanner) else trials.candidates
            result = candidates(
                kind=args.kind, match=parse_object(args.match) if args.match is not None else None
            )
        elif args.action == "show":
            result = trials.inspect(args.sku, args.case)
            if args.request_out or args.project_out:
                if not args.case:
                    raise TrialError("COMPONENT_CASE_REQUIRED")
                request, project = trials.inputs(args.sku, args.case)
                if args.project_out and project is None:
                    raise TrialError("COMPONENT_HAS_NO_PROJECT_TARGET")
                outputs = [
                    (Path(p), encode(obj) + b"\n")
                    for p, obj in ((args.request_out, request), (args.project_out, project))
                    if p
                ]
                if len({p.resolve() for p, _ in outputs}) != len(outputs):
                    raise TrialError("DISTINCT_OUTPUTS_REQUIRED")
                _write_iris_files(dict(outputs))
        elif args.action == "solve":
            request = parse_object(Path(args.request).read_bytes()) if args.request else None
            project = parse_object(Path(args.project).read_bytes()) if args.project else None
            result = trials.solve(
                args.sku, args.case, request=request, project=project, instance=args.instance,
                place=args.place, thickness_mm=args.thickness_mm, geometry_only=args.geometry_only,
                endpoint_mm=args.endpoint_mm, spot_yz_mm=args.spot_yz_mm, beam_mm=args.beam_mm,
            )
            if args.out:
                _write_iris_files({Path(args.out): (json.dumps(result, indent=2, allow_nan=False) + "\n").encode()})
        else:
            project = parse_object(Path(args.project).read_bytes()) if args.project else None
            result = trials.reopen(saved, project=project)
    except TrialError as exc:
        _out({"status": "ERROR", "error": {"code": exc.code, "details": exc.details}})
        return INPUT_REFUSED
    except (ValueError, OverflowError, RecursionError, KeyError, TypeError, CatalogError, LocalRunError) as exc:
        _out({"status": "ERROR", "error": {"code": "INVALID_COMPONENT_INPUT", "message": str(exc)}})
        return INPUT_REFUSED
    _out(result)
    return 0


def register(add):
    from .assembly_plan.component_trials import KINDS

    root = add(
        "component",
        "find, inspect and recompute local component trials",
        command,
        "Select a configuration explicitly. A trial has a design BOM and no purchase lines.",
    )
    actions = root.add_subparsers(dest="action", required=True)

    def action(name, help_text):
        p = actions.add_parser(name, help=help_text, description=help_text)
        p.add_argument("--library", help="reviewed trial inputs (default OS_OPTICS_COMPONENT_LIBRARY or catalog sync)")
        p.add_argument("--library-sha256", help="independent review SHA-256 (default OS_OPTICS_COMPONENT_SHA256)")
        p.add_argument("--mechanical", help="local 1.3 base, defaults to the synchronized mechanical catalog")
        p.add_argument("--catalog", help="optical catalog file, defaults to the active local release")
        return p

    query = action("list", "find candidates and available case IDs")
    query.add_argument("--kind", choices=KINDS)
    query.add_argument(
        "--match",
        metavar="JSON",
        help="match original identity and/or case request fields; check effective dimensions after solving",
    )
    show = action("show", "inspect a part, case requests, accessory conditions and exclusions")
    show.add_argument("sku")
    show.add_argument("--case", help="inspect one case, required when exporting inputs")
    show.add_argument("--request-out", help="write the reviewed request to a new JSON file")
    show.add_argument("--project-out", help="write the case's reference Project to a new JSON file when available")
    solve = action("solve", "apply the selected case, including its specified accessory changes")
    solve.add_argument("sku")
    solve.add_argument("--case", required=True, help="one available case ID from list")
    solve.add_argument("--request", help="require this complete request JSON to match the effective inputs exactly")
    solve.add_argument("--place", action="store_true", help="place the reviewed interface in a local frame only")
    solve.add_argument("--geometry-only", action="store_true",
                       help="explicit fit preview of an orderable bare Project optic, no mounting service implied")
    solve.add_argument("--thickness-mm", type=float, help="with --place, vary flat disc thickness on supported interfaces")
    solve.add_argument("--endpoint-mm", nargs=3, type=float, metavar=("X", "Y", "Z"),
                       help="with --place, set the beam center on the screen front face, incident along +X")
    solve.add_argument("--spot-yz-mm", nargs=2, type=float, metavar=("Y", "Z"),
                       help="with --place, set the spot offset from the screen center")
    solve.add_argument("--beam-mm", type=float, help="with --place, set the circular spot diameter on the screen")
    solve.add_argument("--project", help="use a compatible catalog optic, observation, aperture stop or source from a Project")
    solve.add_argument("--instance", help="target ID in that Project, required for catalog optics")
    solve.add_argument("--out", help="save the result to a new file")
    reopen = action("reopen", "rerun the bound case and compare the entire snapshot")
    reopen.add_argument("snapshot")
    reopen.add_argument("--project", help="original external Project, when one was supplied at solve time")
