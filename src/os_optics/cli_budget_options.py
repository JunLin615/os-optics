"""Customer commands for discovering, selecting and skipping material budget evidence."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .budget_options import discover
from .cli_project import LOCAL_INPUT_ERROR, USAGE_ERROR


def register(catalog, project) -> None:
    listing = catalog.add_parser("budget-options", help="list infrared throughput evidence for a material and vacuum band")
    listing.add_argument("material", help="Si, Ge, ZnSe, or the catalogue material ID")
    listing.add_argument("--band-nm", nargs=2, type=float, required=True, metavar=("LO", "HI"),
                         help="vacuum wavelengths in nm; give the same wavelength twice for a spectral line")
    listing.set_defaults(handler=_list)
    choice = project.add_parser("budget-option", help="inspect or set a component's optional throughput evidence",
                                description="Inspect the evidence available for a component. Use --select or --skip to edit its "
                                            "conditional throughput budget. Without -o the edited Project is printed.")
    choice.add_argument("project")
    choice.add_argument("--component", required=True, metavar="INSTANCE_ID")
    choice.add_argument("--material", required=True, help="material ID used by this component")
    choice.add_argument("--band-nm", nargs=2, type=float, required=True, metavar=("LO", "HI"))
    mode = choice.add_mutually_exclusive_group()
    mode.add_argument("--select", metavar="OPTION_ID", help="use the named source as an explicit budget assumption")
    mode.add_argument("--skip", action="store_true", help="retain the material's existing loss model and record the choice")
    choice.add_argument("--manufacturer-average", action="store_true", help="use the manufacturer's original full-band average metric")
    choice.add_argument("-o", "--out", help="write the validated edited Project, which may be the input file")
    choice.set_defaults(handler=_project)


def _list(args: argparse.Namespace) -> int:
    try:
        report = discover(args.material, args.band_nm)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return USAGE_ERROR
    print(json.dumps(report, indent=2))
    return 0


def _project(args: argparse.Namespace) -> int:
    from .cli_project import _write_atomically
    from .local.material_budgets import project_budget_options, set_budget_selection

    editing = args.select is not None or args.skip
    if (args.manufacturer_average and args.select is None) or (args.out and not editing):
        print("--manufacturer-average requires --select, and -o requires --select or --skip", file=sys.stderr)
        return USAGE_ERROR
    try:
        raw = Path(args.project).read_bytes()
        project = json.loads(raw)
        if not isinstance(project, dict):
            raise ValueError("expected a Project JSON object")
        if editing:
            updated = set_budget_selection(project, instance_id=args.component, material_id=args.material,
                                           band_nm=tuple(args.band_nm), option_id=args.select, manufacturer_average=args.manufacturer_average)
            if args.out:
                _write_atomically(args.out, (json.dumps(updated, indent=2) + "\n").encode("utf-8"))
                report = {"out": args.out, "selection": next(s for s in updated["material_budget_selections"]
                                                             if s["instance_id"] == args.component)}
            else:
                report = updated
        else:
            report = project_budget_options(project, args.component, args.material, args.band_nm)
            report["selection"] = next((s for s in project.get("material_budget_selections") or []
                                        if s["instance_id"] == args.component), None)
        print(json.dumps(report, indent=2))
        return 0
    except OSError as exc:
        print(str(exc), file=sys.stderr)
        return USAGE_ERROR
    except ValueError as exc:
        print(json.dumps({"status": "ERROR", "error": {"code": "INVALID_MATERIAL_BUDGET", "message": str(exc)}}))
        return LOCAL_INPUT_ERROR
