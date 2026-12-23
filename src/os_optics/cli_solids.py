"""Read nominal surface sag with ``os-optics surface sag PROJECT`` or inspect a Project with ``os-optics project solids PROJECT``.

``os-optics project solids PROJECT``: are the Project's optical bodies physically possible solids?

Prints the optical-solid report (``os_optics.optical_solids``) of the Project's compiled elements at their nominal
poses: per element the profile domain over the outline, the thickness between consecutive surfaces over the whole
outline and the medium chain; per pair of elements whether their optical bodies overlap or touch. No ray is traced and
no mount, post or board is needed. Exit 0 = VALID, 1 = INVALID (the findings say what and where), 65 = the Project
cannot be lowered (the refusal is printed), 64 = unreadable file.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from decimal import Decimal, InvalidOperation

USAGE_ERROR = 64
LOCAL_INPUT_ERROR = 65
INVALID = 1
SOLIDS_DESCRIPTION = (
    "Check the Project's optical bodies before any simulation: every surface profile defined over its element's outline, "
    "a positive thickness between consecutive surfaces everywhere over the outline (the edge thickness included), media "
    "that chain from surface to surface, and no two placed optical bodies sharing volume (touching is allowed). Prints the "
    "report as JSON: status VALID / INVALID, findings with stable codes, component, surface and position, and the centre, "
    "minimum and edge thickness of every gap."
)


def _project_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("project", help="path to a Project JSON file")
    parser.add_argument("--catalog", help="use this public optical catalog JSON instead of the release the Project pins / the active one")
    parser.add_argument("--configuration", dest="configuration_id", metavar="ID",
                        help="select this configuration of a Project that declares configurations")


def register_surface(commands: argparse._SubParsersAction) -> None:
    """Add ``os-optics surface sag``."""

    surface = commands.add_parser("surface", help="inspect an optical surface in its own coordinates")
    sag = surface.add_subparsers(required=True).add_parser(
        "sag", help="read the local surface sag in mm at specified radii",
        description="Read a surface sequence or surface set along a local axis through the vertex. "
                    "Check drawing powers before import. For r^2, r^4 and r^6 use CSV a2, a4 and a6. CSV a1 is a cone slope.")
    _project_options(sag)
    sag.add_argument("--surface", required=True, help="surface ID, including the member prefix if needed (e.g. L1-S1)")
    sag.add_argument("--component", metavar="ID", help="component instance ID if several components use the same surface ID")
    sag.add_argument("--axis", choices=("X", "Y"), default="Y", help="local X or Y axis (default Y)")
    sag.add_argument("--at", required=True, metavar="MM,...", help="comma-separated local coordinates in mm, e.g. 0,3,6,9,12,13.8,14.2")
    sag.set_defaults(handler=_sag)


def register_project(project_commands: argparse._SubParsersAction) -> None:
    """Add ``os-optics project solids``."""

    solids = project_commands.add_parser("solids", help="check that the Project's optical bodies are possible solids (no simulation)",
                                         description=SOLIDS_DESCRIPTION,
                                         epilog="exit codes: 0 = VALID, 1 = INVALID, 64 = unreadable file, 65 = the Project cannot be lowered")
    _project_options(solids)
    solids.add_argument("--edge-review-ratio", type=float, metavar="RATIO",
                        help="list EDGE_THICKNESS_IMPLAUSIBLE (INFO) when the glass of a Project's own lens model is thicker at its edge "
                             "than RATIO times its clear diameter (default 0.35); above 1.5 it is a warning for any model")
    solids.add_argument("--rim", action="append", nargs=5, metavar=("INSTANCE[/MEMBER]", "SURFACE", "OUTER_MM", "SHOULDER_MM", "BEVEL_MM"),
                        help="also check a finite round singlet rim at its nominal profile end. Give the outer radius, "
                             "tangent shoulder radius and 45-degree bevel width in mm (0 for no shoulder or bevel). "
                             "Repeat per face. The original Project status is retained. Either invalid check exits 1.")
    solids.set_defaults(handler=_solids)


def _selections(rows):
    from .optical_solids import RimSpec

    choices = {}
    for component, surface, outer, shoulder, bevel in rows:
        instance, sep, member = component.partition("/")
        if not instance or (sep and not member) or "/" in member:
            raise ValueError("expected INSTANCE or INSTANCE/MEMBER")
        faces = choices.setdefault((instance, member or None), {})
        if surface in faces:
            raise ValueError(f"duplicate rim for {component} {surface}")
        faces[surface] = RimSpec(float(outer), float(shoulder), float(bevel))
    return choices


def _inspect(args: argparse.Namespace, report) -> int:
    from .local import LocalRunError, lower_project
    from .local.configurations import configured_project

    try:
        with open(args.project, "rb") as handle:
            document = json.load(handle)
        catalog = None
        if args.catalog:
            with open(args.catalog, "rb") as handle:
                catalog = json.load(handle)
    except (OSError, ValueError) as exc:
        print(f"error: cannot read {args.project if not args.catalog else 'the input'}: {exc}", file=sys.stderr)
        return USAGE_ERROR
    try:
        configuration_id = getattr(args, "configuration_id", None)
        project = configured_project(document, configuration_id)
        lowered = lower_project(project, catalog, check_solids=False, require_pattern_files=False)  # (no pattern array is read)
    except LocalRunError as exc:
        print(json.dumps(exc.as_dict(), indent=2, ensure_ascii=True))
        return LOCAL_INPUT_ERROR
    return report(args, project, lowered)


def _profiles(lowered, component, surface_id):
    for element in lowered.elements:
        if component is not None and element.instance_id != component:
            continue
        # A joined body can lose a face when two interfaces become one.
        active = {surface.surface_id for surface in element.surfaces}
        for member in element.members or (element,):
            if member.model_kind not in ("SURFACE_SEQUENCE", "SURFACE_SET"):
                continue
            for profile, surface in zip(member.model.surfaces, member.surfaces, strict=True):
                if surface.surface_id in active and surface_id in (profile.surface_id, surface.surface_id):
                    yield element.instance_id, surface.surface_id, profile


def _coordinates(raw: str) -> list[Decimal]:
    try:
        values = [Decimal(token.strip()) for token in raw.split(",")]
    except InvalidOperation:
        values = []
    if not values or "_" in raw or any(not v.is_finite() or not math.isfinite(float(v)) or (v and not float(v)) for v in values):
        raise ValueError("--at expects comma-separated finite coordinates in mm, e.g. 0,3,6")
    return values


def _sag(args: argparse.Namespace) -> int:
    try:
        args.coordinates = _coordinates(args.at)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return USAGE_ERROR
    return _inspect(args, _sag_report)


def _sag_report(args, project, lowered) -> int:
    matches = list(_profiles(lowered, args.component, args.surface))
    if not matches:
        print(f"error: no surface sequence or surface set matches {args.surface!r} in the selected components", file=sys.stderr)
        return LOCAL_INPUT_ERROR
    if len(matches) > 1:
        choices = ", ".join(f"{component}/{name}" for component, name, _ in matches)
        print(f"error: ambiguous surface {args.surface!r}. Select --component and a full --surface ID ({choices})", file=sys.stderr)
        return USAGE_ERROR
    component, name, profile = matches[0]
    sags = []
    for value in args.coordinates:
        x, y = (value, Decimal(0)) if args.axis == "X" else (Decimal(0), value)
        try:
            if not profile.aperture_contains(x, y):
                raise ValueError("outside the clear aperture")
            sag = float(profile.sag_at(x, y))
            if not math.isfinite(sag):
                raise ValueError("sag is outside the supported range")
        except (ValueError, ArithmeticError) as exc:
            print(f"error: {component}/{name} at {args.axis} = {value} mm: {exc}", file=sys.stderr)
            return LOCAL_INPUT_ERROR
        sags.append(sag)
    doc = {"component_id": component, "surface_id": name, "axis": args.axis,
           "at_mm": [float(value) for value in args.coordinates], "sag_mm": sags}
    if args.configuration_id is not None:
        doc["configuration_id"] = args.configuration_id
    print(json.dumps(doc, indent=2, allow_nan=False))
    return 0


def _solids(args: argparse.Namespace) -> int:
    ratio = getattr(args, "edge_review_ratio", None)
    if ratio is not None and not (math.isfinite(ratio) and ratio > 0.0):
        print("error: --edge-review-ratio must be a positive number", file=sys.stderr)
        return USAGE_ERROR
    return _inspect(args, _solids_report)


def _solids_report(args, project, lowered) -> int:
    from .optical_solids import EdgeThicknessBand, inspect_lowered

    configuration_id = getattr(args, "configuration_id", None)
    ratio = getattr(args, "edge_review_ratio", None)
    edge_band = None if ratio is None else EdgeThicknessBand(review_ratio=ratio)
    report = inspect_lowered(lowered, project, edge_band=edge_band)
    doc = report.as_dict()
    valid = report.valid
    if getattr(args, "rim", None):
        try:
            finite = inspect_lowered(lowered, project, edge_band=edge_band, rims=_selections(args.rim))
        except ValueError as exc:
            print(f"error: --rim {exc}", file=sys.stderr)
            return USAGE_ERROR
        doc["rim_inspection"] = finite.as_dict()
        doc["project_hash"] = project.content_hash()
        valid = valid and finite.valid
    if configuration_id is not None:
        doc["configuration_id"] = configuration_id
    print(json.dumps(doc, indent=2, ensure_ascii=True))
    return 0 if valid else INVALID
