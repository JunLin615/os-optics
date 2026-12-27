"""Search opt-in rigid frames and assembly choices against the same immutable plan revision."""

from __future__ import annotations

from copy import copy, deepcopy
import math

from .component_trials import TrialError, encode, parse_object
from .composition import _validate
from .composition_layout import yaw
from .contract import AssemblyPlanError, SetFrameOpV1
from .kernel.geometry import Pose, rotate, snap_vec
from .kernel.laser_clamp import grid_offsets
from .mechanical.model import LaserClampIdentityV1
from .workflow import apply_plan_ops


def _transform(frame):
    return Pose(frame.translation_mm, yaw(frame.yaw_deg))


def _source(planner, alignment, groups):
    if not isinstance(alignment, dict) or set(alignment) != {"group", "radius_mm"}:
        raise TrialError("INVALID_SOURCE_ALIGNMENT")
    radius = alignment["radius_mm"]
    if type(radius) not in (float, int) or not math.isfinite(radius) or radius < 0:
        raise TrialError("INVALID_ALIGNMENT_RADIUS")
    group = next((g for g in groups if g["id"] == alignment["group"]), None)
    if not group or len(group["choices"]) != 1:
        raise TrialError("SINGLE_CLAMP_CHOICE_REQUIRED")
    choice = group["choices"][0]
    spec = planner.recipes.get(choice["recipe"])
    if not spec or spec["kind"] != "laser_clamp":
        raise TrialError("SINGLE_CLAMP_CHOICE_REQUIRED")
    component = next((c for c in planner.native[1].project.components if c.instance_id == choice.get("instance")), None)
    if not component:
        raise TrialError("UNKNOWN_SOURCE")
    sku = spec["sku"]
    request, _ = planner.component(sku).inputs(sku, spec["case"])
    clamp = LaserClampIdentityV1.model_validate(planner.identities[sku])
    pose = component.nominal_pose
    return clamp, Pose(pose.position_mm, pose.quaternion_wxyz), request, radius, choice.get("holes")


def _reserved(groups):
    """Only reserve holes shared by every alternative of a group."""
    for group in groups:
        common = None
        for choice in group["choices"]:
            holes = choice.get("holes", [])
            if "grid" in choice:
                holes = [choice["grid"]]
            if not isinstance(holes, list) or any(
                not isinstance(h, list) or len(h) != 2 or any(type(v) is not int for v in h) for h in holes
            ):
                raise TrialError("INVALID_RESERVATIONS")
            fixed = set(map(tuple, holes))
            common = fixed if common is None else common & fixed
        yield from sorted(common)


def _candidates(planner, request, groups):
    revision, context, _ = planner.native
    composition = request["composition"]
    current = revision.frame
    board = planner.catalog.member(composition["board_sku"])
    frames = request.get("frames", [dict(translation_mm=current.translation_mm, yaw_deg=current.yaw_deg)])
    if not isinstance(frames, list) or not frames:
        raise TrialError("FRAMES_REQUIRED")
    source = _source(planner, request["align_source"], groups) if "align_source" in request else None
    base = _transform(current)
    points = [c.nominal_pose.position_mm for c in context.project.components]
    points.extend(context.project.observation_design_pose(o).position_mm for o in context.project.observations)
    pinned = set(_reserved(groups))
    candidates = {}
    for raw in frames:
        if not isinstance(raw, dict) or set(raw) - {"translation_mm", "yaw_deg", "clear_fixations"}:
            raise TrialError("INVALID_FRAME")
        try:
            seed = SetFrameOpV1(
                translation_mm=raw.get("translation_mm"),
                yaw_deg=raw.get("yaw_deg"),
                occupied=raw.get("clear_fixations", []),
                keep_fixations=request.get("keep_fixations", []),
            )
            reserved = SetFrameOpV1(
                translation_mm=seed.translation_mm, yaw_deg=seed.yaw_deg, occupied=composition.get("occupied", [])
            ).occupied
        except ValueError as exc:
            raise TrialError("INVALID_FRAME", reason=str(exc)) from exc
        unavailable = pinned.union(seed.occupied, reserved)
        if source:
            clamp, pose, case, radius, holes = source
            target = _transform(seed).compose(pose)
            axis = rotate(target.rotation, (0, 0, 1))
            offsets = grid_offsets(board, clamp, target.position, axis, case, radius, holes=holes)
        else:
            offsets = [((0, 0), ())]
        x, y, z = seed.translation_mm
        for (dx, dy), pair in offsets:
            if set(pair).intersection(reserved):
                continue
            translation = snap_vec((x + dx, y + dy, z)) if source else seed.translation_mm
            op = SetFrameOpV1(
                translation_mm=translation,
                yaw_deg=seed.yaw_deg,
                occupied=sorted(unavailable.union(pair)),
                keep_fixations=seed.keep_fixations,
            )
            transform = _transform(op)
            movement = max((math.dist(base.apply(p), transform.apply(p)) for p in points), default=0)
            key = (op.translation_mm, op.yaw_deg, op.occupied, pair)
            candidates[key] = movement, op.model_dump(mode="json"), pair
    return sorted(candidates.values(), key=lambda c: c[0])


def _attempt(planner, request, op, pair):
    original, context, _ = planner.native
    revision, _, _, check = apply_plan_ops(original, context.project, [op], context=context, require_check=True)
    if check.validation.status.value != "PASS" or revision.status.counts.error:
        raise TrialError(
            "INVALID_BASE_PLAN",
            validation=check.validation.status.value,
            findings=[f.model_dump(mode="json") for f in check.findings if f not in original.findings],
        )
    trial = copy(planner)
    trial.native = revision, context, check.findings
    trial.pins = dict(planner.pins, base_digest=revision.content_digest)
    trial.path = None
    composition = deepcopy(request["composition"])
    composition["base_digest"] = revision.content_digest
    if pair:
        group = next(g for g in composition["groups"] if g["id"] == request["align_source"]["group"])
        group["choices"][0]["holes"] = list(map(list, pair))
    return revision, trial.solve(composition)


def optimize(planner, request):
    """Rank complete, independently checked alternatives. No optional group is implicitly removed."""
    request = parse_object(encode(request))
    if request.keys() - {"composition", "frames", "frame_budget", "align_source", "keep_fixations"}:
        raise TrialError("INVALID_BOARD_SEARCH")
    if planner.native is None:
        raise TrialError("BASE_PLAN_REQUIRED")
    revision = planner.native[0]
    composition = request.get("composition")
    groups = _validate(composition)
    if composition.get("base_digest") != revision.content_digest:
        raise TrialError("STALE_BASE_PLAN")
    if revision.item(revision.board_item_id).identity.opensci_sku != composition["board_sku"]:
        raise TrialError("BOARD_LOCKED")
    candidates = _candidates(planner, request, groups)
    if not candidates:
        raise TrialError("NO_ALIGNED_FRAME")
    budget = request.get("frame_budget", len(candidates))
    if type(budget) is not int or budget < 1:
        raise TrialError("INVALID_FRAME_BUDGET")
    best = None
    attempts = []
    for movement, op, pair in candidates[:budget]:
        row = dict(op=op, max_movement_mm=movement, aligned_holes=list(map(list, pair)))
        attempts.append(row)
        try:
            result, snapshot = _attempt(planner, request, op, pair)
        except (AssemblyPlanError, TrialError) as exc:
            row.update(rejected=str(exc.code), details=exc.details)
            continue
        counts = result.status.counts
        missing = [
            p["project_instance"] for p in snapshot["design_bom"]["parts"] if p["role"] == "OPTIC" and not p["parent"]
        ]
        screening = snapshot["screening"]
        distances = [info["distance_mm"] for info in screening.get("detector_offsets", {}).values()]
        score = (
            len(missing),
            counts.unknown,
            counts.warning,
            len(screening["unverified"]),
            len(screening["risks"]),
            max(distances, default=0),
            sum(distances),
            movement,
        )
        row.update(score=list(score), unsupported=missing, digest=snapshot["digest"], search=snapshot["search"])
        if best is None or score < best[0]:
            best = score, len(attempts) - 1, snapshot
    truncated = len(attempts) < len(candidates)
    limited = truncated or any(
        r.get("rejected") == "SEARCH_BUDGET_EXHAUSTED"
        or r.get("details", {}).get("reason") == "BUDGET_EXHAUSTED"
        or r.get("search", {}).get("budget_exhausted")
        for r in attempts
    )
    report = dict(
        base_digest=revision.content_digest,
        candidates=len(candidates),
        attempts=attempts,
        frame_budget=budget,
        truncated=limited,
    )
    if best is None:
        raise TrialError("BOARD_SEARCH_BUDGET_EXHAUSTED" if limited else "NO_FEASIBLE_BOARD_FRAME", **report)
    _, index, snapshot = best
    return dict(
        report,
        selected=index,
        ops=[attempts[index]["op"]],
        digest=snapshot["digest"],
        status=snapshot["status"],
        physical_fit=snapshot["physical_fit"],
    ), snapshot
