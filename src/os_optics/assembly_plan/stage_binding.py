"""A virtual plate on one manual stage, bound to a free observation in a normal plan."""

from __future__ import annotations

from itertools import product
from math import cos, radians, sin

from .contract import (AssemblyPlanContentV1, AssemblyPlanError, AssemblyPlanErrorCode, MountingV1,
                       PlanItemV1, PlanOpErrorCode, normalize_numbers)
from .interfaces import ResolvedChain, chain_items, frame_pose, pose_of
from .kernel.assemble import chain_bodies
from .kernel.geometry import plan_bounds, q_conj, q_mul, rotate
from .kernel.stage_selection import select_translation_stage
from .kernel.translation_stage import STAGE_YAWS_DEG
from .mechanical.model import STAGE_BASE_PITCH_MM


def _observation(project, request):
    if project.configurations:
        raise ValueError("CONFIGURATION_NOT_SELECTED")
    for obs in project.observations:
        if obs.observation_id == request.observation_id:
            if obs.device_instance_id is not None:
                raise ValueError("STAGE_REQUIRES_FREE_OBSERVATION")
            return obs
    raise ValueError("UNKNOWN_OBSERVATION")


def _obstacles(plan, context):
    """Conservative world boxes for resolved chains and declared customer envelopes."""
    for item in plan.items:
        if item.mounting is MountingV1.CHAIN:
            chain = ResolvedChain(item, chain_items(plan, item.item_id), context)
            poses = chain.poses()
            if poses is None:
                raise ValueError("STAGE_NEEDS_RESOLVED_CHAIN")
            for boxes in chain_bodies(chain.mount_view, chain.post_view, chain.holder_view, poses).values():
                for box in boxes:
                    lo, hi = plan_bounds([box])
                    z0, z1 = box.z_range()
                    yield dict(min_mm=[*lo, z0], max_mm=[*hi, z1])
        envelope = item.envelope
        if envelope is None:
            continue
        lo, hi = envelope.min_mm, envelope.max_mm
        if envelope.shape == "CYLINDER":
            r = envelope.diameter_mm / 2
            lo, hi = (-r, -r, envelope.z_min_mm), (r, r, envelope.z_max_mm)
        pose = pose_of(item)
        points = [pose.apply(corner) for corner in product(*zip(lo, hi, strict=True))]
        lower = list(map(min, zip(*points)))
        if envelope.reserve_column:
            lower[2] = min(lower[2], 0.0)
        yield dict(min_mm=lower, max_mm=list(map(max, zip(*points))))


def _solve(plan, context, request, *, fixed=None, sku=None):
    obs = _observation(context.project, request)
    frame = frame_pose(plan)
    req = request.model_dump(mode="json", exclude_none=True, exclude={"observation_id"})
    if plan.item(plan.board_item_id).identity.opensci_sku != request.board_sku:
        raise ValueError("STAGE_BOARD_MISMATCH")
    req["target_anchor_mm"] = list(frame.apply(tuple(obs.pose.position_mm)))
    req["quaternion_wxyz"] = list(q_mul(frame.rotation, tuple(obs.pose.quaternion_wxyz)))
    req["obstacles"].extend(_obstacles(plan, context))
    for item in plan.items:
        if item.placement and item.placement.fixation:
            req["occupied"].extend(list(h) for h in item.placement.fixation.board_holes)
    if fixed is not None:
        for name, value in (("stage_sku", fixed.stage_sku), ("holes", list(map(list, fixed.holes))),
                            ("yaw_deg", fixed.yaw_deg)):
            if name in req and (sorted(req[name]) if name == "holes" else req[name]) != value:
                raise ValueError("STAGE_BINDING_CHANGED")
            req[name] = value
        req["start_positions_mm"] = fixed.start_positions_mm
    if sku is not None:
        req["stage_sku"] = sku
    return select_translation_stage(context.kcatalog, **req)


def _item(item_id, order, context, stage):
    member = context.kcatalog.member(stage["stage_sku"])
    half = radians(stage["yaw_deg"]) / 2
    pose = dict(position_mm=stage["base_mm"], quaternion_wxyz=[cos(half), 0, 0, sin(half)])
    ranges = []
    for key, remaining in stage["remaining_mm"].items():
        if remaining is not None:
            ranges.append(dict(range_id=f"rng-{item_id}-{key.lower()}", kind="STAGE_TRAVEL",
                               axis_lab=stage["directions_mm"][key], min=remaining[0], max=remaining[1],
                               unit="mm", provided_by=item_id, moves=[item_id], basis="PREVIEW_ASSUMPTION",
                               adjustment="FINE_ADJUSTER"))
    return dict(item_id=item_id, role="TRANSLATION_STAGE", stage=stage, supply="OPENSCI",
                identity=dict(kind="OS_MECH", opensci_sku=member.identity, display_name=member.display_name or member.identity),
                purchase=dict(selected=False, quantity=0, spare_units=0),
                placement=dict(assembly_order=order, pose_in_lab=pose, ranges=sorted(ranges, key=lambda r: r["range_id"])))


def _select(plan, context, request, old, previous):
    pinned = old.identity.opensci_sku if old and old.pinned else None
    if pinned and request.stage_sku not in (None, pinned):
        raise ValueError("PINNED_STAGE_CONFLICT")
    if (old and request == previous.derive_options.translation_stage
            and plan.bindings.mechanical == previous.bindings.mechanical):
        # The load is already installed. Recompute from its current position, never via CAD zero.
        start = old.stage.model_copy(update={"start_positions_mm": old.stage.positions_mm})
        return _solve(plan, context, request, fixed=start)
    return _solve(plan, context, request, sku=pinned)


def derive_stage(content, context, request, previous):
    # First validate the ordinary board and chains, then allocate the extra item exactly once.
    base = AssemblyPlanContentV1.model_validate(normalize_numbers({
        **content, "derive_options": {k: v for k, v in content["derive_options"].items() if k != "translation_stage"}}))
    old = next((i for i in previous.items if i.stage), None) if previous else None
    stage = _select(base, context, request, old, previous)
    if old:
        item_id = old.item_id
        content["retired_item_ids"].remove(item_id)
    else:
        content["id_counters"]["stg"] += 1
        item_id = f'stg-{content["id_counters"]["stg"]}'
    order = 1 + max(i.placement.assembly_order for i in base.items if i.placement)
    item = _item(item_id, order, context, stage)
    item["pinned"] = bool(old and old.pinned)
    content["items"].append(item)
    content["items"].sort(key=lambda i: i["item_id"])


def verify_stage(plan, context):
    request = plan.derive_options.translation_stage
    if request is None:
        return
    item = next(i for i in plan.items if i.stage)
    try:
        if context.project.content_hash() != plan.bindings.project.project_hash.digest:
            raise ValueError("PROJECT_BINDING_CHANGED")
        if [r.model_dump(mode="json") for r in context.mechanical.binding()] != [
                r.model_dump(mode="json") for r in plan.bindings.mechanical]:
            raise ValueError("MECHANICAL_BINDING_CHANGED")
        stage = _solve(plan, context, request, fixed=None if plan.origin.value == "DERIVE" else item.stage)
        expected = _item(item.item_id, item.placement.assembly_order, context, stage)
        expected["pinned"] = item.pinned
        # The insertion choice belongs to the plan, independent of the solved stage snapshot.
        if item.placement.insertion is not None:
            expected["placement"]["insertion"] = item.placement.insertion.model_dump(mode="json")
        if PlanItemV1.model_validate(normalize_numbers(expected)) != item:
            raise ValueError("STAGE_SNAPSHOT_MISMATCH")
    except ValueError as exc:
        raise AssemblyPlanError(AssemblyPlanErrorCode.PROJECT_REJECTED, f"stage verification failed: {exc}") from None


def refit_board(edit, board):
    plan = edit.model
    item = next(i for i in plan.items if i.stage)
    request = plan.derive_options.translation_stage.model_copy(update={"board_sku": board.identity})
    stage = _solve(plan, edit.context, request, sku=item.stage.stage_sku)
    edit.data["derive_options"]["translation_stage"] = request.model_dump(mode="json", exclude_none=True)
    edit.item_dict(item.item_id).update(_item(item.item_id, item.placement.assembly_order, edit.context, stage))
    edit.touched.add(item.item_id)


def edit_stage(edit, op):
    plan = edit.model
    item = plan.item(op.item_id)
    request = plan.derive_options.translation_stage
    if op.op == "adjust":
        declared = next((r for r in item.placement.ranges if r.range_id == op.range_id), None)
        if declared is None:
            raise edit.fail(PlanOpErrorCode.RANGE_UNKNOWN, "no calibrated or assumed range for this stage axis")
        if not declared.min <= op.delta <= declared.max:
            raise edit.fail(PlanOpErrorCode.RANGE_EXCEEDED, "stage axis would exceed remaining travel")
        obs = _observation(edit.project, request)
        delta = rotate(q_conj(frame_pose(plan).rotation), declared.axis_lab)
        data = edit.project.payload()
        row = next(o for o in data["observations"] if o["observation_id"] == obs.observation_id)
        row["pose"]["position_mm"] = [x + op.delta * d for x, d in zip(obs.pose.position_mm, delta, strict=True)]
        edit.project = type(edit.project).model_validate(data)
        edit.context = edit.context.with_project(edit.project)
        edit.project_changed = edit.project_changed or edit.project.content_hash() != plan.bindings.project.project_hash.digest
        edit.data["bindings"]["project"]["project_hash"]["digest"] = edit.project.content_hash()
        start = item.stage.model_copy(update={"start_positions_mm": item.stage.positions_mm})
        stage = _solve(plan, edit.context, request, fixed=start)
    else:
        if op.op == "set_fixation":
            # The supplied hole is the minimum (i, j) of the square, independent of yaw.
            i, j = op.hole
            step = round(STAGE_BASE_PITCH_MM / edit.board().pitch_mm)
            holes = ((i, j), (i, j + step), (i + step, j), (i + step, j + step))
            yaw = item.stage.yaw_deg if op.base_yaw_deg is None else op.base_yaw_deg
            if yaw not in STAGE_YAWS_DEG:
                raise ValueError("INVALID_STAGE_YAW")
            request = request.model_copy(update={"holes": holes, "yaw_deg": int(yaw)})
            stage = _solve(plan, edit.context, request, sku=item.stage.stage_sku)
        else:
            request = request.model_copy(update={"stage_sku": op.opensci_sku})
            stage = _solve(plan, edit.context, request)
        edit.data["derive_options"]["translation_stage"] = request.model_dump(mode="json", exclude_none=True)
    row = edit.item_dict(item.item_id)
    row.update(_item(item.item_id, item.placement.assembly_order, edit.context, stage))
    edit.touched.add(item.item_id)


def verify_stage_history(opened):
    """Replay stage edits against their parent Project. A stored trajectory is never its own proof."""
    from .contract import EditRequestV1, PlanOriginV1
    from .ops import apply_ops

    def earlier(number):
        revision = opened.revision(number)
        return revision, opened.project(revision)

    parent = None
    for line in opened.history():
        revision = opened.revision(line.result_revision)
        request = revision.derive_options.translation_stage
        if request is None:
            parent = revision
            continue
        context = opened.context(revision)
        verify_stage(revision, context)
        item = next(i for i in revision.items if i.stage)
        if revision.origin in (PlanOriginV1.EDIT, PlanOriginV1.REVERT):
            if not parent or not line.stage_plan_ops or EditRequestV1(ops=line.stage_plan_ops).request_digest() != line.request_digest:
                raise ValueError("STAGE_EDIT_REQUEST_MISMATCH")
            result = apply_ops(parent, opened.project(parent), line.stage_plan_ops, opened.context(parent), revisions=earlier,
                               context_for_revision=opened.context)
            replay = AssemblyPlanContentV1.model_validate(normalize_numbers(result.content))
            if (replay.item(item.item_id) != item or replay.derive_options != revision.derive_options
                    or replay.frame != revision.frame or result.project.content_hash() != context.project.content_hash()):
                raise ValueError("STAGE_EDIT_REPLAY_MISMATCH")
        elif revision.origin is PlanOriginV1.REDERIVE and parent:
            old = next((i for i in parent.items if i.stage), None)
            expected = _select(revision, context, request, old, parent)
            if item.stage.model_dump(mode="json") != normalize_numbers(expected):
                raise ValueError("STAGE_REDERIVE_MISMATCH")
        elif revision.origin is PlanOriginV1.REBIND and parent and parent.item(item.item_id) != item:
            raise ValueError("STAGE_REBIND_MISMATCH")
        parent = revision
