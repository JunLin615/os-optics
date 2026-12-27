"""Set an absolute design-to-lab frame and solve only the fixations of the existing support chains."""

from __future__ import annotations

from .chain import replace_chain
from .contract import AssemblyPlanContentV1, FrameBasisV1, ItemRoleV1, PlanOpErrorCode, SetFrameOpV1
from .derive import pose_payload
from .interfaces import ResolvedChain, envelope_box, frame_pose, lab_pose_of_component, pose_of, resolved_chains
from .kernel import ChainPins, KBoard, ResolutionBudget
from .kernel import resolve as kernel
from .kernel.geometry import Pose, plan_bounds, scale, snap_quat, snap_vec
from .ops import _Edit, _reversed_lens_mount_axis
from .request import chain_optic


def _support(edit: _Edit, chain: ResolvedChain, key: str, frame: Pose) -> kernel._ChainPlan:
    """The kernel must reproduce the old stack at the new height, including the separate clamp and seat sense."""

    optic = chain.optic
    mount, post, holder = chain.mount_view, chain.post_view, chain.holder_view
    product = edit.context.product(optic.identity.opensci_sku)
    previous = pose_of(optic)
    if not chain.complete or previous is None or product is None:
        raise edit.fail(PlanOpErrorCode.KIND_MISMATCH, f"{optic.item_id}: unresolved support chain", item_id=optic.item_id)
    pins = ChainPins(mount=mount.identity, post=post.identity, holder=holder.identity,
                     clamp=holder.clamp.identity if holder.clamp else None)
    request = chain_optic(edit.component(optic.design_instance_id), product, pins)
    rotated = kernel._optic_with_yaw(request, key, frame.rotation)
    flipped = _reversed_lens_mount_axis(chain.mount, mount, previous) is not None
    try:
        return kernel._plan_chain(rotated, mount, frame.position[2], edit.context.kcatalog, lens_flipped=flipped)
    except kernel._ChainFailure as exc:
        raise edit.fail(PlanOpErrorCode.RANGE_EXCEEDED, f"{optic.item_id}: {exc.reason}",
                        item_id=optic.item_id, reason=exc.reason) from None


def _fix(edit: _Edit, model: AssemblyPlanContentV1, op: SetFrameOpV1, board: KBoard, frame: Pose,
         supports: list[tuple[ResolvedChain, kernel._ChainPlan]]) -> kernel._Layout:
    """Apply the kernel's edge, beam and body checks at this exact frame. Backtrack on shared-hole conflicts."""

    policy = edit.context.kcatalog.policy
    limits = model.derive_options.budget
    budget = ResolutionBudget(limits.max_chain_placements, max_geometry_checks=limits.max_geometry_checks)

    def charge(checks: int, placements: int = 0) -> None:
        if not budget.take(placements=placements, checks=checks):
            raise edit.fail(PlanOpErrorCode.RANGE_EXCEEDED, "fixation search limit reached",
                            reason="BUDGET_EXHAUSTED", counter=budget.exhausted_counter)

    segments = [(frame.apply(a), frame.apply(b), frozenset((path.through or ())[index:index + 2]))
                for path in edit.context.beam_axes
                for index, (a, b) in enumerate(zip(path.points_design_mm, path.points_design_mm[1:]))]
    state = kernel._Placement(board, policy, segments, charge)
    # Anchor envelopes, including reserved columns, were already moved to this frame.
    for n, anchor in enumerate(model.items):
        if anchor.is_anchor and (box := envelope_box(anchor)) is not None:
            state._place(f"x{n}", {kernel.reserved_key(n): [box]})
    xy = frame.position[:2]
    locked = set(op.keep_fixations)
    occupied = set(op.occupied)
    waiting = []
    for chain, plan in supports:
        fixer = chain.clamp or chain.holder
        required = fixer.item_id in locked
        fixation = fixer.placement.fixation
        if (fixation and len(fixation.board_holes) > 1) or (chain.clamp and chain.holder.placement.fixation):
            raise edit.fail(PlanOpErrorCode.KIND_MISMATCH, "the slot solver cannot reassign a multi-hole fixation",
                            item_id=fixer.item_id, reason="MULTI_HOLE_FIXATION_UNSUPPORTED")
        old = fixation.board_holes[0] if fixation else None
        options = kernel._ChainOptions(plan, xy, board, state)
        if options.blocked_failure:
            reason = options.blocked_failure["reason"]
            raise edit.fail(PlanOpErrorCode.RANGE_EXCEEDED, f"{fixer.item_id}: {reason}", item_id=fixer.item_id, reason=reason)
        choices = [f for f in options.candidates if f.hole not in occupied and (not required or f.hole == old)]
        if not choices:
            raise edit.fail(PlanOpErrorCode.RANGE_EXCEEDED, f"{fixer.item_id} cannot reach a permitted hole",
                            item_id=fixer.item_id, reason="FIXATION_LOCKED" if required else "NO_REACHABLE_FREE_HOLE")
        # Preserve axial travel when requested. Otherwise prefer the nearest hole, retaining an old hole on ties.
        axial = any(d.axis == "Tz" for d in plan.optic.request.retained_dofs)
        choices.sort(key=lambda f: (axial and not f.axial, f.along_mm, f.hole != old, f.hole))
        waiting.append((plan, choices))
    waiting.sort(key=lambda pair: len(pair[1]))

    def visit(index: int) -> bool:
        if index == len(waiting):
            return True
        charge(0, 1)
        plan, choices = waiting[index]
        key = plan.optic.chain_key
        options = kernel._ChainOptions(plan, xy, board, state)
        options.candidates = choices
        while (choice := options.next()) is not None:
            state.add(key, *choice)
            if visit(index + 1):
                return True
            state.remove(key)
        return False

    if not visit(0):
        raise edit.fail(PlanOpErrorCode.RANGE_EXCEEDED, "no collision-free fixation assignment", reason="FIXATION_CONFLICT")
    boxes = [b for group in state.placed.values() for b in group]
    return kernel._Layout(board, xy, state.fixations, state.placed, plan_bounds(boxes))


def set_frame(edit: _Edit, op: SetFrameOpV1) -> None:
    """Repose each design item from its Project coordinates. Never use an already rounded lab pose as input."""

    edit.data["frame"] = dict(translation_mm=list(op.translation_mm), yaw_deg=op.yaw_deg, basis=FrameBasisV1.EDITED.value)
    model = edit.model
    if model.derive_options.translation_stage or any(i.stage or i.role is ItemRoleV1.DECLARED_ENVELOPE for i in model.items):
        raise edit.fail(PlanOpErrorCode.ROLE_MISMATCH, "set_frame cannot relocate a stage or an independent declared envelope")
    board = edit.board(model)
    nx, ny = board.hole_count
    for i, j in op.occupied:
        if i >= nx or j >= ny:
            raise edit.fail(PlanOpErrorCode.RANGE_EXCEEDED, "an occupied hole is outside the board",
                            reason="HOLE_OFF_BOARD", hole=[i, j])
    frame = frame_pose(model)
    lab = {}
    for item in model.items:
        if item.design_instance_id is None or item.placement is None:
            continue
        pose = lab_pose_of_component(model, edit.component(item.design_instance_id))
        lab[item.item_id] = Pose(snap_vec(pose.position), snap_quat(pose.rotation))
        if item.is_anchor:
            edit.item_dict(item.item_id)["placement"]["pose_in_lab"] = pose_payload(lab[item.item_id])
            edit.touched.add(item.item_id)
    model = edit.model
    chains = resolved_chains(model, edit.context)
    supports = [(c, _support(edit, c, f"c{n}", frame)) for n, c in enumerate(chains, start=1)]
    unknown = set(op.keep_fixations) - {(c.clamp or c.holder).item_id for c in chains}
    if unknown:
        item_id = min(unknown)
        code = PlanOpErrorCode.ITEM_UNKNOWN if model.item(item_id) is None else PlanOpErrorCode.ROLE_MISMATCH
        raise edit.fail(code, "keep_fixations requires a fixing holder or clamp", item_id=item_id)
    if not supports:
        return
    layout = _fix(edit, model, op, board, frame, supports)
    for chain, plan in supports:
        request = plan.optic.request
        fixing = layout.fixations[plan.optic.chain_key]
        flipped = _reversed_lens_mount_axis(chain.mount, plan.mount, pose_of(chain.optic)) is not None
        ranked, _ = kernel.rank_mounts(plan.optic, edit.context.kcatalog, lens_flipped=flipped)
        dofs = kernel._implement_dofs(plan, layout, edit.context.kcatalog.policy, frame.rotation, ranked)
        axis = plan.optic.axis_lab
        if flipped:
            axis = scale(axis, -1.0)
        placement = replace_chain(request.instance_id, request.mechanics, lab[chain.optic.item_id],
                                  plan.mount, plan.stack.post, plan.stack.holder, board, hole=fixing.hole,
                                  dofs=tuple(dofs), lens_profile=request.lens_profile, mount_axis=axis)
        if placement.fixation_problem:
            raise edit.fail(PlanOpErrorCode.RANGE_EXCEEDED, placement.fixation_problem, item_id=chain.optic.item_id)
        hardware = {part.role: part.item_id for part in (chain.mount, chain.post, chain.holder)}
        edit.build_chain(chain.optic, placement, hardware, snapshot=model)
