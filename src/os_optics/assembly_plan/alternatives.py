"""Read-only, checked proposals for one ordinary support. Approval stays with the caller."""

from __future__ import annotations

from math import dist

from .chain import SLOT_TOLERANCE_MM, board_holes, hole_xy
from .contract import AssemblyPlanError, MountingV1
from .interfaces import board_view, chain_items, pose_of, resolved_chains
from .workflow import apply_plan_ops


def _describe(chain):
    optic = chain.optic
    fixing = chain.clamp or chain.holder
    fixation = fixing.placement.fixation if fixing and fixing.placement else None
    ranges = optic.placement.ranges if optic.placement else ()
    return dict(
        hardware={part.item_id: part.identity.opensci_sku
                  for part in (chain.mount, chain.post, chain.holder, chain.clamp) if part},
        fixing_id=fixing.item_id if fixing else None,
        hole=list(fixation.board_holes[0]) if fixation and len(fixation.board_holes) == 1 else None,
        ranges=[r.model_dump(mode="json", exclude_none=True) for r in ranges],
    )


def _grids(board, chain, current):
    """Shortlist by the actual paired fork. Leave occupancy, clearance and all other checks to the edit."""
    base = chain.holder_view.base
    xy = pose_of(chain.holder).position[:2]
    for grid in board_holes(board):
        offset = dist(xy, hole_xy(board, *grid))
        if (list(grid) != current and base.slot_start_mm - SLOT_TOLERANCE_MM <= offset
                <= base.slot_end_mm + SLOT_TOLERANCE_MM):
            yield list(grid)


def alternatives(revision, context, instance, *, fixations=False, mounts=()):
    """Return only independent, reproducible edits at the supplied revision. Never apply proposals in sequence."""
    result = dict(base_digest=revision.content_digest, instance=instance, scope="BASE_PLAN_ONLY",
                  physical_fit="UNVERIFIED", accepted=[], rejected=[])
    item = next((i for i in revision.items if i.design_instance_id == instance), None)
    if item is None:
        return dict(result, reason="UNKNOWN_INSTANCE")
    if item.mounting is not MountingV1.CHAIN:
        return dict(result, reason="NO_ORDINARY_CHAIN", next_step="compose list --plan PLAN --instance ID")

    def lookup(model):
        return next(c for c in resolved_chains(model, context) if c.optic.item_id == item.item_id)

    chain = lookup(revision)
    current = _describe(chain)
    result.update(current=current, optic_item_id=item.item_id)
    board = board_view(revision, context)
    if not chain.complete or not board or not current["hole"]:
        return dict(result, reason="SINGLE_FIXATION_CHAIN_REQUIRED")

    def assess(trial, ops):
        try:
            candidate, _, _, check = apply_plan_ops(revision, context.project, ops, context=context, require_check=True)
        except AssemblyPlanError as error:
            result["rejected"].append(dict(trial, reason=error.details.get("op_code", error.code.value),
                                           details=error.details))
            return
        fitted = lookup(candidate)
        actual = _describe(fitted)
        if not fitted.complete or not actual["hole"] or check.validation.status.value != "PASS" or candidate.status.counts.error:
            result["rejected"].append(dict(trial, reason="INVALID_BASE_PLAN", layout=check.validation.status.value,
                                           findings=[f.model_dump(mode="json") for f in check.findings
                                                     if f.severity.value in ("ERROR", "UNKNOWN", "WARNING")]))
            return
        if (("mount_sku" in trial and fitted.mount.identity.opensci_sku != trial["mount_sku"])
                or ("hole" in trial and actual["hole"] != trial["hole"])
                or any(a.pinned and (not (b := candidate.item(a.item_id)) or not b.pinned or b.identity != a.identity)
                       for a in revision.items)):
            result["rejected"].append(dict(trial, reason="REQUESTED_HARDWARE_OR_FIXATION_CHANGED"))
            return
        result["accepted"].append(dict(actual, ops=ops, result_digest=candidate.content_digest,
                                       status=candidate.status.state.value,
                                       findings=[f.model_dump(mode="json") for f in check.findings
                                                 if f not in revision.findings]))

    if fixations:
        for hole in _grids(board, chain, current["hole"]):
            assess(dict(hole=hole), [dict(op="set_fixation", item_id=current["fixing_id"], hole=hole)])
    mount = chain.mount
    keep = [mount.item_id] + [part.item_id for part in chain_items(revision, item.item_id).values()
                              if part.pinned and part.item_id != mount.item_id]
    for sku in dict.fromkeys(mounts):
        if mount.pinned and sku != mount.identity.opensci_sku:
            result["rejected"].append(dict(mount_sku=sku, reason="MOUNT_PINNED"))
            continue
        assess(dict(mount_sku=sku), [
            dict(op="set_hardware", item_id=mount.item_id, opensci_sku=sku),
            dict(op="rederive_chain", item_id=item.item_id, keep=keep),
        ])
    return result
