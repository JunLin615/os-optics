"""Insertion assumptions for placement steps, plus explicit lab-frame motions chosen by the planner.

The envelope of a compound unit supplies a reference for the insertion trial. It cannot tell us
which end is open or prove an internal fit. The substeps reference the Project's member models,
without adding another copy to the design or purchase BOM.
"""

from __future__ import annotations

from typing import Any

from .._vendor.shared_contracts.optical_design import CompoundModelV1, ProjectDocumentV2
from .contract import PlanOpErrorCode
from .declared import geometry_of
from .kernel.catalog import KBoard
from .kernel.geometry import Vec3, q_unit, rotate

_DOWN = (0.0, 0.0, -1.0)


def _path(direction: Vec3, travel: float, previous: dict[str, Any]) -> dict[str, Any]:
    old = previous.get("path")
    if old and old["basis"] == "USER_DECLARED":
        return old
    return dict(direction_lab=list(direction), travel_mm=travel, rotation_deg=0.0, basis="PREVIEW_ASSUMPTION")


def _members(unit: CompoundModelV1, direction: Vec3, previous: dict[str, Any]) -> list[dict[str, Any]]:
    from ..local.compile import _array_cells

    geometry = geometry_of(unit.envelope)
    travel = geometry.z_max_mm - geometry.z_min_mm
    old = {s["member_id"]: s for s in previous.get("member_steps", ())}
    steps = {}
    for member in unit.members:
        cells = ((member.member_id, member.pose),) if member.array is None else _array_cells(member)
        for key, pose in cells:
            prior = old.get(key, {})
            path = _path(direction, travel, prior)
            steps[key] = dict(member_id=key, pose_in_unit=pose.model_dump(mode="json"), path=path)
    # Enter from the unit's local -Z end, farthest member origin first. Ties keep declaration order.
    return sorted(steps.values(), key=lambda s: -s["pose_in_unit"]["position_mm"][2])


def add_insertions(items: list[dict[str, Any]], project: ProjectDocumentV2, board: KBoard,
                   previous: dict[str, dict[str, Any]]) -> None:
    """Set the preview paths of new or rebuilt items. Explicit paths follow the same item identity."""

    models = {c.instance_id: project.optical_model(c.optical_model_id) for c in project.components if c.optical_model_id}
    for item in items:
        placement = item.get("placement")
        if not placement:
            continue
        old = previous.get(item["item_id"], {})
        prior = {}
        if (old.get("identity", {}).get("opensci_sku") == item["identity"].get("opensci_sku")
                and old.get("design_instance_id") == item.get("design_instance_id")):
            prior = (old.get("placement") or {}).get("insertion") or {}
        direction = _DOWN
        travel = max(board.size_x_mm, board.size_y_mm)
        if item["role"] == "BREADBOARD":
            travel = 0.0
        rotation = q_unit(tuple(placement["pose_in_lab"]["quaternion_wxyz"]))
        if item["role"] == "OPTIC":
            direction = rotate(rotation, (0.0, 0.0, 1.0))
        step: dict[str, Any] = {"path": _path(direction, travel, prior), "member_steps": []}
        declared = models.get(item.get("design_instance_id"))
        if declared and isinstance(declared.model, CompoundModelV1):
            members = _members(declared.model, rotate(rotation, (0.0, 0.0, 1.0)), prior)
            step.update(member_steps=members, member_order_basis="PREVIEW_ASSUMPTION")
            if prior.get("member_order_basis") == "USER_DECLARED":
                order = [m["member_id"] for m in prior["member_steps"]]
                by_id = {m["member_id"]: m for m in members}
                if by_id.keys() == set(order):
                    step.update(member_steps=[by_id[key] for key in order], member_order_basis="USER_DECLARED")
        placement["insertion"] = step


def op_set_insertion(edit: Any, op: Any) -> None:
    """Change the motion of a placed item or one of its members, or reorder the members."""

    item = edit.item(op.item_id)
    if item.placement is None:
        raise edit.fail(PlanOpErrorCode.KIND_MISMATCH, "insertion needs a placed item")
    row = edit.item_dict(op.item_id)
    if not item.placement.insertion:
        add_insertions([row], edit.project, edit.board(), {})
    step = row["placement"]["insertion"]
    members = {m["member_id"]: m for m in step["member_steps"]}
    if op.member_order is not None:
        if len(op.member_order) != len(members) or set(op.member_order) != members.keys():
            raise edit.fail(PlanOpErrorCode.OP_MALFORMED, "member_order must list each compound member exactly once")
        step["member_steps"] = [members[key] for key in op.member_order]
        step["member_order_basis"] = "USER_DECLARED"
    if op.path is not None:
        if op.member_id is not None and op.member_id not in members:
            raise edit.fail(PlanOpErrorCode.ITEM_UNKNOWN, f"unknown member {op.member_id} of {op.item_id}")
        target = members[op.member_id] if op.member_id else step
        target["path"] = dict(op.path.model_dump(mode="json"), basis="USER_DECLARED")
    edit.touched.add(item.item_id)
