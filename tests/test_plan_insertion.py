"""Assembly insertion steps, explicit screw motion, and a two-lens compound unit."""

import derive_helpers as h
import pytest
from declared_helpers import compound_model, cylinder, declared_component, thin_lens_model, with_models
from plan_helpers import MECHANICAL, catalog, derive, item_of

from os_optics import assembly_plan as ap
from os_optics.assembly_plan.kernel.geometry import rotate


def test_derive_paths_and_edit_a_threaded_path(tmp_path):
    plan = derive(tmp_path)
    placed = sorted(plan.head.items, key=lambda i: i.placement.assembly_order)
    assert all(i.placement.insertion.path.basis == "PREVIEW_ASSUMPTION" for i in placed)
    assert placed[0].placement.insertion.path.travel_mm == 0
    assert all(i.placement.insertion.path.travel_mm > 0 for i in placed[1:])
    post = plan.head.item("pst-1")
    assert post.placement.insertion.path.direction_lab == (0, 0, -1)
    lens = plan.head.item("opt-1")
    axis = rotate(lens.placement.pose_in_lab.unit_quaternion(), (0., 0., 1.))
    assert lens.placement.insertion.path.direction_lab == pytest.approx(axis)
    screw = {"op": "set_insertion", "item_id": "mnt-1",
             "path": {"direction_lab": [0., 0., -1.], "travel_mm": 3., "rotation_deg": 1080.}}
    before = plan.head
    edited = plan.edit([screw]).revision
    assert edited.content_digest != before.content_digest
    path = edited.item("mnt-1").placement.insertion.path
    assert path.rotation_deg == 1080 and path.travel_mm == 3 and path.basis == "USER_DECLARED"
    moved = plan.edit([{"op": "move_optic", "item_id": "opt-1", "delta_design_mm": [1., 0., 0.]}]).revision
    assert moved.item("mnt-1").placement.insertion.path == path
    reopened = ap.open_plan(tmp_path / "plan", catalog=catalog(), mechanical=MECHANICAL)
    assert reopened.head.item("mnt-1").placement.insertion.path == path
    with pytest.raises(ap.AssemblyPlanError):
        plan.edit([{**screw, "path": dict(screw["path"], direction_lab=[0, 0, 2])}])


def test_compound_members_are_ordered_steps_with_independent_paths(tmp_path):
    project = h.project("focus").payload()
    project["components"].append(declared_component("OBJ", "lens", "unit", (-80., 0., 0.)))
    unit = compound_model("unit", [("NEAR", "thin", (0, 0, 0), (1, 0, 0, 0)),
                                   ("FAR", "thin", (0, 0, 10), (1, 0, 0, 0))], cylinder("26", "-1", "11"))
    plan = derive(tmp_path, project=with_models(project, [thin_lens_model(), unit]))
    obj = item_of(plan.head, instance="OBJ")
    steps = obj.placement.insertion.member_steps
    assert obj.placement.insertion.member_order_basis == "PREVIEW_ASSUMPTION"
    assert [step.member_id for step in steps] == ["FAR", "NEAR"]
    assert steps[0].pose_in_unit.position_mm == (0, 0, 10)
    assert steps[0].path.travel_mm == 12
    assert steps[0].path.direction_lab == pytest.approx(rotate(obj.placement.pose_in_lab.unit_quaternion(), (0., 0., 1.)))
    op = dict(op="set_insertion", item_id=obj.item_id, member_id="NEAR", member_order=["NEAR", "FAR"],
              path=dict(direction_lab=[.6, .8, 0.], travel_mm=21., rotation_deg=-720.))
    revision = plan.edit([op]).revision
    assert revision.item(obj.item_id).placement.insertion.member_order_basis == "USER_DECLARED"
    first, second = revision.item(obj.item_id).placement.insertion.member_steps
    assert first.member_id == "NEAR" and first.path.rotation_deg == -720 and first.path.basis == "USER_DECLARED"
    assert second == steps[0]
    assert len(plan.revision(1).items) == len(revision.items)
    for bad in (dict(member_order=["FAR"]), dict(member_order=["NEAR", "NEAR"]), dict(member_id="OTHER")):
        with pytest.raises(ap.AssemblyPlanError):
            plan.edit([{**op, **bad}])
