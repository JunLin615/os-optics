"""The frame is an edit to the board layout only. Hardware and optical design stay fixed."""

from __future__ import annotations

import pytest

import plan_helpers as h
import test_plan_finding_retention as retention
from os_optics import assembly_plan as ap
from os_optics.assembly_plan.contract import EditRequestV1
from os_optics.assembly_plan.kernel.geometry import rotate
from os_optics.assembly_plan.ops import apply_ops
from os_optics.local import run_optical_project
from test_plan_fork_clamp import catalog as fork_catalog, derive as derive_fork
from test_plan_stage_binding import derive as derive_stage, inputs as inputs, trial as trial

demoted_inputs = retention.inputs


def frame(plan, **kwargs):
    initial = plan.head.frame
    return {"op": "set_frame", "translation_mm": initial.translation_mm, "yaw_deg": initial.yaw_deg, **kwargs}


def test_absolute_frame_keeps_the_optical_run_and_all_item_choices_on_replay(tmp_path):
    plan = h.derive(tmp_path)
    project = plan.project()
    run = run_optical_project(project, catalog=plan.catalog, output_dir=tmp_path / "run")
    plan.bind_run(run.local_validation)
    base = plan.edit([dict(op="pin", item_id="mnt-1", pinned=True),
                      dict(op="set_purchase", item_id="pst-1", selected=True, spare_units=2),
                      dict(op="set_supply", item_id="hld-1", supply="CUSTOMER_OWNED")]).revision
    op = frame(plan, translation_mm=[62.5, 60.7, 127.0], yaw_deg=90)
    predicted, document, results, check = ap.apply_plan_ops(base, project, [op], context=plan.context(), require_check=True)
    call = plan.edit([op], op_id="rotate-frame", expected_base=base.content_digest, require_check=True)
    edited = call.revision
    assert plan.edit([op], op_id="rotate-frame").result.replayed
    assert edited == predicted and check.status == edited.status
    assert not results[0].project_changed and not results[0].created_items and not results[0].retired_items
    assert document.content_hash() == project.content_hash() == plan.project().content_hash()
    assert edited.bindings == base.bindings and edited.status.optics_results.value == "CURRENT"
    assert edited.frame.basis.value == "EDITED" and edited.frame.yaw_deg == 90
    assert edited.item("brd-1") == base.item("brd-1")
    for old in base.items:
        item = edited.item(old.item_id)
        assert item.identity == old.identity and item.pinned == old.pinned
        assert item.purchase == old.purchase and item.supply == old.supply
        assert item.placement.assembly_order == old.placement.assembly_order
    for item in edited.items:
        if item.design_instance_id:
            component = next(c for c in project.components if c.instance_id == item.design_instance_id)
            x, y, z = component.nominal_pose.position_mm
            assert item.placement.pose_in_lab.position_mm == pytest.approx((62.5 - y, 60.7 + x, 127.0 + z))
    assert rotate(edited.item("opt-1").placement.pose_in_lab.quaternion_wxyz, (0., 0., 1.)) == pytest.approx((0., 1., 0.))
    before_depth = float(base.item("pst-1").placement.settings[0].value)
    assert float(edited.item("pst-1").placement.settings[0].value) == before_depth - 2
    assert edited.item("hld-1").placement.fixation.board_holes[0] in {(2, 1), (2, 3)}
    overlay = ap.plan_preview(plan).scene.beam_reference
    anchor = {a.instance_id: a.position_mm for a in overlay.design_anchors}
    assert anchor["focal_plane"] == pytest.approx((62.5, 60.7 + project.observations[0].pose.position_mm[0], 127))
    assert overlay.beam_axes[0].points_mm == tuple(anchor[key] for key in ("SRC", "L1", "focal_plane"))
    repeated = plan.edit([op], require_check=True).revision
    assert repeated.frame == edited.frame and repeated.items == edited.items and repeated.links == edited.links
    assert not h.codes(repeated, "ERROR") and plan.verify() == []


def test_a_fixed_oblique_slot_cannot_provide_axial_translation(tmp_path):
    plan = h.derive(tmp_path)
    original = plan.head.item("opt-1")
    initial = next(d for d in original.placement.dofs if d.axis.value == "Tz")
    assert initial.mechanism.value == "BASE_SLOT_TRAVEL"
    edited = plan.edit([frame(plan, translation_mm=[60.7, 63.5, 125], keep_fixations=["hld-1"])]).revision
    actual = next(d for d in edited.item("opt-1").placement.dofs if d.axis.value == "Tz")
    assert actual.status.value == "NOT_DELIVERED" and actual.not_delivered_reason.value == "SLOT_NOT_ALONG_AXIS"


def test_half_turn_preserves_the_lens_reversed_in_its_seat(tmp_path):
    from kernel_fixture import look
    from test_plan_lens_seat import WARNING_CODE, add_mount

    doc = fork_catalog()
    doc["identities"] = [part for part in doc["identities"] if part["kind"] != "MOUNT"]
    add_mount(doc, size=25.4, trial=25.4, span=6., ring=2., shoulder_bore=24., ring_bore=23.5)
    plan = derive_fork(tmp_path, doc)
    reverse = dict(op="move_optic", item_id="opt-1", delta_design_mm=[0., 0., 0.],
                   quaternion_wxyz=look((-1., 0., 0.), (0., 0., 1.)))
    original = plan.edit([reverse]).revision
    seat, = h.finding(original, WARNING_CODE)
    assert seat.details["flipped"] is True
    op = frame(plan, translation_mm=[87.5, 62.5, original.frame.translation_mm[2]], yaw_deg=180)
    moved = plan.edit([op], require_check=True).revision
    after, = h.finding(moved, WARNING_CODE)
    assert after.details == seat.details and not h.codes(moved, "ERROR")


def test_two_chains_keep_the_named_hole_and_free_the_other_one(tmp_path):
    plan = h.derive(tmp_path, "folded")
    before = plan.head
    fixed = before.item("hld-1").placement.fixation.board_holes
    blocked = before.item("hld-2").placement.fixation.board_holes
    x, y, z = before.frame.translation_mm
    op = frame(plan, translation_mm=(x + 1, y - 1, z + 1), occupied=blocked, keep_fixations=["hld-1"])
    changed = plan.edit([op], require_check=True).revision
    assert changed.item("hld-1").placement.fixation.board_holes == fixed
    assert changed.item("hld-2").placement.fixation.board_holes not in (blocked, fixed)
    assert not h.codes(changed, "ERROR")
    for item in changed.items:
        if item.design_instance_id:
            old = before.item(item.item_id).placement.pose_in_lab.position_mm
            assert item.placement.pose_in_lab.position_mm == pytest.approx((old[0] + 1, old[1] - 1, old[2] + 1))


def test_a_separate_fork_keeps_its_identity_and_can_lock_or_avoid_a_hole(tmp_path):
    plan = derive_fork(tmp_path, fork_catalog())
    fork = h.hardware(plan.head, "opt-1")["FORK_CLAMP"]
    old = fork.placement.fixation.board_holes
    plan.edit([dict(op="pin", item_id=fork.item_id, pinned=True)])
    with pytest.raises(ap.AssemblyPlanError) as wrong_part:
        plan.edit([frame(plan, keep_fixations=["hld-1"])])
    assert wrong_part.value.details["op_code"] == "ROLE_MISMATCH"
    locked = plan.edit([frame(plan, keep_fixations=[fork.item_id])], require_check=True).revision
    assert locked.item(fork.item_id).placement.fixation.board_holes == old
    changed = plan.edit([frame(plan, occupied=old)], require_check=True).revision
    moved = changed.item(fork.item_id)
    assert moved.pinned and moved.identity == fork.identity and moved.placement.fixation.board_holes != old
    holder = changed.item("hld-1")
    assert holder.placement.fixation is None
    assert holder.placement.pose_in_lab.position_mm == moved.placement.pose_in_lab.position_mm
    assert holder.placement.pose_in_lab.quaternion_wxyz == (1., 0., 0., 0.)
    slot, = [r for r in changed.item("opt-1").placement.ranges if r.kind.value == "SLOT_TRAVEL"]
    assert slot.provided_by == fork.item_id
    assert ap.check_plan(plan).status == changed.status and not h.codes(changed, "ERROR")


@pytest.mark.parametrize("change", [
    dict(occupied=[[0, 0], [0, 0]]), dict(occupied=[[300, 1]]), dict(occupied=[[1, False]]),
    dict(yaw_deg=float("inf")), dict(translation_mm=[1, 1, float("nan")]), dict(yaw_deg=True),
    dict(keep_fixations=["mnt-1"]), dict(keep_fixations=["hld-1", "hld-1"]),
    dict(translation_mm=[61, 62.5, 215]), dict(translation_mm=[61, 300, 125]),
])
def test_invalid_frames_fail_atomically(tmp_path, change):
    plan = h.derive(tmp_path)
    before = plan.head
    with pytest.raises(ap.AssemblyPlanError) as caught:
        plan.edit([dict(op="pin", item_id="mnt-1", pinned=True), frame(plan, **change)])
    assert caught.value.code.value == "PLAN_OP_INVALID"
    assert plan.head == before and len(plan.history()) == 1


def test_a_locked_hole_cannot_be_stolen_or_moved_out_of_reach(tmp_path):
    plan = h.derive(tmp_path)
    old = plan.head.item("hld-1").placement.fixation.board_holes
    for request in (dict(occupied=old), dict(translation_mm=[85.7, 62.5, 125])):
        with pytest.raises(ap.AssemblyPlanError) as caught:
            plan.edit([frame(plan, keep_fixations=["hld-1"], **request)])
        assert caught.value.details["reason"] == "FIXATION_LOCKED"
    assert plan.head.revision == 1


def test_a_multi_hole_lock_is_never_silently_reduced_to_one_hole(tmp_path):
    plan = h.derive(tmp_path)
    base = plan.head
    holder = base.item("hld-1")
    placement = holder.placement
    fixing = placement.fixation.model_copy(update={"board_holes": ((1, 2), (3, 2))})
    dual = holder.model_copy(update={"placement": placement.model_copy(update={"fixation": fixing})})
    original = base.model_copy(update={"items": tuple(dual if i == holder else i for i in base.items)})
    request = EditRequestV1.model_validate({"ops": [frame(plan, keep_fixations=["hld-1"])]})
    with pytest.raises(ap.AssemblyPlanError) as caught:
        apply_ops(original, plan.project(), request.ops, plan.context())
    assert caught.value.details["reason"] == "MULTI_HOLE_FIXATION_UNSUPPORTED"


def test_bounded_search_distinguishes_exhaustion_from_impossibility(tmp_path):
    plan = h.derive(tmp_path, "folded")
    options = plan.head.derive_options
    budget = options.budget.model_copy(update={"max_chain_placements": 1})
    limited = plan.head.model_copy(update={"derive_options": options.model_copy(update={"budget": budget})})
    request = EditRequestV1.model_validate({"ops": [frame(plan)]})
    with pytest.raises(ap.AssemblyPlanError) as caught:
        apply_ops(limited, plan.project(), request.ops, plan.context())
    assert caught.value.details["reason"] == "BUDGET_EXHAUSTED"
    assert caught.value.details["counter"] == "CHAIN_PLACEMENTS"
    assert plan.edit([frame(plan)], require_check=True).revision.status.counts.error == 0


def test_no_authority_to_reposition_an_independent_lab_envelope(tmp_path):
    plan = h.derive(tmp_path)
    box = dict(shape="BOX", min_mm=[2, 1, 0], max_mm=[4, 3, 5])
    with pytest.raises(ap.AssemblyPlanError) as caught:
        plan.edit([dict(op="declare_envelope", label="Lab fixture", envelope=box), frame(plan)])
    assert caught.value.details["op_code"] == "ROLE_MISMATCH" and plan.head.revision == 1


def test_no_authority_to_reposition_a_bound_stage(trial):
    plan = derive_stage(trial)
    with pytest.raises(ap.AssemblyPlanError) as caught:
        plan.edit([frame(plan)])
    assert caught.value.details["op_code"] == "ROLE_MISMATCH" and plan.head.revision == 1


def test_rotation_moves_unmounted_anchors_without_clearing_the_reason(tmp_path, demoted_inputs):
    plan = h.derive(tmp_path, mechanical=[demoted_inputs[1]])
    warning, = h.finding(plan.head, "MOUNT_NOT_FOUND")
    moved = plan.edit([frame(plan, translation_mm=[75, 75, 125], yaw_deg=180)]).revision
    assert warning in moved.findings
    assert moved.item("opt-1").placement.pose_in_lab.position_mm == (75., 75., 125.)
    assert moved.item("cmp-1").placement.pose_in_lab.position_mm == pytest.approx((275., 75., 125.))
