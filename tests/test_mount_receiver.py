"""Synthetic contact measurements only. No supplier files or machine setup are required."""

from copy import deepcopy
import json

import pytest
from test_mechanical_translation_stage import VARIANTS, stage_row
from test_plan_clear_edge import row as edge  # noqa: F401
from test_plan_gimbal import GIMBAL, mechanical as mechanical
from test_plan_rectangular_filter import mount as mount
from test_plan_stage_binding import lift_inputs as lift_inputs
from test_plan_three_point import row as three  # noqa: F401
from test_plan_translation_stage import inputs as inputs

from os_optics.assembly_plan.kernel.geometry import rotate
from os_optics.assembly_plan.mount_receiver import solve_receiver
from os_optics.assembly_plan.translation_stage_plan import _digest


def _binding(identity, receiver, request, **facts):
    return dict(identity_digest=_digest(identity), receiver_digest=_digest(receiver),
                tested_request=deepcopy(request), **facts)


def _case(identity, receiver, *, facts=None, **patch):
    request = dict(
        case_id="demo", installation_face="BOTTOM", hole_uv_mm=[0, 0], slot_offset_x_mm=0,
        yaw_deg=0, thread="M4", underhead_mm=9, head_diameter_mm=7, head_height_mm=3,
    ) | patch
    if "grid" in patch:
        del request["hole_uv_mm"]
    measurements = dict(
        tap_correction_mm=[0, 0, 0], mount_datum_mm=[0, 0, 0], bore_span_mm=5, entry_relief_mm=0,
        bearing_bounds_mm=[-4, -8, 5, 9], slot_run_mm=2 if "gimbal" in identity else None,
        wall_mm=5.4, base_contact_mm2=15, base_area_mm2=27, head_contact_mm2=10, shank_margin_mm=0.5,
        head_gap_mm=1,
    ) | (facts or {})
    return dict(identity=identity, receiver=receiver, request=request,
                evidence=_binding(identity, receiver, request, **measurements))


@pytest.fixture
def slotted(mechanical):
    items = json.loads(mechanical)["identities"]
    return (next(x for x in items if x["opensci_sku"] == GIMBAL),
            next(x for x in items if x["kind"] == "BREADBOARD" and x["thread"] == "M6"))


def test_offset_applies_in_local_axes_before_yaw_and_does_not_shift_the_hole(slotted):
    part, board = slotted
    args = _case(part, board, thread="M6", head_diameter_mm=9, grid=[3, 4], slot_offset_x_mm=-1, yaw_deg=90,
                 facts=dict(shank_margin_mm=0.2, wall_mm=4, entry_relief_mm=0.1))
    original = deepcopy(args)
    result = solve_receiver(**args)
    x, y = (board["edge_offset_mm"] + board["pitch_mm"] * i for i in [3, 4])
    assert result["frame"] == "BOARD_TOP" and result["grid"] == [3, 4]
    assert result["pose"]["position_mm"] == pytest.approx([x, y + 1, 0])
    assert result["screw_pose"]["position_mm"] == pytest.approx([x, y, 4])
    assert rotate(result["pose"]["quaternion_wxyz"], (1, 0, 0)) == pytest.approx([0, 1, 0])
    assert result["checks"]["insertion_margin_mm"] == pytest.approx(0.1)
    assert result["checks"]["head_overlap_mm"] == pytest.approx(1.3)
    assert result["accessories"][0]["quantity"] == 1
    assert result["physical_fit"] == "UNVERIFIED" and result["purchase_bom"] == []
    assert args == original and solve_receiver(**json.loads(json.dumps(args))) == result


def test_lift_uses_per_hole_thread_counterbore_and_face_height_once(mount, lift_inputs):
    lift = lift_inputs[2]
    result = solve_receiver(**_case(mount, lift, facts=dict(tap_correction_mm=[0.0002, 0, 0])))
    assert result["pose"]["position_mm"] == pytest.approx([0.0002, 0, 90])
    assert result["screw_pose"]["position_mm"] == pytest.approx([0.0002, 0, 95.4])
    assert result["frame"] == "STAGE" and result["hole_uv_mm"] == [0, 0]
    assert result["checks"]["receiver_thread"] == "M4-6H"
    assert result["checks"]["insertion_mm"] == pytest.approx(3.6)
    assert result["checks"]["head_radial_margin_mm"] == 0.5
    assert result["checks"]["head_recess_mm"] == pytest.approx(1.6)
    assert result["geometry_status"] == "CONDITIONAL" and result["collision_status"] == "NOT_RUN"
    assert result["status"] == "INCOMPLETE"


def test_overhang_is_reported_in_receiver_axes_and_never_proves_load(mount, lift_inputs):
    args = _case(mount, lift_inputs[2], facts=dict(bearing_bounds_mm=[-4, -35, 5, 46]), yaw_deg=90)
    result = solve_receiver(**args)
    assert result["checks"]["bearing_overhang_mm"] == [15, 0, 4, 0]
    assert {"BEARING_OVERHANG", "LOCK_AND_LOAD_UNVERIFIED"} <= set(result["warnings"])


@pytest.mark.parametrize("face", ["X_LOW", "Y_LOW"])
def test_obround_keeps_reference_relative_to_selected_face(three, lift_inputs, face):  # noqa: F811
    args = _case(three, lift_inputs[2], installation_face=face, slot_offset_y_mm=2)
    result = solve_receiver(**args)
    assert result["installation_face"] == face
    assert result["pose"]["position_mm"] == [0, -2, 90]
    assert result["screw_pose"]["position_mm"] == [0, 0, 95.4]
    with pytest.raises(ValueError, match="INVALID_OBROUND_SLOT"):
        solve_receiver(**_case(three, lift_inputs[2], installation_face=face, slot_offset_y_mm=4))


def test_uniform_stage_tap_is_not_an_auxiliary_hole(slotted):
    part, _ = slotted
    stage = stage_row(VARIANTS[0])
    args = _case(part, stage, thread="M6", head_diameter_mm=8, facts=dict(shank_margin_mm=0.2))
    assert solve_receiver(**args)["pose"]["position_mm"] == stage["output_origin_mm"]
    with pytest.raises(ValueError, match="UNKNOWN_RECEIVER_TAP"):
        solve_receiver(**_case(part, stage, hole_uv_mm=stage["auxiliary_uv_mm"][0]))


@pytest.mark.parametrize("face", ["Z_LOW", "Y_LOW"])
def test_unsigned_bore_reports_protrusion_without_a_screw_or_world_placement(edge, lift_inputs, face):  # noqa: F811
    request = dict(case_id="reference", installation_face=face)
    stage = lift_inputs[2]
    evidence = _binding(edge, stage, request, bore_interval_mm=[1, 5], protrusion_bounds_mm=[1, 2, -3, 7, 8, 4])
    result = solve_receiver(edge, stage, request, evidence)
    assert result["pose"] is None and result["screw_pose"] is None
    assert result["geometry_status"] == "LOCAL_ONLY" and result["frame"] == "MOUNT"
    assert result["hole_uv_mm"] is None and not result["accessories"]
    assert result["checks"]["below_plane_mm"] == 3 and "CONNECTION_TYPE" in result["missing"]
    with pytest.raises(ValueError, match="UNREVIEWED_RECEIVER_REQUEST"):
        solve_receiver(edge, stage, dict(request, thread="M6"), evidence)


@pytest.mark.parametrize(("change", "reason"), [
    (dict(hole_uv_mm=[12.5, 12.5]), "RECEIVER_THREAD_MISMATCH"),
    (dict(hole_uv_mm=[0, 1]), "UNKNOWN_RECEIVER_TAP"),
    (dict(head_height_mm=4.7), "COUNTERBORE_HEAD_CLEARANCE"),
    (dict(head_diameter_mm=8), "COUNTERBORE_HEAD_CLEARANCE"),
    (dict(head_diameter_mm=5), "FASTENER_DIAMETER_MISMATCH"),
    (dict(slot_offset_x_mm=-0.1), "INVALID_COUNTERBORE_CONNECTION"),
    (dict(facts=dict(wall_mm=4)), "COUNTERBORE_WALL_MISMATCH"),
    (dict(underhead_mm=10.41), "FASTENER_INSERTION_OUT_OF_RANGE"),
    (dict(underhead_mm=5.4), "FASTENER_INSERTION_OUT_OF_RANGE"),
    (dict(facts=dict(tap_correction_mm=[1, 2, 3])), "RECEIVER_DATUM_MISMATCH"),
    (dict(facts=dict(shank_margin_mm=1)), "FASTENER_DIAMETER_MISMATCH"),
    (dict(facts=dict(base_contact_mm2=28)), "INVALID_BEARING_AREA"),
])
def test_inconsistent_evidence_cannot_authorize_connection(mount, lift_inputs, change, reason):
    with pytest.raises(ValueError, match=reason):
        solve_receiver(**_case(mount, lift_inputs[2], **change))


def test_binding_protects_both_identities_and_reviewed_hardware(mount, lift_inputs):
    args = _case(mount, lift_inputs[2])
    for key in ("identity", "receiver", "request"):
        changed = deepcopy(args)
        changed[key]["changed"] = True
        with pytest.raises(ValueError, match="RECEIVER_IDENTITY_MISMATCH|UNREVIEWED_RECEIVER_REQUEST"):
            solve_receiver(**changed)
    for patch in (dict(head_gap_mm=0), dict(head_contact_mm2=False), dict(base_contact_mm2=0)):
        with pytest.raises(ValueError):
            solve_receiver(**_case(mount, lift_inputs[2], facts=patch))


def test_open_slot_and_board_limits(slotted):
    mount, board = slotted
    for patch in (dict(grid=[-1, 1]), dict(grid=[False, 0]), dict(grid=[123456, 1]),
                  dict(slot_offset_x_mm=0.1), dict(slot_offset_x_mm=-2.1)):
        with pytest.raises(ValueError):
            fields = dict(grid=[0, 0], thread="M6", head_diameter_mm=8, facts=dict(shank_margin_mm=0.2))
            solve_receiver(**_case(mount, board, **(fields | patch)))
