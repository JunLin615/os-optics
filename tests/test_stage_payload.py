"""Composition of an authenticated plate with one moving output face. No extra virtual plate."""

import json
from copy import deepcopy

import pytest
from test_component_interface import _run
from test_mechanical_detector_adapter import SKU, row
from test_mechanical_translation_stage import VARIANTS, catalog_bytes, stage_row
from test_plan_component_catalog import stage_document
from test_plan_embedded_collision import packed
from test_plan_stage_binding import lift_inputs as lift_inputs
from test_plan_translation_stage import inputs as inputs
from test_translation_stage_kernel import BOARD, HOLES, PAYLOAD, stage_sku

from os_optics.assembly_plan.kernel.geometry import rotate
from os_optics.assembly_plan.stage_payload import reopen_stage, solve_stage
from os_optics.assembly_plan.translation_stage_plan import TranslationStagePlanner, _digest


def _request(variant="S", **other):
    return dict(stage_sku=stage_sku(variant), board_sku=BOARD, holes=HOLES, payload=SKU) | other


@pytest.mark.parametrize("token", ["S", "XY", "XZ", "YZ", "XYZ"])
def test_real_plate_replaces_virtual_plate_and_faces_outwards(token):
    base = catalog_bytes(*(stage_row(v) for v in VARIANTS))
    request = _request(token)
    stage = solve_stage(base, request, adapter=row())
    assert stage["scope"] == "PREVIEW_ONLY" and stage["status"] == "INCOMPLETE"
    assert stage["physical_fit"] == "UNVERIFIED" and not stage["purchase_bom"]
    assert [p["role"] for p in stage["design_bom"]["parts"]] == ["BREADBOARD", "TRANSLATION_STAGE", "DETECTOR_ADAPTER"]
    assert PAYLOAD not in json.dumps(stage)
    assert "DETECTOR_ATTACHMENT" in stage["unverified"]
    plate = stage["adapter"]
    assert plate["detector_attachment"] == "UNVERIFIED" and plate["counterbore_side"] == "OUTWARD"
    assert plate["overall_size_mm"] == [65, 65, 8]
    assert plate["radial_clearance_mm"] == pytest.approx(0.3)
    placement = stage["placement"]
    assert plate["position_mm"] == placement["output_mm"]
    assert plate["outer_face_mm"] == placement["anchor_mm"]
    axis = [0, 1, 0] if "Z" in token else [0, 0, 1]
    assert rotate(plate["quaternion_wxyz"], (0, 0, 1)) == pytest.approx(axis)
    taps = {p["key"]: p for p in stage["output_taps"]}
    assert len(set(plate["tap_keys"])) == 4
    assert [taps[key]["position_mm"] for key in plate["tap_keys"]] == plate["holes_mm"]
    assert all(taps[key]["thread"].startswith("M6") for key in plate["tap_keys"])
    assert ("SERIES_THREAD_ONLY" in placement["warnings"]) == (token in ("XZ", "YZ"))
    assert reopen_stage(base, json.loads(json.dumps(stage)), request, adapter=row()) == stage


def test_upright_payload_moves_exactly_once_on_nonzero_yaw(inputs):
    base = inputs[0]
    request = _request("XYZ", yaw_deg=90, positions_mm={"X": 3, "Y": -4, "Z": 2},
                       reference_from_min_mm={"X": 12.5, "Y": 12.5, "Z": 12.5})
    snapshot = solve_stage(base, request, adapter=row())
    placement, plate = snapshot["placement"], snapshot["adapter"]
    assert placement["body_offsets_mm"]["Z"] == [4, 3, 2]
    assert plate["position_mm"] == pytest.approx([144.275862, 140.499923, 77.500114])
    assert plate["outer_face_mm"] == pytest.approx([136.275862, 140.499923, 77.500114])
    assert plate["holes_mm"][0] == pytest.approx([144.275862, 127.999923, 90.000114])
    assert rotate(plate["quaternion_wxyz"], (0, 1, 0)) == pytest.approx([0, 0, -1])
    assert plate["bounds_mm"] == pytest.approx([136.275862, 107.999923, 45.000114, 144.275862, 172.999923, 110.000114])
    assert plate["overhang_mm"] == pytest.approx([0.0889, 0])


def test_mixed_lift_taps_and_empty_output_frame(lift_inputs):
    _, _, lift, _ = lift_inputs
    lift["output_size_mm"] = [60, 60]
    base = catalog_bytes(lift)
    req = _request(stage_sku=lift["opensci_sku"], positions_mm={"Z": 2}, reference_from_min_mm={"Z": 0})
    actual = solve_stage(base, req, adapter=row())
    assert actual["adapter"]["outer_face_mm"] == [187.5, 137.5, 100]
    assert actual["adapter"]["overhang_mm"] == [2.5, 2.5]
    assert "PAYLOAD_OVERHANG" in actual["placement"]["warnings"]
    assert actual["output_taps"][0]["thread"] == "M4-6H"
    assert "output.tap.1" not in actual["adapter"]["tap_keys"]
    fit = _run("stage_pattern", row(), {"stage_sku": "s"}, {}, {"s": lift})
    assert fit["hole_uv_mm"] == actual["adapter"]["hole_uv_mm"]
    empty = solve_stage(base, dict(req, payload="EMPTY"))
    assert "adapter" not in empty and empty["placement"]["payload_holes_mm"] == []
    assert empty["placement"]["anchor_mm"] == [187.5, 137.5, 92]
    assert empty["placement"]["start_anchor_mm"] == [187.5, 137.5, 90]
    assert [a["purpose"] for a in empty["design_bom"]["accessories"]] == ["M6_BASE_CONNECTION"]
    assert PAYLOAD not in json.dumps(empty)


@pytest.mark.parametrize("missing", [False, True])
def test_mixed_taps_require_one_matching_thread_per_hole(lift_inputs, missing):
    _, _, lift, _ = lift_inputs
    if missing:
        lift["output_taps"].pop(1)
    else:
        lift["output_taps"][1]["thread"] = "M4-6H"
        lift["output_taps"].sort(key=lambda tap: (tap["thread"], tap["uv_mm"]))
    error = "STAGE_HOLE_MISMATCH" if missing else "STAGE_THREAD_MISMATCH"
    base = catalog_bytes(lift)
    with pytest.raises(ValueError, match=error):
        solve_stage(base, _request(stage_sku=lift["opensci_sku"]), adapter=row())
    with pytest.raises(ValueError, match=error):
        _run("stage_pattern", row(), {"stage_sku": "s"}, {}, {"s": lift})


def test_plate_and_board_ports_do_not_share_occupancy(inputs):
    base = inputs[0]
    for changes, error in [
        (dict(occupied=[HOLES[0]]), "HOLE_OCCUPIED"),
        (dict(occupied_output_uv_mm=[[-12.5, 12.5]]), "OUTPUT_HOLE_OCCUPIED"),
        (dict(occupied_output_uv_mm=[[0, 0], [0, 0]]), "INVALID_OUTPUT_HOLES"),
        (dict(occupied_output_uv_mm=[[0, False]]), "INVALID_OUTPUT_HOLES"),
        (dict(occupied_output_uv_mm=[[1, 2]]), "INVALID_OUTPUT_HOLES"),
        (dict(holes=HOLES[:-1] + [HOLES[0]]), "INVALID_HOLES"),
    ]:
        with pytest.raises(ValueError, match=f"^{error}$"):
            solve_stage(base, _request(**changes), adapter=row())
    req = _request(occupied=[[0, 0]], occupied_output_uv_mm=[[0, 0]])
    before = deepcopy(req)
    plan = solve_stage(base, req, adapter=row())
    assert plan["request"] == before == req


def test_selection_uses_requested_thickness_for_world_target_and_rejects_virtual_locks(inputs):
    base = inputs[0]
    req = _request(required_normal="+Z", local_axes=["X"], quaternion_wxyz=[1, 0, 0, 0], yaw_deg=0,
                   target_anchor_mm=[191.512, 137.512, 35], assume_midstroke=True)
    adapter = dict(row(), overall_size_mm=[65, 65, 10])
    plan = solve_stage(base, {"select": req}, adapter=adapter)
    assert plan["placement"]["positions_mm"] == pytest.approx({"single": 4})
    assert plan["adapter"]["outer_face_mm"] == pytest.approx(req["target_anchor_mm"])
    with pytest.raises(ValueError, match="TARGET_UNREACHABLE"):
        solve_stage(base, {"select": req}, adapter=row())
    req.update(payload="EMPTY", target_anchor_mm=[191.512, 137.512, 25])
    assert solve_stage(base, {"select": req})["placement"]["positions_mm"] == pytest.approx({"single": 4})


def test_bigger_plate_obstructed_at_edge_or_during_motion_where_virtual_plate_clears(inputs):
    base = inputs[0]
    obs = [{"min_mm": [218, 130, 26], "max_mm": [219, 131, 27]}]
    virtual = _request(payload=PAYLOAD, obstacles=obs)
    assert solve_stage(base, virtual) == TranslationStagePlanner(base).plan(virtual)
    with pytest.raises(ValueError, match="PAYLOAD_COLLISION"):
        solve_stage(base, _request(obstacles=obs), adapter=row())
    # XY travels first along X and then along Y. Only the larger plate reaches this obstacle mid-move.
    obs = [{"min_mm": [228, 106, 40], "max_mm": [229, 107, 41]}]
    req = _request("XY", positions_mm={"lower": 10, "upper": 10}, reference_from_min_mm={"lower": 12.5, "upper": 12.5},
                   obstacles=obs)
    with pytest.raises(ValueError, match="PATH_COLLISION"):
        solve_stage(base, req, adapter=row())
    assert solve_stage(base, dict(req, order=["upper", "lower"]), adapter=row())["adapter"]
    assert solve_stage(base, dict(req, payload=PAYLOAD))["placement"]


def test_moving_payload_board_edge_and_nonsquare_yaw(inputs):
    base = inputs[0]
    req = _request(holes=[[0, 0], [0, 2], [2, 0], [2, 2]], positions_mm={"single": -10},
                   reference_from_min_mm={"single": 12.5})
    with pytest.raises(ValueError, match="BOARD_EDGE"):
        solve_stage(base, req, adapter=row())
    assert solve_stage(base, dict(req, payload=PAYLOAD))["placement"]
    rect = dict(row(), overall_size_mm=[60, 80, 8])
    plate = solve_stage(base, _request(yaw_deg=90), adapter=rect)["adapter"]
    assert plate["bounds_mm"] == pytest.approx([147.488, 107.512, 25, 227.488, 167.512, 33])


def test_registered_13_screen_reselects_and_binds_every_external_input():
    doc, stage = stage_document()
    base = packed(doc)
    plate = row()
    plate["collision"] = dict(mode="screen", quality="reviewed", bounds_mm=[-33, -33, 0, 33, 33, 9],
                              bodies=[dict(id="b0", kind="box", min_mm=[-33, -33, 0], max_mm=[33, 33, 9])])
    req = dict(board_sku=BOARD, stage_sku=stage["opensci_sku"], local_axes=["X", "Y"], payload=SKU,
               quaternion_wxyz=[1, 0, 0, 0], required_normal="+Z")
    original = solve_stage(base, {"select": req}, adapter=plate)
    fixed = original["placement"]
    x, y, z = fixed["output_mm"]
    assert original["adapter"]["bounds_mm"] == [x - 33, y - 33, z, x + 33, y + 33, z + 9]
    conflict = dict(req, obstacles=[dict(min_mm=[x, y, 1], max_mm=[x + 1, y + 1, 2])])
    alt = solve_stage(base, {"select": conflict}, adapter=plate)
    assert alt["placement"]["holes"] != fixed["holes"]
    with pytest.raises(ValueError, match="STAGE_ENVELOPE_OBSTACLE"):
        solve_stage(base, {"select": dict(conflict, holes=fixed["holes"], yaw_deg=0)}, adapter=plate)
    with pytest.raises(ValueError, match="ADAPTER_COLLISION_REQUIRED"):
        solve_stage(base, {"select": req}, adapter=row())
    with pytest.raises(ValueError, match="ADAPTER_COLLISION_UNVERIFIED"):
        solve_stage(base, {"select": req}, adapter=dict(plate, collision=dict(
            plate["collision"], mode="unverified", quality="quarantined", bodies=[])))
    fake = deepcopy(original)
    fake["adapter"]["position_mm"][0] += 1
    del fake["digest"]
    fake["digest"] = _digest(fake)
    with pytest.raises(ValueError, match="STALE"):
        reopen_stage(base, fake, {"select": req}, adapter=plate)
    with pytest.raises(ValueError, match="STALE"):
        reopen_stage(base, original, {"select": req}, adapter=dict(plate, stage_counterbore_depth_mm=6.5))


def test_incompatible_or_injected_payload_cannot_replace_selected_part(inputs):
    base = inputs[0]
    with pytest.raises(ValueError, match="INVALID_PAYLOAD"):
        TranslationStagePlanner(base).plan(_request())
    with pytest.raises(ValueError, match="INVALID_PAYLOAD"):
        solve_stage(base, _request())
    with pytest.raises(ValueError, match="INVALID_PAYLOAD"):
        solve_stage(base, _request(payload="EMPTY"), adapter=row())
    with pytest.raises(ValueError, match="INVALID_REQUEST"):
        solve_stage(base, _request(load=row()), adapter=row())
    with pytest.raises(ValueError, match="STAGE_HOLE_MISMATCH"):
        solve_stage(base, _request(), adapter=dict(row(), mounting_pitch_mm=[20, 25]))
    with pytest.raises(ValueError, match="STAGE_THREAD_MISMATCH"):
        solve_stage(base, _request(), adapter=dict(row(), stage_clearance_diameter_mm=5.9))
    with pytest.raises(ValueError, match="COMPONENT_IDENTITY_CONFLICT"):
        solve_stage(catalog_bytes(row(), stage_row(VARIANTS[0])), _request(),
                    adapter=dict(row(), overall_size_mm=[65, 65, 10]))
