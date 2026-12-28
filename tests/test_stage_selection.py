"""Exercise native automatic selection through the assembly kernel export."""

from math import cos, pi, sin

import pytest

from os_optics.assembly_plan.kernel import select_translation_stage
from test_translation_stage_kernel import BOARD, HOLES, PAYLOAD, catalog as catalog, solve as solve, stage_sku


def _request(**changes):
    return dict(board_sku=BOARD, payload=PAYLOAD, required_normal="+Z", local_axes=["X"],
                quaternion_wxyz=[1, 0, 0, 0]) | changes


def test_automatic_selection_prefers_fewer_axes_and_central_holes(catalog):
    fit = select_translation_stage(catalog, **_request())
    assert fit["stage_sku"] == stage_sku("S")
    assert fit["yaw_deg"] == 0
    assert fit["base_mm"] == [137.5, 137.5, 0]
    other = select_translation_stage(catalog, **_request(occupied=[fit["holes"][0]]))
    assert fit["holes"][0] not in other["holes"]


def test_diagonal_local_translation_uses_both_world_guides(catalog):
    fit = select_translation_stage(catalog, **_request(quaternion_wxyz=[cos(pi/8), 0, 0, sin(pi/8)]))
    assert fit["stage_sku"] == stage_sku("XY")
    assert fit["directions_mm"] == {"lower": [1, 0, 0], "upper": [0, 1, 0]}
    assert fit["local_directions"]["lower"] == pytest.approx([2**-0.5, -2**-0.5, 0])
    assert fit["local_directions"]["upper"] == pytest.approx([2**-0.5, 2**-0.5, 0])


def test_signed_normal_and_local_vertical_subspace(catalog):
    fit = select_translation_stage(catalog, **_request(
        required_normal="-X", local_axes=["X", "Z"], quaternion_wxyz=[2**-0.5, 0, 0, 2**-0.5],
    ))
    assert fit["stage_sku"] == stage_sku("XZ")
    assert fit["yaw_deg"] == 90
    assert fit["directions_mm"] == {"X": [0, 1, 0], "Z": [0, 0, 1]}


def test_target_and_b_result_contract(catalog, solve):
    ref = solve()
    anchor = ref["anchor_mm"].copy()
    anchor[0] += 12.5
    fixed = _request(stage_sku=stage_sku("S"), holes=HOLES, yaw_deg=0, target_anchor_mm=anchor)
    fit = select_translation_stage(catalog, **(fixed | {"assume_midstroke": True}))
    assert fit == solve(positions_mm={"single": 12.5}, reference_from_min_mm={"single": 12.5}) | {
        "directions_mm": {"single": [1, 0, 0]}, "local_directions": {"single": [1, 0, 0]},
    }
    with pytest.raises(ValueError, match="^UNKNOWN_REFERENCE$"):
        select_translation_stage(catalog, **fixed)
    with pytest.raises(ValueError, match="^TRAVEL_EXCEEDED$"):
        select_translation_stage(catalog, **(fixed | {"assume_midstroke": True,
                                                     "target_anchor_mm": [anchor[0] + 0.01, *anchor[1:]]}))
    with pytest.raises(ValueError, match="^TARGET_UNREACHABLE$"):
        select_translation_stage(catalog, **(fixed | {"target_anchor_mm": [anchor[0], anchor[1], anchor[2] + 1]}))


def test_start_sweep_uses_b(catalog, solve):
    ref = solve("YZ")
    anchor = ref["anchor_mm"].copy()
    anchor[1] += 12.5
    request = _request(stage_sku=stage_sku("YZ"), holes=HOLES, yaw_deg=0, required_normal="+Y", local_axes=["Y"],
                       assume_midstroke=True, target_anchor_mm=anchor,
                       obstacles=[{"min_mm": [180, 181, 62], "max_mm": [190, 183, 64]}])
    assert select_translation_stage(catalog, **request)["start_positions_mm"] == {"Y": 0, "Z": 0}
    with pytest.raises(ValueError, match="^PATH_COLLISION$"):
        select_translation_stage(catalog, **(request | {"start_positions_mm": {"Y": -12.5}}))


@pytest.mark.parametrize("changes", [
    {"local_axes": ["X", "X"]}, {"quaternion_wxyz": [2, 0, 0, 0]},
    {"target_anchor_mm": [0, False, 0]}, {"start_positions_mm": {}}, {"holes": []},
    {"yaw_deg": True}, {"required_normal": "Z"}, {"payload": None},
])
def test_invalid_requests(catalog, changes):
    with pytest.raises(ValueError, match="^INVALID_REQUEST$"):
        select_translation_stage(catalog, **_request(**changes))
