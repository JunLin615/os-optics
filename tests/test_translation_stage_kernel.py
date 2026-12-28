"""Check stage placement against the native catalog fixtures."""

import json
from dataclasses import replace
from math import nextafter

import pytest

from os_optics.assembly_plan.kernel.catalog import KernelCatalog
from os_optics.assembly_plan.kernel.translation_stage import place_translation_stage
from os_optics.assembly_plan.mechanical import MechanicalSources
from test_mechanical_translation_stage import VARIANTS, catalog_bytes, stage_row

BOARD = "OS-MECH-TEST-BREADBOARD-300X300-M6G25"
HOLES = [[8, 6], [6, 6], [8, 4], [6, 4]]
PAYLOAD = "VIRTUAL_PLATE_50X50X8"


def stage_sku(variant):
    return f"OS-MECH-STAGE-{variant}-T25"


@pytest.fixture(scope="module")
def catalog():
    data = catalog_bytes(*(stage_row(variant) for variant in VARIANTS))
    return KernelCatalog.from_sources(MechanicalSources.of(data))


@pytest.fixture
def solve(catalog):
    def place(variant="S", **changes):
        request = dict(stage_sku=stage_sku(variant), board_sku=BOARD, holes=HOLES, payload=PAYLOAD)
        return place_translation_stage(catalog, **(request | changes))

    return place


@pytest.mark.parametrize(("variant", "axes", "center", "anchor", "series"), [
    ("S", ["single"], [187.512, 137.512, 25], [187.512, 137.512, 33], False),
    ("XY", ["lower", "upper"], [187.48799, 137.5, 38], [187.48799, 137.5, 46], False),
    ("XZ", ["X", "Z"], [186.715681, 187.95, 62.489919], [186.715681, 195.95, 62.489919], True),
    ("YZ", ["Y", "Z"], [187.499223, 184.807069, 62.270714], [187.499223, 192.807069, 62.270714], True),
    ("XYZ", ["X", "Y", "Z"], [187.499923, 184.724138, 75.500114], [187.499923, 192.724138, 75.500114], False),
])
def test_static_mounts_are_json_with_catalog_reference_frames(solve, variant, axes, center, anchor, series):
    result = solve(variant, occupied=[[7, 5]])
    assert result == json.loads(json.dumps(result, allow_nan=False))
    assert result["stage_sku"] == stage_sku(variant)
    assert result["board_sku"] == BOARD
    assert result["yaw_deg"] == 0
    assert result["holes"] == sorted(HOLES)
    assert result["base_mm"] == [187.5, 137.5, 0]
    assert result["axis_keys"] == result["order"] == axes
    assert result["positions_mm"] == dict.fromkeys(axes, 0)
    assert result["start_positions_mm"] == dict.fromkeys(axes, 0)
    assert result["start_anchor_mm"] == result["anchor_mm"]
    assert result["preview_risks"] == []
    assert "PREVIEW_ENVELOPE_RISK" not in result["warnings"]
    assert result["reference_from_min_mm"] == {}
    assert result["remaining_mm"] == dict.fromkeys(axes)
    assert result["body_offsets_mm"] == {key: [0, 0, 0] for key in ["base", *axes]}
    assert result["output_mm"] == pytest.approx(center)
    assert result["anchor_mm"] == pytest.approx(anchor)
    assert result["taps_mm"][3] == result["output_mm"]
    assert {"FULL_BODY_INTERFERENCE_UNVERIFIED", "FASTENERS_UNVERIFIED", "LOCK_AND_LOAD_UNVERIFIED"} <= set(result["warnings"])
    assert ("SERIES_THREAD_ONLY" in result["warnings"]) == series
    assert "PREVIEW_ASSUMPTION" not in result["warnings"]


def test_rotated_vertical_taps_and_motion_follow_physical_layers(solve):
    result = solve("XYZ", yaw_deg=90, required_axes=["X", "Y", "Z"], required_normal="-X",
                   positions_mm={"X": 3, "Y": -4, "Z": 2}, reference_from_min_mm={"X": 8, "Y": 9, "Z": 6},
                   order=["Z", "Y", "X"])
    assert result["body_offsets_mm"] == {"base": [0, 0, 0], "X": [0, 3, 0], "Y": [4, 3, 0], "Z": [4, 3, 2]}
    assert result["order"] == ["Z", "Y", "X"]
    assert result["remaining_mm"] == {"X": [-11, 14], "Y": [-5, 20], "Z": [-8, 17]}
    assert result["normal"] == [-1, 0, 0]
    assert result["output_mm"] == pytest.approx([144.275862, 140.499923, 77.500114])
    assert result["anchor_mm"] == pytest.approx([136.275862, 140.499923, 77.500114])
    assert list(zip(*result["taps_mm"]))[1] == pytest.approx(
        [127.999923, 127.999923, 140.499923, 140.499923, 140.499923, 152.999923, 152.999923]
    )
    assert list(zip(*result["taps_mm"]))[2] == pytest.approx(
        [90.000114, 65.000114, 102.500114, 77.500114, 52.500114, 90.000114, 65.000114]
    )
    assert result["payload_holes_mm"] == [[tap[0] - 8, *tap[1:]] for i, tap in enumerate(result["taps_mm"])
                                          if i in (0, 1, 5, 6)]
    assert "PREVIEW_ASSUMPTION" in result["warnings"]


@pytest.mark.parametrize(("yaw", "axis", "offset"), [
    (0, "X", [5, 0, 0]), (90, "Y", [0, 5, 0]), (180, "X", [-5, 0, 0]), (270, "Y", [0, -5, 0]),
])
def test_single_stage_guide_and_long_tap_row_rotate_together(solve, yaw, axis, offset):
    result = solve(yaw_deg=yaw, required_axes=[axis], required_normal="+Z", positions_mm={"single": 5},
                   reference_from_min_mm={"single": 12.5})
    assert result["normal"] == [0, 0, 1]
    assert result["body_offsets_mm"]["single"] == offset
    row_span = [b - a for a, b in zip(result["taps_mm"][0], result["taps_mm"][6])]
    assert row_span == pytest.approx([10 * value for value in offset])


def test_upper_axis_does_not_move_lower_body(solve):
    result = solve("XY", positions_mm={"upper": -8}, reference_from_min_mm={"upper": 8})
    assert result["body_offsets_mm"] == {"base": [0, 0, 0], "lower": [0, 0, 0], "upper": [0, -8, 0]}
    assert result["positions_mm"] == {"lower": 0, "upper": -8}
    assert result["reference_from_min_mm"] == {"upper": 8}
    assert result["remaining_mm"] == {"lower": None, "upper": [0, 25]}
    assert result["output_mm"] == pytest.approx([187.48799, 129.5, 38])


@pytest.mark.parametrize(("changes", "code"), [
    ({"stage_sku": BOARD}, "UNKNOWN_STAGE"),
    ({"board_sku": stage_sku("S")}, "UNKNOWN_BOARD"),
    ({"holes": HOLES[:3]}, "INVALID_HOLES"),
    ({"holes": HOLES + [[7, 5]]}, "INVALID_HOLES"),
    ({"holes": [*HOLES[:3], HOLES[0]]}, "INVALID_HOLES"),
    ({"holes": [*HOLES[:3], [12, 4]]}, "INVALID_HOLES"),
    ({"holes": [*HOLES[:3], [True, 4]]}, "INVALID_HOLES"),
    ({"holes": [*HOLES[:3], [6.0, 4]]}, "INVALID_HOLES"),
    ({"holes": [*HOLES[:3], (6, 4)]}, "INVALID_HOLES"),
    ({"holes": [[6, 4], [6, 5], [8, 4], [8, 5]]}, "BASE_PATTERN_MISMATCH"),
    ({"holes": [[6, 4], [6, 6], [8, 4], [7, 6]]}, "BASE_PATTERN_MISMATCH"),
    ({"occupied": [[8, 4]]}, "HOLE_OCCUPIED"),
    ({"control": "MOTORIZED"}, "CONTROL_MISMATCH"),
    ({"yaw_deg": 90, "required_axes": ["X"]}, "AXIS_MISMATCH"),
    ({"required_normal": "-Z"}, "FACE_MISMATCH"),
    ({"require_lock": True}, "LOCK_UNVERIFIED"),
    ({"counterbore_side": "BOTTOM"}, "COUNTERBORE_ORIENTATION"),
    ({"use_auxiliary": True}, "AUXILIARY_UNVERIFIED"),
    ({"payload": "UNSUPPORTED-ADAPTER"}, "INVALID_PAYLOAD"),
    ({"payload": None}, "INVALID_PAYLOAD"),
    ({"other": 0}, "INVALID_REQUEST"),
    ({"yaw_deg": True}, "INVALID_REQUEST"),
    ({"yaw_deg": -90}, "INVALID_REQUEST"),
    ({"stage_sku": []}, "INVALID_REQUEST"),
    ({"control": 0}, "INVALID_REQUEST"),
    ({"counterbore_side": []}, "INVALID_REQUEST"),
    ({"use_auxiliary": 1}, "INVALID_REQUEST"),
    ({"require_lock": 0}, "INVALID_REQUEST"),
    ({"occupied": {(8, 4)}}, "INVALID_HOLES"),
    ({"occupied": [[6, -1]]}, "INVALID_HOLES"),
    ({"occupied": [[7, 5], [7, 5]]}, "INVALID_HOLES"),
    ({"occupied": [[True, 4]]}, "INVALID_HOLES"),
    ({"required_axes": ["+X"]}, "INVALID_REQUEST"),
    ({"required_axes": [[], "X"]}, "INVALID_REQUEST"),
    ({"required_normal": "Z"}, "INVALID_REQUEST"),
    ({"order": ["single", "single"]}, "INVALID_REQUEST"),
    ({"order": ["X"]}, "INVALID_REQUEST"),
    ({"order": None}, "INVALID_REQUEST"),
    ({"order": ("single",)}, "INVALID_REQUEST"),
    ({"positions_mm": {"X": 1}}, "INVALID_REQUEST"),
    ({"positions_mm": {"single": True}}, "INVALID_REQUEST"),
    ({"positions_mm": {"single": float("nan")}}, "INVALID_REQUEST"),
    ({"positions_mm": {"single": float("inf")}}, "INVALID_REQUEST"),
    ({"reference_from_min_mm": {"unknown": 12.5}}, "INVALID_REQUEST"),
    ({"reference_from_min_mm": {"single": -0.1}}, "INVALID_REQUEST"),
    ({"reference_from_min_mm": {"single": nextafter(25, 26)}}, "INVALID_REQUEST"),
    ({"obstacles": [{"min_mm": [0, 0, 0], "max_mm": [1, 0, 1]}]}, "INVALID_REQUEST"),
    ({"obstacles": [{"min_mm": [0, 0, 0], "max_mm": [1, 1, float("inf")]}]}, "INVALID_REQUEST"),
    ({"obstacles": [{"min_mm": [0, 0, 0], "max_mm": [1, 1, 1], "label": "fixture"}]}, "INVALID_REQUEST"),
    ({"obstacles": [{"min_mm": (0, 0, 0), "max_mm": [1, 1, 1]}]}, "INVALID_REQUEST"),
    ({"positions_mm": {"single": 25}}, "UNKNOWN_REFERENCE"),
    ({"positions_mm": {"single": nextafter(25, 26)}}, "TRAVEL_EXCEEDED"),
    ({"positions_mm": {"single": -(10 ** 400)}}, "TRAVEL_EXCEEDED"),
])
def test_rejection_codes(solve, changes, code):
    with pytest.raises(ValueError, match=f"^{code}$"):
        solve(**changes)


def test_payload_must_be_explicit(catalog):
    with pytest.raises(ValueError, match="^INVALID_PAYLOAD$"):
        place_translation_stage(catalog, stage_sku=stage_sku("S"), board_sku=BOARD, holes=HOLES)


@pytest.mark.parametrize(("h", "q", "remaining"), [(8, -8, [0, 25]), (8, 17, [-25, 0]), (0, 25, [-25, 0]),
                                                  (25, -25, [0, 25]), (0, 0, [0, 25])])
def test_travel_is_closed_at_explicit_limits(solve, h, q, remaining):
    result = solve(positions_mm={"single": q}, reference_from_min_mm={"single": h})
    assert result["remaining_mm"] == {"single": remaining}
    assert "PREVIEW_ASSUMPTION" in result["warnings"]


@pytest.mark.parametrize("q", [nextafter(-8, -9), nextafter(17, 18)])
def test_travel_rejects_next_float_beyond_either_limit(solve, q):
    with pytest.raises(ValueError, match="^TRAVEL_EXCEEDED$"):
        solve(positions_mm={"single": q}, reference_from_min_mm={"single": 8})


@pytest.mark.parametrize(("board_changes", "holes", "code"), [
    ({"thread": "M4"}, HOLES, "BASE_PATTERN_MISMATCH"),
    ({"pitch_mm": 20}, HOLES, "BASE_PATTERN_MISMATCH"),
    ({"size_x_mm": 49, "edge_offset_mm": 1}, [[0, 0], [0, 2], [2, 0], [2, 2]], "BOARD_EDGE"),
])
def test_board_thread_pitch_and_physical_edge(catalog, board_changes, holes, code):
    board = replace(catalog.member(BOARD), **board_changes)
    with pytest.raises(ValueError, match=f"^{code}$"):
        place_translation_stage(catalog.with_boards([board]), stage_sku=stage_sku("S"), board_sku=BOARD,
                                holes=holes, payload=PAYLOAD)


def test_payload_board_edge_checks_reference_and_target(solve):
    with pytest.raises(ValueError, match="^BOARD_EDGE$"):
        solve("YZ", holes=[[6, 9], [6, 11], [8, 9], [8, 11]], positions_mm={"Y": -20},
              reference_from_min_mm={"Y": 25})
    with pytest.raises(ValueError, match="^BOARD_EDGE$"):
        solve(holes=[[9, 4], [9, 6], [11, 4], [11, 6]], positions_mm={"single": 12.5},
              reference_from_min_mm={"single": 12.5})
    assert solve("XY", holes=[[6, 9], [6, 11], [8, 9], [8, 11]], positions_mm={"upper": 12.5},
                 reference_from_min_mm={"upper": 12.5})["output_mm"][1] == 275


def test_order_changes_the_sweep_without_changing_the_target(solve):
    move = dict(positions_mm={"lower": 12, "upper": 12}, reference_from_min_mm={"lower": 12, "upper": 12})
    obstacle = {"min_mm": [216, 115, 39], "max_mm": [217, 116, 40]}
    with pytest.raises(ValueError, match="^PATH_COLLISION$"):
        solve("XY", **move, obstacles=[obstacle])
    result = solve("XY", **move, obstacles=[obstacle], order=["upper", "lower"])
    assert result["output_mm"] == solve("XY", **move)["output_mm"]


@pytest.mark.parametrize(("y", "code"), [(188, "PAYLOAD_COLLISION"), (200, "PATH_COLLISION"),
                                         (212, "PAYLOAD_COLLISION")])
def test_plate_collision_at_reference_along_one_axis_and_at_target(solve, y, code):
    obstacle = {"min_mm": [180, y, 60], "max_mm": [181, y + 1, 61]}
    with pytest.raises(ValueError, match=f"^{code}$"):
        solve("YZ", positions_mm={"Y": 25}, reference_from_min_mm={"Y": 0}, obstacles=[obstacle])


def test_face_touching_is_allowed_during_sweep(solve):
    # The XY plate occupies z=38..46 mm throughout this move.
    obstacle = {"min_mm": [216, 115, 46], "max_mm": [217, 116, 47]}
    move = dict(positions_mm={"lower": 12, "upper": 12}, reference_from_min_mm={"lower": 12, "upper": 12})
    assert solve("XY", **move, obstacles=[obstacle])["anchor_mm"][2] == 46
    obstacle["min_mm"][2] = nextafter(46, 45)
    with pytest.raises(ValueError, match="^PATH_COLLISION$"):
        solve("XY", **move, obstacles=[obstacle])


@pytest.mark.parametrize(("changes", "code"), [
    (dict(start_positions_mm={"upper": -13}, positions_mm={"upper": 13}), "TRAVEL_EXCEEDED"),
    (dict(positions_mm={"lower": 1, "upper": 26}), "TRAVEL_EXCEEDED"),
    (dict(start_positions_mm={"lower": 1}, positions_mm={"upper": 26}), "TRAVEL_EXCEEDED"),
    (dict(start_positions_mm={"upper": 26}, positions_mm={"lower": 1}), "TRAVEL_EXCEEDED"),
    (dict(start_positions_mm={"upper": nextafter(-12.5, -13)}, reference_from_min_mm={"upper": 12.5}),
     "TRAVEL_EXCEEDED"),
    (dict(start_positions_mm={"lower": -1}), "UNKNOWN_REFERENCE"),
    (dict(start_positions_mm={"lower": True}), "INVALID_REQUEST"),
    (dict(start_positions_mm={"lower": float("inf")}), "INVALID_REQUEST"),
    (dict(start_positions_mm={"X": 0}), "INVALID_REQUEST"),
    (dict(start_positions_mm=None), "INVALID_REQUEST"),
    (dict(start_positions_mm={"upper": 26}, reference_from_min_mm={"lower": -1}), "INVALID_REQUEST"),
])
def test_start_and_target_travel_rejection_priority(solve, changes, code):
    with pytest.raises(ValueError, match=f"^{code}$"):
        solve("XY", **changes)


def test_nonzero_start_yz_sweep_and_absolute_target(solve):
    move = dict(start_positions_mm={"Y": -12.5}, positions_mm={"Y": 12.5}, reference_from_min_mm={"Y": 12.5})
    result = solve("YZ", **move)
    assert result["start_positions_mm"] == {"Y": -12.5, "Z": 0}
    assert result["start_anchor_mm"] == pytest.approx([187.499223, 180.307069, 62.270714])
    assert result["anchor_mm"] == pytest.approx([187.499223, 205.307069, 62.270714])
    assert result["remaining_mm"] == {"Y": [-25, 0], "Z": None}
    with pytest.raises(ValueError, match="^PATH_COLLISION$"):
        solve("YZ", **move, obstacles=[{"min_mm": [185, 181, 60], "max_mm": [190, 183, 65]}])
    with pytest.raises(ValueError, match="^PAYLOAD_COLLISION$"):
        solve("YZ", **move, obstacles=[{"min_mm": [185, 173, 60], "max_mm": [190, 175, 65]}])
    reset = solve("YZ", **(move | {"positions_mm": {}}))
    assert reset["positions_mm"] == {"Y": 0, "Z": 0}
    assert reset["anchor_mm"] == solve("YZ")["anchor_mm"]


def test_preview_fixed_base_risk_is_deduplicated_and_tangency_is_clear(solve):
    overlap = {"min_mm": [186, 135, 2], "max_mm": [189, 139, 4]}
    result = solve("XY", obstacles=[overlap, overlap])
    assert result["preview_risks"] == ["OBSTACLE:base"]
    assert result["warnings"].count("PREVIEW_ENVELOPE_RISK") == 1
    tangent = {"min_mm": [185, 104, 2], "max_mm": [190, 104.5, 4]}
    assert solve("XY", obstacles=[tangent])["preview_risks"] == []


def test_preview_upper_rail_follows_parent_but_not_its_own_axis(solve):
    obstacle = {"min_mm": [217, 137, 24], "max_mm": [218, 138, 25]}
    assert solve("XY", obstacles=[obstacle])["preview_risks"] == []
    assert solve("XY", obstacles=[obstacle], start_positions_mm={"lower": 12.5}, positions_mm={"upper": 12.5},
                 reference_from_min_mm={"lower": 12.5, "upper": 12.5})["preview_risks"] == ["OBSTACLE:rail.upper"]
    no_parent_motion = solve("XY", obstacles=[obstacle], positions_mm={"upper": 12.5},
                             reference_from_min_mm={"upper": 12.5})
    assert no_parent_motion["preview_risks"] == []


def test_rotated_micrometer_board_risk_advisory(solve):
    result = solve("XY", holes=[[0, 0], [0, 2], [2, 0], [2, 2]], yaw_deg=90)
    assert result["preview_risks"] == ["BOARD:micrometer.lower"]
    assert "PREVIEW_ENVELOPE_RISK" in result["warnings"]


def test_vertical_slide_at_low_start_reports_advisory_obstacle(solve):
    result = solve("XZ", start_positions_mm={"Z": -25}, reference_from_min_mm={"Z": 25})
    assert result["preview_risks"] == []  # Slide's lowest Z is still above the board.
    obstacle = {"min_mm": [185, 180, 5], "max_mm": [188, 181, 6]}
    result = solve("XZ", start_positions_mm={"Z": -25}, reference_from_min_mm={"Z": 25}, obstacles=[obstacle])
    assert result["preview_risks"] == ["OBSTACLE:slide.Z"]


def test_base_pattern_v_points_opposite_board_y(catalog):
    # Use an asymmetric synthetic pattern to distinguish the two V directions.
    stage = catalog.member(stage_sku("S"))
    model = stage.translation_stage.model_copy(update={
        "base_counterbores_uv_mm": ((-25, 37.5), (-25, -12.5), (25, 12.5), (25, -37.5)),
    })
    asymmetric = replace(catalog, translation_stages=(replace(stage, translation_stage=model),))
    result = place_translation_stage(asymmetric, stage_sku=stage.identity, board_sku=BOARD,
                                     holes=[[6, 4], [6, 6], [8, 5], [8, 7]], payload=PAYLOAD)
    assert result["base_mm"] == [187.5, 150, 0]
