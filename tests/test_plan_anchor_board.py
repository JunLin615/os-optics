"""Kernel board fit with a customer-owned optic beyond the last mounted optic (#154)."""

from __future__ import annotations

import derive_helpers as h
import kernel_fixture as k
import pytest
from plan_helpers import BOARD_300, LENS, MECHANICAL, codes, finding, hardware

from os_optics import assembly_plan as ap

BOARD_150 = "OS-MECH-TEST-BREADBOARD-150X150-M6G25"
OUTSIDE = "PLACEMENT_OUTSIDE_BOARD"


def custom_lens(x=200.0, y=0.0):
    """SRC at -200, mounted L1 at 0, then a customer lens without a published envelope."""

    project = h.project().payload()
    project["components"].append({
        "instance_id": "CUST", "optical_role": "lens",
        "custom_part": {"custom_part_key": "test-lens", "description": "Customer lens."},
        "nominal_pose": {"position_mm": [x, y, 0.0], "quaternion_wxyz": [0.5, 0.5, 0.5, 0.5]},
    })
    return project


def derive(project, *, catalog=None, **options):
    return ap.derive_plan(project, catalog=catalog or h.optical_catalog(), mechanical=MECHANICAL, options=options or None).revision


def board(revision):
    return h.item(revision, item_id=revision.board_item_id)


def position(revision, instance):
    return h.item(revision, instance=instance).placement.pose_in_lab.position_mm


def check_fit(revision, instance, width):
    assert board(revision).identity.opensci_sku == {150: BOARD_150, 300: BOARD_300}[width]
    anchor = h.item(revision, instance=instance)
    assert anchor.supply.value == "CUSTOMER_OWNED" and not anchor.purchase.selected
    assert not {OUTSIDE, "NO_FIXING_HOLE"} & codes(revision)
    for name in ("L1", instance):
        x, y, _ = position(revision, name)
        assert 0 <= x <= width and 0 <= y <= 150
    assert min(position(revision, "SRC")[:2]) < 0  # the light source may stand beside the board
    assert hardware(revision, "opt-1")["POST_HOLDER"].placement.fixation.board_holes


def test_customer_owned_optic_origin_beyond_its_reserved_space():
    """The wave plate's known envelope spans x=45..47. The old 150 mm board missed its origin at lab x=260.7."""

    project = h.with_hwp(h.project(), gap_mm=-200.0)
    catalog = h.optical_catalog(**{h.HWP: {"design_geometry": {
        "diameter_mm": "25.4", "kind": "CYLINDER", "status": "NOMINAL", "z_min_mm": "-155", "z_max_mm": "-153",
    }}})
    revision = derive(project, catalog=catalog, customer_owned=("HWP",))
    check_fit(revision, "HWP", 300)
    assert "DERIVE_FELL_BACK" not in codes(revision)
    assert position(revision, "HWP")[0] - position(revision, "L1")[0] == pytest.approx(200)
    # A regular HWP already fits by virtue of its envelope. Both layouts keep the same hardware and fixation.
    regular = derive(project, customer_owned=("HWP",))
    assert revision.frame == regular.frame
    assert hardware(revision, "opt-1") == hardware(regular, "opt-1")


@pytest.mark.parametrize("x,y,width,yaw", [(200, 0, 300, 0), (100, 0, 150, 0), (0, 200, 300, 90)])
def test_missing_envelope_refits_on_the_grid_and_can_turn_the_design(x, y, width, yaw):
    revision = derive(custom_lens(x, y))
    check_fit(revision, "CUST", width)
    assert "DERIVE_FELL_BACK" not in codes(revision)
    assert revision.frame.yaw_deg == pytest.approx(yaw)
    lens, anchor = position(revision, "L1"), position(revision, "CUST")
    assert (anchor[0] - lens[0], anchor[1] - lens[1]) == pytest.approx((-y, x) if yaw else (x, y))
    if x == 100:
        # The same board fits after moving the support one pitch left.
        assert hardware(revision, "opt-1")["POST_HOLDER"].placement.fixation.board_holes == ((2, 2),)


def test_folded_design_with_a_customer_owned_end_lens_keeps_a_unit_slot_axis():
    # Rounding the mirror holder's oblique slot to the kernel grid can put its length outside plan tolerance.
    revision = derive(h.project("folded"), customer_owned=("L1",))
    assert OUTSIDE not in codes(revision)
    assert h.item(revision, instance="L1").supply.value == "CUSTOMER_OWNED"
    mirror = h.item(revision, instance="M1")
    slot = next(r for r in mirror.placement.ranges if r.kind.value == "SLOT_TRAVEL")
    assert sum(c * c for c in slot.axis_lab) == pytest.approx(1.0, abs=1e-9)


def test_an_offset_mounted_lens_origin_counts_when_the_customer_optic_already_fits():
    project = h.with_hwp(h.project(), gap_mm=200.0)
    next(c for c in project["components"] if c["instance_id"] == "SRC")["nominal_pose"]["position_mm"] = [-400, 0, 0]
    catalog = h.optical_catalog(**{LENS: {"design_geometry": {
        "diameter_mm": "25.4", "kind": "CYLINDER", "status": "NOMINAL", "z_min_mm": "-155", "z_max_mm": "-151.4",
    }}})
    revision = derive(project, catalog=catalog, customer_owned=("HWP",))
    check_fit(revision, "HWP", 300)
    assert "DERIVE_FELL_BACK" not in codes(revision)
    assert position(revision, "L1")[0] - position(revision, "HWP")[0] == pytest.approx(200)


@pytest.mark.parametrize("x,y", [(89.300005, 0), (89.300010, 87.500010), (-60.700010, -62.500010)])
def test_an_origin_within_placement_tolerance_does_not_move_the_supports(x, y):
    base = derive(h.project())
    revision = derive(custom_lens(x, y))
    assert OUTSIDE not in codes(revision)
    assert revision.frame == base.frame
    assert hardware(revision, "opt-1") == hardware(base, "opt-1")


def test_an_origin_one_recorded_step_past_tolerance_moves_the_supports():
    revision = derive(custom_lens(89.300011, 87.500011))
    check_fit(revision, "CUST", 150)
    assert hardware(revision, "opt-1")["POST_HOLDER"].placement.fixation.board_holes == ((2, 1),)


def test_already_on_board_leaves_the_chain_alone():
    base = derive(h.project())
    revision = derive(custom_lens(60))
    check_fit(revision, "CUST", 150)
    assert revision.frame == base.frame
    assert hardware(revision, "opt-1") == hardware(base, "opt-1")


def test_refit_keeps_an_anchor_that_was_already_on_the_board():
    # Moving the support one pitch left, as for x=100 above, would take the first anchor off the opposite edge.
    project = custom_lens(100)
    project["components"].append({**custom_lens(-50)["components"][-1], "instance_id": "FIRST"})
    revision = derive(project)
    check_fit(revision, "FIRST", 300)
    check_fit(revision, "CUST", 300)
    assert position(revision, "CUST")[0] - position(revision, "FIRST")[0] == pytest.approx(150)


@pytest.mark.parametrize("x,options,sku", [
    (200, {"max_board_size_mm": (150, 150)}, BOARD_150),
    (200, {"budget": {"max_chain_placements": 2, "max_geometry_checks": 3_000_000}}, BOARD_150),
    (200, {"customer_table": {"size_x_mm": 150, "size_y_mm": 150, "pitch_mm": 25, "edge_offset_mm": 12.5,
                              "thread": "M6"}}, "OS-CUSTOMER-OPTICAL-TABLE"),
    (2000, {}, BOARD_150),
])
def test_infeasible_retry_keeps_valid_chain_and_names_outside_anchor(x, options, sku):
    revision = derive(custom_lens(x), **options)
    assert board(revision).identity.opensci_sku == sku
    assert "DERIVE_FELL_BACK" not in codes(revision)
    assert hardware(revision, "opt-1")["POST_HOLDER"].placement.fixation.board_holes == ((3, 2),)
    warning, = finding(revision, OUTSIDE)
    assert set(warning.item_ids) == {revision.board_item_id, h.item(revision, instance="CUST").item_id}


@pytest.mark.parametrize("limits", [{}, {"budget": {"max_chain_placements": 1, "max_geometry_checks": 1}}])
def test_refused_candidate_does_not_enlarge_a_board_excluded_by_the_limit(limits):
    # If every catalog board exceeds the limit, the refused plan still shows the original candidate.
    revision = derive(custom_lens(), max_board_size_mm=(100, 100), **limits)
    assert "DERIVE_FELL_BACK" in codes(revision)
    assert board(revision).identity.opensci_sku == BOARD_150
    assert OUTSIDE in codes(revision)


@pytest.mark.parametrize("x,edge", [(170, 25), (200, 12.5)])
def test_refused_candidate_does_not_lose_a_fixing_hole_to_centre_an_anchor(x, edge):
    table = {"size_x_mm": 300, "size_y_mm": 150, "pitch_mm": 50, "edge_offset_mm": edge, "thread": "M6"}
    revision = derive(custom_lens(x), customer_table=table, budget={"max_chain_placements": 1, "max_geometry_checks": 1})
    assert {"DERIVE_FELL_BACK", "SEARCH_BUDGET_EXHAUSTED"} <= codes(revision)
    assert "NO_FIXING_HOLE" not in codes(revision)
    assert hardware(revision, "opt-1")["POST_HOLDER"].placement.fixation.board_holes
    assert (OUTSIDE in codes(revision)) == (position(revision, "CUST")[0] > table["size_x_mm"])


def test_refused_candidate_keeps_the_turned_holder_on_the_board():
    project = h.with_hwp(h.project(), gap_mm=-105.0)
    revision = derive(project, customer_owned=("HWP",), budget={"max_chain_placements": 1, "max_geometry_checks": 1})
    assert "SEARCH_BUDGET_EXHAUSTED" in codes(revision)
    assert revision.status.state.value == "INCOMPLETE"
    assert "PART_OUTSIDE_BREADBOARD" not in codes(revision)
    assert hardware(revision, "opt-1")["POST_HOLDER"].placement.fixation.board_holes


@pytest.mark.parametrize("z", [-110, 0])
def test_refused_candidate_keeps_turned_holders_out_of_customer_reserved_space(z):
    project = h.with_hwp(h.project(), gap_mm=-19)
    next(c for c in project["components"] if c["instance_id"] == "HWP")["nominal_pose"]["position_mm"] = [19, 38, z]
    project["components"].append(custom_lens()["components"][-1])
    revision = derive(project, customer_owned=("HWP",), budget={"max_chain_placements": 1, "max_geometry_checks": 1})
    assert {"DERIVE_FELL_BACK", "SEARCH_BUDGET_EXHAUSTED"} <= codes(revision)
    assert "RESERVED_SPACE_INTRUSION" not in codes(revision)
    assert revision.status.state.value == "INCOMPLETE"


def test_refused_candidate_keeps_the_turned_holder_out_of_a_second_beam():
    project = custom_lens()
    axis = list(k.look((0.0, -1.0, 0.0)))
    project["components"].append({
        **project["components"][0], "instance_id": "SRC2",
        "nominal_pose": {"position_mm": [18, 120, -122], "quaternion_wxyz": axis},
    })
    project["observations"].append({
        **project["observations"][0], "observation_id": "low_beam",
        "pose": {"position_mm": [18, -120, -122], "quaternion_wxyz": axis},
        "aperture": {"center_offset_mm": [0, 0], "shape": "circle", "radius_mm": 1.0},
    })
    refused = derive(project, budget={"max_chain_placements": 1, "max_geometry_checks": 1})
    assert {"DERIVE_FELL_BACK", "SEARCH_BUDGET_EXHAUSTED"} <= codes(refused)
    assert "BEAM_AXIS_OBSTRUCTED" not in codes(refused)
    assert refused.status.state.value == "INCOMPLETE"
    placed = derive(project)
    check_fit(placed, "CUST", 300)
    assert "BEAM_AXIS_OBSTRUCTED" not in codes(placed)


def test_rederive_respects_board_and_mount_pins(tmp_path):
    plan, catalog = tmp_path / "plan", h.optical_catalog()
    base = ap.derive_plan(h.project(), out_dir=plan, catalog=catalog, mechanical=MECHANICAL).revision
    ap.open_plan(plan, catalog=catalog, mechanical=MECHANICAL).edit([
        {"op": "pin", "item_id": item_id, "pinned": True} for item_id in (base.board_item_id, "mnt-1")
    ])
    revision = ap.derive_plan(custom_lens(), from_plan=plan, catalog=catalog, mechanical=MECHANICAL).revision
    assert board(revision).pinned and board(revision).identity == board(base).identity
    assert hardware(revision, "opt-1")["MOUNT"].pinned
    assert hardware(revision, "opt-1")["POST_HOLDER"] == hardware(base, "opt-1")["POST_HOLDER"]
    assert OUTSIDE in codes(revision)


def test_per_chain_fallback_holds_customer_origin_without_hiding_refusal():
    project = h.with_hwp(h.project(), gap_mm=-200.0)
    revision = derive(project, customer_owned=("HWP",), budget={"max_chain_placements": 1, "max_geometry_checks": 1})
    check_fit(revision, "HWP", 300)
    assert {"DERIVE_FELL_BACK", "SEARCH_BUDGET_EXHAUSTED"} <= codes(revision)


def test_no_resolved_bodies_fits_non_source_origins_only():
    revision = derive(h.with_hwp(h.project(), gap_mm=-200.0), customer_owned=("HWP",), beam_height_mm=10)
    assert {"DERIVE_FELL_BACK", "HEIGHT_NOT_REACHABLE"} <= codes(revision)
    assert board(revision).identity.opensci_sku == BOARD_300
    assert revision.frame.translation_mm == (50, 75, 10)
    assert position(revision, "SRC")[0] == -150 and position(revision, "HWP")[0] == 250
