"""Rigid placement from a fixed source, independent of the sales catalog."""
from math import dist, nextafter

import pytest

from os_optics.assembly_plan.kernel.catalog import KernelCatalog
from os_optics.assembly_plan.kernel.laser_clamp import place_laser_clamp
from os_optics.assembly_plan.mechanical import MechanicalSources
from test_mechanical_laser_clamp import SKU, _bytes, row, trial  # noqa: F401

BOARD = "OS-MECH-TEST-BREADBOARD-300X300-M6G25"


def land(start, end, diameter, grip=True):
    return dict(start_mm=start, end_mm=end, diameter_mm=diameter, grippable=grip)


@pytest.fixture
def solve(trial):  # noqa: F811
    catalog = KernelCatalog.from_sources(MechanicalSources.of(_bytes(trial)))
    request = dict(board_sku=BOARD, clamp_sku=SKU, origin_mm=[283, 137.5, 87], axis=[1, 0, 0],
                   sections=[land(0, 10, 40, False), land(10, 150, 40), land(150, 160, 40, False)])
    return lambda **changes: place_laser_clamp(catalog, **(request | changes))


def test_fixed_ray_and_off_centre_grid(solve):
    result = solve()
    assert result["holes"] == [[6, 5], [9, 5]]
    assert result["base_origin_mm"] == [203, 137.5, 25]
    assert result["grip_bands_mm"] == [[132, 145], [15, 28]]
    assert result["tip_retraction_mm"] == pytest.approx([12.495048077] * 2)
    assert result["board_clearance_mm"] == pytest.approx(5.3404)
    assert result["spacer_clearance_mm"] == 6.5
    assert result["opening_clearance_mm"] == pytest.approx(2.034441853748634)
    assert solve(spacer_diameter_mm=20)["opening_clearance_mm"] == pytest.approx(.034441853748634)
    assert "SPACER_OVERLAPS_OPENING" in solve(spacer_diameter_mm=21)["warnings"]
    assert solve(origin_mm=[273, 137.5, 87], emission_depth_mm=10)["contacts_mm"] == result["contacts_mm"]


def test_rotated_step_and_contact_directions(solve):
    result = solve(origin_mm=[137.5, 283, 87], axis=[0, 1, 0], sections=[land(0, 80, 30), land(80, 160, 45)])
    assert result["holes"] == [[5, 6], [5, 9]]
    assert result["ring_diameters_mm"] == [45, 30]
    for ring, centre in enumerate(result["ring_centres_mm"]):
        points = result["contacts_mm"][3 * ring:3 * ring + 3]
        radius = result["ring_diameters_mm"][ring] / 2
        assert len(points) == 3
        for i, point in enumerate(points):
            assert point[1] == centre[1]
            assert dist(point, centre) == pytest.approx(radius)
            assert dist(point, points[i - 1]) == pytest.approx(3 ** .5 * radius)


def test_insertion_direction_and_zero_margin(solve):
    spans = [land(0, 10, 65, False), land(10, 150, 60), land(150, 160, 34, False)]
    with pytest.raises(ValueError, match="INSERTION_BLOCKED"):
        solve(sections=spans)
    result = solve(sections=spans, insertion_end="REAR")
    assert result["insertion_clearance_mm"] == 0
    assert "ZERO_INSERTION_CLEARANCE" in result["warnings"]


def test_occupied_pair_reselects_both_holes(solve):
    long = [land(0, 210, 40)]
    assert solve(sections=long)["holes"] == [[5, 5], [8, 5]]
    assert solve(sections=long, occupied=[[8, 5]])["holes"] == [[4, 5], [7, 5]]


@pytest.mark.parametrize(("patch", "error"), [
    (dict(sections=[]), "HOUSING_REQUIRED"),
    (dict(sections=[land(0, 160, True)]), "INVALID_HOUSING"),
    (dict(sections=[land(0, 10, 40, False), land(10, 20, 40), land(20, 145, 40),
                    land(145, 160, 40, False)]), "INSUFFICIENT_GRIP"),
    (dict(sections=[land(0, 120, 40)]), "INSUFFICIENT_GRIP"),
    (dict(sections=[land(0, 17, 40), land(17, 140, 40), land(140, 160, 40)]), "NO_FREE_HOLE_PAIR"),
    (dict(sections=[land(0, 160, nextafter(25., 0))]), "DIAMETER_OUT_OF_RANGE"),
    (dict(sections=[land(0, 160, nextafter(60., 61))]), "DIAMETER_OUT_OF_RANGE"),
    (dict(axis=[0, 0, 1]), "HORIZONTAL_UNIT_AXIS_REQUIRED"),
    (dict(tilt_deg=2), "UNSUPPORTED_POSE"),
    (dict(ring_spacing_mm=50), "UNSUPPORTED_POSE"),
    (dict(spacer_height_mm=15), "HEIGHT_MISMATCH"),
    (dict(origin_mm=[283, 137.5, 77], spacer_height_mm=15), "BOARD_INTERFERENCE"),
    (dict(spacer_diameter_mm=29), "SPACER_INTERFERENCE"),
    (dict(occupied=[[9, 5]]), "NO_FREE_HOLE_PAIR"),
    (dict(holes=[[6, 5], [8, 5]]), "NO_FREE_HOLE_PAIR"),
    (dict(holes=[[9, 5], [6, 5]]), "NO_FREE_HOLE_PAIR"),
    (dict(origin_mm=[283, 12.5, 87]), "BOARD_INTERFERENCE"),
])
def test_invalid_placement(solve, patch, error):
    with pytest.raises(ValueError, match=error):
        solve(**patch)


def test_trailing_flange_hits_end_plate_or_reselects(solve):
    # FRONT insertion never sweeps the trailing flange through a ring.
    spans = [land(0, 145.25, 40), land(145.25, 146.25, 80, False), land(146.25, 160, 40, False)]
    with pytest.raises(ValueError, match="HOUSING_INTERFERENCE"):
        solve(sections=spans)
    long = [land(0, 170.25, 40), land(170.25, 171.25, 80, False), land(171.25, 210, 40, False)]
    assert solve(sections=long)["depth_mm"] == 80


def test_negative_axis_shoulder_rounding_and_occupied_set(solve):
    spans = [land(0, 155, 40), land(155, 160, 65, False)]
    request = dict(axis=[-1, 0, 0], holes=[[5, 5], [2, 5]], sections=spans, occupied={(0, 0)})
    assert solve(origin_mm=[7, 137.5, 87], **request)["depth_mm"] == 90
    with pytest.raises(ValueError, match="NO_FREE_HOLE_PAIR"):
        solve(origin_mm=[6.99999999999999, 137.5, 87], **request)


def test_alignment_is_bounded_and_rechecked_against_the_clamp(trial, solve):  # noqa: F811
    from os_optics.assembly_plan.kernel.laser_clamp import grid_offsets

    catalog = KernelCatalog.from_sources(MechanicalSources.of(_bytes(trial)))
    board, clamp = catalog.member(BOARD), catalog.member(SKU).laser_clamp
    request = dict(sections=[land(0, 10, 40, False), land(10, 150, 40), land(150, 160, 40, False)])
    origin, axis = (283, 143, 87), (1, 0, 0)
    args = (board, clamp, origin, axis, request)
    assert not list(grid_offsets(*args, 5))
    expected = [[6, 5], [9, 5]]
    assert not list(grid_offsets(*args, 50, holes=expected[::-1]))
    options = list(grid_offsets(*args, 6, holes=expected))
    assert options and options[0][0] == pytest.approx((0, -5.5))
    for (dx, dy), pair in options:
        assert solve(origin_mm=[origin[0]+dx, origin[1]+dy, 87], holes=pair)["holes"] == expected
    assert not list(grid_offsets(board, clamp, origin, (0.6, 0.8, 0), request, 50))
