"""Analytic checks on the upright cylindrical bodies used by the placement kernel."""

from __future__ import annotations

import math

import pytest

from os_optics.assembly_plan.kernel.geometry import (
    Pose,
    YawBox,
    overlap_depth,
    plan_bounds,
    segment_box_hit,
    yaw_quaternion,
)


def _cylinder(x=0.0, y=0.0, z=0.0, *, radius=1.0, direction=(1.0, 0.0)):
    return YawBox("tube", (-radius, -radius, 0.0), (radius, radius, 2.0),
                  Pose((x, y, z), yaw_quaternion(direction)), cylindrical=True)


def test_offset_cylinder_rotates_its_center_but_not_its_radius():
    # The local centre (3, 2) turns to (0.2, 3.6) by the 3-4-5 rotation.
    pose = Pose((4.0, -3.0, 7.0), yaw_quaternion((3.0, 4.0)))
    body = YawBox("offset", (2.0, 1.0, 0.0), (4.0, 3.0, 2.0), pose, cylindrical=True)
    assert body.bounds == pytest.approx((3.2, -0.4, 7.0, 5.2, 1.6, 9.0))
    assert segment_box_hit((1.0, 0.6, 8.0), (8.0, 0.6, 8.0), body) == pytest.approx(2.0)
    assert body.inflated(0.25).bounds == pytest.approx((2.95, -0.65, 6.75, 5.45, 1.85, 9.25))


def test_turned_cylinder_only_needs_its_diameter_on_the_board():
    body = _cylinder(direction=(1.0, 1.0))
    assert plan_bounds([body]) == ((-1.0, -1.0), (1.0, 1.0))
    assert plan_bounds([body], origins=[(-3.0, 4.0, 0.0)]) == ((-3.0, -1.0), (1.0, 4.0))


@pytest.mark.parametrize(("offset", "depth"), [
    ((1.5, 1.5, 0.0), 2.0 - math.sqrt(4.5)),  # enclosing squares overlap, disks do not
    ((2.0, 0.0, 0.0), 0.0),
    ((0.9, 1.2, 0.0), 0.5),
    ((0.0, 0.0, 1.75), 0.25),
    ((0.0, 0.0, 2.0), 0.0),
    ((0.0, 0.0, 2.25), -0.25),
])
def test_cylinder_pair_uses_both_disk_distance_and_z_interval(offset, depth):
    a, b = _cylinder(), _cylinder(*offset)
    assert overlap_depth(a, b) == pytest.approx(depth)
    assert overlap_depth(b, a) == pytest.approx(depth)


@pytest.mark.parametrize(("local_xy", "depth"), [
    ((2.0, 0.0), 2.0),  # centre inside
    ((2.0, -1.75), 0.25),  # side
    ((4.3, 1.4), 0.5),  # corner at distance 0.5
    ((4.36, 1.94), 1.0 - math.sqrt(1.0132)),  # rounded corner misses but world bounds overlap
])
def test_rotated_rectangle_and_cylinder_in_both_orders(local_xy, depth):
    block = YawBox("block", (0.0, -1.0, 0.0), (4.0, 1.0, 2.0),
                   Pose((4.0, -3.0, 0.0), yaw_quaternion((3.0, 4.0))))
    u, v = local_xy
    tube = _cylinder(4.0 + 0.6 * u - 0.8 * v, -3.0 + 0.8 * u + 0.6 * v)
    assert overlap_depth(tube, block) == pytest.approx(depth)
    assert overlap_depth(block, tube) == pytest.approx(depth)


def test_clearance_grows_radius_and_height_without_filling_the_square_corners():
    a, b = _cylinder(), _cylinder(1.5, 2.0)
    assert overlap_depth(a, b) < 0
    assert overlap_depth(a.inflated(0.25), b.inflated(0.25)) == 0
    assert overlap_depth(a.inflated(0.5), b.inflated(0.5)) == pytest.approx(0.5)
    assert overlap_depth(a.inflated(0.5), _cylinder(z=2.25)) == pytest.approx(0.25)


def test_turned_tangency_does_not_become_a_collision():
    pose = Pose((0.0, 0.0, 0.0), yaw_quaternion((7.0, 7.0)))
    block = YawBox("block", (-1.0, -1.0, 0.0), (1.0, 1.0, 2.0), pose)
    tube = _cylinder(*pose.apply((0.0, 2.0, 0.0)))
    assert overlap_depth(tube, block) == 0.0
    assert overlap_depth(tube, _cylinder()) == 0.0
    assert overlap_depth(_cylinder(*pose.apply((0.0, 2.0 - 1e-7, 0.0))), block) > 0.0


def test_tangency_tolerance_is_symmetric_for_different_radii():
    small = _cylinder()
    large = _cylinder(x=51.0 - 4 * math.ulp(51.0), radius=50.0)
    assert overlap_depth(small, large) == overlap_depth(large, small) == 0.0


@pytest.mark.parametrize(("start", "end", "length"), [
    ((-2.0, 0.6, 1.0), (2.0, 0.6, 1.0), 1.6),
    ((0.5, 0.0, -1.0), (0.5, 0.0, 3.0), 2.0),
    ((-2.0, 0.0, -3.0), (2.0, 0.0, 3.0), math.sqrt(52.0) / 4.0),
    ((0.0, 0.0, 1.0), (2.0, 0.0, 1.0), 1.0),
])
def test_segment_length_clips_against_caps_wall_and_endpoints(start, end, length):
    body = _cylinder()
    assert segment_box_hit(start, end, body) == pytest.approx(length)
    assert segment_box_hit(end, start, body) == pytest.approx(length)


@pytest.mark.parametrize("direction", [(1.0, 0.0), (7.0, 7.0)])
@pytest.mark.parametrize(("start", "end"), [
    ((-2.0, 1.0, 1.0), (2.0, 1.0, 1.0)),  # horizontal tangent
    ((0.0, 1.0, -1.0), (0.0, 1.0, 3.0)),  # vertical tangent
    ((-2.0, 0.0, 2.0), (2.0, 0.0, 2.0)),  # in the cap plane
    ((0.8, 0.8, -1.0), (0.8, 0.8, 3.0)),  # square corner outside disk
])
def test_cylinder_tangencies_and_misses_do_not_block_a_beam(direction, start, end):
    assert segment_box_hit(start, end, _cylinder(direction=direction)) is None


def test_segment_margin_tests_the_enlarged_cylinder():
    a, b = (-2.0, 1.2, 2.1), (2.0, 1.2, 2.1)
    assert segment_box_hit(a, b, _cylinder()) is None
    assert segment_box_hit(a, b, _cylinder(), margin=0.5) == pytest.approx(1.8)
