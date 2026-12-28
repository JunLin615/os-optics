"""Spatial light modulator device arithmetic (``os_optics.optics.modulator``): the pixel, response, tilt and footprint
conventions every modulator path (trace, analyses) shares. The sign conventions are the Project contract's
(``design_catalog/modulator.py``): column 0 lies at -X, row 0 at +Y, a positive tilt about +Y turns the normal toward +X."""

from __future__ import annotations

import math

import numpy as np
import pytest

from os_optics.config import NumericalConfig
from os_optics.optics.modulator import (
    DEG_TO_RAD,
    ModulatorResponseG,
    PixelRoi,
    Spot,
    binary_shares,
    box_spot,
    crop,
    dmd_normals,
    footprint_pixels,
    illuminated_roi,
    in_plane_axis,
    level_phases,
    levels_problem,
    pattern_phases,
    phase_ramp,
    pixel_centers,
    pixel_values,
    response_at,
    tilted_normal,
    weighted_share,
)

X, Y, Z = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
COUNT = (4, 3)  # columns, rows
PITCH = (0.008, 0.01)


def test_column_zero_lies_at_minus_x_and_row_zero_at_plus_y():
    u, v = pixel_centers(np.array([0, 3]), np.array([0, 2]), COUNT, PITCH)
    assert u.tolist() == pytest.approx([-1.5 * 0.008, 1.5 * 0.008], abs=1e-18)
    assert v.tolist() == pytest.approx([0.01, -0.01], abs=1e-18)  # (row 0 at +Y: the top row seen from +Z)
    columns, rows = np.meshgrid(np.arange(4), np.arange(3))
    u, v = pixel_centers(columns, rows, COUNT, PITCH)
    assert float(u.sum()) == pytest.approx(0.0, abs=1e-15) and float(v.sum()) == pytest.approx(0.0, abs=1e-15)  # (centred array)


def test_every_pixel_centre_maps_back_to_its_own_pixel_and_points_off_the_array_are_outside():
    columns, rows = np.meshgrid(np.arange(4), np.arange(3))
    u, v = pixel_centers(columns, rows, COUNT, PITCH)
    c, r, inside = footprint_pixels(u, v, COUNT, PITCH)
    assert np.array_equal(c, columns) and np.array_equal(r, rows) and bool(inside.all())
    # (a point just inside the array edge belongs to the edge pixel; one beyond half a pitch from it is off the array)
    c, r, inside = footprint_pixels(np.array([-2.0 * 0.008 + 1e-6, 2.0 * 0.008 + 0.004]), np.array([0.0, 0.0]), COUNT, PITCH)
    assert c.tolist() == [0, 3] and inside.tolist() == [True, False]


def test_pixel_values_read_the_array_by_row_then_column_or_the_uniform_value():
    pattern = np.arange(12, dtype=np.float64).reshape(3, 4)
    assert pixel_values(pattern, np.array([3, 0]), np.array([0, 2])).tolist() == [3.0, 8.0]
    assert pixel_values(0.5, np.array([3, 0]), np.array([0, 2])).tolist() == [0.5, 0.5]


def test_binary_shares_split_a_footprint_by_mirror_state_and_off_the_array():
    pattern = np.array([[1, 0], [0, 1]], dtype=np.float64)
    count, pitch = (2, 2), (1.0, 1.0)
    u = np.array([-0.5, 0.5, -0.5, 0.5, 3.0])  # the four pixel centres (row 0 at +v) and one point off the array
    v = np.array([0.5, 0.5, -0.5, -0.5, 0.0])
    on, off, outside = binary_shares(u, v, np.ones(5), pattern, count, pitch)
    assert (on, off, outside) == pytest.approx((0.4, 0.4, 0.2), abs=1e-15)
    assert on + off + outside == pytest.approx(1.0, abs=1e-15)
    assert binary_shares(u, v, np.ones(5), 1.0, count, pitch) == pytest.approx((0.8, 0.0, 0.2), abs=1e-15)
    assert weighted_share(np.zeros(3), np.array([True, False, True])) == 0.0


def test_a_response_holds_at_its_own_wavelength_and_maps_levels_to_phases():
    linear = ModulatorResponseG("linear", 532.0, 256, "assumed", stroke_rad=2.0 * math.pi)
    table = ModulatorResponseG("table", 808.0, 3, "measured", phase_rad=(0.0, 1.0, 2.5), amplitude=(1.0, 0.9, 0.8))
    assert response_at((linear, table), 532.0 * (1.0 + 1e-14)) is linear
    assert response_at((linear, table), 808.0) is table
    assert response_at((linear, table), 633.0) is None
    phase, amplitude = level_phases(np.array([0.0, 128.0, 255.0]), linear)
    assert phase.tolist() == pytest.approx([0.0, math.pi, 2.0 * math.pi * 255.0 / 256.0], abs=1e-15)
    assert amplitude.tolist() == [1.0, 1.0, 1.0]
    phase, amplitude = level_phases(np.array([[2.0, 0.0]]), table)
    assert phase.tolist() == [[2.5, 0.0]] and amplitude.tolist() == [[0.8, 1.0]]


def test_drive_levels_are_integers_within_the_response():
    linear = ModulatorResponseG("linear", 532.0, 256, "assumed", stroke_rad=2.0 * math.pi)
    assert levels_problem(np.array([0.0, 255.0]), linear) is None
    assert levels_problem(np.array([]), linear) is None
    assert "integers" in levels_problem(np.array([1.5]), linear)  # type: ignore[operator]
    assert "integers" in levels_problem(np.array([np.nan]), linear)  # type: ignore[operator]
    assert "0 .. 255" in levels_problem(np.array([256.0]), linear)  # type: ignore[operator]
    assert "0 .. 255" in levels_problem(np.array([-1.0]), linear)  # type: ignore[operator]


def test_a_phase_pattern_is_its_own_phase_and_a_level_pattern_needs_a_response():
    linear = ModulatorResponseG("linear", 532.0, 4, "assumed", stroke_rad=math.pi)
    phase, amplitude = pattern_phases("phase_rad", np.array([0.25, -1.0]), None)
    assert phase.tolist() == [0.25, -1.0] and amplitude.tolist() == [1.0, 1.0]
    phase, _ = pattern_phases("levels", np.array([2.0]), linear)
    assert phase.tolist() == pytest.approx([math.pi / 2.0], abs=1e-15)
    with pytest.raises(ValueError, match="response"):
        pattern_phases("levels", np.array([2.0]), None)
    with pytest.raises(ValueError, match="binary"):
        pattern_phases("binary", np.array([1.0]), linear)


def test_in_plane_angles_run_from_u_toward_v():
    assert in_plane_axis(X, Y, 0.0).tolist() == [1.0, 0.0, 0.0]
    assert in_plane_axis(X, Y, 90.0).tolist() == pytest.approx([0.0, 1.0, 0.0], abs=1e-15)
    assert in_plane_axis(X, Y, 45.0).tolist() == pytest.approx([math.sqrt(0.5), math.sqrt(0.5), 0.0], abs=1e-15)
    assert in_plane_axis(Y, -X, 30.0).tolist() == pytest.approx([-0.5, math.cos(math.radians(30.0)), 0.0], abs=1e-15)


def test_a_positive_tilt_about_plus_y_turns_the_normal_toward_plus_x():
    n = tilted_normal(Z, Y, 12.0)
    t = 12.0 * DEG_TO_RAD
    assert n.tolist() == pytest.approx([math.sin(t), 0.0, math.cos(t)], abs=1e-15)
    assert n[0] > 0.0
    assert tilted_normal(Z, Y, -12.0)[0] < 0.0
    assert tilted_normal(Z, X, 12.0)[1] < 0.0  # (about +X, right-handed: the normal turns toward -Y)
    assert float(np.dot(n, n)) == pytest.approx(1.0, abs=1e-15)


def test_dmd_normals_tilt_either_way_about_the_diagonal_axis():
    on, off, axis = dmd_normals(Z, X, Y, 45.0, 12.0, -12.0)
    assert axis.tolist() == pytest.approx([math.sqrt(0.5), math.sqrt(0.5), 0.0], abs=1e-15)
    s, c = math.sin(12.0 * DEG_TO_RAD), math.cos(12.0 * DEG_TO_RAD)
    # (a x z = (a_y, -a_x, 0): the on mirror leans toward +X -Y, the off mirror toward -X +Y)
    assert on.tolist() == pytest.approx([s * math.sqrt(0.5), -s * math.sqrt(0.5), c], abs=1e-15)
    assert off.tolist() == pytest.approx([-s * math.sqrt(0.5), s * math.sqrt(0.5), c], abs=1e-15)
    assert float(np.dot(on, off)) == pytest.approx(math.cos(24.0 * DEG_TO_RAD), abs=1e-15)
    assert float(np.dot(on, axis)) == pytest.approx(0.0, abs=1e-15)  # (the mirrors turn about the axis)


def test_the_illuminated_region_keeps_the_original_pixel_indices():
    count, pitch = (6, 5), (1.0, 1.0)
    pattern = np.arange(30, dtype=np.float64).reshape(5, 6)
    u, v = pixel_centers(np.array([2]), np.array([1]), count, pitch)
    roi = illuminated_roi(u, v, np.array([0.4]), count, pitch)
    assert roi == PixelRoi(column0=2, row0=1, columns=1, rows=1)
    assert crop(pattern, roi).tolist() == [[pattern[1, 2]]]
    wide = illuminated_roi(u, v, np.array([1.2]), count, pitch)
    assert wide == PixelRoi(column0=1, row0=0, columns=3, rows=3)
    assert np.array_equal(crop(pattern, wide), pattern[0:3, 1:4])
    assert crop(0.25, wide).tolist() == [[0.25] * 3] * 3
    # (a reach past the array edge is clipped to it; a point far off the array lights nothing)
    assert illuminated_roi(np.array([0.0]), np.array([0.0]), np.array([100.0]), count, pitch) == PixelRoi(0, 0, 6, 5)
    assert illuminated_roi(np.array([50.0]), np.array([0.0]), np.array([1.0]), count, pitch) is None


@pytest.mark.parametrize(("width", "height", "limit"), [(513, 1, 16), (3, 17, 8), (5, 5, 7), (8, 4, 32), (31, 32, 1)])
def test_phase_ramp_caps_the_actual_grid_and_still_reads_adjacent_phase_steps(width, height, limit):
    rows, columns = np.indices((height, width))
    phase = np.mod(0.7 * columns - 0.6 * rows, 2 * math.pi)
    spot = box_spot(np.array([-width, width]), np.array([-height, height]))
    ramp = phase_ramp(spot, phase, (width, height), (1.0, 1.0), cfg=NumericalConfig(max_spot_pixels=limit))
    stride = next(s for s in range(1, max(width, height) + 1) if math.ceil(width / s) * math.ceil(height / s) <= limit)
    assert ramp.spot_pixels == width * height
    assert ramp.stride == stride
    assert ramp.samples == math.ceil(width / stride) * math.ceil(height / stride) <= limit
    assert (ramp.g_u, ramp.g_v, ramp.residual) == pytest.approx((0.7, 0.6 if height > 1 else 0, 0), abs=1e-12)


def test_sparse_fit_normalizes_a_slender_spot_before_weights_underflow():
    # u - v = 0 is the bright diagonal. The grid at stride 3 misses it by at least one pixel.
    spot = Spot(0, 0, 1001, -1000, 1001, 4, 4, 0.001, 0.001)
    rows, columns = np.indices((8, 8))
    ramp = phase_ramp(spot, 0.1 * columns - 0.2 * rows, (8, 8), (1.0, 1.0), cfg=NumericalConfig(max_spot_pixels=9))
    assert ramp.stride == 3
    assert (ramp.g_u, ramp.g_v, ramp.residual) == pytest.approx((0.1, 0.2, 0), abs=1e-12)
