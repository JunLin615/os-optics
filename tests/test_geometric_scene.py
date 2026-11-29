import numpy as np
import pytest

from os_optics.results import geometric_scene
from os_optics.results.geometric_psf import GeometricPSFCell, GeometricPSFGrid
from os_optics.results.geometric_scene import deposit_geometric_psf, render_geometric_image


def _grid(lines, *, mapping=lambda x, y: (x, y), fields=(-2.5, 2.5)):
    cells = []
    for y in fields:
        for x in fields:
            for wavelength, offsets, weights in lines:
                chief = np.asarray(mapping(x, y), dtype=np.float64)
                cells.append(GeometricPSFCell(x, y, wavelength, chief + offsets, weights, chief, 2.0))
    return GeometricPSFGrid(fields, fields, tuple(line[0] for line in lines), tuple(cells))


def _render(grid, source, *, detector_shape=(5, 9), extent=(5.0, 5.0), **kwargs):
    return render_geometric_image(
        grid, source, field_extent_deg=extent, detector_shape=detector_shape, pixel_pitch_mm=1.0, **kwargs
    )


def test_deposit_subpixel_with_wide_tail_and_window_spill():
    cell = GeometricPSFCell(
        0, 0, 550, np.array([[0.5, 0.25], [1.5, 0.0], [12.0, 0.0], [1e100, 0.0]]),
        np.array([0.5, 0.25, 0.125, 1e-20]), (0.0, 0.0), 1.0,
    )
    small = deposit_geometric_psf(cell, detector_shape=(3, 3), pixel_pitch_mm=1.0)
    large = deposit_geometric_psf(cell, detector_shape=(3, 25), pixel_pitch_mm=1.0)
    np.testing.assert_array_equal(small.pixels, [[0, 0.0625, 0.0625], [0, 0.1875, 0.3125], [0, 0, 0]])
    assert small.inside_weight == 0.625
    assert small.outside_weight == 0.25
    assert small.transmitted_weight == 0.875
    assert small.launched_weight == 1.0
    assert large.pixels[1, -1] == 0.125
    assert large.inside_weight == 0.875
    assert large.outside_weight == 1e-20


@pytest.mark.parametrize("use_fft", [False, True])
def test_half_pixel_chief_point_matches_direct_psf(monkeypatch, use_fft):
    def cell(x, y):
        return GeometricPSFCell(
            x, y, 550.0, np.array([[x, y], [x + 1.0, y]]),
            np.array([0.5, 0.5]), (x + 0.5, y), 1.0,
        )

    if use_fft:
        monkeypatch.setattr(geometric_scene, "_DIRECT_PAIR_LIMIT", 0)
    fields = (-0.5, 0.5)
    grid = GeometricPSFGrid(fields, fields, (550.0,), tuple(cell(x, y) for y in fields for x in fields))
    point = deposit_geometric_psf(cell(0, 0), detector_shape=(1, 7), pixel_pitch_mm=1.0)
    scene = _render(grid, np.ones((1, 1, 1)), detector_shape=(1, 7), extent=(1.0, 1.0))
    np.testing.assert_array_equal(point.pixels[0], [0, 0, 0, 0.5, 0.5, 0, 0])
    np.testing.assert_allclose(scene.pixels[..., 0], point.pixels, atol=1e-12, rtol=0)


@pytest.mark.parametrize("use_fft", [False, True])
def test_combined_phase_in_two_axes_with_detector_spill(monkeypatch, use_fft):
    offsets = np.array([[-0.375, 0.25], [0.875, 0.125], [40, 0]], dtype=np.float64)
    weights = np.array([0.5, 0.75, 0.25])
    if use_fft:
        monkeypatch.setattr(geometric_scene, "_DIRECT_PAIR_LIMIT", 0)
    grid = _grid([(550, offsets, weights)], mapping=lambda x, y: (x + 0.375, y - 0.25))
    chief = (0.375, -0.25)
    center = (-0.125, 0.125)
    axial_cell = GeometricPSFCell(0, 0, 550, chief + offsets, weights, chief, 2.0)
    point = deposit_geometric_psf(axial_cell, detector_shape=(2, 3), pixel_pitch_mm=1.0, center_uv_mm=center)
    scene = _render(
        grid, np.ones((1, 1, 1)), detector_shape=(2, 3), extent=(1.0, 1.0), center_uv_mm=center,
    )
    np.testing.assert_allclose(scene.pixels[..., 0], point.pixels / 2, atol=1e-12, rtol=0)
    np.testing.assert_allclose(scene.outside_weight, [point.outside_weight / 2], atol=1e-12, rtol=0)


def test_fft_combines_different_chief_phases_like_direct_deposition(monkeypatch):
    offsets = np.array([[-0.325, 0.25], [1.425, -0.245], [6, 0]], dtype=np.float64)
    line = (550, offsets, np.array([0.5, 0.75, 0.25]))
    grid = _grid([line], mapping=lambda x, y: (x + 0.125, 0.5 * y - 0.125))
    source = np.arange(16, dtype=np.float64).reshape(4, 4, 1)
    exact = _render(grid, source, detector_shape=(3, 4), extent=(2.0, 2.0))
    monkeypatch.setattr(geometric_scene, "_DIRECT_PAIR_LIMIT", 0)
    phased = _render(grid, source, detector_shape=(3, 4), extent=(2.0, 2.0))
    np.testing.assert_allclose(phased.pixels, exact.pixels, atol=1e-12, rtol=0)
    np.testing.assert_allclose(phased.outside_weight, exact.outside_weight, atol=1e-12, rtol=0)


def test_scene_step_has_physical_dark_side_halo_and_spectral_throughput():
    offsets = np.array([[0, 0], [3, 0], [1e10, 0]], dtype=np.float64)
    grid = _grid([(640, offsets, np.array([1, 0.5, 1e-20])), (550, offsets[:1], np.array([0.5]))])
    source = np.zeros((5, 5, 2))
    source[:, :2] = 1
    result = _render(grid, source, detector_shape=(7, 9))

    # The source ends at detector column 3. A +3 mm tail appears in columns 5 and 6.
    np.testing.assert_allclose(result.pixels[1:6, 2:4, 0], 0.5, atol=1e-14)
    np.testing.assert_allclose(result.pixels[1:6, 5:7, 0], 0.25, atol=1e-14)
    np.testing.assert_allclose(result.pixels[:, 5:7, 1], 0.0, atol=1e-14)
    np.testing.assert_allclose(result.launched_weight, [10, 10])
    np.testing.assert_allclose(result.inside_weight, [7.5, 2.5])
    assert result.outside_weight[0] == pytest.approx(5e-20, abs=1e-24)
    assert result.pixels.dtype == np.float64


def test_scene_oversampling_keeps_weight_and_narrow_window_does_not_wrap():
    grid = _grid([(550, np.array([[0.0, 0.0], [6.0, 0.0]]), np.array([1.0, 0.5]))])
    source = np.ones((5, 5, 1))
    source_fine = source.repeat(4, axis=0).repeat(4, axis=1)
    small = _render(grid, source, detector_shape=(5, 5))
    large = _render(grid, source, detector_shape=(7, 19))
    fine = _render(grid, source_fine, detector_shape=(7, 19))

    np.testing.assert_allclose(small.pixels[:, :, 0], 0.5)
    np.testing.assert_allclose(small.inside_weight, [12.5])
    np.testing.assert_allclose(small.outside_weight, [6.25])
    np.testing.assert_allclose(large.launched_weight, [25])
    np.testing.assert_allclose(large.inside_weight, [18.75])
    np.testing.assert_allclose(fine.inside_weight, large.inside_weight)
    np.testing.assert_allclose(fine.outside_weight, [0], atol=1e-12)


def test_scene_interpolates_chief_and_preserves_vertical_sign():
    line = (550, np.array([[0.0, 0.0]]), np.array([2.0]))
    grid = _grid([line], mapping=lambda x, y: (x + 0.5 * y, y))
    source = np.zeros((5, 5, 1))
    source[0, 2, 0] = 1
    image = _render(grid, source).pixels[:, :, 0]
    expected = np.zeros((5, 9))
    expected[0, 5] = 1
    np.testing.assert_allclose(image, expected, atol=1e-14)


def test_scene_rejects_uncovered_source_and_exhausted_working_budget():
    grid = _grid([(550, np.array([[0.0, 0.0], [2.0, 0.0]]), np.ones(2))])
    source = np.ones((5, 5, 1))
    with pytest.raises(ValueError, match="span the full source extent"):
        _render(grid, source, extent=(6.0, 5.0))
    with pytest.raises(ValueError, match="max_working_pixels"):
        _render(grid, source, max_working_pixels=1)
