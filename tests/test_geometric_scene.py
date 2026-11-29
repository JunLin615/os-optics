import numpy as np
import pytest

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
