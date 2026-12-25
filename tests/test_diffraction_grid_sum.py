"""The Debye sum of scattered samples on a grid: its values, and memory that does not grow with the number of samples."""

from __future__ import annotations

import math
import tracemalloc

import numpy as np
import pytest

from os_optics.diffraction.debye import CHUNK_PRODUCTS, scattered_at_points, scattered_on_grid

K = 2.0 * math.pi / 0.55e-3


def _samples(count):
    """``count`` directions over a pupil of NA 0.2 on a spiral, with two field components."""
    turn = np.arange(count)
    radius, angle = 0.2 * np.sqrt((turn + 0.5) / count), turn * math.pi * (3.0 - math.sqrt(5.0))
    phase = np.exp(1j * 40.0 * radius**2)
    return np.stack((radius * np.cos(angle), radius * np.sin(angle))), np.stack((phase, 0.1j * radius * phase)) / count


@pytest.mark.parametrize("count", [500, 60000])  # one block of the sum, and several
def test_the_grid_sum_is_the_sum_at_each_of_its_points(count):
    directions, amplitudes = _samples(count)
    a, b = np.linspace(-0.004, 0.005, 96), np.linspace(-0.003, 0.003, 7)
    grid = scattered_on_grid(K, directions, amplitudes, a, b)
    aa, bb = np.meshgrid(a, b)
    points = scattered_at_points(K, directions, amplitudes, aa.ravel(), bb.ravel()).reshape(grid.shape)
    assert grid == pytest.approx(points, abs=1e-12)


def test_the_grid_sum_holds_a_bounded_block_of_its_samples():
    directions, amplitudes = _samples(400_000)
    points = np.linspace(-0.004, 0.004, 64)
    tracemalloc.start()
    try:
        scattered_on_grid(K, directions, amplitudes, points, points)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    whole = 16 * directions.shape[1] * points.size  # bytes of one factor for all samples
    assert peak < 6 * 16 * CHUNK_PRODUCTS < whole
