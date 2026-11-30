"""The shared segment calculations preserve the tracer's full-precision arithmetic."""

import math

import numpy as np
import pytest

from os_optics.math.exact_trig import exp, exp_float, expm1
from os_optics.optics.rays.computation import (
    attenuate_field, bulk_loss, field_attenuation, path_lengths_after, point_along_ray, power_after, segment_arrival,
)


@pytest.mark.parametrize("size", [1, 4])
def test_arrival_masks_hits_and_preserves_shape_and_bits(size):
    origin = np.arange(6 * size, dtype=np.float64).reshape(-1, 3)[::2]
    target = origin + 2.0
    live = np.arange(size) % 2 == 0
    target[~live] = np.inf
    path = -np.zeros(size)
    length = -np.zeros(size)
    index = np.linspace(1.0, 1.7, size)
    hit_distance = np.arange(size, dtype=np.float64)
    hit_distance[0] = -0.0
    hit_distance[~live] = np.inf
    distance = np.where(live, hit_distance, 0.0)
    for data in (origin, target, live, path, length, index, distance):
        data.setflags(write=False)
    got = segment_arrival(origin, target, live, path, length, index, distance)
    want = (np.where(live[:, None], target, origin), path + index * distance, length + distance)
    for actual, expected in zip(got, want, strict=True):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("distance", [0.0, 1e-15, 0.5, 500.0])
def test_scalar_and_batch_attenuation_have_their_original_operation_order(distance):
    extinction = 2.3
    jones = np.array([0.6 + 0.8j, -0.0j])
    jones.setflags(write=False)
    expected_factor = exp_float(-0.5 * extinction * distance)
    factor = field_attenuation(extinction, distance)
    assert factor.hex() == expected_factor.hex()
    assert attenuate_field(jones, factor).tobytes() == (jones * expected_factor).tobytes()

    steps = np.array([distance, 0.0, distance * 0.5])
    fields = np.broadcast_to(jones, (3, 2))
    expected = exp(-0.5 * extinction * steps)
    batch = field_attenuation(extinction, steps)
    assert batch.shape == (3,) and batch.dtype == np.float64
    assert batch.tobytes() == expected.tobytes()
    assert attenuate_field(fields, batch).tobytes() == (fields * expected[:, None]).tobytes()

    power = 0.02
    loss = bulk_loss(power, extinction, distance)
    assert loss.hex() == (power * -float(expm1(-extinction * distance))).hex()
    assert loss == pytest.approx(-power * math.expm1(-extinction * distance), rel=1e-13, abs=0)
    assert power_after(power, extinction, distance).hex() == (power * exp_float(-extinction * distance)).hex()


def test_position_and_length_accept_a_single_ray_or_relaunched_rows():
    origin = np.array([-0.0, 2.0, -4.0])
    direction = np.array([1.0, 0.0, -0.0])
    point = point_along_ray(origin, direction, -0.0)
    assert point.tobytes() == (origin + -0.0 * direction).tobytes()
    old_path = np.float64(11.0)
    old_length = np.float64(10.0)
    np.testing.assert_equal(path_lengths_after(old_path, old_length, 1.5, 0.5), (11.75, 10.5))
    steps = np.array([0.0, 0.5, -0.5])
    optical, geometric = path_lengths_after(old_path, old_length, 1.5, steps)
    np.testing.assert_array_equal(optical, [11.0, 11.75, 10.25])
    np.testing.assert_array_equal(geometric, [10.0, 10.5, 9.5])
