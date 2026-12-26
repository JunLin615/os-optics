"""The propagating integral that normalizes a modulator's fields (``results.modulator_field``), against an independent
quadrature: Gauss-Legendre along alpha and Gauss-Chebyshev of the second kind along beta, whose weight is the obliquity
``sqrt(1 - alpha^2 - beta^2)`` itself. What is left is an entire function of either direction cosine, so it converges to
rounding however much light lies at the horizon. (#278, #172)"""

from __future__ import annotations

import math

import numpy as np
import pytest

from os_optics.results import modulator_field as kernel

WAVELENGTH = 500e-6
K = math.tau / WAVELENGTH


def reference(states, x, y, aperture):
    """``integral of gamma |sum_s E_s AF_s|^2`` over the hemisphere, of ``states`` ``(values, centre)`` at ``x``, ``y``."""
    nodes = [int(1.05 * math.pi * np.ptp(axis) / WAVELENGTH) + 60 for axis in (x, y)]
    alpha, weight = np.polynomial.legendre.leggauss(nodes[0])
    angle = np.arange(1, nodes[1] + 1) * math.pi / (nodes[1] + 1)
    chebyshev = math.pi / (nodes[1] + 1) * np.sin(angle) ** 2
    origin = states[0][1]
    along_x = [values @ np.exp(-1j * K * np.outer(x, alpha - origin[0])) for values, _centre in states]

    def envelope(sines, centre, width):
        return np.sinc(width * (sines - centre) / WAVELENGTH)

    total = 0.0
    for i, a in enumerate(alpha):
        beta = math.sqrt(1.0 - a * a) * np.cos(angle)
        phases = np.exp(-1j * K * np.outer(beta - origin[1], y))
        far = sum(envelope(a, centre[0], aperture[0]) * envelope(beta, centre[1], aperture[1]) * (phases @ column[:, i])
                  for (_values, centre), column in zip(states, along_x))
        total += weight[i] * (1.0 - a * a) * float(np.sum(chebyshev * np.abs(far) ** 2))
    return total * (aperture[0] * aperture[1] / WAVELENGTH) ** 2


def device(pitch, fill=1.0, count=(96, 64)):
    return kernel._Device(kernel.LCOS, count, (pitch, pitch), fill, 1.0)


def lit(columns, rows, radius):
    x, y = np.arange(columns) - (columns - 1) / 2, (rows - 1) / 2 - np.arange(rows)
    return x, y, np.exp(-(x[None, :] ** 2 + y[:, None] ** 2) / radius ** 2).astype(complex)


def blaze(levels):
    return lambda x, y: np.exp(2j * math.pi * np.arange(x.size) / levels)[None, :]


def checkerboard(depth):
    return lambda x, y: np.exp(1j * depth * ((np.arange(y.size)[:, None] + np.arange(x.size)[None, :]) % 2))


CASES = {
    "uniform": (1.9, 0.92, 0.0, (48, 32), 8.0, lambda x, y: 1.0),
    "blaze to the horizon": (1.0, 1.0, 61.2, (64, 48), 11.0, blaze(7)),
    "blaze from the horizon": (1.0, 1.0, 61.2, (64, 48), 11.0, blaze(-7)),
    "steep blaze": (1.9, 1.0, 56.7, (48, 32), 8.0, blaze(3)),
    "nearly evanescent": (0.6, 0.92, 0.0, (32, 24), 8.0, checkerboard(math.pi)),
    "not quite pi": (0.6, 0.92, 0.0, (32, 24), 8.0, checkerboard(3.1)),
    "at the horizon": (0.707, 0.92, 0.0, (32, 24), 8.0, checkerboard(math.pi)),
    "coarse and steep": (5.0, 0.92, 70.0, (24, 16), 5.0, blaze(4)),
}


@pytest.mark.parametrize("name", list(CASES))
def test_the_propagating_integral_is_the_hemispheres_within_its_own_estimate(name):
    pitch, fill, angle, count, radius, pattern = CASES[name]
    pitch *= WAVELENGTH
    x, y, light = lit(*count, radius)
    values, centre, aperture = light * pattern(x, y), (math.sin(math.radians(angle)), 0.0), (pitch * math.sqrt(fill),) * 2
    levels = kernel._field_total(values, centre, device(pitch, fill), aperture, WAVELENGTH, K, None)
    exact = reference([(values, centre)], x * pitch, y * pitch, aperture)
    assert levels[0] == pytest.approx(exact, rel=1e-3)
    assert abs(levels[0] - exact) <= kernel._estimate(levels) + 1e-12 * exact
    assert kernel._relative(levels) < kernel.NORMALIZATION_RTOL


def test_two_mirror_states_add_coherently_in_the_propagating_integral():
    pitch = 3.0 * WAVELENGTH
    x, y, light = lit(32, 24, 6.0)
    on = np.random.default_rng(4).random((24, 32)) < 0.5
    centres = [(0.05, 0.02), (0.75, -0.1)]
    states = [kernel._State(light * on, centres[0]), kernel._State(light * ~on, centres[1])]
    aperture, origin = (0.95 * pitch,) * 2, (0.05, 0.02)
    terms = kernel._propagating_terms(states, origin, device(pitch), aperture, WAVELENGTH)
    levels = kernel._propagating_total(states, terms, device(pitch), aperture, WAVELENGTH)
    exact = reference([(s.values, s.centre) for s in states], x * pitch, y * pitch, aperture)
    assert levels[0] == pytest.approx(exact, rel=1e-4)


@pytest.mark.parametrize("oversampling,angle", [((2, 3), 61.2), ((4, 4), 20.0)])
def test_a_sub_pixel_fields_propagating_integral_is_the_hemispheres(oversampling, angle):
    pitch, (sx, sy) = 1.2 * WAVELENGTH, oversampling
    x, y, light = lit(24, 16, 5.0)
    aperture = (0.9 * pitch / sx, 0.9 * pitch / sy)
    offsets_x = ((np.arange(sx) + 0.5) - 0.5 * sx) * aperture[0]
    offsets_y = (0.5 * sy - (np.arange(sy) + 0.5)) * aperture[1]
    xs, ys = (x[:, None] * pitch + offsets_x).ravel(), (y[:, None] * pitch + offsets_y).ravel()
    phases = np.exp(1j * np.random.default_rng(6).uniform(0.0, math.tau, (ys.size, xs.size)))
    values = np.repeat(np.repeat(light, sy, axis=0), sx, axis=1) * phases
    sub = kernel._Sub(stated=None, oversampling=oversampling, aperture=aperture, offsets_x=offsets_x, offsets_y=offsets_y, xs=xs, ys=ys,
                      values=values)
    centre = (math.sin(math.radians(angle)), 0.0)
    levels = kernel._field_total(values, centre, device(pitch, 0.81), (0.9 * pitch,) * 2, WAVELENGTH, K, sub)
    assert levels[0] == pytest.approx(reference([(values, centre)], xs, ys, aperture), rel=1e-3)


def orders(pitch, count, radius, angle, pattern, period, most):
    model = kernel.ModulatorModelV1.model_validate({
        "mechanism": "LCOS_PHASE", "pixel_count": list(count), "pitch_mm": [f"{pitch:.7g}"] * 2, "fill_factor": "1", "status": "DECLARED",
        "modulated_polarization_angle_deg": "0"})
    sine = math.sin(math.radians(angle))
    beam = kernel.IncidentBeam(position_mm=(0.0, 0.0), direction=(sine, 0.0, -math.sqrt(1.0 - sine * sine)), axis_x=(0.0, 1.0, 0.0),
                               radius_mm=(radius * pitch,) * 2, wavelength_nm=500.0, jones=(1.0 + 0j, 0j))
    return kernel.modulator_field(model, pattern, "PHASE_RAD", [beam], {"output": {"kind": "ORDERS", "period_px": period, "max_order": most}}).scalars


@pytest.mark.parametrize("pitch,angle,levels,previous", [(1.0, 61.2, 7, 7.13), (1.9, 56.7, 3, 1.06)])
def test_a_passive_steep_blaze_sends_out_no_more_than_it_delivers(pitch, angle, levels, previous):
    """The order tables of a lossless blaze, whose sum (``previous`` with 32 samples per lattice period) is at most 1."""
    for sign in (1, -1):
        pattern = (sign * np.arange(96)[None, :] % levels) * (math.tau / levels) * np.ones((64, 1))
        most = [math.ceil(2.0 * pitch * levels), math.ceil(pitch)]
        scalars = orders(pitch * WAVELENGTH, (96, 64), 16.0, angle, pattern, [levels, 1], most)
        assert scalars["delivered_relative_power"] == pytest.approx(1.0, rel=1e-9)
        assert scalars["table_relative_power"] == pytest.approx(1.0, rel=2e-3)
        assert "normalization_unresolved" not in scalars["validity"]


@pytest.mark.parametrize("depth", [3.1, 3.13])
def test_a_nearly_evanescent_checkerboard_has_a_positive_table(depth):
    """Tables of 1.30 and -2.20 before: the integral had the wrong size or sign."""
    pattern = depth * (np.add.outer(np.arange(24), np.arange(32)) % 2)
    scalars = orders(0.6 * WAVELENGTH, (32, 24), 6.0, 0.0, pattern, [2, 2], [1, 1])
    assert scalars["table_relative_power"] == pytest.approx(1.0, rel=3e-3)
    assert not any(record["cause"] != "OUTPUT_POWER_OUTSIDE_BUDGET" for record in scalars["validity"].get("normalization_unresolved", []))


def test_a_field_the_quadrature_does_not_resolve_says_so():
    """Under a wide beam 1e-5 of a pi checkerboard's power propagates, at the horizon alone: the estimate exceeds the integral."""
    pattern = math.pi * (np.add.outer(np.arange(384), np.arange(512)) % 2)
    validity = orders(0.6 * WAVELENGTH, (512, 384), 128.0, 0.0, pattern, [2, 2], [1, 1])["validity"]
    assert validity["normalization_reason"] == "MODULATOR_NORMALIZATION_UNRESOLVED"
    record = validity["normalization_unresolved"][0]
    assert record["cause"] == "QUADRATURE_NOT_CONVERGED" and record["relative_error_estimate"] > kernel.NORMALIZATION_RTOL


def test_a_large_order_table_keeps_the_pixels_resolution():
    """The finer cells of a small region never make a table too large to compute."""
    small = orders(8.0 * WAVELENGTH, (32, 24), 6.0, 0.0, 0.0, [1, 1], [1, 1])["order_grid"]
    large = orders(8.0 * WAVELENGTH, (32, 24), 6.0, 0.0, 0.0, [1, 1], [8, 8])["order_grid"]
    assert small["samples_per_order"] == [256, 256] and large["samples_per_order"] == [32, 24]


def test_a_documents_axes_keep_the_pixel_centres():
    from os_optics.results.modulator_run import _json

    centres = (np.arange(1920) - 959.5) * 0.008
    assert np.max(np.abs(np.array(_json(centres)) - centres)) < 1e-11  # (mm: 0.01 pm; 2e-10 at a map's rounding)
    assert _json(np.array([-1.0, 1e-17, 1.0])) == [-1.0, 0.0, 1.0]


def test_the_correlation_at_the_resolved_lags_is_the_inverse_transform_there():
    rng = np.random.default_rng(3)
    product = rng.normal(size=(40, 36)) + 1j * rng.normal(size=(40, 36))
    found = kernel._low_lags(product.copy(), (5, 7))
    full = np.fft.ifft2(product)
    lags_r, lags_c = np.arange(-5, 6), np.arange(-7, 8)
    np.testing.assert_allclose(found, full[np.ix_(lags_r % 40, lags_c % 36)], rtol=0, atol=1e-15)


def test_left_out_and_coarser_pairs_of_moments_move_the_integral_within_their_bounds(monkeypatch):
    """A curved beam's 15 aperture moments (``k a w / R`` of 0.6) under a random phase pattern: the integral with the pairs of
    small bounds left out and the small pairs' weights at fewer samples (``_propagating_terms``) against every pair at the
    light's samples. They differ by less than the left-out bound plus both error estimates, and the bound stays within
    ``NORMALIZATION_PAIR_RTOL``."""

    pitch, columns, rows = 3.0 * WAVELENGTH, 64, 48
    aperture = (0.95 * pitch,) * 2
    x, y = (np.arange(columns) - (columns - 1) / 2) * pitch, ((rows - 1) / 2 - np.arange(rows)) * pitch
    w = 8.0 * pitch
    beam = kernel.IncidentBeam(position_mm=(0.0, 0.0), direction=(0.0, 0.0, -1.0), radius_mm=(w, 0.8 * w), axis_x=(1.0, 0.0, 0.0),
                               wavelength_nm=WAVELENGTH * 1e6, curvature_radius_mm=(K * aperture[0] * w / 0.6, -K * aperture[0] * w / 0.6))
    d, a1, a2 = kernel._beam_frame(beam)
    moments, orders, *_ = kernel._incident(beam, d, a1, a2, x, y, K, (pitch, pitch), aperture)
    pattern = np.exp(1j * np.random.default_rng(7).uniform(0.0, math.tau, (rows, columns)))
    states = kernel._moment_states(moments * pattern, (0.0, 0.0), orders)
    lattice = device(pitch, 0.95 ** 2, (columns, rows))
    fast = kernel._propagating_terms(states, (0.0, 0.0), lattice, aperture, WAVELENGTH, omit=True)
    levels = kernel._propagating_total(states, fast, lattice, aperture, WAVELENGTH)
    omitted = kernel._omitted(states, fast, lattice, aperture, WAVELENGTH)
    monkeypatch.setattr(kernel, "NORMALIZATION_PAIR_ZONE_RTOL", 0.0)
    every = kernel._propagating_total(states, kernel._propagating_terms(states, (0.0, 0.0), lattice, aperture, WAVELENGTH), lattice, aperture,
                                      WAVELENGTH)
    assert len(orders) == 15 and fast.omitted
    assert 0.0 < omitted <= kernel.NORMALIZATION_PAIR_RTOL * every[0]
    assert abs(levels[0] - every[0]) <= omitted + kernel._estimate(levels) + kernel._estimate(every)
    assert kernel._relative(levels) + omitted / levels[0] < 1e-5
