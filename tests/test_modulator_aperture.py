"""The ``MODULATOR_FIELD`` kernel integrates each beam over every pixel's active aperture (module docstring, step 2), checked
against references computed here with numpy alone, never with the kernel's helpers.

A uniform pattern on an infinite lattice of rectangular apertures multiplies the incident field ``g`` by the lattice's
indicator, so the far field is the beam's angular spectrum ``G`` convolved with the indicator's: one copy of ``G`` per lattice
order, ``F = sum_pq E(alpha_pq, beta_pq) G(alpha - alpha_pq, beta - beta_pq)``, ``E`` the aperture's ``sinc x sinc`` (about the
direction a tilted mirror reflects into, for a DMD). The envelope enters at the order's centre alone, whatever the beam's width
or curvature: order ``pq`` carries ``|E_pq|^2 Gamma_pq``, ``Gamma_pq`` the obliquity ``gamma`` averaged over the order's copy of
``|G|^2``, normalized to the fill factor over the propagating orders. ``|G|^2`` of a beam whose field on the face is
``exp(x^T Q x)`` (a Gaussian, wavefront curvature in ``Q``'s imaginary part) is ``exp(-Re(kappa^T (-Q)^-1 kappa) / 2)`` at the
angular frequency ``kappa = k (alpha, beta)``. The field taken at each pixel centre and held over the pixel radiates ``E``
across the whole spot instead: the first order of a beam of 8 pitches came out 16 % high.

Tolerances: shares above 1e-6 within 1e-4 relative or within the bound the moments' tolerance states, ``2 sqrt(1e-10 s)`` for a
share ``s`` (the region holds five beam radii, so its edge leaks about ``exp(-50)``). With the moments taken to degree 8 the
shares agree within 3e-7.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np
import pytest

from os_optics._vendor.shared_contracts.design_catalog.modulator import ModulatorModelV1
from os_optics.optics.modulator import SubpixelFieldG
from os_optics.results import modulator_field as kernel
from os_optics.results.modulator_field import IncidentBeam, modulator_field

WAVELENGTH_NM = 532.0
LAMBDA_MM = WAVELENGTH_NM * 1e-6
K = 2.0 * math.pi / LAMBDA_MM


def unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def lcos(pitch: float, fill: float, count: int = 101) -> ModulatorModelV1:
    return ModulatorModelV1.model_validate({"mechanism": "LCOS_PHASE", "pixel_count": [count, count], "pitch_mm": [str(pitch)] * 2,
                                            "fill_factor": str(fill), "modulated_polarization_angle_deg": "0", "status": "DECLARED"})


def dmd(pitch: float, fill: float, count: int = 101) -> ModulatorModelV1:
    return ModulatorModelV1.model_validate({"mechanism": "DMD_BINARY_TILT", "pixel_count": [count, count], "pitch_mm": [str(pitch)] * 2,
                                            "fill_factor": str(fill), "on_tilt_deg": "12", "off_tilt_deg": "-12", "tilt_axis_angle_deg": "45",
                                            "status": "DECLARED"})


def beam(direction, radii: tuple[float, float], turn_deg: float = 0.0, curvature: tuple[float | None, float | None] = (None, None),
         jones: tuple[complex, complex] | None = None) -> IncidentBeam:
    d = unit(direction)
    across = unit(np.cross(d, [0.0, 1.0, 0.0])) if abs(d[1]) < 0.9 else unit(np.cross(d, [1.0, 0.0, 0.0]))
    if np.dot(across, [1.0, 0.0, 0.0]) < 0.0:
        across = -across
    second = np.cross(d, across)
    axis = math.cos(math.radians(turn_deg)) * across + math.sin(math.radians(turn_deg)) * second
    if jones is None:  # (all along the modulated axis +X, across the beam)
        a_t = unit(np.array([1.0, 0.0, 0.0]) - d[0] * d)
        jones = (complex(a_t[0]), complex(a_t[1]))
    return IncidentBeam(position_mm=(0.0, 0.0), direction=tuple(d), radius_mm=radii, axis_x=tuple(axis), wavelength_nm=WAVELENGTH_NM,
                        curvature_radius_mm=curvature, jones=jones, power_w=1e-3)


def face_form(b: IncidentBeam) -> np.ndarray:
    """``Q`` of the beam's field on the face, ``g = exp([dx, dy] Q [dx, dy]^T)`` (its tilt aside)."""

    d = np.asarray(b.direction)
    a1 = np.asarray(b.axis_x)
    a2 = np.cross(d, a1)
    q = np.zeros((2, 2), dtype=np.complex128)
    for axis, w, radius in ((a1, b.radius_mm[0], b.curvature_radius_mm[0]), (a2, b.radius_mm[1], b.curvature_radius_mm[1])):
        zeta = -1.0 / (w * w) + (0.0 if radius is None else 1j * K / (2.0 * radius))
        q += zeta * np.outer(axis[:2], axis[:2])
    return q


def lattice_orders(b: IncidentBeam, pitch: float, fill: float, envelope_centre: tuple[float, float]) -> dict[tuple[int, int], float]:
    """Each propagating lattice order's relative power for a uniform pattern on an infinite lattice (module docstring)."""

    aperture = pitch * math.sqrt(fill)
    alpha0, beta0 = b.direction[0], b.direction[1]
    step = LAMBDA_MM / pitch
    inverse = np.linalg.inv(-face_form(b))
    # (|G|^2 = exp(-Re(kappa^T (-Q)^-1 kappa) / 2): its covariance in direction cosines)
    spread = np.linalg.inv(K * K * inverse.real)
    sigma = np.sqrt(np.diag(spread))
    t = np.linspace(-8.0, 8.0, 321)
    reach = int(2.0 / step) + 2
    weights = {}
    for p in range(-reach, reach + 1):
        for q in range(-reach, reach + 1):
            alpha, beta = alpha0 + p * step, beta0 + q * step
            if math.hypot(alpha, beta) >= 1.0 + 8.0 * float(np.max(sigma)):
                continue
            da, db = t[None, :] * sigma[0], t[:, None] * sigma[1]
            gauss = np.exp(-0.5 * K * K * (inverse.real[0, 0] * da * da + 2.0 * inverse.real[0, 1] * da * db + inverse.real[1, 1] * db * db))
            gamma = np.sqrt(np.maximum(1.0 - (alpha + da) ** 2 - (beta + db) ** 2, 0.0))
            obliquity = np.trapezoid(np.trapezoid(gamma * gauss, axis=1), axis=0) / np.trapezoid(np.trapezoid(gauss, axis=1), axis=0)
            envelope = np.sinc(aperture * (alpha - envelope_centre[0]) / LAMBDA_MM) * np.sinc(aperture * (beta - envelope_centre[1]) / LAMBDA_MM)
            if obliquity > 0.0:
                weights[(p, q)] = envelope * envelope * obliquity
    total = math.fsum(weights.values())
    return {pq: fill * value / total for pq, value in weights.items()}


def orders_of(result) -> dict[tuple[int, int], float]:
    return {(row["p"], row["q"]): row["relative_power"] for row in result.scalars["orders"]}


def assert_orders(found: dict[tuple[int, int], float], expected: dict[tuple[int, int], float], floor: float = 1e-6) -> int:
    """Every share above ``floor`` within 1e-4 relative or within the moments' bound ``2 sqrt(1e-10 s)``."""

    checked = 0
    for pq, value in found.items():
        if expected[pq] > floor:
            assert abs(value - expected[pq]) <= max(1e-4 * expected[pq], 2.0 * math.sqrt(1e-10 * expected[pq])), (pq, value, expected[pq])
            checked += 1
    return checked


ORDERS = {"roi_beam_radii": 5.0, "output": {"kind": "ORDERS", "period_px": [1, 1], "max_order": 3}}


@pytest.mark.parametrize("case", ["normal, flat", "oblique, turned, curved"])
def test_a_uniform_lcos_sends_each_lattice_order_the_aperture_envelope_at_its_centre(case):
    """LCOS pixels of 7.5 wavelengths at fill factor 0.9 (the envelope's first zero just past the first order), a beam 8 pitches
    across: at normal incidence round and flat; at 0.22 off the normal elliptical (8 by 6 pitches), turned 30 deg about its
    axis and curved (``k a w / (2 R)`` of 0.1 rad, one axis converging). Held over each pixel, the field at the pixel centres put
    orders above 1e-3 16 % (flat) and 35 % (curved) off."""

    pitch, fill = 0.004, 0.9
    if case == "normal, flat":
        b = beam((0.0, 0.0, -1.0), (8 * pitch, 8 * pitch))
    else:
        w = (8 * pitch, 6 * pitch)
        b = beam((0.2, 0.1, -1.0), w, turn_deg=30.0, curvature=(K * w[0] * pitch / 0.2, -K * w[1] * pitch / 0.2))
    result = modulator_field(lcos(pitch, fill), 0.0, "PHASE_RAD", [b], ORDERS)
    expected = lattice_orders(b, pitch, fill, (b.direction[0], b.direction[1]))
    assert assert_orders(orders_of(result), expected) == 49
    assert result.scalars["validity"]["beam_resolved"] is True


def test_a_uniform_sub_pixel_field_sends_each_lattice_order_the_aperture_envelope_at_its_centre():
    """The same light on 2 x 2 samples per pixel of a uniform sub-pixel field: each sample integrates the beam over its own
    aperture, so the samples together are the pixel (sampled at the sample centres, order 2 sat 4 % high, near a zero of the
    sample's envelope)."""

    pitch, fill, count = 0.004, 0.9, 101
    b = beam((0.0, 0.0, -1.0), (8 * pitch, 8 * pitch))
    values = np.ones((2 * count, 2 * count), dtype=np.complex128)
    stated = (SubpixelFieldG(WAVELENGTH_NM, (2, 2), hashlib.sha256(values.tobytes()).hexdigest(), "assumed", values=values),)
    result = modulator_field(lcos(pitch, fill, count), 0.0, "PHASE_RAD", [b], ORDERS, subpixel_fields=stated)
    assert "subpixel_field" in result.scalars
    expected = lattice_orders(b, pitch, fill, (b.direction[0], b.direction[1]))
    assert assert_orders(orders_of(result), expected) == 49


def test_all_on_micromirrors_send_each_lattice_order_their_tilted_envelope_at_its_centre():
    """Micromirrors of 14 wavelengths (+/-12 deg about the 45 deg diagonal) lit at 24 deg across the diagonal by a beam 8
    pitches across: the table holds the on mirrors' cluster about the normal and the envelope's side lobes toward the specular
    direction, each near a zero (the order spacing is 4 % below the zeros'). Held over each mirror, the field at the mirror
    centres put orders above 1e-3 up to 15 % off."""

    pitch, fill = 0.00756, 0.92
    incidence = math.radians(24.0)
    d = (-math.sin(incidence) / math.sqrt(2.0), math.sin(incidence) / math.sqrt(2.0), -math.cos(incidence))
    b = beam(d, (8 * pitch, 8 * pitch), jones=(1.0 + 0.0j, 0.0j))
    result = modulator_field(dmd(pitch, fill), 1, "BINARY", [b], {**ORDERS, "output": {**ORDERS["output"], "max_order": 6}})
    on = result.scalars["beams"][0]["directions"]["on"]
    assert math.hypot(on[0], on[1]) < 1e-12
    expected = lattice_orders(b, pitch, fill, (on[0], on[1]))
    assert assert_orders(orders_of(result), expected) >= 60


def test_the_device_plane_field_is_the_reflected_field_at_the_pixel_centres():
    """``DEVICE_PLANE`` evaluates each pixel's aperture moments at its centre: the incident field there times the pixel's
    value, to the moments' tolerance."""

    pitch, fill = 0.004, 0.9
    b = beam((0.2, 0.1, -1.0), (5 * pitch, 4 * pitch), turn_deg=30.0, curvature=(K * 5 * pitch * pitch / 0.4, None))
    pattern = np.random.default_rng(5).uniform(0.0, 2.0 * math.pi, (101, 101))
    result = modulator_field(lcos(pitch, fill), pattern, "PHASE_RAD", [b], {"output": {"kind": "DEVICE_PLANE"}})
    arrays = result.arrays
    x, y = arrays["x_mm"], arrays["y_mm"]
    q = face_form(b)
    dx, dy = x[None, :], y[:, None]
    d = np.asarray(b.direction)
    g = np.exp(q[0, 0] * dx * dx + 2.0 * q[0, 1] * dx * dy + q[1, 1] * dy * dy) * np.exp(1j * K * (d[0] * dx + d[1] * dy))
    shown = pattern[arrays["rows"][0]:arrays["rows"][-1] + 1, arrays["columns"][0]:arrays["columns"][-1] + 1]
    expected = g * np.exp(1j * shown)
    found = arrays["field_a"][0]
    scale = complex(np.vdot(expected, found) / np.vdot(expected, expected))  # (the normalization and the reference phase)
    assert np.max(np.abs(found - scale * expected)) < 1e-5 * np.max(np.abs(found))


@pytest.mark.parametrize("curved", [False, True], ids=["flat", "curved"])
def test_a_mirror_state_of_a_small_share_keeps_its_own_normalization(curved, monkeypatch):
    """Micromirrors lit at 24 deg by a beam 5 pitches across (flat, or curved ``k a w / R`` of 0.6), on inside 3 beam radii and
    off outside: the off state holds about 1.5e-8 of the power. Its own moment pairs are left out against its own
    integral, which alone sets its scale, not against the field's: budgeted against the field's, every pair of the off state
    was left out, its error estimate rose to 0.6-1.4 (QUADRATURE_NOT_CONVERGED) and its scale moved by about 1e-3. Its scale is that
    of every pair at the light's samples."""

    pitch, fill, count = 0.00756, 0.92, 61
    incidence = math.radians(24.0)
    d = (-math.sin(incidence) / math.sqrt(2.0), math.sin(incidence) / math.sqrt(2.0), -math.cos(incidence))
    w = 5 * pitch
    b = beam(d, (w, w), jones=(1.0 + 0.0j, 0.0j), curvature=(K * w * pitch / 0.6, -K * w * pitch / 0.6) if curved else (None, None))
    x = (np.arange(count) - (count - 1) / 2) * pitch
    pattern = (np.hypot(x[None, :], x[:, None]) <= 3.0 * w).astype(int)
    request = {**ORDERS, "output": {**ORDERS["output"], "max_order": 6}}
    result = modulator_field(dmd(pitch, fill, count), pattern, "BINARY", [b], request)
    assert "normalization_unresolved" not in result.scalars["validity"]
    monkeypatch.setattr(kernel, "NORMALIZATION_PAIR_RTOL", 0.0)
    monkeypatch.setattr(kernel, "NORMALIZATION_PAIR_ZONE_RTOL", 0.0)
    every = modulator_field(dmd(pitch, fill, count), pattern, "BINARY", [b], request)
    scale, expected = result.scalars["beams"][0]["state_scale"], every.scalars["beams"][0]["state_scale"]
    assert scale["on"] == expected["on"] == 1.0
    assert scale["off"] == pytest.approx(expected["off"], rel=1e-6)
