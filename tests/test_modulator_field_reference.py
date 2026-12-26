"""The ``MODULATOR_FIELD`` kernel (``os_optics.results.modulator_field``) against references computed here with numpy and
scipy alone, never with the kernel's own helpers.

References and tolerances:

* Vortex (``l = +5``, ``phase = 5 atan2(y, x)`` with row 0 at +Y; LCOS 1920 x 1200 and the historical 1920 x 1080 input
  dimensions, 8 um pitch, fill factor 1 and 0.9555; Gaussian ``w = 0.5 mm`` (1/e^2 intensity radius), 532 nm, ``f = 100
  mm``): the ring radius is the peak of ``|E(rho)|^2``, ``E(rho) ~ integral exp(-r^2 / w^2) J_5(2 pi r rho / (lambda f)) r
  dr`` (the continuous Hankel transform; about 91.8 um, diameter 183.5 um). The kernel's ring (peak of the azimuthal mean
  of its focal irradiance) lies within 1 %. The phase of the focal field winds by +5 turns counterclockwise in (u, v)
  around the ring, -5 for the reversed pattern.
* Blaze (period P pixels rising along +X): the first order at ``u = +lambda f / (P pitch)`` within one focal sample, at
  ``-u`` reversed, at ``v = +lambda f / (P pitch)`` along +Y. Its power: the plane-wave share of a P-level staircase
  (orders ``1 + m P`` with ``|c|^2 = sinc^2((1 + m P) / P)``, weighted by ``gamma`` and normalized over the propagating
  orders: 0.9526 for P = 8), within 1e-3.
* LEVELS through a LINEAR and a TABLE response: the same maps as the PHASE_RAD pattern of the mapped phases (1e-12).
* Micromirrors (+/-12 deg about the 45 deg diagonal, incidence 24 deg in the plane across the diagonal): on, off and flat
  directions by the law of reflection about Rodrigues-turned normals (1e-12); on leaves along the normal, off at 48 deg,
  flat at 24 deg. The brightest direction of the all-on / all-off pattern is the lattice order nearest the reflected
  direction, within one grid step.
* Micromirror stripes (period 4 columns, 2 on, 2 off): order directions by the grating equation (1e-12); order powers by
  the plane-wave limit with per-state flux conservation: ``gamma_pq |c_pq|^2``, ``c_pq = sum_s A_s c^s_pq``, ``c^s_pq =
  (1/4) sum_{j in s} exp(-2 pi i p j / 4) E_s(alpha_pq, beta_pq)`` (``E_s`` the single-mirror sinc envelope about state s's
  reflected direction), each ``A_s`` making state s alone carry ``fill_factor x`` its share of the columns over the
  propagating orders, the coherent total normalized to ``fill_factor``: within 1e-3 relative for orders above 1e-2
  (measured 3.2e-4), 5e-3 between 1e-3 and 1e-2 (measured 2.8e-3: the Gaussian beam's spots, 0.2 mm beam radius, average
  the envelope over their width, and near an envelope zero the plane-wave value moves most), 1e-5 absolute below (measured
  4.8e-6). Without per-state conservation (one normalization for both states, the obliquity about the device normal) the
  strongest order is 0.2499 against 0.2072, 21 % off.
* Half on, half off (the beam centred on the boundary): each state's cluster of lattice orders carries half of the
  delivered power (0.46) within the leakage of the uniform patterns across the boundary (0.005; measured 0.4591 and
  0.4609, against 0.553 and 0.367 when the off cluster's obliquity is not compensated).
* Reflectance removed: relative values unchanged (exactly), absolute values become upper bounds with
  ``REFLECTANCE_NOT_STATED``; an unknown incident power gives ``INCIDENT_POWER_UNKNOWN``.
* Collection (far field: a plane 17 Rayleigh ranges away): an aperture on the first order collects its power (1e-3);
  moved onto the opposite order, that order's. Against a Gaussian beam propagated to the plane (``q(L) = q + L``, waist on,
  before or past the device, disks centred or off the spot): the projection of directions differs by at most its stated
  bound (+1.5e-3, its bins' quadrature), and by at most 1 % where it states the far field (worst measured 0.6 %, 7
  Rayleigh ranges); inside a Rayleigh range the plane is out of its domain (``COLLECTION_NOT_FAR_FIELD``).
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator
from scipy.special import jv

from os_optics._vendor.shared_contracts.design_catalog.modulator import ModulatorModelV1
from os_optics.results.modulator_field import CollectionPlane, IncidentBeam, modulator_field
from os_optics.scene.model import ApertureG

WAVELENGTH_NM = 532.0
LAMBDA_MM = WAVELENGTH_NM * 1e-6
FOCAL_MM = 100.0
WAIST_MM = 0.5
CHARGE = 5
LCOS_PITCH_MM = 0.008
DMD_PITCH_MM = 0.00756
DMD_FILL = 0.92


def lcos(columns: int, rows: int, fill: str = "1", responses: list | None = None, reflectance: str | None = None) -> ModulatorModelV1:
    document = {"mechanism": "LCOS_PHASE", "pixel_count": [columns, rows], "pitch_mm": [str(LCOS_PITCH_MM)] * 2, "fill_factor": fill,
                "modulated_polarization_angle_deg": "0", "status": "DECLARED"}
    if responses is not None:
        document["phase_responses"] = responses
    if reflectance is not None:
        document["reflectance"] = reflectance
    return ModulatorModelV1.model_validate(document)


def dmd(reflectance: str | None = "0.88") -> ModulatorModelV1:
    document = {"mechanism": "DMD_BINARY_TILT", "pixel_count": [1920, 1080], "pitch_mm": [str(DMD_PITCH_MM)] * 2, "fill_factor": str(DMD_FILL),
                "on_tilt_deg": "12", "off_tilt_deg": "-12", "tilt_axis_angle_deg": "45", "status": "DECLARED"}
    if reflectance is not None:
        document["mirror_reflectance"] = reflectance
    return ModulatorModelV1.model_validate(document)


def normal_beam(radius_mm: float = WAIST_MM, power_w: float | None = 1e-3) -> IncidentBeam:
    return IncidentBeam(position_mm=(0.0, 0.0), direction=(0.0, 0.0, -1.0), radius_mm=(radius_mm, radius_mm), axis_x=(1.0, 0.0, 0.0),
                        wavelength_nm=WAVELENGTH_NM, jones=(1.0 + 0.0j, 0.0j), power_w=power_w)


def centres(columns: int, rows: int, pitch: float) -> tuple[np.ndarray, np.ndarray]:
    """Pixel centres by the device convention: column 0 at -X, row 0 at +Y."""
    return (np.arange(columns) - (columns - 1) / 2) * pitch, ((rows - 1) / 2 - np.arange(rows)) * pitch


def fourier(half: float | tuple, samples: int | tuple, complex_field: bool = False) -> dict:
    half = list(half) if isinstance(half, tuple) else half
    samples = list(samples) if isinstance(samples, tuple) else samples
    return {"output": {"kind": "FOURIER_LENS", "focal_length_mm": FOCAL_MM, "half_extent_mm": half, "samples": samples},
            "include_complex_field": complex_field}


# ----------------------------------------------------------------------------------------------------------- vortex


@pytest.fixture(scope="module")
def hankel_ring_radius_mm() -> float:
    r = np.linspace(0.0, 4 * WAIST_MM, 2001)
    rho = np.arange(0.085, 0.1, 0.00002)
    integrand = np.exp(-(r * r) / (WAIST_MM * WAIST_MM))[None, :] * jv(CHARGE, 2 * np.pi * r[None, :] * rho[:, None] / (LAMBDA_MM * FOCAL_MM)) * r[None, :]
    field = np.trapezoid(integrand, r, axis=1)
    return float(rho[np.argmax(field * field)])


def ring_radius(u: np.ndarray, v: np.ndarray, irradiance: np.ndarray) -> float:
    interpolate = RegularGridInterpolator((v, u), irradiance)
    theta = np.linspace(0.0, 2 * np.pi, 720, endpoint=False)
    radii = np.arange(0.08, 0.105, 0.00002)
    points = np.stack([np.outer(radii, np.sin(theta)), np.outer(radii, np.cos(theta))], axis=-1)
    return float(radii[np.argmax(interpolate(points).mean(axis=1))])


def winding(u: np.ndarray, v: np.ndarray, field: np.ndarray, radius: float) -> float:
    theta = np.linspace(0.0, 2 * np.pi, 721)
    points = np.stack([radius * np.sin(theta), radius * np.cos(theta)], axis=-1)
    values = RegularGridInterpolator((v, u), field.real)(points) + 1j * RegularGridInterpolator((v, u), field.imag)(points)
    return float(np.unwrap(np.angle(values))[-1] - np.unwrap(np.angle(values))[0]) / (2 * np.pi)


@pytest.mark.parametrize("columns, rows, fill", [(1920, 1200, "1"), (1920, 1200, "0.9555"), (1920, 1080, "1"), (1920, 1080, "0.9555")])
def test_a_charge_5_vortex_rings_where_the_hankel_integral_does_and_winds_plus_5(columns, rows, fill, hankel_ring_radius_mm):
    x, y = centres(columns, rows, LCOS_PITCH_MM)
    phase = CHARGE * np.arctan2(y[:, None], x[None, :])
    result = modulator_field(lcos(columns, rows, fill), phase, "PHASE_RAD", [normal_beam()], fourier(0.12, 241, complex_field=True))
    u, v = result.arrays["u_mm"], result.arrays["v_mm"]
    radius = ring_radius(u, v, result.arrays["relative_irradiance_per_mm2"])
    assert abs(2 * radius - 2 * hankel_ring_radius_mm) <= 0.01 * 2 * hankel_ring_radius_mm, (2 * radius, 2 * hankel_ring_radius_mm)
    assert abs(2 * hankel_ring_radius_mm - 0.1835) < 0.0005
    assert round(winding(u, v, result.arrays["field_a"][0], radius)) == CHARGE
    reversed_ = modulator_field(lcos(columns, rows, fill), -phase, "PHASE_RAD", [normal_beam()], fourier(0.12, 241, complex_field=True))
    assert round(winding(u, v, reversed_.arrays["field_a"][0], radius)) == -CHARGE
    assert result.scalars["delivered_relative_power"] == pytest.approx(float(fill), rel=1e-12)


# ----------------------------------------------------------------------------------------------------------- blaze

PERIOD = 8


def blaze(columns: int, rows: int, axis: str, sign: int) -> np.ndarray:
    index = np.arange(columns)[None, :] if axis == "x" else (rows - 1 - np.arange(rows))[:, None]  # rising along +X / +Y
    ramp = 2 * np.pi * np.mod(sign * index, PERIOD) / PERIOD
    return np.broadcast_to(ramp, (rows, columns)).astype(np.float64)


@pytest.mark.parametrize("axis, sign", [("x", 1), ("x", -1), ("y", 1)])
def test_a_blazed_ramp_steers_its_first_order_to_lambda_f_over_the_period(axis, sign):
    first = LAMBDA_MM * FOCAL_MM / (PERIOD * LCOS_PITCH_MM)
    half, samples = ((1.0, 0.1), (401, 41)) if axis == "x" else ((0.1, 1.0), (41, 401))
    result = modulator_field(lcos(1920, 1200), blaze(1920, 1200, axis, sign), "PHASE_RAD", [normal_beam()], fourier(half, samples))
    irradiance, u, v = result.arrays["relative_irradiance_per_mm2"], result.arrays["u_mm"], result.arrays["v_mm"]
    row, column = np.unravel_index(np.argmax(irradiance), irradiance.shape)
    step = result.scalars["grid"]["step_mm"]
    expected = (sign * first, 0.0) if axis == "x" else (0.0, sign * first)
    assert abs(u[column] - expected[0]) <= step[0] and abs(v[row] - expected[1]) <= step[1], (u[column], v[row], expected)


def test_a_blazed_staircase_puts_sinc_squared_of_its_power_in_the_first_order():
    pattern = blaze(1920, 1200, "x", 1)
    result = modulator_field(lcos(1920, 1200), pattern, "PHASE_RAD", [normal_beam()],
                             {"output": {"kind": "ORDERS", "period_px": [PERIOD, 1], "max_order": [2, 0]}})
    first = next(o for o in result.scalars["orders"] if (o["p"], o["q"]) == (1, 0))
    # plane wave: c_p = (1/P) sum_j exp(i phi_j) exp(-2 pi i p j / P) sinc(p / P) (fill 1); power gamma |c_p|^2 over every propagating order
    j = np.arange(PERIOD)
    step = LAMBDA_MM / (PERIOD * LCOS_PITCH_MM)
    powers = {}
    for p in range(-200, 201):
        alpha = p * step
        if alpha * alpha < 1.0:
            c = np.mean(np.exp(1j * 2 * np.pi * j / PERIOD) * np.exp(-2j * np.pi * p * j / PERIOD)) * np.sinc(p / PERIOD)
            powers[p] = math.sqrt(1.0 - alpha * alpha) * abs(c) ** 2
    expected = powers[1] / math.fsum(powers.values())
    assert first["relative_power"] == pytest.approx(expected, rel=1e-3)


def test_a_pixel_lattice_order_table_of_a_wide_beam_has_the_plane_wave_envelope_powers():
    """``ORDERS`` with period 1 under a beam 150 pitches in radius: each order cell holds as many samples as the region has
    pixels (about 900 x 900), 22.5 million bins for 5 x 5 orders, more than one evaluation holds, so the table is taken one
    lattice period at a time. A uniform pattern on pixels of fill factor 0.5 sends order ``(p, q)`` of the pixel lattice the
    plane-wave share ``gamma_pq sinc^2(a alpha_pq / lambda) sinc^2(a beta_pq / lambda)``, normalized to the fill factor over the
    propagating orders (``a = pitch sqrt(fill)``); the beam's width moves it by about ``(a / w)^2``."""
    fill = 0.5
    model = lcos(1024, 1024, fill=str(fill))
    result = modulator_field(model, 0.0, "PHASE_RAD", [normal_beam(radius_mm=150 * LCOS_PITCH_MM)],
                             {"output": {"kind": "ORDERS", "period_px": [1, 1], "max_order": 2}})
    grid = result.scalars["order_grid"]
    assert grid["samples_per_order"][0] * grid["samples_per_order"][1] * 25 > 4194304
    aperture, step = LCOS_PITCH_MM * math.sqrt(fill), LAMBDA_MM / LCOS_PITCH_MM
    reach = int(1.0 / step) + 1
    share = {}
    for p in range(-reach, reach + 1):
        for q in range(-reach, reach + 1):
            alpha, beta = p * step, q * step
            if alpha * alpha + beta * beta < 1.0:
                share[(p, q)] = math.sqrt(1.0 - alpha * alpha - beta * beta) * (np.sinc(aperture * alpha / LAMBDA_MM) * np.sinc(aperture * beta / LAMBDA_MM)) ** 2
    total = math.fsum(share.values())
    for row in result.scalars["orders"]:
        assert row["relative_power"] == pytest.approx(fill * share[(row["p"], row["q"])] / total, rel=1e-4), row
    assert result.scalars["table_relative_power"] == pytest.approx(fill * math.fsum(share[(p, q)] for p in range(-2, 3) for q in range(-2, 3)) / total, rel=1e-4)


# ----------------------------------------------------------------------------------------------------------- LEVELS


def test_levels_through_linear_and_table_responses_equal_their_phase_pattern():
    rng = np.random.default_rng(574)
    levels = rng.integers(0, 256, size=(120, 160))
    table = rng.uniform(-np.pi, 3 * np.pi, size=256)
    stroke = 2 * np.pi
    responses = [{"kind": "LINEAR", "wavelength_nm": "532", "levels": 256, "stroke_rad": repr(stroke), "data_kind": "ASSUMED"}]
    table_responses = [{"kind": "TABLE", "wavelength_nm": "532", "phase_rad": [repr(float(t)) for t in table], "data_kind": "MEASURED"}]
    request = fourier(0.4, 81, complex_field=True)
    beam = normal_beam(radius_mm=0.15)
    for response, phases in ((responses, stroke * levels.astype(np.float64) / 256), (table_responses, table[levels])):
        through = modulator_field(lcos(160, 120, responses=response), levels, "LEVELS", [beam], request)
        direct = modulator_field(lcos(160, 120), phases, "PHASE_RAD", [beam], request)
        scale = float(np.max(direct.arrays["relative_irradiance_per_mm2"]))
        assert np.allclose(through.arrays["relative_irradiance_per_mm2"], direct.arrays["relative_irradiance_per_mm2"], rtol=0.0, atol=1e-12 * scale)
        assert np.allclose(through.arrays["field_a"], direct.arrays["field_a"], rtol=0.0, atol=1e-12 * math.sqrt(scale))
        assert through.scalars["response"]["kind"] in ("linear", "table") and through.scalars["response_digest"]


# ----------------------------------------------------------------------------------------------------------- micromirrors

S24, C24 = math.sin(math.radians(24.0)), math.cos(math.radians(24.0))
#: Incidence 24 deg from the normal in the plane across the tilt diagonal, travelling toward -X+Y (so the +12 deg mirrors,
#: whose normals lean toward +X-Y, send it back along the normal).
INCIDENT = np.array([-S24 / math.sqrt(2), S24 / math.sqrt(2), -C24])


def rodrigues(vector: np.ndarray, axis: np.ndarray, angle_deg: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    t = math.radians(angle_deg)
    return vector * math.cos(t) + np.cross(axis, vector) * math.sin(t) + axis * np.dot(axis, vector) * (1 - math.cos(t))


def reflected(direction: np.ndarray, normal: np.ndarray) -> np.ndarray:
    return direction - 2 * np.dot(direction, normal) * normal


Z = np.array([0.0, 0.0, 1.0])
DIAGONAL = np.array([1.0, 1.0, 0.0])
ON = reflected(INCIDENT, rodrigues(Z, DIAGONAL, 12.0))
OFF = reflected(INCIDENT, rodrigues(Z, DIAGONAL, -12.0))
FLAT = reflected(INCIDENT, Z)


def dmd_beam(radius_mm: float, power_w: float | None = 2e-3, upper_w: float | None = None) -> IncidentBeam:
    across = np.cross(INCIDENT, Z)
    return IncidentBeam(position_mm=(0.0, 0.0), direction=tuple(INCIDENT), radius_mm=(radius_mm, radius_mm), axis_x=tuple(across / np.linalg.norm(across)),
                        wavelength_nm=WAVELENGTH_NM, power_w=power_w, power_upper_w=upper_w)


def angle_from_normal_deg(direction) -> float:
    return math.degrees(math.acos(min(1.0, direction[2] / np.linalg.norm(direction))))


@pytest.mark.parametrize("state, expected", [(1, ON), (0, OFF)])
def test_all_on_and_all_off_mirrors_follow_the_law_of_reflection(state, expected):
    assert angle_from_normal_deg(ON) == pytest.approx(0.0, abs=1e-6)
    assert angle_from_normal_deg(OFF) == pytest.approx(48.0, abs=1e-9) and angle_from_normal_deg(FLAT) == pytest.approx(24.0, abs=1e-9)
    request = {"output": {"kind": "DIRECTIONS", "half_extent_sine": 0.34, "samples": 545}}
    result = modulator_field(dmd(), state, "BINARY", [dmd_beam(0.05)], request)
    assert "micromirror_interception" not in result.scalars["validity"]
    directions = result.scalars["beams"][0]["directions"]
    assert np.allclose(directions["on"], ON, atol=1e-12) and np.allclose(directions["off"], OFF, atol=1e-12)
    assert np.allclose(directions["specular"], FLAT, atol=1e-12)
    # the lattice orders lie at the specular direction plus m lambda / pitch; the brightest is the one nearest the reflection
    spacing = LAMBDA_MM / DMD_PITCH_MM
    nearest = [FLAT[i] + round((expected[i] - FLAT[i]) / spacing) * spacing for i in (0, 1)]
    density = result.arrays["relative_density"]
    row, column = np.unravel_index(np.argmax(density), density.shape)
    step = result.scalars["grid"]["step"]
    assert abs(result.arrays["alpha"][column] - nearest[0]) <= step[0] and abs(result.arrays["beta"][row] - nearest[1]) <= step[1]


def stripes() -> np.ndarray:
    on = (np.arange(1920) % 4) < 2
    return np.broadcast_to(on.astype(np.int8)[None, :], (1080, 1920)).copy()


def plane_wave_orders(fill: float, period: int = 4, *, tilted_faces: bool = False) -> dict[tuple[int, int], float]:
    """Order powers of the infinite striped array (``period`` columns, the first half on) under a plane wave, with
    per-state flux conservation: each state's mirrors alone send into the propagating orders the power they receive
    (``fill x`` their share of the columns), the two states add coherently, and the total over every propagating order is
    ``fill``. For comparison, ``tilted_faces`` weights each state by the cosine of incidence on its tilted mirrors."""
    aperture = DMD_PITCH_MM * math.sqrt(fill)
    step_x, step_y = LAMBDA_MM / (period * DMD_PITCH_MM), LAMBDA_MM / DMD_PITCH_MM
    p, q = np.meshgrid(np.arange(-int(2 / step_x) - 2, int(2 / step_x) + 3), np.arange(-int(2 / step_y) - 2, int(2 / step_y) + 3))
    alpha, beta = FLAT[0] + p * step_x, FLAT[1] + q * step_y
    g2 = 1.0 - alpha * alpha - beta * beta
    gamma = np.sqrt(np.maximum(g2, 0.0))
    on_columns = np.arange(period) < period // 2
    amplitudes = {}
    for state, direction, columns in ((1, ON, on_columns), (0, OFF, ~on_columns)):
        envelope = np.sinc(aperture * (alpha - direction[0]) / LAMBDA_MM) * np.sinc(aperture * (beta - direction[1]) / LAMBDA_MM)
        array = sum(np.exp(-2j * np.pi * p * j / period) for j in np.flatnonzero(columns)) / period
        c = envelope * array
        alone = float(np.sum(gamma * np.abs(c) ** 2))
        normal = rodrigues(Z, DIAGONAL, 12.0 if state else -12.0)
        weight = -float(INCIDENT @ normal) if tilted_faces else 1.0
        amplitudes[state] = c * math.sqrt(fill * columns.mean() * weight / alone)
    power = gamma * np.abs(amplitudes[1] + amplitudes[0]) ** 2
    power *= fill / float(np.sum(power))
    return {(int(a), int(b)): float(v) for a, b, v, g in zip(p.ravel(), q.ravel(), power.ravel(), g2.ravel()) if g > 0.0}


ORDERS_REQUEST = {"output": {"kind": "ORDERS", "period_px": [4, 1], "max_order": [20, 5]}}


def test_striped_mirrors_diffract_by_the_grating_equation_with_array_factor_times_envelope_powers():
    result = modulator_field(dmd(), stripes(), "BINARY", [dmd_beam(0.2)], ORDERS_REQUEST)
    reference = plane_wave_orders(DMD_FILL)
    rows = result.scalars["orders"]
    assert len(rows) == 41 * 11
    for row in rows:
        assert row["alpha"] == pytest.approx(FLAT[0] + row["p"] * LAMBDA_MM / (4 * DMD_PITCH_MM), abs=1e-12)
        assert row["beta"] == pytest.approx(FLAT[1] + row["q"] * LAMBDA_MM / DMD_PITCH_MM, abs=1e-12)
        expected = reference.get((row["p"], row["q"]), 0.0)
        if expected > 1e-2:
            assert row["relative_power"] == pytest.approx(expected, rel=1e-3), row
        elif expected > 1e-3:
            assert row["relative_power"] == pytest.approx(expected, rel=5e-3), row
        else:
            assert abs(row["relative_power"] - expected) < 1e-5, row
    strongest = max(rows, key=lambda r: r["relative_power"])
    assert (strongest["p"], strongest["q"]) == (16, -4)  # the order nearest the on mirrors' reflection (the normal)


def test_local_incidence_changes_two_strong_orders_even_at_the_same_total_power():
    """Change only the incident flux weights. This compares two assumptions about illumination."""
    plane = plane_wave_orders(DMD_FILL)
    tilted = plane_wave_orders(DMD_FILL, tilted_faces=True)
    assert len(plane) == len(tilted) == 2545
    assert math.fsum(plane.values()) == pytest.approx(DMD_FILL, abs=1e-12)
    assert math.fsum(tilted.values()) == pytest.approx(DMD_FILL, abs=1e-12)
    assert tilted[16, -4] / plane[16, -4] == pytest.approx(1.0946, abs=1e-4)
    assert tilted[-12, 3] / plane[-12, 3] == pytest.approx(0.9055, abs=1e-4)


def test_only_beams_lighting_both_mirror_states_share_the_interception_limit():
    half = np.zeros((1080, 1920), dtype=np.int8)
    half[:, :960] = 1
    beam = dmd_beam(0.04)
    left = replace(beam, position_mm=(-1.5, 0.0))
    right = replace(beam, position_mm=(1.5, 0.0))
    dark = replace(beam, power_w=0.0)
    output = {"output": {"kind": "DEVICE_PLANE"}}
    separate = modulator_field(dmd(), half, "BINARY", [left, dark, right], output)
    assert "micromirror_interception" not in separate.scalars["validity"]
    together = modulator_field(dmd(), half, "BINARY", [left, dark, beam, right], output)
    assert together.scalars["validity"]["micromirror_interception"]["beam_indices"] == [2]


@pytest.mark.parametrize("offset", [0.8, 0.9, 1.1])
def test_a_weak_tail_on_the_other_mirror_state_keeps_a_finite_flux_scale(offset):
    """In the opposite half the amplitude survives where its square can underflow. There the tail falls by about ``e^7``
    across a mirror: its aperture moments widen its pattern, so its state's flux factor moves from the smooth field's
    (about 1.23) by a few percent, to 1.20 and 1.29 (the tail on the off mirrors, and on the on ones)."""
    half = np.zeros((1080, 1920), dtype=np.int8)
    half[:, :960] = 1
    left, right = (replace(dmd_beam(0.04), position_mm=(x, 0.0)) for x in (-offset, offset))
    request = {"output": {"kind": "DIRECTIONS", "samples": 41, "half_extent_sine": 0.69}}
    result = modulator_field(dmd(), half, "BINARY", [left, right], request)
    assert result.scalars["validity"]["micromirror_interception"]["beam_indices"] == [0, 1]
    for beam in result.scalars["beams"]:
        assert beam["state_scale"]["on"] == 1.0
        assert 1.18 < beam["state_scale"]["off"] < 1.31
    # Compare with two uniform patterns at the same pixel coordinates. A zero-power beam keeps the same region.
    on = modulator_field(dmd(), 1, "BINARY", [left, replace(right, power_w=0.0)], request)
    off = modulator_field(dmd(), 0, "BINARY", [replace(left, power_w=0.0), right], request)
    expected = 0.5 * (on.arrays["relative_density"] + off.arrays["relative_density"])
    assert np.max(np.abs(result.arrays["relative_density"] - expected)) < 1e-12 * np.max(expected)


def test_each_mirror_state_sends_out_the_power_its_mirrors_receive():
    """A half-on / half-off array with the beam centred on the boundary: each state's mirrors receive half of the delivered
    light, and each state's cluster of lattice orders (the orders nearer its reflected direction) carries it, within the
    leakage the uniform patterns show across the same boundary (the off cluster leaves at 48 deg, the on one along the
    normal: an obliquity taken about the device normal alone would put cos 48 deg = 0.67 times the on cluster's power
    in it)."""

    half = np.zeros((1080, 1920), dtype=np.int8)
    half[:, :960] = 1  # (columns 0-959 lie at -X: on)
    request = {"output": {"kind": "ORDERS", "period_px": [1, 1], "max_order": 19}}  # (every propagating lattice order)

    def clusters(pattern) -> tuple[float, float, float]:
        result = modulator_field(dmd(), pattern, "BINARY", [dmd_beam(0.05)], request)
        on = off = 0.0
        for row in result.scalars["orders"]:
            nearer_on = (row["alpha"] - ON[0]) ** 2 + (row["beta"] - ON[1]) ** 2 < (row["alpha"] - OFF[0]) ** 2 + (row["beta"] - OFF[1]) ** 2
            on, off = (on + row["relative_power"], off) if nearer_on else (on, off + row["relative_power"])
        return on, off, result.scalars["table_relative_power"]

    on, off, table = clusters(half)
    all_on, all_off = clusters(1), clusters(0)
    assert table == pytest.approx(DMD_FILL, rel=1e-6) and all_on[2] == pytest.approx(DMD_FILL, rel=1e-6)  # (the quadrature: module docstring)
    leakage = max(all_on[1], all_off[0])  # (a uniform pattern's light in the other state's cluster: 0.005)
    assert leakage < 0.01
    assert abs(on - 0.5 * DMD_FILL) <= leakage and abs(off - 0.5 * DMD_FILL) <= leakage, (on, off)
    # the clusters of the split are the halves of the uniform patterns' (the light each state receives, each spread alike)
    assert on == pytest.approx(0.5 * (all_on[0] + all_off[0]), abs=1e-3) and off == pytest.approx(0.5 * (all_on[1] + all_off[1]), abs=1e-3)


def test_removing_the_reflectance_bounds_the_absolute_powers_and_keeps_the_relative_ones():
    stated = modulator_field(dmd("0.88"), stripes(), "BINARY", [dmd_beam(0.1)], ORDERS_REQUEST)
    unstated = modulator_field(dmd(None), stripes(), "BINARY", [dmd_beam(0.1)], ORDERS_REQUEST)
    unknown = modulator_field(dmd("0.88"), stripes(), "BINARY", [dmd_beam(0.1, power_w=None, upper_w=3e-3)], ORDERS_REQUEST)
    unavailable = modulator_field(dmd("0.88"), stripes(), "BINARY", [dmd_beam(0.1, power_w=None)], ORDERS_REQUEST)
    assert unavailable.scalars["normalization"]["absolute_state"] == "UNAVAILABLE"
    for result in (stated, unstated, unknown, unavailable):
        assert result.scalars["validity"]["micromirror_interception"] == {
            "beam_indices": [0], "power_basis": "DEVICE_PLANE", "tilted_area_weighted": False,
        }
        assert any("intercept" in item for item in result.scalars["assumptions"])
    on_array = stated.scalars["beams"][0]["power_on_array_fraction"]
    assert stated.scalars["normalization"]["absolute_state"] == "KNOWN"
    assert unstated.scalars["normalization"]["absolute_state"] == "BOUNDED"
    assert unstated.scalars["normalization"]["absolute_reasons"] == ["REFLECTANCE_NOT_STATED"]
    assert unknown.scalars["normalization"]["absolute_reasons"] == ["INCIDENT_POWER_UNKNOWN"]
    for a, b, c in zip(stated.scalars["orders"], unstated.scalars["orders"], unknown.scalars["orders"]):
        assert a["relative_power"] == b["relative_power"] == c["relative_power"]
        assert a["absolute_W"] == pytest.approx(a["relative_power"] * 2e-3 * on_array * 0.88, rel=1e-12, abs=1e-300)
        assert "absolute_W" not in b and b["absolute_upper_W"] == pytest.approx(b["relative_power"] * 2e-3 * on_array, rel=1e-12, abs=1e-300)
        assert "absolute_W" not in c and c["absolute_upper_W"] == pytest.approx(c["relative_power"] * 3e-3 * on_array * 0.88, rel=1e-12, abs=1e-300)


# ----------------------------------------------------------------------------------------------------------- collection


def test_an_aperture_on_an_order_collects_that_orders_power_and_follows_it():
    # a 0.1 mm beam (Rayleigh range 59 mm) and a plane 1 m away: the far field the projection of directions needs
    model, pattern, beam = lcos(1920, 1200), blaze(1920, 1200, "x", 1), normal_beam(radius_mm=0.1)
    orders = modulator_field(model, pattern, "PHASE_RAD", [beam], {"output": {"kind": "ORDERS", "period_px": [PERIOD, 1], "max_order": [2, 0]}})
    power = {o["p"]: o["relative_power"] for o in orders.scalars["orders"]}
    distance = 1000.0
    sine = LAMBDA_MM / (PERIOD * LCOS_PITCH_MM)
    for p in (1, -1, 0):
        centre = distance * math.tan(math.asin(p * sine))
        plane = CollectionPlane(origin_mm=(centre, 0.0, distance), normal=(0.0, 0.0, -1.0), u_axis=(1.0, 0.0, 0.0),
                                aperture=ApertureG(shape="circle", p1=4.0))
        collected = modulator_field(model, pattern, "PHASE_RAD", [beam], {"output": {"kind": "COLLECTION", "observation_id": "camera"}}, collection=plane)
        assert collected.scalars["collection"]["far_field"]["in_domain"] and collected.scalars["validity"]["collection_far_field"]
        assert collected.scalars["collection"]["relative_power"] == pytest.approx(power[p], rel=1e-3, abs=1e-6), (p, power[p])


def gaussian_disk_fraction(w_mm: float, radius_mm: float, offset_mm: float) -> float:
    """The fraction of a round Gaussian spot (1/e^2 radius ``w_mm``) through a disk of ``radius_mm`` whose centre lies
    ``offset_mm`` from the spot's: a midpoint sum."""
    t = (np.arange(1201) + 0.5) / 1201 * 2 * radius_mm - radius_mm
    x, y = np.meshgrid(t, t)
    inside = x * x + y * y <= radius_mm * radius_mm
    return float(np.sum(np.exp(-2 * ((x + offset_mm) ** 2 + y * y) / (w_mm * w_mm))[inside])) * 2 / (math.pi * w_mm * w_mm) * (t[1] - t[0]) ** 2


@pytest.mark.parametrize("waist_offset, distance, radius, offset", [
    (0.0, 0.42, 1.0, 0.0), (0.0, 1.0, 0.5, 1.0), (0.0, 3.0, 1.0, 0.0), (0.0, 7.0, 1.0, 0.0), (0.0, 7.0, 0.5, 1.0),
    (0.0, 10.0, 1.0, 0.0), (0.0, 10.0, 0.5, 1.0), (-1.0, 3.0, 1.0, 0.0), (1.0, 3.0, 1.0, 0.0), (-0.5, 30.0, 1.0, 0.5),
    (0.5, 30.0, 0.7, 0.0), (-2.0, 2.0, 1.0, 0.0)])
def test_the_collection_states_how_far_its_far_field_projection_may_be_from_gaussian_propagation(waist_offset, distance, radius, offset):
    """A uniform mirror (fill factor 1) returns the incident Gaussian beam; the light through a disk at distance ``L`` is
    that beam propagated (``q(L) = q + L``), here summed independently. The collection's projection of directions differs
    from it by no more than its stated bound (plus 1.5e-3, its bins' quadrature), and where it states the far field (the
    bound within 1 %) by at most 1 %; inside a Rayleigh range the bound is far above 1 % and the plane is out of its domain.
    ``waist_offset``, ``distance``: in Rayleigh ranges (the beam past its waist at the device: positive, diverging);
    ``radius``, ``offset``: in beam radii at the plane."""
    waist = 0.1
    z_r = math.pi * waist * waist / LAMBDA_MM
    q = complex(waist_offset * z_r, z_r)
    w_device = math.sqrt(LAMBDA_MM * abs(q) ** 2 / (math.pi * z_r))
    curvature = None if q.real == 0.0 else abs(q) ** 2 / q.real
    at_plane = q + distance * z_r
    w_plane = math.sqrt(LAMBDA_MM * abs(at_plane) ** 2 / (math.pi * at_plane.imag))
    beam = IncidentBeam(position_mm=(0.0, 0.0), direction=(0.0, 0.0, -1.0), radius_mm=(w_device, w_device), axis_x=(1.0, 0.0, 0.0),
                        curvature_radius_mm=(curvature, curvature), wavelength_nm=WAVELENGTH_NM, jones=(1.0 + 0.0j, 0.0j), power_w=1e-3)
    plane = CollectionPlane(origin_mm=(offset * w_plane, 0.0, distance * z_r), normal=(0.0, 0.0, -1.0), u_axis=(1.0, 0.0, 0.0),
                            aperture=ApertureG(shape="circle", p1=radius * w_plane))
    result = modulator_field(lcos(1000, 1000), 0.0, "PHASE_RAD", [beam], {"output": {"kind": "COLLECTION", "observation_id": "C"}}, collection=plane)
    collection = result.scalars["collection"]
    error = abs(collection["relative_power"] - gaussian_disk_fraction(w_plane, radius * w_plane, offset * w_plane))
    bound = collection["far_field"]["error_bound"]
    assert error <= bound + 1.5e-3, (error, bound)
    assert collection["far_field"]["in_domain"] == (bound <= 0.01)
    if collection["far_field"]["in_domain"]:
        assert error <= 0.01
    if distance <= 1.0:
        assert not collection["far_field"]["in_domain"] and collection["far_field"]["reason"] == "COLLECTION_NOT_FAR_FIELD" and bound > 0.3
