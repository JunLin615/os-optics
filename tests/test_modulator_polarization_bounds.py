"""The interval a beam of unknown polarization states for each summed power, through a reflection matrix that couples the
polarizations (``results.modulator_field``, ``_polarization_extremes``): each output of a stated polarization takes its own
normalization ``kappa(J)``, so the interval must hold every stated polarization's value of every summed output (orders, the
table, a collection, a Fourier lens's grid), not only the hemisphere's, at pixel pitches down to two wavelengths."""

from __future__ import annotations

import hashlib
import io
import math

import numpy as np
import pytest
from scipy.optimize import minimize

from os_optics._vendor.shared_contracts.design_catalog.modulator import ModulatorModelV1
from os_optics.optics.modulator import SubpixelFieldG
from os_optics.results.modulator_field import CollectionPlane, IncidentBeam, modulator_field
from os_optics.scene.model import ApertureG

#: How far a stated value may stand outside the interval: rounding only.
ROUNDING = 1e-12

#: A passive table whose matrix couples the polarizations, its a-a element strongly patterned (the reviewer's case).
COUPLED = {"amplitude": ["0.6"] * 4, "orthogonal_amplitude": ["0.5"] * 4, "coupling_ab_amplitude": ["0.5"] * 4,
           "coupling_ab_phase_rad": ["0", "0", "0", "3.14159"], "coupling_ba_amplitude": ["0.2"] * 4,
           "coupling_ba_phase_rad": ["0", "1", "2", "3"]}
ORDERS = {"output": {"kind": "ORDERS", "period_px": [2, 1], "max_order": [1, 0]}}


def device(pitch: str) -> ModulatorModelV1:
    table = {"kind": "TABLE", "wavelength_nm": "500", "phase_rad": ["0", "3.14159", "1.0", "2.0"], "data_kind": "ASSUMED", **COUPLED}
    return ModulatorModelV1.model_validate({"mechanism": "LCOS_PHASE", "pixel_count": [64, 48], "pitch_mm": [pitch, pitch], "fill_factor": "1",
                                            "status": "DECLARED", "modulated_polarization_angle_deg": "0", "phase_responses": [table]})


def shown() -> np.ndarray:
    rng = np.random.default_rng(1)
    levels = (np.arange(64)[None, :] % 2) * np.ones((48, 1), int) + 2 * (rng.random((48, 64)) < 0.3)  # (period 2 along x)
    return np.minimum(levels, 3)


def beam(pitch: str, **extra) -> IncidentBeam:
    radius = 12.0 * float(pitch)
    values = {"position_mm": (0.0, 0.0), "direction": (0.0, 0.0, -1.0), "radius_mm": (radius, radius), "axis_x": (1.0, 0.0, 0.0),
              "wavelength_nm": 500.0, "jones": (1.0 + 0.0j, 0.0j)}
    values.update(extra)
    return IncidentBeam(**values)


def jones(theta: float, phi: float) -> tuple[complex, complex]:
    return complex(math.cos(theta)), math.sin(theta) * complex(math.cos(phi), math.sin(phi))


def polarizations() -> list[tuple[complex, complex]]:
    """A sweep of the Poincare sphere and some random polarizations."""
    swept = [jones(theta, phi) for theta in np.linspace(0.0, 0.5 * math.pi, 7) for phi in np.linspace(0.0, math.tau, 8, endpoint=False)]
    rng = np.random.default_rng(3)
    for _ in range(12):
        j = rng.normal(size=2) + 1j * rng.normal(size=2)
        j /= np.linalg.norm(j)
        swept.append((complex(j[0]), complex(j[1])))
    return swept


def summed(result) -> list[tuple[str, float, list[float] | None]]:
    """Every summed relative power of a result with its interval (``None`` for a stated polarization)."""
    scalars = result.scalars
    out = []
    for row in scalars.get("orders", ()):
        out.append((f"order {row['p']},{row['q']}", row["relative_power"], row.get("relative_power_bounds")))
    if "table_relative_power" in scalars:
        out.append(("table", scalars["table_relative_power"], scalars.get("table_relative_power_bounds")))
    if "grid_relative_power" in scalars:
        out.append(("grid", scalars["grid_relative_power"], scalars.get("grid_relative_power_bounds")))
    if "collection" in scalars:
        out.append(("collection", scalars["collection"]["relative_power"], scalars["collection"].get("relative_power_bounds")))
    return out


def assert_contains(model, pattern, content, pitch, request, **options):
    unknown = summed(modulator_field(model, pattern, content, [beam(pitch, polarization_known=False)], request, **options))
    assert unknown and all(bounds is not None for _name, _value, bounds in unknown)
    reach = {name: [math.inf, -math.inf] for name, _value, _bounds in unknown}
    for j in polarizations():
        for name, value, _ in summed(modulator_field(model, pattern, content, [beam(pitch, jones=j)], request, **options)):
            reach[name] = [min(reach[name][0], value), max(reach[name][1], value)]
    for name, _value, (lower, upper) in unknown:
        assert lower - ROUNDING * upper <= reach[name][0] and reach[name][1] <= upper * (1.0 + ROUNDING), (name, lower, upper, reach[name])
    return unknown, reach


@pytest.mark.parametrize("pitch", ["0.001", "0.002"])
def test_every_order_of_a_coupling_matrix_holds_every_stated_polarization(pitch):
    """At 1 um and 2 um pitch (2 and 4 wavelengths) each output's normalization moves with the polarization (by up to 17 %
    at 1 um): every order, and the table, of every stated polarization lies in the unknown beam's interval, which is tight."""
    model = device(pitch)
    unknown, reach = assert_contains(model, shown(), "LEVELS", pitch, ORDERS)
    for name, _value, (lower, upper) in unknown:  # (the sweep is coarse: the interval holds it and is no wider than its reach allows)
        assert upper - lower <= 1.02 * (reach[name][1] - reach[name][0]), name


def test_the_interval_of_an_order_is_its_exact_range_over_the_polarizations():
    """The bound is the exact extremes of the stated values to within ``POLARIZATION_BOUND_RTOL``: an optimizer over the
    Poincare sphere reaches both ends of order -1's interval and never passes them."""
    pitch, model, levels = "0.001", device("0.001"), shown()
    (lower, upper) = modulator_field(model, levels, "LEVELS", [beam(pitch, polarization_known=False)], ORDERS).scalars["orders"][0]["relative_power_bounds"]

    def order(x, sign):
        return sign * modulator_field(model, levels, "LEVELS", [beam(pitch, jones=jones(*x))], ORDERS).scalars["orders"][0]["relative_power"]

    least = minimize(order, (0.3, 3.0), args=(1.0,), method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-14}).fun
    most = -minimize(order, (1.2, 2.3), args=(-1.0,), method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-14}).fun
    assert lower <= least * (1.0 + ROUNDING) and most <= upper * (1.0 + ROUNDING)
    assert least - lower <= 1e-7 * upper and upper - most <= 1e-7 * upper


def test_a_collection_and_a_fourier_lens_hold_every_stated_polarization():
    plane = CollectionPlane((0.08, 0.0, 10.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0), ApertureG(shape="circle", p1=4.0))
    assert_contains(device("0.001"), shown(), "LEVELS", "0.001", {"output": {"kind": "COLLECTION", "observation_id": "D"}}, collection=plane)
    lens = {"output": {"kind": "FOURIER_LENS", "focal_length_mm": 1.0, "half_extent_mm": [0.2, 0.1], "samples": [161, 81]}}
    assert_contains(device("0.001"), shown(), "LEVELS", "0.001", lens)


def test_a_coupled_sub_pixel_field_holds_every_stated_polarization():
    """A field stated finer than one pixel as whole matrices that couple the polarizations: every order holds too."""
    rng = np.random.default_rng(7)
    rows, columns = 48 * 2, 64 * 2
    phase = rng.uniform(0.0, math.tau, (rows, columns, 2, 2))
    magnitude = np.array([[0.6, 0.4], [0.2, 0.5]])
    values = magnitude[None, None] * np.exp(1j * phase)
    buffer = io.BytesIO()
    np.save(buffer, values, allow_pickle=False)
    field = SubpixelFieldG(500.0, (2, 2), hashlib.sha256(buffer.getvalue()).hexdigest(), "assumed", values=values)
    model = ModulatorModelV1.model_validate({"mechanism": "LCOS_PHASE", "pixel_count": [64, 48], "pitch_mm": ["0.001", "0.001"], "fill_factor": "1",
                                             "status": "DECLARED", "modulated_polarization_angle_deg": "0"})
    assert_contains(model, 0.0, "PHASE_RAD", "0.001", ORDERS, subpixel_fields=(field,))


def test_the_estimate_of_an_unknown_polarization_is_the_mean_of_its_two_incident_axes():
    """The bounds changed, not the values: the estimate is the mean of the beam all along a_t and all along b_t, each as a
    stated polarization computes it."""
    pitch, model, levels = "0.001", device("0.001"), shown()
    unknown = summed(modulator_field(model, levels, "LEVELS", [beam(pitch, polarization_known=False)], ORDERS))
    along_a = summed(modulator_field(model, levels, "LEVELS", [beam(pitch, jones=(1.0 + 0j, 0j))], ORDERS))
    along_b = summed(modulator_field(model, levels, "LEVELS", [beam(pitch, jones=(0j, 1.0 + 0j))], ORDERS))
    for (_n, value, _b), (_na, a, _ba), (_nb, b, _bb) in zip(unknown, along_a, along_b):
        assert value == pytest.approx(0.5 * (a + b), rel=1e-12)
