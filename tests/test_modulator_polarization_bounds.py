"""The interval a beam of unknown polarization states for each summed power, through a reflection matrix that couples the
polarizations (``results.modulator_field``, ``_polarization_extremes``): each output of a stated polarization takes its own
normalization ``kappa(J)``, so the interval must hold every stated polarization's value of every summed output (orders, the
table, a collection, a Fourier lens's grid), not only the hemisphere's, at pixel pitches down to two wavelengths."""

from __future__ import annotations

import hashlib
import io
import json
import math

import numpy as np
import pytest
from scipy.optimize import minimize

from os_optics._vendor.shared_contracts.design_catalog.modulator import ModulatorModelV1
from os_optics.optics.modulator import SubpixelFieldG
import os_optics.results.modulator_field as modulator_field_module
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


def assert_contains(model, pattern, content, pitch, request, incident=None, **options):
    incident = incident or {}
    unknown = summed(modulator_field(model, pattern, content, [beam(pitch, **incident, polarization_known=False)], request, **options))
    assert unknown and all(bounds is not None for _name, _value, bounds in unknown)
    reach = {name: [math.inf, -math.inf] for name, _value, _bounds in unknown}
    for j in polarizations():
        for name, value, _ in summed(modulator_field(model, pattern, content, [beam(pitch, **incident, jones=j)], request, **options)):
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


def matrix_device(levels: list[np.ndarray], pitch: str, pixels: tuple[int, int]) -> ModulatorModelV1:
    """A passive table stating each level's whole reflection matrix (to nine decimals)."""
    columns: dict[str, list[str]] = {key: [] for key in ("phase_rad", "amplitude", "orthogonal_amplitude", "orthogonal_phase_rad",
                                                         "coupling_ab_amplitude", "coupling_ab_phase_rad", "coupling_ba_amplitude",
                                                         "coupling_ba_phase_rad")}
    for m in levels:
        psi = float(np.angle(m[1, 1]))
        for key, value in (("amplitude", abs(m[0, 0])), ("phase_rad", np.angle(m[0, 0]) - psi), ("orthogonal_amplitude", abs(m[1, 1])),
                           ("orthogonal_phase_rad", psi), ("coupling_ab_amplitude", abs(m[0, 1])), ("coupling_ab_phase_rad", np.angle(m[0, 1])),
                           ("coupling_ba_amplitude", abs(m[1, 0])), ("coupling_ba_phase_rad", np.angle(m[1, 0]))):
            columns[key].append(f"{float(value):.9f}")
    table = {"kind": "TABLE", "wavelength_nm": "500", "data_kind": "ASSUMED", **columns}
    return ModulatorModelV1.model_validate({"mechanism": "LCOS_PHASE", "pixel_count": list(pixels), "pitch_mm": [pitch, pitch], "fill_factor": "1",
                                            "status": "DECLARED", "modulated_polarization_angle_deg": "0", "phase_responses": [table]})


def nearly_rank_one(eps: float | None = None):
    """The reviewer's case: each level's a output from the incident b nearly proportional to that from the incident a, ``ab = c aa
    + eps d`` with ``eps`` 6.7e-6, so the a output's propagating form has an eigenvalue ratio of 4.8e-10; a pitch of 0.52 um
    (about one wavelength) at 3.5 deg incidence. ``eps`` replaces the drawn one. Returns the device, pattern, incident beam and
    request (the draw is the reviewer's second, of seed 99)."""
    rng = np.random.default_rng(99)
    for _draw in range(2):
        pitch = str(rng.choice(["0.00052", "0.0006", "0.0008", "0.001"]))
        c = rng.uniform(0.2, 0.8) * np.exp(1j * rng.uniform(0.0, 6.3))
        drawn = 10.0 ** rng.uniform(-6.5, -4.0)
        parts = []
        for _level in range(4):
            a = rng.uniform(0.2, 0.6) * np.exp(1j * rng.uniform(0.0, 6.3))
            parts.append((a, rng.normal() + 1j * rng.normal(), 0.2 * np.exp(1j * rng.uniform(0.0, 6.3))))
        pattern = rng.integers(0, 4, (24, 32))
        theta = rng.uniform(0.0, 0.4)
    small = drawn if eps is None else eps
    levels = [np.array([[a, c * a + small * d], [ba, 0.4]]) for a, d, ba in parts]
    incident = {"direction": (math.sin(theta), 0.0, -math.cos(theta)), "axis_x": (math.cos(theta), 0.0, math.sin(theta)),
                "radius_mm": (10.0 * float(pitch),) * 2}
    request = {"output": {"kind": "ORDERS", "period_px": [32, 24], "max_order": [1, 1]}}
    return matrix_device(levels, pitch, (32, 24)), pattern, pitch, incident, request


def order_extremes(model, pattern, pitch, incident, request, index):
    """The least and the most of one summed output over the stated polarizations, by an optimizer from both ends' basins."""
    def value(x, sign):
        return sign * summed(modulator_field(model, pattern, "LEVELS", [beam(pitch, **incident, jones=jones(*x))], request))[index][1]
    least = minimize(value, (0.8, 1.0), args=(1.0,), method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-15}).fun
    most = -minimize(value, (0.8, 4.0), args=(-1.0,), method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-15}).fun
    return least, most


def test_a_nearly_rank_one_output_holds_every_stated_polarization():
    """An output whose two fields are nearly proportional (eigenvalue ratio 4.8e-10) still moves its normalization by about
    the square root of that ratio: taking it as constant let stated polarizations pass order (-1, 1)'s interval by 1.0e-6 of
    its scale. Every summed output holds the sweep, and the optimizer's extremes of order (-1, 1), which the interval meets."""
    model, pattern, pitch, incident, request = nearly_rank_one()
    unknown, _reach = assert_contains(model, pattern, "LEVELS", pitch, request, incident=incident)
    index = [name for name, _value, _bounds in unknown].index("order -1,1")
    lower, upper = unknown[index][2]
    least, most = order_extremes(model, pattern, pitch, incident, request, index)
    assert lower <= least * (1.0 + ROUNDING) and most <= upper * (1.0 + ROUNDING)
    assert least - lower <= 1e-7 * upper and upper - most <= 1e-7 * upper


def test_an_output_taken_as_one_field_is_widened_by_how_far_its_normalization_moves(monkeypatch):
    """Taken as one field (the rank floor raised past its ratio), the same output's constant normalization is widened by an
    explicit bound on ``|kappa - kappa_1| Q``: the interval still holds the optimizer's extremes, a few 1e-6 of its scale wider.
    Exactly proportional fields (``eps`` 0, nine-decimal levels) keep it tight."""
    model, pattern, pitch, incident, request = nearly_rank_one()
    names = [name for name, _value, _bounds in summed(modulator_field(model, pattern, "LEVELS", [beam(pitch, **incident, polarization_known=False)], request))]
    index = names.index("order -1,1")
    least, most = order_extremes(model, pattern, pitch, incident, request, index)
    monkeypatch.setattr(modulator_field_module, "KAPPA_RANK_FLOOR", 1e-6)
    unknown = summed(modulator_field(model, pattern, "LEVELS", [beam(pitch, **incident, polarization_known=False)], request))
    lower, upper = unknown[index][2]
    assert lower <= least and most <= upper and upper - lower <= (most - least) + 1e-5 * upper
    monkeypatch.undo()
    model, pattern, pitch, incident, request = nearly_rank_one(eps=0.0)
    widened, _reach = assert_contains(model, pattern, "LEVELS", pitch, request, incident=incident)
    monkeypatch.setattr(modulator_field_module._Residual, "bound", lambda self, q, delivered: 0.0)
    plain = summed(modulator_field(model, pattern, "LEVELS", [beam(pitch, **incident, polarization_known=False)], request))
    for (_name, _value, (lower, upper)), (_n, _v, (low, high)) in zip(widened, plain):
        assert low - lower <= 1e-9 * upper and upper - high <= 1e-9 * upper


def test_the_rank_floor_leaves_stated_and_uncoupled_beams_bit_identical(monkeypatch):
    """The floor and the widening touch only the interval of a coupled beam of unknown polarization: a stated polarization
    through the coupled matrix, and an unknown one through a matrix that does not couple, are the same to the bit."""
    model, pattern, pitch, incident, request = nearly_rank_one()
    uncoupled = matrix_device([np.array([[0.5 * np.exp(1j * g), 0.0], [0.0, 0.4]]) for g in range(4)], pitch, (32, 24))

    def runs():
        return [modulator_field(model, pattern, "LEVELS", [beam(pitch, **incident, jones=(0.6 + 0j, 0.8j))], request).scalars,
                modulator_field(uncoupled, pattern, "LEVELS", [beam(pitch, **incident, polarization_known=False)], request).scalars]

    before = runs()
    monkeypatch.setattr(modulator_field_module, "KAPPA_RANK_FLOOR", 1.0)
    assert runs() == before


def evanescent_null():
    """The reviewer's case: a passive two-level table on a checkerboard, ``ab`` 0.375 / 0.175 and every other element the same
    (``aa`` 0.55, ``ba`` 0.1, ``bb`` 0.3), pitch 0.3 um at 500 nm, normal incidence. The a output's fields from the incident a
    and b share their uniform part, so its propagating form is of rank one, and its null field (the checkerboard part, at
    ``J_null = (1, -2) / sqrt 5`` in a / b) is evanescent: the propagating integral puts it a little below zero. Returns the
    device, pattern, pitch, the beam's radius, ``J_null`` and its orthogonal partner (a / b components)."""
    levels = [np.array([[0.55, 0.375], [0.1, 0.3]]), np.array([[0.55, 0.175], [0.1, 0.3]])]
    rows, columns = np.mgrid[0:24, 0:32]
    pitch = "0.0003"
    null = np.array([1.0, -2.0]) / math.sqrt(5.0)
    return (matrix_device(levels, pitch, (32, 24)), ((rows + columns) % 2).astype(int), pitch, {"radius_mm": (6.0 * float(pitch),) * 2},
            null, np.array([2.0, 1.0]) / math.sqrt(5.0))


def beam_jones(j_ab) -> tuple[complex, complex]:
    """The beam's Jones vector ``(j_x, j_y)`` of a polarization stated along ``(a_t, b_t)`` at normal incidence (``a_t = x``,
    ``b_t = d x a_t = -y``)."""
    return complex(j_ab[0]), -complex(j_ab[1])


#: The a output's share of the incident power in its null field, ``<|0.55 j_a + ab j_b|^2>`` at ``J_null``: ``(0.1 * 2 /
#: sqrt 5)^2``. Near that field power conservation alone bounds the output's share of any summed power (``_Residual``).
NULL_POWER = 0.008


def test_an_evanescent_null_field_states_finite_intervals_that_hold_every_stated_polarization():
    """The a output's null field radiates nothing its propagating integral resolves (``d_0 <= 0``): its normalization has no
    finite bound near it, and the intervals were ``[0, inf]`` (``[0, nan]`` for an order without light). They are now finite
    and valid JSON, and hold every stated polarization of a dense sample, of a ring about the null field down to ``3e-3`` of it
    and of an optimizer's most of order (0, 0). Near the null field the share of an order is real (``1.5e-6`` of order (-1, -1)
    at ``1e-2`` from it, where the propagating integral is ``1e2`` times its error; the constant normalization's interval
    stopped at ``9.2e-9``): each interval exceeds the sampled range by at most the output's power in that field."""
    model, pattern, pitch, incident, null, partner = evanescent_null()
    for request in (ORDERS_2X2, {"output": {"kind": "DIRECTIONS", "half_extent_sine": 0.9, "samples": 33}}):
        result = modulator_field(model, pattern, "LEVELS", [beam(pitch, **incident, polarization_known=False)], request)
        json.dumps(result.scalars, allow_nan=False)
        unknown = summed(result)
        assert all(math.isfinite(b) for _name, _value, bounds in unknown for b in bounds)
        rng = np.random.default_rng(5)
        drawn = [rng.normal(size=2) + 1j * rng.normal(size=2) for _ in range(150)]
        ring = [math.cos(t) * null + math.sin(t) * complex(math.cos(p), math.sin(p)) * partner
                for t in np.geomspace(3e-3, 0.3, 6) for p in np.linspace(0.0, math.tau, 4, endpoint=False)]
        stated = [beam_jones(j / np.linalg.norm(j)) for j in drawn + ring] + polarizations()
        reach = {name: [math.inf, -math.inf] for name, _value, _bounds in unknown}
        for j in stated:
            for name, value, _ in summed(modulator_field(model, pattern, "LEVELS", [beam(pitch, **incident, jones=j)], request)):
                reach[name] = [min(reach[name][0], value), max(reach[name][1], value)]
        for name, _value, (lower, upper) in unknown:
            assert lower - ROUNDING * upper <= reach[name][0] and reach[name][1] <= upper * (1.0 + ROUNDING), (name, lower, upper, reach[name])
            assert reach[name][0] - lower <= 1.01 * NULL_POWER and upper - reach[name][1] <= 1.01 * NULL_POWER, (name, lower, upper, reach[name])
        if request is ORDERS_2X2:
            near = summed(modulator_field(model, pattern, "LEVELS", [beam(pitch, **incident, jones=beam_jones(math.cos(1e-2) * null + math.sin(1e-2) * partner))],
                                          request))
            index = [name for name, _value, _bounds in unknown].index("order -1,-1")
            assert near[index][1] > 1e-6  # (a constant normalization stated at most 9.2e-9 for it)
            zero = [name for name, _value, _bounds in unknown].index("order 0,0")
            _least, most = order_extremes(model, pattern, pitch, incident, request, zero)
            assert most <= unknown[zero][2][1] and unknown[zero][2][1] - most <= 1e-2 * most


ORDERS_2X2 = {"output": {"kind": "ORDERS", "period_px": [2, 2], "max_order": [1, 1]}}


def test_an_order_without_light_beside_an_evanescent_null_field_states_zero():
    """Orders out to three of a period of two pixels, most of them evanescent (no light: their forms are zero): ``0 * inf``
    gave ``[0, nan]``. Each such order states ``[0, 0]``, every interval is finite and the scalars are valid JSON."""
    model, pattern, pitch, incident, _null, _partner = evanescent_null()
    request = {"output": {"kind": "ORDERS", "period_px": [2, 2], "max_order": [3, 3]}}
    result = modulator_field(model, pattern, "LEVELS", [beam(pitch, **incident, polarization_known=False)], request)
    json.dumps(result.scalars, allow_nan=False)
    unknown = summed(result)
    dark = [bounds for _name, value, bounds in unknown if value == 0.0]
    assert dark and all(bounds == [0.0, 0.0] for bounds in dark)
    assert all(math.isfinite(b) for _name, _value, bounds in unknown for b in bounds)


def coupled_run(monkeypatch, *, pitch=0.0003, radius_pitches=6, response=None, **polarization):
    """The run path's ``MODULATOR_FIELD`` document of the evanescent null field's device (``evanescent_null``) on a checkerboard,
    the trace's beams narrowed to the requested radius with ``polarization`` (``polarization_known`` false, or a stated ``jones``)."""
    import test_modulator_field_light as light
    import os_optics.results.modulator_run as modulator_run
    from os_optics import EngineConfiguration, ValidationRequest
    from os_optics import builders
    from os_optics.contracts import EngineeringComponentSnapshot, JonesVector, ModulatorPattern, ModulatorTableResponse, Observation, Pose3D, ProjectSnapshot
    from os_optics.contracts.optics import CircularAperture

    count = (32, 24)
    if response is None:
        response = ModulatorTableResponse(wavelength_nm=500.0, phase_rad=(0.0, 0.0), amplitude=(0.55, 0.55), orthogonal_amplitude=(0.3, 0.3),
                                          orthogonal_phase_rad=(0.0, 0.0), coupling_ab_amplitude=(0.375, 0.175), coupling_ab_phase_rad=(0.0, 0.0),
                                          coupling_ba_amplitude=(0.1, 0.1), coupling_ba_phase_rad=(0.0, 0.0), data_kind="assumed")
    source = builders.laser("S", wavelength_nm=500.0, power_W=1.0, waist_radius_mm=0.5, position=(0.0, 0.0, 30.0), direction=(0.0, 0.0, -1.0),
                            up=(0.0, 1.0, 0.0), polarization=JonesVector.linear(45.0))
    surface = light.face(light.lcos(ModulatorPattern(content="levels", sha256=light.DIGEST), fill_factor=1.0, responses=(response,),
                                    pixel_count=count, pitch_mm=(pitch, pitch)))
    slm = EngineeringComponentSnapshot(instance_id="SLM", role="other_optical", pose=Pose3D(), surfaces=(surface,))
    plane = Observation(observation_id="D", pose=Pose3D(position_mm=(0.0, 0.0, 60.0)), aperture=CircularAperture(radius_mm=400.0), absorbing=True)
    request = ValidationRequest(project=ProjectSnapshot(name="coupled", components=(source, slm), observations=(plane,)),
                                configuration=EngineConfiguration(run_layout=False, run_control=False))
    rows, columns = np.mgrid[0:count[1], 0:count[0]]
    traced = modulator_run._beams

    def narrow(tracer, surf):  # the trace's beams at the specified radius and polarization
        return [IncidentBeam(position_mm=(0.0, 0.0), direction=(0.0, 0.0, -1.0), radius_mm=(radius_pitches * pitch,) * 2, axis_x=(1.0, 0.0, 0.0),
                             wavelength_nm=500.0, power_w=b.power_w, label=b.label, **polarization) for b in traced(tracer, surf)]

    monkeypatch.setattr(modulator_run, "_beams", narrow)
    run = light.as_run(request, {light.DIGEST: ((rows + columns) % 2).astype(np.int64)})
    return modulator_run.modulator_field_of_run(run, "SLM", ORDERS_2X2)


def normalization_check(document):
    (model,) = document.models
    return [check for check in model.validity if check.parameter == "normalization_unresolved_outputs"]


def test_the_run_path_states_the_evanescent_null_fields_intervals(monkeypatch):
    """The run path built a pydantic ``Interval`` from ``inf`` and raised (``Input should be a finite number``): it now states
    the finite interval, and an upper side the kernel could not make finite would be open (``None``), never a crash. The
    unresolved null field is a failed validity check, and the intervals, which hold, stay bounded."""
    import os_optics.results.modulator_run as modulator_run

    document = coupled_run(monkeypatch, polarization_known=False)
    intervals = {q.quantity_id: q.interval for q in document.quantities if q.interval is not None}
    assert intervals["table_relative_power"].upper is not None and math.isfinite(intervals["table_relative_power"].upper)
    assert intervals["table_relative_power"].upper <= intervals["delivered_relative_power"].upper * (1.0 + 1e-9)
    json.dumps(document.model_dump(mode="json"), allow_nan=False)
    (check,) = normalization_check(document)
    assert check.within is False and check.code == "MODULATOR_NORMALIZATION_UNRESOLVED" and check.observed >= 1.0
    states = {q.quantity_id: q.state.value for q in document.quantities}
    assert states["table_relative_power"] == "BOUNDED" and states["table_power_W"] == "BOUNDED"
    # (the last resort: a side that is not finite is open)
    assert modulator_run._side(math.inf) is None and modulator_run._side(math.nan) is None and modulator_run._side(0.25, 2.0) == 0.5


def test_the_run_path_states_a_stated_polarizations_unresolved_values_as_estimates(monkeypatch):
    """A stated polarization near the unresolved null field: the run states the failed check and its values that rest on the
    normalization as estimates out of the model's scope (the value kept, the reason named); the delivered fraction, which does
    not, stays known. The summary carries the kernel's records."""
    _model, _pattern, _pitch, _incident, null, partner = evanescent_null()
    document = coupled_run(monkeypatch, jones=beam_jones(math.cos(0.05) * null + math.sin(0.05) * partner))
    (check,) = normalization_check(document)
    assert check.within is False and check.code == "MODULATOR_NORMALIZATION_UNRESOLVED"
    quantities = {q.quantity_id: q for q in document.quantities}
    for name in ("table_relative_power", "table_power_W", "order_relative_powers"):
        assert quantities[name].state.value == "OUT_OF_MODEL_SCOPE" and quantities[name].reason == "MODULATOR_NORMALIZATION_UNRESOLVED", name
    assert quantities["table_relative_power"].value is not None
    assert quantities["delivered_relative_power"].state.value == "KNOWN"
    validity = document.model_dump(mode="json")["arrays"]["summary"]["validity"]
    assert validity["normalization_intervals_hold"] is False and validity["normalization_unresolved"]
    json.dumps(document.model_dump(mode="json"), allow_nan=False)


def test_a_residual_bound_is_finite_and_never_nan_however_its_null_field_radiates():
    """``_Residual.bound`` of a null field the propagating integral puts at zero (``spread`` infinite): power conservation keeps
    it finite, at most the output's power in its null field (times its relative-power factor) plus ``kappa_1 Q``, a summed
    form without light gives zero (never ``0 * inf``), and only an unset power factor leaves it infinite (never ``nan``)."""
    frame = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128)  # (u_0 = a, u_1 = b)
    residual = modulator_field_module._Residual(frame, 1.0, 1.0, 0.0, 0.0, 1.0, 0.02, 0.01, 0.0, 0.01, 0.02, math.inf)
    q = modulator_field_module._stokes(1e-9, 0.5, 1e-6)  # (Q(u_0) 1e-9, Q(u_1) 0.5)
    widen = residual.bound(q, 0.5)
    assert math.isfinite(widen) and widen <= 0.5 * (1.0 + 0.02 + 2 * 1e-2) + 0.5
    assert residual.bound(np.zeros(4), 0.5) == 0.0 and residual.bound(np.zeros(4), math.inf) == 0.0
    assert residual.bound(q, math.inf) == math.inf
    # (|rho| >= 1 of a resolved null field, |t_10| above sqrt(d_1 d_0), also leaves spread infinite: still finite)
    tilted = modulator_field_module._Residual(frame, 1.0, 1.0, 1e-12, 1e-5, 1.0, 0.02, 0.01, 0.0, 0.01, 0.02, math.inf)
    assert math.isfinite(tilted.bound(q, 0.5)) and tilted.bound(np.zeros(4), 0.5) == 0.0


def evanescent_checkerboard(columns: int = 32, rows: int = 24, *, pitch: str = "0.0003"):
    """The reviewer's passive checkerboard whose null field dominates near ``b``: ``aa`` 0.1 on every pixel, ``ab`` +/-0.6, ``ba``
    0.1, ``bb`` 0.3, pitch 0.3 um at 500 nm, normal incidence, a beam of six pitches. The a output's null field is the ``ab``
    checkerboard (``u_0`` about ``b``), evanescent but for the beam's tails, and the quadrature puts its propagating integral at
    ``d_0 = -1.5e-3 d_1`` (``-4.2e-5`` of its power): ``-d_0 / d_1`` is no ``1e-6``."""
    levels = [np.array([[0.1, 0.6], [0.1, 0.3]]), np.array([[0.1, -0.6], [0.1, 0.3]])]
    grid_rows, grid_columns = np.mgrid[0:rows, 0:columns]
    return matrix_device(levels, pitch, (columns, rows)), ((grid_rows + grid_columns) % 2).astype(int), pitch, {"radius_mm": (6.0 * float(pitch),) * 2}


@pytest.mark.parametrize("polarization", [{"jones": beam_jones((math.sin(-0.02), math.cos(-0.02)))},
                                            {"polarization_known": False}, {"jones": None}])
def test_a_positive_normalization_can_still_put_more_light_in_orders_than_the_device_delivers(monkeypatch, polarization):
    from os_optics.contracts import ModulatorTableResponse

    response = ModulatorTableResponse(wavelength_nm=500.0, phase_rad=(0.0, 0.0), amplitude=(0.1, 0.1),
                                      orthogonal_amplitude=(0.3, 0.3), coupling_ab_amplitude=(0.6, 0.6),
                                      coupling_ab_phase_rad=(0.0, 3.141592654), coupling_ba_amplitude=(0.1, 0.1),
                                      coupling_ba_phase_rad=(0.0, 0.0), data_kind="assumed")
    document = coupled_run(monkeypatch, pitch=0.00032, radius_pitches=8, response=response, **polarization)
    summary = document.arrays["summary"]
    assert summary["table_relative_power"] > 3 * summary["delivered_relative_power"]
    assert summary["validity"]["normalization_intervals_hold"] is False
    assert summary["validity"]["normalization_unresolved"][0]["cause"] == "OUTPUT_POWER_OUTSIDE_BUDGET"
    quantities = {q.quantity_id: q for q in document.quantities}
    for name in ("table_relative_power", "table_power_W", "order_relative_powers"):
        assert quantities[name].state.value == "OUT_OF_MODEL_SCOPE"
        assert quantities[name].reason == "MODULATOR_NORMALIZATION_UNRESOLVED"
    assert quantities["delivered_relative_power"].state.value == ("BOUNDED" if "polarization_known" in polarization else "KNOWN")
    json.dumps(document.model_dump(mode="json"), allow_nan=False)


@pytest.mark.parametrize("radius,weight", [(4, 1e-5), (4.2, 0.1)])
def test_a_weak_unresolved_beam_cannot_hide_an_impossible_order_interval(radius, weight):
    model, pattern, pitch, _ = evanescent_checkerboard(pitch="0.000283")
    bright = beam(pitch, radius_mm=(radius * float(pitch),) * 2, power_w=1.0, label="bright",
                  jones=beam_jones((math.sin(-0.02), math.cos(-0.02))))
    faint = beam(pitch, radius_mm=(5 * float(pitch),) * 2, power_w=weight, label="faint", polarization_known=False)
    for beams in ([bright, faint], [faint, bright]):
        summary = modulator_field(model, pattern, "LEVELS", beams, ORDERS_2X2).scalars
        assert summary["table_relative_power_bounds"][0] > summary["delivered_relative_power_bounds"][1]
        validity = summary["validity"]
        assert any(record.get("beam") == "faint" for record in validity["normalization_unresolved"])
        assert validity["normalization_intervals_hold"] is False
        assert validity["normalization_unresolved"][-1]["cause"] == "OUTPUT_POWER_OUTSIDE_BUDGET"


def test_an_unresolved_null_field_flags_the_stated_values_whose_error_it_estimates():
    """Where the a output's null field has a propagating integral at or below zero, the analysis says so
    (``validity.normalization_unresolved``, ``MODULATOR_NORMALIZATION_UNRESOLVED``). The intervals of the beam of unknown
    polarization stay finite and hold (``intervals_hold``). A stated polarization ``J`` is flagged with the estimate ``|d_0|
    |J . u_0|^2 / T(J)``, which decays slowly with the angle from ``u_0`` and has no cut-off: its table exceeds its own
    delivered fraction (which no passive device's orders exceed) by about that share of the table, at 0.2 rad (five times the
    old claimed cone) by 3.9 %. The stated value deflated by the estimate is within the interval."""
    model, pattern, pitch, incident = evanescent_checkerboard()
    unknown = modulator_field(model, pattern, "LEVELS", [beam(pitch, **incident, polarization_known=False)], ORDERS_2X2).scalars
    json.dumps(unknown, allow_nan=False)
    validity = unknown["validity"]
    assert validity["normalization_resolved"] is False and validity["normalization_reason"] == "MODULATOR_NORMALIZATION_UNRESOLVED"
    assert validity["normalization_intervals_hold"] is True
    null = [r for r in validity["normalization_unresolved"] if r["cause"] == "NULL_FIELD_NOT_PROPAGATING"]
    assert [r["output"] for r in null] == ["a"] and -2e-3 < null[0]["null_over_leading"] < -1e-3
    assert abs(complex(*null[0]["null_polarization"][1])) > 1.0 - 1e-9  # (u_0 is b)
    lower, upper = unknown["table_relative_power_bounds"]
    assert math.isfinite(lower) and math.isfinite(upper) and 0.0 <= lower <= upper <= 1.0
    checked = 0
    for t in (0.1, 0.2, 0.3, 0.5, 0.8, 1.2):
        for p in (0.0, math.pi):
            j_ab = (math.sin(t) * complex(math.cos(p), math.sin(p)), math.cos(t))
            stated = modulator_field(model, pattern, "LEVELS", [beam(pitch, **incident, jones=beam_jones(j_ab))], ORDERS_2X2).scalars
            records = stated["validity"]["normalization_unresolved"]
            assert stated["validity"]["normalization_intervals_hold"] is False
            (record,) = [r for r in records if r["cause"] == "NULL_FIELD_NOT_PROPAGATING"]
            estimate, value, delivered = record["stated_relative_error_estimate"], stated["table_relative_power"], stated["delivered_relative_power"]
            assert abs(record["null_share"] - math.cos(t) ** 2) < 1e-9
            assert value / (1.0 + estimate) <= upper * (1.0 + 1e-9), (t, p, value, estimate, upper)
            excess = (value - delivered) / value  # (above the delivered fraction: not a power)
            assert excess > 0.0
            if excess > 1e-4:
                assert 0.5 * excess <= estimate <= 2.0 * excess, (t, p, excess, estimate)
                checked += 1
    assert checked >= 10
    # (along b itself the a output is the null field: its propagating integral is negative, its values no power)
    along_b = modulator_field(model, pattern, "LEVELS", [beam(pitch, **incident, jones=beam_jones((0.0, 1.0)))], ORDERS_2X2).scalars
    causes = {r["cause"]: r for r in along_b["validity"]["normalization_unresolved"]}
    assert causes["FIELD_NOT_PROPAGATING"]["field"] == "field_a" and causes["FIELD_NOT_PROPAGATING"]["propagating_over_power"] < 0.0
    assert causes["NULL_FIELD_NOT_PROPAGATING"]["stated_relative_error_estimate"] is None
    # (along a the null field carries none of the light: flagged, with an estimate of rounding)
    along_a = modulator_field(model, pattern, "LEVELS", [beam(pitch, **incident, jones=beam_jones((1.0, 0.0)))], ORDERS_2X2).scalars
    assert along_a["validity"]["normalization_unresolved"][0]["stated_relative_error_estimate"] < 1e-12


def test_a_resolved_normalization_states_no_flag():
    """Ordinary cases carry no ``normalization_*`` entry: the coupled matrix at one and two wavelengths' pitch (stated and
    unknown), the nearly rank-one output, an uncoupled matrix and the ideal element."""
    def flagged(scalars):
        return any(key.startswith("normalization") for key in scalars["validity"])

    for pitch in ("0.001", "0.0005"):
        for incident in ({}, {"polarization_known": False}, {"jones": (0.6 + 0j, 0.8j)}, {"jones": None}):
            assert not flagged(modulator_field(device(pitch), shown(), "LEVELS", [beam(pitch, **incident)], ORDERS).scalars)
    model, pattern, pitch, incident, request = nearly_rank_one()
    for extra in ({"polarization_known": False}, {"jones": (0.6 + 0j, 0.8j)}):
        assert not flagged(modulator_field(model, pattern, "LEVELS", [beam(pitch, **incident, **extra)], request).scalars)
    uncoupled = matrix_device([np.array([[0.5 * np.exp(1j * g), 0.0], [0.0, 0.4]]) for g in range(4)], pitch, (32, 24))
    assert not flagged(modulator_field(uncoupled, pattern, "LEVELS", [beam(pitch, **incident, polarization_known=False)], request).scalars)
    ideal = ModulatorModelV1.model_validate({"mechanism": "LCOS_PHASE", "pixel_count": [32, 24], "pitch_mm": ["0.001", "0.001"], "fill_factor": "1",
                                             "status": "DECLARED", "modulated_polarization_angle_deg": "0"})
    blaze = (np.arange(32)[None, :] % 4) * (math.pi / 2) * np.ones((24, 1))
    assert not flagged(modulator_field(ideal, blaze, "PHASE_RAD", [beam("0.001")], ORDERS).scalars)


def oblique_blaze():
    """The reviewer's case: a passive ten-level blaze along x at a wavelength's pitch (0.5 um at 500 nm), lit at 65.5 deg
    (``s_0 = 0.91``) over 16 pitches. The pixel envelope is centred on the specular direction, far from the normal, so the
    lattice replica near the normal carries almost nothing and the a output's null field is nearly evanescent although the
    pitch is not below the wavelength."""
    levels = [np.array([[0.1, 0.6 * np.exp(2j * math.pi * g / 10)], [0.1, 0.3]]) for g in range(10)]
    pitch = "0.0005"
    _rows, columns = np.mgrid[0:64, 0:96]
    s0 = 0.91
    incident = {"direction": (s0, 0.0, -math.sqrt(1.0 - s0 * s0)), "axis_x": (0.0, 1.0, 0.0), "radius_mm": (16.0 * float(pitch),) * 2}
    request = {"output": {"kind": "ORDERS", "period_px": [10, 1], "max_order": [24, 1]}}
    return matrix_device(levels, pitch, (96, 64)), (columns % 10).astype(int), pitch, incident, request


def test_an_oblique_blaze_at_a_wavelengths_pitch_flags_its_stated_polarizations(monkeypatch):
    """At oblique incidence a pitch of a wavelength does not keep every field propagating: the quadrature's floor
    (``_propagating_floor``) is below ``NORMALIZATION_FORMS_FLOOR``, the stated polarizations' forms are computed and their
    a output's null field is flagged, as for the beam of unknown polarization (a stated table there exceeds the delivered
    fraction, which no passive device's orders do)."""
    floors = []
    original = modulator_field_module._propagating_floor

    def spy(*args):
        floors.append(original(*args))
        return floors[-1]

    monkeypatch.setattr(modulator_field_module, "_propagating_floor", spy)
    model, pattern, pitch, incident, request = oblique_blaze()
    unknown = modulator_field(model, pattern, "LEVELS", [beam(pitch, **incident, polarization_known=False)], request).scalars
    assert "a" in [r.get("output") for r in unknown["validity"]["normalization_unresolved"] if r["cause"] == "NULL_FIELD_NOT_PROPAGATING"]
    for polarization in ((0.3 + 0j, 0.95 + 0j), (0.6 + 0j, 0.8j)):
        stated = modulator_field(model, pattern, "LEVELS", [beam(pitch, **incident, jones=polarization)], request).scalars
        records = stated["validity"]["normalization_unresolved"]
        (record,) = [r for r in records if r["cause"] == "NULL_FIELD_NOT_PROPAGATING"]
        assert record["output"] == "a" and record["null_over_leading"] < 0.0 and stated["validity"]["normalization_intervals_hold"] is False
        assert stated["table_relative_power"] > stated["delivered_relative_power"]  # (not a power: hence the flag)
    assert len(floors) == 2 and all(floor < modulator_field_module.NORMALIZATION_FORMS_FLOOR for floor in floors)


def test_a_stated_polarization_skips_the_forms_only_where_every_field_provably_propagates(monkeypatch):
    """Far above the wavelength (4 um at 500 nm, normal and oblique incidence) the floor is near the delivered share, so a
    stated polarization computes no forms (``_ratio``), while a beam of unknown polarization always does; at the reviewer's
    oblique blaze it does compute them."""
    calls = []
    original = modulator_field_module._ratio

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(modulator_field_module, "_ratio", counting)
    for s0 in (0.0, 0.6):
        incident = {"direction": (s0, 0.0, -math.sqrt(1.0 - s0 * s0)), "axis_x": (0.0, 1.0, 0.0)}
        calls.clear()
        modulator_field(device("0.004"), shown(), "LEVELS", [beam("0.004", **incident, jones=(0.6 + 0j, 0.8j))], ORDERS)
        assert calls == []
        modulator_field(device("0.004"), shown(), "LEVELS", [beam("0.004", **incident, polarization_known=False)], ORDERS)
        assert len(calls) == 2
    model, pattern, pitch, incident, request = oblique_blaze()
    calls.clear()
    modulator_field(model, pattern, "LEVELS", [beam(pitch, **incident, jones=(0.6 + 0j, 0.8j))], request)
    assert len(calls) == 2


@pytest.mark.parametrize("pitch,s0,fill,oversampling", [("0.0004", 0.0, "1", 1), ("0.0005", 0.5, "0.7", 1), ("0.0005", 0.91, "1", 1),
                                                        ("0.002", 0.91, "0.7", 1), ("0.004", 0.3, "0.8", 2), ("0.001", 0.0, "0.8", 2),
                                                        ("0.008", 0.91, "0.8", 3)])
def test_the_quadrature_floor_bounds_every_fields_propagating_share(monkeypatch, pitch, s0, fill, oversampling):
    """``_propagating_floor`` is a lower bound of what the quadrature computes for any field over its power: random fields,
    plane waves across the order cell (each near one phase of the weights' series) and alternating ones, on the pixel
    lattice and on sub-pixel samples, never fall below it."""
    captured = []
    original = modulator_field_module._propagating_floor

    def spy(*args):
        captured.append((args, original(*args)))
        return captured[-1][1]

    monkeypatch.setattr(modulator_field_module, "_propagating_floor", spy)
    rng = np.random.default_rng(11)
    columns, rows = 10, 8
    incident = {"direction": (s0, 0.0, -math.sqrt(1.0 - s0 * s0)), "axis_x": (0.0, 1.0, 0.0), "radius_mm": (6.0 * float(pitch),) * 2,
                "jones": (0.6 + 0j, 0.8j)}
    if oversampling == 1:
        levels = [np.array([[0.1, 0.6 * np.exp(0.5j * math.pi * g)], [0.1, 0.3]]) for g in range(4)]
        document = matrix_device(levels, pitch, (columns, rows)).model_dump()
        document["fill_factor"] = fill
        modulator_field(ModulatorModelV1.model_validate(document), rng.integers(0, 4, (rows, columns)), "LEVELS", [beam(pitch, **incident)], ORDERS)
    else:
        s = oversampling
        values = np.array([[0.6, 0.4], [0.2, 0.5]])[None, None] * np.exp(1j * rng.uniform(0.0, math.tau, (rows * s, columns * s, 2, 2)))
        buffer = io.BytesIO()
        np.save(buffer, values, allow_pickle=False)
        field = SubpixelFieldG(500.0, (s, s), hashlib.sha256(buffer.getvalue()).hexdigest(), "assumed", values=values)
        model = ModulatorModelV1.model_validate({"mechanism": "LCOS_PHASE", "pixel_count": [columns, rows], "pitch_mm": [pitch, pitch],
                                                 "fill_factor": fill, "status": "DECLARED", "modulated_polarization_angle_deg": "0"})
        modulator_field(model, 0.0, "PHASE_RAD", [beam(pitch, **incident)], ORDERS, subpixel_fields=(field,))
    ((centre, dev, aperture, wavelength, k, sub), floor), = captured
    s = 1 if sub is None else oversampling
    grid_y, grid_x = np.mgrid[0:rows * s, 0:columns * s]
    fields = [rng.normal(size=grid_x.shape) + 1j * rng.normal(size=grid_x.shape) for _ in range(8)]
    for theta in rng.uniform(0.0, math.tau, (24, 2)):
        wave = np.exp(1j * (theta[0] * (grid_y // s) + theta[1] * (grid_x // s)))
        within = np.exp(1j * rng.uniform(0.0, math.tau, (s, s)))[grid_y % s, grid_x % s]
        fields += [wave * within, wave * within * (1 - 2 * ((grid_x + grid_y) % 2))]
    for h in fields:
        share = modulator_field_module._field_total(h, centre, dev, aperture, wavelength, k, sub) / (float(np.sum(np.abs(h) ** 2)) * aperture[0] * aperture[1])
        assert share >= floor - 1e-12, (share, floor)
