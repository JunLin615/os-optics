"""A strongly curved beam's aperture moments (``MODULATOR_FIELD``, module docstring, step 2) can stop at degree 4 short of their
tolerance; the result says so (``validity.aperture_moments_unresolved``, reason ``MODULATOR_APERTURE_MOMENTS_UNRESOLVED``), and
the values stay within the bound it states. Checked against references computed here with numpy alone, never with the kernel's
helpers.

A round Gaussian beam at normal incidence, both axes curved, has a separable field ``g(x) g(y)``, ``g(x) = exp(zeta x^2)``.

- The omitted share: each pixel's field projected on the Legendre polynomials orthonormal over its aperture, by 32 Gauss nodes per
  axis, the power of the moments above total degree 4 as a share of the power on the apertures.
- The orders: the far field of the region's apertures, each integrated by 64 Gauss nodes per axis (``F(alpha) = sum_n int
  g(x) exp(-i k alpha x) dx`` over pixel ``n``'s aperture), ``gamma |F(alpha) F(beta)|^2`` integrated over each order cell by
  composite Gauss quadrature (32 panels of 8 nodes per axis), normalized to the power on the apertures over every propagating
  cell, as a fraction of the pixel-sampled power.

The analytic reference of ``tests/test_modulator_aperture.py`` gives each order its lattice copy's whole power; under a beam this
curved the copies overlap the neighbouring cells (the curvature spreads each over a sixth of the order spacing at ``k a w / R =
2``), so it is not used here.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from os_optics import EngineConfiguration, ValidationRequest
from os_optics import builders as B
from os_optics._vendor.shared_contracts.design_catalog.modulator import ModulatorModelV1
from os_optics.contracts import EngineeringComponentSnapshot, JonesVector, ModulatorPattern, Observation, Pose3D, ProjectSnapshot
from os_optics.contracts.optics import CircularAperture, ModulatorInteraction
from os_optics.results.modulator_field import IncidentBeam, modulator_field

WAVELENGTH_NM = 532.0
LAMBDA_MM = WAVELENGTH_NM * 1e-6
K = 2.0 * math.pi / LAMBDA_MM
PITCH, FILL = 0.004, 0.9
APERTURE = PITCH * math.sqrt(FILL)
WIDTH = 8 * PITCH
ORDERS = {"roi_beam_radii": 5.0, "output": {"kind": "ORDERS", "period_px": [1, 1], "max_order": 3}}


def lcos(count: int = 101, *, fill: float = FILL) -> ModulatorModelV1:
    return ModulatorModelV1.model_validate({"mechanism": "LCOS_PHASE", "pixel_count": [count, count], "pitch_mm": [str(PITCH)] * 2,
                                            "fill_factor": str(fill), "modulated_polarization_angle_deg": "0", "status": "DECLARED"})


def curvature(phase_across: float) -> float | None:
    """The wavefront radius whose phase changes by ``k a w / R = phase_across`` across a pixel at the beam's radius."""

    return None if phase_across == 0.0 else K * APERTURE * WIDTH / phase_across


def beam(phase_across: float) -> IncidentBeam:
    radius = curvature(phase_across)
    return IncidentBeam(position_mm=(0.0, 0.0), direction=(0.0, 0.0, -1.0), radius_mm=(WIDTH, WIDTH), axis_x=(1.0, 0.0, 0.0),
                        wavelength_nm=WAVELENGTH_NM, curvature_radius_mm=(radius, radius), jones=(1.0, 0.0), power_w=1e-3)


def zeta(phase_across: float) -> complex:
    radius = curvature(phase_across)
    return -1.0 / (WIDTH * WIDTH) + (0.0 if radius is None else 1j * K / (2.0 * radius))


def centres_of(result) -> np.ndarray:
    roi = result.scalars["roi"]
    assert roi["columns"] == roi["rows"] and roi["x_mm"] == roi["y_mm"][::-1]  # (rows run from +y: a centred square region)
    return np.linspace(roi["x_mm"][0], roi["x_mm"][1], roi["columns"])


def omitted_share(z: complex, centres: np.ndarray, degree: int = 4, nodes: int = 32) -> float:
    """The share of the power on the apertures that the moments above total ``degree`` carry (module docstring)."""

    x, w = np.polynomial.legendre.leggauss(nodes)
    mean = 0.5 * w
    g = np.exp(z * (centres[:, None] + 0.5 * APERTURE * x[None, :]) ** 2)
    polynomials = [math.sqrt(2 * m + 1) * np.polynomial.legendre.legval(x, [0.0] * m + [1.0]) for m in range(nodes)]
    per_axis = np.array([np.sum(np.abs(g @ (mean * p)) ** 2) for p in polynomials])  # (summed over the pixels of one axis)
    total = float(np.sum(np.abs(g) ** 2 @ mean)) ** 2
    held = math.fsum(per_axis[mx] * per_axis[my] for mx in range(degree + 1) for my in range(degree + 1 - mx))
    return (total - held) / total


def cell_nodes(p: int, step: float, panels: int = 32, per: int = 8) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(per)
    h = step / panels
    middles = (p - 0.5) * step + (np.arange(panels) + 0.5) * h
    return (middles[:, None] + 0.5 * h * x[None, :]).ravel(), np.tile(0.5 * h * w, panels)


def brute_orders(z: complex, centres: np.ndarray, max_order: int = 3, *, aperture: float = APERTURE) -> dict[tuple[int, int], float]:
    """Each order cell's relative power from the apertures integrated by brute force (module docstring)."""

    x, w = np.polynomial.legendre.leggauss(64)
    points = (centres[:, None] + 0.5 * aperture * x[None, :]).ravel()
    samples = (np.exp(z * (centres[:, None] + 0.5 * aperture * x[None, :]) ** 2) * (0.5 * aperture * w)[None, :]).ravel()
    on_apertures = float(np.sum(np.abs(np.exp(z * (centres[:, None] + 0.5 * aperture * x[None, :]) ** 2)) ** 2 @ (0.5 * aperture * w))) ** 2
    on_array = float(np.sum(np.abs(np.exp(z * centres * centres)) ** 2) * PITCH) ** 2
    step = LAMBDA_MM / PITCH
    reach = int(1.0 / step) + 1
    cells = [cell_nodes(p, step) for p in range(-reach, reach + 1)]
    alpha = np.concatenate([c[0] for c in cells])
    weights = np.concatenate([c[1] for c in cells])
    far = np.concatenate([np.exp(-1j * K * np.outer(alpha[s:s + 512], points)) @ samples for s in range(0, alpha.size, 512)])
    irradiance = (far * np.conj(far)).real
    per_cell = cells[0][0].size
    total, found = 0.0, {}
    for row, q in enumerate(range(-reach, reach + 1)):
        beta, beta_weights = cells[row]
        gamma = np.sqrt(np.maximum(1.0 - alpha[None, :] ** 2 - beta[:, None] ** 2, 0.0))
        density = gamma * irradiance[row * per_cell:(row + 1) * per_cell, None] * irradiance[None, :] * beta_weights[:, None] * weights[None, :]
        total += float(np.sum(density))
        sums = np.sum(density, axis=0).reshape(-1, per_cell).sum(axis=1)
        for column, p in enumerate(range(-reach, reach + 1)):
            if abs(p) <= max_order and abs(q) <= max_order:
                found[(p, q)] = float(sums[column])
    return {pq: value / total * on_apertures / on_array for pq, value in found.items()}


def orders_of(result) -> dict[tuple[int, int], float]:
    return {(row["p"], row["q"]): row["relative_power"] for row in result.scalars["orders"]}


@pytest.mark.parametrize("phase_across", [1.0, 2.0])
def test_a_strongly_curved_beam_states_the_share_its_aperture_moments_omit_and_its_orders_stay_within_that_bound(phase_across):
    """``k a w / R`` of 1 and 2 (LCOS pixels of 7.5 wavelengths at fill factor 0.9, a beam of 8 pitches): degree 4 omits 2.5e-9 and
    1.6e-6 of the power on the apertures, above the tolerance of 1e-10. The result names the beam, the degree and that share,
    which the brute-force projection gives within 1 %; the bound it states, ``2 sqrt(e) + e`` (2e-4 and 2.6e-3), is within the
    model's 1e-2, so the values stand, and every order agrees with the brute-force far field within ``2 sqrt(e s) + e``. At 2 the
    miss is real: some order is off by more than the tolerance's own bound, ``2 sqrt(1e-10 s)``."""

    result = modulator_field(lcos(), 0.0, "PHASE_RAD", [beam(phase_across)], ORDERS)
    validity = result.scalars["validity"]
    centres = centres_of(result)
    expected = omitted_share(zeta(phase_across), centres)
    assert expected > 1e-10
    assert validity["aperture_moments_resolved"] is False
    assert validity["aperture_moments_reason"] == "MODULATOR_APERTURE_MOMENTS_UNRESOLVED"
    assert validity["aperture_moment_rtol"] == 1e-10 and validity["aperture_moment_max_error"] == 1e-2
    (record,) = validity["aperture_moments_unresolved"]
    assert record["degree"] == 4 and record["omitted_share"] == validity["aperture_moment_omitted_share"]
    assert record["omitted_share"] == pytest.approx(expected, rel=1e-2)
    error = 2.0 * math.sqrt(record["omitted_share"]) + record["omitted_share"]
    assert record["error"] == pytest.approx(error) and validity["aperture_moment_error"] == pytest.approx(error)
    assert validity["aperture_moments_in_domain"] is True
    found, reference = orders_of(result), brute_orders(zeta(phase_across), centres)
    assert set(found) == set(reference)
    for pq, share in reference.items():
        assert abs(found[pq] - share) <= 2.0 * math.sqrt(record["omitted_share"] * share) + record["omitted_share"], (pq, found[pq], share)
    if phase_across == 2.0:
        assert any(abs(found[pq] - share) > 2.0 * math.sqrt(1e-10 * share) for pq, share in reference.items())


def test_a_weak_order_near_the_domain_limit_has_an_absolute_share_bound():
    """#426. Near a pixel-envelope zero the absolute miss is small even when it exceeds the true order share."""
    fill = 0.98
    radius = 0.554921205553231
    curved = replace(beam(0.0), curvature_radius_mm=(radius, radius))
    result = modulator_field(lcos(fill=fill), 0.0, "PHASE_RAD", [curved], ORDERS)
    validity = result.scalars["validity"]
    assert validity["aperture_moments_in_domain"]
    assert validity["aperture_moment_error_basis"] == "ABSOLUTE_INCIDENT_POWER_SHARE"
    bound = validity["aperture_moment_error"]
    assert 0.0099 < bound <= 0.01
    z = -1.0 / WIDTH**2 + 1j * K / (2.0 * radius)
    reference = brute_orders(z, centres_of(result), aperture=PITCH * math.sqrt(fill))
    weak = reference[2, 2]
    assert weak == pytest.approx(9.5984548e-9, rel=1e-5, abs=0.0)
    miss = abs(orders_of(result)[2, 2] - weak)
    assert miss < bound
    assert weak < bound


def test_a_beam_the_moments_resolve_keeps_its_payload():
    """At ``k a w / R`` of 0.5 degree 4 omits 5e-12: the validity holds none of the aperture-moment fields, and the orders agree
    with the brute-force far field within the tolerance's bound."""

    result = modulator_field(lcos(), 0.0, "PHASE_RAD", [beam(0.5)], ORDERS)
    assert omitted_share(zeta(0.5), centres_of(result)) < 1e-10
    assert not any(key.startswith("aperture_moment") for key in result.scalars["validity"])
    reference = brute_orders(zeta(0.5), centres_of(result))
    for pq, share in orders_of(result).items():
        assert abs(share - reference[pq]) <= 2.0 * math.sqrt(1e-10 * reference[pq]) + 1e-10, pq


def test_a_beam_whose_omitted_moments_may_move_a_value_past_the_model_s_size_is_out_of_its_domain():
    """At ``k a w / R`` of 5 degree 4 omits 3.5e-3, a bound of 0.12: out of the model's domain."""

    result = modulator_field(lcos(), 0.0, "PHASE_RAD", [beam(5.0)], ORDERS)
    validity = result.scalars["validity"]
    assert validity["aperture_moment_omitted_share"] == pytest.approx(omitted_share(zeta(5.0), centres_of(result)), rel=1e-2)
    assert validity["aperture_moment_error"] > 1e-2 and validity["aperture_moments_in_domain"] is False


def _run_document(monkeypatch, phase_across: float):
    """The run path's ``ORDERS`` document of a uniform LCOS, the trace's beam replaced by the curved one."""
    import os_optics.results.modulator_run as modulator_run

    device = ModulatorInteraction(mechanism="lcos_phase", pixel_count=(101, 101), pitch_mm=(PITCH, PITCH), fill_factor=FILL,
                                  modulated_polarization_angle_deg=0.0, reflectance=0.9,
                                  pattern=ModulatorPattern(content="phase_rad", uniform_value=0.0))
    from test_modulator_field_light import as_run, face

    src = B.laser("S", wavelength_nm=WAVELENGTH_NM, power_W=1.0, waist_radius_mm=WIDTH, position=(0.0, 0.0, 30.0), direction=(0.0, 0.0, -1.0),
                  up=(0.0, 1.0, 0.0), waist_position_z_mm=30.0, polarization=JonesVector.linear(0.0))
    slm = EngineeringComponentSnapshot(instance_id="SLM", role="other_optical", pose=Pose3D(), surfaces=(face(device),))
    plane = Observation(observation_id="D", pose=Pose3D(position_mm=(0.0, 0.0, 60.0)), aperture=CircularAperture(radius_mm=400.0), absorbing=True)
    request = ValidationRequest(project=ProjectSnapshot(name="curved", components=(src, slm), observations=(plane,)),
                                configuration=EngineConfiguration(run_layout=False, run_control=False))
    traced = modulator_run._beams

    def curved(tracer, surf):
        radius = curvature(phase_across)
        return [IncidentBeam(position_mm=(0.0, 0.0), direction=(0.0, 0.0, -1.0), radius_mm=(WIDTH, WIDTH), axis_x=(1.0, 0.0, 0.0),
                             wavelength_nm=WAVELENGTH_NM, curvature_radius_mm=(radius, radius), jones=(1.0, 0.0), power_w=b.power_w,
                             label=b.label) for b in traced(tracer, surf)]

    monkeypatch.setattr(modulator_run, "_beams", curved)
    return modulator_run.modulator_field_of_run(as_run(request, {}), "SLM", ORDERS)


@pytest.mark.parametrize("phase_across", [2.0, 5.0])
def test_the_run_path_states_the_moments_check_and_takes_the_values_out_of_scope_past_the_model_s_size(monkeypatch, phase_across):
    """The run states the failed check (the omitted share against the tolerance, the reason named). At 2 the values keep their
    state; at 5 every value but the incident power is OUT_OF_MODEL_SCOPE, an estimate with that check."""

    document = _run_document(monkeypatch, phase_across)
    (check,) = [c for c in document.models[0].validity if c.parameter == "aperture_moment_omitted_share"]
    assert check.within is False and check.code == "MODULATOR_APERTURE_MOMENTS_UNRESOLVED" and check.maximum == 1e-10
    assert check.observed > 1e-10
    found = {q.quantity_id: q for q in document.quantities}
    assert found["incident_power_on_array_W"].state.value == "KNOWN"
    for key in ("delivered_relative_power", "delivered_power_W", "order_relative_powers", "table_relative_power", "table_power_W"):
        if phase_across == 2.0:
            assert found[key].state.value == "KNOWN", key
        else:
            assert found[key].state.value == "OUT_OF_MODEL_SCOPE" and found[key].reason == "MODULATOR_APERTURE_MOMENTS_UNRESOLVED", key
            assert found[key].value_basis.kind.value == "ESTIMATE" and found[key].value_basis.validity[0] == check
            assert len(found[key].message) <= 220 and found[key].message.count(".") == 1
