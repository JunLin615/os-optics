"""The light the ``MODULATOR_FIELD`` analysis takes from a run, and what it may state about it: one polarization
decomposition with the trace at oblique incidence (``optics.modulator.modulated_basis``), a beam whose polarization the run
does not know bounded over every polarization rather than taken as unpolarized, and a beam narrower than the pixels
integrated over each pixel (never more power on the array than the beam has) and out of the model's domain.

References are computed here: the trace's own arrivals, the kernel run with each pure polarization, and the Gaussian's
integral over the array (``erf``)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import erf

from os_optics import EngineConfiguration, ValidationRequest
from os_optics import builders as B
from os_optics.contracts import EngineeringComponentSnapshot, JonesVector, ModulatorPattern, Observation, Pose3D, ProjectSnapshot
from os_optics.contracts.optics import CircularAperture, ModulatorInteraction, PlaneSurface, RectangularAperture
from os_optics.results.modulator_field import IncidentBeam, modulator_field
from os_optics.results.modulator_run import modulator_field_of_run
from os_optics.validation.pipeline import evaluate

DEG = math.pi / 180.0
WAVELENGTH_NM = 532.0
FILL, R = 0.9555, 0.9
COUNT, PITCH = (512, 512), 0.008
DIGEST = "ab" * 32
ORDERS = {"output": {"kind": "ORDERS", "period_px": [8, 1], "max_order": [2, 0]}}


def lcos(pattern: ModulatorPattern, **update) -> ModulatorInteraction:
    fields = dict(mechanism="lcos_phase", pixel_count=COUNT, pitch_mm=(PITCH, PITCH), fill_factor=FILL, pattern=pattern,
                  modulated_polarization_angle_deg=0.0, reflectance=R)
    fields.update(update)
    return ModulatorInteraction(**fields)


def face(m: ModulatorInteraction) -> PlaneSurface:
    half = (m.pixel_count[0] * m.pitch_mm[0] * 0.5, m.pixel_count[1] * m.pitch_mm[1] * 0.5)
    return PlaneSurface(surface_id="modulator", origin_mm=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0),
                        aperture=RectangularAperture(half_width_mm=half[0], half_height_mm=half[1]), aperture_u_axis=(1.0, 0.0, 0.0),
                        mount_outline=RectangularAperture(half_width_mm=half[0] + 1.0, half_height_mm=half[1] + 1.0), interaction=m)


def blaze(period_px: int = 8) -> np.ndarray:
    columns = np.mgrid[0:COUNT[1], 0:COUNT[0]][1]
    return 2.0 * math.pi * np.mod(columns, period_px) / period_px


def as_run(request: ValidationRequest, patterns: dict) -> SimpleNamespace:
    """What ``modulator_field_of_run`` reads of a ``RunResults``."""
    return SimpleNamespace(request=request.model_dump(mode="json"), patterns=patterns, identity=lambda: {}, engine_build_id=None)


def quantities(document) -> dict:
    return {q.quantity_id: q for q in document.quantities}


def mat_to_quat(m: np.ndarray) -> tuple[float, float, float, float]:
    w = math.sqrt(max(0.0, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + m[0, 0] - m[1, 1] - m[2, 2])) / 2, m[2, 1] - m[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - m[0, 0] + m[1, 1] - m[2, 2])) / 2, m[0, 2] - m[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - m[0, 0] - m[1, 1] + m[2, 2])) / 2, m[1, 0] - m[0, 1])
    return (w, x, y, z)


# ------------------------------------------------------------------------------------------------ one decomposition


@pytest.mark.parametrize(("theta_deg", "azimuth_deg", "polarization_deg"), [(30.0, 0.0, 45.0), (20.0, 0.0, 45.0), (35.0, 50.0, 65.0)])
def test_at_oblique_incidence_the_analysis_splits_the_light_as_the_trace_does(theta_deg, azimuth_deg, polarization_deg):
    """An LCOS (modulated axis +X, fill factor 1: no pixel lattice to diffract the orthogonal light) showing a blaze, lit off
    its normal by linearly polarized light: the trace states the orthogonal beam's power (KNOWN); the analysis's orthogonal
    fraction times the reflectance and the incident power is the same power, and the two fractions sum to the fill factor
    (no power in a field component across the face is lost)."""
    t, a = theta_deg * DEG, azimuth_deg * DEG
    d = np.array([math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), -math.cos(t)])
    src = B.laser("S", wavelength_nm=WAVELENGTH_NM, power_W=1.0, waist_radius_mm=0.5, position=tuple(-30.0 * d), direction=tuple(d),
                  up=(0.0, 1.0, 0.0), polarization=JonesVector.linear(polarization_deg))
    device = EngineeringComponentSnapshot(instance_id="SLM", role="other_optical", pose=Pose3D(),
                                          surfaces=(face(lcos(ModulatorPattern(content="phase_rad", sha256=DIGEST), fill_factor=1.0)),))
    plane = Observation(observation_id="D", pose=Pose3D(position_mm=(0.0, 0.0, 60.0)), aperture=CircularAperture(radius_mm=400.0), absorbing=True)
    request = ValidationRequest(project=ProjectSnapshot(name="oblique", components=(src, device), observations=(plane,)),
                                configuration=EngineConfiguration(run_layout=False, run_control=False))
    patterns = {DIGEST: blaze()}
    result = evaluate(request, patterns=patterns)
    (orthogonal,) = [arrival for o in result.observations for arrival in o.arrivals if arrival.detected_power_W is not None]
    document = modulator_field_of_run(as_run(request, patterns), "SLM")
    (beam,) = document.arrays["summary"]["beams"]
    fractions = beam["fractions"]
    assert beam["polarization"] == "STATED"
    assert fractions["orthogonal"] * R * 1.0 == pytest.approx(orthogonal.detected_power_W, rel=1e-9)
    assert fractions["modulated"] + fractions["orthogonal"] == pytest.approx(1.0, rel=1e-12)
    assert 0.05 < fractions["orthogonal"] < 0.95  # (both components carry light: the case discriminates)


# ------------------------------------------------------------------------------------------------ unknown polarization


def _kernel_beam(**extra) -> IncidentBeam:
    t = 25.0 * DEG
    d = np.array([math.sin(t), 0.0, -math.cos(t)])
    return IncidentBeam(position_mm=(0.0, 0.0), direction=tuple(d), radius_mm=(0.3, 0.3), axis_x=(0.0, 1.0, 0.0), wavelength_nm=WAVELENGTH_NM,
                        power_w=1e-3, **extra)


def test_a_beam_of_unknown_polarization_is_bounded_by_its_two_pure_polarizations():
    """The kernel with a beam whose polarization is not known: every order's power, the table's and the delivered fraction
    lie between the same beam all along the modulated field direction and all along the orthogonal one (the exact interval:
    an LCOS's two components add in irradiance, so any polarization gives a mix of the two), the absolute values are bounded
    alike and the fractions are not stated."""
    device = lcos(ModulatorPattern(content="phase_rad", sha256=DIGEST))
    pattern = blaze()
    d = np.asarray(_kernel_beam().direction)
    a_t = np.array([1.0, 0.0, 0.0]) - d[0] * d
    a_t /= np.linalg.norm(a_t)
    b_t = np.cross(d, a_t)
    pure = {name: modulator_field(device, pattern, "PHASE_RAD", [_kernel_beam(jones=(complex(v[0]), complex(v[1])))], ORDERS)
            for name, v in (("modulated", a_t), ("orthogonal", b_t))}
    open_ = modulator_field(device, pattern, "PHASE_RAD", [_kernel_beam(polarization_known=False)], ORDERS)
    (beam,) = open_.scalars["beams"]
    assert beam["polarization"] == "UNKNOWN" and beam["fractions"] == {"modulated": None, "orthogonal": None}
    assert beam["fraction_bounds"] == {"modulated": [0.0, pytest.approx(FILL)], "orthogonal": [0.0, pytest.approx(FILL)]}
    assert open_.scalars["validity"]["polarization_unknown_beams"] == [""]
    discriminating = 0
    for row, row_a, row_b in zip(open_.scalars["orders"], pure["modulated"].scalars["orders"], pure["orthogonal"].scalars["orders"]):
        low, high = sorted((row_a["relative_power"], row_b["relative_power"]))
        assert row["relative_power_bounds"] == [pytest.approx(low, rel=1e-9, abs=1e-15), pytest.approx(high, rel=1e-9, abs=1e-15)]
        assert row["absolute_lower_W"] == pytest.approx(low * 1e-3 * R, rel=1e-9, abs=1e-18) and "absolute_W" not in row
        discriminating += high - low > 0.1
    assert discriminating >= 2  # (the blaze sends the modulated light to +1, the orthogonal to 0)
    for key in ("table_relative_power", "delivered_relative_power"):
        values = sorted(pure[name].scalars[key] for name in pure)
        assert open_.scalars[f"{key}_bounds"] == [pytest.approx(values[0], rel=1e-9), pytest.approx(values[1], rel=1e-9)]
    # the stated polarizations themselves state their values
    assert "table_relative_power_bounds" not in pure["modulated"].scalars and pure["modulated"].scalars["beams"][0]["polarization"] == "STATED"


def test_unpolarized_light_is_still_an_equal_split():
    device = lcos(ModulatorPattern(content="phase_rad", uniform_value=0.0))
    result = modulator_field(device, 0.0, "PHASE_RAD", [_kernel_beam(jones=None)], ORDERS)
    (beam,) = result.scalars["beams"]
    assert beam["polarization"] == "UNPOLARIZED" and beam["fractions"] == {"modulated": pytest.approx(0.5 * FILL), "orthogonal": pytest.approx(0.5 * FILL)}
    assert "table_relative_power_bounds" not in result.scalars and result.scalars["validity"]["polarization_unknown_beams"] == []


def _two_devices(first_reflectance: float | None) -> tuple[ValidationRequest, dict]:
    """The review's bench: SLM1 (uniform phase 0, its modulated axis across the light) then SLM2 (a blaze along its +X), the
    light crossed to SLM2's modulated axis. Without SLM1's reflectance the run follows the light to SLM2 with its power
    bounded, and its field, so its polarization, is not known there."""
    t = 20.0 * DEG
    d_in = np.array([math.sin(t), 0.0, -math.cos(t)])
    d_r = np.array([math.sin(t), 0.0, math.cos(t)])
    p2 = 50.0 * d_r
    z2 = -d_r
    x2 = np.array([0.0, 1.0, 0.0])
    q2 = mat_to_quat(np.column_stack([x2, np.cross(z2, x2), z2]))
    # (SLM1 of fill factor 1: no pixel lattice diffracts its light, so its reflectance alone decides whether the power is known)
    first = lcos(ModulatorPattern(content="phase_rad", uniform_value=0.0), modulated_polarization_angle_deg=90.0, reflectance=first_reflectance,
                 fill_factor=1.0)
    second = lcos(ModulatorPattern(content="phase_rad", sha256=DIGEST))
    src = B.laser("S", wavelength_nm=WAVELENGTH_NM, power_W=1.0, waist_radius_mm=0.5, position=tuple(-30.0 * d_in), direction=tuple(d_in),
                  up=(0.0, 1.0, 0.0), polarization=JonesVector.linear(0.0))
    slm1 = EngineeringComponentSnapshot(instance_id="SLM1", role="other_optical", pose=Pose3D(), surfaces=(face(first),))
    slm2 = EngineeringComponentSnapshot(instance_id="SLM2", role="other_optical", pose=Pose3D(position_mm=tuple(p2), quaternion_wxyz=q2),
                                        surfaces=(face(second),))
    plane = Observation(observation_id="D", pose=Pose3D(position_mm=tuple(p2 - 40.0 * d_r), quaternion_wxyz=q2),
                        aperture=CircularAperture(radius_mm=50.0), absorbing=False)
    request = ValidationRequest(project=ProjectSnapshot(name="two", components=(src, slm1, slm2), observations=(plane,)),
                                configuration=EngineConfiguration(run_layout=False, run_control=False))
    return request, {DIGEST: blaze()}


def test_light_whose_power_the_run_bounds_upstream_is_of_unknown_polarization_not_unpolarized():
    """With SLM1's reflectance stated, SLM2's analysis knows the light is crossed to its modulated axis (all in the zero order,
    KNOWN). Without it the run clears the field where the power becomes a bound: the analysis states the order table not
    known (an estimate) and the relative powers bounded, with the stated case's values inside the bounds, never a KNOWN
    0.44 in the first order."""
    request, patterns = _two_devices(R)
    stated = modulator_field_of_run(as_run(request, patterns), "SLM2", ORDERS)
    request, patterns = _two_devices(None)
    open_ = modulator_field_of_run(as_run(request, patterns), "SLM2", ORDERS)
    known, unknown = quantities(stated), quantities(open_)
    assert known["order_relative_powers"].state.value == "KNOWN" and known["table_relative_power"].state.value == "KNOWN"
    assert unknown["order_relative_powers"].state.value == "UNKNOWN" and unknown["order_relative_powers"].reason == "POLARIZATION_UNKNOWN"
    assert unknown["order_relative_powers"].value_basis.kind.value == "ESTIMATE"
    table = unknown["table_relative_power"]
    assert table.state.value == "BOUNDED" and table.reason == "POLARIZATION_UNKNOWN"
    assert table.interval.lower <= known["table_relative_power"].value <= table.interval.upper
    assert unknown["delivered_relative_power"].state.value == "BOUNDED"
    rows = {r["p"]: r for r in open_.arrays["orders"]["rows"]}
    for r in stated.arrays["orders"]["rows"]:
        low, high = rows[r["p"]]["relative_power_bounds"]
        assert low - 1e-9 <= r["relative_power"] <= high + 1e-9
    assert rows[1]["relative_power_bounds"][0] == pytest.approx(0.0, abs=1e-9) and rows[1]["relative_power_bounds"][1] > 0.8
    (beam,) = open_.arrays["summary"]["beams"]
    assert beam["polarization"] == "UNKNOWN"
    (check,) = [c for c in open_.models[0].validity if c.parameter == "polarization_unknown_beams"]
    assert check.within is False and check.code == "POLARIZATION_UNKNOWN"


# ------------------------------------------------------------------------------------------------ beams narrower than the pixels

SMALL = dict(mechanism="lcos_phase", pixel_count=(64, 64), pitch_mm=(0.008, 0.008), fill_factor=0.9, modulated_polarization_angle_deg=0.0,
             reflectance=0.9)


def _array_integral(w: float, x0: float, y0: float, half: float) -> float:
    """A normal-incidence round Gaussian's power on the square ``[-half, half]^2`` (erf, per axis)."""
    s = math.sqrt(2.0) / w
    return 0.25 * (erf(s * (half - x0)) + erf(s * (half + x0))) * (erf(s * (half - y0)) + erf(s * (half + y0)))


@pytest.mark.parametrize("w_um", [2.0, 4.0, 6.0, 20.0, 40.0])
@pytest.mark.parametrize("position", [(0.004, 0.004), (0.0, 0.0)], ids=["pixel_centre", "pixel_corner"])
def test_a_beam_narrower_than_the_pixels_puts_no_more_than_its_power_on_the_array(w_um, position):
    """1 W on 8 um pixels, centred on a pixel and on a corner of four: the power on the array is the beam's integral over it
    (here all of it), where pixel-centre samples gave 2.55 W (w = 4 um, centred) or 0.19 W (on the corner); every absolute
    value is at most the beam's power, and below four pitches the values are out of the model's domain."""
    device = ModulatorInteraction(**SMALL, pattern=ModulatorPattern(content="phase_rad", uniform_value=0.0))
    w = w_um * 1e-3
    beam = IncidentBeam(position_mm=position, direction=(0.0, 0.0, -1.0), radius_mm=(w, w), axis_x=(1.0, 0.0, 0.0), wavelength_nm=WAVELENGTH_NM,
                        jones=(1.0, 0.0), power_w=1.0)
    out = modulator_field(device, 0.0, "PHASE_RAD", [beam], {"output": {"kind": "ORDERS", "period_px": [1, 1], "max_order": 1}})
    (summary,) = out.scalars["beams"]
    reference = _array_integral(w, position[0], position[1], 32 * 0.008)
    assert summary["power_on_array_fraction"] == pytest.approx(reference, rel=1e-6)
    normalization = out.scalars["normalization"]
    assert normalization["incident_power_on_array_W"] <= 1.0 + 1e-9
    assert all(row["absolute_W"] <= 1.0 for row in out.scalars["orders"])
    assert out.scalars["table_power"]["absolute_W"] <= 0.9 * 0.9 + 1e-9
    validity = out.scalars["validity"]
    assert validity["beam_radius_pitches"] == pytest.approx(w / 0.008, rel=1e-12)
    assert validity["beam_resolved"] is (w_um >= 32.0)
    assert validity["beam_reason"] == (None if w_um >= 32.0 else "BEAM_BELOW_PIXEL_SCALE")
    assert summary["pixel_samples"] == ([1, 1] if w_um >= 16.0 else [math.ceil(2 * 8 / w_um)] * 2)


def test_a_beam_narrower_than_the_pixels_puts_the_analysis_out_of_the_model_s_domain():
    """A run whose 4 um waist lies on the device: the incident power on the array stays KNOWN (an integral), every value
    resting on the pixel sampling is OUT_OF_MODEL_SCOPE, an estimate with the failed check."""
    device = ModulatorInteraction(**SMALL, pattern=ModulatorPattern(content="phase_rad", uniform_value=0.0))
    d = np.array([0.0, 0.0, -1.0])
    src = B.laser("S", wavelength_nm=WAVELENGTH_NM, power_W=1.0, waist_radius_mm=0.004, position=tuple(-30.0 * d), direction=tuple(d),
                  up=(0.0, 1.0, 0.0), waist_position_z_mm=30.0, polarization=JonesVector.linear(0.0))
    slm = EngineeringComponentSnapshot(instance_id="SLM", role="other_optical", pose=Pose3D(), surfaces=(face(device),))
    plane = Observation(observation_id="D", pose=Pose3D(position_mm=(0.0, 0.0, 60.0)), aperture=CircularAperture(radius_mm=400.0), absorbing=True)
    request = ValidationRequest(project=ProjectSnapshot(name="focused", components=(src, slm), observations=(plane,)),
                                configuration=EngineConfiguration(run_layout=False, run_control=False))
    document = modulator_field_of_run(as_run(request, {}), "SLM", {"output": {"kind": "ORDERS", "period_px": [1, 1], "max_order": 1}})
    found = quantities(document)
    assert found["incident_power_on_array_W"].state.value == "KNOWN" and found["incident_power_on_array_W"].value <= 1.0 + 1e-9
    for key in ("delivered_relative_power", "delivered_power_W", "order_relative_powers", "table_relative_power", "table_power_W"):
        assert found[key].state.value == "OUT_OF_MODEL_SCOPE" and found[key].reason == "BEAM_BELOW_PIXEL_SCALE", key
        assert found[key].value_basis.kind.value == "ESTIMATE" and found[key].value_basis.validity[0].within is False
    (check,) = [c for c in document.models[0].validity if c.parameter == "beam_radius_pitches"]
    assert check.within is False and check.observed == pytest.approx(0.5, rel=1e-3) and check.minimum == 4.0


def test_from_two_pitches_the_aperture_integration_holds_a_uniform_pattern_s_orders():
    """A uniform pattern's orders hardly depend on the beam's width (each is the beam's Gaussian lobe times the pixel comb's
    coefficient, the obliquity averaged over the lobe), so a wide beam's are the reference. Integrated over each pixel's
    aperture the beam holds them within 1e-5 from two pitches; the field taken at the pixel centres and held over each pixel
    departed as (pitch / radius)^2, the zero order 0.9 % at four pitches and 3.6 % at two."""
    device = ModulatorInteraction(**{**SMALL, "pixel_count": (1024, 1024)}, pattern=ModulatorPattern(content="phase_rad", uniform_value=0.0))

    def orders(radius_pitches: float) -> dict[tuple[int, int], float]:
        w = radius_pitches * 0.008
        beam = IncidentBeam(position_mm=(0.004, 0.004), direction=(0.0, 0.0, -1.0), radius_mm=(w, w), axis_x=(1.0, 0.0, 0.0),
                            wavelength_nm=WAVELENGTH_NM, jones=(1.0, 0.0), power_w=1.0)
        out = modulator_field(device, 0.0, "PHASE_RAD", [beam], {"output": {"kind": "ORDERS", "period_px": [1, 1], "max_order": 1}})
        return {(row["p"], row["q"]): row["relative_power"] for row in out.scalars["orders"]}

    wide = orders(30.0)
    for radius in (2.0, 4.0):
        narrow = orders(radius)
        for order in ((0, 0), (1, 0), (0, -1)):
            assert abs(narrow[order] / wide[order] - 1.0) < 1e-5, (radius, order)
