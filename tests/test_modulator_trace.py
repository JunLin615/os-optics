"""The modulator's ray trace (``Tracer._do_modulator``, PHYSICS_SCOPE P10m) against references computed here, without the
engine's device arithmetic: a DMD's on / off beams against the law of reflection about Rodrigues-turned mirror normals; a
patterned DMD's power bounds against the Gaussian beam's power on each side of a pixel edge (``erfc``); a DMD's beams and
an LCOS's whose fill factor is below 1 carry their power as a bound (``MODULATOR_DIFFRACTION_IN_ANALYSIS``: the pixel
lattice spreads it into orders); an LCOS of fill factor 1 showing a uniform phase 0 against an ideal mirror; a blazed LCOS
ramp against the grating equation ``sin = lambda / period``; the orthogonal polarization's specular reflection; powers
bounded, never invented, without a stated reflectance; and the power ledger closing on every run."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.special import erfc

from surface_fact_helpers import assert_facts

from os_optics import EngineConfiguration, ValidationRequest
from os_optics import builders as B
from os_optics.config import DEFAULT_NUMERICAL_CONFIG, NumericalConfig
from os_optics.contracts import (EngineeringComponentSnapshot, JonesVector, ModulatorInteraction, ModulatorLinearResponse,
                                 ModulatorPattern, Observation, PlaneSurface, Pose3D, ProjectSnapshot)
from os_optics.contracts.optics import CircularAperture, MirrorInteraction, RectangularAperture
from os_optics.optics.rays.tracer import MODULATOR_BEAM_NOT_FOLLOWED, MODULATOR_DIFFRACTION_IN_ANALYSIS, MODULATOR_POWER_BOUNDED
from os_optics.validation.pipeline import evaluate

DEG = math.pi / 180.0
WAVELENGTH_NM = 532.0
LCOS_FILL, LCOS_R = 1.0, 0.9  # (a fill factor of 1: no pixel lattice to diffract the light, its powers known)
LATTICE_FILL = 0.9555
DMD_FILL, DMD_R = 0.92, 0.88
DMD_COUNT, DMD_PITCH = (1920, 1080), 0.00756
LCOS_COUNT, LCOS_PITCH = (512, 512), 0.008
DIGEST = "cd" * 32


def lcos(**update) -> ModulatorInteraction:
    fields = dict(mechanism="lcos_phase", pixel_count=LCOS_COUNT, pitch_mm=(LCOS_PITCH, LCOS_PITCH), fill_factor=LCOS_FILL,
                  pattern=ModulatorPattern(content="phase_rad", uniform_value=0.0), modulated_polarization_angle_deg=0.0,
                  responses=(ModulatorLinearResponse(wavelength_nm=WAVELENGTH_NM, levels=256, stroke_rad=2.0 * math.pi, data_kind="assumed"),),
                  reflectance=LCOS_R)
    fields.update(update)
    return ModulatorInteraction(**fields)


def dmd(**update) -> ModulatorInteraction:
    fields = dict(mechanism="dmd_binary_tilt", pixel_count=DMD_COUNT, pitch_mm=(DMD_PITCH, DMD_PITCH), fill_factor=DMD_FILL,
                  pattern=ModulatorPattern(content="binary", uniform_value=1.0), on_tilt_deg=12.0, off_tilt_deg=-12.0,
                  tilt_axis_angle_deg=45.0, mirror_reflectance=DMD_R)
    fields.update(update)
    return ModulatorInteraction(**fields)


def face(interaction) -> PlaneSurface:
    """The device face at the origin, normal +Z, device +X along global +X (the plane's clear aperture: the pixel array)."""
    m = interaction
    if isinstance(m, ModulatorInteraction):
        half = (m.pixel_count[0] * m.pitch_mm[0] * 0.5, m.pixel_count[1] * m.pitch_mm[1] * 0.5)
        aperture = RectangularAperture(half_width_mm=half[0], half_height_mm=half[1])
        outline = RectangularAperture(half_width_mm=half[0] + 1.0, half_height_mm=half[1] + 1.0)
    else:
        aperture = outline = RectangularAperture(half_width_mm=8.0, half_height_mm=8.0)
    return PlaneSurface(surface_id="modulator", origin_mm=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), aperture=aperture,
                        aperture_u_axis=(1.0, 0.0, 0.0), mount_outline=outline, interaction=interaction)


def plane(observation_id: str, z: float, *, absorbing: bool = False) -> Observation:
    """A plane at height z in the global frame (frame axes = global axes)."""
    return Observation(observation_id=observation_id, pose=Pose3D(position_mm=(0.0, 0.0, z)), aperture=CircularAperture(radius_mm=400.0),
                       absorbing=absorbing)


def run(surface: PlaneSurface, d_in, *, at=(0.0, 0.0), patterns=None, polarization: JonesVector | None = None, observations=None,
        cfg=DEFAULT_NUMERICAL_CONFIG):
    """A 1 W, 0.5 mm waist laser 30 mm before the device point ``at`` (x, y) along ``d_in``; by default an absorbing plane at
    z = 60 mm (beyond the source) catches what the device sends back."""
    d = np.asarray(d_in, dtype=float) / np.linalg.norm(d_in)
    start = np.array([at[0], at[1], 0.0]) - 30.0 * d
    src = B.laser("S", wavelength_nm=WAVELENGTH_NM, power_W=1.0, waist_radius_mm=0.5, position=tuple(start), direction=tuple(d),
                  up=(0.0, 1.0, 0.0) if abs(d[1]) < 0.9 else (1.0, 0.0, 0.0), polarization=polarization)
    device = EngineeringComponentSnapshot(instance_id="SLM", role="other_optical", pose=Pose3D(), surfaces=(surface,))
    snap = ProjectSnapshot(name="modulator", components=(src, device), observations=tuple(observations or (plane("D", 60.0, absorbing=True),)))
    request = ValidationRequest(project=snap, configuration=EngineConfiguration(run_layout=False, run_control=False, numerical=cfg))
    return evaluate(request, patterns=patterns)


def arrivals(result, observation_id: str = "D"):
    (obs,) = [o for o in result.observations if o.observation_id == observation_id]
    return list(obs.arrivals)


def assert_ledger_closes(result) -> None:
    for line in result.power_budget.lines:
        assert line.conserved
        assert math.fsum(line.sinks.values()) == pytest.approx(line.input_power_W, rel=1e-12)


def causes(result) -> set:
    return {i.numerical_context.get("cause") for i in result.issues if i.code == "OUT_OF_MODEL_SCOPE"}


def diffraction_bounded(result) -> bool:
    """A ``MODULATOR_POWER_BOUNDED`` issue states the lattice's or the pattern's diffraction as its reason."""
    return any(i.numerical_context.get("cause") == MODULATOR_POWER_BOUNDED and i.numerical_context.get("reason") == MODULATOR_DIFFRACTION_IN_ANALYSIS
               for i in result.issues if i.code == "OUT_OF_MODEL_SCOPE")


def rodrigues(v, axis, angle_rad):
    v, k = np.asarray(v, dtype=float), np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    return v * math.cos(angle_rad) + np.cross(k, v) * math.sin(angle_rad) + k * np.dot(k, v) * (1.0 - math.cos(angle_rad))


def law_of_reflection(d, n):
    d, n = np.asarray(d, dtype=float), np.asarray(n, dtype=float)
    return d - 2.0 * np.dot(d, n) * n


# --------------------------------------------------------------------------------------------- DMD


Z = np.array([0.0, 0.0, 1.0])
TILT_AXIS = np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0)  # (the in-plane axis at 45 deg from device +X)
ON_NORMAL, OFF_NORMAL = rodrigues(Z, TILT_AXIS, 12.0 * DEG), rodrigues(Z, TILT_AXIS, -12.0 * DEG)
LEAN = (ON_NORMAL - Z * ON_NORMAL[2]) / np.linalg.norm(ON_NORMAL - Z * ON_NORMAL[2])  # (the diagonal the on mirrors lean toward)
D_DIAGONAL = -(math.sin(24.0 * DEG) * LEAN + math.cos(24.0 * DEG) * Z)  # 24 deg incidence along that diagonal


@pytest.mark.parametrize("state", ["on", "off"])
def test_dmd_all_on_and_all_off_follow_the_law_of_reflection_about_the_tilted_mirrors(state):
    """+/-12 deg about the 45 deg axis, lit at 24 deg along the diagonal: the on mirrors send the light along the device
    normal, the off mirrors 48 deg from it (a flat mirror: 24 deg). The mirror lattice is a blazed grating: the beam carries
    at most fill factor x mirror reflectance of the light (the orders nearest it carry most of it, MODULATOR_FIELD computes
    them), a bound, never a value; the incident power is booked once where it became unknown."""
    value = 1.0 if state == "on" else 0.0
    result = run(face(dmd(pattern=ModulatorPattern(content="binary", uniform_value=value))), D_DIAGONAL)
    (arrival,) = arrivals(result)
    expected = law_of_reflection(D_DIAGONAL, ON_NORMAL if state == "on" else OFF_NORMAL)
    assert np.allclose(arrival.beam.direction, expected, atol=1e-12, rtol=0.0)
    leaving_deg = math.degrees(math.acos(min(1.0, arrival.beam.direction[2])))
    assert leaving_deg == pytest.approx(0.0 if state == "on" else 48.0, abs=1e-6)
    assert arrival.detected_power_W is None and arrival.beam.power_W is None
    assert arrival.power_upper_bound_W == pytest.approx(DMD_FILL * DMD_R, rel=1e-12)
    assert arrival.ray_opl_defined  # (a uniform pattern: a tilted mirror at the face)
    assert_ledger_closes(result)
    (line,) = result.power_budget.lines
    assert line.sinks == {"UNMODELLED_RESPONSE": pytest.approx(1.0, rel=1e-12)}
    assert diffraction_bounded(result)


def _half_pattern() -> np.ndarray:
    mirrors = np.zeros((DMD_COUNT[1], DMD_COUNT[0]), dtype=np.float64)
    mirrors[:, :DMD_COUNT[0] // 2] = 1.0  # (columns left of the centre, x < 0, on)
    return mirrors


@pytest.mark.parametrize("offset_mm", [0.0, 0.15, -0.3])
def test_a_half_on_dmd_splits_the_power_by_the_beams_share_on_each_side_of_the_edge(offset_mm):
    """At normal incidence the beam's centre lies ``offset_mm`` right of the edge between the on half (x < 0) and the off half:
    the on beam carries at most the Gaussian power left of the edge, ``erfc(sqrt(2) offset / w) / 2`` (``w`` the beam radius
    at the device), times fill factor x mirror reflectance; the off beam at most the rest (bounds: the lattice diffracts
    both). The engine shares the power on a midpoint grid of cells that never straddle a pixel edge: within 3e-4 of the
    share here."""
    surface = face(dmd(pattern=ModulatorPattern(content="binary", sha256=DIGEST)))
    result = run(surface, (0.0, 0.0, -1.0), at=(offset_mm, 0.0), patterns={DIGEST: _half_pattern()})
    rayleigh_mm = math.pi * 0.5 * 0.5 / (WAVELENGTH_NM * 1e-6)
    w = 0.5 * math.sqrt(1.0 + (30.0 / rayleigh_mm) ** 2)
    on_share = 0.5 * float(erfc(math.sqrt(2.0) * offset_mm / w))
    found = {}
    for arrival in arrivals(result):
        # (the on mirrors lean toward +x -y: their beam leaves toward +x -y, the off beam toward -x +y)
        found["on" if arrival.beam.direction[0] > 0.0 else "off"] = arrival
    assert set(found) == {"on", "off"}
    assert found["on"].detected_power_W is None and found["off"].detected_power_W is None
    assert found["on"].power_upper_bound_W == pytest.approx(on_share * DMD_FILL * DMD_R, abs=3e-4)
    assert found["off"].power_upper_bound_W == pytest.approx((1.0 - on_share) * DMD_FILL * DMD_R, abs=3e-4)
    assert np.allclose(found["on"].beam.direction, law_of_reflection((0.0, 0.0, -1.0), ON_NORMAL), atol=1e-12)
    assert np.allclose(found["off"].beam.direction, law_of_reflection((0.0, 0.0, -1.0), OFF_NORMAL), atol=1e-12)
    # (two mirror states across the beam: neither state's light is a Gaussian beam, nor has an optical path)
    assert not found["on"].ray_opl_defined and not found["off"].ray_opl_defined
    shares = {}
    for issue in result.issues:
        if issue.code == "TRANSMISSION_MAP_VARIES_ACROSS_BEAM":
            assert_facts(issue, variation_basis="MIRROR_STATES")
            shares[issue.numerical_context["mirror_state"]] = issue.numerical_context["state_share"]
    assert shares == pytest.approx({"on": on_share, "off": 1.0 - on_share}, abs=4e-4)
    assert diffraction_bounded(result)
    assert_ledger_closes(result)
    (line,) = result.power_budget.lines
    assert line.sinks == {"UNMODELLED_RESPONSE": pytest.approx(1.0, rel=1e-12)}  # (the incident power, booked once)


def test_without_a_mirror_reflectance_a_dmd_states_bounds_never_values():
    surface = face(dmd(pattern=ModulatorPattern(content="binary", sha256=DIGEST), mirror_reflectance=None))
    result = run(surface, (0.0, 0.0, -1.0), at=(0.15, 0.0), patterns={DIGEST: _half_pattern()})
    found = arrivals(result)
    assert len(found) == 2
    bounds = sorted(a.power_upper_bound_W for a in found)
    assert all(a.detected_power_W is None and a.beam.power_W is None for a in found)
    assert math.fsum(bounds) == pytest.approx(DMD_FILL, rel=1e-12)  # (each state's share x fill factor)
    assert MODULATOR_POWER_BOUNDED in causes(result)
    assert_ledger_closes(result)
    (line,) = result.power_budget.lines
    assert line.sinks == {"UNMODELLED_RESPONSE": pytest.approx(1.0, rel=1e-12)}  # (the incident power, booked once)


# --------------------------------------------------------------------------------------------- LCOS


def test_an_lcos_whose_fill_factor_is_below_1_bounds_every_beam_by_the_lattice_diffraction():
    """Pixel apertures with gaps between them are a lattice that spreads the light into orders lambda / pitch apart: a
    uniform phase 0 still reflects the beam specularly, but at most fill factor x reflectance of the light goes on in it, a
    bound; on a blazed pattern the orthogonal beam is bounded too. A fill factor of exactly 1 keeps them values."""
    uniform = run(face(lcos(fill_factor=LATTICE_FILL)), D_OBLIQUE)
    (arrival,) = arrivals(uniform)
    assert np.allclose(arrival.beam.direction, law_of_reflection(D_OBLIQUE, Z), atol=1e-15)
    assert arrival.detected_power_W is None and arrival.power_upper_bound_W == pytest.approx(LATTICE_FILL * LCOS_R, rel=1e-9)
    assert diffraction_bounded(uniform)
    (notice,) = [i for i in uniform.issues if i.numerical_context.get("cause") == MODULATOR_POWER_BOUNDED]
    assert len(notice.message) <= 220
    assert notice.numerical_context["power_upper_bound_W"] == pytest.approx(LATTICE_FILL * LCOS_R)
    assert notice.numerical_context["response_amplitude"] == 1.0
    assert_ledger_closes(uniform)
    whole = run(face(lcos()), D_OBLIQUE)
    assert arrivals(whole)[0].detected_power_W == pytest.approx(LCOS_R, rel=1e-9) and not causes(whole)

    surface = face(lcos(fill_factor=LATTICE_FILL, pattern=ModulatorPattern(content="phase_rad", sha256=DIGEST)))
    crossed = run(surface, (0.0, 0.0, -1.0), patterns={DIGEST: _blaze("x", 1.0)}, polarization=JonesVector.linear(_modulated_source_angle(90.0)))
    (orthogonal,) = arrivals(crossed)
    assert np.allclose(orthogonal.beam.direction, (0.0, 0.0, 1.0), atol=1e-15)
    assert orthogonal.detected_power_W is None and orthogonal.power_upper_bound_W == pytest.approx(LATTICE_FILL * LCOS_R, rel=1e-12)
    assert diffraction_bounded(crossed)
    assert_ledger_closes(crossed)


D_OBLIQUE = np.array([math.sin(30.0 * DEG), 0.0, -math.cos(30.0 * DEG)])


def test_an_lcos_showing_a_uniform_phase_0_reflects_like_an_ideal_mirror():
    """Oblique incidence, a polarization at 30 deg in the source frame and the modulated axis at 20 deg: the LCOS showing phase 0
    everywhere is an ideal metal mirror of power fill factor x reflectance (same direction, position, Gaussian beam and
    polarization)."""
    polarization = JonesVector.linear(30.0)
    device = run(face(lcos(modulated_polarization_angle_deg=20.0)), D_OBLIQUE, polarization=polarization)
    mirror = run(face(MirrorInteraction()), D_OBLIQUE, polarization=polarization)
    (a,), (b,) = arrivals(device), arrivals(mirror)
    assert np.allclose(a.beam.direction, b.beam.direction, atol=1e-15, rtol=0.0)
    assert np.allclose(a.beam.position_mm, b.beam.position_mm, atol=1e-12, rtol=0.0)
    assert np.allclose(a.beam.direction, law_of_reflection(D_OBLIQUE, Z), atol=1e-15)
    # (the pixel array, 4.1 beam radii across, truncates ~1e-12 of the beam the larger mirror does not)
    assert a.detected_power_W == pytest.approx(LCOS_FILL * LCOS_R * b.detected_power_W, rel=1e-9)
    assert a.beam.gaussian.waist_radius_x_mm == pytest.approx(b.beam.gaussian.waist_radius_x_mm, rel=1e-12)
    pa, pb = a.polarization_state, b.polarization_state
    assert (pa.s1, pa.s2, pa.s3) == pytest.approx((pb.s1, pb.s2, pb.s3), abs=1e-12)
    assert_ledger_closes(device)
    assert not causes(device)


def _field(arrival) -> np.ndarray:
    """The arrival's chief-ray polarization in the global frame (``E = J1 e1 + J2 e2``, unit length)."""
    j, basis = arrival.beam.polarization, arrival.beam.basis
    field = complex(*j.ex) * np.asarray(basis.e1) + complex(*j.ey) * np.asarray(basis.e2)
    return field / np.linalg.norm(field)


def test_an_lcos_showing_a_uniform_half_wave_retards_the_modulated_polarization():
    """A uniform phase pi on the modulated axis at 45 deg to a linear polarization along X turns it by 90 deg (a reflecting
    half-wave plate): at normal incidence the mirror reflects it along X, the device along Y, at the same power."""
    polarization = JonesVector.linear(_modulated_source_angle(0.0))
    half_wave = lcos(modulated_polarization_angle_deg=45.0, pattern=ModulatorPattern(content="phase_rad", uniform_value=math.pi))
    device = run(face(half_wave), (0.0, 0.0, -1.0), polarization=polarization)
    mirror = run(face(MirrorInteraction()), (0.0, 0.0, -1.0), polarization=polarization)
    (a,), (b,) = arrivals(device), arrivals(mirror)
    field_a, field_b = _field(a), _field(b)
    assert abs(field_b[0]) == pytest.approx(1.0, abs=1e-12) and abs(field_b[1]) == pytest.approx(0.0, abs=1e-12)
    assert abs(field_a[1]) == pytest.approx(1.0, abs=1e-12) and abs(field_a[0]) == pytest.approx(0.0, abs=1e-12)
    assert a.detected_power_W == pytest.approx(LCOS_FILL * LCOS_R, rel=1e-9)


def _blaze(axis: str, sign: float, period_px: int = 8) -> np.ndarray:
    """A phase ramp of ``period_px`` pixels, wrapped to [0, 2 pi), rising with ``sign`` along device +X (``axis`` "x") or +Y
    ("y"; rows run along -Y: row 0 is the top)."""
    rows, columns = np.mgrid[0:LCOS_COUNT[1], 0:LCOS_COUNT[0]]
    steps = sign * (columns if axis == "x" else -rows)
    return 2.0 * math.pi * np.mod(steps, period_px) / period_px


@pytest.mark.parametrize(("axis", "sign"), [("x", 1.0), ("x", -1.0), ("y", 1.0), ("y", -1.0)])
def test_a_blazed_lcos_ramp_steers_the_modulated_light_by_the_grating_equation(axis, sign):
    """Normal incidence, light polarized along the modulated axis: a ramp rising along +X by 2 pi per P pixels steers it toward
    +X with sin(theta) = lambda / (P pitch); a falling ramp toward -X; the same along Y. The ramp is one ramp across the beam,
    so the steered beam stays Gaussian with a defined optical path; its power is bounded (the steered order's share is a
    diffraction efficiency, not traced), never stated."""
    surface = face(lcos(pattern=ModulatorPattern(content="phase_rad", sha256=DIGEST)))
    result = run(surface, (0.0, 0.0, -1.0), patterns={DIGEST: _blaze(axis, sign)},
                 polarization=JonesVector.linear(_modulated_source_angle(0.0)))
    (arrival,) = arrivals(result)
    sine = WAVELENGTH_NM * 1e-6 / (8 * LCOS_PITCH)
    expected = np.array([sign * sine, 0.0, math.sqrt(1.0 - sine * sine)] if axis == "x" else [0.0, sign * sine, math.sqrt(1.0 - sine * sine)])
    assert np.allclose(arrival.beam.direction, expected, atol=1e-12, rtol=0.0)
    assert arrival.detected_power_W is None and arrival.power_upper_bound_W == pytest.approx(LCOS_FILL * LCOS_R, rel=1e-9)
    assert arrival.ray_opl_defined and arrival.beam.gaussian is not None
    assert MODULATOR_POWER_BOUNDED in causes(result) and diffraction_bounded(result)
    assert_ledger_closes(result)


def _modulated_source_angle(device_angle_deg: float) -> float:
    """The source-frame angle of a linear polarization along the device in-plane angle ``device_angle_deg`` for the source of
    ``run`` along -Z (its frame: local y = global +Y, local z = -Z, so local x = global -X)."""
    return 180.0 - device_angle_deg


def test_cavity_uses_each_paths_modulated_bound_even_when_the_second_beam_branches():
    """The first source is entirely modulated. The second sends 3/4 to the ramp and 1/4 to a specular branch."""
    from os_optics.local.cavity import _own_bound

    surface = face(lcos(fill_factor=LATTICE_FILL, pattern=ModulatorPattern(content="phase_rad", sha256=DIGEST)))
    device = EngineeringComponentSnapshot(instance_id="SLM", role="other_optical", pose=Pose3D(), surfaces=(surface,))
    sources = tuple(B.laser(name, wavelength_nm=WAVELENGTH_NM, power_W=1.0, waist_radius_mm=0.5, position=(0.0, 0.0, 30.0),
                            direction=(0.0, 0.0, -1.0), up=(0.0, 1.0, 0.0), polarization=JonesVector.linear(angle))
                    for name, angle in (("A", 0.0), ("B", 30.0)))
    project = ProjectSnapshot(name="two sources", components=(*sources, device), observations=(plane("D", 60.0, absorbing=True),))
    request = ValidationRequest(project=project, configuration=EngineConfiguration(run_layout=False, run_control=False))
    result = evaluate(request, patterns={DIGEST: _blaze("x", 1.0)})
    first, second = [p for p in result.paths if p.parent_path_id is None]
    maximum = LATTICE_FILL * LCOS_R
    assert _own_bound(first, result.issues)[1] == pytest.approx(maximum)
    assert _own_bound(second, tuple(reversed(result.issues)))[1] == pytest.approx(0.75 * maximum)
    branches = [i for i in result.issues if i.numerical_context.get("branched")]
    (branch,) = branches
    assert branch.numerical_context["path_id"] == second.path_id
    assert branch.numerical_context["power_upper_bound_W"] == pytest.approx(0.25 * maximum)
    assert _own_bound(second, branches)[1] == pytest.approx(1.0)
    assert_ledger_closes(result)


def test_the_orthogonal_polarization_stays_specular_with_its_power_known():
    """On the same blazed pattern, light polarized across the modulated axis is reflected specularly with fill factor x
    reflectance of its power and no modulated beam; at 45 deg the device splits the light: the orthogonal half specular and
    known, the modulated half steered and bounded."""
    surface = face(lcos(pattern=ModulatorPattern(content="phase_rad", sha256=DIGEST)))
    patterns = {DIGEST: _blaze("x", 1.0)}
    crossed = run(surface, (0.0, 0.0, -1.0), patterns=patterns, polarization=JonesVector.linear(_modulated_source_angle(90.0)))
    (arrival,) = arrivals(crossed)
    assert np.allclose(arrival.beam.direction, (0.0, 0.0, 1.0), atol=1e-15)
    assert arrival.detected_power_W == pytest.approx(LCOS_FILL * LCOS_R, rel=1e-12)
    assert arrival.ray_opl_defined
    assert MODULATOR_POWER_BOUNDED not in causes(crossed)
    assert_ledger_closes(crossed)

    split = run(surface, (0.0, 0.0, -1.0), patterns=patterns, polarization=JonesVector.linear(_modulated_source_angle(45.0)))
    found = sorted(arrivals(split), key=lambda a: a.beam.direction[0])
    assert len(found) == 2
    specular, steered = found
    assert np.allclose(specular.beam.direction, (0.0, 0.0, 1.0), atol=1e-15)
    assert specular.detected_power_W == pytest.approx(0.5 * LCOS_FILL * LCOS_R, rel=1e-12)
    assert steered.beam.direction[0] == pytest.approx(WAVELENGTH_NM * 1e-6 / (8 * LCOS_PITCH), rel=1e-12)
    assert steered.detected_power_W is None and steered.power_upper_bound_W == pytest.approx(0.5 * LCOS_FILL * LCOS_R, rel=1e-12)
    assert_ledger_closes(split)
    (line,) = split.power_budget.lines
    assert line.sinks["DETECTED"] == pytest.approx(0.5 * LCOS_FILL * LCOS_R, rel=1e-12)
    assert line.sinks["UNMODELLED_RESPONSE"] == pytest.approx(1.0 - 0.5 * LCOS_FILL * LCOS_R, rel=1e-12)


def test_a_pattern_that_is_not_one_ramp_leaves_no_gaussian_beam_and_no_optical_path():
    """A vortex (l = 5) across the beam: its mean ramp is ~0 (the light goes on specularly), its residual is far beyond the
    tolerance: the modulated light is not a Gaussian beam and its optical path is not defined; its power is bounded."""
    rows, columns = np.mgrid[0:LCOS_COUNT[1], 0:LCOS_COUNT[0]]
    x = (columns - (LCOS_COUNT[0] - 1) / 2.0) * LCOS_PITCH
    y = ((LCOS_COUNT[1] - 1) / 2.0 - rows) * LCOS_PITCH
    surface = face(lcos(pattern=ModulatorPattern(content="phase_rad", sha256=DIGEST)))
    result = run(surface, (0.0, 0.0, -1.0), patterns={DIGEST: 5.0 * np.arctan2(y, x)},
                 polarization=JonesVector.linear(_modulated_source_angle(0.0)))
    (arrival,) = arrivals(result)
    assert np.allclose(arrival.beam.direction, (0.0, 0.0, 1.0), atol=1e-9)
    assert not arrival.ray_opl_defined and not arrival.beam.gaussian.valid
    assert arrival.detected_power_W is None and arrival.power_upper_bound_W == pytest.approx(LCOS_FILL * LCOS_R, rel=1e-9)
    assert any(i.code == "TRANSMISSION_MAP_PHASE_STRUCTURE" for i in result.issues)
    assert_ledger_closes(result)


def test_without_a_reflectance_an_lcos_states_a_bound_never_a_value():
    result = run(face(lcos(reflectance=None)), D_OBLIQUE)
    (arrival,) = arrivals(result)
    assert arrival.detected_power_W is None and arrival.beam.power_W is None
    assert arrival.power_upper_bound_W == pytest.approx(LCOS_FILL, rel=1e-9)
    assert MODULATOR_POWER_BOUNDED in causes(result)
    assert_ledger_closes(result)


def test_drive_levels_without_a_response_at_the_wavelength_leave_the_modulated_light_untraced():
    """A pattern of drive levels whose device states no phase response at the light's wavelength: the direction of the
    modulated light is not known, so it is not traced (its power booked once as unmodelled); the orthogonal light goes on."""
    levels = np.zeros((LCOS_COUNT[1], LCOS_COUNT[0]))
    levels[:, ::2] = 128.0
    other = (ModulatorLinearResponse(wavelength_nm=633.0, levels=256, stroke_rad=2.0 * math.pi, data_kind="assumed"),)
    surface = face(lcos(pattern=ModulatorPattern(content="levels", sha256=DIGEST), responses=other))
    result = run(surface, (0.0, 0.0, -1.0), patterns={DIGEST: levels}, polarization=JonesVector.linear(_modulated_source_angle(45.0)))
    (arrival,) = arrivals(result)
    assert np.allclose(arrival.beam.direction, (0.0, 0.0, 1.0), atol=1e-15)
    assert arrival.detected_power_W == pytest.approx(0.5 * LCOS_FILL * LCOS_R, rel=1e-12)
    assert MODULATOR_BEAM_NOT_FOLLOWED in causes(result)
    assert_ledger_closes(result)


def test_a_beam_of_open_polarization_on_a_patterned_lcos_bounds_each_beam_by_its_whole_power(monkeypatch):
    """A beam whose Jones vector holds the right magnitudes with an arbitrary relative phase (``polarization_open``, as behind
    a TE / TM grating response) meets a blazed LCOS. Its Jones vector here lies along the modulated axis, so the placeholder
    phase would put nothing in the orthogonal component; but either component may carry all of the light: both beams are
    followed, each bounded by fill factor x reflectance of the whole incident power, never dropped on a zero estimate."""
    from os_optics.optics.rays.tracer import Tracer

    original = Tracer._do_modulator

    def open_polarization(self, pk, surf, h, inter):
        pk.polarization_open = True
        return original(self, pk, surf, h, inter)

    monkeypatch.setattr(Tracer, "_do_modulator", open_polarization)
    surface = face(lcos(pattern=ModulatorPattern(content="phase_rad", sha256=DIGEST)))
    result = run(surface, (0.0, 0.0, -1.0), patterns={DIGEST: _blaze("x", 1.0)}, polarization=JonesVector.linear(_modulated_source_angle(0.0)))
    found = sorted(arrivals(result), key=lambda a: a.beam.direction[0])
    assert len(found) == 2
    specular, steered = found
    assert np.allclose(specular.beam.direction, (0.0, 0.0, 1.0), atol=1e-15)
    assert steered.beam.direction[0] == pytest.approx(WAVELENGTH_NM * 1e-6 / (8 * LCOS_PITCH), rel=1e-12)
    for arrival in found:
        assert arrival.detected_power_W is None and arrival.power_upper_bound_W == pytest.approx(LCOS_FILL * LCOS_R, rel=1e-12)
    assert_ledger_closes(result)


def test_the_run_records_a_sampled_phase_fit_and_keeps_the_residual_threshold():
    surface = face(lcos(pattern=ModulatorPattern(content="phase_rad", sha256=DIGEST)))
    blaze = _blaze("x", 1.0)
    for structured in (False, True):
        phase = blaze.copy()
        if structured:
            phase[:, :LCOS_COUNT[0] // 2] += 1.0
        result = run(surface, (0.0, 0.0, -1.0), patterns={DIGEST: phase}, cfg=NumericalConfig(max_spot_pixels=1024),
                     polarization=JonesVector.linear(_modulated_source_angle(0.0)))
        (arrival,) = arrivals(result)
        (notice,) = [i for i in result.issues if i.numerical_context.get("cause") == MODULATOR_POWER_BOUNDED]
        facts = notice.numerical_context
        assert len(notice.message) <= 220 and notice.suggested_action
        assert facts["beam"] == "MODULATED" and facts["reason"] == MODULATOR_DIFFRACTION_IN_ANALYSIS
        assert facts["phase_ramp_samples"] <= facts["max_spot_pixels"] == 1024 < facts["spot_pixels"]
        assert facts["phase_ramp_stride"] > 1
        assert arrival.ray_opl_defined == (not structured)
        assert arrival.beam.gaussian.valid == (not structured)
        if not structured:
            assert arrival.beam.direction[0] == pytest.approx(WAVELENGTH_NM * 1e-6 / (8 * LCOS_PITCH), rel=1e-12)
        assert_ledger_closes(result)


def test_constant_level_without_a_phase_response_keeps_the_drive_setting_on_the_bound():
    other = (ModulatorLinearResponse(wavelength_nm=633.0, levels=256, stroke_rad=2.0 * math.pi, data_kind="assumed"),)
    surface = face(lcos(pattern=ModulatorPattern(content="levels", uniform_value=42.0), responses=other))
    result = run(surface, D_OBLIQUE)
    (notice,) = [i for i in result.issues if i.numerical_context.get("cause") == MODULATOR_POWER_BOUNDED]
    assert len(notice.message) <= 220
    assert notice.numerical_context["drive_level"] == 42
    assert notice.numerical_context["wavelength_nm"] == WAVELENGTH_NM
    assert "response_amplitude" not in notice.numerical_context
