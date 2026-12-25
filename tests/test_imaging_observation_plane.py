"""Imaging on the observation plane itself (``image_plane`` OBSERVATION): a cone of light against closed forms, a lens against
``sensor_imaging``, and a mirror system that analysis does not take."""

from __future__ import annotations

import importlib
import math

import numpy as np
import pytest
from scipy import special

from os_optics.errors.status import QuantityState
from os_optics.local import sensor_imaging
from os_optics.results import load_run
from os_optics.results.imaging_trace import FieldRays, launch_grid

from local_helpers import catalog_document, quat_multiply, run
from test_imaging import _hyperbolic, _lens_project
from test_imaging_polychromatic import WAVES, _two_line_singlet
from test_paraxial_mirrors_compounds import _cassegrain
from through_focus_cases import FACING, assert_same_analysis, evaluated, tilted_lens, turned

NM = 587.5618
CURVES = ("mtf_tangential", "mtf_sagittal")
PLANE = {"image_plane": "OBSERVATION"}


@pytest.fixture(scope="module")
def results():
    """A singlet along x whose image plane has its normal along x."""

    return load_run(run(_lens_project(_hyperbolic(8.0, 40.0, NM), waist_mm=1.0)))


def _cone(monkeypatch, sine, incidence_deg, azimuth_deg=0.0, uniform_on_plane=False, lines={NM: (0.0, 0.0, 0.0)}):
    """A focused cone with an aberration-free, uniformly filled round pupil, at an angle to the plane's normal (x). ``lines`` gives the
    offset (mm) of each wavelength's focus."""

    t, p = math.radians(incidence_deg), math.radians(azimuth_deg)
    beam = np.array([math.cos(t), math.sin(t) * math.cos(p), math.sin(t) * math.sin(p)])
    first = np.array([-math.sin(t), math.cos(t) * math.cos(p), math.cos(t) * math.sin(p)])
    second = np.cross(beam, first)

    def trace(results, monitor, source, preferred, count, radius, crossing):
        grid = launch_grid(count, radius)
        x, y = sine * grid.offsets.T / radius
        directions = np.sqrt(1.0 - x * x - y * y)[:, None] * beam + x[:, None] * first + y[:, None] * second
        size, centre = len(x), np.array([0.0, 0.3, -0.2])
        # (a pupil that is uniform in the direction cosines on the plane has an exact transfer there)
        light = directions[:, 0] / (directions @ beam) if uniform_on_plane else np.ones(size)
        return {nm: FieldRays(
            source_id=source, wavelength_nm=nm, path_id=f"{source}#{k}", crossing_index=0, crossings=1, grid=grid, arrived=np.ones(size, dtype=bool),
            points=np.tile(centre + offset, (size, 1)), directions=directions, opl=np.full(size, 42.0), opl_defined=True, chief_point=centre + offset,
            chief_direction=beam, previous_point=centre + offset - 40.0 * beam, medium_index=1.0, source_jones=np.array([1.0, 0.0], dtype=complex),
            path_power_W=0.001, irradiance=light) for k, (nm, offset) in enumerate(lines.items())}

    monkeypatch.setattr(importlib.import_module("os_optics.results.imaging"), "_trace", trace)


def _round_pupil(frequency, sine):
    v = np.clip(np.asarray(frequency) * NM * 1e-6 / (2.0 * sine), 0.0, 1.0)
    return 2.0 / math.pi * (np.arccos(v) - v * np.sqrt(1.0 - v * v))


@pytest.mark.parametrize("uniform_on_plane, tolerance", [(True, 1.5e-3), (False, 2.5e-3)])
@pytest.mark.parametrize("incidence_deg", [0.0, 14.4, 45.0, 60.0])
def test_a_cone_at_an_angle_keeps_its_sagittal_transfer_and_loses_the_tangential_by_the_cosine(
        monkeypatch, results, incidence_deg, uniform_on_plane, tolerance):
    """The rim of the cone projects onto the plane as an ellipse with axes ``sin`` and ``sin cos(incidence)``, so the transfer of a pupil
    filled evenly there is the round pupil's, with the tangential frequency stretched by the inverse cosine. Without the plane option
    the two curves are equal."""

    sine, cosine = 0.0625, math.cos(math.radians(incidence_deg))
    f = np.array([0.0, 2.0, 5.0, 10.0, 25.0, 50.0, 75.0, 100.0, 150.0, 200.0])
    asked = {"launch_grid": 160, "launch_radius_beam_radii": 1, "convergence": False, "frequencies_cyc_per_mm": f.tolist()}
    _cone(monkeypatch, sine, incidence_deg, 30.0, uniform_on_plane)
    doc = results.imaging("image", {**asked, **PLANE})
    for name, exact in zip(CURVES, (_round_pupil(f / cosine, sine), _round_pupil(f, sine)), strict=True):
        q = doc.quantity("SRC#0." + name)
        assert q.state is QuantityState.KNOWN and q.convergence.method.value == "NONE"
        assert np.abs(np.array(doc.arrays[q.values_ref]) - exact).max() < tolerance, (name, np.array(doc.arrays[q.values_ref]) - exact)
    assert doc.quantity("SRC#0.strehl_ratio").value == pytest.approx(1.0, abs=1e-6)
    assert doc.quantity("SRC#0.image_space_na").value == pytest.approx(sine, rel=0.01)
    if not uniform_on_plane:
        across = results.imaging("image", asked)
        for name in CURVES:
            assert np.abs(np.array(across.arrays["SRC#0." + name]) - _round_pupil(f, sine)).max() < tolerance


def test_the_image_is_the_flux_per_area_of_the_plane_in_stated_axes(monkeypatch, results):
    """The Airy pattern stretched along the plane of incidence, with the axes named in the plane's own (u, v)."""

    incidence, azimuth, sine = 40.0, 30.0, 0.02
    _cone(monkeypatch, sine, incidence, azimuth)
    doc = results.imaging("image", {**PLANE, "launch_grid": 128, "launch_radius_beam_radii": 1, "convergence": False, "include_psf_map": True})
    rays, record = doc.arrays["SRC#0.rays"], doc.arrays["SRC#0.psf"]
    frame = results._observation("image").plane
    plane = rays["plane"]
    assert plane["image_plane"] == "OBSERVATION" and plane["normal"] == pytest.approx(frame.normal, abs=1e-9)
    assert plane["incidence_deg"] == pytest.approx(incidence, abs=1e-6)
    for name in ("tangential", "sagittal"):
        u, v = plane[name + "_axis_uv"]
        assert math.hypot(u, v) == pytest.approx(1.0)
        if name == "tangential":
            assert u * np.array(frame.u_axis) + v * np.array(frame.v_axis) == pytest.approx(rays["tangential_axis"], abs=1e-9)
    # The plane of incidence holds the normal and the beam.
    beam = np.array(rays["image_axis"])
    assert abs(np.linalg.det([beam, frame.normal, rays["tangential_axis"]])) < 1e-9
    assert np.array(rays["tangential_axis"]) @ np.array(frame.normal) == pytest.approx(0.0, abs=1e-9)
    cosine = math.cos(math.radians(incidence))
    a, b = np.meshgrid(record["axis_um"], record["axis_um"])
    k = 2.0 * math.pi * sine / (NM * 1e-3)
    r = np.maximum(k * np.hypot(a * cosine, b), 1e-9)
    airy = cosine * k * k / (4.0 * math.pi) * (2.0 * special.j1(r) / r) ** 2
    assert np.abs(np.array(record["map_per_um2"]) - airy).max() < 0.012 * airy.max()
    # Sixteen Airy radii of the longer direction.
    assert record["half_width_um"] == pytest.approx(16.0 * 0.61 * NM * 1e-3 / sine / cosine, rel=0.02)
    assert doc.analysis_version == "1.5" and "flux through that plane" in doc.arrays["conventions"]["plane"]
    assert any("observation plane itself" in text for m in doc.models for text in m.assumptions)


def test_lateral_colour_keeps_its_place_on_a_tilted_detector(monkeypatch):
    """The second line's focus lies 12 um along the detector's u and -9 um along its v axis. The combined map shows it there, read in the
    stated axes."""

    lens = load_run(run(_two_line_singlet()))
    frame = lens._observation("image").plane
    u, v = np.array(frame.u_axis), np.array(frame.v_axis)
    incidence, sine, weights = 40.0, 0.0625, (1.0, 2.0)
    _cone(monkeypatch, sine, incidence, 30.0, lines={WAVES[0]: np.zeros(3), WAVES[1]: 0.012 * u - 0.009 * v})
    doc = lens.imaging("image", {**PLANE, "polychromatic": True, "polychromatic_psf": True, "wavelengths_nm": WAVES,
                                 "spectral_weights": weights, "launch_grid": 128, "launch_radius_beam_radii": 1, "convergence": False})
    plane, record = doc.arrays["SRC#poly.rays"]["plane"], doc.arrays["SRC#poly.psf"]
    a, b = np.meshgrid(record["axis_um"], record["axis_um"])
    at_u, at_v = (a * t + b * s for t, s in zip(plane["tangential_axis_uv"], plane["sagittal_axis_uv"], strict=True))
    along = np.array(doc.arrays["SRC#poly.rays"]["tangential_axis"])
    across = np.array(doc.arrays["SRC#poly.rays"]["sagittal_axis"])
    cosine, expected = math.cos(math.radians(incidence)), 0.0
    for nm, weight, (du, dv) in zip(WAVES, weights, ((0.0, 0.0), (12.0, -9.0)), strict=True):
        x, y = (((at_u - du) * (u @ e) + (at_v - dv) * (v @ e)) for e in (along, across))
        k = 2.0 * math.pi * sine / (nm * 1e-3)
        r = np.maximum(k * np.hypot(x * cosine, y), 1e-9)
        expected = expected + weight / 3.0 * cosine * k * k / (4.0 * math.pi) * (2.0 * special.j1(r) / r) ** 2
    assert np.abs(np.array(record["map_per_um2"]) - expected).max() < 0.015 * expected.max()


def test_light_from_both_sides_of_the_plane_forms_no_image(monkeypatch, results):
    _cone(monkeypatch, 0.0625, 88.0)
    doc = results.imaging("image", {**PLANE, "launch_grid": 32, "launch_radius_beam_radii": 1, "convergence": False})
    q = doc.quantity("SRC#0.mtf_tangential")
    assert (q.state, q.reason, q.values_ref) == (QuantityState.OUT_OF_MODEL_SCOPE, "IMAGE_PLANE_GRAZED", None)


# --------------------------------------------------------------------------------------------------- traced systems


LEAN = 25.0
SENSORS = {"facing the light": FACING["along"], "leaning": turned(1, LEAN), "leaning the other way, against the light": tuple(
    quat_multiply(turned(1, -LEAN), FACING["against"]))}


@pytest.mark.parametrize("sensor", SENSORS)
def test_a_lens_agrees_with_sensor_imaging_on_the_sensor(sensor):
    """The example lens on axis in two colours. ``sensor_imaging`` sums pairs of rays and needs no map. The two analyses take different
    reference points, which the modulus does not show."""

    document = tilted_lens(fields=(0.0,), sensor=SENSORS[sensor])
    lamp = next(c for c in document["components"] if c["instance_id"] == "F0")
    lamp["source_model"]["polarization"] = {"kind": "UNPOLARIZED"}  # the light sensor_imaging assumes
    f, lines, weights = [5.0, 25.0, 50.0], (486.13, 587.56), (1.0, 2.0)
    direct = sensor_imaging(document, {
        "observation_id": "sensor", "optical_axis": [0, 0, 1], "azimuth_axis": [1, 0, 0], "reference_wavelength_nm": 587.56, "pupil_samples": [129],
        "spectrum": [{"wavelength_nm": nm, "weight": w} for nm, w in zip(lines, weights, strict=True)], "relative_illumination": False,
        "fields": [{"field_id": "axis", "angle_deg": 0, "azimuth_deg": 0}], "frequencies_cyc_per_mm": f}, catalog=catalog_document())
    row = direct["positions"][0]["fields"][0]
    asked = {"polychromatic": True, "spectral_normalization": "TRANSMITTED_FLUX", "wavelengths_nm": lines, "spectral_weights": weights,
             "launch_grid": 100, "psf_half_width_um": 40.0, "convergence": False, "frequencies_cyc_per_mm": f}
    lens = evaluated(document)
    doc = lens.imaging("sensor", {**asked, **PLANE})
    expected = [np.array([m[axis]["numerical"]["values"][0] for m in row["mtf"]]) for axis in ("meridional", "sagittal")]
    for curve, exact in zip(CURVES, expected, strict=True):
        assert doc.quantity("F0#poly." + curve).state is QuantityState.KNOWN
        assert np.abs(np.array(doc.arrays["F0#poly." + curve]) - exact).max() < 2.5e-3, (curve, exact, doc.arrays["F0#poly." + curve])
    plane = doc.arrays["F0#poly.rays"]["plane"]
    assert plane == doc.arrays["F0#0.rays"]["plane"]
    assert plane["incidence_deg"] == pytest.approx(row["chief_ray"]["incidence_deg"], abs=0.05)
    if sensor == "leaning":
        # Across the light the tangential curve is another one.
        across = np.array(lens.imaging("sensor", asked).arrays["F0#poly.mtf_tangential"])
        assert (across - expected[0])[-1] > 0.05


def test_a_mirror_telescope_on_a_tilted_detector():
    """The two-mirror system of 1200 mm focal length, stopped down to its diffraction limit, on a detector 40 degrees off its axis."""

    document = _cassegrain(waist_mm=5.0)
    pose = document["observations"][0]["pose"]
    pose["quaternion_wxyz"] = list(quat_multiply(turned(1, 40.0), tuple(pose["quaternion_wxyz"])))
    f = [0.0, 2.0, 4.0, 8.0, 12.0]
    doc = load_run(run(document)).imaging("image", {**PLANE, "crossing_index": 2, "launch_radius_beam_radii": 1.2, "launch_grid": 96,
                                                    "convergence": False, "frequencies_cyc_per_mm": f})
    sine, cosine = 6.0 / 1200.0, math.cos(math.radians(40.0))
    assert doc.arrays["SRC#0.rays"]["plane"]["incidence_deg"] == pytest.approx(40.0, abs=1e-6)
    for name, scale in zip(CURVES, (cosine, 1.0), strict=True):
        v = np.array(f) / scale * 633e-6 / (2.0 * sine)
        exact = 2.0 / math.pi * (np.arccos(v) - v * np.sqrt(1.0 - v * v))
        assert doc.quantity("SRC#0." + name).state is QuantityState.KNOWN
        assert np.abs(np.array(doc.arrays["SRC#0." + name]) - exact).max() < 5e-3, (name, doc.arrays["SRC#0." + name], exact)


def test_through_focus_reads_the_moved_detector():
    """Positions that share a trace give what a run with the leaning detector there gives."""

    from through_focus_cases import COARSE, fresh

    document = tilted_lens(fields=(0.0,), sensor=turned(1, 10.0))
    imaging = {**COARSE, **PLANE, "launch_grid": 40, "polychromatic": True, "polychromatic_psf": True}
    report = evaluated(document).through_focus_imaging("sensor", {"focus_offsets_mm": [0.03], "imaging": imaging})
    (position,) = report["positions"]
    assert position["execution"]["path"] == "SHARED" and "F0#poly.psf" in position["analysis"]["arrays"]
    assert_same_analysis(position["analysis"], fresh(document, "sensor", 0.03, imaging))
