"""What a sensor-imaging caller may choose freely: one density or several, with or without tolerances, any set of directions and sensor
positions, shared or separate traces, and the assembly whose focal length serves as reference."""

from __future__ import annotations

import math

import numpy as np
import pytest

from os_optics import ValidationRequest
from os_optics.optics.surfaces.sag import sag
from os_optics.results import sensor_imaging
from os_optics.results.sensor_imaging import MTF_AXES, unavailable_quantities
from os_optics.results.sequential import axial_extent, sequential_train
from sensor_imaging_cases import LINES, asymmetric, ask, objective

GREEN = ((587.56, 1.0),)


def fixed(*fields, **options):
    """A request without tolerances."""

    request = ask(*fields, **options)
    del request["convergence"]
    return request


def first_order(*fields, **options):
    """Chief rays, focal length, F-number, distortion and geometry only."""

    return fixed(*fields, samples=(16,), relative_illumination=False, **options) | {"mtf": False}


def rows(doc, position=0):
    return {row["field_id"]: row for row in doc["positions"][position]["fields"]}


def measured(row):
    """Every quantity of a field that has a density series."""

    light = row["relative_illumination"]
    return [*(m[axis] for m in row["mtf"] for axis in MTF_AXES), light, light["projected_irradiance"]]


# ------------------------------------------------------------------------------------------------- densities and tolerances


@pytest.mark.parametrize("samples", [(64,), (128,), (40, 64, 100)])
def test_a_measurement_without_tolerances_gives_every_density_and_claims_no_convergence(samples):
    doc = sensor_imaging(asymmetric(), fixed((8, 0), (8, 180), samples=samples, colour_evidence=True))
    for row in rows(doc).values():
        assert [level["pupil_samples"] for level in row["levels"]] == list(samples)
        for quantity in measured(row):
            assert (quantity["status"], quantity["cause"], quantity["reason"]) == ("UNAVAILABLE", "NUMERICAL", "CONVERGENCE_NOT_CHECKED")
            series = quantity["numerical"]
            assert "value" not in quantity and series["pupil_samples"] == list(samples) and all(v > 0 for v in series["values"])
            assert series["tolerance"] is None and series["converged"] is None
    assert unavailable_quantities(doc) == []


def test_a_density_reads_the_same_alone_and_among_others():
    several = rows(sensor_imaging(asymmetric(), fixed((8, 0), samples=(40, 64), lines=GREEN)))["8/0"]
    for k, samples in enumerate((40, 64)):
        alone = rows(sensor_imaging(asymmetric(), fixed((8, 0), samples=(samples,), lines=GREEN)))["8/0"]
        assert [q["numerical"]["values"][0] for q in measured(alone)] == [q["numerical"]["values"][k] for q in measured(several)]


@pytest.mark.parametrize("tolerance, checked", [({"mtf_absolute": 0.9}, "mtf"), ({"relative_illumination_absolute": 0.9}, "light")])
def test_one_tolerance_checks_one_quantity_and_leaves_the_other_measured(tolerance, checked):
    doc = sensor_imaging(asymmetric(), {**fixed((5, 0), samples=(33, 48, 65), lines=GREEN), "convergence": tolerance})
    row = rows(doc)["5/0"]
    *transfers, light, irradiance = measured(row)
    settled, open_ = (transfers, [light, irradiance]) if checked == "mtf" else ([light, irradiance], transfers)
    assert {q["status"] for q in settled} == {"MODELED"} and {q["reason"] for q in open_} == {"CONVERGENCE_NOT_CHECKED"}
    assert all(q["numerical"]["pupil_samples"] == [33, 48, 65] for q in open_)
    assert unavailable_quantities(doc) == []


def test_unknown_and_blocked_numbers_stay_missing_without_tolerances():
    unstated = objective()
    del unstated["project"]["materials"][2]["absorption_coefficient_per_mm"]
    opaque = {"instance_id": "cap", "pose": {"position_mm": [0, 0, -5]}, "surfaces": [
        {"surface_id": "disc", "geometry": "plane", "origin_mm": [0, 0, 0], "normal": [0, 0, 1], "aperture": {"shape": "circle", "radius_mm": 9.0},
         "interaction": {"kind": "absorber"}}]}
    for request, options, reason in ((unstated, {}, "BULK_LOSS_NOT_ESTABLISHED"), (objective(), {"shifts": (3.0,)}, "PHASE_UNDERSAMPLED"),
                                     (objective(extra=[opaque]), {}, "FIELD_BLOCKED")):
        doc = sensor_imaging(request, fixed((0, 0), samples=(17,), lines=GREEN, relative_illumination=False, **options))
        assert {why for _, _, why in unavailable_quantities(doc)} == {reason}
        assert rows(doc, 0)["0/0"]["mtf"][0]["sagittal"]["reason"] == reason
    lossless = sensor_imaging(unstated, fixed((0, 0), samples=(33,), lines=GREEN, bulk_loss=False))
    assert unavailable_quantities(lossless) == [] and lossless["model"]["throughput"]["bulk"] is False


def test_a_density_without_a_reading_is_named_and_never_hidden_by_the_others():
    request = fixed((5, 0), samples=(16, 48, 64), shifts=(0.4,), lines=GREEN)
    doc = sensor_imaging(objective(), request)
    row = rows(doc)["5/0"]
    *transfers, light, irradiance = measured(row)
    for quantity in transfers:
        assert (quantity["status"], quantity["cause"], quantity["reason"]) == ("UNAVAILABLE", "NUMERICAL", "PHASE_UNDERSAMPLED")
        values, (gap,) = quantity["numerical"]["values"], quantity["numerical"]["missing"]
        assert values[0] is None and min(values[1:]) > 0
        assert (gap["pupil_samples"], gap["cause"], gap["reason"], gap["message"]) == (16, "NUMERICAL", "PHASE_UNDERSAMPLED", quantity["message"])
    # The illumination has no phase, so each of its densities has a reading.
    assert all(q["reason"] == "CONVERGENCE_NOT_CHECKED" and q["numerical"]["missing"] == [] for q in (light, irradiance))
    assert unavailable_quantities(doc) == [(0.4, "5/0", "PHASE_UNDERSAMPLED")] * len(MTF_AXES)
    # A comparison needs its last two densities. The coarse one stays listed.
    compared = sensor_imaging(objective(), {**request, "convergence": {"mtf_absolute": 0.05, "relative_illumination_absolute": 0.05}})
    assert unavailable_quantities(compared) == []
    for quantity in measured(rows(compared)["5/0"])[:-2]:
        assert quantity["status"] == "MODELED" and [gap["pupil_samples"] for gap in quantity["numerical"]["missing"]] == [16]


def test_an_illumination_without_an_axial_reference_says_so_at_each_density():
    disc = {"instance_id": "cap", "pose": {"position_mm": [0, 0, -100]}, "surfaces": [
        {"surface_id": "disc", "geometry": "plane", "origin_mm": [0, 0, 0], "normal": [0, 0, 1], "aperture": {"shape": "circle", "radius_mm": 9.0},
         "interaction": {"kind": "absorber"}}]}
    doc = sensor_imaging(objective(extra=[disc]), fixed((10, 0), samples=(24, 33), lines=GREEN) | {"mtf": False})
    light = rows(doc)["10/0"]["relative_illumination"]
    assert light["reason"] == "NO_AXIS_REFERENCE" and light["numerical"]["values"] == [None, None]
    assert [(gap["pupil_samples"], gap["reason"]) for gap in light["numerical"]["missing"]] == [(24, "NO_AXIS_REFERENCE"), (33, "NO_AXIS_REFERENCE")]
    assert min(light["projected_irradiance"]["numerical"]["values"]) > 0 and light["projected_irradiance"]["reason"] == "CONVERGENCE_NOT_CHECKED"
    assert unavailable_quantities(doc) == [(0.0, "10/0", "NO_AXIS_REFERENCE")]


# ------------------------------------------------------------------------------------------------- directions


@pytest.mark.parametrize("radii", [(0.4, 0.7, 0.85, 1.0), (0.2, 0.4, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0)], ids=["17 directions", "37 directions"])
def test_any_set_of_directions_can_be_split_between_requests(radii):
    """Illumination refers to the assembly's own axis, which every request measures. No request needs an axial field for it."""

    fields = [(0, 0), *((round(10 * r, 6), azimuth) for r in radii for azimuth in (0, 90, 180, 270))]
    assert len(fields) == 4 * len(radii) + 1
    choice = {"samples": (32,), "lines": GREEN}
    whole = sensor_imaging(asymmetric(), fixed(*fields, **choice))
    parts = [sensor_imaging(asymmetric(), fixed(*some, **choice)) for some in (fields[:9], fields[9:])]
    assert {k: v for part in parts for k, v in rows(part).items()} == rows(whole)
    assert unavailable_quantities(whole) == []


# ------------------------------------------------------------------------------------------------- sensor positions

SHIFTS = (0.03, -0.041, 0.0, 0.007)


@pytest.mark.parametrize("tilt_deg", [0.0, 2.0])
def test_shared_rays_equal_a_separate_trace_of_every_position(tilt_deg):
    """Positions in any order and at uneven steps. Illumination, distortion and chief rays are traced per position either way. The transfer
    keeps a second-order trace of the partner rays' aiming error, below 1e-8 here."""

    request = asymmetric()
    half = math.radians(tilt_deg) / 2
    request["project"]["observations"][0]["pose"]["quaternion_wxyz"] = [math.cos(half), math.sin(half), 0, 0]
    asked = fixed((10, 0), (7, 90), samples=(64,), shifts=SHIFTS, lines=GREEN if tilt_deg else LINES[::2], colour_evidence=True)
    shared, separate = (sensor_imaging(request, {**asked, "reuse_rays": reuse}) for reuse in (True, False))
    assert [len(field["traces"]) for field in shared["fields"]] == [1, 1] and [len(field["traces"]) for field in separate["fields"]] == [4, 4]
    assert [p["sensor_shift_mm"] for p in shared["positions"]] == list(SHIFTS)
    for k in range(len(SHIFTS)):
        a, b = rows(shared, k), rows(separate, k)
        for name in a:
            for one, two in zip(measured(a[name]), measured(b[name]), strict=True):
                assert one["numerical"]["values"] == pytest.approx(two["numerical"]["values"], rel=0, abs=1e-7)
            for one, two in zip(a[name]["levels"][0]["colours"], b[name]["levels"][0]["colours"], strict=True):
                assert one["transfer"][0]["sagittal"] == pytest.approx(two["transfer"][0]["sagittal"], rel=0, abs=1e-7)
            for part in ("value", "across", "magnitude"):
                one, two = (r[name]["distortion"]["measured_focal_length"][part] for r in (a, b))
                assert one == pytest.approx(two, rel=0, abs=1e-12)
            assert a[name]["chief_ray"]["value"] == pytest.approx(b[name]["chief_ray"]["value"], rel=0, abs=1e-12)


def rippled(amplitude_mm=0.002, radius_mm=6.0):
    """Coefficients A4 to A16 of a ripple ``r^4 T(r^2)`` with a shifted Chebyshev polynomial ``T`` of degree 6. Its terms cancel: each is
    thousands of times larger than the ripple."""

    polynomial = np.polynomial.Chebyshev([0] * 6 + [1], domain=[0.0, 1.0]).convert(kind=np.polynomial.Polynomial).coef
    return tuple(float(amplitude_mm * c / radius_mm ** (2 * k + 4)) for k, c in enumerate(polynomial))


@pytest.mark.parametrize("coefficients", [rippled(), rippled(-0.02), (1e-3, -2e-5, 1e-7)])
@pytest.mark.parametrize("conic, curvature", [(0.0, 0.05), (-3.0, -0.1), (0.8, 0.09)])
def test_the_span_of_an_asphere_holds_its_profile_and_stays_close(coefficients, conic, curvature):
    request = objective()
    face = request["project"]["components"][2]["surfaces"][1]
    face.update(curvature_per_mm=curvature, conic=conic, aspheric_coefficients=list(coefficients))
    train = sequential_train(ValidationRequest.model_validate(request), "sensor")
    surface, r = train.faces[-1], np.linspace(0.0, 6.0, 40001)
    height = sag(surface, r * r)[0]
    extent = axial_extent(surface, surface.origin, surface.normal, 1e-9)
    assert extent.low <= height.min() and extent.high >= height.max()
    assert extent.high - extent.low < np.ptp(height) + 5e-3


def test_a_strong_asphere_before_the_sensor_does_not_prevent_sharing():
    """The sizes of the terms add up to 39 mm, more than the 10 mm to the sensor. The face stays within 1 mm of its vertex plane."""

    request = asymmetric()
    face = request["project"]["components"][2]["surfaces"][1]
    face["aspheric_coefficients"] = [a + b for a, b in zip(face["aspheric_coefficients"], rippled(), strict=True)]
    assert sum(abs(a) * 6.0 ** (2 * k + 4) for k, a in enumerate(face["aspheric_coefficients"])) > 30
    asked = fixed((5, 0), samples=(48,), shifts=(-0.02, 0.0, 0.03), lines=GREEN)
    shared, separate = (sensor_imaging(request, {**asked, "reuse_rays": reuse}) for reuse in (True, False))
    assert len(shared["fields"][0]["traces"]) == 1 and len(separate["fields"][0]["traces"]) == 3
    for k in range(3):
        for one, two in zip(measured(rows(shared, k)["5/0"]), measured(rows(separate, k)["5/0"]), strict=True):
            assert one["numerical"]["values"] == pytest.approx(two["numerical"]["values"], rel=0, abs=1e-7)


def test_geometry_at_a_shift_is_the_built_one_plus_the_shift():
    """``geometry`` describes the sensor as built. A lens on a perpendicular sensor gains the shift in both sensor distances."""

    def at(shift):
        request = asymmetric()
        request["project"]["observations"][0]["pose"]["position_mm"][2] += shift
        return sensor_imaging(request, first_order((0, 0)))["geometry"]

    built, moved = at(0.0), at(-0.25)
    for place, name in (("track_length", "first_vertex_mm"), ("rear_clearance", "vertex_back_distance_mm")):
        assert moved[place][name] == pytest.approx(built[place][name] - 0.25, abs=1e-12)


# ------------------------------------------------------------------------------------------------- focal length


def test_focal_quantities_are_as_built_and_a_centred_reference_is_the_callers_choice():
    """The same lens without its tilts and decentres is another Project. Its focal length can serve as the reference for distortion."""

    tilted = objective(polymer={"x": 0.4, "tilt_y_deg": 5.0})
    centred, built = (sensor_imaging(request, first_order((0, 0))) for request in (objective(), tilted))
    assert unavailable_quantities(centred) == unavailable_quantities(built) == []
    assert "mtf" not in rows(centred)["0/0"] and "relative_illumination" not in rows(centred)["0/0"]
    f0, f = centred["focal_length"]["value"], built["focal_length"]["value"]
    assert abs(f - f0) > 0.01 and built["f_number"]["value"] != pytest.approx(centred["f_number"]["value"], rel=1e-4)
    doc = sensor_imaging(tilted, first_order((8, 0), prescribed_focal_length_mm=f0))
    distortion = rows(doc)["8/0"]["distortion"]
    assert distortion["measured_focal_length"]["ideal_mm"][0] == pytest.approx(f * math.tan(math.radians(8)), rel=1e-12)
    assert distortion["prescribed_focal_length"]["ideal_mm"][0] == pytest.approx(f0 * math.tan(math.radians(8)), rel=1e-12)
