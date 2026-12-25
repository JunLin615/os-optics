"""Sensor imaging of tilted and decentred trains against an independent tracer, exact integrals and the coaxial radiometry."""

from __future__ import annotations

import json
import math
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

import sequential_oracle as oracle
from os_optics import ValidationRequest
from os_optics.results import SequentialError, relative_illumination
from os_optics.results import pupil_transfer as pt
from os_optics.results import sequential as sq
from os_optics.results.pupil_transfer import Losses, chief_ray, focal_length, irradiance, launch_box, launch_frame, line_transfer
from os_optics.results.sensor_imaging import MTF_AXES, sensor_imaging, unavailable_quantities
from sensor_imaging_cases import CROWN, FLINT, LINES, POLYMER, asymmetric, ask, objective

NM = 587.56
AZIMUTHS = (0.0, 90.0, 180.0, 270.0)


def _value(quantity):
    assert quantity["status"] == "MODELED", quantity
    return quantity["value"]


def _rows(doc, position=0):
    return {row["field_id"]: row for row in doc["positions"][position]["fields"]}


def _mtf(row, frequency=0):
    return [_value(row["mtf"][frequency][name]) for name in MTF_AXES]


def _train(request, axis=(0, 0, 1)):
    train = sq.sequential_train(ValidationRequest.model_validate(request), "sensor", optical_axis=axis)
    return train, train.medium(NM), sq.azimuth_axes(train, None)


def _oracle(request, absorption=0.0):
    laws = {"crown": CROWN, "flint": FLINT, "polymer": POLYMER}
    index = {"air": {nm: 1.0 for nm, _ in LINES}, **{k: {nm: oracle.sellmeier_index(t, nm) for nm, _ in LINES} for k, t in laws.items()}}
    return oracle.Oracle(request, index, dict.fromkeys(laws, absorption))


# ------------------------------------------------------------------------------------------------- exact cases


def _perfect():
    request, _, _ = oracle.perfect_conic()
    train = sq.sequential_train(ValidationRequest.model_validate(request), "sensor")
    medium, axes = train.medium(NM), sq.azimuth_axes(train, None)
    frame = sq.field_frame(train, axes, 0.0, 0.0)
    return train, medium, axes, frame, launch_box(train, medium, frame)[0]


def test_a_perfect_conic_delivers_its_aperture_area_and_its_projected_cone():
    train, medium, axes, frame, box = _perfect()
    row = line_transfer(train, medium, frame, box, 257, np.zeros((1, 2)), (0.0,), np.eye(2), (30.0,), Losses(False, False))
    assert row.issues.clean
    assert row.flux_mm2 == pytest.approx(math.pi * 4.0**2, rel=1e-3)
    edge = train.continue_rays(medium, frame.points(np.array([[4.0, 0.0]])), frame.directions(1)).direction[0]
    light = irradiance(train, medium, np.zeros(2), row.directions, 257, Losses(False, False))
    assert light.projected_sr == pytest.approx(math.pi * float(edge[0]) ** 2, rel=1e-3)
    assert focal_length(train, medium, axes)["efl_mm"] == pytest.approx(40.0, rel=1e-7)


def test_a_perfect_conic_loses_contrast_only_to_diffraction_and_a_known_defocus():
    # W is constant here, so H depends only on p(q). Integrate that known map directly.
    train, medium, _, frame, box = _perfect()
    n, f, frequency, nm = 1.5, 40.0, 60.0, NM
    slope = train.continue_rays(medium, frame.points(np.column_stack((np.linspace(-4, 4, 4001), np.zeros(4001)))), frame.directions(4001))
    p, q = slope.direction[:, 0], np.linspace(-4, 4, 4001)
    assert abs(slope.uv[:, 0]).max() < 1e-9 and n > 1 and f > 0

    def reference(shift):
        r = np.linspace(-1, 1, 1201)
        x, y = np.meshgrid(r * 4, r * 4, indexing="ij")
        rho = np.hypot(x, y)
        sine = np.interp(rho, q[2000:], -p[2000:])
        gradient = np.interp(rho, q[2000:], np.gradient(-p, q)[2000:])
        scale = np.divide(sine, rho, out=np.full_like(rho, 1 / f), where=rho > 0)
        px, py, jacobian = -x * scale, -y * scale, np.abs(gradient * scale)
        tx = px - nm * 1e-6 * frequency
        s2 = np.hypot(tx, py)
        back = np.interp(s2, -p[2000:], q[2000:], right=np.inf)
        j2 = np.interp(np.minimum(back, 4), q[2000:], np.gradient(-p, q)[2000:]) * np.divide(s2, back, out=np.full_like(s2, 1 / f), where=back > 0)
        j2 = np.maximum(j2, 1e-12)
        both = (rho <= 4) & (back <= 4)
        phase = 2 * np.pi / (nm * 1e-6) * shift * (np.sqrt(1 - px**2 - py**2) - np.sqrt(1 - s2**2))
        return np.sum(np.where(both, np.sqrt(jacobian / j2), 0) * np.exp(1j * phase)) / np.sum(rho <= 4)

    row = line_transfer(train, medium, frame, box, 257, np.zeros((2, 2)), (0.0, 0.06), np.eye(2), (frequency,), Losses(False, False))
    assert np.abs(row.values[0, 0, 0]) == pytest.approx(abs(reference(0.0)), abs=1e-3)
    assert np.abs(row.values[1, 0, 0]) == pytest.approx(abs(reference(0.06)), abs=1e-3)
    assert abs(row.values[1, 0, 0]) < 0.7 * abs(row.values[0, 0, 0])


# ----------------------------------------------------------------------------- independent tracer, tilted and decentred


@pytest.fixture(scope="module")
def tilted():
    request = asymmetric(absorption=0.01)
    return request, sensor_imaging(request, ask((0, 0), *((5, a) for a in AZIMUTHS), samples=(65, 129)))


@pytest.mark.parametrize("azimuth", [0.0, 180.0])
def test_an_asymmetric_assembly_matches_an_independent_tracer(tilted, azimuth):
    request, doc = tilted
    row = _rows(doc)[f"5/{azimuth:g}"]
    reference, heading = _oracle(request, 0.01), oracle.direction(5.0, azimuth)
    lines, weights = [nm for nm, _ in LINES], [w for _, w in LINES]
    expected = reference.otf(heading, lines, weights, [(50.0, 0.0), (0.0, 50.0)], route="pupil")
    assert _mtf(row) == pytest.approx(np.abs(expected["transfer"]), abs=2e-3)
    assert row["chief_ray"]["value"] == pytest.approx(reference.chief_ray(heading, NM), abs=1e-9)
    assert _value(doc["focal_length"]) == pytest.approx(reference.efl(NM), rel=1e-6)
    colours = next(f for f in doc["fields"] if f["field_id"] == row["field_id"])["traces"][0]["colours"]
    assert [c["transmitted_dc_mm2"] for c in colours] == pytest.approx(expected["flux"], rel=2e-3)

    def light(direction):
        return math.fsum(w * reference.point_irradiance(reference.chief_ray(direction, NM), nm) for nm, w in LINES)

    assert _value(row["relative_illumination"]) == pytest.approx(light(heading) / light(oracle.direction(0.0)), abs=2e-3)


def test_opposite_fields_differ_only_where_the_assembly_does(tilted):
    rows = _rows(tilted[1])
    east, north, west, south = (rows[f"5/{a:g}"] for a in AZIMUTHS)
    assert abs(_mtf(east)[0] - _mtf(west)[0]) > 0.3
    assert abs(_value(east["relative_illumination"]) - _value(west["relative_illumination"])) > 2e-3
    assert abs(_value(east["distortion"]["measured_focal_length"]) - _value(west["distortion"]["measured_focal_length"])) > 5e-4
    # The disturbance lies in the x-z plane, so y keeps its mirror symmetry.
    assert _mtf(north) == pytest.approx(_mtf(south), abs=1e-3)
    assert _value(north["relative_illumination"]) == pytest.approx(_value(south["relative_illumination"]), abs=1e-12)


def test_the_symmetric_limit_has_equal_azimuths_and_the_coaxial_illumination():
    request = objective()
    doc = sensor_imaging(request, ask((0, 0), *((8, a) for a in AZIMUTHS), samples=(65, 129)))
    rows = _rows(doc)
    first = rows["8/0"]
    for azimuth in AZIMUTHS[1:]:
        assert _mtf(rows[f"8/{azimuth:g}"]) == pytest.approx(_mtf(first), abs=1e-8)
        assert _value(rows[f"8/{azimuth:g}"]["relative_illumination"]) == pytest.approx(_value(first["relative_illumination"]), abs=1e-12)
    radius = first["chief_ray"]["value"][0]
    coaxial = relative_illumination(request, "sensor", radii_mm=[radius], spectrum=LINES, rows=128)
    assert _value(first["relative_illumination"]) == pytest.approx(coaxial["samples"][1]["relative_illumination"]["value"], abs=2e-3)
    distortion = first["distortion"]["measured_focal_length"]
    ideal = _value(doc["focal_length"]) * math.tan(math.radians(8))
    assert _value(distortion) == pytest.approx(radius / ideal - 1, abs=1e-12)
    assert distortion["across"] == pytest.approx(0.0, abs=1e-12)


# -------------------------------------------------------------------------------------------- combining colours


def test_colours_combine_as_complex_flux_weighted_sums_in_one_frame(tilted):
    request, doc = tilted
    whole = _rows(doc)["5/180"]["mtf"][0]["meridional"]["transfer"]
    train, _, axes = _train(request)
    frame = sq.field_frame(train, axes, 5.0, 180.0)
    reference = chief_ray(train, train.medium(NM), axes, 5.0, 180.0).uv
    total, flux = 0j, 0.0
    for nm, weight in LINES:
        medium = train.medium(nm)
        row = line_transfer(train, medium, frame, launch_box(train, medium, frame)[0], 129, reference[None], (0.0,),
                            np.array([[-1.0, 0.0]]), (50.0,), Losses())
        total += weight * row.flux_mm2 * row.values[0, 0, 0]
        flux += weight * row.flux_mm2
    assert complex(*whole) == pytest.approx(total / flux, abs=1e-9)


def test_common_weight_scale_and_order_do_not_matter():
    base = sensor_imaging(asymmetric(), ask((5, 0), samples=(33, 65), mtf=0.5, illumination=0.5))
    scaled = sensor_imaging(asymmetric(), ask((5, 0), samples=(33, 65), mtf=0.5, illumination=0.5,
                                              lines=[(nm, 1e6 * w) for nm, w in reversed(LINES)]))
    a, b = _rows(base)["5/0"], _rows(scaled)["5/0"]
    assert _mtf(a) == pytest.approx(_mtf(b), abs=1e-12)
    assert _value(a["relative_illumination"]) == pytest.approx(_value(b["relative_illumination"]), abs=1e-12)


# --------------------------------------------------------------------------------------------- focus propagation


def test_focus_propagation_equals_a_fresh_trace_at_every_position(monkeypatch):
    import os_optics.results.sensor_imaging  # noqa: F401  (the package attribute of this name is the function)
    import sys

    module = sys.modules["os_optics.results.sensor_imaging"]
    shifts = (-0.03, 0.0, 0.02)
    asked = ask((5, 0), (5, 180), samples=(65, 129), shifts=shifts)
    shared = sensor_imaging(asymmetric(), asked)
    level = _mtf(_rows(shared, 2)["5/0"])[0]
    prepare = module._prepare
    monkeypatch.setattr(module, "_prepare", lambda *a: replace(prepare(*a), traces=((0,), (1,), (2,))))
    # A crossing level just beside a result must be judged the same way by both routes.
    asked["crossing_levels"] = {"mtf": [level - 1e-7], "relative_illumination": []}
    fresh = sensor_imaging(asymmetric(), asked)
    for position in range(len(shifts)):
        for name in ("5/0", "5/180"):
            for axis in MTF_AXES:
                a, b = (_rows(d, position)[name]["mtf"][0][axis] for d in (shared, fresh))
                assert a["numerical"]["values"] == pytest.approx(b["numerical"]["values"], abs=2e-8)
                if a["status"] == b["status"] == "MODELED":
                    assert a["transfer"] == pytest.approx(b["transfer"], abs=2e-8)
    # The positive direction is away from the lens.
    train, *_ = _train(asymmetric())
    assert train.moved(0.02).image.origin[2] - train.image.origin[2] == pytest.approx(0.02)


def test_a_body_in_the_focus_range_turns_sharing_off():
    lens = objective()
    behind = lens["project"]["observations"][0]["pose"]["position_mm"][2] - 0.01
    ring = {"instance_id": "ring", "pose": {"position_mm": [0, 0, behind]}, "surfaces": [
        {"surface_id": "mask", "geometry": "plane", "origin_mm": [0, 0, 0], "normal": [0, 0, 1],
         "aperture": {"shape": "circle", "radius_mm": 5.0}, "holes": [{"shape": "circle", "radius_mm": 1.0}], "interaction": {"kind": "absorber"}}]}
    lens["project"]["components"].append(ring)
    doc = sensor_imaging(lens, ask((0, 0), samples=(33, 65), shifts=(0.0, -0.02), mtf=0.5, illumination=0.5))
    assert _mtf(_rows(doc)["0/0"])[0] > 0 and _mtf(_rows(doc, 1)["0/0"])[0] > 0


# -------------------------------------------------------------------------------------- obstruction and failures


def _disc(radius, z=-1.0, x=0.0):
    return {"instance_id": "plate", "pose": {"position_mm": [x, 0, z]}, "surfaces": [
        {"surface_id": "disc", "geometry": "plane", "origin_mm": [0, 0, 0], "normal": [0, 0, 1],
         "aperture": {"shape": "circle", "radius_mm": radius}, "interaction": {"kind": "absorber"}}]}


def test_a_real_obstruction_removes_its_shadow():
    clear, _, axes = _train(objective())
    shaded, medium, _ = _train(objective(extra=[_disc(1.0)]))
    frame = sq.field_frame(clear, axes, 0.0, 0.0)
    rows = [line_transfer(t, medium, sq.field_frame(t, axes, 0.0, 0.0), launch_box(t, medium, sq.field_frame(t, axes, 0.0, 0.0))[0], 257,
                          np.zeros((1, 2)), (0.0,), np.eye(2), (50.0,), Losses(False, False)) for t in (clear, shaded)]
    assert frame.direction[2] == 1.0
    assert rows[0].clear_area_mm2 - rows[1].clear_area_mm2 == pytest.approx(math.pi, rel=2e-2)
    assert any(reason == "OCCULTED" for reason, *_ in rows[1].tally.lost)


def test_a_proven_blockage_is_physical_and_needs_no_refinement():
    doc = sensor_imaging(objective(extra=[_disc(9.0)]), ask((0, 0), samples=(33, 65, 129), relative_illumination=False))
    (field,) = doc["fields"]
    assert field["traces"][0]["status"] == "BLOCKED" and len(field["levels"]) == 1
    assert field["traces"][0]["colours"][0]["blocked_by"].keys() >= {"plate/disc"}
    quantity = _rows(doc)["0/0"]["mtf"][0]["meridional"]
    assert (quantity["status"], quantity["cause"], quantity["reason"]) == ("UNAVAILABLE", "PHYSICAL", "FIELD_BLOCKED")


@pytest.mark.parametrize("angle, reason", [(0, "PUPIL_NOT_FOUND"), (25, "CHIEF_RAY_UNDEFINED")])
def test_the_illumination_of_a_blocked_field_has_no_reading(angle, reason):
    # At 25 degrees the ray through the stop's centre misses the lens, so the field has no image point to measure at.
    row = _rows(sensor_imaging(objective(extra=[_disc(9.0)]), ask((angle, 0), samples=(33, 65))))[f"{angle}/0"]
    assert row["mtf"][0]["sagittal"]["reason"] == "FIELD_BLOCKED"
    assert (row["relative_illumination"]["status"], row["relative_illumination"]["reason"]) == ("UNAVAILABLE", reason)


def test_light_that_is_not_found_without_a_proof_stays_unknown():
    # Two half planes block everything together. Neither does alone near their seam, and the proof covers one body per cell.
    plates = [_disc(1.0, z=-1.0, x=20.0), _disc(1.0, z=-2.0, x=-20.0)]
    plates[1]["instance_id"] = "other"
    for plate in plates:
        plate["surfaces"][0]["aperture"] = {"shape": "rectangle", "half_width_mm": 20.01, "half_height_mm": 20}
    doc = sensor_imaging(objective(extra=plates), ask((0, 0), samples=(33,), relative_illumination=False))
    quantity = _rows(doc)["0/0"]["mtf"][0]["meridional"]
    assert doc["fields"][0]["traces"][0]["status"] == "PUPIL_NOT_FOUND"
    assert (quantity["cause"], quantity["reason"]) == ("NUMERICAL", "PUPIL_NOT_FOUND")


def test_a_value_is_stated_only_after_two_densities_agree_on_the_same_side():
    one = sensor_imaging(asymmetric(), ask((5, 0), samples=(33,)))
    assert _rows(one)["5/0"]["mtf"][0]["meridional"]["reason"] == "CONVERGENCE_NOT_CHECKED"
    strict = sensor_imaging(asymmetric(), ask((5, 0), samples=(33, 65), mtf=1e-9, illumination=1e-9))
    row = _rows(strict)["5/0"]
    for quantity in (row["mtf"][0]["sagittal"], row["relative_illumination"]):
        assert (quantity["status"], quantity["cause"], quantity["reason"]) == ("UNAVAILABLE", "NUMERICAL", "NOT_CONVERGED")
        assert "value" not in quantity
    values = row["mtf"][0]["meridional"]["numerical"]["values"]
    between = 0.5 * (values[0] + values[1])
    crossing = ask((5, 0), samples=(33, 65), mtf=0.5, illumination=0.5, crossing_levels={"mtf": [between], "relative_illumination": []})
    quantity = _rows(sensor_imaging(asymmetric(), crossing))["5/0"]["mtf"][0]["meridional"]
    assert quantity["reason"] == "NOT_CONVERGED" and quantity["numerical"]["levels_crossed"] == [between]
    # Equality counts as reaching a level at both densities.
    crossing["crossing_levels"]["mtf"] = [min(values)]
    assert _rows(sensor_imaging(asymmetric(), crossing))["5/0"]["mtf"][0]["meridional"]["status"] == "MODELED"


def test_a_coarse_pupil_of_a_badly_defocused_image_is_not_trusted():
    doc = sensor_imaging(objective(), ask((0, 0), samples=(16, 17), shifts=(3.0,), mtf=0.9, illumination=0.9))
    quantity = _rows(doc)["0/0"]["mtf"][0]["meridional"]
    assert (quantity["cause"], quantity["reason"]) == ("NUMERICAL", "PHASE_UNDERSAMPLED")


def test_an_unsolved_intersection_is_never_counted_as_vignetting(monkeypatch):
    original = sq.SequentialTrain._meet

    def broken(self, index, p, d):
        hit, _ = original(self, index, p, d)
        if index != len(self.faces) - 1:
            return hit, False
        lost = hit.point[:, 0] > 1.0
        return replace(hit, t=np.where(lost, np.inf, hit.t)), True

    monkeypatch.setattr(sq.SequentialTrain, "_meet", broken)
    doc = sensor_imaging(objective(), ask((0, 0), samples=(33, 65), mtf=0.5, illumination=0.5))
    row = _rows(doc)["0/0"]
    for quantity in (row["mtf"][0]["meridional"], row["relative_illumination"]):
        assert (quantity["cause"], quantity["reason"]) == ("NUMERICAL", "INTERSECTION_NOT_CONVERGED")


def test_unstated_absorption_is_a_model_gap_that_other_losses_do_not_hide():
    request = objective()
    del request["project"]["materials"][2]["absorption_coefficient_per_mm"]
    asked = ask((0, 0), samples=(33, 65), mtf=0.5, illumination=0.5)
    row = _rows(sensor_imaging(request, asked))["0/0"]
    for quantity in (row["mtf"][0]["meridional"], row["relative_illumination"]):
        assert (quantity["cause"], quantity["reason"]) == ("MODEL", "BULK_LOSS_NOT_ESTABLISHED")
    assert _mtf(_rows(sensor_imaging(request, {**asked, "bulk_loss": False}))["0/0"])[0] > 0


@pytest.mark.parametrize("change, code", [
    (lambda r, a: a.update(observation_id="nowhere"), "OBSERVATION_UNKNOWN"),
    (lambda r, a: a.update(stop_surface_id="nowhere"), "STOP_UNKNOWN"),
    (lambda r, a: a.update(pupil_samples=[65, 33]), "SENSOR_IMAGING_INVALID"),
    (lambda r, a: a["spectrum"][0].update(wavelength_nm=300.0), "MATERIAL_OUT_OF_RANGE"),
    (lambda r, a: a.update(azimuth_axis=[0, 0, 1]), "SENSOR_IMAGING_INVALID"),
    (lambda r, a: r["project"]["components"][2]["surfaces"][1].update(interaction={"kind": "mirror"}), "SEQUENTIAL_OUT_OF_SCOPE"),
    (lambda r, a: r["project"]["components"][2]["surfaces"][1]["aperture"].update(center_offset_mm=[0.5, 0]), "SEQUENTIAL_OUT_OF_SCOPE"),
    (lambda r, a: r["project"]["components"][0]["surfaces"].clear(), "STOP_REQUIRED"),
])
def test_unusable_requests_and_trains_are_refused(change, code):
    request, asked = deepcopy(objective()), ask((0, 0))
    change(request, asked)
    if not request["project"]["components"][0]["surfaces"]:
        del request["project"]["components"][0]
    with pytest.raises(SequentialError) as caught:
        sensor_imaging(request, asked)
    assert caught.value.code == code


# ------------------------------------------------------------------------------------------- the trace itself


@pytest.mark.parametrize("angle", [0.0, 10.0, 30.0])
@pytest.mark.parametrize("reverse", [False, True])
def test_certified_shortcuts_reproduce_the_engine_intersections(monkeypatch, angle, reverse):
    train, medium, axes = _train(objective(polymer={"x": 0.4, "tilt_y_deg": 6.0}, doublet={"y": -0.3, "tilt_x_deg": 4.0}))
    frame = sq.field_frame(train, axes, angle, 30.0)
    if reverse:
        c = np.random.default_rng(1).uniform(-0.6, 0.6, (4000, 2))
        d = np.column_stack((c, -np.sqrt(1 - np.sum(c * c, axis=1))))
        p = np.tile(train.image.origin + [math.tan(math.radians(angle)) * 8, 0.0, 0.0], (len(d), 1))
    else:
        q = launch_frame(train).grid(64)
        p, d = frame.points(q), frame.directions(len(q))
    fast = train.trace(medium, p, d, reverse=reverse)

    def plain(self, index, p, d):
        face = self.faces[index]
        before = sq._unsolved(face)
        hit = sq.intersect(face, p, d, self.cfg)
        return hit, sq._unsolved(face) > before

    monkeypatch.setattr(sq.SequentialTrain, "_meet", plain)
    monkeypatch.setattr(sq, "_beside", lambda extent, p, *rest: np.zeros(len(p), dtype=bool))
    slow = train.trace(medium, p, d, reverse=reverse)
    assert np.array_equal(fast.loss, slow.loss) and np.array_equal(fast.lost_at, slow.lost_at)
    assert np.abs(fast.point - slow.point).max() < 1e-9 and np.abs(fast.opl - slow.opl).max() < 1e-10
    assert np.abs(fast.interface_power() - slow.interface_power()).max() < 1e-10
    assert fast.passed.any() or angle == 30.0


def test_forward_and_reverse_rays_retrace_each_other():
    train, medium, axes = _train(asymmetric(absorption=0.02))
    frame = sq.field_frame(train, axes, 7.0, 45.0)
    q = launch_box(train, medium, frame)[0].grid(21)
    out = train.trace(medium, frame.points(q), frame.directions(len(q)))
    keep = out.passed
    back = train.trace(medium, out.point[keep], -out.direction[keep], reverse=True)
    assert keep.sum() > 100 and back.passed.all()
    assert np.abs(back.direction + frame.direction).max() < 1e-11
    assert back.interface_power() == pytest.approx(out.interface_power()[keep], abs=1e-11)
    assert back.bulk == pytest.approx(out.bulk[keep], abs=1e-11)


# ------------------------------------------------------------------------------------------------- the report


def test_all_33_directions_of_a_nominal_lens_reduce_to_one_azimuth():
    heights = (0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0)
    fields = [(0.0, 0.0)] + [(math.degrees(math.atan(r * math.tan(math.radians(9)))), a) for r in heights[1:] for a in AZIMUTHS]
    assert len(fields) == 33
    doc = sensor_imaging(objective(), ask(*fields, samples=(17, 33), lines=[(NM, 1.0)], mtf=0.9, illumination=0.9))
    rows = doc["positions"][0]["fields"]
    assert not unavailable_quantities(doc)
    for k in range(1, 33, 4):
        for other in rows[k + 1:k + 4]:
            assert _mtf(other) == pytest.approx(_mtf(rows[k]), abs=1e-7)
            assert _value(other["relative_illumination"]) == pytest.approx(_value(rows[k]["relative_illumination"]), abs=1e-12)


def test_the_report_is_plain_json_and_names_its_limits(tilted):
    doc = tilted[1]
    assert json.loads(json.dumps(doc, allow_nan=False)) == doc
    assert doc["train"]["stop_surface_id"] == "stop/stop" and doc["sensor"]["u_axis"] == [1.0, 0.0, 0.0]
    extremes = doc["positions"][0]["extremes"]
    lowest = min((_mtf(row)[0], name) for name, row in _rows(doc).items())
    assert (extremes["mtf"][0]["meridional"]["value"], extremes["mtf"][0]["meridional"]["field_id"]) == lowest
    assert _rows(doc)["0/0"]["distortion"]["measured_focal_length"]["reason"] == "ON_AXIS"
    assert unavailable_quantities(doc) == []


# ------------------------------------------------------------------------------------- shortcuts and conventions


@pytest.mark.parametrize("conic, curvature, terms", [
    (0.0, 0.12, ()), (-2.5, -0.15, (1e-4,)), (1.5, 0.1, (-3e-4, 2e-5, -4e-7, 3e-9, -1e-11, 1e-13, -4e-16)), (0.0, 0.0, (2e-4, -6e-6))])
def test_the_slope_bound_covers_the_profile_on_every_disc(conic, curvature, terms):
    request = objective()
    request["project"]["components"][2]["surfaces"][0].update(conic=conic, curvature_per_mm=curvature, aspheric_coefficients=list(terms))
    train, *_ = _train(request)
    extent = train._extents[4]
    r = np.linspace(0, 6, 20001)
    slope = curvature * r / np.sqrt(1 - (1 + conic) * curvature**2 * r**2) + sum((2 * k + 4) * a * r ** (2 * k + 3) for k, a in enumerate(terms))
    steepest = np.maximum.accumulate(np.abs(slope))
    bound = extent.slope(r)
    assert (bound >= steepest * (1 - 1e-12)).all() and bound[-1] <= 1.01 * steepest[-1]


def test_a_shape_with_two_crossings_goes_to_the_engine_solver():
    # A strongly waved face and rays almost along it: some meet it more than once, so the shortcut must stand aside.
    request = objective()
    request["project"]["components"][2]["surfaces"][0].update(curvature_per_mm=0.0, aspheric_coefficients=[8e-3, -2.2e-4])
    train, *_ = _train(request)
    face = train.faces[4]
    height, slope = np.meshgrid(np.linspace(-0.2, 2.2, 13), np.linspace(-0.3, 0.3, 13))
    p = np.column_stack((np.full(height.size, -5.95), np.zeros(height.size), face.origin[2] + height.ravel()))
    d = np.column_stack((np.ones(height.size), np.zeros(height.size), slope.ravel()))
    d /= np.linalg.norm(d, axis=1)[:, None]
    # Both sides of the comparison travel towards +z in the train, so only those rays count.
    p, d = p[d[:, 2] > 1e-3], d[d[:, 2] > 1e-3]
    mixed, _ = train._meet(4, p, d)
    plain = sq.intersect(face, p, d, train.cfg)
    hit = np.isfinite(plain.t)
    assert 5 < hit.sum() and np.array_equal(np.isfinite(mixed.t), hit)
    assert np.abs(mixed.t[hit] - plain.t[hit]).max() < 1e-9
    x = np.linspace(-6, 6, 4001)
    profile = 8e-3 * x**4 - 2.2e-4 * x**6
    lines = p[hit][:, 2:] - face.origin[2] + (x - p[hit][:, :1]) * (d[hit][:, 2:] / d[hit][:, :1])
    assert (np.count_nonzero(np.diff(np.sign(lines - profile), axis=1), axis=1) > 1).any()


def test_a_tilted_sensor_keeps_the_stated_axis_and_moves_the_two_sides_apart():
    level = objective()
    tilted = deepcopy(level)
    half = math.radians(1.0) / 2  # about y: +x goes away from the lens
    tilted["project"]["observations"][0]["pose"]["quaternion_wxyz"] = [math.cos(-half), 0, math.sin(-half), 0]
    asked = ask((5, 0), (5, 180), samples=(33, 65), mtf=0.9, illumination=0.9)
    straight, leaning = (_rows(sensor_imaging(r, asked)) for r in (level, tilted))
    assert _mtf(straight["5/0"]) == pytest.approx(_mtf(straight["5/180"]), abs=1e-8)
    assert abs(_mtf(leaning["5/0"])[0] - _mtf(leaning["5/180"])[0]) > 0.05
    # The chief ray meets the tilted plane later on one side: compare with the same ray moved in focus.
    shift = 1.75 * math.sin(math.radians(1.0))
    moved = sensor_imaging(level, {**asked, "sensor_shifts_mm": [shift, -shift]})
    assert _mtf(leaning["5/0"])[1] == pytest.approx(_mtf(_rows(moved, 0)["5/0"])[1], abs=0.02)
    assert _mtf(leaning["5/180"])[1] == pytest.approx(_mtf(_rows(moved, 1)["5/180"])[1], abs=0.02)


# ------------------------------------------------------------------------------------- positions judged on their own


def test_an_absorber_between_two_sensor_positions_blocks_only_the_far_one():
    z = objective()["project"]["observations"][0]["pose"]["position_mm"][2]
    request = objective(extra=[_disc(1.0, z=z - 0.05)])
    asked = ask((0, 0), samples=(65, 129), shifts=(-0.1, 0.0))
    doc = sensor_imaging(request, asked)
    near, far = (_rows(doc, i)["0/0"]["mtf"][0]["meridional"] for i in (0, 1))
    assert (far["cause"], far["reason"]) == ("PHYSICAL", "FIELD_BLOCKED")
    built_there = deepcopy(objective())
    built_there["project"]["observations"][0]["pose"]["position_mm"][2] = z - 0.1
    alone = _rows(sensor_imaging(built_there, ask((0, 0), samples=(65, 129))))["0/0"]["mtf"][0]["meridional"]
    assert near["status"] == "MODELED" and near["value"] == pytest.approx(alone["value"], abs=1e-9)
    assert [(t["sensor_shifts_mm"], t["status"]) for t in doc["fields"][0]["traces"]] == [([-0.1], "LIT"), ([0.0], "BLOCKED")]


def test_an_unresolved_position_or_frequency_leaves_the_others_stated():
    # Far out of focus a high frequency needs more samples than a low one in focus. The latter is unaffected.
    alone = _rows(sensor_imaging(objective(), ask((0, 0), samples=(33, 65), frequencies=(60.0,), mtf=0.02)))["0/0"]["mtf"][0]
    doc = sensor_imaging(objective(), ask((0, 0), samples=(33, 65), frequencies=(60.0, 250.0), shifts=(0.0, 0.5), mtf=0.02))
    assert _rows(doc, 0)["0/0"]["mtf"][0]["meridional"]["value"] == pytest.approx(alone["meridional"]["value"], abs=1e-12)
    poor = _rows(doc, 1)["0/0"]["mtf"][1]["meridional"]
    assert (poor["cause"], poor["reason"]) == ("NUMERICAL", "PHASE_UNDERSAMPLED")


def test_the_irradiance_itself_must_settle_even_where_its_ratio_is_one():
    row = _rows(sensor_imaging(objective(), ask((0, 0), samples=(16, 17), illumination=0.001)))["0/0"]["relative_illumination"]
    assert (row["status"], row["value"]) == ("MODELED", 1.0)
    light = row["projected_irradiance"]
    assert (light["status"], light["cause"], light["reason"]) == ("UNAVAILABLE", "NUMERICAL", "NOT_CONVERGED")
    assert light["numerical"]["relative_differences"][0] > 0.001


# --------------------------------------------------------------------------------------- divided pupils and shifted stops


def _bar(half_width, x=0.0):
    bar = _disc(1.0, x=x)
    bar["surfaces"][0].update(aperture={"shape": "rectangle", "half_width_mm": half_width, "half_height_mm": 30}, aperture_u_axis=[1, 0, 0])
    return bar


@pytest.mark.parametrize("half_width, x", [(3.0, 0.0), (2.0, 1.0), (2.8, 0.4)])
def test_every_part_of_a_divided_pupil_counts(half_width, x):
    # A bar in front of the 3.5 mm stop leaves two segments of a disc. On the axis their area is known.
    train, medium, axes = _train(objective(extra=[_bar(half_width, x)]))
    frame = sq.field_frame(train, axes, 0.0, 0.0)
    box = launch_box(train, medium, frame).box
    lossless = Losses(False, False)
    line = line_transfer(train, medium, frame, box, 257, np.zeros((1, 2)), (0.0,), np.eye(2), (50.0,), lossless)
    radius = train.faces[train.stop].aperture.p1

    def segment(edge):
        return radius**2 * math.acos(edge / radius) - edge * math.sqrt(radius**2 - edge**2) if edge < radius else 0.0

    area = segment(half_width + x) + segment(half_width - x)
    assert line.clear_area_mm2 == pytest.approx(area, abs=0.01 * math.pi * radius**2)
    # The reverse search sees the same parts: compare with one box over the whole cone.
    whole = pt.Box(np.array([-0.35, -0.35]), np.array([0.35, 0.35]))
    found = pt.total_irradiance(train, medium, np.zeros(2), pt.direction_box(train, medium, np.zeros(2)), 257, lossless)
    wide = pt.irradiance(train, medium, np.zeros(2), whole, 1025, lossless)
    assert found.projected_sr == pytest.approx(wide.projected_sr, rel=0.05)


def test_the_chief_ray_passes_the_centre_of_a_displaced_opening():
    # The same hole in the same place, once as an offset of the opening and once as a displaced plate.
    by_opening, by_plate = objective(), objective()
    for request in (by_opening, by_plate):
        (part, stop), = [(c, s) for c in request["project"]["components"] for s in c["surfaces"] if s["interaction"]["kind"] == "aperture_stop"]
        stop["aperture"]["radius_mm"] = 2.0
        if request is by_opening:
            stop["aperture"]["center_offset_mm"] = [1.0, 0.0]
            stop["aperture_u_axis"] = [1, 0, 0]
        else:
            part["pose"] = {"position_mm": [1.0, 0.0, 0.0]}
    asked = ask((0, 0), (8, 0), (8, 180), samples=(33, 65), mtf=0.5, illumination=0.5)
    a, b = (_rows(sensor_imaging(r, asked)) for r in (by_opening, by_plate))
    for name in a:
        assert a[name]["chief_ray"]["value"] == pytest.approx(b[name]["chief_ray"]["value"], abs=1e-10)
    assert abs(a["8/0"]["chief_ray"]["value"][0] + a["8/180"]["chief_ray"]["value"][0]) > 1e-3


def test_a_stop_with_holes_is_refused():
    request = objective()
    stop, = [s for c in request["project"]["components"] for s in c["surfaces"] if s["interaction"]["kind"] == "aperture_stop"]
    stop["holes"] = [{"shape": "circle", "radius_mm": 1.0}]
    with pytest.raises(sq.SequentialError) as refused:
        _train(request)
    assert refused.value.code == "SEQUENTIAL_OUT_OF_SCOPE"


def test_a_stop_without_an_aperture_is_refused():
    plane = {"surface_id": "plane", "geometry": "plane", "origin_mm": [0, 0, -60], "normal": [0, 0, 1], "interaction": {"kind": "aperture_stop"}}
    with pytest.raises(sq.SequentialError) as refused:
        _train(objective(extra=[{"instance_id": "open", "surfaces": [plane]}]))
    assert refused.value.code == "SEQUENTIAL_OUT_OF_SCOPE"


# ------------------------------------------------------------------------------------- bodies far ahead or near the sensor


def _absorber(z, y=0.0, **surface):
    plate = {"surface_id": "plate", "geometry": "plane", "origin_mm": [0, y, z], "normal": [0, 0, 1], "interaction": {"kind": "absorber"}}
    return {"instance_id": "absorber", "surfaces": [{**plate, **surface}]}


def _hood(z):
    return _absorber(z, aperture={"shape": "circle", "radius_mm": 400}, holes=[{"shape": "circle", "radius_mm": 20}])


def _light(request, angle, azimuth=0.0):
    """Samples of the launch frame that pass, and the train's launch plane."""
    train, medium, axes = _train(request)
    frame = sq.field_frame(train, axes, angle, azimuth)
    q = launch_frame(train).grid(65)
    return train, frame.points(q), train.trace(medium, frame.points(q), frame.directions(len(q)), power=False)


@pytest.mark.parametrize("angle", [30.0, 60.0, 80.0])
def test_light_starts_ahead_of_every_body_at_any_angle(angle):
    train, points, rays = _light(objective(extra=[_hood(-50.0)]), angle)
    assert ((points - train.image.origin) @ train.axis).max() < train.front
    assert set(rays.loss) == {sq.MISSED, sq.OCCULTED}  # beside the stop, or behind the hood


@pytest.mark.parametrize("body", [
    dict(),
    dict(geometry="sag", u_axis=[1, 0, 0], curvature_per_mm=0.001, conic=0.0, cylindrical=True, medium_negative="air", medium_positive="air",
         aperture={"shape": "circle", "radius_mm": 30}),
], ids=["unbounded plane", "cylinder"])
def test_a_body_of_unbounded_extent_ahead_of_the_lens_blocks_it(body):
    assert _light(objective(), 0.0)[2].passed.any()
    _, _, rays = _light(objective(extra=[_absorber(-60.0, **body)]), 0.0)
    assert not rays.passed.any()
    assert not rays.point[~rays.passed].any() and (rays.lost_at[rays.loss == sq.OCCULTED] == 0).any()


@pytest.mark.parametrize("tilt_deg, body, field", [
    (0.0, dict(z=0.2), (0, 0)),  # an unbounded wall
    (15.0, dict(z=-0.4, y=-3.5, aperture={"shape": "circle", "radius_mm": 1.5}), (10, 270)),  # behind one side of a tilted sensor only
], ids=["wall", "tilted sensor"])
def test_positions_share_rays_only_without_a_body_between_the_sensor_planes(tilt_deg, body, field):
    z = objective()["project"]["observations"][0]["pose"]["position_mm"][2]
    request = objective(extra=[_absorber(**{**body, "z": z + body["z"]})])
    half = math.radians(tilt_deg) / 2
    request["project"]["observations"][0]["pose"]["quaternion_wxyz"] = [math.cos(half), math.sin(half), 0, 0]
    options = dict(samples=(33, 65), lines=((587.56, 1.0),), frequencies=(5.0,), mtf=0.05, illumination=0.1)
    doc = sensor_imaging(request, ask(field, shifts=(0.0, 1.5), **options))
    alone = sensor_imaging(request, ask(field, shifts=(1.5,), **options))
    near, far = doc["positions"]
    assert _rows(doc) and near["fields"][0]["mtf"][0]["meridional"]["status"] == "MODELED"
    assert far["fields"][0]["mtf"][0]["meridional"]["status"] == "UNAVAILABLE"
    assert far["fields"][0]["mtf"] == alone["positions"][0]["fields"][0]["mtf"]


def test_the_chief_ray_is_compared_with_the_declared_sensor_area():
    request = objective()
    request["project"]["observations"][0]["aperture"] = {"shape": "rectangle", "half_width_mm": 1, "half_height_mm": 1}
    rows = _rows(sensor_imaging(request, ask((0, 0), (10, 0), samples=(33, 65), mtf=0.5, illumination=0.5)))
    assert [rows[name]["chief_ray"]["inside_sensor"] for name in ("0/0", "10/0")] == [True, False]


# ------------------------------------------------------------------------------------------------- side walls and edges


def _ring(name, z, inner, outer, partner=None):
    plate = {"surface_id": name, "geometry": "plane", "origin_mm": [0, 0, z], "normal": [0, 0, 1], "interaction": {"kind": "absorber"},
             "aperture": {"shape": "circle", "radius_mm": outer}, "holes": [{"shape": "circle", "radius_mm": inner}]}
    return {**plate, "profile_edge": {"walls_to": [partner]}} if partner else plate


def test_a_barrel_blocks_alike_whichever_end_declares_its_wall():
    def light(front, rear):
        rings = [_ring("a", 17.5, 4.8, 5.0, front), _ring("b", 30.0, 4.99, 5.0, rear)]
        return _light(objective(extra=[{"instance_id": "barrel", "surfaces": rings}]), 16.0)[2].passed

    open_, by_front, by_rear = light(None, None), light("b", None), light(None, "a")
    assert (by_front == by_rear).all() and by_front.any()
    assert (open_ & ~by_front).any() and not (by_front & ~open_).any()


def _slot(name, z, **surface):
    return {"surface_id": name, "geometry": "plane", "origin_mm": [0, 0, z], "normal": [0, 0, 1], "aperture_u_axis": [1, 0, 0],
            "aperture": {"shape": "rectangle", "half_width_mm": 1.0, "half_height_mm": 4.0}, "interaction": {"kind": "aperture_stop"}, **surface}


@pytest.mark.parametrize("plain, dressed", [
    # A ray through both ends of a straight rectangular tube never meets its wall.
    ([_slot("a", -20.0), _slot("b", -5.0)], [_slot("a", -20.0, profile_edge={"walls_to": ["b"]}), _slot("b", -5.0)]),
    # The end of a flat profile changes nothing.
    ([_slot("a", -20.0)], [_slot("a", -20.0, mount_outline={"shape": "rectangle", "half_width_mm": 3.0, "half_height_mm": 6.0},
                                 profile_edge={"edge": {"shape": "rectangle", "half_width_mm": 2.0, "half_height_mm": 5.0}})]),
], ids=["tube", "edge"])
def test_rectangular_walls_and_edges_keep_their_shape(plain, dressed):
    def light(surfaces):
        train, medium, axes = _train(objective(extra=[{"instance_id": "slots", "surfaces": surfaces}]))
        frame = sq.field_frame(train, axes, 5.0, 90.0)
        q = pt.Box(np.array([-1.5, -4.5]), np.array([1.5, 4.5])).grid(65)  # the same rays for both
        return train.trace(medium, frame.points(q), frame.directions(len(q)), power=False)

    a, b = light(plain), light(dressed)
    assert a.passed.any() and (a.passed == b.passed).all()


# ------------------------------------------------------------------------------------------- a term in r^2


def _quadratic(xx, yy, *extra):
    """An XY polynomial ``xx x^2 + yy y^2`` (1/mm) and further ``(x_power, y_power, value)`` terms."""

    return {"kind": "XY_POLYNOMIAL", "normalization_radius_mm": 2.0, "terms": [
        {"x_power": i, "y_power": j, "value_mm": value * 2.0 ** (i + j)} for i, j, value in ((2, 0, xx), (0, 2, yy), *extra)]}


def _parabolas(share):
    """A decentred, tilted objective with three parabolic faces that keep ``share`` of their curvature. ``r^2`` terms hold the rest."""

    request = asymmetric()
    for part in request["project"]["components"][1:]:
        for surface in part["surfaces"][:2]:
            curvature = surface["curvature_per_mm"]
            surface.update(conic=-1.0, curvature_per_mm=share * curvature)
            if share != 1.0:
                surface["sag_shape"] = _quadratic(*[(1.0 - share) * curvature / 2] * 2)
    return request


def _numbers(node, path=""):
    if isinstance(node, dict):
        return {k: v for name, child in node.items() for k, v in _numbers(child, f"{path}/{name}").items()}
    if isinstance(node, list):
        return {k: v for i, child in enumerate(node) for k, v in _numbers(child, f"{path}/{i}").items()}
    return {path: node}


@pytest.mark.parametrize("share", [0.0, 0.5, -1.0])
def test_an_r2_term_equals_the_curvature_it_stands_for(share):
    asked = ask((0, 0), (8, 0), samples=(33, 65), lines=LINES[:1])
    plain, moved = (_numbers(sensor_imaging(_parabolas(s), asked)) for s in (1.0, share))
    assert plain.keys() == moved.keys() and len(plain) > 500
    for name, value in plain.items():
        # The survey knows how a ray misses a conic and not how it misses a polynomial, so it may need more rays to find the same light.
        if name != "/request_hash" and not name.endswith(("/polynomial_terms", "/rays_traced")):
            assert moved[name] == (pytest.approx(value, rel=1e-9, abs=1e-9) if isinstance(value, float) else value), name


@pytest.mark.parametrize("shape", [_quadratic(0.01, 0.011), _quadratic(0.01, 0.01, (1, 1, 1e-4)), _quadratic(0.01, 0.01, (4, 0, 1e-6))])
def test_an_xy_polynomial_that_is_not_rotational_is_refused(shape):
    request = objective()
    request["project"]["components"][2]["surfaces"][0]["sag_shape"] = shape
    with pytest.raises(SequentialError) as caught:
        sensor_imaging(request, ask((0, 0)))
    assert caught.value.code == "SEQUENTIAL_OUT_OF_SCOPE"


def test_an_unsolved_crossing_of_a_face_with_an_r2_term_is_not_vignetting(monkeypatch):
    train, medium, axes = _train(_parabolas(0.0))
    monkeypatch.setattr(sq, "_steep", lambda extent, p, *rest: np.zeros(len(p), dtype=bool))
    object.__setattr__(train, "cfg", train.cfg.model_copy(update={"sag_max_iterations": 1}))
    frame = sq.field_frame(train, axes, 8.0, 0.0)
    q = launch_frame(train).grid(16)
    assert (train.trace(medium, frame.points(q), frame.directions(len(q))).loss == sq.UNDETERMINED).any()
