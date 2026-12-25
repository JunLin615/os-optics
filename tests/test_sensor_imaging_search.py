"""How the light that reaches a sensor point is found: slow cones at steep incidence, divided and blocked pupils, thin light from elsewhere,
and the rays that several sensor positions take."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import sequential_oracle as oracle
from os_optics import ValidationRequest
from os_optics.local import sensor_imaging as project_imaging
from os_optics.results import pupil_transfer as pt
from os_optics.results import sensor_imaging
from os_optics.results import sequential as sq
from sensor_imaging_cases import CROWN, FLINT, LINES, POLYMER, _face, _pose, asymmetric, ask, objective

EXAMPLE = Path(__file__).parents[1] / "examples" / "sensor_imaging"
NM = 587.56
GREEN = ((NM, 1.0),)
LOSSLESS = pt.Losses(False, False)


def _leaning(request, degrees):
    """The request with its sensor turned about y, so that light along the axis arrives at this angle."""

    half = math.radians(degrees) / 2
    request["project"]["observations"][0]["pose"]["quaternion_wxyz"] = [math.cos(half), 0, math.sin(half), 0]
    return request


def _oracle(request):
    laws = {"crown": CROWN, "flint": FLINT, "polymer": POLYMER}
    index = {"air": {nm: 1.0 for nm, _ in LINES}, **{k: {nm: oracle.sellmeier_index(t, nm) for nm, _ in LINES} for k, t in laws.items()}}
    return oracle.Oracle(request, index, dict.fromkeys(laws, 0.0))


def _plate(half_width, x=0.0):
    """An absorbing bar 1 mm in front of the stop."""

    return {"instance_id": "plate", "pose": {"position_mm": [x, 0, -1.0]}, "surfaces": [
        {"surface_id": "bar", "geometry": "plane", "origin_mm": [0, 0, 0], "normal": [0, 0, 1],
         "aperture": {"shape": "rectangle", "half_width_mm": half_width, "half_height_mm": 30}, "aperture_u_axis": [1, 0, 0],
         "interaction": {"kind": "absorber"}}]}


def _light(request, field, samples, **options):
    asked = ask(field, samples=samples, lines=GREEN, mtf=0.5, illumination=None, colour_evidence=True, **options)
    doc = sensor_imaging(request, asked)
    return doc, doc["positions"][0]["fields"][0]


# ------------------------------------------------------------------------------------------------- slow and steep cones


@pytest.mark.parametrize("stop_radius, lean, field", [(0.1, 45, (5, 0)), (0.1, 45, (5, 180)), (0.4, 65, (3, 90))])
def test_a_slow_cone_at_steep_incidence_matches_an_independent_integral(stop_radius, lean, field):
    request = _leaning(objective(stop_radius=stop_radius), lean)
    doc, row = _light(request, field, (257,))
    assert doc["f_number"]["value"] == pytest.approx(10.0 / stop_radius, rel=0.01)
    reference = _oracle(request)
    edge, axis = (reference.point_irradiance(reference.chief_ray(oracle.direction(*f), NM), NM) for f in (field, (0, 0)))
    light = row["relative_illumination"]
    assert light["numerical"]["values"][0] == pytest.approx(edge / axis, abs=1e-3)
    assert light["projected_irradiance"]["numerical"]["values"][0] == pytest.approx(edge, rel=1e-3)


@pytest.mark.parametrize("half_width, x", [(0.0857, 0.0), (0.06, 0.03)])
def test_every_part_of_a_slow_divided_pupil_counts_at_steep_incidence(half_width, x):
    """A bar leaves two segments of the stop. The slow cone maps the stop linearly, so the light falls by the segments' share of the disc."""

    radius = 0.1

    def segment(edge):
        return math.acos(edge / radius) / math.pi - edge * math.sqrt(radius**2 - edge**2) / (math.pi * radius**2)

    bare, barred = (_leaning(objective(stop_radius=radius, extra=extra), 45) for extra in ((), [_plate(half_width, x)]))
    whole, parts = (_light(r, (0, 0), (257,))[1]["levels"][0]["colours"][0]["projected_sr"] for r in (bare, barred))
    assert parts / whole == pytest.approx(segment(half_width + x) + segment(half_width - x), abs=5e-3)


@pytest.mark.parametrize("extra, reason", [
    ({"shape": "circle", "radius_mm": 9.0}, "FIELD_BLOCKED"), ({"shape": "rectangle", "half_width_mm": 9.0, "half_height_mm": 9.0}, "PUPIL_NOT_FOUND")])
def test_a_blocked_slow_field_never_has_an_illumination(extra, reason):
    plate = _plate(1.0)
    plate["surfaces"][0]["aperture"] = extra
    doc, row = _light(_leaning(objective(stop_radius=0.1, extra=[plate]), 45), (5, 0), (33, 65))
    assert row["mtf"][0]["meridional"]["reason"] == reason
    light = row["relative_illumination"]
    assert (light["cause"], light["reason"]) == ("NUMERICAL", "PUPIL_NOT_FOUND")
    assert light["numerical"]["values"] == light["projected_irradiance"]["numerical"]["values"] == [None, None]
    assert [c["projected_sr"] for level in row["levels"] for c in level["colours"]] == [None, None]


# ------------------------------------------------------------------------------------------------- the search itself


def _pretend(monkeypatch, *discs):
    """Replace the lens by discs ``(u, v, radius)`` of directions that pass. A square of the survey is open where it may meet one."""

    original = pt._reverse

    def reverse(train, medium, uv, c, power):
        rays = original(train, medium, uv, c, power)
        lit = np.any([np.hypot(c[:, 0] - u, c[:, 1] - v) < r for u, v, r in discs], axis=0)
        return replace(rays, loss=np.where(lit, sq.PASSED, sq.APERTURE).astype(np.int8))

    def open_squares(train, medium, uv, heights, squares, side):
        c = (squares + 0.5) * side - 1.0
        return np.any([np.hypot(c[:, 0] - u, c[:, 1] - v) < r + side / math.sqrt(2) for u, v, r in discs], axis=0), 0

    monkeypatch.setattr(pt, "_reverse", reverse)
    monkeypatch.setattr(pt, "_open_squares", open_squares)
    train = sq.sequential_train(ValidationRequest.model_validate(objective()), "sensor")
    return train, train.medium(NM)


def _around(u, v, size):
    return pt.Box(np.array([u, v]) - size, np.array([u, v]) + size)


@pytest.mark.parametrize("size", [1e-6, 1e-4, 4e-3, 6e-3, 0.04])
def test_a_start_that_is_too_small_or_too_large_still_leads_to_the_whole_cone(monkeypatch, size):
    u, v = 218 / 128.5 - 1, 141 / 128.5 - 1
    train, medium = _pretend(monkeypatch, (u, v, 5e-3))
    found = pt.direction_box(train, medium, np.zeros(2), _around(u + 5e-4, v, size))
    light = pt.total_irradiance(train, medium, np.zeros(2), found, 257, LOSSLESS)
    assert found.lit is not None and found.parts is None and light.issues.clean
    assert light.clear_sr == pytest.approx(math.pi * 5e-3**2, rel=2e-3)


def test_light_from_elsewhere_is_added(monkeypatch):
    train, medium = _pretend(monkeypatch, (0.7, 0.1, 0.02), (-0.2, 0.0, 0.1))
    for start in (_around(0.7, 0.1, 0.021), _around(0.0, -0.8, 0.01), None):  # one part known, and nothing known
        found = pt.direction_box(train, medium, np.zeros(2), start)
        assert (found.box is None) == (found.parts.known is None)
        light = pt.total_irradiance(train, medium, np.zeros(2), found, 257, LOSSLESS)
        assert light.issues.clean and light.clear_sr == pytest.approx(math.pi * (0.02**2 + 0.1**2), rel=5e-3)


def test_parts_that_are_smaller_than_the_first_squares_are_found(monkeypatch):
    train, medium = _pretend(monkeypatch, (0.3, 0.1, 0.05), (-0.41, 0.23, 2.5e-3), (0.55, -0.6, 4e-3))
    found = pt.direction_box(train, medium, np.zeros(2), _around(0.3, 0.1, 0.05))
    light = pt.total_irradiance(train, medium, np.zeros(2), found, 257, LOSSLESS)
    assert light.issues.clean and light.clear_sr == pytest.approx(math.pi * (0.05**2 + 2.5e-3**2 + 4e-3**2), rel=1e-3)


@pytest.mark.parametrize("size", [1e-2, 5e-4, 1e-5])
def test_light_in_several_small_parts_where_the_search_starts_is_not_lost(monkeypatch, size):
    train, medium = _pretend(monkeypatch, (0.3, 0.1, size), (0.3 + 4 * size, 0.1, size))
    found = pt.direction_box(train, medium, np.zeros(2), _around(0.3 + 2 * size, 0.1, 3.5 * size))
    light = pt.total_irradiance(train, medium, np.zeros(2), found, 257, LOSSLESS)
    assert light.issues.clean and light.clear_sr == pytest.approx(2 * math.pi * size**2, rel=5e-3)


def test_light_that_cannot_be_excluded_is_a_numerical_reason(monkeypatch):
    train, medium = _pretend(monkeypatch, (0.3, 0.1, 0.05))
    monkeypatch.setattr(pt, "_open_squares", lambda train, medium, uv, heights, squares, side: (np.ones(len(squares), dtype=bool), 0))
    monkeypatch.setattr(pt, "_SURVEY_RAYS", 2000)
    found = pt.direction_box(train, medium, np.zeros(2), _around(0.3, 0.1, 0.05))
    light = pt.total_irradiance(train, medium, np.zeros(2), found, 65, LOSSLESS)
    assert found.unseen_sr > 0.0 and list(light.issues.numerical) == ["PUPIL_SEARCH_OPEN"]


@pytest.mark.parametrize("angle, options", [(0.0, {}), (14.0, {"rear_radius": 3.6}), (10.0, {"extra": [_plate(1.0, 0.5)]})])
@pytest.mark.parametrize("count", [33, 65, 100])
def test_leaving_out_dark_cells_changes_nothing(angle, options, count):
    train = sq.sequential_train(ValidationRequest.model_validate(asymmetric(**options)), "sensor", optical_axis=(0, 0, 1))
    medium, axes = train.medium(NM), sq.azimuth_axes(train, None)
    uv = pt.chief_ray(train, medium, axes, angle, 0.0).uv
    lit = pt.launch_box(train, medium, sq.field_frame(train, axes, angle, 0.0))
    found = pt.direction_box(train, medium, uv, pt.arriving(train, lit))
    part, full = (pt.irradiance(train, medium, uv, found.box, count, pt.Losses(), hint) for hint in (found.lit, None))
    assert found.parts is None
    assert part.projected_sr == pytest.approx(full.projected_sr, rel=1e-13) and part.tally.passed == full.tally.passed > 0
    assert part.traced < full.traced == count**2


# ------------------------------------------------------------------------------------------------- several positions


def _behind_a_stop(*singlets, stop_radius, sensor_z):
    """Flint singlets ``(z, front and back radius, thickness, clear radius, pose)`` behind a stop at z = 0."""

    stop = {"surface_id": "stop", "geometry": "plane", "origin_mm": [0, 0, 0], "normal": [0, 0, 1],
            "aperture": {"shape": "circle", "radius_mm": stop_radius}, "interaction": {"kind": "aperture_stop"}}
    request = objective(sensor_z=sensor_z)
    request["project"]["components"] = [{"instance_id": "stop", "surfaces": [stop]}, *[
        {"instance_id": f"singlet{k}", "pose": _pose(z=z, **pose), "surfaces": [
            _face("front", 0.0, 1 / front, "air", "flint", clear), _face("back", thickness, 1 / back, "flint", "air", clear)]}
        for k, (z, front, back, thickness, clear, pose) in enumerate(singlets)]]
    return request


THICK = (6.58, 7.67, -7.67, 7.53, 6.14)


def test_a_ring_of_light_that_appears_at_a_later_position_counts():
    """A thick singlet far behind a small stop. Spherical aberration sends its outer zone through the stop too, but only when the sensor is
    far enough back. The light is then a disc and a ring around it, which is 0.0014 wide in direction cosines at the second position.
    The reference counts both along one radius of directions."""

    request, shifts = _behind_a_stop((*THICK, {}), stop_radius=0.25, sensor_z=17.06), (-1.86, -0.93, 0.93, 1.86)
    asked = ask((0, 0), samples=(65, 257), shifts=shifts, lines=GREEN, mtf=0.5, illumination=None, colour_evidence=True, interface_loss=False) | {
        "mtf": False}
    shared, separate = ([[level["colours"][0]["projected_sr"] for level in position["fields"][0]["levels"]] for position in doc["positions"]]
                        for doc in (sensor_imaging(request, asked), sensor_imaging(request, asked | {"reuse_rays": False})))
    assert shared == separate
    reference, sine = _oracle(request), (np.arange(20000) + 0.5) / 20000
    for shift, values in zip(shifts, shared, strict=True):
        moved, d = reference.shifted(shift), np.column_stack((-sine, 0 * sine, -np.sqrt(1 - sine**2)))
        with np.errstate(all="ignore"):
            passed = (moved.trace(np.broadcast_to(moved.sensor, d.shape), d, NM, reverse=True).outer <= 0).all(axis=1)
        assert np.count_nonzero(np.diff(passed)) == (1 if shift < -1 else 3)
        assert values[-1] == pytest.approx(2 * math.pi * sine[passed].sum() / 20000, rel=0.03)


@pytest.mark.parametrize("singlets, stop_radius, sensor_z, uv", [
    ([(*THICK, {"tilt_y_deg": 2.0})], 0.25, 16.1, (0.0, 0.0)),  # an uneven ring
    ([(*THICK, {})], 0.12, 16.4, (0.4, -0.1)),
    ([(3.0, 5.0, 40.0, 4.0, 3.6, {}), (7.6, 9.0, -6.0, 4.0, 3.9, {"x": 0.1})], 0.15, 15.5, (0.0, 0.2))])
def test_thin_parts_of_the_light_match_an_independent_count(singlets, stop_radius, sensor_z, uv):
    request = _behind_a_stop(*singlets, stop_radius=stop_radius, sensor_z=sensor_z)
    train, reference, uv = sq.sequential_train(ValidationRequest.model_validate(request), "sensor"), _oracle(request), np.array(uv)
    found = pt.direction_box(train, train.medium(NM), uv, _around(0.0, 0.0, 0.05))
    light = pt.total_irradiance(train, train.medium(NM), uv, found, 257, LOSSLESS)
    count, passed = 1200, 0
    for u in np.array_split((np.arange(count) + 0.5) * 2 / count - 1, 8):
        c = np.stack(np.meshgrid(u, (np.arange(count) + 0.5) * 2 / count - 1, indexing="ij"), axis=-1).reshape(-1, 2)
        c = c[np.sum(c * c, axis=1) < 1]
        d = np.column_stack((-c, -np.sqrt(1 - np.sum(c * c, axis=1))))
        with np.errstate(all="ignore"):
            rays = reference.trace(np.broadcast_to(reference.sensor + [*uv, 0.0], d.shape), d, NM, reverse=True)
            passed += int((rays.outer <= 0).all(axis=1).sum())
    assert light.issues.clean and found.parts is not None
    assert light.clear_sr == pytest.approx(passed * (2 / count) ** 2, rel=0.03)


@pytest.mark.parametrize("request_, uv, half", [
    (_behind_a_stop((*THICK, {"tilt_y_deg": 2.0}), stop_radius=0.25, sensor_z=16.1), (0.0, 0.3), 0.9),
    (asymmetric(stop_radius=0.4), (0.5, 0.2), 0.1), (_leaning(asymmetric(), -20), (3.0, -3.0), 0.6)])
def test_a_square_called_dark_holds_no_light(request_, uv, half):
    train = sq.sequential_train(ValidationRequest.model_validate(request_), "sensor", optical_axis=(0, 0, 1))
    medium, uv, c = train.medium(NM), np.array(uv), _around(0, 0, half).grid(300)
    c, heights = c[pt._reverse(train, medium, uv, c, False).passed], pt.dark_cells.spans(train)
    assert len(c) > 100
    for side in 2 / 33 * 0.5 ** np.arange(6):
        squares = np.unique(np.floor((c + 1) / side).astype(np.int64), axis=0)
        assert pt._open_squares(train, medium, uv, heights, squares, side)[0].all()


def test_nine_positions_take_at_most_three_times_the_rays_of_one():
    project, asked = (json.loads((EXAMPLE / name).read_text(encoding="utf-8")) for name in ("project.json", "request.json"))
    asked.update(fields=asked["fields"][1:2], spectrum=asked["spectrum"][1:2])
    shifts = [round(0.02 * k, 2) for k in range(-4, 5)]
    one = project_imaging(project, {**asked, "sensor_shifts_mm": [0.0]})
    nine, separate = (project_imaging(project, {**asked, "sensor_shifts_mm": shifts, "reuse_rays": reuse}) for reuse in (True, False))
    few, many = ([level["rays_traced"] for level in doc["fields"][0]["levels"]] for doc in (one, nine))
    assert len(few) == len(many) == 2 and sum(many) <= 3 * sum(few)
    for a, b in zip(nine["positions"], separate["positions"], strict=True):
        a, b = a["fields"][0], b["fields"][0]
        for name in ("numerical", "projected_irradiance"):
            x, y = ((r["relative_illumination"][name].get("numerical") or r["relative_illumination"][name])["values"] for r in (a, b))
            assert x == pytest.approx(y, rel=0, abs=1e-9)
        for x, y in zip(a["levels"], b["levels"], strict=True):
            assert x["colours"][0]["projected_sr"] == pytest.approx(y["colours"][0]["projected_sr"], rel=0, abs=1e-9)


def test_every_shared_position_matches_an_independent_integral():
    shifts = (-0.3, 0.0, 0.4)
    asked = ask((8, 180), samples=(257,), lines=GREEN, shifts=shifts, mtf=0.5, illumination=None) | {"mtf": False}
    doc, reference = sensor_imaging(asymmetric(), asked), _oracle(asymmetric())
    assert len(doc["fields"][0]["traces"]) == 1
    for shift, position in zip(shifts, doc["positions"], strict=True):
        moved = reference.shifted(shift)
        expected = moved.point_irradiance(moved.chief_ray(oracle.direction(8, 180), NM), NM)
        light = position["fields"][0]["relative_illumination"]["projected_irradiance"]
        assert light["numerical"]["values"][0] == pytest.approx(expected, rel=1e-3)
