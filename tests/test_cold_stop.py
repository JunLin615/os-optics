"""Exit pupil and cold-stop match against geometry worked out here."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from cold_stop_cases import SILICON, ask, dewar, face, plane
from os_optics.cli import main
from os_optics.local import cold_stop as project_cold_stop
from os_optics.local import json_api
from os_optics.results.cold_stop import cold_stop, unavailable_quantities
from os_optics.results.sequential import SequentialError

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "cold_stop"
CELL = 1e-3  # agreement of a counted area with its closed form at the default refinement


def values(doc, *names):
    return [doc.quantity(name).value for name in names]


def seen_shares(point, pupil, opening):
    """Efficiency and fill by summing small areas of the two planes. ``pupil`` and ``opening`` are ``(distance, radius)``."""

    (far, big), (near, small) = pupil, opening
    reach = 1.2 * max(small, big * near / far) + float(np.abs(point).max())
    step = (np.arange(1500) + 0.5) / 1500 * 2 * reach - reach
    x, y = np.meshgrid(step, step)
    weight = 1.0 / (near**2 + (x - point[0])**2 + (y - point[1])**2) ** 2  # cos^2 / r^2
    through = np.hypot(x, y) <= small
    lit = np.hypot(point[0] + (x - point[0]) * far / near, point[1] + (y - point[1]) * far / near) <= big
    both = weight[through & lit].sum()
    return both / weight[through].sum(), both / weight[lit].sum()


def test_the_f4_detector_of_the_issue():
    doc = cold_stop(dewar(), ask())
    distance, diameter, f_number, area = values(doc, "exit_pupil_distance", "exit_pupil_diameter", "image_f_number", "beam_over_opening_area")
    assert (distance, diameter, f_number) == pytest.approx((40.0, 10.0, 4.0), rel=1e-9)
    assert area == pytest.approx((19.1 / (4 * 4.8)) ** 2, rel=1e-9) == pytest.approx(0.9896, abs=1e-4)
    efficiency, fill = values(doc, "cold_stop_efficiency", "cold_stop_fill_ratio")
    assert efficiency == pytest.approx(0.9896, abs=CELL) and fill == 1.0
    assert doc.analysis == "COLD_STOP" and doc.completeness.not_followed and not doc.completeness.proven


def test_a_diffractive_lens_moves_the_exit_pupil():
    power = 1 / 50
    flat = face("doe", -30.0, 9.0, "air", "air")
    flat["interaction"]["diffractive"] = {"normalization_radius_mm": 10.0, "coefficients_rad": [-power * math.pi * 100 / 4e-3], "ideal_efficiency": True}
    doc = cold_stop(dewar(lens=(flat,)), ask())
    image = 1 / (power - 1 / 10)  # the stop lies 10 mm in front of the lens
    assert values(doc, "exit_pupil_distance", "exit_pupil_diameter") == pytest.approx((30.0 - image, 10.0 * -image / 10), rel=1e-6)
    assert "other_diffraction_orders" in [n.item_id for n in doc.completeness.not_followed]


@pytest.mark.parametrize("opening, leaks, cuts", [(19.1 / 4, False, False), (5.6, True, False), (4.0, False, True)])
def test_a_large_opening_leaks_and_a_small_one_cuts(opening, leaks, cuts):
    doc = cold_stop(dewar(opening=opening), ask())
    efficiency, fill, area = values(doc, "cold_stop_efficiency", "cold_stop_fill_ratio", "beam_over_opening_area")
    expected = seen_shares(np.zeros(2), (40.0, 5.0), (19.1, 0.5 * opening))
    assert (efficiency < 1.0 - CELL, fill < 1.0 - CELL) == (leaks, cuts)
    assert (efficiency, fill) == pytest.approx(expected, abs=2 * CELL)
    assert area == pytest.approx((19.1 / (4 * opening)) ** 2, rel=1e-9)


def test_off_axis_points_see_the_pupil_and_the_opening_apart():
    point = np.array([3.0, 2.0])
    row = cold_stop(dewar(opening=5.0), ask(points_uv_mm=[point.tolist()])).arrays["configurations"][0]["points"][0]
    expected = seen_shares(point, (40.0, 5.0), (19.1, 2.5))
    assert (row["cold_stop_efficiency"], row["cold_stop_fill_ratio"]) == pytest.approx(expected, abs=2 * CELL)
    assert (row["exit_pupil_distance_mm"], row["exit_pupil_diameter_mm"]) == pytest.approx((40.0, 10.0), rel=1e-9)
    assert row["chief_ray_angle_deg"] == pytest.approx(math.degrees(math.atan(np.hypot(3, 2) / 40)), rel=1e-9)


def test_a_window_moves_the_exit_pupil_towards_the_detector():
    bare, window = (values(cold_stop(dewar(window=w), ask()), "exit_pupil_distance")[0] for w in (None, (-25.0, 1.0)))
    assert bare - window == pytest.approx(1.0 - 1.0 / SILICON, rel=1e-6)


def test_the_exit_pupil_is_the_stop_imaged_by_the_lens():
    lens = [face("s1", -30.0, 9.0, "air", "silicon", curvature=1 / 60.0), face("s2", -29.99, 9.0, "silicon", "air")]
    doc = cold_stop(dewar(stop_z=-40.0, lens=lens), ask())
    power, before, thickness = (SILICON - 1) / 60.0, 10.0, 0.01  # y-nu of a point and a height at the stop
    slope = lambda y, u: (y + thickness * (u - y * power) / SILICON, u - y * power)  # noqa: E731
    (y, u), (y2, u2) = slope(before, 1.0), slope(1.0, 0.0)
    image = -y / u  # behind the last vertex
    magnification = y2 + image * u2
    assert values(doc, "exit_pupil_distance", "exit_pupil_diameter") == pytest.approx([29.99 - image, 10.0 * abs(magnification)], rel=1e-6)


def test_the_limiting_face_is_the_stop_only_when_it_is_unique():
    lens = [face("s1", -36.0, 4.0, "air", "silicon"), face("s2", -35.0, 6.0, "silicon", "air")]
    request = dewar(lens=lens)
    request["project"]["components"][0]["surfaces"].pop(0)
    found = cold_stop(request, ask())
    stop = found.arrays["configurations"][0]["aperture_stop"]
    assert (stop["surface_id"], stop["identified_by"]) == ("lens/s1", "LIMITS_AXIAL_BEAM")
    assert found.quantity("exit_pupil_diameter").value == pytest.approx(8.0, rel=1e-9)
    # a rear rim that the same axial cone just touches
    lens[1]["aperture"]["radius_mm"] = 4.0 * 35.0 / (35.0 + 1.0 / SILICON)
    tied = cold_stop(request, ask())
    stop = tied.arrays["configurations"][0]["aperture_stop"]
    assert stop["surface_id"] is None and set(stop["candidates"]) == {"lens/s1", "lens/s2"}
    assert ("exit_pupil_distance", "APERTURE_STOP_NOT_UNIQUE") in unavailable_quantities(tied)
    assert tied.quantity("cold_stop_efficiency").value is not None  # it needs no stop
    assert cold_stop(request, ask(stop_surface_id="lens/s2")).quantity("exit_pupil_distance").value == pytest.approx(35.0, rel=1e-9)


def test_a_cold_filter_rim_is_cold_and_a_window_rim_is_warm():
    faces = [face("front", -25.0, 2.0, "air", "silicon"), face("back", -24.0, 2.0, "silicon", "air")]
    layer = [{"instance_id": "plate", "surfaces": faces}]
    shares = [values(cold_stop(dewar(layers=layer), ask(interface={"layers": [{"role": role, "surface_ids": ["plate/front", "plate/back"]}]})),
                     "cold_stop_efficiency")[0] for role in ("COLD_FILTER", "WINDOW")]
    assert shares[0] == 1.0 and shares[1] < 0.6


def test_a_shield_wall_blocks_without_changing_the_efficiency():
    disc = {**plane("baffle", -10.0, 0.6), "interaction": {"kind": "absorber"}}
    with_disc, without = (cold_stop(dewar(opening=5.6, extra=extra), ask()) for extra in ([disc], []))
    fill = with_disc.quantity("cold_stop_fill_ratio").value
    assert fill == pytest.approx(1.0 - (0.6 / 10 * 40 / 5) ** 2, abs=5 * CELL)
    assert with_disc.quantity("cold_stop_efficiency").value < without.quantity("cold_stop_efficiency").value  # the disc hides only scene


def test_drawing_tolerances_and_the_height_datum():
    shield = {"value_mm": 19.0, "datum": "COLD_STOP", "tolerance_mm": 0.2}
    doc = cold_stop(dewar(), ask(cold={"opening_diameter_mm": 4.8, "opening_tolerance_mm": [0.05, 0.1], "axial_tolerance_mm": 0.05},
                                 interface={"cold_shield_height": shield}))
    assert doc.quantity("cold_stop_efficiency_within_tolerance").value == pytest.approx(
        seen_shares(np.zeros(2), (40.0, 5.0), (19.05, 2.45))[0], abs=2 * CELL)
    assert doc.quantity("cold_shield_height_difference").value == pytest.approx(0.1)
    assert doc.arrays["configurations"][0]["cold_shield_height"]["within_tolerance"] is True
    flange = cold_stop(dewar(), ask(interface={"cold_shield_height": {"value_mm": 23.0, "datum": "MOUNTING_FLANGE"}}))
    assert ("cold_shield_height_difference", "DATUM_NOT_MODELLED") in unavailable_quantities(flange)


def test_pixels_come_from_the_detector_model():
    detector = {"pixel_pitch_mm": [0.015, 0.015], "pixel_count": [640, 512]}
    points = cold_stop(dewar(), ask(interface={"detector": detector}, refinements=2)).arrays["configurations"][0]["points"]
    corner = [319.5 * 0.015, 255.5 * 0.015]
    assert len(points) == 9 and points[-1]["uv_mm"] == pytest.approx(corner)


def test_refinement_settles_and_an_unmet_tolerance_is_said():
    row = cold_stop(dewar(opening=5.0), ask(refinements=6)).arrays["configurations"][0]["points"][0]
    exact = seen_shares(np.zeros(2), (40.0, 5.0), (19.1, 2.5))[0]
    errors = [abs(level["cold_stop_efficiency"] - exact) for level in row["levels"]]
    assert errors[-1] < 2e-4 and errors[-1] < errors[0]
    met = cold_stop(dewar(opening=5.0), ask(convergence_absolute=0.01))
    unmet = cold_stop(dewar(opening=5.0), ask(convergence_absolute=1e-9, refinements=2))
    assert met.quantity("cold_stop_efficiency").convergence.converged is True and not unavailable_quantities(met)
    assert ("cold_stop_efficiency", "NOT_CONVERGED") in unavailable_quantities(unmet)


@pytest.mark.parametrize("change, message", [
    ({"cold": {"surface_id": "lens/nothing"}}, "not a face"),
    ({"cold": {"opening_diameter_mm": 5.0}}, "differs"),
    ({"cold": {"axial_tolerance_mm": 25.0}}, "past its neighbour"),
    ({"interface": {"cold_shield_height": {"value_mm": 20.0}}}, "datum"),
])
def test_contradictions_are_refused(change, message):
    with pytest.raises(SequentialError, match=message):
        cold_stop(dewar(), ask(**change))


@pytest.fixture(scope="module")
def example():
    sys.path.insert(0, str(EXAMPLE))
    try:
        import evaluate
        return evaluate.build_project(), evaluate.REQUEST
    finally:
        sys.path.remove(str(EXAMPLE))
        sys.modules.pop("evaluate", None)


def test_configurations_give_the_drift_and_the_worst_one(example):
    project, request = example
    doc = project_cold_stop(project, request)
    near, far = (doc.quantity(f"{cid}:exit_pupil_distance").value for cid in ("near", "far"))
    assert near != pytest.approx(far, abs=1e-3)
    assert doc.quantity("exit_pupil_drift").value == pytest.approx(abs(far - near))
    across = doc.arrays["across_configurations"]
    assert across["exit_pupil_distance_range_mm"] == sorted((near, far))
    worst = across["worst_configuration"]["cold_stop_efficiency"]
    assert doc.quantity(f"{worst}:cold_stop_efficiency").value == min(doc.quantity(f"{c}:cold_stop_efficiency").value for c in ("near", "far"))
    alone = project_cold_stop(project, request, configuration_ids=["far"])
    assert alone.quantity("exit_pupil_distance").value == far and alone.settings["configuration_id"] == "far"


def test_json_and_command_line_give_the_same_document(example, tmp_path, capsys):
    project, request = example
    (tmp_path / "p.json").write_text(json.dumps(project), encoding="utf-8")
    (tmp_path / "r.json").write_text(json.dumps(request), encoding="utf-8")
    code = main(["project", "cold-stop", str(tmp_path / "p.json"), "--request", str(tmp_path / "r.json"), "--configuration", "near"])
    shown = json.loads(capsys.readouterr().out)
    reply = json_api.cold_stop(project, request, configuration_ids=["near"])
    assert code == 0 and reply == {"ok": True, "analysis": shown}
    refused = json_api.cold_stop(project, {**request, "stop_surface_id": "nowhere"})
    assert refused["ok"] is False and refused["error"]["code"] == "STOP_UNKNOWN"


def test_cold_stop_can_refine_beyond_the_default_limit():
    request = ask(direction_samples=16, refinements=7, work_limits={"refinements": 7})
    row = cold_stop(dewar(), request).arrays["configurations"][0]["points"][0]
    assert row["levels"][-1]["samples_across"] == 16 * 2**7
    assert row["cold_stop_efficiency"] == pytest.approx((19.1 / (4 * 4.8)) ** 2, abs=CELL)
