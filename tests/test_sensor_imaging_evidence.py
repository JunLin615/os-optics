"""What a sensor-imaging report gives another program: the terms of the sums over colours, the F-number and the proof of a block."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

import sequential_oracle as oracle
from os_optics import ValidationRequest
from os_optics.results import pupil_transfer as pt
from os_optics.results import sensor_imaging
from os_optics.results import sequential as sq
from sensor_imaging_cases import asymmetric, ask, objective

LOOSE = {"mtf": 0.9, "illumination": 0.9}


def _rows(doc, position=0):
    return {row["field_id"]: row for row in doc["positions"][position]["fields"]}


def _combined(colours, axis, frequency=0):
    """The documented sum, from JSON numbers alone."""

    light = [(c["weight"] * c["transmitted_dc"], complex(*c["transfer"][frequency][axis])) for c in colours]
    return sum(share * h for share, h in light) / sum(share for share, _ in light)


def test_the_terms_of_every_density_give_the_combined_numbers():
    doc = sensor_imaging(asymmetric(), ask((8, 0), (8, 180), samples=(33, 65), shifts=(0.0, 0.02), frequencies=(20.0, 50.0), colour_evidence=True, **LOOSE))
    for position in (0, 1):
        for row in _rows(doc, position).values():
            assert [level["pupil_samples"] for level in row["levels"]] == [33, 65]
            for k, level in enumerate(row["levels"]):
                for f in (0, 1):
                    for axis in ("meridional", "sagittal"):
                        assert abs(_combined(level["colours"], axis, f)) == pytest.approx(row["mtf"][f][axis]["numerical"]["values"][k], rel=1e-12)
                light = sum(c["weight"] * c["projected_sr"] for c in level["colours"])
                assert light == pytest.approx(row["relative_illumination"]["projected_irradiance"]["numerical"]["values"][k], rel=1e-12)
                for c in level["colours"]:
                    assert c["unavailable"] == [] and 0 < c["transmitted_dc_mm2"] < c["clear_area_mm2"] < doc["incident_area_mm2"]
                    assert c["transmitted_dc"] == pytest.approx(c["transmitted_dc_mm2"] / doc["incident_area_mm2"], rel=1e-15)
                    assert c["rays"]["launched"] == c["rays"]["passed"] + sum(lost["rays"] for lost in c["rays"]["lost"])
    # Lateral colour is a phase between the colours about one common point.
    colours = _rows(doc)["8/0"]["levels"][-1]["colours"]
    phases = [math.atan2(*reversed(c["transfer"][1]["meridional"])) for c in colours]
    assert max(phases) - min(phases) > 0.05
    json.dumps(doc, allow_nan=False)


def test_one_density_gives_raw_terms_and_no_stated_result():
    request = ask((5, 0), samples=(33,))
    row = _rows(sensor_imaging(asymmetric(), {**request, "colour_evidence": True}))["5/0"]
    assert row["mtf"][0]["sagittal"]["reason"] == "CONVERGENCE_NOT_CHECKED" and "value" not in row["mtf"][0]["sagittal"]
    (level,) = row["levels"]
    assert all(c["transfer"][0]["sagittal"] is not None and c["projected_sr"] > 0 for c in level["colours"])
    assert "levels" not in _rows(sensor_imaging(asymmetric(), request))["5/0"]


def test_an_undersampled_phase_gives_no_transfer_term_but_keeps_the_light():
    doc = sensor_imaging(objective(), ask((0, 0), samples=(16, 17), shifts=(3.0,), colour_evidence=True, **LOOSE))
    colours = _rows(doc)["0/0"]["levels"][-1]["colours"]
    for c in colours:
        assert c["transfer"][0]["meridional"] is None and c["transmitted_dc"] > 0
        assert {(m["quantity"], m["axis"], m["cause"], m["reason"]) for m in c["unavailable"]} == {
            ("transfer", axis, "NUMERICAL", "PHASE_UNDERSAMPLED") for axis in ("meridional", "sagittal")}


def test_missing_absorption_withholds_every_term_it_touches():
    request = objective()
    del request["project"]["materials"][2]["absorption_coefficient_per_mm"]
    colours = _rows(sensor_imaging(request, ask((0, 0), samples=(33,), colour_evidence=True)))["0/0"]["levels"][0]["colours"]
    for c in colours:
        assert (c["transmitted_dc"], c["transmitted_dc_mm2"], c["projected_sr"], c["transfer"][0]["meridional"]) == (None, None, None, None)
        assert {(m["quantity"], m["cause"], m["reason"]) for m in c["unavailable"]} == {
            (q, "MODEL", "BULK_LOSS_NOT_ESTABLISHED") for q in ("transmitted_dc", "transfer", "projected_sr")}


# ------------------------------------------------------------------------------------------------------ F-number


def test_the_f_number_is_the_focal_length_over_the_entrance_pupil():
    request, _, _ = oracle.perfect_conic()  # a clear radius of 4 mm at the first vertex, f = 40 mm
    f_number = sensor_imaging(request, ask((0, 0), samples=(33,), lines=((587.56, 1.0),), mtf=0.9))["f_number"]
    assert f_number["entrance_pupil_diameter_mm"] == pytest.approx(8.0, rel=1e-9) and f_number["value"] == pytest.approx(5.0, rel=1e-7)


def _behind(radius):
    """The objective with its stop behind the first component, which then forms the entrance pupil."""

    request = objective(polymer={"x": 0.03, "tilt_y_deg": 0.3})
    request["project"]["components"][0]["pose"] = {"position_mm": [0, 0, 18.0]}
    request["project"]["components"][0]["surfaces"][0]["aperture"]["radius_mm"] = radius
    return request


def test_a_stop_inside_the_lens_is_measured_through_the_glass_ahead_of_it():
    request = _behind(2.0)
    f_number = sensor_imaging(request, ask((0, 0), samples=(33,), lines=((587.56, 1.0),)))["f_number"]
    train = sq.sequential_train(ValidationRequest.model_validate(request), "sensor", optical_axis=(0, 0, 1))
    medium, axes = train.medium(587.56), sq.azimuth_axes(train, None)
    frame = sq.field_frame(train, axes, 0.0, 0.0)
    # Bisect the edge of the passing light along 16 directions, without the aimed rays that the F-number uses.
    turn = 2 * np.pi * np.arange(16) / 16
    unit, low, high = np.column_stack((np.cos(turn), np.sin(turn))), np.zeros(16), np.full(16, 5.0)
    for _ in range(40):
        middle = 0.5 * (low + high)
        passed = train.trace(medium, frame.points(unit * middle[:, None]), frame.directions(16), power=False).passed
        low, high = np.where(passed, middle, low), np.where(passed, high, middle)
    assert 2 * math.sqrt(np.mean(low**2)) == pytest.approx(f_number["entrance_pupil_diameter_mm"], rel=1e-5)
    assert f_number["entrance_pupil_diameter_mm"] > 4.5


def test_no_f_number_where_the_stop_does_not_set_the_axial_light():
    asked = ask((0, 0), samples=(33,), lines=((587.56, 1.0),))
    clipped = sensor_imaging(objective(stop_radius=6.0), asked)["f_number"]
    assert (clipped["status"], clipped["cause"], clipped["reason"]) == ("UNAVAILABLE", "MODEL", "STOP_NOT_LIMITING") and "value" not in clipped
    square = objective()
    square["project"]["components"][0]["surfaces"][0]["aperture"] = {"shape": "rectangle", "half_width_mm": 3, "half_height_mm": 3}
    assert sensor_imaging(square, asked)["f_number"]["reason"] == "ENTRANCE_PUPIL_UNDEFINED"


# ------------------------------------------------------------------------------------------------ proof of a block


def _displaced_stop(x):
    request = objective(stop_radius=1.0)
    request["project"]["components"][0]["pose"] = {"position_mm": [x, 0, 0]}
    return request


def _blocked(request):
    train = sq.sequential_train(ValidationRequest.model_validate(request), "sensor", optical_axis=(0, 0, 1))
    return pt.blocked_by(train, train.medium(587.56), sq.field_frame(train, sq.azimuth_axes(train, None), 0.0, 0.0))


def test_two_apertures_that_share_no_light_are_a_proven_block():
    # The doublet is clear to 5.2 mm. The stop passes x from 5.25 to 7.25 mm, a gap below one cell of the first search.
    why = _blocked(_displaced_stop(6.25))
    assert why.keys() == {"stop/stop", "doublet/front"} and sum(why.values()) == pytest.approx(1.0, abs=1e-12)
    doc = sensor_imaging(_displaced_stop(6.25), ask((0, 0), samples=(33, 65), colour_evidence=True, relative_illumination=False))
    row = _rows(doc)["0/0"]
    assert (row["mtf"][0]["sagittal"]["cause"], row["mtf"][0]["sagittal"]["reason"]) == ("PHYSICAL", "FIELD_BLOCKED")
    for c in row["levels"][0]["colours"]:  # dark, which is known: nothing is missing
        assert (c["transmitted_dc"], c["transfer"][0]["meridional"], c["unavailable"]) == (0.0, None, [])


@pytest.mark.parametrize("x", [6.15, 6.2])
def test_a_sliver_or_a_touching_edge_is_never_called_blocked(x):
    assert _blocked(_displaced_stop(x)) is None


# ------------------------------------------------------------------------------------------------- field directions


@pytest.mark.parametrize("w, z", [(1.0, 0.0), (1.0, 1.0), (0.7071067811865476, 0.7071067811865475), (0.7, 0.72), (0.0, 1.0)])
def test_a_turned_sensor_keeps_the_stated_field_directions(w, z):
    # At a quarter turn the sensor's own axes cannot tell the two sides of the lens apart.
    request = asymmetric()
    size = math.hypot(w, z)
    request["project"]["observations"][0]["pose"]["quaternion_wxyz"] = [w / size, 0, 0, z / size]
    asked = ask((5, 90), samples=(33,), lines=((587.56, 1.0),), azimuth_axis=[1, 0, 0], colour_evidence=True)
    doc = sensor_imaging(request, asked)
    (field,) = doc["fields"]
    assert field["direction"] == pytest.approx([0.0, math.sin(math.radians(5)), math.cos(math.radians(5))], abs=1e-12)
    u, v = (np.array(doc["sensor"][name]) for name in ("u_axis", "v_axis"))
    chief = _rows(doc)["5/90"]["chief_ray"]["value"]
    still = sensor_imaging(asymmetric(), asked)
    assert chief[0] * u + chief[1] * v == pytest.approx([*_rows(still)["5/90"]["chief_ray"]["value"], 0.0], abs=1e-9)
    turned, fixed = (_rows(d)["5/90"]["levels"][0]["colours"][0]["transfer"][0]["meridional"] for d in (doc, still))
    assert turned == pytest.approx(fixed, abs=1e-9)
