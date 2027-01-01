"""The field-angle example: a turned source gives the field point that sensor imaging gives, a shifted one does not."""

import json
import math
import runpy
from pathlib import Path

import pytest

from os_optics.local import json_api

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "field_angle" / "evaluate.py"


@pytest.fixture(scope="module")
def example():
    return runpy.run_path(str(EXAMPLE), run_name="field_angle_example")


def test_the_example_prints_each_height_beside_f_tan_theta(example, capsys):
    example["main"]()
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("focal length 19.99")
    rows = [line.split() for line in lines[1:]]
    assert [float(row[0]) for row in rows] == [5.0, 10.0]
    for row in rows:
        height, ideal = float(row[3]), float(row[7])
        assert height == pytest.approx(ideal, rel=1e-3)


def test_a_turned_source_reads_the_image_point_that_sensor_imaging_reports(example):
    lens = json.loads(example["LENS"].read_text(encoding="utf-8"))
    report = json_api.sensor_imaging(lens, {
        "observation_id": "sensor", "spectrum": [{"wavelength_nm": 587.56, "weight": 1.0}], "reference_wavelength_nm": 587.56,
        "fields": [{"field_id": "x5", "angle_deg": 5, "azimuth_deg": 0}], "frequencies_cyc_per_mm": [50], "pupil_samples": [33],
    })
    (row,) = report["positions"][0]["fields"]
    displacement = row["distortion"]["measured_focal_length"]["displacement_mm"]
    axis, _ = example["image_height"](example["at_field"](lens, 0.0))
    height, _ = example["image_height"](example["at_field"](lens, 5.0))
    assert height - axis == pytest.approx(displacement[0], abs=1e-6)


def test_a_shifted_source_stays_on_axis_and_a_narrow_plane_is_named_as_not_reached(example):
    lens = json.loads(example["LENS"].read_text(encoding="utf-8"))
    axis, _ = example["image_height"](example["at_field"](lens, 0.0))
    shifted = example["at_field"](lens, 0.0)
    shifted["components"][0]["nominal_pose"]["position_mm"][0] = -20 * math.tan(math.radians(5))
    height, issues = example["image_height"](shifted)
    # a parallel beam moved across still focuses at the axial point; off the axis its spread at the sensor is dominated by
    # the lens's aberrations, which the check before a finite area names (#585) without withholding the chief-ray height
    assert abs(height - axis) < 0.01 and set(issues) <= {"GAUSSIAN_ABERRATION_DOMINATED"}
    narrow = example["at_field"](lens, 5.0)
    narrow["observations"][0]["aperture"].update(half_width_mm=1.0, half_height_mm=1.0)
    height, issues = example["image_height"](narrow)
    assert height is None and "OBSERVATION_NOT_REACHED" in issues
