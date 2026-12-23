"""The public routes to sensor imaging: Project call, saved run, JSON API, command line and the shipped example."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from os_optics.cli import main
from os_optics.contracts.sensor_imaging import SensorImagingRequestV1
from os_optics.local import EvaluationSession, json_api, run_optical_project, sensor_imaging
from os_optics.results import SequentialError, load_run

EXAMPLE = Path(__file__).parents[1] / "examples" / "sensor_imaging"


def _read(name):
    return json.loads((EXAMPLE / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def project():
    return _read("project.json")


@pytest.fixture(scope="module")
def small():
    """The example's request at one field and low density."""

    request = _read("request.json")
    request.update(fields=request["fields"][1:2], pupil_samples=[17, 33], sensor_shifts_mm=[0],
                   convergence={"mtf_absolute": 0.5, "relative_illumination_absolute": 0.5})
    return request


@pytest.fixture(scope="module")
def direct(project, small):
    return sensor_imaging(project, small)


def _numbers(node, path=()):
    """Every number of a document by its place."""

    if isinstance(node, dict):
        return {k: v for name, child in node.items() for k, v in _numbers(child, (*path, name)).items()}
    if isinstance(node, list):
        return {k: v for i, child in enumerate(node) for k, v in _numbers(child, (*path, i)).items()}
    return {path: node}


def test_the_example_report_is_reproduced(project):
    stored, fresh = _numbers(_read("report.json")), _numbers(sensor_imaging(project, _read("request.json")))
    assert stored.keys() == fresh.keys()
    for place, value in stored.items():
        if isinstance(value, float) and not isinstance(value, bool):
            assert fresh[place] == pytest.approx(value, rel=1e-6, abs=1e-7), place
        elif "hash" not in str(place):
            assert fresh[place] == value, place


def test_the_request_round_trips_and_its_schema_is_public():
    request = _read("request.json")
    model = SensorImagingRequestV1.model_validate(request)
    assert SensorImagingRequestV1.model_validate_json(model.model_dump_json()) == model
    assert json_api.json_schema("sensor-imaging-request")["schema"]["title"] == "SensorImagingRequestV1"
    assert json_api.capabilities()["field_analyses"]["sensor_imaging"]["schema_kind"] == "sensor-imaging-request"


def test_a_saved_run_a_session_and_the_json_api_give_the_same_report(project, small, direct, tmp_path):
    run_optical_project(project, output_dir=tmp_path / "run")
    saved = load_run(tmp_path / "run").sensor_imaging(small)
    assert saved["run"]["input_hash"] == saved["request_hash"] == direct["request_hash"] == direct["project"]["engine_input_hash"]
    session = EvaluationSession()
    held = [sensor_imaging(project, small, session=session) for _ in range(2)]
    reply = json_api.sensor_imaging(project, small)
    assert reply.pop("ok") is True
    for doc in (saved, *held, reply):
        assert (doc["positions"], doc["fields"]) == (direct["positions"], direct["fields"])


def test_timings_come_only_from_the_callers_clock(project, small, direct):
    ticks = iter(range(100))
    timed = sensor_imaging(project, small, clock=lambda: float(next(ticks)))
    assert [level["seconds"] for level in timed["fields"][0]["levels"]] == [1.0, 1.0]
    assert [level["seconds"] for level in direct["fields"][0]["levels"]] == [None, None]
    assert timed["positions"] == direct["positions"]


def test_a_model_band_outside_the_request_blocks_every_number(project, small):
    # Lowering keeps the declared band, and the report must not go beyond it although the glass formula does.
    narrow = deepcopy(project)
    bodies = [part for m in narrow["optical_models"] if m["model_id"].startswith("polymer") for part in _dicts(m) if "valid_band_nm" in part]
    assert bodies
    for part in bodies:
        part["valid_band_nm"].update(min_nm="500", max_nm="700")
    row = sensor_imaging(narrow, small)["positions"][0]["fields"][0]
    for quantity in (row["chief_ray"], row["relative_illumination"], row["mtf"][0]["sagittal"], row["distortion"]["measured_focal_length"]):
        assert (quantity["status"], quantity["cause"], quantity["reason"]) == ("UNAVAILABLE", "MODEL", "MODEL_WAVELENGTH_OUTSIDE_BAND")


def _dicts(node):
    if isinstance(node, dict):
        yield node
        node = list(node.values())
    if isinstance(node, list):
        for child in node:
            yield from _dicts(child)


def test_refusals_keep_their_codes(project, small):
    broken = {**small, "observation_id": "nowhere"}
    with pytest.raises(SequentialError):
        sensor_imaging(project, broken)
    assert json_api.sensor_imaging(project, broken) == {
        "ok": False, "error": {"code": "OBSERVATION_UNKNOWN", "message": "no observation plane 'nowhere' in the Engine request"}}
    assert json_api.sensor_imaging({}, small)["ok"] is False


def test_command_line_exit_codes_tell_stated_from_unavailable(small, tmp_path, capsys):
    request = tmp_path / "request.json"

    def call(document):
        request.write_text(json.dumps(document), encoding="utf-8")
        code = main(["project", "sensor-imaging", str(EXAMPLE / "project.json"), "--request", str(request)])
        return code, json.loads(capsys.readouterr().out)

    code, doc = call(small)
    assert code == 0 and doc["schema"] == "os-optics.sensor-imaging"
    code, doc = call({**small, "pupil_samples": [17]})
    assert code == 2 and doc["positions"][0]["fields"][0]["mtf"][0]["sagittal"]["reason"] == "CONVERGENCE_NOT_CHECKED"
    # Without tolerances the request asks for the readings of one density, and they are there.
    code, doc = call({key: value for key, value in small.items() if key != "convergence"} | {"pupil_samples": [17]})
    reading = doc["positions"][0]["fields"][0]["mtf"][0]["sagittal"]
    assert code == 0 and reading["reason"] == "CONVERGENCE_NOT_CHECKED" and 0 < reading["numerical"]["values"][0] < 1
    # One missing density is an unavailable number, however many others have a reading.
    code, doc = call({key: value for key, value in small.items() if key != "convergence"} | {"pupil_samples": [16, 24], "sensor_shifts_mm": [0.4]})
    reading = doc["positions"][0]["fields"][0]["mtf"][0]["sagittal"]
    assert code == 2 and reading["reason"] == "PHASE_UNDERSAMPLED" and reading["numerical"]["values"][1] > 0
    code, doc = call({**small, "pupil_samples": []})
    assert code == 65 and doc["error"]["code"] == "SENSOR_IMAGING_INVALID"
