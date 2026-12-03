"""A modulator's FILE pattern reaches every path that lowers or traces its Project, and nothing guesses a pattern it was not
given (review of the modulator change, os-optics#170).

* A trace of a scene lowered without the pattern store refuses a pattern file (``MODULATOR_PATTERN_NOT_SUPPLIED``), never
  traces it as an unknown pattern; every analysis that traces a run again passes the run's store: the analyses of a run
  whose DMD shows an all-ones FILE pattern equal those of its UNIFORM 1 twin.
* The Project's own surfaces read the files beside it: readings, the requirements exit contract, edits, optical solids,
  the network export.
* A configured run's pattern copies beside ``project.json`` are verified; malformed ``.npy`` bytes are refused as
  ``MODULATOR_PATTERN_INVALID``; a run never removes a pattern file of the person's; names that one file system would
  merge are refused.
* Readings: an ambiguous polarization metric names its candidate routes, and a reading carries no verdict on a target.
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np
import pytest

from os_optics.cli import main
from os_optics.contracts.request import ValidationRequest
from os_optics.errors import EngineInputError
from os_optics.local import json_api, lower_project, run_optical_project, verify_run_artifacts
from os_optics.local.configurations import run_configured_project
from os_optics.local.errors import LocalRunError
from os_optics.local.project_ops import update_project
from os_optics.optics.materials.library import MaterialLibrary
from os_optics.optics.rays.tracer import MODULATOR_PATTERN_NOT_SUPPLIED, Tracer
from os_optics.results import load_run
from os_optics.scene.lower import lower_scene

from local_helpers import plane, project, source
from test_modulator_run import (DMD, DMD_PARAMETERS, MODULATOR_CATALOG, SLM, catalog_device, codes, file_pattern, native_project,
                                npy, scene)

ONES = np.ones((1080, 1920), dtype=np.uint8)
UNIFORM_ON = {"kind": "UNIFORM", "content": "BINARY", "value": "1"}


def _write(directory: Path, pattern: dict, data: bytes | None = None, *, name: str = "mirrors.npy", targets: list | None = None) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    if data is not None:
        (directory / name).write_bytes(data)
    document = scene(catalog_device(DMD, pattern))
    if targets is not None:
        document["targets"] = targets
    path = directory / "project.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _cli(args: list[str]) -> tuple[int, dict]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = main(args)
    return code, json.loads(out.getvalue())


@pytest.fixture(scope="module")
def twin_runs(tmp_path_factory):
    """The DMD with every mirror on, shown as a FILE pattern and as UNIFORM 1, each run and reopened."""

    root = tmp_path_factory.mktemp("twins")
    data = npy(ONES)
    loaded = {}
    for name, pattern in (("file", file_pattern("BINARY", "mirrors.npy", data)), ("uniform", UNIFORM_ON)):
        path = _write(root / name, pattern, data)
        run_optical_project(path, catalog=MODULATOR_CATALOG.read_bytes(), output_dir=root / name / "run")
        loaded[name] = load_run(root / name / "run", verify=True)
    loaded["directory"] = root / "file" / "run"
    return loaded


def _quantities(result) -> list[tuple]:
    return [(q.quantity_id, q.state.value, q.value) for q in result.quantities]


# ----------------------------------------------------------------------------------------------- the trace refuses


def test_a_trace_refuses_a_pattern_file_whose_array_it_was_not_given(twin_runs):
    run = twin_runs["file"]
    request = ValidationRequest.model_validate(run.request)
    cfg = request.configuration.numerical
    library = MaterialLibrary(request.project.materials, cfg)
    unread, _ = lower_scene(request.project, cfg, library)  # (an analysis of the geometry: the arrays are not read)
    with pytest.raises(EngineInputError) as caught:
        Tracer(unread, library, cfg, include_pupil=True).run()
    assert caught.value.code.value == "INVALID_INPUT" and caught.value.context["reason"] == MODULATOR_PATTERN_NOT_SUPPLIED
    # with the run's store it traces the one beam the run traced
    read, _ = lower_scene(request.project, cfg, library, patterns=run.patterns)
    arrivals = Tracer(read, library, cfg, include_pupil=True).run().arrivals
    # (the mirror lattice diffracts the on-state light: the beam carries at most fill factor x mirror reflectance of it)
    assert [a.observation_id for a in arrivals] == ["OUT"] and arrivals[0].power_bound_W == pytest.approx(8.096e-4, rel=1e-12)


def test_the_analyses_of_a_file_pattern_run_equal_those_of_its_uniform_twin(twin_runs):
    file_run, uniform_run = twin_runs["file"], twin_runs["uniform"]
    assert file_run.identity()["trace_hash"] == uniform_run.identity()["trace_hash"]
    ghosts = _quantities(file_run.ghosts("OUT"))
    assert ghosts == _quantities(uniform_run.ghosts("OUT"))
    (primary,) = [q for q in file_run.ghosts("OUT").quantities if q.quantity_id == "SRC#0.primary_power_relative_to_line"]
    # (the on-state beam, alone, carries at most fill factor x mirror reflectance: the lattice diffracts it, a bound)
    assert primary.state.value == "BOUNDED" and primary.reason == "BEAM_POWER_UNKNOWN" and primary.value is None
    assert primary.interval.lower == 0.0 and primary.interval.upper == pytest.approx(0.8096, rel=1e-9)
    assert _quantities(file_run.imaging("OUT")) == _quantities(uniform_run.imaging("OUT"))
    asked = [{"reading_id": "p", "metric": "power_W", "observation_id": "OUT", "source_id": "SRC"}]
    answers = file_run.readings(asked)
    assert answers == uniform_run.readings(asked)
    # (a transparent plane: light of unknown power may cross it more than once, so the reading is bounded below only)
    assert answers[0]["quantity"]["state"] == "BOUNDED" and answers[0]["quantity"]["value"] is None
    assert answers[0]["quantity"]["interval"]["lower"] == 0.0


def test_results_readings_of_a_file_pattern_run_on_the_command_line(twin_runs, tmp_path):
    readings = tmp_path / "readings.json"
    readings.write_text(json.dumps([{"reading_id": "p", "metric": "power_W", "observation_id": "OUT", "source_id": "SRC"}]),
                        encoding="utf-8")
    code, reply = _cli(["results", "readings", str(twin_runs["directory"]), "--readings", str(readings)])
    assert code == 0, reply
    (answer,) = reply["readings"]
    assert answer["quantity"] == twin_runs["file"].readings(json.loads(readings.read_text(encoding="utf-8")))[0]["quantity"]
    assert answer["quantity"]["state"] == "BOUNDED"


# ----------------------------------------------------------------------------------------------- the Project's surfaces


def test_requirements_contract_of_a_file_pattern_project_assessing_no_target_is_refused(tmp_path):
    targets = [{"target_id": "pw", "metric": "observed_power_W", "observation_id": "OUT", "minimum": 1.0, "unit": "W"}]
    data = npy(ONES)
    for name, pattern in (("file", file_pattern("BINARY", "mirrors.npy", data)), ("uniform", UNIFORM_ON)):
        path = _write(tmp_path / name, pattern, data, targets=targets)
        code, reply = _cli(["project", "evaluate", str(path), "--catalog", str(MODULATOR_CATALOG), "--status-contract", "requirements"])
        assert code == 64 and reply["error"]["code"] == "REQUIREMENTS_NOT_SELECTED", (name, reply)
        # selecting the requirements assesses the target: at least 0.8 mW reach the plane, so 1 W is not decided (exit 2)
        code, reply = _cli(["project", "evaluate", str(path), "--catalog", str(MODULATOR_CATALOG), "--status-contract", "requirements",
                            "--outputs", "readings,requirements"])
        assert reply["exit_contract"] == "requirements" and reply["requirements"]["indeterminate"] == ["pw"], name
        assert code == 2


def test_an_edit_of_a_file_pattern_project_is_checked_with_its_pattern_files(tmp_path):
    data = npy(ONES)
    (tmp_path / "on.npy").write_bytes(data)
    path = tmp_path / "project.json"
    path.write_text(json.dumps(native_project("modulator.dmd_tilt", DMD_PARAMETERS, file_pattern("BINARY", "on.npy", data))), encoding="utf-8")
    ops = [{"op": "set_value", "address": "optical_models/dev/model/fill_factor", "value": "0.9"}]
    assert update_project(path, ops, require_check=True).check["ok"]
    reply = json_api.update_project(str(path), ops, {"require_check": True})
    assert reply["ok"] and reply["check"]["ok"], reply
    # a JSON host passes the files; without them the check names the missing file
    document = json.loads(path.read_text(encoding="utf-8"))
    assert json_api.update_project(document, ops, {"require_check": True}, {"on.npy": data})["ok"]
    refused = json_api.update_project(document, ops, {"require_check": True})
    assert [p["code"] for p in refused["error"]["problems"]] == ["MODULATOR_PATTERN_MISSING"]
    (tmp_path / "ops.json").write_text(json.dumps(ops), encoding="utf-8")
    code, reply = _cli(["project", "update", str(path), "--ops", str(tmp_path / "ops.json"), "--require-check"])
    assert code == 0 and reply["check"]["ok"]
    elsewhere = tmp_path / "patterns"
    elsewhere.mkdir()
    (tmp_path / "on.npy").rename(elsewhere / "on.npy")
    code, reply = _cli(["project", "update", str(path), "--ops", str(tmp_path / "ops.json"), "--require-check",
                        "--pattern-dir", str(elsewhere)])
    assert code == 0 and reply["check"]["ok"]


def test_solids_and_the_network_take_a_file_pattern_project(tmp_path):
    data = npy(ONES)
    path = _write(tmp_path, file_pattern("BINARY", "mirrors.npy", data), data)
    catalog = MODULATOR_CATALOG.read_bytes()
    assert json_api.check_project(str(path), catalog=catalog)["ok"]
    solids = json_api.inspect_optical_solids(str(path), catalog=catalog)
    assert solids["ok"], solids
    # a document without its files: the solids read no pattern array
    assert json_api.inspect_optical_solids(json.loads(path.read_text(encoding="utf-8")), catalog=catalog)["ok"]
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert main(["project", "solids", str(path), "--catalog", str(MODULATOR_CATALOG)]) == 0
    # the network refuses the modulator itself, as for a uniform pattern
    for document in (str(path), json.loads(_write(tmp_path / "uniform", UNIFORM_ON).read_text(encoding="utf-8"))):
        network = json_api.linear_optical_network(document, catalog=catalog)
        assert not network["ok"] and [p["code"] for p in network["error"]["problems"]] == ["PHASE_UNDEFINED_MODULATOR"], network


# ----------------------------------------------------------------------------------------------- run files


def test_verify_of_a_configured_run_checks_the_pattern_copies_beside_its_project(tmp_path):
    array = np.zeros((1080, 1920), dtype=np.int8)
    array[:, ::2] = 1
    data = npy(array)
    (tmp_path / "m.npy").write_bytes(data)
    document = scene(catalog_device(DMD, file_pattern("BINARY", "m.npy", data)))
    document["configurations"] = [{"configuration_id": c, "observation_poses": [{"observation_id": "OUT", "pose": {
        "position_mm": [0.0, 0.0, z], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}}]} for c, z in (("near", 140.0), ("far", 160.0))]
    (tmp_path / "project.json").write_text(json.dumps(document), encoding="utf-8")
    out = tmp_path / "run"
    run_configured_project(tmp_path / "project.json", catalog=MODULATOR_CATALOG.read_bytes(), output_dir=out)
    assert verify_run_artifacts(out) == ()
    (out / "m.npy").write_bytes(npy(np.zeros((1080, 1920), dtype=np.int8)))
    assert verify_run_artifacts(out) == ("m.npy: size or SHA-256 differs from manifest.json",)
    with contextlib.redirect_stdout(io.StringIO()):
        assert main(["project", "verify", str(out)]) != 0
    (out / "m.npy").unlink()
    assert verify_run_artifacts(out) == ("m.npy: missing",)


def _header(text: str) -> bytes:
    header = text.encode("latin1")
    header += b" " * (64 - (10 + len(header) + 1) % 64) + b"\n"
    return b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header + b"\x00" * 160


@pytest.mark.parametrize("data", [
    _header("{bad"), _header("("), _header('"""'), _header("{'descr': '<f8', 'fortran_order': False, 'shape': (4, 5)"),
    _header("1+"),
], ids=["open-dict", "open-paren", "open-string", "unterminated", "expression"])
def test_a_malformed_npy_header_is_an_invalid_pattern(data, tmp_path):
    document = scene(catalog_device(SLM, file_pattern("PHASE_RAD", "x.npy", data)))
    with pytest.raises(LocalRunError) as caught:
        lower_project(document, MODULATOR_CATALOG.read_bytes(), pattern_files={"x.npy": data})
    assert codes(caught.value) == {"MODULATOR_PATTERN_INVALID"}
    path = tmp_path / "project.json"
    (tmp_path / "x.npy").write_bytes(data)
    path.write_text(json.dumps(document), encoding="utf-8")
    code, reply = _cli(["project", "check", str(path), "--catalog", str(MODULATOR_CATALOG)])
    assert code == 65 and [p["code"] for p in reply["problems"]] == ["MODULATOR_PATTERN_INVALID"]


def test_an_npz_archive_and_phases_beyond_float64_are_invalid_patterns():
    buffer = io.BytesIO()
    np.savez(buffer, array=np.zeros((1200, 1920)))
    archive = buffer.getvalue()
    huge = npy(np.full((1200, 1920), np.longdouble("1e4000")))
    for data in (archive, huge):
        with pytest.raises(LocalRunError) as caught:
            lower_project(scene(catalog_device(SLM, file_pattern("PHASE_RAD", "x.npy", data))), MODULATOR_CATALOG.read_bytes(),
                          pattern_files={"x.npy": data})
        assert codes(caught.value) == {"MODULATOR_PATTERN_INVALID"}


def test_a_run_in_the_projects_directory_keeps_the_persons_pattern_files(tmp_path):
    p, q = npy(np.ones((1080, 1920), dtype=np.int8)), npy(np.zeros((1080, 1920), dtype=np.int8))
    (tmp_path / "q.npy").write_bytes(q)
    path = _write(tmp_path, file_pattern("BINARY", "p.npy", p), p, name="p.npy")
    catalog = MODULATOR_CATALOG.read_bytes()
    run_optical_project(path, catalog=catalog, output_dir=tmp_path)
    assert verify_run_artifacts(tmp_path) == ()
    _write(tmp_path, file_pattern("BINARY", "q.npy", q))
    run_optical_project(path, catalog=catalog, output_dir=tmp_path)
    assert (tmp_path / "p.npy").read_bytes() == p and (tmp_path / "q.npy").read_bytes() == q
    assert verify_run_artifacts(tmp_path) == ()
    # back to p: the kept file is the Project's own pattern again
    _write(tmp_path, file_pattern("BINARY", "p.npy", p))
    run_optical_project(path, catalog=catalog, output_dir=tmp_path)
    assert (tmp_path / "p.npy").read_bytes() == p and (tmp_path / "q.npy").read_bytes() == q


def test_pattern_file_names_one_file_system_would_merge_are_refused():
    data = npy(ONES)
    second = catalog_device(DMD, file_pattern("BINARY", "A.npy", data))
    second["instance_id"] = "M2"
    second["nominal_pose"] = {"position_mm": [40.0, 0.0, 0.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}
    document = scene(catalog_device(DMD, file_pattern("BINARY", "a.npy", data)))
    document["components"].append(second)
    with pytest.raises(LocalRunError) as caught:
        lower_project(document, MODULATOR_CATALOG.read_bytes(), pattern_files={"a.npy": data, "A.npy": data})
    assert [(p.code.value, p.location) for p in caught.value.problems] == [("MODULATOR_PATTERN_INVALID", "component M2")]
    assert "differ only by case" in caught.value.problems[0].message
    with pytest.raises(LocalRunError) as caught:
        lower_project(scene(catalog_device(DMD, file_pattern("BINARY", "nul.npy", data))), MODULATOR_CATALOG.read_bytes(),
                      pattern_files={"nul.npy": data})
    assert codes(caught.value) == {"MODULATOR_PATTERN_INVALID"} and "device name" in caught.value.problems[0].message


# ----------------------------------------------------------------------------------------------- readings


def _partial(instance_id: str, y_mm: float) -> dict:
    laser = source(instance_id, (-200.0, y_mm, 0.0))
    laser["source_model"]["polarization"] = {"kind": "PARTIAL", "degree_of_polarization": 0.5,
                                             "polarized": {"kind": "LINEAR", "angle_deg": 30.0}}
    return laser


def test_a_polarization_reading_over_several_routes_is_ambiguous_with_its_candidates():
    from os_optics.local import EvaluationSession

    document = project([_partial("A", 3.0), _partial("B", -3.0)], [plane("OUT", (100.0, 0.0, 0.0))])
    asked = [{"reading_id": "s1", "metric": "stokes_s1", "observation_id": "OUT"},
             {"reading_id": "s1_a", "metric": "stokes_s1", "observation_id": "OUT", "source_id": "A"}]
    answers = {a.reading_id: a for a in EvaluationSession().evaluate(document, readings=asked).readings}
    refusal = answers["s1"].refusal
    assert answers["s1"].quantity is None and refusal.code == "READING_AMBIGUOUS" and "2 routes of light match" in refusal.message
    assert [sorted((b.source_id, b.path_id) for b in c.beams) for c in refusal.candidates] == [
        [("A", "A#0"), ("A", "A#0:p1")], [("B", "B#0"), ("B", "B#0:p1")]]
    assert answers["s1_a"].refusal is None and answers["s1_a"].quantity.value is not None


def test_a_reading_carries_no_verdict_on_a_target(twin_runs):
    (answer,) = twin_runs["file"].readings([{"reading_id": "p", "metric": "power_W", "observation_id": "OUT", "source_id": "SRC"}])
    message = answer["quantity"]["message"]
    # (the on-state beam's power is a bound: the plane receives at least nothing for sure, and no verdict is stated)
    assert message.endswith("the plane receives at least 0 W") and "the target is" not in message and "not met" not in message, message
