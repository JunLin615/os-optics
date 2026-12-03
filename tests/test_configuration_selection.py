"""Configuration selection on every analysis surface that takes a Project or a run (os-optics#49): the JSON methods take
``configuration_id`` as a named parameter of the JSON surface, the evaluation records the configuration it evaluated, and
an analysis of a configuration's run records it in its settings. Every result equals the keyword call and the result of
the configuration's own Project (``ProjectDocumentV2.configured(id)``) given as a Project of its own."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from os_optics._vendor.shared_contracts.optical_design import ProjectDocumentV2
from os_optics.local import EvaluationSession, LocalRunError, json_api
from os_optics.local.configurations import configuration_files, run_configured_project, configurations_run_files
from os_optics.results import load_run

ZOOM = Path(__file__).resolve().parent / "fixtures" / "configurations" / "zoom_35_70_105.json"
IMAGING = {"launch_grid": 16, "diffraction": False, "frequencies_cyc_per_mm": [10.0]}


def zoom() -> dict:
    return json.loads(ZOOM.read_text(encoding="utf-8"))


def _without_identity(reply: dict) -> dict:
    return {k: v for k, v in reply.items() if k != "identity"}


def test_the_json_evaluation_selects_a_configuration_by_a_named_parameter():
    document = zoom()
    assert "configuration_id" in json_api.API_METHODS["evaluate_project"].parameter_names
    reply, _ = json_api.call_method("evaluate_project", {"document": document, "outputs": ["readings"], "configuration_id": "mid"})
    assert reply["ok"], reply
    keyword = json_api.evaluate_project(document, ["readings"], configuration_id="mid")
    assert json.loads(json.dumps(keyword)) == reply
    assert reply["identity"]["configuration_id"] == "mid"
    # the configuration's own Project evaluates to the same reply, with no configuration in its identity
    plain = json_api.evaluate_project(ProjectDocumentV2.model_validate(document).configured("mid").payload(), ["readings"])
    assert "configuration_id" not in plain["identity"]
    assert {k: v for k, v in reply["identity"].items() if k != "configuration_id"} == plain["identity"]
    assert json.loads(json.dumps(_without_identity(plain))) == _without_identity(reply)


def test_an_unknown_or_missing_configuration_is_refused_with_its_code():
    document = zoom()
    unknown = json_api.evaluate_project(document, None, None, None, None, "zoomed")
    assert unknown["ok"] is False and unknown["error"]["problems"][0]["code"] == "CONFIGURATION_UNKNOWN"
    missing = json_api.evaluate_project(document)
    assert missing["ok"] is False and missing["error"]["problems"][0]["code"] == "CONFIGURATION_NOT_SELECTED"
    with pytest.raises(LocalRunError) as refused:
        EvaluationSession().evaluate(document, configuration_id="zoomed")
    assert refused.value.problems[0].code.value == "CONFIGURATION_UNKNOWN"


def retarder_with_configurations() -> dict:
    """A half-wave retarder between a source and an output plane (``test_network_project``), the plane 50 mm behind the
    plate (``near``) or 80 mm behind it (``far``)."""

    from test_network_project import retarder_two_source_project

    document = retarder_two_source_project(("S", 633.0, 0.0))
    plane = document["observations"][0]
    far = [80.0, *plane["pose"]["position_mm"][1:]]
    document["configurations"] = [
        {"configuration_id": "near"},
        {"configuration_id": "far", "observation_poses": [
            {"observation_id": plane["observation_id"], "pose": {**plane["pose"], "position_mm": far}}]},
    ]
    return document


def test_the_network_export_selects_a_configuration_by_a_named_parameter():
    document = retarder_with_configurations()
    assert "configuration_id" in json_api.API_METHODS["linear_optical_network"].parameter_names
    reply, _ = json_api.call_method("linear_optical_network", {"document": document, "configuration_id": "far"})
    assert reply["ok"], reply
    assert reply["configuration_id"] == "far"
    keyword = json_api.linear_optical_network(document, configuration_id="far")
    assert json.loads(json.dumps(keyword)) == reply
    plain = json_api.linear_optical_network(ProjectDocumentV2.model_validate(document).configured("far").payload())
    assert json.loads(json.dumps(plain["network"])) == reply["network"] and plain["contract_hash"] == reply["contract_hash"]
    near = json_api.linear_optical_network(document, configuration_id="near")
    assert near["contract_hash"] != reply["contract_hash"]


def test_prepared_evaluations_hold_and_record_a_configuration():
    document = zoom()
    prepared, _ = json_api.call_method("prepare_evaluation", {"document": document, "configuration_id": "wide"})
    assert prepared["ok"], prepared
    handle = prepared["handle"]
    try:
        assert prepared["configuration_id"] == "wide"
        direct = json_api.evaluate_project(document, ["readings"], configuration_id="wide")
        first = json_api.evaluate_prepared(handle, ["readings"])
        assert first["identity"] == direct["identity"] and first["monitors"] == direct["monitors"]
        # a candidate that declares configurations is evaluated at the handle's configuration, or at the one named
        again = json_api.evaluate_prepared(handle, ["readings"], document=document)
        assert again["identity"]["configuration_id"] == "wide" and again["monitors"] == direct["monitors"]
        tele = json_api.evaluate_prepared(handle, ["readings"], None, None, None, document, "tele")
        assert tele["identity"] == json_api.evaluate_project(document, ["readings"], configuration_id="tele")["identity"]
        # the handle now holds the tele configuration: naming another without a candidate is refused, the handle stays usable
        refused = json_api.evaluate_prepared(handle, ["readings"], configuration_id="mid")
        assert refused["ok"] is False and refused["error"]["problems"][0]["code"] == "CONFIGURATION_UNKNOWN"
        assert json_api.evaluate_prepared(handle, ["readings"])["identity"]["configuration_id"] == "tele"
    finally:
        json_api.release_evaluation(handle)
    unknown = json_api.prepare_evaluation(document, "zoomed")
    assert unknown["ok"] is False and unknown["error"]["problems"][0]["code"] == "CONFIGURATION_UNKNOWN"


def test_the_session_records_the_configuration_and_equals_the_configured_project():
    document = zoom()
    session = EvaluationSession()
    selected = session.evaluate(document, configuration_id="mid")
    plain = EvaluationSession().evaluate(ProjectDocumentV2.model_validate(document).configured("mid"))
    assert selected.configuration_id == "mid" and plain.configuration_id is None
    assert selected.identity == {**plain.identity, "configuration_id": "mid"}
    assert selected.result.manifest.result_hash == plain.result.manifest.result_hash
    # extended, the evaluation keeps its configuration
    assert selected.extend(outputs=("plane_bounds",)).identity["configuration_id"] == "mid"
    results = selected.results()
    assert results.configuration_id == "mid" and results.identity()["configuration_id"] == "mid"
    # an analysis of the configuration's evaluation records it in its settings; of the plain Project it does not
    imaging = results.imaging("image", IMAGING)
    assert imaging.settings["configuration_id"] == "mid"
    other = plain.results().imaging("image", IMAGING)
    assert "configuration_id" not in other.settings
    assert other.quantities == imaging.quantities


def test_optical_solids_are_inspected_per_configuration():
    document = zoom()
    assert "configuration_id" in json_api.API_METHODS["inspect_optical_solids"].parameter_names
    reply, _ = json_api.call_method("inspect_optical_solids", {"document": document, "configuration_id": "mid"})
    assert reply["ok"], reply
    assert reply["configuration_id"] == "mid"
    plain = json_api.inspect_optical_solids(ProjectDocumentV2.model_validate(document).configured("mid").payload())
    assert {k: v for k, v in reply.items() if k != "configuration_id"} == json.loads(json.dumps(plain))
    refused = json_api.inspect_optical_solids(document)
    assert refused["ok"] is False and refused["error"]["problems"][0]["code"] == "CONFIGURATION_NOT_SELECTED"


def test_a_configuration_run_is_known_as_such_by_its_readers(tmp_path):
    out = tmp_path / "run"
    run = run_configured_project(zoom(), output_dir=out, configuration_ids=["wide", "tele"])
    assert run.configurations[0].run is not None
    by_path = load_run(out / "configurations" / "tele")
    by_id = load_run(out, configuration_id="tele")
    assert by_path.configuration_id == by_id.configuration_id == "tele"
    assert by_path.identity() == by_id.identity() and by_path.identity()["configuration_id"] == "tele"
    files = configurations_run_files(run)
    in_memory = load_run(files, configuration_id="tele")
    assert in_memory.identity() == by_path.identity()
    # a copy of the configuration's directory elsewhere is an ordinary run
    plain = load_run(configuration_files(files, "tele"))
    assert plain.configuration_id is None and "configuration_id" not in plain.identity()
    analysed = by_path.imaging("image", IMAGING)
    assert analysed.settings["configuration_id"] == "tele"
    assert "configuration_id" not in plain.imaging("image", IMAGING).settings
    # the JSON results query of one configuration records it too
    reply = json_api.run_results(files, {"kind": "imaging", "monitor": "image", "request": IMAGING, "configuration": "tele"})
    assert reply["ok"], reply
    assert reply["result"]["settings"]["configuration_id"] == "tele"
    assert reply["result"]["identity"] == json.loads(analysed.model_dump_json(by_alias=True))["identity"]


def test_the_cli_checks_the_solids_of_one_configuration(capsys):
    from os_optics.cli import main

    assert main(["project", "solids", str(ZOOM), "--configuration", "wide"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["configuration_id"] == "wide" and doc["status"] == "VALID"
    assert main(["project", "solids", str(ZOOM)]) == 65
    capsys.readouterr()
