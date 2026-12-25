"""Readings of quantities (os-optics#59): a metric read without a requirement through the targets' measurement path.

A reading names a quantity as a target does -- its metric and selectors, no comparison -- and is answered with a
``Quantity`` (value, unit, state, ``value_basis``): it equals the value of the target of the same selection, the
model-scope findings qualify it as they qualify that target, a selection that matches more than one beam is refused for
that reading alone with its candidates, the plan adds what its metric reads and a reading an exclusion keeps from running
is ``NOT_COMPUTED``. Python, the JSON API, ``project evaluate --readings`` and ``results readings RUN`` give the same
answers.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

from os_optics.errors.status import QuantityState, ValueKind
from os_optics.evaluation.capabilities import LOCAL
from os_optics.evaluation.plan import AddedCapability, plan_evaluation
from os_optics.local import EvaluationSession, LocalRunError, json_api
from os_optics.results import ResultsError, load_run

from local_helpers import ALONG_X, plane, project, quat_multiply, run, source, turn_about_z

HERE = Path(__file__).resolve().parent
ZOOM = HERE / "fixtures" / "configurations" / "zoom_35_70_105.json"
BAND = HERE / "fixtures" / "scope" / "thin_lens_band.project.json"
OUTSIDE = "MODEL_WAVELENGTH_OUTSIDE_BAND"


def zoom() -> dict:
    return json.loads(ZOOM.read_text(encoding="utf-8"))


def by_id(answers) -> dict:
    return {a.reading_id: a for a in answers}


def reading(reading_id: str, metric: str, **selectors) -> dict:
    return {"reading_id": reading_id, "metric": metric, **selectors}


#: Plane metrics on the zoom's image plane: the plane's power, and of the on-axis beam its power, radius, spot and centroid.
PLANE = [reading("plane_power", "power_W", observation_id="image"),
         reading("axis_power", "power_W", observation_id="image", source_id="AXIS"),
         reading("axis_spot", "beam_radius_mm", observation_id="image", source_id="AXIS"),
         reading("axis_spot_rms", "spot_rms_mm", observation_id="image", source_id="AXIS"),
         reading("axis_centroid", "spot_centroid_u_mm", observation_id="image", source_id="AXIS"),
         reading("image_height_mid", "position_u_mm", observation_id="image", source_id="FIELD")]


def test_a_reading_equals_the_target_of_the_same_selection():
    evaluation = EvaluationSession().evaluate(zoom(), ("readings", "requirements"), configuration_id="mid", readings=PLANE)
    answers = by_id(evaluation.readings)
    assert list(answers) == [r["reading_id"] for r in PLANE]
    for target in evaluation.result.targets:  # (the declared targets of the zoom read the same metrics and selectors)
        quantity = answers[target.target_id].quantity
        assert quantity.state is QuantityState.KNOWN and quantity.value == target.value and quantity.unit == target.unit
        assert quantity.name == target.metric and quantity.scope.configuration_id == "mid"
        assert quantity.scope.observation_id == "image"
    for name in ("plane_power", "axis_spot_rms", "axis_centroid"):  # (plane metrics on an observation plane)
        quantity = answers[name].quantity
        assert quantity.state is QuantityState.KNOWN and quantity.value is not None and quantity.value_basis is None
    # the plane's power is the sum over its two beams, with the code that says it adds no interference term
    assert answers["plane_power"].quantity.value == pytest.approx(2 * answers["axis_power"].quantity.value)
    assert answers["plane_power"].quantity.depends_on == ("POWER_INCOHERENT_SUM",)
    # an extended evaluation reads them again, from its own result
    extended = evaluation.extend(outputs=("surface_exposures",))
    assert [a.model_dump() for a in extended.readings] == [a.model_dump() for a in evaluation.readings]


def test_an_ambiguous_selection_is_refused_alone_with_its_candidates():
    asked = [reading("height", "position_u_mm", observation_id="image"),
             reading("separation", "centroid_separation_mm", observation_id="image"),
             reading("axis_power", "power_W", observation_id="image", source_id="AXIS"),
             reading("stranger", "power_W", observation_id="image", source_id="NOPE")]
    answers = by_id(EvaluationSession().evaluate(zoom(), configuration_id="wide", readings=asked).readings)
    height = answers["height"].refusal
    assert answers["height"].quantity is None and height.code == "READING_AMBIGUOUS" and "2 beams match" in height.message
    assert [[(b.source_id, b.path_id, b.crossing_index) for b in c.beams] for c in height.candidates] == [
        [("AXIS", "AXIS#0", 0)], [("FIELD", "FIELD#0", 0)]]
    separation = answers["separation"].refusal
    assert separation.code == "READING_AMBIGUOUS"
    assert [(c.operand, c.beams[0].source_id) for c in separation.candidates] == [("a", "AXIS"), ("a", "FIELD"), ("b", "AXIS"), ("b", "FIELD")]
    # a source that is not one is refused with the target's code; the other readings are answered
    assert answers["stranger"].refusal.code == "UNKNOWN_SOURCE_REFERENCE"
    assert answers["axis_power"].quantity.state is QuantityState.KNOWN


def test_the_plan_adds_what_a_reading_reads_and_an_exclusion_leaves_it_not_computed():
    evaluation = EvaluationSession().evaluate(zoom(), configuration_id="tele",
                                              readings=[reading("p", "power_W", observation_id="image", source_id="AXIS")])
    assert AddedCapability("plane_bounds", "reading:p") in evaluation.scope.added
    assert evaluation.scope.readings[0].requires and evaluation.scope.readings[0].excluded == ()
    # the default readings do not run the plane bounds: without the reading they are not computed
    assert "plane_bounds" not in EvaluationSession().evaluate(zoom(), configuration_id="tele").scope.executed
    plan = plan_evaluation(("readings",), level=LOCAL, readings=[("u", "power_rating_utilization")])
    assert AddedCapability("surface_exposures", "reading:u") in plan.added
    # excluded, what a reading reads is not run, and the reading says so; nothing is refused
    excluded = EvaluationSession().evaluate(zoom(), ("readings",), ("plane_bounds",), configuration_id="tele", readings=[
        reading("p", "power_W", observation_id="image", source_id="AXIS"),
        reading("r", "beam_radius_mm", observation_id="image", source_id="AXIS")])
    answers = by_id(excluded.readings)
    power = answers["p"].quantity
    assert power.state is QuantityState.NOT_COMPUTED and power.reason == "CAPABILITY_NOT_COMPUTED" and "plane_bounds" in power.message
    assert answers["r"].quantity.state is QuantityState.KNOWN
    assert "plane_bounds" not in excluded.scope.executed and excluded.scope.readings[0].excluded == ("plane_bounds",)


def _two_lines() -> dict:
    """The thin lens published for 400-1100 nm, lit at 1200 nm (``SRC``, outside its band) and at 1000 nm (``IN``), with
    targets on the image plane of both."""

    document = json.loads(BAND.read_text(encoding="utf-8"))
    document["components"][0]["source_model"]["wavelength_nm"] = 1200
    inside = copy.deepcopy(document["components"][0])
    inside["instance_id"] = "IN"
    inside["source_model"]["wavelength_nm"] = 1000
    document["components"].append(inside)
    document["targets"] = [{"target_id": "out", "metric": "power_W", "observation_id": "image", "source_id": "SRC", "minimum": 0.0},
                           {"target_id": "in", "metric": "power_W", "observation_id": "image", "source_id": "IN", "minimum": 0.0},
                           {"target_id": "out_radius", "metric": "beam_radius_mm", "observation_id": "image", "source_id": "SRC",
                            "maximum": 10.0}]
    return document


SCOPED = [reading("out", "power_W", observation_id="image", source_id="SRC"),
          reading("in", "power_W", observation_id="image", source_id="IN"),
          reading("out_radius", "beam_radius_mm", observation_id="image", source_id="SRC")]


def test_the_model_scope_findings_qualify_a_reading_as_they_qualify_its_target():
    reply = json_api.evaluate_project(_two_lines(), ["readings", "requirements"], readings=SCOPED)
    assert reply["ok"], reply
    targets = {t["target_id"]: t for t in reply["targets"]}
    answers = {r["reading_id"]: r["quantity"] for r in reply["readings"]}
    assert [i["affected_target_ids"] for i in reply["model_scope_issues"]] == [["out", "out_radius"]]
    for name in ("out", "out_radius"):  # (light outside the lens's band: the number is the model's, outside its validity)
        quantity = answers[name]
        assert quantity["state"] == "OUT_OF_MODEL_SCOPE" and quantity["reason"] == OUTSIDE and OUTSIDE in quantity["depends_on"]
        assert quantity["value"] == targets[name]["value"] and quantity["value_basis"] == targets[name]["value_basis"]["value"]
        assert quantity["value_basis"]["kind"] == ValueKind.ESTIMATE.value
    inside = answers["in"]  # (the other line on the same plane: inside the band, no finding)
    assert inside["state"] == "KNOWN" and inside["value"] == targets["in"]["value"] and "value_basis" not in inside
    assert "value_basis" not in targets["in"]


def test_a_reading_on_an_element_is_marked_only_by_the_findings_of_the_beams_it_selects():
    """The finding is on the lens, by the 1200 nm light alone: a reading that names the lens and the 1000 nm source is not
    marked, as the declared target of the same selection is not."""
    document = _two_lines()
    lens = next(c["instance_id"] for c in document["components"] if c["instance_id"] not in ("SRC", "IN"))
    document["targets"] = [{"target_id": name, "metric": "power_W", "device_instance_id": lens, "observation_id": "image", "source_id": source,
                            "minimum": 0.0} for name, source in (("out", "SRC"), ("in", "IN"))]
    asked = [reading(name, "power_W", device_instance_id=lens, observation_id="image", source_id=source)
             for name, source in (("out", "SRC"), ("in", "IN"))]
    asked.append(reading("in_line", "power_W", device_instance_id=lens, observation_id="image", wavelength_nm=1000.0))
    asked.append(reading("out_line", "power_W", device_instance_id=lens, observation_id="image", wavelength_nm=1200.0))
    reply = json_api.evaluate_project(document, ["readings", "requirements"], readings=asked)
    assert reply["ok"], reply
    (issue,) = reply["model_scope_issues"]
    assert issue["affected_target_ids"] == ["out"] and issue["affected_element_ids"] == [lens]
    assert issue["affected_element_beams"] == [{"instance_id": lens, "source_id": "SRC", "wavelength_nm": 1200.0}]
    states = {r["reading_id"]: r["quantity"]["state"] for r in reply["readings"]}
    assert states == {"out": "OUT_OF_MODEL_SCOPE", "in": "KNOWN", "in_line": "KNOWN", "out_line": "OUT_OF_MODEL_SCOPE"}
    # a finding's row of an earlier Engine names no beams: every reading on the element is marked, never one too few
    evaluation = EvaluationSession().evaluate(document, ("readings", "requirements"))
    from os_optics.contracts.project import Target
    from os_optics.local.validity import reading_scope_checks

    inside = Target(target_id="in", metric="power_W", device_id=lens, observation_id="image", source_id="IN", minimum=0.0)
    rows = [i.as_dict() for i in evaluation.model_scope_issues]
    numerical = evaluation.request.configuration.numerical
    assert reading_scope_checks(inside, rows, evaluation.result, numerical) == ()
    earlier = [{k: v for k, v in row.items() if k != "affected_element_beams"} for row in rows]
    assert [code for code, _ in reading_scope_checks(inside, earlier, evaluation.result, numerical)] == [OUTSIDE]


def test_a_conversion_reading_of_the_fundamental_line_carries_the_findings_on_the_harmonic_it_generates():
    """The crystal's model is stated from 900 nm: the 532 nm light it generates is outside, the 1064 nm light is not. The
    conversion metrics select the line by the fundamental and are about the harmonic, so a reading and a target that name
    1064 nm, the source, or neither read the finding; power of the 1064 nm light behind the crystal does not."""
    from test_nonlinear_crystal_project import _design

    metrics = ("shg_power_W", "shg_conversion_efficiency", "nonlinear_conversion_efficiency")
    selections = {"line": {"wavelength_nm": 1064.0}, "source_line": {"source_id": "SRC", "wavelength_nm": 1064.0}, "source": {"source_id": "SRC"}, "any": {}}
    chosen = {f"{metric}.{name}": (metric, {"device_instance_id": "X", **selection}) for metric in metrics for name, selection in selections.items()}
    chosen["pump"] = ("power_W", {"device_instance_id": "X", "observation_id": "out", "wavelength_nm": 1064.0})
    targets = [{"target_id": name, "metric": metric, **selection, "minimum": 0.0} for name, (metric, selection) in chosen.items()]
    asked = [reading(name, metric, **selection) for name, (metric, selection) in chosen.items()]
    for band, state in (("900", "OUT_OF_MODEL_SCOPE"), ("500", "KNOWN")):
        document = _design(targets, valid_band_nm={"min_nm": band, "max_nm": "1100", "status": "SPECIFIED"})
        evaluation = EvaluationSession().evaluate(document, ("complete",), readings=asked)
        answers = by_id(evaluation.readings)
        assert {name: a.quantity.state.value for name, a in answers.items() if name != "pump"} == {name: state for name in chosen if name != "pump"}
        assert answers["pump"].quantity.state.value == "BOUNDED"  # (the light the crystal's faces turn back, in either band)
        named = {t for issue in evaluation.model_scope_issues for t in issue.affected_target_ids}
        assert named == (set(chosen) - {"pump"} if band == "900" else set())
        if band == "900":
            (issue,) = evaluation.model_scope_issues
            assert issue.code == "MODEL_WAVELENGTH_OUTSIDE_BAND" and issue.affected_element_beams == (("X", "SRC", 532.0),)


def _crossed_sources(angle_deg: float, declared: bool) -> dict:
    """Two equal, mutually incoherent 633 nm lasers that cross on a plane at ``angle_deg``."""
    half = math.radians(angle_deg) / 2.0
    lasers = [source(name, position=(-100.0 * math.cos(half), -side * 100.0 * math.sin(half), 0.0),
                     quaternion=quat_multiply(turn_about_z(math.cos(half / 2.0), side * math.sin(half / 2.0)), ALONG_X), wavelength_nm=633.0, power_w=1e-3, waist_mm=1.0)
              for name, side in (("A", 1.0), ("B", -1.0))]
    document = project(lasers, [plane("P", (0.0, 0.0, 0.0), radius_mm=20.0)])
    if declared:
        document["targets"] = [{"target_id": r["reading_id"], "metric": r["metric"], "observation_id": "P", "source_id": "A",
                                "source_id_b": "B", "minimum": 0.0} for r in PAIR]
    return document


PAIR = [reading(metric, metric, observation_id="P", source_id="A", source_id_b="B")
        for metric in ("beam_crossing_angle_deg", "fringe_period_nm", "fringe_visibility", "intensity_balance")]


def test_a_pair_reading_of_two_sources_no_target_pairs_reads_the_declared_targets_value(tmp_path):
    angle = 1.0
    alone = EvaluationSession().evaluate(_crossed_sources(angle, declared=False), ("complete",), readings=PAIR)
    declared = EvaluationSession().evaluate(_crossed_sources(angle, declared=True), ("complete",), readings=PAIR)
    assert not alone.result.interference and len(declared.result.interference) == 1  # (the run lists what its targets pair)
    answers = by_id(alone.readings)
    assert not [a.refusal for a in alone.readings if a.refusal is not None]
    assert [a.model_dump() for a in alone.readings] == [a.model_dump() for a in declared.readings]
    assert answers["beam_crossing_angle_deg"].quantity.state is QuantityState.KNOWN
    assert answers["beam_crossing_angle_deg"].quantity.value == pytest.approx(angle, rel=1e-9)
    assert answers["fringe_period_nm"].quantity.value == pytest.approx(633.0 / (2.0 * math.sin(math.radians(angle) / 2.0)), rel=1e-9)
    # independent sources form no lasting fringe: the visibility is 0
    assert answers["fringe_visibility"].quantity.value == 0.0 and answers["fringe_visibility"].quantity.state is QuantityState.KNOWN
    # the reading leaves the evaluation's own pairs as they were, and asked with others it changes none of them
    plain = EvaluationSession().evaluate(_crossed_sources(angle, declared=False), ("complete",))
    assert plain.result.interference == alone.result.interference and plain.result.incoherent_pairs == alone.result.incoherent_pairs
    one = EvaluationSession().evaluate(_crossed_sources(angle, declared=False), ("complete",), readings=PAIR[:1])
    assert one.readings[0].model_dump() == alone.readings[0].model_dump()
    # a run reads the same
    out = tmp_path / "run"
    run(_crossed_sources(angle, declared=False), output_dir=out)
    rows = {r["reading_id"]: r["quantity"] for r in load_run(out).readings(PAIR)}
    assert rows["beam_crossing_angle_deg"]["value"] == pytest.approx(angle, rel=1e-9) and rows["fringe_visibility"]["value"] == 0.0


def test_python_the_json_api_and_the_cli_give_the_same_answers(tmp_path, capsys):
    from os_optics.cli import main

    document = zoom()
    direct = EvaluationSession().evaluate(document, configuration_id="mid", readings=PLANE)
    reply, _ = json_api.call_method("evaluate_project", {"document": document, "configuration_id": "mid", "readings": PLANE})
    assert reply["ok"], reply
    assert "readings" in json_api.API_METHODS["evaluate_project"].parameter_names
    keyword = json_api.evaluate_project(document, configuration_id="mid", readings={"readings": PLANE})
    assert json.loads(json.dumps(keyword)) == reply
    assert [r["reading_id"] for r in reply["readings"]] == [a.reading_id for a in direct.readings]
    for row, answer in zip(reply["readings"], direct.readings, strict=True):
        assert row["quantity"]["value"] == pytest.approx(answer.quantity.value, rel=1e-9)
        assert row["quantity"]["state"] == answer.quantity.state.value
    assert "readings" not in json_api.evaluate_project(document, configuration_id="mid")  # (asked for none: no member)
    readings_file = tmp_path / "readings.json"
    readings_file.write_text(json.dumps(PLANE), encoding="utf-8")
    assert main(["project", "evaluate", str(ZOOM), "--configuration", "mid", "--readings", str(readings_file)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["readings"] == reply["readings"]


def test_prepared_evaluations_read_quantities():
    document = zoom()
    prepared = json_api.prepare_evaluation(document, "mid")
    try:
        reply = json_api.evaluate_prepared(prepared["handle"], None, None, None, None, None, None, PLANE)
        assert reply["ok"], reply
        assert reply["readings"] == json_api.evaluate_project(document, configuration_id="mid", readings=PLANE)["readings"]
        assert "readings" not in json_api.evaluate_prepared(prepared["handle"])  # (the handle keeps no readings)
    finally:
        json_api.release_evaluation(prepared["handle"])


def test_malformed_readings_refuse_the_request():
    for malformed in ({"reading_id": "a", "metric": "power_W"}, [reading("a", "power_W"), reading("a", "beam_radius_mm")],
                      [{"metric": "power_W"}], [reading("a", "power_W", colour="red")]):
        reply = json_api.evaluate_project(zoom(), configuration_id="mid", readings=malformed)
        assert reply["ok"] is False and reply["error"]["problems"][0]["code"] == "READINGS_INVALID", malformed
    with pytest.raises(LocalRunError) as refused:
        EvaluationSession().evaluate(zoom(), configuration_id="mid", readings="[")
    assert refused.value.problems[0].code.value == "READINGS_INVALID"


def test_the_readings_of_a_run_equal_those_of_its_evaluation(tmp_path, capsys):
    from os_optics.cli import main

    document = _two_lines()
    out = tmp_path / "run"
    run(document, output_dir=out)
    results = load_run(out)
    answers = results.readings(SCOPED)
    evaluated = json_api.evaluate_project(document, ["complete"], readings=SCOPED)
    assert evaluated["ok"], evaluated
    for row, expected in zip(answers, evaluated["readings"], strict=True):
        assert row["reading_id"] == expected["reading_id"]
        assert row["quantity"]["state"] == expected["quantity"]["state"]
        assert row["quantity"]["value"] == pytest.approx(expected["quantity"]["value"], rel=1e-9)
        assert row["quantity"].get("value_basis") == expected["quantity"].get("value_basis")
    # the JSON results query and the CLI read the same
    files = {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()}
    queried = json_api.run_results(files, {"kind": "readings", "readings": SCOPED})
    assert queried["ok"], queried
    assert queried["result"] == answers
    readings_file = tmp_path / "readings.json"
    readings_file.write_text(json.dumps(SCOPED), encoding="utf-8")
    assert main(["results", "readings", str(out), "--readings", str(readings_file)]) == 0
    assert json.loads(capsys.readouterr().out)["readings"] == answers
    # a refused reading answers the others and exits 2
    readings_file.write_text(json.dumps([*SCOPED, reading("both", "power_W", observation_id="image", source_id="ELSE")]), encoding="utf-8")
    assert main(["results", "readings", str(out), "--readings", str(readings_file)]) == 2
    printed = json.loads(capsys.readouterr().out)["readings"]
    assert printed[-1]["refusal"]["code"] == "UNKNOWN_SOURCE_REFERENCE" and all("quantity" in r for r in printed[:-1])
    with pytest.raises(ResultsError) as refused:
        results.readings({"not": "readings"})
    assert refused.value.code == "READINGS_INVALID"
