"""Composition: a workspace whose Project declares configurations records the runs of its configurations
(``configurations/<id>/local_validation.json``) and reports each one's freshness against its own configuration (#49)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from os_optics.local import json_api as J

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")
ZOOM = Path(__file__).resolve().parent / "fixtures" / "configurations" / "zoom_35_70_105.json"


def ok(reply: dict) -> dict:
    assert reply["ok"] is True, reply
    return reply


def codes(reply: dict) -> list[str]:
    assert reply["ok"] is False, reply
    return [p["code"] for p in reply["error"]["problems"]]


def rows(ws: dict) -> list[tuple[str, list[str]]]:
    return [(r["freshness"], r["reasons"]) for r in ok(J.workspace_status(ws))["status"]["validations"]]


def updated(ws: dict, edit) -> dict:
    project = copy.deepcopy(ws["project"])
    edit(project)
    return ok(J.workspace_update_project(ws, {"project": project}))["workspace"]


@pytest.fixture(scope="module")
def zoom_runs(tmp_path_factory) -> tuple[dict, dict[str, dict]]:
    document = json.loads(ZOOM.read_text(encoding="utf-8"))
    out = tmp_path_factory.mktemp("zoom-run")
    ok(J.run_project(document, output_dir=str(out), configuration_ids=["wide", "mid"], ray_data="summary"))
    records = {cid: json.loads((out / "configurations" / cid / "local_validation.json").read_text(encoding="utf-8")) for cid in ("wide", "mid")}
    return document, records


def test_a_configuration_run_is_recorded_and_current_for_its_configuration(zoom_runs):
    document, records = zoom_runs
    ws = ok(J.workspace_init(document))["workspace"]
    for cid in ("wide", "mid"):
        reply = ok(J.workspace_record_validation(ws, {"local_validation": records[cid]}))
        assert reply["freshness"] == {"freshness": "CURRENT", "reasons": []}
        assert reply["validation"]["project_hash"] == records[cid]["project"]["project_hash"]["digest"]
        assert reply["validation"]["design_projection_hash"] is not None
        ws = reply["workspace"]
    status = ok(J.workspace_status(ws))["status"]
    assert [(r["freshness"], r["reasons"]) for r in status["validations"]] == [("CURRENT", []), ("CURRENT", [])]
    # (#407: "tele" has no validation, so the Project is not validated)
    assert status["current_validation"] is None
    assert status["current_validations"] == {"wide": 0, "mid": 1, "tele": None}


def test_a_configuration_validation_goes_historical_only_for_its_own_configuration(zoom_runs):
    document, records = zoom_runs
    ws = ok(J.workspace_init(document))["workspace"]
    for cid in ("wide", "mid"):
        ws = ok(J.workspace_record_validation(ws, {"local_validation": records[cid]}))["workspace"]

    def mid_target(project: dict) -> None:  # a target of the "mid" configuration only
        next(t for t in project["targets"] if t["target_id"] == "image_height_mid")["tolerance_abs"] = 0.002

    def mid_pose(project: dict) -> None:  # the "mid" zoom position only
        mid = next(c for c in project["configurations"] if c["configuration_id"] == "mid")
        mid["component_poses"][0]["nominal_pose"]["position_mm"][0] += 0.5

    assert rows(updated(ws, mid_target)) == [("CURRENT", []), ("HISTORICAL", ["TARGETS_CHANGED"])]
    assert rows(updated(ws, mid_pose)) == [("CURRENT", []), ("HISTORICAL", ["PHYSICS_CHANGED"])]


def test_a_run_of_another_project_is_still_refused(zoom_runs):
    document, records = zoom_runs
    other = copy.deepcopy(document)
    next(c for c in other["configurations"] if c["configuration_id"] == "mid")["component_poses"][0]["nominal_pose"]["position_mm"][0] += 0.5
    ws = ok(J.workspace_init(other))["workspace"]
    assert codes(J.workspace_record_validation(ws, {"local_validation": records["mid"]})) == ["VALIDATION_PROJECT_MISMATCH"]
    assert ok(J.workspace_record_validation(ws, {"local_validation": records["wide"]}))["freshness"]["freshness"] == "CURRENT"


def test_replies_name_the_configuration_a_validation_was_compared_with(zoom_runs):
    """#407: the record reply and each status row name the configuration the validation was compared with; the Project
    counts as validated (``current_validation``) only once every configuration has a current validation."""

    document, records = zoom_runs
    ws = ok(J.workspace_init(document))["workspace"]
    assert ok(J.workspace_status(ws))["status"]["current_validations"] == {"wide": None, "mid": None, "tele": None}
    reply = ok(J.workspace_record_validation(ws, {"local_validation": records["mid"]}))
    assert reply["configuration_id"] == "mid" and reply["freshness"] == {"freshness": "CURRENT", "reasons": []}
    status = ok(J.workspace_status(reply["workspace"]))["status"]
    assert [(r["configuration_id"], r["freshness"]) for r in status["validations"]] == [("mid", "CURRENT")]
    assert status["project_hash"] != records["mid"]["project"]["project_hash"]["digest"]
    assert status["current_validation"] is None and status["current_validations"] == {"wide": None, "mid": 0, "tele": None}

    def mid_target(project: dict) -> None:  # a target of the "mid" configuration only: still compared with "mid"
        next(t for t in project["targets"] if t["target_id"] == "image_height_mid")["tolerance_abs"] = 0.002

    edited = ok(J.workspace_status(updated(reply["workspace"], mid_target)))["status"]
    assert [(r["configuration_id"], r["freshness"], r["reasons"]) for r in edited["validations"]] == [("mid", "HISTORICAL", ["TARGETS_CHANGED"])]
    assert edited["current_validations"]["mid"] is None


def test_the_project_is_validated_once_every_configuration_is(tmp_path):
    """#407: with a current validation of each configuration, ``current_validation`` is the latest one's index."""

    document = json.loads(ZOOM.read_text(encoding="utf-8"))
    ok(J.run_project(document, output_dir=str(tmp_path), ray_data="summary"))
    ws = ok(J.workspace_init(document))["workspace"]
    ids = [c["configuration_id"] for c in document["configurations"]]
    for cid in ids:
        record = json.loads((tmp_path / "configurations" / cid / "local_validation.json").read_text(encoding="utf-8"))
        reply = ok(J.workspace_record_validation(ws, {"local_validation": record}))
        assert reply["configuration_id"] == cid
        ws = reply["workspace"]
    status = ok(J.workspace_status(ws))["status"]
    assert status["current_validations"] == {cid: k for k, cid in enumerate(ids)}
    assert status["current_validation"] == len(ids) - 1
