"""Assembly plans of one configuration (os-optics #148): ``derive --configuration ID`` plans one configuration of a
Project with configurations and binds its run, every plan of one configuration records it in its revisions
(``bindings.project.configuration_id``), a derive from ``RUN_DIR/configurations/<id>`` records it too, and ``show``,
``check``, ``history``, the BOMs and the JSON API state it. Plans without the field keep their bytes and digests.
"""

from __future__ import annotations

import io
import json
import shutil
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import pytest
from plan_helpers import MECHANICAL

from os_optics import assembly_plan as ap
from os_optics.assembly_plan.contract import AssemblyPlanRevisionV1, ProjectBindingV1, plan_content_digest
from os_optics.cli import main
from os_optics.local import json_api, load_public_catalog
from os_optics.prescription import read_prescription_project

FIXTURES = Path(__file__).resolve().parent / "fixtures"
ZOOM = FIXTURES / "zmx" / "zoom" / "US20130335830_Example01P.zmx"
ZOOM_CATALOG = (FIXTURES / "zmx" / "zoom" / "catalog.json").as_posix()
CONFIGURATIONS = ["config-1", "config-2", "config-3"]
NOT_SELECTED = "CONFIGURATION_NOT_SELECTED"


def run(*argv: str, mechanical: bool = True) -> tuple[int, dict | None]:
    extra = [arg for path in MECHANICAL for arg in ("--mechanical", path)] if mechanical else []
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main([*argv, *extra, "--catalog", ZOOM_CATALOG])
    text = out.getvalue()
    return code, json.loads(text) if text.strip() else None


def plan(*argv: str) -> tuple[int, dict | None]:
    return run("assembly", "plan", *argv)


def plan_document(plan_dir: str | Path) -> dict:
    return json.loads((Path(plan_dir) / "plan.json").read_bytes())


def configuration_of(plan_dir: str | Path) -> str | None:
    return plan_document(plan_dir)["bindings"]["project"].get("configuration_id")


def project_hash(path: str | Path) -> str:
    from os_optics._vendor.shared_contracts.optical_design import ProjectDocumentV2

    return ProjectDocumentV2.model_validate(json.loads(Path(path).read_bytes())).content_hash()


@pytest.fixture(scope="module")
def zoom(tmp_path_factory):
    """The zoom Project (three configurations), its base plan, and RUN (one ``project run`` of every configuration)."""

    tmp = tmp_path_factory.mktemp("zoom-select")
    project = read_prescription_project(ZOOM, catalog=load_public_catalog(ZOOM_CATALOG))
    project_file = tmp / "zoom.project.json"
    project_file.write_text(json.dumps(project.payload()), encoding="utf-8")
    base = (tmp / "base").as_posix()
    code, derived = plan("derive", project_file.as_posix(), "--out", base)
    assert code == 0, derived
    run_dir = tmp / "RUN"
    code, ran = run("project", "run", project_file.as_posix(), "--out-dir", run_dir.as_posix(), mechanical=False)
    assert code == 0, ran
    return SimpleNamespace(tmp=tmp, project=project, project_file=project_file.as_posix(), base=base, base_summary=derived,
                           run=run_dir)


@pytest.fixture(scope="module")
def selected(zoom):
    """``derive --configuration config-1 --run RUN --from base``: the plan of config-1 bound to its run."""

    out = (zoom.tmp / "P1").as_posix()
    code, summary = plan("derive", zoom.project_file, "--configuration", "config-1", "--run", zoom.run.as_posix(),
                         "--from", zoom.base, "--out", out)
    assert code == 0, summary
    return SimpleNamespace(plan=out, summary=summary)


# ------------------------------------------------------------------------------------------------ derive --configuration


def test_derive_configuration_binds_the_configured_geometry_and_its_run(zoom, selected):
    summary = selected.summary
    assert summary["configuration_id"] == "config-1"
    assert summary["optics_results"] == "CURRENT"
    assert NOT_SELECTED not in {f["code"] for f in summary["findings"]}
    document = plan_document(selected.plan)
    binding = document["bindings"]["project"]
    assert binding["configuration_id"] == "config-1"
    configured = zoom.project.configured("config-1").content_hash()
    assert binding["project_hash"]["digest"] == configured == project_hash(zoom.run / "configurations" / "config-1" / "project.json")
    assert document["bindings"]["optics_run"]["project_hash"]["digest"] == configured
    # the plan stores the configuration's Project, and --from keeps the base plan's plan_id and item ids
    assert (Path(selected.plan) / "projects" / f"{configured}.json").is_file()
    base = plan_document(zoom.base)
    assert document["plan_id"] == base["plan_id"]
    assert {i["item_id"] for i in document["items"]} == {i["item_id"] for i in base["items"]}
    # the recorded id is a decision: it is in the plan digest
    assert document["content_digest"] == plan_content_digest(document)
    without = json.loads(json.dumps(document))
    del without["bindings"]["project"]["configuration_id"]
    assert plan_content_digest(without) != document["content_digest"]


def test_reopen_show_check_history_and_boms_state_the_configuration(selected, tmp_path):
    code, shown = plan("show", selected.plan)
    assert code == 0 and shown["configuration_id"] == "config-1"
    code, revision = plan("show", selected.plan, "--json")
    assert code == 0 and revision["bindings"]["project"]["configuration_id"] == "config-1"
    code, checked = plan("check", selected.plan)
    assert code == 0 and checked["configuration_id"] == "config-1" and checked["optics_results"] == "CURRENT"
    code, document = plan("check", selected.plan, "--json")
    assert code == 0 and document["plan"]["configuration_id"] == "config-1"
    code, history = plan("history", selected.plan)
    assert code == 0 and [line["result"]["configuration_id"] for line in history["lines"]] == ["config-1"]
    code, design = plan("bom", selected.plan, "--design")
    assert code == 0 and design["plan"]["configuration_id"] == "config-1"
    from os_optics.assembly_plan.schemas import DesignBomV1

    DesignBomV1.model_validate(design)
    report = tmp_path / "report.json"
    code, bought = plan("bom", selected.plan, "--purchase", "--out", (tmp_path / "bom.json").as_posix(), "--report", report.as_posix())
    assert code == 0 and bought["report"]["source"]["configuration_id"] == "config-1"
    body = json.loads((tmp_path / "bom.json").read_bytes())
    assert "configuration_id" not in json.dumps(body)  # the service's request body is unchanged
    reopened = ap.open_plan(selected.plan, catalog=ZOOM_CATALOG, mechanical=MECHANICAL)
    assert reopened.head.bindings.project.configuration_id == "config-1"
    assert reopened.check().status.optics_results.value == "CURRENT"


def test_edits_rederive_and_run_optics_keep_the_configuration(zoom, selected):
    copy = zoom.tmp / "P1-kept"
    shutil.copytree(selected.plan, copy)
    edited = ap.open_plan(copy, catalog=ZOOM_CATALOG, mechanical=MECHANICAL)
    board = edited.head.board_item_id
    result = edited.edit([{"op": "pin", "item_id": board, "pinned": True}])
    assert result.revision.bindings.project.configuration_id == "config-1"
    assert result.result.configuration_id == "config-1"
    # derive again in place from the same Project (no --run, no --configuration): the configuration is kept
    configured = zoom.run / "configurations" / "config-1" / "project.json"
    code, again = plan("derive", configured.as_posix(), "--from", copy.as_posix())
    assert code == 0 and again["origin"] == "REDERIVE" and again["configuration_id"] == "config-1"
    code, ran = plan("run-optics", copy.as_posix(), "--out", (zoom.tmp / "P1-kept-run").as_posix())
    assert code == 0 and ran["origin"] == "REBIND" and ran["configuration_id"] == "config-1"
    assert ran["optics_results"] == "CURRENT"
    code, history = plan("history", copy.as_posix())
    assert [line["result"]["configuration_id"] for line in history["lines"]] == ["config-1"] * 4


def test_derive_configuration_with_its_own_run_or_another_ones(zoom):
    own = (zoom.tmp / "P2").as_posix()
    code, summary = plan("derive", zoom.project_file, "--configuration", "config-2", "--run",
                         (zoom.run / "configurations" / "config-2").as_posix(), "--out", own)
    assert code == 0 and summary["configuration_id"] == "config-2" and summary["optics_results"] == "CURRENT"
    other = (zoom.tmp / "P3-run1").as_posix()
    code, summary = plan("derive", zoom.project_file, "--configuration", "config-3", "--run",
                         (zoom.run / "configurations" / "config-1").as_posix(), "--out", other)
    assert code == 0 and summary["configuration_id"] == "config-3" and summary["optics_results"] == "STALE"
    # without a run
    code, summary = plan("derive", zoom.project_file, "--configuration", "config-3", "--out", (zoom.tmp / "P3").as_posix())
    assert code == 0 and summary["configuration_id"] == "config-3" and summary["optics_results"] == "NOT_RUN"


def test_unknown_configurations_and_runs_without_it_are_refused(zoom, tmp_path):
    for project, configuration, total in ((zoom.project_file, "config-9", 3),
                                          ((zoom.run / "configurations" / "config-1" / "project.json").as_posix(), "config-1", 0)):
        out = tmp_path / f"refused-{configuration}-{total}"
        code, doc = plan("derive", project, "--configuration", configuration, "--out", out.as_posix())
        assert code == 65 and doc["error"]["code"] == "CONFIGURATION_UNKNOWN", doc
        assert doc["error"]["details"]["configuration_id"] == configuration
        assert doc["error"]["details"]["configurations_total"] == total
        assert not out.exists()
    # a run of the configurations that did not complete the selected one
    partial = tmp_path / "RUN-partial"
    shutil.copytree(zoom.run, partial)
    manifest = json.loads((partial / "manifest.json").read_bytes())
    for entry in manifest["configurations"]:
        if entry["configuration_id"] == "config-2":
            entry["manifest_sha256"] = None
    (partial / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    out = tmp_path / "refused-partial"
    code, doc = plan("derive", zoom.project_file, "--configuration", "config-2", "--run", partial.as_posix(), "--out", out.as_posix())
    assert code == 65 and doc["error"]["code"] == "RUN_HAS_CONFIGURATIONS"
    assert doc["error"]["details"]["configuration_id"] == "config-2"
    assert doc["error"]["details"]["run_configurations"] == ["config-1", "config-3"]
    assert not out.exists()


# ------------------------------------------------------------------------------------------------ the printed recovery


def test_the_printed_configuration_derives_record_their_configuration(zoom):
    """The base plan's printed commands (``derive RUN_DIR/configurations/<id>/project.json --run RUN_DIR/configurations/<id>
    --from PLAN``) record each configuration; at baseline the three plans had one ``plan_id`` and no configuration."""

    recovery = zoom.base_summary["next_argv"]
    derived = {}
    for index, configuration in enumerate(CONFIGURATIONS, start=1):
        command = recovery[index]
        assert command[:4] == ["os-optics", "assembly", "plan", "derive"]
        out = (zoom.tmp / f"R-{configuration}").as_posix()
        argv = [word.replace("RUN_DIR", zoom.run.as_posix(), 1) if word.startswith("RUN_DIR") else
                out if word == f"NEW_PLAN_DIR_{configuration}" else word for word in command[1:]]
        code, summary = run(*argv, mechanical=False)
        assert code == 0, summary
        assert summary["configuration_id"] == configuration and summary["optics_results"] == "CURRENT"
        derived[configuration] = out
    assert {configuration_of(p) for p in derived.values()} == set(CONFIGURATIONS)
    assert len({plan_document(p)["plan_id"] for p in derived.values()}) == 1  # --from keeps the base plan's id
    designs = {}
    for configuration, plan_dir in derived.items():
        code, design = plan("bom", plan_dir, "--design")
        designs[configuration] = design["plan"]["configuration_id"]
    assert designs == {c: c for c in CONFIGURATIONS}
    # a run of another configuration's directory does not name the derived Project's configuration
    other = (zoom.tmp / "R-c3-c1").as_posix()
    code, summary = plan("derive", (zoom.run / "configurations" / "config-3" / "project.json").as_posix(), "--run",
                         (zoom.run / "configurations" / "config-1").as_posix(), "--out", other)
    assert code == 0 and "configuration_id" not in summary and configuration_of(other) is None


# ------------------------------------------------------------------------------------------------ unchanged plans


def test_plans_without_a_configuration_carry_no_field(zoom):
    """The base plan (and every plan of a Project of its own) records no configuration: its payload has no key, so its
    bytes and digest are what they were before the field (``test_plan_configurations`` pins those digests)."""

    base = plan_document(zoom.base)
    assert "configuration_id" not in base["bindings"]["project"]
    assert "configuration_id" not in zoom.base_summary
    assert NOT_SELECTED in {f["code"] for f in base["findings"]}
    revision = AssemblyPlanRevisionV1.model_validate(base)
    assert revision.bindings.project.configuration_id is None
    assert revision.payload() == base and plan_content_digest(revision.content()) == base["content_digest"]
    code, shown = plan("show", zoom.base)
    assert code == 0 and "configuration_id" not in shown
    code, design = plan("bom", zoom.base, "--design")
    assert code == 0 and "configuration_id" not in design["plan"]
    code, history = plan("history", zoom.base)
    assert all("configuration_id" not in line["result"] for line in history["lines"])


def test_the_configuration_id_is_a_project_configuration_id():
    binding = {"project_hash": {"profile": "osc1", "digest": "0" * 64, "subject": "project"}, "design_intent": "LAB_ASSEMBLY"}
    assert ProjectBindingV1.model_validate({**binding, "configuration_id": "config-1"}).configuration_id == "config-1"
    for bad in ("", "1st", "a b", "x" * 65, 7):
        with pytest.raises(ValueError):
            ProjectBindingV1.model_validate({**binding, "configuration_id": bad})


# ------------------------------------------------------------------------------------------------ JSON API


def test_json_api_derives_one_configuration_from_the_whole_run(zoom):
    mechanical = [Path(p).read_bytes() for p in MECHANICAL]
    files = {p.relative_to(zoom.run).as_posix(): p.read_bytes() for p in zoom.run.rglob("*") if p.is_file()}
    for run_arg in (files, {"files": files}):
        reply = json_api.derive_assembly_plan(zoom.project.payload(), mechanical, run=run_arg, configuration_id="config-1",
                                              catalog=ZOOM_CATALOG)
        assert reply["ok"], reply
        assert reply["configuration_id"] == "config-1"
        assert reply["plan"]["bindings"]["project"]["configuration_id"] == "config-1"
        assert reply["status"]["optics_results"] == "CURRENT"
        assert reply["project"].get("configurations") is None
    checked = json_api.check_assembly_plan(reply["plan"], reply["project"], mechanical, catalog=ZOOM_CATALOG)
    assert checked["ok"] and checked["configuration_id"] == "config-1"
    refused = json_api.derive_assembly_plan(zoom.project.payload(), mechanical, configuration_id="config-9", catalog=ZOOM_CATALOG)
    assert refused["ok"] is False and refused["error"]["code"] == "CONFIGURATION_UNKNOWN"
    described = json_api.capabilities()["json_api_methods"]["derive_assembly_plan"]
    assert "configuration_id" in described["parameters"] and "configuration_id" not in described["required"]
