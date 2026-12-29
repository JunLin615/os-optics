"""The plan of a Project that declares configurations (os-optics #135): the plan mounts the base geometry and says so
(``CONFIGURATION_NOT_SELECTED``), run-optics refuses it with commands that plan one configuration, a run of a
Project's configurations is refused as a plan's run (``RUN_HAS_CONFIGURATIONS``), and no run of another geometry
makes a plan CURRENT. Projects without configurations and ordinary plans are unchanged.

Every command a test takes from an output is its argument list (``next_argv``) as printed: only its placeholders
(``RUN_DIR``, ``NEW_PLAN_DIR_<id>``) are replaced by test paths. The commands carry the ``--mechanical`` and
``--catalog`` files the printing command was given themselves; nothing is appended.
"""

from __future__ import annotations

import io
import json
import shutil
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import derive_helpers as h
import pytest
from mechanical_fixture import solid_xy_document
from plan_helpers import MECHANICAL

from os_optics import assembly_plan as ap
from os_optics._vendor.shared_contracts.optical_design import ProjectDocumentV2
from os_optics.assembly_plan.contract import plan_content_digest
from os_optics.assembly_plan.mechanical import canonical_mechanical_bytes
from os_optics.cli import main
from os_optics.client.shell_words import command_path
from os_optics.local import json_api, load_public_catalog
from os_optics.prescription import read_prescription_project

FIXTURES = Path(__file__).resolve().parent / "fixtures"
ZOOM = FIXTURES / "zmx" / "zoom" / "US20130335830_Example01P.zmx"
ZOOM_CATALOG = (FIXTURES / "zmx" / "zoom" / "catalog.json").as_posix()
KINGSLAKE = FIXTURES / "len" / "kingslake.len"
KINGSLAKE_CATALOG = (FIXTURES / "len" / "catalog.json").as_posix()
CONFIGURATIONS = ["config-1", "config-2", "config-3"]
FINDING = "CONFIGURATION_NOT_SELECTED"
#: Derived from the baseline source (1e4aad09) through the same CLI derive: neither the base-geometry finding nor the
#: run refusal touches a Project without configurations.
BASELINE = {
    "kingslake": ("ap-eeec67c5c40ad25b", "4a17a14d3c7d0dc43c42debd5bb750ed6093b8e8f7d73aa08ef75fd2a950873b"),
    "focus": ("ap-f7e05f71019a8917", "1a9f4ec0c052614bea863b2e89131474119d550805bfed51567efdcba8d9e2e2"),
}
#: ``check --run <a directory with neither local_validation.json nor manifest.json>`` at baseline.
BASELINE_EMPTY_RUN_FRESHNESS = {"freshness": "UNDETERMINED", "reasons": ["RunNotReadable"]}


def run(*argv: str, mechanical: bool = True, catalog: str | None = None) -> tuple[int, dict | None]:
    extra = [arg for path in MECHANICAL for arg in ("--mechanical", path)] if mechanical else []
    extra += ["--catalog", catalog] if catalog else []
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main([*argv, *extra])
    text = out.getvalue()
    try:
        return code, json.loads(text) if text.strip() else None
    except ValueError:
        return code, None


PLAN = ["os-optics", "assembly", "plan"]


def argv_of(command: list[str], **placeholders: str) -> list[str]:
    """``command`` (a ``next_argv`` entry of an output) as ``main`` argv, placeholders replaced."""

    assert command[0] == "os-optics"
    out = []
    for token in command[1:]:
        for name, value in placeholders.items():
            if token == name or token.startswith(name + "/"):
                token = value + token[len(name):]
        out.append(token)
    return out


def run_command(command: list[str], **placeholders: str) -> tuple[int, dict | None]:
    """Run a printed command as it is (its own ``--mechanical`` / ``--catalog``), placeholders replaced."""

    return run(*argv_of(command, **placeholders), mechanical=False)


class _Parsed(BaseException):
    """Raised once the CLI has parsed its arguments (nothing runs)."""


def parses(command: list[str]) -> bool:
    """Whether ``command`` parses with the CLI's argument parser (placeholders filled in with plain names)."""

    from os_optics import cli_commerce

    real = cli_commerce.ArgumentParser.parse_args

    def stop(self, args=None, namespace=None):
        real(self, args, namespace)
        raise _Parsed

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cli_commerce.ArgumentParser, "parse_args", stop)
        try:
            main(argv_of(command))
        except _Parsed:
            return True
        except SystemExit:
            return False
    return False


def inputs(catalog: str | None = None, *, mechanical: bool = True) -> list[str]:
    """The inputs a printed command carries: every ``--mechanical`` file, then ``--catalog`` (absolute paths)."""

    out = [word for path in (MECHANICAL if mechanical else ()) for word in ("--mechanical", command_path(path))]
    return out + (["--catalog", command_path(catalog)] if catalog else [])


def expected_next(plan_dir: str, catalog: str | None = None, *, drawable: bool) -> list[list[str]]:
    """The summary's commands of a plan derived with the fixture mechanical document (and ``catalog``): show, check,
    view (with the same ``--catalog``), draw when available, purchase BOM."""

    p = command_path(plan_dir)
    view = [["os-optics", "view", p, *inputs(catalog)]]
    draw = [[*PLAN, "draw", p, "--out", "DRAWING_DIR", *inputs(catalog)]] if drawable else []
    return [[*PLAN, "show", p, "--items", *inputs(catalog)], [*PLAN, "check", p, *inputs(catalog)], *view,
            *draw,
            [*PLAN, "bom", p, "--purchase", "--out", "BOM.json", *inputs(catalog)]]


def recovery_next(plan_dir: str, project_hash: str, ids=CONFIGURATIONS, catalog: str = ZOOM_CATALOG) -> list[list[str]]:
    stored = command_path(Path(plan_dir) / "projects" / f"{project_hash}.json")
    return [["os-optics", "project", "run", stored, "--out-dir", "RUN_DIR", *inputs(catalog, mechanical=False)]] + [
        [*PLAN, "derive", f"RUN_DIR/configurations/{c}/project.json", "--run", f"RUN_DIR/configurations/{c}",
         "--from", command_path(plan_dir), "--out", f"NEW_PLAN_DIR_{c}", *inputs(catalog)] for c in ids]


def plan_document(plan_dir: str | Path) -> dict:
    return json.loads((Path(plan_dir) / "plan.json").read_bytes())


def finding_of(document: dict, code: str = FINDING) -> dict | None:
    return next((f for f in document["findings"] if f["code"] == code), None)


def design_poses(document: dict) -> dict[str, list[float]]:
    return {i["item_id"]: i["placement"]["pose_in_lab"]["position_mm"] for i in document["items"]
            if i.get("design_instance_id") is not None and i.get("placement") is not None}


def run_files(run_dir: Path) -> dict[str, bytes]:
    return {p.relative_to(run_dir).as_posix(): p.read_bytes() for p in run_dir.rglob("*") if p.is_file()}


def _save(project, path: Path) -> str:
    path.write_text(json.dumps(project.payload()), encoding="utf-8")
    return path.as_posix()


@pytest.fixture(scope="module")
def zoom(tmp_path_factory):
    """The zoom Project, its base plan (with the derive summary), RUN_ALL (the printed ``project run``: a full run of
    all three configurations) and PLAN_C1 (the printed config-1 derive)."""

    tmp = tmp_path_factory.mktemp("zoom")
    project = read_prescription_project(ZOOM, catalog=load_public_catalog(ZOOM_CATALOG))
    project_file = _save(project, tmp / "zoom.project.json")
    plan = (tmp / "plan").as_posix()
    code, derived = run("assembly", "plan", "derive", project_file, "--out", plan, catalog=ZOOM_CATALOG)
    assert code == 0, derived
    run_all = (tmp / "RUN_ALL").as_posix()
    code, ran = run_command(derived["next_argv"][0], RUN_DIR=run_all)
    assert code == 0, ran
    plan_c1 = (tmp / "PLAN_C1").as_posix()
    code, c1 = run_command(derived["next_argv"][1], RUN_DIR=run_all, **{"NEW_PLAN_DIR_config-1": plan_c1})
    assert code == 0, c1
    return SimpleNamespace(tmp=tmp, project=project, project_file=project_file, plan=plan, plan_dir=derived["plan_dir"],
                           derived=derived, run_all=run_all, plan_c1=plan_c1, c1=c1,
                           project_hash=plan_document(plan)["bindings"]["project"]["project_hash"]["digest"])


@pytest.fixture(scope="module")
def ordinary(tmp_path_factory):
    """kingslake (an imported Project without configurations) and the ordinary focus Project, derived through the CLI."""

    tmp = tmp_path_factory.mktemp("ordinary")
    kingslake = _save(read_prescription_project(KINGSLAKE, catalog=load_public_catalog(KINGSLAKE_CATALOG)), tmp / "ks.json")
    focus = _save(h.project("focus", h.optical_catalog()), tmp / "focus.json")
    out = {}
    for name, project, catalog in (("kingslake", kingslake, KINGSLAKE_CATALOG), ("focus", focus, None)):
        plan = (tmp / name).as_posix()
        code, doc = run("assembly", "plan", "derive", project, "--out", plan, catalog=catalog)
        assert code == 0, doc
        out[name] = SimpleNamespace(project=project, plan=plan, derived=doc, catalog=catalog)
    return SimpleNamespace(tmp=tmp, **out)


# ------------------------------------------------------------------------------------------------ the base geometry


def test_derive_of_a_project_with_configurations_reports_its_base_geometry(zoom):
    assert zoom.derived["status"] == "READY_WITH_WARNINGS"
    assert {f["code"]: f["severity"] for f in zoom.derived["findings"]}.get(FINDING) == "WARNING"
    finding = finding_of(plan_document(zoom.plan))
    assert finding["severity"] == "WARNING" and finding["item_ids"] == [] and finding["check"] == "PLAN_OPTICS"
    assert finding["source"] == "CHECK"
    assert finding["details"] == {"configurations": CONFIGURATIONS, "configurations_total": 3, "geometry_matches": ["config-2"]}
    assert "PLAN/projects/<hash>.json --configuration ID --from PLAN" in finding["message"]
    # Keep exact historic finding messages readable while rejecting arbitrary text.
    from os_optics.assembly_plan.contract import AssemblyPlanRevisionV1
    from os_optics.assembly_plan.findings import _LEGACY_CONFIGURATION_MESSAGE

    document = plan_document(zoom.plan)
    finding_of(document)["message"] = _LEGACY_CONFIGURATION_MESSAGE
    assert AssemblyPlanRevisionV1.model_validate(document).payload() == document
    finding_of(document)["message"] += "!"
    with pytest.raises(ValueError, match="fixed message"):
        AssemblyPlanRevisionV1.model_validate(document)
    nxt = zoom.derived["next_argv"]
    assert nxt[:4] == recovery_next(zoom.plan_dir, zoom.project_hash)
    assert nxt[4:] == expected_next(zoom.plan_dir, ZOOM_CATALOG, drawable=False)
    for result in (zoom.derived, zoom.c1):
        assert result["drawable"] is False and result["drawing_refusal"] == "DRAWING_NOTHING_TO_DIMENSION"
        assert result["remedy"] == "REPLACE_WITH_CATALOG_OPTIC"
        assert all(command[:4] != [*PLAN, "draw"] for command in result["next_argv"])
    assert "catalog import" not in zoom.derived.get("next_note", "")  # view takes the same --catalog (#160)
    assert len(zoom.derived["next"]) == len(nxt) and all(parses(command) for command in nxt)


def test_reopen_show_and_check_agree_on_the_configuration_finding(zoom):
    recorded = finding_of(plan_document(zoom.plan))
    code, shown = run("assembly", "plan", "show", zoom.plan, catalog=ZOOM_CATALOG)
    assert code == 0 and shown["next"]
    code, checked = run("assembly", "plan", "check", zoom.plan, catalog=ZOOM_CATALOG)
    assert code == 0 and checked["next"] and checked["recorded_status"] == checked["status"] == "READY_WITH_WARNINGS"
    assert checked["drawable"] is False and checked["remedy"] == zoom.derived["remedy"]
    stored = command_path(Path(zoom.plan) / "projects" / f"{zoom.project_hash}.json")
    code, full = run("assembly", "plan", "check", zoom.plan, "--json", catalog=ZOOM_CATALOG)
    assert code == 0 and full["next_argv"] == checked["next_argv"]
    code, result = run_command(checked["next_argv"][0], **{"NEW_PLAN_DIR_config-1": str(zoom.tmp / "reopened")})
    assert code == 0 and result["configuration_id"] == "config-1"
    for summary in (shown, checked):
        assert summary["next_argv"] == [
            [*PLAN, "derive", stored, "--configuration", cid, "--from", command_path(zoom.plan), "--out",
             f"NEW_PLAN_DIR_{cid}", *inputs(ZOOM_CATALOG)] for cid in CONFIGURATIONS]
        assert [f["finding_id"] for f in summary["findings"] if f["code"] == FINDING] == [recorded["finding_id"]]
        assert summary["status"] == "READY_WITH_WARNINGS"
    outcome = ap.open_plan(zoom.plan, catalog=ZOOM_CATALOG, mechanical=MECHANICAL).check()
    assert outcome.status.state.value == "READY_WITH_WARNINGS"
    assert [f.finding_id for f in outcome.findings if f.code.value == FINDING] == [recorded["finding_id"]]
    mechanical = [Path(p).read_bytes() for p in MECHANICAL]
    reply = json_api.check_assembly_plan(plan_document(zoom.plan), zoom.project.payload(), mechanical, catalog=ZOOM_CATALOG)
    assert reply["ok"] and reply["status"]["state"] == "READY_WITH_WARNINGS"
    assert [f["finding_id"] for f in reply["findings"] if f["code"] == FINDING] == [recorded["finding_id"]]


def test_run_optics_of_a_base_geometry_plan_refuses_with_supported_commands(zoom):
    refused_dir = zoom.tmp / "refused-run"
    code, doc = run("assembly", "plan", "run-optics", zoom.plan, "--out", refused_dir.as_posix(), catalog=ZOOM_CATALOG)
    assert code == 65 and doc["error"]["code"] == FINDING
    assert not refused_dir.exists()
    details = doc["error"]["details"]
    assert details["configurations"] == CONFIGURATIONS and details["configurations_total"] == 3
    assert details["geometry_matches"] == ["config-2"]
    assert details["next_argv"] == zoom.derived["next_argv"][:4]
    assert details["next"] == zoom.derived["next"][:4]
    assert all(parses(command) for command in details["next_argv"])
    # the printed commands run: next[0] made RUN_ALL and next[1] PLAN_C1 (module fixture); config-3 runs here
    base = plan_document(zoom.plan)
    plan_c3 = (zoom.tmp / "PLAN_C3").as_posix()
    code, c3 = run_command(details["next_argv"][3], RUN_DIR=zoom.run_all, **{"NEW_PLAN_DIR_config-3": plan_c3})
    assert code == 0, c3
    for summary, plan_dir in ((zoom.c1, zoom.plan_c1), (c3, plan_c3)):
        assert summary["optics_results"] == "CURRENT" and FINDING not in {f["code"] for f in summary["findings"]}
        document = plan_document(plan_dir)
        assert finding_of(document) is None and document["plan_id"] == base["plan_id"]
        assert {i["item_id"] for i in document["items"]} == {i["item_id"] for i in base["items"]}
        moved = design_poses(document)
        assert any(moved[item] != pose for item, pose in design_poses(base).items())
    plan_c1 = zoom.tmp / "PLAN_C1-run-optics"
    shutil.copytree(zoom.plan_c1, plan_c1)
    code, ran = run("assembly", "plan", "run-optics", plan_c1.as_posix(), "--out", (zoom.tmp / "R2").as_posix(), catalog=ZOOM_CATALOG)
    assert code == 0 and ran["optics_results"] == "CURRENT" and ran["origin"] == "REBIND"


# ------------------------------------------------------------------------------------------------ configurations runs


def test_derive_with_a_configurations_run_directory(zoom):
    out = zoom.tmp / "D"
    code, doc = run("assembly", "plan", "derive", zoom.project_file, "--run", zoom.run_all, "--out", out.as_posix(),
                    catalog=ZOOM_CATALOG)
    assert code == 65 and doc["error"]["code"] == "RUN_HAS_CONFIGURATIONS"
    error = doc["error"]
    assert error["details"]["run_configurations"] == CONFIGURATIONS and error["details"]["run_configurations_total"] == 3
    assert error["details"]["layout"] == "configurations/<id>" and error["details"]["run"] == zoom.run_all
    assert "configurations/" in error["message"]
    assert "os-optics" not in error["message"] and "FileNotFoundError" not in error["message"]
    assert not out.exists()
    run_dir = Path(zoom.run_all)
    assert error["details"]["next_argv"] == [
        [*PLAN, "derive", f"{command_path(run_dir / 'configurations' / c)}/project.json", "--run",
         command_path(run_dir / "configurations" / c), "--out", f"NEW_PLAN_DIR_{c}", *inputs(ZOOM_CATALOG)]
        for c in CONFIGURATIONS]
    code, c1 = run_command(error["details"]["next_argv"][0], **{"NEW_PLAN_DIR_config-1": (zoom.tmp / "D-c1").as_posix()})
    assert code == 0 and c1["optics_results"] == "CURRENT"
    # another configuration's run
    code, other = run("assembly", "plan", "derive", f"{zoom.run_all}/configurations/config-3/project.json", "--run",
                      f"{zoom.run_all}/configurations/config-1", "--out", (zoom.tmp / "D-c3-c1").as_posix(), catalog=ZOOM_CATALOG)
    assert code == 0 and other["optics_results"] == "STALE" and "OPTICS_RESULTS_STALE" in {f["code"] for f in other["findings"]}
    # config-2, the configuration the base geometry equals: never CURRENT
    plan_c2 = zoom.tmp / "D-base-c2"
    code, c2 = run("assembly", "plan", "derive", zoom.project_file, "--run", f"{zoom.run_all}/configurations/config-2", "--out",
                   plan_c2.as_posix(), catalog=ZOOM_CATALOG)
    assert code == 0 and c2["optics_results"] == "STALE"
    document = plan_document(plan_c2)
    assert finding_of(document) is not None
    assert FINDING in finding_of(document, "OPTICS_RESULTS_STALE")["details"]["reasons"]
    # a directory with neither local_validation.json nor manifest.json
    empty = zoom.tmp / "empty-run"
    empty.mkdir()
    code, doc = run("assembly", "plan", "derive", zoom.project_file, "--run", empty.as_posix(), "--out",
                    (zoom.tmp / "D-empty").as_posix(), catalog=ZOOM_CATALOG)
    assert code == 65 and doc["error"]["code"] == "PROJECT_REJECTED" and "local_validation.json" in doc["error"]["message"]


def test_a_run_of_another_geometry_never_becomes_current(zoom):
    """At baseline ``check PLAN --run RUN_ALL`` read CURRENT: a run of three other geometries judged the base plan."""

    from os_optics.assembly_plan.check import optics_state  # internal entry: the guard itself
    from os_optics.assembly_plan.contract import OpticsRunBindingV1
    from os_optics.local.freshness import run_freshness

    run_dir = Path(zoom.run_all)
    code, doc = run("assembly", "plan", "check", zoom.plan, "--run", zoom.run_all, catalog=ZOOM_CATALOG)
    assert code == 65 and doc["error"]["code"] == "RUN_HAS_CONFIGURATIONS"
    assert doc["error"]["details"]["next_argv"] == [
        [*PLAN, "check", command_path(zoom.plan), "--run", command_path(run_dir / "configurations" / c), *inputs(ZOOM_CATALOG)]
        for c in CONFIGURATIONS]
    for command in doc["error"]["details"]["next_argv"]:
        code, checked = run_command(command)
        assert code == 0 and checked["optics_results"] == "STALE"
    code, doc = run("assembly", "plan", "check", zoom.plan_c1, "--run", zoom.run_all, catalog=ZOOM_CATALOG)
    assert code == 65 and doc["error"]["code"] == "RUN_HAS_CONFIGURATIONS"
    states = {}
    for command in doc["error"]["details"]["next_argv"]:
        code, checked = run_command(command)
        assert code == 0
        states[command[command.index("--run") + 1].rsplit("/", 1)[-1]] = checked["optics_results"]
    assert states == {"config-1": "CURRENT", "config-2": "STALE", "config-3": "STALE"}
    # a bound run of another configuration stays STALE
    plan_c1 = zoom.tmp / "PLAN_C1-bound"
    shutil.copytree(zoom.plan_c1, plan_c1)
    bound = ap.open_plan(plan_c1, catalog=ZOOM_CATALOG, mechanical=MECHANICAL).bind_run(run_dir / "configurations" / "config-3")
    assert bound.revision.status.optics_results.value == "STALE"
    assert ap.open_plan(plan_c1, catalog=ZOOM_CATALOG, mechanical=MECHANICAL).check().status.optics_results.value == "STALE"
    # the guard, on the run path and on the bound-record path
    plan = ap.open_plan(zoom.plan, catalog=ZOOM_CATALOG, mechanical=MECHANICAL)
    head = plan.head
    context = plan.context(head, mechanical=MECHANICAL)
    assert run_freshness(context.project, zoom.run_all, catalog=context.catalog)["freshness"] == "CURRENT"  # without the guard
    state, freshness = optics_state(head, context, zoom.run_all)
    assert state.value == "UNDETERMINED" and freshness["freshness"] == "UNDETERMINED" and FINDING in freshness["reasons"]
    assert head.bindings.optics_run is None and context.local_validation is None
    binding = OpticsRunBindingV1.model_validate({
        "local_validation_hash": {"profile": "osc1", "digest": "0" * 64, "subject": "local_validation_record"},
        "project_hash": {"profile": "osc1", "digest": context.project.content_hash(), "subject": "project"}})
    with_binding = head.model_copy(update={"bindings": head.bindings.model_copy(update={"optics_run": binding})})
    state, freshness = optics_state(with_binding, context)
    assert state.value == "UNDETERMINED" and freshness["freshness"] == "UNDETERMINED"
    assert FINDING in freshness["reasons"] and freshness["basis"] == "PROJECT_HASH"


# ------------------------------------------------------------------------------------------------ unchanged plans


def test_projects_without_configurations_keep_their_identities_except_for_source_centring(ordinary, tmp_path):
    # Both identifiers bind the mechanical catalog digest, even for a plan with no mounted optics.
    # Derive with the exact fixture that produced BASELINE, including its solid XY plate.
    original = tmp_path / "solid.json"
    original.write_bytes(canonical_mechanical_bytes(solid_xy_document()))
    for name, expected in BASELINE.items():
        case = getattr(ordinary, name)
        project = case.project
        if name == "kingslake":
            # Current imports bind the located notes as well. Reconstruct the earlier native input for BASELINE.
            code, current = run("assembly", "plan", "derive", project, "--out", (tmp_path / "current").as_posix(),
                                "--mechanical", original.as_posix(), mechanical=False, catalog=case.catalog)
            assert code == 0 and current["plan_id"] == "ap-e8be7d6f4dd24aae", current
            native = json.loads(Path(project).read_bytes())
            assert len(native.pop("prescription_import_losses")) == 8
            legacy = tmp_path / "legacy.json"
            legacy.write_text(json.dumps(native), encoding="utf-8")
            project = legacy.as_posix()
        code, derived = run("assembly", "plan", "derive", project, "--out", (tmp_path / name).as_posix(),
                            "--mechanical", original.as_posix(), mechanical=False, catalog=case.catalog)
        assert code == 0, derived
        assert derived["plan_id"] == expected[0]
        plan = plan_document(tmp_path / name)
        assert plan_content_digest(plan) == derived["content_digest"]
        # #399 adds a motion to each placement. Compare every earlier field to the frozen decision digest.
        for item in plan["items"]:
            if placement := item.get("placement"):
                assert placement.pop("insertion")["path"]["basis"] == "PREVIEW_ASSUMPTION"
        if name == "kingslake":
            # #142 centres L1..L4 and STOP at y=75. The old centre included the off-axis source SRC2.
            # Reversing just this translation must recover the exact original decision digest.
            assert plan["frame"]["translation_mm"] == [75, 75, 125]
            assert plan_content_digest(plan) == "54ea29bd739398934a02d6708349b3747fb3d217ad4243ae1faa1587665ba798"
            plan["frame"]["translation_mm"][1] = 77.059044
            for item in plan["items"]:
                if item.get("design_instance_id") is not None:
                    xyz = item["placement"]["pose_in_lab"]["position_mm"]
                    xyz[1] = round(xyz[1] + 2.059044, 6)
            assert plan_content_digest(plan) == expected[1]
        else:
            assert plan_content_digest(plan) == expected[1]


def test_projects_without_configurations_and_ordinary_plans_are_unchanged(ordinary):
    for name in ("kingslake", "focus"):
        case = getattr(ordinary, name)
        assert FINDING not in {f["code"] for f in case.derived["findings"]}
        document = plan_document(case.plan)
        assert finding_of(document) is None
        assert case.derived["drawable"] is (name == "focus")
        assert case.derived["next_argv"] == expected_next(case.derived["plan_dir"], case.catalog, drawable=name == "focus")
    # an ordinary run: directory freshness, as before
    run_dir = (ordinary.tmp / "ks-run").as_posix()
    code, _ = run("project", "run", ordinary.kingslake.project, "--out-dir", run_dir, mechanical=False, catalog=KINGSLAKE_CATALOG)
    assert code == 0
    code, checked = run("assembly", "plan", "check", ordinary.kingslake.plan, "--run", run_dir, "--json", catalog=KINGSLAKE_CATALOG)
    assert code == 0 and checked["status"]["optics_results"] == "CURRENT"
    assert FINDING not in checked["optics_freshness"]["reasons"]
    # 6b: a directory with neither local_validation.json nor manifest.json keeps its baseline result
    empty = ordinary.tmp / "empty-run"
    empty.mkdir()
    code, checked = run("assembly", "plan", "check", ordinary.focus.plan, "--run", empty.as_posix(), "--json")
    assert code == 0 and checked["status"]["optics_results"] == "UNDETERMINED"
    assert checked["optics_freshness"] == BASELINE_EMPTY_RUN_FRESHNESS


def test_run_optics_passes_the_mechanical_documents_to_the_bind(ordinary, monkeypatch):
    """At baseline ``run-optics --mechanical FILE`` wrote the run and then exited 65 MECHANICAL_CATALOG_NOT_AVAILABLE."""

    monkeypatch.delenv("OS_OPTICS_MECHANICAL_CATALOG", raising=False)
    for name in ("focus", "kingslake"):
        case = getattr(ordinary, name)
        plan = ordinary.tmp / f"{name}-run-optics"
        shutil.copytree(case.plan, plan)
        code, ran = run("assembly", "plan", "run-optics", plan.as_posix(), "--out", (ordinary.tmp / f"{name}-R").as_posix(),
                        catalog=case.catalog)
        assert code == 0, ran
        assert ran["optics_results"] == "CURRENT" and ran["origin"] == "REBIND"


# ------------------------------------------------------------------------------------------------ JSON API


def test_json_api_refuses_a_configurations_run_and_reports_the_base_geometry(zoom):
    mechanical = [Path(p).read_bytes() for p in MECHANICAL]
    derived = json_api.derive_assembly_plan(zoom.project.payload(), mechanical, catalog=ZOOM_CATALOG)
    assert derived["ok"] and FINDING in {f["code"] for f in derived["findings"]}
    files = run_files(Path(zoom.run_all))
    refused = json_api.derive_assembly_plan(zoom.project.payload(), mechanical, run=files, catalog=ZOOM_CATALOG)
    checked = json_api.check_assembly_plan(derived["plan"], zoom.project.payload(), mechanical, {"run": files}, catalog=ZOOM_CATALOG)
    for reply in (refused, checked):
        assert reply["ok"] is False and reply["error"]["code"] == "RUN_HAS_CONFIGURATIONS"
        assert reply["error"]["details"]["run_configurations"] == CONFIGURATIONS and "next" not in reply["error"]["details"]
        assert reply["error"]["details"]["configuration_prefixes"] == [f"configurations/{c}/" for c in CONFIGURATIONS]
        assert "run" not in reply["error"]["details"]
    replied = json_api.derive_assembly_plan(zoom.project.payload(), mechanical, run={"files": files}, catalog=ZOOM_CATALOG)
    assert replied["ok"] is False and replied["error"]["code"] == "RUN_HAS_CONFIGURATIONS"


def test_a_project_with_one_configuration_is_planned_on_its_base_geometry(zoom):
    """A Project that declares exactly one configuration (the zoom cut down to config-2): its plan states the base
    geometry, and run-optics refuses it before running, as at baseline (exit 65 then too, from the local run's own
    CONFIGURATION_NOT_SELECTED), now with one ``project run`` and one derive as its recovery."""

    payload = zoom.project.payload()
    payload["configurations"] = [c for c in payload["configurations"] if c["configuration_id"] == "config-2"]
    targets = []
    for target in payload.get("targets", []):
        applies = target.get("configuration_ids")
        if applies is not None:
            target["configuration_ids"] = [c for c in applies if c == "config-2"]
            if not target["configuration_ids"]:
                continue
        targets.append(target)
    payload["targets"] = targets
    project = ProjectDocumentV2.model_validate(payload)
    project_file = _save(project, zoom.tmp / "one.project.json")
    plan = (zoom.tmp / "one-plan").as_posix()
    code, derived = run("assembly", "plan", "derive", project_file, "--out", plan, catalog=ZOOM_CATALOG)
    assert code == 0 and derived["status"] == "READY_WITH_WARNINGS"
    finding = finding_of(plan_document(plan))
    assert finding["details"]["configurations"] == ["config-2"] and finding["details"]["geometry_matches"] == ["config-2"]
    out = zoom.tmp / "one-run"
    code, doc = run("assembly", "plan", "run-optics", plan, "--out", out.as_posix(), catalog=ZOOM_CATALOG)
    assert code == 65 and doc["error"]["code"] == FINDING and not out.exists()
    digest = plan_document(plan)["bindings"]["project"]["project_hash"]["digest"]
    assert doc["error"]["details"]["next_argv"] == recovery_next(derived["plan_dir"], digest, ["config-2"])
    assert all(parses(command) for command in doc["error"]["details"]["next_argv"])
