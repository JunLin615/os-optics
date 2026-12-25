"""A modulator's FILE pattern on the paths that lower a Project for another purpose than its run (os-optics#171).

* A material budget's unit-response reference traces the run's Project again: it shows the run's patterns, so the budget of a
  FILE pattern equals that of its UNIFORM twin.
* A workspace operation checks, and ``workspace run`` runs, the edited Project with its pattern files: beside the workspace
  file, in ``--pattern-dir``, or in the ``pattern_files`` of a JSON host.
* The network, the temperature sweep and a cavity's injection read them too.
* A pattern file a run kept from the run before it is not replaced by another pattern of its name.
"""

from __future__ import annotations

import json

import derive_helpers as h
import numpy as np
import pytest

from declared_helpers import declared_component
from local_helpers import source
from os_optics.composition import operations
from os_optics.local import json_api, run_optical_project, verify_run_artifacts
from os_optics.local.artifacts import RunDirectoryOccupiedError
from os_optics.local.cavity import cavity_analysis
from test_assembly_plan_journey import shell  # noqa: F401 (the fixture)
from test_cavity_injection import LAMBDA_NM, POWER, cavity
from test_modulator_pattern_plumbing import _cli
from test_modulator_run import DMD, DMD_PARAMETERS, MODULATOR_CATALOG, SLM_PARAMETERS, catalog_device, file_pattern, native_project, npy, scene
from test_project_material_budgets import choose, window
from test_weak_signal_chain import RAMAN, chain_project, fluorescence

ON = npy(np.ones((1080, 1920), dtype=np.uint8))
UNIFORM_ON = {"kind": "UNIFORM", "content": "BINARY", "value": "1"}
FILL = [{"op": "set_value", "address": "optical_models/dev/model/fill_factor", "value": "0.9"}]


def dmd(pattern: dict | None = None) -> dict:
    """A native DMD with every mirror on: shown as the FILE ``on.npy`` unless ``pattern`` says otherwise."""
    return native_project("modulator.dmd_tilt", DMD_PARAMETERS, pattern or file_pattern("BINARY", "on.npy", ON))


def workspace(document: dict) -> dict:
    reply = json_api.workspace_init(document)
    assert reply["ok"], reply
    return reply["workspace"]


# ----------------------------------------------------------------------------------------------- the material budget


def _budget(pattern: dict, files: dict | None = None):
    """An LCOS panel at 4 um and behind it a silicon window whose bulk loss is unknown, with a material budget chosen."""
    response = {**SLM_PARAMETERS["phase_responses"][0], "wavelength_nm": "4000"}
    document = native_project("modulator.lcos_phase", {**SLM_PARAMETERS, "fill_factor": "1", "reflectance": "0.9", "phase_responses": [response]}, pattern)
    document["components"][0]["source_model"]["wavelength_nm"] = 4000
    glass = window(bare=True)
    for key in ("optical_models", "model_materials"):
        document[key] = [*document.get(key, []), *glass[key]]
    document["components"].append(declared_component("W", "window", "win", (0, 0, 120.0), (1, 0, 0, 0)))
    document["observations"][0]["absorbing"] = True
    return run_optical_project(choose(document, "si-kaji-attenuation"), pattern_files=files)


def test_a_material_budget_behind_a_file_pattern_equals_that_of_its_uniform_twin():
    phases = npy(np.full((1200, 1920), 0.25))
    shown = _budget(file_pattern("PHASE_RAD", "p.npy", phases), {"p.npy": phases})
    twin = _budget({"kind": "UNIFORM", "content": "PHASE_RAD", "value": "0.25"})
    (report,), (expected,) = shown.material_budgets, twin.material_budgets
    (light,), (wanted,) = report["observations"], expected["observations"]
    assert light == wanted and light["selected_power_W"]["minimum"] > 0.0
    # 0.9 of the light leaves the panel, and two bare faces of index 2.4 pass 1 - ((n - 1) / (n + 1))^2 each
    face = 1.0 - (1.4 / 3.4) ** 2
    assert light["unit_response_power_W"] == pytest.approx(1e-3 * 0.9 * face * face, rel=1e-6)


# ----------------------------------------------------------------------------------------------- workspaces


def test_a_workspace_operation_checks_a_file_pattern_project_with_its_files(tmp_path):
    ws = workspace(dmd())
    edited = json_api.update_project(dmd(), FILL)["project"]
    replaced = {"op_id": "fill", "project": edited, "require_check": True}
    # a JSON host passes the files, directly and through the method table
    done = json_api.workspace_update_project(ws, replaced, {"on.npy": ON})
    assert done["ok"] and done["result"]["check"]["ok"], done
    called, _ = json_api.call_method("workspace_update_project", {"workspace": ws, "request": replaced}, file_map={"on.npy": ON})
    assert called == json.loads(json.dumps(done))
    # Python: the files, or a directory; a retry with other sources is the same operation
    first = operations.update_project(ws, replaced, pattern_files={"on.npy": ON})
    (tmp_path / "on.npy").write_bytes(ON)
    again = operations.update_project(first.workspace, replaced, pattern_dir=tmp_path)
    assert first.result["check"]["ok"] and again.replayed
    # without them the check says which file is missing, and a file of other content is not the pattern
    applied = json_api.workspace_update_project(ws, {**replaced, "require_check": False})
    assert applied["ok"] and not applied["result"]["check"]["ok"]
    assert [p["code"] for p in (*applied["result"]["check"]["new_problems"], *applied["result"]["check"]["carried_problems"])] == ["MODULATOR_PATTERN_MISSING"]
    off = json_api.workspace_update_project(ws, {**replaced, "require_check": False}, {"on.npy": npy(np.zeros((1080, 1920), dtype=np.uint8))})
    check = off["result"]["check"]
    assert [p["code"] for p in (*check["new_problems"], *check["carried_problems"])] == ["MODULATOR_PATTERN_HASH_MISMATCH"]
    malformed = json_api.workspace_update_project(ws, replaced, ["on.npy"])
    assert not malformed["ok"] and malformed["error"]["problems"][0]["code"] == "REQUEST_INVALID"
    moved = json_api.workspace_batch(ws, {"op_id": "b", "require_check": True, "operations": [
        {"kind": "update_project", "request": {"project": edited}}]}, {"on.npy": ON})
    assert moved["ok"] and moved["result"]["check"]["ok"], moved


def test_a_workspace_runs_a_file_pattern_project_as_its_uniform_twin():
    shown = json_api.workspace_run(workspace(dmd()), None, {"on.npy": ON})
    twin = json_api.workspace_run(workspace(dmd(UNIFORM_ON)))
    assert shown["ok"] and twin["ok"], shown
    assert (shown["status"], shown["outcome"], shown["targets"]) == (twin["status"], twin["outcome"], twin["targets"])
    refused = json_api.workspace_run(workspace(dmd()))
    assert not refused["ok"] and refused["error"]["problems"][0]["code"] == "RUN_REFUSED"
    assert "on.npy" in json.dumps(refused["error"])


def test_the_workspace_commands_read_the_patterns_beside_the_workspace_or_in_pattern_dir(tmp_path):
    beside = tmp_path / "beside"
    beside.mkdir()
    (beside / "on.npy").write_bytes(ON)
    (tmp_path / "project.json").write_text(json.dumps(dmd()), encoding="utf-8")
    ops = tmp_path / "ops.json"
    ops.write_text(json.dumps(FILL), encoding="utf-8")
    for name, extra in ((beside / "a.ws.json", []), (tmp_path / "b.ws.json", ["--pattern-dir", str(beside)])):
        assert _cli(["workspace", "init", str(tmp_path / "project.json"), "-o", str(name)])[0] == 0
        code, reply = _cli(["workspace", "update-project", str(name), "--ops", str(ops), "--require-check", *extra])
        assert code == 0 and reply["result"]["check"]["ok"], reply
        code, reply = _cli(["workspace", "run", str(name), *extra])
        assert code in (0, 1, 2), reply  # (a run was made: its own status)
    code, reply = _cli(["workspace", "run", str(tmp_path / "b.ws.json")])
    assert code >= 64 and "on.npy" in json.dumps(reply)


# ----------------------------------------------------------------------------------------------- other analyses


def test_the_network_takes_pattern_files_through_the_json_api():
    """A modulator has no network export: the refusal says so once the pattern is at hand, not that the file is missing."""
    assert json_api.API_METHODS["linear_optical_network"].file_map == "pattern_files"
    codes = {}
    for name, files in (("given", {"on.npy": ON}), ("missing", None)):
        reply, _ = json_api.call_method("linear_optical_network", {"document": dmd()}, file_map=files)
        codes[name] = [p["code"] for p in reply["error"]["problems"]]
    assert codes == {"given": ["PHASE_UNDEFINED_MODULATOR"], "missing": ["MODULATOR_PATTERN_MISSING"]}
    assert json_api.linear_optical_network(dmd(), pattern_files={"on.npy": ON})["error"]["problems"][0]["code"] == "PHASE_UNDEFINED_MODULATOR"


def test_a_temperature_sweep_evaluates_a_file_pattern_project():
    request = {"temperatures_c": [20.0, 40.0], "evaluate": {"outputs": ["readings"]}}
    shown = json_api.thermal_sweep(dmd(), request, {"on.npy": ON})
    twin = json_api.thermal_sweep(dmd(UNIFORM_ON), request)
    assert shown["ok"] and twin["ok"], shown
    assert "MODULATOR_PATTERN_MISSING" not in json.dumps(shown)
    assert "MODULATOR_PATTERN_MISSING" in json.dumps(json_api.thermal_sweep(dmd(), request))


def test_a_cavity_fed_by_a_source_of_a_project_with_a_file_pattern_reads_the_arriving_power(tmp_path):
    """A modulator far off the cavity's light changes nothing of what arrives: the same power with and without it."""
    plain = cavity("500", "500", 300.0, extra=(source("S", (-80.0, 0.0, 0.0), wavelength_nm=LAMBDA_NM, waist_mm=0.3, power_w=POWER),))
    lit = dmd()
    document = json.loads(json.dumps(plain))
    document["optical_models"] = [*document["optical_models"], *lit["optical_models"]]
    (panel,) = [c for c in lit["components"] if c["instance_id"] == "M"]
    panel["nominal_pose"]["position_mm"] = [0.0, 0.0, 400.0]
    document["components"].append(panel)
    (tmp_path / "on.npy").write_bytes(ON)
    (tmp_path / "project.json").write_text(json.dumps(document), encoding="utf-8")
    body = {"components": ["M1", "M2"], "wavelength_nm": LAMBDA_NM, "injection": {"source_id": "S", "beam": "SOURCE", "detuning_Hz": 0.0}}
    without, beside = (cavity_analysis(d, body).arrays["injection"]["traced_arrival"] for d in (plain, tmp_path / "project.json"))
    assert without["arriving_W"] == pytest.approx(POWER, rel=1e-12) and beside == without
    # a JSON host gives the file; without it nothing was traced, which is no statement that no light arrives
    given, _ = json_api.call_method("cavity_analysis", {"document": document, "request": body}, file_map={"on.npy": ON})
    assert given["ok"] and given["arrays"]["injection"]["traced_arrival"] == json.loads(json.dumps(without))
    untraced = json_api.cavity_analysis(document, body)["arrays"]["injection"]
    assert untraced["traced_arrival"]["arriving_W"] is None and untraced["power_W"] is None
    assert "was not traced" in untraced["source_problem"]["message"] and "does not reach" not in untraced["source_problem"]["message"]


@pytest.mark.parametrize("sample", [fluorescence(), RAMAN], ids=["fluorescence", "raman"])
def test_the_excitation_of_a_sample_is_traced_with_the_pattern_files(sample):
    """The excitation trace of a FLUORESCENCE / RAMAN sample is made while the Project is lowered: it reads the patterns too."""

    def lit(pattern: dict) -> dict:
        document, shown = chain_project(sample), dmd(pattern)
        document["optical_models"] = [*document["optical_models"], *shown["optical_models"]]
        (panel,) = [c for c in shown["components"] if c["instance_id"] == "M"]
        panel["nominal_pose"]["position_mm"] = [0.0, 0.0, 900.0]
        document["components"].append(panel)
        return document

    pattern = file_pattern("BINARY", "on.npy", ON)
    checked = json_api.check_project(lit(pattern), {"on.npy": ON})
    assert checked["ok"], checked
    shown = run_optical_project(lit(pattern), pattern_files={"on.npy": ON})
    twin = run_optical_project(lit(UNIFORM_ON))
    emission, expected = (next(c for c in r.request.project.components if c.instance_id == "S").sample_emission for r in (shown, twin))
    assert emission.excitation_power_W == pytest.approx(1e-3, rel=1e-12)  # (the laser's 1 mW, all of it on the sample)
    assert emission.lines == expected.lines and emission.lines


# ----------------------------------------------------------------------------------------------- the assembly plan


def test_an_assembly_plan_edits_and_runs_a_file_pattern_project(shell, tmp_path):  # noqa: F811 (the journey's fixture)
    """A plan holds the Project and no pattern file: an edit of a pose takes the edited Project and never its check, and
    ``run-optics`` reads the patterns in ``--pattern-dir``."""
    document, lit = h.project("focus", h.optical_catalog()).payload(), dmd()
    (panel,) = [c for c in lit["components"] if c["instance_id"] == "M"]
    panel["nominal_pose"]["position_mm"] = [0.0, 0.0, 600.0]
    document["optical_models"] = [*document.get("optical_models", []), *lit["optical_models"]]
    document["components"].append(panel)
    (tmp_path / "p.json").write_text(json.dumps(document), encoding="utf-8")
    (tmp_path / "patterns").mkdir()
    (tmp_path / "patterns" / "on.npy").write_bytes(ON)
    plan, states = tmp_path / "plan", (0, 1)  # (the test parts may collide: the plan's own findings are not the subject)
    shell("assembly", "plan", "derive", str(tmp_path / "p.json"), "--out", str(plan), expect=states)
    edited = shell.edit(plan, {"op": "move_optic", "item_id": "opt-1", "delta_design_mm": [0.0, 25.0, 0.0]}, expect=states)
    assert edited["revision"] == 2
    refused = shell("assembly", "plan", "run-optics", str(plan), "--out", str(tmp_path / "run1"), expect=65)
    assert [p["code"] for p in refused["problems"]] == ["MODULATOR_PATTERN_MISSING"]
    ran = shell("assembly", "plan", "run-optics", str(plan), "--out", str(tmp_path / "run2"), "--pattern-dir", str(tmp_path / "patterns"), expect=states)
    assert ran["optics_results"] == "CURRENT" and (tmp_path / "run2" / "on.npy").read_bytes() == ON


# ----------------------------------------------------------------------------------------------- kept pattern files


def test_a_pattern_file_a_run_kept_is_not_replaced_by_another_of_its_name(tmp_path):
    """A run keeps the pattern file of the run before it, which its manifest no longer lists: whoever wrote that file, a later
    run that shows another pattern under its name is refused before anything is written, and runs once the file is renamed."""
    off = npy(np.zeros((1080, 1920), dtype=np.uint8))
    out, catalog = tmp_path / "out", MODULATOR_CATALOG.read_bytes()

    def show(name: str, data: bytes) -> None:
        run_optical_project(scene(catalog_device(DMD, file_pattern("BINARY", name, data))), catalog=catalog, output_dir=out, pattern_files={name: data})

    show("p.npy", ON)
    show("q.npy", ON)
    listed = [entry["name"] for entry in json.loads((out / "manifest.json").read_bytes())["files"]]
    assert "q.npy" in listed and "p.npy" not in listed and (out / "p.npy").read_bytes() == ON
    with pytest.raises(RunDirectoryOccupiedError):
        show("p.npy", off)
    assert (out / "p.npy").read_bytes() == ON and verify_run_artifacts(out) == ()
    (out / "p.npy").rename(out / "kept.npy")
    show("p.npy", off)
    assert (out / "p.npy").read_bytes() == off and (out / "kept.npy").read_bytes() == ON
