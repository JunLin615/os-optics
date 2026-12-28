"""A Project with a spatial light modulator through the normal entry points: lowered alike whether declared or a catalog
product, its pattern checked and resolved (``local/patterns.py``), run, written with its pattern files, verified, reopened
and rerun, from Python, the JSON API and the command line.

Devices are generic: the SYNTHETIC test catalog ``fixtures/catalog/test_modulators.v3_7.json`` (an LCOS phase SLM, 1920 x
1200 pixels at 8 um, and a DMD, 1920 x 1080 at 7.56 um, +/-12 deg) and native modulators built from the same values.
"""

from __future__ import annotations

import hashlib
import io
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from os_optics.optics.rays.tracer import MODULATOR_DIFFRACTION_IN_ANALYSIS
from os_optics.cli import main
from os_optics.local import apply_project_ops, json_api, lower_project, run_optical_project, verify_run_artifacts
from os_optics.local.artifacts import verify_run_files
from os_optics.local.errors import LocalRunError
from os_optics.local.freshness import run_freshness
from os_optics.native_library import add_to_project, build_native_model
from os_optics.results import load_run

from catalog_store_helpers import FIXTURE_CATALOG
from local_helpers import plane, project, source

FIXTURES = Path(__file__).parent / "fixtures"
MODULATOR_CATALOG = FIXTURES / "catalog" / "test_modulators.v3_7.json"
CATALOG_VERSION = "2000-01-01.1"
SLM = "OS-OPT-TEST-SLM-1920X1200-8UM"
DMD = "OS-OPT-TEST-DMD-1920X1080-7P56UM"
FLAT_MIRROR = "OS-OPT-TEST-MIR-FLAT"
#: The catalog DMD's values as native parameters (its device face 16 x 10 mm, 3 mm thick).
DMD_PARAMETERS = {"pixel_count": [1920, 1080], "pitch_um": "7.56", "fill_factor": "0.92", "mirror_reflectance": "0.88",
                  "width_mm": "16", "height_mm": "10", "thickness_mm": "3"}
#: The catalog SLM's values (no stated reflectance; assumed linear 256-level responses at 450 / 532 / 808 nm).
SLM_PARAMETERS = {"pixel_count": [1920, 1200], "pitch_um": "8", "fill_factor": "0.9555", "width_mm": "17", "height_mm": "11", "thickness_mm": "3",
                  "phase_responses": [{"kind": "LINEAR", "wavelength_nm": w, "levels": 256, "stroke_rad": s, "data_kind": "ASSUMED",
                                       "source": "Synthetic test fixture value"} for w, s in (("450", "7.5"), ("532", "6.5"), ("808", "4.25"))]}
POSE = {"position_mm": [0.0, 0.0, 0.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}


def npy(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def file_pattern(content: str, name: str, data: bytes) -> dict:
    return {"kind": "FILE", "content": content, "file_name": name, "sha256": hashlib.sha256(data).hexdigest()}


def scene(device: dict, *, wavelength_nm: float = 532.0) -> dict:
    """The device at the origin facing +Z, lit along -Z from z = 100 mm; an observation plane at z = 150 mm, wide enough for
    a DMD's beam turned by 24 deg."""
    return project([source(position=(0.0, 0.0, 100.0), wavelength_nm=wavelength_nm, quaternion=(0.0, 1.0, 0.0, 0.0)), device],
                   [plane("OUT", (0.0, 0.0, 150.0), quaternion=(1.0, 0.0, 0.0, 0.0), radius_mm=100.0)])


def catalog_device(sku: str, pattern: dict | None, *, catalog_version: str = CATALOG_VERSION) -> dict:
    device = {"instance_id": "M", "optical_role": "other_optical", "product": {"optical_sku": sku, "catalog_version": catalog_version},
              "nominal_pose": POSE}
    if pattern is not None:
        device["modulator_pattern"] = pattern
    return device


def native_project(class_id: str, parameters: dict, pattern: dict | None) -> dict:
    """The device built natively and added to a Project (``native build --into``), its template pattern replaced."""
    base = scene(catalog_device(DMD, None))
    base["components"] = [c for c in base["components"] if c["instance_id"] != "M"]
    doc = add_to_project(base, build_native_model(class_id, {**parameters, "model_id": "dev"}), instance_id="M", position_mm=(0.0, 0.0, 0.0))
    (device,) = [c for c in doc["components"] if c["instance_id"] == "M"]
    device.pop("modulator_pattern", None)
    if pattern is not None:
        device["modulator_pattern"] = pattern
    return doc


def surfaces_of(lowered) -> list[dict]:
    (component,) = [c for c in lowered.request.project.components if c.instance_id == "M"]
    return [s.model_dump(mode="json") for s in component.surfaces]


def codes(exc: LocalRunError) -> set[str]:
    return {p.code.value for p in exc.problems}


# ------------------------------------------------------------------------------------------------ lowering


@pytest.mark.parametrize(("sku", "class_id", "parameters", "pattern"), [
    (SLM, "modulator.lcos_phase", SLM_PARAMETERS, {"kind": "UNIFORM", "content": "LEVELS", "value": "17"}),
    (DMD, "modulator.dmd_tilt", DMD_PARAMETERS, {"kind": "UNIFORM", "content": "BINARY", "value": "0"}),
])
def test_a_declared_and_a_catalog_modulator_lower_to_the_same_element(sku, class_id, parameters, pattern):
    from_catalog = lower_project(scene(catalog_device(sku, pattern)), MODULATOR_CATALOG.read_bytes())
    declared = lower_project(native_project(class_id, parameters, pattern), MODULATOR_CATALOG.read_bytes())
    assert surfaces_of(from_catalog) == surfaces_of(declared)
    (surface,) = surfaces_of(declared)
    assert surface["interaction"]["kind"] == "modulator" and surface["interaction"]["pattern"]["uniform_value"] == float(pattern["value"])


def test_a_native_modulator_component_runs_as_added_with_its_start_pattern():
    built = build_native_model("modulator.dmd_tilt", DMD_PARAMETERS)
    assert built.as_dict()["component_template"]["modulator_pattern"] == {"kind": "UNIFORM", "content": "BINARY", "value": "1"}
    base = scene(catalog_device(DMD, None))
    base["components"] = [c for c in base["components"] if c["instance_id"] != "M"]
    run = run_optical_project(add_to_project(base, built, instance_id="M"))
    (row,) = run.summary()["element_models"]
    (device,) = [e for e in run.optical_view.elements if e.element_id == "M"]
    assert row["fidelity"] == device.geometry.fidelity.value == "IDEAL_THIN_ELEMENT"
    # (it runs: its only finding is the mirror lattice's diffraction, which bounds the power of the beam it sends on)
    scope = [i for i in run.result.issues if i.code == "OUT_OF_MODEL_SCOPE"]
    assert run.engine_input_hash and scope
    assert all(i.numerical_context.get("reason") == MODULATOR_DIFFRACTION_IN_ANALYSIS for i in scope)


def test_every_pattern_refusal_names_its_component(tmp_path):
    levels = npy(np.zeros((1200, 1920), dtype=np.uint16))
    cases = [
        (scene(catalog_device(SLM, None)), {}, "MODULATOR_PATTERN_REQUIRED"),
        (scene(catalog_device(DMD, {"kind": "UNIFORM", "content": "PHASE_RAD", "value": "0"})), {}, "MODULATOR_PATTERN_CONTENT_UNSUPPORTED"),
        (scene(catalog_device(SLM, {"kind": "UNIFORM", "content": "LEVELS", "value": "3"}), wavelength_nm=633.0), {},
         "MODULATOR_PATTERN_CONTENT_UNSUPPORTED"),  # (no phase response at 633 nm)
        (scene(catalog_device(SLM, {"kind": "UNIFORM", "content": "LEVELS", "value": "256"})), {}, "MODULATOR_PATTERN_INVALID"),
        (scene(catalog_device(SLM, file_pattern("LEVELS", "l.npy", levels))), {}, "MODULATOR_PATTERN_MISSING"),
        (scene(catalog_device(SLM, file_pattern("LEVELS", "l.npy", levels))), {"l.npy": levels + b" "}, "MODULATOR_PATTERN_HASH_MISMATCH"),
        (scene(catalog_device(SLM, file_pattern("LEVELS", "l.npy", npy(np.zeros((1200, 1919), dtype=np.uint16))))),
         {"l.npy": npy(np.zeros((1200, 1919), dtype=np.uint16))}, "MODULATOR_PATTERN_INVALID"),  # (shape)
        (scene(catalog_device(SLM, file_pattern("LEVELS", "l.npy", npy(np.full((1200, 1920), 300, dtype=np.uint16))))),
         {"l.npy": npy(np.full((1200, 1920), 300, dtype=np.uint16))}, "MODULATOR_PATTERN_INVALID"),  # (levels beyond 0 .. 255)
        (scene(catalog_device(SLM, file_pattern("PHASE_RAD", "l.npy", levels))), {"l.npy": levels}, "MODULATOR_PATTERN_INVALID"),  # (integers)
        (scene(catalog_device(SLM, file_pattern("PHASE_RAD", "x.npy", b"not an array"))), {"x.npy": b"not an array"}, "MODULATOR_PATTERN_INVALID"),
    ]
    for document, files, code in cases:
        with pytest.raises(LocalRunError) as caught:
            lower_project(document, MODULATOR_CATALOG.read_bytes(), pattern_files=files, pattern_dir=tmp_path)
        assert codes(caught.value) == {code}, (code, caught.value.problems)
        assert {p.location for p in caught.value.problems} == {"component M"}
    # a pattern on a component that is no modulator
    mirror = {"instance_id": "M", "optical_role": "mirror", "product": {"optical_sku": FLAT_MIRROR, "catalog_version": "2026-01-01.1"},
              "nominal_pose": POSE, "modulator_pattern": {"kind": "UNIFORM", "content": "BINARY", "value": "1"}}
    with pytest.raises(LocalRunError) as caught:
        lower_project(scene(mirror), FIXTURE_CATALOG.read_bytes())
    assert codes(caught.value) == {"MODULATOR_PATTERN_CONTENT_UNSUPPORTED"}
    assert "not a MODULATOR" in caught.value.problems[0].message


def test_a_pattern_file_beside_the_project_file_is_found(tmp_path):
    data = npy(np.ones((1080, 1920), dtype=np.uint8))
    (tmp_path / "on.npy").write_bytes(data)
    path = tmp_path / "project.json"
    path.write_text(json.dumps(scene(catalog_device(DMD, file_pattern("BINARY", "on.npy", data)))), encoding="utf-8")
    lowered = lower_project(path, MODULATOR_CATALOG.read_bytes())
    digest = hashlib.sha256(data).hexdigest()
    assert set(lowered.patterns) == {digest} and lowered.pattern_files == {"on.npy": data}
    assert lowered.patterns[digest].shape == (1080, 1920) and not lowered.patterns[digest].flags.writeable
    # the request binds the digest alone
    (surface,) = surfaces_of(lowered)
    assert surface["interaction"]["pattern"] == {"content": "binary", "uniform_value": None, "sha256": digest}


# ------------------------------------------------------------------------------------------------ run, verify, reopen


def _dmd_run_project(tmp_path: Path, array: np.ndarray) -> tuple[Path, bytes]:
    data = npy(array)
    (tmp_path / "mirrors.npy").write_bytes(data)
    path = tmp_path / "project.json"
    path.write_text(json.dumps(scene(catalog_device(DMD, file_pattern("BINARY", "mirrors.npy", data)))), encoding="utf-8")
    return path, data


def test_a_run_copies_its_pattern_lists_it_verifies_and_reruns_current(tmp_path):
    path, data = _dmd_run_project(tmp_path, np.ones((1080, 1920), dtype=np.uint8))
    out = tmp_path / "RUN"
    run = run_optical_project(path, catalog=MODULATOR_CATALOG.read_bytes(), output_dir=out)
    assert (out / "mirrors.npy").read_bytes() == data and run.pattern_files == {"mirrors.npy": data}
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    (row,) = manifest["element_models"]
    assert row["fidelity"] == "IDEAL_THIN_ELEMENT"
    (entry,) = [f for f in manifest["files"] if f["name"] == "mirrors.npy"]
    assert entry["role"] == "modulator_pattern/mirrors.npy" and entry["sha256"] == hashlib.sha256(data).hexdigest()
    assert verify_run_artifacts(out) == ()
    # every mirror on: the light is reflected and traced, at most 0.92 x 0.88 of it in the beam (the lattice diffracts it),
    # the incident power booked once where it became a bound
    (line,) = run.result.power_budget.lines
    assert line.conserved and line.sinks == {"UNMODELLED_RESPONSE": pytest.approx(0.001, rel=1e-12)}
    (arrival,) = run.result.observations[0].arrivals
    assert arrival.aoi_deg == pytest.approx(24.0, rel=1e-9)
    assert arrival.beam.power_W is None and arrival.power_upper_bound_W == pytest.approx(0.001 * 0.92 * 0.88, rel=1e-9)

    loaded = load_run(out, verify=True)
    assert loaded.describe()["element_models"] == run.summary()["element_models"] == manifest["element_models"]
    assert loaded.integrity_problems == () and set(loaded.patterns) == {hashlib.sha256(data).hexdigest()}
    assert run_freshness(path, out, catalog=MODULATOR_CATALOG.read_bytes())["freshness"] == "CURRENT"
    # reopened from the run directory, the Project finds its pattern there and reruns to the same identity
    rerun = run_optical_project(out / "project.json", catalog=MODULATOR_CATALOG.read_bytes(), output_dir=out)
    assert rerun.engine_input_hash == run.engine_input_hash and verify_run_artifacts(out) == ()
    assert run_freshness(out / "project.json", out, catalog=MODULATOR_CATALOG.read_bytes())["freshness"] == "CURRENT"

    # a changed pattern file is an inconsistent run; a changed pattern is another Project
    (out / "mirrors.npy").write_bytes(npy(np.zeros((1080, 1920), dtype=np.uint8)))
    assert any("mirrors.npy" in p for p in verify_run_artifacts(out))
    (out / "mirrors.npy").write_bytes(data)
    other = npy(np.zeros((1080, 1920), dtype=np.uint8))
    (tmp_path / "off.npy").write_bytes(other)
    changed = json.loads(path.read_text(encoding="utf-8"))
    changed["components"][1]["modulator_pattern"] = file_pattern("BINARY", "off.npy", other)
    path.write_text(json.dumps(changed), encoding="utf-8")
    assert run_freshness(path, out, catalog=MODULATOR_CATALOG.read_bytes())["freshness"] != "CURRENT"


def test_a_mixed_pattern_splits_the_run_between_the_mirror_states(tmp_path):
    """Every other column on: half the beam's power on the array goes to each mirror state (the cells of the share grid hold
    whole pixel pairs), each beam carrying at most that share x fill factor x mirror reflectance (the lattice diffracts it:
    MODULATOR_DIFFRACTION_IN_ANALYSIS); both beams reach the plane, 24 deg either side of the device normal."""
    mixed = np.ones((1080, 1920), dtype=np.uint8)
    mixed[:, ::2] = 0
    path, _ = _dmd_run_project(tmp_path, mixed)
    run = run_optical_project(path, catalog=MODULATOR_CATALOG.read_bytes())
    assert any(i.numerical_context.get("cause") == "MODULATOR_POWER_BOUNDED" and i.numerical_context.get("reason") == MODULATOR_DIFFRACTION_IN_ANALYSIS
               for i in run.result.issues)
    (line,) = run.result.power_budget.lines
    assert line.conserved and line.sinks == {"UNMODELLED_RESPONSE": pytest.approx(0.001, rel=1e-12)}
    on, off = run.result.observations[0].arrivals
    assert on.beam.power_W is None and off.beam.power_W is None
    assert on.power_upper_bound_W == pytest.approx(0.001 * 0.5 * 0.92 * 0.88, rel=1e-9) == off.power_upper_bound_W
    assert on.aoi_deg == pytest.approx(24.0, rel=1e-9) and off.aoi_deg == pytest.approx(24.0, rel=1e-9)


def test_the_command_line_runs_verifies_and_checks_with_pattern_files(tmp_path, capsys):
    path, data = _dmd_run_project(tmp_path, np.ones((1080, 1920), dtype=np.uint8))
    catalog = ["--catalog", str(MODULATOR_CATALOG)]
    out = tmp_path / "RUN"
    assert main(["project", "run", str(path), "--out-dir", str(out), "--progress", "none", *catalog]) == 0
    assert (out / "mirrors.npy").read_bytes() == data
    capsys.readouterr()
    assert main(["project", "verify", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "CONSISTENT"
    assert main(["project", "run", str(out / "project.json"), "--out-dir", str(out), "--progress", "none", *catalog]) == 0
    capsys.readouterr()
    # the Project elsewhere: its pattern found through --pattern-dir, refused without it
    moved = tmp_path / "elsewhere" / "project.json"
    moved.parent.mkdir()
    moved.write_bytes(path.read_bytes())
    assert main(["project", "check", str(moved), *catalog, "--pattern-dir", str(tmp_path)]) == 0
    capsys.readouterr()
    assert main(["project", "check", str(moved), *catalog]) == 65
    assert "MODULATOR_PATTERN_MISSING" in capsys.readouterr().out
    assert main(["project", "run", str(moved), "--progress", "none", *catalog]) == 65
    capsys.readouterr()
    (out / "mirrors.npy").write_bytes(data[:-1] + b"\x00")
    assert main(["project", "verify", str(out)]) == 66


def test_the_json_api_takes_pattern_files_and_its_run_files_verify():
    data = npy(np.ones((1080, 1920), dtype=np.uint8))
    document = native_project("modulator.dmd_tilt", DMD_PARAMETERS, file_pattern("BINARY", "on.npy", data))
    from os_optics.local import EvaluationSession

    session = EvaluationSession()
    checked = json_api.check_project(document, {"on.npy": data}, session=session)
    changed = json_api.run_project(document, pattern_files={"on.npy": data[:-1]}, session=session)
    assert changed["lowering"] == {"reused": False, "reason": "PATTERN_CHANGED"}
    assert changed["error"]["problems"][0]["code"] == "MODULATOR_PATTERN_HASH_MISMATCH"
    assert checked["ok"] is True
    refused = json_api.check_project(document)
    assert refused["ok"] is False and refused["error"]["problems"][0]["code"] == "MODULATOR_PATTERN_MISSING"
    reply = json_api.run_project(document, pattern_files={"on.npy": data})
    assert reply["ok"] is True
    files = reply["files"]
    assert files["on.npy"] == data and verify_run_files(files) == ()
    assert json_api.run_freshness(document, files)["freshness"] == "CURRENT"
    bad = json_api.call_method("check_project", {"document": document}, file_map={"on.npy": data[:-1]})
    assert bad[0]["ok"] is False and bad[0]["error"]["problems"][0]["code"] == "MODULATOR_PATTERN_HASH_MISMATCH"


# ------------------------------------------------------------------------------------------------ edits and the view


def test_switching_the_product_keeps_the_pattern_and_a_pattern_on_a_non_modulator_is_refused():
    pattern = {"kind": "UNIFORM", "content": "LEVELS", "value": "5"}
    document = scene(catalog_device(SLM, pattern))
    switched = apply_project_ops(document, [{"op": "set_component_product", "instance_id": "M", "optical_sku": DMD,
                                             "catalog_version": CATALOG_VERSION}])
    (device,) = [c for c in switched["components"] if c["instance_id"] == "M"]
    assert device["product"]["optical_sku"] == DMD and device["modulator_pattern"] == pattern
    # the DMD does not show drive levels: the kept pattern is refused until it is changed
    with pytest.raises(LocalRunError) as caught:
        lower_project(switched, MODULATOR_CATALOG.read_bytes())
    assert codes(caught.value) == {"MODULATOR_PATTERN_CONTENT_UNSUPPORTED"}
    device["modulator_pattern"] = {"kind": "UNIFORM", "content": "BINARY", "value": "1"}
    assert surfaces_of(lower_project(switched, MODULATOR_CATALOG.read_bytes()))[0]["interaction"]["mechanism"] == "dmd_binary_tilt"


def _glb_json(glb: bytes) -> dict:
    assert glb[:4] == b"glTF"
    length, kind = struct.unpack_from("<II", glb, 12)
    assert kind == 0x4E4F534A  # JSON chunk
    return json.loads(glb[20:20 + length])


def test_the_run_scene_and_glb_draw_the_modulator(tmp_path):
    path, _ = _dmd_run_project(tmp_path, np.ones((1080, 1920), dtype=np.uint8))
    out = tmp_path / "RUN"
    run_optical_project(path, catalog=MODULATOR_CATALOG.read_bytes(), output_dir=out)
    view = json.loads((out / "optical_scene.json").read_text(encoding="utf-8"))
    text = json.dumps(view)
    assert "MODULATOR" in text and "modulator" in text
    gltf = _glb_json((out / "optical_scene.glb").read_bytes())
    assert gltf["meshes"] and any("M" in (node.get("name") or "") for node in gltf["nodes"])


def test_a_network_through_a_modulator_is_refused():
    """The device sets a phase or a direction pixel by pixel across the beam: no mode coefficient of a network."""
    document = native_project("modulator.dmd_tilt", DMD_PARAMETERS, {"kind": "UNIFORM", "content": "BINARY", "value": "1"})
    answered = json_api.linear_optical_network(document)
    assert answered["ok"] is False
    assert "PHASE_UNDEFINED_MODULATOR" in {p["code"] for p in answered["error"]["problems"]}


def test_a_configuration_evaluation_reads_its_patterns_beside_the_project_file(tmp_path):
    """Evaluating one configuration of a Project given as a file path still finds the FILE patterns beside that file (the
    configured Project is a document of its own) -- through Python and the JSON API with the Project path's directory."""

    from os_optics.local import EvaluationSession, evaluate_project

    path, data = _dmd_run_project(tmp_path, np.ones((1080, 1920), dtype=np.uint8))
    document = json.loads(path.read_text(encoding="utf-8"))
    document["configurations"] = [{"configuration_id": "far", "observation_poses": [
        {"observation_id": "OUT", "pose": {"position_mm": [0.0, 0.0, 160.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}}]}]
    path.write_text(json.dumps(document), encoding="utf-8")
    evaluation = evaluate_project(path, ("complete",), catalog=MODULATOR_CATALOG.read_bytes(), configuration_id="far")
    assert evaluation.configuration_id == "far"
    assert evaluation.lowered.pattern_files == {"mirrors.npy": data}
    session_evaluation = EvaluationSession(catalog=MODULATOR_CATALOG.read_bytes()).evaluate(path, ("complete",), configuration_id="far")
    assert session_evaluation.lowered.pattern_files == {"mirrors.npy": data}
    reply = json_api.evaluate_project(document, ["complete"], None, None, None, "far", catalog=MODULATOR_CATALOG.read_bytes(),
                                      pattern_dir=str(tmp_path))
    assert reply["ok"] and reply["identity"]["configuration_id"] == "far"
