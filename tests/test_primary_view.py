"""Primary previews omit sampled emission without changing complete run files."""

import json
from pathlib import Path

from os_optics.local import EvaluationSession, json_api
from os_optics.optical_view import parse_glb, scene_glb_bytes


def design(name):
    return json.loads((Path(__file__).parents[1] / "benchmarks" / "evaluation" / name / "project.json").read_bytes())


def test_primary_preview_matches_beams_and_footprints_without_plane_readings():
    project = design("branching")
    session = EvaluationSession()
    ev = session.evaluate(project, outputs=("primary_view",))
    assert ev.scope.executed == ("scene", "beam_trace", "ray_paths", "primary_view")
    preview = ev.primary_view
    assert preview.beam_scope == "PRIMARY_ONLY" and preview.beam_paths
    assert any(o.footprints for o in preview.observation_planes)
    run = ev.run()
    assert run.optical_view.beam_scope is None and "beam_scope" not in run.optical_view.payload()
    assert run.optical_view.beam_paths == preview.beam_paths
    assert run.optical_view.observation_planes == preview.observation_planes
    assert scene_glb_bytes(run.optical_view) == json_api.run_project(project)["files"]["optical_scene.glb"]


def test_primary_preview_does_not_trace_emitter_or_reuse_sampled_paths():
    project = design("emitter")
    session = EvaluationSession()
    ev = session.evaluate(project, outputs=("primary_view",), exclude=("secondary_rays",))
    assert not ev.primary_view.beam_paths
    both = session.evaluate(project, outputs=("view", "primary_view"))
    assert both.optical_view.beam_paths and not both.primary_view.beam_paths
    assert not any(o.footprints for o in both.primary_view.observation_planes)


def test_display_tolerance_and_primary_scope_are_in_glb():
    scene = json_api.evaluate_project(design("double_gauss"), outputs=["primary_view"])["primary_optical_scene"]
    assert scene["beam_scope"] == "PRIMARY_ONLY"
    sizes = []
    for display, tolerance in ((False, 0.002), (True, 0.02)):
        data = json_api.optical_scene_glb(scene, display=display)["files"]["optical_scene.glb"]
        sizes.append(len(data))
        gltf, _ = parse_glb(data)
        extras = [node.get("extras", {}) for node in gltf["nodes"]]
        root = next(e for e in extras if "mesh_chord_tolerance_mm" in e)
        assert root["mesh_chord_tolerance_mm"] == tolerance and root["beam_scope"] == "PRIMARY_ONLY"
        assert {e["chord_tolerance_mm"] for e in extras if "chord_tolerance_mm" in e} == {tolerance}
    assert sizes[1] < sizes[0]


def test_cli_output_files_do_not_add_the_secondary_trace(tmp_path, capsys):
    from os_optics.cli import main

    path, scene = tmp_path / "project.json", tmp_path / "scene.json"
    path.write_text(json.dumps(design("branching")), encoding="utf-8")
    assert main(["project", "evaluate", str(path), "--outputs", "primary_view", "--exclude", "secondary_rays",
                 "--scene-out", str(scene)]) == 0
    reply = json.loads(capsys.readouterr().out)
    assert "secondary_rays" not in reply["evaluation"]["executed"]
    assert json.loads(scene.read_bytes())["beam_scope"] == "PRIMARY_ONLY"
