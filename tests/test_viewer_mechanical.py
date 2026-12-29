"""An optical run plus independently measured mechanical findings in the same frame."""

from __future__ import annotations

import base64
import json
from dataclasses import replace

import numpy as np
import pytest

from local_helpers import element, plane, project, source
from os_optics.local import run_optical_project
from os_optics.viewer import load_view, render_snapshots, scene_summary, view_document, with_mechanics
from os_optics.viewer.model import ViewBeam, ViewMarker, ViewMesh, ViewPart
from os_optics.viewer.page import standalone_html


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    directory = tmp_path_factory.mktemp("run")
    doc = project([source(), element("L1", "lens", "OS-OPT-TEST-LENS-PCX-F100")], [plane("P", (100.0, 0.0, 0.0))])
    run_optical_project(doc, output_dir=directory)
    return load_view(directory)


@pytest.fixture
def evidence(scene):
    return {"scene_content_hash": scene.identity["scene_content_hash"], "export_authorized": True, "pose_id": "p2"}


@pytest.fixture
def part():
    mesh = ViewMesh(np.array([[5., 0., 1.], [5., 0., 35.], [5., 5., 1.]]), np.array([[0, 1, 2]]),
                    (.9, .45, .1), 1., "mechanical")
    return ViewPart("mech/ring", "MECHANICAL", "Retainer", "R", (mesh,),
                    facts={"mechanical": {"instance": "ring"}, "highlighted": True})


def test_overlay_retains_run_and_registration(scene, evidence, part, tmp_path):
    original = view_document(scene)
    start = np.array([5., 0., 1.])
    facts = {"mechanical": {"path": "edge", "segment": 0, "thickness_mm": 1.3456789}}
    marker = ViewMarker("entry", "MECHANICAL", "Clip", start, facts)
    path = ViewBeam("sample", (.1, .6, .6), 532., (("MECH_PATH", np.array([start, [1000., 0., 1.]])),), facts=facts)
    clip = ViewBeam("clip", (.9, .05, .2), None, (("MECH_CLIP", np.array([start, [6.3456789, 0., 1.]])),), facts=facts)
    joined = with_mechanics(scene, evidence=evidence, parts=[part], beams=[path, clip], markers=[marker])
    clear = with_mechanics(scene, evidence=evidence, parts=[part], beams=[path])

    # Reusing mutable buffers and evidence in a later iteration cannot change the existing display.
    part.meshes[0].positions[:] = 0
    facts["mechanical"].clear()
    evidence.clear()
    assert original == view_document(scene)
    assert joined.source_scene is scene.source_scene
    doc = view_document(joined)
    assert doc["parts"][:-1] == original["parts"]
    assert doc["beams"][:-2] == original["beams"]
    assert doc["camera_frame"] == original["camera_frame"]
    assert doc["bounds"]["max_mm"][0] == 1000 and doc["focus_bounds"]["max_mm"][0] < 1000
    assert doc["focus_bounds"]["max_mm"][2] == 35
    assert doc["identity"]["mechanical"]["pose_id"] == "p2"
    assert doc["parts"][-1]["finding_outline"]
    mesh = doc["parts"][-1]["meshes"][0]
    assert np.frombuffer(base64.b64decode(mesh["positions"]), "<f4").reshape(-1, 3)[1].tolist() == [5., 0., 35.]
    assert np.frombuffer(base64.b64decode(mesh["indices"]), "<u4").tolist() == [0, 1, 2]
    assert b"mech/ring" in standalone_html(doc)
    assert scene_summary(joined)["parts_by_class"]["MECHANICAL"][0]["mechanical"]["instance"] == "ring"
    assert scene_summary(joined)["markers"][0]["mechanical"]["thickness_mm"] == 1.3456789

    scales = []
    for name, view, label in (("before", joined, "Material crossing"), ("after", clear, "No crossing shown")):
        files = render_snapshots(view, tmp_path / name, views=("iso",), width=620, height=400)
        info = json.loads(files["summary"].read_text(encoding="utf-8"))["snapshots"]["iso.png"]
        assert label in {item["label"] for item in info["legend"]}
        assert "display only" in files["legend"].read_text(encoding="utf-8")
        scales.append(info["pixels_per_mm"])
    assert scales[0] == scales[1]


@pytest.mark.parametrize("change", [
    {"scene_content_hash": "another run"}, {"export_authorized": False}, {"export_authorized": 1}, {"x": np.nan},
])
def test_refuse_stale_or_unauthorized_evidence(scene, evidence, change):
    with pytest.raises(ValueError):
        with_mechanics(scene, evidence=evidence | change)


@pytest.mark.parametrize("change", [
    {"positions": np.full((3, 3), np.inf)}, {"positions": np.full((3, 3), 1e50)}, {"triangles": np.array([[0, 1, 2.5]])},
    {"triangles": np.array([[0, 1, -1]])}, {"triangles": np.array([[0, 1, 3]])}, {"triangles": np.array([[0, 1, 0]])},
    {"preview_ranges": ((1, "#123456", 0., 0.),)}, {"transmission": 1.}, {"surface_id": "L1/s1"}, {"member_id": "L1"},
])
def test_display_mesh_validation(scene, evidence, part, change):
    with pytest.raises(ValueError):
        with_mechanics(scene, evidence=evidence, parts=[replace(part, meshes=(replace(part.meshes[0], **change),))])


def test_prevent_overlay_confusion(scene, evidence, part):
    with pytest.raises(ValueError, match="duplicate"):
        with_mechanics(scene, evidence=evidence, parts=[replace(part, part_id="L1")])
    with pytest.raises(ValueError, match="mechanical facts"):
        with_mechanics(scene, evidence=evidence, parts=[replace(part, facts={**part.facts, "id": "L1"})])
    with pytest.raises(ValueError, match="MECH_PATH"):
        with_mechanics(scene, evidence=evidence, beams=[scene.beams[0]])
    with pytest.raises(ValueError, match="PROJECT_DESIGN_FRAME"):
        with_mechanics(replace(scene, frame="ASSEMBLY_WORLD"), evidence=evidence)
    with pytest.raises(ValueError, match="unmodified"):
        with_mechanics(with_mechanics(scene, evidence=evidence, parts=[part]), evidence=evidence)
