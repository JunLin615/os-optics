"""A composition must replay before accessing display-only assets, including its extension identities."""

from copy import deepcopy
import json

import numpy as np
import pytest

from test_assembly_catalog_cli import ok
from test_assembly_catalog_sync import publication as publication
from test_component_micro import inputs as inputs
from test_composition_support import package as package, request, sha
from test_composition_target import _planner, _proposal
from test_mechanical_store_sync import _cli
from test_plan_cli import run
from test_viewer_display_geometry import Assets, _binding, _entry, _glb, _part

from os_optics._vendor.shared_contracts.assembly_preview import AppearanceV1, parse_glb
from os_optics.assembly_plan.component_trials import encode
from os_optics.catalog import display_geometry
from os_optics.viewer.assembly import _package_surfaces
from os_optics.viewer.composition_display import _fit_hardware
from os_optics.viewer.model import ViewMesh, quat_matrix


def test_optional_package_normals_do_not_break_fallback_geometry():
    _, data = _glb("mount", AppearanceV1(base_color_rgb=(.2, .2, .2), finish="METAL"))
    doc, binary = parse_glb(data)
    rotation = np.diag([1., -1., -1.])
    (positions, triangles, normals, finish), = _package_surfaces(doc, binary, rotation)
    assert finish == "metal"
    np.testing.assert_allclose(normals[0], [0., 0., 1.])
    primitive = doc["meshes"][0]["primitives"][0]
    doc["materials"][primitive["material"]]["name"] = "unrecognized"
    for ref in [None, -1, 10_000, primitive["indices"]]:
        primitive["attributes"]["NORMAL"] = ref
        (xyz, faces, normals, finish), = _package_surfaces(doc, binary, rotation)
        assert normals is None and finish is None
        np.testing.assert_array_equal(xyz, positions)
        np.testing.assert_array_equal(faces, triangles)


def test_composed_scene_uses_real_optic_and_pinned_hardware(tmp_path, package):
    planner = _planner(tmp_path, package)
    saved = planner.solve(_proposal(planner))
    baseline = deepcopy(saved)
    row = next(p for p in saved["design_bom"]["parts"] if p["id"] == "extra.holder")
    bound = _binding(planner.native[0])
    sku = row["sku"]
    ref, binary = _glb(sku, AppearanceV1(base_color_rgb=(.1, .2, .5), finish="METAL"))
    style = dict(glb_sha256=ref["sha256"], primitive_index=0, base_color_rgba=(.25, .32, .44, 1.),
                 metallic=.8, roughness=.37, basis="preview_estimate")
    assets = Assets(bound, [_entry(sku, ref)], {ref["sha256"]: binary}, styles=[style])
    scene = planner.scene(saved, display=assets)
    assert assets.reads == [ref["sha256"]]
    assert scene.identity["display_geometry"]["index_sha256"] == assets.index_sha256
    holder = _part(scene, row["id"])
    assert holder.facts["display_source"] == "GLB"
    mesh, = holder.meshes
    assert mesh.rgb == (.25, .32, .44) and mesh.metallic == .8 and mesh.roughness == .37
    pose = row["pose"]
    expected = np.array([0., 0., -1.]) @ quat_matrix(pose["quaternion_wxyz"]).T
    np.testing.assert_allclose(mesh.normals[0], expected)
    local = (mesh.positions - pose["position_mm"]) @ quat_matrix(pose["quaternion_wxyz"])
    np.testing.assert_allclose(local.max(axis=0), [2, 4, 120])
    glass = _part(scene, saved["groups"]["extra"]["target"])
    assert glass.part_class == "OPTIC" and glass.meshes[0].transmission > 0
    assert all(m.marker_id not in ("L", "cmp-1") for m in scene.markers)
    assert _part(scene, "extra.fork").facts["category"] == "FORK_CLAMP"
    assert _part(scene, "extra.mount").facts["display_source"] == "CATALOG_PRIMITIVES"
    assert _part(scene, "extra.mount").facts["display_fallback"]
    # A wrong mechanical release must not even reach the blob reader.
    stale = Assets((bound[0], "a" * 64), [_entry(sku, ref)], {ref["sha256"]: binary})
    missing = _part(planner.scene(saved, display=stale), row["id"])
    assert not stale.reads and "binding" in missing.facts["display_fallback"]
    assert missing.facts["display_source"] == "CATALOG_PRIMITIVES"
    assets.data[ref["sha256"]] = b"bad"
    missing = _part(planner.scene(saved, display=assets), row["id"])
    assert missing.facts["display_source"] == "CATALOG_PRIMITIVES"
    assert "differ" in missing.facts["display_fallback"]
    assert baseline == saved == planner.reopen(saved)


@pytest.mark.parametrize("pin", ["missing", "child", "parent"])
def test_only_added_parts_require_the_complete_assembly_digest(tmp_path, package, pin):
    planner = _planner(tmp_path, package)
    saved = planner.solve(_proposal(planner))
    by_id = {p["id"]: p["sku"] for p in saved["design_bom"]["parts"]}
    holder, mount = by_id["extra.holder"], by_id["extra.mount"]
    appearance = AppearanceV1(base_color_rgb=(.1, .2, .5), finish="METAL")
    base, original = _glb(holder, appearance)
    extra, added = _glb(mount, appearance, size=(5., 10., 20.))
    parts = sorted([_entry(holder, base), _entry(mount, extra)], key=lambda p: p["opensci_sku"])
    parent = saved["bindings"]["library_sha256"]
    child = planner.trials[mount].candidates()["bindings"]["library_sha256"]
    assert child != parent
    digest = {"missing": None, "child": child, "parent": parent}[pin]
    assets = Assets(_binding(planner.native[0]), parts, {base["sha256"]: original, extra["sha256"]: added},
                    assembly_sha256=digest)
    scene = planner.scene(saved, display=assets)
    assert _part(scene, "extra.holder").facts["display_source"] == "GLB"
    if pin == "parent":
        # The intentionally simple box can be read but cannot represent the replacement retaining ring.
        assert extra["sha256"] in assets.reads
    else:
        assert assets.reads == [base["sha256"]]
        assert "assembly" in _part(scene, "extra.mount").facts["display_fallback"]


def test_cli_replays_before_fetch_and_separates_export(publication, tmp_path, monkeypatch):
    publication.install()
    path, snapshot = tmp_path / "request.json", tmp_path / "saved.json"
    path.write_bytes(encode(request()))
    saved = ok("assembly", "plan", "compose", "solve", "--request", path, "--out", snapshot)
    before = snapshot.read_bytes()
    opened = []

    def capture(**kwargs):
        opened.append(kwargs)

    monkeypatch.setattr(display_geometry, "open_display_catalog", capture)
    monkeypatch.setenv(display_geometry.ENV_DISPLAY_TRIAL_TOKEN, "x" * 40)
    args = ("view", "--composition", str(snapshot), "--fetch-display")
    ok(*args, "--write-html", tmp_path / "board.html")
    ok(*args, "--snapshot", tmp_path / "shots", "--views", "top", "--size", "380x300")
    assert [r["usage"] for r in opened] == ["export", "internal_trial"]
    assert all(r["fetch"] and r["mechanical_sha256"] == sha(publication.mechanical) for r in opened)
    assert snapshot.read_bytes() == before
    assert run(*args, "--revision", "1", mechanical=())[0] == 64
    assert run(*args, "--no-checks", mechanical=())[0] == 64
    saved["design_bom"]["parts"][0]["sku"] = "OS-MECH-UNREVIEWED"
    snapshot.write_text(json.dumps(saved))
    code, result = _cli(*args, "--write-html", str(tmp_path / "bad.html"))
    assert code == 65 and result["error"]["message"] == "STALE_OR_INCONSISTENT_COMPOSITION"
    assert len(opened) == 2 and not (tmp_path / "bad.html").exists()


def _mesh(points):
    return ViewMesh(np.array(points, dtype=float), np.array([[0, 1, 2]]), (.2, .2, .2), 1., "body")


def test_ring_and_stud_adaptation_is_local_and_conservative():
    mount = dict(centre_height_mm=12, lens_seat=dict(ring_thickness_mm=2, ring_bore_mm=8, trial_diameter_mm=10))
    part = dict(role="OPTIC_MOUNT")
    fit = dict(ring=dict(source="supplied"), seat=dict(ring_face_x_mm=-.75, ring_outer_x_mm=-2.75))
    ring = _mesh([[0, 4, 12], [0, -4, 12], [-2, 0, 17], [-2, 0, 7]])
    body = _mesh([[0, 0, 0], [1, 0, 0], [0, 0, 12]])
    placed, changes = _fit_hardware((ring, body), part, mount, fit)
    assert placed[1] is body and placed[0].positions[:, 0].max() == -.75
    assert changes["display_ring_shift_mm"] == -.75 and ring.positions[:, 0].max() == 0
    for bad in [(body,), (body, ring, ring)]:
        assert not _fit_hardware(bad, part, mount, fit)[0]
    assert not _fit_hardware((body, ring), part, mount, dict(fit, ring={"source": "replacement"}))[0]
    post = dict(top_thread="M4", top_stud_removable=True, length_mm=12)
    stud = _mesh([(0, 2, 10), (2, 0, 10), (0, -2, 17)])
    group = dict(stud=dict(length_mm=6, post_insert_mm=3, post_thread="M4", mount_thread="M4"))
    placed, changes = _fit_hardware((stud, body), dict(role="POST"), post, group)
    assert placed[0] is body and changes["display_stud"] == "preview_estimate"
    assert placed[1].positions[:, 2].max() == pytest.approx(15)
    assert stud.positions[:, 2].max() == 17
    assert not _fit_hardware((stud,), dict(role="POST"), post, group)[0]
