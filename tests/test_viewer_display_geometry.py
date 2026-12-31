"""Synthetic static assets through the plan and verified package entry points."""

from __future__ import annotations

import json
import struct
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest

import mechanical_fixture as mech
import plan_projection_fixture as fx
from os_optics._vendor.shared_contracts.assembly_preview import parse_glb
from os_optics._vendor.shared_contracts.display_geometry import DISPLAY_GLB_GENERATOR, DisplayGeometryCatalogV2
from os_optics.assembly_plan.glb import Primitive, part_glb_bytes, tessellate
from os_optics.assembly_plan.mechanical.model import VisualPrimitiveV1, canonical_visual
from os_optics.assembly_plan.projection import project_plan
from os_optics.viewer import assembly_view_scene, package_view_scene, plan_view_scene, render_snapshots
from os_optics.viewer.model import ViewMesh
from os_optics.viewer.palette import HIGHLIGHT_RGB
from test_plan_fork_clamp import catalog as fork_catalog
from test_plan_fork_clamp import derive as derive_fork


class Assets:
    def __init__(self, binding, parts, data, *, usage="customer_cache", styles=(), assembly_sha256=None):
        self.mechanical_version, self.mechanical_sha256 = binding
        self.usage = usage
        self.reason = "cached display index"
        self.index_sha256 = sha256(self.mechanical_sha256.encode()).hexdigest()
        self.catalog = DisplayGeometryCatalogV2.model_validate({
            "schema": "opensci.display_geometry.catalog", "schema_version": "2.0", "usage": usage,
            "mechanical_version": self.mechanical_version, "mechanical_sha256": self.mechanical_sha256,
            "parts": parts, "styles": styles, "assembly_sha256": assembly_sha256,
        })
        self.data = data
        self.reads = []

    def read(self, ref):
        self.reads.append(ref.sha256)
        try:
            return self.data[ref.sha256]
        except KeyError:
            raise OSError("missing synthetic asset") from None


def _binding(revision):
    source = revision.bindings.mechanical[0]
    return source.mechanical_version, source.sha256


def _part(scene, part_id):
    return next(p for p in scene.parts if p.part_id == part_id)


def _glb(sku, appearance, *, damage=None, lod=0, cacheable=True, size=(2., 4., 120.)):
    mesh = tessellate((Primitive("BOX", "METAL", min_mm=(0., 0., 0.), max_mm=size),))
    data = part_glb_bytes("display", mesh, appearance, generator=DISPLAY_GLB_GENERATOR)
    if damage:
        doc, raw = parse_glb(data)
        binary = bytearray(raw)
        if damage == "nan":
            struct.pack_into("<f", binary, 0, float("nan"))
        elif damage == "bounds":
            struct.pack_into("<f", binary, 0, -0.05)
        elif damage == "index":
            struct.pack_into("<I", binary, doc["bufferViews"][2]["byteOffset"], 300)
        elif damage == "range":
            doc["bufferViews"][0]["byteLength"] -= 1
        elif damage == "count":
            doc["accessors"][2]["count"] -= 3
        payload = json.dumps(doc).encode()
        payload += b" " * (-len(payload) % 4)
        data = (struct.pack("<4sIIII", b"glTF", 2, 28 + len(payload) + len(binary), len(payload), 0x4E4F534A)
                + payload + struct.pack("<II", len(binary), 0x004E4942) + binary)
    ref = dict(opensci_sku=sku, lod=lod, sha256=sha256(data).hexdigest(), size_bytes=len(data), fidelity="F2_VENDOR_VISUAL",
               cacheable=cacheable, bounds_min_mm=mesh.bounds_min_mm, bounds_max_mm=mesh.bounds_max_mm,
               triangle_count=mesh.triangle_count, deviation_mm=0.)
    return ref, data


def _entry(sku, *refs, cad=None):
    return dict(opensci_sku=sku, bodies=[dict(body_key="base", assets=refs)] if refs else [], cad=cad)


@pytest.fixture
def assembly():
    revision = fx.revision()
    context = fx.context(revision)
    return revision, context, project_plan(revision, context).package


def test_glb_replaces_the_body_and_preserves_scene_state(tmp_path, assembly):
    revision, context, package = assembly
    post = next(p for p in package.scene.parts if p.part_ref == "pst-1")
    sku = post.identity.opensci_sku
    ref, data = _glb(sku, post.appearance)
    style = dict(glb_sha256=ref["sha256"], primitive_index=0, base_color_rgba=(0.2, 0.3, 0.4, 0.8),
                 metallic=0.3, roughness=0.6, basis="preview_estimate")
    assets = Assets(_binding(revision), [_entry(sku, ref)], {ref["sha256"]: data}, styles=[style])
    baseline = plan_view_scene(revision, context)
    scene = plan_view_scene(revision, context, display=assets)
    part = _part(scene, post.part_ref)
    assert assets.reads == [ref["sha256"]]
    assert part.part_id == post.part_ref and part.facts["design_bom_line"] == _part(baseline, post.part_ref).facts["design_bom_line"]
    assert part.facts["display_source"] == "GLB" and part.facts["display_fidelity"] == "F2_VENDOR_VISUAL"
    assert part.facts["display_sha256"] == ref["sha256"]
    assert _part(scene, "mnt-1").facts["display_source"] == "package"
    assert "missing" in _part(scene, "mnt-1").facts["display_fallback"]
    assert {k: v for k, v in scene.identity.items() if k != "display_geometry"} == baseline.identity
    assert scene.identity["display_geometry"] == {
        "mechanical_version": _binding(revision)[0], "mechanical_sha256": _binding(revision)[1],
        "index_sha256": assets.index_sha256, "source": "cache",
    }
    assert len(part.meshes) == 1 and len(part.meshes[0].triangles) == ref["triangle_count"]
    assert part.meshes[0].metallic == 0.3 and part.meshes[0].roughness == 0.6
    np.testing.assert_allclose(part.meshes[0].normals[0], [0, 0, -1])
    assert scene.bounds_max[2] > baseline.bounds_max[2]

    focused = plan_view_scene(revision, context, display=assets, focus_items=(post.part_ref,))
    np.testing.assert_array_equal(focused.focus_max, _part(focused, post.part_ref).bounds[1])
    assert _part(focused, post.part_ref).meshes[0].rgb == HIGHLIGHT_RGB
    paths = render_snapshots(focused, tmp_path, views=["iso"], width=280, height=240)
    assert ref["sha256"] in paths["summary"].read_text(encoding="utf-8")
    assert "Display GLB" in paths["legend"].read_text(encoding="utf-8")


@pytest.mark.parametrize("damage", ["nan", "bounds", "index", "range", "count", "hash"])
def test_bad_glb_tries_next_lod(assembly, damage):
    revision, _, package = assembly
    post = next(p for p in package.scene.parts if p.part_ref == "pst-1")
    sku = post.identity.opensci_sku
    fine, data = _glb(sku, post.appearance, damage=damage)
    coarse, good = _glb(sku, post.appearance, lod=1)
    if damage == "hash":
        fine.update(sha256="a" * 64)
    assets = Assets(_binding(revision), [_entry(sku, fine, coarse)], {fine["sha256"]: data, coarse["sha256"]: good})
    part = _part(package_view_scene(package, display=assets, mechanical_binding=_binding(revision)), post.part_ref)
    assert assets.reads == [fine["sha256"], coarse["sha256"]]
    assert part.facts["display_lod"] == 1 and "GLB LOD 0" in part.facts["display_fallback"]


def test_requires_independent_binding_and_falls_back_per_part(assembly):
    revision, context, package = assembly
    post = next(p for p in package.scene.parts if p.part_ref == "pst-1")
    sku = post.identity.opensci_sku
    ref, data = _glb(sku, post.appearance)
    version, digest = _binding(revision)
    assets = Assets((version, digest), [_entry(sku, ref)], {ref["sha256"]: data})
    actual = context.mechanical.opensci
    modified_contexts = [
        replace(context, mechanical=type(context.mechanical)((replace(actual, sha256="b" * 64),))),
        replace(context, mechanical=type(context.mechanical)((
            replace(actual, document=actual.document.model_copy(update={"mechanical_version": "m1." + "b" * 12})),
        ))),
    ]
    scenes = [assembly_view_scene(package, display=assets),
              assembly_view_scene(package, display=assets, mechanical_binding=(version, "b" * 64))]
    scenes.extend(plan_view_scene(revision, wrong, display=assets) for wrong in modified_contexts)
    assert not assets.reads
    assert all(_part(scene, post.part_ref).facts["display_source"] == "package" for scene in scenes)
    assert all("binding" in _part(scene, post.part_ref).facts["display_fallback"] for scene in scenes)
    assets.data.clear()
    part = _part(plan_view_scene(revision, context, display=assets), post.part_ref)
    assert part.facts["display_source"] == "package" and "read" in part.facts["display_fallback"]


@pytest.mark.parametrize(("fmt", "fidelity"), [
    ("STEP", None), ("STEP", "F1_PARAMETRIC"), ("IGS", None),
])
def test_cad_selection_and_glb_fallback(assembly, monkeypatch, fmt, fidelity):
    from os_optics.viewer import model_loader

    revision, context, package = assembly
    post = next(p for p in package.scene.parts if p.part_ref == "pst-1")
    sku = post.identity.opensci_sku
    cad_data = b"synthetic CAD reader input"
    cad = dict(opensci_sku=sku, format=fmt, sha256=sha256(cad_data).hexdigest(), unit="mm",
               size_bytes=len(cad_data), cacheable=False, groups=[],
               frame=dict(origin_mm=(0., 0., 0.), x=(1., 0., 0.), y=(0., 1., 0.), z=(0., 0., 1.)))
    glb, data = _glb(sku, post.appearance, cacheable=False)
    if fidelity is not None:
        cad["fidelity"] = fidelity
    assets = Assets(_binding(revision), [_entry(sku, glb, cad=cad)], {cad["sha256"]: cad_data, glb["sha256"]: data},
                    usage="internal_trial")
    local = ViewMesh(np.array([[0., 0., 0.], [1., 0., 0.], [0., 0., 1.]]), np.array([[0, 1, 2]]),
                     (0.2, 0.4, 0.6), 1., "synthetic", normals=np.tile([0., -1., 0.], (3, 1)))
    monkeypatch.setattr(model_loader, "load_cad", lambda data, ref: (local,))
    part = _part(plan_view_scene(revision, context, display=assets), post.part_ref)
    assert assets.reads == [cad["sha256"]]
    assert part.facts["display_source"] == fmt
    assert part.facts["display_fidelity"] == (fidelity or "F2_VENDOR_VISUAL")
    np.testing.assert_allclose(part.meshes[0].positions - post.pose_in_world.position_mm, local.positions)
    monkeypatch.undo()
    monkeypatch.delenv("OPENSCI_CAD_PYTHON", raising=False)
    part = _part(plan_view_scene(revision, context, display=assets), post.part_ref)
    assert part.facts["display_source"] == "GLB" and fmt in part.facts["display_fallback"]


@pytest.mark.parametrize("pbr", ["complete", "empty", "absent"])
def test_replaced_fork_retains_only_its_screw_head_at_the_solved_hole(tmp_path, monkeypatch, pbr):
    from os_optics.viewer import assembly as assembly_module

    def package_glb(data):
        doc, binary = parse_glb(data)
        for material in doc.get("materials", ()):
            if material.get("name") == "metal" and pbr == "absent":
                material.pop("pbrMetallicRoughness", None)
            if material.get("name") == "metal" and pbr == "empty":
                material["pbrMetallicRoughness"] = {}
        return doc, binary

    monkeypatch.setattr(assembly_module, "parse_glb", package_glb)
    doc = fork_catalog()
    fork = next(identity for identity in doc["identities"] if identity["kind"] == "FORK_CLAMP")
    fork["visual"].append(mech._cyl((30., 0., 6.), "z", 4., 4., finish="METAL"))
    fork["visual"] = [p.payload() for p in canonical_visual(VisualPrimitiveV1.model_validate(p) for p in fork["visual"])]
    plan = derive_fork(tmp_path, doc)
    revision = plan.head
    context = plan.context()
    package = project_plan(revision, context).package
    fork_item = next(item for item in revision.items if item.role.value == "FORK_CLAMP")
    fork_part = next(p for p in package.scene.parts if p.part_ref == fork_item.item_id)
    ref, data = _glb(fork_part.identity.opensci_sku, fork_part.appearance)
    assets = Assets(_binding(revision), [_entry(fork_part.identity.opensci_sku, ref)], {ref["sha256"]: data})
    view = plan_view_scene(revision, context, display=assets, focus_items=[fork_item.item_id])
    part = _part(view, fork_item.item_id)
    assert part.facts["display_package_marker"] == "screw_head"
    body, marker = part.meshes
    assert len(body.triangles) == ref["triangle_count"] and marker.material == "metal"
    assert body.rgb == marker.rgb == HIGHLIGHT_RGB
    mesh_lo, mesh_hi = marker.positions.min(axis=0), marker.positions.max(axis=0)
    hole = fork_item.placement.fixation.board_holes[0]
    grid = package.scene.breadboard.hole_grid
    np.testing.assert_allclose((mesh_lo + mesh_hi)[:2] / 2, np.array(grid.origin_xy_mm) + np.array(hole) * grid.pitch_mm)


def test_shared_asset_is_decoded_once_and_each_part_keeps_its_pose(assembly):
    revision, _, package = assembly
    mount, post = [next(p for p in package.scene.parts if p.part_ref == ref) for ref in ("mnt-1", "pst-1")]
    ref, data = _glb(post.identity.opensci_sku, post.appearance)
    mount_ref = dict(ref, opensci_sku=mount.identity.opensci_sku)
    parts = sorted([_entry(post.identity.opensci_sku, ref), _entry(mount.identity.opensci_sku, mount_ref)],
                   key=lambda part: part["opensci_sku"])
    assets = Assets(_binding(revision), parts, {ref["sha256"]: data})
    scene = assembly_view_scene(package, display=assets, mechanical_binding=_binding(revision))
    assert assets.reads == [ref["sha256"]]
    a, b = _part(scene, mount.part_ref).meshes[0], _part(scene, post.part_ref).meshes[0]
    assert a.triangles is b.triangles
    np.testing.assert_allclose(a.positions[0], mount.pose_in_world.position_mm)
    np.testing.assert_allclose(b.positions[0], post.pose_in_world.position_mm)
    assert not np.allclose(a.positions, b.positions)


@pytest.mark.parametrize(("seat", "mixed_body"), [(None, False), (4.5, False), (None, True), (4.5, True)])
def test_fork_without_a_head_primitive_estimates_only_with_a_verified_seat(tmp_path, monkeypatch, seat, mixed_body):
    doc = fork_catalog()
    fork = next(identity for identity in doc["identities"] if identity["kind"] == "FORK_CLAMP")
    if seat is not None:
        doc["schema_version"] = "1.2"
        fork.update(contact_thickness_mm=6.0, screw_seat_height_mm=seat)
    if mixed_body:
        # The sole metal primitive is a square body insert. Its dimensions alone fit a typical screw head.
        fork["visual"].append(mech._box((26., -4., 4.), (34., 4., 6.), finish="METAL"))
    else:
        for primitive in fork["visual"]:
            primitive["finish"] = "METAL"
    fork["visual"] = [p.payload() for p in canonical_visual(VisualPrimitiveV1.model_validate(p) for p in fork["visual"])]
    plan = derive_fork(tmp_path, doc)
    revision = plan.head
    context = plan.context()
    package = project_plan(revision, context).package
    fork_item = next(item for item in revision.items if item.role.value == "FORK_CLAMP")
    old_part = next(p for p in package.scene.parts if p.part_ref == fork_item.item_id)
    sku = old_part.identity.opensci_sku
    ref, data = _glb(sku, old_part.appearance)
    assets = Assets(_binding(revision), [_entry(sku, ref)], {ref["sha256"]: data})
    part = _part(plan_view_scene(revision, context, display=assets), fork_item.item_id)
    if seat is None:
        assert len(part.meshes) == 1 and "display_package_marker" not in part.facts
        return
    view = package_view_scene(package, display=assets, mechanical_binding=_binding(revision),
                              mechanical_source=context.mechanical.opensci)
    assert _part(view, part.part_id).facts["display_marker_base_mm"] == part.facts["display_marker_base_mm"]
    body, head = part.meshes
    assert len(body.triangles) == ref["triangle_count"]
    assert part.facts["display_marker_source"] == "preview_estimate"
    lo, hi = head.positions.min(axis=0), head.positions.max(axis=0)
    grid = package.scene.breadboard.hole_grid
    xy = np.asarray(grid.origin_xy_mm) + np.asarray(fork_item.placement.fixation.board_holes[0]) * grid.pitch_mm
    expected = [*xy, old_part.pose_in_world.position_mm[2] + seat]
    np.testing.assert_allclose(part.facts["display_marker_base_mm"], expected)
    np.testing.assert_allclose([*(lo[:2] + hi[:2]) / 2, lo[2]], expected)
    assert hi[2] - lo[2] == pytest.approx(0.97 * 6.0)
    if not mixed_body:
        from os_optics.viewer import raster

        text = []
        draw_text = raster.draw_text

        def record_text(canvas, label, *args, **kwargs):
            text.append(label)
            return draw_text(canvas, label, *args, **kwargs)

        monkeypatch.setattr(raster, "draw_text", record_text)
        paths = render_snapshots(view, tmp_path / "snapshot", views=("iso",), width=240, height=240, labels=False)
        legend = paths["legend"].read_text(encoding="utf-8")
        assert "Screw head marker (preview estimate)" in legend and "exact geometry" not in legend
        assert paths["iso"].read_bytes().startswith(b"\x89PNG")
        assert "Screw head: preview estimate" in text
        assert all("exact geometry" not in label for label in text)



def test_offline_display_identity_filters_sensitive_diagnostics(assembly):
    revision, context, _ = assembly
    binding = _binding(revision)
    assets = Assets(binding, [], {})
    assets.catalog = None
    assets.reason = "display index is not cached"
    scene = plan_view_scene(revision, context, display=assets)
    assert scene.identity["display_geometry"] == {
        "mechanical_version": binding[0], "mechanical_sha256": binding[1], "index_sha256": None,
        "reason": "display index is not cached",
    }
    assets.reason = "failed at /private/input with test-credential"
    scene = plan_view_scene(revision, context, display=assets)
    assert scene.identity["display_geometry"]["reason"] == "display catalog unavailable"
    assert _part(scene, "pst-1").facts["display_fallback"] == "display catalog unavailable"
    assert not assets.reads


def test_catalog_igs_preserves_safe_in_memory_diagnostic(assembly, monkeypatch):
    from os_optics.viewer import ViewerInputError, model_loader

    revision, context, package = assembly
    post = next(p for p in package.scene.parts if p.part_ref == "pst-1")
    sku = post.identity.opensci_sku
    cad_data = b"synthetic IGS contents"
    cad = dict(opensci_sku=sku, format="IGS", sha256=sha256(cad_data).hexdigest(), unit="mm",
               size_bytes=len(cad_data), cacheable=False, groups=[],
               frame=dict(origin_mm=(0., 0., 0.), x=(1., 0., 0.), y=(0., 1., 0.), z=(0., 0., 1.)))
    assets = Assets(_binding(revision), [_entry(sku, cad=cad)], {cad["sha256"]: cad_data}, usage="internal_trial")

    def unsafe(data, ref):
        raise ViewerInputError("The CAD worker cannot import catalog IGES in memory on this host")

    monkeypatch.setattr(model_loader, "load_cad", unsafe)
    part = _part(plan_view_scene(revision, context, display=assets), post.part_ref)
    assert part.facts["display_source"] == "package"
    assert "safe in-memory reader" in part.facts["display_fallback"] and "macOS" in part.facts["display_fallback"]

    def arbitrary_error(data, ref):
        raise ViewerInputError("failure at /private/input with test-credential")

    monkeypatch.setattr(model_loader, "load_cad", arbitrary_error)
    part = _part(plan_view_scene(revision, context, display=assets), post.part_ref)
    assert "IGS decode failed" in part.facts["display_fallback"]
    assert "test-credential" not in part.facts["display_fallback"]


def test_plan_reopens_with_delivered_model_and_style_after_index_omission(assembly, monkeypatch, tmp_path):
    from os_optics.catalog import remote
    from os_optics.catalog.display_geometry import open_display_catalog

    revision, context, package = assembly
    post = next(part for part in package.scene.parts if part.part_ref == "pst-1")
    binding = _binding(revision)
    sku = post.identity.opensci_sku
    ref, data = _glb(sku, post.appearance)
    style = dict(glb_sha256=ref["sha256"], primitive_index=0, base_color_rgba=(.1, .2, .3, 1.),
                 metallic=.7, roughness=.4, basis="preview_estimate")
    index = Assets(binding, [_entry(sku, ref)], {}, styles=[style]).catalog
    env = {"OPENSCI_CATALOG_DIR": str(tmp_path), "OPENSCI_CATALOG_URL": "https://catalog.invalid"}

    def source(**options):
        return open_display_catalog(mechanical_version=binding[0], mechanical_sha256=binding[1], environ=env, **options)

    def serve(url, **kwargs):
        if url.endswith(".glb"):
            return 200, {"content-type": "model/gltf-binary"}, data
        return 200, {"content-type": "application/json"}, index.model_dump_json(by_alias=True).encode()

    monkeypatch.setattr(remote, "fetch_display", serve)
    before = plan_view_scene(revision, context, display=source(automatic=True))
    index = Assets(binding, [], {}).catalog
    source(fetch=True, refresh_only=True)
    monkeypatch.setattr(remote, "fetch_display", lambda *a, **kw: pytest.fail("offline read used network"))
    after = plan_view_scene(revision, context, display=source())
    item = _part(after, post.part_ref)
    assert item.facts["display_sha256"] == ref["sha256"]
    assert item.facts["display_index_sha256"] == before.identity["display_geometry"]["index_sha256"]
    assert item.meshes[0].metallic == .7
    np.testing.assert_array_equal(item.meshes[0].positions, _part(before, post.part_ref).meshes[0].positions)
    exported = plan_view_scene(revision, context, display=source(usage="export"))
    assert _part(exported, post.part_ref).facts["display_source"] == "package"
