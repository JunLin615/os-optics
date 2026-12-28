"""Mesh-level tests using hand-constructed placements, independent of the solver."""

import json
import shutil
import subprocess

import numpy as np
import pytest
from test_mechanical_translation_stage import VARIANTS, stage_row

from os_optics.assembly_plan.kernel.catalog import KBoard, KernelCatalog, KTranslationStage
from os_optics.assembly_plan.mechanical import TranslationStageIdentityV1
from os_optics.viewer.model import view_document
from os_optics.viewer.page import asset_bytes, standalone_html
from os_optics.viewer.translation_stage import translation_stage_scene

_BASE = np.array([187.5, 137.5, 0.])
_ROTATE_90 = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])


def _catalog(variant):
    stage = TranslationStageIdentityV1.model_validate(stage_row(variant))
    member = KTranslationStage(identity=stage.opensci_sku, translation_stage=stage)
    board = KBoard(identity="board", size_x_mm=450., size_y_mm=300., thickness_mm=12.,
                   pitch_mm=25., edge_offset_mm=12.5, thread="M6")
    return KernelCatalog(policy=None, mounts=(), clamps=(), posts=(), holders=(), boards=(board,),
                         translation_stages=(member,))


def _placement(catalog, local, yaw=0):
    stage = catalog.translation_stages[0].translation_stage
    rotation = _ROTATE_90 if yaw else np.eye(3)
    offsets = {"base": [0., 0., 0.]}
    cumulative = np.zeros(3)
    for key, delta in zip(stage.axis_keys, local, strict=True):
        cumulative += rotation @ delta
        offsets[key] = cumulative.tolist()
    u = rotation[:, 0]
    normal = rotation[:, 1] if stage.output_normal == "+Y" else rotation[:, 2]
    v = np.cross(normal, u)
    output = _BASE + rotation @ stage.output_origin_mm + cumulative
    anchor = output + 8. * normal
    taps = [output + a * u + b * v for a, b in stage.output_taps_uv_mm]
    holes = [anchor + a * u + b * v for a, b in stage.output_taps_uv_mm if abs(a) == abs(b) == 12.5]
    positions = {key: float(delta.sum()) for key, delta in zip(stage.axis_keys, local, strict=True)}
    return {
        "stage_sku": stage.opensci_sku, "board_sku": "board",
        "holes": [[6, 4], [6, 6], [8, 4], [8, 6]], "base_mm": _BASE.tolist(), "yaw_deg": yaw,
        "axis_keys": list(stage.axis_keys), "order": list(reversed(stage.axis_keys)),
        "positions_mm": positions, "reference_from_min_mm": dict.fromkeys(stage.axis_keys, 12.5),
        "remaining_mm": {key: [-12.5 - q, 12.5 - q] for key, q in positions.items()},
        "body_offsets_mm": offsets, "output_mm": output.tolist(), "normal": normal.tolist(),
        "anchor_mm": anchor.tolist(), "taps_mm": [point.tolist() for point in taps],
        "payload_holes_mm": [point.tolist() for point in holes],
        "obstacles": [{"min_mm": [230., 160., 2.], "max_mm": [240., 170., 20.]}],
        "warnings": ["FULL_BODY_INTERFERENCE_UNVERIFIED", "FASTENERS_UNVERIFIED",
                     "LOCK_AND_LOAD_UNVERIFIED", "PREVIEW_ASSUMPTION"],
    }


def _points(part):
    return np.concatenate([mesh.positions for mesh in part.meshes])


def _parts(scene):
    return {part.part_id: part for part in scene.parts}


@pytest.mark.parametrize("yaw", [0, 90])
@pytest.mark.parametrize("axis_index", [0, 1, 2])
def test_xyz_mesh_motion_inherits_only_upstream_axes(yaw, axis_index):
    catalog = _catalog(VARIANTS[-1])
    local = np.zeros((3, 3))
    before = _parts(translation_stage_scene(catalog, _placement(catalog, local, yaw)))
    local[axis_index, axis_index] = (3., -4., 2.)[axis_index]
    p = _placement(catalog, local, yaw)
    scene = translation_stage_scene(catalog, p)
    after = _parts(scene)
    groups = {"board": "base", "base": "base", "rail.X": "base", "slide.X": "X",
              "rail.Y": "X", "slide.Y": "Y", "upright": "Y", "rail.Z": "Y",
              "slide.Z": "Z", "payload": "Z", "obstacle.1": "base"}
    assert set(before) == set(after) == set(groups)
    assert len(scene.parts) == len(groups)
    for part_id, body in groups.items():
        displacement = np.broadcast_to(p["body_offsets_mm"][body], _points(before[part_id]).shape)
        np.testing.assert_allclose(_points(after[part_id]) - _points(before[part_id]), displacement, atol=1e-10)
    obstacle = after["obstacle.1"]
    assert obstacle.bounds[0] == pytest.approx([230., 160., 2.])
    assert obstacle.bounds[1] == pytest.approx([240., 170., 20.])
    assert obstacle.meshes[0].rgb[0] > .7
    assert scene.markers[0].position == pytest.approx(p["anchor_mm"])
    assert scene.identity["warnings"] == p["warnings"]


@pytest.mark.parametrize("variant", VARIANTS)
def test_output_and_payload_mesh_interfaces(variant):
    catalog = _catalog(variant)
    p = _placement(catalog, np.zeros((len(variant[1]), 3)), 90)
    scene = translation_stage_scene(catalog, p)
    parts = _parts(scene)
    terminal = parts[f"slide.{p['axis_keys'][-1]}"]
    face_depth = (_points(terminal) - p["output_mm"]) @ p["normal"]
    assert face_depth.max() == pytest.approx(0.)
    assert terminal.facts["taps_mm"] == p["taps_mm"]
    mesh, = parts["payload"].meshes
    relative = mesh.positions - p["anchor_mm"]
    normal = np.asarray(p["normal"])
    u = _ROTATE_90[:, 0]
    v = np.cross(normal, u)
    np.testing.assert_allclose(np.ptp(relative @ np.column_stack((u, v, normal)), axis=0), [50., 50., 8.])

    # Test the actual cap triangles: no triangle covers any hole centre on either face.
    for hole in np.asarray(p["payload_holes_mm"]):
        radial = mesh.positions - hole
        uv = radial @ np.column_stack((u, v))
        for depth in (0., -8.):
            on_face = np.isclose(radial @ normal, depth)
            assert np.min(np.linalg.norm(uv[on_face], axis=1)) == pytest.approx(3.3)
            caps = uv[mesh.triangles[on_face[mesh.triangles].all(axis=1)]]
            edges = np.roll(caps, -1, axis=1) - caps
            signed = edges[..., 1] * caps[..., 0] - edges[..., 0] * caps[..., 1]
            assert len(caps) > 0
            assert not np.any(np.all(signed >= 0, axis=1) | np.all(signed <= 0, axis=1))

    assert parts["base"].bounds[0][2] == 0.
    slab = next(mesh for mesh in parts["board"].meshes if mesh.material == "BODY")
    assert slab.positions[:, 2].max() == 0.
    assert ("upright" in parts) == ("Z" in variant[2])
    for part in scene.parts:
        for mesh in part.meshes:
            assert np.isfinite(mesh.positions).all()
            assert 0 <= mesh.triangles.min() <= mesh.triangles.max() < len(mesh.positions)
    assert b"<html" in standalone_html(view_document(scene))


def test_complete_glb_chain_rotates_and_moves_as_one_asset_selection():
    from os_optics.viewer.display_geometry import StaticDisplay
    from test_viewer_display_geometry import Assets, _glb
    from os_optics._vendor.shared_contracts.assembly_preview import AppearanceV1

    catalog = _catalog(VARIANTS[1])
    p = _placement(catalog, np.array([(2., 0., 0.), (0., 3., 0.)]), yaw=90)
    sku = p["stage_sku"]
    keys = ("base", *p["axis_keys"])
    bodies, data = [], {}
    appearance = AppearanceV1(base_color_rgb=(0.5, 0.5, 0.5), finish="METAL")
    for i, key in enumerate(keys):
        ref, raw = _glb(sku, appearance, size=(2. + i, 4., 120. + i))
        bodies.append(dict(body_key=key, assets=[ref]))
        data[ref["sha256"]] = raw
    binding = ("m1.abcdef123456", "a" * 64)
    assets = Assets(binding, [dict(opensci_sku=sku, bodies=bodies)], data)
    scene = translation_stage_scene(catalog, p, display=StaticDisplay(assets, binding))
    assert set(_parts(scene)) == {"base", "slide.lower", "slide.upper", "payload", "board", "obstacle.1"}
    entries = {part["id"]: part for part in view_document(scene)["parts"]}
    for i, key in enumerate(keys):
        part = _parts(scene)["base" if key == "base" else f"slide.{key}"]
        origin = _BASE + p["body_offsets_mm"][key]
        np.testing.assert_allclose(part.bounds[0], origin + [-4., 0., 0.], atol=0.001)
        np.testing.assert_allclose(part.bounds[1], origin + [0., 2. + i, 120. + i], atol=0.001)
        assert entries[part.part_id]["facts"]["display_body_key"] == key
        assert part.facts["display_source"] == "GLB"
        assert part.facts["display_lod"] == 0
        assert part.facts["display_fidelity"] == "F2_VENDOR_VISUAL"
        assert entries[part.part_id]["facts"]["display_motion_basis"] == "stage_motion_preview_estimate"
    note, = (n for n in view_document(scene)["notes"] if n["code"] == "TRANSLATION_STAGE_MOTION_ESTIMATE")
    assert note["motion_basis"] == "stage_motion_preview_estimate"
    assert "preview estimate" in note["text"] and "micrometer" in note["text"]
    assert all(n["code"] != note["code"] for n in translation_stage_scene(catalog, p).notes)
    assert scene.focus_max[2] == pytest.approx(122., abs=0.001)
    assert scene.bounds_max[2] == pytest.approx(122., abs=0.001)
    np.testing.assert_array_equal(scene.markers[0].position, p["anchor_mm"])
    plain = translation_stage_scene(catalog, p)
    np.testing.assert_array_equal(_points(_parts(scene)["payload"]), _points(_parts(plain)["payload"]))

    # A partial index, corrupt body or mixed LOD must leave the entire trial mesh.
    upper = bodies[-1]
    for incomplete in (bodies[:-1], [*bodies[:-1], dict(upper, assets=[dict(upper["assets"][0], lod=1)])], bodies):
        bad_data = {digest: raw for digest, raw in data.items() if digest != upper["assets"][0]["sha256"]}
        partial = Assets(binding, [dict(opensci_sku=sku, bodies=incomplete)], bad_data)
        fallback = translation_stage_scene(catalog, p, display=StaticDisplay(partial, binding))
        assert set(_parts(fallback)) == set(_parts(plain))
        assert fallback.focus_max.tolist() == plain.focus_max.tolist()
        stage_parts = [part for part in fallback.parts if part.part_id.startswith(("base", "slide.", "rail."))]
        assert all(part.facts["display_source"] == "preview" and part.facts["display_fallback"] for part in stage_parts)
        assert all("display_fidelity" not in part.facts for part in stage_parts)
        assert all("display_motion_basis" not in part.facts for part in stage_parts)


def test_stage_motion_details_and_notice_localize_without_duplicate_body_rows(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required for the headless Viewer UI test")
    script = tmp_path / "viewer.js"
    script.write_bytes(asset_bytes("viewer.js"))
    # Run the actual selection and translation methods with a minimal DOM and no WebGL or browser.
    result = subprocess.run([node, "-e", r"""
const fs = require("node:fs"), vm = require("node:vm");
const source = fs.readFileSync(process.argv[1], "utf8").replace(
  "  loadDocument().then(function (doc) {", "  window.Viewer = Viewer; return;\n$&"
);

function render(lang) {
  function element() {
    return {children: [], append(...items) { this.children.push(...items); },
            appendChild(item) { this.children.push(item); }};
  }
  const elements = new Map();
  const document = {
    documentElement: {getAttribute() { return null; }},
    createElement: element,
    querySelectorAll() { return []; },
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, element());
      return elements.get(id);
    },
  };
  const window = {localStorage: {getItem() { return lang; }}};
  vm.runInNewContext(source, {document, window});
  const viewer = Object.create(window.Viewer.prototype);
  const doc = {
    facts: {body_key: "lower", display_body_key: "lower", parent_body_key: "base",
            item_id: "stage-1", display_motion_basis: "stage_motion_preview_estimate",
            display_fidelity: "F2_VENDOR_VISUAL"},
  };
  Object.assign(viewer, {
    doc: {notes: [{code: "TRANSLATION_STAGE_MOTION_ESTIMATE", text: "English fallback",
                   motion_basis: doc.facts.display_motion_basis}]},
    parts: [], markerObjects: [], buildLegend() {}, requestRender() {}, classLabel() {},
  });
  viewer.translate();
  const notice = elements.get("notes").children[0].textContent;
  // The same details path serves a simplified body with only the legacy body_key.
  function rows(facts) {
    doc.facts = facts;
    elements.delete("details");
    viewer.select({kind: "part", entry: {doc: {...doc, bounds: {
      min_mm: [0, 0, 0], max_mm: [1, 1, 1], size_mm: [1, 1, 1],
    }}}});
    return elements.get("details").children[0].children.map(row => row.children.map(cell => cell.textContent));
  }
  return {notice, actual: rows(doc.facts), preview: rows({body_key: "lower", display_fidelity: "F1_PARAMETRIC"})};
}
console.log(JSON.stringify([render("en"), render("zh-CN")]));
""", str(script)], capture_output=True, encoding="utf-8", timeout=10)
    assert result.returncode == 0, result.stderr
    for rendered, body, motion, estimate, retainers, cad, parametric in zip(
        json.loads(result.stdout), ("Body", "刚体"), ("Motion basis", "随动依据"),
        ("preview estimate", "预览估计"), ("Retainers", "保持架"),
        ("F2 · CAD model", "F2 · CAD 外观"),
        ("F1 · Parametric preview estimate", "F1 · 参数化预览估计"), strict=True,
    ):
        rows = rendered["actual"]
        assert [row for row in rows if row[0] == body] == [[body, "lower"]]
        assert [body, "lower"] in rendered["preview"]
        assert [motion, rendered["notice"]] in rows
        assert estimate in rendered["notice"] and retainers in rendered["notice"]
        assert any(value == cad for _, value in rows)
        assert any(value == parametric for _, value in rendered["preview"])
