// node --test tests/test_viewer_finishes.mjs
// Exercise the bundled Three materials and viewer switches without a browser or GPU.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { runInNewContext } from "node:vm";

const asset = name => readFileSync(new URL("../src/os_optics/viewer/assets/" + name, import.meta.url), "utf8");
const bounds = { min_mm: [0, 0, 0], max_mm: [1, 1, 1], size_mm: [1, 1, 1] };
const encoded = array => Buffer.from(array.buffer).toString("base64");
const body = {
  positions: encoded(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0.05, 1, 0, 0.05, 0, 1, 0.05])),
  indices: encoded(new Uint32Array([0, 1, 2, 3, 4, 5])),
  material: "body", rgb: [1, 0.6, 0], alpha: 1, finish: { transmission: 0, metallic: 0.23, roughness: 0.61 }
};
const part = (id, kind, facts, ...meshes) => ({ id, class: kind, sku: id, bounds, facts, meshes: meshes.length ? meshes : [body] });

function setup(parts, wavelength_nm = null, view_kind = "EXPERIMENTAL_LAB_ASSEMBLY", supplement = {}) {
  const elements = {};
  function element() {
    return {
      style: {}, classList: { toggle() {}, add() {} }, children: [], getAttribute() {}, setAttribute() {}, after() {},
      append(...children) { this.children.push(...children); }, appendChild(child) { this.children.push(child); },
      addEventListener(event, fn) { this[event] = fn; }
    };
  }
  const document = {
    createElement: element, documentElement: element(), querySelectorAll: () => [],
    getElementById: id => elements[id] ??= element()
  };
  const context = { window: {}, navigator: { language: "en" }, document, atob, getComputedStyle: () => ({}) };
  runInNewContext(asset("three.bundle.js"), context);
  const T = context.window.OPENSCI_THREE = context.OPENSCI_THREE;
  // Expose the constructor instead of starting WebGL or fetching an external document.
  runInNewContext(asset("viewer.js").replace(/  loadDocument\(\)\.then[\s\S]+$/, "  window.Viewer = Viewer; })();"), context);
  const v = new context.window.Viewer({
    bounds, focus_bounds: bounds, view_kind, parts, classes: [{ key: "MOUNT", rgb: body.rgb, alpha: 1 }], markers: [],
    shading: { glass_edge: [0.1, 0.2, 0.3], glass_edge_alpha: 0.5, beam_casing: { rgb: [1, 1, 1], extra_px: 1, alpha: 0.45 } },
    beams: [{ id: "b", rgb: [0.5, 0.5, 0.5], wavelength_nm,
      runs: ["DESIGN_AXIS", "SECONDARY"].map(role => ({ role, points: [[0, 0, 0], [1, 1, 0]] })) }],
    ...supplement
  });
  v.scene = new T.Scene();
  v.head = {}; v.hemi = {};
  v.renderer = { shadowMap: {} };
  v.prepareLighting = () => { v.lights = { sun: new T.DirectionalLight(), rim: {}, background: {} }; };
  v.requestRender = () => {};
  v.buildParts();
  v.buildBeams();
  v.buildMarkers();
  v.applyLook(v.lookOf("light"));
  v.translate();
  return { v, elements, T };
}

test("the model count separates parametric estimates from detailed CAD and counts each SKU once", () => {
  const estimate = { display_source: "GLB", display_fidelity: "F1_PARAMETRIC" };
  const items = [part("one", "MOUNT", estimate), { ...part("two", "MOUNT", estimate), sku: "one" }];
  assert.equal(setup(items).elements["preview-note"].children[0].textContent, "Parametric previews · 1");
  items.push(part("three", "MOUNT", { display_source: "GLB", display_fidelity: "F2_VENDOR_VISUAL" }));
  assert.match(setup(items).elements["preview-note"].children[0].textContent, /Detailed models loaded · 1 .*Parametric previews · 1/);
});

test("verified finishes win over estimates; check colours and transparent optics survive", () => {
  const facts = { display_source: "GLB", display_fidelity: "F2_VENDOR_VISUAL" };
  const { v, elements } = setup([
    part("mount", "MOUNT", facts, body, { ...body, rgb: [0, 0, 1] }),
    part("cad", "POST", { display_source: "STEP" },
      { ...body, preview_ranges: [[1, "#222222", 0.32, 0.52], [2, "#dddddd", 0.73, 0.28]] }),
    part("holder", "POST_HOLDER", { display_source: "package", display_finishes: ["dark", "metal"] }, body, body),
    part("plate", "BREADBOARD", { display_source: "package", board_top_z_mm: 0 }),
    part("adapted", "OTHER_SUPPORT", { display_source: "CATALOG_PRIMITIVES", category: "POST" }),
    ...[{ check_status: "WARNING" }, { check_status: "FAIL" }, { check_status: "UNKNOWN" }, { highlighted: true },
        { display_source: "ENVELOPE" }].map((f, i) => part(String(i), "MOUNT", f)),
    part("board", "BREADBOARD", { ...facts, board_top_z_mm: 0 }),
    part("optic", "OPTIC", {}, { ...body, alpha: 0.5 })
  ]);
  const meshes = v.parts.flatMap(p => p.meshes);
  const original = meshes.map(m => m.material);
  v.setRealistic(true);
  const [mount, insert, cad, barrel, foot, plate, post] = meshes;
  assert.equal(mount.material.color.getHex(), 0xff9900);
  assert.equal(mount.material.metalness, 0.23);
  assert.equal(insert.material.color.getHex(), 0x0000ff);
  assert.equal(cad.material[1].metalness, 0.73);
  assert.equal(cad.geometry.groups.length, 2);
  assert.notEqual(barrel.material.color.getHex(), foot.material.color.getHex());
  assert.match(elements["preview-note"].children[0].textContent, /2$/);
  assert.equal(plate.geometry.attributes.color.getX(0), 1);
  assert.ok(plate.geometry.attributes.color.getX(3) < 0.2);
  assert.equal(plate.material.vertexColors, true);
  assert.notEqual(post.material.color.getHex(), 0xff9900);
  for (const m of meshes.slice(7)) assert.equal(m.material.color.getHex(), 0xff9900);
  assert.equal(meshes.at(-2).geometry.attributes.color, undefined);
  assert.equal(meshes.at(-1).material, original.at(-1));
  v.select({ kind: "part", entry: v.parts[1] });
  assert.ok(cad.material.every(m => m.emissive.getHex() !== 0));
  v.setRealistic(false);
  meshes.forEach((m, i) => assert.equal(m.material, original[i]));
  assert.equal(plate.material.vertexColors, false);
  v.setRealistic(true);
  assert.equal(cad.geometry.groups.length, 2);
});

test("overlays are independent per look and only an uncoloured design axis is accented", () => {
  const { v } = setup([]);
  const axis = v.beamMaterials.find(m => m.role === "DESIGN_AXIS").material;
  const weak = v.beamMaterials.find(m => m.role === "SECONDARY").material;
  const base = weak.color.getHex();
  assert.deepEqual([v.labelMode, v.showEdges, v.axisAccent], ["key", true, false]);
  v.setRealistic(true);
  assert.deepEqual([v.labelMode, v.showEdges, v.axisAccent], ["off", false, true]);
  v.applyLook(v.lookOf("dark"));
  assert.equal(axis.color.getHex(), 0xff481e);
  assert.notEqual(weak.color.getHex(), 0xff481e);
  assert.equal(v.scene.background, v.lights.background);
  v.applyLook(v.lookOf("light"));
  v.labelMode = "all"; v.axisAccent = false;
  v.setRealistic(false);
  assert.deepEqual([v.labelMode, v.showEdges, v.axisAccent, axis.color.getHex()], ["key", true, false, base]);
  v.setRealistic(true);
  assert.deepEqual([v.labelMode, v.showEdges, v.axisAccent], ["all", false, false]);
  const coloured = setup([], 520).v;
  coloured.setRealistic(true);
  assert.equal(coloured.axisAccent, false);
  const simulation = setup([], null, "OPTICAL_SIMULATION_VIEW").v;
  simulation.setRealistic(true);
  assert.equal(simulation.realistic, false);
});

test("a material crossing reveals its instance and ray, retaining independent visibility controls", () => {
  const crossing = { path_id: "r1", segment: 0, instance: "A", thickness_mm: 0.000321 };
  const { v, elements } = setup(["A", "B"].map(instance =>
    part(instance, "MECHANICAL", { mechanical: { instance, part: "same" } })), null, "OPTICAL_SIMULATION_VIEW", {
    identity: { mechanical: { by_path: { clear: 1, blocked: 1, unknown: 0 } } },
    markers: [{ id: "m", class: "MECHANICAL", position_mm: [0, 0, 0], facts: { mechanical: crossing } }],
    beam_styles: { MECH_PATH: { width_px: 1, alpha: 0.75 }, MECH_CLIP: { width_px: 3, alpha: 1 } },
    beams: ["r1", "r2", "clip"].map(id => ({
      id, rgb: [1, 0.2, 0], facts: { mechanical: id === "clip" ? crossing : { path_id: id } },
      runs: [{ role: id === "clip" ? "MECH_CLIP" : "MECH_PATH", points: [[0, 0, 0], [1, 0, 0]] }]
    }))
  });
  const [ray, clear, clip] = v.beamObjects.flatMap(g => g.children);
  assert.equal(clip.material.depthTest, false);
  v.hiddenRoles.MECH_CLIP = true;
  v.applyVisibility();
  assert.equal(clip.visible, false);
  assert.equal(v.markerObjects[0].mesh.visible, false);
  const menu = elements["mech-select"];
  menu.selectedIndex = 3;
  menu.onchange();
  assert.equal(v.selected.entry.doc.id, "m");
  assert.equal(clip.visible, true);
  assert.equal(v.markerObjects[0].mesh.visible, true);
  assert.ok(ray.material.linewidth > clear.material.linewidth);
  assert.equal(ray.material.depthTest, false);
  assert.notEqual(v.parts[0].meshes[0].material.emissive.getHex(), 0);
  assert.equal(v.parts[1].meshes[0].material.emissive.getHex(), 0);
  assert.ok(elements.details.children[0].children.some(tr => tr.children[1].textContent === "0.000321"));
  v.select(null);
  assert.equal(ray.material.depthTest, true);
  assert.equal(ray.material.linewidth, clear.material.linewidth);
});

test("display picks retain triangle and barycentric correspondence only for a unique interior hit", () => {
  const fact = { instance: "A", observation_id: "obs" };
  const { v, T } = setup([part("body", "MECHANICAL", { mechanical: fact })], null, "OPTICAL_SIMULATION_VIEW",
    { identity: { mechanical: { observation_id: "obs" } } });
  v.camera = new T.OrthographicCamera(0, 1, 1, 0, 0.1, 10);
  v.camera.position.set(0, 0, 1);
  v.camera.updateMatrixWorld();
  v.renderer.domElement = { getBoundingClientRect: () => ({ left: 0, top: 0, width: 1, height: 1 }) };
  const pick = x => v.pick({ clientX: x, clientY: 0.75 }).meshPick;
  const mesh = pick(0.25);
  assert.equal(mesh.instance, "A");
  assert.equal(mesh.triangle, 1);
  assert.deepEqual(Array.from(mesh.weights), [0.5, 0.25, 0.25]);
  assert.equal(pick(0.75), undefined);
  fact.observation_id = "other";
  assert.equal(pick(0.25), undefined);
});
