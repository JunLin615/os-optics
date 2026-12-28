"""The camera pose of the self-contained viewer page does not depend on the window size or the browser's device pixel ratio.

Needs a real browser (``playwright`` and a Chromium it can start); skipped where there is none, unless the environment
variable ``OPENSCI_BROWSER_TESTS`` is ``required`` (CI's ``engine-browser`` job, ``scripts/run_browser_tests.py --require``):
then a missing playwright or Chromium fails instead of skipping. The expected pose is the
Engine's own: ``Shot`` poses recorded by ``snapshot_images`` (closed form of ``camera_from_angles``), so the page (JavaScript)
and the snapshots (Python) are two independent computations of one convention. Chosen before running: the line of sight and
the screen-up of the page's camera equal the closed form to 1e-9 (and the recorded ``view_direction`` and ``up``, rounded to 6 decimals) at every combination of window size
(by loading the page at that size, and by resizing it afterwards) and device pixel ratio 1 and 2; the drawing buffer is the
CSS size times the pixel ratio; a stated eye distance fixes the eye position exactly (the page then does not refit); the
picture at pixel ratio 2, reduced to the CSS size, is the picture at pixel ratio 1.

    uv run --with playwright python -m pytest tests/test_viewer_browser_pose.py
    python scripts/run_browser_tests.py [--require]     # the same, reporting executed and skipped tests
"""

from __future__ import annotations

import base64
import math
import os
from pathlib import Path

import numpy as np
import pytest
from six_singlets import six_singlet_project

from os_optics.cli import main as cli_main
from os_optics.local import run_optical_project
from os_optics.viewer import Shot, optical_view_scene, snapshot_images

#: ``OPENSCI_BROWSER_TESTS=required``: a missing playwright or Chromium is a failure, not a skip.
REQUIRED = os.environ.get("OPENSCI_BROWSER_TESTS", "").strip().lower() == "required"
if REQUIRED:
    from playwright import sync_api  # (absent: the module fails to import, every test errors)
else:
    sync_api = pytest.importorskip("playwright.sync_api")

#: ``(angle to the axis, elevation, roll)`` of the eight cameras of the batch campaign.
ANGLES = ((86.0, 8.0, 0.0), (90.0, 0.0, 0.0), (90.0, 90.0, 0.0), (45.0, 25.0, 0.0), (135.0, -20.0, 0.0), (0.0, 0.0, 0.0),
          (60.0, 15.0, 30.0), (120.0, 35.0, -15.0))
#: ``(window width, height)`` in CSS pixels and the device pixel ratios the page is loaded at.
WINDOWS = ((1400, 900), (960, 720), (700, 500))
RATIOS = (1, 2)
POSE_TOLERANCE = 1e-9
RECORD_TOLERANCE = 2e-6  # the pose recorded in scene_summary.json is rounded to 6 decimals
CHROMIUM_ARGS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]
PAGE_TIMEOUT_MS = 60_000
#: Mean absolute difference (of 255) between the ratio-1 picture and the ratio-2 picture reduced to the same size.
MAX_MEAN_DIFFERENCE = 6.0

READ_POSE = """() => {
  const v = window.__opensciViewer, c = v.camera, t = v.controls.target;
  c.updateMatrixWorld();
  const m = c.matrixWorld.elements, canvas = v.renderer.domElement;
  const dir = c.position.clone().sub(t).normalize();
  return {dir: dir.toArray(), up: [m[4], m[5], m[6]], target: t.toArray(), position: c.position.toArray(), kind: c.type,
          css: [v.width, v.height], buffer: [canvas.width, canvas.height], ratio: v.renderer.getPixelRatio(), dpr: window.devicePixelRatio,
          camera_up: c.up.toArray()};
}"""
SET_CAMERA = "(o) => { window.__opensciViewer.setCamera(o); window.__opensciViewer.renderNow(); }"
GET_POSE = "() => window.__opensciViewer.getCameraPose()"
RESTORE_POSE = """pose => {
  const v = window.__opensciViewer, frame = v.renderer.info.render.frame;
  if (!v.setCameraPose(pose)) throw new Error("Pose rejected");
  const c = v.camera;
  return {drawn: v.renderer.info.render.frame > frame, controls: v.controls.object === c && v.controlsUp.equals(c.up),
          active: Array.from(document.querySelectorAll("#views .active, #planes .active"), b => b.dataset.view),
          projection: c.projectionMatrix.elements.slice()};
}"""


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("six") / "run"
    run_optical_project(six_singlet_project()).write_artifacts(out)
    return out


@pytest.fixture(scope="module")
def page_url(run_dir, tmp_path_factory) -> str:
    html = tmp_path_factory.mktemp("page") / "view.html"
    assert cli_main(["view", str(run_dir), "--write-html", str(html)]) == 0
    return html.as_uri()


@pytest.fixture(scope="module")
def expected(run_dir) -> list[dict]:
    """The recorded pose of each of ``ANGLES``, from the Engine's snapshots (a pose does not depend on the image size)."""

    scene = optical_view_scene(run_dir)
    shots = [Shot(f"a{k}", angle_to_axis_deg=a, elevation_deg=e, roll_deg=r) for k, (a, e, r) in enumerate(ANGLES)]
    images = snapshot_images(scene, (), width=320, height=240, shots=shots)
    return [images[s.name][1]["camera"] for s in shots]


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        # skipped only where playwright has no Chromium installed; an installed Chromium that fails to start (a flag or
        # renderer regression) fails the test
        if not Path(playwright.chromium.executable_path).is_file():
            missing = f"no Chromium for playwright at {playwright.chromium.executable_path}"
            if REQUIRED:
                pytest.fail(f"{missing} (OPENSCI_BROWSER_TESTS=required; install it: python -m playwright install chromium)")
            pytest.skip(missing)
        chromium = playwright.chromium.launch(args=CHROMIUM_ARGS)
        yield chromium
        chromium.close()


def _open(browser, url: str, size: tuple[int, int], ratio: int):
    context = browser.new_context(viewport={"width": size[0], "height": size[1]}, device_scale_factor=ratio)
    page = context.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.goto(url)
    page.wait_for_function("window.__opensciViewer !== undefined", timeout=PAGE_TIMEOUT_MS)
    return context, page, errors


def _assert_restored(page, pose):
    state = page.evaluate(RESTORE_POSE, pose)
    assert state["drawn"] and state["controls"]
    assert state["active"] == ([pose["view"]] if pose["view"] else [])
    restored, actual = page.evaluate(GET_POSE), page.evaluate(READ_POSE)
    assert actual["kind"] == ("OrthographicCamera" if pose["projection"] == "orthographic" else "PerspectiveCamera")
    assert restored.keys() == pose.keys()
    for key, value in pose.items():
        if key in ("projection", "view", "auto_frame"):
            assert restored[key] == value
        else:
            assert restored[key] == pytest.approx(value, abs=POSE_TOLERANCE)
    for key in ("position", "target", "up"):
        assert actual["camera_up" if key == "up" else key] == pytest.approx(pose[key], abs=POSE_TOLERANCE)
    return state["projection"]


def _resize(page, size):
    previous = page.evaluate("() => window.__opensciViewer.width")
    page.set_viewport_size({"width": size[0], "height": size[1]})
    page.wait_for_function("previous => window.__opensciViewer.width !== previous", arg=previous)


def test_finding_outline_is_visible_on_both_parts_when_general_edges_are_off(browser, tmp_path):
    import plan_projection_fixture as fx
    from os_optics.assembly_plan.projection import project_plan
    from os_optics.viewer.assembly import assembly_view_scene
    from os_optics.viewer.model import view_document
    from os_optics.viewer.page import standalone_html

    rev = fx.revision()
    package = project_plan(rev, fx.context(rev)).package
    scene = assembly_view_scene(package, focus_items=("mnt-1", "pst-1"))
    html = tmp_path / "finding.html"
    html.write_bytes(standalone_html(view_document(scene)))
    context, page, errors = _open(browser, html.as_uri(), WINDOWS[0], 1)
    try:
        outlined = page.evaluate("""() => {
          const v = window.__opensciViewer;
          v.showEdges = false;
          v.applyVisibility();
          v.renderNow();
          return v.parts.filter(p => p.edges.some(e => e.userData.finding && e.visible &&
            Number.isFinite(e.geometry.drawRange.count) && e.geometry.drawRange.count > 0 && !e.material.depthTest)).map(p => p.doc.id).sort();
        }""")
        assert outlined == ["mnt-1", "pst-1"]
        assert errors == []
    finally:
        context.close()


def test_public_camera_pose_carries_presets_and_the_original_fit_between_pages(browser, page_url):
    context, page, errors = _open(browser, page_url, WINDOWS[0], 1)
    try:
        other = context.new_page()
        other.on("pageerror", lambda exc: errors.append(str(exc)))
        other.goto(page_url)
        other.wait_for_function("window.__opensciViewer !== undefined", timeout=PAGE_TIMEOUT_MS)
        for name, projection in (("plane_xy", "orthographic"), ("beam_axis", "perspective")):
            page.evaluate("name => window.__opensciViewer.setView(name)", name)
            pose = page.evaluate(GET_POSE)
            assert pose["projection"] == projection and pose["view"] == name
            assert pose["auto_frame"]["aim"] == (pose["target"] if name == "beam_axis" else None)
            _assert_restored(other, pose)
        # A fit to just L2 must stay on that box after resize, even on a page with a different initial view.
        original = page.evaluate(GET_POSE)["auto_frame"]
        page.evaluate(SET_CAMERA, {"angle_to_axis_deg": 75, "roll_deg": 18, "projection": "orthographic", "focus": ["L2"]})
        pose = page.evaluate(GET_POSE)
        assert pose["view"] is None and pose["auto_frame"]["min"] != original["min"]
        _assert_restored(other, pose)
        for tab in (page, other):
            _resize(tab, WINDOWS[2])
        resized, expected = other.evaluate(GET_POSE), page.evaluate(GET_POSE)
        assert resized["auto_frame"] == pose["auto_frame"]
        assert resized["target"] == pytest.approx(pose["target"])
        assert resized["right"] != pytest.approx(pose["right"])
        for key in ("left", "right", "top", "bottom", "position"):
            assert resized[key] == pytest.approx(expected[key], abs=POSE_TOLERANCE)
        assert not errors
    finally:
        context.close()


def test_public_camera_pose_preserves_manual_views_and_tracks_reader_changes(browser, page_url):
    context, page, errors = _open(browser, page_url, WINDOWS[0], 1)
    try:
        page.evaluate(SET_CAMERA, {"angle_to_axis_deg": 56, "elevation_deg": 24, "roll_deg": 31, "distance_mm": 450})
        pose = page.evaluate(GET_POSE)
        assert pose["auto_frame"] is None and pose["view"] is None
        pose.update(zoom=1.5, near=0.75, far=900.0, target=[12, 4, -3])
        page.evaluate("() => window.__opensciViewer.setView('plane_yz')")
        matrix = _assert_restored(page, pose)
        assert matrix[10] == pytest.approx(-(pose["far"] + pose["near"]) / (pose["far"] - pose["near"]))
        _resize(page, WINDOWS[2])
        resized = page.evaluate(GET_POSE)
        assert resized["position"] == pytest.approx(pose["position"], abs=POSE_TOLERANCE)
        assert resized["viewport_aspect"] != pose["viewport_aspect"]
        # OrbitControls limits the polar angle of an orbit. A saved eye near the pole must still round-trip.
        resized.update(position=[1e-4, 0, 1000], target=[0, 0, 0], up=[0, 0, 1], far=2000)
        _assert_restored(page, resized)
        page.evaluate("() => window.__opensciViewer.setView('iso')")
        assert page.evaluate(GET_POSE)["zoom"] == 1
        page.evaluate("() => window.__opensciViewer.setView('plane_zx')")
        canvas = page.locator("#stage canvas").first
        canvas.hover()
        page.mouse.wheel(0, -120)
        page.wait_for_function("window.__opensciViewer.getCameraPose().auto_frame === null")
        manual = page.evaluate(GET_POSE)
        assert manual["zoom"] != 1
        manual.update(view=None, left=-75, right=95, top=43, bottom=-28)
        page.evaluate("() => window.__opensciViewer.setView('iso')")
        matrix = _assert_restored(page, manual)
        assert matrix[0] == pytest.approx(2 * manual["zoom"] / 170)
        _resize(page, WINDOWS[0])
        resized = page.evaluate(GET_POSE)
        assert resized["auto_frame"] is None and resized["zoom"] == manual["zoom"]
        assert (resized["top"], resized["bottom"]) == (43, -28)
        assert (resized["left"] + resized["right"]) / 2 == pytest.approx(10)
        assert resized["position"] == pytest.approx(manual["position"], abs=POSE_TOLERANCE)
        assert not errors
    finally:
        context.close()


def test_public_camera_pose_is_detached_and_invalid_input_is_atomic(browser, page_url):
    context, page, errors = _open(browser, page_url, WINDOWS[1], 1)
    try:
        problems = page.evaluate("""() => {
          const v = window.__opensciViewer, failures = [];
          v.setView("beam_axis");
          const saved = JSON.stringify(v.getCameraPose()), copy = v.getCameraPose();
          copy.position[0] += 100;
          copy.auto_frame.min[1] += 50;
          if (JSON.stringify(v.getCameraPose()) !== saved) failures.push("getter shares data");
          const input = JSON.parse(saved);
          if (!v.setCameraPose(input)) failures.push("JSON round-trip");
          const before = JSON.stringify(v.getCameraPose());
          input.target[0] += 100;
          input.auto_frame.aim[2] += 50;
          if (JSON.stringify(v.getCameraPose()) !== before) failures.push("setter shares data");
          const p = JSON.parse(before), f = p.auto_frame;
          const bad = [null, {}, {projection: "flat"}, {projection: "orthographic"},
            {projection: "orthographic", left: 1, right: 1, bottom: -2, top: 2},
            {position: p.target}, {target: [1, 2]}, {position: [0, NaN, 0]}, {up: [0, 0, 0]},
            {up: [0, 0, 1], position: [0, 0, 1], target: [0, 0, 0]},
            {viewport_aspect: 0}, {viewport_aspect: "2"}, {viewport_aspect: NaN},
            {near: 0}, {far: p.near}, {zoom: "1"}, {zoom: Infinity}, {view: "bogus"},
            {zoom: Number.MIN_VALUE}, {zoom: Number.MAX_VALUE}, {near: 1e-310},
            {projection: "orthographic", left: -1e308, right: 1e308, bottom: -2, top: 2},
            {auto_frame: true}, {auto_frame: {...f, aim: [1]}}, {auto_frame: {...f, dir: f.up}},
            {auto_frame: {...f, min: [10, 0, 0], max: [0, 1, 1]}},
            {auto_frame: {...f, min: [-1e154, 0, 0], max: [1e154, 1, 1]}},
            {auto_frame: {...f, aim: [1e154, 0, 0]}},
            {auto_frame: {...f, aim: null, min: [1e18, 1e18, 1e18], max: [1e18, 1e18, 1e18]}}];
          bad.forEach((change, i) => {
            const candidate = change && Object.keys(change).length ? {...p, zoom: 3, ...change} : change;
            if (v.setCameraPose(candidate) !== false || JSON.stringify(v.getCameraPose()) !== before) failures.push(i);
          });
          return failures;
        }""")
        assert problems == [] and not errors
    finally:
        context.close()


@pytest.mark.parametrize("view,manual", [("front", False), ("plane_yz", False), ("plane_yz", True)])
def test_cross_page_restore_matches_a_resize_before_the_first_draw(browser, page_url, view, manual):
    context, page, errors = _open(browser, page_url, WINDOWS[0], 1)
    try:
        other = context.new_page()
        other.on("pageerror", lambda exc: errors.append(str(exc)))
        other.set_viewport_size({"width": WINDOWS[2][0], "height": WINDOWS[2][1]})
        other.goto(page_url)
        other.wait_for_function("window.__opensciViewer !== undefined", timeout=PAGE_TIMEOUT_MS)
        page.evaluate("name => window.__opensciViewer.setView(name)", view)
        if manual:
            page.locator("#stage canvas").first.hover()
            page.mouse.wheel(0, -120)
            page.wait_for_function("window.__opensciViewer.getCameraPose().auto_frame === null")
        original = page.evaluate(GET_POSE)
        _resize(page, WINDOWS[2])
        expected = page.evaluate(GET_POSE)
        state = other.evaluate(RESTORE_POSE, original)
        assert state["drawn"] and state["controls"]
        actual = other.evaluate(GET_POSE)
        assert actual["auto_frame"] == expected["auto_frame"]
        for key in ("position", "target", "zoom", "near", "far"):
            assert actual[key] == pytest.approx(expected[key], abs=POSE_TOLERANCE)
        if actual["projection"] == "orthographic":
            w, h = other.evaluate(READ_POSE)["css"]
            assert w * state["projection"][0] == pytest.approx(h * state["projection"][5])
            for key in ("left", "right", "bottom", "top"):
                assert actual[key] == pytest.approx(expected[key], abs=POSE_TOLERANCE)
        assert not errors
    finally:
        context.close()


def test_orbit_controls_preserve_a_saved_eye_and_target_one_float_apart(browser, page_url):
    context, page, errors = _open(browser, page_url, WINDOWS[0], 1)
    try:
        for view in ("front", "plane_xy"):
            page.evaluate("name => window.__opensciViewer.setView(name)", view)
            pose = page.evaluate(GET_POSE)
            pose.update(position=[math.nextafter(14.0, math.inf), 2, 3], target=[14, 2, 3], up=[0, 0, 1],
                        auto_frame=None, view=None)
            page.evaluate(RESTORE_POSE, pose)
            actual = page.evaluate(GET_POSE)
            assert actual["target"] == pose["target"] and actual["position"] == pose["position"]
            page.evaluate(RESTORE_POSE, actual)
        # The same rounding can occur on an orthographic refit at a large world offset.
        anchor = [7e16, 2e16, 3e16]
        pose["auto_frame"] = {"min": anchor, "max": [7e16, 2e16 + 4, 3e16], "dir": [1, 0, 0], "up": [0, 0, 1], "aim": anchor}
        page.evaluate(RESTORE_POSE, pose)
        _resize(page, WINDOWS[1])
        actual = page.evaluate(GET_POSE)
        assert actual["target"] == anchor and actual["position"] != anchor
        page.evaluate(RESTORE_POSE, actual)
        assert not errors
    finally:
        context.close()


def test_a_roll_keeps_the_view_restorable_even_at_a_large_offset(browser, page_url):
    context, page, errors = _open(browser, page_url, WINDOWS[1], 1)
    try:
        page.evaluate("() => window.__opensciViewer.setView('plane_yz')")
        pose = page.evaluate(GET_POSE)
        anchor = [6e15, 0, 5e15]
        pose.update(position=[6e15 + 1, 0, 5e15], target=anchor, up=[0, 0, 1], view=None, viewport_aspect=0.3)
        for height in (0, 0.25):
            pose["auto_frame"] = {"min": anchor, "max": [6e15, height, 5e15], "dir": [1, 0, 0], "up": [0, 0, 1], "aim": anchor}
            page.evaluate(RESTORE_POSE, pose)
            before = page.evaluate(GET_POSE)
            for button in ("#roll-plus", "#roll-minus"):
                page.locator(button).click()
                rolled = page.evaluate(GET_POSE)
                assert rolled["target"] == before["target"] and rolled["position"] == before["position"]
                assert rolled["auto_frame"] is None
                page.evaluate(RESTORE_POSE, rolled)
        assert not errors
    finally:
        context.close()


def test_the_up_direction_has_the_same_orbit_for_any_scale(browser, page_url):
    context, page, errors = _open(browser, page_url, WINDOWS[1], 1)
    try:
        page.evaluate("() => window.__opensciViewer.setView('beam_axis')")
        pose = page.evaluate(GET_POSE)
        pose.update(position=[0, -100, 0], target=[0, 0, 0], near=0.1, far=900, auto_frame=None, view=None)
        box = page.locator("#stage canvas").first.bounding_box()
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        eyes = []
        for length in (1, 2, 0.0001, 5e-162, 1e200):
            assert page.evaluate("p => window.__opensciViewer.setCameraPose(p)", {**pose, "up": [0, 0, length]})
            page.mouse.move(x, y)
            page.mouse.down()
            page.mouse.move(x + 68, y, steps=4)
            page.mouse.up()
            eyes.append(page.evaluate(GET_POSE)["position"])
        assert abs(eyes[0][0]) > 1 and abs(eyes[0][2]) < POSE_TOLERANCE
        for eye in eyes[1:]:
            assert eye == pytest.approx(eyes[0], abs=POSE_TOLERANCE)
        assert not errors
    finally:
        context.close()


@pytest.mark.parametrize("view", ["plane_xy", "beam_axis"])
def test_resize_keeps_all_corners_in_depth_even_when_the_aim_is_outside_the_box(browser, page_url, view):
    context, page, errors = _open(browser, page_url, WINDOWS[0], 1)
    try:
        page.evaluate("name => window.__opensciViewer.setView(name)", view)
        pose = page.evaluate(GET_POSE)
        for z, size in ((-100, WINDOWS[1]), (1000, WINDOWS[2])):
            pose["auto_frame"] = {"min": [-1, -1, -1], "max": [1, 1, 1], "dir": [0, 0, 1], "up": [0, 1, 0], "aim": [0, 0, z]}
            assert page.evaluate("p => window.__opensciViewer.setCameraPose(p)", pose)
            _resize(page, size)
            assert page.evaluate(GET_POSE)["target"] == [0, 0, z]
            corners = page.evaluate("""() => {
              const c = window.__opensciViewer.camera, corners = [];
              for (const x of [-1, 1]) for (const y of [-1, 1]) for (const z of [-1, 1])
                corners.push(c.position.clone().set(x, y, z).project(c).toArray());
              return corners;
            }""")
            assert np.max(np.abs(corners)) < 1
        assert not errors
    finally:
        context.close()


def test_an_unsafe_refit_on_resize_preserves_the_last_renderable_camera(browser, page_url):
    context, page, errors = _open(browser, page_url, WINDOWS[0], 1)
    try:
        result = page.evaluate("""() => {
          const v = window.__opensciViewer, pose = v.getCameraPose(), stage = document.getElementById("stage");
          // At this aspect the fit is representable, but a very narrow viewport puts the eye outside WebGL's range.
          pose.auto_frame = {dir: [0, 0, 1], up: [0, 1, 0], aim: null, min: [-3e35, 0, 0], max: [3e35, 1, 1]};
          if (!v.setCameraPose(pose)) return "initial pose rejected";
          v.resize();
          const before = JSON.stringify(v.getCameraPose()), projection = v.camera.projectionMatrix.clone();
          if (v.getCameraPose().position[2] < 1e35) return "initial fit skipped";
          stage.style.width = "1px";
          v.resize();
          if (v.width !== 1) return "stage did not resize";
          if (JSON.stringify(v.getCameraPose()) !== before || !projection.equals(v.camera.projectionMatrix)) return "camera changed";
          if (!v.camera.matrixWorld.elements.every(Number.isFinite)) return "invalid world transform";
          stage.style.width = "";
          v.resize();
          return v.setCameraPose(v.getCameraPose());
        }""")
        assert result is True and not errors
    finally:
        context.close()


def _closed_form(angle: float, elevation: float, roll: float) -> tuple[list[float], list[float]]:
    """The line of sight and screen-up for the six-singlet objective (axis +X, side -Y, lift +Z), by the convention's formulas."""

    a, e, r = (math.radians(v) for v in (angle, elevation, roll))
    direction = np.array([-math.cos(a), -math.cos(e) * math.sin(a), math.sin(e) * math.sin(a)])
    level = np.array([0.0, math.sin(e), math.cos(e)])
    up = level * math.cos(r) + np.cross(direction, level) * math.sin(r)
    return direction.tolist(), up.tolist()


def _assert_pose(got: dict, camera: dict, label: str, angles: tuple[float, float, float] | None = None) -> None:
    """The page's pose is the recorded one (to its rounding), and the closed form of the stated angles (to 1e-9)."""

    assert got["dir"] == pytest.approx(camera["view_direction"], abs=RECORD_TOLERANCE), label
    assert got["up"] == pytest.approx(camera["up"], abs=RECORD_TOLERANCE), label
    if angles is not None:
        direction, up = _closed_form(*angles)
        assert got["dir"] == pytest.approx(direction, abs=POSE_TOLERANCE), label
        assert got["up"] == pytest.approx(up, abs=POSE_TOLERANCE), label


def test_the_pose_is_the_same_in_every_window_size_and_pixel_ratio(browser, page_url, expected):
    seen: dict[tuple, dict] = {}
    for ratio in RATIOS:
        for size in WINDOWS:
            context, page, errors = _open(browser, page_url, size, ratio)
            try:
                for k, (angle, elevation, roll) in enumerate(ANGLES):
                    page.evaluate(SET_CAMERA, {"angle_to_axis_deg": angle, "elevation_deg": elevation, "roll_deg": roll})
                    got = page.evaluate(READ_POSE)
                    label = f"{angle},{elevation},{roll} at {size} x{ratio}"
                    _assert_pose(got, expected[k], label, ANGLES[k])
                    assert math.degrees(math.acos(-got["dir"][0])) == pytest.approx(angle, abs=1e-6), label  # angle to the axis (+X)
                    assert got["dpr"] == ratio and got["ratio"] == ratio and got["kind"] == "PerspectiveCamera"
                    assert got["buffer"] == [got["css"][0] * ratio, got["css"][1] * ratio], label
                    seen.setdefault((angle, elevation, roll), {})[(size, ratio)] = got["target"]
                assert not errors
            finally:
                context.close()
    for key, targets in seen.items():  # the framed centre is the same point everywhere
        first = next(iter(targets.values()))
        for target in targets.values():
            assert target == pytest.approx(first, abs=POSE_TOLERANCE), key


def test_the_address_camera_and_a_resize_keep_the_pose(browser, page_url, expected):
    """``#camera=86,8`` at load, then the window is resized: the line of sight, the screen-up and the centre stay."""

    poses = []
    for ratio in RATIOS:
        context, page, errors = _open(browser, page_url + "#camera=86,8", WINDOWS[0], ratio)
        try:
            for size in WINDOWS:
                page.set_viewport_size({"width": size[0], "height": size[1]})
                page.wait_for_function(f"window.__opensciViewer.width > 0 && Math.abs(window.__opensciViewer.renderer.domElement.width / {ratio} - window.__opensciViewer.width) < 1")
                got = page.evaluate(READ_POSE)
                _assert_pose(got, expected[0], f"resized to {size} x{ratio}", ANGLES[0])
                poses.append(got)
            assert not errors
        finally:
            context.close()
    for got in poses:
        assert got["target"] == pytest.approx(poses[0]["target"], abs=POSE_TOLERANCE)
        assert got["camera_up"] == pytest.approx(poses[0]["camera_up"], abs=POSE_TOLERANCE)


def test_a_stated_eye_distance_fixes_the_eye_position(browser, page_url, expected):
    """``#camera=86,8,0,DISTANCE_MM``: the eye is DISTANCE_MM from the centre on the line of sight in every window and ratio."""

    distance = 450.0
    eyes = []
    for ratio in RATIOS:
        for size in WINDOWS:
            context, page, _ = _open(browser, page_url + f"#camera=86,8,0,{distance:g}", size, ratio)
            try:
                got = page.evaluate(READ_POSE)
                _assert_pose(got, expected[0], f"{size} x{ratio}", ANGLES[0])
                offset = np.array(got["position"]) - np.array(got["target"])
                assert float(np.linalg.norm(offset)) == pytest.approx(distance, abs=1e-9)
                eyes.append(got["position"])
            finally:
                context.close()
    for eye in eyes:
        assert eye == pytest.approx(eyes[0], abs=POSE_TOLERANCE)


READ_PIXELS = """() => {
  const v = window.__opensciViewer; v.renderNow();
  const src = v.renderer.domElement, copy = document.createElement("canvas");
  copy.width = src.width; copy.height = src.height;
  const g = copy.getContext("2d"); g.drawImage(src, 0, 0);
  const data = g.getImageData(0, 0, copy.width, copy.height).data;
  let binary = ""; for (let i = 0; i < data.length; i += 8192) binary += String.fromCharCode.apply(null, data.subarray(i, i + 8192));
  return {width: copy.width, height: copy.height, base64: btoa(binary)};
}"""


def _picture(page) -> np.ndarray:
    """The drawing buffer of the page's canvas, (height, width, 4) uint8."""

    page.wait_for_timeout(300)
    got = page.evaluate(READ_PIXELS)
    return np.frombuffer(base64.b64decode(got["base64"]), dtype=np.uint8).reshape(got["height"], got["width"], 4)


def test_the_picture_at_ratio_2_is_the_picture_at_ratio_1_at_twice_the_pixels(browser, page_url):
    size = WINDOWS[1]
    pictures = {}
    for ratio in RATIOS:
        context, page, _ = _open(browser, page_url + "#camera=86,8", size, ratio)
        try:
            pictures[ratio] = _picture(page)
        finally:
            context.close()
    one, two = pictures[1].astype(float), pictures[2].astype(float)
    assert two.shape[:2] == (one.shape[0] * 2, one.shape[1] * 2)  # twice the pixels, the same CSS size
    reduced = two[: one.shape[0] * 2, : one.shape[1] * 2].reshape(one.shape[0], 2, one.shape[1], 2, -1).mean(axis=(1, 3))
    assert float(np.abs(reduced[:, :, :3] - one[:, :, :3]).mean()) < MAX_MEAN_DIFFERENCE
