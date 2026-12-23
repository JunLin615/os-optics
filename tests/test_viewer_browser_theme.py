"""The viewer page follows a light or a dark theme, its 3D scene included, and Save PNG keeps the document's look.

Needs a real browser (``playwright`` and a Chromium it can start); skipped where there is none, unless the environment
variable ``OPENSCI_BROWSER_TESTS`` is ``required`` (``scripts/run_browser_tests.py --require``): then a missing playwright
or Chromium fails instead of skipping. Everything is judged on rendered pixels (a page screenshot, or the PNG Save PNG
writes), not on style values alone: a light panel can surround a dark or an empty drawing.

The scene is a real lens system: the six-singlet objective with one collimated beam per field, each field at its own
wavelength, so violet and blue (which need a casing on the dark stage) and cyan, green, yellow and red (which a light stage
washes out unless they are deepened) are all drawn. Expected, chosen before running:

* each theme draws the whole page: panels and stage light (median luminance >= 0.85) or dark (<= 0.1), in English and
  Chinese, at several window sizes and two device pixel ratios (browser scale simulation, not a native display);
* every beam keeps its wavelength's hue (within ``HUE_TOLERANCE_DEG``) and stands out by at least ``MIN_BEAM_CONTRAST``
  against the stage where it is drawn: on the light stage by its own deepened colour, on the dark stage by its colour or
  its light casing; the deepened colour is the one ``deepened`` below computes from ``viewer.shading``;
* a theme set on ``<html data-os-optics-theme>`` (what a host such as the Kit does) is applied in place: the camera, the
  selection, the hidden layers and the page stay, no shader program is built, and ``data-os-optics-theme-applied`` follows;
  with no theme set the page follows the system and ``?theme=``;
* Save PNG writes the same pixels in both themes: the document's own look, which is the dark look of this view.

    uv run --with playwright python -m pytest tests/test_viewer_browser_theme.py
    python scripts/run_browser_tests.py [--require]
"""

from __future__ import annotations

import base64
import colorsys
import os
from pathlib import Path

import numpy as np
import pytest
from six_singlets import six_singlet_project

from os_optics.cli import main as cli_main
from os_optics.local import run_optical_project
from os_optics.viewer import shading

#: ``OPENSCI_BROWSER_TESTS=required``: a missing playwright or Chromium is a failure, not a skip.
REQUIRED = os.environ.get("OPENSCI_BROWSER_TESTS", "").strip().lower() == "required"
if REQUIRED:
    from playwright import sync_api  # (absent: the module fails to import, every test errors)
else:
    sync_api = pytest.importorskip("playwright.sync_api")

#: One collimated beam per field angle, each at its own wavelength (nm).
FIELDS_DEG = (-7.5, -4.5, -1.5, 1.5, 4.5, 7.5)
WAVELENGTHS_NM = (405.0, 440.0, 488.0, 532.0, 589.0, 633.0)
WAIST_MM = 3.0
CAMERA = "#camera=90,90"  # square-on to the plane the fields fan out in
#: ``(window width, height)`` in CSS pixels; the narrowest puts the panel under the drawing.
WINDOWS = ((1400, 900), (960, 720), (700, 500))
LANGUAGES = {"en": "Save PNG", "zh-CN": "保存 PNG"}
CHROMIUM_ARGS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]
PAGE_TIMEOUT_MS = 60_000
SWITCH_TIMEOUT_MS = 10_000  # a theme switch is applied within a frame or two; this only bounds a page that never applies it
MIN_BEAM_CONTRAST = shading.MIN_BEAM_CONTRAST
TEXT_CONTRAST = 4.5  # WCAG 2 AA for body text
LIGHT_MIN_LUMINANCE = 0.85
DARK_MAX_LUMINANCE = 0.1
HUE_TOLERANCE_DEG = 8.0
SATURATED = 0.5  # a pixel at least this saturated (HSV) has a hue to compare
ALONG_FIRST_STRETCH = 0.3  # where a beam is sampled: this far from its source towards the first lens, in free space
SCREENSHOT_DIR = os.environ.get("OS_OPTICS_VIEWER_SCREENSHOT_DIR")  # optional: keep the screenshots

APPLIED = "document.documentElement.getAttribute('data-os-optics-theme-applied')"
READ_BEAMS = """(fraction) => {
  const v = window.__opensciViewer, c = v.camera, V = c.position.constructor, rect = v.renderer.domElement.getBoundingClientRect();
  v.renderNow();
  return v.doc.beams.map((b) => {
    const run = b.runs.find((r) => r.role === "PRIMARY");
    const a = new V().fromArray(run.points[0]), z = new V().fromArray(run.points[1]);
    const p = a.clone().lerp(z, fraction).project(c);
    return {id: b.id, wavelength_nm: b.wavelength_nm, rgb: b.rgb, look: v.look ? v.look.beams[b.id] : null,
            x: rect.left + (p.x + 1) / 2 * rect.width, y: rect.top + (1 - p.y) / 2 * rect.height};
  });
}"""
READ_STATE = """() => {
  const v = window.__opensciViewer;
  return {position: v.camera.position.toArray(), target: v.controls.target.toArray(), up: v.camera.up.toArray(),
          selected: v.selected ? v.selected.entry.doc.id : null, hiddenRoles: Object.assign({}, v.hiddenRoles),
          hiddenClasses: Object.assign({}, v.hiddenClasses), labelMode: v.labelMode, programs: v.renderer.info.programs.length,
          marker: window.__themeMarker || null};
}"""
READ_BUFFER = """() => {
  const v = window.__opensciViewer; v.renderNow();
  const src = v.renderer.domElement, copy = document.createElement("canvas");
  copy.width = src.width; copy.height = src.height;
  const g = copy.getContext("2d"); g.drawImage(src, 0, 0);
  const data = g.getImageData(0, 0, copy.width, copy.height).data;
  let binary = ""; for (let i = 0; i < data.length; i += 8192) binary += String.fromCharCode.apply(null, data.subarray(i, i + 8192));
  return {width: copy.width, height: copy.height, base64: btoa(binary)};
}"""
DECODE_PNG = """async (b64) => {
  const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
  const image = await createImageBitmap(new Blob([bytes], {type: "image/png"}), {colorSpaceConversion: "none", premultiplyAlpha: "none"});
  const canvas = new OffscreenCanvas(image.width, image.height), g = canvas.getContext("2d");
  g.drawImage(image, 0, 0);
  const data = g.getImageData(0, 0, image.width, image.height).data;
  let binary = ""; for (let i = 0; i < data.length; i += 8192) binary += String.fromCharCode.apply(null, data.subarray(i, i + 8192));
  return {width: image.width, height: image.height, base64: btoa(binary)};
}"""


@pytest.fixture(scope="module")
def page_file(tmp_path_factory) -> Path:
    project = six_singlet_project(FIELDS_DEG, waist_mm=WAIST_MM)
    sources = [c for c in project["components"] if c["optical_role"] == "source"]
    for component, wavelength in zip(sources, WAVELENGTHS_NM, strict=True):
        component["source_model"]["wavelength_nm"] = wavelength
    out = tmp_path_factory.mktemp("theme")
    run_optical_project(project).write_artifacts(out / "run")
    assert cli_main(["view", str(out / "run"), "--write-html", str(out / "view.html")]) == 0
    return out / "view.html"


@pytest.fixture(scope="module")
def page_url(page_file) -> str:
    return page_file.as_uri()


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        if not Path(playwright.chromium.executable_path).is_file():
            missing = f"no Chromium for playwright at {playwright.chromium.executable_path}"
            if REQUIRED:
                pytest.fail(f"{missing} (OPENSCI_BROWSER_TESTS=required; install it: python -m playwright install chromium)")
            pytest.skip(missing)
        chromium = playwright.chromium.launch(args=CHROMIUM_ARGS)
        yield chromium
        chromium.close()


def _open(browser, url: str, *, scheme: str = "light", size=WINDOWS[0], ratio: int = 1, lang: str = "en"):
    context = browser.new_context(viewport={"width": size[0], "height": size[1]}, device_scale_factor=ratio, color_scheme=scheme,
                                  locale=lang, accept_downloads=True)
    page = context.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.goto(url)
    page.wait_for_function("window.__opensciViewer !== undefined", timeout=PAGE_TIMEOUT_MS)
    page.evaluate("window.__themeMarker = Math.random()")
    return context, page, errors


def _pixels(page, png: bytes) -> np.ndarray:
    """A PNG's pixels, (height, width, 4) uint8, decoded by the browser without colour conversion."""

    got = page.evaluate(DECODE_PNG, base64.b64encode(png).decode("ascii"))
    return np.frombuffer(base64.b64decode(got["base64"]), dtype=np.uint8).reshape(got["height"], got["width"], 4)


def _keep_png(name: str, png: bytes) -> None:
    """Keep the bytes we checked, even when Playwright downloads to a different drive."""

    if SCREENSHOT_DIR:
        directory = Path(SCREENSHOT_DIR)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{name}.png").write_bytes(png)


def _screen(page, name: str) -> np.ndarray:
    """What the page shows, in CSS pixels (height, width, 3) floats in [0, 1]."""

    page.wait_for_timeout(200)
    png = page.screenshot(scale="css")
    _keep_png(name, png)
    return _pixels(page, png)[:, :, :3].astype(float) / 255.0


def _luminance(pixels: np.ndarray) -> np.ndarray:
    linear = np.where(pixels <= 0.04045, pixels / 12.92, ((pixels + 0.055) / 1.055) ** 2.4)
    return linear @ np.asarray(shading.LUMINANCE_WEIGHTS)


def _box(page, selector: str) -> tuple[int, int, int, int]:
    b = page.locator(selector).first.bounding_box()
    return int(b["x"]), int(b["y"]), int(b["x"] + b["width"]), int(b["y"] + b["height"])


def _region(image: np.ndarray, box) -> np.ndarray:
    x0, y0, x1, y1 = box
    return image[max(y0, 0):y1, max(x0, 0):x1].reshape(-1, 3)


def _hue(rgb) -> float:
    return colorsys.rgb_to_hsv(*rgb)[0] * 360.0


def _hue_gap(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def deepened(rgb, paper) -> list[float]:
    """The light stage's ink for a beam colour, from viewer.shading: the same hue, its value scaled by the largest factor that
    keeps ``MIN_BEAM_CONTRAST`` against ``paper``, rounded down to 8-bit steps; a colour that already stands out is kept."""

    if shading.contrast(rgb, paper) >= MIN_BEAM_CONTRAST:
        return list(rgb)
    low, high = 0.0, 1.0
    for _ in range(40):
        mid = (low + high) / 2.0
        low, high = (mid, high) if shading.contrast([c * mid for c in rgb], paper) >= MIN_BEAM_CONTRAST else (low, mid)
    return [np.floor(c * low * 255.0) / 255.0 for c in rgb]


def _assert_theme_drawn(page, theme: str, name: str) -> None:
    """The screenshot shows the theme everywhere: panels, stage, beams (hue and contrast), glass outlines and legend swatches;
    then the page says so (``data-os-optics-theme-applied``, ``themeSupport``) and its beam colours are the ones expected."""

    image = _screen(page, name)
    light = theme == "light"

    def follows(region, what):
        median = float(np.median(_luminance(region)))
        assert (median >= LIGHT_MIN_LUMINANCE) if light else (median <= DARK_MAX_LUMINANCE), f"{name}: {what} median luminance {median:.3f}"

    stage = _box(page, "#stage")
    follows(_region(image, stage), "3D stage")
    follows(_region(image, _box(page, "header")), "toolbar")
    follows(_region(image, _box(page, "aside")), "side panel")
    for selector in ("header h1", "aside h2", "#footer span"):  # the text stands out against its panel
        ink, panel = page.evaluate("""(s) => { const e = document.querySelector(s), p = e.closest("header, aside, footer");
          return [getComputedStyle(e).color, getComputedStyle(p).backgroundColor]; }""", selector)
        ink_rgb, panel_rgb = ([int(v) / 255 for v in c[c.index("(") + 1:c.index(")")].split(",")[:3]] for c in (ink, panel))
        assert shading.contrast(ink_rgb, panel_rgb) >= TEXT_CONTRAST, (name, selector)

    beams = page.evaluate(READ_BEAMS, ALONG_FIRST_STRETCH)
    for beam in beams:
        x, y = round(beam["x"]), round(beam["y"])
        assert stage[0] < x < stage[2] and stage[1] < y < stage[3], (name, beam["id"])
        # the stage's colour at this height (the dark stage is a vertical gradient), at its left edge, left of every source
        backdrop = np.median(image[y - 2:y + 3, stage[0] + 1:stage[0] + 6].reshape(-1, 3), axis=0)
        window = image[y - 1:y + 2, x - 1:x + 2].reshape(-1, 3)
        core = max(window, key=lambda p: colorsys.rgb_to_hsv(*p)[1])
        label = f"{name}: {beam['wavelength_nm']} nm at ({x}, {y}) core {np.round(core * 255)}"
        assert colorsys.rgb_to_hsv(*core)[1] >= SATURATED, label
        assert _hue_gap(_hue(core), _hue(beam["rgb"])) <= HUE_TOLERANCE_DEG, label  # the wavelength's own hue
        if light:
            assert shading.contrast(core, backdrop) >= MIN_BEAM_CONTRAST, label  # the ink itself stands out
        else:
            around = image[y - 8:y + 9, x - 8:x + 9].reshape(-1, 3)
            best = max(shading.contrast(p, backdrop) for p in around)
            assert best >= MIN_BEAM_CONTRAST, label  # its colour, or its casing where the colour alone is too dark
    # the outline of the first lens, above the beams, stands out against the stage
    lens = page.evaluate("""() => { const v = window.__opensciViewer, p = v.parts.find((q) => q.doc.id === "L1");
      const r = v.renderer.domElement.getBoundingClientRect(), V = v.camera.position.constructor, b = p.box;
      const xs = [], ys = [];
      for (let i = 0; i < 8; i++) { const q = new V(i & 1 ? b.max.x : b.min.x, i & 2 ? b.max.y : b.min.y, i & 4 ? b.max.z : b.min.z).project(v.camera);
        xs.push(r.left + (q.x + 1) / 2 * r.width); ys.push(r.top + (1 - q.y) / 2 * r.height); }
      return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)]; }""")
    x0, y0, x1, y1 = (round(v) for v in lens)
    band = image[y0 - 2:y0 + max((y1 - y0) // 4, 4), x0 - 2:x1 + 3].reshape(-1, 3)
    stage_colour = np.median(image[y0 - 2:y0 + max((y1 - y0) // 4, 4), stage[0]:stage[0] + 20].reshape(-1, 3), axis=0)
    assert max(shading.contrast(p, stage_colour) for p in band) >= MIN_BEAM_CONTRAST, f"{name}: glass outline"
    # every wavelength's legend swatch stands out against the panel (its colour, or its casing), scrolled into view
    swatches = page.locator("#beam-legend .legend-row.count .swatch")
    assert swatches.count() == len(WAVELENGTHS_NM), name
    for k in range(swatches.count()):
        swatch = swatches.nth(k)
        row = swatch.locator("xpath=..")
        row.scroll_into_view_if_needed()
        shot = _pixels(page, row.screenshot(scale="css"))[:, :, :3].astype(float) / 255.0
        r, b = row.bounding_box(), swatch.bounding_box()
        cx, cy = round(b["x"] + b["width"] / 2 - r["x"]), round(b["y"] + b["height"] / 2 - r["y"])
        panel = np.median(shot.reshape(-1, 3), axis=0)
        around = shot[max(cy - 2, 0):cy + 3, max(cx - 3, 0):cx + 4].reshape(-1, 3)
        assert max(shading.contrast(p, panel) for p in around) >= MIN_BEAM_CONTRAST, f"{name}: legend swatch {k}"

    assert page.evaluate(APPLIED) == theme, name
    assert page.evaluate("window.__opensciViewer.themeSupport") == 1, name
    look = page.evaluate("window.__opensciViewer.look")
    paper = max((look["backdrop"]["top"], look["backdrop"]["bottom"]), key=shading.luminance)
    for beam in beams:  # the colours drawn: deepened on the light stage (as viewer.shading computes it), the document's on the dark
        if light:
            assert beam["look"] == {"rgb": pytest.approx(deepened(beam["rgb"], paper), abs=1e-9), "casing": False}, (name, beam["id"])
        else:
            assert beam["look"] == {"rgb": beam["rgb"], "casing": shading.contrast(beam["rgb"], paper) < MIN_BEAM_CONTRAST}, (name, beam["id"])


@pytest.mark.parametrize("theme", ("light", "dark"))
@pytest.mark.parametrize("lang", sorted(LANGUAGES))
def test_each_theme_draws_the_whole_page_at_every_size(browser, page_url, theme, lang):
    """The system's preference decides with no other request; in English and Chinese, at three window sizes and ratio 1."""

    for size in WINDOWS:
        context, page, errors = _open(browser, page_url + CAMERA, scheme=theme, size=size, lang=lang)
        try:
            assert page.evaluate("document.documentElement.lang") == lang
            assert page.locator("#snapshot").inner_text() == LANGUAGES[lang]
            _assert_theme_drawn(page, theme, f"{theme}-{lang}-{size[0]}x{size[1]}")
            assert not errors
        finally:
            context.close()


@pytest.mark.parametrize("theme", ("light", "dark"))
def test_each_theme_holds_at_device_pixel_ratio_2(browser, page_url, theme):
    """A 2x display (simulated by the browser's device scale factor, not a native high-density screen)."""

    context, page, errors = _open(browser, page_url + CAMERA, scheme=theme, size=WINDOWS[1], ratio=2)
    try:
        _assert_theme_drawn(page, theme, f"{theme}-en-{WINDOWS[1][0]}x{WINDOWS[1][1]}-x2")
        assert not errors
    finally:
        context.close()


def test_a_host_theme_switches_in_place_and_the_system_decides_without_one(browser, page_url):
    """The host sets <html data-os-optics-theme> and changes it: nothing but the look changes; without it the system decides."""

    context, page, errors = _open(browser, page_url + CAMERA, scheme="light")
    try:
        page.evaluate("""() => { const v = window.__opensciViewer;
          v.select({kind: "part", entry: v.parts.find((p) => p.doc.id === "L3"), surface: null});
          v.hiddenRoles.PUPIL = true; v.applyVisibility(); v.setCamera({angle_to_axis_deg: 70, elevation_deg: 60, roll_deg: 10}); }""")
        page.evaluate("() => { const v = window.__opensciViewer; v.controls.target.x += 3; v.controls.update(); v.renderNow(); }")
        before = page.evaluate(READ_STATE)
        assert before["selected"] == "L3" and before["hiddenRoles"]["PUPIL"] is True
        for theme in ("dark", "light", "dark"):
            page.evaluate(f"document.documentElement.setAttribute('data-os-optics-theme', '{theme}')")
            page.wait_for_function(f"{APPLIED} === '{theme}'", timeout=SWITCH_TIMEOUT_MS)
            after = page.evaluate(READ_STATE)
            assert after == before, theme  # camera, selection, hidden layers, label mode, page; and no shader program built
            stage = np.median(_luminance(_region(_screen(page, f"switched-{theme}"), _box(page, "#stage"))))
            assert (stage >= LIGHT_MIN_LUMINANCE) if theme == "light" else (stage <= DARK_MAX_LUMINANCE), theme
        page.emulate_media(color_scheme="light")  # the host's dark holds against the system
        page.wait_for_timeout(200)
        assert page.evaluate(APPLIED) == "dark"
        page.evaluate("document.documentElement.removeAttribute('data-os-optics-theme')")  # no host theme: the system's
        page.wait_for_function(f"{APPLIED} === 'light'", timeout=SWITCH_TIMEOUT_MS)
        page.emulate_media(color_scheme="dark")
        page.wait_for_function(f"{APPLIED} === 'dark'", timeout=SWITCH_TIMEOUT_MS)
        _assert_theme_drawn(page, "dark", "system-dark-after-switches")
        assert page.evaluate(READ_STATE)["marker"] == before["marker"]
        assert not errors
    finally:
        context.close()


@pytest.mark.parametrize(("query", "preset", "expected"), [
    ("?theme=dark", None, "dark"),  # the address asks, against a light system
    ("?theme=sepia", None, "light"),  # not a theme: the system's
    ("?theme=light", "dark", "dark"),  # a host's theme set before the page ran wins over the address
])
def test_the_address_and_a_host_theme_set_before_the_page_runs(browser, page_file, query, preset, expected, tmp_path):
    url = page_file.as_uri()
    if preset:  # as a host's script in the page's head does, before the first paint and before the viewer's script
        html = page_file.read_text(encoding="utf-8")
        script = f"<script>document.documentElement.setAttribute('data-os-optics-theme', '{preset}')</script>"
        (tmp_path / "hosted.html").write_text(html.replace("<head>", "<head>" + script, 1), encoding="utf-8")
        url = (tmp_path / "hosted.html").as_uri()
    context, page, errors = _open(browser, url + query + CAMERA, scheme="light")
    try:
        assert page.evaluate(APPLIED) == expected
        stage = np.median(_luminance(_region(_screen(page, f"address{query.replace('?', '-')}-{preset}"), _box(page, "#stage"))))
        assert (stage >= LIGHT_MIN_LUMINANCE) if expected == "light" else (stage <= DARK_MAX_LUMINANCE)
        assert not errors
    finally:
        context.close()


def test_save_png_writes_the_document_look_in_both_themes(browser, page_url):
    """The saved picture is pixel for pixel the same in the light and the dark theme: the document's look (here its dark backdrop
    and its own beam colours), which is what the dark theme shows; the light page goes on showing light."""

    context, page, errors = _open(browser, page_url + CAMERA, scheme="light")
    try:
        saved = {}
        for theme in ("light", "dark"):
            page.evaluate(f"document.documentElement.setAttribute('data-os-optics-theme', '{theme}')")
            page.wait_for_function(f"{APPLIED} === '{theme}'", timeout=SWITCH_TIMEOUT_MS)
            with page.expect_download() as download:
                page.click("#snapshot")
            png = Path(download.value.path()).read_bytes()
            saved[theme] = _pixels(page, png)
            _keep_png(f"save-png-in-{theme}", png)
            shown = page.evaluate(READ_BUFFER)
            shown = np.frombuffer(base64.b64decode(shown["base64"]), dtype=np.uint8).reshape(shown["height"], shown["width"], 4)
            stage = float(np.median(_luminance(shown[:, :, :3].reshape(-1, 3) / 255.0)))
            assert (stage >= LIGHT_MIN_LUMINANCE) if theme == "light" else (stage <= DARK_MAX_LUMINANCE), theme  # the page keeps its theme
            if theme == "dark":
                assert np.array_equal(saved["dark"], shown), "the dark look of an Optical Simulation View is its document's look"
        assert saved["light"].shape == saved["dark"].shape
        assert np.array_equal(saved["light"], saved["dark"])
        backdrop = page.evaluate("window.__opensciViewer.doc.shading.backdrop")
        assert backdrop["dark"] is True
        assert saved["light"][0, 0, :3] == pytest.approx([round(c * 255) for c in backdrop["top"]], abs=2)  # the document's own backdrop
        assert not errors
    finally:
        context.close()


def test_iso_labels_stay_on_the_canvas_when_the_pane_resizes(browser, tmp_path):
    """The expander's output marker approaches the right edge of the narrow Inspect pane."""

    from catalog_store_helpers import REAL_CATALOG
    from os_optics.local import example_project_of_kind

    project = example_project_of_kind("beam_expander", REAL_CATALOG)
    run_optical_project(project, catalog=REAL_CATALOG, output_dir=tmp_path / "run")
    html = tmp_path / "view.html"
    assert cli_main(["view", str(tmp_path / "run"), "--write-html", str(html)]) == 0
    context, page, errors = _open(browser, html.as_uri(), size=(1280, 950))
    try:
        for theme in ("light", "dark"):
            # A pointer interaction takes over the camera. Refit the preset before each resize sequence.
            page.evaluate("window.__opensciViewer.setView('iso')")
            page.evaluate("(t) => document.documentElement.setAttribute('data-os-optics-theme', t)", theme)
            page.wait_for_function(f"{APPLIED} === '{theme}'", timeout=SWITCH_TIMEOUT_MS)
            for width in (554, 365, 1280, 539):
                page.set_viewport_size({"width": width, "height": 850})
                page.wait_for_function("window.__opensciViewer.width === document.querySelector('#stage').clientWidth")
                boxes = page.evaluate("""() => {
                  const canvas = window.__opensciViewer.renderer.domElement.getBoundingClientRect();
                  return Array.from(document.querySelectorAll("#labels .label"), el => {
                    // Measure the actual text separately. The leader extends outside the label by design.
                    const range = document.createRange();
                    range.selectNodeContents(el);
                    return [el.textContent, ...[el.getBoundingClientRect(), range.getBoundingClientRect()].map(r =>
                      [r.left - canvas.left, r.top - canvas.top, canvas.right - r.right, canvas.bottom - r.bottom,
                       r.width, r.height])];
                  });
                }""")
                assert {box[0] for box in boxes} == {"SRC", "L1", "L2", "output"}
                for name, frame, text in boxes:
                    for left, top, right, bottom, w, h in (frame, text):
                        assert w > 0 and h > 0, (theme, width, name)
                        assert min(left, top, right, bottom) >= 0, (theme, width, name, boxes)
            page.locator("#labels .label", has_text="output").click()
            assert page.evaluate(READ_STATE)["selected"] == "output"
        assert not errors
    finally:
        context.close()


def test_crowded_zx_labels_remain_individually_clickable(browser, page_url):
    """In the ZX view the six field markers have nearly coincident projections."""

    context, page, errors = _open(browser, page_url, size=(365, 660))
    try:
        page.evaluate("window.__opensciViewer.setView('plane_zx')")
        for width, height in ((365, 660), (539, 650)):
            page.set_viewport_size({"width": width, "height": height})
            page.wait_for_function("window.__opensciViewer.width === document.querySelector('#stage').clientWidth")
            labels = page.evaluate("""() => {
              const viewer = window.__opensciViewer;
              viewer.renderNow();
              const canvas = viewer.renderer.domElement.getBoundingClientRect();
              return Array.from(document.querySelectorAll("#labels .label"), el => {
                const r = el.getBoundingClientRect();
                const hit = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
                return [el.textContent, r.width > 0 && r.height > 0 && r.left >= canvas.left &&
                        r.top >= canvas.top && r.right <= canvas.right && r.bottom <= canvas.bottom, hit === el];
              });
            }""")
            assert {f"FIELD{i}" for i in range(6)} <= {name for name, _, _ in labels}
            assert all(inside and clickable for _, inside, clickable in labels), (width, labels)
        assert not errors
    finally:
        context.close()


def test_an_assembly_view_follows_the_theme_and_saves_its_own_light_look(browser, tmp_path):
    """The assembly's document look is light: the dark theme draws it on the dark stage, Save PNG writes the same light picture
    in both themes."""

    from os_optics.assembly import load_assembly_preview
    from os_optics.viewer import assembly_view_scene, view_document
    from os_optics.viewer.page import standalone_html

    preview = Path(__file__).resolve().parent / "fixtures/assembly_preview/reference.assembly-preview.zip"
    (tmp_path / "assembly.html").write_bytes(standalone_html(view_document(assembly_view_scene(load_assembly_preview(preview)))))
    context, page, errors = _open(browser, (tmp_path / "assembly.html").as_uri(), scheme="dark")
    try:
        saved, shown = {}, {}
        for theme in ("dark", "light"):
            page.evaluate(f"document.documentElement.setAttribute('data-os-optics-theme', '{theme}')")
            page.wait_for_function(f"{APPLIED} === '{theme}'", timeout=SWITCH_TIMEOUT_MS)
            stage = np.median(_luminance(_region(_screen(page, f"assembly-{theme}"), _box(page, "#stage"))))
            assert (stage >= LIGHT_MIN_LUMINANCE) if theme == "light" else (stage <= DARK_MAX_LUMINANCE), theme
            with page.expect_download() as download:
                page.click("#snapshot")
            saved[theme] = _pixels(page, Path(download.value.path()).read_bytes())
            got = page.evaluate(READ_BUFFER)
            shown[theme] = np.frombuffer(base64.b64decode(got["base64"]), dtype=np.uint8).reshape(got["height"], got["width"], 4)
        assert np.array_equal(saved["dark"], saved["light"])
        backdrop = page.evaluate("window.__opensciViewer.doc.shading.backdrop")
        assert backdrop["dark"] is False
        assert saved["dark"][0, 0, :3] == pytest.approx([round(c * 255) for c in backdrop["top"]], abs=2)  # the document's own backdrop
        assert float(np.median(_luminance(shown["dark"][:, :, :3].reshape(-1, 3) / 255.0))) <= DARK_MAX_LUMINANCE
        assert not errors
    finally:
        context.close()
