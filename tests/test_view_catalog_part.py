"""A reference-pose SKU view must be bound before touching any optional display bytes."""

import json

from test_assembly_catalog_sync import MOUNT, publication as publication
from test_component_micro import inputs as inputs
from test_composition_support import package as package
from test_mechanical_store_sync import _cli
from test_viewer_display_geometry import Assets, _entry, _glb

from os_optics._vendor.shared_contracts.assembly_preview import AppearanceV1
from os_optics.catalog import display_geometry, remote
from os_optics.cli import main
from os_optics.viewer.catalog_part import catalog_part_scene
from os_optics.viewer.display_geometry import StaticDisplay


def test_catalog_view_checks_identity_and_export_rights(publication, monkeypatch, tmp_path):
    publication.install()
    calls = []
    ref, data = _glb(MOUNT, AppearanceV1(base_color_rgb=(.3, .2, .1), finish="METAL"), cacheable=False)

    def open_catalog(**kwargs):
        calls.append(kwargs)
        if kwargs["usage"] == "internal_trial":
            return Assets((publication.version, publication.entry["mechanical_sha256"]),
                          [_entry(MOUNT, ref)], {ref["sha256"]: data}, usage="internal_trial",
                          assembly_sha256=publication.entry["sha256"])

    monkeypatch.setattr(display_geometry, "open_display_catalog", open_catalog)
    monkeypatch.setenv(display_geometry.ENV_DISPLAY_TRIAL_TOKEN, "x" * 40)
    assert _cli("view", "--part", "OS-MECH-UNLISTED", "--fetch-display")[0] == 65
    assert main(["view", "plan", "--part", MOUNT, "--fetch-display"]) == 64
    assert not calls
    args = ("view", "--part", MOUNT, "--fetch-display")
    output = tmp_path / "view"
    assert _cli(*args, "--snapshot", str(output), "--views", "iso", "--size", "320x240")[0] == 0
    summary = json.loads((output / "scene_summary.json").read_bytes())
    assert summary["identity"]["assembly_sha256"] == publication.entry["sha256"]
    part, = [p for items in summary["parts_by_class"].values() for p in items]
    assert part["display_sha256"] == ref["sha256"] and part["display_source"] == "GLB"
    html = tmp_path / "export.html"
    assert _cli(*args, "--write-html", str(html))[0] == 0
    assert ref["sha256"] not in html.read_text(encoding="utf-8")
    assert [call["usage"] for call in calls] == ["internal_trial", "export"]


def test_cached_reference_cannot_cross_an_assembly_only_update(publication, monkeypatch, tmp_path):
    # Only the additional SKU's parent document changes. The mechanical catalog and nested library stay identical.
    p = publication
    ref, data = _glb(MOUNT, AppearanceV1(base_color_rgb=(.3, .2, .1), finish="METAL"))
    initial = p.entry["sha256"]
    index = Assets((p.version, p.entry["mechanical_sha256"]), [_entry(MOUNT, ref)], {},
                   assembly_sha256=initial).catalog.model_dump_json(by_alias=True).encode()
    downloads = []

    def fetch(url, **kwargs):
        assert kwargs["trial_token"] is None
        if url.endswith(".glb"):
            downloads.append(url)
            return 200, {"content-type": "model/gltf-binary"}, data
        assert url.endswith(".json?schema_version=2.0")
        return 200, {"content-type": "application/json"}, index

    def source(name, *args):
        path = tmp_path / name
        assert _cli("view", "--part", MOUNT, *args, "--snapshot", str(path), "--views", "iso", "--size", "320x240")[0] == 0
        summary = json.loads((path / "scene_summary.json").read_bytes())
        assert summary["identity"]["assembly_sha256"] == p.entry["sha256"]
        part, = [p for items in summary["parts_by_class"].values() for p in items]
        return part["display_source"]

    monkeypatch.setattr(remote, "fetch_display", fetch)
    p.install()
    assert source("online", "--fetch-display") == source("offline") == "GLB"
    p.publish(p.data + b"\n")
    assert p.install()["sha256"] != initial
    assert source("changed") == source("refresh", "--fetch-display") == "CATALOG_PRIMITIVES"
    assert len(downloads) == 1


def test_neutral_body_chain_is_independent_and_atomic():
    binding = ("m1.0123456789ab", "b" * 64)
    sku = "OS-MECH-TEST-TRANSLATION"
    identity = dict(kind="TRANSLATION_STAGE", opensci_sku=sku, display_name="Test stage", axis_keys=["X"],
                    visual=[], collision=dict(bounds_mm=[0, 0, 0, 10, 10, 10]))
    app = AppearanceV1(base_color_rgb=(.5, .6, .7), finish="METAL")
    ref, data = _glb(sku, app)
    moving, other = _glb(sku, app, size=(1., 2., 3.))
    entry = _entry(sku, ref)
    entry["bodies"].insert(0, dict(body_key="X", assets=[moving]))
    assets = Assets(binding, [entry], {ref["sha256"]: data, moving["sha256"]: other})
    def scene(row):
        return catalog_part_scene(row, display=StaticDisplay(assets, binding))

    refused, = scene(dict(identity, axis_keys=["Y"])).parts
    assert not assets.reads and refused.facts["display_source"] == "ENVELOPE"
    complete = scene(identity)
    assert [p.facts["display_body_key"] for p in complete.parts] == ["base", "X"]
    assert complete.parts[1].bounds[1].round(4).tolist() == [1., 2., 3.]
    del assets.data[moving["sha256"]]
    fallback, = scene(identity).parts
    assert fallback.facts["display_source"] == "ENVELOPE"
    assert fallback.facts["display_fallback"]


def test_first_view_gets_only_the_bound_part_and_reuses_its_cache(publication, monkeypatch, tmp_path):
    p = publication
    ref, data = _glb(MOUNT, AppearanceV1(base_color_rgb=(.3, .2, .1), finish="METAL"))
    index = Assets((p.version, p.entry["mechanical_sha256"]), [_entry(MOUNT, ref)], {},
                   assembly_sha256=p.entry["sha256"]).catalog.model_dump_json(by_alias=True).encode()
    requests = []

    def serve(url, **kwargs):
        requests.append(url)
        if url.endswith(".glb"):
            assert url.endswith(f"/blobs/{ref['sha256']}.glb")
            return 200, {"content-type": "model/gltf-binary"}, data
        assert url.endswith(f"/{p.version}.json?schema_version=2.0")
        return 200, {"content-type": "application/json"}, index

    monkeypatch.setattr(remote, "fetch_display", serve)
    monkeypatch.delenv("OPENSCI_CATALOG_CHECK_INTERVAL", raising=False)
    for name in ("first", "repeat", "offline"):
        if name == "offline":
            monkeypatch.setenv("OPENSCI_CATALOG_CHECK_INTERVAL", "0")
        out = tmp_path / name
        assert _cli("view", "--part", MOUNT, "--snapshot", str(out), "--views", "iso", "--size", "320x240")[0] == 0
        summary = json.loads((out / "scene_summary.json").read_bytes())
        part, = [p for items in summary["parts_by_class"].values() for p in items]
        assert part["display_source"] == "GLB" and part["display_sha256"] == ref["sha256"]
        assert len(requests) == 2
