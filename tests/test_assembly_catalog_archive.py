"""Read-only replay of explicitly archived assemblies under the same published optical/mechanical pair."""

import json

import pytest

from test_assembly_catalog_cli import ok
from test_assembly_catalog_sync import publication as publication
from test_component_micro import inputs as inputs
from test_composition_support import package as package, request
from test_plan_cli import run
from test_viewer_display_geometry import Assets, _entry, _glb

from os_optics._vendor.shared_contracts.assembly_preview import AppearanceV1
from os_optics.assembly_plan.component_trials import encode
from os_optics.catalog import display_geometry, remote
from os_optics.cli_composition import optical_bytes, planner_for

COMPOSE = ("assembly", "plan", "compose")
ARCHIVE = "OPENSCI_ASSEMBLY_ARCHIVE"


@pytest.fixture
def archive(publication, tmp_path, monkeypatch):
    p = publication
    p.install()
    path, req = tmp_path / "snapshot.json", tmp_path / "request.json"
    req.write_bytes(encode(request()))
    saved = ok(*COMPOSE, "solve", "--request", req, "--out", path)
    old = p.entry
    p.publish(p.data + b"\n")
    p.install()
    index = tmp_path / "approved.json"
    index.write_bytes(encode([old]))
    monkeypatch.setenv(ARCHIVE, str(index))
    return path, saved, req, old, index


def test_historical_reopen_and_view_are_offline_and_only_for_replay(archive, publication, monkeypatch, tmp_path):
    path, saved, req, _, _ = archive
    before = path.read_bytes(), publication.store.state()

    def forbidden(*args, **kwargs):
        pytest.fail("archive replay tried to access service or display assets")

    monkeypatch.setattr(remote, "_get", forbidden)
    monkeypatch.setattr(display_geometry, "open_display_catalog", forbidden)
    monkeypatch.delenv("OPENSCI_CATALOG_CHECK_INTERVAL", raising=False)
    monkeypatch.setattr(remote, "fetch_display", forbidden)
    assert ok(*COMPOSE, "reopen", path) == saved
    html = tmp_path / "archived.html"
    code, _, err = run("view", "--composition", str(path), "--fetch-display", "--write-html", str(html), mechanical=())
    assert code == 0 and html.stat().st_size > 0 and "archived" in err.lower()
    assert (path.read_bytes(), publication.store.state()) == before
    monkeypatch.setenv("OPENSCI_CATALOG_CHECK_INTERVAL", "0")
    # No implicit reuse of the archive when making new decisions.
    assert ok(*COMPOSE, "solve", "--request", req)["bindings"]["library_sha256"] == publication.entry["sha256"]
    assert run(*COMPOSE, "edit", str(path), "--expected-base", saved["digest"], "--request", str(req), mechanical=())[0]
    path.write_bytes(encode(dict(saved, digest="0" * 64)))
    assert run(*COMPOSE, "reopen", str(path), mechanical=())[0]
    assert run("view", "--composition", str(path), "--fetch-display", "--write-html", str(tmp_path / "tamper.html"),
               mechanical=())[0]


def test_approved_archive_remains_usable_after_withdrawal(archive, publication):
    path, saved, _, _, _ = archive
    publication.manifest.pop("assembly_catalog")
    assert publication.install()["outcome"] == "NOT_OFFERED"
    assert ok(*COMPOSE, "reopen", path) == saved


def test_archived_legacy_replay_and_explicit_reviewed_file_are_independent(archive, publication, monkeypatch):
    path, _, _, entry, _ = archive
    pin = entry["sha256"]
    library = publication.store.root / "assembly" / (pin + ".json")
    planner = planner_for(publication.mechanical, optical_bytes(), library=library, pin=pin)
    legacy = planner._replay([request()], legacy_count=1)
    assert legacy["schema_version"] == "1.0"
    path.write_bytes(encode(legacy))
    assert ok(*COMPOSE, "reopen", path) == legacy
    monkeypatch.delenv(ARCHIVE)
    assert ok(*COMPOSE, "reopen", path, "--library", library, "--library-sha256", pin) == legacy
    assert run(*COMPOSE, "reopen", str(path), "--library", str(library), mechanical=())[0]


@pytest.mark.parametrize("case", ["absent", "unapproved", "damaged", "bad_size", "missing", "malformed",
                                  "mechanical", "optical", "version", "duplicate", "relative", "path"])
def test_replay_refuses_untrusted_and_stale_archives(archive, publication, monkeypatch, case):
    path, saved, req, entry, index = archive
    payload = publication.store.root / "assembly" / (entry["sha256"] + ".json")
    if case == "absent":
        monkeypatch.delenv(ARCHIVE)
    elif case == "unapproved":
        index.write_bytes(encode([publication.entry]))
    elif case == "damaged":
        payload.write_bytes(payload.read_bytes()[:-1] + b" ")
    elif case == "missing":
        payload.unlink()
    elif case == "duplicate":
        index.write_bytes(b'[{"size_bytes":1,' + encode(entry)[1:] + b"]")
    elif case == "relative":
        monkeypatch.chdir(index.parent)
        monkeypatch.setenv(ARCHIVE, index.name)
    elif case == "path":
        saved["bindings"]["library_sha256"] = "../outside"
        path.write_bytes(encode(saved))
    else:
        field, value = {
            "bad_size": ("size_bytes", entry["size_bytes"] + 1),
            "malformed": ("sha256", "../outside"),
            "mechanical": ("mechanical_sha256", "0" * 64),
            "optical": ("optical_sha256", "0" * 64),
            "version": ("mechanical_version", "m3.aaaaaaaaaaaa"),
        }[case]
        index.write_bytes(encode([dict(entry, **{field: value})]))
    code, result, _ = run(*COMPOSE, "reopen", str(path), mechanical=())
    assert code and "archiv" in result["error"]["message"].lower()
    # Broken archive configuration cannot prevent work with the active release.
    current = ok(*COMPOSE, "solve", "--request", req)
    path.write_bytes(encode(current))
    assert ok(*COMPOSE, "reopen", path) == current


def test_archive_view_reads_delivered_geometry_offline(archive, publication, tmp_path, monkeypatch):
    path, saved, _, old, _ = archive
    sku = next(row["sku"] for row in saved["design_bom"]["parts"] if row["id"] == "focus.holder")
    ref, data = _glb(sku, AppearanceV1(base_color_rgb=(.3, .2, .1), finish="METAL"))
    binding = publication.version, old["mechanical_sha256"]
    index = Assets(binding, [_entry(sku, ref)], {}, assembly_sha256=old["sha256"]).catalog

    def serve(url, **kwargs):
        if url.endswith(".glb"):
            return 200, {"content-type": "model/gltf-binary"}, data
        return 200, {"content-type": "application/json"}, index.model_dump_json(by_alias=True).encode()

    monkeypatch.setattr(remote, "fetch_display", serve)
    online = display_geometry.open_display_catalog(mechanical_version=binding[0], mechanical_sha256=binding[1], fetch=True)
    online.read(online.catalog.parts[0].bodies[0].assets[0])
    index = Assets(binding, [], {}, assembly_sha256=publication.entry["sha256"]).catalog
    publication.install()

    def forbidden(*args, **kwargs):
        pytest.fail("offline composition replay attempted a download")

    monkeypatch.setattr(remote, "_get", forbidden)
    monkeypatch.setattr(remote, "fetch_display", forbidden)
    monkeypatch.delenv("OPENSCI_CATALOG_CHECK_INTERVAL", raising=False)
    out = tmp_path / "archived"
    ok("view", "--composition", path, "--fetch-display", "--snapshot", out, "--views", "top", "--size", "380x300")
    summary = json.loads((out / "scene_summary.json").read_bytes())
    assert any(part.get("display_sha256") == ref["sha256"]
               for parts in summary["parts_by_class"].values() for part in parts)
