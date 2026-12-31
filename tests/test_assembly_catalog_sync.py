"""A public mechanical release may supply independently reviewed, non-ordinary assembly choices."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from catalog_service_stub import CatalogServiceState
from catalog_store_helpers import FIXTURE_CATALOG
from test_composition_support import MOUNT, inputs as inputs, package as package, request, sha
from test_mechanical_store_sync import _cli
from test_plan_lens_seat import packed
from os_optics.assembly_plan.component_trials import encode
from os_optics.assembly_plan.composition import CompositionPlanner
from os_optics.catalog import CatalogError, remote, service
from os_optics.catalog.assembly_catalog import load_assembly_catalog, load_assembly_catalog_for_sha
from os_optics.catalog.mechanical import MechanicalStore, resolve_sources

HOST = "https://catalog.invalid"
MANIFEST = HOST + "/api/v1/catalog/mechanical"
OPTICAL = FIXTURE_CATALOG.read_bytes()


class Publication:
    def __init__(self, mechanical, data):
        self.store = MechanicalStore.from_environment()
        self.service = CatalogServiceState()
        self.service.publish(OPTICAL)
        self.mechanical = mechanical
        self.version = self.service.publish_mechanical(mechanical)["mechanical_version"]
        self.manifest = self.service.mechanical_manifest()
        self.downloads = []
        self.publish(data)

    def publish(self, data):
        self.data = data
        self.entry = dict(schema_version="1.0", mechanical_version=self.version, mechanical_sha256=sha(self.mechanical),
                          optical_sha256=sha(OPTICAL), sha256=sha(data), size_bytes=len(data))
        self.manifest["assembly_catalog"] = self.entry

    def get(self, url, headers, timeout, limit):
        if url == HOST + "/api/v1/catalog":
            return 200, {}, encode(self.service.manifest())
        if url == HOST + "/api/v1/catalog/releases/" + self.service.current:
            return 200, {}, OPTICAL
        if url == MANIFEST:
            assert headers["X-OpenSci-Assembly-Catalog"] == "1.0"
            assert headers["X-OpenSci-Mechanical-Schema"] == "1.3"
            return self.service.mechanical_status, {}, encode(self.manifest)
        if url == MANIFEST + f"/{self.version}.json":
            return 200, {}, self.mechanical
        assert url == MANIFEST + "/assembly/" + self.entry["sha256"] + ".json"
        assert headers["Accept-Encoding"] == "identity" and limit == self.entry["size_bytes"]
        self.downloads.append(url)
        return 200, {}, self.data

    def install(self):
        code, report = _cli("catalog", "sync")
        assert code == 0, report
        return report["mechanical"]["assembly_catalog"]


@pytest.fixture
def publication(empty_catalog_store, monkeypatch, package):
    raw, inputs = package
    # Repin the synthetic component to the normal optical fixture used by catalog sync.
    doc = json.loads(inputs)
    doc["bindings"]["optical_sha256"] = sha(OPTICAL)
    (child,) = doc["libraries"].values()
    child = encode(dict(json.loads(child), optical_sha256=sha(OPTICAL)))
    doc["libraries"] = {sha(child): child.decode()}
    service = Publication(raw, encode(doc))
    monkeypatch.setenv("OPENSCI_CATALOG_URL", HOST)
    monkeypatch.setattr(remote, "_get", service.get)
    monkeypatch.setattr(remote, "fetch_display", lambda *args, **kwargs: (404, {}, b""))
    return service


def test_assembly_cache_can_commit_a_long_digest_path_and_reopen_it(publication, monkeypatch, tmp_path):
    # Keep the ordinary store short enough for Windows while the assembly's temporary filename exceeds MAX_PATH.
    root = tmp_path / ("x" * max(1, 150 - len(str(tmp_path))))
    monkeypatch.setenv("OPENSCI_CATALOG_DIR", str(root))
    assert publication.install()["outcome"] == "DOWNLOADED"
    assert publication.install()["outcome"] == "ALREADY_STORED"
    assert load_assembly_catalog(publication.mechanical) == (publication.data, publication.entry["sha256"])
    assert len(publication.downloads) == 1


def test_catalog_sync_loads_the_additional_choice_once_and_can_replay_offline(publication, monkeypatch):
    p = publication
    assert p.install() == dict(p.entry, outcome="DOWNLOADED", recipes=1, identities=1)
    assert p.install()["outcome"] == "ALREADY_STORED"
    assert len(p.downloads) == 1
    assert service.mechanical_status()["assembly_catalog"] == p.entry
    assert service.check_mechanical()["up_to_date"]
    assert service.verify_mechanical()["ok"]
    assert MOUNT not in {part.opensci_sku for part in resolve_sources().opensci.document.identities}
    monkeypatch.setattr(remote, "_get", lambda *_: pytest.fail("unexpected network request"))
    data, pin = load_assembly_catalog_for_sha(sha(p.mechanical))
    assert (data, pin) == (p.data, sha(p.data)) == load_assembly_catalog(p.mechanical, OPTICAL)
    assert load_assembly_catalog(p.mechanical + b" ", OPTICAL) is None
    assert load_assembly_catalog(p.mechanical, OPTICAL + b" ") is None
    planner = CompositionPlanner(p.mechanical, OPTICAL, data, trusted_sha256=pin)
    trial = planner.solve(request())
    assert planner.reopen(trial) == trial and not trial["purchase_bom"]


@pytest.mark.parametrize("withdraw", ["old-service", "not-offered"])
def test_withdrawal_preserves_local_inputs_for_the_same_pair(publication, withdraw):
    p = publication
    p.install()
    p.manifest.pop("assembly_catalog")
    if withdraw == "not-offered":
        p.service.mechanical_status = 404
    else:
        assert service.check_mechanical()["up_to_date"]
    assert p.install()["outcome"] == "NOT_OFFERED"
    assert load_assembly_catalog(p.mechanical) == (p.data, sha(p.data))
    assert p.store.active_version() == p.version
    p.publish(p.data)
    p.service.mechanical_status = 200
    assert p.install()["outcome"] == "ALREADY_STORED"
    assert len(p.downloads) == 1


def test_recovery_and_temporary_outage_do_not_reset_assembly_selection(publication):
    p = publication
    p.install()
    p.manifest.pop("assembly_catalog")
    assert service.sync_mechanical(p.version)["assembly_catalog"]["outcome"] == "SKIPPED"
    p.service.mechanical_status = 503
    assert service.sync_mechanical()["outcome"] == "UNAVAILABLE"
    assert load_assembly_catalog(p.mechanical) == (p.data, sha(p.data))


@pytest.mark.parametrize("damage", ["size", "digest", "base", "version", "optical", "path", "unsupported"])
def test_invalid_manifest_never_requests_an_extension(publication, damage):
    p = publication
    p.entry.update({
        "size": {"size_bytes": 16 * 1024 * 1024 + 1},
        "digest": {"sha256": "../outside"},
        "base": {"mechanical_sha256": "0" * 64},
        "version": {"mechanical_version": "m3.aaaaaaaaaaaa"},
        "optical": {"optical_sha256": "0" * 64},
        "path": {"path": "//other.invalid/path"},
        "unsupported": {"schema_version": "2.0"},
    }[damage])
    code, report = _cli("catalog", "sync")
    assert code == 1 and report["mechanical"]["outcome"] == "FAILED"
    assert not p.downloads and not p.store.active_version()
    assert load_assembly_catalog(p.mechanical) is None


@pytest.mark.parametrize("damage", ["outer", "schema", "binding", "child", "child-binding", "duplicate", "unknown-sku"])
def test_invalid_new_input_never_activates_even_with_fresh_outer_digest(publication, damage):
    p = publication
    p.install()
    previous = p.data
    doc = json.loads(p.data)
    (sub,) = doc["libraries"].values()
    if damage == "outer":
        p.publish(p.data + b" ")
        p.data += b" "
    elif damage == "duplicate":
        p.publish(b'{"recipes":{},' + p.data[1:])
    else:
        if damage == "schema":
            doc["schema"] = "unknown"
        elif damage == "binding":
            doc["bindings"]["mechanical_sha256"] = "f" * 64
        elif damage == "child":
            doc["libraries"] = {sha(sub.encode()): sub + " "}
        elif damage == "child-binding":
            sub = encode(dict(json.loads(sub), optical_sha256="f" * 64))
            doc["libraries"] = {sha(sub): sub.decode()}
        else:
            doc["recipes"]["seated"]["sku"] = "OS-MECH-UNKNOWN"
        p.publish(encode(doc))
    code, report = _cli("catalog", "sync")
    assert code == 1 and report["mechanical"]["error"]["code"] == "CATALOG_INTEGRITY_FAILED"
    assert report["mechanical"]["assembly_catalog"]["outcome"] == "FAILED"
    assert load_assembly_catalog(p.mechanical) == (previous, sha(previous))
    assert p.store.active_version() == p.version


def test_cache_damage_refused_verified_and_repaired_by_sync(publication):
    p = publication
    p.install()
    path = p.store.root / "assembly" / (sha(p.data) + ".json")
    path.write_bytes(p.data[:-1] + b" ")
    with pytest.raises(CatalogError, match="CATALOG_INTEGRITY_FAILED"):
        load_assembly_catalog(p.mechanical)
    assert not service.check_mechanical()["up_to_date"]
    assert not service.verify_mechanical()["ok"]
    assert p.install()["outcome"] == "DOWNLOADED"
    assert service.verify_mechanical()["ok"] and path.read_bytes() == p.data


def test_same_mechanical_release_can_replace_only_the_assembly_inputs(publication):
    p = publication
    p.install()
    previous = p.data
    p.publish(previous + b"\n")
    assert not service.check_mechanical()["up_to_date"]
    assert p.install()["outcome"] == "DOWNLOADED"
    assert len(p.downloads) == 2
    assert load_assembly_catalog(p.mechanical) == (p.data, sha(p.data))
    assert service.check_mechanical()["up_to_date"]


def test_automatic_assembly_refresh_keeps_last_good_inputs_after_withdrawal(publication, monkeypatch, capsys):
    p = publication
    indexes = []

    def missing(url, **kwargs):
        assert url.endswith(f"/{p.version}.json?schema_version=2.0")
        indexes.append(url)
        return 404, {}, b""

    monkeypatch.setattr(remote, "fetch_display", missing)
    now = time.time()
    monkeypatch.setattr(service, "time", SimpleNamespace(time=lambda: now))
    monkeypatch.setenv("OPENSCI_CATALOG_CHECK_INTERVAL", "60")
    listing = ("assembly", "plan", "compose", "list", "--sku", MOUNT)
    code, result = _cli(*listing)
    assert code == 0 and "seated" in result["recipes"]
    assert load_assembly_catalog(p.mechanical) == (p.data, sha(p.data))
    assert len(indexes) == 1
    fresh = p.data + b"\n"
    p.publish(fresh)
    now += 61
    assert _cli(*listing)[0] == 0
    assert load_assembly_catalog(p.mechanical) == (fresh, sha(fresh))
    assert len(indexes) == 2  # new assembly digest bypasses the display clock for this mechanical version
    capsys.readouterr()
    p.publish(fresh + b" ")
    p.data = fresh + b"x"  # same length, wrong digest
    now += 61
    assert _cli(*listing)[0] == 0
    assert "CATALOG_INTEGRITY_FAILED" in capsys.readouterr().err
    assert load_assembly_catalog(p.mechanical) == (fresh, sha(fresh))
    assert len(indexes) == 2
    p.manifest.pop("assembly_catalog")
    now += 61
    assert _cli(*listing)[0] == 0
    assert load_assembly_catalog(p.mechanical) == (fresh, sha(fresh))
    assert p.store.active_version() == p.version
    assert len(indexes) == 2


def test_switching_optics_leaves_only_the_original_explicit_pair_usable(publication):
    p = publication
    p.install()
    other = encode(dict(json.loads(OPTICAL), catalog_version="2026-01-02.1"))
    service.import_release(other)
    assert load_assembly_catalog(p.mechanical) is None
    assert load_assembly_catalog(p.mechanical, other) is None
    assert load_assembly_catalog(p.mechanical, OPTICAL) == (p.data, sha(p.data))
    assert not service.check_mechanical()["up_to_date"]
    service.use_release(p.service.current)
    assert service.check_mechanical()["up_to_date"]


def test_index_corruption_cannot_redirect_reads_and_is_repaired_on_sync(publication):
    p = publication
    p.install()
    invalid = dict(p.entry, sha256="../not-a-digest")
    p.store.update_state(lambda state: {**state, "assembly_catalog": invalid})
    with pytest.raises(CatalogError, match="descriptor"):
        load_assembly_catalog(p.mechanical)
    assert not service.verify_mechanical()["ok"]
    assert p.install()["outcome"] == "ALREADY_STORED"
    assert service.verify_mechanical()["ok"]


def test_assembly_download_never_follows_redirects(publication):
    p = publication
    getter = remote._opener(MANIFEST + "/assembly/" + p.entry["sha256"] + ".json")
    redirect, = [handler for handler in getter.handlers if isinstance(handler, remote._NoDisplayRedirect)]
    assert redirect.redirect_request(None, None, 302, None, None, "https://elsewhere.invalid/") is None


@pytest.mark.parametrize("status", [401, 403, 404, 410])
@pytest.mark.parametrize("automatic", [True, False])
@pytest.mark.parametrize("target", ["manifest", "assembly"])
def test_refused_update_keeps_verified_assembly(publication, monkeypatch, status, automatic, target):
    p = publication
    p.install()
    previous = p.data
    p.publish(previous + b" ")
    denied = MANIFEST if target == "manifest" else MANIFEST + "/assembly/" + p.entry["sha256"] + ".json"

    def get(url, *args):
        if url == denied:
            return status, {}, b""
        return p.get(url, *args)

    monkeypatch.setattr(remote, "_get", get)
    result = service.sync_mechanical(automatic=automatic)
    assert result["outcome"] in {"NOT_OFFERED", "UNAVAILABLE", "FAILED"}
    assert load_assembly_catalog(p.mechanical) == (previous, sha(previous))
    assert service.verify_mechanical()["ok"]


def test_release_change_preserves_exact_local_assembly_pair(publication):
    p = publication
    p.install()
    other = packed(dict(json.loads(p.mechanical), mechanical_version="m8.abcdef123456"))
    service.import_mechanical(other)
    assert load_assembly_catalog(other) is None
    assert load_assembly_catalog(p.mechanical, OPTICAL) == (p.data, sha(p.data))
    assert load_assembly_catalog(p.mechanical, OPTICAL + b" ") is None
    assert "assembly_catalog" not in service.mechanical_status()
    service.import_mechanical(p.mechanical)
    assert load_assembly_catalog(p.mechanical) == (p.data, sha(p.data))
    assert service.verify_mechanical()["ok"]
    (p.store.root / "assembly" / (sha(p.data) + ".json")).write_bytes(b"damaged")
    assert not service.verify_mechanical()["ok"]
    with pytest.raises(CatalogError, match="CATALOG_INTEGRITY_FAILED"):
        load_assembly_catalog(p.mechanical, OPTICAL)
