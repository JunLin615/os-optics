"""A single mechanical release supplies both the hardware and the solver's geometry."""

import json
import time
from types import SimpleNamespace

from catalog_service_stub import MECHANICAL_MANIFEST, CatalogServiceState
from test_mechanical_store_sync import _cli, online as online, stub as stub
from test_plan_embedded_collision import document, packed

from os_optics.assembly_plan.mechanical import MechanicalPlanBinding
from os_optics.catalog import remote, service
from os_optics.catalog.mechanical import resolve_sources


def test_automatic_first_use_addition_and_withdrawal_with_unchanged_optics(online, stub, monkeypatch):
    """A new mechanical schema 1.3 release needs no optical change, sync command or store reset."""
    now = time.time()
    monkeypatch.setattr(service, "time", SimpleNamespace(time=lambda: now))
    monkeypatch.delenv("OPENSCI_CATALOG_CHECK_INTERVAL")  # the normal one-hour interval
    complete = document()
    reduced = dict(complete, identities=complete["identities"][1:])
    sku = complete["identities"][0]["opensci_sku"]
    listing = ("catalog", "mechanical", "list")
    show = ("catalog", "mechanical", "show", sku)
    observed = []
    for n, publication in enumerate((reduced, complete, reduced), start=1):
        version = f"m{n}.0123456789ab"
        entry = stub.state.publish_mechanical(packed(dict(publication, mechanical_version=version)),
                                              published_at=f"2026-10-0{n}T00:00:00Z")
        if n > 1:
            before = stub.state.paths()
            now += 3599
            assert _cli(*listing)[1]["total"] == observed[-1]
            assert stub.state.paths() == before
            now += 1
        code, result = _cli(*listing)
        assert code == 0, result
        observed.append(result["total"])
        assert result["documents"][0]["sha256"] == entry["sha256"]
        assert all(row["collision_mode"] == "solid" for row in result["identities"])
        assert _cli(*show)[0] == (0 if n == 2 else 1)
        if n == 2:
            selection = resolve_sources()
            assert selection.collision.sha256 == entry["sha256"]
            pinned = MechanicalPlanBinding(selection.binding())
    assert observed == [18, 19, 18]
    optical = [r for r in stub.state.requests if r["path"] == "/api/v1/catalog"]
    assert len(optical) == 3 and all(r["if_none_match"] for r in optical[1:])
    assert sum("/releases/" in path for path in stub.state.paths()) == 1
    assert stub.state.paths().count(MECHANICAL_MANIFEST) == 3
    before = stub.state.paths()
    now += 3601
    assert resolve_sources(plan_binding=pinned).identity(sku) is not None
    assert _cli("catalog", "mechanical", "status")[0] == 0
    assert stub.state.paths() == before


def test_sync_negotiates_validates_and_reuses_embedded_geometry(empty_catalog_store, monkeypatch):
    state = CatalogServiceState()
    data = document()
    first = state.publish_mechanical(packed(data))
    base = "https://catalog.invalid"
    manifest = base + "/api/v1/catalog/mechanical"
    downloads = []

    def get(url, headers, timeout, limit):
        if url == manifest:
            assert headers["X-OpenSci-Mechanical-Schema"] == "1.3"
            return 200, {}, json.dumps(state.mechanical_manifest()).encode()
        version = state.mechanical_current
        assert url == f"{manifest}/{version}.json"
        downloads.append(version)
        return 200, {}, state.mechanical[version]

    monkeypatch.setenv("OPENSCI_CATALOG_URL", base)
    monkeypatch.delenv("OPENSCI_MECHANICAL_CATALOG_URL", raising=False)
    monkeypatch.delenv("OS_OPTICS_MECHANICAL_CATALOG", raising=False)
    monkeypatch.setattr(remote, "_get", get)
    for outcome in ("DOWNLOADED", "ALREADY_STORED"):
        result = service.sync_mechanical()
        assert result["outcome"] == outcome and result["schema_version"] == "1.3"
        assert result["collision"] == {"solid": len(data["identities"]), "screen": 0, "unverified": 0}
        assert resolve_sources().collision.sha256 == first["sha256"]
    assert downloads == [first["mechanical_version"]]
    code, listing = _cli("catalog", "mechanical", "list")
    assert code == 0 and listing["total"] == len(data["identities"])
    assert all(row["collision_mode"] == "solid" for row in listing["identities"])

    # Even correctly rehashed downloads must satisfy the per-identity contract before activation.
    data["mechanical_version"] = "m4.0123456789ab"
    del data["identities"][0]["collision"]
    state.publish_mechanical(packed(data), published_at="2026-10-02T00:00:00Z")
    refused = service.sync_mechanical()
    assert refused["outcome"] == "FAILED" and refused["active"] == first["mechanical_version"]
    assert "collision" not in refused
    assert resolve_sources().collision.sha256 == first["sha256"]
