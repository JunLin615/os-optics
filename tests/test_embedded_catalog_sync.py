"""A single mechanical release supplies both the hardware and the solver's geometry."""

import json

from catalog_service_stub import CatalogServiceState
from test_mechanical_store_sync import _cli
from test_plan_embedded_collision import document, packed

from os_optics.catalog import remote, service
from os_optics.catalog.mechanical import resolve_sources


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
