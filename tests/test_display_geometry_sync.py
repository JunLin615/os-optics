"""Synthetic display HTTP replies and blobs, with no vendor or local catalog dependencies."""

from __future__ import annotations

import io
import json
import struct
import urllib.error
from email.message import Message

import pytest

from os_optics._vendor.shared_contracts.display_geometry import DISPLAY_GLB_GENERATOR
from os_optics.catalog import remote, service
from os_optics.catalog.display_geometry import open_display_catalog
from os_optics.catalog.store import sha256_hex
from os_optics.viewer.display_geometry import StaticDisplay

VERSION = "m1.123456789abc"
MECHANICAL_SHA = "a" * 64
ORIGIN = "http://127.0.0.1:3737"
TOKEN = "x" * 32


def _glb(*, invalid_vertex=False):
    binary = struct.pack("<9f3I", 0, 0, 0, 0.002 if invalid_vertex else 0.001, 0, 0, 0, 0.001, 0, 0, 1, 2)
    document = {
        "asset": {"version": "2.0", "generator": DISPLAY_GLB_GENERATOR},
        "nodes": [{"mesh": 0, "name": "display"}],
        "meshes": [{"name": "display", "primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 36},
            {"buffer": 0, "byteOffset": 36, "byteLength": 12},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
             "min": [0, 0, 0], "max": [0.001, 0.001, 0]},
            {"bufferView": 1, "componentType": 5125, "count": 3, "type": "SCALAR"},
        ],
    }
    encoded = json.dumps(document).encode()
    encoded += b" " * (-len(encoded) % 4)
    return (struct.pack("<4sII", b"glTF", 2, 28 + len(encoded) + len(binary))
            + struct.pack("<I4s", len(encoded), b"JSON") + encoded
            + struct.pack("<I4s", len(binary), b"BIN\x00") + binary)


def _index(data, *, usage="customer_cache", **fields):
    return json.dumps({
        "schema": "opensci.display_geometry.catalog", "schema_version": "2.0",
        "mechanical_version": VERSION, "mechanical_sha256": MECHANICAL_SHA, "usage": usage,
        "parts": [{"opensci_sku": "OS-SYNTHETIC", "bodies": [{"body_key": "base", "assets": [{
            "fidelity": "F1_PARAMETRIC", "opensci_sku": "OS-SYNTHETIC", "lod": 0, "size_bytes": len(data),
            "sha256": sha256_hex(data), "triangle_count": 1, "bounds_min_mm": [0, 0, 0],
            "bounds_max_mm": [1, 1, 0], "deviation_mm": None, "cacheable": usage != "internal_trial",
        }]}]}], **fields,
    }).encode()


class Endpoint:
    def __init__(self):
        self.blob = _glb()
        self.index = _index(self.blob)
        self.index_status = self.blob_status = 200
        self.index_headers = {}
        self.blob_headers = {}
        self.blob_conditional = True
        self.requests = []

    def fetch(self, url, *, accept, limit, etag=None, trial_token=None, timeout=None):
        self.requests.append((url, etag, trial_token))
        if "/blobs/" in url:
            status, mime, data, headers = self.blob_status, "model/gltf-binary", self.blob, self.blob_headers
            conditional = self.blob_conditional
        else:
            assert url.endswith(f"/{VERSION}.json?schema_version=2.0")
            status, mime, data, headers = self.index_status, "application/json", self.index, self.index_headers
            conditional = True
        current = f'"{sha256_hex(data)}"'
        status = 304 if conditional and status == 200 and etag == current else status
        return status, {"content-type": mime, "etag": current, **headers}, data if status == 200 else b""


@pytest.fixture
def endpoint(monkeypatch):
    endpoint = Endpoint()
    monkeypatch.setattr(remote, "fetch_display", endpoint.fetch)
    return endpoint


@pytest.fixture
def env(tmp_path):
    return {"OPENSCI_CATALOG_DIR": str(tmp_path), "OPENSCI_CATALOG_URL": ORIGIN}


def _open(env, **kwargs):
    return open_display_catalog(environ=env, mechanical_version=VERSION,
                                mechanical_sha256=kwargs.pop("sha", MECHANICAL_SHA), **kwargs)


def _ref(assets):
    return assets.catalog.parts[0].bodies[0].assets[0]


def test_sync_is_index_only_then_offline_reads_only_verified_cached_assets(endpoint, env, tmp_path):
    synced = service.sync_display_geometry({
        "outcome": service.MECHANICAL_DOWNLOADED, "mechanical_version": VERSION, "sha256": MECHANICAL_SHA,
    }, environ=env)
    assert synced["index_sha256"] == sha256_hex(endpoint.index)
    assert len(endpoint.requests) == 1
    assert endpoint.requests[0][2] is None
    offline = _open(env)
    ref = _ref(offline)
    with pytest.raises(OSError, match="offline cache"):
        offline.read(ref)
    assert len(endpoint.requests) == 1

    online = _open(env, fetch=True)
    assert online.reason == "display index unchanged"
    assert online.read(ref) == endpoint.blob
    assert endpoint.requests[-1] == (f"{ORIGIN}{remote.DISPLAY_PATH}/blobs/{ref.sha256}.glb", None, None)
    assert offline.read(ref) == endpoint.blob
    assert len(endpoint.requests) == 3
    path, = tmp_path.rglob("*.glb")
    path.write_bytes(b"modified")
    with pytest.raises(OSError):
        offline.read(ref)
    assert online.read(ref) == endpoint.blob  # repair via the bound service


def test_deep_display_cache_supports_atomic_writes_offline_reads_and_withdrawal(endpoint, env, tmp_path):
    # The binding directory plus the GLB filename exceed the legacy Windows path limit.
    env["OPENSCI_CATALOG_DIR"] = str(tmp_path / ("catalog-" + "x" * 104))
    online = _open(env, fetch=True)
    ref = _ref(online)
    assert online.read(ref) == endpoint.blob
    offline = _open(env)
    assert offline.read(ref) == endpoint.blob
    endpoint.blob_status = 404
    with pytest.raises(ValueError, match="authorization withdrawn"):
        online.read(ref)
    with pytest.raises(OSError, match="offline cache"):
        offline.read(ref)


def test_cache_binding_refresh_transient_failure_and_revocation(endpoint, env):
    online = _open(env, fetch=True)
    ref = _ref(online)
    online.read(ref)
    assert _open(dict(env, OPENSCI_CATALOG_URL="http://127.0.0.1:3738")).catalog is None
    assert _open(env, usage="export").catalog is None
    assert _open(env, sha="b" * 64).catalog is None

    endpoint.index_status = 503
    stale = _open(env, fetch=True)
    assert "temporarily unavailable" in stale.reason
    assert stale.read(ref) == endpoint.blob
    endpoint.index_status = 404
    assert _open(env, fetch=True).catalog is None
    assert _open(env).catalog is None
    with pytest.raises(ValueError, match="no longer current"):
        stale.read(ref)


@pytest.mark.parametrize("revision", ["empty", "wrong-sha", "duplicate"])
def test_changed_index_replaces_or_disables_the_old_index(endpoint, env, revision):
    first = _open(env, fetch=True)
    ref = _ref(first)
    first.read(ref)
    if revision == "empty":
        endpoint.index = _index(endpoint.blob, parts=[])
    elif revision == "wrong-sha":
        endpoint.index = _index(endpoint.blob, mechanical_sha256="b" * 64)
    else:
        endpoint.index = endpoint.index.replace(b'{"schema":', b'{"schema_version":"2.0","schema":', 1)
    second = _open(env, fetch=True)
    if revision == "empty":
        assert second.catalog.parts == ()
        assert second.index_sha256 != first.index_sha256
    else:
        assert second.catalog is None and _open(env).catalog is None
    with pytest.raises(ValueError, match="no longer current"):
        first.read(ref)


def test_corrupt_index_and_blob_404_do_not_deliver_bytes(endpoint, env, tmp_path):
    assets = _open(env, fetch=True)
    endpoint.blob_status = 404
    with pytest.raises(ValueError, match="authorization withdrawn"):
        assets.read(_ref(assets))
    assert not list(tmp_path.rglob("*.glb"))
    path, = tmp_path.rglob("index.v2")
    path.write_bytes(b"0" * 65 + endpoint.index)
    assert _open(env).catalog is None
    _open(env, fetch=True)
    assert endpoint.requests[-1][1] is None


def test_invalid_glb_buffer_is_never_written(endpoint, env, tmp_path):
    endpoint.blob = _glb(invalid_vertex=True)
    endpoint.index = _index(endpoint.blob)
    online = _open(env, fetch=True)
    with pytest.raises(ValueError, match="bounds"):
        online.read(_ref(online))
    assert not list(tmp_path.rglob("*.glb"))


def test_trial_requires_explicit_fetch_and_keeps_bytes_in_memory(endpoint, env, tmp_path):
    env["OPENSCI_DISPLAY_TRIAL_TOKEN"] = TOKEN
    assert _open(env, usage="internal_trial").catalog is None
    assert not endpoint.requests
    endpoint.index = _index(endpoint.blob, usage="internal_trial")
    trial = _open(env, usage="internal_trial", fetch=True)
    assert trial.read(_ref(trial)) == endpoint.blob
    assert trial.read(_ref(trial)) == endpoint.blob
    assert len(endpoint.requests) == 3 and all(call[2] == TOKEN for call in endpoint.requests)
    assert endpoint.requests[-1][1] == f'"{_ref(trial).sha256}"'
    assert TOKEN not in repr(trial)
    assert not list(tmp_path.iterdir())


def test_transport_discards_redirects_and_never_sends_trial_to_external_service(monkeypatch):
    requests = []

    class Opener:
        def open(self, request, *, timeout):
            requests.append(request)
            assert timeout == remote.DISPLAY_TIMEOUT_SECONDS
            raise urllib.error.HTTPError(request.full_url, 302, "Redirect", {}, io.BytesIO(b"ignored"))

    def build(*handlers):
        redirect = next(h for h in handlers if isinstance(h, remote._NoDisplayRedirect))
        assert redirect.redirect_request(None, None, 302, "", {}, "https://example.test") is None
        assert any(isinstance(h, remote.urllib.request.ProxyHandler) and not h.proxies for h in handlers)
        return Opener()

    monkeypatch.setattr(remote.urllib.request, "build_opener", build)
    with pytest.raises(ValueError, match="loopback"):
        remote.fetch_display("https://example.test", accept="application/json", limit=10, trial_token=TOKEN)
    assert not requests
    assert remote.fetch_display(ORIGIN, accept="application/json", limit=10, trial_token=TOKEN) == (302, {}, b"")
    assert len(requests) == 1 and requests[0].get_header("X-opensci-trial") == TOKEN


def _step_index(step, *, size_bytes=None):
    return _index(step, usage="internal_trial", parts=[{
        "opensci_sku": "OS-SYNTHETIC", "bodies": [], "cad": {
            "opensci_sku": "OS-SYNTHETIC", "format": "STEP", "sha256": sha256_hex(step),
            "size_bytes": len(step) if size_bytes is None else size_bytes,
            "unit": "mm", "frame": {"origin_mm": [0, 0, 0], "x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1]},
            "groups": [], "cacheable": False,
        },
    }])


@pytest.mark.parametrize(
    ("size_bytes", "error", "downloads"),
    [
        (None, None, True),
        (32 * 1024**2 + 1, "size or SHA-256 mismatch", True),
        (256 * 1024**2, "size or SHA-256 mismatch", True),
        (256 * 1024**2 + 1, "exceeds its byte limit", False),
    ],
)
def test_trial_step_is_routed_by_digest_and_format(
    endpoint, env, tmp_path, monkeypatch, size_bytes, error, downloads,
):
    env["OPENSCI_DISPLAY_TRIAL_TOKEN"] = TOKEN
    step = b"ISO-10303-21;\nEND-ISO-10303-21;"
    digest = sha256_hex(step)
    declared_size = len(step) if size_bytes is None else size_bytes
    endpoint.index = _step_index(step, size_bytes=declared_size)
    trial = _open(env, usage="internal_trial", fetch=True)

    def fetch(url, *, accept, limit, etag, trial_token):
        assert downloads
        assert etag is None
        assert (url, accept, limit, trial_token) == (
            f"{ORIGIN}{remote.DISPLAY_PATH}/blobs/{digest}.step", "model/step", declared_size, TOKEN,
        )
        return 200, {"content-type": "model/step"}, step

    monkeypatch.setattr(remote, "fetch_display", fetch)
    ref = trial.catalog.parts[0].cad
    if error is None:
        assert trial.read(ref) == step
    else:
        with pytest.raises(ValueError, match=error):
            trial.read(ref)
    assert not list(tmp_path.iterdir())


def test_trial_revalidates_large_step_and_evicts_it_after_revocation(env, monkeypatch, tmp_path):
    env["OPENSCI_DISPLAY_TRIAL_TOKEN"] = TOKEN
    step = b"ISO-10303-21;\n/*" + b" " * (32 * 1024**2) + b"*/\nEND-ISO-10303-21;"
    index = _step_index(step)
    digest = json.loads(index)["parts"][0]["cad"]["sha256"]
    blob_url = f"{ORIGIN}{remote.DISPLAY_PATH}/blobs/{digest}.step"
    etag = f'"{digest}"'
    blob_validators = []
    transferred_sizes = []
    blob_status = 200

    class Reply(io.BytesIO):
        status = 200

    class Opener:
        def open(self, request, *, timeout):
            assert request.get_header("X-opensci-trial") == TOKEN
            assert timeout == remote.DISPLAY_TIMEOUT_SECONDS
            if request.full_url == blob_url:
                validator = request.get_header("If-none-match")
                blob_validators.append(validator)
                status = 304 if blob_status == 200 and validator == etag else blob_status
                headers = {"cache-control": "no-store", "etag": etag}
                if status != 200:
                    raise urllib.error.HTTPError(request.full_url, status, "", headers, io.BytesIO())
                data, mime = step, "model/step"
                transferred_sizes.append(len(data))
            else:
                assert request.full_url.endswith(f"/{VERSION}.json?schema_version=2.0")
                data, mime = index, "application/json"
                headers = {"cache-control": "no-store"}
            reply = Reply(data)
            reply.headers = headers | {"content-type": mime, "content-length": str(len(data))}
            return reply

    monkeypatch.setattr(remote.urllib.request, "build_opener", lambda *handlers: Opener())
    trial = _open(env, usage="internal_trial", fetch=True)
    ref = trial.catalog.parts[0].cad
    first = trial.read(ref)
    assert first == step
    assert trial.read(ref) is first

    blob_status = 403
    with pytest.raises(ValueError, match="authorization withdrawn"):
        trial.read(ref)
    with pytest.raises(ValueError, match="authorization withdrawn"):
        trial.read(ref)

    blob_status = 304  # An unsolicited 304 cannot restore the evicted bytes.
    with pytest.raises(ValueError, match="unexpected not-modified"):
        trial.read(ref)
    assert blob_validators == [None, etag, etag, None, None]
    assert transferred_sizes == [len(step)]
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("status", [429, 503, None])
def test_trial_never_reuses_glb_when_revalidation_is_unavailable(endpoint, env, monkeypatch, status):
    env["OPENSCI_DISPLAY_TRIAL_TOKEN"] = TOKEN
    endpoint.index = _index(endpoint.blob, usage="internal_trial")
    trial = _open(env, usage="internal_trial", fetch=True)
    ref = _ref(trial)
    assert trial.read(ref) == endpoint.blob

    if status is None:
        def unreachable(*args, **kwargs):
            raise OSError("simulated connection failure")

        monkeypatch.setattr(remote, "fetch_display", unreachable)
    else:
        endpoint.blob_status = status
    with pytest.raises(OSError):
        trial.read(ref)


@pytest.mark.parametrize("headers", [{}, {"Content-Length": "999"}, {"Content-Encoding": "gzip"}])
def test_transport_rejects_oversized_or_encoded_response(monkeypatch, headers):
    class Reply(io.BytesIO):
        status = 200

    reply = Reply(b"oversized")
    reply.headers = headers

    class Opener:
        def open(self, request, *, timeout):
            return reply

    monkeypatch.setattr(remote.urllib.request, "build_opener", lambda *handlers: Opener())
    with pytest.raises(ValueError):
        remote.fetch_display(ORIGIN, accept="application/json", limit=3)
    assert reply.closed


@pytest.mark.parametrize("status", [401, 403, 404, 410])
def test_unchanged_index_revalidates_cached_blob_and_removes_revoked_bytes(endpoint, env, tmp_path, status):
    first = _open(env, fetch=True)
    ref = _ref(first)
    assert first.read(ref) == endpoint.blob
    offline = _open(env)
    assert offline.read(ref) == endpoint.blob

    online = _open(env, fetch=True)
    assert online.reason == "display index unchanged"
    assert online.read(ref) == endpoint.blob  # 304 on the blob too
    blob_request = (f"{ORIGIN}{remote.DISPLAY_PATH}/blobs/{ref.sha256}.glb", f'"{ref.sha256}"', None)
    assert endpoint.requests[-1] == blob_request

    endpoint.blob_status = status
    with pytest.raises(ValueError, match="authorization withdrawn"):
        online.read(ref)
    assert endpoint.requests[-1] == blob_request
    assert not list(tmp_path.rglob("*.glb"))
    with pytest.raises(OSError, match="offline cache"):
        offline.read(ref)
    with pytest.raises(OSError, match="offline cache"):
        _open(env).read(ref)
    display = StaticDisplay(online, (VERSION, MECHANICAL_SHA))
    meshes, facts = display.select(ref.opensci_sku)
    assert not meshes and "read or integrity check failed" in facts["display_fallback"]


@pytest.mark.parametrize("status", [429, 503, None])
def test_transient_blob_failure_reuses_only_verified_bytes(endpoint, env, monkeypatch, tmp_path, status):
    online = _open(env, fetch=True)
    ref = _ref(online)
    online.read(ref)
    if status is None:
        def unreachable(*args, **kwargs):
            raise OSError("simulated connection failure")

        monkeypatch.setattr(remote, "fetch_display", unreachable)
    else:
        endpoint.blob_status = status
    assert online.read(ref) == endpoint.blob
    path, = tmp_path.rglob("*.glb")
    path.write_bytes(b"corrupt")
    with pytest.raises(OSError):
        online.read(ref)


@pytest.mark.parametrize("status", [200, 304])
def test_index_no_store_removes_the_index_and_its_cached_blobs(endpoint, env, tmp_path, status):
    first = _open(env, fetch=True)
    first.read(_ref(first))
    if status == 200:
        endpoint.index += b" "
    endpoint.index_headers["cache-control"] = "private, no-store"

    online = _open(env, fetch=True)
    assert online.catalog is not None
    assert _open(env).catalog is None
    assert not list(tmp_path.rglob("index.v2"))
    assert not list(tmp_path.rglob("*.glb"))
    assert online.read(_ref(online)) == endpoint.blob
    assert endpoint.requests[-1][1] is None
    assert not list(tmp_path.rglob("*.glb"))


@pytest.mark.parametrize("status", [200, 304])
def test_blob_no_store_removes_previous_cache_even_when_etag_is_unchanged(endpoint, env, tmp_path, status):
    online = _open(env, fetch=True)
    ref = _ref(online)
    online.read(ref)
    endpoint.blob_headers["cache-control"] = "private, NO-STORE"
    endpoint.blob_conditional = status == 304
    assert online.read(ref) == endpoint.blob

    assert not list(tmp_path.rglob("*.glb"))
    with pytest.raises(OSError, match="offline cache"):
        _open(env).read(ref)
    endpoint.blob_status = 404
    with pytest.raises(ValueError, match="authorization withdrawn"):
        online.read(ref)


def test_transport_preserves_304_headers_and_discards_its_body(monkeypatch):
    body = io.BytesIO(b"ignored")
    headers = Message()
    headers["Cache-Control"] = "private"
    headers["Cache-Control"] = "no-store"
    headers["ETag"] = '"current"'

    class Opener:
        def open(self, request, *, timeout):
            assert request.get_header("If-none-match") == '"current"'
            raise urllib.error.HTTPError(request.full_url, 304, "Not Modified", headers, body)

    monkeypatch.setattr(remote.urllib.request, "build_opener", lambda *handlers: Opener())
    assert remote.fetch_display(ORIGIN, accept="application/json", limit=1, etag='"current"') == (
        304, {"cache-control": "private, no-store", "etag": '"current"'}, b"",
    )
    assert body.closed


def test_sync_trial_refuses_non_loopback_without_a_display_request(endpoint, env, tmp_path):
    env.update(OPENSCI_DISPLAY_TRIAL_TOKEN=TOKEN, OPENSCI_CATALOG_URL="https://example.test")
    synced = service.sync_display_geometry({
        "outcome": service.MECHANICAL_DOWNLOADED, "mechanical_version": VERSION, "sha256": MECHANICAL_SHA,
    }, environ=env)
    assert synced["outcome"] == "UNAVAILABLE" and "loopback" in synced["reason"]
    assert not endpoint.requests
    assert not list(tmp_path.iterdir())


def test_viewer_automatic_fetch_reuses_verified_bytes_and_detects_a_model_only_change(endpoint, env, tmp_path):
    import os

    first = _open(env, automatic=True)
    assert len(endpoint.requests) == 1
    assert first.read(_ref(first)) == endpoint.blob
    assert len(endpoint.requests) == 2
    # A heartbeat and another view inside the interval need no HTTP round trips.
    _open(env, automatic=True, refresh_only=True)
    cached = _open(env, automatic=True)
    assert cached.read(_ref(cached)) == endpoint.blob
    assert len(endpoint.requests) == 2
    path, = tmp_path.rglob("*.glb")
    path.write_bytes(b"broken")
    assert cached.read(_ref(cached)) == endpoint.blob
    assert len(endpoint.requests) == 3

    endpoint.blob = _glb()[:-12] + struct.pack("<3I", 1, 2, 0)
    endpoint.index = _index(endpoint.blob)
    for file in tmp_path.rglob("*"):
        if file.is_file():
            os.utime(file, (1, 1))
    _open(env, automatic=True, refresh_only=True)
    assert len(endpoint.requests) == 4
    with pytest.raises(ValueError, match="no longer current"):
        first.read(_ref(first))
    updated = _open(env, automatic=True)
    assert _ref(updated).sha256 != _ref(first).sha256
    assert updated.read(_ref(updated)) == endpoint.blob
    assert len(endpoint.requests) == 5
    offline = _open(dict(env, OPENSCI_CATALOG_CHECK_INTERVAL="0"), automatic=True)
    assert offline.read(_ref(offline)) == endpoint.blob and len(endpoint.requests) == 5


def test_automatic_display_is_customer_only_and_respects_zero_interval(endpoint, env):
    for usage in ("internal_trial", "export"):
        assert _open(dict(env, OPENSCI_DISPLAY_TRIAL_TOKEN=TOKEN), usage=usage, automatic=True).catalog is None
    env["OPENSCI_CATALOG_CHECK_INTERVAL"] = "0"
    assert _open(env, automatic=True).catalog is None
    assert not endpoint.requests
    manual = _open(env, fetch=True)
    assert manual.read(_ref(manual)) == endpoint.blob
    assert len(endpoint.requests) == 2


def test_automatic_request_paces_absence_and_fails_closed_after_revocation(endpoint, env, tmp_path):
    import os

    first = _open(env, automatic=True)
    first.read(_ref(first))
    for file in tmp_path.rglob("*"):
        if file.is_file():
            os.utime(file, (1, 1))
    endpoint.index_status = 403
    assert _open(env, automatic=True).catalog is None
    assert _open(env, automatic=True).catalog is None
    assert len(endpoint.requests) == 3 and _open(env).catalog is None
    with pytest.raises(ValueError, match="no longer current"):
        first.read(_ref(first))


def test_failed_index_eviction_never_reopens_revoked_geometry(endpoint, env, tmp_path, monkeypatch):
    import os
    from pathlib import Path

    first = _open(env, automatic=True)
    assert first.read(_ref(first)) == endpoint.blob
    os.utime(next(tmp_path.rglob("checked.v2")), (1, 1))
    endpoint.index_status = 403
    unlink = Path.unlink

    def readonly(path, *args, **kwargs):
        if path.name == "index.v2":
            raise PermissionError
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", readonly)
    assert _open(env, automatic=True).catalog is None
    assert _open(env, automatic=True).catalog is None
    assert len(endpoint.requests) == 4
