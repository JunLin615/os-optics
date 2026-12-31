"""Synthetic display HTTP replies and blobs, with no vendor or local catalog dependencies."""

from __future__ import annotations

import io
import json
import os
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
    assert online.read(ref) == offline.read(ref) == _open(env).read(ref) == endpoint.blob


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
    report = service.sync_display_geometry({
        "outcome": service.MECHANICAL_ALREADY_STORED, "mechanical_version": VERSION, "sha256": MECHANICAL_SHA,
    }, environ=env)
    assert report["local_only"] and report["index_sha256"] == online.index_sha256
    assert _open(env, fetch=True).read(ref) == endpoint.blob
    assert _open(env).read(ref) == stale.read(ref) == endpoint.blob


@pytest.mark.parametrize("revision", ["empty", "wrong-sha", "duplicate"])
def test_changed_or_invalid_index_preserves_verified_local_geometry(endpoint, env, revision):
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
        assert "invalid" in second.reason and second.index_sha256 == first.index_sha256
    before = len(endpoint.requests)
    for source in (first, second, _open(env)):
        meshes, facts = StaticDisplay(source, (VERSION, MECHANICAL_SHA)).select(ref.opensci_sku)
        assert meshes and facts["display_sha256"] == ref.sha256
    assert len(endpoint.requests) == before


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


def _expire(root):
    for path in root.rglob("*"):
        if path.is_file():
            os.utime(path, (1, 1))


def _other_blob():
    return _glb()[:-12] + struct.pack("<3I", 1, 2, 0)


def _two_parts(endpoint):
    other = json.loads(_index(_other_blob()).replace(b"OS-SYNTHETIC", b"OS-SYNTHETIC-B"))["parts"][0]
    endpoint.index = _index(endpoint.blob, parts=[*json.loads(endpoint.index)["parts"], other])


@pytest.mark.parametrize("status", [401, 403, 404, 410])
@pytest.mark.parametrize("target", ["index", "blob"])
@pytest.mark.parametrize("automatic", [False, True])
def test_denial_retains_delivered_bytes_and_stops_stale_downloads(endpoint, env, tmp_path, status, target, automatic):
    _two_parts(endpoint)
    first = _open(env, fetch=True)
    ref = _ref(first)
    missing = first.catalog.parts[1].bodies[0].assets[0]
    assert first.read(ref) == endpoint.blob
    offline = _open(env)
    _expire(tmp_path)
    setattr(endpoint, target + "_status", status)
    if automatic:
        _open(env, automatic=True, refresh_only=True)
        online = _open(env, automatic=True)
    else:
        online = _open(env, fetch=True)
    assert online.read(ref) == endpoint.blob
    assert len(endpoint.requests) == (3 if target == "index" else 4)
    assert endpoint.requests[-1][1] == f'"{first.index_sha256 if target == "index" else ref.sha256}"'
    before = len(endpoint.requests)
    for source in (first, offline, online, _open(env), _open(env, automatic=True)):
        assert source.read(ref) == endpoint.blob
        with pytest.raises(OSError, match="offline cache"):
            source.read(missing)
        meshes, facts = StaticDisplay(source, (VERSION, MECHANICAL_SHA)).select(ref.opensci_sku)
        assert meshes and facts["display_sha256"] == ref.sha256
    assert len(endpoint.requests) == before
    endpoint.index_status = 304  # No unsolicited 304 can restore a denied offer.
    refused = _open(env, fetch=True)
    assert endpoint.requests[-1][1] is None
    with pytest.raises(OSError):
        refused.read(missing)
    endpoint.index_status = endpoint.blob_status = 200
    endpoint.blob = _other_blob()
    assert _open(env, fetch=True).read(missing) == endpoint.blob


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
def test_index_no_store_preserves_prior_delivery_without_persisting_new_bytes(endpoint, env, tmp_path, status):
    _two_parts(endpoint)
    first = _open(env, fetch=True)
    delivered = first.read(_ref(first))
    if status == 200:
        endpoint.index += b" "
    endpoint.index_headers["cache-control"] = "private, no-store"
    online = _open(env, fetch=True)
    assert online.index_sha256 == sha256_hex(endpoint.index)
    missing = online.catalog.parts[1].bodies[0].assets[0]
    endpoint.blob = _other_blob()
    assert online.read(missing) == endpoint.blob
    offline = _open(env)
    assert offline.index_sha256 == first.index_sha256
    assert offline.read(_ref(first)) == delivered
    before = len(endpoint.requests)
    for source in (first, offline):
        with pytest.raises(OSError):
            source.read(missing)
    assert len(endpoint.requests) == before
    assert [path.read_bytes() for path in tmp_path.rglob("*.glb")] == [delivered]


@pytest.mark.parametrize("status", [200, 304])
def test_blob_no_store_preserves_previous_cache(endpoint, env, tmp_path, status):
    online = _open(env, fetch=True)
    ref = _ref(online)
    online.read(ref)
    endpoint.blob_headers["cache-control"] = "private, NO-STORE"
    endpoint.blob_conditional = status == 304
    assert online.read(ref) == endpoint.blob
    assert _open(env).read(ref) == endpoint.blob
    endpoint.blob_status = 404
    assert online.read(ref) == endpoint.blob


@pytest.mark.parametrize("target", ["index", "blob"])
def test_first_no_store_never_persists_restricted_data(endpoint, env, tmp_path, target):
    getattr(endpoint, target + "_headers")["cache-control"] = "NO-STORE"
    online = _open(env, automatic=True)
    assert online.read(_ref(online)) == endpoint.blob
    assert not list(tmp_path.rglob("*.glb"))
    offline = _open(env)
    if target == "index":
        assert offline.catalog is None and not list(tmp_path.rglob("index.v2"))
    else:
        with pytest.raises(OSError):
            offline.read(_ref(online))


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
    _expire(tmp_path)
    _open(env, automatic=True, refresh_only=True)
    assert len(endpoint.requests) == 4
    assert first.read(_ref(first)) == _glb()
    offline = StaticDisplay(_open(env), (VERSION, MECHANICAL_SHA))
    assert offline.select("OS-SYNTHETIC")[1]["display_sha256"] == sha256_hex(_glb())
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


def test_automatic_request_paces_absence_without_a_prior_delivery(endpoint, env):
    endpoint.index_status = 403
    assert _open(env, automatic=True).catalog is None
    assert _open(env, automatic=True).catalog is None
    assert len(endpoint.requests) == 1


@pytest.mark.parametrize("automatic", [False, True])
def test_partial_update_keeps_complete_local_parts_with_the_original_assembly_pin(endpoint, env, tmp_path, automatic):
    _two_parts(endpoint)
    original = json.loads(endpoint.index)
    pin = "c" * 64
    endpoint.index = json.dumps(dict(original, assembly_sha256=pin)).encode()
    first = _open(env, fetch=True)
    ref = _ref(first)
    first.read(ref)
    _expire(tmp_path)
    endpoint.blob = _other_blob()
    endpoint.index = _index(endpoint.blob, parts=original["parts"][1:], assembly_sha256="d" * 64)
    changed = _open(env, automatic=automatic, fetch=not automatic)
    assert _ref(changed).opensci_sku == "OS-SYNTHETIC-B"
    assert changed.read(_ref(changed)) == endpoint.blob
    # Another update leaves neither part in the offer.
    endpoint.index = _index(endpoint.blob, parts=[])
    _open(env, fetch=True)
    before = len(endpoint.requests)
    for source in (changed, _open(env), _open(env, automatic=True)):
        display = StaticDisplay(source, (VERSION, MECHANICAL_SHA))
        bodies, _ = display.select_bodies(ref.opensci_sku, ("base",), assembly_sha256=pin)
        assert bodies["base"][1]["display_index_sha256"] == first.index_sha256
        assert not display.select_bodies(ref.opensci_sku, ("base",), assembly_sha256="d" * 64)[0]
        assert display.select("OS-SYNTHETIC-B")[1]["display_sha256"] == sha256_hex(endpoint.blob)
    assert len(endpoint.requests) == before
    path, = tmp_path.rglob(f"previous-{first.index_sha256}.v2")
    path.write_bytes(path.read_bytes() + b" ")
    assert not StaticDisplay(_open(env), (VERSION, MECHANICAL_SHA)).select(ref.opensci_sku)[0]


def test_failed_blob_update_does_not_mask_a_good_local_model(endpoint, env, tmp_path):
    first = _open(env, fetch=True)
    ref = _ref(first)
    first.read(ref)
    endpoint.blob = _other_blob()
    endpoint.blob_headers["etag"] = f'"{ref.sha256}"'
    assert first.read(ref) == _glb()
    endpoint.index = _index(endpoint.blob)
    updated = _open(env, fetch=True)
    assert StaticDisplay(updated, (VERSION, MECHANICAL_SHA)).select(ref.opensci_sku)[1]["display_sha256"] == ref.sha256
    path, = tmp_path.rglob("*.glb")
    path.write_bytes(endpoint.blob)
    assert not StaticDisplay(_open(env), (VERSION, MECHANICAL_SHA)).select(ref.opensci_sku)[0]


def test_read_only_cache_still_serves_verified_bytes(endpoint, env, tmp_path, monkeypatch):
    from os_optics.catalog.store import CatalogStore
    from os_optics.catalog.errors import CatalogError, CatalogErrorCode

    first = _open(env, fetch=True)
    first.read(_ref(first))
    _expire(tmp_path)

    def readonly(*args):
        raise CatalogError(CatalogErrorCode.CATALOG_STORE_READ_ONLY, "read only")

    monkeypatch.setattr(CatalogStore, "lock", readonly)
    for source in (first, _open(env, fetch=True), _open(env, automatic=True)):
        assert source.read(_ref(first)) == endpoint.blob
    assert len(endpoint.requests) == 2


@pytest.mark.parametrize("target", ["index", "blob", "no-store", "empty"])
def test_delivered_export_is_retained_only_in_its_own_store(endpoint, env, tmp_path, target):
    endpoint.index = _index(endpoint.blob, usage="export")
    export = _open(env, usage="export", fetch=True)
    ref = _ref(export)
    assert export.read(ref) == endpoint.blob
    path, = tmp_path.rglob("*.glb")
    if target == "index":
        endpoint.index_status = 403
    elif target == "blob":
        endpoint.blob_status = 410
    elif target == "no-store":
        endpoint.index_headers["cache-control"] = "no-store"
        endpoint.blob_headers["cache-control"] = "no-store"
    else:
        endpoint.index = _index(endpoint.blob, usage="export", parts=[])
    refreshed = _open(env, usage="export", fetch=True)
    if target != "empty":
        assert refreshed.read(ref) == endpoint.blob
    assert path.read_bytes() == endpoint.blob
    before = len(endpoint.requests)
    assert _open(env).catalog is None
    local = _open(env, usage="export")
    assert StaticDisplay(local, (VERSION, MECHANICAL_SHA)).select(ref.opensci_sku)[0]
    assert len(endpoint.requests) == before


def test_customer_delivery_never_grants_export(endpoint, env):
    customer = _open(env, fetch=True)
    ref = _ref(customer)
    assert customer.read(ref) == endpoint.blob
    endpoint.index_status = 403
    export = _open(env, usage="export", fetch=True)
    assert export.catalog is None
    assert _open(env, usage="export").catalog is None
    assert _open(env).read(ref) == endpoint.blob


def test_lost_current_index_can_still_replay_a_verified_earlier_delivery(endpoint, env, tmp_path):
    first = _open(env, fetch=True)
    ref = _ref(first)
    assert first.read(ref) == endpoint.blob
    endpoint.index = _index(endpoint.blob, parts=[])
    _open(env, fetch=True)
    current, = tmp_path.rglob("index.v2")
    current.write_bytes(b"interrupted update")
    endpoint.index_status = 403
    before = len(endpoint.requests)
    for source in (_open(env), _open(env, fetch=True), _open(env, automatic=True)):
        assert source.local_only
        assert source.index_sha256 == first.index_sha256
        assert source.read(ref) == endpoint.blob
    assert len(endpoint.requests) == before + 1
