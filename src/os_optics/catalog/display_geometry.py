"""Optional display catalogs and lazy, purpose-bound reads for the native Viewer."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .._vendor.shared_contracts.display_geometry import (
    DISPLAY_GEOMETRY_CATALOG_SCHEMA_VERSION_V2,
    MAX_DISPLAY_ASSET_BYTES,
    DisplayCadRefV2,
    DisplayGeometryCatalogV2,
    DisplayGeometryRefV1,
    DisplayGeometryUsageV1,
    display_glb_problems,
)
from ..assembly_plan.mechanical.model import OPENSCI_VERSION_PATTERN
from . import remote
from .errors import CatalogError
from .store import CatalogStore, display_store, read_bounded_file, sha256_hex

ENV_DISPLAY_TRIAL_TOKEN = "OPENSCI_DISPLAY_TRIAL_TOKEN"
_INDEX_FILE = "index.v2"
_CHECK_FILE = "checked.v2"
_DIGEST = re.compile(r"[a-f0-9]{64}")
_INDEX_LIMIT = remote.MAX_MANIFEST_BYTES
_MAX_TRIAL_CAD_BYTES = 256 * 1024 * 1024
_MAX_APPEARANCE_BYTES = 4 * 1024 * 1024
_INDEX_HEADER_BYTES = 65  # lowercase SHA-256 plus a newline
_IGES_RECORD_BYTES = 80
_IGES_SECTION_OFFSET = 72
_HTTP_RETRYABLE = (408, 429)
_HTTP_SERVER_ERRORS = range(500, 600)
_HTTP_UNAVAILABLE = 503
_HTTP_INVALID_DATA = 422
_WITHDRAWN = (401, 403, 404, 410)
_MIME = {"glb": "model/gltf-binary", "step": "model/step", "igs": "model/iges"}
AssetRef = DisplayCadRefV2 | DisplayGeometryRefV1


def _recent(path: Path, interval: int) -> bool:
    try:
        return 0 <= time.time() - path.stat().st_mtime < interval
    except OSError:
        return False


def _transient(status: int) -> bool:
    return status in _HTTP_RETRYABLE or status in _HTTP_SERVER_ERRORS


def _no_store(headers: dict[str, str]) -> bool:
    return "no-store" in {item.strip().lower() for item in headers.get("cache-control", "").split(",")}


def _media_matches(headers: dict[str, str], mime: str) -> bool:
    return headers.get("content-type", "").split(";", 1)[0].strip().lower() == mime


def _verify_blob(data: bytes, ref: AssetRef, fmt: str) -> None:
    if len(data) != ref.size_bytes or sha256_hex(data) != ref.sha256:
        raise ValueError("display asset size or SHA-256 mismatch")
    if isinstance(ref, DisplayGeometryRefV1):
        try:
            invalid = display_glb_problems(
                data, triangle_count=ref.triangle_count,
                bounds_min_mm=ref.bounds_min_mm, bounds_max_mm=ref.bounds_max_mm,
            )
        except (AttributeError, IndexError, KeyError, OverflowError, RecursionError, TypeError, ValueError):
            invalid = True
        if invalid:
            raise ValueError("display GLB structure or reference metadata is invalid")
    elif fmt == "step":
        if not data.lstrip().startswith(b"ISO-10303-21;") or not data.rstrip().endswith(b"END-ISO-10303-21;"):
            raise ValueError("display STEP file has invalid framing")
    else:
        end = data.rstrip(b"\r\n")[-_IGES_RECORD_BYTES:]
        section = slice(_IGES_SECTION_OFFSET, _IGES_RECORD_BYTES)
        if not re.fullmatch(rb"S {0,6}1", data[section]) or not re.fullmatch(rb"T {0,6}1", end[section]):
            raise ValueError("display IGES file has invalid framing")


@dataclass
class DisplayAssets:
    mechanical_version: str
    mechanical_sha256: str
    usage: str
    catalog: DisplayGeometryCatalogV2 | None = None
    reason: str = "display index is not cached"
    index_sha256: str | None = None
    _store: CatalogStore | None = field(default=None, repr=False)
    _base: str | None = field(default=None, repr=False)
    _token: str | None = field(default=None, repr=False)
    _fetch: bool = field(default=False, repr=False)
    _interval: int = field(default=0, repr=False)
    _memory: dict[str, bytes] = field(default_factory=dict, repr=False)
    _refs: dict[str, list[AssetRef]] = field(default_factory=dict, repr=False)

    # Optional local display hints only. Never persisted, requested or trusted as engineering data.
    cad_appearance: dict[str, Any] | None = field(default=None, repr=False, compare=False)

    def _parse(self, data: bytes) -> DisplayGeometryCatalogV2:
        catalog = DisplayGeometryCatalogV2.from_json(data)
        if (catalog.mechanical_version, catalog.mechanical_sha256, catalog.usage) != (
            self.mechanical_version, self.mechanical_sha256, self.usage,
        ):
            raise ValueError("display index binding differs from the request")
        return catalog

    def _accept(self, catalog: DisplayGeometryCatalogV2, digest: str, reason: str) -> None:
        self.catalog, self.index_sha256, self.reason = catalog, digest, reason
        for part in catalog.parts:
            if part.cad is not None and self.usage == DisplayGeometryUsageV1.INTERNAL_TRIAL:
                self._refs.setdefault(part.cad.sha256, []).append(part.cad)
            for body in part.bodies:
                for ref in body.assets:
                    self._refs.setdefault(ref.sha256, []).append(ref)

    def _load_index(self) -> tuple[DisplayGeometryCatalogV2, str] | None:
        if self._store is None:
            return None
        try:
            record = read_bounded_file(self._store.root / _INDEX_FILE, _INDEX_LIMIT + _INDEX_HEADER_BYTES)
            digest, _, data = record.partition(b"\n")
            actual = sha256_hex(data)
            if digest != actual.encode("ascii"):
                raise ValueError("display index cache checksum mismatch")
            return self._parse(data), actual
        except FileNotFoundError:
            return None
        except (OSError, ValueError, RecursionError):
            self.reason = "cached display index is invalid or unreadable"
            return None

    def _drop_index(self) -> None:
        if self._store is not None:
            (self._store.root / _INDEX_FILE).unlink(missing_ok=True)

    def _disable_cache(self) -> None:
        """Forget the stored index and its blobs before using a no-store response."""

        if self._store is not None:
            self._drop_index()
            (self._store.root / _CHECK_FILE).unlink(missing_ok=True)
            for path in self._store.root.glob("*.glb"):
                path.unlink(missing_ok=True)
            self._store = None

    def _open(self, *, refresh_only: bool = False) -> None:
        # A service heartbeat and Viewer can share one check, including a missing optional index.
        recent = (self._interval > 0 and self._store is not None
                  and _recent(self._store.root / _CHECK_FILE, self._interval))
        if refresh_only and (not self._fetch or recent):
            return
        cached = self._load_index()
        if recent and cached is None and self._store is not None:
            # A lost or damaged positive entry is a cache miss, even inside the interval.
            try:
                recent = read_bounded_file(self._store.root / _CHECK_FILE, 64) == b"-"
            except (ValueError, OSError):
                recent = False
        if not self._fetch or recent:
            if cached is not None:
                self._accept(*cached, "cached display index")
            return
        self._refresh_index(cached)
        if self._store is not None and (self.catalog is not None or not (self._store.root / _INDEX_FILE).exists()):
            # Negative results are paced too. The marker conveys no authority to read a blob.
            try:
                marker = (self.index_sha256 or "-").encode("ascii")
                self._store._write_atomic(self._store.root / _CHECK_FILE, marker)
            except CatalogError:
                pass

    def _request(self, url: str, *, accept: str, limit: int, etag: str | None):
        from .service import AUTOMATIC_TIMEOUT_SECONDS

        if self._interval:
            return remote.fetch_display(url, accept=accept, limit=limit, etag=etag, timeout=AUTOMATIC_TIMEOUT_SECONDS)
        return remote.fetch_display(url, accept=accept, limit=limit, etag=etag, trial_token=self._token)

    def _refresh_index(self, cached: tuple[DisplayGeometryCatalogV2, str] | None) -> None:
        url = f"{self._base}/{self.mechanical_version}.json?schema_version={DISPLAY_GEOMETRY_CATALOG_SCHEMA_VERSION_V2}"
        etag = f'"{cached[1]}"' if cached else None
        try:
            status, headers, data = self._request(
                url, accept="application/json", limit=_INDEX_LIMIT, etag=etag,
            )
        except OSError:
            status, headers, data = _HTTP_UNAVAILABLE, {}, b""
        except ValueError:
            status, headers, data = _HTTP_INVALID_DATA, {}, b""
        if status in (remote.HTTP_OK, remote.HTTP_NOT_MODIFIED) and _no_store(headers):
            self._disable_cache()
        if status == remote.HTTP_NOT_MODIFIED and cached is not None and headers.get("etag", etag) == etag:
            self._accept(*cached, "display index unchanged")
        elif _transient(status):
            if self._interval:
                self._fetch = False
            self.reason = "display index service temporarily unavailable"
            if cached is not None:
                self._accept(*cached, "cached display index (service temporarily unavailable)")
        elif status == remote.HTTP_OK:
            self._replace_index(data, headers)
        else:
            self._drop_index()
            self.reason = ("display index not offered or authorization withdrawn" if status in _WITHDRAWN
                           else f"display index request failed (HTTP {status})")

    def _replace_index(self, data: bytes, headers: dict[str, str]) -> None:
        try:
            if not _media_matches(headers, "application/json"):
                raise ValueError
            catalog = self._parse(data)
            digest = sha256_hex(data)
            if headers.get("etag", f'"{digest}"') != f'"{digest}"':
                raise ValueError
        except (ValueError, RecursionError):
            self._drop_index()
            self.reason = "invalid display index response or mechanical binding"
            return
        if self._store is not None:
            record = digest.encode("ascii") + b"\n" + data
            try:
                self._store._write_atomic(self._store.root / _INDEX_FILE, record)
            except CatalogError:
                self.reason = "display index cache could not be written"
                return
        self._accept(catalog, digest, "downloaded display index")

    def read(self, ref: AssetRef) -> bytes:
        """Read an authorized reference, verifying bytes before passing them to the Viewer."""

        if not isinstance(ref, (DisplayCadRefV2, DisplayGeometryRefV1)) or ref not in self._refs.get(ref.sha256, ()):
            raise ValueError("display asset is absent from the authorized index")
        limit = MAX_DISPLAY_ASSET_BYTES
        if isinstance(ref, DisplayCadRefV2) and self.usage == DisplayGeometryUsageV1.INTERNAL_TRIAL:
            limit = _MAX_TRIAL_CAD_BYTES
        if ref.size_bytes > limit:
            raise ValueError("display asset exceeds its byte limit")
        fmt = ref.format.lower() if isinstance(ref, DisplayCadRefV2) else "glb"
        if self._store is None or not self._fetch:
            return self._read(ref, fmt)
        try:
            with self._store.lock():
                return self._read(ref, fmt)
        except CatalogError:
            raise OSError("display cache is unavailable") from None

    def _read(self, ref: AssetRef, fmt: str) -> bytes:
        if self._store is not None:
            try:
                with (self._store.root / _INDEX_FILE).open("rb") as index:
                    active = index.read(_INDEX_HEADER_BYTES) == f"{self.index_sha256}\n".encode("ascii")
            except OSError:
                active = False
            if not active:
                raise ValueError("display index is no longer current")
        trial = self.usage == DisplayGeometryUsageV1.INTERNAL_TRIAL
        store = self._store
        path = store.root / f"{ref.sha256}.{fmt}" if store is not None and fmt == "glb" else None
        cached = self._memory.get(ref.sha256) if trial else None
        if path is not None and ref.cacheable:
            try:
                candidate = read_bounded_file(path, ref.size_bytes)
                _verify_blob(candidate, ref, fmt)
                cached = candidate
            except (OSError, ValueError):
                pass
        # Trial bytes require successful authorization on every read.
        fallback = None if trial else cached
        if fallback is not None and self._interval and path is not None and _recent(path, self._interval):
            return fallback
        if not self._fetch:
            if fallback is not None:
                return fallback
            raise OSError("display asset is missing or invalid in the offline cache")
        etag = f'"{ref.sha256}"' if cached is not None else None
        try:
            status, headers, data = self._request(
                f"{self._base}/blobs/{ref.sha256}.{fmt}", accept=_MIME[fmt],
                limit=ref.size_bytes, etag=etag,
            )
        except OSError:
            if self._interval:
                self._fetch = False  # Do not repeat a connection timeout for every part in this scene.
            if fallback is not None:
                return fallback
            raise
        no_store = status in (remote.HTTP_OK, remote.HTTP_NOT_MODIFIED) and _no_store(headers)
        if path is not None and (status in _WITHDRAWN or no_store):
            path.unlink(missing_ok=True)
        if status in _WITHDRAWN:
            if trial:
                self._memory.pop(ref.sha256, None)
            raise ValueError("display asset not offered or authorization withdrawn")
        if status == remote.HTTP_NOT_MODIFIED:
            # Another read may have evicted these bytes during the request.
            if trial and self._memory.get(ref.sha256) is not cached:
                cached = None
            if cached is not None and headers.get("etag", etag) == etag:
                if path is not None and not no_store:
                    try:
                        os.utime(path)
                    except OSError:
                        pass  # A verified response is usable even when the timestamp cannot be updated.
                return cached
            raise ValueError("display asset returned an unexpected not-modified response")
        if _transient(status) and fallback is not None:
            return fallback
        if status != remote.HTTP_OK:
            raise OSError(f"display asset request failed (HTTP {status})")
        if not _media_matches(headers, _MIME[fmt]):
            raise ValueError("invalid display asset media type")
        _verify_blob(data, ref, fmt)
        if trial:
            self._memory[ref.sha256] = data
        elif path is not None and store is not None and ref.cacheable and not no_store:
            # Verify BIN geometry with the same decoder the Viewer uses before writing a GLB.
            from ..viewer.display_geometry import _glb_meshes

            _glb_meshes(data, ref, ())
            store._write_atomic(path, data)
        return data


def _local_appearance(path: str) -> dict[str, Any] | None:
    """Optional local file. Invalid, stale or unavailable hints must not prevent a CAD view."""
    try:
        source = Path(path)
        if source.is_file():
            hints = json.loads(read_bounded_file(source, _MAX_APPEARANCE_BYTES))
            if isinstance(hints, dict):
                return hints
    except (OSError, ValueError, RecursionError):
        pass
    return None


def open_display_catalog(
    *, mechanical_version: str, mechanical_sha256: str, fetch: bool = False,
    usage: str = "customer_cache", environ: Any = None, automatic: bool = False, refresh_only: bool = False,
) -> DisplayAssets:
    """Open the exact bound V2 index. Automatic access covers only customer-cache viewing.

    A heartbeat can set refresh_only to skip parsing a fresh local index. Explicit fetch always
    revalidates, including when automatic checks have been disabled.
    """

    assets = DisplayAssets(mechanical_version, mechanical_sha256, usage)
    environ = os.environ if environ is None else environ
    if not re.fullmatch(OPENSCI_VERSION_PATTERN, mechanical_version) or not _DIGEST.fullmatch(mechanical_sha256):
        assets.reason = "invalid display mechanical identity"
        return assets
    try:
        checked_usage = DisplayGeometryUsageV1(usage)
        location = remote.mechanical_manifest_url(remote.manifest_url(environ))
    except (CatalogError, ValueError):
        assets.reason = "invalid display usage or catalog service configuration"
        return assets
    if location is None:
        assets.reason = "configured catalog mirror does not offer display indexes"
        return assets
    origin = remote.origin_of(location)
    assets._base = origin + remote.DISPLAY_PATH
    if automatic and not fetch and checked_usage is DisplayGeometryUsageV1.CUSTOMER_CACHE:
        from .service import check_interval

        assets._interval = check_interval(environ)
    assets._fetch = fetch or assets._interval > 0
    if checked_usage is DisplayGeometryUsageV1.INTERNAL_TRIAL:
        if not assets._fetch:
            assets.reason = "display trial requires explicit network access"
            return assets
        if not remote.is_loopback_url(origin):
            assets.reason = "display trial requires a loopback service"
            return assets
        token = environ.get(ENV_DISPLAY_TRIAL_TOKEN, "")
        if not isinstance(token, str) or not re.fullmatch(r"[!-~]{32,}", token):
            assets.reason = "display trial token is missing or invalid"
            return assets
        assets._token = token
    else:
        assets._store = display_store(origin=origin, usage=usage, mechanical_version=mechanical_version,
                                      mechanical_sha256=mechanical_sha256, environ=environ)
    opening = False
    try:
        if assets._store is not None and assets._fetch:
            with assets._store.lock():
                opening = True
                assets._open(refresh_only=refresh_only)
        else:
            assets._open(refresh_only=refresh_only)
    except (CatalogError, OSError):
        assets.reason = "display index cache is unavailable"
        # Only lock acquisition can fall back. A failed withdrawal must never reopen a stale index.
        if not opening and assets._interval and not refresh_only:
            assets._fetch = False
            assets._open()
    path = environ.get("OPENSCI_CAD_APPEARANCE")
    if assets.catalog is not None and checked_usage is DisplayGeometryUsageV1.INTERNAL_TRIAL and isinstance(path, str) and path:
        assets.cad_appearance = _local_appearance(path)
    return assets
