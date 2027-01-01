"""Optional display catalogs and lazy, purpose-bound reads for the native Viewer."""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Iterator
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
)
from ..assembly_plan.mechanical.model import OPENSCI_VERSION_PATTERN
from . import remote
from .errors import CatalogError
from .store import CatalogStore, display_store, read_bounded_file, sha256_hex

ENV_DISPLAY_TRIAL_TOKEN = "OPENSCI_DISPLAY_TRIAL_TOKEN"
_INDEX_FILE = "index.v2"
_CHECK_FILE = "checked.v2"
# The check marker: one kind byte and a 64-digit SHA-256, or the kind byte and a random no-store nonce.
_MARKER_MAX_BYTES = 65
_NO_STORE_NONCE_BYTES = 16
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


@dataclass(frozen=True)
class _StoredIndex:
    catalog: DisplayGeometryCatalogV2
    digest: str
    record: bytes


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
        # Check the BIN data as well as the declared shape, including on historical reads.
        from ..viewer.display_geometry import _glb_meshes

        _glb_meshes(data, ref, ())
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
    _offer: bytes | None = field(default=None, repr=False)
    _no_store: bool = field(default=False, repr=False)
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

    def _load_index(self, name: str = _INDEX_FILE) -> _StoredIndex | None:
        if self._store is None:
            return None
        try:
            record = read_bounded_file(self._store.root / name, _INDEX_LIMIT + _INDEX_HEADER_BYTES)
            digest, _, data = record.partition(b"\n")
            actual = sha256_hex(data)
            if digest != actual.encode("ascii") or name not in (_INDEX_FILE, f"previous-{actual}.v2"):
                raise ValueError("display index cache checksum mismatch")
            return _StoredIndex(self._parse(data), actual, record)
        except FileNotFoundError:
            return None
        except (OSError, ValueError, RecursionError):
            if name == _INDEX_FILE:
                self.reason = "cached display index is invalid or unreadable"
            return None

    def _previous_indexes(self) -> Iterator[_StoredIndex]:
        """Recheck each saved record against its name and the requested binding."""
        if self._store is None:
            return
        root = self._store.root
        # A no-store response can temporarily supersede the durable index in this view.
        names = [_INDEX_FILE] if self._no_store else []
        previous = []
        for path in root.glob("previous-*.v2"):
            try:
                previous.append((path.stat().st_mtime_ns, path.name))
            except OSError:
                continue
        names.extend(name for _, name in sorted(previous, reverse=True))
        for name in names:
            stored = self._load_index(name)
            if stored is not None and stored.digest != self.index_sha256:
                yield stored

    def local_history(self) -> Iterator[DisplayAssets]:
        """Local-only readers for earlier indexes in this usage-specific store."""
        for stored in self._previous_indexes():
            local = DisplayAssets(self.mechanical_version, self.mechanical_sha256, self.usage, _store=self._store)
            local._accept(stored.catalog, stored.digest, "cached display index")
            yield local

    @property
    def local_only(self) -> bool:
        return self._store is not None and not self._fetch

    def _marker(self) -> bytes | None:
        if self._store is not None:
            try:
                return read_bounded_file(self._store.root / _CHECK_FILE, _MARKER_MAX_BYTES)
            except (OSError, ValueError):
                pass
        return None

    def _use_local(self, cached: _StoredIndex | None, reason: str) -> None:
        self._fetch = False
        stored = cached or next(self._previous_indexes(), None)
        if stored is not None:
            self._accept(stored.catalog, stored.digest, reason)

    def _open(self, *, refresh_only: bool = False) -> None:
        recent = (self._interval > 0 and self._store is not None
                  and _recent(self._store.root / _CHECK_FILE, self._interval))
        if refresh_only and (not self._fetch or recent):
            return
        cached = self._load_index()
        if recent:
            marker = self._marker()
            if cached and marker == b"+" + cached.digest.encode("ascii"):
                self._offer = marker
            elif marker == b"-":
                self._fetch = False
            else:
                recent = False  # Lost, damaged, legacy or memory-only entry. Check again.
        if not self._fetch:
            self._use_local(cached, "cached display index")
            return
        if recent and cached is not None:
            self._accept(cached.catalog, cached.digest, "cached display index")
            return

        # Under the binding lock, retire only permission to fetch. Even an interrupted
        # refresh leaves the last delivered index usable offline.
        conditional = True
        if self._store is not None:
            conditional = self._marker() not in (None, b"-")
            self._store._write_atomic(self._store.root / _CHECK_FILE, b"-")
        self._refresh_index(cached, conditional=conditional)
        if self._store is not None:
            if self.index_sha256 is None:
                self._use_local(cached, self.reason)
            else:
                # A no-store offer lives only on this handle. Persist no response metadata.
                self._offer = b"?" + os.urandom(_NO_STORE_NONCE_BYTES) if self._no_store else b"+" + self.index_sha256.encode("ascii")
                self._store._write_atomic(self._store.root / _CHECK_FILE, self._offer)

    def _request(self, url: str, *, accept: str, limit: int, etag: str | None):
        from .service import AUTOMATIC_TIMEOUT_SECONDS

        if self._interval:
            return remote.fetch_display(url, accept=accept, limit=limit, etag=etag, timeout=AUTOMATIC_TIMEOUT_SECONDS)
        return remote.fetch_display(url, accept=accept, limit=limit, etag=etag, trial_token=self._token)

    def _refresh_index(self, cached: _StoredIndex | None, *, conditional: bool) -> None:
        url = f"{self._base}/{self.mechanical_version}.json?schema_version={DISPLAY_GEOMETRY_CATALOG_SCHEMA_VERSION_V2}"
        etag = f'"{cached.digest}"' if cached and conditional else None
        try:
            status, headers, data = self._request(
                url, accept="application/json", limit=_INDEX_LIMIT, etag=etag,
            )
        except OSError:
            status, headers, data = _HTTP_UNAVAILABLE, {}, b""
        except ValueError:
            status, headers, data = _HTTP_INVALID_DATA, {}, b""
        self._no_store = status in (remote.HTTP_OK, remote.HTTP_NOT_MODIFIED) and _no_store(headers)
        if status == remote.HTTP_NOT_MODIFIED and etag and cached is not None and headers.get("etag", etag) == etag:
            self._accept(cached.catalog, cached.digest, "display index unchanged")
        elif _transient(status):
            self.reason = "display index service temporarily unavailable"
        elif status == remote.HTTP_OK:
            self._replace_index(data, headers, cached)
        else:
            self.reason = ("display index not offered or authorization withdrawn" if status in _WITHDRAWN
                           else f"display index request failed (HTTP {status})")

    def _replace_index(self, data: bytes, headers: dict[str, str], cached: _StoredIndex | None) -> None:
        try:
            if not _media_matches(headers, "application/json"):
                raise ValueError
            catalog = self._parse(data)
            digest = sha256_hex(data)
            if headers.get("etag", f'"{digest}"') != f'"{digest}"':
                raise ValueError
        except (ValueError, RecursionError):
            self.reason = "invalid display index response or mechanical binding"
            return
        if self._store is not None and not self._no_store:
            record = digest.encode("ascii") + b"\n" + data
            root = self._store.root
            try:
                # Keep original records, including styles and assembly pins. Never synthesize
                # a union index or use old references to download missing bodies.
                if cached and cached.digest != digest and any(
                    (root / f"{ref.sha256}.glb").is_file()
                    for part in cached.catalog.parts for body in part.bodies for ref in body.assets
                ):
                    self._store._write_atomic(root / f"previous-{cached.digest}.v2", cached.record)
                self._store._write_atomic(root / _INDEX_FILE, record)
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
        trial = self.usage == DisplayGeometryUsageV1.INTERNAL_TRIAL
        path = self._store.root / f"{ref.sha256}.glb" if self._store is not None and fmt == "glb" else None
        cached = self._memory.get(ref.sha256) if trial else None
        if path is not None and ref.cacheable:
            try:
                candidate = read_bounded_file(path, ref.size_bytes)
                _verify_blob(candidate, ref, fmt)
                cached = candidate
            except (OSError, ValueError):
                pass
        if cached is not None and self._interval and path is not None and _recent(path, self._interval):
            return cached
        try:
            if not self._fetch:
                return self._local(cached)
            if self._store is None:
                return self._download(ref, fmt, path, cached)
            with self._store.lock():
                if self._offer is None or self._marker() != self._offer:
                    return self._local(cached)
                return self._download(ref, fmt, path, cached)
        except (CatalogError, OSError, ValueError) as exc:
            if cached is not None and not trial:
                return cached
            if isinstance(exc, CatalogError):
                raise OSError("display cache is unavailable") from None
            raise

    @staticmethod
    def _local(cached: bytes | None) -> bytes:
        if cached is None:
            raise OSError("display asset is missing or invalid in the offline cache")
        return cached

    def _download(self, ref: AssetRef, fmt: str, path: Path | None, cached: bytes | None) -> bytes:
        store = self._store
        etag = f'"{ref.sha256}"' if cached is not None else None
        if store is not None:
            # Suspend the offer before the request so a denial cannot leave stale
            # permission behind even if the disk becomes unwritable. Preserve its clock.
            checked = store.root / _CHECK_FILE
            pending = store.root / "pending.v2"
            os.replace(checked, pending)
        try:
            status, headers, data = self._request(
                f"{self._base}/blobs/{ref.sha256}.{fmt}", accept=_MIME[fmt],
                limit=ref.size_bytes, etag=etag,
            )
        except OSError:
            if self._interval:
                self._fetch = False
            if cached is not None and self.usage != DisplayGeometryUsageV1.INTERNAL_TRIAL:
                return cached
            raise
        if store is not None:
            if status in _WITHDRAWN:
                store._write_atomic(checked, b"-")
            else:
                os.replace(pending, checked)
        trial = self.usage == DisplayGeometryUsageV1.INTERNAL_TRIAL
        no_store = self._no_store or _no_store(headers)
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
        if _transient(status) and cached is not None and not trial:
            return cached
        if status != remote.HTTP_OK:
            raise OSError(f"display asset request failed (HTTP {status})")
        if not _media_matches(headers, _MIME[fmt]):
            raise ValueError("invalid display asset media type")
        if headers.get("etag", f'"{ref.sha256}"') != f'"{ref.sha256}"':
            raise ValueError("display asset ETag mismatch")
        _verify_blob(data, ref, fmt)
        if trial:
            self._memory[ref.sha256] = data
        elif path is not None and store is not None and ref.cacheable and not no_store:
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
    try:
        if assets._store is not None and assets._fetch:
            with assets._store.lock():
                assets._open(refresh_only=refresh_only)
        else:
            assets._open(refresh_only=refresh_only)
    except (CatalogError, OSError):
        assets.reason = "display index cache is unavailable"
        if assets._store is not None and not refresh_only:
            assets._fetch = False
            if assets.catalog is None:
                assets._open()
    path = environ.get("OPENSCI_CAD_APPEARANCE")
    if assets.catalog is not None and checked_usage is DisplayGeometryUsageV1.INTERNAL_TRIAL and isinstance(path, str) and path:
        assets.cad_appearance = _local_appearance(path)
    return assets
