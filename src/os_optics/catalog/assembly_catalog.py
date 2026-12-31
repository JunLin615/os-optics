"""Verify optional assembly inputs without changing the ordinary mechanical solver's identity set.

The mechanical manifest binds one content-addressed file to both published releases. Synchronization sets the
descriptor for that pair in the mechanical store. Reads use the local selection and never fetch a file.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from ..assembly_plan.mechanical.model import AssemblyCatalogEntryV1
from . import remote
from .errors import CatalogError, CatalogErrorCode
from .mechanical import MechanicalStore
from .store import CatalogStore, cache_io_path, read_bounded_file, sha256_hex

ENV_ASSEMBLY_ARCHIVE = "OPENSCI_ASSEMBLY_ARCHIVE"


def _integrity(message: str) -> CatalogError:
    return CatalogError(CatalogErrorCode.CATALOG_INTEGRITY_FAILED, message)


def _active_optical(store: CatalogStore, digest: str) -> bytes | None:
    state = store.read_state()
    active = state.active_release
    if not state.usable_active or active is None or active.sha256 != digest:
        return None
    return store.read_release(active)


def _path(store: MechanicalStore, entry: AssemblyCatalogEntryV1) -> Path:
    return cache_io_path(store.root / "assembly" / f"{entry.sha256}.json")


def _matches(data: bytes, entry: AssemblyCatalogEntryV1) -> bool:
    return len(data) == entry.size_bytes and sha256_hex(data) == entry.sha256


def _read(store: MechanicalStore, entry: AssemblyCatalogEntryV1) -> bytes:
    try:
        data = read_bounded_file(_path(store, entry), entry.size_bytes)
    except (OSError, ValueError):
        raise _integrity("cannot read the stored assembly catalog; run 'os-optics catalog sync' to repair it") from None
    if not _matches(data, entry):
        raise _integrity("the stored assembly catalog changed; run 'os-optics catalog sync' to repair it")
    return data


def _descriptor(state: dict[str, Any]) -> AssemblyCatalogEntryV1 | None:
    if "assembly_catalog" not in state:
        return None
    try:
        entry = AssemblyCatalogEntryV1.model_validate(state["assembly_catalog"])
    except ValueError:
        raise _integrity("invalid stored assembly catalog descriptor") from None
    if (state["active"] != entry.mechanical_version
            or state["stored"][entry.mechanical_version]["sha256"] != entry.mechanical_sha256):
        raise _integrity("the stored assembly catalog does not match its mechanical release")
    return entry


def _bound_entry(store: MechanicalStore, mechanical_sha256: str, optical: bytes | None) -> AssemblyCatalogEntryV1 | None:
    state = store.state()
    entry = _descriptor(state)
    if entry is None and not state.get("assembly_pairs"):
        return None
    if optical is None:
        catalog = CatalogStore(store.root.parent)
        selection = catalog.read_state()
        active = selection.active_release
        if not selection.usable_active or active is None:
            return None
        optical = catalog.read_release(active)
    optical_sha256 = sha256_hex(optical)
    if entry and (entry.mechanical_sha256, entry.optical_sha256) == (mechanical_sha256, optical_sha256):
        return entry
    pair = f"{mechanical_sha256}:{optical_sha256}"
    previous = state.get("assembly_pairs", {}).get(pair)
    return _previous_entry(state, pair, previous) if previous is not None else None


def _previous_entry(state: dict[str, Any], pair: str, descriptor: Any) -> AssemblyCatalogEntryV1:
    try:
        entry = AssemblyCatalogEntryV1.model_validate(descriptor)
    except ValueError:
        raise _integrity("invalid stored assembly catalog descriptor") from None
    if (pair != f"{entry.mechanical_sha256}:{entry.optical_sha256}"
            or state["stored"].get(entry.mechanical_version, {}).get("sha256") != entry.mechanical_sha256):
        raise _integrity("the stored assembly catalog does not match its release pair")
    return entry


def load_assembly_catalog_for_sha(mechanical_sha256: str, optical: bytes | None = None, *,
                                  environ: Any = None) -> tuple[bytes, str] | None:
    """Resolve the optional inputs for a verified mechanical digest and explicit or active optical bytes."""

    store = MechanicalStore.from_environment(environ)
    entry = _bound_entry(store, mechanical_sha256, optical)
    if entry is None:
        return None
    return _read(store, entry), entry.sha256


def _archive_entries(index: Path) -> dict[str, AssemblyCatalogEntryV1]:
    """Only descriptors approved by the operator can contribute a filename or an integrity pin."""
    def unique(pairs):
        row = dict(pairs)
        if len(row) != len(pairs):
            raise ValueError("duplicate archive field")
        return row

    try:
        if not index.is_absolute() or not index.is_file():
            raise ValueError
        rows = json.loads(read_bounded_file(index, remote.MAX_MANIFEST_BYTES), object_pairs_hook=unique)
        if not isinstance(rows, list):
            raise ValueError
        entries = [AssemblyCatalogEntryV1.model_validate(row) for row in rows]
        by_digest = {entry.sha256: entry for entry in entries}
        if len(by_digest) != len(entries):
            raise ValueError
        return by_digest
    except (OSError, ValueError, RecursionError):
        raise _integrity(f"invalid assembly archive index in {ENV_ASSEMBLY_ARCHIVE}") from None


def load_replay_catalog(mechanical: bytes, optical: bytes, library_sha256: str, *,
                        environ: Any = None) -> tuple[bytes, str, bool] | None:
    """Resolve an original snapshot pin offline, requiring the same optical and mechanical pair."""
    store = MechanicalStore.from_environment(environ)
    active = _bound_entry(store, sha256_hex(mechanical), optical)
    if active is None:
        return None
    if active.sha256 == library_sha256:
        return _read(store, active), active.sha256, False
    path = (os.environ if environ is None else environ).get(ENV_ASSEMBLY_ARCHIVE)
    # Treat the snapshot as a selector only. Never construct a path from an untrusted digest.
    entry = _archive_entries(Path(path)).get(library_sha256) if path and isinstance(library_sha256, str) else None
    if entry is None:
        raise CatalogError(CatalogErrorCode.CATALOG_NOT_AVAILABLE,
                           "no approved archive for this snapshot. Restore its reviewed inputs or solve a new composition.")
    if (entry.mechanical_version != active.mechanical_version or entry.mechanical_sha256 != active.mechanical_sha256
            or entry.optical_sha256 != active.optical_sha256):
        raise _integrity("archived assembly inputs do not match the active optical and mechanical releases")
    try:
        raw = _read(store, entry)
    except CatalogError:
        raise _integrity("restore the approved archived assembly file for this snapshot or solve a new composition") from None
    return raw, entry.sha256, True


def load_assembly_catalog(mechanical: bytes, optical: bytes | None = None, *,
                          environ: Any = None) -> tuple[bytes, str] | None:
    """Return verified assembly bytes and the manifest pin, or None when this release pair has no inputs."""

    return load_assembly_catalog_for_sha(sha256_hex(mechanical), optical, environ=environ)


def assembly_current(store: MechanicalStore, expected: AssemblyCatalogEntryV1) -> bool:
    """Check both the local extension and the active optical release without downloading anything."""

    try:
        if _descriptor(store.state()) != expected:
            return False
        _read(store, expected)
        return _active_optical(CatalogStore(store.root.parent), expected.optical_sha256) is not None
    except CatalogError:
        return False


def prepare_assembly_catalog(store: MechanicalStore, url: str, entry: AssemblyCatalogEntryV1,
                             mechanical: bytes, timeout: float) -> dict[str, Any]:
    """Validate and stage the bytes before the corresponding mechanical release becomes active."""

    from ..assembly_plan.composition import CompositionPlanner

    catalog = CatalogStore(store.root.parent)
    optical = _active_optical(catalog, entry.optical_sha256)
    if optical is None or sha256_hex(mechanical) != entry.mechanical_sha256:
        raise _integrity("the assembly catalog requires the matching optical and mechanical releases")
    try:
        data = _read(store, entry)
        downloaded = False
    except CatalogError:
        data = remote.fetch_assembly_catalog(url, entry, timeout=timeout)
        downloaded = True
        if not _matches(data, entry):
            raise _integrity("the assembly download differs from the manifest's size or SHA-256")
    # Use the solver's validation of the outer schema, nested digests, typed identities and reference requirements.
    try:
        planner = CompositionPlanner(mechanical, optical, data, trusted_sha256=entry.sha256)
        if any(r["sku"] not in planner.identities for r in planner.recipes.values()):
            raise ValueError("recipe refers to an unknown identity")
    except (ValueError, TypeError, AttributeError, KeyError, IndexError, ArithmeticError, RecursionError, StopIteration):
        raise _integrity("invalid assembly inputs or nested library bindings") from None
    if downloaded:
        with catalog.lock():
            catalog._write_atomic(_path(store, entry), data)
    ordinary = len(planner.sources.documents[0].document.identities)
    return {**entry.model_dump(mode="json"), "outcome": "DOWNLOADED" if downloaded else "ALREADY_STORED",
            "recipes": len(planner.recipes), "identities": len(planner.identities) - ordinary}


def verify_assembly_catalog(store: MechanicalStore) -> dict[str, Any] | None:
    """Verify the local selections, including pairs that are no longer active."""

    try:
        state = store.state()
        for pair, descriptor in state.get("assembly_pairs", {}).items():
            _read(store, _previous_entry(state, pair, descriptor))
        entry = _descriptor(state)
        if entry is None:
            return None
        _read(store, entry)
    except CatalogError as exc:
        return {"ok": False, "problem": exc.as_dict()}
    return {"ok": True, **entry.model_dump(mode="json")}
