"""Verify optional assembly inputs without changing the ordinary mechanical solver's identity set.

The mechanical manifest binds one content-addressed file to both published releases. Only an explicit sync
can set the active descriptor in the mechanical store. Reads use that descriptor and never fetch a file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..assembly_plan.mechanical.model import AssemblyCatalogEntryV1
from . import remote
from .errors import CatalogError, CatalogErrorCode
from .mechanical import MechanicalStore
from .store import CatalogStore, read_bounded_file, sha256_hex


def _integrity(message: str) -> CatalogError:
    return CatalogError(CatalogErrorCode.CATALOG_INTEGRITY_FAILED, message)


def _active_optical(store: CatalogStore, digest: str) -> bytes | None:
    state = store.read_state()
    active = state.active_release
    if not state.usable_active or active is None or active.sha256 != digest:
        return None
    return store.read_release(active)


def _path(store: MechanicalStore, entry: AssemblyCatalogEntryV1) -> Path:
    return store.root / "assembly" / f"{entry.sha256}.json"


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


def load_assembly_catalog_for_sha(mechanical_sha256: str, optical: bytes | None = None, *,
                                  environ: Any = None) -> tuple[bytes, str] | None:
    """Resolve the optional inputs for a verified mechanical digest and explicit or active optical bytes."""

    store = MechanicalStore.from_environment(environ)
    entry = _descriptor(store.state())
    if entry is None or entry.mechanical_sha256 != mechanical_sha256:
        return None
    if optical is None:
        if _active_optical(CatalogStore(store.root.parent), entry.optical_sha256) is None:
            return None
    elif sha256_hex(optical) != entry.optical_sha256:
        return None
    return _read(store, entry), entry.sha256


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
    """Check the active descriptor and its immutable bytes even if another optical release is now active."""

    try:
        entry = _descriptor(store.state())
        if entry is None:
            return None
        _read(store, entry)
    except CatalogError as exc:
        return {"ok": False, "problem": exc.as_dict()}
    return {"ok": True, **entry.model_dump(mode="json")}
