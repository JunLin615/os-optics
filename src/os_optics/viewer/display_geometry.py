"""Select and verify one complete local display representation per product in a scene."""

from __future__ import annotations

import math
import re
from dataclasses import replace
from hashlib import sha256
from threading import Lock
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from .._vendor.shared_contracts.assembly_preview import parse_glb
from .._vendor.shared_contracts.display_geometry import (
    DisplayCadRefV2,
    DisplayGeometryCatalogV2,
    DisplayGeometryRefV1,
    DisplayGeometryStyleV1,
    display_glb_problems,
)
from ..assembly_plan.mechanical.model import OPENSCI_VERSION_PATTERN
from .assembly import FLOAT32, INDEX_TYPES, _NORMAL_LENGTH_ATOL, _accessor, _check_accessor, _index, _part_primitives
from .model import ViewMesh
from .optical import ViewerInputError

if TYPE_CHECKING:
    from ..assembly_plan.contract import AssemblyPlanRevisionV1
    from ..assembly_plan.projection import ProjectionContext


class DisplayAssets(Protocol):
    """The caller supplies an authorized index and reader. Scene construction never opens a catalog store."""

    mechanical_version: str
    mechanical_sha256: str
    usage: str
    catalog: DisplayGeometryCatalogV2 | None
    reason: str
    index_sha256: str | None

    def read(self, ref: DisplayCadRefV2 | DisplayGeometryRefV1) -> bytes: ...


BOUNDS_TOLERANCE_MM = 0.001
_DEFAULT_GLB_RGBA = (0.65, 0.65, 0.65, 1.0)
_MAX_CAD_APPEARANCE_RANGES = 4096
_SHA256 = re.compile(r"[0-9a-f]{64}")


_INDEX_SOURCES = {
    "cached display index": "cache",
    "display index unchanged": "revalidated_cache",
    "cached display index (service temporarily unavailable)": "cache",
    "downloaded display index": "download",
}
_INDEX_REASONS = frozenset({
    "display index is not cached", "cached display index is invalid or unreadable",
    "display index service temporarily unavailable", "display index not offered or authorization withdrawn",
    "invalid display index response or mechanical binding", "display index cache could not be written",
    "invalid display mechanical identity", "invalid display usage or catalog service configuration",
    "configured catalog mirror does not offer display indexes", "display trial requires explicit network access",
    "display trial token is missing or invalid", "display index cache is unavailable",
})
_SAFE_CAD_ERRORS = frozenset({
    "CAD viewing requires OPENSCI_CAD_PYTHON and the optional CAD worker",
    "The configured CAD worker could not be run",
    "The CAD worker could not read or fully tessellate the model",
    "The CAD worker returned an invalid mesh archive",
})
_IGS_MEMORY_ERROR = "The CAD worker cannot import catalog IGES in memory on this host"


def plan_display_binding(
    revision: AssemblyPlanRevisionV1, context: ProjectionContext,
) -> tuple[tuple[str, str] | None, frozenset[str] | None]:
    """Use the revision and its independently loaded mechanical document, never the asset source."""

    expected = next((ref for ref in revision.bindings.mechanical if ref.publisher.value == "OPENSCI"), None)
    actual = context.mechanical.opensci
    if expected is None or actual is None:
        return None, None
    if (expected.mechanical_version, expected.sha256) != (actual.document.mechanical_version, actual.sha256):
        return None, None
    return (expected.mechanical_version, expected.sha256), frozenset(i.opensci_sku for i in actual.document.identities)


def _finite_json(value: Any) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("non-finite GLB number")
    if isinstance(value, dict):
        for item in value.values():
            _finite_json(item)
    elif isinstance(value, list):
        for item in value:
            _finite_json(item)


def _check_mesh(mesh: ViewMesh) -> None:
    positions, triangles, normals = mesh.positions, mesh.triangles, mesh.normals
    if (positions.ndim != 2 or positions.shape[1] != 3 or not len(positions)
            or not np.isfinite(positions).all() or np.max(np.abs(positions)) > np.finfo(np.float32).max):
        raise ValueError("display mesh has invalid vertices")
    if (triangles.ndim != 2 or triangles.shape[1] != 3 or not len(triangles)
            or not np.issubdtype(triangles.dtype, np.integer) or triangles.min() < 0 or triangles.max() >= len(positions)):
        raise ValueError("display mesh has invalid triangle indices")
    if normals is not None and (normals.shape != positions.shape
                                or not np.allclose(np.linalg.norm(normals, axis=1), 1, atol=_NORMAL_LENGTH_ATOL)):
        raise ValueError("display mesh has invalid normals")
    if len(mesh.rgb) != 3 or any(not 0 <= v <= 1 for v in (*mesh.rgb, mesh.alpha, mesh.metallic, mesh.roughness)):
        raise ValueError("display mesh has invalid material values")


def _glb_meshes(data: bytes, ref: DisplayGeometryRefV1, styles: tuple[DisplayGeometryStyleV1, ...]) -> tuple[ViewMesh, ...]:
    """Decode the contract's single local mesh and check the actual BIN geometry against its reference."""

    try:
        document, binary = parse_glb(data)
        _finite_json(document)
        problems = display_glb_problems(data, triangle_count=ref.triangle_count,
                                        bounds_min_mm=ref.bounds_min_mm, bounds_max_mm=ref.bounds_max_mm)
        if problems:
            raise ValueError("GLB structure or declared geometry differs from the display reference")
        buffers = document["buffers"]
        if len(buffers) != 1 or type(length := buffers[0]["byteLength"]) is not int or not 0 <= len(binary) - length < 4:
            raise ValueError("GLB buffer does not match its BIN chunk")
        primitives = document["meshes"][0]["primitives"]
        for primitive in primitives:
            attributes = primitive["attributes"]
            _check_accessor(document, attributes["POSITION"], "VEC3", (FLOAT32,), 3)
            _check_accessor(document, primitive["indices"], "SCALAR", tuple(INDEX_TYPES), 1)
            if "NORMAL" in attributes:
                _check_accessor(document, attributes["NORMAL"], "VEC3", (FLOAT32,), 3)
        # Ignore an out-of-date style mapping for the entire asset.
        by_index = {style.primitive_index: style for style in styles}
        stale_styles = any(i >= len(primitives) for i in by_index)
        if stale_styles:
            by_index.clear()
        meshes = []
        for i, ((positions, triangles), primitive) in enumerate(zip(_part_primitives(document, binary), primitives, strict=True)):
            normal = primitive["attributes"].get("NORMAL")
            normals = None if normal is None else _accessor(document, binary, normal, "<f4", 3).reshape(-1, 3)
            material = _index(document["materials"], primitive["material"]) if "material" in primitive else {}
            pbr = material.get("pbrMetallicRoughness", {})
            style = by_index.get(i)
            if style is not None:
                rgba, metallic, roughness = style.base_color_rgba, style.metallic, style.roughness
            elif stale_styles:
                rgba, metallic, roughness = _DEFAULT_GLB_RGBA, 0.0, 0.5
            else:
                rgba = pbr.get("baseColorFactor", _DEFAULT_GLB_RGBA)
                metallic, roughness = pbr.get("metallicFactor", 0.0), pbr.get("roughnessFactor", 0.5)
            mesh = ViewMesh(positions, triangles, tuple(rgba[:3]), rgba[3], material.get("name", "GLB"),
                            normals=normals, metallic=metallic, roughness=roughness)
            _check_mesh(mesh)
            meshes.append(mesh)
        if sum(len(mesh.triangles) for mesh in meshes) != ref.triangle_count:
            raise ValueError("decoded GLB triangle count differs from the display reference")
        lo = np.min([mesh.positions.min(axis=0) for mesh in meshes], axis=0)
        hi = np.max([mesh.positions.max(axis=0) for mesh in meshes], axis=0)
        if not (np.allclose(lo, ref.bounds_min_mm, rtol=0, atol=BOUNDS_TOLERANCE_MM)
                and np.allclose(hi, ref.bounds_max_mm, rtol=0, atol=BOUNDS_TOLERANCE_MM)):
            raise ValueError("decoded GLB bounds differ from the display reference")
        return tuple(meshes)
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError, RecursionError):
        raise ValueError("malformed GLB geometry or material") from None


_DisplayBodies = dict[str, tuple[tuple[ViewMesh, ...], dict[str, Any]]]


def _cad_appearance(mesh: ViewMesh, digest: str, hints: Any) -> ViewMesh:
    """Bind a local finish only to the exact source and its pre-placement triangle order."""
    if not isinstance(hints, dict) or type(hints.get("version")) is not int or hints["version"] != 1:
        return mesh
    assets = hints.get("assets")
    item = assets.get(digest) if isinstance(assets, dict) else None
    if not isinstance(item, dict):
        return mesh
    rows = item.get("ranges")
    if not isinstance(rows, list) or not 0 < len(rows) <= min(len(mesh.triangles), _MAX_CAD_APPEARANCE_RANGES):
        return mesh
    previous = 0
    ranges = []
    for row in rows:
        if not isinstance(row, list) or len(row) != 4:
            return mesh
        end, color, metal, rough = row
        if (type(end) is not int or not previous < end <= len(mesh.triangles)
                or not isinstance(color, str) or not re.fullmatch(r"#[a-fA-F0-9]{6}", color)
                or not all(type(x) in (float, int) and 0 <= x <= 1 for x in (metal, rough))):
            return mesh
        ranges.append((end, color, metal, rough))
        previous = end
    if previous != len(mesh.triangles):
        return mesh
    key = sha256(np.asarray(mesh.positions, dtype="<f4").tobytes())
    key.update(np.asarray(mesh.triangles, dtype="<u4").tobytes())
    return replace(mesh, preview_ranges=tuple(ranges)) if key.hexdigest() == item.get("mesh_sha256") else mesh


class StaticDisplay:
    """Scene-local cache for selection and decoded geometry, including internal trial assets."""

    def __init__(self, display: DisplayAssets, binding: tuple[str, str] | None):
        self.display = display
        valid_binding = binding is not None and bool(
            re.fullmatch(OPENSCI_VERSION_PATTERN, binding[0]) and _SHA256.fullmatch(binding[1])
        )
        self.binding = binding if valid_binding else None
        self.reason = ""
        self.selections: dict[tuple[str, tuple[str, ...], str | None], tuple[_DisplayBodies, dict[str, Any]]] = {}
        self.glb: dict[tuple, tuple[ViewMesh, ...]] = {}
        self.styles: dict[str, list[DisplayGeometryStyleV1]] = {}
        self._retained: tuple[StaticDisplay, ...] | None = None
        if not valid_binding:
            self.reason = "no independently verified mechanical binding"
        elif binding != (display.mechanical_version, display.mechanical_sha256):
            self.reason = "display source does not match the mechanical binding"
        elif display.catalog is None:
            reason = display.reason
            self.reason = reason if reason in _INDEX_REASONS or re.fullmatch(
                r"display index request failed \(HTTP [1-5][0-9]{2}\)", reason
            ) else "display catalog unavailable"
        elif (display.catalog.mechanical_version, display.catalog.mechanical_sha256, display.catalog.usage) != (
            *binding, display.usage,
        ):
            self.reason = "display index binding or usage mismatch"
        else:
            for style in display.catalog.styles:
                self.styles.setdefault(style.glb_sha256, []).append(style)

    @classmethod
    def bound(cls, source, binding):
        """Reuse a resolver within one view only if the plan independently confirms the binding."""
        if isinstance(source, cls):
            if binding is not None and source.binding == binding:
                return source
            source = source.display
        return cls(source, binding)

    def identity(self) -> dict[str, Any]:
        version, digest = self.binding or (None, None)
        index_digest = getattr(self.display, "index_sha256", None)
        identity = {
            "mechanical_version": version,
            "mechanical_sha256": digest,
            "index_sha256": index_digest if not self.reason and isinstance(index_digest, str)
            and _SHA256.fullmatch(index_digest) else None,
        }
        if self.reason:
            identity["reason"] = self.reason
        elif getattr(self.display, "local_only", False):
            identity["source"] = "cache"
        else:
            identity["source"] = _INDEX_SOURCES.get(self.display.reason, "provided")
        return identity

    def select(self, sku: str) -> tuple[tuple[ViewMesh, ...], dict[str, Any]]:
        bodies, fallback = self.select_bodies(sku, ("base",))
        return bodies.get("base", ((), fallback))

    def select_bodies(
        self, sku: str, chain: tuple[str, ...], *, assembly_sha256: str | None = None,
    ) -> tuple[_DisplayBodies, dict[str, Any]]:
        """Return one mesh group per required body, or a diagnostic for the whole item."""
        key = (sku, chain, assembly_sha256)
        if key not in self.selections:
            result = self._bound_selection(sku, chain, assembly_sha256)
            if not result[0] and not self.reason:
                for previous in self._history:
                    bodies, _ = previous._bound_selection(sku, chain, assembly_sha256)
                    if bodies:
                        for _, facts in bodies.values():
                            facts["display_index_sha256"] = previous.display.index_sha256
                        result = bodies, {}
                        break
            self.selections[key] = result
        return self.selections[key]

    @property
    def _history(self) -> tuple[StaticDisplay, ...]:
        # A retained index has its own styles, decoded meshes and assembly binding (read once per resolver).
        if self._retained is None:
            history = getattr(self.display, "local_history", None)
            if self.display.usage not in ("customer_cache", "export") or history is None:
                self._retained = ()
            else:
                self._retained = tuple(StaticDisplay(source, self.binding) for source in history())
        return self._retained

    def _bound_selection(
        self, sku: str, chain: tuple[str, ...], assembly_sha256: str | None,
    ) -> tuple[_DisplayBodies, dict[str, Any]]:
        catalog = self.display.catalog
        if assembly_sha256 is not None and catalog is not None and catalog.assembly_sha256 != assembly_sha256:
            return {}, {"display_fallback": "display index does not match the assembly catalog"}
        return self._select(sku, chain)

    def _cad_meshes(self, data: bytes, ref: DisplayCadRefV2, count: int) -> tuple[ViewMesh, ...]:
        from .model_loader import load_cad

        def decode() -> tuple[ViewMesh, ...]:
            meshes = load_cad(data, ref)
            if len(meshes) != count:
                raise ValueError("CAD mesh count differs from the required body chain")
            for mesh in meshes:
                _check_mesh(mesh)
            return meshes

        if count == 1:
            return decode()

        # Each new resolver has already passed DisplayAssets.read, which checks
        # the active authorization and reference before this process-local cache.
        lock, cache = vars(self.display).setdefault("_viewer_cad_cache", (Lock(), {}))
        key = (self.binding, self.display.usage, self.display.index_sha256, ref)
        with lock:
            if key not in cache:
                cache[key] = decode()
            return cache[key]

    def _select(
        self, sku: str, chain: tuple[str, ...],
    ) -> tuple[_DisplayBodies, dict[str, Any]]:
        if self.reason:
            return {}, {"display_fallback": self.reason}

        catalog = self.display.catalog
        version, digest = self.binding
        loaded: dict[DisplayCadRefV2 | DisplayGeometryRefV1, tuple[ViewMesh, ...]] = {}
        failures: list[str] = []

        def available(ref: DisplayCadRefV2 | DisplayGeometryRefV1) -> bool:
            cad = isinstance(ref, DisplayCadRefV2)
            name = ref.format if cad else f"GLB LOD {ref.lod}"
            if not cad:
                # Shared bytes still need to match each reference's declared geometry.
                key = (ref.sha256, ref.size_bytes, ref.bounds_min_mm, ref.bounds_max_mm, ref.triangle_count)
                if key in self.glb:
                    loaded[ref] = self.glb[key]
                    return True
            try:
                data = self.display.read(ref)
            except (ValueError, OSError):
                failures.append(f"{name} read or integrity check failed")
                return False
            if len(data) != ref.size_bytes or sha256(data).hexdigest() != ref.sha256:
                failures.append(f"{name} bytes differ from the display reference")
                return False
            try:
                if cad:
                    meshes = self._cad_meshes(data, ref, len(chain))
                else:
                    meshes = _glb_meshes(data, ref, tuple(self.styles.get(ref.sha256, ())))
                    self.glb[key] = meshes
            except ViewerInputError as exc:
                message = str(exc)
                if cad and ref.format == "IGS" and message == _IGS_MEMORY_ERROR:
                    failures.append("IGS catalog import requires a safe in-memory reader on this host (macOS restriction)")
                else:
                    failures.append(f"{name}: {message}" if message in _SAFE_CAD_ERRORS else f"{name} decode failed")
                return False
            except (ValueError, OSError):
                failures.append(f"{name} decode or geometry validation failed")
                return False
            loaded[ref] = meshes
            return True

        try:
            choice = catalog.select_assets(mechanical_version=version, mechanical_sha256=digest, usage=self.display.usage,
                                           opensci_sku=sku, body_chain=chain, cad_formats=frozenset({"STEP", "IGS"}),
                                           available=available)
        except ValueError as exc:
            return {}, {"display_fallback": "; ".join([*failures, str(exc)])}
        bodies = {}
        if isinstance(choice, DisplayCadRefV2):
            for key, mesh in zip(chain, loaded[choice], strict=True):
                mesh = _cad_appearance(mesh, choice.sha256, getattr(self.display, "cad_appearance", None))
                bodies[key] = ((mesh,), {"display_source": choice.format, "display_sha256": choice.sha256,
                                       "display_body_key": key, "display_fidelity": choice.fidelity.value})
        else:
            for key, ref in choice.items():
                bodies[key] = (loaded[ref], {"display_source": "GLB", "display_lod": ref.lod,
                                            "display_fidelity": ref.fidelity.value, "display_sha256": ref.sha256,
                                            "display_body_key": key})
        if failures:
            for _, facts in bodies.values():
                facts["display_fallback"] = "; ".join(failures)
        return bodies, {}
