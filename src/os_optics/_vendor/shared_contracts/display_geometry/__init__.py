"""Display geometry for preview packages and mechanical catalogs.

DisplayGeometryCatalogV1 binds per-body meshes to the version and raw SHA-256 of a mechanical
document. Use its from_json method for wire data and select_assets with the mechanical member's
ordered body keys. Both catalogs and preview packages use DisplayGeometryRefV1.

The package index follows ``docs/architecture/ADR_ASSEMBLY_DISPLAY_GEOMETRY.md``.

The index is a separate document, delivered next to the protected package and bound to it by ``package_content_hash``. It is
deliberately NOT part of the package: every local result (the assembly check, the Detailed Assembly Drawing, the Detail
binding) states the package content hash, so a reference inside ``scene.json`` or ``manifest.json`` would change those
bytes for a package that has not changed. The package stays the authority of poses, BOM lines, mates and the check;
an asset referenced here is display data only.

Each part declares its fidelity on the ladder ``DisplayFidelityV1``. An asset is content addressed: ``sha256`` names the bytes
of a GLB in the part's own frame (metres, +Z up, no transform), of the same allow-listed form as a package GLB, with the
generator ``DISPLAY_GLB_GENERATOR`` and the node name ``DISPLAY_GLB_NODE`` (never a part reference, so one product's asset
has the same bytes in every assembly). ``cacheable`` says whether a client may keep it between sessions.

The package index and the mechanical catalog have separate identities and lifecycles.
"""

from __future__ import annotations

import math
import re
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import Field, StringConstraints, model_validator

from ..assembly_preview.package import GLB_FORBIDDEN_KEYS, GLB_MATERIAL_NAMES, parse_glb
from ..assembly_preview.scene import OpenSciSku, PartRef
from ..base import StrictContractModel
from ..common.geometry import Vector3
from ..common.hashes import Sha256Digest, osc1_digest


DISPLAY_GEOMETRY_INDEX_SCHEMA_ID: Literal["opensci.display_geometry.index"] = "opensci.display_geometry.index"
DISPLAY_GEOMETRY_INDEX_SCHEMA_VERSION: Literal["1.0"] = "1.0"
#: The path of one asset on the Commercial API (the client resolves it against its own configured API origin, never an origin
#: named by a document).
DISPLAY_ASSET_PATH_TEMPLATE: Literal["/api/v1/display-geometry/{sha256}"] = "/api/v1/display-geometry/{sha256}"
DISPLAY_GLB_GENERATOR = "opensci display geometry 1"
DISPLAY_GLB_NODE = "display"
DISPLAY_GLB_MEDIA_TYPE: Literal["model/gltf-binary"] = "model/gltf-binary"
MAX_LODS = 4
MAX_INDEX_PARTS = 256
#: One asset at most (the budget a display asset is built to is well below this).
MAX_DISPLAY_ASSET_BYTES = 32 * 1024 * 1024
MAX_DISPLAY_TRIANGLES = 1_000_000
_FIXED_STRINGS = frozenset({"2.0", DISPLAY_GLB_GENERATOR, DISPLAY_GLB_NODE, "OPAQUE", "BLEND", "SCALAR", "VEC3"}) | GLB_MATERIAL_NAMES
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class DisplayFidelityV1(StrEnum):
    """How close what a viewer draws for a part is to the real thing.

    * ``F0_ENVELOPE`` -- the package's own part geometry: built from the part's nominal dimensions (the authority of the
      local assembly check and the drawing, and what every other level falls back to);
    * ``F1_PARAMETRIC`` -- a dimensioned family template: the family's shape from the product's structured dimensions;
    * ``F2_VENDOR_VISUAL`` -- a tessellation of the product's CAD at a stated deviation (display and review only);
    * ``F3_VENDOR_BREP`` -- the product's exact CAD (only where its licence allows it);
    * ``OPTICAL_SURFACE_PRESCRIPTION`` -- an optic's exact surfaces from the customer's own local run of the same design. A
      client derives it (never the server): it does not appear in an index.
    """

    F0_ENVELOPE = "F0_ENVELOPE"
    F1_PARAMETRIC = "F1_PARAMETRIC"
    F2_VENDOR_VISUAL = "F2_VENDOR_VISUAL"
    F3_VENDOR_BREP = "F3_VENDOR_BREP"
    OPTICAL_SURFACE_PRESCRIPTION = "OPTICAL_SURFACE_PRESCRIPTION"


class PackageGeometryNoteV1(StrEnum):
    """What the customer is told about a part that stays at its package geometry, beyond that it does.

    * ``BODY_EXCEEDS_OUTLINE`` -- the real part extends beyond the outline drawn: this is why no better geometry is drawn, and room is to be left for it.
    """

    BODY_EXCEEDS_OUTLINE = "BODY_EXCEEDS_OUTLINE"


#: The levels an index may carry an asset for.
ASSET_FIDELITIES = frozenset({DisplayFidelityV1.F1_PARAMETRIC, DisplayFidelityV1.F2_VENDOR_VISUAL, DisplayFidelityV1.F3_VENDOR_BREP})


class DisplayGeometryRefV1(StrictContractModel):
    """One level of detail of one product's display asset."""

    fidelity: DisplayFidelityV1
    opensci_sku: OpenSciSku
    lod: int = Field(ge=0, lt=MAX_LODS, description="0 is the finest.")
    sha256: Sha256Digest
    size_bytes: int = Field(ge=1, le=MAX_DISPLAY_ASSET_BYTES)
    triangle_count: int = Field(ge=1, le=MAX_DISPLAY_TRIANGLES)
    bounds_min_mm: Vector3
    bounds_max_mm: Vector3
    deviation_mm: float | None = Field(
        ..., ge=0, description="Largest distance measured between the bounding box of this mesh and of the CAD it was tessellated "
        "from. null: a template has no separate source.")
    cacheable: bool = Field(description="A client may keep these bytes between sessions.")

    @model_validator(mode="after")
    def _check(self) -> DisplayGeometryRefV1:
        if self.fidelity not in ASSET_FIDELITIES:
            raise ValueError(f"an asset has fidelity F1, F2 or F3, not {self.fidelity.value}")
        values = self.bounds_min_mm + self.bounds_max_mm
        if not all(math.isfinite(v) for v in values) or any(lo > hi for lo, hi in zip(self.bounds_min_mm, self.bounds_max_mm)):
            raise ValueError("asset bounds must be finite with min <= max")
        if self.deviation_mm is None and self.fidelity is not DisplayFidelityV1.F1_PARAMETRIC:
            raise ValueError("an asset tessellated from CAD states its measured deviation")
        return self


class DisplayPartV1(StrictContractModel):
    """What a client may draw for one part of the package. ``F0_ENVELOPE``: nothing but the package's own geometry."""

    part_ref: PartRef
    opensci_sku: OpenSciSku
    fidelity: DisplayFidelityV1
    assets: tuple[DisplayGeometryRefV1, ...] = Field(default=(), max_length=MAX_LODS)
    package_note: PackageGeometryNoteV1 | None = None

    @model_validator(mode="after")
    def _check(self) -> DisplayPartV1:
        if self.fidelity is DisplayFidelityV1.OPTICAL_SURFACE_PRESCRIPTION:
            raise ValueError("an optic's exact surfaces come from the client's own run, never from an index")
        if self.package_note is not None and self.fidelity is not DisplayFidelityV1.F0_ENVELOPE:
            raise ValueError(f"part {self.part_ref!r}: a note about package geometry belongs to a part drawn at it")
        if (self.fidelity is DisplayFidelityV1.F0_ENVELOPE) != (not self.assets):
            raise ValueError(f"part {self.part_ref!r}: F0_ENVELOPE has no asset, and any other level at least one")
        if any(a.fidelity is not self.fidelity or a.opensci_sku != self.opensci_sku for a in self.assets):
            raise ValueError(f"part {self.part_ref!r}: every asset has the part's fidelity and product")
        lods = [a.lod for a in self.assets]
        if lods != sorted(set(lods)):
            raise ValueError(f"part {self.part_ref!r}: assets are unique per LOD, finest first")
        return self


class DisplayGeometryIndexV1(StrictContractModel):
    schema_id: Literal["opensci.display_geometry.index"] = Field(DISPLAY_GEOMETRY_INDEX_SCHEMA_ID, alias="schema")
    schema_version: Literal["1.0"] = DISPLAY_GEOMETRY_INDEX_SCHEMA_VERSION
    package_content_hash: Sha256Digest = Field(description="The Assembly Preview Package this index belongs to.")
    asset_path_template: Literal["/api/v1/display-geometry/{sha256}"] = DISPLAY_ASSET_PATH_TEMPLATE
    parts: tuple[DisplayPartV1, ...] = Field(max_length=MAX_INDEX_PARTS)

    @model_validator(mode="after")
    def _check(self) -> DisplayGeometryIndexV1:
        refs = [p.part_ref for p in self.parts]
        if refs != sorted(set(refs)):
            raise ValueError("index parts are unique and sorted by part_ref")
        return self

    def payload(self) -> dict[str, Any]:
        return self.model_dump(mode="json", by_alias=True, exclude_none=False)

    def content_hash(self) -> str:
        return osc1_digest(self.payload())


def display_glb_problems(data: bytes, *, triangle_count: int, bounds_min_mm: Vector3, bounds_max_mm: Vector3) -> list[str]:
    """Structural and content allow-list check of one display asset (the rules of a package GLB, with this asset's generator and
    node name). Empty: valid."""

    try:
        document, _ = parse_glb(data)
    except (ValueError, UnicodeDecodeError) as exc:
        return [str(exc)]
    keys: set[str] = set()
    strings: set[str] = set()

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            keys.update(value)
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, str):
            strings.add(value)

    walk(document)
    problems = []
    if bad := sorted(keys & GLB_FORBIDDEN_KEYS):
        problems.append(f"GLB JSON uses disallowed key(s) {bad}")
    if strings - _FIXED_STRINGS:
        problems.append("GLB JSON holds string values outside the allow-list")
    if document.get("asset") != {"version": "2.0", "generator": DISPLAY_GLB_GENERATOR}:
        problems.append("GLB asset block is not the display geometry generator block")
    try:
        nodes, meshes = document["nodes"], document["meshes"]
        if nodes != [{"mesh": 0, "name": DISPLAY_GLB_NODE}] or len(meshes) != 1 or meshes[0].get("name") != DISPLAY_GLB_NODE:
            problems.append("a display asset holds exactly one untransformed node and mesh named 'display'")
        accessors = document["accessors"]
        triangles, lo, hi = 0, [math.inf] * 3, [-math.inf] * 3
        for primitive in meshes[0]["primitives"]:
            triangles += accessors[primitive["indices"]]["count"] // 3
            position = accessors[primitive["attributes"]["POSITION"]]
            lo = [min(a, b) for a, b in zip(lo, position["min"])]
            hi = [max(a, b) for a, b in zip(hi, position["max"])]
        if triangles != triangle_count:
            problems.append(f"GLB has {triangles} triangles, the reference states {triangle_count}")
        for got, want in ((lo, bounds_min_mm), (hi, bounds_max_mm)):
            if any(abs(g - w / 1000.0) > 1e-6 for g, w in zip(got, want)):
                problems.append("GLB position bounds do not match the stated bounds")
                break
    except (KeyError, IndexError, TypeError) as exc:
        problems.append(f"GLB JSON is incomplete: {exc!r}")
    return problems


# The catalog shares the asset reference defined above with the package index.
from .catalog import (  # noqa: E402
    DISPLAY_GEOMETRY_CATALOG_SCHEMA_ID,
    DISPLAY_GEOMETRY_CATALOG_SCHEMA_VERSION,
    DisplayGeometryBodyV1,
    DisplayGeometryCatalogPartV1,
    DisplayGeometryCatalogV1,
    DisplayGeometryStyleV1,
    DisplayGeometryUsageV1,
)

from .catalog_v2 import (  # noqa: E402
    DISPLAY_GEOMETRY_CATALOG_SCHEMA_VERSION_V2,
    DisplayCadFrameV2,
    DisplayCadGroupV2,
    DisplayCadRefV2,
    DisplayGeometryCatalogPartV2,
    DisplayGeometryCatalogV2,
    cad_scale_to_mm,
)


__all__ = [
    "ASSET_FIDELITIES",
    "DISPLAY_ASSET_PATH_TEMPLATE",
    "DISPLAY_GEOMETRY_CATALOG_SCHEMA_ID",
    "DISPLAY_GEOMETRY_CATALOG_SCHEMA_VERSION",
    "DISPLAY_GEOMETRY_CATALOG_SCHEMA_VERSION_V2",
    "DISPLAY_GEOMETRY_INDEX_SCHEMA_ID",
    "DISPLAY_GEOMETRY_INDEX_SCHEMA_VERSION",
    "DISPLAY_GLB_GENERATOR",
    "DISPLAY_GLB_MEDIA_TYPE",
    "DISPLAY_GLB_NODE",
    "DisplayCadFrameV2",
    "DisplayCadGroupV2",
    "DisplayCadRefV2",
    "DisplayFidelityV1",
    "DisplayGeometryBodyV1",
    "DisplayGeometryCatalogPartV1",
    "DisplayGeometryCatalogPartV2",
    "DisplayGeometryCatalogV1",
    "DisplayGeometryCatalogV2",
    "DisplayGeometryIndexV1",
    "DisplayGeometryRefV1",
    "DisplayGeometryStyleV1",
    "DisplayGeometryUsageV1",
    "DisplayPartV1",
    "MAX_DISPLAY_ASSET_BYTES",
    "PackageGeometryNoteV1",
    "cad_scale_to_mm",
    "display_glb_problems",
]
