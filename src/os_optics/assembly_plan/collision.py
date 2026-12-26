"""Pinned collision geometry for ordinary, vertically supported hardware.

One verified file per mechanical document. The digest must come from an independent
offline review. Runtime checks establish identity, units, integrity and structure.
Only the producer can check a decomposition against the original CAD.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import Field, StrictFloat, ValidationError, model_validator

from .._vendor.shared_contracts.base import StrictContractModel
from .._vendor.shared_contracts.common.hashes import Sha256Digest
from .contract import AssemblyPlanError, AssemblyPlanErrorCode

if TYPE_CHECKING:
    from .mechanical import MechanicalSources

MAX_BYTES = 16 * 1024 * 1024
MAX_BODIES = 64
LIMIT_MM = 1_000_000
EPS_MM = 1e-6
Coordinate = Annotated[StrictFloat, Field(ge=-LIMIT_MM, le=LIMIT_MM)]
Length = Annotated[StrictFloat, Field(gt=0, le=LIMIT_MM)]
Point = tuple[Coordinate, Coordinate, Coordinate]
BodyName = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_.-]{1,64}$")]


class Box(StrictContractModel):
    id: BodyName
    kind: Literal["box"]
    min_mm: Point
    max_mm: Point

    def extent(self) -> tuple[Point, Point]:
        return self.min_mm, self.max_mm


class Cylinder(StrictContractModel):
    id: BodyName
    kind: Literal["cylinder"]
    center_mm: Point
    radius_mm: Length
    height_mm: Length

    def extent(self) -> tuple[Point, Point]:
        x, y, z = self.center_mm
        r, h = self.radius_mm, self.height_mm / 2
        return (x - r, y - r, z - h), (x + r, y + r, z + h)


class Profile(StrictContractModel):
    role: str
    quality: Literal["reviewed", "derived", "preview", "quarantined"]
    mode: Literal["solid", "screen", "unverified"]
    source_sha256: Sha256Digest
    bounds_mm: tuple[Coordinate, Coordinate, Coordinate, Coordinate, Coordinate, Coordinate]
    bodies: tuple[Annotated[Box | Cylinder, Field(discriminator="kind")], ...] = Field(max_length=MAX_BODIES)

    @model_validator(mode="after")
    def _geometry(self) -> Profile:
        blocked = self.quality in ("preview", "quarantined")
        if blocked != (self.mode == "unverified") or blocked != (not self.bodies):
            raise ValueError("inconsistent evidence and collision mode")
        if len({b.id for b in self.bodies}) != len(self.bodies):
            raise ValueError("duplicate collision body")
        if any(self.bounds_mm[i] >= self.bounds_mm[i + 3] for i in range(3)):
            raise ValueError("empty bounding volume")
        for body in self.bodies:
            lo, hi = body.extent()
            if any(not (self.bounds_mm[i] - EPS_MM <= lo[i] < hi[i] <= self.bounds_mm[i + 3] + EPS_MM)
                   for i in range(3)):
                raise ValueError("empty or out-of-bounds collision body")
        return self


class Document(StrictContractModel):
    schema_id: Literal["assembly.collision/1"] = Field(alias="schema")
    mechanical_sha256: Sha256Digest
    source_digest: Sha256Digest
    profiles: dict[str, Profile]


@dataclass(frozen=True)
class CollisionCatalog:
    sha256: str
    mechanical_sha256: str
    profiles: Mapping[str, Profile]


def _unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(items)
    if len(items) != len(obj):
        raise ValueError("duplicate JSON key")
    return obj


def invalid(reason: str) -> AssemblyPlanError:
    return AssemblyPlanError(AssemblyPlanErrorCode.MECHANICAL_CATALOG_INVALID,
                             f"collision catalog: {reason}", {"location": "collision"})


def load_collision(data: bytes, pin: str, sources: MechanicalSources) -> CollisionCatalog:
    """Validate bytes before candidate selection. Never fall back to nominal geometry on an error."""

    if not isinstance(data, bytes) or len(data) > MAX_BYTES or hashlib.sha256(data).hexdigest() != pin:
        raise invalid("expected a bounded file matching the verified SHA-256")
    try:
        doc = Document.model_validate(json.loads(data.decode("utf-8"), object_pairs_hook=_unique))
    except (ValidationError, ValueError, RecursionError, OverflowError) as exc:
        raise invalid("invalid assembly.collision/1 document") from exc
    if len(sources.documents) != 1 or sources.documents[0].sha256 != doc.mechanical_sha256:
        raise invalid("requires the matching single mechanical document")
    identities = sources.identities()
    if len(doc.profiles) != len(identities):
        raise invalid("incomplete or unexpected SKU population")
    for item in identities:
        row = doc.profiles.get(item.opensci_sku)
        if row is None or row.role != item.kind:
            raise invalid(f"missing or mismatched role for {item.opensci_sku}")
    if not any(r.mode == "solid" and r.role == "BREADBOARD" for r in doc.profiles.values()):
        raise invalid("no usable board")
    return CollisionCatalog(pin, doc.mechanical_sha256, MappingProxyType(doc.profiles))
