"""Pinned collision geometry for ordinary, vertically supported hardware.

Mechanical schema 1.3 carries the geometry on the identity. Earlier releases
can use a separately pinned file. The producer checks each decomposition
against the original CAD. Runtime checks cover identity and structure.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import Field, StrictFloat, ValidationError, model_validator

from .._vendor.shared_contracts.base import OmitAbsentFields, StrictContractModel
from .._vendor.shared_contracts.common.hashes import Sha256Digest
from .contract import AssemblyPlanContentV1, AssemblyPlanError, AssemblyPlanErrorCode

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


class CollisionGeometry(OmitAbsentFields, StrictContractModel):
    """An identity's public, local-frame geometry. Source digests stay with the producer."""

    quality: Literal["reviewed", "derived", "preview", "quarantined"]
    mode: Literal["solid", "screen", "unverified"]
    bounds_mm: tuple[Coordinate, Coordinate, Coordinate, Coordinate, Coordinate, Coordinate]
    bodies: tuple[Annotated[Box | Cylinder, Field(discriminator="kind")], ...] = Field(max_length=MAX_BODIES)
    min_thickness_mm: Length | None = None
    _omit_when_none = ("min_thickness_mm",)

    @model_validator(mode="after")
    def _geometry(self) -> CollisionGeometry:
        if "min_thickness_mm" in self.model_fields_set and self.min_thickness_mm is None:
            raise ValueError("an explicit minimum thickness must be positive")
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


class Profile(CollisionGeometry):
    """An externally verified row in a legacy collision document."""

    role: str
    source_sha256: Sha256Digest

    @model_validator(mode="after")
    def _legacy_shape(self) -> Profile:
        if self.min_thickness_mm is not None:
            raise ValueError("board thickness ranges require embedded collision geometry")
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
    profiles: Mapping[str, CollisionGeometry]


def _unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(items)
    if len(items) != len(obj):
        raise ValueError("duplicate JSON key")
    return obj


def invalid(reason: str) -> AssemblyPlanError:
    return AssemblyPlanError(AssemblyPlanErrorCode.MECHANICAL_CATALOG_INVALID,
                             f"collision catalog: {reason}", {"location": "collision"})


def verify_collision_binding(revision: AssemblyPlanContentV1, collision: CollisionCatalog | None) -> None:
    """Check the same evidence on read, check and preview, including hosts without a plan directory."""

    pin = revision.derive_options.collision_sha256
    if pin != (collision.sha256 if collision else None):
        raise invalid("plan and collision evidence do not match")
    if collision and pin == collision.mechanical_sha256 and revision.external_collision_sha256 is not None:
        raise invalid("embedded collision geometry does not match the mechanical release bound by the plan")


def load_collision(data: bytes, pin: str, sources: MechanicalSources) -> CollisionCatalog:
    """Validate bytes before candidate selection. Never fall back to nominal geometry on an error."""

    if sources.embedded_collision:
        raise invalid("cannot override collision geometry embedded in the mechanical catalog")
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
