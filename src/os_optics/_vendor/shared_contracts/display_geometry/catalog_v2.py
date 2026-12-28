"""Public CAD and per-body GLB catalog for an independently bound mechanical document."""

from __future__ import annotations

import json
from collections.abc import Callable
from itertools import combinations
from math import isclose
from typing import Annotated, Any, Literal

from pydantic import ConfigDict, Field, StringConstraints, model_serializer, model_validator

from ..assembly_preview.scene import OpenSciSku
from ..base import OmitAbsentFields, StrictContractModel
from ..common.hashes import Sha256Digest
from . import MAX_LODS, DisplayFidelityV1, DisplayGeometryRefV1
from .catalog import (
    DISPLAY_GEOMETRY_CATALOG_SCHEMA_ID,
    DisplayGeometryBodyV1,
    DisplayGeometryCatalogPartV1,
    DisplayGeometryCatalogV1,
    DisplayGeometryStyleV1,
    DisplayGeometryUsageV1,
    _BodyKey,
    _cache_policy_schema,
    _MechanicalVersion,
    _unique_json_members,
)


DISPLAY_GEOMETRY_CATALOG_SCHEMA_VERSION_V2: Literal["2.0"] = "2.0"

_CadFormat = Literal["STEP", "IGS"]
_CadUnit = Literal["mm", "cm", "m", "in", "ft"]
_MM_PER_UNIT = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4, "ft": 304.8}
_StepId = r"^#[1-9][0-9]*$"
_IgesId = r"^IGES:DE:(?:[13579]|[1-9][0-9]*[13579])$"
_EntityId = Annotated[str, StringConstraints(strict=True, pattern=f"(?:{_StepId}|{_IgesId})")]
_Number = Annotated[float, Field(strict=True)]
_Vector = tuple[_Number, _Number, _Number]
_FRAME_TOLERANCE = 1e-6


def cad_scale_to_mm(unit: _CadUnit) -> float:
    """Return the multiplier for converting source coordinates to millimetres."""
    try:
        return _MM_PER_UNIT[unit]
    except KeyError as exc:
        raise ValueError("unsupported CAD length unit") from exc


def _dot(a: _Vector, b: _Vector) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


class DisplayCadFrameV2(StrictContractModel):
    """Project (source point * scale_to_mm - origin_mm) onto the x, y and z axes."""

    origin_mm: _Vector
    x: _Vector
    y: _Vector
    z: _Vector

    @model_validator(mode="after")
    def _check_axes(self) -> DisplayCadFrameV2:
        axes = (self.x, self.y, self.z)
        if any(not isclose(_dot(axis, axis), 1, rel_tol=0, abs_tol=_FRAME_TOLERANCE) for axis in axes):
            raise ValueError("CAD frame axes must have unit length")
        if any(abs(_dot(a, b)) > _FRAME_TOLERANCE for a, b in combinations(axes, 2)):
            raise ValueError("CAD frame axes must be orthogonal")
        a, b, c = self.x
        d, e, f = self.y
        cross = (b * f - c * e, c * d - a * f, a * e - b * d)
        if any(abs(component - axis) > _FRAME_TOLERANCE for component, axis in zip(cross, self.z, strict=True)):
            raise ValueError("CAD frame must be right-handed")
        return self


class DisplayCadGroupV2(StrictContractModel):
    body_key: _BodyKey
    entity_ids: tuple[_EntityId, ...] = Field(min_length=1, json_schema_extra={"uniqueItems": True})


def _cad_entity_schema(fmt: _CadFormat, pattern: str) -> dict[str, Any]:
    return {
        "if": {"properties": {"format": {"const": fmt}}},
        "then": {"properties": {"groups": {"items": {
            "properties": {"entity_ids": {"items": {"pattern": pattern}}},
        }}}},
    }


class DisplayCadRefV2(StrictContractModel):
    """One source file with public placement and motion mapping for its SKU."""

    model_config = ConfigDict(json_schema_extra={"allOf": [
        _cad_entity_schema("STEP", _StepId),
        _cad_entity_schema("IGS", _IgesId),
    ]})

    opensci_sku: OpenSciSku
    format: _CadFormat
    sha256: Sha256Digest
    size_bytes: int = Field(strict=True, ge=1)
    unit: _CadUnit
    frame: DisplayCadFrameV2
    groups: tuple[DisplayCadGroupV2, ...] = Field(
        json_schema_extra={"uniqueItems": True, "not": {"minItems": 1, "maxItems": 1}},
    )
    cacheable: bool = Field(strict=True)

    fidelity: Literal[DisplayFidelityV1.F1_PARAMETRIC, DisplayFidelityV1.F2_VENDOR_VISUAL] = (
        DisplayFidelityV1.F2_VENDOR_VISUAL
    )

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)
        if self.fidelity == DisplayFidelityV1.F2_VENDOR_VISUAL:
            data.pop("fidelity", None)
        return data

    @property
    def scale_to_mm(self) -> float:
        return cad_scale_to_mm(self.unit)

    @model_validator(mode="after")
    def _check_groups(self) -> DisplayCadRefV2:
        keys = tuple(group.body_key for group in self.groups)
        if keys and (len(keys) < 2 or keys[0] != "base" or len(keys) != len(set(keys))):
            raise ValueError("CAD motion groups require unique body keys starting with base")
        ids = tuple(entity_id for group in self.groups for entity_id in group.entity_ids)
        if len(ids) != len(set(ids)):
            raise ValueError("CAD entity IDs must be unique across all groups")
        prefix = "#" if self.format == "STEP" else "IGES:DE:"
        if any(not entity_id.startswith(prefix) for entity_id in ids):
            raise ValueError("CAD entity IDs must match the source format")
        return self


class DisplayGeometryCatalogPartV2(StrictContractModel):
    model_config = ConfigDict(json_schema_extra={"anyOf": [
        {"required": ["cad"], "properties": {"cad": {"type": "object"}}},
        {"required": ["bodies"], "properties": {"bodies": {"minItems": 1}}},
    ]})

    opensci_sku: OpenSciSku
    cad: DisplayCadRefV2 | None = None
    bodies: tuple[DisplayGeometryBodyV1, ...] = Field(default=(), json_schema_extra={"uniqueItems": True})

    @model_validator(mode="after")
    def _check_representations(self) -> DisplayGeometryCatalogPartV2:
        if self.cad is None and not self.bodies:
            raise ValueError("a catalog part requires CAD or GLB assets")
        if self.cad is not None and self.cad.opensci_sku != self.opensci_sku:
            raise ValueError("CAD opensci_sku must match its catalog part")
        if self.bodies:
            DisplayGeometryCatalogPartV1(opensci_sku=self.opensci_sku, bodies=self.bodies)
        return self


def _v2_cache_policy_schema(usage: DisplayGeometryUsageV1, cacheable: bool) -> dict[str, Any]:
    policy = _cache_policy_schema(usage, cacheable)
    policy["then"]["properties"]["parts"]["items"]["properties"]["cad"] = {
        "properties": {"cacheable": {"const": cacheable}},
    }
    return policy


class DisplayGeometryCatalogV2(OmitAbsentFields, StrictContractModel):
    _omit_when_none = ("assembly_sha256",)
    model_config = ConfigDict(json_schema_extra={"allOf": [
        _v2_cache_policy_schema(DisplayGeometryUsageV1.INTERNAL_TRIAL, False),
        _v2_cache_policy_schema(DisplayGeometryUsageV1.CUSTOMER_CACHE, True),
    ]})

    schema_id: Literal["opensci.display_geometry.catalog"] = Field(alias="schema")
    schema_version: Literal["2.0"]
    usage: DisplayGeometryUsageV1
    mechanical_version: _MechanicalVersion
    mechanical_sha256: Sha256Digest = Field(description="SHA-256 of the raw published mechanical document bytes.")
    assembly_sha256: Sha256Digest | None = Field(
        default=None, description="SHA-256 of the synchronized assembly catalog for its additional SKUs.",
    )
    parts: tuple[DisplayGeometryCatalogPartV2, ...] = Field(json_schema_extra={"uniqueItems": True})
    styles: tuple[DisplayGeometryStyleV1, ...] = Field(default=(), json_schema_extra={"uniqueItems": True})

    @model_validator(mode="after")
    def _check_catalog(self) -> DisplayGeometryCatalogV2:
        skus = [part.opensci_sku for part in self.parts]
        if skus != sorted(set(skus)):
            raise ValueError("catalog parts must be unique and sorted by opensci_sku")
        DisplayGeometryCatalogV1(
            schema=DISPLAY_GEOMETRY_CATALOG_SCHEMA_ID,
            schema_version="1.0",
            usage=self.usage,
            mechanical_version=self.mechanical_version,
            mechanical_sha256=self.mechanical_sha256,
            parts=tuple(
                DisplayGeometryCatalogPartV1(opensci_sku=part.opensci_sku, bodies=part.bodies)
                for part in self.parts if part.bodies
            ),
            styles=self.styles,
        )

        glb_digests = {asset.sha256 for part in self.parts for body in part.bodies for asset in body.assets}
        cad_by_digest: dict[str, tuple[_CadFormat, int, _CadUnit, bool]] = {}
        for part in self.parts:
            cad = part.cad
            if cad is None:
                continue
            if self.usage is DisplayGeometryUsageV1.CUSTOMER_CACHE and not cad.cacheable:
                raise ValueError("customer_cache requires cacheable CAD assets")
            if self.usage is DisplayGeometryUsageV1.INTERNAL_TRIAL and cad.cacheable:
                raise ValueError("internal_trial requires memory-only CAD assets")
            if cad.sha256 in glb_digests:
                raise ValueError("a digest cannot identify both CAD and GLB bytes")
            metadata = (cad.format, cad.size_bytes, cad.unit, cad.cacheable)
            if cad_by_digest.setdefault(cad.sha256, metadata) != metadata:
                raise ValueError("references to the same CAD digest must agree on metadata")
        return self

    def payload(self) -> dict[str, Any]:
        return self.model_dump(mode="json", by_alias=True)

    @classmethod
    def from_json(cls, data: str | bytes) -> DisplayGeometryCatalogV2:
        return cls.model_validate(json.loads(data, object_pairs_hook=_unique_json_members))

    def select_assets(
        self,
        *,
        mechanical_version: str,
        mechanical_sha256: str,
        usage: DisplayGeometryUsageV1,
        opensci_sku: str,
        body_chain: tuple[str, ...],
        cad_formats: frozenset[str],
        available: Callable[[DisplayCadRefV2 | DisplayGeometryRefV1], bool],
    ) -> DisplayCadRefV2 | dict[str, DisplayGeometryRefV1]:
        """Select verified CAD or a complete GLB set at one LOD and fidelity.

        The caller supplies the mechanical identity and ordered body chain. Its
        callback verifies asset bytes and checks CAD groups against the parsed
        entity inventory. Only a literal True marks an asset available. An
        OSError or ValueError from the callback marks it unavailable, so
        selection can try another complete representation. Other exceptions
        propagate to the caller. CAD is considered only for internal_trial.
        """
        if (self.mechanical_version, self.mechanical_sha256) != (mechanical_version, mechanical_sha256):
            raise ValueError("display catalog does not match the mechanical document")
        if self.usage != usage:
            raise ValueError("display catalog usage mismatch")
        part = next((part for part in self.parts if part.opensci_sku == opensci_sku), None)
        if part is None:
            raise ValueError("SKU missing from display catalog")
        if not body_chain or body_chain[0] != "base" or len(body_chain) != len(set(body_chain)):
            raise ValueError("invalid mechanical body chain")

        def is_available(asset: DisplayCadRefV2 | DisplayGeometryRefV1) -> bool:
            try:
                return available(asset) is True
            except (OSError, ValueError):
                return False

        cad = part.cad
        if self.usage is DisplayGeometryUsageV1.INTERNAL_TRIAL and cad is not None and cad.format in cad_formats:
            cad_chain = tuple(group.body_key for group in cad.groups) or ("base",)
            if cad_chain == body_chain and is_available(cad):
                return cad

        by_key = {body.body_key: {asset.lod: asset for asset in body.assets} for body in part.bodies}
        if by_key.keys() == set(body_chain):
            for lod in range(MAX_LODS):
                if all(lod in assets for assets in by_key.values()):
                    assets = {key: by_key[key][lod] for key in body_chain}
                    if len({asset.fidelity for asset in assets.values()}) == 1 and all(
                        is_available(asset) for asset in assets.values()
                    ):
                        return assets
        raise ValueError("no complete verified display representation for the mechanical body chain")
