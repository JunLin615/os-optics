"""Public Viewer mesh catalog bound to a published mechanical document."""

from __future__ import annotations

import json
from collections.abc import Mapping
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BeforeValidator, ConfigDict, Field, StringConstraints, model_validator

from ..assembly_preview.scene import OpenSciSku
from ..base import StrictContractModel
from ..common.hashes import Sha256Digest
from . import MAX_LODS, DisplayFidelityV1, DisplayGeometryRefV1


DISPLAY_GEOMETRY_CATALOG_SCHEMA_ID: Literal["opensci.display_geometry.catalog"] = "opensci.display_geometry.catalog"
DISPLAY_GEOMETRY_CATALOG_SCHEMA_VERSION: Literal["1.0"] = "1.0"

_BodyKey = Annotated[str, StringConstraints(strict=True, max_length=64, pattern=r"^[A-Za-z][A-Za-z0-9_]*$")]
_MechanicalVersion = Annotated[str, StringConstraints(strict=True, pattern=r"^m[1-9][0-9]*\.[0-9a-f]{12}$")]
_UnitFloat = Annotated[float, Field(strict=True, ge=0, le=1)]
_DISPLAY_FIDELITIES = (DisplayFidelityV1.F1_PARAMETRIC, DisplayFidelityV1.F2_VENDOR_VISUAL)


def _require_ref_field_types(value: Any) -> Any:
    """Reject wire value coercion before the shared reference validates the asset."""
    if not isinstance(value, Mapping):
        return value
    if "fidelity" in value and not isinstance(value["fidelity"], str):
        raise ValueError("fidelity has an invalid type")
    for name, expected in (
        ("lod", (int,)),
        ("size_bytes", (int,)),
        ("triangle_count", (int,)),
        ("cacheable", (bool,)),
        ("deviation_mm", (int, float, type(None))),
    ):
        if name in value and type(value[name]) not in expected:
            raise ValueError(f"{name} has an invalid type")
    for name in ("bounds_min_mm", "bounds_max_mm"):
        if name in value:
            bounds = value[name]
            if not isinstance(bounds, (list, tuple)) or any(type(component) not in (int, float) for component in bounds):
                raise ValueError(f"{name} must be an array of numbers")
    return value


_CatalogRef = Annotated[
    DisplayGeometryRefV1,
    BeforeValidator(_require_ref_field_types),
    Field(json_schema_extra={
        "properties": {"fidelity": {"enum": list(_DISPLAY_FIDELITIES)}},
        "if": {"properties": {"fidelity": {"const": DisplayFidelityV1.F2_VENDOR_VISUAL}}},
        "then": {"properties": {"deviation_mm": {"type": "number"}}},
    }),
]


def _unique_json_members(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON object key")
    return result


class DisplayGeometryUsageV1(StrEnum):
    """Requested display use. Export authorization is established by the publisher."""

    INTERNAL_TRIAL = "internal_trial"
    CUSTOMER_CACHE = "customer_cache"
    EXPORT = "export"


def _cache_policy_schema(usage: DisplayGeometryUsageV1, cacheable: bool) -> dict[str, Any]:
    assets = {"items": {"properties": {"cacheable": {"const": cacheable}}}}
    bodies = {"items": {"properties": {"assets": assets}}}
    parts = {"items": {"properties": {"bodies": bodies}}}
    return {
        "if": {"properties": {"usage": {"const": usage}}},
        "then": {"properties": {"parts": parts}},
    }


class DisplayGeometryStyleV1(StrictContractModel):
    """Optional Viewer appearance for one primitive within a referenced GLB."""

    glb_sha256: Sha256Digest
    primitive_index: int = Field(strict=True, ge=0)
    base_color_rgba: tuple[_UnitFloat, _UnitFloat, _UnitFloat, _UnitFloat]
    metallic: _UnitFloat
    roughness: _UnitFloat
    basis: Literal["verified", "preview_estimate"]


class DisplayGeometryBodyV1(StrictContractModel):
    body_key: _BodyKey = Field(description="Case-sensitive mechanical body key. Static parts use base.")
    assets: tuple[_CatalogRef, ...] = Field(
        min_length=1, max_length=MAX_LODS, json_schema_extra={"uniqueItems": True},
    )

    @model_validator(mode="after")
    def _check_assets(self) -> DisplayGeometryBodyV1:
        if any(asset.fidelity not in _DISPLAY_FIDELITIES for asset in self.assets):
            raise ValueError("catalog display assets require F1_PARAMETRIC or F2_VENDOR_VISUAL")
        lods = [asset.lod for asset in self.assets]
        if lods != sorted(set(lods)):
            raise ValueError("body assets must be unique and sorted by lod")
        return self


class DisplayGeometryCatalogPartV1(StrictContractModel):
    opensci_sku: OpenSciSku
    bodies: tuple[DisplayGeometryBodyV1, ...] = Field(min_length=1, json_schema_extra={"uniqueItems": True})

    @model_validator(mode="after")
    def _check_bodies(self) -> DisplayGeometryCatalogPartV1:
        keys = [body.body_key for body in self.bodies]
        if keys != sorted(set(keys)):
            raise ValueError("part bodies must be unique and sorted by body_key")
        if any(asset.opensci_sku != self.opensci_sku for body in self.bodies for asset in body.assets):
            raise ValueError("every asset opensci_sku must match its catalog part")
        return self


class DisplayGeometryCatalogV1(StrictContractModel):
    model_config = ConfigDict(json_schema_extra={"allOf": [
        _cache_policy_schema(DisplayGeometryUsageV1.INTERNAL_TRIAL, False),
        _cache_policy_schema(DisplayGeometryUsageV1.CUSTOMER_CACHE, True),
    ]})

    schema_id: Literal["opensci.display_geometry.catalog"] = Field(alias="schema")
    schema_version: Literal["1.0"]
    usage: DisplayGeometryUsageV1
    mechanical_version: _MechanicalVersion
    mechanical_sha256: Sha256Digest = Field(description="SHA-256 of the raw published mechanical document bytes.")
    parts: tuple[DisplayGeometryCatalogPartV1, ...] = Field(json_schema_extra={"uniqueItems": True})
    styles: tuple[DisplayGeometryStyleV1, ...] = Field(default=(), json_schema_extra={"uniqueItems": True})

    @model_validator(mode="after")
    def _check_catalog(self) -> DisplayGeometryCatalogV1:
        skus = [part.opensci_sku for part in self.parts]
        if skus != sorted(set(skus)):
            raise ValueError("catalog parts must be unique and sorted by opensci_sku")
        assets = tuple(asset for part in self.parts for body in part.bodies for asset in body.assets)
        if self.usage is DisplayGeometryUsageV1.CUSTOMER_CACHE and any(not asset.cacheable for asset in assets):
            raise ValueError("customer_cache requires cacheable assets")
        if self.usage is DisplayGeometryUsageV1.INTERNAL_TRIAL and any(asset.cacheable for asset in assets):
            raise ValueError("internal_trial requires memory-only assets")
        geometry_by_digest = {}
        for asset in assets:
            geometry = (asset.size_bytes, asset.triangle_count, asset.bounds_min_mm, asset.bounds_max_mm)
            if geometry_by_digest.setdefault(asset.sha256, geometry) != geometry:
                raise ValueError("references to the same GLB digest must agree on size_bytes, triangle_count and bounds")
        style_keys = {(style.glb_sha256, style.primitive_index) for style in self.styles}
        if len(style_keys) != len(self.styles):
            raise ValueError("catalog styles must be unique per GLB digest and primitive index")
        if style_keys and not {digest for digest, _ in style_keys} <= geometry_by_digest.keys():
            raise ValueError("each style must refer to a GLB digest in the catalog")
        return self

    def payload(self) -> dict[str, Any]:
        return self.model_dump(mode="json", by_alias=True)

    def select_assets(
        self,
        *,
        mechanical_version: str,
        mechanical_sha256: str,
        usage: DisplayGeometryUsageV1,
        opensci_sku: str,
        body_chain: tuple[str, ...],
    ) -> dict[str, DisplayGeometryRefV1]:
        """Select one complete mesh set using the plan's independently known mechanical identity.

        Pass the SHA-256 of the mechanical document bytes and the ordered body keys from
        the mechanical member (("base",) for a rigid part). Never infer them from this
        index. No partial result is usable: a caller can fall back for the entire SKU.
        """
        if (self.mechanical_version, self.mechanical_sha256) != (mechanical_version, mechanical_sha256):
            raise ValueError("display catalog does not match the mechanical document")
        if self.usage != usage:
            raise ValueError("display catalog usage mismatch")
        part = next((p for p in self.parts if p.opensci_sku == opensci_sku), None)
        if part is None:
            raise ValueError("SKU missing from display catalog")
        by_key = {body.body_key: {a.lod: a for a in body.assets} for body in part.bodies}
        if (
            not body_chain
            or body_chain[0] != "base"
            or len(body_chain) != len(by_key)
            or set(body_chain) != by_key.keys()
        ):
            raise ValueError("display bodies do not match the mechanical body chain")
        for lod in range(MAX_LODS):
            if all(lod in assets for assets in by_key.values()):
                return {key: by_key[key][lod] for key in body_chain}
        raise ValueError("no common LOD across all display bodies")

    @classmethod
    def from_json(cls, data: str | bytes) -> DisplayGeometryCatalogV1:
        """Read a wire document before duplicate JSON names can be silently discarded."""

        return cls.model_validate(json.loads(data, object_pairs_hook=_unique_json_members))
