"""View one catalog identity in its neutral installation frame, without an assembly."""

from __future__ import annotations

from ..assembly_plan.glb import Primitive
from ..assembly_plan.mechanical.model import VisualPrimitiveV1
from .display_geometry import StaticDisplay
from .model import ASSEMBLY_VIEW, ViewPart, ViewerScene
from .optical import ViewerInputError
from .palette import ASSEMBLY_CLASS_BY_CATEGORY, class_table
from .tube_clamp import _bounds, _primitives


def _reference_chain(row):
    """Only the independent engineering definition determines which bodies are required."""
    if row["kind"] == "TRANSLATION_STAGE":
        return ("base", *row["axis_keys"])
    if row.get("self_centering"):
        return ("base", *(jaw["body_key"] for jaw in row["self_centering"]["jaws"]))
    if any(row.get(key) for key in ("gimbal", "three_point", "clear_edge")):
        return ("base", "carrier")
    return ("base",)


def catalog_part_scene(row, *, display: StaticDisplay | None = None, assembly_sha256: str | None = None):
    """Use all bodies at the shared reference pose or fall back for the entire part."""
    sku, kind = row["opensci_sku"], row["kind"]
    chain = _reference_chain(row)
    bodies, fallback = ({}, {}) if display is None else display.select_bodies(sku, chain, assembly_sha256=assembly_sha256)
    category = {"MOUNT": "OPTIC_MOUNT", "TRANSLATION_STAGE": "ADJUSTMENT_STAGE"}.get(kind, kind)
    part_class = ASSEMBLY_CLASS_BY_CATEGORY.get(category, "OTHER_SUPPORT")
    label = row["display_name"]
    identity = {"view_scope": "catalog_reference", "opensci_sku": sku}
    if assembly_sha256:
        identity["assembly_sha256"] = assembly_sha256
    if display is not None:
        identity["display_geometry"] = display.identity()
    notes = [{"code": "CATALOG_REFERENCE", "text": "Reference pose only. No placement or fit has been checked."}]
    parts = []
    if bodies:
        for key in chain:
            meshes, facts = bodies[key]
            parts.append(ViewPart(key, part_class, label if len(chain) == 1 else f"{label} · {key}",
                                  sku, meshes, dict(facts, category=category)))
    else:
        visual = [VisualPrimitiveV1.model_validate(p) for p in row.get("visual", ())]
        source = "CATALOG_PRIMITIVES"
        if not visual:
            bounds = (row.get("collision") or {}).get("bounds_mm")
            if not bounds:
                raise ViewerInputError("no eligible display model or catalog preview for this part")
            source = "ENVELOPE"
            visual = [Primitive("BOX", "BODY", min_mm=bounds[:3], max_mm=bounds[3:])]
            notes.append({"code": "CATALOG_ENVELOPE", "text": "Only the catalog bounding box is shown."})
        meshes = _primitives(visual, class_table(ASSEMBLY_VIEW)[part_class].rgb)
        parts.append(ViewPart("base", part_class, label, sku, meshes,
                              dict(fallback, category=category, display_source=source)))
    bounds = _bounds(parts)
    return ViewerScene(ASSEMBLY_VIEW, "COMPONENT_PREVIEW_FRAME", label, tuple(parts), (), (),
                       *bounds, *bounds, identity=identity, notes=tuple(notes))
