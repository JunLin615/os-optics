"""Render one verified composition. Native parts retain their geometry and beams."""

from dataclasses import replace

import numpy as np

from ..assembly_plan import glb
from ..assembly_plan.composition_reference import SCOPE
from ..assembly_plan.kernel.catalog import KernelCatalog
from ..assembly_plan.mechanical import MechanicalSources
from ..assembly_plan.mechanical.model import VisualPrimitiveV1
from .laser_clamp import laser_clamp_scene
from .model import ASSEMBLY_VIEW, ViewerScene, ViewMarker, ViewPart, quat_matrix
from .tube_clamp import _bounds, _place, _primitives

_BOARD = (0.18, 0.19, 0.22)
_BODY = (0.36, 0.54, 0.62)


def _project_parts(identity, row, group):
    """Keep a measured bore visible. Collision bounds and display geometry are independent."""
    if not group.get("target") or row["role"] not in ("OPTIC_MOUNT", "FORK_CLAMP", "POST", "POST_HOLDER"):
        return ()
    primitives = [VisualPrimitiveV1.model_validate(p) for p in identity.get("visual", ())]
    if not primitives:
        return ()
    if row["role"] == "OPTIC_MOUNT" and "seat" in group:
        seat, fit = identity["lens_seat"], group["seat"]
        x, end = fit["ring_outer_x_mm"], fit["ring_face_x_mm"]
        radius = seat["trial_diameter_mm"] / 2
        throat = group["ring"].get("throat_mm", seat["ring_bore_mm"]) / 2
        if end > x and 0 < throat < radius:
            primitives.append(glb.Primitive(
                "CYLINDER", "METAL", base_mm=(x, 0.0, identity["centre_height_mm"]), axis="x",
                length_mm=end - x, inner_radius_mm=throat, radius_mm=radius,
            ))
    pose = row["pose"]
    rotation = quat_matrix(pose["quaternion_wxyz"])
    return tuple(_place(mesh, pose["position_mm"], rotation)
                 for mesh in _primitives(primitives, tuple(identity.get("color_rgb", _BODY))))


def composition_scene(planner, snapshot):
    native = None
    parts = {}
    markers = []
    if planner.native:
        from . import plan_view_scene

        revision, context, findings = planner.native
        native = plan_view_scene(revision, context, findings=findings)
        parts.update((part.part_id, part) for part in native.parts)
        markers.extend(native.markers)
    rows = {p["id"]: p for p in snapshot["design_bom"]["parts"]}
    for key, group in snapshot["groups"].items():
        if "source" not in group:
            continue
        engine = planner.trials[group["sku"]]
        catalog = KernelCatalog.for_component_planning(MechanicalSources.of(engine._mechanical))
        scene = laser_clamp_scene(catalog, group["placement"])
        body = []
        for part in scene.parts:
            if part.part_id == "board":
                parts.setdefault(snapshot["board"], replace(part, part_id=snapshot["board"]))
            elif part.part_id == "source":
                parts[group["source"]] = replace(part, part_id=group["source"])
            elif part.part_id.startswith("spacer."):
                name = key + "." + part.part_id
                parts[name] = replace(part, part_id=name)
            else:
                body.extend(part.meshes)
        name = key + ".clamp"
        parts[name] = ViewPart(name, "OTHER_SUPPORT", "Laser clamp", group["sku"], tuple(body))
    for name, row in rows.items():
        if name in parts:
            parts[name] = replace(parts[name], facts=dict(parts[name].facts, **row["pose"]))
            continue
        reference = row.get("placement_basis") == SCOPE
        label = f"{row['role']} (assumed)" if reference else row["role"]
        facts = {"placement_basis": SCOPE} if reference else {}
        group = snapshot["groups"].get(row["group"], {})
        if meshes := _project_parts(planner.identities.get(row["sku"], {}), row, group):
            parts[name] = ViewPart(name, "OTHER_SUPPORT", label, row["sku"], meshes,
                                   dict(display_source="CATALOG_PRIMITIVES", **row["pose"]))
            continue
        if not row["bounds_mm"]:
            markers.append(
                ViewMarker(
                    name, "OTHER_SUPPORT", label, np.array(row["pose"]["position_mm"]), dict(geometry="UNVERIFIED", **facts)
                )
            )
            continue
        primitives = [
            glb.Primitive("BOX", "BODY", min_mm=tuple(box[:3]), max_mm=tuple(box[3:])) for box in row["bounds_mm"]
        ]
        board = row["role"] == "BREADBOARD"
        parts[name] = ViewPart(
            name,
            "BREADBOARD" if board else "OTHER_SUPPORT",
            label,
            row["sku"],
            _primitives(primitives, _BOARD if board else _BODY),
            dict(display_source="ENVELOPE", **facts, **row["pose"]),
        )
    ordered = tuple(parts.values())
    bounds = _bounds(ordered)
    notes = [{"code": "INCOMPLETE", "text": "Local preview only. Envelopes and datum markers are schematic."}]
    for key, group in snapshot["groups"].items():
        if group["scope"] == "GEOMETRY_ONLY":
            notes.append({"code": "GEOMETRY_ONLY", "text": f"{key} · Geometry preview only. No mounting offer."})
        if group["scope"] == SCOPE:
            notes.append({"code": SCOPE, "text": f"{key} · Assumed attachment. Physical fit unverified."})
            notes.extend({"code": SCOPE, "text": warning} for warning in group["reference"]["warnings"])
    return ViewerScene(
        ASSEMBLY_VIEW,
        "ASSEMBLY_WORLD",
        "Composition · nominal preview",
        ordered,
        native.beams if native else (),
        tuple(markers),
        *bounds,
        *bounds,
        identity={"composition_digest": snapshot["digest"], **snapshot["bindings"]},
        notes=tuple(notes),
    )
