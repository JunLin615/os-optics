"""Render one verified composition. Native parts retain their geometry and beams."""

from dataclasses import replace

import numpy as np

from ..assembly_plan import glb
from ..assembly_plan.composition_reference import SCOPE
from ..assembly_plan.kernel.catalog import KernelCatalog
from ..assembly_plan.mechanical import MechanicalSources
from .laser_clamp import laser_clamp_scene
from .model import ASSEMBLY_VIEW, ViewerScene, ViewMarker, ViewPart
from .tube_clamp import _bounds, _primitives

_BOARD = (0.18, 0.19, 0.22)
_BODY = (0.36, 0.54, 0.62)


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
