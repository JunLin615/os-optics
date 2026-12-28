"""Render a verified composition with the same beam axes used to screen its accessories."""

from dataclasses import replace

import numpy as np

from ..assembly_plan import glb
from ..assembly_plan.composition_layout import yaw
from ..assembly_plan.composition_reference import SCOPE
from ..assembly_plan.kernel.catalog import KernelCatalog
from ..assembly_plan.kernel.geometry import Pose
from ..assembly_plan.mechanical import MechanicalSources
from ..assembly_plan.mechanical.model import VisualPrimitiveV1
from ..assembly_plan.run_axes import matched_axes
from ..optical_view.colors import wavelength_display_rgb
from .composition_display import composition_binding, receiver_part, static_part, supported_optic, trial_optic
from .display_geometry import StaticDisplay
from .laser_clamp import laser_clamp_scene
from .model import ASSEMBLY_VIEW, ViewerScene, ViewMarker, ViewPart, quat_matrix
from .tube_clamp import _bounds, _place, _primitives

_BOARD = (0.18, 0.19, 0.22)
_BODY = (0.36, 0.54, 0.62)
_ASSUMED_SLEEVE = (0.72, 0.67, 0.57)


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


def _screened_beams(revision, context, native):
    """Keep the nominal plan view independent. A composition can carry both arms of a real split."""
    axes = matched_axes(revision, context)
    frame = Pose(revision.frame.translation_mm, yaw(revision.frame.yaw_deg))
    for beam in native:
        axis = axes[beam.beam_id]
        points = np.array([frame.apply(p) for p in axis.points_design_mm])
        yield replace(beam, wavelength_nm=axis.wavelength_nm, rgb=wavelength_display_rgb(axis.wavelength_nm),
                      runs=(("DESIGN_AXIS", points),), facts=dict(basis="RUN_CHIEF_AXIS_ONLY", path_id=axis.path_id))


def composition_scene(planner, snapshot, *, display=None):
    native = None
    parts = {}
    markers = []
    assets = StaticDisplay(display, composition_binding(planner)) if display is not None else None
    targets = {g["target"] for g in snapshot["groups"].values() if g.get("target")}
    if planner.native:
        from . import plan_view_scene

        revision, context, findings = planner.native
        native = plan_view_scene(revision, context, findings=findings, display=assets)
        if snapshot["screening"].get("chief_axes"):
            native = replace(native, beams=tuple(_screened_beams(revision, context, native.beams)))
        parts.update((part.part_id, part) for part in native.parts)
        markers.extend(native.markers)
    rows = {p["id"]: p for p in snapshot["design_bom"]["parts"]}
    hardware = {}
    for field in ("accessories", "removed"):
        for change in snapshot["design_bom"].get(field, ()):
            hardware.setdefault(change.get("group"), []).append(change)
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
        if sleeve := row.get("sleeve"):
            pose = row["pose"]
            shell = glb.Primitive("CYLINDER", "METAL", base_mm=(0., 0., 0.), axis="x",
                                  length_mm=sleeve["length_mm"], radius_mm=sleeve["outer_diameter_mm"] / 2,
                                  inner_radius_mm=sleeve["inner_diameter_mm"] / 2)
            meshes = tuple(_place(m, pose["position_mm"], quat_matrix(pose["quaternion_wxyz"]))
                           for m in _primitives([shell], _ASSUMED_SLEEVE))
            parts[name] = ViewPart(name, "CUSTOMER_SUPPLIED", "Centering sleeve (assumed)", None, meshes,
                                   dict(display_source="PREVIEW_ASSUMPTION", sleeve=sleeve, **pose))
            continue
        if "receiver" in row:
            parts[name] = receiver_part(row)
            continue
        reference = row.get("placement_basis") == SCOPE
        label = f"{row['role']} (assumed)" if reference else row["role"]
        facts = {"category": row["role"]}
        if reference:
            facts["placement_basis"] = SCOPE
        group = snapshot["groups"].get(row["group"], {})
        # A clamp's local renderer supplies fallback shapes, but it must not mask the
        # display-bound board or the detailed clamp. Leave native parts untouched.
        can_replace = row["role"] == "LASER_CLAMP" or (not native and row["role"] == "BREADBOARD")
        if assets is not None and (name not in parts or can_replace):
            part, fallback = static_part(planner, assets, row, group, snapshot["request"]["board_sku"],
                                         hardware.get(row["group"], ()))
            if part is not None:
                parts[name] = part
                continue
            facts.update(fallback)
        if name in parts:
            parts[name] = replace(parts[name], facts={**facts, **parts[name].facts, **row["pose"]})
            continue
        if planner.native and name in targets and row["role"] == "OPTIC" and row.get("project_instance"):
            optic = supported_optic(planner, row)
            if optic is not None:
                parts[name] = optic
                markers = [m for m in markers if m.marker_id != row["project_instance"]]
                continue
        if optic := trial_optic(planner, row, group, label, facts):
            parts[name] = optic
            continue
        if meshes := _project_parts(planner.identities.get(row["sku"], {}), row, group):
            parts[name] = ViewPart(name, "OTHER_SUPPORT", label, row["sku"], meshes,
                                   dict(display_source="CATALOG_PRIMITIVES", **facts, **row["pose"]))
            continue
        if not row["bounds_mm"]:
            if row.get("project_instance") and any(m.marker_id == row["project_instance"] for m in markers):
                continue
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
    identity = {"composition_digest": snapshot["digest"], **snapshot["bindings"]}
    if assets is not None:
        identity["display_geometry"] = assets.identity()
    return ViewerScene(
        ASSEMBLY_VIEW,
        "ASSEMBLY_WORLD",
        "Composition · nominal preview",
        ordered,
        native.beams if native else (),
        tuple(markers),
        *bounds,
        *bounds,
        identity=identity,
        notes=tuple(notes),
    )
