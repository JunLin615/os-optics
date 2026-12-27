"""Fit verified, part-local display meshes to a replayed static assembly."""

from dataclasses import replace

import numpy as np

from ..assembly_plan import glb
from ..assembly_plan.kernel.lens_seat import lens_profile_of
from ..assembly_plan.kernel.resolve import _hole_xy
from ..assembly_plan.mechanical.model import ForkClampIdentityV1
from ..optical_view.glb import POLISHED_GLASS
from .assembly import _metric_thread_diameter, fork_head_estimate
from .display_geometry import BOUNDS_TOLERANCE_MM as TOL, plan_display_binding
from .model import ASSEMBLY_VIEW, ViewMesh, ViewPart, quat_matrix
from .palette import ASSEMBLY_CLASS_BY_CATEGORY, class_table
from .tube_clamp import _place, _primitives


def composition_binding(planner):
    """The input catalog, replayed overlay and optional base must agree independently."""
    source = planner.sources.opensci
    if source is None or source.sha256 != planner.pins["mechanical_sha256"]:
        return None
    binding = source.document.mechanical_version, source.sha256
    if planner.native and plan_display_binding(*planner.native[:2])[0] != binding:
        return None
    return binding


def supported_optic(planner, row):
    """Draw an anchored Project optic once, in its original pose, instead of its collision box."""
    revision, context, _ = planner.native
    item = revision.item(row["id"])
    optic = context.optic_mechanics(item)
    if optic is None:
        return None
    profile = lens_profile_of(context.product(row["sku"]))
    shape = glb.tessellate_lens(profile) if profile else glb.tessellate(optic.visual)
    style = class_table(ASSEMBLY_VIEW)["OPTIC"]
    pose = row["pose"]
    meshes = []
    for group in shape.groups.values():
        mesh = ViewMesh(np.asarray(group.positions), np.asarray(group.indices).reshape(-1, 3),
                        style.rgb, style.alpha, "OPTIC", normals=np.asarray(group.normals),
                        transmission=POLISHED_GLASS.transmission, roughness=POLISHED_GLASS.roughness)
        meshes.append(_place(mesh, pose["position_mm"], quat_matrix(pose["quaternion_wxyz"])))
    instance = row["project_instance"]
    return ViewPart(row["id"], "OPTIC", instance, row["sku"], tuple(meshes),
                    dict(display_source="CATALOG_OPTIC", design_instance_id=instance, **pose))


def _ring_shift(mesh, identity, fit):
    # An isolated annulus must match the known bore, centre, thickness and assembled span.
    seat = identity["lens_seat"]
    x, y, z = mesh.positions.T
    centre = identity["centre_height_mm"]
    radius = np.hypot(y, z - centre)
    if (abs(np.ptp(x) - seat["ring_thickness_mm"]) > TOL
            or abs(np.ptp(x) - (fit["ring_face_x_mm"] - fit["ring_outer_x_mm"])) > TOL
            or abs(radius.min() - seat["ring_bore_mm"] / 2) > TOL
            or radius.max() < seat["trial_diameter_mm"] / 2 - TOL
            or abs(y.max() + y.min()) > TOL or abs(z.max() + z.min() - 2 * centre) > TOL):
        return None
    return float(fit["ring_face_x_mm"] - x.max())


def _fit_hardware(meshes, row, identity, group):
    """Keep shared GLBs immutable. A fixed model must not silently undo a hardware change."""
    if row["role"] == "OPTIC_MOUNT" and "seat" in group and "lens_seat" in identity:
        if group.get("ring", {}).get("source") != "supplied":
            return (), {"display_fallback": "display ring is not the selected ring"}
        matches = [(i, dx) for i, mesh in enumerate(meshes)
                   if (dx := _ring_shift(mesh, identity, group["seat"])) is not None]
        if len(matches) != 1 or len(meshes) < 2:
            return (), {"display_fallback": "cannot isolate the retaining ring at the selected seat"}
        index, shift = matches[0]
        placed = tuple(replace(m, positions=m.positions + [shift, 0, 0]) if i == index else m
                       for i, m in enumerate(meshes))
        return placed, {"display_ring_shift_mm": shift}
    if row["role"] == "POST" and "stud" in group and identity.get("top_stud_removable"):
        stud = group["stud"]
        top = identity["length_mm"]
        radius = _metric_thread_diameter(identity["top_thread"]) / 2
        fixed = tuple(m for m in meshes if m.positions[:, 2].max() <= top + TOL)
        protruding = [m for m in meshes if m.positions[:, 2].max() > top + TOL]
        if (len(protruding) != 1 or not fixed or radius <= 0
                or protruding[0].positions[:, 2].min() > top + TOL
                or abs(np.linalg.norm(protruding[0].positions[:, :2], axis=1).max() - radius) > TOL
                or stud["post_thread"] != stud["mount_thread"]
                or stud["post_thread"] != identity["top_thread"]):
            return (), {"display_fallback": "cannot isolate the replaced stud"}
        replacement = glb.Primitive("CYLINDER", "METAL", base_mm=(0, 0, top - stud["post_insert_mm"]),
                                    axis="z", length_mm=stud["length_mm"], radius_mm=radius)
        return fixed + _primitives((replacement,), protruding[0].rgb), {"display_stud": "preview_estimate"}
    return meshes, {}


def static_part(planner, assets, row, group, board_sku):
    """Only single rigid bodies in the replayed catalog can replace schematic hardware."""
    role, sku = row["role"], row["sku"]
    if role not in ("BREADBOARD", "FORK_CLAMP", "POST_HOLDER", "POST", "OPTIC_MOUNT") or sku not in planner.identities:
        return None, {}
    identity = planner.identities[sku]
    meshes, facts = assets.select(sku)
    if not meshes:
        return None, facts
    meshes, changes = _fit_hardware(meshes, row, identity, group)
    if not meshes:
        return None, changes
    pose = row["pose"]
    origin, rotation = pose["position_mm"], quat_matrix(pose["quaternion_wxyz"])
    placed = tuple(_place(mesh, origin, rotation) for mesh in meshes)
    if role == "FORK_CLAMP" and "grid" in row and identity.get("included"):
        fork = planner.sources.opensci.document.identity(sku)
        if isinstance(fork, ForkClampIdentityV1) and fork.screw_seat_height_mm is not None:
            xy = _hole_xy(planner.catalog.member(board_sku), *row["grid"])
            head, marker = fork_head_estimate(fork, np.asarray(xy), origin, rotation.T, tuple(fork.color_rgb))
            if head is not None:
                placed += (head,)
                changes.update(marker, display_marker_hole=row["grid"])
    details = dict(facts, **changes, category=role, **pose)
    part = ViewPart(row["id"], ASSEMBLY_CLASS_BY_CATEGORY.get(role, "OTHER_SUPPORT"),
                    identity.get("display_name", role), sku, placed, details)
    return part, {}
