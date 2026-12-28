"""Fit verified, part-local display meshes to a replayed assembly."""

from dataclasses import replace

import numpy as np

from ..assembly_plan import glb
from ..assembly_plan.kernel.lens_seat import lens_profile_of
from ..assembly_plan.kernel.resolve import _hole_xy
from ..assembly_plan.mechanical.model import ForkClampIdentityV1
from ..assembly_plan.optics import mechanics_of
from ..assembly_plan.self_centering import jaw_pose
from ..layout.sections import Polygon, box, triangulated_sections
from ..local import load_public_catalog
from ..optical_view.glb import POLISHED_GLASS
from .assembly import fork_head_estimate
from .display_fittings import fit_iris, fit_laser, fit_mirror_rings, fit_pair, fit_ring, fit_stud, fit_tube
from .display_geometry import plan_display_binding
from .model import ASSEMBLY_VIEW, ViewMesh, ViewPart, quat_matrix
from .palette import ASSEMBLY_CLASS_BY_CATEGORY, class_table
from .tube_clamp import _extrude, _place, _primitives

_TRIAL_POSE_ATOL = 1e-6
# Body finish as (RGB, metallic, roughness).
_SCREEN_FINISH = ((.94, .93, .89), 0., .92)
_DETECTOR_FINISH = ((.14, .16, .19), .52, .4)
_SENSOR_RGB = (.23, .65, .72)
_SENSOR_METALLIC = .18


def receiver_part(row):
    """Show only the mounted panel or housing. A kit GLB can include the removed post and clamp."""
    receiver, pose = row["receiver"], row["pose"]
    screen = receiver["kind"] == "SCREEN"
    y, z, x = (length / 2 for length in receiver["size_mm"])
    shell = glb.Primitive("BOX", "BODY", min_mm=(-x, -y, -z), max_mm=(x, y, z))
    case_rgb, metallic, roughness = _SCREEN_FINISH if screen else _DETECTOR_FINISH
    body, = _primitives([shell], case_rgb)
    meshes = [replace(body, metallic=metallic, roughness=roughness)]
    if not screen:
        # Split the exact front plane into frame and sensor. A decal would flicker or move the focal surface.
        keep = body.normals[body.triangles[:, 0], 0] != -1
        meshes[0] = replace(meshes[0], triangles=body.triangles[keep])
        if diameter := receiver.get("active_diameter_mm"):
            active = Polygon([(u * diameter / 2, v * diameter / 2) for u, v in glb.UNIT_CIRCLE])
        else:
            u, v = (length / 2 for length in receiver["active_size_mm"])
            active = box(-u, -v, u, v)
        frame = box(-y, -z, y, z).difference(active)
        for profile, finish, rgb in ((frame, "BODY", case_rgb), (active, "SENSOR", _SENSOR_RGB)):
            points = [(-x, u, v) for caps, _ in triangulated_sections(profile) for tri in caps for u, v in reversed(tri)]
            if points:
                meshes.append(ViewMesh(np.asarray(points), np.arange(len(points)).reshape(-1, 3), rgb, 1., finish,
                                       normals=np.tile((-1., 0., 0.), (len(points), 1)),
                                       metallic=metallic if finish == "BODY" else _SENSOR_METALLIC))
    rotation = quat_matrix(pose["quaternion_wxyz"])
    placed = tuple(_place(m, pose["position_mm"], rotation) for m in meshes)
    label = f"{receiver['observation']} · {receiver['kind']} (assumed)"
    facts = dict(display_source="RECEIVER_PREVIEW", category=row["role"], receiver=receiver,
                 placement_basis=row.get("placement_basis", "PREVIEW_ASSUMPTION"), **pose)
    return ViewPart(row["id"], "OTHER_SUPPORT" if row["sku"] else "CUSTOMER_SUPPLIED", label, row["sku"], placed, facts)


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
    instance = row["project_instance"]
    return _glass(row, shape, instance, display_source="CATALOG_OPTIC", design_instance_id=instance)


def _glass(row, shape, label, **facts):
    style = class_table(ASSEMBLY_VIEW)["OPTIC"]
    pose = row["pose"]
    meshes = []
    for group in shape.groups.values():
        mesh = ViewMesh(np.asarray(group.positions), np.asarray(group.indices).reshape(-1, 3),
                        style.rgb, style.alpha, "OPTIC", normals=np.asarray(group.normals),
                        transmission=POLISHED_GLASS.transmission, roughness=POLISHED_GLASS.roughness)
        meshes.append(_place(mesh, pose["position_mm"], quat_matrix(pose["quaternion_wxyz"])))
    return ViewPart(row["id"], "OPTIC", label, row["sku"], tuple(meshes), dict(facts, **pose))


def trial_optic(planner, row, group, label, facts):
    """Keep trial optics visually distinct from saleable parts and from collision envelopes."""
    role = row["role"]
    if role == "OPTIC" and not row.get("project_instance"):
        basis = row.get("basis") or {}
        if basis.get("source") == "synthetic_flat":
            shape = glb.tessellate((glb.Primitive("CYLINDER", "GLASS", base_mm=(0., 0., 0.), axis="z",
                                               length_mm=basis["thickness_mm"], radius_mm=basis["diameter_mm"] / 2),))
        elif sku := row["sku"] or basis.get("sku"):
            product = load_public_catalog(planner.optical).get(sku)
            profile = lens_profile_of(product)
            shape = glb.tessellate_lens(profile) if profile else glb.tessellate(mechanics_of(product).visual)
        else:
            return None
        source = "CATALOG_OPTIC" if row["sku"] else "TRIAL_OPTIC"
        return _glass(row, shape, label, display_source=source, basis=basis, **facts)
    if role not in ("FLAT_DISC", "VIRTUAL_CUBE", "TRIAL_OPTIC"):
        return None
    pose = row["pose"]
    body = next((b for b in group.get("trial_bodies", ()) if b["role"] == role and
                 all(np.allclose(b[k], pose[k], rtol=0, atol=_TRIAL_POSE_ATOL) for k in ("position_mm", "quaternion_wxyz"))), None)
    if not body:
        return None
    details = dict(facts, basis="TRIAL_ONLY", display_source="TRIAL_OPTIC")
    if "edge_mm" in body:
        r = body["edge_mm"] / 2
        bevel = body["bottom_bevel_mm"]
        # The local negative-y bottom edge is clipped along the full x span.
        profile = Polygon([(-r + bevel, -r), (r, -r), (r, r), (-r, r), (-r, -r + bevel)])
        style = class_table(ASSEMBLY_VIEW)["OPTIC"]
        mesh = replace(_extrude(profile, -r, r, style.rgb), material="OPTIC", alpha=style.alpha, metallic=0.,
                       transmission=POLISHED_GLASS.transmission, roughness=POLISHED_GLASS.roughness)
        rotation = quat_matrix(pose["quaternion_wxyz"]) @ np.roll(np.eye(3), 1, axis=0)
        placed = _place(mesh, pose["position_mm"], rotation)
        return ViewPart(row["id"], "OPTIC", label, None, (placed,), dict(details, **pose))
    half = body["thickness_mm"] / 2
    if "diameter_mm" in body:
        primitive = glb.Primitive("CYLINDER", "GLASS", base_mm=(-half, 0., 0.), axis="x",
                                  length_mm=2 * half, radius_mm=body["diameter_mm"] / 2)
    else:
        y, z = body["width_mm"] / 2, body["height_mm"] / 2
        primitive = glb.Primitive("BOX", "GLASS", min_mm=(-half, -y, -z), max_mm=(half, y, z))
    return _glass(row, glb.tessellate((primitive,)), label, **details)


def _fit_hardware(meshes, row, identity, group, hardware=(), planner=None):
    """A fixed reference model must not silently undo a hardware change."""
    role = row["role"]
    selected = {h.get("purpose", h.get("role")): h for h in hardware}
    fit = group.get("seat", group.get("fit", {}))
    if role == "MOUNT" and fit.get("support") == "ASSUMED_OPPOSED_RINGS":
        return fit_mirror_rings(meshes, identity, selected)
    if role == "MOUNT" and "replacement_pair" in selected:
        spec = planner.recipes[group["choice"]["recipe"]]
        _, case = planner.trials[row["sku"]]._select(row["sku"], spec["case"])
        return fit_pair(meshes, identity, fit, case["evidence"])
    if role in ("OPTIC_MOUNT", "MOUNT") and "lens_seat" in identity and fit:
        ring = selected.get("REPLACEMENT_RING", group.get("ring"))
        if ring and ring.get("source") == "supplied":
            ring = None
        if "SUPPLIED_RING" in selected and not ring:
            return (), {"display_fallback": "replacement ring not specified"}
        return fit_ring(meshes, identity, fit, ring)
    if role == "POST" and ("stud" in group or "ORIGINAL_STUD" in selected) and identity.get("top_stud_removable"):
        return fit_stud(meshes, identity, group.get("stud", selected.get("REPLACEMENT_STUD")))
    if role == "LENS_TUBE":
        return fit_tube(meshes, identity, group["placement"]["fit"])
    if role == "IRIS_DIAPHRAGM":
        return fit_iris(meshes, identity, row["opening_mm"])
    if role == "LASER_CLAMP":
        return fit_laser(meshes, row["pose"], identity, group["placement"])
    return meshes, {}


_ROLES = {
    "MOUNT": "MOUNT", "EMPTY_MOUNT": "MOUNT", "TRANSLATION_STAGE": "STAGE",
    "TUBE_CLAMP": "TUBE_CLAMP", "LENS_TUBE": "LENS_TUBE", "IRIS_DIAPHRAGM": "MOUNT",
    "DETECTOR_ADAPTER": "ADAPTER", "THREAD_ADAPTER": "ADAPTER", "LASER_CLAMP": "MOUNT",
    "OBSERVATION_SCREEN": "OTHER_SUPPORT", "FORK_CLAMP": "OTHER_SUPPORT",
    **ASSEMBLY_CLASS_BY_CATEGORY,
}


def _body_poses(row, group, identity):
    """Use only solved poses or the released reference of an explicitly empty carrier."""
    pose = row["pose"]
    if row["role"] == "TRANSLATION_STAGE":
        # These are already cumulative offsets in the lab frame.
        offsets = row["axis_offsets_mm"]
        keys = ("base", *identity["axis_keys"])
        if offsets.keys() != set(keys):
            return {}
        return {key: dict(pose, position_mm=(np.asarray(pose["position_mm"]) + offsets[key]).tolist())
                for key in keys}
    if row["role"] in ("MOUNT", "EMPTY_MOUNT"):
        if "body_poses" in group:
            solved = group["body_poses"]
            return solved if solved.get("base") == pose else {}
        if "self_centering" in identity:
            jaws = identity["self_centering"]["jaws"]
            angles = group.get("fit", {}).get("jaw_angles_deg", {})
            if angles.keys() != {jaw["body_key"] for jaw in jaws}:
                return {}
            result = {"base": pose}
            for jaw in jaws:
                key = jaw["body_key"]
                result[key] = jaw_pose(pose["position_mm"], pose["quaternion_wxyz"], jaw["pivot_mm"], angles[key])
            return result
        if "gimbal" in identity and (row["role"] == "EMPTY_MOUNT" or group.get("host_sku") == row["sku"]):
            return {"base": pose, "carrier": pose}
    return {"base": pose}


def static_part(planner, assets, row, group, board_sku, hardware=()):
    """Every body must match the solved chain. Keep one pickable item for each BOM row."""
    role, sku = row["role"], row["sku"]
    if role not in _ROLES or sku not in planner.identities:
        return None, {}
    identity = planner.identities[sku]
    poses = _body_poses(row, group, identity)
    if not poses:
        return None, {"display_fallback": "incomplete solved body poses"}
    pin = planner.pins["library_sha256"] if planner.sources.identity(sku) is None else None
    bodies, fallback = assets.select_bodies(sku, tuple(poses), assembly_sha256=pin)
    if not bodies:
        return None, fallback
    placed = ()
    changes = {}
    for key, body_pose in poses.items():
        meshes, _ = bodies[key]
        if len(poses) == 1:
            meshes, changes = _fit_hardware(meshes, row, identity, group, hardware, planner)
            if not meshes:
                return None, changes
        matrix = quat_matrix(body_pose["quaternion_wxyz"])
        placed += tuple(_place(mesh, body_pose["position_mm"], matrix) for mesh in meshes)
    facts = bodies["base"][1]
    if len(poses) > 1:
        changes.update(motion_basis="preview_estimate", display_bodies={
            key: dict(bodies[key][1], **p) for key, p in poses.items()
        })
    pose = row["pose"]
    origin, rotation = pose["position_mm"], quat_matrix(pose["quaternion_wxyz"])
    if role == "FORK_CLAMP" and "grid" in row and identity.get("included"):
        fork = planner.sources.opensci.document.identity(sku)
        if isinstance(fork, ForkClampIdentityV1) and fork.screw_seat_height_mm is not None:
            xy = _hole_xy(planner.catalog.member(board_sku), *row["grid"])
            head, marker = fork_head_estimate(fork, np.asarray(xy), origin, rotation.T, tuple(fork.color_rgb))
            if head is not None:
                placed += (head,)
                changes.update(marker, display_marker_hole=row["grid"])
    details = dict(facts, **changes, category=role, **pose)
    label = identity.get("display_name", role)
    if row.get("placement_basis"):
        details["placement_basis"] = row["placement_basis"]
        label += " (assumed)"
    part = ViewPart(row["id"], _ROLES[role], label, sku, placed, details)
    return part, {}
