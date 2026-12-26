"""Native component rendering from solved reference-to-world rigid body poses."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np

from .display_geometry import StaticDisplay
from .model import ASSEMBLY_VIEW, ViewerScene, ViewMesh, ViewPart, quat_matrix
from .optical import ViewerInputError


def rigid_component_scene(
    item_id: str,
    sku: str,
    body_poses: Mapping[str, Mapping[str, Any]],
    preview_meshes: Mapping[str, tuple[ViewMesh, ...]],
    *,
    display: StaticDisplay | None = None,
    facts: Mapping[str, Any] | None = None,
    identity: Mapping[str, Any] | None = None,
) -> ViewerScene:
    """Draw solved body transforms once, for either the complete asset or the complete preview.

    All meshes are expressed in the same installation frame at their reference pose.
    The solver owns the poses, including any offset from rotation around a remote pivot.
    """
    chain = tuple(preview_meshes)
    if not chain or set(chain) != set(body_poses) or not all(preview_meshes.values()):
        raise ViewerInputError("component bodies require matching solved poses and preview meshes")
    bodies, fallback = display.select_bodies(sku, chain) if display is not None else ({}, {})
    parts = []
    for key in chain:
        pose = body_poses[key]
        origin = np.asarray(pose["position_mm"], dtype=float)
        quaternion = tuple(pose["quaternion_wxyz"])
        rotation = quat_matrix(quaternion).T
        if bodies:
            meshes, provenance = bodies[key]
        else:
            meshes = preview_meshes[key]
            provenance = {"geometry": "PREVIEW_SIMPLIFIED", "display_source": "preview", **fallback}
        pick = {**(facts or {}), **provenance, "item_id": item_id, "body_key": key,
                "position_mm": origin.tolist(), "quaternion_wxyz": list(quaternion)}
        placed = tuple(replace(mesh, positions=mesh.positions @ rotation + origin,
                               normals=None if mesh.normals is None else mesh.normals @ rotation)
                       for mesh in meshes)
        parts.append(ViewPart(f"{item_id}.{key}", "OTHER_SUPPORT", f"{sku} · {key}", sku, placed, pick))
    bounds = [part.bounds for part in parts]
    lo = np.min([lower for lower, _ in bounds], axis=0)
    hi = np.max([upper for _, upper in bounds], axis=0)
    scene_identity = {**(identity or {}), "view_scope": "rigid_component"}
    if display is not None:
        scene_identity["display_geometry"] = display.identity()
    return ViewerScene(ASSEMBLY_VIEW, "ASSEMBLY_WORLD", f"{sku} component", tuple(parts), (), (),
                       lo, hi, lo, hi, identity=scene_identity)
