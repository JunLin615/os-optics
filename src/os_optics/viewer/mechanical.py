"""Attach caller-authorized, registered mechanical observations to an optical view."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from .model import OPTICAL_VIEW, ViewBeam, ViewerScene, ViewMarker, ViewMesh, ViewPart
from .palette import MECHANICAL_STYLES

_UINT32_LIMIT = 2**32


def _record(value: dict) -> dict:
    """Take a finite JSON snapshot, separate from the caller's mutable evidence."""
    if not isinstance(value, dict):
        raise ValueError("expected a mechanical evidence object")
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("mechanical evidence must be finite JSON") from exc


def _points(values, minimum: int) -> np.ndarray:
    raw = np.asarray(values)
    if raw.dtype.kind not in "fiu" or raw.ndim != 2 or raw.shape[1] != 3 or len(raw) < minimum:
        raise ValueError(f"expected at least {minimum} mechanical XYZ triples")
    points = np.array(raw, dtype=float, copy=True)
    if not np.all(np.abs(points) <= float(np.finfo(np.float32).max)):
        raise ValueError("mechanical coordinates must be finite in float32 display buffers")
    return points


def _colour(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    if len(rgb) != 3 or not all(0 <= c <= 1 for c in rgb):
        raise ValueError("mechanical RGB channels must be in [0, 1]")
    return tuple(map(float, rgb))


def _mesh(mesh: ViewMesh) -> ViewMesh:
    if (mesh.preview_ranges or mesh.surface_id is not None or mesh.member_id is not None
            or mesh.transmission or mesh.ior is not None or mesh.thickness_mm is not None or mesh.tint):
        raise ValueError("mechanical geometry cannot carry preview ranges or optical member, surface or medium data")
    if not all(0 <= value <= 1 for value in (mesh.alpha, mesh.metallic, mesh.roughness)):
        raise ValueError("mechanical finish values must be in [0, 1]")
    points = _points(mesh.positions, 3)
    indices = np.asarray(mesh.triangles)
    if (indices.dtype.kind not in "iu" or indices.ndim != 2 or indices.shape[1] != 3 or not len(indices)
            or indices.min() < 0 or int(indices.max()) >= min(len(points), _UINT32_LIMIT)):
        raise ValueError("invalid mechanical triangle indices")
    triangles = np.array(indices, dtype=np.int64, copy=True)
    a, b, c = points[triangles.T]
    if np.any(np.all(np.cross(b - a, c - a) == 0, axis=1)):
        raise ValueError("degenerate mechanical triangle")
    normals = None
    if mesh.normals is not None:
        normals = _points(mesh.normals, 3)
        if normals.shape != points.shape or not np.allclose(np.linalg.norm(normals, axis=1), 1.0):
            raise ValueError("expected one unit normal per mechanical vertex")
    return replace(mesh, positions=points, triangles=triangles, normals=normals, rgb=_colour(mesh.rgb))


def with_mechanics(scene: ViewerScene, *, parts: Sequence[ViewPart] = (), beams: Sequence[ViewBeam] = (),
                   markers: Sequence[ViewMarker] = (), evidence: dict[str, Any]) -> ViewerScene:
    """Return an optical scene with a registered, exportable mechanical overlay in DESIGN mm.

    Supply the original optical scene_content_hash in evidence. The caller verifies registration,
    pose and measurement provenance, and confirms rights for standalone export with export_authorized=True
    in the same record. Never pass restricted assembly preview content. Each added item needs a unique id and
    a mechanical facts object, optionally alongside a highlighted flag. Use the MECHANICAL class and
    MECH_PATH / MECH_CLIP runs. Meshes are for display only. No optical results are recalculated.
    """
    if scene.view_kind != OPTICAL_VIEW or scene.frame != "PROJECT_DESIGN_FRAME" or "mechanical" in scene.identity:
        raise ValueError("mechanical overlays require an unmodified optical view in PROJECT_DESIGN_FRAME")
    evidence = _record(evidence)
    if not evidence.get("scene_content_hash") or evidence["scene_content_hash"] != scene.identity.get("scene_content_hash"):
        raise ValueError("mechanical evidence does not match the optical scene")
    if evidence.get("export_authorized") is not True:
        raise ValueError("mechanical geometry and evidence need standalone export authorization")

    ids = {p.part_id for p in scene.parts} | {b.beam_id for b in scene.beams} | {m.marker_id for m in scene.markers}

    def facts(key: str, data: dict) -> dict:
        if not isinstance(key, str) or not key.strip() or key in ids:
            raise ValueError(f"missing or duplicate mechanical id {key!r}")
        ids.add(key)
        if (not isinstance(data.get("mechanical"), dict) or set(data) - {"mechanical", "highlighted"}
                or not isinstance(data.get("highlighted", False), bool)):
            raise ValueError("use mechanical facts and an optional highlighted flag")
        return _record(data)

    focus_min, focus_max = scene.focus_min, scene.focus_max
    hardware = []
    for part in parts:
        if part.part_class != "MECHANICAL" or not part.meshes or part.surfaces:
            raise ValueError("expected a MECHANICAL part with display meshes only")
        item = replace(part, facts=facts(part.part_id, part.facts), meshes=tuple(_mesh(m) for m in part.meshes))
        hardware.append(item)
        lo, hi = item.bounds
        focus_min, focus_max = np.minimum(focus_min, lo), np.maximum(focus_max, hi)

    annotations = []
    for marker in markers:
        if marker.marker_class != "MECHANICAL" or np.shape(marker.position) != (3,):
            raise ValueError("expected a MECHANICAL marker at one XYZ position")
        point = _points([marker.position], 1)[0]
        annotations.append(replace(marker, position=point, facts=facts(marker.marker_id, marker.facts)))
        focus_min, focus_max = np.minimum(focus_min, point), np.maximum(focus_max, point)

    # A long ray can reach a distant monitor. Preserve the optical view's distinction between focus and Fit all.
    lo, hi = np.minimum(scene.bounds_min, focus_min), np.maximum(scene.bounds_max, focus_max)
    paths = []
    for beam in beams:
        if beam.extensions or not beam.runs or any(role not in MECHANICAL_STYLES for role, _ in beam.runs):
            raise ValueError("only finite MECH_PATH and MECH_CLIP runs may be overlaid")
        if beam.wavelength_nm is not None and not (math.isfinite(beam.wavelength_nm) and beam.wavelength_nm > 0):
            raise ValueError("expected a positive finite wavelength")
        runs = tuple((role, _points(points, 2)) for role, points in beam.runs)
        paths.append(replace(beam, runs=runs, rgb=_colour(beam.rgb), facts=facts(beam.beam_id, beam.facts)))
        for _, points in runs:
            lo, hi = np.minimum(lo, points.min(axis=0)), np.maximum(hi, points.max(axis=0))

    return replace(scene, parts=scene.parts + tuple(hardware), beams=scene.beams + tuple(paths),
                   markers=scene.markers + tuple(annotations), identity={**scene.identity, "mechanical": evidence},
                   focus_min=focus_min, focus_max=focus_max, bounds_min=lo, bounds_max=hi)
