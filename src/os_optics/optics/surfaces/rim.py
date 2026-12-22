"""The opaque flange and outer wall of a finite coaxial face.

At fixed azimuth the flange holds the profile's value at its edge. A surface of revolution on a round blank
therefore has a planar flange. In the general case (a rectangular blank, cylinder or freeform) the held value
can change along the rim. The projected coordinates and their differentials below keep that dependence.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from numpy.typing import NDArray

from ...config import NumericalConfig
from ...math.vectors import dot
from ...scene.model import ApertureG, SurfaceG, WallG
from .. import apertures
from . import freeform as ff
from . import sag as sg
from .conic import cap_height

Array = NDArray[np.float64]


def rotational(s: SurfaceG) -> bool:
    """Whether all azimuths share a radial profile, including A2 expressed as matching XY terms."""
    return not s.cylindrical and ff.radial_quadratic(s) is not None


def varying(s: SurfaceG) -> bool:
    """Is the flange height azimuth-dependent? Such a sag is solved with its held continuation."""
    return (s.profile_edge is not None and s.geometry == "sag"
            and (s.profile_edge.shape != "circle" or not rotational(s)))


def project(edge: ApertureG, a: Array, b: Array) -> tuple[Array, Array, Array, Array, Array]:
    """Map (a,b) to (a,b)/h on the profile, returning the mapped point, h and its gradient.

    h is 1 inside, and the radius divided by the rim radius along the same half-line outside. At a seam use
    the inner face's normal. At the join of two rectangular sectors take the u sector.
    """
    if edge.shape == "circle":
        h = np.maximum(1.0, np.sqrt(a * a + b * b) / edge.p1)
        scale = np.where(h > 1.0, 1.0 / (edge.p1 * edge.p1 * h), 0.0)
        ha, hb = a * scale, b * scale
    else:
        x, y = np.abs(a) / edge.p1, np.abs(b) / edge.p2
        h = np.maximum(1.0, np.maximum(x, y))
        ha = np.where((x > 1.0) & (x >= y), np.sign(a) / edge.p1, 0.0)
        hb = np.where((y > 1.0) & (y > x), np.sign(b) / edge.p2, 0.0)
    return a / h, b / h, h, ha, hb


def normals(s: SurfaceG, a: Array, b: Array) -> Array:
    """Apply the transpose of the projection's Jacobian to the normal's transverse components."""
    assert s.profile_edge is not None
    x, y, h, ha, hb = project(s.profile_edge, a, b)
    n = sg.local_normals(s, x, y)
    u, v = dot(n, s.u_axis), dot(n, s.v_axis)
    radial = x * u + y * v
    normal = ((u - ha * radial)[:, None] * s.u_axis + (v - hb * radial)[:, None] * s.v_axis
              + (h * dot(n, s.normal))[:, None] * s.normal)
    length = np.sqrt(dot(normal, normal))
    outside = (h > 1.0) & (length > 0.0)
    return np.where(outside[:, None], normal / np.where(outside, length, 1.0)[:, None], n)


def _origin(s: SurfaceG) -> Array:
    return s.center if s.geometry == "sphere" else s.origin


def _height(s: SurfaceG, a: Array, b: Array) -> Array:
    """Local axial coordinate of the face at the wall, from its vertex (sphere: its centre)."""
    if s.geometry == "plane":
        return np.zeros_like(a)
    if s.profile_edge is not None:
        a, b, *_ = project(s.profile_edge, a, b)
    if s.geometry == "sphere":
        return cap_height(s.radius, a * a + b * b)
    if s.freeform is not None:
        return ff.sag_at(s, a, b)
    return sg.sag(s, sg.transverse_s(s, a, b))[0]


def constant_height(s: SurfaceG, edge: ApertureG) -> float | None:
    """Axial coordinate in the face frame, cached once when the rim has a single height."""
    if s.geometry == "plane":
        return 0.0
    if edge.shape != "circle" or not rotational(s):
        return None
    return float(_height(s, np.array([edge.p1]), np.array([0.0]))[0])


def wall(s: SurfaceG, face: SurfaceG, edge: ApertureG) -> WallG:
    """An outer wall, with constant rim heights reduced to an axial slab in the owning face's frame."""
    first, second = constant_height(s, edge), constant_height(face, edge)
    limits = None
    if first is not None and second is not None:
        second = float(dot(_origin(face) - _origin(s), s.normal)) + second * float(dot(face.normal, s.normal))
        limits = min(first, second), max(first, second)
    return WallG(face, edge, limits)


def flat_time(s: SurfaceG, support: ApertureG, o: Array, d: Array, cfg: NumericalConfig) -> Array:
    """Plane of a circular flange. The seam belongs to the curved face."""
    edge = s.profile_edge
    assert edge is not None
    height = s.flange_z if s.flange_z is not None else constant_height(s, edge)
    assert height is not None
    rel = o - _origin(s)
    dz = dot(d, s.normal)
    ok = np.abs(dz) > cfg.parallel_dot_tol
    t = (height - dot(rel, s.normal)) / np.where(ok, dz, 1.0)
    ok &= t > cfg.ray_min_advance_mm
    p = rel + np.where(ok, t, 0.0)[:, None] * d
    u, v = dot(p, s.u_axis), dot(p, s.v_axis)
    tol = cfg.aperture_edge_tol_mm
    return np.where(ok & apertures.inside(support, u, v, tol) & ~apertures.inside(edge, u, v, tol), t, np.inf)


def _wall_roots(face: SurfaceG, edge: ApertureG, o: Array, d: Array, cfg: NumericalConfig) -> Iterator[tuple[Array, Array]]:
    """Ray distances and outward normals on the infinite cylinder or rectangular prism of the wider face."""
    rel = o - _origin(face)
    a, b = dot(rel, face.u_axis), dot(rel, face.v_axis)
    da, db = dot(d, face.u_axis), dot(d, face.v_axis)
    if edge.shape == "rectangle":
        for u, du, v, dv, width, height, axis in ((a, da, b, db, edge.p1, edge.p2, face.u_axis),
                                                  (b, db, a, da, edge.p2, edge.p1, face.v_axis)):
            moving = np.abs(du) > cfg.parallel_dot_tol
            for sign in (-1.0, 1.0):
                t = (sign * width - u) / np.where(moving, du, 1.0)
                ok = moving & (np.abs(v + t * dv) <= height + cfg.aperture_edge_tol_mm)
                yield np.where(ok, t, np.inf), sign * axis
        return
    # alpha t^2 + 2 beta t + gamma = 0. Use the transverse cross product for the discriminant.
    alpha, beta = da * da + db * db, a * da + b * db
    gamma = a * a + b * b - edge.p1 * edge.p1
    cross = a * db - b * da
    disc = alpha * (edge.p1 * edge.p1) - cross * cross
    has = (alpha > 0.0) & (disc >= 0.0)
    root = np.sqrt(np.maximum(disc, 0.0))
    q = -(beta + np.where(beta >= 0.0, root, -root))
    with np.errstate(divide="ignore", invalid="ignore"):
        for t in (np.where(has, q / alpha, np.inf), np.where(has & (q != 0.0), gamma / q, np.inf)):
            ts = np.where(np.isfinite(t), t, 0.0)
            normal = (a + ts * da)[:, None] * face.u_axis + (b + ts * db)[:, None] * face.v_axis
            yield t, normal / edge.p1


def _above(s: SurfaceG, point: Array) -> Array:
    rel = point - _origin(s)
    return dot(rel, s.normal) - _height(s, dot(rel, s.u_axis), dot(rel, s.v_axis))


def opaque_hit(s: SurfaceG, support: ApertureG, o: Array, d: Array, nearest: Array,
               cfg: NumericalConfig) -> tuple[Array, Array, NDArray[np.bool_]]:
    """First opaque patch ahead of each face hit. Test both wall roots and keep only the part between the faces."""
    t = nearest.copy()
    normals = np.broadcast_to(s.normal, o.shape).copy()
    if s.profile_edge is not None and s.geometry != "plane" and not varying(s):
        t = np.minimum(t, flat_time(s, support, o, d, cfg))
    on_wall = np.zeros(t.shape, dtype=bool)
    tol = cfg.aperture_edge_tol_mm
    for wall in s.walls:
        face = wall.face
        if wall.axial_limits is not None:
            lo, hi = wall.axial_limits
            z0, dz = dot(o - _origin(s), s.normal), dot(d, s.normal)
        for candidate, normal in _wall_roots(face, wall.edge, o, d, cfg):
            rows = np.flatnonzero((candidate > cfg.ray_min_advance_mm) & (candidate < t))
            if not rows.size:
                continue
            # The seams belong to the end faces. A wall has to be strictly between them.
            if wall.axial_limits is not None:
                z = z0[rows] + candidate[rows] * dz[rows]
                rows = rows[(z > lo + tol) & (z < hi - tol)]
            else:
                p = o[rows] + candidate[rows, None] * d[rows]
                first, second = _above(s, p), _above(face, p) * float(dot(s.normal, face.normal))
                rows = rows[(first * second < 0.0) & (np.abs(first) > tol) & (np.abs(second) > tol)]
            t[rows] = candidate[rows]
            on_wall[rows] = True
            normals[rows] = normal if normal.ndim == 1 else normal[rows]
    return t, normals, on_wall
