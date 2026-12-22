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
    """Intersect the closed annulus, retaining its inner circle as a candidate on the curved face.

    The intersection with the rim plane is independent of the conic branch or sampled residual.
    At the equator either can round to the wrong side, even for a ray exactly through the seam.
    Only the outside of the solid gets the aperture tolerance. Growing the inner radius would
    leave a gap between the real end of the graph and the start of the flange.
    """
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
    r2, inner2 = u * u + v * v, apertures.squared_radius(edge.p1)
    ok &= apertures.inside(support, u, v, tol) & (r2 >= inner2)
    return np.where(ok, t, np.inf)


class _Projection:
    """Project ray starts and directions onto one axis per face.

    When the axes are exactly a signed coordinate direction there is just one nonzero product. Other
    poses retain all three products in index order, subtracting the origin before the dot product.
    """

    def __init__(self, origins: Array, axes: Array, *, radial: bool = False) -> None:
        self._origins, self.axes = origins, axes
        component = int(np.argmax(np.abs(axes[0, 0])))
        self.component = component if (np.count_nonzero(axes) == len(axes)
                                       and np.all(np.abs(axes[:, :, component]) == 1.0)) else None
        # A transverse axis and its reversal give the same squared radius and cylinder roots. A
        # common coordinate through zero can be shared across all rows without copying the rays.
        self._direct = radial and self.component is not None and not np.any(origins[:, :, component])

    def project(self, o: Array, d: Array) -> tuple[Array, Array]:
        k = self.component
        if k is None:
            return dot(o - self._origins, self.axes), dot(d, self.axes)
        if self._direct:
            return o[:, k], d[:, k]
        sign = self.axes[:, :, k]
        return (o[:, k] - self._origins[:, :, k]) * sign, d[:, k] * sign


class RoundFlanges:
    """Time table for the same closed annuli as ``flat_time``. Resolve seam normals on selection."""

    def __init__(self, entries: list[tuple[SurfaceG, ApertureG]]) -> None:
        fronts, backs = [], []
        heights = []
        owners = [s for s, _ in entries]
        for s, support in entries:
            assert s.profile_edge is not None
            height = s.flange_z if s.flange_z is not None else constant_height(s, s.profile_edge)
            assert height is not None
            heights.append(height)
            fronts.append(s.profile_edge.p1)
            backs.append(support.p1)
        self._inner_sq = np.array([apertures.squared_radius(r) for r in fronts])[:, None]
        self._outer = np.array(backs)[:, None]
        self._height = np.array(heights)[:, None]
        self._origins = np.array([_origin(s) for s in owners])[:, None, :]
        self._z = _Projection(self._origins, np.array([s.normal for s in owners])[:, None, :])
        self._u = _Projection(self._origins, np.array([s.u_axis for s in owners])[:, None, :], radial=True)
        self._v = _Projection(self._origins, np.array([s.v_axis for s in owners])[:, None, :], radial=True)

    def times(self, o: Array, d: Array, cfg: NumericalConfig) -> Array:
        z0, dz = self._z.project(o, d)
        ok = np.abs(dz) > cfg.parallel_dot_tol
        t = (self._height - z0) / np.where(ok, dz, 1.0)
        ok &= t > cfg.ray_min_advance_mm
        ts = np.where(ok, t, 0.0)
        if self._u.component is not None and self._v.component is not None:
            a, da = self._u.project(o, d)
            b, db = self._v.project(o, d)
            u, v = a + ts * da, b + ts * db
        else:
            p = o - self._origins + ts[:, :, None] * d
            u, v = dot(p, self._u.axes), dot(p, self._v.axes)
        r2 = u * u + v * v
        outer = self._outer + cfg.aperture_edge_tol_mm
        return np.where(ok & (r2 <= outer * outer) & (r2 >= self._inner_sq), t, np.inf)


class RoundWalls:
    """One finite circular cylinder per owner. The transverse frame belongs to the wider face. The
    axial limits and the axial origin belong to the owner, including when the two normals are opposed.
    """

    def __init__(self, owners: list[SurfaceG]) -> None:
        walls = [s.walls[0] for s in owners]
        centers = np.array([_origin(w.face) for w in walls])[:, None, :]
        self._u = _Projection(centers, np.array([w.face.u_axis for w in walls])[:, None, :], radial=True)
        self._v = _Projection(centers, np.array([w.face.v_axis for w in walls])[:, None, :], radial=True)
        self._z = _Projection(np.array([_origin(s) for s in owners])[:, None, :], np.array([s.normal for s in owners])[:, None, :])
        self._radius_sq = np.array([w.edge.p1 * w.edge.p1 for w in walls])[:, None]
        limits = np.array([w.axial_limits for w in walls], dtype=np.float64)
        self._lo, self._hi = limits[:, :1], limits[:, 1:]

    def times(self, o: Array, d: Array, cfg: NumericalConfig) -> Array:
        a, da = self._u.project(o, d)
        b, db = self._v.project(o, d)
        z0, dz = self._z.project(o, d)
        lo, hi = self._lo + cfg.aperture_edge_tol_mm, self._hi - cfg.aperture_edge_tol_mm
        first, second = _circle_roots(a, b, da, db, self._radius_sq)
        with np.errstate(invalid="ignore"):
            z1, z2 = z0 + first * dz, z0 + second * dz
        valid1 = (first > cfg.ray_min_advance_mm) & (z1 > lo) & (z1 < hi)
        valid2 = (second > cfg.ray_min_advance_mm) & (z2 > lo) & (z2 < hi)
        return np.minimum(np.where(valid1, first, np.inf), np.where(valid2, second, np.inf))


def _circle_roots(a: Array, b: Array, da: Array, db: Array, radius_sq: float | Array) -> tuple[Array, Array]:
    """Both roots on an infinite cylinder, shared by time selection and full intersection."""
    # alpha t^2 + 2 beta t + gamma = 0. Use the transverse cross product for the discriminant.
    alpha, beta = da * da + db * db, a * da + b * db
    gamma = a * a + b * b - radius_sq
    cross = a * db - b * da
    disc = alpha * radius_sq - cross * cross
    has = (alpha > 0.0) & (disc >= 0.0)
    root = np.sqrt(np.maximum(disc, 0.0))
    q = -(beta + np.where(beta >= 0.0, root, -root))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(has, q / alpha, np.inf), np.where(has & (q != 0.0), gamma / q, np.inf)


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
    for t in _circle_roots(a, b, da, db, edge.p1 * edge.p1):
        ts = np.where(np.isfinite(t), t, 0.0)
        normal = (a + ts * da)[:, None] * face.u_axis + (b + ts * db)[:, None] * face.v_axis
        yield t, normal / edge.p1


def _above(s: SurfaceG, point: Array) -> Array:
    rel = point - _origin(s)
    return dot(rel, s.normal) - _height(s, dot(rel, s.u_axis), dot(rel, s.v_axis))


def opaque_hit(s: SurfaceG, support: ApertureG, o: Array, d: Array, nearest: Array,
               cfg: NumericalConfig) -> tuple[Array, Array, NDArray[np.bool_]]:
    """Nearest of the face, closed flange and walls. Resolve inner seams when constructing the full hit."""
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
