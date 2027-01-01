"""Ray / surface intersection and aperture tests (vectorized, NumPy).

Every projection is ``math.vectors.dot`` (separately rounded products summed in index order): an intersection has the
same bits on different platforms (no ``einsum`` / ``matmul``, whose fused multiply-adds differ between builds)."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from ...config import NumericalConfig
from ...math.vectors import dot
from ...scene.model import ApertureG, SurfaceG
from .. import apertures
from . import freeform as ff
from . import rim
from . import sag as sg
from .conic import EQUATOR_ROUNDOFF

Array = NDArray[np.float64]


@dataclass(frozen=True)
class Hits:
    """Per-ray intersection with one surface.

    ``t`` is ``inf`` where the ray does not hit the surface support; ``inside`` says whether the hit point lies
    within the clear aperture. Hits on the mount ring have ``inside=False``; rays beyond the ring miss (``t=inf``).
    """

    t: Array
    point: Array
    normal: Array  # unit, geometric normal (not oriented against the ray)
    inside: NDArray[np.bool_]
    u: Array
    v: Array
    wall: NDArray[np.bool_] | None = None  # true where the opaque side wall was met first

    @property
    def chief_on_wall(self) -> bool:
        return self.wall is not None and bool(self.wall[0])


def aperture_inside(ap: ApertureG, u: Array, v: Array, tol: float) -> NDArray[np.bool_]:
    """Inclusive (within ``tol``) aperture membership for in-surface coordinates ``(u, v)`` (``apertures.inside``)."""
    return apertures.inside(ap, u, v, tol)


def aperture_miss_distance(ap: ApertureG, u: float, v: float) -> float:
    """Distance (mm) from the point ``(u, v)`` to the edge of an aperture (positive outside, negative inside;
    ``apertures.miss_distance``)."""
    return apertures.miss_distance(ap, u, v)


def _dilate(ap: ApertureG, margin: float) -> ApertureG:
    """Outer boundary of the mount: the aperture grown by ``margin`` (``apertures.dilate``; any central obstruction is kept as
    an obstruction hit, holes stay openings)."""
    return apertures.dilate(ap, margin)


def support_of(s: SurfaceG) -> ApertureG:
    """The surface's support: its mount outline when given, else the clear aperture grown by the mount ring."""
    return s.outline if s.outline is not None else _dilate(s.aperture, s.mount_margin)


def intersect(surface: SurfaceG, o: Array, d: Array, cfg: NumericalConfig) -> Hits:
    """Nearest valid intersection (``t > ray_min_advance_mm``) of each ray ``o + t d`` with ``surface``."""
    if surface.geometry == "plane":
        hit = _intersect_plane(surface, o, d, cfg)
    elif surface.geometry == "sag":
        hit = _intersect_sag(surface, o, d, cfg)
    else:
        hit = _intersect_sphere(surface, o, d, cfg)
    return _with_rims(surface, o, d, cfg, hit)


def intersect_candidate(surface: SurfaceG, o: Array, d: Array, cfg: NumericalConfig, *,
                        cap_t: Array | None, rim_t: Array | None) -> Hits:
    """Complete a selected plane or sphere from its unfiltered rows on this same ray leg.

    A sphere's table has already tested both roots against the cap. Reconstruct hits from that winner.
    When the nearest row including the rim matches the face hits, no flange or wall precedes a face.
    Ties belong to the face. Otherwise reconstruct the opaque hit including its exact normal.
    """
    if surface.geometry == "sphere":
        assert cap_t is not None
        hit = _intersect_sphere(surface, o, d, cfg, cap_t)
    else:
        assert surface.geometry == "plane"
        hit = _intersect_plane(surface, o, d, cfg)
    if rim_t is None or np.array_equal(hit.t, rim_t):
        return hit
    return _with_rims(surface, o, d, cfg, hit)


def _with_rims(surface: SurfaceG, o: Array, d: Array, cfg: NumericalConfig, hit: Hits) -> Hits:
    if surface.profile_edge is None and not surface.walls:
        return hit
    # The polished face, held rim and side walls all compete at their actual forward distances.
    t, normal, wall = rim.opaque_hit(surface, support_of(surface), o, d, hit.t, cfg)
    before = t < hit.t
    if not bool(before.any()):
        return hit
    step = np.where(before, t, 0.0)[:, None] * d
    pt = o + step
    origin = surface.center if surface.geometry == "sphere" else surface.origin
    rel = (o - origin) + step  # same projection order as rim.flat_time at the seam
    if surface.walls and wall.any():
        rel[wall] = pt[wall] - origin
    u, v = np.where(before, dot(rel, surface.u_axis), hit.u), np.where(before, dot(rel, surface.v_axis), hit.v)
    inside = hit.inside & ~before
    if surface.profile_edge is not None and surface.geometry != "plane":
        # A contact on the inner circle belongs to the face. At shallow incidence the
        # plane time may round ahead of a root independently reconstructed at the edge.
        radius = surface.profile_edge.p1
        edge2 = radius * radius
        r2 = u * u + v * v
        near = np.abs(r2 - edge2) <= EQUATOR_ROUNDOFF * edge2
        tie = hit.t <= t + EQUATOR_ROUNDOFF * (t + radius + abs(surface.flange_z or 0.0))
        candidates = before & ~wall & (near | tie)
        if candidates.any():
            seam = (r2 == edge2) | (near & (np.abs(dot(d, surface.normal)) < 1.0))
            tie &= np.abs(hit.u * hit.u + hit.v * hit.v - edge2) <= EQUATOR_ROUNDOFF * edge2
            rows = np.flatnonzero(candidates & (seam | tie))
            inside[rows] = aperture_inside(surface.aperture, u[rows], v[rows], cfg.aperture_edge_tol_mm)
            normal[rows] = (rel[rows] / surface.radius if surface.geometry == "sphere"
                            else sg.local_normals(surface, u[rows], v[rows]))
    return Hits(t, np.where(before[:, None], pt, hit.point), np.where(before[:, None], normal, hit.normal),
                inside, u, v, wall)


_SHAPE_CODE = {"none": 0, "circle": 1, "rectangle": 2}
#: Non-batched regions keep the per-plane aperture test, including complex openings.
_OTHER_SHAPE = 3
_RECTANGULAR_HOLE = 4
_POLYGON = 5


def _support_code(ap: ApertureG) -> int:
    opening = len(ap.holes) == 1 and ap.holes[0].shape == apertures.RECTANGLE
    if ap.shape == apertures.POLYGON and (not ap.holes or opening) and apertures.PolygonColumns.supports(ap):
        return _POLYGON
    if not ap.holes:
        return _SHAPE_CODE.get(ap.shape, _OTHER_SHAPE)
    if ap.shape == apertures.RECTANGLE and opening:
        return _RECTANGULAR_HOLE
    return _OTHER_SHAPE


class RimBatch:
    """Compare candidate distances without constructing points and normals for every unselected face.

    Ordinary round walls have two constant axial limits. Their roots form a (walls, rays) table. Keep the
    full intersection for varying heights, prisms and shared owners with multiple walls.
    """

    def __init__(self, surfaces: list[SurfaceG]) -> None:
        self._other: list[tuple[int, SurfaceG]] = []
        rows, flange_rows, flanges = [], [], []
        checked_radii = []
        for i, s in enumerate(surfaces):
            if s.profile_edge is None and not s.walls:
                continue
            if (len(s.walls) > 1 or any(w.edge.shape != "circle" or w.axial_limits is None for w in s.walls)
                    or (s.geometry == "plane" and not _direct_plane_frame(s))):
                self._other.append((i, s))
                continue
            if s.geometry == "sphere" and s.profile_edge is not None:
                support = support_of(s)
                if any(a.shape != "circle" or a.holes or a.offset_u or a.offset_v or a.obstruction
                       for a in (s.profile_edge, support)):
                    self._other.append((i, s))
                    continue
                flange_rows.append(i)
                flanges.append((s, support))
                checked_radii.extend((s.profile_edge.p1, support.p1))
            elif s.geometry == "plane":
                checked_radii.extend(a.p1 for a in (s.aperture, support_of(s)) if a.shape in ("circle", "d_shape"))
            if s.walls:
                rows.append(i)
        self._largest_radius = max(checked_radii, default=None)
        self._flange_rows = np.asarray(flange_rows, dtype=np.int64)
        self._flanges = rim.RoundFlanges(flanges) if flanges else None
        self._rows = np.asarray(rows, dtype=np.int64)
        self._walls = rim.RoundWalls([surfaces[i] for i in rows]) if rows else None

    def apply(self, times: Array, o: Array, d: Array, cfg: NumericalConfig) -> Array:
        if self._largest_radius is not None:
            # Like apertures.inside, reject an overflowing square instead of accepting an infinite disc.
            apertures.squared_radius(self._largest_radius + cfg.aperture_edge_tol_mm)
        if self._walls is not None:
            times[self._rows] = np.minimum(times[self._rows], self._walls.times(o, d, cfg))
        if self._flanges is not None:
            times[self._flange_rows] = np.minimum(times[self._flange_rows], self._flanges.times(o, d, cfg))
        for i, s in self._other:
            times[i] = intersect(s, o, d, cfg).t
        return times


def _direct_plane_frame(s: SurfaceG) -> bool:
    """Restrict the round-wall shortcut to unobstructed, signed coordinate frames at the transverse origin.

    PlaneBatch matches the face projection in every frame. Keep the complete rim intersection for
    other frames and for central obstructions, independently of the plane support test.
    """
    support = support_of(s)
    return (support.obstruction == 0.0 and all(np.count_nonzero(axis) == 1 and np.max(np.abs(axis)) == 1.0
            and dot(s.origin, axis) == 0.0 for axis in (s.u_axis, s.v_axis)))


# A nearly parallel, unbounded observation has no aperture to reject a spurious far crossing.
# Resolve the excess over parallel_dot_tol against the rounding of two rotated unit vectors.
OBSERVATION_PARALLEL_ROUNDOFF = 8.0 * 2.0**-52


def plane_parallel_roundoff(s: SurfaceG) -> float:
    if s.interaction.kind == "observe":
        active = s.interaction.active_aperture
        if active is None or active.shape == "none":
            return OBSERVATION_PARALLEL_ROUNDOFF
    return 0.0


class PlaneBatch:
    """All plane surfaces of a scene stacked into arrays: ray parameters for every (plane, ray) pair in one vectorized pass.

    Applies exactly the same support rule as ``_intersect_plane`` (clear aperture dilated by the mount ring); the tracer uses the
    resulting times only to choose the next surface and then evaluates the chosen surface with ``intersect``."""

    def __init__(self, surfaces: list[SurfaceG], *, separate_rims: bool = False) -> None:
        self._rims = None if separate_rims else RimBatch(surfaces)
        self.origin = np.array([s.origin for s in surfaces], dtype=np.float64).reshape(-1, 3)
        self.normal = np.array([s.normal for s in surfaces], dtype=np.float64).reshape(-1, 3)
        self.u_axis = np.array([s.u_axis for s in surfaces], dtype=np.float64).reshape(-1, 3)
        self.v_axis = np.array([s.v_axis for s in surfaces], dtype=np.float64).reshape(-1, 3)
        self.origin_u = dot(self.origin, self.u_axis)
        self.origin_v = dot(self.origin, self.v_axis)
        outer = [support_of(s) for s in surfaces]
        self._outer = outer
        self.shape = np.array([_support_code(a) for a in outer], dtype=np.int64)
        self.p1 = np.array([a.p1 for a in outer], dtype=np.float64)
        self.p2 = np.array([a.p2 for a in outer], dtype=np.float64)
        self.off_u = np.array([a.offset_u for a in outer], dtype=np.float64)
        self.off_v = np.array([a.offset_v for a in outer], dtype=np.float64)
        # (P, N) layout: every plane quantity as a contiguous (P, 1) column, so each product runs along the rays
        self._origin_cols = _columns(self.origin)
        self._normal_cols = _columns(self.normal)
        self._parallel_roundoff = np.array([plane_parallel_roundoff(s) for s in surfaces], dtype=np.float64)[:, None]
        # the bounded supports, by shape: their in-plane coordinates are needed (an unbounded plane's support is everything)
        self._groups = [_SupportGroup(self, rows, code) for code in (1, 2, _OTHER_SHAPE, _RECTANGULAR_HOLE)
                        if (rows := np.flatnonzero(self.shape == code)).size]
        # Group once, so differently clipped boundaries need neither padding nor an edge loop per plane.
        polygons: dict[tuple[int, bool], list[int]] = {}
        for i in np.flatnonzero(self.shape == _POLYGON).tolist():
            polygons.setdefault((len(outer[i].vertices), bool(outer[i].holes)), []).append(i)
        self._groups.extend(_SupportGroup(self, np.asarray(ids, dtype=np.int64), _POLYGON)
                            for ids in polygons.values())
        self._direction_key: tuple | None = None
        self._direction_terms: tuple[Array, list[Array]] | None = None

    def times(self, o: Array, d: Array, cfg: NumericalConfig) -> Array:
        """Include flanges and side walls unless the caller batches them across both face types."""
        times = self._face_times(o, d, cfg)
        return times if self._rims is None else self._rims.apply(times, o, d, cfg)

    def _face_times(self, o: Array, d: Array, cfg: NumericalConfig) -> Array:
        """``(P, N)`` ray parameters, ``inf`` where the ray misses the plane's support.

        Match ``_intersect_plane`` in both the ray parameter and the order of operations for
        the aperture coordinates. First construct the point, then subtract the plane origin
        and project. Moving the dot products ahead of the point construction changes which
        side of an aperture edge a ray lands on. Reuse d and d.n for unchanged directions."""
        o_cols = [np.ascontiguousarray(o[:, k]) for k in range(3)]  # (N,): broadcast against the (P, 1) plane columns
        key = (d.shape, d.dtype.str, d.tobytes())
        if key != self._direction_key or self._direction_terms is None:
            # A single-row slice can already be contiguous yet still alias the caller's ray packet.
            d_cols = [d[:, k].copy() for k in range(3)]
            self._direction_terms = (_column_dot(d_cols, self._normal_cols), d_cols)
            self._direction_key = key
        denom, d_cols = self._direction_terms
        n0, n1, n2 = self._normal_cols
        c0, c1, c2 = self._origin_cols
        numer = (c0 - o_cols[0]) * n0  # (origin - o) . n, as _intersect_plane
        numer += (c1 - o_cols[1]) * n1
        numer += (c2 - o_cols[2]) * n2
        ok = np.abs(denom) > cfg.parallel_dot_tol + self._parallel_roundoff
        t = np.where(ok, numer / np.where(ok, denom, 1.0), np.inf)
        valid = ok & (t > cfg.ray_min_advance_mm)
        t = np.where(valid, t, np.inf)
        if not self._groups:
            return t
        ts = np.where(valid, t, 0.0)
        tol = cfg.aperture_edge_tol_mm
        for group in self._groups:
            rows = group.rows
            whole = rows.size == t.shape[0]
            ts_g = ts if whole else ts[rows]
            u, v = group.coordinates(o_cols, d_cols, ts_g)
            if group.code >= _OTHER_SHAPE:  # (u, v) in each plane's frame: the regions answer about their own offsets
                if group.code in (_RECTANGULAR_HOLE, _POLYGON):
                    support = group.bounded_support(self._outer, u, v, tol)
                else:
                    support = np.stack([apertures.inside(self._outer[int(row)], u[k], v[k], tol) for k, row in enumerate(rows)])
                if whole:
                    return np.where(valid & support, t, np.inf)
                t[rows] = np.where(valid[rows] & support, t[rows], np.inf)
                continue
            u -= group.off_u
            v -= group.off_v
            if group.code == 1:
                support = (u * u + v * v) <= (group.p1 + tol) ** 2
            else:
                support = (np.abs(u) <= group.p1 + tol) & (np.abs(v) <= group.p2 + tol)
            if whole:
                return np.where(valid & support, t, np.inf)
            t[rows] = np.where(valid[rows] & support, t[rows], np.inf)
        return t


def _columns(rows: Array) -> list[Array]:
    """The three components of ``(P, 3)`` rows as contiguous ``(P, 1)`` columns."""
    return [np.ascontiguousarray(rows[:, k])[:, None] for k in range(3)]


def _column_dot(ray_cols: list[Array], plane_cols: list[Array]) -> Array:
    """``(P, N)`` dot products of N ray vectors (3 columns ``(N,)``) with P plane vectors (3 columns ``(P, 1)``): the
    index-order sum of separately rounded products, as ``math.vectors.dot``."""
    total = ray_cols[0] * plane_cols[0]
    total += ray_cols[1] * plane_cols[1]
    total += ray_cols[2] * plane_cols[2]
    return total


class _SupportGroup:
    """The planes of a ``PlaneBatch`` that use one support test, as ``(P', 1)`` columns."""

    def __init__(self, batch: PlaneBatch, rows: NDArray[np.int64], code: int) -> None:
        self.rows, self.code = rows, code
        self.u_cols = _columns(batch.u_axis[rows])
        self.v_cols = _columns(batch.v_axis[rows])
        self.origin_cols = _columns(batch.origin[rows])
        self.off_u = batch.off_u[rows][:, None]
        self.off_v = batch.off_v[rows][:, None]
        self.p1 = batch.p1[rows][:, None]
        self.p2 = batch.p2[rows][:, None]
        self._rectangle_limits: tuple[float, Array] | None = None
        self._polygons = (apertures.PolygonColumns([batch._outer[int(i)] for i in rows])
                          if code == _POLYGON else None)

    def coordinates(self, o: list[Array], d: list[Array], t: Array) -> tuple[Array, Array]:
        """Project (o + t*d) - origin in index order, keeping one spatial component at a time."""
        x = (o[0] + t * d[0]) - self.origin_cols[0]
        u, v = x * self.u_cols[0], x * self.v_cols[0]
        for i in (1, 2):
            x = (o[i] + t * d[i]) - self.origin_cols[i]
            u += x * self.u_cols[i]
            v += x * self.v_cols[i]
        return u, v

    def bounded_support(self, outer: list[ApertureG], u: Array, v: Array, tol: float) -> NDArray[np.bool_]:
        """Test a rectangle or polygon with at most one rectangular opening. Consumes the projection arrays.

        Holes are in the plane frame, independent of the outer rectangle's offset. Use the same strict
        intervals as ``apertures.inside``, retaining only the last tolerance for this batch of fixed planes.
        """
        if self._polygons is not None and not outer[int(self.rows[0])].holes:
            return self._polygons.inside(u - self.off_u, v - self.off_v, tol)
        cached = self._rectangle_limits
        if cached is None or cached[0] != tol:
            bounds = np.empty((6, self.rows.size, 1), dtype=np.float64)
            for k, row in enumerate(self.rows):
                ap = outer[int(row)]
                # Keep the per-plane scalar additions, including their behaviour on overflow.
                bounds[0, k, 0], bounds[1, k, 0] = ap.p1 + tol, ap.p2 + tol
                bounds[2:, k, 0] = apertures.rectangular_hole_bounds(ap.holes[0], tol)
            self._rectangle_limits = cached = (tol, bounds)
        half_width, half_height, x0, x1, y0, y1 = cached[1]
        support = ~((u > x0) & (u < x1) & (v > y0) & (v < y1))
        u -= self.off_u
        v -= self.off_v
        if self._polygons is not None:
            return support & self._polygons.inside(u, v, tol)
        np.abs(u, out=u)
        np.abs(v, out=v)
        support &= u <= half_width
        support &= v <= half_height
        return support


class SphereBatch:
    """All spherical surfaces of a scene stacked into arrays: the ray parameter of every (sphere, ray) pair in one vectorized
    pass.

    Applies exactly the rule of ``_intersect_sphere`` (the nearer of the two roots that lies on the cap within the clear
    aperture grown by the mount ring); the tracer uses the resulting times only to choose the next surface and then
    evaluates the chosen surface with ``intersect``."""

    def __init__(self, surfaces: list[SurfaceG], *, separate_rims: bool = False) -> None:
        self._rims = None if separate_rims else RimBatch(surfaces)
        self.center = np.array([s.center for s in surfaces], dtype=np.float64).reshape(-1, 3)
        self.cap_axis = np.array([s.cap_axis for s in surfaces], dtype=np.float64).reshape(-1, 3)
        # (S, N) layout: every sphere quantity as a contiguous (S, 1) column, so each product runs along the rays
        self._center_cols = _columns(self.center)
        self._axis_cols = _columns(self.cap_axis)
        self._radius_sq = np.array([s.radius * s.radius for s in surfaces], dtype=np.float64)[:, None]
        # The curved cap ends at the profile edge. Its held flange is tested at its own axial height.
        self._ring = np.array([s.profile_edge.p1 if s.profile_edge is not None else s.aperture_radius + s.mount_margin
                               for s in surfaces], dtype=np.float64)[:, None]
        self._trimmed = np.array([s.profile_edge is not None for s in surfaces], dtype=bool)[:, None]
        self._trim_error = self._trimmed * self._ring * EQUATOR_ROUNDOFF if self._trimmed.any() else None

    def times(self, o: Array, d: Array, cfg: NumericalConfig) -> Array:
        """Include flanges and side walls unless the caller batches them across both face types."""
        times = self._face_times(o, d, cfg)
        return times if self._rims is None else self._rims.apply(times, o, d, cfg)

    def _face_times(self, o: Array, d: Array, cfg: NumericalConfig) -> Array:
        """``(S, N)`` ray parameters, ``inf`` where the ray misses the sphere's cap or its support.

        Every entry is computed with the operations, in the order, of ``_intersect_sphere``: ``b = d . (o - c)`` and
        ``(o - c) . (o - c) - R R`` as index-order sums of separately rounded products, the cancellation-free roots
        ``q = -(b + sign(b) sqrt(b b - cc))`` and ``cc / q``, and for each root the hit point ``o + t d``, its axial
        coordinate on the cap axis and its distance from that axis, the first root tried first."""
        o0, o1, o2 = (np.ascontiguousarray(o[:, k]) for k in range(3))  # (N,): broadcast against the (S, 1) sphere columns
        d0, d1, d2 = (np.ascontiguousarray(d[:, k]) for k in range(3))
        c0, c1, c2 = self._center_cols
        a0, a1, a2 = self._axis_cols
        oc0, oc1, oc2 = o0 - c0, o1 - c1, o2 - c2
        b = d0 * oc0  # d . (o - c), as math.vectors.dot
        b += d1 * oc1
        b += d2 * oc2
        cc = oc0 * oc0
        cc += oc1 * oc1
        cc += oc2 * oc2
        cc -= self._radius_sq
        disc = b * b - cc
        has = disc >= 0.0
        sq = np.sqrt(np.where(has, disc, 0.0))
        q = -(b + np.where(b >= 0.0, sq, -sq))
        nonzero = q != 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            roots = (np.where(has, q, np.inf), np.where(has & nonzero, cc / np.where(nonzero, q, 1.0), np.inf))
        reach = self._ring + cfg.aperture_edge_tol_mm
        axial_min = 0.0
        if self._trim_error is not None:
            np.copyto(reach, self._ring, where=self._trimmed)
            reach, axial_min = _cap_limits(reach, self._trim_error, d0 * a0 + d1 * a1 + d2 * a2)
        best: Array | None = None
        for t in roots:
            t = np.where(np.isfinite(t) & (t > cfg.ray_min_advance_mm), t, np.inf)
            finite = np.isfinite(t)
            ts = np.where(finite, t, 0.0)
            r0, r1, r2 = (o0 + ts * d0) - c0, (o1 + ts * d1) - c1, (o2 + ts * d2) - c2  # the hit point from the centre
            axial = r0 * a0
            axial += r1 * a1
            axial += r2 * a2
            x0, x1, x2 = r0 - axial * a0, r1 - axial * a1, r2 - axial * a2
            rho_sq = x0 * x0
            rho_sq += x1 * x1
            rho_sq += x2 * x2
            valid = finite & (axial >= axial_min) & (np.sqrt(rho_sq) <= reach)
            best = np.where(valid, t, np.inf) if best is None else np.where(valid & (t < best), t, best)
        assert best is not None
        return best


def _intersect_plane(s: SurfaceG, o: Array, d: Array, cfg: NumericalConfig) -> Hits:
    n = s.normal
    denom = dot(d, n)
    numer = dot(s.origin - o, n)
    ok = np.abs(denom) > cfg.parallel_dot_tol + plane_parallel_roundoff(s)
    safe = np.where(ok, denom, 1.0)
    t = np.where(ok, numer / safe, np.inf)
    valid = ok & (t > cfg.ray_min_advance_mm)
    t = np.where(valid, t, np.inf)
    point = o + np.where(valid, t, 0.0)[:, None] * d
    rel = point - s.origin
    u, v = dot(rel, s.u_axis), dot(rel, s.v_axis)
    inside = aperture_inside(s.aperture, u, v, cfg.aperture_edge_tol_mm)
    if apertures.bounded(s.aperture):
        # support = clear aperture dilated by the mount ring; rays beyond it miss the element and pass by
        support = aperture_inside(support_of(s), u, v, cfg.aperture_edge_tol_mm)
        valid &= support
        t = np.where(valid, t, np.inf)
        inside = np.where(valid, inside, True)
    normals = np.broadcast_to(n, o.shape).copy()
    return Hits(t, point, normals, inside, u, v)


def _sphere_roots(s: SurfaceG, o: Array, d: Array) -> tuple[Array, Array]:
    oc = o - s.center
    b = dot(d, oc)
    cc = dot(oc, oc) - s.radius * s.radius
    disc = b * b - cc
    has = disc >= 0.0
    sq = np.sqrt(np.where(has, disc, 0.0))
    # cancellation-free roots: q = -(b + sign(b) sq); t1 = q, t2 = cc / q
    q = -(b + np.where(b >= 0.0, sq, -sq))
    with np.errstate(divide="ignore", invalid="ignore"):
        t_a = np.where(has, q, np.inf)
        t_b = np.where(has & (q != 0.0), cc / np.where(q != 0.0, q, 1.0), np.inf)
    return t_a, t_b


def _cap_limits(reach: float | Array, error: float | Array, dz: Array) -> tuple[Array, Array]:
    """Reconstructing a cap root can round its radius past the trim or its height past the equator.
    Only a moving coordinate incurs this error. A parallel ray one float above the cap still misses.
    """
    return np.where(np.abs(dz) < 1.0, reach + error, reach), np.where(dz != 0.0, -error, 0.0)


def _intersect_sphere(s: SurfaceG, o: Array, d: Array, cfg: NumericalConfig, cap_t: Array | None = None) -> Hits:
    best_t = np.full(o.shape[0], np.inf)
    best_pt = np.zeros_like(o)
    best_in = np.ones(o.shape[0], dtype=bool)
    best_u = np.zeros(o.shape[0])
    best_v = np.zeros(o.shape[0])
    reach = (s.profile_edge.p1 if s.profile_edge is not None
             else s.aperture_radius + s.mount_margin + cfg.aperture_edge_tol_mm)
    axial_min = 0.0
    if s.profile_edge is not None:
        reach, axial_min = _cap_limits(reach, reach * EQUATOR_ROUNDOFF, dot(d, s.cap_axis))
    roots = _sphere_roots(s, o, d) if cap_t is None else (cap_t,)
    for t in roots:
        t = np.where(np.isfinite(t) & (t > cfg.ray_min_advance_mm), t, np.inf)
        pt = o + np.where(np.isfinite(t), t, 0.0)[:, None] * d
        rel = pt - s.center
        axial = dot(rel, s.cap_axis)
        on_cap = axial >= axial_min
        trans = rel - axial[:, None] * s.cap_axis
        rho = np.sqrt(dot(trans, trans))
        inside = rho <= s.aperture_radius + cfg.aperture_edge_tol_mm
        valid = np.isfinite(t) & on_cap & (rho <= reach)
        better = valid & (t < best_t)
        best_t = np.where(better, t, best_t)
        best_pt = np.where(better[:, None], pt, best_pt)
        best_in = np.where(better, inside, best_in)
        best_u = np.where(better, dot(rel, s.u_axis), best_u)
        best_v = np.where(better, dot(rel, s.v_axis), best_v)
    rel = best_pt - s.center
    # A ray that misses the cap keeps best_pt at the origin, so (best_pt - center) / R would be an arbitrary non-unit
    # vector; such a row gets the cap axis instead: a finite unit normal (its t is inf, so it is never used for physics).
    hit = np.isfinite(best_t)
    nrm = np.where(hit[:, None], rel / s.radius, s.cap_axis)
    return Hits(best_t, best_pt, nrm, best_in, best_u, best_v)


def _equatorial_trim(s: SurfaceG) -> bool:
    if s.profile_edge is None or s.flange_z is None:
        return False
    r2 = s.profile_edge.p1 * s.profile_edge.p1
    return abs(1.0 - (1.0 + s.conic) * s.curvature * s.curvature * r2) <= EQUATOR_ROUNDOFF


def _on_profile(s: SurfaceG, support: ApertureG, u: Array, v: Array, dz: Array, tol: float) -> NDArray[np.bool_]:
    """An explicit circular trim ends the graph exactly. Extending it could beat a real flange hit."""
    if s.profile_edge is not None and not rim.varying(s):
        r2 = apertures.squared_radius(s.profile_edge.p1)
        r2 = np.where(np.abs(dz) < 1.0, r2 * (1.0 + EQUATOR_ROUNDOFF), r2)
        on_face = u * u + v * v <= r2
        if support.holes:
            on_face &= aperture_inside(support, u, v, tol)
        return on_face
    return aperture_inside(support, u, v, tol)


def _intersect_sag(s: SurfaceG, o: Array, d: Array, cfg: NumericalConfig) -> Hits:
    """Nearest valid intersection with a conic / even-asphere sag surface (``sag.py``).

    The rays are expressed in the surface frame from their point of closest approach to the vertex (small local
    coordinates: no cancellation from a distant ray origin), ``r = p + tau d``. A conic-only profile is solved in closed
    form (the quadric roots on the vertex branch, nearest admissible first). With even-asphere, axicon or two-variable
    terms, ``F(tau) = z(tau) - sag(s(tau))`` (``sag(a(tau), b(tau))``) is sampled at ``sag_bracket_samples`` points across the
    ray's crossing of the support's bounding box, and the sign changes, nearest first, are refined by Newton steps kept
    inside the bracket (bisection otherwise) until one lies inside the support. Hits outside the support (clear aperture
    dilated by the mount ring, measured on the transverse coordinates ``(a, b)``) or outside the profile's domain are misses
    (``t = inf``). Radial polynomials use curvature bounds to split intervals that can hold multiple roots.
    Freeforms, axicons and azimuth-dependent rims use residual turns (``_split_grazing_roots``).
    With solver statistics enabled a ray whose bracket does not converge is counted (``SolverStats``) and reported
    (``SAG_INTERSECTION_NOT_CONVERGED``), not taken for a real miss."""
    shift, (a0, b0, z0), (da, db, dz), tau_min, support = _sag_frame(s, o, d, cfg)
    tol = cfg.aperture_edge_tol_mm
    if s.freeform is not None or s.coefficients or s.odd_coefficients or s.linear != 0.0 or rim.varying(s):
        tau = _sag_polynomial_root(s, (a0, b0, z0), (da, db, dz), tau_min, support, cfg)
    else:
        tau = np.full(o.shape[0], np.inf)
        equator = _equatorial_trim(s)
        for root in sg.conic_roots(s, a0, b0, z0, da, db, dz):
            finite = np.isfinite(root)
            rs = np.where(finite, root, 0.0)
            z = z0 + rs * dz
            branch = sg.on_conic_branch(s, z)
            if equator:
                assert s.flange_z is not None
                branch |= (dz != 0.0) & (np.abs(z - s.flange_z) <= EQUATOR_ROUNDOFF * abs(s.flange_z))
            ok = (finite & (root > tau_min) & branch
                  & _on_profile(s, support, a0 + rs * da, b0 + rs * db, dz, tol))
            tau = np.where(ok & (root < tau), root, tau)
    hit = np.isfinite(tau)
    ts = np.where(hit, tau, 0.0)
    t = np.where(hit, shift + ts, np.inf)
    a = np.where(hit, a0 + ts * da, 0.0)
    b = np.where(hit, b0 + ts * db, 0.0)
    point = o + np.where(hit, t, 0.0)[:, None] * d
    inside = np.where(hit, aperture_inside(s.aperture, a, b, tol), True)
    # a miss keeps a finite unit normal (the axis), never used for physics
    local_normals = rim.normals if rim.varying(s) else sg.local_normals
    normals = np.where(hit[:, None], local_normals(s, a, b), s.normal)
    return Hits(t, point, normals, inside, a, b)


def _sag_frame(s: SurfaceG, o: Array, d: Array, cfg: NumericalConfig) -> tuple[Array, tuple[Array, Array, Array],
                                                                             tuple[Array, Array, Array], Array, ApertureG]:
    """The rays in a sag surface's frame (``_intersect_sag``): ``shift`` (each ray's parameter at its closest approach to the
    vertex), the local point ``p = (a0, b0, z0)`` there and direction ``(da, db, dz)``, the least admissible local parameter
    ``tau_min`` (``t > ray_min_advance_mm``) and the support."""
    rel = o - s.origin
    shift = -dot(rel, d)
    p = rel + shift[:, None] * d
    a0, b0, z0 = dot(p, s.u_axis), dot(p, s.v_axis), dot(p, s.normal)
    da, db, dz = dot(d, s.u_axis), dot(d, s.v_axis), dot(d, s.normal)
    support = support_of(s)
    if s.profile_edge is not None and not rim.varying(s):
        # Circular rotational profiles have a separate, exactly planar flange. Keep through holes on the face.
        support = replace(s.profile_edge, holes=s.aperture.holes)
    tau_min = cfg.ray_min_advance_mm - shift
    return shift, (a0, b0, z0), (da, db, dz), tau_min, support


def _sag_window(s: SurfaceG, p: tuple[Array, Array, Array], d: tuple[Array, Array, Array], tau_min: Array,
                support: ApertureG, cfg: NumericalConfig) -> tuple[Array, Array, NDArray[np.bool_]]:
    """``(start, leave, has)``: per ray, the local parameter window ``_sag_polynomial_root`` searches -- the ray's crossing
    of the support's bounding box (transverse bounds widened by ``aperture_edge_tol_mm``, the sag's range over it,
    ``sag.sag_bounds``, likewise) from ``tau_min`` on, clipped to the real domain and any circular profile trim,
    and whether it is a non-empty finite one."""
    a0, b0, z0 = p
    da, db, dz = d
    tol = cfg.aperture_edge_tol_mm
    u_lo, u_hi, v_lo, v_hi = apertures.bounds(support)
    a_lo, a_hi = u_lo - tol, u_hi + tol
    b_lo, b_hi = v_lo - tol, v_hi + tol
    a_far, b_far = max(abs(a_lo), abs(a_hi)), max(abs(b_lo), abs(b_hi))
    reach = a_far if s.cylindrical else float(np.sqrt(a_far * a_far + b_far * b_far))
    limit = sg.domain_radius(s)
    if s.profile_edge is not None and s.flange_z is not None:
        # Include the actual circular trim as a sample. A root found by extrapolating
        # across it can round outside even though the ray passes through the join.
        limit = min(limit, s.profile_edge.p1)
    clipped = (s.freeform is None or s.freeform.form.additive) and not rim.varying(s) and reach >= limit
    z_lo, z_hi = sg.sag_bounds(s, reach if s.profile_edge is None else apertures.reach(s.profile_edge) + 2.0 * tol)
    enter, leave = np.full(a0.shape, -np.inf), np.full(a0.shape, np.inf)
    for x0, dx, lo, hi in ((a0, da, a_lo, a_hi), (b0, db, b_lo, b_hi), (z0, dz, z_lo - tol, z_hi + tol)):
        e, lv = _slab(x0, dx, lo, hi)
        enter, leave = np.maximum(enter, e), np.minimum(leave, lv)
    # The box can reach outside the conic domain. There a NaN sample cannot bracket a crossing close to
    # the equator. Include the actual domain endpoints before sampling, in either direction along the ray.
    if clipped:
        if s.cylindrical:
            e, lv = _slab(a0, da, -limit, limit)
        else:
            speed2 = da * da + db * db
            moving = speed2 > 0.0
            inner = a0 * da + b0 * db
            disc = speed2 * (limit * limit) - (a0 * db - b0 * da) ** 2
            root = np.sqrt(np.maximum(disc, 0.0))
            divisor = np.where(moving, speed2, 1.0)
            e = np.where(moving, (-inner - root) / divisor, -np.inf)
            lv = np.where(moving, (-inner + root) / divisor, np.inf)
        enter, leave = np.maximum(enter, e), np.minimum(leave, lv)
    start = np.maximum(enter, tau_min)
    has = np.isfinite(start) & np.isfinite(leave) & (start < leave)
    return start, leave, has


def sag_entry_times(s: SurfaceG, o: Array, d: Array, cfg: NumericalConfig) -> Array:
    """Per ray, a lower bound of ``intersect(s, o, d, cfg).t`` for a sag surface solved by sampling -- even-asphere or
    axicon terms, not a two-variable shape (``s.geometry == "sag"``, ``s.freeform is None`` and ``s.coefficients or
    s.linear != 0.0``): the ray's entry ``shift + start`` into the window ``_sag_polynomial_root`` searches
    (``_sag_window``), or ``inf`` where that window is empty. For finite profiles we take the minimum of this bound
    and any flange (including its seam) or wall intersections, including ones outside the window. The tracer uses the result
    to leave a surface no ray can meet first uncomputed (``Tracer._other_times``).

    Why it bounds the sampled face from below, for every row, bit for bit (``t`` below excludes opaque patches):

    * Both see the same window: ``_intersect_sag`` and this function form it with the same ``_sag_frame`` and
      ``_sag_window`` from the same ``o``, ``d`` and ``cfg``, so ``shift``, ``start`` and ``has`` have the same bits.
    * Where ``has`` is False (an empty window; a ray that misses the support's box; a non-finite row -- a retired ray's
      ``inf`` or NaN position or direction makes ``start`` or ``leave`` non-finite), ``_sag_polynomial_root`` marks no sign
      change in the row (``change`` requires ``has``), so its root is ``inf`` and ``t`` is ``inf``: the bound ``inf`` is
      exact there.
    * Where ``has`` is True, every root ``_sag_polynomial_root`` returns lies in ``[start, leave]``: its samples are
      ``start + span * frac`` with ``span = fl(leave - start) >= 0`` and ``frac >= 0``, so each is ``>= start``
      (rounding to nearest is monotone and ``start`` is a float, so ``fl(start + x) >= start`` for ``x >= 0``); where
      ``span`` overflows, the NaN or infinite samples have no finite ``F`` and so end no bracket.
      ``_refine_sag_root`` starts at a bracket end or at the secant clipped into the bracket (``np.clip``; a NaN secant
      is replaced by a midpoint on the first step and is never returned, as only ``done`` rows are) and every later
      ``tau`` is the previous one (an exact zero), a Newton step strictly above the current lower end ``lo`` or the
      midpoint ``0.5 * (lo + hi)``; ``lo`` and ``hi`` are the bracket's ends or earlier finite ``tau``. By induction all
      are ``>= start``: the midpoint of two such values is ``>= fl(0.5 * fl(start + start)) = start`` (both roundings
      monotone, ``start + start`` and its half exact), or, where ``start + start`` overflows to ``-inf``, any finite
      midpoint is above ``start`` and an infinite one is never accepted. Only a finite root above ``tau_min`` inside
      the support is accepted (a hole of the aperture is not part of the support); a rejected one only moves the search
      to a later bracket of the same window. So the root is ``>= start``, or ``inf``.
    * ``t = shift + tau``, and ``x -> fl(shift + x)`` is non-decreasing, so ``t >= fl(shift + start)``, this bound. With
      ``shift`` infinite both are that same infinity (``tau`` is finite); a NaN ``shift`` makes ``start`` NaN, so
      ``has`` is False. Where the result could be NaN no other way arises: a caller that tests ``bound > x`` reads a NaN
      bound as no evidence.

    Rays that start inside the window (on or just behind the surface, inside a lens) get ``start = tau_min``, the bound
    ``fl(shift + tau_min)``, about ``ray_min_advance_mm``: as low as any admissible ``t``. Nothing here assumes the ray
    meets the surface ahead, in front or within the clear aperture."""
    shift, p, d_local, tau_min, support = _sag_frame(s, o, d, cfg)
    start, _leave, has = _sag_window(s, p, d_local, tau_min, support, cfg)
    bound = np.where(has, shift + start, np.inf)
    if s.profile_edge is not None or s.walls:
        # An opaque patch can start before the face's window. The minimum is still a lower bound.
        return rim.opaque_hit(s, support_of(s), o, d, bound, cfg)[0]
    return bound


def _slab(x0: Array, dx: Array, lo: float, hi: float) -> tuple[Array, Array]:
    """Ray-parameter interval in which ``x0 + tau dx`` lies in ``[lo, hi]`` (empty: ``enter > leave``)."""
    moving = dx != 0.0
    step = np.where(moving, dx, 1.0)
    t1, t2 = (lo - x0) / step, (hi - x0) / step
    within = (x0 >= lo) & (x0 <= hi)
    enter = np.where(moving, np.minimum(t1, t2), np.where(within, -np.inf, np.inf))
    leave = np.where(moving, np.maximum(t1, t2), np.where(within, np.inf, -np.inf))
    return enter, leave


def _sag_residual(s: SurfaceG, a: Array, b: Array, z: Array) -> Array:
    """``F = z - sag(s(a, b))`` (NaN outside the profile's domain)."""
    if rim.varying(s):
        assert s.profile_edge is not None
        a, b, *_ = rim.project(s.profile_edge, a, b)
    if s.freeform is not None:
        return z - ff.sag_at(s, a, b)
    zs, _ = sg.sag(s, sg.transverse_s(s, a, b))
    return z - zs


def _residual_slope(s: SurfaceG, a: Array, b: Array, z: Array, da: Array, db: Array, dz: Array) -> tuple[Array, Array]:
    """Residual and derivative along the ray, including the projection onto a non-circular or non-radial rim."""
    if rim.varying(s):
        assert s.profile_edge is not None
        a, b, h, ha, hb = rim.project(s.profile_edge, a, b)
        dh = ha * da + hb * db
        da, db = (da - a * dh) / h, (db - b * dh) / h
    if s.freeform is not None:
        return ff.residual_slope(s, a, b, z, da, db, dz)
    ss = sg.transverse_s(s, a, b)
    zs, _ = sg.sag(s, ss)
    big_s, _ = sg.sqrt_term(s, ss)
    with np.errstate(invalid="ignore"):
        return z - zs, dz - sg.sag_dtau(s, a, b, da, db, ss, big_s)


#: Most residual samples (rays x samples per ray) the root search holds at once: a few MB per intermediate array.
_SAG_BLOCK_SAMPLES = 1 << 18


def _sag_polynomial_root(s: SurfaceG, p: tuple[Array, Array, Array], d: tuple[Array, Array, Array], tau_min: Array,
                         support: ApertureG, cfg: NumericalConfig) -> Array:
    """Nearest root ``tau > tau_min`` of ``F`` inside the support (``inf``: none), see ``_intersect_sag``.

    Each ray's root is its own, so a dense bundle is searched in blocks of rays: the same roots in bounded memory."""
    count = tau_min.size
    block = max(1, _SAG_BLOCK_SAMPLES // cfg.sag_bracket_samples)
    if count <= block:
        return _sag_root_block(s, p, d, tau_min, support, cfg)
    result = np.empty(count)
    for start in range(0, count, block):
        part = slice(start, start + block)
        result[part] = _sag_root_block(s, (p[0][part], p[1][part], p[2][part]), (d[0][part], d[1][part], d[2][part]),
                                       tau_min[part], support, cfg)
    return result


def _sag_root_block(s: SurfaceG, p: tuple[Array, Array, Array], d: tuple[Array, Array, Array], tau_min: Array,
                    support: ApertureG, cfg: NumericalConfig) -> Array:
    """``_sag_polynomial_root`` of one block of rays."""
    a0, b0, z0 = p
    da, db, dz = d
    tol = cfg.aperture_edge_tol_mm
    start, leave, has = _sag_window(s, p, d, tau_min, support, cfg)
    count = cfg.sag_bracket_samples
    frac = np.linspace(0.0, 1.0, count)
    start = np.where(has, start, 0.0)
    span = np.where(has, leave - start, 0.0)
    taus = start[:, None] + span[:, None] * frac[None, :]
    trimmed = s.profile_edge is not None and s.flange_z is not None
    if trimmed:
        taus[has, -1] = leave[has]
    f = _sag_residual(s, a0[:, None] + taus * da[:, None], b0[:, None] + taus * db[:, None], z0[:, None] + taus * dz[:, None])
    if trimmed:
        # At a vertical tangent a residual a few ulps to either side of zero
        # can lose the crossing or move it inward by a whole refinement step, spoiling its normal.
        # Test only the two endpoints and require both the actual radius and its known height.
        assert s.profile_edge is not None and s.flange_z is not None
        r2 = s.profile_edge.p1 * s.profile_edge.p1
        endpoints = slice(None, None, count - 1)
        ends = taus[:, endpoints]
        u, v = a0[:, None] + ends * da[:, None], b0[:, None] + ends * db[:, None]
        advance = ends * dz[:, None]
        z = z0[:, None] + advance
        seam = np.abs(u * u + v * v - r2) <= EQUATOR_ROUNDOFF * r2
        # Scale axial roundoff by the terms that formed z. A wide, nearly flat face
        # can have a real clearance much smaller than an ulp of its radius.
        error = _SAG_RESIDUAL_ROUNDOFF * (np.abs(z0[:, None]) + np.abs(advance))
        seam &= np.abs(z - s.flange_z) <= np.where(dz[:, None] != 0.0, error, 0.0)
        f[:, endpoints][seam] = 0.0
    if bool(has.any()):
        taus, f = _split_grazing_roots(s, p, d, taus, f, has, cfg)
    f0, f1 = f[:, :-1], f[:, 1:]
    change = has[:, None] & np.isfinite(f0) & np.isfinite(f1) & (f0 * f1 <= 0.0)
    result = np.full(a0.shape, np.inf)
    first = np.zeros(a0.shape, dtype=np.int64)
    columns = np.arange(taus.shape[1] - 1)
    pending = change.any(axis=1)
    while True:
        candidates = change & (columns[None, :] >= first[:, None]) & pending[:, None]
        pending &= candidates.any(axis=1)
        rows = np.flatnonzero(pending)
        if rows.size == 0:
            return result
        j = np.argmax(candidates[rows], axis=1)
        root = _refine_sag_root(s, (a0[rows], b0[rows], z0[rows]), (da[rows], db[rows], dz[rows]),
                                (taus[rows, j], taus[rows, j + 1]), (f[rows, j], f[rows, j + 1]), cfg)
        rs = np.where(np.isfinite(root), root, 0.0)
        ok = (np.isfinite(root) & (root > tau_min[rows])
              & _on_profile(s, support, a0[rows] + rs * da[rows], b0[rows] + rs * db[rows], dz[rows], tol))
        result[rows[ok]] = root[ok]
        pending[rows[ok]] = False
        first[rows] = j + 1


#: Roundoff in the sag residual relative to max(1 mm, |z|). Below it bisection cannot resolve the sign.
_SAG_RESIDUAL_ROUNDOFF = 8.0 * np.finfo(float).eps


def _radial_candidates(s: SurfaceG, a2: float, r0: Array, r1: Array, length2: Array, f0: Array, f1: Array) -> NDArray[np.bool_]:
    """Intervals that can hide additional crossings, including three roots in one sign-changing bracket.

    r0, r1 are squared transverse radii and length2 the squared transverse step. For a segment the largest
    squared radius is at an endpoint. The chord overestimates the smallest by at most length2 / 4. Bound
    both Hessian eigenvalues of the sag on that interval in squared radius. For a polynomial term A r^n
    these are n A r^(n-2) and n(n-1) A r^(n-2). Horner evaluation about the midpoint carries an enclosure
    of the variation, retaining cancellations between high-order terms.
    """
    upper = np.maximum(r0, r1)
    lower = np.maximum(np.minimum(r0, r1) - 0.25 * length2, 0.0)
    mid, half = 0.5 * (upper + lower), 0.5 * (upper - lower)
    radial = tangent = error = 0.0
    for j in range(len(s.coefficients) - 1, -1, -1):
        n = 2 * j + 4
        term = n * s.coefficients[j]
        tangent = tangent + term
        radial = radial + (n - 1) * term
        error = upper * error + half * np.maximum(np.abs(radial), np.abs(tangent))
        tangent, radial = tangent * mid, radial * mid
    if s.odd_coefficients:
        # r times a polynomial in r². Enclose the product using the
        # endpoints of r and the same midpoint/error recurrence as above.
        rt, rr = np.sqrt(lower), np.sqrt(upper)
        centre, spread = (rt + rr) * 0.5, (rr - rt) * 0.5
        ot = orad = oe = 0.0
        for j in reversed(range(len(s.odd_coefficients))):
            n = 2 * j + 3
            oe = upper * oe + half * np.maximum(np.abs(ot), np.abs(orad))
            ot = ot * mid + n * s.odd_coefficients[j]
            orad = orad * mid + n * (n - 1) * s.odd_coefficients[j]
        error = error + rr * oe + spread * np.maximum(np.abs(ot), np.abs(orad))
        tangent, radial = tangent + centre * ot, radial + centre * orad
    if a2 != 0.0:
        tangent, radial = tangent + 2.0 * a2, radial + 2.0 * a2
    # Conic eigenvalues c/S and c/S^3. Allow a vertical slope at the domain edge.
    root = np.minimum(1.0, sg.sqrt_term(s, upper)[0])
    with np.errstate(invalid="ignore", divide="ignore"):
        bound = error + np.maximum(np.abs(tangent), np.abs(radial)) + abs(s.curvature) / (root * root * root)
        delta = np.where(length2 > 0.0, length2 * bound, 0.0)
        # For |F''| <= B and width w, linear interpolation errs by <= B w^2 / 8. The derivative
        # differs from the secant slope by <= B w / 2. Either test can rule out an extra root.
        close = (f0 * f1 <= 0.0) | (np.minimum(np.abs(f0), np.abs(f1)) <= delta / 8)
        return close & (np.abs(f1 - f0) <= delta * 0.5) & (delta > 0.0) & np.isfinite(f0) & np.isfinite(f1)


def _radial_splits(s: SurfaceG, a2: float, p: tuple[Array, Array, Array], d: tuple[Array, Array, Array], taus: Array, f: Array,
                   has: NDArray[np.bool_], cfg: NumericalConfig) -> dict[int, list[tuple[int, float, float]]]:
    """Bisect unresolved intervals together. Only insert samples where they expose an extra crossing."""
    a0, b0, z0 = p
    da, db, dz = d
    speed2 = sg.transverse_s(s, da, db)
    r2 = sg.transverse_s(s, a0[:, None] + taus * da[:, None], b0[:, None] + taus * db[:, None])
    length2 = speed2[:, None] * np.diff(taus, axis=1) ** 2
    rows, cols = np.nonzero(has[:, None] & _radial_candidates(s, a2, r2[:, :-1], r2[:, 1:], length2, f[:, :-1], f[:, 1:]))
    added: dict[int, list[tuple[int, float, float]]] = {}
    if not rows.size:
        return added
    lo, hi = taus[rows, cols], taus[rows, cols + 1]
    left, right = f[rows, cols], f[rows, cols + 1]
    s0, s1 = r2[rows, cols], r2[rows, cols + 1]
    for _ in range(cfg.sag_max_iterations):
        mid = 0.5 * (lo + hi)
        a, b = a0[rows] + mid * da[rows], b0[rows] + mid * db[rows]
        sm = sg.transverse_s(s, a, b)
        z = z0[rows] + mid * dz[rows]
        value = z - sg.sag(s, sm)[0] if s.freeform is None else z - ff.sag_at(s, a, b)
        # Two subintervals now bracket roots. Keep their endpoints too, as the parent interval can itself
        # be inside a sign-changing bracket. A zero on an endpoint already belongs to the adjacent bracket.
        reveal = (left * right >= 0.0) & (value * left <= 0.0) & (value * right <= 0.0)
        reveal &= (value != 0.0) | ((left != 0.0) & (right != 0.0))
        for k in np.flatnonzero(reveal):
            row, col = int(rows[k]), int(cols[k])
            for t, v in ((lo[k], left[k]), (mid[k], value[k]), (hi[k], right[k])):
                if taus[row, col] < t < taus[row, col + 1]:
                    added.setdefault(row, []).append((col, float(t), float(v)))
        # Once all three residuals are indistinguishable from zero, further splits can only classify roundoff.
        resolved = np.maximum(np.abs(left), np.maximum(np.abs(value), np.abs(right))) <= (
            _SAG_RESIDUAL_ROUNDOFF * np.maximum(1.0, np.abs(z)))
        more = ~resolved & (mid - lo > cfg.sag_intersection_tol_mm) & (mid < hi)
        if not bool(more.any()):
            break
        pairs = ((lo, mid), (mid, hi), (left, value), (value, right), (s0, sm), (sm, s1))
        lo, hi, left, right, s0, s1 = (np.concatenate((a[more], b[more])) for a, b in pairs)
        rows, cols = np.tile(rows[more], 2), np.tile(cols[more], 2)
        keep = _radial_candidates(s, a2, s0, s1, speed2[rows] * (hi - lo) ** 2, left, right)
        if not bool(keep.any()):
            break
        rows, cols, lo, hi, left, right, s0, s1 = (v[keep] for v in (rows, cols, lo, hi, left, right, s0, s1))
    return added


def _turning_splits(s: SurfaceG, p: tuple[Array, Array, Array], d: tuple[Array, Array, Array], taus: Array, f: Array,
                    has: NDArray[np.bool_], cfg: NumericalConfig) -> dict[int, list[tuple[int, float, float]]]:
    """Bisect turns with opposite slopes and equal-sign residuals on freeforms, held profiles and axicons."""
    a0, b0, z0 = p
    da, db, dz = d
    a, b = a0[:, None] + taus * da[:, None], b0[:, None] + taus * db[:, None]
    if s.freeform is not None or rim.varying(s):
        slopes = _residual_slope(s, a, b, z0[:, None] + taus * dz[:, None], da[:, None], db[:, None], dz[:, None])[1]
    else:
        ss = sg.transverse_s(s, a, b)
        with np.errstate(invalid="ignore"):
            slopes = dz[:, None] - sg.sag_dtau(s, a, b, da[:, None], db[:, None], ss, sg.sqrt_term(s, ss)[0])
    f0, f1 = f[:, :-1], f[:, 1:]
    with np.errstate(invalid="ignore"):
        turning = has[:, None] & (f0 * f1 > 0.0) & (f0 * slopes[:, :-1] < 0.0) & (f1 * slopes[:, 1:] > 0.0)
    rows, cols = np.nonzero(turning)
    if not rows.size:
        return {}
    low, high = taus[rows, cols], taus[rows, cols + 1]
    sign = f[rows, cols]
    added: dict[int, list[tuple[int, float, float]]] = {}
    for _ in range(cfg.sag_max_iterations):
        if not rows.size:
            break
        middle = 0.5 * (low + high)
        value, slope = _residual_slope(s, a0[rows] + middle * da[rows], b0[rows] + middle * db[rows],
                                      z0[rows] + middle * dz[rows], da[rows], db[rows], dz[rows])
        finite = np.isfinite(value) & np.isfinite(slope)
        split = finite & (value * sign <= 0.0)
        for k in np.flatnonzero(split):
            added.setdefault(int(rows[k]), []).append((int(cols[k]), float(middle[k]), float(value[k])))
        left = slope * sign < 0.0
        low, high = np.where(left, middle, low), np.where(left, high, middle)
        keep = finite & ~split & (high - low > cfg.sag_intersection_tol_mm)
        rows, cols, low, high, sign = (x[keep] for x in (rows, cols, low, high, sign))
    return added


def _split_grazing_roots(s: SurfaceG, p: tuple[Array, Array, Array], d: tuple[Array, Array, Array], taus: Array, f: Array,
                         has: NDArray[np.bool_], cfg: NumericalConfig) -> tuple[Array, Array]:
    """Insert samples that separate crossings, preserving increasing ray parameter."""
    a2 = ff.radial_quadratic(s)
    if a2 is not None and not rim.varying(s) and s.linear == 0.0:
        added = _radial_splits(s, a2, p, d, taus, f, has, cfg)
    else:
        added = _turning_splits(s, p, d, taus, f, has, cfg)
    if not added:
        return taus, f
    columns = taus.shape[1] + max(len(v) for v in added.values())
    grown_t, grown_f = np.empty((taus.shape[0], columns)), np.empty((taus.shape[0], columns))
    grown_t[:, :taus.shape[1]], grown_f[:, :taus.shape[1]] = taus, f
    grown_t[:, taus.shape[1]:], grown_f[:, taus.shape[1]:] = taus[:, -1:], f[:, -1:]
    for row, splits in added.items():
        splits = sorted(set(splits))  # two adjacent subintervals can share an endpoint
        where = [column + 1 for column, _, _ in splits]
        t_row = np.insert(taus[row], where, [t for _, t, _ in splits])
        f_row = np.insert(f[row], where, [v for _, _, v in splits])
        grown_t[row, :t_row.size], grown_f[row, :f_row.size] = t_row, f_row
    return grown_t, grown_f


def _refine_sag_root(s: SurfaceG, p: tuple[Array, Array, Array], d: tuple[Array, Array, Array], bracket: tuple[Array, Array],
                     values: tuple[Array, Array], cfg: NumericalConfig) -> Array:
    """Root of ``F`` in ``[lo, hi]`` (``F(lo) F(hi) <= 0``): Newton steps that stay strictly inside the shrinking bracket,
    bisection otherwise; converged when a step moves ``tau`` by at most ``sag_intersection_tol_mm`` (``inf``: not
    converged within ``sag_max_iterations``)."""
    a0, b0, z0 = p
    da, db, dz = d
    lo, hi = bracket
    f_lo, f_hi = values
    exact_lo, exact_hi = f_lo == 0.0, f_hi == 0.0
    denominator = f_hi - f_lo
    secant = np.where(denominator != 0.0, lo - f_lo * (hi - lo) / np.where(denominator != 0.0, denominator, 1.0), 0.5 * (lo + hi))
    tau = np.where(exact_lo, lo, np.where(exact_hi, hi, np.clip(secant, lo, hi)))
    done = exact_lo | exact_hi
    iterations = 0
    for _ in range(cfg.sag_max_iterations):
        if bool(done.all()):
            break
        iterations += 1
        a, b, z = a0 + tau * da, b0 + tau * db, z0 + tau * dz
        f, slope = _residual_slope(s, a, b, z, da, db, dz)
        finite = np.isfinite(f)
        same = finite & ~done & (np.sign(f) == np.sign(f_lo))
        other = finite & ~done & ~same
        lo, f_lo = np.where(same, tau, lo), np.where(same, f, f_lo)
        hi, f_hi = np.where(other, tau, hi), np.where(other, f, f_hi)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            newton = tau - f / slope
        use_newton = finite & np.isfinite(newton) & (newton > lo) & (newton < hi)
        nxt = np.where(use_newton, newton, 0.5 * (lo + hi))
        exact = finite & (f == 0.0)
        nxt = np.where(exact, tau, nxt)
        converged = exact | (np.abs(nxt - tau) <= cfg.sag_intersection_tol_mm)
        tau = np.where(done, tau, nxt)
        done = done | converged
    if s.freeform is not None:
        a, b = a0 + tau * da, b0 + tau * db
        if s.profile_edge is not None:
            a, b, *_ = rim.project(s.profile_edge, a, b)
        ff.record_solve(s, a, b, z0 + tau * dz, done, iterations)
    elif s.sag_stats is not None:
        stats = s.sag_stats
        stats.solved_rays += done.size
        stats.max_iterations = max(stats.max_iterations, iterations)
        stats.non_converged_rays += int(done.size - np.count_nonzero(done))
        if done.any():
            residual = _sag_residual(s, a0 + tau * da, b0 + tau * db, z0 + tau * dz)
            stats.max_residual_mm = max(stats.max_residual_mm, float(np.max(np.abs(residual[done]))))
    return np.where(done, tau, np.inf)
