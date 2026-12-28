"""Direct rays of an ordered refracting train whose elements may be tilted and decentred.

The coaxial radiometry (``results.direct_pupil``) uses one meridian to represent all azimuths and rejects any other
train. This module follows the same Engine surfaces, intersections, Snell results and Jones interfaces in vertex order,
without that symmetry. A face only has to be rotational about its **own** axis. Nothing else is replicated from a
neighbouring azimuth or field.

Two traces serve different purposes:

* ``trace`` clips. Every ray must meet each face in order, inside its clear aperture and before any other body. It keeps the
  optical path, the 3-D field of two incoherent unit inputs and, for a lost ray, why and where it was lost.
* ``continue_rays`` never clips. It extends each profile smoothly beyond its rim. It locates a chief ray through an obstructed
  stop centre, first-order differentials and signed distances from the edges. Its rays carry no light.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, fields, replace

import numpy as np
from numpy.typing import NDArray

from ..config import NumericalConfig
from ..contracts.request import ValidationRequest
from ..math.vectors import dot
from ..optics import apertures
from ..optics.materials.library import MaterialLibrary
from ..optics.polarization.jones import field_3d
from ..optics.surfaces import sag as sg
from ..optics.surfaces.conic import bounded_root, sqrt_term
from ..optics.surfaces.diffractive import diffract, stated_efficiency, transverse
from ..optics.surfaces.freeform import radial_quadratic
from ..optics.surfaces.geometry import Hits, intersect, sag_entry_times, support_of
from ..optics.surfaces.interaction import refract
from ..optics.surfaces.rim import RoundWalls, opaque_hit
from ..scene.lower import lower_scene
from ..scene.model import ApertureG, SurfaceG
from .direct_pupil import _Transmission, _vertex, with_solver_stats
from .model import ResultsError
from .rays import OBSERVATION_PREFIX

Array = NDArray[np.float64]
Mask = NDArray[np.bool_]

#: Why a ray stopped. ``PASSED`` reached the last leg. ``UNDETERMINED`` is a numerical failure and never vignetting.
PASSED, APERTURE, MISSED, OCCULTED, TIR, REVERSED, UNDETERMINED = range(7)
LOSS_NAMES = ("PASSED", "OUTSIDE_CLEAR_APERTURE", "MISSED_ELEMENT", "OCCULTED", "TOTAL_INTERNAL_REFLECTION",
              "TURNED_BACK", "INTERSECTION_NOT_CONVERGED")

#: Newton steps and the residual (mm) that end the intersection with a smoothly continued asphere.
_CONTINUE_STEPS = 40
_CONTINUE_TOL_MM = 1e-12
#: Radial cells of a profile's slope bound.
_SLOPE_CELLS = 2048
#: Rays traced at once.
_BATCH = 16384
#: Launch planes lie this many track lengths upstream of the front-most material.
_UPSTREAM = 0.5


class SequentialError(ResultsError):
    """An invalid sensor query or a train outside the sequential model. ``code`` separates the two."""


def out_of_scope(message: str) -> SequentialError:
    return SequentialError("SEQUENTIAL_OUT_OF_SCOPE", message)


@dataclass(frozen=True)
class _Extent:
    """A face that may intercept a leg: its span along the axis and a bound on the slope of its profile by radius.

    ``slopes[i]`` bounds ``|dz/dr|`` over radii up to ``i * step``. It is empty for faces without one profile."""

    face: SurfaceG
    low: float
    high: float
    slopes: Array
    step: float

    def slope(self, radius: Array) -> Array:
        """The bound on the disc of ``radius``, which never exceeds the profile."""

        if not self.slopes.size:
            return np.full(len(radius), np.inf)
        cell = np.ceil(np.where(np.isfinite(radius), radius, np.inf) / self.step) if self.step else np.zeros(len(radius))
        return self.slopes[np.minimum(cell, len(self.slopes) - 1).astype(np.intp)]


def _profile_table(face: SurfaceG, radius: float) -> tuple[Array, float, tuple[float, float]]:
    """Slope bounds on nested discs, their radial step, and the range of the height over the whole disc.

    In a radial cell the slope is at most the larger end plus half a cell of the largest curvature. The height leaves the chord
    between the ends by at most that curvature times the squared cell over 8. The terms of a strong asphere cancel, so the sum of
    their sizes can exceed its height a thousandfold."""

    step = radius / _SLOPE_CELLS
    r = step * np.arange(_SLOPE_CELLS + 1)
    s = r * r
    root, ok = sqrt_term(face, s)
    size = replace(face, coefficients=tuple(map(abs, face.coefficients)),
                   odd_coefficients=tuple(map(abs, face.odd_coefficients)), curvature=0.0)
    a2 = radial_quadratic(face) or 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = np.abs(2.0 * r * sg.sag_ds(face, s, root))
        # d2z/dr2 of the conic is monotone in r. The polynomial's is at most that of its absolute coefficients.
        bend = np.abs(face.curvature) * np.maximum(1.0, root**-3)
        bend += 2.0 * abs(a2) + _polynomial_bend(size, r)
        cells = np.maximum(slope[1:], slope[:-1]) + 0.5 * step * bend[1:]
        bulge = 0.5 * (0.5 * step) ** 2 * bend[1:]
        height = sg.sag(face, s)[0]
        low, high = float(np.min(np.minimum(height[1:], height[:-1]) - bulge)), float(np.max(np.maximum(height[1:], height[:-1]) + bulge))
    rough = sg.sag_bounds(face, radius)
    span = (max(low, rough[0]), min(high, rough[1])) if ok.all() and math.isfinite(high - low) else rough
    cells = np.where(ok[1:] & np.isfinite(cells), cells, np.inf)
    return np.maximum.accumulate(np.concatenate(([0.0], cells))), step, span


def _polynomial_bend(face: SurfaceG, r: Array) -> Array:
    """Second derivative of the radial polynomial ``A3 r^3 + A4 r^4 + ...``."""

    total = np.zeros_like(r)
    for k, a in enumerate(face.odd_coefficients):
        order = 2 * k + 3
        total += order * (order - 1) * a * r ** (order - 2)
    for k, a in enumerate(face.coefficients):
        order = 2 * k + 4
        total += order * (order - 1) * a * r ** (order - 2)
    return total


def _reach(ap: ApertureG) -> float:
    if not apertures.bounded(ap):
        return math.inf
    return apertures.reach(ap) + math.hypot(ap.offset_u, ap.offset_v)


def axial_extent(face: SurfaceG, origin: Array, axis: Array, tol: float) -> _Extent:
    """Bound the whole mounted face, including a flat flange. Unbounded or unusual obstacles are always tested."""

    support = _reach(support_of(face))
    if not math.isfinite(support) or face.cylindrical or radial_quadratic(face) is None or face.linear:
        return _Extent(face, -math.inf, math.inf, np.empty(0), 0.0)
    r = (_reach(face.profile_edge) if face.profile_edge is not None else support) + tol
    lo = hi = 0.0
    if face.geometry == "sphere":
        lo = bounded_root(face.radius**2 - r**2, face.radius**2) - face.radius
    slopes, step = np.zeros(1), 0.0
    if face.geometry != "plane":
        slopes, step, span = _profile_table(_as_sag(face), r)
        if face.geometry == "sag":
            lo, hi = span
        if face.profile_edge is not None and face.profile_edge.shape != apertures.CIRCLE:
            slopes, step = np.empty(0), 0.0  # the held flange has no single radial profile
    centre = float(dot(_vertex(face) - origin, axis))
    axial = float(dot(face.normal, axis))
    spread = tol + (support + tol) * float(np.linalg.norm(np.cross(face.normal, axis)))
    return _Extent(face, centre + min(axial * lo, axial * hi) - spread, centre + max(axial * lo, axial * hi) + spread, slopes, step)


def _steep(extent: _Extent, p: Array, d: Array, first: Array, last: Array) -> Mask:
    """Is each ray steeper than the face at every radius it passes between two distances along it?

    The radius along a line is convex, so its largest value is at an end. The height above the face is then monotone, wherever
    the line lies over the face, and vanishes at most once."""

    face = extent.face
    rel = p - _vertex(face)
    a, b = dot(rel, face.u_axis), dot(rel, face.v_axis)
    da, db = dot(d, face.u_axis), dot(d, face.v_axis)
    radius = np.maximum(np.hypot(a + first * da, b + first * db), np.hypot(a + last * da, b + last * db))
    return np.abs(dot(d, face.normal)) > extent.slope(radius) * np.hypot(da, db)


def _span(extent: _Extent, z0: Array, speed: Array, end: Array) -> tuple[Array, Array]:
    """Distances between which a leg lies within the axial span of a face (empty where the second is smaller)."""

    with np.errstate(divide="ignore", invalid="ignore"):
        cuts = np.sort(np.column_stack(((extent.low - z0) / speed, (extent.high - z0) / speed)), axis=1)
    return np.maximum(cuts[:, 0], 0.0), np.minimum(cuts[:, 1], end)


def _as_sag(face: SurfaceG) -> SurfaceG:
    """The face's profile as one unbounded sag about its vertex. A spherical cap curves away from its ``cap_axis``."""

    plain = dict(profile_edge=None, flange_z=None, walls=(), outline=None, sag_stats=None)
    if face.geometry == "sphere":
        return replace(face, geometry="sag", origin=_vertex(face), curvature=-1.0 / face.radius, **plain)
    return replace(face, geometry="sag", **plain)


@dataclass(frozen=True)
class Medium:
    """One wavelength's index and extinction (1/mm) between consecutive faces."""

    wavelength_nm: float
    indices: tuple[float, ...]
    extinction: tuple[float, ...]
    unknown_loss: tuple[str, ...]

    @property
    def ambient(self) -> float:
        return self.indices[0]


@dataclass(frozen=True)
class Rays:
    """Rays after the last face. ``point`` lies on the sensor plane (forward) or on the front face (reverse).

    Rows that did not pass keep zeros. ``fields`` holds the 3-D energy-normalized electric vectors of two incoherent unit
    inputs, without bulk loss. ``bulk`` is the Beer-Lambert power factor of each ray's own path."""

    loss: NDArray[np.int8]
    lost_at: NDArray[np.int16]
    point: Array
    direction: Array
    uv: Array
    opl: Array
    bulk: Array
    fields: tuple[NDArray[np.complex128], NDArray[np.complex128]] | None
    unknown_response: Mask

    @property
    def passed(self) -> Mask:
        return self.loss == PASSED

    def interface_power(self) -> Array:
        """Unpolarized power kept by interfaces and stops (1 where the trace carried no fields)."""

        if self.fields is None:
            return np.ones(len(self.loss))
        a, b = (np.real(np.sum(e * np.conj(e), axis=1)) for e in self.fields)
        return 0.5 * (a + b)


@dataclass(frozen=True)
class Continued:
    """An unclipped geometric bundle. ``hits`` are local ``(u, v)`` at every face, and ``ok`` marks a defined route."""

    ok: Mask
    uv: Array
    direction: Array
    point: Array
    hits: tuple[Array, ...]


@dataclass(frozen=True)
class SequentialTrain:
    """Ordered faces, their media, the actual sensor plane and everything else that can block a leg."""

    cfg: NumericalConfig
    library: MaterialLibrary
    image: SurfaceG
    axis: Array
    faces: tuple[SurfaceG, ...]
    media: tuple[str, ...]
    obstacles: tuple[SurfaceG, ...]
    stop: int | None
    _extents: tuple[_Extent, ...] = field(init=False, repr=False, compare=False)
    _smooth: tuple[SurfaceG, ...] = field(init=False, repr=False, compare=False)
    _walls: RoundWalls | None = field(init=False, repr=False, compare=False)
    _other_walls: tuple[SurfaceG, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        tol = self.cfg.aperture_edge_tol_mm
        bodies = (*self.faces, *self.obstacles)
        object.__setattr__(self, "_extents", tuple(axial_extent(s, self.image.origin, self.axis, tol) for s in bodies))
        object.__setattr__(self, "_smooth", tuple(_as_sag(s) for s in self.faces))
        owners = [replace(s, walls=(w,)) for s in bodies for w in s.walls]
        table = [s for s in owners if s.walls[0].edge.shape == apertures.CIRCLE and s.walls[0].axial_limits is not None]
        object.__setattr__(self, "_walls", RoundWalls(table) if table else None)
        object.__setattr__(self, "_other_walls", tuple(s for s in owners if not any(s is t for t in table)))

    @property
    def front(self) -> float:
        """Axial position of the front-most bounded body, relative to the sensor origin (negative)."""

        return min((e.low for e in self._extents if math.isfinite(e.low)), default=0.0)

    @property
    def launch_reach(self) -> float:
        """Half width of the launch frame: every coordinate whose light can meet the front face lies within it."""

        extent = self._extents[0]
        return _reach(support_of(self.faces[0])) + extent.high - extent.low

    def before_sensor(self, shifts_mm: Sequence[float]) -> bool:
        """Does every body lie wholly on the lens side of the sensor plane at each of these displacements?

        Depths are measured across the sensor plane, which may be tilted. A body of unbounded extent never qualifies."""

        image = self.image
        facing = float(dot(image.normal, self.axis))
        normal = math.copysign(1.0, facing) * image.normal
        tol = self.cfg.aperture_edge_tol_mm
        nearest = min(0.0, *shifts_mm) * abs(facing)
        return all(axial_extent(e.face, image.origin, normal, tol).high < nearest for e in self._extents)

    @property
    def openings(self) -> SequentialTrain:
        """The same lens without absorbers and central obstructions. It passes every ray that this train passes."""

        if not self.obstacles and all(s.aperture.obstruction == 0.0 for s in self.faces):
            return self
        faces = tuple(replace(s, aperture=replace(s.aperture, obstruction=0.0)) for s in self.faces)
        return replace(self, faces=faces, obstacles=())

    def moved(self, shift_mm: float) -> SequentialTrain:
        """The same bodies with the sensor displaced along the optical axis. Positive is away from the lens."""

        if shift_mm == 0.0:
            return self
        return replace(self, image=replace(self.image, origin=self.image.origin + shift_mm * self.axis))

    def medium(self, wavelength_nm: float) -> Medium:
        indices, extinction, unknown = [], [], []
        for name in self.media:
            law = self.library.evaluator(name)
            n, issue = law.index(wavelength_nm)
            if n is None or issue is not None:
                raise SequentialError("MATERIAL_OUT_OF_RANGE", f"{name}: no refractive index at {wavelength_nm:g} nm")
            indices.append(float(n))
            if (self.library.loss_unstated(name) or not law.loss_established(wavelength_nm)) and name not in unknown:
                unknown.append(name)
            extinction.append(float(law.extinction_at(wavelength_nm)))
        if extinction[0] != 0.0:
            raise out_of_scope("light from infinity requires a non-attenuating ambient medium")
        return Medium(wavelength_nm, tuple(indices), tuple(extinction), tuple(unknown))

    # ------------------------------------------------------------------------------------------------ clipped light

    def _clear(self, p: Array, d: Array, source: SurfaceG | None, target: SurfaceG | None, hit: Hits | None) -> tuple[Mask, Mask]:
        """``(clear, undetermined)``: does anything else intercept each leg before its end (``hit``, or infinity)?"""

        count = len(p)
        clear, open_ = np.ones(count, dtype=bool), np.zeros(count, dtype=bool)
        if not count:
            return clear, open_
        end = hit.t if hit is not None else np.full(count, np.inf)
        if self._walls is not None:
            clear &= (self._walls.times(p, d, self.cfg) >= end).all(axis=0)
        for s in self._other_walls:
            clear &= ~opaque_hit(s, support_of(s), p, d, end, self.cfg)[2]
        z0 = dot(p - self.image.origin, self.axis)
        speed = dot(d, self.axis)
        z1 = z0 + np.where(np.isfinite(end), end, 0.0) * speed
        z1 = np.where(np.isfinite(end), z1, np.where(speed < 0, -np.inf, np.inf))
        bottom, top = np.minimum(z0, z1), np.maximum(z0, z1)
        for extent in self._extents:
            face = extent.face
            if face is target:
                continue  # intersect already selected this face's nearest contact, including its rim
            possible = clear & (bottom <= extent.high) & (top >= extent.low)
            if face is source and extent.slopes.size:
                if face.geometry == "plane":
                    continue
                # A ray that starts on a face and stays steeper than it cannot return to it.
                possible &= ~_steep(extent, p, d, *_span(extent, z0, speed, end))
            rows = np.flatnonzero(possible)
            if rows.size and extent.slopes.size and face.geometry == "sag":
                rows = rows[~_beside(extent, p[rows], d[rows], z0[rows], speed[rows], end[rows])]
            if rows.size and face.geometry == "sag" and radial_quadratic(face) is not None and _polynomial(face):
                rows = rows[sag_entry_times(face, p[rows], d[rows], self.cfg) < end[rows]]
            if not rows.size:
                continue
            before = _unsolved(face)
            first = intersect(face, p[rows], d[rows], self.cfg).t
            if _unsolved(face) > before:
                open_[rows[~np.isfinite(first)]] = True
            clear[rows] &= first >= end[rows]
        return clear, open_

    def _meet(self, index: int, p: Array, d: Array) -> tuple[Hits, bool]:
        """``intersect`` for face ``index``, and whether some row was left unsolved.

        The Engine solves an even asphere by sampling the whole crossing. Where a ray stays steeper than the profile, it
        crosses the face once at most, so a converged Newton root on the face is that same intersection
        unless a rim or side wall comes first. Every other row takes the Engine's own route."""

        face, extent = self.faces[index], self._extents[index]
        rows = np.empty(0, dtype=np.intp)
        if face.geometry == "sag" and _polynomial(face) and face.flange_z is None and extent.slopes.size:
            t, a, b, ok = _continue_to(self._smooth[index], p, d)
            ok &= t > self.cfg.ray_min_advance_mm
            first, _ = _span(extent, dot(p - self.image.origin, self.axis), dot(d, self.axis), t)
            ok &= _steep(extent, p, d, np.minimum(first, np.where(ok, t, 0.0)), np.where(ok, t, 0.0))
            ok &= apertures.inside(support_of(face), a, b, 0.0)
            if face.walls:
                ok &= opaque_hit(face, support_of(face), p, d, np.where(ok, t, np.inf), self.cfg)[0] >= t
            rows = np.flatnonzero(ok)
        if not rows.size:
            before = _unsolved(face)
            hit = intersect(face, p, d, self.cfg)
            return hit, _unsolved(face) > before
        point, normal = p + t[:, None] * d, np.zeros_like(p)
        normal[rows] = sg.local_normals(face, a[rows], b[rows])
        failed, rest = False, np.flatnonzero(~ok)
        ok &= apertures.inside(face.aperture, a, b, self.cfg.aperture_edge_tol_mm)
        if rest.size:
            before = _unsolved(face)
            other = intersect(face, p[rest], d[rest], self.cfg)
            failed = _unsolved(face) > before
            t[rest], a[rest], b[rest], ok[rest] = other.t, other.u, other.v, other.inside
            point[rest], normal[rest] = other.point, other.normal
        return Hits(t, point, normal, ok, a, b), failed

    def trace(self, medium: Medium, points: Array, directions: Array, *, reverse: bool = False, power: bool = True) -> Rays:
        """Follow the direct route. ``reverse`` starts on the sensor and ends in front of the first face.

        Rays are independent, so batches change neither results nor their order. They keep the working set in the cache."""

        count = len(points)
        if count > _BATCH:
            return _joined([self.trace(medium, points[i:i + _BATCH], directions[i:i + _BATCH], reverse=reverse, power=power)
                            for i in range(0, count, _BATCH)])
        if not reverse and any(math.isinf(e.low) for e in self._extents):
            return self._from_infinity(medium, points, directions, power)
        return self._follow(medium, points, directions, reverse, power)

    def _from_infinity(self, medium: Medium, points: Array, directions: Array, power: bool) -> Rays:
        """Launch planes clear every bounded body. One of unbounded extent can still lie upstream, so light must reach the plane."""

        clear, open_ = self._clear(points, -directions, None, None, None)
        rays = self._follow(medium, points, directions, False, power)
        loss = np.where(open_, UNDETERMINED, np.where(clear, rays.loss, OCCULTED)).astype(np.int8)
        late = clear & ~open_
        point, direction, uv = (np.where(late[:, None], x, 0.0) for x in (rays.point, rays.direction, rays.uv))
        return replace(rays, loss=loss, lost_at=np.where(late, rays.lost_at, 0).astype(np.int16), point=point, direction=direction, uv=uv)

    def _follow(self, medium: Medium, points: Array, directions: Array, reverse: bool, power: bool) -> Rays:
        count = len(points)
        loss, lost_at = np.zeros(count, dtype=np.int8), np.full(count, -1, dtype=np.int16)
        opl, depth = np.zeros(count), np.zeros(count)
        transmission = _Transmission(directions, self.cfg) if power else None
        rows = np.arange(count)
        p, d = points, directions
        previous: SurfaceG | None = self.image if reverse else None
        order = range(len(self.faces))[::-1] if reverse else range(len(self.faces))
        step = -1.0 if reverse else 1.0

        def drop(bad: Mask, code: int | NDArray[np.int8], where: int) -> None:
            loss[rows[bad]] = code if isinstance(code, int) else code[bad]
            lost_at[rows[bad]] = where

        for i in order:
            if not rows.size:
                break
            face = self.faces[i]
            src, dst = (i + 1, i) if reverse else (i, i + 1)
            hit, failed = self._meet(i, p, d)
            reached = np.isfinite(hit.t)
            clear, open_ = self._clear(p, d, previous, face, hit)
            code = np.where(~reached, UNDETERMINED if failed else MISSED, PASSED).astype(np.int8)
            code = np.where((code == PASSED) & ~clear, OCCULTED, code)
            code = np.where((code == PASSED) & ~hit.inside, APERTURE, code)
            code = np.where((code != APERTURE) & open_, UNDETERMINED, code).astype(np.int8)
            keep = code == PASSED
            drop(~keep, code, i)
            rows, p, normal, length = rows[keep], hit.point[keep], hit.normal[keep], hit.t[keep]
            d = d[keep]
            opl[rows] += medium.indices[src] * length
            if medium.extinction[src]:
                depth[rows] += medium.extinction[src] * length
            previous = face
            if not rows.size:
                break
            if face.interaction.kind == "aperture_stop":
                if transmission is not None:
                    amplitude = math.sqrt(face.interaction.transmittance)
                    transmission.a[rows] *= amplitude
                    transmission.b[rows] *= amplitude
                continue
            n1, n2 = medium.indices[src], medium.indices[dst]
            arriving, blocked = d, np.zeros(len(rows), dtype=bool)
            if face.interaction.diffractive is not None and reverse:
                # (undone before the interface: its Fresnel angles are then those of the forward light)
                d, blocked = self._diffract(medium, i, rows, p, d, normal, n1, opl, transmission)
            res = refract(d, normal, n1, n2, self.cfg.zero_vector_tol)
            if transmission is not None:
                transmission.apply(rows, face, d, res, n1, n2, medium.wavelength_nm, reverse, self.cfg)
            leaving, nowhere = res.d_out, res.tir | blocked
            if face.interaction.diffractive is not None and not reverse:
                leaving, blocked = self._diffract(medium, i, rows, p, leaving, normal, n2, opl, transmission)
                nowhere = nowhere | blocked
            forward = ((dot(arriving, normal) * dot(face.normal, self.axis) * step > 0)
                       & (dot(leaving, self.axis) * step > 0))
            code = np.where(nowhere, TIR, np.where(forward, PASSED, REVERSED)).astype(np.int8)
            keep = code == PASSED
            drop(~keep, code, i)
            rows, p, d = rows[keep], p[keep], leaving[keep]
        point, direction, uv = np.zeros((count, 3)), np.zeros((count, 3)), np.zeros((count, 2))
        if rows.size:
            hit = None if reverse else intersect(self.image, p, d, self.cfg)
            clear, open_ = self._clear(p, d, previous, self.image, hit)
            reached = np.ones(len(rows), dtype=bool) if hit is None else np.isfinite(hit.t)
            code = np.where(open_, UNDETERMINED, np.where(~clear, OCCULTED, np.where(reached, PASSED, REVERSED))).astype(np.int8)
            keep = code == PASSED
            drop(~keep, code, len(self.faces) if not reverse else -1)
            rows, p, d = rows[keep], p[keep], d[keep]
            if hit is not None:
                last = medium.indices[-1]
                opl[rows] += last * hit.t[keep]
                if medium.extinction[-1]:
                    depth[rows] += medium.extinction[-1] * hit.t[keep]
                p = hit.point[keep]
                uv[rows, 0], uv[rows, 1] = hit.u[keep], hit.v[keep]
            point[rows], direction[rows] = p, d
        vectors = unknown = None
        if transmission is not None:
            vectors = tuple(field_3d(j, transmission.e1, transmission.e2) for j in (transmission.a, transmission.b))
            unknown = transmission.unknown
        return Rays(loss, lost_at, point, direction, uv, opl, np.exp(-depth), vectors,  # type: ignore[arg-type]
                    np.zeros(count, dtype=bool) if unknown is None else unknown)

    def _diffract(self, medium: Medium, i: int, rows: NDArray[np.intp], p: Array, d: Array, normal: Array, n: float, opl: Array,
                  transmission: _Transmission | None) -> tuple[Array, Mask]:
        """The order face ``i`` sends rays ``d`` in index ``n`` into, and the rays without one; adds its optical path to ``opl``."""

        face = self.faces[i]
        spec = face.interaction.diffractive
        out, path, ok = diffract(spec, medium.wavelength_nm, transverse(face, p), d, normal, n, self.cfg.zero_vector_tol)
        opl[rows] += path
        if transmission is not None:
            efficiency = stated_efficiency(spec, self.library, (self.media[i], self.media[i + 1]), medium.wavelength_nm)
            transmission.diffract(rows, d, out, efficiency, self.cfg)
        return out, ~ok

    # -------------------------------------------------------------------------------------------- unclipped geometry

    def continue_rays(self, medium: Medium, points: Array, directions: Array) -> Continued:
        """Extend every profile smoothly past its rim. Stops never block."""

        p, d = points, directions
        ok = np.ones(len(p), dtype=bool)
        hits = []
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            for i, face in enumerate(self._smooth):
                t, a, b, valid = _continue_to(face, p, d)
                ok &= valid
                t, a, b = np.where(ok, t, 0.0), np.where(ok, a, 0.0), np.where(ok, b, 0.0)
                hits.append(np.where(ok[:, None], np.column_stack((a, b)), np.nan))
                p = p + t[:, None] * d
                if face.interaction.kind == "aperture_stop":
                    continue
                normal = sg.local_normals(face, a, b)
                res = refract(d, normal, medium.indices[i], medium.indices[i + 1], self.cfg.zero_vector_tol)
                out = res.d_out
                if face.interaction.diffractive is not None:
                    out, _, propagates = diffract(face.interaction.diffractive, medium.wavelength_nm, transverse(face, p), out, normal,
                                                  medium.indices[i + 1], self.cfg.zero_vector_tol)
                    ok &= propagates
                ok &= ~res.tir & (dot(out, self.axis) > 0)
                d = np.where(ok[:, None], out, d)
            image = self.image
            slope = dot(d, image.normal)
            t = dot(image.origin - p, image.normal) / slope
        ok &= np.isfinite(t)
        point = p + np.where(ok, t, 0.0)[:, None] * d
        rel = point - image.origin
        return Continued(ok, np.column_stack((dot(rel, image.u_axis), dot(rel, image.v_axis))), d, point, tuple(hits))

    def continue_back(self, medium: Medium, points: Array, directions: Array, first: int = 0) -> tuple[Mask, tuple[Array, ...]]:
        """``continue_rays`` against the light: from the sensor through every face down to index ``first``.

        Returns the rays with a defined route and the local ``(u, v)`` at the faces from ``first`` on, in vertex order."""

        p, d = points, directions
        ok = np.ones(len(p), dtype=bool)
        hits = []
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            for i in range(len(self._smooth) - 1, first - 1, -1):
                face = self._smooth[i]
                t, a, b, valid = _continue_to(face, p, d)
                ok &= valid
                t, a, b = np.where(ok, t, 0.0), np.where(ok, a, 0.0), np.where(ok, b, 0.0)
                hits.append(np.where(ok[:, None], np.column_stack((a, b)), np.nan))
                p = p + t[:, None] * d
                if face.interaction.kind == "aperture_stop":
                    continue
                normal = sg.local_normals(face, a, b)
                if face.interaction.diffractive is not None:
                    d, _, propagates = diffract(face.interaction.diffractive, medium.wavelength_nm, transverse(face, p), d, normal,
                                                medium.indices[i + 1], self.cfg.zero_vector_tol)
                    ok &= propagates
                res = refract(d, normal, medium.indices[i + 1], medium.indices[i], self.cfg.zero_vector_tol)
                ok &= ~res.tir & (dot(res.d_out, self.axis) < 0)
                d = np.where(ok[:, None], res.d_out, d)
        return ok, tuple(hits[::-1])


def _joined(parts: list[Rays]) -> Rays:
    columns = {f.name: np.concatenate([getattr(r, f.name) for r in parts]) for f in fields(Rays) if f.name != "fields"}
    first = parts[0].fields
    vectors = None if first is None else tuple(np.concatenate([r.fields[k] for r in parts]) for k in (0, 1))  # type: ignore[index]
    return Rays(fields=vectors, **columns)  # type: ignore[arg-type]


def _beside(extent: _Extent, p: Array, d: Array, z0: Array, speed: Array, end: Array) -> Mask:
    """Legs that certainly stay on one side of a rotational face.

    Only the part of a leg within the face's axial span matters. When it lies over the face, is steeper than the profile and has both
    ends on the same side, the height above the profile is monotone and never zero, so there is no contact."""

    face = extent.face
    ends = _span(extent, z0, speed, end)
    with np.errstate(invalid="ignore"):
        steep = _steep(extent, p, d, *ends)
        sides, reach2 = [], _reach(face.profile_edge or support_of(face)) ** 2
        for t in ends:
            rel = p + t[:, None] * d - face.origin
            s = dot(rel, face.u_axis) ** 2 + dot(rel, face.v_axis) ** 2
            height, ok = sg.sag(face, s)
            steep &= ok & (s <= reach2)
            sides.append(dot(rel, face.normal) - height)
        return steep & (sides[0] * sides[1] > 0.0) & (np.minimum(np.abs(sides[0]), np.abs(sides[1])) > _CONTINUE_TOL_MM)


def _polynomial(face: SurfaceG) -> bool:
    """Has the profile terms beyond its conic, so that no closed form gives the intersection?"""

    return bool(face.coefficients or face.odd_coefficients) or face.freeform is not None


def _unsolved(face: SurfaceG) -> int:
    stats = face.freeform.stats if face.freeform is not None else face.sag_stats
    return stats.non_converged_rays if stats is not None else 0


def _continue_to(face: SurfaceG, p: Array, d: Array) -> tuple[Array, Array, Array, Mask]:
    """Distance and local coordinates of the crossing nearest the vertex plane, with no aperture."""

    rel = p - face.origin
    shift = -dot(rel, d)
    near = rel + shift[:, None] * d
    a0, b0, z0 = dot(near, face.u_axis), dot(near, face.v_axis), dot(near, face.normal)
    da, db, dz = dot(d, face.u_axis), dot(d, face.v_axis), dot(d, face.normal)
    plane = -z0 / dz
    tau = plane
    if face.curvature != 0.0:
        roots = []
        for root in sg.conic_roots(face, a0, b0, z0, da, db, dz):
            on = np.isfinite(root) & sg.on_conic_branch(face, z0 + np.where(np.isfinite(root), root, 0.0) * dz)
            roots.append(np.where(on, root, np.inf))
        tau = np.where(np.abs(roots[0] - plane) <= np.abs(roots[1] - plane), roots[0], roots[1])
        if _polynomial(face):  # the polynomial can keep a crossing the bare conic lacks
            tau = np.where(np.isfinite(tau), tau, plane)
    ok = np.isfinite(tau)
    if _polynomial(face):
        done = np.zeros(len(p), dtype=bool)
        with np.errstate(invalid="ignore", over="ignore"):  # a ray that diverges is not finite, and leaves through ok
            for _ in range(_CONTINUE_STEPS):
                a, b = a0 + tau * da, b0 + tau * db
                s = a * a + b * b
                root, inside = sqrt_term(face, s)
                z, _ = sg.sag(face, s)
                residual = z0 + tau * dz - z
                done = inside & (np.abs(residual) <= _CONTINUE_TOL_MM * np.maximum(1.0, np.abs(z)))
                if done[ok].all():
                    break
                change = residual / (dz - sg.sag_ds(face, s, root) * 2.0 * (a * da + b * db))
                tau = np.where(done, tau, tau - change)
                ok &= np.isfinite(tau)
        ok &= done
    a, b = a0 + tau * da, b0 + tau * db
    if face.curvature != 0.0:
        ok &= sqrt_term(face, np.where(ok, a * a + b * b, 0.0))[1]
    return shift + tau, a, b, ok


def _rotational(face: SurfaceG) -> str | None:
    """Why a refracting face is outside the model, or ``None``."""

    if face.cylindrical or radial_quadratic(face) is None or face.linear or face.facet is not None:
        return "expected a plane, sphere, conic or even asphere about its own axis"
    if face.interaction.scatter is not None:
        return "a scattering face needs a scatter calculation"
    for ap in (face.aperture, face.outline):
        if ap is not None and (ap.shape != "circle" or ap.offset_u or ap.offset_v or ap.holes):
            return "expected a circular clear aperture centred on the face"
    return None


def sequential_train(request: ValidationRequest, observation_id: str, *, optical_axis: tuple[float, float, float] | None = None,
                     stop_surface_id: str | None = None) -> SequentialTrain:
    """Resolve the ordered direct route to ``observation_id``.

    ``optical_axis`` points from object to image in the Project frame (default: the sensor normal, towards the image). It
    orders the vertices and defines field angles and focus displacement. It stays fixed when elements are perturbed."""

    cfg = request.configuration.numerical
    library = MaterialLibrary(request.project.materials, cfg)
    scene, _ = lower_scene(request.project, cfg, library)
    key = OBSERVATION_PREFIX + observation_id
    if key not in scene.surface_index:
        raise SequentialError("OBSERVATION_UNKNOWN", f"no observation plane {observation_id!r} in the Engine request")
    image = scene.surfaces[scene.surface_index[key]]
    if scene.optic_axes or scene.gradients or scene.nonlinear:
        raise out_of_scope("a direct sequential route requires homogeneous, isotropic media")
    faces, obstacles = [], []
    for s in scene.surfaces:
        kind = s.interaction.kind
        if s is image or (kind == "observe" and not s.interaction.absorbing):
            continue
        if kind in ("refract", "aperture_stop"):
            faces.append(s)
        elif kind == "absorber" or kind == "observe":
            obstacles.append(s)
        else:
            raise out_of_scope(f"{s.surface_id}: a {kind} element is outside the direct refracting model")
    if not faces or len(faces) > cfg.max_interactions_per_path:
        raise out_of_scope("the train must have at least one surface and fit max_interactions_per_path")
    if optical_axis is None:
        axis = image.normal
        centre = np.mean([_vertex(s) for s in faces], axis=0)
        if float(dot(image.origin - centre, axis)) < 0:
            axis = -axis
    else:
        axis = np.asarray(optical_axis, dtype=np.float64)
        length = float(np.linalg.norm(axis))
        if not math.isfinite(length) or length <= cfg.zero_vector_tol:
            raise SequentialError("SENSOR_IMAGING_INVALID", "optical_axis must be a finite non-zero direction")
        axis = axis / length
    if abs(float(dot(image.normal, axis))) <= cfg.parallel_dot_tol:
        raise out_of_scope("the optical axis is parallel to the sensor plane")
    faces.sort(key=lambda s: float(dot(_vertex(s) - image.origin, axis)))
    media: list[str] = []
    for i, s in enumerate(faces):
        refracting = s.interaction.kind == "refract"
        problem = _rotational(s) if refracting else None if s.geometry == "plane" else "expected a planar stop"
        if problem is None and not apertures.bounded(s.aperture):
            problem = "a stop needs an aperture"
        if problem is None and s.aperture.holes:
            problem = "holes through a stop are outside the model"
        if problem is not None:
            raise out_of_scope(f"{s.surface_id}: {problem}")
        facing = float(dot(s.normal, axis))
        if abs(facing) <= cfg.parallel_dot_tol:
            raise out_of_scope(f"{s.surface_id}: the face is edge-on to the optical axis")
        s = faces[i] = with_solver_stats(s)
        before, after = (s.medium_neg, s.medium_pos) if facing > 0 else (s.medium_pos, s.medium_neg)
        if not media:
            media.append(before)
        if before != media[-1] or (not refracting and before != after):
            raise out_of_scope(f"{s.surface_id}: inconsistent sequence of propagation media")
        media.append(after)
    if media[0] != media[-1] or media[-1] != image.medium_pos:
        raise out_of_scope("the object and image must be in the same ambient medium")
    names = [s.surface_id for s in faces]
    if stop_surface_id is not None:
        if stop_surface_id not in names:
            raise SequentialError("STOP_UNKNOWN", f"stop_surface_id must name a face of the train: {names}")
        stop = names.index(stop_surface_id)
    else:
        stops = [i for i, s in enumerate(faces) if s.interaction.kind == "aperture_stop"]
        stop = stops[0] if len(stops) == 1 else None
    return SequentialTrain(cfg, library, image, axis, tuple(faces), tuple(media), tuple(obstacles), stop)


@dataclass(frozen=True)
class FieldFrame:
    """One field at infinity. ``direction`` is how its light travels. ``ex``, ``ey`` span planes across it."""

    direction: Array
    ex: Array
    ey: Array
    origin: Array

    def points(self, q: Array) -> Array:
        return self.origin + q[:, 0:1] * self.ex + q[:, 1:2] * self.ey

    def directions(self, count: int) -> Array:
        return np.broadcast_to(self.direction, (count, 3)).copy()


def azimuth_axes(train: SequentialTrain, reference: tuple[float, float, float] | None) -> tuple[Array, Array]:
    """Directions of azimuth 0 and 90 degrees across the optical axis, right-handed about it whichever way the sensor is turned."""

    raw = train.image.u_axis if reference is None else np.asarray(reference, dtype=np.float64)
    x = raw - float(dot(raw, train.axis)) * train.axis
    length = float(np.linalg.norm(x))
    if not math.isfinite(length) or length <= train.cfg.zero_vector_tol:
        raise SequentialError("SENSOR_IMAGING_INVALID", "the azimuth reference must not be parallel to the optical axis")
    x = x / length
    return x, np.cross(train.axis, x)


def field_frame(train: SequentialTrain, axes: tuple[Array, Array], angle_deg: float, azimuth_deg: float) -> FieldFrame:
    """Launch planes are perpendicular to the light, so every point of one plane has the same incident phase."""

    theta, phi = math.radians(angle_deg), math.radians(azimuth_deg)
    radial = _cardinal(math.cos(phi)) * axes[0] + _cardinal(math.sin(phi)) * axes[1]
    across = -_cardinal(math.sin(phi)) * axes[0] + _cardinal(math.cos(phi)) * axes[1]
    direction = math.cos(theta) * train.axis + math.sin(theta) * radial
    ex = math.cos(theta) * radial - math.sin(theta) * train.axis
    front = _vertex(train.faces[0])
    # Every point of the tilted launch frame lies upstream of the front-most bounded body.
    depth = float(dot(front - train.image.origin, train.axis)) - train.front
    back = (depth + train.launch_reach * math.sin(theta) - _UPSTREAM * train.front) / math.cos(theta)
    return FieldFrame(direction, ex, across, front - back * direction)


def _cardinal(value: float) -> float:
    """Exact zeros at multiples of 90 degrees, so opposite azimuths launch mirrored rays."""

    return 0.0 if abs(value) < np.finfo(float).eps else value


__all__ = ["LOSS_NAMES", "Continued", "FieldFrame", "Medium", "Rays", "SequentialError", "SequentialTrain", "azimuth_axes",
           "field_frame", "sequential_train"]
