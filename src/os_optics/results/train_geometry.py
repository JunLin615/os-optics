"""Certified geometry of an ordered refracting train: thicknesses, air gaps, clearances and profile validity.

``train_geometry(train)`` reads ``faces`` (refracting faces and aperture stops, object to image), ``media`` (one more than
the faces), ``image`` (the sensor plane), ``axis`` (unit, towards the image) and ``cfg``. It returns plain JSON facts in mm.
Limits such as a minimum edge thickness belong to the caller.

Every face is a surface of revolution about its own axis through its vertex, with the profile

    h(rho) = C rho^2 / (1 + S) + sum_n a_n rho^n,    S = sqrt(1 - K rho^2),    K = (1 + k) c^2,    C = c.

A sphere cap has ``c = -1/R`` along its cap axis. The *clear* face is the profile inside the clear aperture. The *mechanical*
face reaches the end of the mount: the profile continues there, or stops at ``profile_edge`` and holds its value as a flat
flange. A central obstruction is part of the glass, so the clear face is always the full disc.

**Certificates.** Each extremum is a value attained at a stated point together with a bound no point of the region can pass.
The region is divided into cells. On a cell of half width ``w`` about ``m``, Taylor's theorem gives

    f(m + t) >= f(m) + f'(m) t + b t^2 / 2,    b <= min f'' over the cell,

minimized over ``|t| <= w``. The polynomial's derivatives at ``m`` enclose its second derivative over the whole cell and the
conic's ``h'' = C / S^3`` is monotonic, so a narrow ring between two samples cannot escape. Cells that cannot improve the
attained value are dropped and the rest are divided. Near an equator (``S -> 0``) a monotonic bound replaces the parabola.
Bounds include the rounding of the evaluation. If the work limit is reached first the interval is still valid, only wider.

**One or two variables.** Two faces with a common axis are measured along that axis, where the separation depends on ``rho``
alone. A tilted rigid element therefore keeps its own thickness. Other pairs are measured along the train axis, where each
face is a graph ``z(x, y)`` and its rim projects to an ellipse. From a point inside both rims every ray crosses the common
region between ``lo(phi)`` and ``hi(phi)``, so cells in ``phi`` and ``tau = (rho - lo) / (hi - lo)`` fit the region exactly.
Along a ray the bound is the one above. With the unit normal ``n`` and vertex ``V`` of a face, its height varies with azimuth by

    |dz / d phi| <= rho (|n_xy| (1 + |g h|) + |g V_xy|) / (n_z - |h'| |n_xy|),    g = h' / rho,

which vanishes with the tilt and the decentre. A nearly coaxial pair therefore costs little more than a coaxial one.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from ..config import NumericalConfig
from ..math.exact_trig import atan2_deg
from ..math.vectors import correctly_rounded_sum, dot, transverse_basis
from ..optics import apertures
from ..optics.surfaces.conic import EQUATOR_ROUNDOFF
from ..optics.surfaces.freeform import radial_quadratic
from ..optics.surfaces.geometry import support_of
from ..scene.model import ApertureG, SurfaceG

Array = NDArray[np.float64]
Json = dict[str, Any]

#: Radial powers rho^0 .. rho^18 (the contract's eight even-asphere terms end at A18).
ORDERS = 19
#: Taylor coefficient i about m is sum_n C(n + i, i) a_(n+i) m^n.
SHIFT = np.minimum(np.add.outer(np.arange(ORDERS), np.arange(ORDERS)), ORDERS - 1)
BINOMIAL = np.array([[float(math.comb(n + i, i)) if n + i < ORDERS else 0.0 for i in range(ORDERS)] for n in range(ORDERS)])
ULP = float(np.finfo(float).eps)
#: Rounding allowance of one evaluation, in ulps of the sum of its absolute terms.
ROUNDING_ULPS = 32.0
#: Axes this close (offset in mm, sine of the angle) are one axis written in rounded coordinates.
COAXIAL_ROUNDOFF = 1e-11
#: Smallest width asked of a certified interval, for a run whose aperture tolerance is zero.
FINEST_MM = 1e-12
#: Interval width asked of a two-variable extremum whose sign is already clear.
SPATIAL_MM = 1e-5
#: Interval width asked of the tangent of a slope angle.
SLOPE_TOLERANCE = 1e-9
#: First division, number of refinements and most cells kept, for one and for two variables.
RADIAL_CELLS = 24
RADIAL_ROUNDS = 40
RADIAL_LIMIT = 4096
AZIMUTH_CELLS = 16
DEPTH_CELLS = 4
SPATIAL_ROUNDS = 40
SPATIAL_LIMIT = 16384
#: Centres of the four parts of a divided cell, in half widths.
QUARTERS = np.array([-0.75, -0.25, 0.25, 0.75])
#: A rim is described by its radius along rays from a point inside this share of its half axis.
STAR_MARGIN = 0.9
#: Cells whose model minimizer is evaluated in each round.
POLISHED = 24
NEWTON_STEPS = 48
#: A face is read as a graph along a direction while tan(slope) tan(tilt) and tan(slope) stay below these.
GRAPH_PRODUCT = 0.9
GRAPH_SLOPE = 100.0
BISECTIONS = 60
#: The slope angle of a profile that ends at its equator.
RIGHT_ANGLE_DEG = 90.0
#: Relative distance from a rim or a vertex at which an extremum is labelled as lying on it.
PLACE_TOLERANCE = 1e-7
#: Sampling of a stop opening that is not a centred circle.
OPENING_GRID = 41
OPENING_RINGS = 16
OPENING_STEPS = 8
OPENING_NUDGE = 1e-12
#: Media that count as a gap even when another ambient surrounds the train.
AMBIENT_MEDIA = frozenset({"air", "vacuum"})

CLEAR, OVERLAP, TOUCHING, UNRESOLVED, NOT_APPLICABLE = "CLEAR", "OVERLAP", "TOUCHING", "UNRESOLVED", "NOT_APPLICABLE"


class Train(Protocol):
    """What the geometry reads of a sequential train."""

    @property
    def faces(self) -> tuple[SurfaceG, ...]: ...
    @property
    def media(self) -> tuple[str, ...]: ...
    @property
    def image(self) -> SurfaceG: ...
    @property
    def axis(self) -> Array: ...
    @property
    def cfg(self) -> NumericalConfig: ...


# ------------------------------------------------------------------------------------------------ radial functions


def _root(kappa: float, r: Array) -> Array:
    arg = 1.0 - kappa * r * r
    return np.sqrt(np.where(arg > EQUATOR_ROUNDOFF, arg, 0.0))


def _conic(order: int, big_c: float, kappa: float, r: Array) -> Array:
    """Derivative 0 to 2 of ``C r^2 / (1 + S)``: each is monotonic for ``r >= 0``. Infinite at an equator."""
    s = _root(kappa, r)
    if order == 0:
        return big_c * r * r / (1.0 + s)
    return big_c * r / s if order == 1 else big_c / (s * s * s)


def _conic_range(order: int, big_c: float, kappa: float, a: Array, b: Array) -> tuple[Array, Array]:
    """Range over ``[a, b]`` of derivative ``order``. The third, ``3 C K r / S^5``, is bounded factor by factor."""
    if order < 3:
        x, y = _conic(order, big_c, kappa, a), _conic(order, big_c, kappa, b)
        return np.minimum(x, y), np.maximum(x, y)
    sa, sb = _root(kappa, a), _root(kappa, b)
    near, far = np.maximum(sa, sb), np.minimum(sa, sb)
    scale = 3.0 * big_c * kappa
    if scale == 0.0:
        return np.zeros_like(a), np.zeros_like(a)
    x, y = scale * a / near**5, scale * b / far**5
    return np.minimum(x, y), np.maximum(x, y)


@dataclass(frozen=True)
class _Radial:
    """``sum_n a_n r^n`` plus conic terms ``(C, K)``, each differentiated ``order`` times, on ``lo <= r <= hi``."""

    poly: Array
    conics: tuple[tuple[float, float], ...] = ()
    lo: float = 0.0
    hi: float = 0.0
    order: int = 0
    matrix: Array = field(init=False, repr=False)

    def __post_init__(self) -> None:
        used = np.flatnonzero(self.poly)
        n = int(used[-1]) + 1 if used.size else 1
        object.__setattr__(self, "matrix", self.poly[SHIFT[:n, :n]] * BINOMIAL[:n, :n])

    def taylor(self, r: Array) -> Array:
        """Taylor coefficients of the polynomial about every ``r``."""
        return np.vander(r, len(self.matrix), increasing=True) @ self.matrix

    def __call__(self, r: Array) -> Array:
        total = np.vander(r, len(self.matrix), increasing=True) @ self.matrix[:, 0]
        for big_c, kappa in self.conics:
            total = total + _conic(self.order, big_c, kappa, r)
        return total

    def at(self, r: float) -> float:
        return float(self(np.array([r]))[0])

    def rounding(self, r: Array) -> Array:
        """Evaluation error for radii up to ``r``. A rounded radicand moves ``S`` by at most ``min(sqrt(e), e / S)``."""
        size = np.vander(r, len(self.matrix), increasing=True) @ np.abs(self.matrix[:, 0])
        moved = np.zeros_like(r)
        for big_c, kappa in self.conics:
            s = _root(kappa, r)
            e = 4.0 * ULP * (1.0 + abs(kappa) * r * r)
            reach = abs(big_c) * (r * r if self.order == 0 else r)
            size = size + reach / (1.0 if self.order == 0 else s)
            moved = moved + reach * np.minimum(np.sqrt(e), e / s) / (np.square(1.0 + s) if self.order == 0 else s * s)
        return ROUNDING_ULPS * ULP * size + moved


def _parabola(g: Array, b: Array, w: Array | float) -> tuple[Array, Array]:
    """Minimum of ``g t + b t^2 / 2`` over ``|t| <= w`` and where it is attained."""
    end = np.where(g > 0.0, -w, w)
    t = np.where(b > 0.0, np.clip(-g / np.where(b > 0.0, b, 1.0), -w, w), end)
    return g * t + 0.5 * b * t * t, t


@dataclass(frozen=True)
class _Extreme:
    """An attained value, where, and the certified bound on its far side."""

    value: float
    bound: float
    at: tuple[float, ...]
    converged: bool

    def negated(self) -> _Extreme:
        return _Extreme(-self.value, -self.bound, self.at, self.converged)


def _minimum(pieces: Iterable[_Radial], tol: float) -> _Extreme:
    """Certified minimum of a piecewise radial function (module docstring, one variable)."""
    best, at, floor, converged = math.inf, 0.0, math.inf, True
    for f in pieces:
        w = (f.hi - f.lo) / (2.0 * RADIAL_CELLS)
        m = f.lo + w * (2.0 * np.arange(RADIAL_CELLS) + 1.0) if w > 0.0 else np.array([f.lo])
        for round_ in range(RADIAL_ROUNDS):
            a, b = np.maximum(m - w, f.lo), np.minimum(m + w, f.hi)
            t = f.taylor(m)
            i = np.arange(t.shape[1])
            spread = np.abs(t) * w**i
            value, slope = t[:, 0], t[:, 1] if len(i) > 1 else np.zeros_like(m)
            bend = 2.0 * t[:, 2] if len(i) > 2 else np.zeros_like(m)
            if w > 0.0:
                bend = bend - spread[:, 3:] @ (i[3:] * (i[3:] - 1.0)) / (w * w)
                wobble = spread[:, 2:] @ i[2:] / w
            else:
                wobble = np.zeros_like(m)
            down, up = slope - wobble, slope + wobble
            flat = value - spread[:, 1:].sum(axis=1)
            for big_c, kappa in f.conics:
                value = value + _conic(f.order, big_c, kappa, m)
                slope = slope + _conic_range(f.order + 1, big_c, kappa, m, m)[0]
                flat = flat + _conic_range(f.order, big_c, kappa, a, b)[0]
                lo, hi = _conic_range(f.order + 1, big_c, kappa, a, b)
                down, up = down + lo, up + hi
                bend = bend + _conic_range(f.order + 2, big_c, kappa, a, b)[0]
            drop, step = _parabola(slope, bend, w)
            x = np.concatenate((a, b, np.clip(m + np.where(np.isfinite(step), step, 0.0), a, b), m))
            y = np.concatenate((f(x[:3 * len(m)]), value))
            left, right = y[:len(m)], y[len(m):2 * len(m)]
            lower = np.fmax(flat, value + drop)
            lower = np.where(down >= 0.0, np.fmax(lower, left), np.where(up <= 0.0, np.fmax(lower, right), lower))
            lower = np.where(np.isnan(lower), -math.inf, lower)
            error = f.rounding(b)
            k = int(np.nanargmin(y))
            if y[k] < best:
                best, at = float(y[k]), float(x[k])
            keep = lower < best - tol
            if not keep.all():
                floor = min(floor, float(np.min((lower - error)[~keep])))
            if not keep.any():
                break
            if round_ + 1 == RADIAL_ROUNDS or np.count_nonzero(keep) > RADIAL_LIMIT:
                floor, converged = min(floor, float(np.min((lower - error)[keep]))), False
                break
            w *= 0.25
            m = (m[keep, None] + w * np.array([-3.0, -1.0, 1.0, 3.0])).ravel()
    return _Extreme(best, min(best, floor), (at,), converged)


def _maximum(pieces: Iterable[_Radial], tol: float) -> _Extreme:
    return _minimum([_combine([(-1.0, f)], f.lo, f.hi) for f in pieces], tol).negated()


def _combine(terms: Sequence[tuple[float, _Radial]], lo: float, hi: float, constant: float = 0.0, linear: float = 0.0) -> _Radial:
    """A weighted sum. Conics of one domain are added first, so equal faces cancel exactly."""
    poly = np.zeros(ORDERS)
    conics: dict[float, float] = {}
    for weight, f in terms:
        poly += weight * f.poly
        for big_c, kappa in f.conics:
            conics[kappa] = conics.get(kappa, 0.0) + weight * big_c
    poly[0] += constant
    poly[1] += linear
    return _Radial(poly, tuple((c, k) for k, c in conics.items() if c != 0.0), lo, hi, terms[0][1].order if terms else 0)


def _slope(f: _Radial, hi: float) -> _Radial:
    poly = np.zeros(ORDERS)
    poly[:-1] = f.poly[1:] * np.arange(1, ORDERS)
    return _Radial(poly, f.conics, 0.0, hi, 1)


# ------------------------------------------------------------------------------------------------ faces


def _vertex(s: SurfaceG) -> Array:
    return s.center + s.radius * s.cap_axis if s.geometry == "sphere" else s.origin


def _centred(ap: ApertureG) -> bool:
    return ap.shape == apertures.CIRCLE and not (ap.offset_u or ap.offset_v or ap.holes)


@dataclass(frozen=True)
class _Piece:
    """A smooth part of a face, ``lo <= rho <= hi`` about its own axis: the profile, a flat flange or part of a stop."""

    vertex: Array
    normal: Array
    u: Array
    height: _Radial

    @property
    def lo(self) -> float:
        return self.height.lo

    @property
    def hi(self) -> float:
        return self.height.hi

    def point(self, rho: float, direction: Array | None = None) -> Array:
        return self.vertex + rho * (self.u if direction is None else direction) + self.height.at(rho) * self.normal


@dataclass(frozen=True)
class _Region:
    """The parts of one face to compare. ``gap``: why they do not cover all of it (then no bound can be stated)."""

    pieces: tuple[_Piece, ...]
    gap: str | None = None
    # a stop opening that is not a centred circle: the pieces enclose it and these points are in it
    seeds: Array | None = None

    @property
    def reach(self) -> float:
        return max((p.hi for p in self.pieces), default=0.0)


class _Face:
    """One face in its own frame, with the reasons why a part of it cannot be used."""

    def __init__(self, surface: SurfaceG) -> None:
        s = self.surface = surface
        self.id = s.surface_id
        self.stop = s.interaction.kind == "aperture_stop"
        self.vertex, self.normal = _vertex(s), s.cap_axis if s.geometry == "sphere" else s.normal
        self.refused = self._refusal()
        curvature = -1.0 / s.radius if s.geometry == "sphere" and s.radius else s.curvature if s.geometry == "sag" else 0.0
        self.curvature, self.conic = curvature, s.conic if s.geometry == "sag" else 0.0
        self.kappa = (1.0 + self.conic) * curvature * curvature
        poly = np.zeros(ORDERS)
        if s.geometry == "sag":
            poly[2] = radial_quadratic(s) or 0.0
            poly[3:3 + 2 * len(s.odd_coefficients):2] = s.odd_coefficients
            poly[4:4 + 2 * len(s.coefficients):2] = s.coefficients
        self.profile = _Radial(poly, ((curvature, self.kappa),) if curvature else ())
        support = support_of(s)
        self.clear_radius = s.aperture_radius if s.geometry == "sphere" else s.aperture.p1
        self.support_radius = support.p1 if _centred(support) else None
        self.profile_radius = s.profile_edge.p1 if s.profile_edge is not None else self.support_radius
        self.domain = 1.0 / math.sqrt(self.kappa) if self.kappa > 0.0 else math.inf

    def _refusal(self) -> str | None:
        s = self.surface
        for bad, what in ((s.cylindrical, "a cylindrical profile"), (radial_quadratic(s) is None, "a freeform profile"),
                          (s.linear != 0.0, "an axicon term"), (s.facet is not None, "a facet mesh"),
                          (len(s.coefficients) > (ORDERS - 4 + 1) // 2, "more even-asphere terms than A18")):
            if bad:
                return f"{what} is not a conic or even-asphere surface of revolution"
        numbers = (*_vertex(s), *s.normal, s.radius, s.curvature, s.conic, *s.coefficients, *s.odd_coefficients, s.aperture.p1)
        if not all(map(math.isfinite, numbers)):
            return "the prescription holds a number that is not finite"
        if s.interaction.kind not in ("refract", "aperture_stop"):
            return f"{s.interaction.kind} is neither a refracting face nor an aperture stop"
        if self.stop:
            return None if s.geometry == "plane" else "an aperture stop has to be a plane"
        return None if _centred(s.aperture) else "the clear aperture is not a circle about the vertex"

    def radicand(self, r: float) -> float:
        """The smallest ``S^2`` for ``rho <= r``: at the edge of an ellipsoid or sphere, 1 at the vertex otherwise."""
        value = 1.0 - max(self.kappa, 0.0) * r * r
        return 0.0 if abs(value) <= EQUATOR_ROUNDOFF else value

    def piece(self, height: _Radial, lo: float, hi: float) -> _Piece:
        return _Piece(self.vertex, self.normal, self.surface.u_axis, _Radial(height.poly, height.conics, lo, hi))

    def clear(self) -> _Region:
        if self.refused:
            return _Region((), self.refused)
        r, gap = self.clear_radius, None
        if self.radicand(r) < 0.0:
            r, gap = self.domain, f"{self.id}: the profile ends at {self.domain:.6g} mm, inside the clear aperture"
        return _Region((self.piece(self.profile, 0.0, r),), gap)

    def mechanical(self) -> _Region:
        """The clear face, its mount ring and a flat flange beyond ``profile_edge``."""
        if self.refused:
            return _Region((), self.refused)
        if self.support_radius is None or self.profile_radius is None:
            clear = self.clear()
            return _Region(clear.pieces, clear.gap or f"{self.id}: the mount outline is not a circle about the vertex")
        r = self.profile_radius
        if self.radicand(r) < 0.0:
            return _Region((self.piece(self.profile, 0.0, self.domain),),
                           f"{self.id}: the profile ends at {self.domain:.6g} mm, inside the mechanical support")
        pieces = [self.piece(self.profile, 0.0, r)]
        if self.support_radius > r:
            flat = np.zeros(ORDERS)
            flat[0] = self.profile.at(r)
            pieces.append(self.piece(_Radial(flat), r, self.support_radius))
        return _Region(tuple(pieces))

    # ---- stops: an opening, and the opaque plate around it

    def opening(self) -> _Region:
        ap = self.surface.aperture
        if self.refused:
            return _Region((), self.refused)
        if not apertures.bounded(ap):
            return _Region(())
        if _centred(ap):
            return _Region((self.piece(self.profile, ap.obstruction, ap.p1),))
        u, v = _samples(ap)
        inside = apertures.inside(ap, u, v, 0.0)
        near, far = apertures.rho_range(ap)
        return _Region((self.piece(self.profile, near, far),), seeds=self._on_plane(u[inside], v[inside]))

    def plate(self) -> _Region:
        """Opaque material as declared: the mount ring or outline around the opening and a central obstruction."""
        ap = self.surface.aperture
        if self.refused:
            return _Region((), self.refused)
        if not apertures.bounded(ap):
            return _Region(())
        support = support_of(self.surface)
        if _centred(ap) and _centred(support):
            pieces = [self.piece(self.profile, 0.0, ap.obstruction)] if ap.obstruction > 0.0 else []
            if support.p1 > ap.p1:
                pieces.append(self.piece(self.profile, ap.p1, support.p1))
            return _Region(tuple(pieces))
        u, v = np.concatenate((_samples(support), _samples(ap)), axis=1)
        material = apertures.inside(support, u, v, 0.0) & ~apertures.inside(ap, u, v, 0.0)
        if not material.any():
            return _Region(())
        near = max(apertures.room(ap, 0.0, 0.0), 0.0) if ap.obstruction == 0.0 and not ap.holes else 0.0
        return _Region((self.piece(self.profile, near, apertures.rho_range(support)[1]),),
                       seeds=self._on_plane(u[material], v[material]))

    def _on_plane(self, u: Array, v: Array) -> Array:
        s = self.surface
        return self.vertex + u[:, None] * s.u_axis + v[:, None] * s.v_axis


def _samples(ap: ApertureG) -> tuple[Array, Array]:
    """Points across a region's bounding box, on copies of its outline and just outside it."""
    u0, u1, v0, v1 = apertures.bounds(ap)
    u, v = np.meshgrid(np.linspace(u0, u1, OPENING_GRID), np.linspace(v0, v1, OPENING_GRID))
    ring = np.array(apertures.ring(ap))
    share = np.arange(OPENING_STEPS)[:, None, None] / OPENING_STEPS
    ring = (ring + share * (np.roll(ring, -1, axis=0) - ring)).reshape(-1, 2)
    middle = np.array([ap.offset_u, ap.offset_v])
    scales = (*np.linspace(0.0, 1.0, OPENING_RINGS + 1)[1:-1], 1.0 - OPENING_NUDGE, 1.0 + OPENING_NUDGE)
    points = np.concatenate((np.column_stack((u.ravel(), v.ravel())), *(middle + scale * (ring - middle) for scale in scales)))
    return points[:, 0], points[:, 1]


# ------------------------------------------------------------------------------------------------ two lateral variables


class _Placed:
    """A piece as a graph ``z(x, y)`` in a measuring frame whose third axis is the measuring direction."""

    def __init__(self, piece: _Piece, frame: Array, origin: Array) -> None:
        n = frame @ piece.normal
        sign = 1.0 if n[2] > 0.0 else -1.0
        self.n, self.v = sign * n, frame @ (piece.vertex - origin)
        self.sine, self.cosine = math.hypot(n[0], n[1]), min(abs(float(n[2])), 1.0)
        limit = min(GRAPH_SLOPE, GRAPH_PRODUCT * self.cosine / self.sine if self.sine > 0.0 else math.inf)
        self.hi = piece.hi
        self._differentiate(piece, sign)
        twist, self.steepest = self._largest()
        self.complete = self.steepest <= limit
        if not self.complete:  # the part that is safely a graph along the measuring direction
            self.hi = self._gentle_radius(piece.height, limit)
            self._differentiate(piece, sign)
            twist, steepest = self._largest()
            self.steepest = min(steepest, limit)
        self.floor = self.cosine - self.steepest * self.sine
        self.gradient = (self.steepest * self.cosine + self.sine) / self.floor
        self.travel = 1.0 + self.sine * self.gradient  # own transverse travel per unit of lateral travel
        # |dz / d phi| <= turning rho about the frame's origin: only a tilt or an offset makes the height depend on azimuth
        offset = math.hypot(self.v[0], self.v[1])
        self.turning = (self.sine * (1.0 + 0.5 * (twist * self.hi) ** 2) + twist * offset) / self.floor

    def _differentiate(self, piece: _Piece, sign: float) -> None:
        self.lo = min(piece.lo, self.hi)
        self.height = _combine([(sign, piece.height)], self.lo, self.hi)
        powers = np.arange(2, ORDERS)
        over, bend = np.zeros(ORDERS), np.zeros(ORDERS)
        over[:-2], bend[:-2] = self.height.poly[2:] * powers, self.height.poly[2:] * powers * (powers - 1)
        self.over, self.bend = _Radial(over), _Radial(bend)  # h' / rho and h'' without the conic part

    def _largest(self) -> tuple[float, float]:
        """Certified upper bounds of ``|h' / rho|`` and ``|h'|``."""
        edges = np.linspace(0.0, self.hi, RADIAL_CELLS + 1)
        lo, hi = self._range(self.over, 1, edges[:-1], edges[1:])
        size = np.maximum(np.abs(lo), np.abs(hi))
        return float(np.max(size)), float(np.max(size * edges[1:]))

    def _range(self, f: _Radial, power: int, a: Array, b: Array) -> tuple[Array, Array]:
        """Enclosure over ``[a, b]`` of a polynomial plus the conic term ``C / S^power``."""
        c = f.taylor(0.5 * (a + b))
        spread = (np.abs(c[:, 1:]) * (0.5 * (b - a))[:, None] ** np.arange(1, c.shape[1])).sum(axis=1)
        lo, hi = c[:, 0] - spread, c[:, 0] + spread
        for big_c, kappa in self.height.conics:
            x, y = big_c / _root(kappa, a) ** power, big_c / _root(kappa, b) ** power
            lo, hi = lo + np.minimum(x, y), hi + np.maximum(x, y)
        return lo, hi

    @staticmethod
    def _gentle_radius(height: _Radial, limit: float) -> float:
        """A radius up to which the absolute slope terms, which grow outwards, sum to less than ``limit``."""
        def total(r: float) -> float:
            found = math.fsum(i * abs(float(height.poly[i])) * r ** (i - 1) for i in map(int, np.flatnonzero(height.poly[1:]) + 1))
            for big_c, kappa in height.conics:
                s = math.sqrt(max(1.0 - max(kappa, 0.0) * r * r, 0.0))
                found += abs(big_c) * r / s if s > 0.0 else math.inf
            return found

        lo, hi = 0.0, height.hi
        for _step in range(BISECTIONS):
            middle = 0.5 * (lo + hi)
            lo, hi = (middle, hi) if total(middle) <= limit else (lo, middle)
        return lo

    def rim(self, r: float) -> _Ellipse:
        """The projected circle ``rho = r`` of the face."""
        centre = (self.v + self.height.at(r) * self.n)[:2]
        if self.sine == 0.0:
            return _Ellipse(centre, np.eye(2) / r, r, 1.0)
        tilt = self.n[:2] / self.sine
        return _Ellipse(centre, np.stack((np.array([-tilt[1], tilt[0]]) / r, tilt / (r * self.cosine))), r, self.cosine)

    def __call__(self, p: Array) -> _Reading:
        """Heights at lateral points of the region, by Newton's method on the implicit graph. The residual over the
        smallest possible derivative bounds the remaining error. Beyond its end the profile continues along its tangent, so
        a step past the rim still sees a slope that belongs to the function."""
        n = self.n
        x, y = p[:, 0] - self.v[0], p[:, 1] - self.v[1]
        across = x * n[0] + y * n[1]
        depth = -across / n[2]
        for _step in range(NEWTON_STEPS):
            w = across + depth * n[2]
            t = np.stack((x - w * n[0], y - w * n[1], depth - w * n[2]))
            rho = np.sqrt((t * t).sum(axis=0))
            inner = np.minimum(rho, self.hi)
            over = self.over(inner)
            for big_c, kappa in self.height.conics:
                over = over + big_c / _root(kappa, inner)
            miss = w - self.height(inner) - over * inner * (rho - inner)
            over = np.where(rho > inner, over * inner / np.where(rho > inner, rho, 1.0), over)
            step = miss / (n[2] - over * t[2])
            depth = depth - step
            if np.max(np.abs(step), initial=0.0) <= 2.0 * ULP * (self.hi + np.max(np.abs(depth), initial=0.0)):
                break
        size = np.abs(self.v).sum() + np.abs(depth)
        error = (2.0 * np.abs(miss) + self.height.rounding(inner) + ROUNDING_ULPS * ULP * size) / self.floor
        normal = n[:, None] - over * t
        return _Reading(self.v[2] + depth, -normal[:2] / normal[2], rho, error, t)

    def curvature(self, at: _Reading, ray: Array, slope: Array, w: Array) -> tuple[Array, Array]:
        """Bounds of ``z''`` along lateral unit vectors ``ray``, within ``w`` of the readings.

        With ``t`` the own transverse position, ``D = (ray, z')`` and ``t' = D - (D.n) n``, differentiating ``n.r = h(|t|)``
        twice gives ``z'' (n_z - h' t_z / |t|) = h'' (|t'|^2 - q^2) + (h' / |t|) q^2`` with ``q = |t x t'| / |t|``.
        """
        n = self.n[:, None]
        d = np.concatenate((ray.T, slope[None, :]))
        d = d - (d * n).sum(axis=0) * n
        t = at.own
        cross = np.stack((t[1] * d[2] - t[2] * d[1], t[2] * d[0] - t[0] * d[2], t[0] * d[1] - t[1] * d[0]))
        a = np.clip(at.rho - self.travel * w, 0.0, self.hi)
        b = np.minimum(at.rho + self.travel * w, self.hi)
        (glo, ghi), (blo, bhi) = self._range(self.over, 1, a, b), self._range(self.bend, 3, a, b)
        gmax = np.maximum(np.abs(glo), np.abs(ghi))
        most = np.maximum(gmax, np.maximum(np.abs(blo), np.abs(bhi))) * self.travel**2 / self.floor
        speed, change = np.sqrt((d * d).sum(axis=0)), self.sine * most * w
        slow, fast = np.square(np.maximum(speed - change, 0.0)), np.square(speed + change)
        arm = np.sqrt((cross * cross).sum(axis=0)) + b * change
        side = np.where(a > 0.0, np.minimum(np.square(arm / np.where(a > 0.0, a, 1.0)), fast), fast)
        low = np.minimum(blo * slow, blo * fast) + np.minimum(glo - bhi, 0.0) * side
        high = np.maximum(bhi * slow, bhi * fast) + np.maximum(ghi - blo, 0.0) * side
        lean = np.minimum(gmax * b, self.steepest) * self.sine
        near, far = self.cosine - lean, self.cosine + lean
        return low / np.where(low < 0.0, near, far), high / np.where(high > 0.0, near, far)


@dataclass(frozen=True)
class _Reading:
    z: Array
    gradient: Array  # (2, N)
    rho: Array
    error: Array
    own: Array  # position across the face's own axis, (3, N)


@dataclass(frozen=True)
class _Ellipse:
    """``|E (p - centre)| <= 1`` with half axes ``r`` and ``r cosine``."""

    centre: Array
    gauge: Array
    r: float
    cosine: float

    @property
    def offset(self) -> float:
        return math.hypot(self.centre[0], self.centre[1])

    @property
    def star(self) -> bool:
        """Does every ray from the frame's origin cross the ellipse once?"""
        return self.offset < STAR_MARGIN * self.r * self.cosine

    @property
    def swing(self) -> float:
        """Bound of ``|d radius / d phi|``. With the boundary point ``P`` and normal ``m = E^T q`` it is
        ``radius |P x m| / P.m``, where ``P x m = centre x m + O(sine^2)`` and ``P.m = 1 + centre.m``."""
        push = self.offset / (self.r * self.cosine)
        return (self.offset + self.r) * (push + 0.5 * (1.0 - self.cosine * self.cosine) / self.cosine) / (1.0 - push)

    def measure(self, p: Array) -> Array:
        q = (p - self.centre) @ self.gauge.T
        return np.sqrt((q * q).sum(axis=1))

    def radius(self, ray: Array) -> Array:
        """Distance from the frame's origin (inside) to the boundary along unit vectors."""
        u, v = ray @ self.gauge.T, self.gauge @ self.centre
        a, b = (u * u).sum(axis=1), u @ v
        return (b + np.sqrt(b * b - a * (float(v @ v) - 1.0))) / a


@dataclass(frozen=True)
class _Couple:
    """Two graphs over a common region that every ray from the frame's origin meets in one interval."""

    front: _Placed
    rear: _Placed
    within: tuple[_Ellipse, ...]
    beyond: tuple[_Ellipse, ...]
    outer: tuple[bool, bool]  # does the front / rear piece end at the end of its face?

    def readings(self, p: Array) -> tuple[_Reading, _Reading]:
        return self.front(p), self.rear(p)

    def separation(self, p: Array) -> tuple[Array, Array]:
        """The gap at lateral points and a bound of its error."""
        front, rear = self.readings(p)
        return rear.z - front.z, front.error + rear.error

    def holds(self, p: Array) -> NDArray[np.bool_]:
        slack = ROUNDING_ULPS * ULP
        ok = np.ones(len(p), dtype=bool)
        for e in self.within:
            ok &= e.measure(p) <= 1.0 + slack
        for e in self.beyond:
            ok &= e.measure(p) >= 1.0 - slack
        return ok

    def closeness(self, p: Array) -> float:
        """1 on the rim of the common region of the two whole faces."""
        return max((float(e.measure(p)[0]) for e, last in zip(self.within, self.outer, strict=True) if last), default=0.0)


class _Search:
    """The best attained value and the lowest bound of the settled cells, shared by all parts of one region."""

    def __init__(self, tol: float, sign: float) -> None:
        self.finest, self.sign, self.best, self.floor, self.converged = tol, sign, math.inf, math.inf, True
        self.at: tuple[_Couple, Array] | None = None

    @property
    def tol(self) -> float:
        """Fine only while the sign is open: near zero the interval has to separate contact from overlap."""
        return max(self.finest, min(SPATIAL_MM, 0.5 * abs(self.best)))

    def offer(self, couple: _Couple, p: Array, value: Array, error: Array) -> None:
        """``value + error`` is surely reached. A height that has not converged can therefore not pass for an overlap."""
        value = value + error
        ok = np.flatnonzero(couple.holds(p) & (value < self.best))
        if ok.size:
            k = ok[int(np.argmin(value[ok]))]
            self.best, self.at = float(value[k]), (couple, p[k:k + 1])

    def result(self) -> _Extreme | None:
        if self.at is None:
            return None
        couple, p = self.at
        return _Extreme(self.sign * self.best, self.sign * min(self.best, self.floor), _place(couple, p), self.converged)

    def run(self, couple: _Couple, rim: bool) -> None:
        """Branch and bound over ``rho = lo(phi) + tau (hi(phi) - lo(phi))`` (module docstring, two variables). Along a rim
        ``tau = 1`` and only ends of whole faces count: the end of a profile inside its own flange is no rim."""
        inner, outer, limits = [e for e in couple.beyond if e.star], couple.within, ()
        if rim:
            outer = tuple(e for e, last in zip(couple.within, couple.outer, strict=True) if last)
            limits = tuple(e for e, last in zip(couple.within, couple.outer, strict=True) if not last)
        nearest = min(outer, key=lambda e: e.r + e.offset)  # kept whatever the rounding of its own two bounds
        outer = tuple(e for e in outer if e is nearest or e.r * e.cosine - e.offset <= nearest.r + nearest.offset)
        push = max((e.swing for e in inner), default=0.0), max(e.swing for e in outer)
        turning, gradient = couple.front.turning + couple.rear.turning, couple.front.gradient + couple.rear.gradient
        turns = math.pi / AZIMUTH_CELLS
        phi = turns * (2.0 * np.arange(AZIMUTH_CELLS) + 1.0)
        tau, wide = np.ones(1), 0.0
        if not rim:
            wide = 0.5 / DEPTH_CELLS
            tau = wide * (2.0 * np.arange(DEPTH_CELLS) + 1.0)
        phi, tau = (x.ravel() for x in np.meshgrid(phi, tau))
        turn, thick = np.full(len(phi), turns), np.full(len(phi), wide)
        for round_ in range(SPATIAL_ROUNDS):
            ray = np.stack((np.cos(phi), np.sin(phi)), axis=1)
            hi = np.min([e.radius(ray) for e in outer], axis=0)
            lo = np.max([e.radius(ray) for e in inner], axis=0) if inner else np.zeros(len(phi))
            live = lo - hi <= (push[0] + push[1]) * turn
            for e in limits:
                live &= hi - e.radius(ray) <= (push[1] + e.swing) * turn
            if not live.all():
                phi, tau, turn, thick, ray, lo, hi = (x[live] for x in (phi, tau, turn, thick, ray, lo, hi))
                if not len(phi):
                    return
            hi = np.maximum(hi, lo)  # an interval that vanishes within the cell keeps its lower end
            rho, w = lo + tau * (hi - lo), thick * (hi - lo)
            p = rho[:, None] * ray
            front, rear = couple.readings(p)
            value = self.sign * (rear.z - front.z)
            self.offer(couple, p, value, front.error + rear.error)
            slopes = [(x.gradient * ray.T).sum(axis=0) for x in (front, rear)]
            (alo, ahi), (blo, bhi) = (f.curvature(x, ray, s, w) for f, x, s in
                                      zip((couple.front, couple.rear), (front, rear), slopes, strict=True))
            bend, most = (blo - ahi, bhi - alo) if self.sign > 0.0 else (alo - bhi, ahi - blo)
            drop, step = _parabola(self.sign * (slopes[1] - slopes[0]), bend, w)
            shift = np.full(len(phi), max(push)) if inner else (tau + thick) * push[1]
            around = (turning * (rho + w + shift * turn) + gradient * shift) * turn
            lower = value + drop - around
            lower = np.where(np.isnan(lower), -math.inf, lower)
            if not rim:
                top = np.argsort(lower, kind="stable")[:POLISHED]
                q = (rho + step)[top, None] * ray[top]
                gap, error = couple.separation(q)
                self.offer(couple, q, self.sign * gap, error)
            keep = lower < self.best - self.tol
            if keep.any() and (round_ + 1 == SPATIAL_ROUNDS or np.count_nonzero(keep) > SPATIAL_LIMIT):
                self.converged = False
                keep = np.zeros_like(keep)
            if not keep.all():
                self.floor = min(self.floor, float(np.min((lower - front.error - rear.error)[~keep])))
            if not keep.any():
                return
            # divide the direction that costs more
            split = ~(0.5 * (most - bend) * step * step <= around)[keep]
            phi, tau, turn, thick = (np.repeat(x[keep][:, None], len(QUARTERS), axis=1) for x in (phi, tau, turn, thick))
            tau = np.where(split[:, None], tau + QUARTERS * thick, tau).ravel()
            phi = np.where(split[:, None], phi, phi + QUARTERS * turn).ravel()
            thick = np.where(split[:, None], 0.25 * thick, thick).ravel()
            turn = np.where(split[:, None], turn, 0.25 * turn).ravel()


def _place(couple: _Couple, p: Array) -> tuple[float, ...]:
    """Lateral position, both heights, the radius about the front face's axis and the closeness to an outer rim."""
    front, rear = couple.readings(p)
    return float(p[0, 0]), float(p[0, 1]), float(front.z[0]), float(rear.z[0]), float(front.rho[0]), couple.closeness(p)


# ------------------------------------------------------------------------------------------------ pairs


def _side(a: Array, b: Array) -> float:
    """Length of the part of ``a`` across the unit vector ``b``."""
    across = a - float(dot(a, b)) * b
    return math.sqrt(float(dot(across, across)))


def _number(x: float) -> float | None:
    return float(x) if math.isfinite(x) else None


def _vector(p: Array) -> list[float]:
    return [float(x) for x in p]


class _Pair:
    """Signed separation of two faces along one direction: positive when ``rear`` lies behind ``front``."""

    def __init__(self, front: _Face, rear: _Face, axis: Array, cfg: NumericalConfig) -> None:
        self.front, self.rear, self.cfg = front, rear, cfg
        self.tol = max(0.5 * cfg.aperture_edge_tol_mm, FINEST_MM)
        n = front.normal
        self.origin = front.vertex  # of the measuring frame
        self.common = _side(rear.normal, n) <= COAXIAL_ROUNDOFF and _side(rear.vertex - front.vertex, n) <= COAXIAL_ROUNDOFF
        self.direction = (n if float(dot(n, axis)) > 0.0 else -n) if self.common else axis
        self.centre = float(dot(rear.vertex - front.vertex, self.direction))
        e1, e2 = transverse_basis(self.direction[None, :], cfg.zero_vector_tol)
        self.frame = np.stack((e1[0], e2[0], self.direction))
        self.upright = min(abs(float(dot(f.normal, self.direction))) for f in (front, rear)) > cfg.parallel_dot_tol

    def compare(self, first: _Region, second: _Region, *, rims: bool = True, maximum: bool = True,
                beyond: tuple[_Face, float] | None = None) -> Json:
        """Extrema over the common lateral region of two sets of pieces. ``beyond``: only outside this face's radius."""
        gap = first.gap or second.gap
        if not first.pieces or not second.pieces:
            return {"status": UNRESOLVED if gap else NOT_APPLICABLE,
                    "reason": gap or "no material is declared here", "minimum": None}
        if not self.upright:
            return {"status": UNRESOLVED, "reason": "a face lies along the measuring direction", "minimum": None}
        concentric = beyond is None or _side(beyond[0].normal, self.front.normal) <= COAXIAL_ROUNDOFF \
            and _side(beyond[0].vertex - self.front.vertex, self.front.normal) <= COAXIAL_ROUNDOFF
        engine = self._coaxial if self.common and concentric else self._spatial
        lowest, highest, edges, partial = engine(first, second, rims, maximum, beyond)
        if lowest is None:
            return {"status": UNRESOLVED if gap or partial else NOT_APPLICABLE,
                    "reason": gap or partial or "the two regions do not face each other", "minimum": None}
        gap = gap or partial
        out: Json = {"status": self._status(lowest, gap is None), "minimum": self._report(lowest, gap is None, first, second)}
        if gap:
            out["reason"] = gap
        elif out["status"] == UNRESOLVED:
            out["reason"] = "the interval that holds the minimum contains zero"
        if maximum:
            out["maximum"] = self._report(highest, gap is None, first, second)
        if rims:
            out["edge"] = None if edges is None else {
                "minimum": self._report(edges[0], gap is None, first, second),
                "maximum": self._report(edges[1], gap is None, first, second)}
        return out

    def _status(self, lowest: _Extreme, covered: bool) -> str:
        edge = self.cfg.aperture_edge_tol_mm
        if lowest.value < -edge:
            return OVERLAP
        if not covered:
            return UNRESOLVED
        if lowest.value <= edge and lowest.bound >= -2.0 * edge - FINEST_MM:
            return TOUCHING
        return CLEAR if lowest.bound > 0.0 and lowest.value > edge else UNRESOLVED

    def _report(self, x: _Extreme | None, covered: bool, first: _Region, second: _Region) -> Json | None:
        if x is None:
            return None
        if len(x.at) == 1:  # found along a common axis
            rho = x.at[0]
            lateral = rho * self.front.surface.u_axis
            points = [_height_on(region, face, lateral, rho) for region, face in ((first, self.front), (second, self.rear))]
            ends = (max(min(p.lo for p in first.pieces), min(p.lo for p in second.pieces)), min(first.reach, second.reach))
            place = ("CENTRE" if rho <= PLACE_TOLERANCE * ends[1] else "EDGE" if rho >= (1.0 - PLACE_TOLERANCE) * ends[1]
                     else "INNER_EDGE" if rho <= ends[0] * (1.0 + PLACE_TOLERANCE) else "INTERIOR")
        else:
            xy = np.array(x.at[:2])
            rho, edge = x.at[4], x.at[5]
            points = [self.origin + self.frame.T @ np.array([*xy, z]) for z in x.at[2:4]]
            place = "EDGE" if edge >= 1.0 - PLACE_TOLERANCE else "CENTRE" if rho <= PLACE_TOLERANCE * first.reach else "INTERIOR"
        return {"value_mm": x.value, "bound_mm": _number(x.bound) if covered else None, "converged": x.converged and covered,
                "radius_mm": rho, "place": place, "front_point_mm": _vector(points[0]), "rear_point_mm": _vector(points[1])}

    def covered(self, first: _Region, second: _Region, face: _Face, radius: float) -> bool:
        """Does ``face`` hide one of the two regions entirely from the other, seen along the measuring direction?"""
        cover = self._rim(face, radius, self.origin)
        if cover is None:
            return False
        for region in (first, second):
            last = max(region.pieces, key=lambda p: p.hi)
            rim = _Placed(last, self.frame, self.origin).rim(last.hi)
            apart = math.hypot(*(rim.centre - cover.centre)[:2])
            if apart + rim.r <= cover.r * cover.cosine + self.cfg.aperture_edge_tol_mm:
                return True
        return False

    def _rim(self, face: _Face, radius: float, origin: Array) -> _Ellipse | None:
        """The outline of a face at ``radius``, or ``None`` when it is seen edge-on."""
        if abs(float(dot(face.normal, self.direction))) <= self.cfg.parallel_dot_tol:
            return None
        height = np.zeros(ORDERS)
        height[0] = face.mechanical().pieces[-1].height.at(radius)
        return _Placed(face.piece(_Radial(height), 0.0, radius), self.frame, origin).rim(radius)

    # ---- a common axis: one variable

    def _coaxial(self, first: _Region, second: _Region, rims: bool, maximum: bool, beyond: tuple[_Face, float] | None):
        inner = beyond[1] if beyond else 0.0
        signs = [1.0 if float(dot(f.normal, self.direction)) > 0.0 else -1.0 for f in (self.front, self.rear)]
        parts = []
        for a in first.pieces:
            for b in second.pieces:
                lo, hi = max(a.lo, b.lo, inner), min(a.hi, b.hi)
                if lo <= hi and (lo < hi or a.lo == a.hi or b.lo == b.hi):
                    parts.append(_combine([(signs[1], b.height), (-signs[0], a.height)], lo, hi, self.centre))
        if not parts:
            return None, None, None, None
        lowest = _minimum(parts, self.tol)
        highest = _maximum(parts, self.tol) if maximum else None
        seeds = first.seeds if first.seeds is not None else second.seeds
        if seeds is not None:
            rel = seeds - self.front.vertex
            rho = np.sqrt(np.maximum(dot(rel, rel) - dot(rel, self.direction) ** 2, 0.0))
            values = np.full(len(rho), np.nan)
            for f in parts:
                on = (rho >= f.lo) & (rho <= f.hi)
                values[on] = f(rho[on])
            lowest, highest = self._seeded(lambda i: (float(rho[i]),), values, lowest, highest)
            return lowest, highest, None, None
        last = max(parts, key=lambda f: f.hi)
        value, slack = last.at(last.hi), float(last.rounding(np.array([last.hi]))[0])
        edges = (_Extreme(value, value - slack, (last.hi,), True), _Extreme(value, value + slack, (last.hi,), True))
        return lowest, highest, edges if rims else None, None

    def _seeded(self, at: Callable[[int], tuple[float, ...]], values: Array, lowest: _Extreme | None,
                highest: _Extreme | None) -> tuple[_Extreme | None, _Extreme | None]:
        """Attained values from points of the actual opening, bounds from the disc or annulus that encloses it."""
        known = np.flatnonzero(np.isfinite(values))
        if not known.size or lowest is None:
            return None, None
        k = known[int(np.argmin(values[known]))]
        value = float(values[k])
        low = _Extreme(value, lowest.bound, at(int(k)), value - lowest.bound <= SPATIAL_MM)
        if highest is None:
            return low, None
        k = known[int(np.argmax(values[known]))]
        value = float(values[k])
        return low, _Extreme(value, highest.bound, at(int(k)), highest.bound - value <= SPATIAL_MM)

    # ---- a tilt or a decentre: two variables

    def _couples(self, first: _Region, second: _Region, beyond: tuple[_Face, float] | None) -> tuple[list[_Couple], str | None]:
        """Pairs of pieces placed about a point inside both faces, and why a part of the region is left out."""
        origin = self.front.vertex
        for _attempt in range(2):
            sides = [[_Placed(p, self.frame, origin) for p in region.pieces] for region in (first, second)]
            ends = [max(side, key=lambda p: p.hi) for side in sides]
            if min(p.hi for p in ends) <= 0.0:
                return [], "a face lies along the measuring direction"
            rims = [p.rim(p.hi) for p in ends]
            if all(e.offset <= STAR_MARGIN * STAR_MARGIN * e.r * e.cosine for e in rims):
                break
            # the middle of the overlap on the line of centres
            line = rims[1].centre - rims[0].centre
            length = math.hypot(line[0], line[1])
            if length >= rims[0].r + rims[1].r:
                return [], None
            middle = 0.5 * (max(-rims[0].r, length - rims[1].r) + min(rims[0].r, length + rims[1].r))
            origin = origin + (rims[0].centre + line * (middle / length)) @ self.frame[:2] if length > 0.0 else origin
        partial = None if all(p.complete for side in sides for p in side) else \
            "a face turns too steeply towards the measuring direction to be read along it everywhere"
        extra = []
        if beyond is not None:
            rim = self._rim(*beyond, origin)
            if rim is not None:
                extra.append(rim)
        couples = []
        for a in sides[0]:
            for b in sides[1]:
                if min(a.hi, b.hi) <= 0.0:
                    continue
                within = a.rim(a.hi), b.rim(b.hi)
                if not all(e.star for e in within):
                    return couples, "the common region is too narrow to search"
                beyonds = (*(p.rim(p.lo) for p in (a, b) if p.lo > 0.0), *extra)
                couples.append(_Couple(a, b, within, beyonds, (a.hi == ends[0].hi, b.hi == ends[1].hi)))
        self.origin = origin
        return couples, partial

    def _spatial(self, first: _Region, second: _Region, rims: bool, maximum: bool, beyond: tuple[_Face, float] | None):
        couples, partial = self._couples(first, second, beyond)
        if not couples:
            return None, None, None, partial

        def run(sign: float, rim: bool) -> _Extreme | None:
            nonlocal partial
            found = _Search(self.tol, sign)
            for couple in couples:
                if not rim or any(couple.outer):
                    found.run(couple, rim)
            if not rim and found.at is None and not found.converged:
                partial = partial or "the common region is too narrow to search"
            return found.result()

        lowest, highest = run(1.0, False), run(-1.0, False) if maximum else None
        seeds = first.seeds if first.seeds is not None else second.seeds
        if seeds is not None:
            p = (seeds - self.origin) @ self.frame.T[:, :2]
            values, owner = np.full(len(p), np.nan), np.zeros(len(p), dtype=int)
            for k, couple in enumerate(couples):
                on = np.flatnonzero(couple.holds(p) & np.isnan(values))
                if on.size:
                    gap, error = couple.separation(p[on])
                    values[on] = np.where(error <= self.tol, gap, np.nan)
                    owner[on] = k
            return *self._seeded(lambda i: _place(couples[owner[i]], p[i:i + 1]), values, lowest, highest), None, partial
        low, high = (run(1.0, True), run(-1.0, True)) if rims else (None, None)
        return lowest, highest, (low, high) if low is not None and high is not None else None, partial


def _height_on(region: _Region, face: _Face, lateral: Array, rho: float) -> Array:
    piece = min(region.pieces, key=lambda p: max(p.lo - rho, rho - p.hi, 0.0))
    return face.vertex + lateral + piece.height.at(rho) * face.normal


# ------------------------------------------------------------------------------------------------ one face


def _validity(face: _Face) -> Json:
    s = face.surface
    out: Json = {"surface_id": face.id, "geometry": s.geometry, "role": "APERTURE_STOP" if face.stop else "REFRACTING"}
    if face.refused:
        return {**out, "status": "UNSUPPORTED", "reason": face.refused}
    if face.stop:
        return {**out, "status": "VALID"}
    a2 = float(face.profile.poly[2])
    out.update(vertex_curvature_per_mm=face.curvature + 2.0 * a2, conic=face.conic, polynomial_terms=len(s.coefficients) + len(s.odd_coefficients) + (a2 != 0.0),
               highest_order=max(2 * len(s.coefficients) + 2 if s.coefficients else 2 if face.curvature or a2 else 0,
                                 2 * len(s.odd_coefficients) + 1 if s.odd_coefficients else 0),
               domain_radius_mm=_number(face.domain))
    reasons: list[str] = []
    steepest: Json = {}
    for name, radius, region in (("clear_aperture", face.clear_radius, face.clear()),
                                 ("mechanical_support", face.support_radius, face.mechanical())):
        # The profile has to exist up to its edge. A flat flange continues from there.
        reach = radius if name == "clear_aperture" else face.profile_radius
        part: Json = {"radius_mm": radius, "profile_radius_mm": reach}
        if reach is not None:
            part.update(defined=face.radicand(reach) >= 0.0, smallest_radicand=face.radicand(reach))
        else:
            part.update(defined=None, smallest_radicand=None)
        if region.gap:
            part["reason"] = region.gap
            reasons.append(region.gap)
        end = region.pieces[0].hi
        steepest = steepest if name == "mechanical_support" and end == face.clear_radius else _steepest(face, end)
        part["steepest_slope"] = dict(steepest)
        out[name] = part
    out["turning_points"] = _turning_points(face, face.clear().pieces[0].hi)
    defined = [out[name]["defined"] for name in ("clear_aperture", "mechanical_support")]
    out["status"] = "INVALID" if False in defined else "UNRESOLVED" if None in defined else "VALID"
    if reasons:
        out["reason"] = "; ".join(dict.fromkeys(reasons))
    return out


def _angle(tangent: float) -> float:
    return float(atan2_deg(np.float64(tangent), np.float64(1.0))) if math.isfinite(tangent) else RIGHT_ANGLE_DEG


def _steepest(face: _Face, r: float) -> Json:
    """Largest angle between the profile and the plane across its axis: attained, and a certified upper bound."""
    slope = _slope(face.profile, r)
    if face.curvature and face.radicand(r) == 0.0:
        return {"value_deg": RIGHT_ANGLE_DEG, "bound_deg": RIGHT_ANGLE_DEG, "radius_mm": r, "converged": True}
    up, down = _maximum([slope], SLOPE_TOLERANCE), _minimum([slope], SLOPE_TOLERANCE)
    x = up if up.value >= -down.value else down
    bound = max(up.bound, -down.bound)
    return {"value_deg": _angle(abs(x.value)), "bound_deg": max(_angle(bound), _angle(abs(x.value))), "radius_mm": x.at[0],
            "converged": up.converged and down.converged}


def _turning_points(face: _Face, r: float) -> Json:
    """Radii inside the aperture where the slope changes sign, all of them unless ``complete`` is false.

    The zeros of ``h' / rho = C / S + sum_n n a_n rho^(n-2)`` leave out the vertex. A cell without a zero in its range is
    done. A cell with a monotonic range holds one zero exactly when the ends have opposite signs.
    """
    poly = np.zeros(ORDERS)
    poly[:-2] = face.profile.poly[2:] * np.arange(2, ORDERS)
    # C / S of a parabola is the constant C, which can cancel the r^2 term.
    poly[0] += correctly_rounded_sum(big_c for big_c, kappa in face.profile.conics if kappa == 0.0)
    conics = tuple(c for c in face.profile.conics if c[1] != 0.0)
    if not conics and np.any(poly):
        first = int(np.flatnonzero(poly)[0])
        poly = np.concatenate((poly[first:], np.zeros(first)))
    f = _Radial(poly)

    def value(x: Array) -> Array:
        total = f(x)
        for big_c, kappa in conics:
            total = total + big_c / _root(kappa, x)
        return total

    radii: list[float] = []
    complete = True
    w = r / (2.0 * RADIAL_CELLS)
    m = w * (2.0 * np.arange(RADIAL_CELLS) + 1.0)
    if not np.any(poly) or len(np.flatnonzero(poly)) + len(conics) < 2:
        return {"radii_mm": [], "complete": True}  # one term keeps its sign
    for round_ in range(RADIAL_ROUNDS):
        a, b = m - w, np.minimum(m + w, r)
        t = f.taylor(m)
        i = np.arange(t.shape[1])
        spread = np.abs(t) * w**i
        reach, wobble = spread[:, 1:].sum(axis=1), spread[:, 2:] @ i[2:] / w
        slope = t[:, 1] if len(i) > 1 else np.zeros_like(m)
        lo, hi, down, up = t[:, 0] - reach, t[:, 0] + reach, slope - wobble, slope + wobble
        for big_c, kappa in conics:
            sa, sb = _root(kappa, a), _root(kappa, b)
            x, y = big_c / sa, big_c / sb
            lo, hi = lo + np.minimum(x, y), hi + np.maximum(x, y)
            x, y = big_c * kappa * a / np.maximum(sa, sb) ** 3, big_c * kappa * b / np.minimum(sa, sb) ** 3
            down, up = down + np.minimum(x, y), up + np.maximum(x, y)
        fa, fb = value(a), value(b)
        may = ~((lo > 0.0) | (hi < 0.0))
        single = may & ((down > 0.0) | (up < 0.0))
        for k in np.flatnonzero(single & ((fa <= 0.0) != (fb <= 0.0))):
            radii.append(_bisect(value, float(a[k]), float(b[k])))
        keep = may & ~single
        if not keep.any():
            break
        if round_ + 1 == RADIAL_ROUNDS or np.count_nonzero(keep) > RADIAL_LIMIT or w <= FINEST_MM:
            complete = False
            break
        w *= 0.25
        m = (m[keep, None] + w * np.array([-3.0, -1.0, 1.0, 3.0])).ravel()
    inside = sorted(x for x in radii if 0.0 < x < r)
    return {"radii_mm": inside, "sag_mm": [face.profile.at(x) for x in inside], "complete": complete}


def _bisect(value: Callable[[Array], Array], a: float, b: float) -> float:
    start = float(value(np.array([a]))[0]) <= 0.0
    for _step in range(BISECTIONS):
        middle = 0.5 * (a + b)
        if (float(value(np.array([middle]))[0]) <= 0.0) == start:
            a = middle
        else:
            b = middle
    return 0.5 * (a + b)


# ------------------------------------------------------------------------------------------------ the sensor plane


class _Sensor:
    """Distances along the train axis to the sensor's plane, taken as unbounded and possibly tilted."""

    def __init__(self, train: Train) -> None:
        s = train.image
        self.surface, self.axis, self.origin = s, train.axis, s.origin
        self.across = float(dot(s.normal, train.axis))
        self.usable = s.geometry == "plane" and abs(self.across) > train.cfg.parallel_dot_tol
        self.tol = max(0.5 * train.cfg.aperture_edge_tol_mm, FINEST_MM)

    def distance(self, p: Array) -> float:
        return float(dot(self.origin - p, self.surface.normal)) / self.across

    def extreme(self, region: _Region, sign: float) -> tuple[_Extreme, Array]:
        """Smallest (``sign = 1``) or largest distance from a face. It is linear in the point, so around a circle of radius
        ``rho`` it is extreme along one fixed azimuth and only ``rho`` remains."""
        first = region.pieces[0]
        n = self.surface.normal / self.across
        lean = float(dot(first.normal, n))
        side = n - lean * first.normal
        size = math.sqrt(float(dot(side, side)))
        direction = sign * side / size if size > COAXIAL_ROUNDOFF else first.u
        start = float(dot(self.origin - first.vertex, n))
        parts = [_combine([(-sign * lean, p.height)], p.lo, p.hi, sign * start, -size) for p in region.pieces]
        x = _minimum(parts, self.tol)
        rho = x.at[0]
        piece = min(region.pieces, key=lambda p: max(p.lo - rho, rho - p.hi, 0.0))
        return (x if sign > 0.0 else x.negated()), piece.point(rho, direction)

    def on_active_area(self, p: Array, tol: float) -> bool:
        s = self.surface
        area = s.interaction.active_aperture or s.aperture
        rel = p + self.distance(p) * self.axis - self.origin
        return bool(apertures.inside(area, dot(rel, s.u_axis)[None], dot(rel, s.v_axis)[None], tol)[0])


def _reading(x: _Extreme, point: Array, face: _Face, covered: bool) -> Json:
    return {"value_mm": x.value, "bound_mm": _number(x.bound) if covered else None, "converged": x.converged and covered,
            "surface_id": face.id, "point_mm": _vector(point), "radius_mm": x.at[0]}


def _pick(rows: list[Json], largest: bool) -> Json | None:
    """The extreme of several faces. Its bound has to hold for all of them."""
    if not rows:
        return None
    sign = -1.0 if largest else 1.0
    best = min(rows, key=lambda row: sign * row["value_mm"])
    bounds = [row["bound_mm"] for row in rows]
    bound = None if None in bounds else sign * min(sign * b for b in bounds)
    return {**best, "bound_mm": bound, "converged": all(row["converged"] for row in rows)}


def _axial(faces: list[_Face], sensor: _Sensor, edge: float) -> tuple[Json, Json]:
    """Track length and rear clearance."""
    glass = [f for f in faces if not f.stop]
    track: Json = {
        "definition": "distance along the train axis to the sensor plane",
        "first_vertex_mm": None, "first_vertex_surface_id": None, "front_most_refracting_point": None, "front_most_point": None}
    rear: Json = {
        "definition": "smallest signed distance along the train axis from a refracting face's mechanical support to the sensor plane",
        "status": UNRESOLVED, "minimum": None, "vertex_back_distance_mm": None, "vertex_surface_id": None, "faces": []}
    if not sensor.usable:
        reason = "the sensor is not a plane across the train axis"
        return {**track, "reason": reason}, {**rear, "reason": reason}
    if glass and all(math.isfinite(x) for f in (glass[0], glass[-1]) for x in f.vertex):
        track.update(first_vertex_mm=sensor.distance(glass[0].vertex), first_vertex_surface_id=glass[0].id)
        rear.update(vertex_back_distance_mm=sensor.distance(glass[-1].vertex), vertex_surface_id=glass[-1].id)
    far: list[tuple[_Face, Json]] = []
    reasons = []
    for f in faces:
        region = f.plate() if f.stop else f.mechanical()
        if f.stop and not region.pieces and not region.gap:
            region = f.opening()  # a stop without a declared plate still has a rim
        if region.gap:
            reasons.append(region.gap)
        if not region.pieces:
            continue
        enclosed = region.seeds is not None
        x, point = sensor.extreme(region, -1.0)
        far.append((f, {**_reading(x, point, f, region.gap is None), **({"encloses_opening": True} if enclosed else {})}))
        if not f.stop:
            x, point = sensor.extreme(region, 1.0)
            rear["faces"].append(_reading(x, point, f, region.gap is None))
    covered = not any(f.mechanical().gap for f in glass)
    track["front_most_refracting_point"] = _pick([row for f, row in far if not f.stop], True)
    track["front_most_point"] = _pick([row for _f, row in far], True)
    least = rear["minimum"] = _pick(rear["faces"], False)
    if not covered:
        for reading in (least, track["front_most_refracting_point"], track["front_most_point"]):
            if reading is not None:
                reading.update(bound_mm=None, converged=False)
        rear["reason"] = "; ".join(dict.fromkeys(f.mechanical().gap or "" for f in glass if f.mechanical().gap))
    if reasons:
        track["reason"] = "; ".join(dict.fromkeys(reasons))
    if least is None:
        rear.setdefault("reason", "no refracting face")
        return track, rear
    value, bound = least["value_mm"], least["bound_mm"]
    if value < -edge:
        rear["status"] = OVERLAP
        rear["on_active_area"] = sensor.on_active_area(np.array(least["point_mm"]), edge)
    elif bound is not None:
        rear["status"] = TOUCHING if value <= edge else CLEAR if bound > 0.0 else UNRESOLVED
    return track, rear


# ------------------------------------------------------------------------------------------------ the whole train


def _worst(*states: str) -> str:
    order = (OVERLAP, UNRESOLVED, TOUCHING, CLEAR, NOT_APPLICABLE)
    return min(states, key=order.index)


def _head(front: _Face, rear: _Face, pair: _Pair) -> Json:
    return {"front_surface_id": front.id, "rear_surface_id": rear.id,
            "measured_along": "COMMON_AXIS" if pair.common else "TRAIN_AXIS", "direction": _vector(pair.direction)}


def _gap(front: _Face, rear: _Face, medium: str, ambient: set[str], axis: Array, cfg: NumericalConfig) -> Json:
    pair = _Pair(front, rear, axis, cfg)
    clear = pair.compare(front.clear(), rear.clear())
    whole = front.mechanical(), rear.mechanical()
    same = all(len(m.pieces) == 1 and c.pieces and m.pieces[0].hi == c.pieces[0].hi and m.gap == c.gap
               for m, c in zip(whole, (front.clear(), rear.clear()), strict=True))
    mechanical = clear if same else pair.compare(*whole)
    return {**_head(front, rear, pair), "kind": "AIR" if medium in ambient else "ELEMENT", "medium": medium,
            "centre_mm": _number(pair.centre), "status": _worst(clear["status"], mechanical["status"]),
            "clear_aperture": clear, "mechanical_support": mechanical}


def _stop_gap(front: _Face, rear: _Face, axis: Array, cfg: NumericalConfig) -> Json:
    """A stop against one neighbour. Glass may pass through the opening. It may not meet the plate."""
    pair = _Pair(front, rear, axis, cfg)
    stop = front if front.stop else rear
    glass = rear if front.stop else front

    def ordered(plane: _Region, other: _Region) -> Json:
        return pair.compare(plane, other) if stop is front else pair.compare(other, plane)

    opening = ordered(stop.opening(), glass.clear())
    if opening["status"] == OVERLAP:
        opening["status"] = "CROSSES_OPENING"
    plate = ordered(stop.plate(), glass.mechanical())
    return {**_head(front, rear, pair), "stop_surface_id": stop.id, "centre_mm": _number(pair.centre), "status": plate["status"],
            "opening": opening, "plate": plate}


def _nonadjacent(faces: list[_Face], axis: Array, cfg: NumericalConfig) -> list[Json]:
    """Faces, or a stop's plate and a face, that meet where no face between them reaches. The consecutive gaps and the
    stops' own neighbours say nothing there. A face between two others that hides one of them orders them by its own gaps."""
    out = []
    for i, front in enumerate(faces):
        for j in range(i + 2, len(faces)):
            rear, between = faces[j], [f for f in faces[i + 1:j] if not f.stop]
            if not between or (front.stop and rear.stop):
                continue
            widest = max(between, key=lambda f: f.support_radius or 0.0)
            regions = [f.plate() if f.stop else f.mechanical() for f in (front, rear)]
            radii = [region.reach if f.stop and region.pieces else None if f.stop else f.support_radius
                     for f, region in zip((front, rear), regions, strict=True)] + [widest.support_radius]
            if any(f.refused for f in (front, rear, *between)) or None in radii:
                continue
            pair = _Pair(front, rear, axis, cfg)
            if pair.upright and any(pair.covered(*regions, f, f.support_radius) for f in between if f.support_radius):
                continue
            found = pair.compare(*regions, rims=False, maximum=False, beyond=(widest, radii[2]))
            out.append({**_head(front, rear, pair), "outside_surface_id": widest.id, "status": found["status"],
                        "mechanical_support": found})
    return out


def _obscuration(faces: list[_Face]) -> Json:
    central, shaped = [], []
    for f in faces:
        ap = f.surface.aperture
        role = "APERTURE_STOP" if f.stop else "REFRACTING"
        if ap.obstruction > 0.0:
            central.append({"surface_id": f.id, "role": role, "radius_mm": ap.obstruction, "clear_radius_mm": ap.p1,
                            "area_fraction": (ap.obstruction / ap.p1) ** 2})
        if not _centred(ap):
            shaped.append({"surface_id": f.id, "role": role, "aperture": apertures.describe(ap)})
    return {"central": central, "noncircular_or_decentred": shaped}


#: Contacts that no status covers: the sides of elements between their rims, and one stop's plate against another's.
NOT_COMPARED = ("ELEMENT_SIDES", "STOP_PLATE_PAIRS")


def _summary(geometry: Json) -> Json:
    conflicts, unresolved, touching = [], [], []

    def file(kind: str, status: str, ids: list[str], found: Json) -> None:
        row = {"kind": kind, "surface_ids": ids}
        if status == OVERLAP:
            conflicts.append({**row, "evidence": found["minimum"]})
        elif status == UNRESOLVED:
            unresolved.append({**row, "reason": found.get("reason"), "minimum": found.get("minimum")})
        elif status == TOUCHING:
            touching.append(row)

    for gap in geometry["gaps"]:
        parts = [gap["mechanical_support"], gap["clear_aperture"]]
        found = min(parts, key=lambda part: _rank(part["status"]))
        file(gap["kind"], gap["status"], [gap["front_surface_id"], gap["rear_surface_id"]], found)
    for gap in geometry["stops"]:
        file("STOP_PLATE", gap["status"], [gap["front_surface_id"], gap["rear_surface_id"]], gap["plate"])
    for gap in geometry["nonadjacent"]:
        file("NONADJACENT", gap["status"], [gap["front_surface_id"], gap["rear_surface_id"]], gap["mechanical_support"])
    rear = geometry["rear_clearance"]
    ids = [rear["minimum"]["surface_id"]] if rear["minimum"] else []
    if rear["status"] == OVERLAP and not rear["on_active_area"]:
        file("SENSOR_PLANE", UNRESOLVED, ids, {**rear, "reason": "glass crosses the sensor's plane outside its declared active area"})
    else:
        file("SENSOR_PLANE", rear["status"], ids, rear)
    invalid = [{"surface_id": row["surface_id"], "status": row["status"], "reason": row.get("reason")}
               for row in geometry["surface_validity"] if row["status"] != "VALID"]
    status = "CONFLICT" if conflicts else "INVALID_SURFACE" if any(row["status"] == "INVALID" for row in invalid) \
        else UNRESOLVED if unresolved or invalid else CLEAR
    return {"status": status, "proven_conflicts": conflicts, "unresolved": unresolved, "touching": touching,
            "invalid_surfaces": invalid, "not_compared": list(NOT_COMPARED)}


def _rank(status: str) -> int:
    return (OVERLAP, UNRESOLVED, TOUCHING, CLEAR, NOT_APPLICABLE).index(status)


def train_geometry(train: Train) -> Json:
    """Geometry of an ordered refracting train as plain JSON values (mm and degrees), without judging it.

    An extremum gives ``value_mm`` (attained at the stated points) and ``bound_mm`` (certified: no point of the region lies
    below a minimum's bound or above a maximum's). ``bound_mm`` is null where part of the region has no defined surface.
    ``status`` is OVERLAP for an attained separation below zero, CLEAR for a positive bound, TOUCHING within the aperture
    tolerance and UNRESOLVED otherwise. Compare a limit with ``bound_mm`` to prove that it is met and with ``value_mm`` to
    prove that it is not. The statuses compare faces and stop plates. ``summary.not_compared`` names the contacts they leave out.
    """
    cfg, axis = train.cfg, train.axis
    faces = [_Face(s) for s in train.faces]
    ambient = {*AMBIENT_MEDIA, *train.media[:1], *train.media[-1:]}
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        track, rear = _axial(faces, _Sensor(train), cfg.aperture_edge_tol_mm)
        gaps, stops = [], []
        previous: int | None = None
        for i, face in enumerate(faces):
            if face.stop:
                continue
            if previous is not None:
                gaps.append(_gap(faces[previous], face, train.media[previous + 1], ambient, axis, cfg))
            previous = i
        for i, face in enumerate(faces):
            if not face.stop:
                continue
            before = next((f for f in faces[:i][::-1] if not f.stop), None)
            after = next((f for f in faces[i + 1:] if not f.stop), None)
            stops += [_stop_gap(before, face, axis, cfg)] if before else []
            stops += [_stop_gap(face, after, axis, cfg)] if after else []
        geometry: Json = {
            "length_unit": "mm", "axis": _vector(axis), "track_length": track, "rear_clearance": rear, "gaps": gaps, "stops": stops,
            "nonadjacent": _nonadjacent(faces, axis, cfg), "surface_validity": [_validity(f) for f in faces],
            "obscuration": _obscuration(faces)}
    geometry["summary"] = _summary(geometry)
    return geometry
