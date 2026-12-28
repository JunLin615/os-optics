"""Where a beam's light can be, piece by piece: the proof behind the ghost analysis's power bound (``results.ghost_trace``).

A beam's light is a distribution over rays. A paraxial Gaussian beam's is a Gaussian in position and direction together: on
each of its axes a ray lies ``X w0`` off the waist with the slope ``T theta0`` (``w0`` the waist radius, ``theta0`` the far-field
half angle), and ``X`` and ``T`` are independent with the density ``exp(-2 X^2) exp(-2 T^2)``. ``seed`` cuts that distribution
into cells: on each axis one of the two is resolved (``T`` where the first surface lies beyond the Rayleigh range, else ``X``),
the plane of the two resolved coordinates is cut into rings and sectors (``RING_EDGES``, ``SECTORS``), and the other two stay
within ``REACH`` radii. The light beyond ``REACH`` in either plane is ``TAIL_SHARE`` of the beam.

A cell is a centre ray, a radius ``a`` and an angle ``b`` that hold every ray of the cell: each passes within ``a`` of the
centre ray's point and goes within ``b`` of its direction. The centre ray is traced through the actual surfaces, and ``a`` and
``b`` grow by bounds that hold for the whole cell:

* after a length ``L`` a ray of the cell passes within ``delta = a + L b`` of the centre ray's hit;
* on a surface whose unit normal changes by at most ``K`` per mm (``bending``: 0 for a plane, ``1 / R`` for a sphere, the
  largest second derivative of the sag for a conic or an even asphere), met by the centre ray at the angle ``theta``, let
  ``u = theta + b``. A ray that hits ``e`` away from the centre hit has its hit's direction seen from there within
  ``asin(K e / 2)`` of the tangent plane and itself lies within ``u`` of the normal, so ``e cos(u + asin(K e / 2)) <= delta``. With
  ``psi = asin(sin u + K delta) - u`` this gives ``e <= delta / cos(u + psi / 2)`` and a normal within ``psi`` of the centre
  hit's. (The inequality has a second branch at large ``e``; the rays of a cell are connected, so none of them jumps there.)
  Where ``sin u + K delta`` reaches 1 the cell is lost;
* it meets the surface at an angle of incidence within ``b + psi`` of the centre ray's, which bounds the interface's
  reflectance and transmittance for all of the cell's light (``coefficients``);
* behind it the angle is at most ``b + 2 psi`` after a reflection. After a refraction from index ``n1`` into ``n2`` it is at most
  ``max(m, m c) b + |1 - m c| psi`` with ``m = n1 / n2`` and ``c = cos(i) / cos(t)`` at the largest angle of incidence: Snell's
  law turns the refracted ray by at most those factors when the ray and when the normal turns, and both grow with the angle.

The power a cell carries is an upper bound: a surface multiplies it by the largest coefficient over the cell's angles, and an
aperture takes nothing from a cell that may pass it in part. The light a beam's path may lose without the trace noticing is
entered whole: a lost cell, a cell that may pass beside the surface the path meets, and a cell that may meet another surface
first (``may_meet``), or that surface at another point (``may_cross_before``). The light takes the ray model of the trace: diffraction at an aperture's edge is not part of it.

Where a cell's light starts and ends also bounds what it may meet. Behind a surface it met, every ray of a cell starts on that
surface's support; where every hit on the surface ahead lies inside its support, every ray goes straight on to it. A sphere's
support is its cap: within the reach of the cap's axis and above the equator, which bounds it too where the reach exceeds the
radius. A hit ``e`` from the centre hit lies at least the centre hit's height less ``e`` above the equator; where that may be
below it, a ray may miss the cap and go on, so its leg is not bounded by the surface (``Meeting.advance`` inf). A support lies
in the cylinder of its reach ``r`` about the surface's own axis, over its extent ``2 h`` along it, so along a unit axis at the
angle ``gamma`` to that one it spans at most ``h |cos gamma| + r sin gamma`` about the cylinder's centre (``_span``). A straight
way never leaves the range its two ends span along an axis, so a ray that starts within one span and ends within another does
not meet a surface whose clear aperture lies wholly beyond both along its axis; a ray that starts within a span and goes on away
from it along the axis does not meet one wholly beyond that span.

Arithmetic: ``+ - x /`` and ``sqrt`` elementwise, and ``math.exact_trig``: identical bits in every runtime.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..config import NumericalConfig
from ..math.exact_trig import atan2, cos_sin, exp
from ..math.vectors import correctly_rounded_sum, dot, norm, normalize
from ..optics import apertures
from ..optics.gaussian import GState
from ..optics.materials.library import MaterialLibrary
from ..optics.surfaces import reflect_dir, refract
from ..optics.surfaces.geometry import Hits, intersect, support_of
from ..optics.surfaces.interaction import thin_lens_dir
from ..optics.surfaces.sag import domain_radius, sag_bounds
from ..scene.model import ApertureG, SurfaceG
from ..validation.resonance import _coefficients

Array = NDArray[np.float64]
Mask = NDArray[np.bool_]

#: The rings (whitened beam radii) and the sectors per ring that cut the plane of the resolved coordinates into cells.
RING_EDGES = (*(0.125 * k for k in range(24)), 3.0, 3.25, 3.5, 3.75, 4.0)
SECTORS = 48
#: The cells reach this many whitened radii in either plane; the light beyond, ``exp(-2 REACH^2)`` in each, is ``TAIL_SHARE``.
REACH = RING_EDGES[-1]
TAIL_SHARE = 2.0 * float(exp(np.array([-2.0 * REACH * REACH]))[0])
#: A coating's largest coefficients are read over ranges of angles widened to this many equal steps of the beam's whole range.
COATING_STEPS = 32
#: The rounding a span along an axis (``_span``) allows for, relative to the lengths it is computed from.
SPAN_ROUNDING = 1e-12
_HALF_PI = 0.5 * math.pi


@dataclass(frozen=True)
class Meeting:
    """How a set of cells meets a surface, row by row: the centre ray's length to it (inf: it misses the support), hit and
    normal there, its angle of incidence, the bounds ``e``, ``psi`` and ``delta`` of the module docstring, and whether they hold."""

    t: Array
    point: Array
    normal: Array
    angle: Array
    e: Array
    psi: Array
    delta: Array
    advance: Array  # how far ahead of the centre hit, along the centre ray, the cell's hits may lie (inf: some ray may miss it)
    placed: Mask
    aperture_room: Array  # how far inside the clear aperture the centre hit lies (negative: outside)
    support_room: Array  # the same for the surface's support (clear aperture and mount ring)

    def rows(self, keep: Mask) -> Meeting:
        return Meeting(*(getattr(self, name)[keep] for name in self.__dataclass_fields__))


@dataclass
class LightCells:
    """The cells of one beam (module docstring): centre rays ``o``, ``d``, radii ``a`` (mm), angles ``b`` (rad), the most power
    each carries (W) and its share of the Gaussian distribution it was cut from. ``start``: the surface they left (``None``: a
    source); ``back``: how far behind the centre ray's start, along it, the cell's rays may start (mm; ``None``: ``a``).
    ``located`` False: only the power is known (light in a crystal or a gradient-index medium). ``on_start``: the light the cells
    carry starts on ``start``, within its support (cells behind a surface they met; not cells cut from a Gaussian state)."""

    o: Array
    d: Array
    a: Array
    b: Array
    power_W: Array
    share: Array
    start: SurfaceG | None = None
    located: bool = True
    met: Meeting | None = None
    back: Array | None = None
    on_start: bool = False
    # A cell entered whole as possibly leaving the path already bounds its downstream light.
    # Replace the mask on each leg so reflected and transmitted children can share it at birth.
    counted: Mask | None = None

    @property
    def total_W(self) -> float:
        return correctly_rounded_sum(self.power_W.tolist())

    def rows(self, keep: Mask) -> LightCells:
        return LightCells(self.o[keep], self.d[keep], self.a[keep], self.b[keep], self.power_W[keep], self.share[keep], self.start,
                          back=None if self.back is None else self.back[keep], on_start=self.on_start,
                          counted=None if self.counted is None else self.counted[keep])

    def hull(self) -> LightCells:
        """One wide cell about the first row that holds the rays of all of them."""
        axis = self.d[:1]
        along = dot(self.d, axis)
        turned = atan2(norm(self.d - along[:, None] * axis), along)
        return LightCells(self.o[:1], axis, np.max(norm(self.o - self.o[0]) + self.a, keepdims=True),
                          np.max(turned + self.b, keepdims=True), self.power_W[:1], self.share[:1], self.start, on_start=self.on_start)

    def keep(self, rows: Mask) -> None:
        self.o, self.d, self.a, self.b = self.o[rows], self.d[rows], self.a[rows], self.b[rows]
        self.power_W, self.share = self.power_W[rows], self.share[rows]
        self.met = None if self.met is None else self.met.rows(rows)
        self.back = None if self.back is None else self.back[rows]
        self.counted = None if self.counted is None else self.counted[rows]


def whole(power_W: float) -> LightCells:
    """A beam's light before it is cut into cells: one row that is not located."""
    one = np.ones(1)
    return LightCells(np.zeros((1, 3)), np.zeros((1, 3)), one, one, one * power_W, one, located=False)


def seed(cells: LightCells, origin: Array, direction: Array, g: GState, ahead_mm: float, start: SurfaceG | None) -> LightCells:
    """The light ``cells`` cut anew from the Gaussian beam ``g`` whose chief ray leaves ``origin`` along ``direction`` and meets
    its next surface ``ahead_mm`` on. Every part of the beam carries at most the largest ratio of power to share found in
    ``cells``, so the new cells carry their shares times that ratio."""
    ratio = float(np.max(cells.power_W / cells.share)) if cells.power_W.size else 0.0
    edges = np.array(RING_EDGES)
    inner, outer = edges[:-1], edges[1:]
    middle = 0.5 * (inner + outer)
    cos_half, _ = cos_sin(np.array([math.pi / SECTORS]))
    # (the point of a cell farthest from its centre is one of its corners)
    size = np.sqrt(np.maximum(middle * middle + outer * outer - 2.0 * middle * outer * cos_half,
                              middle * middle + inner * inner - 2.0 * middle * inner * cos_half))
    share = (exp(-2.0 * inner * inner) - exp(-2.0 * outer * outer)) / SECTORS
    cos_phi, sin_phi = cos_sin(np.arange(SECTORS, dtype=np.float64) * (2.0 * math.pi / SECTORS))
    count = middle.size
    u, v = np.repeat(middle, SECTORS) * np.tile(cos_phi, count), np.repeat(middle, SECTORS) * np.tile(sin_phi, count)
    size, share = np.repeat(size, SECTORS), np.repeat(share, SECTORS)
    offsets, slopes, resolved, free = [], [], [], []
    for axis, coordinate in (("x", u), ("y", v)):
        w0, theta0, z = g.waist_radius(axis), g.far_field_half_angle(axis), g.waist_distance(axis)
        if abs(z + ahead_mm) > g.rayleigh(axis):  # (the direction is resolved, the position at the waist free)
            offsets.append(z * theta0 * coordinate)
            slopes.append(theta0 * coordinate)
            resolved.append((abs(z) * theta0, theta0))
            free.append((w0, 0.0))
        else:
            offsets.append(w0 * coordinate)
            slopes.append(0.0 * coordinate)
            resolved.append((w0, 0.0))
            free.append((abs(z) * theta0, theta0))
    o = origin + offsets[0][:, None] * g.bx + offsets[1][:, None] * g.by
    d, _ = normalize(direction + slopes[0][:, None] * g.bx + slopes[1][:, None] * g.by, 0.0)
    a = max(r[0] for r in resolved) * size + REACH * max(f[0] for f in free)
    b = max(r[1] for r in resolved) * size + REACH * max(f[1] for f in free)
    return LightCells(o, d, a, b, share * ratio, share, start)


# ------------------------------------------------------------------------------------------------ surfaces


def _reach(surf: SurfaceG, *, clear: bool = False) -> float:
    """The largest distance from the surface's axis to a point of its support, or of its clear aperture (inf: unbounded)."""
    if surf.geometry == "sphere":
        return surf.aperture_radius + (0.0 if clear else surf.mount_margin)
    region = surf.aperture if clear else support_of(surf)
    return apertures.rho_range(region)[1] if apertures.bounded(region) else math.inf


def bending(surf: SurfaceG) -> float:
    """The most the surface's unit normal changes per mm between two points of its support (inf: not bounded here -- a
    two-variable shape or an axicon). A sag ``z(rho)`` of revolution (or a cylinder's) has the second derivatives ``z''`` and
    ``z' / rho``, and its unit normal turns no faster than its slope changes."""
    if surf.geometry == "plane":
        return 0.0
    if surf.geometry == "sphere":
        return 1.0 / surf.radius
    if surf.freeform is not None or surf.linear != 0.0:
        return math.inf
    rho = min(_reach(surf), domain_radius(surf))
    if surf.curvature == 0.0 and not surf.coefficients and not surf.odd_coefficients:
        return 0.0
    if not math.isfinite(rho):
        return math.inf
    root2 = min(1.0, 1.0 - (1.0 + surf.conic) * surf.curvature * surf.curvature * rho * rho)
    if root2 <= 0.0:
        return math.inf
    terms = [abs(surf.curvature) / (root2 * math.sqrt(root2))]
    power, scale = 4, rho * rho
    for coefficient in surf.coefficients:
        terms.append(abs(coefficient) * power * (power - 1) * scale)
        power, scale = power + 2, scale * rho * rho
    power, scale = 3, rho
    for coefficient in surf.odd_coefficients:
        terms.append(abs(coefficient) * power * (power - 1) * scale)
        power, scale = power + 2, scale * rho * rho
    return correctly_rounded_sum(terms)


def _room(ap: ApertureG, u: Array, v: Array) -> Array:
    """A lower bound on how far inside the region each point lies (negative: outside, by at least that much)."""
    if not apertures.bounded(ap):
        return np.full(u.shape, np.inf)
    if ap.holes or ap.shape not in ("circle", "rectangle"):
        return np.array([-apertures.miss_distance(ap, x, y) for x, y in zip(u.tolist(), v.tolist(), strict=True)])
    du, dv = u - ap.offset_u, v - ap.offset_v
    if ap.shape == "rectangle":
        return np.minimum(ap.p1 - np.abs(du), ap.p2 - np.abs(dv))
    rho = np.sqrt(du * du + dv * dv)
    return ap.p1 - rho if ap.obstruction <= 0.0 else np.minimum(ap.p1 - rho, rho - ap.obstruction)


def _angle(d: Array, n: Array) -> Array:
    """The angle (rad, 0 to pi / 2) between the lines along unit vectors."""
    along = dot(d, n)
    return atan2(norm(d - along[:, None] * n), np.abs(along))


def _spread(angle: Array, b: Array, delta: Array, bend: float) -> tuple[Array, Array, Mask]:
    """``(e, psi, holds)`` of the module docstring for rays within ``b`` and ``delta`` of a ray met at ``angle``."""
    widest = angle + b
    holds = widest < _HALF_PI
    sine = cos_sin(np.where(holds, widest, 0.0))[1] + bend * delta
    holds &= sine < 1.0
    safe = np.where(holds, sine, 0.0)
    psi = np.maximum(atan2(safe, np.sqrt((1.0 - safe) * (1.0 + safe))) - widest, 0.0) if bend > 0.0 else np.zeros(angle.shape)
    cosine = cos_sin(np.where(holds, widest + 0.5 * psi, 0.0))[0]
    holds &= cosine > 0.0
    return np.where(holds, delta / np.where(holds, cosine, 1.0), np.inf), np.where(holds, psi, np.inf), holds


def _advance(angle: Array, e: Array, bend: float) -> Array:
    """The most a hit ``e`` away from the centre ray's lies ahead of it or behind it, measured along the centre ray: the way
    between them goes within ``asin(K e / 2)`` of the tangent plane, which the centre ray meets at ``angle``."""
    lift = np.minimum(0.5 * bend * e, 1.0)
    cos_l, (cos_a, sin_a) = np.sqrt((1.0 - lift) * (1.0 + lift)), cos_sin(angle)
    return np.minimum(np.where(sin_a >= cos_l, 1.0, sin_a * cos_l + cos_a * lift), 1.0) * e


def _face_hit(surf: SurfaceG, o: Array, d: Array, cfg: NumericalConfig) -> tuple[Array, Hits]:
    """The rays' lengths to the surface's face (inf: none; a side wall or the flat ring about a trimmed face is not the face)."""
    h = intersect(surf, o, d, cfg)
    return np.where(h.inside | (surf.profile_edge is None and not surf.walls), h.t, np.inf), h


def meet(cells: LightCells, surf: SurfaceG, cfg: NumericalConfig) -> Meeting:
    """The cells brought to the surface ``surf`` along straight rays."""
    t, h = _face_hit(surf, cells.o, cells.d, cfg)
    hit = np.isfinite(t)
    delta = cells.a + np.where(hit, t, 0.0) * cells.b
    angle = _angle(cells.d, h.normal)
    bend = bending(surf)
    e, psi, holds = _spread(angle, cells.b, delta, bend)
    advance = _advance(angle, np.where(holds, e, 0.0), bend)
    if surf.geometry == "sphere":
        rho = np.sqrt(h.u * h.u + h.v * h.v)
        # (the support ends at the equator too, where the reach exceeds the radius: a hit ``e`` away from one at the height
        # ``axial`` above the equator lies at least ``axial - e`` above it; a ray whose hit may lie below misses the cap and
        # goes on, so its leg does not end there)
        axial = dot(np.where(hit[:, None], h.point, surf.center) - surf.center, surf.cap_axis)
        clear, support = surf.aperture_radius - rho, np.minimum(surf.aperture_radius + surf.mount_margin - rho, axial)
        advance = np.where(axial < np.where(holds, e, 0.0), np.inf, advance)
    else:
        clear, support = _room(surf.aperture, h.u, h.v), _room(support_of(surf), h.u, h.v)
    return Meeting(t, h.point, h.normal, angle, e, psi, delta, advance, hit & holds, clear, support)


def _axis_extent(surf: SurfaceG, reach: float) -> tuple[Array, Array, float, float]:
    """A point and direction of the surface's axis and the extent along it of the surface within ``reach`` of it."""
    if surf.geometry == "sphere":
        rim2 = surf.radius * surf.radius - reach * reach
        return surf.center, surf.cap_axis, math.sqrt(max(rim2, 0.0)), surf.radius
    if surf.geometry == "plane":
        return surf.origin, surf.normal, 0.0, 0.0
    low, high = sag_bounds(surf, reach)
    return surf.origin, surf.normal, low, high


def _span(surf: SurfaceG, anchor: Array, axis: Array, cfg: NumericalConfig) -> tuple[float, float]:
    """Bounds on ``(p - anchor) . axis`` (``axis`` a unit vector) over the points ``p`` of the surface's support: they lie in the
    cylinder of the support's reach about the surface's own axis, over its extent along it (``_axis_extent``), and a cylinder of
    radius ``r`` and half length ``h`` about the unit axis ``w`` spans ``h |w . axis| + r |w x axis|`` about its centre (the sine
    taken from the cross product, which keeps it for axes too close to parallel for their cosine to differ from 1). Widened by
    ``aperture_edge_tol_mm`` and a few units of rounding; unbounded for a face trimmed by a flat ring (its ring is not on the
    face's shape)."""
    reach = _reach(surf)
    if surf.profile_edge is not None or (surf.geometry != "plane" and not math.isfinite(reach)):
        return -math.inf, math.inf
    own, own_axis, low, high = _axis_extent(surf, reach)
    (wx, wy, wz), (ax, ay, az) = (float(c) for c in own_axis), (float(c) for c in axis)
    cos = wx * ax + wy * ay + wz * az
    # (the sine from the cross product, not from the cosine: between axes within about 1e-8 rad the cosine rounds to 1)
    cx, cy, cz = wy * az - wz * ay, wz * ax - wx * az, wx * ay - wy * ax
    sin = math.sqrt(cx * cx + cy * cy + cz * cz)
    if sin > 0.0 and not math.isfinite(reach):
        return -math.inf, math.inf
    middle = float(np.dot(own - anchor, axis)) + cos * 0.5 * (low + high)
    half = abs(cos) * 0.5 * (high - low) + (reach * sin if sin > 0.0 else 0.0)
    slack = cfg.aperture_edge_tol_mm + SPAN_ROUNDING * (abs(middle) + half + float(norm(own[None, :] - anchor[None, :])[0]))
    return middle - half - slack, middle + half + slack


def may_meet(cells: LightCells, surf: SurfaceG, length: Array, cfg: NumericalConfig, end: SurfaceG | None = None,
             ending: Mask | None = None) -> Mask:
    """The cells some ray of which may meet ``surf`` in its clear aperture (its mount lets no light on) before its leg ends, at
    most ``length`` ahead measured along the centre ray (mm, per cell; inf: the light leaves the scene). A row is clear only where
    that is shown: the bounding ball of the aperture lies beside the cell, its extent along its axis lies behind or beyond the
    cell's leg, or every point where the centre ray's line meets the plane or the whole sphere lies outside the aperture, before the
    leg or behind it by more than the cell reaches there.

    Where the cells' light starts on the surface they left (``on_start``), its extent along the axis of ``surf`` bounds where each
    ray starts: a row is clear where that extent lies beyond the aperture's and every ray goes on away from it. ``ending``: the rows
    each ray of which goes straight on to the support of ``end``; the straight way between two points never leaves the range they
    span along an axis, so a row is clear where the extents of its start and its end lie on the same side of the aperture's."""
    reach = _reach(surf, clear=True)
    anchor, axis, low, high = _axis_extent(surf, reach)
    o, d, a, b = cells.o, cells.d, cells.a, cells.b
    count = a.size
    met = np.ones(count, dtype=bool)
    # (a ray of the cell advances by at least ``cos b`` per mm along the centre ray, from at most ``back`` behind its start)
    cos_b = cos_sin(np.minimum(b, _HALF_PI))[0]
    finite = np.isfinite(length) & (b < _HALF_PI) & (cos_b > 0.0)
    ended = np.where(finite, (np.where(finite, length, 0.0) + (a if cells.back is None else cells.back)) / np.where(finite, cos_b, 1.0), 0.0)
    way = np.where(finite, ended, np.inf)
    if math.isfinite(reach):
        ball = anchor + 0.5 * (low + high) * axis
        radius = math.sqrt(reach * reach + 0.25 * (high - low) * (high - low))
        rel = ball - o
        nearest = np.minimum(np.maximum(dot(rel, d), 0.0), way)
        gap = norm(rel - nearest[:, None] * d)
        # (a ray of the cell inside the ball is at most ``gap``'s foot plus the ball's radius along: it lies within
        # ``a + s b`` of the centre ray's point at the same length ``s <= |rel| + radius + a``)
        within = np.minimum(norm(rel) + radius + a, way) * b + a
        met &= gap <= radius + within
    # along the surface's axis: where the leg starts, how it advances
    z0, dz = dot(o - anchor, axis), dot(d, axis)
    past = ((z0 - a > high) & (dz >= b)) | ((z0 + a < low) & (dz <= -b))
    z1, wide = z0 + ended * dz, a + ended * b
    past |= finite & ((np.minimum(z0, z1) - wide > high) | (np.maximum(z0, z1) + wide < low))
    if cells.on_start and cells.start is not None and cells.start is not surf:
        first, last = _span(cells.start, anchor, axis, cfg)
        # (a ray within ``b`` of a direction whose part along the axis is at least ``b`` goes on along the axis, ``acos b <= pi / 2 - b``)
        past |= ((dz >= b) & (first > high)) | ((dz <= -b) & (last < low))
        if end is not None and ending is not None and end is not surf:
            near, far = _span(end, anchor, axis, cfg)
            past |= ending & ((min(first, near) > high) | (max(last, far) < low))
    met &= ~past
    if not bool(met.any()):
        return met
    behind = a if cells.back is None else cells.back
    if surf.geometry == "sag":
        # a ray that goes more steeply than the surface's slopes meets it once at most, and the way between two hits makes at
        # least the angle ``gap`` with the centre ray
        gap = _steepest(surf) - _angle(d, np.broadcast_to(axis, d.shape))
        ok = gap - b > 0.0
        if not bool((met & ok).any()):
            return met
        (cos_gap, _), (_, sin_gap) = cos_sin(np.where(ok, gap, 0.0)), cos_sin(np.where(ok, gap - b, _HALF_PI))
        ahead, back = (_face_hit(surf, o, way_d, cfg)[0] for way_d in (d, -d))
        root = np.where(np.isfinite(ahead), ahead, -back)
        ok &= np.isfinite(root)
        root = np.where(ok, root, 0.0)
        along = (a + np.abs(root) * b) / sin_gap * cos_gap
        return met & ~(ok & ((root + along < -behind) | (root - along > length)))
    if surf.geometry == "plane":
        angle = _angle(d, np.broadcast_to(axis, d.shape))
        ok = dz != 0.0
        root = np.where(ok, -z0 / np.where(ok, dz, 1.0), 0.0)
        return met & ~(ok & _passes(cells, surf, root, angle, behind, length))
    rel = o - anchor
    middle = -dot(rel, d)
    offset = norm(rel + middle[:, None] * d)
    # (``s`` along the line from the point nearest the centre a ray of the cell is within ``a + (|middle| + s) b`` of it, at the
    # distance ``sqrt(offset^2 + s^2)``: their difference is least at ``offset sqrt(1 - b^2) - a - |middle| b``)
    slack = a + np.abs(middle) * b
    nearest = offset * np.sqrt((1.0 - np.minimum(b, 1.0)) * (1.0 + np.minimum(b, 1.0)))
    ok = offset < surf.radius
    half = np.sqrt(np.maximum(surf.radius * surf.radius - offset * offset, 0.0))
    angle = atan2(offset, half)
    clear = ok & _passes(cells, surf, middle - half, angle, behind, length) & _passes(cells, surf, middle + half, angle, behind, length)
    return met & ~(clear | (nearest > surf.radius + slack))  # (or the whole cell passes beside the sphere)


def _passes(cells: LightCells, surf: SurfaceG, root: Array, angle: Array, behind: Array, length: Array) -> Mask:
    """The cells no ray of which meets the plane or sphere ``surf`` in its clear aperture, on the leg from ``behind`` before the centre
    ray's start to ``length`` ahead of it, near the point where the centre ray's line meets it (``root`` ahead, at ``angle``)."""
    bend = bending(surf)
    e, _psi, holds = _spread(angle, cells.b, cells.a + np.abs(root) * cells.b, bend)
    point = cells.o + root[:, None] * cells.d
    if surf.geometry == "sphere":
        rel = point - surf.center
        height = dot(rel, surf.cap_axis)
        beside = (norm(rel - height[:, None] * surf.cap_axis) - _reach(surf, clear=True) > e) | (height < -e)
    else:
        rel = point - surf.origin
        beside = _room(surf.aperture, dot(rel, surf.u_axis), dot(rel, surf.v_axis)) < -e
    along = _advance(angle, np.where(holds, e, 0.0), bend)
    return holds & (beside | (root + along < -behind) | (root - along > length))


def may_cross_before(cells: LightCells, met: Meeting, surf: SurfaceG) -> Mask:
    """The placed cells some ray of which may meet ``surf`` at another point before the hit the centre ray's belongs to: a
    sphere where the line enters it before it leaves it, a sag surface where a ray goes less steeply than its slopes."""
    if surf.geometry == "plane":
        return np.zeros(cells.a.shape, dtype=bool)
    if surf.geometry == "sag":
        return _angle(cells.d, np.broadcast_to(surf.normal, cells.d.shape)) + cells.b >= _steepest(surf)
    rel = cells.o - surf.center
    middle = -dot(rel, cells.d)
    offset = norm(rel + middle[:, None] * cells.d)
    half = np.sqrt(np.maximum(surf.radius * surf.radius - offset * offset, 0.0))
    far = np.where(met.placed, met.t, 0.0) > middle  # (the centre ray's hit is where its line leaves the sphere)
    behind = cells.a if cells.back is None else cells.back
    return met.placed & far & ~_passes(cells, surf, middle - half, atan2(offset, half), behind, np.full(cells.a.shape, np.inf))


def _steepest(surf: SurfaceG) -> float:
    """The least angle to the plane across its axis that no way between two points of a sag surface makes (0: none is known)."""
    slope = bending(surf) * _reach(surf)
    return _HALF_PI - float(atan2(np.array([slope]), np.ones(1))[0]) if math.isfinite(slope) else 0.0


def may_return(cells: LightCells) -> Mask:
    """The cells some ray of which may meet the surface they start on again. A plane is met once; a sphere is not met again by
    a ray that leaves it outwards, and by one that leaves it inwards only on its far side; a sag surface is not met again by a
    ray that climbs away from it more steeply than any of its slopes."""
    surf, count = cells.start, cells.a.size
    if surf is None or surf.geometry == "plane" or not count:
        return np.zeros(count, dtype=bool)
    if surf.geometry == "sag":
        return _angle(cells.d, np.broadcast_to(surf.normal, cells.d.shape)) + cells.b >= _steepest(surf)
    rel = cells.o - surf.center
    middle = -dot(rel, cells.d)
    offset = norm(rel + middle[:, None] * cells.d)
    half = np.sqrt(np.maximum(surf.radius * surf.radius - offset * offset, 0.0))
    angle = atan2(offset, half)
    _e, psi, holds = _spread(angle, cells.b, cells.a, bending(surf))
    leaves = holds & (angle + cells.b + psi < _HALF_PI)  # (every ray of the cell leaves on the side the centre ray does)
    far = _passes(cells, surf, middle + half, angle, cells.a, np.full(count, np.inf))
    return ~(leaves & ((middle < 0.0) | far))


# ------------------------------------------------------------------------------------------------ what the surface does


def coefficients(met: Meeting, b: Array, surf: SurfaceG, side: int, n1: float, n2: float, coating: object, library: MaterialLibrary,
                 wavelength_nm: float) -> tuple[Array, Array]:
    """Upper bounds on each cell's power reflectance and transmittance at an interface from index ``n1`` into ``n2``, over the
    cell's angles of incidence and every polarization. A bare face: the s reflectance at the widest angle (it grows with the
    angle and is never below the p one; 1 from the critical angle on), and 1 less the smallest p reflectance (0 where
    Brewster's angle, ``tan = n2 / n1``, is inside, else the smaller of the ends; no light passes beyond the critical angle). A
    coating: the largest values of its data (``validation.resonance``; 1 outside them)."""
    low = np.maximum(met.angle - b - met.psi, 0.0)
    high = np.minimum(met.angle + b + met.psi, _HALF_PI)
    if not low.size:
        return np.zeros(0), np.zeros(0)
    (c_lo, s_lo), (c_hi, s_hi) = cos_sin(low), cos_sin(high)
    ratio = n1 / n2
    if coating is not None:
        least, most = float(np.min(low)), float(np.max(high))
        step = (most - least) / COATING_STEPS
        if step > 0.0:
            i = np.floor((low - least) / step).astype(np.int64)
            j = np.ceil((high - least) / step).astype(np.int64)
        else:
            i = j = np.zeros(low.shape, dtype=np.int64)
        known: dict[tuple[int, int], tuple[float, float]] = {}
        for key in zip(i.tolist(), j.tolist(), strict=True):
            if key not in known:
                r, t = _coefficients(surf, side, max(least + key[0] * step, least), min(least + key[1] * step, most), library, wavelength_nm)
                known[key] = (min(r * r, 1.0), min(t * t, 1.0))
        pairs = [known[key] for key in zip(i.tolist(), j.tolist(), strict=True)]
        # (total reflection beyond the critical angle: the data hold below it)
        return (np.where(ratio * s_hi >= 1.0, 1.0, np.array([p[0] for p in pairs])),
                np.where(ratio * s_lo >= 1.0, 0.0, np.array([p[1] for p in pairs])))

    def fresnel(c: Array, s: Array) -> tuple[Array, Array, Mask]:
        total = ratio * s >= 1.0
        ct = np.sqrt(np.maximum(0.0, (1.0 - ratio * s) * (1.0 + ratio * s)))
        rs, rp = (n1 * c - n2 * ct) / (n1 * c + n2 * ct + (total & (c <= 0.0))), (n2 * c - n1 * ct) / (n2 * c + n1 * ct + (total & (c <= 0.0)))
        return np.where(total, 1.0, rs * rs), np.where(total, 1.0, rp * rp), total

    _rs_lo, rp_lo, beyond = fresnel(c_lo, s_lo)
    rs_hi, rp_hi, _ = fresnel(c_hi, s_hi)
    brewster = (s_lo * n1 <= c_lo * n2) & (s_hi * n1 >= c_hi * n2)
    least_rp = np.where(beyond, 1.0, np.where(brewster, 0.0, np.minimum(rp_lo, rp_hi)))
    return np.minimum(rs_hi, 1.0), 1.0 - least_rp


def _behind(cells: LightCells, met: Meeting, surf: SurfaceG, d: Array, b: Array) -> LightCells:
    back = _advance(_angle(d, met.normal), np.where(met.placed, met.e, 0.0), bending(surf))
    return LightCells(met.point, d, met.e, b, cells.power_W, cells.share, surf, back=back, on_start=True, counted=cells.counted)


def reflected(cells: LightCells, met: Meeting, surf: SurfaceG, cfg: NumericalConfig) -> LightCells:
    """The cells behind a reflection."""
    d, _n, _c = reflect_dir(cells.d, met.normal, cfg.zero_vector_tol)
    return _behind(cells, met, surf, d, cells.b + 2.0 * met.psi)


def straight(cells: LightCells, met: Meeting, surf: SurfaceG) -> LightCells:
    """The cells behind an element that does not turn the light."""
    return _behind(cells, met, surf, cells.d, cells.b)


def refracted(cells: LightCells, met: Meeting, surf: SurfaceG, n1: float, n2: float, cfg: NumericalConfig) -> tuple[LightCells, Mask]:
    """The cells behind a refraction, and which of them stay located (a cell that reaches the critical angle does not)."""
    res = refract(cells.d, met.normal, n1, n2, cfg.zero_vector_tol)
    c, s = cos_sin(np.minimum(met.angle + cells.b + met.psi, _HALF_PI))
    m = n1 / n2
    holds = (m * s < 1.0) & ~res.tir
    ratio = m * c / np.sqrt(np.where(holds, (1.0 - m * s) * (1.0 + m * s), 1.0))
    b = np.maximum(m, ratio) * cells.b + np.abs(1.0 - ratio) * met.psi
    return _behind(cells, met, surf, res.d_out, np.where(holds, b, 0.0)), holds


def focused(cells: LightCells, met: Meeting, surf: SurfaceG, focal_length: float, cfg: NumericalConfig) -> tuple[LightCells, Mask]:
    """The cells behind a thin lens (``s' = s - h / f`` on the ray's slopes): a direction within ``b`` has its slope within
    ``b / cos^2`` of the centre ray's at the largest angle, and an angle never exceeds the difference of the slopes."""
    d, ok = thin_lens_dir(met.point, surf.origin, surf.normal, cells.d, focal_length, cfg.parallel_dot_tol)
    c = cos_sin(np.minimum(met.angle + cells.b, _HALF_PI))[0]
    holds = ok & (c > 0.0)
    c = np.where(holds, c, 1.0)
    return _behind(cells, met, surf, d, cells.b / (c * c) + met.e / abs(focal_length)), holds


__all__ = ["LightCells", "Meeting", "REACH", "RING_EDGES", "SECTORS", "TAIL_SHARE", "bending", "coefficients", "focused", "may_cross_before", "may_meet",
           "may_return", "meet", "reflected", "refracted", "seed", "straight", "whole"]
