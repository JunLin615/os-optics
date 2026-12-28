"""Aim a field's central ray at the stop of a design that leaves the axis, by tracing it through the rows.

A tilted, decentred or off-axis element before the stop has no paraxial entrance pupil on the object's axis, and the light a
section of a mirror takes can enter far from it. The ray is therefore followed from row to row in each row's own frame
(``placement.py``), without clear apertures, and its launch is solved for the point it meets the stop at.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from ..composition.rotation import Vector, add, conjugate, rotate, sub
from .ir import IrSurface, Prescription
from .placement import Place

Launch = Callable[[float, float], tuple[Vector, Vector]]

#: A solved ray meets the stop within this distance of its target (mm).
_MET_MM = 1e-9
_STEPS = 40
#: Finite-difference step of the launch: relative to its own size, at least this (mm, or a slope).
_NUDGE = 1e-6
#: A ray meets a surface when it is this near it (mm), plus this fraction of the way to it.
_ON_SURFACE_MM = 1e-12
_ON_SURFACE_REL = 1e-14
#: A step shortened below this fraction improves no further; the ray it stops at is kept within this distance of its target (mm).
_SHORTEST_STEP = 1e-6
_STALLED_MM = 1e-6


class _Missed(Exception):
    """The ray does not meet a surface, or is totally reflected at it."""


def can_follow(surfaces: Sequence[IrSurface]) -> bool:
    """Whether every surface has a profile this module evaluates (a conic with even terms and a cone, round or cylindrical)
    and refracts or reflects only."""

    return all(s.sag is None and s.diffractive is None for s in surfaces)


def _sag(s: IrSurface, x: float, y: float) -> tuple[float, float, float]:
    """The surface's height over its vertex plane at a point of its frame and its two slopes there."""

    if s.is_plane:
        return 0.0, 0.0, 0.0
    if s.cylinder_axis == "X":
        x = 0.0
    elif s.cylinder_axis == "Y":
        y = 0.0
    square = x * x + y * y
    height = per_radius = 0.0  # slope over r: finite at the vertex
    if s.radius_mm is not None:
        curvature = 1.0 / float(s.radius_mm)
        root = 1.0 - (1.0 + float(s.conic or 0)) * curvature * curvature * square
        if root <= 0.0:
            raise _Missed
        root = math.sqrt(root)
        height, per_radius = curvature * square / (1.0 + root), curvature / root
    power = square  # r^(n - 2) of the term in r^n
    for i, coefficient in enumerate(s.aspheric_mm):
        height += float(coefficient) * power * square
        per_radius += (4 + 2 * i) * float(coefficient) * power
        power *= square
    if s.odd_aspheric_mm:
        power = math.sqrt(square)
        for i, coefficient in enumerate(s.odd_aspheric_mm):
            height += float(coefficient) * power * square
            per_radius += (3 + 2 * i) * float(coefficient) * power
            power *= square
    if s.linear_sag is not None and square:
        r = math.sqrt(square)
        height += float(s.linear_sag) * r
        per_radius += float(s.linear_sag) / r
    return height, per_radius * x, per_radius * y


def _meet(s: IrSurface, p: Vector, d: Vector) -> tuple[Vector, Vector]:
    """Where a ray of the surface's own frame meets it, and the unit normal there on the side of +Z."""

    if d[2] == 0.0:
        raise _Missed
    way = -p[2] / d[2]
    for _ in range(_STEPS):
        x, y = p[0] + way * d[0], p[1] + way * d[1]
        height, along_x, along_y = _sag(s, x, y)
        gap = p[2] + way * d[2] - height
        closing = d[2] - along_x * d[0] - along_y * d[1]
        if closing == 0.0:
            raise _Missed
        way -= gap / closing
        if abs(gap) <= _ON_SURFACE_MM + _ON_SURFACE_REL * (abs(way) + abs(p[2])):
            break
    else:
        raise _Missed
    length = math.sqrt(1.0 + along_x * along_x + along_y * along_y)
    return (p[0] + way * d[0], p[1] + way * d[1], p[2] + way * d[2]), (-along_x / length, -along_y / length, 1.0 / length)


def _at_stop(rx: Prescription, at: Sequence[Place], indices: Sequence[float], stop: int, origin: Vector, direction: Vector) -> tuple[float, float]:
    """The point of the stop's own frame the ray meets it at. ``indices[i]`` is the refractive index ahead of row ``i``."""

    for i, (surface, place) in enumerate(zip(rx.surfaces[:stop + 1], at)):
        back = conjugate(place.frame.quaternion)
        p, normal = _meet(surface, rotate(back, sub(origin, place.vertex_mm)), rotate(back, direction))
        if i == stop:
            return p[0], p[1]
        if not surface.is_mirror and indices[i] == indices[i + 1]:
            continue
        d = rotate(back, direction)
        cosine = sum(a * b for a, b in zip(d, normal))
        if surface.is_mirror:
            d = sub(d, tuple(2.0 * cosine * c for c in normal))
        else:
            ratio = indices[i] / indices[i + 1]
            inside = 1.0 - ratio * ratio * (1.0 - cosine * cosine)
            if inside <= 0.0:
                raise _Missed
            turn = math.copysign(math.sqrt(inside), cosine) - ratio * cosine
            d = tuple(ratio * a + turn * c for a, c in zip(d, normal))
        origin, direction = add(place.vertex_mm, rotate(place.frame.quaternion, p)), rotate(place.frame.quaternion, d)
    raise AssertionError("the stop is one of the rows")


def aim(rx: Prescription, at: Sequence[Place], indices: Sequence[float], stop: int, launch: Launch, start: tuple[float, float],
        target: tuple[float, float]) -> tuple[float, float] | None:
    """The two numbers of ``launch`` whose ray meets the stop at ``target``, from ``start`` by a damped Newton iteration.
    ``None``: no such ray was found."""

    def miss(u: float, v: float) -> tuple[float, float]:
        x, y = _at_stop(rx, at, indices, stop, *launch(u, v))
        return x - target[0], y - target[1]

    u, v = start
    try:
        left = miss(u, v)
        for _ in range(_STEPS):
            size = math.hypot(*left)
            if size <= _MET_MM:
                return u, v
            du, dv = _NUDGE * max(1.0, abs(u)), _NUDGE * max(1.0, abs(v))
            by_u, by_v = miss(u + du, v), miss(u, v + dv)
            a, c = ((by_u[k] - left[k]) / du for k in (0, 1))
            b, d = ((by_v[k] - left[k]) / dv for k in (0, 1))
            whole = a * d - b * c
            if whole == 0.0:
                return None
            step_u, step_v = (left[0] * d - left[1] * b) / whole, (left[1] * a - left[0] * c) / whole
            share = 1.0
            while True:
                try:
                    trial = miss(u - share * step_u, v - share * step_v)
                    if math.hypot(*trial) < size:
                        break
                except _Missed:
                    pass
                share /= 2.0
                if share < _SHORTEST_STEP:
                    return (u, v) if size <= _STALLED_MM else None
            u, v, left = u - share * step_u, v - share * step_v, trial
    except _Missed:
        return None
    return None


__all__ = ["aim", "can_follow"]
