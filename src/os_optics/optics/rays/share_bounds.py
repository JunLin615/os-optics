"""Interval bounds shared by the beam-share calculations for surfaces and observation planes."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from ...scene.model import SurfaceG
from .. import apertures
from ..surfaces.conic import bounded_root, sqrt_term
from ..surfaces.freeform import sag_range as freeform_sag_range

Array = NDArray[np.float64]


def _radius_ranges(q: complex, m2: float, scale: float, t0: Array, t1: Array) -> tuple[Array, Array]:
    """A Gaussian axis's narrowest and widest 1/e^2 radius over each stretch ``[t0, t1]`` from where its parameter is ``q``
    (element by element)."""
    ends = [np.sqrt(m2 * scale * ((q.real + t) * (q.real + t) + q.imag * q.imag) / q.imag) for t in (t0, t1)]
    waist = (t0 <= -q.real) & (-q.real <= t1)
    return np.where(waist, math.sqrt(m2 * scale * q.imag), np.minimum(ends[0], ends[1])), np.maximum(ends[0], ends[1])


def _box_terms(s: tuple[Array, Array], x: tuple[Array, Array], y: tuple[Array, Array]) -> tuple[Array, ...]:
    """The midpoints and half-widths ``(s, x, y)`` of the boxes ``s x x x y`` (element by element) that
    ``_linear_ranges_of`` weighs: computed once for every linear function weighed over the same boxes."""
    return (0.5 * (s[0] + s[1]), 0.5 * (x[0] + x[1]), 0.5 * (y[0] + y[1]),
            0.5 * (s[1] - s[0]), 0.5 * (x[1] - x[0]), 0.5 * (y[1] - y[0]))


def _linear_ranges_of(c: tuple[float, float, float, float], terms: tuple[Array, ...]) -> tuple[Array, Array]:
    """The exact ranges of ``c0 + cs s + cx x + cy y`` over the boxes ``s x x x y`` given by their ``_box_terms`` (element
    by element): the value at the box's centre minus and plus ``|cs| hs + |cx| hx + |cy| hy``."""
    mid_s, mid_x, mid_y, half_s, half_x, half_y = terms
    # (each sum taken in place, in the order c0, s, x, y: these are the largest arrays of a trace)
    mid = c[2] * mid_x
    mid += c[0] + c[1] * mid_s
    mid += c[3] * mid_y
    half = abs(c[2]) * half_x
    half += abs(c[1]) * half_s
    half += abs(c[3]) * half_y
    low = mid - half
    mid += half
    return low, mid


def _wall_contact(surf: SurfaceG, r2_lo: Array, r2_hi: Array, z_lo: Array, z_hi: Array, tol: float) -> NDArray[np.bool_]:
    """Which boxes may reach a wall. For a varying height keep the whole axial range as possible."""
    result = np.zeros_like(r2_lo, dtype=bool)
    for wall in surf.walls:
        if wall.edge.shape == "circle":
            inner = outer = wall.edge.p1
        else:
            inner, outer = min(wall.edge.p1, wall.edge.p2), apertures.reach(wall.edge)
        touches = (r2_lo <= (outer + tol)**2) & (r2_hi >= max(inner - tol, 0.0)**2)
        if wall.axial_limits is not None:
            lo, hi = wall.axial_limits
            touches &= (z_lo <= hi + tol) & (z_hi >= lo - tol)
        result |= touches
    return result


def _sag_range_between(surf: SurfaceG, rho_first: float, rho_last: float) -> tuple[float, float]:
    """Bounds of a sag profile over ``rho_first <= rho <= rho_last`` within its domain: the conic part monotonic in ``rho``
    (between its values at the ends), each polynomial term at most ``|A| rho_last^(2j+4)``, the axicon term between
    ``L rho_first`` and ``L rho_last``; a two-variable shape by ``freeform.sag_range``."""
    if surf.profile_edge is not None:
        edge = surf.profile_edge
        # At a fixed azimuth the rim holds the last profile value. Cylinders can project back toward
        # the axis along their flat dimension. In that case use the whole inner radial range.
        rho_last = min(rho_last, apertures.reach(edge))
        rho_first = 0.0 if surf.cylindrical or edge.shape != "circle" else min(rho_first, rho_last)
    if surf.freeform is not None:
        return freeform_sag_range(surf, rho_first, rho_last)
    k1c2 = (1.0 + surf.conic) * surf.curvature * surf.curvature
    domain = 1.0 / math.sqrt(k1c2) if k1c2 > 0.0 else math.inf
    rho_last = min(rho_last, domain)
    rho_first = min(rho_first, rho_last)
    if not math.isfinite(rho_last):
        return -math.inf, math.inf
    ends = []
    for rho in (rho_first, rho_last):
        s = rho * rho
        ends.append(surf.curvature * s / (1.0 + bounded_root(1.0 - k1c2 * s)))
    s = rho_last * rho_last
    poly, power = 0.0, s * s
    for coefficient in surf.coefficients:
        poly += abs(coefficient) * power
        power *= s
    power = rho_last * s
    for coefficient in surf.odd_coefficients:
        poly += abs(coefficient) * power
        power *= s
    cones = (surf.linear * rho_first, surf.linear * rho_last)
    return min(ends) + min(cones) - poly, max(ends) + max(cones) + poly


def _sag_ranges_between(surf: SurfaceG, rho_first: Array, rho_last: Array) -> tuple[Array, Array]:
    """``_sag_range_between`` element by element (a two-variable shape one element at a time)."""
    if surf.freeform is not None:
        pairs = [_sag_range_between(surf, float(a), float(b)) for a, b in zip(rho_first, rho_last)]
        return np.array([p[0] for p in pairs], dtype=float), np.array([p[1] for p in pairs], dtype=float)
    k1c2 = (1.0 + surf.conic) * surf.curvature * surf.curvature
    domain = 1.0 / math.sqrt(k1c2) if k1c2 > 0.0 else math.inf
    if surf.profile_edge is not None:
        domain = min(domain, apertures.reach(surf.profile_edge))
        if surf.cylindrical or surf.profile_edge.shape != "circle":
            rho_first = np.zeros_like(rho_first)
    last = np.minimum(rho_last, domain)
    first = np.minimum(rho_first, last)
    ends = [surf.curvature * (r * r) / (1.0 + sqrt_term(surf, r * r)[0]) for r in (first, last)]
    s = last * last
    poly, power = np.zeros_like(last), s * s
    for coefficient in surf.coefficients:
        poly = poly + abs(coefficient) * power
        power = power * s
    power = last * s
    for coefficient in surf.odd_coefficients:
        poly = poly + abs(coefficient) * power
        power = power * s
    cones = (surf.linear * first, surf.linear * last)
    lo = np.minimum(ends[0], ends[1]) + np.minimum(cones[0], cones[1]) - poly
    hi = np.maximum(ends[0], ends[1]) + np.maximum(cones[0], cones[1]) + poly
    finite = np.isfinite(last)
    return np.where(finite, lo, -math.inf), np.where(finite, hi, math.inf)
