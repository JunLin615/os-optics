"""A Gaussian beam behind one thin opaque screen (a stop's plate, an absorbing plane's active area), on its way to a cavity: the
power it keeps and its content in the cavity's Hermite-Gauss modes. Used by ``os_optics.local.cavity``.

The screen lies in a plane across the beam. The field behind it is the beam's field where the plane is open and zero where it is
opaque (Kirchhoff's thin screen; no light is scattered or reflected by it). Free space and the input mirror's substrate are
paraxial lossless transforms that keep every overlap integral, so the coupling of the cut beam to a mode is taken in the screen's
own plane, with the mode carried back to it:

    c_mn = integral over the open part of  e(x, y) conj(u_m(x) u_n(y)) dx dy

``e`` the beam's field (unit power before the screen) and ``u_m u_n`` the mode's, each section with its own radius ``w`` and
wavefront curvature ``1 / R`` there. ``|c_mn|^2`` over the open share of the beam is the mode's fraction of the light behind the
screen. A cut that is not symmetric about the axis feeds odd orders too. The light in the orders not listed is the rest of the open share.

Shapes. A screen is a signed sum of convex shapes, discs and rectangles at any angle: ``(-1, plate), (+1, opening), (-1, central
obstruction)``. Over a shape the inner integral runs along its chord in ``y``, the outer one over ``x`` (a disc: ``x = cx + r sin t``,
which removes the square root at its ends), both by Gauss-Legendre panels sized by the fastest factor of the integrand (the
mode's oscillation, the difference of the wavefront curvatures, the Gaussians' widths), split where a chord's end enters or
leaves the window. The window is where the beam or the mode has light: ``WINDOW_RADII`` beam radii, or the mode's outermost turning
point and as many mode radii. The integral over the whole window is compared with the closed form of the uncut beam
(``cavity_build_up.mode_fractions``); a beam that needs more than ``limits.screen_nodes`` nodes, or misses that comparison, is not decomposed.
Plain arithmetic and ``math.exact_trig``: the same bits in every runtime.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..contracts.result_limits import CavityWorkLimits
from ..math.exact_trig import asin, cos_sin
from ..math.exact_trig import exp as exact_exp
from ..math.vectors import correctly_rounded_sum
from ..optics.gaussian.truncation import gauss_legendre_rule
from .cavity_build_up import mode_fractions

#: The window's half width in radii (module docstring): a field amplitude there is exp(-36) of its peak.
WINDOW_RADII = 6.0
#: A beam (or mode) whose axis lies this many radii from every edge of a screen, on open ground, is clear of it: at most exp(-50) of its
#: power lies outside, and a share ``s`` taken changes an overlap integral by at most ``2 sqrt(s)`` (3e-11), below ``CONTENT_ABS``.
#: The level is one of amplitude: a screen that takes 1e-9 of the power still changes a mode's power by up to 6e-5.
CLEAR_RADII = 5.0
#: Nodes of one Gauss-Legendre panel and the most phase (or Gaussian exponent) the integrand turns by within it (rad).
PANEL_NODES = 16
PANEL_PHASE = 6.0
#: The quadrature of the uncut beam equals its closed-form mode fractions within this, or the cut beam is not decomposed.
CONTENT_ABS = 1e-10
#: A mode fraction below this is the quadrature's rounding: the mode is not listed (its light counts as not resolved).
FRACTION_FLOOR = 1e-20
_HALF_PI = 0.5 * math.pi


@dataclass(frozen=True)
class Disc:
    """The points within ``r`` of ``(cx, cy)`` (mm, from the beam's axis along the section axes)."""

    cx: float
    cy: float
    r: float


@dataclass(frozen=True)
class HalfPlanes:
    """The points with ``a x + b y <= c`` for every ``(a, b, c)`` (a convex polygon)."""

    planes: tuple[tuple[float, float, float], ...]


Shape = Disc | HalfPlanes


@dataclass(frozen=True)
class Section:
    """One section at the screen: the beam's and the mode's radius (mm) and ``pi / lambda (1 / R_beam - 1 / R_mode)`` (rad/mm^2)."""

    beam: float
    mode: float
    curvature: float


def _chords(shape: Shape, lx: float, ly: float) -> Iterator[tuple[float, float, Callable[[Any], tuple[Any, Any, Any, Any]]]]:
    """Pieces ``(t0, t1, at)`` of ``shape`` inside the window ``|x| <= lx``, ``|y| <= ly``: ``at(t)`` gives ``x``, ``dx/dt`` and the
    chord's two ends in ``y``, smooth within a piece."""

    if isinstance(shape, Disc):
        cx, cy, r = shape.cx, shape.cy, shape.r

        def at_disc(t: Any) -> tuple[Any, Any, Any, Any]:
            c, s = cos_sin(t)
            return cx + r * s, r * c, np.maximum(cy - r * c, -ly), np.minimum(cy + r * c, ly)

        marks = [-_HALF_PI, 0.0, _HALF_PI, *(float(asin(np.array(v))) for v in ((-lx - cx) / r, (lx - cx) / r))]
        for v in ((ly - cy) / r, (-ly - cy) / r, (cy - ly) / r, (cy + ly) / r):  # (cos t where an end of the chord meets the window)
            if 0.0 <= v <= 1.0:
                t = _HALF_PI - float(asin(np.array(v)))
                marks += [t, -t]
        low, high = marks[3], marks[4]
        cuts = sorted({t for t in marks if low <= t <= high})
        for a, b in zip(cuts[:-1], cuts[1:]):
            yield a, b, at_disc
        return
    planes = (*shape.planes, (1.0, 0.0, lx), (-1.0, 0.0, lx), (0.0, 1.0, ly), (0.0, -1.0, ly))

    def at_polygon(x: Any) -> tuple[Any, Any, Any, Any]:
        lo, hi = np.full_like(x, -ly), np.full_like(x, ly)
        for a, b, c in planes:
            if b > 0.0:
                hi = np.minimum(hi, (c - a * x) / b)
            elif b < 0.0:
                lo = np.maximum(lo, (c - a * x) / b)
        return x, np.ones_like(x), lo, hi

    low = max((c / a for a, b, c in planes if b == 0.0 and a < 0.0), default=-lx)
    high = min((c / a for a, b, c in planes if b == 0.0 and a > 0.0), default=lx)
    if any(a == 0.0 and b == 0.0 and c < 0.0 for a, b, c in planes) or high <= low:
        return
    marks = [low, high]
    for i, (a, b, c) in enumerate(planes):
        for d, e, f in planes[i + 1:]:
            det = a * e - b * d
            if det != 0.0:
                marks.append((c * e - b * f) / det)
    cuts = sorted({x for x in marks if low <= x <= high})
    for a, b in zip(cuts[:-1], cuts[1:]):
        yield a, b, at_polygon


Factor = Callable[[Any], tuple[Any, Any]]


def _integral(shape: Shape, window: tuple[float, float], rates: tuple[float, float], fx: Factor, fy: Factor, order: int,
              rule: tuple[Any, Any], limits: CavityWorkLimits) -> list[tuple[float, float]] | None:
    """The integrals over ``shape`` inside ``window`` of ``fx[m](x) fy[n](y)``, ``m + n <= order``, by order then ``m``; ``None``
    where they need more than ``limits.screen_nodes`` nodes a side. ``fx`` and ``fy`` give the real and imaginary parts, one row per index;
    ``rates``: the fastest phase of each (rad/mm)."""

    nodes, weights = 0.5 * (rule[0] + 1.0), 0.5 * rule[1]
    pairs = [(m, total - m) for total in range(order + 1) for m in range(total + 1)]
    parts: list[tuple[list[float], list[float]]] = [([], []) for _ in pairs]
    for t0, t1, at in _chords(shape, *window):
        span = t1 - t0
        x, slope, lo, hi = at(np.array([t0, 0.5 * (t0 + t1), t1]))
        if not span > 0.0 or not hi[1] > lo[1]:
            continue  # (the chord lies outside the window)
        # (an end's slope against t is steepest at an end of the piece: twice its mean over a piece that starts level, and no more)
        turn = rates[0] * float(np.max(np.abs(slope))) * span + 2.0 * rates[1] * float(np.abs(lo[2] - lo[0]) + np.abs(hi[2] - hi[0]))
        across = math.ceil(turn / PANEL_PHASE) or 1
        if across * PANEL_NODES > limits.screen_nodes:
            return None
        t = (t0 + span / across * (np.arange(across, dtype=np.float64)[:, None] + nodes[None, :])).ravel()
        dt = np.tile(weights * (span / across), across)
        x, slope, lo, hi = at(t)
        chord = np.maximum(hi - lo, 0.0)
        along = math.ceil(rates[1] * float(np.max(chord)) / PANEL_PHASE) or 1
        if along * PANEL_NODES > limits.screen_nodes:
            return None
        inner_re, inner_im = np.zeros((order + 1, x.size)), np.zeros((order + 1, x.size))
        for panel in range(along):
            for node, weight in zip(nodes.tolist(), weights.tolist()):
                re, im = fy(lo + chord * ((panel + node) / along))
                inner_re = inner_re + (weight / along) * re
                inner_im = inner_im + (weight / along) * im
        re, im = fx(x)
        scale = dt * slope * chord
        for (m, n), (sum_re, sum_im) in zip(pairs, parts):
            sum_re += (scale * (re[m] * inner_re[n] - im[m] * inner_im[n])).tolist()
            sum_im += (scale * (re[m] * inner_im[n] + im[m] * inner_re[n])).tolist()
    return [(correctly_rounded_sum(re), correctly_rounded_sum(im)) for re, im in parts]


def is_clear(shapes: Sequence[tuple[float, Shape]], radii: tuple[float, float]) -> bool:
    """Whether every point within ``CLEAR_RADII`` radii (``radii`` along the sections) of the axis lies in the open part of a screen, read
    from the shapes' edges: a share near 1 formed as a difference does not resolve it."""

    inside_open = 1.0
    for sign, shape in shapes:
        if isinstance(shape, Disc):
            gap = (shape.r - math.sqrt(shape.cx * shape.cx + shape.cy * shape.cy)) / max(radii)
        else:
            gap = min(c / math.sqrt(a * a * radii[0] * radii[0] + b * b * radii[1] * radii[1]) for a, b, c in shape.planes)
        if abs(gap) < CLEAR_RADII:
            return False
        if gap > 0.0:
            inside_open += sign
    return inside_open == 1.0


def open_share(shapes: Sequence[tuple[float, Shape]], radii: tuple[float, float], limits: CavityWorkLimits = CavityWorkLimits()) -> float | None:
    """The share of a Gaussian beam's power (1/e^2 radii ``radii`` along the sections) in the open part of a screen."""

    def factor(w: float) -> Factor:
        def values(x: Any) -> tuple[Any, Any]:
            u = x / w
            power = math.sqrt(2.0 / math.pi) / w * exact_exp(-2.0 * u * u)
            return power[None, :], np.zeros((1, x.size))
        return values

    rule = gauss_legendre_rule(PANEL_NODES)
    window = (WINDOW_RADII * radii[0], WINDOW_RADII * radii[1])
    parts = [1.0]
    for sign, shape in shapes:
        found = _integral(shape, window, (2.0 * WINDOW_RADII / radii[0], 2.0 * WINDOW_RADII / radii[1]), factor(radii[0]), factor(radii[1]), 0, rule, limits)
        if found is None:
            return None
        parts.append(sign * found[0][0])
    return min(1.0, max(0.0, correctly_rounded_sum(parts)))


def _section_factor(section: Section, order: int) -> Factor:
    """``e(x) conj(u_n(x))``, ``n = 0 .. order``: the normalized Hermite functions by their three-term recurrence."""

    root = math.sqrt(math.sqrt(2.0 / math.pi) / section.beam) * math.sqrt(math.sqrt(2.0 / math.pi) / section.mode)
    decay = 1.0 / (section.beam * section.beam) + 1.0 / (section.mode * section.mode)

    def values(x: Any) -> tuple[Any, Any]:
        x2 = x * x
        xi = math.sqrt(2.0) * x / section.mode
        u = root * exact_exp(-decay * x2)
        before = np.zeros_like(u)
        rows = [u]
        for n in range(order):
            before, u = u, math.sqrt(2.0 / (n + 1)) * xi * u - math.sqrt(n / (n + 1)) * before
            rows.append(u)
        real = np.array(rows)
        c, s = cos_sin(section.curvature * x2)
        return real * c, -(real * s)

    return values


def mode_content(shapes: Sequence[tuple[float, Shape]], sections: tuple[Section, Section], etas: tuple[float, float], order: int,
                 share: float, limits: CavityWorkLimits = CavityWorkLimits()) -> list[tuple[int, int, float]] | None:
    """``(m, n, fraction)`` of the light behind the screen in every ``HG_mn`` with ``m + n <= order``, by order then ``m``; ``None``
    where it is not decomposed (module docstring). ``etas``: the uncut beam's ``HG_0`` fraction in each section; ``share``: the
    beam's open share."""

    window, rates = [], []
    for s in sections:
        reach = min(WINDOW_RADII * s.beam, (math.sqrt(order + 1.0) + WINDOW_RADII) * s.mode)
        window.append(reach)
        rates.append(math.sqrt(4.0 * order + 2.0) / s.mode + 2.0 / s.mode + 2.0 / s.beam + 2.0 * abs(s.curvature) * reach)
    fx, fy = _section_factor(sections[0], order), _section_factor(sections[1], order)
    rule = gauss_legendre_rule(PANEL_NODES)
    found = []
    for sign, shape in ((1.0, HalfPlanes(())), *shapes):
        part = _integral(shape, (window[0], window[1]), (rates[0], rates[1]), fx, fy, order, rule, limits)
        if part is None:
            return None
        found.append((sign, part))
    pairs = [(m, total - m) for total in range(order + 1) for m in range(total + 1)]
    closed = {(m, n): f for m, n, f in mode_fractions(etas[0], etas[1], order)}
    whole = found[0][1]
    if any(abs(re * re + im * im - closed.get(pair, 0.0)) > CONTENT_ABS for pair, (re, im) in zip(pairs, whole)):
        return None
    content = []
    for k, (m, n) in enumerate(pairs):
        re = correctly_rounded_sum(sign * part[k][0] for sign, part in found)
        im = correctly_rounded_sum(sign * part[k][1] for sign, part in found)
        fraction = (re * re + im * im) / share
        if fraction > FRACTION_FLOOR:
            content.append((m, n, fraction))
    return content if math.fsum(f for _m, _n, f in content) <= 1.0 + CONTENT_ABS / share else None


__all__ = ["CLEAR_RADII", "Disc", "HalfPlanes", "Section", "Shape", "is_clear", "mode_content", "open_share"]
