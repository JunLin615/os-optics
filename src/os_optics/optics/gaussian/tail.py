"""The share of an elliptical Gaussian beam *outside* an aperture region, integrated directly.

``1 - f`` of a fraction ``f`` next to 1 keeps only the rounding of the whole beam: a share of 1e-10 has five digits and one of
1e-16 none. Here the outside is the integral itself. In the beam's whitened frame (``truncation._principal_axes``) the beam is
``(2 / pi) exp(-2 |P|^2)`` and the power beyond the distance ``rho`` in the angle ``dphi`` is ``exp(-2 rho^2) dphi / (2 pi)``, so
for a region that holds the beam centre, with the boundary ``P(t)`` run counter-clockwise,

    outside = (1 / (2 pi)) oint exp(-2 |P|^2) (P x P') / |P|^2 dt.

No part cancels where the boundary is seen from the centre once in every direction, so the share keeps its relative accuracy
however small it is. Each piece of the boundary is walked in Gauss-Legendre panels no longer than ``PANEL_MAX`` beam radii or the
distance to the centre. Stretches whose integrand is below ``exp(-2 CUT_SQUARED)`` of the largest are left out.

Only ``+ - * /``, ``sqrt`` and the exact exponential and trigonometry of ``math.exact_trig``: the same bits in every runtime.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from ...config import NumericalConfig
from ...math.exact_trig import cos_sin
from ...math.exact_trig import exp as exact_exp
from ...math.vectors import correctly_rounded_sum
from ...scene.model import ApertureG
from .. import apertures
from .aperture_regions import _nodes, region_integral
from .state import GState
from .truncation import _principal_axes, _s_matrix, gauss_legendre_rule, transmission_fraction

Array = NDArray[np.float64]
Point = tuple[float, float]

#: Above this share, ``1 - f`` has all the digits ``f`` has, and the beam centre may lie on the boundary or beyond it.
DIRECT_BELOW = 1e-2
#: Nearest boundary (beam radii) the direct integral takes. A notch can come closer while it takes little of the beam.
NEAREST = 1e-3
#: Longest panel, in beam radii.
PANEL_MAX = 2.0
#: Squared distance (beam radii) beyond the nearest boundary point at which a stretch no longer counts: exp(-40) = 4e-18.
CUT_SQUARED = 20.0
#: Shortest step over a stretch beyond the cut, relative to the cut.
SKIP_MIN = 1e-3
#: Samples of an arc for its nearest point, and how often the stretch beside the nearest one is sampled again.
ARC_SAMPLES = 128
ARC_REFINEMENTS = 3


def outside_fraction(state: GState, aperture: ApertureG, chief_uv: Point, u_axis: Array, v_axis: Array, cos_alpha: float,
                     cfg: NumericalConfig, rule: tuple[Array, Array] | None = None, *, inside: float | None = None) -> float:
    """Share of the beam power that misses ``aperture``: beyond its outer edge, on its central obstruction or in its holes.

    The arguments are ``transmission_fraction``'s. ``inside`` is that function's value for them, where the caller has it."""

    if aperture.shape == "none":
        return 0.0
    rule = rule if rule is not None else gauss_legendre_rule(cfg.aperture_quad_sector_nodes)
    if inside is None:
        inside = transmission_fraction(state, aperture, chief_uv, u_axis, v_axis, cos_alpha, cfg, rule)
    if 1.0 - inside > DIRECT_BELOW:
        return 1.0 - inside
    s, wx, wy, det_s = _s_matrix(state, u_axis, v_axis)
    share = _beyond_edge(aperture, s, det_s, chief_uv, rule)
    if share is None:
        return 1.0 - inside
    within = cos_alpha * 2.0 / (math.pi * wx * wy)
    if aperture.obstruction > 0.0:
        disc = replace(aperture, p1=aperture.obstruction, obstruction=0.0, holes=())
        share += within * region_integral(disc, s, det_s, chief_uv, cfg, rule)
    for hole in aperture.holes:
        share += within * region_integral(hole, s, det_s, chief_uv, cfg, rule)
    return min(1.0, share)


def _beyond_edge(ap: ApertureG, s: Array, det_s: float, chief_uv: Point, rule: tuple[Array, Array]) -> float | None:
    """The share beyond the outer edge, or ``None`` where the edge comes too near the beam centre for the direct integral."""

    lam_min, lam_max, e_min, e_max = _principal_axes(s, det_s)
    if not lam_min > 0.0:
        return None
    sa, sb = math.sqrt(lam_min), math.sqrt(lam_max)
    orientation = 1.0 if e_min[0] * e_max[1] - e_min[1] * e_max[0] > 0.0 else -1.0

    def white(du: float, dv: float) -> Point:
        return sa * (e_min[0] * du + e_min[1] * dv), sb * (e_max[0] * du + e_max[1] * dv)

    cu, cv = ap.offset_u - chief_uv[0], ap.offset_v - chief_uv[1]
    corners: list[Point] = []
    arcs: list[tuple[Point, Point, Point, float, float]] = []
    if ap.shape in (apertures.RECTANGLE, apertures.POLYGON):
        ring = apertures.ring(ap)
        corners = [white(u - chief_uv[0], v - chief_uv[1]) for u, v in ring]
    else:
        c, sn = ap.axis if ap.shape != apertures.CIRCLE else (1.0, 0.0)
        a, b = ap.p1, ap.p2 if ap.shape == apertures.ELLIPSE else ap.p1
        mid, along, across = white(cu, cv), white(a * c, a * sn), white(-b * sn, b * c)
        start = apertures.flat_half_angle(ap) if ap.shape == apertures.D_SHAPE else 0.0
        end = 2.0 * math.pi - start
        arcs = [(mid, along, across, start, end)]
        if ap.shape == apertures.D_SHAPE:
            x, y = _on_arc(mid, along, across, np.array([end, start]))
            corners = [(float(x[0]), float(y[0])), (float(x[1]), float(y[1]))]
    count = len(corners)
    edges = [(corners[i], corners[(i + 1) % count]) for i in range(count if count > 2 else count // 2)]
    nearest = min([*(_nearest_on_edge(a, b) for a, b in edges), *(_nearest_on_arc(*arc) for arc in arcs)])
    if nearest < NEAREST * NEAREST:
        return None
    cut = math.sqrt(nearest + CUT_SQUARED)
    total = correctly_rounded_sum([*(_edge(a, b, cut, rule) for a, b in edges), *(_arc(*arc, cut, rule) for arc in arcs)])
    return max(0.0, orientation * total / (2.0 * math.pi))


def _panels(distance: Callable[[float], float], speed: float, start: float, end: float, cut: float) -> list[tuple[float, float]]:
    """Panels of a curve of at most ``speed`` per unit of its parameter, without the stretches that stay beyond ``cut``."""

    found, t = [], start
    while t < end:
        rho = distance(t)
        if rho > cut:  # the curve cannot come back within the cut before this
            t += max((rho - cut) / speed, SKIP_MIN * cut / speed)
            continue
        step = min(end, t + min(rho, PANEL_MAX) / speed)
        found.append((t, step))
        t = step
    return found


def _nearest_on_edge(a: Point, b: Point) -> float:
    ex, ey = b[0] - a[0], b[1] - a[1]
    length = ex * ex + ey * ey
    t = min(1.0, max(0.0, -(a[0] * ex + a[1] * ey) / length)) if length > 0.0 else 0.0
    x, y = a[0] + t * ex, a[1] + t * ey
    return x * x + y * y


def _edge(a: Point, b: Point, cut: float, rule: tuple[Array, Array]) -> float:
    ex, ey = b[0] - a[0], b[1] - a[1]
    cross, squared = a[0] * ey - a[1] * ex, ex * ex + ey * ey
    if cross == 0.0 or squared == 0.0:
        return 0.0
    foot, off = -(a[0] * ex + a[1] * ey) / squared, cross * cross / squared
    if off > cut * cut:
        return 0.0
    speed = math.sqrt(squared)
    half = math.sqrt(cut * cut - off) / speed
    lo, hi = max(0.0, foot - half), min(1.0, foot + half)
    if lo >= hi:
        return 0.0
    middle = min(hi, max(lo, foot))

    def distance(t: float) -> float:
        along = (t - foot) * speed
        return math.sqrt(off + along * along)

    # both ways from the nearest point, so that a short distance is met first
    outward = _panels(lambda t: distance(middle + t), speed, 0.0, hi - middle, math.inf)
    inward = _panels(lambda t: distance(middle - t), speed, 0.0, middle - lo, math.inf)
    panels = [(middle - y, middle - x) for x, y in reversed(inward)] + [(middle + x, middle + y) for x, y in outward]
    if not panels:
        return 0.0
    t, w = _nodes(panels, rule)
    along = (t - foot) * speed
    q = off + along * along
    return cross * float(np.sum(w * exact_exp(-2.0 * q) / q))


def _on_arc(mid: Point, along: Point, across: Point, theta: Array) -> tuple[Array, Array]:
    c, sn = cos_sin(theta)
    return mid[0] + c * along[0] + sn * across[0], mid[1] + c * along[1] + sn * across[1]


def _nearest_on_arc(mid: Point, along: Point, across: Point, start: float, end: float) -> float:
    """Least squared distance of an elliptic arc from the origin, from above."""

    lo, hi, least = start, end, math.inf
    for _ in range(1 + ARC_REFINEMENTS):
        step = (hi - lo) / ARC_SAMPLES
        theta = lo + step * np.arange(ARC_SAMPLES + 1)
        x, y = _on_arc(mid, along, across, theta)
        q = x * x + y * y
        k = int(np.argmin(q))
        least = min(least, float(q[k]))
        lo, hi = max(start, float(theta[k]) - step), min(end, float(theta[k]) + step)
    return least


def _arc(mid: Point, along: Point, across: Point, start: float, end: float, cut: float, rule: tuple[Array, Array]) -> float:
    speed = math.sqrt(along[0] * along[0] + along[1] * along[1] + across[0] * across[0] + across[1] * across[1])

    def distance(theta: float) -> float:
        x, y = _on_arc(mid, along, across, np.array([theta]))
        return math.sqrt(float(x[0]) * float(x[0]) + float(y[0]) * float(y[0]))

    panels = _panels(distance, speed, start, end, cut)
    if not panels:
        return 0.0
    theta, w = _nodes(panels, rule)
    c, sn = cos_sin(theta)
    x, y = mid[0] + c * along[0] + sn * across[0], mid[1] + c * along[1] + sn * across[1]
    dx, dy = -sn * along[0] + c * across[0], -sn * along[1] + c * across[1]
    q = x * x + y * y
    return float(np.sum(w * (x * dy - y * dx) * exact_exp(-2.0 * q) / q))
