"""Bound the footprint of a straight beam against plane, sphere and sag supports."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from ....config import NumericalConfig
from ....errors import ErrorCode, Status, make_issue
from ....math.exact_erf import erfc_float
from ....math.exact_linalg import Array
from ....math.exact_trig import asin, exp_float, incidence_deg
from ....math.vectors import correctly_rounded_sum, dot
from ....scene.model import ApertureG, Scene, SurfaceG, line_coherence_length_mm
from ....units import NM_TO_MM
from ... import apertures
from ...gaussian import GState, propagate, transmission_fraction
from ...surfaces import Hits, aperture_miss_distance
from ...surfaces.conic import bounded_root
from ...surfaces.freeform import hessian_bound as freeform_hessian_bound
from ...surfaces.freeform import sag_range as freeform_sag_range
from ...surfaces.geometry import support_of
from ...surfaces.sag import local_normals as sag_local_normals
from ..computation import path_lengths_after, point_along_ray
from ..decisions import (
    PREFILTER_REL_MARGIN,
    RAY_ENVELOPE_MARGIN,
    SETTLE_MARGIN,
    SETTLE_STEPS,
    Leg,
    SceneIndex,
    StartSurface,
    _surface_balls,
    beam_part_W,
    crossing_group,
    flow_stretch,
    reach_stretch,
    widest,
)
from ..hits import SurfaceHit
from ..lower_share import possible_meeting_share
from ..operations import BoxBudget, PacketOperations, TraceAccounting
from ..packet import _Packet
from ..propagation import straight
from ..records import TraceOutput, TurnedShare
from ..share_bounds import (
    _box_terms,
    _linear_ranges_of,
    _radius_ranges,
    _sag_range_between,
    _sag_ranges_between,
    _wall_contact,
)
from . import clipping

if TYPE_CHECKING:
    from ..propagation.straight import StraightPropagation
    from .clipping import ApertureClipping
    from .pupil_cells import PupilCells

#: A curved support (sag surface, sphere) that obstructs the beam is taken as met along its axis when the chief ray's direction
#: lies within this sine of it (rounding of rotated unit vectors); met farther off it, the share it stops is not computed
#: (``bounds.off_axis_curved``): the annulus's power behind it is out of model scope.
CURVED_SUPPORT_AXIS_SIN_TOL = 1e-7

# ``bounds.sag_tangent`` looks for a window radius ``r`` with ``F(r) < r`` from the tangent plane's own estimate, growing
# the trial radius by this factor at most this many times
SAG_WINDOW_GROWTH = 1.25
SAG_WINDOW_STEPS = 12

# ``_sag_region_share``: the beam's profile within ``K`` radii is cut into REGION_GRID x REGION_GRID cells, each split in four
# up to REGION_CELL_DEPTH times where its lines may meet the surface before the plane, the chief ray's stretch halved up to
# REGION_STRETCH_DEPTH times per cell; past cfg.max_region_boxes weighed boxes the region states no bound
REGION_GRID = 8
REGION_CELL_DEPTH = 4
REGION_STRETCH_DEPTH = 12


def _sag_range(surf: SurfaceG, rho_max: float) -> tuple[float, float]:
    """Bounds ``(z_lo, z_hi)`` of a sag profile over ``0 <= rho <= rho_max`` within its domain (``optics/surfaces/sag.py``,
    ``sag_bounds``; here with products and ``sqrt`` only, so the same bits in every runtime): the conic part is monotonic
    in ``rho``, each polynomial term at most ``|A| rho^(2j+4)``, the axicon term between 0 and ``L rho``; a two-variable
    shape by ``freeform.sag_range``."""
    if surf.profile_edge is not None:
        return _sag_range_between(surf, 0.0, rho_max)
    if surf.freeform is not None:
        return freeform_sag_range(surf, 0.0, rho_max)
    k1c2 = (1.0 + surf.conic) * surf.curvature * surf.curvature
    rho = min(rho_max, 1.0 / math.sqrt(k1c2)) if k1c2 > 0.0 else rho_max
    if not math.isfinite(rho):
        return -math.inf, math.inf
    s = rho * rho
    big_s = bounded_root(1.0 - k1c2 * s)
    base = surf.curvature * s / (1.0 + big_s)
    poly, power = 0.0, s * s
    for coefficient in surf.coefficients:
        poly += abs(coefficient) * power
        power *= s
    power = rho * s
    for coefficient in surf.odd_coefficients:
        poly += abs(coefficient) * power
        power *= s
    cone = surf.linear * rho
    return min(0.0, base) + min(0.0, cone) - poly, max(0.0, base) + max(0.0, cone) + poly


def _support_rho(surf: SurfaceG, support: ApertureG) -> tuple[float, float]:
    """The range of the profile's ``rho`` (``sqrt(a^2 + b^2)``; a cylinder: ``|a|``) over a sag surface's support."""
    ou, p1 = support.offset_u, support.p1
    if surf.cylindrical:
        if support.shape in ("circle", "rectangle"):
            return max(abs(ou) - p1, 0.0), abs(ou) + p1
        u_lo, u_hi, _v_lo, _v_hi = apertures.bounds(support)
        return (0.0 if u_lo <= 0.0 <= u_hi else min(abs(u_lo), abs(u_hi))), apertures.far_u(support)
    return apertures.rho_range(support)


def _room_in_support(surf: SurfaceG, support: ApertureG, a: float, b: float) -> float:
    """How far the point ``(a, b)`` (across a sag surface's axis) lies inside its support and its profile's domain: the
    radius of the largest disc around it within both (0 outside)."""
    room = apertures.room(support, a, b)
    if surf.profile_edge is not None:
        room = min(room, apertures.room(surf.profile_edge, a, b))
    k1c2 = (1.0 + surf.conic) * surf.curvature * surf.curvature
    if k1c2 > 0.0:
        rho = abs(a) if surf.cylindrical else math.sqrt(a * a + b * b)
        room = min(room, 1.0 / math.sqrt(k1c2) - rho)
    return max(room, 0.0)


def _sag_window(surf: SurfaceG, a: float, b: float, radius: float, rho_lo: float, rho_hi: float) -> tuple[float, float]:
    """The range of the profile's ``rho`` over the points within ``radius`` of ``(a, b)`` across the axis, within the
    support's range ``[rho_lo, rho_hi]``."""
    rho = abs(a) if surf.cylindrical else math.sqrt(a * a + b * b)
    first, last = max(rho - radius, rho_lo, 0.0), min(rho + radius, rho_hi)
    return (first, last) if first <= last else (rho, rho)


def _sag_hessian_bound(surf: SurfaceG, rho_first: float, rho_last: float) -> float:
    """A bound of the norm of a sag profile's Hessian (without its axicon term) over ``rho_first <= rho <= rho_last``: the
    conic part's principal values are ``c / S^3`` (radial) and ``c / S`` (across), ``S`` monotonic in ``rho``; the
    polynomial's at most ``sum |A_j| (2j+4)(2j+3) rho_last^(2j+2)``; a two-variable shape by ``freeform.hessian_bound``.
    ``inf`` at the edge of the profile's domain."""
    if surf.freeform is not None:
        return freeform_hessian_bound(surf, rho_first, rho_last)
    k1c2 = (1.0 + surf.conic) * surf.curvature * surf.curvature
    smallest = math.inf
    for rho in (rho_first, rho_last):
        smallest = min(smallest, bounded_root(1.0 - k1c2 * rho * rho))
    if surf.curvature != 0.0 and smallest <= 0.0:
        return math.inf
    curvature = abs(surf.curvature)
    conic = curvature / (smallest * smallest * smallest) if curvature else 0.0
    conic = max(conic, curvature / smallest) if curvature else 0.0
    s = rho_last * rho_last
    poly, power = 0.0, s
    for j, coefficient in enumerate(surf.coefficients):
        poly += abs(coefficient) * (2 * j + 4) * (2 * j + 3) * power
        power *= s
    power = rho_last
    for j, coefficient in enumerate(surf.odd_coefficients):
        poly += abs(coefficient) * (2 * j + 3) * (2 * j + 2) * power
        power *= s
    return conic + poly


def _profile_beyond(z: float) -> float:
    """The share of a Gaussian profile (density ``exp(-2 x^2)``, ``x`` in units of the 1/e^2 radius) beyond ``x = z``."""
    tail = 0.5 * erfc_float(math.sqrt(2.0) * abs(z))
    return tail if z >= 0.0 else 1.0 - tail


def _sag_region_share(surf: SurfaceG, leg: Leg, k_sigma: float | None, cfg: NumericalConfig, budget: BoxBudget) -> float | None:
    """A bound of the fraction of a beam that may meet the sag surface ``surf`` before the plane ``leg`` ends at (its end
    plane: an observation plane the chief ray crosses first), from the surface itself rather than a plane standing for it.

    The beam's energy flows along lines ``xi w_x(s) b_x + eta w_y(s) b_y`` off the chief ray (``xi``, ``eta``: fixed places
    in its profile, density ``exp(-2 (xi^2 + eta^2))``); the parallel rays the other bounds read lie at ``xi W_x``,
    ``eta W_y`` (``W`` the widest radius on the stretch). For a cell of the profile and a stretch ``[s0, s1]`` of the chief
    ray every such point lies in the box of ``s``, ``x = xi w`` and ``y = eta w`` with ``w`` between the narrowest radius on
    the stretch and ``W``, and on that box the plane's signed distance and the surface's local coordinates ``(a, b, z)`` are
    linear: their exact ranges. A line of the cell may meet the surface before the plane there only if part of the box lies
    before the plane, its ``(a, b)`` range meets the surface's support and the profile's domain, and ``z`` minus the sag
    can vanish (the sag between its bounds over that range of ``rho``, ``_sag_range_between``). The profile within ``K``
    radii is cut into REGION_GRID x REGION_GRID cells; a cell is clear when every stretch of the chief ray, halved up to
    REGION_STRETCH_DEPTH times (only as far as a line of the cell may lie before the plane), fails a test; the others are
    split in four, up to REGION_CELL_DEPTH times, and those still not clear count whole, with the profile beyond ``K``
    radii. Every box is weighed element by element (the same bits in every runtime). ``None``: no bound this way (no stated
    ``K``, a leg without a finite end plane, an unbounded support, more than cfg.max_region_boxes boxes)."""
    support = support_of(surf)
    if k_sigma is None or support.shape == "none" or not math.isfinite(leg.length) or leg.end_offset is None:
        return None
    d, g = leg.d, leg.beam
    dn_t = float(dot(d, leg.end_normal))
    if abs(dn_t) <= cfg.parallel_dot_tol:
        return None
    sigma = 1.0 if dn_t > 0.0 else -1.0
    s_lo, s_hi = reach_stretch(leg, k_sigma, cfg)
    scale = g.wavelength_nm * NM_TO_MM / (math.pi * g.n)
    whole = (np.array([s_lo - leg.first]), np.array([s_hi - leg.first]))
    narrow_x_all, wide_x = (float(v[0]) for v in _radius_ranges(g.qx, g.m2x, scale, *whole))
    narrow_y_all, wide_y = (float(v[0]) for v in _radius_ranges(g.qy, g.m2y, scale, *whole))
    start, p_t = leg.start, leg.start + leg.end_offset * d
    rel = start - surf.origin

    def coefficients(axis: Array, base: float) -> tuple[float, float, float, float]:
        return (base, float(dot(axis, d)), float(dot(axis, g.bx)), float(dot(axis, g.by)))

    plane_c = coefficients(leg.end_normal, float(dot(leg.end_normal, start - p_t)))
    a_c = coefficients(surf.u_axis, float(dot(surf.u_axis, rel)))
    b_c = coefficients(surf.v_axis, float(dot(surf.v_axis, rel)))
    z_c = coefficients(surf.normal, float(dot(surf.normal, rel)))
    k1c2 = (1.0 + surf.conic) * surf.curvature * surf.curvature
    domain = 1.0 / math.sqrt(k1c2) if k1c2 > 0.0 and surf.freeform is None and surf.profile_edge is None else math.inf
    tol = cfg.aperture_edge_tol_mm
    # the finest grid of the profile: cells are index ranges on it, their edges ``-K + i (2K / fine)``
    fine = REGION_GRID * 2 ** REGION_CELL_DEPTH
    edges = -k_sigma + np.arange(fine + 1) * (2.0 * k_sigma / fine)
    beyond = np.array([_profile_beyond(float(e)) for e in edges])

    def spans(lo: Array, hi: Array, narrow_r: Array, wide_r: float) -> tuple[Array, Array]:
        """The range of ``xi w`` for ``xi`` in ``[lo, hi]`` and ``w`` between ``narrow_r`` and ``wide_r``."""
        corners = (lo * narrow_r, lo * wide_r, hi * narrow_r, hi * wide_r)
        return (np.minimum(np.minimum(corners[0], corners[1]), np.minimum(corners[2], corners[3])),
                np.maximum(np.maximum(corners[0], corners[1]), np.maximum(corners[2], corners[3])))

    def may_meet(cells: NDArray[np.intp], s0: Array, s1: Array) -> NDArray[np.bool_]:
        """Whether a line of each cell (rows of index ranges ``i0, i1, j0, j1``) may meet the surface before the plane on
        its stretch ``[s0, s1]``."""
        narrow_x, _ = _radius_ranges(g.qx, g.m2x, scale, s0 - leg.first, s1 - leg.first)
        narrow_y, _ = _radius_ranges(g.qy, g.m2y, scale, s0 - leg.first, s1 - leg.first)
        x = spans(edges[cells[:, 0]], edges[cells[:, 1]], narrow_x, wide_x)
        y = spans(edges[cells[:, 2]], edges[cells[:, 3]], narrow_y, wide_y)
        terms = _box_terms((s0, s1), x, y)
        lo, hi = _linear_ranges_of(plane_c, terms)
        before = (lo if sigma > 0.0 else -hi) <= tol
        a_lo, a_hi = _linear_ranges_of(a_c, terms)
        b_lo, b_hi = _linear_ranges_of(b_c, terms)
        if support.shape == "circle":
            du = np.maximum(np.maximum(support.offset_u - a_hi, a_lo - support.offset_u), 0.0)
            dv = np.maximum(np.maximum(support.offset_v - b_hi, b_lo - support.offset_v), 0.0)
            on_support = du * du + dv * dv <= (support.p1 + tol) * (support.p1 + tol)
        elif support.shape == "rectangle":
            on_support = ((a_hi >= support.offset_u - support.p1 - tol) & (a_lo <= support.offset_u + support.p1 + tol)
                          & (b_hi >= support.offset_v - support.p2 - tol) & (b_lo <= support.offset_v + support.p2 + tol))
        else:
            on_support = np.ones(s0.shape, dtype=bool)
        straddles_a = (a_lo <= 0.0) & (a_hi >= 0.0)
        near_a = np.where(straddles_a, 0.0, np.minimum(np.abs(a_lo), np.abs(a_hi)))
        far_a = np.maximum(np.abs(a_lo), np.abs(a_hi))
        if not surf.cylindrical or surf.walls:
            straddles_b = (b_lo <= 0.0) & (b_hi >= 0.0)
            near_b = np.where(straddles_b, 0.0, np.minimum(np.abs(b_lo), np.abs(b_hi)))
            far_b = np.maximum(np.abs(b_lo), np.abs(b_hi))
            r2_lo, r2_hi = near_a * near_a + near_b * near_b, far_a * far_a + far_b * far_b
        rho_lo, rho_hi = (near_a, far_a) if surf.cylindrical else (np.sqrt(r2_lo), np.sqrt(r2_hi))
        in_domain = rho_lo <= domain + tol
        sag_lo, sag_hi = _sag_ranges_between(surf, rho_lo, rho_hi)
        z_lo, z_hi = _linear_ranges_of(z_c, terms)
        meet = on_support & in_domain & (z_lo - sag_hi <= tol) & (z_hi - sag_lo >= -tol)
        if surf.walls:
            meet |= _wall_contact(surf, r2_lo, r2_hi, z_lo, z_hi, tol)
        return before & meet

    def last_before(cells: NDArray[np.intp]) -> Array:
        """The farthest chief-ray parameter at which a line of each cell may still lie before the plane (its points over
        the whole stretch: the plane's signed distance grows along the chief ray)."""
        x = spans(edges[cells[:, 0]], edges[cells[:, 1]], np.full(len(cells), narrow_x_all), wide_x)
        y = spans(edges[cells[:, 2]], edges[cells[:, 3]], np.full(len(cells), narrow_y_all), wide_y)
        across = sigma * (plane_c[2] * (0.5 * (x[0] + x[1])) + plane_c[3] * (0.5 * (y[0] + y[1])))
        spread = abs(plane_c[2]) * (0.5 * (x[1] - x[0])) + abs(plane_c[3]) * (0.5 * (y[1] - y[0]))
        return (tol - sigma * plane_c[0] - across + spread) / abs(plane_c[1])

    weighed = 0

    def open_cells(cells: NDArray[np.intp]) -> NDArray[np.bool_] | None:
        """Which cells are not clear: a stretch of the chief ray on which a line of the cell may meet the surface first."""
        nonlocal weighed
        found = np.zeros(len(cells), dtype=bool)
        last = last_before(cells)
        rows = np.arange(len(cells))
        s0, s1 = np.full(len(cells), s_lo), np.full(len(cells), s_hi)
        for depth in range(REGION_STRETCH_DEPTH + 1):
            keep = (s0 <= last[rows]) & ~found[rows]
            rows, s0, s1 = rows[keep], s0[keep], s1[keep]
            weighed += len(rows)
            if weighed > cfg.max_region_boxes or not budget.take(len(rows)):
                return None
            if not len(rows):
                break
            meets = may_meet(cells[rows], s0, s1)
            rows, s0, s1 = rows[meets], s0[meets], s1[meets]
            if depth == REGION_STRETCH_DEPTH:
                found[rows] = True
                break
            middle = 0.5 * (s0 + s1)
            rows = np.repeat(rows, 2)
            s0, s1 = np.stack([s0, middle], axis=1).ravel(), np.stack([middle, s1], axis=1).ravel()
        return found

    step = 2 ** REGION_CELL_DEPTH
    ii, jj = np.meshgrid(np.arange(REGION_GRID) * step, np.arange(REGION_GRID) * step, indexing="ij")
    cells = np.stack([ii.ravel(), ii.ravel() + step, jj.ravel(), jj.ravel() + step], axis=1).astype(np.intp)
    for level in range(REGION_CELL_DEPTH + 1):
        found = open_cells(cells)
        if found is None:
            return None
        cells = cells[found]
        if level == REGION_CELL_DEPTH or not len(cells):
            break
        half = (cells[:, 1] - cells[:, 0]) // 2
        i_mid, j_mid = cells[:, 0] + half, cells[:, 2] + half
        cells = np.concatenate([np.stack([cells[:, 0], i_mid, cells[:, 2], j_mid], axis=1), np.stack([i_mid, cells[:, 1], cells[:, 2], j_mid], axis=1),
                                np.stack([cells[:, 0], i_mid, j_mid, cells[:, 3]], axis=1), np.stack([i_mid, cells[:, 1], j_mid, cells[:, 3]], axis=1)])
    shares = [(float(beyond[i0]) - float(beyond[i1])) * (float(beyond[j0]) - float(beyond[j1])) for i0, i1, j0, j1 in cells.tolist()]
    inside = 1.0 - 2.0 * _profile_beyond(k_sigma)
    return min(1.0, correctly_rounded_sum(shares) + (1.0 - inside * inside))


def _support_side(surf: SurfaceG, point: Array, normal: Array, side: float, tol: float) -> int:
    """Where a plane surface's support lies against the plane through ``point`` with unit ``normal`` (``side``: the sign of
    the light's side): ``1`` wholly on the far side (``side * (p - point) . normal > tol`` for every point), ``-1`` wholly on
    the near side, ``0`` otherwise. Exact for a circle and a rectangle (their extent along the normal), the circle about the
    offset that holds any other bounded shape; an unbounded support is ``0``."""
    support = support_of(surf)
    if not apertures.bounded(support):
        return 0
    centre = surf.origin + support.offset_u * surf.u_axis + support.offset_v * surf.v_axis
    a_u, a_v = abs(float(dot(surf.u_axis, normal))), abs(float(dot(surf.v_axis, normal)))
    if support.shape == "rectangle":
        half = support.p1 * a_u + support.p2 * a_v
    else:
        half = (support.p1 if support.shape == "circle" else apertures.reach(support)) * math.sqrt(a_u * a_u + a_v * a_v)
    at = side * float(dot(centre - point, normal))
    return 1 if at - half > tol else -1 if at + half < -tol else 0


def _curved_side(surf: SurfaceG, point: Array, normal: Array, side: float, tol: float) -> int:
    """``_support_side`` of a curved surface: of the straight cylinder about its axis that holds its support between the lowest and
    the highest place its profile reaches there (``0`` where that is not bounded, or with walls)."""
    if surf.walls:
        return 0
    if surf.geometry == "sphere":
        reach, radius = surf.aperture_radius + surf.mount_margin, abs(surf.radius)
        if not reach < radius:
            return 0
        rim = math.sqrt((radius - reach) * (radius + reach))
        axis, base, low, high = surf.cap_axis, surf.center, rim, radius
    else:
        support = support_of(surf)
        if not apertures.bounded(support):
            return 0
        reach, axis = apertures.reach(support), surf.normal
        base = surf.origin + support.offset_u * surf.u_axis + support.offset_v * surf.v_axis
        low, high = _sag_range(surf, _support_rho(surf, support)[1])
        if not math.isfinite(low + high):
            return 0
    along = float(dot(axis, normal))
    at = side * float(dot(base - point, normal))
    ends = (at + side * low * along, at + side * high * along)
    half = reach * math.sqrt(max((1.0 - along) * (1.0 + along), 0.0))
    return 1 if min(ends) - half > tol else -1 if max(ends) + half < -tol else 0


def _facet_list(surf: SurfaceG, shown: int = 8) -> str:
    """The triangles of a facet patch, at most ``shown`` of them listed."""
    triangles = surf.facet.triangles if surf.facet is not None else ()
    listed = ", ".join(str(k) for k in triangles[:shown])
    return listed + (f" and {len(triangles) - shown} more" if len(triangles) > shown else "")


def _far_field(g: GState) -> float:
    """The larger of the beam's two far-field half angles (1/e^2, rad)."""
    scale = g.wavelength_nm * NM_TO_MM / (math.pi * g.n)
    return max(math.sqrt(m2 * scale / q.imag) for q, m2 in ((g.qx, g.m2x), (g.qy, g.m2y)))


def _max_radius(pk: _Packet) -> float | None:
    """The Gaussian beam radius drawn along a segment (``None``: no valid Gaussian beam; behind a central obstruction the
    state is only the envelope of the unobstructed beam, not the annulus's radius)."""
    g = pk.gstate
    return max(g.radius("x"), g.radius("y")) if g.valid and not pk.chief_obstructed else None


def reach_along(scene: Scene, cfg: NumericalConfig, si: int | None, point: Array, d: Array, reach: float | None, side: float,
                 every_hit: bool = False) -> float | None:
    """How far a curved surface ``si`` lies beyond (``side`` +1: along ``d``) or back from (``side`` -1) the plane across
    ``d`` through its point ``point``, for the rays parallel to ``d`` within ``reach`` of ``point`` that meet it (0 when
    it does not lie that way): ``None`` for a plane surface; ``inf`` where nothing bounds it (no reach, an unbounded
    support). Each bound below is sound by itself; the smallest is taken.

    * A sphere of centre ``C`` within the envelope, where the envelope stays inside the cap (every such ray meets the
      cap at the root nearest the point): a ray at offset ``rho`` meets it ``z = -a + sgn(a) sqrt(a^2 - 2 rho . u -
      |rho|^2)`` along ``d`` from the plane (``u = point - C``, ``a = d . u``). With ``p`` the distance of ``u`` from
      the ray, it lies at most ``|a| - sqrt(a^2 - 2 reach p - reach^2)`` toward ``-sgn(a) d`` (the way it bends) and at
      most ``sqrt(a^2 + m) - |a|`` the other way (``m``: ``p^2``, or ``2 reach p - reach^2`` for ``p > reach``).
    * A sphere's whole cap (``cap_extent``): the range of ``d . (P - point)`` over its points (also where a ray of the
      envelope passes the cap's rim and meets its far part).
    ``every_hit`` (the surface a ray meets first, ``_taken_before``): a sphere's nearest-root bound only where no ray of
    the envelope meets the cap first at the other root of its line (``other_root_clear``), else its whole cap.
    * A sag surface (``sag_extent``): the slab of its sag range over the part of its support such a ray can meet, and
      the box of its whole support's extent along the ray."""
    if si is None:
        return None
    surf = scene.surfaces[si]
    if surf.geometry == "plane":
        return None
    if reach is None or not math.isfinite(reach):
        return math.inf
    if surf.geometry == "sphere":
        lo, hi = cap_extent(cfg, surf, point, d)
        rel = point - surf.center
        a = float(dot(d, rel))
        if a != 0.0:
            p = math.sqrt(max(float(dot(rel, rel)) - a * a, 0.0))
            bends = (side > 0.0) == (a < 0.0)  # (the side the surface bends to: a sphere whose centre lies that way)
            disc = a * a - 2.0 * reach * p - reach * reach
            if bends:
                bound = abs(a) - math.sqrt(disc) if disc > 0.0 else math.inf
            else:
                bound = max(math.sqrt(a * a + (p * p if p <= reach else 2.0 * reach * p - reach * reach)) - abs(a), 0.0)
            m = p * p if p <= reach else 2.0 * reach * p - reach * reach
            far = max(abs(a) - math.sqrt(disc) if disc > 0.0 else math.inf,
                      math.sqrt(a * a + m) - abs(a))  # (the farthest root either way)
            spread = math.sqrt(reach * reach + far * far)
            if math.isfinite(bound) and inside_cap(surf, point, spread) and (
                    not every_hit or other_root_clear(cfg, surf, point, d, a, spread)):
                lo, hi = (lo, min(hi, bound)) if side > 0.0 else (max(lo, -bound), hi)
    elif surf.geometry == "sag":
        lo, hi = sag_extent(cfg, surf, point, d, reach)
    else:
        return math.inf
    return max(hi, 0.0) if side > 0.0 else max(-lo, 0.0)


def other_root_clear(cfg: NumericalConfig, surf: SurfaceG, point: Array, d: Array, a: float, radius: float) -> bool:
    """Whether every ray of the envelope meets a sphere first at the root of its line nearest the chief ray's hit
    ``point``, not at the other one: always where the chief line enters the sphere at ``point`` (``a = d . (point -
    C) < 0``: the other roots lie ahead); else the chief line crossed the sphere before, at ``P2 = point - 2 a d``, and
    the other root of each envelope line lies within ``radius`` of ``P2`` (across ``d`` within the reach, along it
    within the nearest roots' spread, ``reach_along``). None of them is on the cap when every point within
    ``radius`` of ``P2`` lies below the cap's rim plane, ``(P2 - C) . cap_axis + radius < rim`` (that coordinate
    changes by at most the distance; the rim from the support with the edge tolerance, as ``cap_extent``)."""
    if a < 0.0:
        return True
    sphere_r = abs(surf.radius)
    support = surf.aperture_radius + surf.mount_margin + cfg.aperture_edge_tol_mm
    rim = bounded_root(sphere_r * sphere_r - support * support, sphere_r * sphere_r)
    other = point - (2.0 * a) * d
    return float(dot(other - surf.center, surf.cap_axis)) + radius < rim


def inside_cap(surf: SurfaceG, point: Array, radius: float) -> bool:
    """Whether every point of a sphere within ``radius`` of its point ``point`` lies inside the cap (the points with
    ``(P - C) . cap_axis >= rim``, within its support): ``radius`` below the point's distance to the cap's rim circle,
    which is at least its distance from the rim's plane along the axis, or from the rim's cylinder across it while it
    stays on the cap's side of the centre."""
    sphere_r = abs(surf.radius)
    support = surf.profile_edge.p1 if surf.profile_edge is not None else min(surf.aperture_radius + surf.mount_margin, sphere_r)
    rim = bounded_root(sphere_r * sphere_r - support * support, sphere_r * sphere_r)
    rel = point - surf.center
    axial = float(dot(rel, surf.cap_axis))
    across = math.sqrt(max(float(dot(rel, rel)) - axial * axial, 0.0))
    return radius < max(axial - rim, min(support - across, axial))


def cap_extent(cfg: NumericalConfig, surf: SurfaceG, point: Array, d: Array) -> tuple[float, float]:
    """The range of ``d . (P - point)`` over the points ``P`` of a sphere's cap (centre ``C``, radius ``R``, the points
    with ``(P - C) . cap_axis >= rim``, ``rim`` from its support radius): the sphere's extreme ``+-R`` along ``d`` where
    the cap holds it, else on the rim circle."""
    radius = abs(surf.radius)
    support = surf.aperture_radius + surf.mount_margin + cfg.aperture_edge_tol_mm
    profile = surf.profile_edge.p1 if surf.profile_edge is not None else support
    rim = bounded_root(radius * radius - profile * profile, radius * radius)
    axis = surf.cap_axis
    along = float(dot(d, axis))
    across = math.sqrt(max(1.0 - along * along, 0.0))
    ring = math.sqrt(max(radius * radius - rim * rim, 0.0))
    top = radius if along * radius >= rim else rim * along + ring * across
    bottom = -radius if -along * radius >= rim else rim * along - ring * across
    if surf.profile_edge is not None:
        top = max(top, rim * along + support * across)
        bottom = min(bottom, rim * along - support * across)
    offset = float(dot(d, surf.center - point))
    return offset + bottom, offset + top


def sag_extent(cfg: NumericalConfig, surf: SurfaceG, point: Array, d: Array, reach: float) -> tuple[float, float]:
    """The range of ``z_d = d . (P - point)`` over the points ``P`` of a sag surface (``optics/surfaces/sag.py``) that
    a ray parallel to ``d`` within ``reach`` of ``point`` meets inside the surface's support: the tighter of
    * the box: every point of the support, its sag within the support's sag range;
    * the slab: such a hit lies within ``(reach + dz |n x d|) / |d . n|`` of ``point`` across the axis ``n`` (``dz`` the
      support's sag depth: a vector across ``n`` shrinks by at most ``|d . n|`` across ``d``), so its sag lies in the
      range over that window of the support (``_sag_window``), and ``z_d (d . n) = z - z_point - rho . n`` with
      ``|rho . n| <= reach |n x d|``.
    ``(-inf, inf)`` for an unbounded support."""
    support = support_of(surf)
    if not apertures.bounded(support):
        return -math.inf, math.inf
    n, u_axis, v_axis = surf.normal, surf.u_axis, surf.v_axis
    ou, ov = support.offset_u, support.offset_v
    rho_lo, rho_hi = _support_rho(surf, support)
    z_lo, z_hi = _sag_range(surf, rho_hi)
    dn = float(dot(d, n))
    du, dv = float(dot(d, u_axis)), float(dot(d, v_axis))
    # the box: every point of the support, its sag within the range
    centre = float(dot(d, surf.origin - point)) + ou * du + ov * dv
    lo = centre - apertures.spread(support, -du, -dv) + min(z_lo * dn, z_hi * dn)
    hi = centre + apertures.spread(support, du, dv) + max(z_lo * dn, z_hi * dn)
    if abs(dn) > cfg.parallel_dot_tol and math.isfinite(z_hi - z_lo):  # the slab, over the window
        side = n - dn * d
        across = math.sqrt(max(float(dot(side, side)), 0.0))
        tilt = reach * across
        rel = point - surf.origin
        window = _sag_window(surf, float(dot(rel, u_axis)), float(dot(rel, v_axis)),
                             (reach + (z_hi - z_lo) * across) / abs(dn), rho_lo, rho_hi)
        w_lo, w_hi = _sag_range_between(surf, *window)
        z_point = float(dot(rel, n))
        first, second = (w_lo - z_point - tilt) / dn, (w_hi - z_point + tilt) / dn
        lo, hi = max(lo, min(first, second)), min(hi, max(first, second))
    return lo, hi


def curved_plane(scene: Scene, cfg: NumericalConfig, si: int | None, point: Array, d: Array, reach: float | None,
                  side: float, every_hit: bool = False) -> tuple[Array, float, float] | None:
    """A curved surface ``si`` at its point ``point``, for the rays parallel to ``d`` within ``reach`` of it: a plane
    normal and how far back and ahead along ``d`` the surface lies from that plane through ``point`` -- it lies between
    the plane shifted ``back`` against ``d`` and ``ahead`` along it (``inf``: not bounded). ``None``: a plane surface.
    A sphere: the plane across ``d`` (``reach_along``). A sag surface: of its tangent plane at the point, the surface
    within ``|D| (n_t . n) / |d . n_t|`` of it along a ray (``sag_tangent``), and the plane across ``d``, the one that
    lies nearer the point on the ``side`` used (+1: ahead, an end surface; -1: back, a start surface).
    ``every_hit``: a sag surface's tangent plane only where it holds every hit of such a ray (``sag_tangent``'s
    axis window), not only the one that continues the point's, and a sphere's nearest roots only where no such ray
    meets the cap first at the other root of its line (the surface a ray meets first, ``_taken_before``)."""
    if si is None or scene.surfaces[si].geometry == "plane":
        return None
    surf = scene.surfaces[si]
    back = reach_along(scene, cfg, si, point, d, reach, -1.0, every_hit)
    ahead = reach_along(scene, cfg, si, point, d, reach, 1.0, every_hit)
    across = (d, math.inf if back is None else back, math.inf if ahead is None else ahead)
    if surf.geometry == "sag" and reach is not None and math.isfinite(reach):
        tangent = sag_tangent(cfg, surf, point, d, reach, every_hit)
        used = 2 if side > 0.0 else 1
        if tangent is not None and tangent[used] <= across[used]:
            return tangent
    return across


def sag_tangent(cfg: NumericalConfig, surf: SurfaceG, point: Array, d: Array, reach: float,
                 every_hit: bool = False) -> tuple[Array, float, float] | None:
    """A sag surface near its point ``point`` as its tangent plane there (unit normal ``n_t``, ``local_normals``) and the
    surface's deviation from it. A hit of a ray parallel to ``d`` within ``reach`` lies within ``r`` of the point
    across the axis, where the profile departs from its tangent plane by at most ``D(r) = H r^2 / 2 + 2 |L| r`` (``H``
    a bound of its Hessian over that window of ``rho``, ``_sag_hessian_bound``; ``L`` the axicon term, by its slope);
    along the ray that is ``D(r) (n_t . n) / |d . n_t|``. ``r`` is the smaller of
    * ``(reach + dz |n x d|) / |d . n|`` (``sag_extent``'s window; every hit), and
    * where that window does not localize the hits (wider than the support's range of ``rho``; a ray across the axis'
      plane, as on an off-axis paraboloid's reflected leg) and not ``every_hit``, a radius ``r`` with ``F(r) < r``,
      ``F(r) = sqrt(reach^2 + ((D(r) (n_t . n) + reach |n_t x d|) / |d . n_t|)^2)`` the farthest a hit within ``r``
      can lie, the disc of radius ``r`` inside the support (``_room_in_support``): the hit that continues the chief
      ray's as the offset grows cannot leave it. Another hit of the same line (a fold of the surface across the ray,
      the near rim of a steep surface the beam passes) is not taken into account there.
    ``None``: not bounded this way (a ray along the tangent plane, an unbounded support, no such radius; with
    ``every_hit``, an axis window that does not localize the hits)."""

    support = support_of(surf)
    if not apertures.bounded(support):
        return None
    n = surf.normal
    dn = float(dot(d, n))
    rel = point - surf.origin
    a_point, b_point = float(dot(rel, surf.u_axis)), float(dot(rel, surf.v_axis))
    normal = sag_local_normals(surf, np.array([a_point]), np.array([b_point]))[0]
    dn_t = float(dot(d, normal))
    if abs(dn_t) <= cfg.parallel_dot_tol:
        return None
    rho_lo, rho_hi = _support_rho(surf, support)
    tilt_n = n - dn * d
    tilt_t = normal - dn_t * d
    across_n = math.sqrt(max(float(dot(tilt_n, tilt_n)), 0.0))
    across_t = math.sqrt(max(float(dot(tilt_t, tilt_t)), 0.0))
    along = abs(float(dot(normal, n)))

    def deviation(radius: float) -> float:
        first, last = _sag_window(surf, a_point, b_point, radius, rho_lo, rho_hi)
        return 0.5 * _sag_hessian_bound(surf, first, last) * radius * radius + 2.0 * abs(surf.linear) * radius

    radius = math.inf
    if abs(dn) > cfg.parallel_dot_tol:
        z_lo, z_hi = _sag_range(surf, rho_hi)
        radius = (reach + (z_hi - z_lo) * across_n) / abs(dn)
    if not radius <= rho_hi - rho_lo:  # (the axis window does not localize the hits: the continuation's, inside the support)
        if every_hit:
            return None
        room = _room_in_support(surf, support, a_point, b_point)

        def farthest(trial: float) -> float:  # (F: the farthest a hit within ``trial`` can lie)
            far = (deviation(trial) * along + reach * across_t) / abs(dn_t)
            return math.sqrt(reach * reach + far * far)

        trial = reach * (1.0 + across_t / abs(dn_t))
        for _ in range(SAG_WINDOW_STEPS):
            if trial >= min(radius, room):
                break
            if farthest(trial) < trial:
                # (F increases with r: each F(r) (1 + margin) from a radius with F(r) < r has the same property)
                for _ in range(SAG_WINDOW_STEPS):
                    smaller = farthest(trial) * (1.0 + PREFILTER_REL_MARGIN)
                    if not smaller < trial:
                        break
                    trial = smaller
                radius = trial
                break
            trial *= SAG_WINDOW_GROWTH
    if not math.isfinite(radius):
        return None
    if surf.profile_edge is not None and radius >= apertures.room(surf.profile_edge, a_point, b_point):
        return None  # a bound from the analytic Hessian cannot cross the seam onto the flange
    gap = deviation(radius) * along / abs(dn_t)
    if not math.isfinite(gap):
        return None
    if surf.freeform is not None or surf.coefficients or surf.odd_coefficients or surf.linear != 0.0 or surf.curvature == 0.0:
        return normal, gap, gap
    # a conic profile bends one way (toward +n for c > 0): along the ray the surface lies on one side of the plane
    ahead = (surf.curvature > 0.0) == (dn_t > 0.0)
    return normal, 0.0 if ahead else gap, gap if ahead else 0.0


def sphere_tangent(cfg: NumericalConfig, surf: SurfaceG, point: Array, d: Array, reach: float) -> tuple[Array, float, float] | None:
    """A sphere near its point ``point`` as its tangent plane there (unit normal ``n_t = (point - C) / R``) and how far back
    and ahead along ``d`` it lies from that plane for the lines parallel to ``d`` within ``reach`` of ``point`` that meet
    it at the root that continues the point's. A point ``X`` of the sphere lies ``|X - point|^2 / (2 R)`` from the
    tangent plane, toward the centre. Such a hit lies within ``l`` of the point when ``F(l) < l``, ``F(l) = sqrt(reach^2
    + ((reach sin + l^2 / (2 R)) / cos)^2)`` the farthest a hit within ``l`` can lie (``cos = |d . n_t|``; as ``rho``
    grows the root cannot leave the disc), so the sphere lies within ``l^2 / (2 R cos)`` of the plane along ``d``, on
    the centre's side; and only where the cap holds every point within ``l`` (``inside_cap``). ``None``: no such ``l``
    (a ray near grazing), or the cap's rim within it."""
    radius = abs(surf.radius)
    rel = point - surf.center
    n_t = rel / math.sqrt(float(dot(rel, rel)))
    dn = float(dot(d, n_t))
    cos = abs(dn)
    if cos <= cfg.parallel_dot_tol:
        return None
    sin = math.sqrt(max(1.0 - cos * cos, 0.0))

    def farthest(length: float) -> float:
        along = (reach * sin + length * length / (2.0 * radius)) / cos
        return math.sqrt(reach * reach + along * along)

    length = reach / cos
    for _ in range(SAG_WINDOW_STEPS):
        if length >= radius:
            return None
        if farthest(length) < length:
            break
        length *= SAG_WINDOW_GROWTH
    else:
        return None
    if not inside_cap(surf, point, length):
        return None
    shift = length * length / (2.0 * radius * cos)
    # (toward the centre: behind the plane along d where d leaves it outward, d . n_t > 0, else ahead)
    return (n_t, shift, 0.0) if dn > 0.0 else (n_t, 0.0, shift)


def off_area_far(index: SceneIndex, area_planes: list[int], pk: _Packet, times: Array) -> None:
    """The chief ray does not cross an observation plane with an active area beyond the scene's reach along it
    (``SceneIndex.reach_along``, which holds every active area): such a crossing lies off the area, and it is where a
    ray nearly parallel to the plane meets it (10^14 mm on for a ray 2e-12 off parallel to a plane 200 mm away), so
    whether it exists at all would follow the last bits of the ray's direction (``parallel_dot_tol``). What part of the
    beam crosses the plane on its area is the leg's partial crossing (``decisions.leg_partial_crossings``), as for a chief ray
    parallel to the plane."""
    chief = times[area_planes, 0]
    finite = np.isfinite(chief)
    if not finite.any():
        return
    reach = index.reach_along(pk.o[0], pk.d[0])
    beyond = [i for i, t, ok in zip(area_planes, chief.tolist(), finite.tolist()) if ok and t > reach]
    if beyond:
        times[beyond, 0] = np.inf


def _on_the_support(cfg: NumericalConfig, pk: _Packet, surf: SurfaceG,
                    h: Hits) -> tuple[GState, ApertureG, tuple[float, float], Array, Array, float]:
    """The packet's Gaussian beam at the chief ray's hit, and the surface's support across it."""
    normal = surf.normal if surf.geometry == "plane" else h.normal[0]
    frame = clipping.aperture_frame(cfg, surf, h, abs(float(dot(pk.d[0], normal))))
    return (propagate(pk.gstate, float(h.t[0])), replace(support_of(surf), obstruction=0.0), (float(h.u[0]), float(h.v[0])), *frame)


def on_support(cfg: NumericalConfig, quad_rule: tuple[Array, Array], pk: _Packet, surf: SurfaceG, h: Hits) -> float:
    """The share of the packet's Gaussian beam, propagated to the chief ray's hit, that falls on the surface's support."""
    return transmission_fraction(*_on_the_support(cfg, pk, surf, h), cfg, quad_rule)


def beside_support(cfg: NumericalConfig, quad_rule: tuple[Array, Array], pk: _Packet, surf: SurfaceG, h: Hits) -> float:
    """The share of that beam that falls beyond the support (``clipping.beyond_share``)."""
    return clipping.beyond_share(cfg, quad_rule, *_on_the_support(cfg, pk, surf, h))


def off_axis_curved(surf: SurfaceG, d0: Array) -> bool:
    """A curved support (a sag surface, a sphere) met by the chief ray ``d0`` more than ``CURVED_SUPPORT_AXIS_SIN_TOL`` (sine)
    from its axis: ``on_support`` maps the support onto the plane at the chief ray's hit, which is the shadow of the
    sagged surface along the beam only along that axis."""
    if surf.geometry == "plane":
        return False
    axis = surf.normal if surf.geometry == "sag" else surf.cap_axis
    along = float(dot(d0, axis))
    return math.sqrt(max(0.0, 1.0 - along * along)) > CURVED_SUPPORT_AXIS_SIN_TOL


def support_share_beside(cfg: NumericalConfig, quad_rule: tuple[Array, Array], pk: _Packet, surf: SurfaceG) -> float | None:
    """The share of the packet's Gaussian beam on the support of a plane or sag surface its chief ray does not meet: the
    Gaussian integral (``transmission_fraction``) over the support in the plane of the surface's vertex, the beam
    propagated to where the chief ray crosses that plane, on the surface's ``(u, v)`` (a sag surface's clear aperture is
    measured on them along its axis). ``None`` for another geometry, or when the chief ray does not cross the plane ahead."""
    if surf.geometry not in ("plane", "sag"):
        return None
    d0 = pk.d[0]
    along = float(dot(d0, surf.normal))
    if abs(along) <= cfg.parallel_dot_tol:
        return None
    t = float(dot(surf.origin - pk.o[0], surf.normal)) / along
    if not t > 0.0:
        return None
    rel = pk.o[0] + t * d0 - surf.origin
    g = propagate(pk.gstate, t)
    return transmission_fraction(g, replace(support_of(surf), obstruction=0.0), (float(dot(rel, surf.u_axis)), float(dot(rel, surf.v_axis))),
                                 surf.u_axis, surf.v_axis, abs(along), cfg, quad_rule)


@dataclass(eq=False)
class FootprintBounds:
    """Bound the footprint of a straight beam against plane, sphere and sag supports."""

    scene: Scene
    cfg: NumericalConfig
    index: SceneIndex
    bounding: bool
    out: TraceOutput
    paths: PacketOperations
    accounting: TraceAccounting
    balls: dict[int, list[tuple[Array, float]]]
    interior: dict[str, set[str]]
    surface_index: dict[str, int]
    watch: list[int]
    clipping: ApertureClipping
    pupil_cells: PupilCells
    straight: StraightPropagation
    record_turned: bool  # (whether what surfaces beside the chief rays turn out of the beams is recorded, ``TurnedShare``)

    def tail_surfaces(self, pk: _Packet, leg: Leg | None, skip: set[str], lead: int | None, *,
                      own: bool = False, limits: Mapping[int, float] | None = None) -> list[tuple[int, float | None]]:
        """The physical surfaces beside the chief ray that the beam's energy-flow lines within ``K`` radii may meet on the leg
        ``leg`` before its end plane while no pupil ray need meet them -- launched on a converging beam the pupil rays close
        toward its waist and pass well inside the Gaussian envelope there --, with the fraction of the beam that may meet each
        first (``lower_share.possible_meeting_share``; ``None``: not bounded), those above the line's negligible level only.
        A surface's balls (``decisions._surface_balls``) must come within ``sqrt(2) K`` times the beam's widest radius of the
        chief ray's stretch the leg's light occupies (``reach_stretch``) and not lie wholly beyond the end plane or behind the
        start plane. Left out: ``skip`` (ids weighed already), the surface the chief ray meets next (``lead``) and the one the
        leg began at, the other surfaces of their elements (light reaching them first passes beside the surface met: its clear
        aperture books it), and the faces of the body the beam travels in. ``own``: those last two alone, for what they turn
        out of the beam (``own_faces_beside``), without a face of the element that light in ``pk.medium`` cannot meet (a cube's
        coating, for light outside it), one wholly on or behind the plane the leg starts at, or another patch of the same
        facet surface (``clipping.facet_edge``). None of the elements the light passes beside (``_Packet.passes_owner``, ``shaded``), and none
        without a leg (no valid Gaussian state) or for a beam of unknown power. Behind a central obstruction the fractions are of the
        unobstructed beam, which holds the annulus (``decisions.beam_part_W``). ``limits``: per surface, a fraction above the
        negligible level past which the caller needs no closer value: a larger one is given as that."""
        if (leg is None or pk.power_bound_W is not None or not pk.gstate.valid
                or leg.end_offset is None or not math.isfinite(leg.length)):
            return []
        k_sigma = straight.beam_envelope_sigmas(self.accounting, pk)
        if k_sigma is None:
            return []
        cfg, surfaces = self.cfg, self.scene.surfaces
        ends = tuple(i for i in (lead, self.surface_index.get(pk.segment_start or "")) if i is not None)
        owners = {surfaces[i].owner_id for i in ends}
        s_lo, s_hi = reach_stretch(leg, k_sigma, cfg)
        w_most = widest(leg.beam, (min(s_lo - leg.first, 0.0), max(s_hi - leg.first, leg.length))) * (1.0 + PREFILTER_REL_MARGIN)
        reach = math.sqrt(2.0) * k_sigma * w_most + cfg.aperture_edge_tol_mm
        level = self.accounting.negligible_level(pk)
        d = leg.d
        a_point, span = leg.start + s_lo * d, s_hi - s_lo
        end_point, start_point = leg.start + leg.end_offset * d, leg.start + leg.start_offset * d
        side_e = 1.0 if float(dot(d, leg.end_normal)) > 0.0 else -1.0
        side_s = 1.0 if float(dot(d, leg.start_normal)) > 0.0 else -1.0
        tol = cfg.aperture_edge_tol_mm
        power = pk.chief_power() / pk.annulus_fraction if pk.chief_obstructed and pk.annulus_fraction > 0.0 else pk.chief_power()
        out: list[tuple[int, float | None]] = []
        for si in self.index.physical_ids:
            surf = surfaces[si]
            inside = self.interior.get(surf.owner_id, ())
            if (si in ends or surf.surface_id in skip or surf.owner_id == pk.passes_owner or surf.owner_id in pk.shaded
                    or (surf.owner_id in owners or pk.medium in inside) != own):
                continue
            if own and ((pk.medium not in (media := {surf.medium_pos, surf.medium_neg}) and media <= set(inside))
                        or (surf.facet is not None and any((f := surfaces[i].facet) is not None and f.mesh_id == surf.facet.mesh_id for i in ends))
                        or (surf.geometry == "plane" and not surf.walls
                            and _support_side(surf, start_point + 2.0 * tol * d, leg.start_normal, side_s, tol) < 0)):
                continue
            if surf.geometry == "plane" and not apertures.bounded(support_of(surf)):
                along = float(dot(d, surf.normal))
                f0 = float(dot(a_point - surf.origin, surf.normal))
                f1 = f0 + span * along
                near = f0 * f1 <= 0.0 or min(abs(f0), abs(f1)) <= reach * math.sqrt(max(1.0 - along * along, 0.0)) + tol
            else:
                near = False
                balls = self.surface_balls(si)
                # (a plane surface lies at least as far from the stretch as its plane when the stretch keeps to one side)
                plane_gap = 0.0
                if surf.geometry == "plane" and not surf.walls:
                    f0 = float(dot(a_point - surf.origin, surf.normal))
                    f1 = f0 + span * float(dot(d, surf.normal))
                    plane_gap = min(abs(f0), abs(f1)) if f0 * f1 > 0.0 else 0.0
                    # (its support, exactly: wholly beyond the end plane or wholly behind the start plane, nothing of the leg's
                    # light meets it on the leg -- a parallel plate beside the leg's start or end, closer than its radius)
                    if (_support_side(surf, end_point, leg.end_normal, side_e, tol) > 0
                            or _support_side(surf, start_point, leg.start_normal, side_s, tol) < 0):
                        continue
                elif surf.geometry != "plane" and (_curved_side(surf, end_point, leg.end_normal, side_e, tol) > 0
                                                   or _curved_side(surf, start_point, leg.start_normal, side_s, tol) < 0):
                    continue  # (likewise)
                for centre, radius in balls:
                    rel = centre - a_point
                    along = min(max(float(dot(rel, d)), 0.0), span)
                    off = rel - along * d
                    gap = max(math.sqrt(float(dot(off, off))) - radius, plane_gap) - tol
                    # (a line at profile place xi lies within |xi| W of the chief ray on the stretch: one reaching the ball there
                    # has |xi| >= gap / W, a share of at most exp(-2 (gap / W)^2) of the beam; the lines beyond the K square, which
                    # may reach past the stretch, hold at most half the negligible level, ``envelope_sigmas``)
                    if (gap <= reach and not (gap > 0.0 and exp_float(-2.0 * (gap / w_most) ** 2) * power <= 0.5 * level)
                            and side_e * float(dot(centre - end_point, leg.end_normal)) - radius <= tol
                            and side_s * float(dot(centre - start_point, leg.start_normal)) + radius >= -tol):
                        near = True
                        break
            if not near:
                continue
            share = possible_meeting_share(surf, leg, k_sigma, cfg, self.accounting.boxes(pk, cfg.max_path_boxes),
                                           None if limits is None else limits.get(si))
            if share is not None and self.accounting.negligible(pk, share * power):
                continue
            out.append((si, share))
        return out

    def tail_beside_chief(self, pk: _Packet, lead: int, lead_hit: Hits, met: tuple[str, ...] = ()) -> None:
        """The leg ends where the chief ray meets ``lead``: a physical surface beside the chief ray that the beam's tail may
        meet first (``FootprintBounds.tail_surfaces``; one a pupil ray meets on this leg is counted already, ``ApertureClipping.met_beside_chief``:
        ``met``) takes light that the beam's power, which follows its chief ray, still counts. Where the share it may take
        is bounded and the surface stops the light it meets (``straight.stops_light``: the share never reaches a plane again) it
        joins the shares taken on the way (``_Packet.take``: the planes behind read ``[P - S, P]``) with a
        ``POWER_TAKEN_BEFORE_PLANE`` warning stating the bound; otherwise -- no bound, or a surface that turns the light (a
        mirror, a lens or plate face, a splitter, a scattering absorber), which may send it to a plane behind, so ``P`` is no
        upper end there -- it joins ``power_scope`` (the beam's power behind it is out of model scope) with an
        ``OUT_OF_MODEL_SCOPE`` issue. What such a surface turns, on this leg and on every later one that meets it, is recorded
        (``turn_aside``). For a probe and behind a central obstruction that record is all: a probe's power is an upper bound
        already, and an annulus's own rule is ``obstruction.met_beside_obstruction``."""
        aside = self.bounding or pk.chief_obstructed
        if pk.power_bound_W is not None or not pk.gstate.valid or (aside and not self.record_turned):
            return
        leg = self.straight.leg(pk, (lead_hit.point[0], lead_hit.normal[0], float(lead_hit.t[0])), lead)
        p_in = pk.chief_power()
        lead_id = self.scene.surfaces[lead].surface_id
        tail = self.tail_surfaces(pk, leg, set(met), lead)
        self.turn_aside(pk, leg, [*tail, *((si, self.share_beside(pk, leg, si)) for si in (self.surface_index[at] for at in met)),
                                  *self.own_faces_beside(pk, leg, set(met), lead, lead_hit)])
        for si, share in () if aside else tail:
            surface_id = self.scene.surfaces[si].surface_id
            if surface_id in pk.power_scope:
                continue
            action = ("move the element or the beam so the beam clears it by more of its radius, or read the power at a plane "
                      "before that surface")
            if share is None or not straight.stops_light(self.scene, surface_id):
                pk.power_scope = (*pk.power_scope, surface_id)
                why = "is not bounded" if share is None else "is turned by it and may reach a plane behind"
                self.accounting.issue(make_issue(
                    ErrorCode.OUT_OF_MODEL_SCOPE, Status.OUT_OF_MODEL_SCOPE,
                    f"the share of beam {pk.path_id} that may meet {surface_id} before {lead_id} {why}: its power "
                    f"behind {lead_id} is not computed",
                    location=f"surface:{surface_id}", path_id=pk.path_id, surface_ids=[surface_id], next_surface_id=lead_id,
                    suggested_action=action))
                continue
            pk.take(surface_id, p_in * share)
            self.accounting.issue(make_issue(
                ErrorCode.POWER_TAKEN_BEFORE_PLANE, Status.WARNING,
                f"at most {p_in * share:.4g} W of beam {pk.path_id} may meet {surface_id} before {lead_id}",
                location=f"surface:{surface_id}", path_id=pk.path_id, surface_ids=[surface_id], next_surface_id=lead_id,
                tail_fraction_upper=share, tail_power_upper_W=p_in * share, suggested_action=action))

    def share_beside(self, pk: _Packet, leg: Leg | None, si: int) -> float | None:
        """A bound of the fraction of the beam that may meet the surface ``si`` beside its chief ray on the leg
        (``lower_share.possible_meeting_share``; ``None``: not bounded, as for a face of the body the beam travels in)."""
        if leg is None or pk.medium in self.interior.get(self.scene.surfaces[si].owner_id, ()):
            return None
        return possible_meeting_share(self.scene.surfaces[si], leg, straight.beam_envelope_sigmas(self.accounting, pk), self.cfg,
                                      self.accounting.boxes(pk, self.cfg.max_path_boxes))

    def own_faces_beside(self, pk: _Packet, leg: Leg | None, skip: set[str], lead: int, lead_hit: Hits) -> list[tuple[int, float | None]]:
        """The other faces of the element the chief ray meets next (``lead``), of the one it comes from and of the body it
        travels in that part of the beam may meet on the leg, with the fraction that may. A face of ``lead``'s element may
        lie beyond the plane of ``lead`` and take light that passes beside ``lead`` (the second face of a knife-edge mirror):
        at most what falls beyond ``lead``'s support besides what meets the face before that plane. The probe of the light
        beside ``lead`` meets no face of its element (``_Packet.passes_owner``)."""
        surfaces, d = self.scene.surfaces, pk.d[0]
        found = dict(self.tail_surfaces(pk, leg, skip, lead, own=True))
        others = [si for si in self.index.physical_ids if si != lead and surfaces[si].owner_id == surfaces[lead].owner_id]
        if leg is None or not others or surfaces[lead].facet is not None or not apertures.bounded(support_of(surfaces[lead])):
            return list(found.items())  # (the light beyond a facet patch's edge has an unknown fate already: ``clipping.facet_edge``)
        spill = beside_support(self.cfg, self.clipping.quad_rule, pk, surfaces[lead], lead_hit)
        far = max(float(dot(centre - pk.o[0], d)) + radius for si in others for centre, radius in self.surface_balls(si))
        if self.accounting.negligible(pk, spill * pk.chief_power()) or not (0.0 < far < math.inf):
            return list(found.items())
        past = self.straight.leg(pk, (point_along_ray(pk.o[0], d, far), d, far))
        limits = {si: before + spill for si in others if (before := found.get(si, 0.0)) is not None}
        for si, share in self.tail_surfaces(pk, past, skip, lead, own=True, limits=limits):
            if surfaces[si].owner_id == surfaces[lead].owner_id:
                before = found.get(si, 0.0)
                found[si] = None if before is None else min(1.0 if share is None else share, before + spill)
        return list(found.items())

    def turn_aside(self, pk: _Packet, leg: Leg | None, shares: Iterable[tuple[int, float | None]]) -> None:
        """Record what the surfaces ``shares`` (scene index, the fraction of the beam that may meet it, ``None``: up to all of
        it) turn out of a beam with a valid Gaussian state on ``leg`` (``TurnedShare``). Only surfaces that turn light: one
        that stops all it meets (``straight.stops_light``) sends none on. The light comes from the beam's envelope: the lines
        of the ``K`` square lie within ``sqrt(2) K`` beam radii of the chief ray, and their directions, the beam's own
        divergence included, within ``sqrt(2) K`` of its far-field half angles."""
        turning = [(si, share) for si, share in shares if not straight.stops_light(self.scene, self.scene.surfaces[si].surface_id)]
        k_sigma = straight.beam_envelope_sigmas(self.accounting, pk)
        if not turning or leg is None or k_sigma is None or not self.record_turned:
            return
        beam = straight.view(self.accounting, pk)
        g = leg.beam
        extent = math.sqrt(2.0) * k_sigma
        s_lo, s_hi = reach_stretch(leg, k_sigma, self.cfg)
        radius = extent * widest(g, (min(s_lo - leg.first, 0.0), max(s_hi - leg.first, leg.length)))
        for si, share in turning:
            self._turned(pk, si, pk.chief_power() if share is None else beam_part_W(beam, share), radius, extent * _far_field(g))

    def turned_on_the_way(self, pk: _Packet, end: tuple[Array, Array, float] | None) -> None:
        """``turn_aside`` for a leg that does not end at a physical surface: the absorbing plane that stops the beam (``end``: the
        chief ray's point, the plane's normal, the chief-ray parameter), or, for a beam that leaves the scene (``None``), a
        plane across the ray beyond the last surface."""
        if not self.record_turned or pk.power_bound_W is not None or not pk.gstate.valid or not self.index.physical_ids:
            return
        if end is None:
            o, d = pk.o[0], pk.d[0]
            far = max(float(dot(centre - o, d)) + radius for si in self.index.physical_ids for centre, radius in self.surface_balls(si))
            if not far > 0.0 or not math.isfinite(far):
                return
            end = (point_along_ray(o, d, far), d, far)
        leg = self.straight.leg(pk, end)
        self.turn_aside(pk, leg, [*self.tail_surfaces(pk, leg, set(), None), *self.tail_surfaces(pk, leg, set(), None, own=True)])

    def rays_turned(self, pk: _Packet, rows: NDArray[np.bool_], nearest: NDArray[np.intp], lead: int | None, s_end: float) -> None:
        """What surfaces turn out of a beam without a valid Gaussian state: the pupil rays ``rows`` meet ``nearest`` first,
        beside the chief ray. Those rays alone tell where the light is: up to the whole beam meets each such surface, anywhere
        on it, in directions within ``RAY_ENVELOPE_MARGIN`` times the widest of the live rays (as ``within_ray_envelope``). A surface
        none of them meets on the leg to ``lead`` (``s_end``: the chief-ray parameter there) takes the tail beyond them (``ray_tail``)."""
        if not self.record_turned or pk.gstate.valid or pk.power_bound_W is not None or pk.chief_obstructed or not pk.pupil_total:
            return
        met = rows & pk.pupil_mask() & (nearest >= 0)
        found = [si for si in sorted({int(si) for si in nearest[met]}) if self.scene.surfaces[si].interaction.kind != "observe"
                 and not straight.stops_light(self.scene, self.scene.surfaces[si].surface_id)]
        shares = [(si, 1.0) for si in found]
        shares.extend(self.ray_tail(pk, {*found, *(int(si) for si in nearest[met])}, lead, s_end))
        if not shares:
            return
        reach = self._ray_reach(pk)
        for si, share in shares:
            self._turned(pk, si, pk.chief_power() * share, math.inf, reach)

    def ray_tail(self, pk: _Packet, skip: set[int], lead: int | None, s_end: float) -> list[tuple[int, float]]:
        """The surfaces beside the chief ray of a beam without a valid Gaussian state that turn light and that none of its live pupil
        rays meets (``skip``: those met), with the fraction of the beam that may still meet each, above the line's negligible level.
        A live ray launched ``rho`` source radii off the chief ray and found ``r`` mm off it implies a local beam radius ``r / rho``
        (as ``pupil_reach``); ``w`` is the largest over the rays and over the stretch beside the surface, with what diffraction adds
        (rays alone meet in a point at a focus and stay parallel in a collimated beam): the smaller of the waist ``M^2 lambda / (pi n theta)``
        of the slopes they imply and the spread ``M^2 lambda L / (pi n r)`` of the narrowest radius over the path from the source. A Gaussian launch has
        ``exp(-2 D^2 / w^2)`` of its power beyond the surface's distance ``D`` from the chief ray, and the live samples' share of all
        samples of that launch is left. The surfaces ``tail_surfaces`` leaves out are left out here, and so is one whose bounds hold the chief
        ray's line: its own rays tell there."""
        live = np.flatnonzero(pk.alive & pk.pupil_mask())
        power = pk.chief_power()
        if not live.size or self.accounting.negligible(pk, power):
            return []
        o, d = pk.o[0], pk.d[0]
        launch = self.pupil_cells.pupil_launch(pk, live)
        rho = np.sqrt(np.sum(launch * launch, axis=1))
        live, rho = live[rho > 0.0], rho[rho > 0.0]
        forward = dot(pk.d[live], d)
        live, rho, forward = live[forward > 0.0], rho[forward > 0.0], forward[forward > 0.0]
        if not live.size:
            return []
        rel = pk.o[live] - o
        offset = (rel - dot(rel, d)[:, None] * d) / rho[:, None]
        slope = (pk.d[live] / forward[:, None] - d) / rho[:, None]
        # (a ray that starts ahead of or behind the chief ray's start, on a tilted or curved surface, is carried to its start plane)
        offset = offset - dot(rel, d)[:, None] * slope
        theta = float(np.max(np.sqrt(np.sum(slope * slope, axis=1))))
        narrow = float(np.min(np.sqrt(np.sum(offset * offset, axis=1))))
        limit = max(pk.gstate.m2x, pk.gstate.m2y) * pk.wavelength_nm * NM_TO_MM / (math.pi * pk.n)
        waist = limit / theta if theta > 0.0 else math.inf
        spare = pk.pupil_total / float(np.count_nonzero(pk.alive & pk.pupil_mask()))
        surfaces = self.scene.surfaces
        ends = {i for i in (lead, self.surface_index.get(pk.segment_start or "")) if i is not None}
        owners = {surfaces[i].owner_id for i in ends}
        out: list[tuple[int, float]] = []
        for si in self.index.physical_ids:
            surf = surfaces[si]
            if (si in ends or si in skip or surf.owner_id in owners or surf.owner_id == pk.passes_owner
                    or pk.medium in self.interior.get(surf.owner_id, ()) or straight.stops_light(self.scene, surf.surface_id)):
                continue
            away = self._off_line(surf, si, o, d, s_end)
            if away is None:
                continue
            distance, stretch = away
            geometric = max(float(np.max(np.sum((offset + s * slope) ** 2, axis=1))) for s in stretch)
            spread = min(waist, limit * (float(pk.length[0]) + stretch[1]) / narrow if narrow > 0.0 else math.inf)
            width2 = geometric + spread * spread
            share = min(spare * exp_float(-2.0 * distance * distance / width2), 1.0) if width2 > 0.0 else 0.0
            if not self.accounting.negligible(pk, power * share):
                out.append((si, share))
        return out

    def _off_line(self, surf: SurfaceG, si: int, o: Array, d: Array, s_end: float) -> tuple[float, tuple[float, float]] | None:
        """A lower bound of a surface's distance from the line ``o + s d`` and the stretch of ``s`` beside it within ``[0, s_end]``
        (``None``: it lies beyond the stretch, has no bounds, or its bounds hold the line)."""
        if surf.geometry == "plane" and not surf.walls and not apertures.bounded(support_of(surf)):
            return None
        nearest, first, last = math.inf, math.inf, -math.inf
        for centre, radius in self.surface_balls(si):
            rel = centre - o
            along = float(dot(rel, d))
            if along + radius <= 0.0 or along - radius >= s_end:
                continue
            across = rel - along * d
            nearest = min(nearest, math.sqrt(float(dot(across, across))) - radius)
            first, last = min(first, max(along - radius, 0.0)), max(last, min(along + radius, s_end))
        if first > last:
            return None
        facing = float(dot(d, surf.normal))
        if surf.geometry == "plane" and not surf.walls and abs(facing) > self.cfg.parallel_dot_tol:
            # (a point of the plane lies at least the cosine of the incidence times its distance from the line's crossing off the line)
            point = point_along_ray(o, d, float(dot(surf.origin - o, surf.normal)) / facing)
            rel = point - surf.origin
            outside = aperture_miss_distance(support_of(surf), float(dot(rel, surf.u_axis)), float(dot(rel, surf.v_axis)))
            nearest = max(nearest, outside * min(abs(facing), 1.0))
        return (nearest, (first, last)) if nearest > 0.0 else None

    def _ray_reach(self, pk: _Packet) -> float:
        """The directions of a beam without a valid Gaussian state: ``RAY_ENVELOPE_MARGIN`` times the widest of its live rays'."""
        across = np.cross(pk.d[pk.alive], pk.d[0])
        return RAY_ENVELOPE_MARGIN * float(np.max(asin(np.minimum(np.sqrt(np.sum(across * across, axis=1)), 1.0))))

    def passed_beside(self, pk: _Packet, si: int, normal: Array, share: float) -> None:
        """What the absorbing plane ``si`` that ends the beam does not stop: the fraction ``share`` of the beam beside its active
        area goes straight on. It is recorded like light a surface turns out of the beam (``TurnedShare``), from the chief
        ray's point on the plane (where ``pk`` is) and with the beam's envelope there; its lines cross the plane within ``radius_mm`` of the
        chief ray, measured across it. Without a valid Gaussian state the live pupil rays give the width and the directions, each
        ``RAY_ENVELOPE_MARGIN`` times the widest ray's (as ``within_ray_envelope``). A beam whose power
        is not computed is booked as light of unknown fate already."""
        if not self.record_turned or pk.power_bound_W is not None or share <= 0.0:
            return
        k_sigma = straight.beam_envelope_sigmas(self.accounting, pk)
        if not pk.gstate.valid:
            off = pk.o[pk.alive] - pk.o[0]  # (every ray lies on the plane: no nearer to the chief ray than measured across it)
            across = float(np.max(np.sqrt(np.sum(off * off, axis=1))))
            self._turned(pk, si, pk.chief_power() * share, RAY_ENVELOPE_MARGIN * across if across > 0.0 else math.inf, self._ray_reach(pk))
            return
        if k_sigma is None:  # (no level bounds the envelope)
            self._turned(pk, si, pk.chief_power() * share, math.inf, 0.5 * math.pi)
            return
        extent = math.sqrt(2.0) * k_sigma
        reach = extent * _far_field(pk.gstate)
        # (a line ``r`` off the chief ray crosses the tilted plane up to ``r tan`` along the ray, where the envelope is at most
        # ``reach`` times that wider)
        cos_i = abs(float(dot(pk.d[0], normal)))
        room = 1.0 - reach * math.sqrt(max((1.0 - cos_i) * (1.0 + cos_i), 0.0)) / cos_i if cos_i > self.cfg.parallel_dot_tol else 0.0
        self._turned(pk, si, pk.chief_power() * share, extent * widest(pk.gstate, (0.0,)) / room if room > 0.0 else math.inf, reach)

    def _turned(self, pk: _Packet, si: int, power_W: float, radius_mm: float, reach_rad: float) -> None:
        self.out.turned_shares.append(TurnedShare(
            pk.src.source_id, pk.spectral_index, pk.wavelength_nm, pk.path_id, self.scene.surfaces[si].surface_id, power_W, pk.chief_power(),
            pk.medium, pk.o[0].copy(), pk.d[0].copy(), radius_mm, reach_rad, pk.src.coherence_group,
            line_coherence_length_mm(pk.src, pk.spectral_index), tuple(pk.lineage), pk.scope_behind()))

    def surface_balls(self, si: int) -> list[tuple[Array, float]]:
        """``decisions._surface_balls`` of a surface, kept (the scene does not move during the trace)."""
        found = self.balls.get(si)
        if found is None:
            found = self.balls[si] = _surface_balls(self.scene.surfaces[si])
        return found

    def start_surface(self, pk: _Packet, leg: Leg | None) -> StartSurface | None:
        """The physical surface the leg began at, when it reflected the beam (``straight.turned_back``; ``None`` otherwise), with the
        plane standing for it in ``decisions.start_beyond``: its own plane, a curved one as a plane (``curved_plane``: a
        sphere's across the ray, a sag surface's across it or its tangent plane at the chief ray's start) shifted as far
        beyond the chief ray's start as the surface reaches within the beam's envelope (``None``: not bounded); for the
        energy flow (``decisions.start_flow_share``) the same with the reach grown to hold the lines within ``K`` radii over
        the stretch they meet it on, and for a sphere also its tangent plane (``sphere_tangent``). Without a leg (no valid
        Gaussian state) the surface without planes: only the pupil rays decide."""
        if pk.segment_start is None or not straight.turned_back(pk):
            return None
        if leg is None:  # (no Gaussian bound: only the pupil rays that do not cross the plane tell, ``taken_before``)
            return StartSurface(pk.segment_start, None)
        a_point, d = leg.start, leg.d
        if pk.segment_surface is None:
            normal_s = d if pk.segment_normal is None else np.array(pk.segment_normal, dtype=float)
            return StartSurface(pk.segment_start, (normal_s, 0.0), (normal_s, 0.0))
        segment_surface = pk.segment_surface

        def plane() -> tuple[Array, float] | None:  # resolved only when taken_before weighs this surface
            k_sigma = straight.beam_envelope_sigmas(self.accounting, pk)
            cap = curved_plane(self.scene, self.cfg, segment_surface, a_point, d, None if k_sigma is None else
                                     k_sigma * widest(pk.gstate, (0.0,)), 1.0)
            if cap is None or not math.isfinite(cap[2]):
                return None
            return (cap[0], cap[2])  # (the plane through start + ahead d)

        def settled_plane(stand_in: Callable[[float], tuple[Array, float, float] | None]) -> tuple[Array, float] | None:
            # (a plane standing for the surface for the energy-flow lines within K radii: its reach grown until it holds K
            # times the beam's widest radius over the stretch from the surface's back to the end of the stretch the lines
            # meet the plane on, ``decisions.flow_stretch``)
            k_sigma = straight.beam_envelope_sigmas(self.accounting, pk)
            if k_sigma is None:
                return None
            reach = k_sigma * widest(pk.gstate, (0.0,))
            for _ in range(SETTLE_STEPS):
                cap = stand_in(reach)
                if cap is None or not (math.isfinite(cap[1]) and math.isfinite(cap[2])):
                    return None
                stretch = flow_stretch(leg, cap[0], cap[2], k_sigma, self.cfg)
                if stretch is None:
                    return None
                need = k_sigma * widest(pk.gstate, (min(stretch[0], -cap[1]), stretch[1]))
                if need <= reach:
                    return (cap[0], cap[2])
                reach = SETTLE_MARGIN * need
            return None

        def flow() -> tuple[Array, float] | None:
            return settled_plane(lambda reach: curved_plane(self.scene, self.cfg, segment_surface, a_point, d, reach, 1.0))

        tangent = None
        if self.scene.surfaces[segment_surface].geometry == "sphere":
            def tangent() -> tuple[Array, float] | None:
                return settled_plane(lambda reach: sphere_tangent(self.cfg, self.scene.surfaces[segment_surface], a_point, d, reach))

        return StartSurface(pk.segment_start, plane, flow, tangent)

    def beside(self, pk: _Packet, times: Array, t_next: float) -> None:
        """Watched surfaces the chief ray misses on its way to ``t_next`` (its next surface) while the beam's footprint reaches
        their support: one ``SurfaceHit`` each with ``miss_distance_mm`` (``hits.py``). The support is taken in the surface's
        vertex plane (a sphere: the plane of its rim); the in-plane distance ``s`` from the chief ray's crossing to the
        support's edge gives the transverse distance ``s |cos(AOI)|``, a lower bound of the nearest support point's distance
        from the chief ray. The footprint reaches it when that is within ``aperture_quad_extent_sigmas`` of the larger 1/e^2
        radius there; without a valid Gaussian state, within the reach its live pupil rays imply (``FootprintBounds.pupil_reach``; every
        crossed surface without pupil rays) -- then the distance is recorded as ``inf``: nothing bounds what arrives."""
        cfg = self.cfg
        surfaces = self.scene.surfaces
        o, d = pk.o[0], pk.d[0]
        for si in self.watch:
            surf = surfaces[si]
            if np.isfinite(times[si, 0]) or (pk.passes_owner is not None and surf.owner_id == pk.passes_owner) or surf.owner_id in pk.shaded:
                continue  # the chief ray meets it (or the beam passes beside this element by construction)
            if surf.geometry == "sphere":
                support_r = surf.aperture_radius + surf.mount_margin
                profile = surf.profile_edge.p1 if surf.profile_edge is not None else support_r
                rim = bounded_root(surf.radius * surf.radius - profile * profile, surf.radius * surf.radius)
                normal, origin = surf.cap_axis, surf.center + rim * surf.cap_axis
                u_axis, v_axis = surf.u_axis, surf.v_axis
                support = None
            else:
                normal, origin, u_axis, v_axis = surf.normal, surf.origin, surf.u_axis, surf.v_axis
                support = support_of(surf)
                support_r = 0.0
            denom = float(dot(d, normal))
            if abs(denom) <= cfg.parallel_dot_tol:
                continue
            t = float(dot((origin - o), normal)) / denom
            if not (max(cfg.ray_min_advance_mm, pk.leg_t) < t <= t_next):
                continue  # the chief ray does not cross the surface's plane after its last event, up to its next one (the
                # steps' windows partition the leg: a plane crossed exactly at the next event is this step's)
            point = point_along_ray(o, d, t)
            rel = point - origin
            u, v = float(dot(rel, u_axis)), float(dot(rel, v_axis))
            if support is None:
                outside = math.sqrt(u * u + v * v) - support_r
            elif not apertures.bounded(support):
                continue
            else:
                outside = aperture_miss_distance(support, u, v)
            if outside <= 0.0:
                continue
            cos_aoi = min(1.0, abs(denom))
            distance = outside * cos_aoi
            gstate = pk.gstate
            if gstate.valid and not pk.chief_obstructed:
                gstate = propagate(gstate, t)
                if distance > cfg.aperture_quad_extent_sigmas * max(gstate.radius("x"), gstate.radius("y")):
                    continue
            else:  # no valid Gaussian state: the extent beyond the pupil rays is not known; the pupil rays' reach bounds it
                if distance > self.pupil_reach(pk, times[si], normal, origin, point, d):
                    continue
                distance = math.inf
            self.out.surface_hits.append(SurfaceHit(
                surface_id=surf.surface_id, owner_id=surf.owner_id, path_id=pk.path_id, source_id=pk.src.source_id,
                spectral_index=pk.spectral_index, wavelength_nm=pk.wavelength_nm, power_W=pk.chief_power(), gstate=gstate,
                position=point, direction=d.copy(), normal=np.array(normal, dtype=float), aoi_deg=float(incidence_deg(cos_aoi, d, normal)),
                cos_aoi=cos_aoi, chief_obstructed=pk.chief_obstructed, lineage=tuple(pk.lineage), power_scope=pk.scope_behind(),
                **self.accounting.hit_taken(pk), miss_distance_mm=distance, surface_flat=surf.geometry == "plane",
                **self.accounting.hit_field(pk, path_lengths_after(float(pk.opl[0]), None, pk.n, t), step=t)))

    def pupil_reach(self, pk: _Packet, surface_times: Array, normal: Array, origin: Array, point: Array, d: Array) -> float:
        """How far from the chief ray a beam without a valid Gaussian state may still carry light where it crosses a plane
        (``normal``, ``origin``; the chief crosses at ``point``): each live pupil ray launched ``rho`` source radii off the
        chief and found ``r`` mm off it there implies a local beam radius ``r / rho``; the reach is
        ``aperture_quad_extent_sigmas`` times the largest of them (the extent of a Gaussian of that size). ``inf`` when a
        live pupil ray meets the surface itself (it is reached) and without live pupil rays (a probe: nothing bounds it)."""
        rays = np.flatnonzero(pk.alive[pk.pupil_slice()]) + 1
        if rays.size == 0 or bool(np.isfinite(surface_times[rays]).any()):
            return math.inf
        dn = dot(pk.d[rays], normal)
        ok = np.abs(dn) > self.cfg.parallel_dot_tol
        t = np.where(ok, dot(origin - pk.o[rays], normal) / np.where(ok, dn, 1.0), 0.0)
        rel = pk.o[rays] + t[:, None] * pk.d[rays] - point
        trans = rel - dot(rel, d)[:, None] * d
        offsets = np.sqrt(np.sum(trans * trans, axis=1))
        launch = self.pupil_cells.pupil_launch(pk, rays)
        rho = np.sqrt(np.sum(launch * launch, axis=1))
        usable = ok & (rho > 0.0)
        if not bool(usable.any()):
            return math.inf
        return self.cfg.aperture_quad_extent_sigmas * float(np.max(offsets[usable] / rho[usable]))

    def annulus_diverges(self, pk: _Packet, times: Array) -> bool:
        """An obstructed packet's annulus must meet the surface its reference axis meets next (or leave the scene with it).
        When one of its live pupil rays would meet another surface first (a transparent observation plane aside, which
        never splits light), or none, the light splits up: the power that goes on is not computed (``ApertureClipping.annulus_not_followed``),
        the rays that part are retired and the rest goes on. Returns True when the path ended (a probe)."""
        rays = np.flatnonzero(pk.alive & pk.pupil_mask())
        if rays.size == 0:  # no ray of the annulus (none sampled it, or no pupil rays): the bounds alone decide, at the surfaces
            return False
        surfaces = self.scene.surfaces
        chief_s = int(np.argmin(times[:, 0])) if np.isfinite(times[:, 0]).any() else None
        crossing, lead = crossing_group(self.index, chief_s, times, self.cfg) if chief_s is not None else ([], None)
        if lead is not None:
            stays, nearest, _t = self.straight.stays(pk, times, crossing, lead)
            apart = ~stays[rays]
        else:  # (observation planes alone, or none: the first surface that stops or turns the rays must be the axis's; an
            # absorbing plane as a whole: where its active area takes part of the annulus, the plane decides, ``obstruction.annulus_on_area``)
            _t, nearest = self.straight.first_blocking(times, pk.leg_crossed, whole_planes=True)
            apart = nearest[rays] != nearest[0]
        if not bool(apart.any()):
            return False
        names = sorted({surfaces[int(nearest[r])].surface_id if nearest[r] >= 0 else "(none)" for r in rays[apart]})
        ahead = "leaves the scene" if chief_s is None else f"meets {surfaces[chief_s].surface_id}"
        term = self.clipping.annulus_not_followed(
            pk, None, f"its reference axis {ahead} but {int(apart.sum())} of its {rays.size} pupil rays meet "
            f"{', '.join(names)}", pupil_rays_cut=int(apart.sum()), pupil_rays_live=int(rays.size))
        if term is not None:
            straight.to_cursor(self.paths, self.accounting, pk)
            self.paths.finish(pk, term, None)
            return True
        # the rays that part leave the beam here; the rest goes on with its reference axis
        pk.alive = pk.alive.copy()
        pk.alive[rays[apart]] = False
        times[:, ~pk.alive] = np.inf
        self.straight.set_blocking(pk, times)
        return False
