"""Transport an annulus past central obstructions, including its reference axis and shadow."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from ....config import NumericalConfig
from ....errors import ErrorCode, Status, make_issue
from ....math.exact_linalg import Array
from ....math.exact_trig import cis, cos_sin
from ....math.vectors import dot
from ....scene.model import Scene, SurfaceG
from ... import apertures
from ...gaussian import propagate, transmission_fraction
from ...surfaces import Hits, aperture_inside, intersect
from ...surfaces.geometry import support_of
from ..computation import attenuate_field, bulk_loss, field_attenuation, path_lengths_after, point_along_ray
from ..interactions import interfaces
from ..operations import PacketOperations, TraceAccounting
from ..packet import _Opening, _Packet, _Shadow
from ..propagation import straight
from ..records import (
    ANNULUS_NOT_FOLLOWED,
    SINK_ABSORBED,
    SINK_APERTURE_TRUNCATION,
    SINK_BLOCKED_BACK_SIDE,
    SINK_BULK_ABSORPTION,
    SINK_CLIPPED,
    TraceOutput,
)
from . import bounds, clipping, pupil_cells

if TYPE_CHECKING:
    from ..propagation.straight import StraightPropagation
    from .bounds import FootprintBounds
    from .clipping import ApertureClipping

#: The chief ray's leg in a gradient-index rod is recorded as this many straight pieces per period of its path (at most
#: ``GRADIENT_MAX_SEGMENTS``); the first-order transfer of the Gaussian beam is taken by central differences of this step
#: (mm across the chief ray, rad of tilt) and must be symplectic to ``GRADIENT_SYMPLECTIC_TOL``.
#: Corners of an element's projected support outline and of a hole's outline in the shadow check (``obstruction.holes_in_shadow``),
#: and the fewest annulus rays the affine map is fitted from.
SHADOW_RING_SEGMENTS = 128
SHADOW_FIT_MIN_RAYS = 6

# Corners of the polygon around the image of the opening that cut an annulus (``obstruction.edge_inside``).
EDGE_POLYGON_CORNERS = 64

# The annulus rays show the sign of the paraxial map from the opening on a Gaussian axis when their offsets there and at
# the surface correlate at least this well (otherwise both signs are taken).
EDGE_SIGN_CORRELATION_MIN = 0.5


def _inside_by(points: Array, ring: Array, margin: float) -> bool:
    """Is every point inside the counter-clockwise polygon ``ring`` and farther than ``margin`` from its edges?"""
    count = ring.shape[0]
    for x, y in points:
        crossings = 0
        for k in range(count):
            (x0, y0), (x1, y1) = ring[k - 1], ring[k]
            if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
                crossings += 1
            ex, ey = x1 - x0, y1 - y0
            length2 = ex * ex + ey * ey
            s = 0.0 if length2 == 0.0 else min(1.0, max(0.0, ((x - x0) * ex + (y - y0) * ey) / length2))
            dx, dy = x - (x0 + s * ex), y - (y0 + s * ey)
            if dx * dx + dy * dy <= margin * margin:
                return False
        if crossings % 2 == 0:
            return False
    return True


#: Behind a central obstruction the light is not a Gaussian beam (``ArrivalRecord.gstate`` of an obstructed beam).
OBSTRUCTED_TEXT = ("the chief ray fell on a central obstruction: the light passing it is an annulus, not a Gaussian beam")


def in_central_obstruction(cfg: NumericalConfig, ap: Any, h: Hits) -> bool:
    """Is the chief-ray hit (outside the clear aperture) on the aperture's central obstruction, i.e. within its outer
    radius? (Otherwise it is on the opaque rim beyond the opening.)"""
    if ap.shape != "circle" or ap.obstruction <= 0.0:
        return False
    return math.hypot(float(h.u[0]) - ap.offset_u, float(h.v[0]) - ap.offset_v) <= ap.p1 + cfg.aperture_edge_tol_mm


def finish_obstructed_without_rays(paths: PacketOperations, pk: _Packet, surf: SurfaceG) -> bool:
    """No pupil ray passes beside the element: the annulus is not resolved by the samples, its path ends."""
    paths.end_event(pk, "blocked_back_side")
    pk.alive[:] = False
    paths.finish(pk, ANNULUS_NOT_FOLLOWED, surf.surface_id)
    return True


def shadow_of(cfg: NumericalConfig, pk: _Packet, surf: SurfaceG, h: Hits, p_hit: Array, d0: Array) -> _Shadow:
    """The element's shadow on the plane across the chief ray at its hit (``_Shadow``): its support outline in the surface's
    (u, v), projected along the chief ray onto the plane; the margin is a curved element's largest sag over its support
    times the tangent of the chief ray's angle to its axis."""
    support = support_of(surf)
    ring = np.array(apertures.ring(support, SHADOW_RING_SEGMENTS), dtype=np.float64)
    normal = surf.normal if surf.geometry in ("plane", "sag") else surf.cap_axis
    base = surf.origin if surf.geometry in ("plane", "sag") else surf.center + surf.radius * surf.cap_axis
    points = base + np.outer(ring[:, 0], surf.u_axis) + np.outer(ring[:, 1], surf.v_axis)
    along = float(dot(d0, normal))
    points = points - np.outer(dot(points - p_hit, d0), d0)  # (onto the plane across the chief ray, along it)
    ax, ay = pk.gstate.bx, pk.gstate.by
    rel = points - p_hit
    plane_ring = np.column_stack([dot(rel, ax), dot(rel, ay)])
    if float(np.sum(plane_ring[:-1, 0] * plane_ring[1:, 1] - plane_ring[1:, 0] * plane_ring[:-1, 1])) < 0.0:
        plane_ring = plane_ring[::-1]
    margin = 0.0
    if surf.geometry != "plane":
        reach = apertures.reach(support)
        low, high = bounds._sag_range(surf, reach) if surf.geometry == "sag" else (0.0, surf.radius)
        tilt = math.sqrt(max(0.0, 1.0 - along * along)) / max(abs(along), cfg.parallel_dot_tol)
        margin = max(abs(low), abs(high)) * tilt
    rays = np.full((pk.o.shape[0], 2), np.nan)
    live = np.flatnonzero(pk.alive)
    rel_rays = pk.o[live] - p_hit
    rays[live] = np.column_stack([dot(rel_rays, ax), dot(rel_rays, ay)])
    return _Shadow(surf.surface_id, p_hit.copy(), ax.copy(), ay.copy(), plane_ring, margin, rays, bool(support.holes))


def holes_in_shadow(cfg: NumericalConfig, pk: _Packet, surf: SurfaceG, h: Hits) -> bool:
    """Do the surface's holes lie inside the shadow of the element the annulus passed (``_Shadow``), so that no light of
    the annulus reaches them? The annulus rays' least-squares affine map from the shadow's plane to the surface's (u, v)
    (``pupil_cells._affine_map``) carries the shadow's outline onto the surface; every point of every hole's outline must lie inside
    the mapped outline by more than the map's largest residual plus the shadow's margin (scaled by the map). Not where the
    element itself has holes (``_Shadow.holed``): light through them goes on inside its outline and may reach a later hole."""
    shadow = pk.shadow
    if shadow is None or shadow.holed:
        return False
    rows = np.flatnonzero(pk.alive & pk.pupil_mask() & np.isfinite(shadow.ray_points[:, 0]) & np.isfinite(h.u))
    if rows.size < SHADOW_FIT_MIN_RAYS:
        return False
    fit = pupil_cells._affine_map(shadow.ray_points[rows, 0], shadow.ray_points[rows, 1], h.u[rows], h.v[rows])
    if fit is None:
        return False
    (m00, m01, m10, m11), (bu, bv), residual, _centre, _far = fit
    ring = shadow.ring
    mapped = np.column_stack([m00 * ring[:, 0] + m01 * ring[:, 1] + bu, m10 * ring[:, 0] + m11 * ring[:, 1] + bv])
    if m00 * m11 - m01 * m10 < 0.0:
        mapped = mapped[::-1]
    scale = math.sqrt(max(m00 * m00 + m10 * m10, m01 * m01 + m11 * m11))
    margin = residual + scale * shadow.margin + cfg.aperture_edge_tol_mm
    for hole in surf.aperture.holes:
        points = np.array(apertures.ring(hole, SHADOW_RING_SEGMENTS), dtype=np.float64)
        if not _inside_by(points, mapped, margin):
            return False
    return True


def filled_chief(cfg: NumericalConfig, filled_surfaces: dict[int, SurfaceG], pk: _Packet, times: Array) -> None:
    """An annulus's reference axis crossing a hole of a surface the annulus meets around it (a Cassegrain primary's
    central hole, behind the secondary's shadow): its time to that surface is taken on the surface without its holes, so
    it keeps the sequence the annulus takes; whether the hole passes any of the annulus is decided there
    (``holes_in_shadow``)."""
    rays = np.flatnonzero(pk.alive & pk.pupil_mask())
    if rays.size == 0:
        return
    first = np.argmin(times[:, rays], axis=0)
    chief_t = float(np.min(times[:, 0]))
    for si, filled in filled_surfaces.items():
        if np.isfinite(times[si, 0]) or not bool(np.any(first == si)):
            continue
        t = float(intersect(filled, pk.o[:1], pk.d[:1], cfg).t[0])
        if np.isfinite(t) and t < chief_t:
            times[si, 0] = t
            chief_t = t


def whole_annulus_inside(cfg: NumericalConfig, pk: _Packet, surf: SurfaceG, h: Hits, ap: Any, outside_envelope: float) -> bool:
    """Does the whole annulus lie inside the aperture / active area ``ap``? Yes when at most ``negligible_power_fraction``
    of the envelope's power falls outside it, or when the opening that cut the annulus provably maps inside it
    (``edge_inside``)."""
    return outside_envelope <= cfg.negligible_power_fraction or edge_inside(cfg, pk, surf, h, ap)


def edge_inside(cfg: NumericalConfig, pk: _Packet, surf: SurfaceG, h: Hits, ap: Any) -> bool:
    """Does the opening that cut the annulus map inside ``ap`` (a convex aperture: no obstruction)?

    Paraxially a ray launched along the Gaussian phase front at transverse offset ``x`` from the chief ray (Gaussian
    axis ``x``) reaches ``m_x x`` with ``m = A + B / R``, while the envelope grows by ``w' / w = sqrt(m^2 + (B M^2 lambda
    / (pi n w^2))^2) >= |m|``: ``|m_x| <= M_x = w'_x / w_x`` and likewise on ``y``. The light that passed the opening
    (a disc ``D`` about its centre, which holds the chief ray) therefore lies in ``{(a s_x M_x u, b s_y M_y v): (u, v)
    in D, a, b in [0, 1]}`` for the signs ``s`` of ``m``, i.e. in the convex hull of ``K = diag(s M) D`` (the 64-gon
    around it), the projections of ``K`` onto the two axes and the chief ray. The annulus rays give each sign where
    they show it (their offsets at the opening and here correlate); otherwise both signs are taken. Every such hull,
    projected along the chief ray onto the surface, must lie inside ``ap``."""
    opening = pk.opening
    if opening is None or not pk.gstate.valid or not apertures.bounded(ap) or not apertures.convex(ap):
        return False
    g, d0 = pk.gstate, pk.d[0]
    scale_x, scale_y = g.radius("x") / opening.beam_radii[0], g.radius("y") / opening.beam_radii[1]
    signs = [edge_sign(pk, opening, axis, d0) for axis in (g.bx, g.by)]
    corners = EDGE_POLYGON_CORNERS
    phi = np.arange(corners) * (2.0 * math.pi / corners)
    polygon = opening.radius / cis(math.pi / corners).real
    normal = surf.cap_axis if surf.geometry == "sphere" else surf.normal
    along = float(dot(d0, normal))
    if abs(along) <= cfg.parallel_dot_tol:
        return False
    for sign_x in signs[0]:
        for sign_y in signs[1]:
            cos_phi, sin_phi = cos_sin(phi)
            x = sign_x * scale_x * (opening.centre[0] + polygon * cos_phi)
            y = sign_y * scale_y * (opening.centre[1] + polygon * sin_phi)
            zeros = np.zeros_like(x)
            xs = np.concatenate([x, x, zeros, [0.0]])
            ys = np.concatenate([y, zeros, y, [0.0]])
            offsets = np.outer(xs, g.bx) + np.outer(ys, g.by)
            on_plane = offsets - np.outer(dot(offsets, normal) / along, d0)
            u = float(h.u[0]) + dot(on_plane, surf.u_axis)
            v = float(h.v[0]) + dot(on_plane, surf.v_axis)
            if not bool(aperture_inside(ap, u, v, 0.0).all()):
                return False
    return True


def edge_sign(pk: _Packet, opening: _Opening, axis: Array, d0: Array) -> tuple[float, ...]:
    """The sign of the paraxial map from the opening on one Gaussian axis, from the live annulus rays (their offsets
    from the chief ray at the opening and here along that axis); both signs when they do not show it."""
    column = 0 if axis is pk.gstate.bx else 1
    rays = np.flatnonzero(pk.alive & np.isfinite(opening.ray_offsets[:, column]))
    if rays.size == 0:
        return (1.0, -1.0)
    before = opening.ray_offsets[rays, column]
    rel = pk.o[rays] - pk.o[0]
    now = dot(rel - np.outer(dot(rel, d0), d0), axis)
    norm = math.sqrt(float(dot(before, before)) * float(dot(now, now)))
    if norm <= 0.0:
        return (1.0, -1.0)
    correlation = float(dot(before, now)) / norm
    if abs(correlation) < EDGE_SIGN_CORRELATION_MIN:
        return (1.0, -1.0)
    return (1.0,) if correlation > 0.0 else (-1.0,)


def annulus_on_area(cfg: NumericalConfig, quad_rule: tuple[Array, Array], pk: _Packet, surf: SurfaceG, h: Hits, cos_a: float) -> tuple[bool | None, float | None, str, float]:
    """Does an obstructed packet's annulus count on the plane's active area?

    ``True``: every live ray of the annulus is on it and the whole annulus provably is (``whole_annulus_inside``), or
    at most ``capture_min_power_fraction`` of the annulus's power can fall beside it (the envelope's power outside the
    area relative to the annulus's share of it; the last value returned, reported as a WARNING); ``False``: none of it
    is (at most ``negligible_power_fraction`` of the envelope, no ray); ``None``: part of it, so the share on the area is
    not known (the reason is returned; the last value is then the share of the annulus that may fall beside the area
    where every ray is on it and only ``capture_min_power_fraction`` decides, else 0). The rays alone never decide: they
    sample the annulus only to 1.18 beam radii. Also returns the envelope's fraction on the area."""

    ap = surf.interaction.active_aperture
    if ap is None:
        return True, None, "", 0.0
    annulus = np.flatnonzero(pk.alive & pk.pupil_mask())
    on_area = aperture_inside(ap, h.u[annulus], h.v[annulus], cfg.aperture_edge_tol_mm)
    if not pk.gstate.valid:
        return None, None, f"the envelope of the unobstructed beam is not known there ({pk.gstate.reason_text})", 0.0
    envelope = transmission_fraction(pk.gstate, ap, (float(h.u[0]), float(h.v[0])), surf.u_axis, surf.v_axis, cos_a, cfg,
                                     quad_rule)
    over = 0.0  # (the share beside the area where only the capture level keeps the annulus from counting whole)
    if bool(on_area.all()):
        if whole_annulus_inside(cfg, pk, surf, h, ap, 1.0 - envelope):
            return True, None, "", 0.0
        beside = (1.0 - envelope) / pk.annulus_fraction if pk.annulus_fraction > 0.0 else math.inf
        if beside <= cfg.capture_min_power_fraction:
            return True, None, "", beside
        over = beside if math.isfinite(beside) else 0.0
    if envelope <= cfg.negligible_power_fraction and not bool(on_area.any()):
        return False, envelope, "", 0.0
    level = (f"; up to {over:.3g} of the annulus's power may fall beside it, more than capture_min_power_fraction "
             f"({cfg.capture_min_power_fraction:g})" if over > 0.0 else "")
    return None, envelope, (f"{envelope:.4g} of the envelope of the unobstructed beam and {int(on_area.sum())} of the "
                            f"{annulus.size} pupil rays of the annulus fall on it{level}"), over


@dataclass(eq=False)
class Obstruction:
    """Transport an annulus past central obstructions, including its reference axis and shadow."""

    scene: Scene
    cfg: NumericalConfig
    bounding: bool
    include_pupil: bool
    quad_rule: tuple[Array, Array]
    out: TraceOutput
    paths: PacketOperations
    accounting: TraceAccounting
    filled: dict[int, SurfaceG]
    interior: dict[str, set[str]]
    bounds: FootprintBounds
    clipping: ApertureClipping
    straight: StraightPropagation

    def pass_obstruction(self, pk: _Packet, surf: SurfaceG, h: Hits, chief_cos: float, p_in: float) -> str | None:
        """The chief ray lands on the central obstruction of a circular clear aperture: the light passes the
        annulus between the obstruction and the opening.

        The incident beam is Gaussian, so the annulus's power is exact: ``transmission_fraction`` of the annulus. The part
        on the obstruction is booked ``CLIPPED`` and the part beyond the opening ``APERTURE_TRUNCATION``; the packet goes on
        with the annulus's power. The pupil rays inside the annulus go on as its geometric rays; the chief ray (and the
        differential rays beside it) go on as an unpowered reference axis that keeps the surface sequence. The transmitted
        beam is not a Gaussian beam (no Gaussian metric is computed downstream: ``GAUSSIAN_CENTRAL_OBSTRUCTION``), and
        diffraction by the obstruction is not modelled. Without a valid Gaussian state the annulus's power is not known:
        the path ends ``ANNULAR_BEAM_NOT_FOLLOWED``.

        Behind the obstruction the packet's Gaussian state is the *unobstructed* beam's, carried on as the envelope that
        bounds where the annulus can be (the annulus is part of that beam), and the opening's radius is kept in units of the
        envelope's radii (``opening``): the annulus is carried through a later aperture or onto an active area only
        while it provably passes whole (``ApertureClipping.annulus_through_aperture``, ``annulus_on_area``). Its pupil rays, where any are
        left, must also take the surfaces and interactions its axis takes; with none (an obstruction wider than the sampled
        rings, or a trace without pupil rays: control readings, probes) the bounds alone decide."""
        cfg, ap = self.cfg, surf.aperture
        if not pk.gstate.valid:
            term = self.clipping.annulus_not_followed(
                pk, surf, f"the chief ray falls on the central obstruction of {surf.surface_id} and the beam has no valid Gaussian state")
            if term is not None:
                return term
            # the annulus goes on as geometry: its pupil rays inside the opening, the chief ray as a reference axis; no
            # envelope bounds it (no opening is kept), so every later aperture and active area finds its power not known
            annulus = pk.pupil_mask()
            pk.alive = pk.alive & (h.inside | ~annulus)
            pk.chief_obstructed = True
            pk.opening = None
            return None
        ap_u, ap_v, ap_cos = clipping.aperture_frame(self.cfg, surf, h, chief_cos)
        centre = (float(h.u[0]), float(h.v[0]))
        passed = transmission_fraction(pk.gstate, ap, centre, ap_u, ap_v, ap_cos, cfg, self.quad_rule)
        opening = transmission_fraction(pk.gstate, replace(ap, obstruction=0.0), centre, ap_u, ap_v, ap_cos, cfg, self.quad_rule)
        quantum = cfg.power_ledger_fraction_resolution
        blocked = round(max(opening - passed, 0.0) / quantum) * quantum
        beyond = round(max(1.0 - opening, 0.0) / quantum) * quantum
        if blocked > 0.0:
            self.accounting.flow(pk, SINK_CLIPPED, p_in * blocked, surf, "central obstruction")
        if beyond > 0.0:
            self.accounting.flow(pk, SINK_APERTURE_TRUNCATION, p_in * beyond, surf, "aperture")
        self.clipping.spill_beside(pk, surf, h, chief_cos, pk.gstate, p_in, opening)
        pk.jones = pk.jones.copy()
        pk.jones[0] = pk.jones[0] * math.sqrt(max(passed, 0.0))
        annulus = pk.pupil_mask()
        pk.alive = pk.alive & (h.inside | ~annulus)  # pupil rays on the obstruction or beyond the opening are stopped
        if self.bounding:
            pk.alive = pk.alive & ~annulus  # (a probe: the bounds of its annulus alone decide)
        pk.chief_obstructed = True
        pk.annulus_fraction = passed
        # the opening that cut the annulus, seen from the chief ray on the Gaussian axes, and the annulus rays' offsets there
        # (``edge_inside`` maps it paraxially to later apertures)
        bx, by, d0 = pk.gstate.bx, pk.gstate.by, pk.d[0]
        centre_3d = (ap.offset_u - centre[0]) * ap_u + (ap.offset_v - centre[1]) * ap_v
        rel = pk.o - pk.o[0]
        rel = rel - np.outer(dot(rel, d0), d0)  # transverse offsets of the rays from the chief ray
        offsets = np.full((pk.o.shape[0], 2), np.nan)
        rays = np.flatnonzero(pk.alive & annulus)
        offsets[rays] = np.column_stack([dot(rel[rays], bx), dot(rel[rays], by)])
        pk.opening = _Opening(ap.p1, (float(dot(centre_3d, bx)), float(dot(centre_3d, by))),
                              (pk.gstate.radius("x"), pk.gstate.radius("y")), offsets)
        text = (f"the chief ray falls on the central obstruction (radius {ap.obstruction:.4g} mm) of the clear aperture: the "
                "light passing it is an annulus, not a Gaussian beam")
        self.accounting.gaussian_reported.add((pk.path_id, ErrorCode.GAUSSIAN_CENTRAL_OBSTRUCTION.value))
        continuing = int((pk.alive & annulus).sum())
        self.accounting.issue(make_issue(
            ErrorCode.GAUSSIAN_CENTRAL_OBSTRUCTION, Status.OUT_OF_MODEL_SCOPE,
            f"{text}; the annulus transmits {passed:.4g} of the beam power ({p_in * passed:.4g} W), the obstruction blocks "
            f"{max(opening - passed, 0.0):.4g}; behind this surface the power and the geometric rays of the annulus are traced "
            "while it provably passes the apertures whole, the Gaussian beam metrics are not available "
            "and diffraction by the obstruction is not modelled",
            location=f"surface:{surf.surface_id}", path_id=pk.path_id, obstruction_radius_mm=ap.obstruction, aperture_radius_mm=ap.p1,
            chief_offset_mm=math.hypot(centre[0] - ap.offset_u, centre[1] - ap.offset_v), transmitted_fraction=passed,
            obstructed_fraction=max(opening - passed, 0.0), outside_aperture_fraction=max(1.0 - opening, 0.0),
            transmitted_power_W=p_in * passed, pupil_rays_continuing=continuing, pupil_ray_count=pk.pupil_total,
            suggested_action="read power_W and the ray data (spot size, per-ray paths) behind the obstruction; Gaussian beam "
                             "metrics are withheld there"))
        return None

    def obstructs(self, pk: _Packet, surf: SurfaceG, h: Hits) -> bool:
        """Does the chief ray meet an opaque element whose whole support lies inside the beam, a non-negligible part of the
        beam passing beside it (``Obstruction.blocker``: the back of a mirror -- the secondary mirror of a Cassegrain telescope, met by the
        incoming beam --, an absorber, or the opaque plate of an aperture stop beside its opening)? Only for a traced beam with
        pupil rays and a valid Gaussian state in the element's surround."""
        if (self.bounding or not self.include_pupil or pk.pupil_total == 0 or not pk.gstate.valid or pk.crystal is not None
                or pk.power_bound_W is not None):
            return False
        if not bool(np.isfinite(h.t[0])) or pk.medium in self.interior.get(surf.owner_id, ()):
            return False
        if self.blocker(pk, surf, h) is None:
            return False
        support = support_of(surf)
        if not apertures.bounded(support):
            return False
        beside = 1.0 - bounds.on_support(self.cfg, self.quad_rule, pk, surf, h)
        return not self.accounting.negligible(pk, beside * pk.chief_power())

    def blocker(self, pk: _Packet, surf: SurfaceG, h: Hits) -> str | None:
        """How the element the chief ray meets stops the light on its support, when it stops all of it there: ``"back"`` -- the
        back of a mirror that does not transmit there --, ``"absorber"`` -- an absorber that does not scatter --, ``"stop"`` --
        the opaque plate of an aperture stop, the chief ray beside its opening (not on a central obstruction) and the beam's
        share through the opening negligible --; else ``None`` (the element keeps its own rule; an absorbing facet patch too)."""
        if h.chief_on_wall:
            return None  # an axial wall has no projected end aperture. Use the wall clipping rule.
        inter = surf.interaction
        if inter.kind == "mirror":
            if inter.reflective_side == "both":
                return None
            from_pos, _same = interfaces.side(pk, surf, h)
            if (inter.reflective_side == "positive") == from_pos or interfaces.back_transmittance(self.cfg, pk, surf, h, inter) is not None:
                return None
            return "back"
        if inter.kind == "absorber":  # (a facet patch of a solid keeps the facet rules: its neighbours lie beside it)
            return "absorber" if inter.scatter is None and surf.facet is None else None
        if inter.kind == "aperture_stop" and surf.geometry == "plane" and not bool(h.inside[0]):
            if in_central_obstruction(self.cfg, surf.aperture, h) or not apertures.bounded(surf.aperture):
                return None
            g = propagate(pk.gstate, float(h.t[0]))
            chief_cos = abs(float(dot(pk.d[0], surf.normal)))
            ap_u, ap_v, ap_cos = clipping.aperture_frame(self.cfg, surf, h, chief_cos)
            opening = transmission_fraction(g, surf.aperture, (float(h.u[0]), float(h.v[0])), ap_u, ap_v, ap_cos, self.cfg, self.quad_rule)
            return "stop" if self.accounting.negligible(pk, opening * pk.chief_power()) else None
        return None

    def met_beside_obstruction(self, pk: _Packet, surf: SurfaceG, met: NDArray[np.bool_], nearest: NDArray[np.intp]) -> None:
        """Pupil rays of a beam whose chief ray meets an obstructing element (``Obstruction.obstruct``) that meet another physical surface
        first, beside the element's support (``met``): they leave the beam there, but the annulus's power is the Gaussian share
        beside the support, which still counts their light. So, as in ``ApertureClipping.met_beside_chief``, each such surface joins
        ``power_scope`` (the annulus's power behind it is out of model scope, never a known value) and an ``OUT_OF_MODEL_SCOPE``
        issue states the share of the pupil samples it takes. Observation planes keep their own rule (``_leg_end``)."""
        if self.bounding or pk.power_bound_W is not None or not bool(met.any()):
            return
        surfaces = self.scene.surfaces
        counts: dict[int, int] = {}
        for ray in np.flatnonzero(met):
            si = int(nearest[ray])
            if si < 0 or surfaces[si].interaction.kind == "observe":
                continue
            counts[si] = counts.get(si, 0) + 1
        n_live = int((pk.alive & pk.pupil_mask()).sum())
        for si in sorted(counts):
            surface_id = surfaces[si].surface_id
            if surface_id in pk.power_scope:
                continue
            count = counts[si]
            pk.power_scope = (*pk.power_scope, surface_id)
            self.accounting.issue(make_issue(
                ErrorCode.OUT_OF_MODEL_SCOPE, Status.OUT_OF_MODEL_SCOPE,
                f"{count} of the {n_live} pupil rays of beam {pk.path_id} (about {count / n_live:.3g} of its power by its "
                f"equal-power samples) meet {surface_id} beside the support of {surf.surface_id}, which its chief ray meets: the "
                f"annulus passing beside {surf.surface_id} carries the Gaussian share beside that support, which still counts that "
                f"light, so the power it carries behind {surf.surface_id} is not computed",
                location=f"surface:{surface_id}", path_id=pk.path_id, surface_ids=[surface_id], next_surface_id=surf.surface_id,
                pupil_rays_met=count, pupil_rays_live=n_live, met_fraction=count / n_live,
                suggested_action="move the element or the beam so the beam passes the element whole or clears it, or read "
                                 "the power at a plane before that surface"))

    def obstruct(self, pk: _Packet, surf: SurfaceG, h: Hits, times: Array, si: int) -> bool:
        """The chief ray meets an opaque element inside the beam (``Obstruction.obstructs``): the element is a central obstruction. The
        share of the Gaussian beam on its support is stopped there (a mirror's back: ``BLOCKED_BACK_SIDE``; an absorber:
        ``ABSORBED``; a stop's plate: ``CLIPPED``); the rest passes beside it as an
        annulus with that exact power, its pupil rays outside the support going on as its geometric rays, the chief ray as an
        unpowered reference axis (``chief_obstructed``) through the element, the Gaussian state as the envelope of the
        unobstructed beam. Every live ray is carried to the plane across the chief ray at its hit; a pupil ray that meets the
        element, or another surface first, leaves the beam. The element's support projected onto that plane is the annulus's
        shadow (``_Shadow``), against which later holes are checked. Gaussian metrics are withheld behind it
        (``GAUSSIAN_CENTRAL_OBSTRUCTION``) and diffraction by the element is not modelled. Returns whether the path ended."""
        cfg = self.cfg
        p_in = pk.chief_power()
        blocker = self.blocker(pk, surf, h)
        on_support = bounds.on_support(self.cfg, self.quad_rule, pk, surf, h)
        t0 = float(h.t[0])
        d0, p_hit = pk.d[0].copy(), h.point[0].copy()
        along = dot(pk.d, d0)
        t_plane = np.where(along > 0.0, dot(p_hit - pk.o, d0) / np.where(along > 0.0, along, 1.0), np.inf)
        meets = np.isfinite(h.t)  # (a pupil ray on the element's support meets it, before or beyond the plane across the chief ray)
        _t, nearest = self.straight.first_blocking(times, (si,))
        first = np.array([nearest[r] >= 0 and times[nearest[r], r] < t_plane[r] for r in range(times.shape[1])], dtype=bool)
        self.met_beside_obstruction(pk, surf, pk.alive & first & ~meets & pk.pupil_mask(), nearest)
        self.bounds.tail_beside_chief(pk, si, h)  # (and those the beam's tail may meet between and beyond the pupil samples)
        annulus = pk.alive & ~meets & ~first & np.isfinite(t_plane)
        annulus[0] = True
        retired = pk.alive & ~annulus
        if self.paths.recorder is not None and bool(retired[1:].any()):
            rays = np.flatnonzero(retired)
            self.paths.recorder.pupil_rays_diverged(pk, rays, tuple(surf.surface_id if meets[r] else None for r in rays), meets[rays])
        pk.alive = annulus
        if int(pk.alive[pk.pupil_slice()].sum()) == 0:
            return finish_obstructed_without_rays(self.paths, pk, surf)
        t = np.where(pk.alive, t_plane, 0.0)
        t[0] = t0
        start, power_start, w_start = straight.cursor(self.accounting, pk)
        extinction = self.accounting.extinction(pk)
        if extinction > 0.0:
            pk.jones = attenuate_field(pk.jones, field_attenuation(extinction, t))
            self.accounting.flow(pk, SINK_BULK_ABSORPTION, bulk_loss(p_in, extinction, t0), surf, pk.medium)
            p_in = pk.chief_power()
        point = point_along_ray(pk.o, pk.d, t[:, None])
        pk.o = np.where(pk.alive[:, None], point, pk.o)
        pk.opl, pk.length = path_lengths_after(pk.opl, pk.length, straight.ray_index(pk), t)
        self.paths.advance_group(pk, t0)
        pk.gstate = propagate(pk.gstate, t0)
        self.paths.segment(pk, start, p_hit, t0 - pk.leg_t, surf, power_start=power_start, w_start=w_start, w_end=bounds._max_radius(pk))
        pk.leg_t, pk.leg_crossed, pk.leg_partial = 0.0, (), ()
        if self.paths.recorder is not None:
            self.paths.recorder.packet_advanced(pk, surf.surface_id)
        self.out.trace_events.append({"path": pk.path_id, "surface": surf.surface_id, "t": t0})
        if self.paths.schedule.interaction_spent(pk.interactions):
            self.paths.interaction_limit(pk)
            return True
        self.paths.close_segment(pk, surf)
        if pk.power_bound_W is None:
            self.accounting.record_hit(pk, surf, h, p_in)
        quantum = cfg.power_ledger_fraction_resolution
        blocked = round(on_support / quantum) * quantum
        sink = {"absorber": SINK_ABSORBED, "stop": SINK_CLIPPED}.get(blocker or "back", SINK_BLOCKED_BACK_SIDE)
        if blocked > 0.0:
            self.accounting.flow(pk, sink, p_in * blocked, surf, "obstruction")
        pk.jones = pk.jones.copy()
        pk.jones[0] = pk.jones[0] * math.sqrt(max(1.0 - on_support, 0.0))
        pk.chief_obstructed = True
        pk.annulus_fraction = max(1.0 - on_support, 0.0)
        pk.opening = None
        pk.shadow = shadow_of(self.cfg, pk, surf, h, p_hit, d0)
        if bounds.off_axis_curved(surf, d0) and surf.surface_id not in pk.power_scope:
            # a curved support met at an angle to its axis: the share above maps the support onto the plane at the chief ray's
            # hit, not the shadow of the sagged surface along the beam (exact along the axis only), so it is neither the share
            # stopped nor a bound of it -- the annulus's power behind the element is out of model scope
            pk.power_scope = (*pk.power_scope, surf.surface_id)
            self.accounting.issue(make_issue(
                ErrorCode.OUT_OF_MODEL_SCOPE, Status.OUT_OF_MODEL_SCOPE,
                f"the chief ray of beam {pk.path_id} meets the curved support of {surf.surface_id} at an angle to its axis: the "
                f"share of the beam it stops ({on_support:.4g} on the support mapped onto the plane at the chief ray's hit) is not "
                f"the share its shadow along the beam stops, which lies up to {pk.shadow.margin:.4g} mm (its depth over the support "
                "times the tangent of that angle) from that outline, so the power passing beside it is not computed",
                location=f"surface:{surf.surface_id}", path_id=pk.path_id, surface_ids=[surf.surface_id],
                obstructed_fraction=on_support, shadow_margin_mm=pk.shadow.margin,
                suggested_action="meet the element along its axis, or read the power at a plane before it"))
        self.accounting.gaussian_reported.add((pk.path_id, ErrorCode.GAUSSIAN_CENTRAL_OBSTRUCTION.value))
        continuing = int(pk.alive[pk.pupil_slice()].sum())
        met = {"absorber": f"the absorber {surf.surface_id}", "stop": f"the opaque plate of the stop {surf.surface_id} beside its opening"
               }.get(blocker or "back", f"the back of {surf.surface_id}")
        self.accounting.issue(make_issue(
            ErrorCode.GAUSSIAN_CENTRAL_OBSTRUCTION, Status.OUT_OF_MODEL_SCOPE,
            f"the chief ray meets {met}, whose support lies inside the beam: the element blocks "
            f"{on_support:.4g} of the beam power and the light passing beside it is an annulus ({p_in * (1.0 - on_support):.4g} W), "
            "not a Gaussian beam; behind it the power and the geometric rays of the annulus are traced while it provably passes the "
            "apertures and holes whole, the Gaussian beam metrics are not available and diffraction by the element is not modelled",
            location=f"surface:{surf.surface_id}", path_id=pk.path_id, transmitted_fraction=1.0 - on_support, obstructed_fraction=on_support,
            transmitted_power_W=p_in * (1.0 - on_support), pupil_rays_continuing=continuing, pupil_ray_count=pk.pupil_total,
            suggested_action="read power_W and the ray data (spot size, per-ray paths) behind the obstruction; Gaussian beam "
                             "metrics are withheld there"))
        self.paths.end_event(pk, "obstruction")
        pk.lineage.append(f"{surf.surface_id}:obstruction")
        if self.paths.recorder is not None:
            self.paths.recorder.packet_interacted(pk)
        pk.interactions += 1
        pk.passes_owner = None
        return False

    def hits(self, pk: _Packet, si: int, known: Hits | None = None) -> Hits:
        """``intersect`` of the packet's rays with surface ``si`` (``known``: that result, already computed from the same ray
        arrays, ``Tracer._other_times``); an obstructed packet's reference axis that crosses a hole there takes the surface
        without its holes (``filled_chief``)."""
        hits = intersect(self.scene.surfaces[si], pk.o, pk.d, self.cfg) if known is None else known
        filled = self.filled.get(si)
        if filled is None or not pk.chief_obstructed or bool(np.isfinite(hits.t[0])):
            return hits
        chief = intersect(filled, pk.o[:1], pk.d[:1], self.cfg)
        if not bool(np.isfinite(chief.t[0])):
            return hits
        update = {}
        for name in hits.__dataclass_fields__:
            value = getattr(hits, name)
            if isinstance(value, np.ndarray) and value.shape[:1] == hits.t.shape:
                value = value.copy()
                value[0] = getattr(chief, name)[0]
            update[name] = value
        return replace(hits, **update)
