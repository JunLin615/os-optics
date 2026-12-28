"""Straight homogeneous legs, their first blocking surface and the light reaching a plane."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from ....config import NumericalConfig
from ....errors import ErrorCode, Status, make_issue
from ....math.exact_linalg import Array
from ....math.vectors import dot
from ....scene.model import Scene, SurfaceG
from ... import apertures
from ...gaussian import GState, propagate
from ...materials.library import MaterialLibrary
from ...surfaces import Hits, aperture_inside, intersect
from ...surfaces.geometry import support_of
from ..computation import (
    attenuate_field,
    bulk_loss,
    field_attenuation,
    path_lengths_after,
    point_along_ray,
    power_after,
)
from ..decisions import (
    BeamView,
    Leg,
    NextSurface,
    SceneIndex,
    Sheet,
    SurfaceCoincidenceRecord,
    envelope_sigmas,
    first_blocking,
    leg_end_candidates,
    leg_partial_crossings,
    literal_crossing_share,
    widest,
)
from ..footprint import bounds, clipping
from ..lower_share import EITHER_SIDE, certain_meeting_share
from ..operations import PacketOperations, TraceAccounting
from ..packet import _Packet
from ..records import REFLECTIVE_KINDS, SINK_BULK_ABSORPTION, SINK_BULK_LOSS_UNKNOWN, TIR_EVENTS, TraceOutput


def cursor(accounting: TraceAccounting, pk: _Packet) -> tuple[Array, float, float | None]:
    """The chief ray's last event on this leg (``_Packet.leg_t`` from where the leg began): its point, the beam's power
    and largest Gaussian radius there."""
    t = pk.leg_t
    a = accounting.extinction(pk)
    power = pk.chief_power()
    if a > 0.0 and t > 0.0:
        power = power_after(power, a, t)
    g = propagate(pk.gstate, t)
    radius = max(g.radius("x"), g.radius("y")) if g.valid and not pk.chief_obstructed else None
    return point_along_ray(pk.o[0], pk.d[0], t), power, radius


def to_cursor(paths: PacketOperations, accounting: TraceAccounting, pk: _Packet) -> None:
    """Move the chief ray to its last event on this leg (a path that ends between surfaces: it left the scene, or the
    trace budget stopped it there): its length, optical path, Gaussian beam and power (the bulk absorption on the way
    booked)."""
    t = pk.leg_t
    if t == 0.0:
        return
    a = accounting.extinction(pk)
    if a > 0.0:
        power = pk.chief_power()
        accounting.flow(pk, SINK_BULK_ABSORPTION, bulk_loss(power, a, t), None, pk.medium)
        pk.jones = pk.jones.copy()
        pk.jones[0] = attenuate_field(pk.jones[0], field_attenuation(a, t))
    pk.o, pk.opl, pk.length = pk.o.copy(), pk.opl.copy(), pk.length.copy()
    pk.o[0] = point_along_ray(pk.o[0], pk.d[0], t)
    pk.opl[0], pk.length[0] = path_lengths_after(pk.opl[0], pk.length[0], pk.n, t)
    paths.advance_group(pk, t)
    pk.gstate = propagate(pk.gstate, t)
    pk.leg_t = 0.0


def advance_to_surface(paths: PacketOperations, accounting: TraceAccounting, pk: _Packet,
                       hit: Hits, surf: SurfaceG) -> float:
    """Advance each live ray from the leg origin and record the segment since the last virtual crossing."""
    t = np.where(pk.alive, hit.t, 0.0)
    extinction = accounting.extinction(pk)
    start, power_start, w_start = cursor(accounting, pk)
    power_leg = pk.chief_power()
    atten = np.ones(t.shape) if extinction == 0.0 else field_attenuation(extinction, t)
    pk.jones = attenuate_field(pk.jones, atten)
    if extinction > 0.0:
        accounting.flow(pk, SINK_BULK_ABSORPTION, bulk_loss(power_leg, extinction, float(t[0])), surf, pk.medium)
    pk.o = np.where(pk.alive[:, None], hit.point, pk.o)
    pk.opl, pk.length = path_lengths_after(pk.opl, pk.length, ray_index(pk), t)
    paths.advance_group(pk, float(t[0]))
    pk.gstate = propagate(pk.gstate, float(t[0]))
    step = float(t[0]) - pk.leg_t
    paths.segment(pk, start, hit.point[0], step, surf, power_start=power_start, w_start=w_start, w_end=bounds._max_radius(pk))
    pk.leg_t = 0.0
    return step


def beam_envelope_sigmas(accounting: TraceAccounting, pk: _Packet) -> float | None:
    """``K`` of the packet's beam (``decisions.envelope_sigmas``): beyond ``K`` beam radii from the chief ray a Gaussian
    beam's share past a line is at most an eighth of the line's negligible level."""
    return envelope_sigmas(accounting.negligible_level(pk), pk.chief_power(), pk.chief_obstructed, pk.annulus_fraction)


def view(accounting: TraceAccounting, pk: _Packet) -> BeamView:
    """The packet as the decisions read it, now (``decisions.BeamView``)."""
    return BeamView(pk.path_id, pk.src.source_id, pk.spectral_index, pk.wavelength_nm, pk.o, pk.d, pk.alive,
                    pk.pupil_mask(), pk.gstate, pk.chief_power(), pk.chief_obstructed, pk.annulus_fraction,
                    accounting.negligible_level(pk))


def beside_end(scene: Scene, cfg: NumericalConfig, pk: _Packet, end_si: int | None) -> Array | None:
    """Per ray, where a live pupil ray crosses the plane of the physical surface the leg ends at beyond that surface's
    support -- through one of its holes or past its outline (``inf`` for the others; ``None``: no such ray, or the
    surface is not a plane, or the beam has no valid Gaussian state there). That light is the surface's own: where the
    chief ray meets the surface, the Gaussian beam's part beyond the support is booked there and goes on as its untraced
    branch (``ApertureClipping.spill_beside``; on the opaque rim, ``_clipped_branch``), followed by a probe trace -- so it does not also
    cross the planes beyond as part of this leg (``decisions.leg_partial_crossings``: those rays' light ends at the
    surface's plane). Without a valid Gaussian state (or behind a central obstruction) no such branch carries it, and
    the rays keep counting."""
    if end_si is None or not pk.gstate.valid or pk.chief_obstructed:
        return None
    surf = scene.surfaces[end_si]
    if surf.geometry != "plane" or surf.interaction.kind == "observe" or not apertures.bounded(surf.aperture):
        return None
    rows = np.flatnonzero(pk.alive & pk.pupil_mask())
    if rows.size == 0:
        return None

    denom = dot(pk.d[rows], surf.normal)
    numer = dot(surf.origin - pk.o[rows], surf.normal)
    ok = np.abs(denom) > cfg.parallel_dot_tol
    t = np.where(ok, numer / np.where(ok, denom, 1.0), np.inf)
    ok &= t > cfg.ray_min_advance_mm
    rel = pk.o[rows] + np.where(ok, t, 0.0)[:, None] * pk.d[rows] - surf.origin
    outside = ok & ~aperture_inside(support_of(surf), dot(rel, surf.u_axis), dot(rel, surf.v_axis), cfg.aperture_edge_tol_mm)
    if not bool(outside.any()):
        return None
    beside = np.full(pk.o.shape[0], np.inf)
    beside[rows[outside]] = t[outside]
    return beside


def stops_light(scene: Scene, surface_id: str) -> bool:
    """Whether a surface stops every light it meets: an absorber that does not scatter, an absorbing observation plane."""
    surf = next((s for s in scene.surfaces if s.surface_id == surface_id), None)
    if surf is None:
        return False
    inter = surf.interaction
    return (inter.kind == "absorber" and inter.scatter is None) or (inter.kind == "observe" and bool(inter.absorbing))


def turned_back(pk: _Packet) -> bool:
    """Whether the leg began with a reflection (the last interaction in the packet's lineage that is not an observation:
    a mirror, a coating or Fresnel reflection, a splitter's or an attenuator's reflected beam, total internal
    reflection)."""
    for entry in reversed(pk.lineage):
        event = entry.rsplit(":", 1)[-1]
        if event != "observe":
            return "reflect" in event or event in TIR_EVENTS
    return False


def ray_index(pk: _Packet) -> Array | float:
    """Each ray's optical path per mm of ray in the packet's medium: its index (one value), or in a crystal each ray's
    phase index along its ray (``_CrystalLeg``)."""
    return pk.n if pk.crystal is None else pk.crystal.ray_index


def medium_group(library: MaterialLibrary, pk: _Packet) -> tuple[float, float] | None:
    """``(n_g, k2)`` along the chief ray in the packet's medium (``None``: not available): the medium's, or in a crystal its
    wave's (``optics/polarization/uniaxial.py``)."""
    if pk.crystal is not None:
        return pk.crystal.group
    return library.group(pk.medium, pk.wavelength_nm)


def in_dispersive(library: MaterialLibrary, pk: _Packet) -> bool:
    """Whether the packet's medium disperses (``n_g != n`` or ``k2 != 0`` at its wavelength; not available: yes)."""
    group = medium_group(library, pk)
    return group is None or group[0] != pk.n or group[1] != 0.0


def group_after(library: MaterialLibrary, pk: _Packet, step: float) -> tuple[float | None, float, bool]:
    """The chief ray's (group optical path, group-delay dispersion, crossed a dispersive medium) after ``step`` mm more in
    its medium (``_Packet.gpl``)."""
    if step == 0.0:
        return pk.gpl, pk.gdd, pk.dispersive
    group = medium_group(library, pk)
    if group is None or pk.gpl is None:
        return None, pk.gdd, True
    ng, k2 = group
    return pk.gpl + ng * step, pk.gdd + k2 * step, pk.dispersive or ng != pk.n or k2 != 0.0


@dataclass(eq=False)
class StraightPropagation:
    """Straight homogeneous legs, their first blocking surface and the light reaching a plane."""

    scene: Scene
    library: MaterialLibrary
    cfg: NumericalConfig
    index: SceneIndex
    bounding: bool
    quad_rule: tuple[Array, Array]
    out: TraceOutput
    accounting: TraceAccounting
    absorbing_areas: list[int]
    step_blocking: tuple[Array, Array] | None = None
    loss_unknown: set[tuple[str, float]] = field(default_factory=set)

    def extinction(self, pk: _Packet, medium: str | None = None, wavelength_nm: float | None = None) -> float:
        """Extinction along a packet's medium; unknown absorption opens its power, not its geometry.

        A default scalar zero is not a stated zero. The unknown incident power is booked once
        in the ledger and the packet carries an upper-bound Jones field thereafter.
        """
        medium = pk.medium if medium is None else medium
        evaluator = self.library.evaluator(medium)
        wavelength = pk.wavelength_nm if wavelength_nm is None else wavelength_nm
        if self.library.loss_unstated(medium) or not evaluator.loss_established(wavelength):
            key = (medium, wavelength)
            reported = self.loss_unknown
            if key not in reported:
                reported.add(key)
                name = medium.rsplit(":", 1)[-1]
                self.accounting.issue(make_issue(
                    ErrorCode.BULK_LOSS_NOT_ESTABLISHED, Status.WARNING,
                    f"the bulk absorption of {name} is not established at {wavelength} nm (no stated bulk "
                    "loss): the geometric path remains valid but its power may be anywhere from zero to the unattenuated bound",
                    location=f"material:{medium}", wavelength_nm=wavelength,
                    suggested_action="supply bulk-loss data at this wavelength or explicitly assume a scalar bulk absorption coefficient"))
            if medium == pk.medium and wavelength == pk.wavelength_nm and pk.power_bound_W is None:
                # The same watt may be absorbed or survive; preserve the Jones upper
                # envelope for downstream geometry and modelled surface losses.
                self.accounting.flow(pk, SINK_BULK_LOSS_UNKNOWN, pk.chief_power(), None, medium)
                pk.power_bound_W = pk.chief_power()
                pk.bulk_loss_unknown = True
        return evaluator.extinction_at(wavelength)

    def first_blocking(self, times: Array, exclude: list[int] | tuple[int, ...] = (), *,
                        whole_planes: bool = False) -> tuple[Array, NDArray[np.intp]]:
        """Per ray, the parameter and scene index (-1: none) of the first surface that stops or turns it (a physical surface or
        an absorbing plane on its active area, ``StraightPropagation.blocking_view``; ``whole_planes``: anywhere on it; a transparent
        observation plane is virtual), leaving out ``exclude`` (``decisions.first_blocking``)."""
        return first_blocking(self.index.blocking_ids, times if whole_planes else self.blocking_view(times), exclude)

    def blocking_view(self, times: Array) -> Array:
        """``times`` (this step's ray parameters per surface) as the surfaces that stop or turn a ray see them: an absorbing
        plane with an active area stops a ray only where the ray crosses it on that area (elsewhere ``inf``), as it stops
        the beam only when its active area takes it (``Observations.stops_beam``) and bounds the part of a beam it takes on that area
        (``decisions.part_on_sheet``)."""
        held = self.step_blocking
        return held[1] if held is not None and held[0] is times else times

    def set_blocking(self, pk: _Packet, times: Array) -> None:
        """Form this step's ``StraightPropagation.blocking_view`` of ``times`` (after its last change)."""
        if not self.absorbing_areas:
            self.step_blocking = None
            return
        view = times
        for si in self.absorbing_areas:
            t = times[si]
            rays = np.flatnonzero(np.isfinite(t))
            if rays.size == 0:
                continue
            surf = self.scene.surfaces[si]
            rel = pk.o[rays] + t[rays][:, None] * pk.d[rays] - surf.origin
            inside = aperture_inside(surf.interaction.active_aperture, dot(rel, surf.u_axis), dot(rel, surf.v_axis),
                                     self.cfg.aperture_edge_tol_mm)
            if bool(inside.all()):
                continue
            if view is times:
                view = times.copy()
            view[si, rays[~inside]] = np.inf
        self.step_blocking = (times, view)

    def stays(self, pk: _Packet, times: Array, crossing: list[int], lead: int) -> tuple[NDArray[np.bool_], NDArray[np.intp], Array]:
        """Which rays reach the physical surface ``lead`` of the chief ray's crossing with it: those whose first surface that
        stops or turns them (``StraightPropagation.first_blocking``; the crossing's coincident observation planes and the planes the chief ray
        crossed on this leg aside) is ``lead``. Also returns, per ray, that first surface and its parameter. Only a physical
        surface or an absorbing plane takes a pupil ray out of the beam, and only here, where the chief ray meets one:
        transparent observation planes never do."""
        t_block, nearest = self.first_blocking(times, (*crossing[:-1], *pk.leg_crossed))
        return nearest == lead, nearest, t_block

    def leg(self, pk: _Packet, end: tuple[Array, Array, float] | None, end_si: int | None = None, *,
             start: tuple[Array, GState] | None = None) -> Leg | None:
        """The packet's present straight leg for the partial-crossing bounds (``Leg``), ending at ``end`` (the chief-ray hit
        point, the surface's normal there and the chief-ray parameter; ``end_si``: that surface, for a curved one; ``None``:
        a leg that leaves the scene). ``start``: where the leg began and its Gaussian beam there, when the packet has moved
        along it to sample a plane (``StraightPropagation.open_leg``). A curved start or end surface is taken as a plane shifted as far out as
        the surface reaches within ``K`` beam radii (``beam_envelope_sigmas``, ``bounds.curved_plane``: a sphere across the ray, a sag
        surface its tangent plane; the share beyond them is below the negligible level). ``None``: no valid Gaussian state,
        or a curved surface whose reach is not bounded (a sag surface without a bounded support, no stated negligible
        level)."""
        g = pk.gstate if start is None else start[1]
        if not g.valid:
            return None
        a_point, d = (pk.o[0] if start is None else start[0]), pk.d[0]
        k_sigma = beam_envelope_sigmas(self.accounting, pk)
        cap_s = bounds.curved_plane(self.scene, self.cfg, pk.segment_surface, a_point, d,
                                   None if k_sigma is None else k_sigma * widest(g, (0.0,)), -1.0)
        if end is None:
            if cap_s is not None and not math.isfinite(cap_s[1]):
                return None
            normal_s = cap_s[0] if cap_s is not None else (d if pk.segment_normal is None else np.array(pk.segment_normal, dtype=float))
            reach_s = 0.0 if cap_s is None else cap_s[1]
            return Leg(a_point, d, math.inf, normal_s, -reach_s, d, None, -reach_s, math.inf, propagate(g, -reach_s) if reach_s else g,
                       self.index.reach_along(a_point, d))
        point_e, normal_e, s_e = end
        cap_e = bounds.curved_plane(self.scene, self.cfg, end_si, point_e, d, None if k_sigma is None else k_sigma * widest(g, (s_e,)), 1.0)
        if (cap_s is not None and not math.isfinite(cap_s[1])) or (cap_e is not None and not math.isfinite(cap_e[2])):
            return None
        reach_s = None if cap_s is None else cap_s[1]
        reach_e = None if cap_e is None else cap_e[2]
        if cap_s is None:
            normal_s = d if pk.segment_normal is None else np.array(pk.segment_normal, dtype=float)
            start_offset = 0.0
        else:
            normal_s, start_offset = cap_s[0], -reach_s  # (the plane through the start point shifted back by reach_s)
        if cap_e is not None and cap_e[0] is d:  # (across the ray: shifted ahead by reach_e)
            normal_e, end_offset = d, s_e + reach_e
        else:
            if cap_e is not None:  # (a tangent plane, shifted ahead by reach_e)
                normal_e, point_e = cap_e[0], point_e + reach_e * d
            dn_e = float(dot(d, normal_e))
            end_offset = float(dot(point_e - a_point, normal_e)) / dn_e if abs(dn_e) > self.cfg.parallel_dot_tol else None
        if cap_s is None and cap_e is None:
            first, length, beam = 0.0, s_e, g
        else:
            first = -(reach_s or 0.0)
            length = s_e + (reach_s or 0.0) + (reach_e or 0.0)
            beam = propagate(g, first)
        return Leg(a_point, d, s_e, normal_s, start_offset, normal_e, end_offset, first, length, beam)

    def open_leg(self, pk: _Packet, h: Hits) -> Leg | None:
        """The leg so far, while the packet samples a plane (``h``: the rays' hits on it, from where the leg began; ``observations.sample``
        has moved the packet there): it has no end yet, so it runs out of the scene."""
        t = float(h.t[0])
        return self.leg(pk, None, start=(h.point[0] - t * pk.d[0], propagate(pk.gstate, -t)))

    def leg_end(self, pk: _Packet, times: Array, crossed: tuple[int, ...], end: tuple[Array, Array, float] | None,
                 ends_at: str | None, end_si: int | None = None, *, prefilter: bool) -> None:
        """The straight leg ends (the chief ray reaches a physical surface or an absorbing plane that stops the beam, or leaves
        the scene): every observation plane the chief ray does not cross on it (not among ``crossed``) that part of the beam
        crosses before the leg's end is recorded (``PartialCrossing``, ``decisions.leg_partial_crossings``: with a bound of
        the power that part carries; a part at or below the line's negligible level is not recorded). An absorbing plane
        takes that part out of the beam, whose power from there on follows the chief ray only: the plane and the record's
        bound join the shares taken on the way (``_Packet.take``: the planes behind read ``[P - S, P]``). A plane through the hit point of the surface the
        leg starts from that counted an arrival there is among ``crossed`` (``pk.leg_crossed``): the light of this leg in or
        near it is not added to that reading, which is the power at the surface. A plane that counted none there is a candidate
        like any other. (A later report per side of a plane gives that light to the other side of the reading plane.)"""
        candidates = leg_end_candidates(self.index, crossed, pk.leg_partial)
        if not candidates:
            return
        leg = self.leg(pk, end, end_si)
        decided = leg_partial_crossings(self.index, view(self.accounting, pk), times, self.blocking_view(times), candidates, crossed, end_si,
                                        leg, ends_at, self.cfg, self.quad_rule, prefilter=prefilter, traced=not self.bounding,
                                        beside=beside_end(self.scene, self.cfg, pk, end_si))
        for decision in decided:
            record = decision.crossing
            if record is None:
                continue
            pk.leg_partial = (*pk.leg_partial, decision.surface_index)
            self.out.partial_crossings.append(record)
            if record.absorbing:
                pk.take(record.surface_id, record.power_W)

    def next_surface(self, pk: _Packet, times: Array, leg: Leg | None) -> NextSurface | None:
        """The physical surface the chief ray meets next (``None``: none, or no leg), as ``taken_before`` bounds the part of
        the beam that meets it first: the surface as its own plane at the chief ray's hit, a curved one as a plane shifted
        as far back as it reaches within the beam's envelope (``bounds.curved_plane`` with ``every_hit``: for a sag surface its
        tangent plane only where the axis window holds every hit of the envelope's rays, else the plane across the ray
        before every point of the support those rays can meet; for a sphere the plane across the ray before the root of
        each line nearest the chief ray's hit while the envelope stays inside the cap there and no envelope line can meet
        the cap first at its other root -- the near rim of a steep cap the beam passes, ``bounds.other_root_clear`` --, else
        before the whole cap; ``NextSurface.sheet`` ``None``: that reach is not bounded). The plane is taken without its
        support, so the share may be larger than the part that meets the surface."""
        surfaces = self.scene.surfaces
        ahead = [i for i in self.index.physical_ids if np.isfinite(times[i, 0])]
        if not ahead:
            return None
        lead = min(ahead, key=lambda i: (float(times[i, 0]), i))
        if leg is None:  # (no Gaussian bound: taken_before weighs where the surface's support lies)
            return NextSurface(surfaces[lead].surface_id, None)

        def sheet() -> Sheet | None:  # resolved only when taken_before weighs this surface
            lead_hit = intersect(surfaces[lead], pk.o[:1], pk.d[:1], self.cfg)
            point, d = lead_hit.point[0], pk.d[0]
            k_sigma = beam_envelope_sigmas(self.accounting, pk)
            reach = None if k_sigma is None else k_sigma * widest(pk.gstate, (float(lead_hit.t[0]),))
            cap = bounds.curved_plane(self.scene, self.cfg, lead, point, d, reach, -1.0, every_hit=True)
            if cap is None:
                return Sheet(point, lead_hit.normal[0])
            if math.isfinite(cap[1]):
                return Sheet(point - cap[1] * d, cap[0])
            return None

        def region() -> float | None:  # resolved only for a sag surface counted as taking a share
            return bounds._sag_region_share(surfaces[lead], leg, beam_envelope_sigmas(self.accounting, pk), self.cfg,
                                            self.accounting.boxes(pk, self.cfg.max_path_boxes))

        inter = surfaces[lead].interaction
        stop_side: int | None = None  # (the sign of the surface function on the side that stops what it meets)
        if inter.kind == "absorber":
            stop_side = EITHER_SIDE
        elif inter.kind == "mirror" and inter.reflective_side != "both" and inter.coating is None:
            stop_side = -1 if inter.reflective_side == "positive" else 1

        def certain() -> float:  # resolved only for a stopping surface counted with a bound
            return certain_meeting_share(surfaces[lead], leg, beam_envelope_sigmas(self.accounting, pk), stop_side, self.cfg,  # type: ignore[arg-type]
                                         self.accounting.boxes(pk, self.cfg.max_path_boxes))

        return NextSurface(surfaces[lead].surface_id, sheet, region if surfaces[lead].geometry == "sag" else None,
                           certain if stop_side is not None else None)

    def arriving(self, pk: _Packet, plane: SurfaceG, hit: Hits, surf: SurfaceG, surface_hit: Hits) -> SurfaceCoincidenceRecord:
        """What the plane through ``surf``'s chief-ray hit point records of the beam about to meet it: the power arriving at
        the surface, and the auxiliary bound of what crosses the literal plane before the surface (``literal_crossing_share``):
        for a flat surface tilted to the plane and a valid Gaussian beam of known power that does meet the surface."""
        inter = surf.interaction
        event = ("ABSORBING" if plane.interaction.absorbing or inter.kind == "absorber" else
                 "REFLECTIVE" if inter.kind in REFLECTIVE_KINDS or (inter.grating is not None and inter.grating.reflection) else "TRANSMISSIVE")
        share = None
        if (surf.geometry == "plane" and not plane.interaction.absorbing and pk.gstate.valid and not pk.chief_obstructed
                and pk.power_bound_W is None and bool(surface_hit.inside[0])):
            share = literal_crossing_share(pk.gstate, pk.d[0], plane.normal, surf.normal, float(surface_hit.t[0]) - float(hit.t[0]),
                                           float(surface_hit.t[0]), beam_envelope_sigmas(self.accounting, pk), self.cfg)
        if share is None:
            return SurfaceCoincidenceRecord(surf.surface_id, "ARRIVING", event)
        cos_i = abs(float(dot(pk.d[0], surf.normal)))
        ap_u, ap_v, ap_cos = clipping.aperture_frame(self.cfg, surf, surface_hit, cos_i)
        beside = clipping.beyond_share(self.cfg, self.quad_rule, pk.gstate, surf.aperture, (float(surface_hit.u[0]), float(surface_hit.v[0])),
                                       ap_u, ap_v, ap_cos)
        return SurfaceCoincidenceRecord(surf.surface_id, "ARRIVING", event, pk.chief_power() * min(1.0, share + beside))
