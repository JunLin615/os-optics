"""Sample virtual crossings and build arrivals without moving the underlying straight leg."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from ...config import NumericalConfig
from ...errors import ErrorCode, Status, make_issue
from ...math.exact_linalg import Array
from ...math.exact_trig import incidence_deg
from ...math.vectors import correctly_rounded_sum, dot
from ...scene.model import InteractionG, Scene, SurfaceG, line_coherence_length_mm
from .. import apertures
from ..gaussian import propagate
from ..surfaces import Hits, aperture_inside, intersect
from ..surfaces.geometry import plane_parallel_roundoff
from .computation import (
    attenuate_field,
    bulk_loss,
    field_attenuation,
    path_lengths_after,
    point_along_ray,
)
from .decisions import (
    START_SURFACE,
    TAIL_BESIDE,
    AnnulusOnArea,
    PartialCrossing,
    SceneIndex,
    SurfaceCoincidenceRecord,
    TakenBefore,
    beam_part_W,
    counts_on_active_area,
    observation_reading,
    taken_before,
)
from .footprint import bounds, obstruction, pupil_cells
from .footprint.beside import is_beside
from .lower_share import possible_meeting_share
from .operations import PacketOperations, TraceAccounting
from .packet import _Packet
from .propagation import straight
from .records import (
    DETECTED,
    NOT_ACCEPTED,
    OBSERVATION_PREFIX,
    SINK_BULK_ABSORPTION,
    SINK_OUTSIDE_ACTIVE_AREA,
    TRUNCATED_NOT_FOLLOWED,
    ArrivalRecord,
    TakenShares,
    TraceOutput,
)

if TYPE_CHECKING:
    from .footprint.beside import LightBeside
    from .footprint.bounds import FootprintBounds
    from .footprint.clipping import ApertureClipping
    from .footprint.pupil_cells import PupilCells
    from .propagation.straight import StraightPropagation

def sample(paths: PacketOperations, accounting: TraceAccounting, pk: _Packet, hit: Hits, rows: NDArray[np.bool_]) -> tuple:
    """Put the rays ``rows`` where each crosses an observation plane (``hit``, from where the leg began), for that plane
    to sample: positions, optical paths, lengths, the chief ray's power after the bulk absorption on the way, Gaussian beam
    and group delay. Returns what ``restore`` puts back (observation planes never move a ray)."""
    held = (pk.o, pk.opl, pk.length, pk.jones, pk.gstate, pk.gpl, pk.gdd, pk.dispersive, pk.segment_mm, pk.alive, pk.power_scope,
            pk.met_first, pk.left_beyond, pk.taken_at, pk.taken_upper_W, pk.taken_lower_W)
    dt = np.where(rows, hit.t, 0.0)
    pk.o = np.where(rows[:, None], hit.point, pk.o)
    pk.opl, pk.length = path_lengths_after(pk.opl, pk.length, straight.ray_index(pk), dt)
    a = accounting.extinction(pk)
    if a > 0.0:
        pk.jones = attenuate_field(pk.jones, field_attenuation(a, dt))
    pk.gstate = propagate(pk.gstate, float(dt[0]))
    paths.advance_group(pk, float(dt[0]))
    pk.alive = rows.copy()
    return held


def restore(pk: _Packet, held: tuple) -> None:
    (pk.o, pk.opl, pk.length, pk.jones, pk.gstate, pk.gpl, pk.gdd, pk.dispersive, pk.segment_mm, pk.alive,
     pk.power_scope, pk.met_first, pk.left_beyond, pk.taken_at, pk.taken_upper_W, pk.taken_lower_W) = held


@dataclass(eq=False)
class Observations:
    """Sample virtual crossings and build arrivals without moving the underlying straight leg."""

    scene: Scene
    cfg: NumericalConfig
    index: SceneIndex
    bounding: bool
    quad_rule: tuple[Array, Array]
    out: TraceOutput
    paths: PacketOperations
    accounting: TraceAccounting
    axicon_ids: frozenset[str]
    interior: dict[str, set[str]]
    surface_index: dict[str, int]
    tessellated_ids: frozenset[str]
    bounds: FootprintBounds
    clipping: ApertureClipping
    pupil_cells: PupilCells
    straight: StraightPropagation
    light_beside: LightBeside

    def pending_crossings(self, pk: _Packet) -> bool:
        """Cross the observation planes through the point where ``pk`` left a physical surface (``pk.pending_observers``)
        when it leaves toward their incident side, as the beam crosses a plane just on the incident side on its way back.
        Each plane samples every ray where that ray crosses it; no ray moves (a plane never moves a ray). Returns True when
        the path ended there."""
        cfg, surfaces = self.cfg, self.scene.surfaces
        pending, pk.pending_observers = pk.pending_observers, ()
        for si, incident_sign, surface_si in pending:
            surf = surfaces[si]
            along = float(dot(pk.d[0], surf.normal))
            parallel = cfg.parallel_dot_tol + plane_parallel_roundoff(surf)
            if abs(along) <= parallel or (along > 0.0) == (incident_sign > 0.0):
                continue  # it continues past the plane (or along it): no second crossing here
            # an observation plane is virtual: crossing it is not a physical interaction (max_interactions_per_path)
            denom = dot(pk.d, surf.normal)
            ok = np.abs(denom) > parallel
            t = np.where(ok, dot(surf.origin - pk.o, surf.normal) / np.where(ok, denom, 1.0), np.inf)
            reached = pk.alive & ok
            step = np.where(reached, t, 0.0)
            point = point_along_ray(pk.o, pk.d, step[:, None])
            rel = point - surf.origin
            hit = Hits(np.where(reached, t, np.inf), point, np.broadcast_to(surf.normal, pk.o.shape).copy(),
                       np.ones(pk.o.shape[0], dtype=bool), dot(rel, surf.u_axis), dot(rel, surf.v_axis))
            start, power_start, w_start = straight.cursor(self.accounting, pk)
            live = pk.alive.copy()
            held = sample(self.paths, self.accounting, pk, hit, reached)
            self.paths.segment(pk, start, point[0], float(step[0]) - pk.leg_t, surf, power_start=power_start, w_start=w_start,
                          w_end=bounds._max_radius(pk))
            if self.paths.recorder is not None:
                self.paths.recorder.packet_advanced(pk, surf.surface_id)
            self.out.trace_events.append({"path": pk.path_id, "surface": surf.surface_id, "t": float(step[0])})
            # (a beam leaving a surface toward the side it came from was reflected there, on this path or a split-off one)
            pk.coincidence = SurfaceCoincidenceRecord(surfaces[surface_si].surface_id, "RETURNING", "REFLECTIVE")
            terminated = self.paths.interact(pk, surf, hit)
            pk.coincidence = None
            if terminated is not None:
                if self.paths.recorder is not None:
                    self.paths.recorder.packet_interacted(pk)
                self.paths.finish(pk, terminated, surf.surface_id)
                return True
            restore(pk, held)
            pk.alive = live
            if self.paths.recorder is not None:
                self.paths.recorder.packet_interacted(pk)
            pk.leg_crossed = (*pk.leg_crossed, si)
            pk.leg_t = float(step[0])
        return False

    def stops_beam(self, pk: _Packet, si: int, hit: Hits, rows: NDArray[np.bool_]) -> bool:
        """Whether the absorbing plane ``si`` stops the beam where the chief ray crosses it (it counts the beam: its active
        area takes it, ``decisions.counts_on_active_area``; behind a central obstruction, the annulus is not wholly beside it)."""
        surf = self.scene.surfaces[si]
        if not surf.interaction.absorbing:
            return False
        held = sample(self.paths, self.accounting, pk, hit, rows)
        cos_i = abs(float(dot(pk.d[0], surf.normal)))
        if pk.chief_obstructed:
            whole = obstruction.annulus_on_area(self.cfg, self.quad_rule, pk, surf, hit, cos_i)[0]
            stops = whole is not False and not (whole is None and self.passes_area(pk, surf))
        else:
            stops = (counts_on_active_area(pk.gstate, surf, hit, cos_i, self.cfg, self.quad_rule)[0]
                     or self.clipping.aberrated_cut(pk, hit, surf.interaction.active_aperture, cos_i) is not None)
        restore(pk, held)
        return bool(stops)

    def passes_area(self, pk: _Packet, surf: SurfaceG) -> bool:
        """Light that passed beside a lens reaches a plane whose active area does not take it whole: does it go on unchanged?
        Past a transparent plane, which takes nothing, and past an absorbing area in the lens's shadow (``LightBeside.shades``)."""
        area = surf.interaction.active_aperture
        return is_beside(pk) and (not surf.interaction.absorbing or (area is not None and self.light_beside.shades(pk, [surf], area)))

    def observation_event(self, pk: _Packet, crossing: list[int], times: Array) -> bool:
        """The chief ray's next crossing is observation planes only (``decisions.observation_crossing``). They are virtual: none
        moves, turns, retires or counts a ray, so each samples the beam independently of the others -- every live ray that
        crosses it before the surface that would stop or turn that ray, where that ray crosses it (its point, optical path
        length, length and power there, also in the ray data), whatever the order the planes are declared in or the ray
        crosses them in. No ray moves: the chief ray too stays where the leg began (``_Packet.leg_t`` keeps how far along the
        leg its last event is), so a plane the chief ray crosses later samples each ray where it crosses it. An absorbing
        plane that counts the beam ends the path after the transparent planes: they sample only the rays that reach them no
        later (relative to the chief ray) than it, and when part of the beam meets it first their power is out of model
        scope (``power_scope``). Returns True when the path ended."""
        cfg, surfaces = self.cfg, self.scene.surfaces
        hits = [intersect(surfaces[i], pk.o, pk.d, cfg) for i in crossing]
        live = pk.alive.copy()
        t_block, nearest = self.straight.first_blocking(times, (*crossing, *pk.leg_crossed))
        reach = [live & np.isfinite(hit.t) & (hit.t < t_block) for hit in hits]
        for rows in reach:
            rows[0] = live[0]  # (the chief ray defines the crossing)
        first = min(range(len(hits)), key=lambda k: (float(hits[k].t[0]), k))
        t0 = float(hits[first].t[0])
        stop = next((k for k, si in enumerate(crossing) if self.stops_beam(pk, si, hits[k], reach[k])), None)
        scope: dict[int, tuple[str, ...]] = {}
        beyond: dict[int, tuple[str, ...]] = {}
        taken: dict[int, TakenShares] = {}
        if stop is not None:
            # the leg ends at that plane: the planes part of the beam crosses first, and the transparent planes of this
            # crossing sample only the rays that reach them no later (relative to the chief ray) than it does
            end_hit = hits[stop]
            self.paths.leg_end(pk, times, (*pk.leg_crossed, *crossing),
                          (end_hit.point[0], surfaces[crossing[stop]].normal, float(end_hit.t[0])), surfaces[crossing[stop]].surface_id,
                          crossing[stop])
            self.bounds.turned_on_the_way(pk, (end_hit.point[0], surfaces[crossing[stop]].normal, float(end_hit.t[0])))
            self.bounds.rays_turned(pk, live & ~reach[stop], nearest, None, float(end_hit.t[0]))
            for k, si in enumerate(crossing):
                if surfaces[si].interaction.absorbing:
                    continue
                gap = hits[k].t - end_hit.t
                later = np.isfinite(gap) & (gap - gap[0] > cfg.ray_min_advance_mm)
                reach[k] = reach[k] & ~later
        for k, si in enumerate(crossing):
            taken[k] = self.paths.taken_before(pk, times, si, hits[k], t_block, nearest)
            if surfaces[si].interaction.absorbing:
                # (an absorbing plane detects the beam's share on its active area: light taken before it lowers that by at
                # most the share taken, while the share certainly taken may be light that would have missed the area)
                taken[k] = replace(taken[k], lower_W=None)
            scope[k], beyond[k] = taken[k].scope, taken[k].beyond
        start, power_start, w_start = straight.cursor(self.accounting, pk)
        power_leg = pk.chief_power()
        for ordinal, (si, hit) in enumerate(zip(crossing, hits)):
            observed = surfaces[si]
            held = sample(self.paths, self.accounting, pk, hit, reach[ordinal])
            if scope.get(ordinal):
                pk.power_scope = (*pk.power_scope, *(at for at in scope[ordinal] if at not in pk.power_scope))
                pk.left_beyond = beyond.get(ordinal, ())
                pk.met_first = tuple(at for at in scope[ordinal] if not at.startswith(OBSERVATION_PREFIX) and at not in pk.left_beyond)
            if ordinal in taken and taken[ordinal].bounded:
                pk.taken_at, pk.taken_upper_W, pk.taken_lower_W = taken[ordinal].bounded, taken[ordinal].upper_W, taken[ordinal].lower_W
            if ordinal == 0:  # (one step: from the last event to the chief ray's first crossing of these planes)
                self.paths.segment(pk, start, hits[first].point[0], t0 - pk.leg_t, observed, power_start=power_start,
                              w_start=w_start, w_end=bounds._max_radius(pk))
            else:
                self.paths.segment(pk, hits[first].point[0], hits[first].point[0], 0.0, observed, w_start=bounds._max_radius(pk),
                              w_end=bounds._max_radius(pk))
            if self.paths.recorder is not None:
                self.paths.recorder.packet_advanced(pk, observed.surface_id)
            self.out.trace_events.append({"path": pk.path_id, "surface": observed.surface_id,
                                          "t": t0 - pk.leg_t if ordinal == 0 else 0.0})
            terminated = self.paths.interact(pk, observed, hit)
            if terminated is not None:
                a = self.accounting.extinction(pk)
                if a > 0.0:  # (the bulk absorption from where the leg began to this plane)
                    self.accounting.flow(pk, SINK_BULK_ABSORPTION, bulk_loss(power_leg, a, float(hit.t[0])), observed, pk.medium)
                if self.paths.recorder is not None:
                    self.paths.recorder.packet_interacted(pk)
                self.paths.finish(pk, terminated, observed.surface_id)
                return True
            restore(pk, held)
            pk.alive = live.copy()
            if self.paths.recorder is not None:
                self.paths.recorder.packet_interacted(pk)
        pk.leg_crossed = (*pk.leg_crossed, *crossing)
        pk.leg_t = t0
        return False

    def taken_before(self, pk: _Packet, times: Array, si: int, hit: Hits, t_block: Array,
                      nearest: NDArray[np.intp]) -> TakenShares:
        """The surfaces that take part of the beam out of it, or turn it, before it reaches the plane ``si`` (``hit``; an
        absorbing plane as a transparent one) that the chief ray crosses on this leg (``decisions.taken_before``: absorbing planes, surfaces a live
        pupil ray meets first -- ``t_block`` / ``nearest``, each ray's first surface that stops or turns it --, the
        physical surface the chief ray meets next, ``StraightPropagation.next_surface``, and the reflecting surface the leg began at,
        ``FootprintBounds.start_surface``): the power the plane records (the beam's, which follows its chief ray) is then not the power that
        reaches it (``power_scope``). Returns all of them, and apart the start surface when it is one; or, when every one
        counted states a supported bound of the power it takes (``TakenBefore.bound_W``), none of them as out of scope but
        all as taken before the plane with the sum of their bounds (``TakenShares``)."""
        leg = self.straight.leg(pk, (hit.point[0], self.scene.surfaces[si].normal, float(hit.t[0])))
        def beside(other: int) -> float | None:
            # (a surface beside the chief ray a pupil ray meets first; not a face of the body the beam travels in: a beam
            # that meets its own body's other face beside the chief ray may leave the body where no surface is traced)
            surf = self.scene.surfaces[other]
            if pk.medium in self.interior.get(surf.owner_id, ()):
                return None
            return possible_meeting_share(surf, leg, straight.beam_envelope_sigmas(self.accounting, pk), self.cfg,  # type: ignore[arg-type]
                                          self.accounting.boxes(pk, self.cfg.max_path_boxes))

        lead_surface = self.straight.next_surface(pk, times, leg)
        weighed = taken_before(self.index, straight.view(self.accounting, pk), self.straight.blocking_view(times), si, hit.t, t_block, nearest, leg,
                               pk.leg_crossed, lead_surface, self.bounds.start_surface(pk, leg), self.cfg, self.quad_rule, beside)
        # (surfaces beside the chief ray the beam's tail may meet before the plane while no pupil ray does)
        lead = None if lead_surface is None else self.surface_index.get(lead_surface.surface_id)
        tail = ([] if self.bounding or pk.chief_obstructed else
                self.bounds.tail_surfaces(pk, leg, {entry.surface_id for entry in weighed}, lead))
        weighed = (*weighed, *(TakenBefore(self.scene.surfaces[i].surface_id, TAIL_BESIDE, None, True,
                                           None if share is None else beam_part_W(straight.view(self.accounting, pk), share)) for i, share in tail))
        counted = [entry for entry in weighed if entry.taken]
        if counted and all(entry.bound_W is not None for entry in counted):
            # every share taken is bounded: the plane reads the beam, whose crossing power lies in [P - S, P]
            share = correctly_rounded_sum(float(entry.bound_W) for entry in counted)  # type: ignore[arg-type]
            # (a line certain to meet a stopping surface first may meet another counted surface before it that turns light
            # rather than stopping it -- a lens, a mirror beside the chief ray -- and reach the plane after all: then no share
            # is certain. The surface the leg began at sends its lines on before every such meeting)
            turning = any(entry.lower_W is None and entry.why != START_SURFACE and not straight.stops_light(self.scene, entry.surface_id)
                          for entry in counted)
            certain = [] if turning else [entry.lower_W for entry in counted if entry.lower_W is not None]
            least = min(correctly_rounded_sum(certain), share) if certain else None
            return TakenShares((), (), tuple(entry.surface_id for entry in counted), min(share, pk.chief_power()),
                               None if least is None or least <= 0.0 else min(least, pk.chief_power()))
        found = tuple(entry.surface_id for entry in counted)
        beyond = tuple(entry.surface_id for entry in counted if entry.why == START_SURFACE)
        return TakenShares(found, beyond)

    def observe(self, pk: _Packet, surf: SurfaceG, h: Hits, inter: InteractionG) -> str | None:
        cos_i = abs(float(dot(pk.d[0], surf.normal)))
        aoi = float(incidence_deg(cos_i, pk.d[0], surf.normal))
        if inter.observation_medium is not None and inter.observation_medium != pk.medium:
            self.accounting.issue(make_issue(ErrorCode.MEDIUM_MISMATCH, Status.WARNING,
                                   "the beam medium at the observation plane differs from the declared plane medium",
                                   location=f"observation:{inter.observation_id}", path_ids=[pk.path_id], tracked_medium=pk.medium,
                                   declared_medium=inter.observation_medium))
        oid = inter.observation_id or ""
        if pk.chief_obstructed:
            # behind a central obstruction the light is the annulus, bounded by the envelope of the unobstructed beam: an
            # active area counts it whole or not at all; one that takes part of it has no computable share (diffraction
            # fills the geometric shadow, so a detector there is not dark either): the path is not followed
            whole, area_fraction, why, beside = obstruction.annulus_on_area(self.cfg, self.quad_rule, pk, surf, h, cos_i)
            if whole is None:
                live = pk.alive & pk.pupil_mask()
                on_area = int(aperture_inside(inter.active_aperture, h.u, h.v, self.cfg.aperture_edge_tol_mm)[live].sum())
                if self.passes_area(pk, surf):
                    # Diffraction fills the shadow, so at most the annulus reaches the active area.
                    self.out.partial_crossings.append(PartialCrossing(
                        oid, surf.surface_id, pk.src.source_id, pk.spectral_index, pk.wavelength_nm, pk.path_id, pk.chief_power(), on_area,
                        int(live.sum()), None, inter.absorbing))
                    return None
                # (where only the capture level decided, the issue names it: it decides what the plane's power leaves out)
                level = ({"setting": "capture_min_power_fraction", "capture_min_power_fraction": self.cfg.capture_min_power_fraction,
                          "annulus_power_beside_bound": beside} if beside > 0.0 else {})
                term = self.clipping.annulus_not_followed(
                    pk, surf, why, observation_id=oid, envelope_on_area_fraction=area_fraction,
                    pupil_rays_live=int(live.sum()), pupil_rays_on_area=on_area, **level)
                if term is not None:
                    return term
                whole, beside = True, 0.0  # (the plane takes part of it: the arrival is recorded, its power not known)
            annulus = AnnulusOnArea(whole, area_fraction, beside)
            if beside > 0.0:
                assert inter.active_aperture is not None
                inside = aperture_inside(inter.active_aperture, h.u[:1], h.v[:1], self.cfg.aperture_edge_tol_mm)
                self.accounting.issue(make_issue(
                    ErrorCode.INCOMPLETE_ENVELOPE, Status.WARNING,
                    f"at most {beside:.3g} of the annular beam's power ({beside * pk.chief_power():.4g} W) may fall beside the "
                    "active area, within the tolerance for counting its whole power.",
                    location=f"observation:{oid}", path_id=pk.path_id, annulus_power_beside_bound=beside,
                    annulus_power_beside_upper_W=beside * pk.chief_power(), capture_min_power_fraction=self.cfg.capture_min_power_fraction,
                    capture_margin_mm=None, active_area_power_fraction=None, chief_ray_inside=bool(inside[0])))
        else:
            annulus = None
        area_share, sampling = None, pk.sampling
        area = inter.active_aperture
        spread = self.clipping.aberrated_cut(pk, h, area, cos_i) if inter.absorbing else None
        if spread is not None:
            self.clipping.withhold_capture(pk, surf, spread)
        elif (inter.absorbing and area is not None and apertures.bounded(area) and not pk.chief_obstructed and not pk.gstate.valid
                and not self.bounding and bool(aperture_inside(area, h.u[:1], h.v[:1], self.cfg.aperture_edge_tol_mm)[0])):
            # no valid Gaussian state and the chief ray on the active area: the area takes the share of the equal-power pupil
            # samples on it, where they represent the beam; else the power it detects is not computed (a probe counts its
            # whole power: an upper bound)
            share = self.clipping.geometric_area(pk, surf, h, area, oid)
            if isinstance(share, dict):  # (the arrival is recorded, the power it detects not known)
                self.accounting.not_computed(pk, surf, f"the active area of observation {oid!r}", **share)
            else:
                area_share, sampling = share
        reading = observation_reading(straight.view(self.accounting, pk), surf, h, cos_i, aoi, annulus, self.cfg, self.quad_rule,
                                      None if inter.active_aperture is None else lambda: self.straight.open_leg(pk, h), area_share=area_share)
        counted, outside, accepted = reading.counted, reading.outside, reading.accepted
        if reading.capture_shortfall and accepted is not False and not self.bounding and pk.power_bound_W is None:
            self.clipping.record_shortfall(pk, surf, pk.chief_power(), 1.0 - outside, reading.capture_shortfall)
        crossing = pk.crossings.get(oid, 0)
        pk.crossings[oid] = crossing + 1
        alive_pupil = np.zeros_like(pk.alive)
        alive_pupil[pk.pupil_slice()] = pk.alive[pk.pupil_slice()]
        pupil_uv = np.column_stack([h.u[alive_pupil], h.v[alive_pupil]]) if alive_pupil.any() else np.zeros((0, 2))
        rays = np.flatnonzero(alive_pupil)
        launch = self.pupil_cells.pupil_launch(pk, rays)
        transfer, transfer_issue = pupil_cells.first_order(self.cfg, self.axicon_ids, self.tessellated_ids, pk, surf, h)
        incident_W = pk.chief_power()
        taken_at, taken_upper_W = pk.taken_at, pk.taken_upper_W
        # the shares taken on the way add to the shares taken before this plane on its own leg (``_taken_before``; a surface
        # weighed there is not counted again for this leg): the plane reads [P - S, P]
        earlier = [(at, bound_W) for at, bound_W, leg in pk.taken_path if not (leg == pk.interactions and at in pk.taken_at)]
        if earlier and pk.power_bound_W is None:
            taken_at = (*taken_at, *dict.fromkeys(at for at, _ in earlier if at not in taken_at))
            taken_upper_W = min(incident_W, correctly_rounded_sum([taken_upper_W or 0.0, *(bound_W for _, bound_W in earlier)]))
        if counted and pk.gstate.failed_alignment is not None and not pk.chief_obstructed and not self.bounding:
            # Only a crossing on the active area contributes the failed state to the observation.
            self.accounting.report_gaussian_state(pk, surf)
        self.out.arrivals.append(
            ArrivalRecord(
                observation_id=oid, surface_id=surf.surface_id, path_id=pk.path_id, source_id=pk.src.source_id,
                spectral_index=pk.spectral_index, wavelength_nm=pk.wavelength_nm, medium=pk.medium, n=pk.n,
                position=h.point[0].copy(), direction=pk.d[0].copy(), power_W=incident_W, opl_mm=float(pk.opl[0]),
                length_mm=float(pk.length[0]), jones=pk.jones[0].copy(), e1=pk.e1[0].copy(), e2=pk.e2[0].copy(),
                gstate=(pk.gstate.invalidated(ErrorCode.GAUSSIAN_CENTRAL_OBSTRUCTION, obstruction.OBSTRUCTED_TEXT) if pk.chief_obstructed
                        else pk.gstate), uv=(float(h.u[0]), float(h.v[0])), aoi_deg=aoi, pupil_uv=pupil_uv,
                pupil_total=pk.pupil_total, coherence_group=pk.src.coherence_group,
                coherence_length_mm=line_coherence_length_mm(pk.src, pk.spectral_index),
                lineage=tuple(pk.lineage),
                plane_normal=surf.normal.copy(), plane_u=surf.u_axis.copy(), plane_v=surf.v_axis.copy(), plane_origin=surf.origin.copy(),
                pupil_points=h.point[rays], pupil_directions=pk.d[rays], pupil_launch=launch,  # fancy indexing copies
                crossing_index=crossing, counted=counted, area_fraction=None if counted else reading.area_fraction,
                detected_power_W=None if pk.power_bound_W is not None else reading.detected_W,
                detected_power_min_W=None if pk.power_bound_W is not None else reading.detected_min_W, parent_path_id=pk.parent_path_id,
                within_acceptance=accepted, tail_within_acceptance=reading.tail_accepted, chief_obstructed=pk.chief_obstructed,
                transfer=transfer,
                transfer_issue=transfer_issue, ray_opl_defined=not pk.opl_undefined, thin_path_mm=pk.thin_path, source_e1=pk.src.e1.copy(), source_e2=pk.src.e2.copy(),
                power_scope=pk.power_scope, held=pk.held, met_first=pk.met_first, left_beyond=pk.left_beyond, group_opl_mm=pk.gpl, gdd_mm2=pk.gdd,
                dispersive=pk.dispersive, delays=pk.delays,
                power_bound_W=(min(pk.power_bound_W, pk.chief_power()) if pk.bulk_loss_unknown and pk.power_bound_W is not None
                                else pk.power_bound_W), polarization_open=pk.polarization_open,
                grating_steps=pk.grating_steps, groove_path_mm=pk.groove_path, coincidence=pk.coincidence, polarization_component=pk.src.polarization_component,
                sampling=sampling, taken_at=taken_at, taken_upper_W=taken_upper_W, taken_lower_W=pk.taken_lower_W,
                reference_promoted=pk.reference_promoted, samples_unresolved=pk.samples_unresolved,
            )
        )
        self.out.trace_events.append({"path": pk.path_id, "observe": inter.observation_id, "power": pk.chief_power()})
        pk.lineage.append(f"{surf.surface_id}:observe")
        self.paths.end_event(pk, "observed", aoi)
        if spread is not None and (self.bounding or not counted):
            # Neither the detected share nor the light continuing beside the area is resolved, even on a chief-ray miss.
            pk.alive[:] = False
            return TRUNCATED_NOT_FOLLOWED
        if inter.absorbing and counted:
            # (light beside the active area goes on; an annulus is counted whole, with a bound of what lies beside)
            beside = reading.outside_upper if annulus is None else annulus.beside
            if self.bounding and annulus is None and not pk.gstate.valid and area is not None and rays.size:
                # (a probe without a valid Gaussian state counts whole on the area: up to all of it passes where a pupil ray does)
                beside = 0.0 if bool(np.all(aperture_inside(area, h.u[rays], h.v[rays], self.cfg.aperture_edge_tol_mm))) else 1.0
            self.bounds.passed_beside(pk, self.surface_index[surf.surface_id], surf.normal, beside)
            if outside > 0.0:
                self.accounting.flow(pk, SINK_OUTSIDE_ACTIVE_AREA, pk.chief_power() * outside, surf, "observe")
                pk.jones = pk.jones * math.sqrt(1.0 - outside)
            pk.alive[:] = False
            # outside the acceptance cone the plane stops the beam on its active area without detecting it
            return DETECTED if accepted is not False else NOT_ACCEPTED
        return None
