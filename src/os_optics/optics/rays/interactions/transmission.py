"""Complex transmission, scatter, attenuation and terminating surfaces."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from ....config import NumericalConfig
from ....errors import ErrorCode, Status, make_issue
from ....math.exact_linalg import Array, power2
from ....math.exact_trig import incidence_deg
from ....math.vectors import correctly_rounded_sum, dot, parallel_transport_basis
from ....scene.model import InteractionG, SurfaceG
from ....units import NM_TO_MM
from ...attenuation import ND_FOOTPRINT_OD_TOLERANCE, transmission_error_estimate
from ...complex_transmission import (
    PHASE_RESIDUAL_TOL_RAD,
    POWER_FACTOR_TOL,
    RAY_POWER_SPREAD_TOL,
    TWO_PI,
    beam_power_fraction,
    evanescent_share_bound,
)
from ...complex_transmission import (
    evaluate as transmission_evaluate,
)
from ...complex_transmission import (
    evanescent as transmission_evanescent,
)
from ...complex_transmission import (
    footprint as transmission_footprint,
)
from ...complex_transmission import (
    phase_residual as transmission_phase_residual,
)
from ...gaussian import apply_curved_or_flat_interface, apply_flat, apply_grating, gauss_legendre_rule
from ...polarization import apply_interface, s_axis
from ...surfaces import Hits, aperture_inside, reflect_dir
from ..footprint import pupil_cells
from ..operations import PacketOperations, TraceAccounting
from ..packet import _Packet
from ..records import (
    ABSORBED,
    GRAZING,
    ND_UNCOATED,
    SINK_ELEMENT_TRANSMISSION_LOSS,
    SINK_TERMINATED_OUT_OF_MODEL,
    ZERO_POWER,
    TraceOutput,
)
from ..scatter import SINK_SURFACE_SCATTER, ScatterOrigin
from . import interfaces

if TYPE_CHECKING:
    from .interfaces import Interfaces

@dataclass(eq=False)
class Transmission:
    """Complex transmission, scatter, attenuation and terminating surfaces."""

    cfg: NumericalConfig
    bounding: bool
    quad_rule: tuple[Array, Array]
    out: TraceOutput
    paths: PacketOperations
    accounting: TraceAccounting
    follows_scatter: bool
    interfaces: Interfaces

    def scatter_off(self, pk: _Packet, surf: SurfaceG, h: Hits, inter: InteractionG) -> None:
        """A surface that scatters (``optics/rays/scatter.py``): ``fraction`` of the power meeting it leaves as scattered light,
        booked ``SURFACE_SCATTER`` (handed on, like a branch's power) and, for a traced beam, recorded as a ``ScatterOrigin``;
        the packet goes on with the rest to the surface's own interaction. Light that does not meet the surface's active side
        (a reflector's back, a medium other than the one the surface expects) does not scatter: the interaction decides its fate."""
        sc = inter.scatter
        if sc is None or pk.power_bound_W is not None:  # (light of unknown power was booked where it became unknown)
            return
        normal = h.normal[0]
        from_pos = float(dot(pk.d[0], normal)) < 0.0
        if inter.kind == "mirror" and not (inter.reflective_side == "both" or (inter.reflective_side == "positive") == from_pos):
            return
        med_from, med_to = (surf.medium_pos, surf.medium_neg) if from_pos else (surf.medium_neg, surf.medium_pos)
        if inter.kind == "refract" and pk.medium != med_from:
            return
        p_in = pk.chief_power()
        scattered = sc.fraction * p_in
        pk.jones = pk.jones * math.sqrt(1.0 - sc.fraction)
        self.accounting.children_W += scattered
        law = sc.law if sc.law == "LAMBERTIAN" else f"{sc.law} n={sc.exponent:g}"
        self.accounting.flow(pk, SINK_SURFACE_SCATTER, scattered, surf, f"surface scatter ({law}, {sc.side})")
        if not self.follows_scatter or self.bounding or scattered <= 0.0:
            return
        reflect = sc.side == "reflect"
        axis = np.array(normal, dtype=float) * (1.0 if from_pos == reflect else -1.0)
        g = pk.gstate
        self.out.scatter_origins.append(ScatterOrigin(
            ordinal=len(self.out.scatter_origins), source_id=pk.src.source_id, source_owner_id=pk.src.owner_id,
            spectral_index=pk.spectral_index, wavelength_nm=pk.wavelength_nm, path_id=pk.path_id, surface_id=surf.surface_id,
            surface_owner_id=surf.owner_id, point=h.point[0].copy(), axis=axis, medium=pk.medium if reflect else med_to,
            incident_power_W=p_in, fraction=sc.fraction, power_W=scattered, side=sc.side, law=sc.law, exponent=sc.exponent,
            sample_count=sc.sample_count, seed=sc.seed, beam_radius_mm=max(g.radius("x"), g.radius("y")) if g.valid and not pk.chief_obstructed else None,
            power_scope=pk.scope_behind()))

    def complex_transmission(self, pk: _Packet, surf: SurfaceG, h: Hits, inter: InteractionG) -> str | None:
        """A thin complex-transmission element (``optics/complex_transmission.py``): every live ray gains the optical path
        ``phi / k0`` and the tangential wavevector ``grad phi`` at its hit point, keeps its polarization (its basis transported to
        its new direction) and its field is scaled by ``A`` there; the beam's power by the Gaussian-weighted mean of ``A^2`` over
        its footprint (the chief ray's ``A^2`` for a beam without a Gaussian footprint), the rest booked as the element's loss. A
        beam whose phase is not a plane across its footprint is no longer a Gaussian beam (``TRANSMISSION_MAP_PHASE_STRUCTURE``);
        a power factor the quadrature does not resolve, or a beam without a Gaussian footprint across which ``A`` varies, puts its
        power out of model scope (``TRANSMISSION_MAP_VARIES_ACROSS_BEAM``). A ray turned beyond grazing is evanescent: retired,
        and where it is the chief ray the path ends out of model scope (``TRANSMISSION_MAP_EVANESCENT``). Where only part of the
        beam is turned beyond grazing -- some of its pupil rays, or nodes of its Gaussian footprint within the clear aperture
        (``complex_transmission.evanescent``, the Gaussian's local ray directions) -- the beam is no longer Gaussian, and its
        power goes on the geometric pupil-sample basis (``Transmission.evanescent_share``): the evanescent share leaves it, booked
        ``TERMINATED_OUT_OF_MODEL`` (light of unknown fate), with the sampling resolution of the share that goes on. Where no
        pupil ray is turned and the footprint's turned nodes stand for at most the line's negligible level
        (``complex_transmission.evanescent_share_bound`` x the incident power, at most ``negligible_power_fraction`` x the line
        input: the far Gaussian tail), that bound is left out as negligible (``_leave_out``, as a negligible untraced branch)
        and the beam goes on as if no node were turned: its Gaussian state and power stand."""
        cfg, m = self.cfg, inter.transmission_map
        assert m is not None
        normal = surf.normal
        lam_mm = pk.wavelength_nm * NM_TO_MM
        amp, phi, g_u, g_v = transmission_evaluate(m, h.u, h.v)
        d_in = pk.d.copy()
        along = dot(d_in, normal)
        tangential = d_in - along[:, None] * normal[None, :] + (lam_mm / (TWO_PI * pk.n)) * (
            g_u[:, None] * surf.u_axis[None, :] + g_v[:, None] * surf.v_axis[None, :])
        sin2 = dot(tangential, tangential)
        aoi = float(incidence_deg(abs(float(along[0])), d_in[0], normal))
        if not float(sin2[0]) < 1.0:
            self.accounting.issue(make_issue(ErrorCode.TRANSMISSION_MAP_EVANESCENT, Status.OUT_OF_MODEL_SCOPE,
                                   "the element's phase gradient turns the chief ray beyond grazing: the light it transmits there is "
                                   "evanescent, outside the model of propagating rays", location=f"surface:{surf.surface_id}",
                                   path_id=pk.path_id, wavelength_nm=pk.wavelength_nm, tangential_direction=math.sqrt(float(sin2[0])),
                                   suggested_action="reduce the phase gradient (d phi / d u, d phi / d v) below 2 pi n / lambda"))
            self.paths.end_event(pk, "complex_transmission", aoi)
            pk.alive[:] = False
            return GRAZING
        propagating = sin2 < 1.0
        annulus = pk.alive & pk.pupil_mask()  # (the live pupil samples meeting the element)
        turned = annulus & ~propagating
        pk.alive = pk.alive & propagating
        sign = np.where(along >= 0.0, 1.0, -1.0)
        d_out = tangential + (sign * np.sqrt(np.maximum(1.0 - sin2, 0.0)))[:, None] * normal[None, :]
        d_out = np.where(pk.alive[:, None], d_out, d_in)
        p_in = pk.chief_power()
        factor = m.amplitude * m.amplitude
        varies = ""
        variation: dict[str, float | str] = {}
        valid = pk.gstate.valid and not pk.chief_obstructed
        fine = None
        footprint_turned = 0
        if valid:
            g = pk.gstate
            frame = (h.point[0], d_in[0], normal, surf.origin, surf.u_axis, surf.v_axis, g.bx, g.by, g.radius("x"), g.radius("y"))
            curvature = tuple(0.0 if g.curvature_radius(axis) is None else 1.0 / g.curvature_radius(axis) for axis in ("x", "y"))
            fine = transmission_footprint(self.quad_rule, self.quad_rule[0].size, cfg.aperture_quad_extent_sigmas, *frame, *curvature)
            nodes = transmission_evanescent(m, fine, normal, surf.u_axis, surf.v_axis, lam_mm / (TWO_PI * pk.n))
            turned_nodes = nodes & aperture_inside(surf.aperture, fine.u, fine.v, 0.0)
            footprint_turned = int(turned_nodes.sum())
            # (the far Gaussian tail turned beyond grazing: at most the line's negligible level is left out, bounded)
            tail_W = p_in * evanescent_share_bound(fine, turned_nodes) if footprint_turned else 0.0
            if footprint_turned and not turned.any() and self.accounting.negligible(pk, tail_W):
                footprint_turned = 0
                if not pk.chief_obstructed and pk.power_bound_W is None:
                    self.accounting.leave_out(pk, tail_W)
        if not pk.chief_obstructed and pk.power_bound_W is None and (footprint_turned or turned.any()):
            return self.evanescent_share(pk, surf, inter, d_in, d_out, float(along[0]) < 0.0, annulus, turned, amp, phi, footprint_turned, aoi)
        if valid and (m.grid is not None and m.grid.amplitude is not None or m.phase_structured):
            if m.grid is not None and m.grid.amplitude is not None:
                factor = beam_power_fraction(m, fine)
                half = gauss_legendre_rule(max(self.quad_rule[0].size // 2, 2))
                coarse = beam_power_fraction(m, transmission_footprint(half, half[0].size, cfg.aperture_quad_extent_sigmas, *frame))
                if abs(factor - coarse) > POWER_FACTOR_TOL:
                    variation = {"variation_basis": "QUADRATURE", "coarse_power_factor": coarse}
                    varies = (f"the mean of A^2 over the beam's footprint is not resolved by the quadrature ({factor:.9g} with the full "
                              f"rule, {coarse:.9g} with half its nodes)")
        elif m.grid is not None and m.grid.amplitude is not None:
            factor = float(amp[0]) * float(amp[0])
            live = np.flatnonzero(pk.alive[pk.pupil_slice()]) + 1
            if live.size:
                spread = float(np.max(amp[live] * amp[live])) - float(np.min(amp[live] * amp[live]))
                if spread > RAY_POWER_SPREAD_TOL * max(factor, cfg.power_epsilon_W):
                    variation = {"variation_basis": "PUPIL_RAYS", "power_spread": spread}
                    varies = f"A^2 varies by {spread:.4g} across the beam's live pupil rays (it has no valid Gaussian state)"
        if varies:
            self.accounting.issue(make_issue(ErrorCode.TRANSMISSION_MAP_VARIES_ACROSS_BEAM, Status.OUT_OF_MODEL_SCOPE,
                                   f"{varies}: the beam's power behind the element is out of model scope", location=f"surface:{surf.surface_id}",
                                   path_id=pk.path_id, power_factor=factor, **variation,
                                   suggested_action="use a smaller beam at the element, or a map whose amplitude changes more slowly across it"))
            if surf.surface_id not in pk.power_scope:
                pk.power_scope = (*pk.power_scope, surf.surface_id)
        if valid and m.phase_structured and fine is not None:
            residual = transmission_phase_residual(m, fine)
            if residual > PHASE_RESIDUAL_TOL_RAD:
                text = (f"the element's phase, less its best-fitting plane, varies by {residual:.4g} rad RMS across the beam's footprint "
                        f"(tolerance {PHASE_RESIDUAL_TOL_RAD:g} rad): the transmitted light is not a Gaussian beam; its rays and power "
                        "go on")
                pk.gstate = pk.gstate.invalidated(ErrorCode.TRANSMISSION_MAP_PHASE_STRUCTURE, text,
                                                phase_residual_rad=residual, tolerance_rad=PHASE_RESIDUAL_TOL_RAD)
        if pk.gstate.valid:
            pk.gstate = apply_grating(pk.gstate, d_in[0], d_out[0], normal, pk.n, pk.n, cfg, diffraction_order=False)
        self.accounting.report_gaussian_state(pk, surf)
        scale = amp.astype(np.complex128)
        scale[0] = math.sqrt(factor)
        pk.jones = pk.jones * scale[:, None]
        pk.e1, pk.e2 = parallel_transport_basis(pk.e1, pk.e2, d_in, d_out, cfg.antiparallel_tol)
        pk.d = d_out
        pk.opl = pk.opl + phi * (lam_mm / TWO_PI)
        self.accounting.losses[SINK_ELEMENT_TRANSMISSION_LOSS] = p_in * (1.0 - factor)
        self.accounting.detail = "complex transmission"
        self.paths.end_event(pk, "complex_transmission", aoi)
        pk.lineage.append(f"{surf.surface_id}:complex_transmission")
        pk.delays = (*pk.delays, interfaces.delay(pk, surf, "complex_transmission", aoi, float(along[0]) < 0.0))
        return ZERO_POWER if self.accounting.spent(pk) else None

    def evanescent_share(self, pk: _Packet, surf: SurfaceG, inter: InteractionG, d_in: Array, d_out: Array, from_pos: bool,
                          annulus: NDArray[np.bool_], turned: NDArray[np.bool_], amp: Array, phi: Array, footprint_turned: int,
                          aoi: float) -> str | None:
        """A complex-transmission element turns part of a beam beyond grazing (``Transmission.complex_transmission``: ``d_out`` its
        rays' new directions, the evanescent pupil rays retired). The beam behind it is not a Gaussian beam: its state is invalidated
        (``TRANSMISSION_MAP_EVANESCENT``) and its power goes on the geometric pupil-sample basis (``_geometric_cut``): of the
        ``n_live`` live equal-power pupil samples that met the element, the turned ones carry the evanescent share
        ``sum A^2 / n_live`` over them, booked ``TERMINATED_OUT_OF_MODEL`` (light of unknown fate), the others go on with
        ``sum A^2 / n_live`` over them, the rest is the element's loss. The share's sampling resolution grows by the samples whose
        cell may straddle the evanescent edge, and the outermost ring's (its cell reaches the Gaussian tail, which may be turned
        though no sample is: ``pupil_cells.sampling_boundary``), over the samples that go on (``_Packet.sampling``). With no live pupil
        sample the share is not computed and with none left the power that goes on is not known: the path ends out of model scope
        (``TERMINATED_OUT_OF_MODEL``)."""
        cfg, m = self.cfg, inter.transmission_map
        assert m is not None
        location = f"surface:{surf.surface_id}"
        n_live, n_turned = int(annulus.sum()), int(turned.sum())
        n_pass = n_live - n_turned
        where = (f"{n_turned} of its {n_live} live pupil rays" if n_turned else "no pupil ray") + (
            f" and {footprint_turned} nodes of its Gaussian footprint within the clear aperture" if footprint_turned else "")
        action = "reduce the phase gradient (d phi / d u, d phi / d v) below 2 pi n / lambda across the whole beam, or use a smaller beam"
        p_in = pk.chief_power()
        if n_pass <= 0:
            self.accounting.issue(make_issue(ErrorCode.TRANSMISSION_MAP_EVANESCENT, Status.OUT_OF_MODEL_SCOPE,
                                   f"the element's phase gradient turns {where} beyond grazing: the light it transmits there is evanescent, "
                                   f"and no pupil sample is left to share the power that goes on, so its {p_in:.4g} W are not traced on",
                                   location=location, path_id=pk.path_id, wavelength_nm=pk.wavelength_nm, pupil_rays_turned=n_turned,
                                   pupil_rays_live=n_live, untraced_power_W=p_in, suggested_action=action))
            self.paths.end_event(pk, "complex_transmission", aoi)
            pk.alive[:] = False
            return GRAZING
        rows = np.flatnonzero(annulus)
        a2 = amp[rows] * amp[rows]
        gone = turned[rows]
        kept_share = correctly_rounded_sum(a2[~gone].tolist()) / n_live
        turned_share = correctly_rounded_sum(a2[gone].tolist()) / n_live
        if m.grid is not None and m.grid.amplitude is not None:
            spread = float(np.max(a2)) - float(np.min(a2))
            if spread > RAY_POWER_SPREAD_TOL * max(float(np.max(a2)), cfg.power_epsilon_W):
                self.accounting.issue(make_issue(ErrorCode.TRANSMISSION_MAP_VARIES_ACROSS_BEAM, Status.OUT_OF_MODEL_SCOPE,
                                       f"A^2 varies by {spread:.4g} across the beam's live pupil rays where part of the beam is turned beyond "
                                       "grazing: the beam's power behind the element is out of model scope", location=location,
                                       path_id=pk.path_id, power_factor=kept_share, variation_basis="PUPIL_RAYS", power_spread=spread,
                                       suggested_action="use a smaller beam at the element, or a map whose amplitude changes more slowly across it"))
                if surf.surface_id not in pk.power_scope:
                    pk.power_scope = (*pk.power_scope, surf.surface_id)
        boundary = pupil_cells.sampling_boundary(pk, annulus, turned)
        added = boundary / n_pass
        before = 0.0 if pk.sampling is None else pk.sampling
        pk.sampling = before + added + before * added
        evanescent_W, kept_W = p_in * turned_share, p_in * kept_share
        text = (f"the element's phase gradient turns {where} beyond grazing: the light it transmits there is evanescent, outside the "
                f"model of propagating rays; {evanescent_W:.4g} W (the turned pupil samples' share) leave the beam with that fate unknown, "
                f"and {kept_W:.4g} W go on, within a sampling resolution of {pk.sampling * kept_W:.3g} W, on the geometric pupil-sample "
                "basis (the beam behind the element is not a Gaussian beam)")
        self.accounting.issue(make_issue(ErrorCode.TRANSMISSION_MAP_EVANESCENT, Status.OUT_OF_MODEL_SCOPE, text, location=location,
                               path_id=pk.path_id, wavelength_nm=pk.wavelength_nm, pupil_rays_turned=n_turned, pupil_rays_live=n_live,
                               footprint_nodes_turned=footprint_turned, evanescent_power_W=evanescent_W, transmitted_power_W=kept_W,
                               sampling_resolution_W=pk.sampling * kept_W, suggested_action=action))
        if pk.gstate.valid:
            pk.gstate = pk.gstate.invalidated(ErrorCode.TRANSMISSION_MAP_EVANESCENT, text, wavelength_nm=pk.wavelength_nm)
        self.accounting.report_gaussian_state(pk, surf)
        scale = amp.astype(np.complex128)
        scale[0] = math.sqrt(kept_share)
        pk.jones = pk.jones * scale[:, None]
        pk.e1, pk.e2 = parallel_transport_basis(pk.e1, pk.e2, d_in, d_out, cfg.antiparallel_tol)
        pk.d = d_out
        pk.opl = pk.opl + phi * (pk.wavelength_nm * NM_TO_MM / TWO_PI)
        self.accounting.losses[SINK_TERMINATED_OUT_OF_MODEL] = evanescent_W
        self.accounting.losses[SINK_ELEMENT_TRANSMISSION_LOSS] = p_in * max(0.0, 1.0 - kept_share - turned_share)
        self.accounting.detail = "complex transmission"
        self.paths.end_event(pk, "complex_transmission", aoi)
        pk.lineage.append(f"{surf.surface_id}:complex_transmission")
        pk.delays = (*pk.delays, interfaces.delay(pk, surf, "complex_transmission", aoi, from_pos))
        return ZERO_POWER if self.accounting.spent(pk) else None

    def absorb(self, pk: _Packet, surf: SurfaceG, h: Hits, inter: InteractionG) -> str | None:
        self.paths.end_event(pk, "absorbed")
        pk.lineage.append(f"{surf.surface_id}:absorbed")
        pk.alive[:] = False
        return ABSORBED

    def aperture_stop(self, pk: _Packet, surf: SurfaceG, h: Hits, inter: InteractionG) -> str | None:
        """An aperture: it passes the light inside it, scaled by its transmittance. An attenuating one (transmittance below
        1) is an attenuator without a thickness, like a thin neutral-density filter: its group delay is not stated (a
        ``delay_key`` record); a fully open one only bounds the beam."""
        pk.jones = pk.jones * math.sqrt(inter.transmittance)
        pk.gstate = apply_flat(pk.gstate, pk.d[0], pk.d[0], self.cfg)
        aoi = float(incidence_deg(abs(float(dot(pk.d[0], surf.normal))), pk.d[0], surf.normal))
        self.paths.end_event(pk, "aperture_stop", aoi)
        pk.lineage.append(f"{surf.surface_id}:aperture_stop")
        if inter.transmittance < 1.0:
            pk.delays = (*pk.delays, interfaces.delay(pk, surf, "aperture_stop", aoi, float(dot(pk.d[0], surf.normal)) < 0.0))
        return ZERO_POWER if self.accounting.spent(pk) else None

    def neutral_density(self, pk: _Packet, surf: SurfaceG, h: Hits, inter: InteractionG) -> str | None:
        """A thin attenuator (``optics/attenuation.py``): every live ray's field is scaled by the square root of the
        transmittance at its own hit point; the packet's power is the chief ray's. The constant reflectance is a traced
        branch (ideal-reflector phases); the rest is absorbed (``ATTENUATOR_ABSORPTION``). A beam whose density varies by
        more than ``ND_FOOTPRINT_OD_TOLERANCE`` across its 1/e^2 footprint is no longer represented by the chief-ray value:
        out of model scope (``ND_DENSITY_VARIES_ACROSS_BEAM``; its Gaussian state is withheld from there on)."""
        cfg = self.cfg
        att = inter.attenuator
        assert att is not None
        cos_i = abs(float(dot(pk.d[0], surf.normal)))
        aoi = float(incidence_deg(cos_i, pk.d[0], surf.normal))
        t_rays = att.transmittance(h.point)
        if not math.isfinite(float(t_rays[0])):
            bound = pk.chief_power() if pk.power_bound_W is None else pk.power_bound_W
            self.accounting.issue(make_issue(ErrorCode.ND_UNCOATED_REGION, Status.OUT_OF_MODEL_SCOPE,
                                   "the beam crosses the attenuator where its density law leaves the plane uncoated, and the element "
                                   f"states no uncoated transmittance: its power behind the element is not computed, at most {bound:.4g} W",
                                   location=f"surface:{surf.surface_id}", path_id=pk.path_id, wavelength_nm=pk.wavelength_nm,
                                   power_upper_bound_W=bound,
                                   suggested_action="move the beam onto the coated region, or state the element's uncoated_transmittance"))
            if self.bounding:
                self.paths.end_event(pk, "neutral_density", aoi)
                pk.alive[:] = False
                return ND_UNCOATED
            return self.interfaces.pass_not_computed(pk, surf, "neutral_density", aoi, ND_UNCOATED)
        footprint, across, varies = None, "", False
        if pk.gstate.valid and not pk.chief_obstructed:
            footprint = att.footprint_points(h.point[0], pk.d[0], pk.gstate.bx, pk.gstate.by, pk.gstate.radius("x"), pk.gstate.radius("y"))
            across = "GAUSSIAN"
        else:  # no Gaussian footprint (invalid upstream, or an annulus): the live pupil rays sample the beam
            rays = np.flatnonzero(pk.alive[pk.pupil_slice()]) + 1
            rays = rays[np.isfinite(h.point[rays]).all(axis=1)]
            if rays.size:
                footprint = h.point[rays]
                across = "PUPIL_RAYS"
        if footprint is not None and att.kind != "fixed":
            od_min, od_max, defined = att.footprint_density_range(footprint)
            delta = od_max - od_min
            if not defined or delta > ND_FOOTPRINT_OD_TOLERANCE:
                text = (f"Optical density varies by {delta:.3g} across the beam, so the chief ray cannot establish its power."
                        if defined else "Part of the beam meets an uncoated region with no stated transmittance, leaving the beam power unknown.")
                facts = dict(od_min=od_min, od_max=od_max, od_variation=delta, od_variation_tolerance=ND_FOOTPRINT_OD_TOLERANCE,
                             footprint_basis=across, density_defined=defined,
                             transmission_error_estimate=transmission_error_estimate(delta) if defined else None)
                self.accounting.issue(make_issue(ErrorCode.ND_DENSITY_VARIES_ACROSS_BEAM, Status.OUT_OF_MODEL_SCOPE, text,
                                                 location=f"surface:{surf.surface_id}", path_id=pk.path_id, **facts))
                if pk.gstate.valid:
                    pk.gstate = pk.gstate.invalidated(ErrorCode.ND_DENSITY_VARIES_ACROSS_BEAM, text, **facts)
                    self.accounting.gaussian_reported.add((pk.path_id, ErrorCode.ND_DENSITY_VARIES_ACROSS_BEAM.value))  # reported here, once
                varies = True
        uncoated = ~np.isfinite(t_rays)
        if bool(uncoated.any()):
            pk.alive = pk.alive & ~uncoated
        if att.reflectance > 0.0:
            d_in = pk.d.copy()
            normals = np.repeat(surf.normal[None, :], pk.d.shape[0], 0)
            d_ref, n_or, cos_r = reflect_dir(pk.d, normals, cfg.zero_vector_tol)
            s = s_axis(pk.d, n_or, pk.e1, cfg.zero_vector_tol)
            amplitude = np.full(pk.o.shape[0], math.sqrt(att.reflectance))
            j_ref, e1_ref, e2_ref = apply_interface(pk.jones, pk.e1, pk.e2, d_in, s, -amplitude + 0j, amplitude + 0j, d_ref)
            reflected_power = pk.power0_W * power2(j_ref[0])
            self.accounting.children_W += reflected_power
            child = self.paths.spawn(pk, surf, "attenuator_reflection", reflected_power)
            if child is not None:
                child.d, child.jones, child.e1, child.e2 = d_ref, j_ref, e1_ref, e2_ref
                child.gstate = apply_curved_or_flat_interface(
                    pk.gstate, kind="mirror", d_in=d_in[0], d_out=d_ref[0], n_or=n_or[0], cos_i=float(cos_r[0]), n1=pk.n, n2=pk.n,
                    cos_t=float(cos_r[0]), tir=False, radius_signed_mm=None, cfg=cfg,
                    curvature=interfaces.local_curvature(surf, h, d_in[0], "mirror"))
                child.lineage.append(f"{surf.surface_id}:attenuator_reflect")
                child.delays = (*child.delays, interfaces.delay(pk, surf, "attenuator_reflect", aoi, float(dot(d_in[0], surf.normal)) < 0.0))
                if self.paths.recorder is not None:
                    self.paths.recorder.branch_spawned(pk, child)
                if not self.accounting.spent(child):
                    self.paths.enqueue(child)
                else:
                    self.paths.finish(child, ZERO_POWER, surf.surface_id)
        if varies and surf.surface_id not in pk.power_scope:
            # (after the reflected branch: its power, the constant reflectance's share, does not depend on the density)
            pk.power_scope = (*pk.power_scope, surf.surface_id)
        pk.jones = pk.jones * np.sqrt(np.where(np.isfinite(t_rays), t_rays, 0.0))[:, None]
        pk.gstate = apply_flat(pk.gstate, pk.d[0], pk.d[0], cfg)
        self.accounting.report_gaussian_state(pk, surf)
        self.paths.end_event(pk, "neutral_density", aoi)
        pk.lineage.append(f"{surf.surface_id}:neutral_density")
        pk.delays = (*pk.delays, interfaces.delay(pk, surf, "neutral_density", aoi, float(dot(pk.d[0], surf.normal)) < 0.0))
        return ZERO_POWER if self.accounting.spent(pk) else None
