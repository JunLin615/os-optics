"""Isotropic refraction, mirror and splitter branches, coating data and interface polarization."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from ....config import NumericalConfig
from ....errors import ErrorCode, Status, make_issue, notice
from ....math.exact_linalg import Array, CArray, power2
from ....math.exact_trig import incidence_deg
from ....math.vectors import dot
from ....scene.model import InteractionG, Scene, SurfaceG
from ...gaussian import LocalCurvature, apply_curved_or_flat_interface, apply_flat
from ...interference.coherence import delay_key, polarization_state
from ...materials.coatings import CoatingCoefficients, CoatingEvaluator
from ...materials.library import MaterialLibrary
from ...polarization import apply_interface, apply_thin_transmission, s_axis, to_sp
from ...polarization.interface import interface_amplitudes, interface_fresnel, reflected_candidate
from ...polarization.phases import PhaseValues, mirror_reflection, mirror_transmission, splitter_amplitudes
from ...surfaces import Hits, reflect_dir, refract
from ...surfaces.sag import principal_curvatures
from ..hits import HeldData
from ..held import index_point
from ..operations import PacketOperations, TraceAccounting
from ..packet import _Packet
from ..propagation import grin
from ..records import (
    BLOCKED_BACK,
    COATING_RANGE,
    GRAZING,
    MATERIAL_RANGE,
    MEDIUM_MISMATCH,
    MIRROR_TRANSMISSION_NOT_TRACED,
    REFLECTION_EVENTS,
    SINK_UNTRACED_REFLECTION,
    SINK_UNTRACED_TRANSMISSION,
    ZERO_POWER,
)
from . import crystal as crystal_optics
from . import diffractive as diffractive_optics

if TYPE_CHECKING:
    from .crystal import CrystalInteractions

#: An angle of incidence (deg) below which an undetermined pass's record prints 0 (``coherence.delay_key``, 1e-6 deg): a
#: coating met there treats every polarization state alike, so its record carries none.
NORMAL_INCIDENCE_RECORD_DEG = 5e-7


def chief_plane_normal(surf: SurfaceG, h: Hits) -> Array:
    """The normal the chief ray's angle of incidence is taken on: a plane's, the local one at the chief-ray hit of a sag
    surface, a sphere's cap axis."""
    if h.chief_on_wall:
        return h.normal[0]
    if surf.geometry == "plane":
        return surf.normal
    if surf.geometry == "sag":
        return h.normal[0]
    return surf.cap_axis


def weighs_polarization(inter: InteractionG, chief_aoi_deg: float) -> bool:
    """Whether the share of the power this surface passes depends on the polarization (a polarizer, a splitter's coating,
    a grating's response, a coated reflector; an interface off normal incidence, ``chief_aoi_deg`` from
    ``incidence_deg``)."""
    if inter.kind in ("polarizer", "beam_splitter", "diffraction_grating"):
        return True
    if inter.kind == "mirror":
        return inter.coating is not None
    return inter.kind == "refract" and float(chief_aoi_deg) >= NORMAL_INCIDENCE_RECORD_DEG


def local_curvature(surf: SurfaceG, h: Hits, d_in: Array, convention: str) -> LocalCurvature | None:
    """Principal curvatures of a sag surface at the chief-ray hit, signed for the Gaussian interface step:
    ``convention`` "refract": positive when the centre of curvature lies ahead along the ray; "mirror" (reflection, TIR):
    positive when concave (centre on the incident side). ``None`` for planes and spheres; a planar patch of a facet surface
    that approximates a curved one (``TESSELLATED_FROM_CAD``) has no curvature the Gaussian model can use."""
    if surf.facet is not None and surf.facet.tessellated:
        chord = surf.facet.chord_deviation_mm
        return LocalCurvature(0.0, 0.0, surf.u_axis, surf.v_axis, undefined=(
            ErrorCode.GAUSSIAN_UNDEFINED_AFTER_FACETS,
            f"the beam meets {surf.surface_id}, a flat facet of {surf.facet.mesh_id}, whose facets approximate a curved surface "
            f"(TESSELLATED_FROM_CAD, chord deviation {chord:g} mm): flat facets carry none of its curvature, so behind them the "
            "Gaussian beam metrics are out of model scope (rays and powers are traced on the facets)"),
            undefined_facts=(("facet_surface", surf.facet.mesh_id), ("max_chord_deviation_mm", chord)))
    if surf.geometry != "sag":
        return None
    if surf.linear != 0.0:  # a cone has no curvature the Gaussian model can use (its apex is a point, its sides a cone)
        return LocalCurvature(0.0, 0.0, surf.u_axis, surf.v_axis, undefined=(
            ErrorCode.GAUSSIAN_UNDEFINED_AFTER_AXICON,
            f"the beam meets the axicon (cone) surface {surf.surface_id}: behind it the light forms a Bessel-like zone, not a "
            "Gaussian beam, so its Gaussian beam metrics are out of model scope (rays and powers are traced)"))
    geo = principal_curvatures(surf, h.point[0])
    if geo is None:  # pragma: no cover - a hit always lies inside the profile's domain
        return LocalCurvature(math.inf, math.inf, surf.u_axis, surf.v_axis)
    toward_positive = float(dot(d_in, geo.normal)) > 0.0  # the ray continues toward the surface's +normal side
    sign = 1.0 if toward_positive == (convention == "refract") else -1.0
    return LocalCurvature(sign * geo.k1, sign * geo.k2, geo.dir1, geo.dir2)


def aoi_guard(cfg: NumericalConfig, paths: PacketOperations, accounting: TraceAccounting, pk: _Packet, surf: SurfaceG, aoi: Array) -> str | None:
    """Grazing checks on the angles of incidence ``aoi`` (degrees, ``incidence_deg``). Chief at/above the fail angle terminates;
    pupil rays there are retired."""

    pk.alive = pk.alive & (aoi < cfg.grazing_fail_aoi_deg)
    if aoi[0] >= cfg.grazing_fail_aoi_deg:
        accounting.issue(make_issue(ErrorCode.GRAZING_INCIDENCE, Status.OUT_OF_MODEL_SCOPE,
                               f"beam {pk.path_id} meets {surf.surface_id} at {float(aoi[0]):.6g} deg, beyond the {cfg.grazing_fail_aoi_deg:g} deg "
                               "the interface model evaluates: its light behind the surface is not traced",
                               location=f"surface:{surf.surface_id}", aoi_deg=float(aoi[0]), limit_deg=cfg.grazing_fail_aoi_deg,
                               path_id=pk.path_id))
        paths.end_event(pk, "grazing", float(aoi[0]))
        pk.alive[:] = False
        return GRAZING
    if aoi[0] >= cfg.grazing_warn_aoi_deg:
        accounting.issue(make_issue(ErrorCode.GRAZING_INCIDENCE, Status.WARNING, "grazing incidence: Fresnel and aperture results are sensitive",
                               location=f"surface:{surf.surface_id}", aoi_deg=float(aoi[0]), warn_deg=cfg.grazing_warn_aoi_deg))
    return None


#: What to do about a medium mismatch: at the first surface light meets from its source, and behind another.
START_MEDIUM_ACTION = ("state the medium the source lies in (medium of the source: the material_id of the element around it, or air)")
MEDIA_ACTION = "fix the media on the two sides of the surfaces (overlapping or missing solids)"


def side(pk: _Packet, surf: SurfaceG, h: Hits) -> tuple[bool, NDArray[np.bool_]]:
    """(chief arrives from positive side, per-ray mask of rays on the same side as the chief)."""
    dn = dot(pk.d, h.normal)
    from_pos = bool(dn[0] < 0.0)
    return from_pos, (dn < 0.0) == from_pos


def hold_coating(accounting: TraceAccounting, pk: _Packet, surf: SurfaceG, values: CoatingCoefficients,
                 *, mirror_side: str | None) -> None:
    """The chief ray met ``surf``'s coating outside its data and goes on with the values held at the nearest stated point
    (``_live_coating``): the surface joins the packet's ``power_scope`` and ``held``, once, with a notice that names the
    path, the wavelength and angle asked for, the data's range and the point the values were read at."""
    point = values.held
    if point is None or any(item.surface_id == surf.surface_id and item.code == ErrorCode.COATING_OUT_OF_RANGE.value
                            and item.mirror_incidence_side == mirror_side for item in pk.held):
        return
    parameters = []
    if point.wavelength_nm != point.asked_wavelength_nm:
        parameters.append(("wavelength_nm", "nm", point.asked_wavelength_nm, point.wavelength_nm, *point.valid_wavelength_nm))
    if point.aoi_deg != point.asked_aoi_deg:
        parameters.append(("aoi_deg", "deg", point.asked_aoi_deg, point.aoi_deg, *point.valid_aoi_deg))
    pk.held = (*pk.held, HeldData(surf.surface_id, ErrorCode.COATING_OUT_OF_RANGE.value, tuple(parameters), mirror_side))
    if surf.surface_id not in pk.power_scope:
        pk.power_scope = (*pk.power_scope, surf.surface_id)
    asked = " and ".join(f"{value:.6g} {unit}" for _name, unit, value, *_rest in parameters)
    read_at = " and ".join(f"{value:.6g} {unit}" for _name, unit, _asked, value, *_rest in parameters)
    accounting.issue(notice(
        ErrorCode.COATING_OUT_OF_RANGE,
        f"the coating's data do not cover {asked}: the beam goes on with the coating's values at {read_at}, and its power "
        "behind this surface is an estimate that names the surface",
        location=f"surface:{surf.surface_id}", path_id=pk.path_id, wavelength_nm=point.asked_wavelength_nm,
        aoi_deg=point.asked_aoi_deg, valid_wavelength_nm=list(point.valid_wavelength_nm), valid_aoi_deg=list(point.valid_aoi_deg),
        held_wavelength_nm=point.wavelength_nm, held_aoi_deg=point.aoi_deg,
        **({"mirror_incidence_side": mirror_side} if mirror_side else {}),
        suggested_action="Supply coating data covering the incident wavelength and angle."))


def delay_stated(inter: InteractionG, which: str) -> bool:
    """Whether the group delay of the interaction's ``which`` pass ("reflection" / "transmission") is stated: a bare
    interface or an uncoated mirror, or stated constant phases (``optics/interference/coherence.py``)."""
    if inter.kind in ("refract", "mirror") and inter.coating is None:
        return True
    if inter.kind not in ("refract", "mirror", "beam_splitter") or inter.phases is None:
        return False
    model = inter.phases.model
    if model.wavelength_nm is not None:
        return False
    return model.states_reflection if which == "reflection" else model.states_transmission


def delay(pk: _Packet, surf: SurfaceG, event: str, aoi_deg: float, from_positive: bool,
           at: tuple[float, float] | None = None, state: str | None = None, inter: InteractionG | None = None) -> str:
    """The record of a pass of ``pk`` whose group delay the model does not state (``delay_key``); ``state``: the
    packet's polarization state there where that delay may depend on it (``sp_state``, ``axis_state``); ``inter``:
    the coated interface of a coating pass, whose group-delay bound the record then carries (none beyond the critical
    angle, where the coating's data do not hold)."""
    bound, stated = None, False
    if inter is not None and inter.coating is not None and event != "coated_tir":
        bound = inter.coating.group_delay_bound_fs
        # (a stated phase table gives the phase at the line, not its derivative: the record says so)
        model = inter.phases.model if inter.phases is not None and inter.phases.covers(pk.wavelength_nm) else None
        if model is not None:
            stated = model.states_reflection if event in REFLECTION_EVENTS else model.states_transmission
    return delay_key(surf.surface_id, event, from_positive, aoi_deg, at, state, bound, stated)


def sp_state(pk: _Packet, s: Array, aoi_deg: float) -> str | None:
    """The chief ray's polarization state as it meets a coating, in the s / p axes of its plane of incidence
    (``coherence.polarization_state``): a coating's s and p delays may differ. ``None`` at normal incidence (to the
    record's 1e-6 deg), where a coating treats every state alike."""
    if not aoi_deg >= NORMAL_INCIDENCE_RECORD_DEG:
        return None
    j_s, j_p = to_sp(pk.jones[:1], pk.e1[:1], pk.e2[:1], s[:1], pk.d[:1])
    return polarization_state(complex(j_s[0]), complex(j_p[0]))


def axis_state(pk: _Packet, a1: Array, a2: Array) -> str:
    """The chief ray's polarization state as it meets a retarder or polarizer, along its axis ``a`` and ``b = d x a``
    (``optics/polarization``: ``retarder``, ``polarizer``)."""
    j0, j1 = complex(pk.jones[0, 0]), complex(pk.jones[0, 1])
    x1, x2 = float(a1[0]), float(a2[0])
    return polarization_state(x1 * j0 + x2 * j1, -x2 * j0 + x1 * j1)


def stated_phases(accounting: TraceAccounting, pk: _Packet, surf: SurfaceG, inter: InteractionG) -> PhaseValues | None:
    """The interface's stated phases at the packet's wavelength (``None`` when it states none). A phase table that does
    not cover the wavelength states no phase there: the interface's own phases apply, as for a coating without stated
    phases, the pass is recorded as one whose phase is not stated (``delay``), and the ``COATING_OUT_OF_RANGE`` issue
    names the path."""
    if inter.phases is None:
        return None
    location = f"surface:{surf.surface_id}"
    values, issue = inter.phases.at(pk.wavelength_nm, location=location)
    if issue is not None:
        accounting.issue(issue.model_copy(update={"numerical_context": {**issue.numerical_context, "path_id": pk.path_id}}))
    return values


def back_transmittance(cfg: NumericalConfig, pk: _Packet, surf: SurfaceG, h: Hits, inter: InteractionG) -> tuple[float, float] | None:
    """``(T, AOI deg)`` of a mirror's coating for the chief ray meeting its back, where its published data give a transmittance above
    zero at that wavelength and angle (the larger of T_s and T_p); ``None`` for an opaque mirror, an uncoated (ideal) one or an
    angle or wavelength outside its data."""

    if inter.coating is None:
        return None
    _d, _n, cos_i = reflect_dir(pk.d[:1], h.normal[:1], cfg.zero_vector_tol)
    aoi = incidence_deg(cos_i, pk.d[:1], h.normal[:1])
    if not bool(inter.coating.in_range(pk.wavelength_nm, aoi)[0]):
        return None
    values = inter.coating.coefficients(pk.wavelength_nm, aoi, location=f"surface:{surf.surface_id}")
    t = max(float(values.ts[0]), float(values.tp[0]))
    return (t, float(aoi[0])) if t > 0.0 else None


@dataclass(eq=False)
class Interfaces:
    """Isotropic refraction, mirror and splitter branches, coating data and interface polarization."""

    scene: Scene
    library: MaterialLibrary
    cfg: NumericalConfig
    bounding: bool
    paths: PacketOperations
    accounting: TraceAccounting
    hold_coating_data: bool
    keep_faint: bool
    crystal: CrystalInteractions

    def live_coating(self, pk: _Packet, surf: SurfaceG, coating: CoatingEvaluator, aoi_deg: Array,
                     *, mirror_side: str | None = None) -> CoatingCoefficients | None:
        """Coating coefficients of the rays this packet still follows.

        Only live rays are judged: a retired pupil ray's row holds whatever its last (possibly missed) intersection left, so
        it is evaluated at the chief ray's AOI instead.

        * a live pupil ray outside the coating's angle range while the chief ray is inside it goes on with the coefficient
          held at the range's edge (``CoatingEvaluator.coefficients_held``; one ``COATING_OUT_OF_RANGE`` warning per
          surface with the count). The beam's power is its chief ray's, so no power uses a held value; a beam on the
          geometric pupil-sample basis (no valid Gaussian state), whose power is its samples' share, and a probe retire such
          rays;
        * a chief ray outside the range goes on with the coating's values at the nearest stated wavelength and angle
          (``CoatingCoefficients.held``): where the light goes does not depend on them, its power does, so the surface
          joins ``power_scope`` and ``held`` (every power behind it is an estimate that names the surface and the data's
          range) and a ``COATING_OUT_OF_RANGE`` notice is recorded. A trace that keeps no such mark per ray
          (``hold_coating_data`` false) ends the path there instead (``None``: the issue is
          recorded and every ray retired).

        ``aoi_deg``: the rays' angles of incidence from ``incidence_deg`` (``+ - x /`` and sqrt only: the same table value in every
        runtime).
        """
        location = f"surface:{surf.surface_id}"
        aoi = np.where(pk.alive, aoi_deg, aoi_deg[0])
        ok = coating.in_range(pk.wavelength_nm, aoi)
        if not bool(ok[0]):
            if not self.hold_coating_data:
                chief = coating.coefficients(pk.wavelength_nm, aoi[:1], location=location)
                if chief.issue is not None:
                    issue = chief.issue
                    if mirror_side is not None:
                        context = {**issue.numerical_context, "mirror_incidence_side": mirror_side}
                        issue = issue.model_copy(update={"numerical_context": context})
                    self.accounting.issue(issue)
                pk.alive[:] = False
                return None
            values = coating.coefficients(pk.wavelength_nm, aoi, location=location)
            hold_coating(self.accounting, pk, surf, values, mirror_side=mirror_side)
            return values
        outside = pk.alive & ~ok
        if not bool(outside.any()):
            return coating.coefficients(pk.wavelength_nm, aoi, location=location)
        if not pk.gstate.valid or self.bounding:
            pk.alive = pk.alive & ok
            return coating.coefficients(pk.wavelength_nm, np.where(pk.alive, aoi, aoi[0]), location=location)
        lo, hi = coating.aoi_range()
        self.accounting.issue(make_issue(
            ErrorCode.COATING_OUT_OF_RANGE, Status.WARNING,
            f"{int(outside.sum())} pupil rays meet {surf.surface_id} outside the coating's angles {lo:g}-{hi:g} deg; they go on "
            "with the coefficient at the nearest stated angle", location=location, path_id=pk.path_id, wavelength_nm=pk.wavelength_nm,
            pupil_rays_held=int(outside.sum()), aoi_max_deg=float(np.max(aoi[outside])), aoi_min_deg=float(np.min(aoi[outside])),
            valid_aoi_deg=[lo, hi], valid_wavelength_nm=list(coating.wavelength_range()),
            suggested_action="Supply coating data covering the angles of incidence."))
        return coating.coefficients_held(pk.wavelength_nm, aoi, location=location)

    def pass_not_computed(self, pk: _Packet, surf: SurfaceG, event: str, aoi_deg: float, detail: str) -> None:
        """A thin element (retarder, Faraday rotator, attenuator) whose response at the packet's line the model does not
        state: it does not deflect the light, which passes straight on with a power and polarization that are not computed
        (``_power_not_computed``, at most what arrived), and the pass's group delay is recorded as not stated. The caller
        has recorded the issue."""
        self.accounting.power_not_computed(pk, surf, detail)
        pk.gstate = apply_flat(pk.gstate, pk.d[0], pk.d[0], self.cfg)
        self.paths.end_event(pk, event, aoi_deg)
        pk.lineage.append(f"{surf.surface_id}:{event}")
        pk.delays = (*pk.delays, delay(pk, surf, event, aoi_deg, float(dot(pk.d[0], surf.normal)) < 0.0))

    def refract(self, pk: _Packet, surf: SurfaceG, h: Hits, inter: InteractionG) -> str | None:
        cfg = self.cfg
        from_pos, same_side = side(pk, surf, h)
        pk.alive = pk.alive & same_side
        med_from, med_to = (surf.medium_pos, surf.medium_neg) if from_pos else (surf.medium_neg, surf.medium_pos)
        if pk.medium != med_from:
            self.accounting.issue(make_issue(ErrorCode.MEDIUM_MISMATCH, Status.FAIL,
                                   f"ray is in medium {pk.medium!r} but the surface expects {med_from!r} on this side",
                                   location=f"surface:{surf.surface_id}", path_ids=[pk.path_id], tracked_medium=pk.medium, expected_medium=med_from,
                                   suggested_action=MEDIA_ACTION if any(not step.startswith("observation/") for step in pk.lineage) else START_MEDIUM_ACTION))
            self.paths.end_event(pk, "medium_mismatch")
            pk.alive[:] = False
            return MEDIUM_MISMATCH
        if pk.crystal is not None or crystal_optics.crystal_face(self.scene, surf):
            return self.crystal.cross_face(pk, surf, h, inter, from_pos, med_to)
        n1 = pk.n
        evaluator = self.library.evaluator(med_to)
        wave = index_point(pk, evaluator, surf.surface_id, self.accounting.issue)
        n2, issue = evaluator.index(wave, location=f"surface:{surf.surface_id}")
        if issue is not None or n2 is None:
            if issue is not None:
                self.accounting.issue(issue)
            pk.alive[:] = False
            return MATERIAL_RANGE
        # (a gradient-index medium on a side: each ray's index where it meets the face; n1c / n2c: the chief ray's)
        n1 = grin.gradient_rays(self.scene, self.library, med_from, pk, h.point, n1)
        n2 = grin.gradient_rays(self.scene, self.library, med_to, pk, h.point, n2)
        n1c, n2c = (float(n1[0]) if np.ndim(n1) else n1), (float(n2[0]) if np.ndim(n2) else n2)
        res = refract(pk.d, h.normal, n1, n2, cfg.zero_vector_tol)
        aoi_deg = incidence_deg(res.cos_i, pk.d, h.normal)
        term = aoi_guard(self.cfg, self.paths, self.accounting, pk, surf, aoi_deg)
        if term:
            return term
        pk.alive = pk.alive & (res.tir == bool(res.tir[0]))
        chief_tir = bool(res.tir[0])
        if chief_tir and inter.diffractive is not None:  # (the light a diffractive face reflects is diffracted too)
            return diffractive_optics.not_propagating(self, pk, surf, inter.diffractive, float(aoi_deg[0]), "is met beyond the critical angle")
        if abs(float(res.critical_margin[0])) < cfg.tir_warn_margin * 1.0 and n1c > n2c:
            self.accounting.issue(make_issue(ErrorCode.TIR_BOUNDARY, Status.WARNING, "incidence is within the TIR warning margin of the critical angle",
                                   location=f"surface:{surf.surface_id}", critical_margin=float(res.critical_margin[0])))
        fr = interface_fresnel(n1, n2, res)
        cc = ph = None
        if inter.coating is not None and not chief_tir:
            cc = self.accounting.live_coating(pk, surf, inter.coating, aoi_deg)
            if cc is None:
                return COATING_RANGE
            ph = stated_phases(self.accounting, pk, surf, inter)
        tau_s, tau_p, r_s, r_p = interface_amplitudes(fr, None if cc is None else (cc.rs, cc.rp, cc.ts, cc.tp), ph)
        if cc is not None:
            crystal_optics.twins_polarized(self.bounding, self.accounting, pk, surf, max(abs(float(cc.rs[0]) - float(cc.rp[0])), abs(float(cc.ts[0]) - float(cc.tp[0]))),
                                  "a coated interface")
        elif not chief_tir:
            crystal_optics.twins_polarized(self.bounding, self.accounting, pk, surf, max(abs(float(fr.R_s[0]) - float(fr.R_p[0])), abs(float(fr.T_s[0]) - float(fr.T_p[0]))),
                                  "an interface met at an angle")
        s = s_axis(pk.d, res.n_oriented, pk.e1, cfg.zero_vector_tol)
        # (the polarization state the coating meets, where its delay is not stated: s and p may be delayed differently)
        state = sp_state(pk, s, float(aoi_deg[0])) if inter.coating is not None else None
        radius_signed: float | None = None
        if surf.geometry == "sphere":
            ahead = float(dot((surf.center - h.point[0]), pk.d[0])) > 0.0
            radius_signed = surf.radius if ahead else -surf.radius
        d_in = pk.d.copy()
        curv_refract = local_curvature(surf, h, d_in[0], "refract")
        curv_reflect = local_curvature(surf, h, d_in[0], "mirror")
        # Fresnel reflection branch (optional)
        child_state: tuple[Array, CArray, Array, Array] | None = None
        if inter.trace_reflection and not chief_tir and inter.diffractive is None:
            child_state = reflected_candidate(d_in, h.normal, pk.jones, pk.e1, pk.e2, s, r_s, r_p, cfg.zero_vector_tol)
        if chief_tir:
            coef_s, coef_p = r_s, r_p
        else:
            coef_s, coef_p = tau_s, tau_p
        j_new, e1_new, e2_new = apply_interface(pk.jones, pk.e1, pk.e2, d_in, s, coef_s, coef_p, res.d_out)
        if not chief_tir:
            # the power the interface reflects (traced as a child path below, or recorded as not followed)
            d_ref0, j_ref0, e1_ref0, e2_ref0 = reflected_candidate(
                d_in[:1], h.normal[:1], pk.jones[:1], pk.e1[:1], pk.e2[:1], s[:1], r_s[:1], r_p[:1], cfg.zero_vector_tol,
            )
            reflected_power = pk.power0_W * power2(j_ref0[0])
            if child_state is None and inter.diffractive is None:  # (a diffractive face: ``follow_order`` books it)
                self.accounting.losses[SINK_UNTRACED_REFLECTION] = reflected_power
                self.accounting.detail = "interface reflection (not followed)"
                if self.keep_faint or not self.accounting.negligible(pk, reflected_power):  # (where it goes decides whether a dark plane is dark)
                    conc = None if radius_signed is None else (-abs(radius_signed) if radius_signed > 0 else abs(radius_signed))
                    g_ref = apply_curved_or_flat_interface(
                        pk.gstate, kind="mirror", d_in=d_in[0], d_out=d_ref0[0], n_or=res.n_oriented[0], cos_i=float(res.cos_i[0]),
                        n1=n1c, n2=n1c, cos_t=float(res.cos_i[0]), tir=False, radius_signed_mm=conc, cfg=cfg, curvature=curv_reflect)

                    def reflected_rays(d_in: Array = d_in, s: Array = s, r_s: CArray = r_s, r_p: CArray = r_p,
                                       jones: CArray = pk.jones, e1: Array = pk.e1, e2: Array = pk.e2) -> tuple[Array, Array, Array, CArray]:
                        d_all, j_all, e1_all, e2_all = reflected_candidate(
                            d_in, h.normal, jones, e1, e2, s, r_s, r_p, cfg.zero_vector_tol,
                        )
                        return d_all, e1_all, e2_all, j_all

                    self.accounting.branch(pk, SINK_UNTRACED_REFLECTION, surf, d_ref0[0], g_ref, reflected_power,
                                 jones=j_ref0[0], e1=e1_ref0[0], e2=e2_ref0[0], rays=reflected_rays,
                                 delay=None if delay_stated(inter, "reflection") else
                                 delay(pk, surf, "coating_reflection", float(aoi_deg[0]), from_pos, state=state,
                                             inter=inter))
                else:
                    self.accounting.leave_out(pk, reflected_power)
        if child_state is not None:
            # the reflected branch of a transmitting interface: bare Fresnel, or the published coating's reflectance
            branch_event = "fresnel_reflection" if inter.coating is None else "coating_reflection"
            child = self.paths.spawn(pk, surf, branch_event, reflected_power)
            if child is None:
                self.accounting.children_W += reflected_power
            else:
                c_d, c_j, c_e1, c_e2 = child_state
                child.d, child.jones, child.e1, child.e2 = c_d, c_j, c_e1, c_e2
                conc = None
                if radius_signed is not None:
                    conc = -abs(radius_signed) if radius_signed > 0 else abs(radius_signed)  # convex from the incident side if centre is ahead
                child.gstate = apply_curved_or_flat_interface(
                    pk.gstate, kind="mirror", d_in=d_in[0], d_out=c_d[0], n_or=res.n_oriented[0], cos_i=float(res.cos_i[0]),
                    n1=n1c, n2=n1c, cos_t=float(res.cos_i[0]), tir=False, radius_signed_mm=conc, cfg=cfg, curvature=curv_reflect)
                child.lineage.append(f"{surf.surface_id}:{branch_event}")
                if not delay_stated(inter, "reflection"):
                    child.delays = (*child.delays, delay(pk, surf, branch_event, float(aoi_deg[0]), from_pos, state=state,
                                                               inter=inter))
                if self.paths.recorder is not None:
                    self.paths.recorder.branch_spawned(pk, child)
                child.alive = child.alive.copy()
                self.accounting.children_W += child.chief_power()
                if not self.accounting.spent(child):
                    self.paths.enqueue(child)
                else:
                    self.paths.finish(child, ZERO_POWER, surf.surface_id)
        cos_t0 = math.sqrt(max(0.0, 1.0 - float(res.sin_t_sq[0])))
        if chief_tir:
            conc = None if radius_signed is None else (-abs(radius_signed) if radius_signed > 0 else abs(radius_signed))
            pk.gstate = apply_curved_or_flat_interface(pk.gstate, kind="mirror", d_in=d_in[0], d_out=res.d_out[0],
                                                       n_or=res.n_oriented[0], cos_i=float(res.cos_i[0]), n1=n1c, n2=n1c,
                                                       cos_t=float(res.cos_i[0]), tir=True, radius_signed_mm=conc, cfg=cfg,
                                                       curvature=curv_reflect)
            event = "tir"
            if inter.coating is not None and not delay_stated(inter, "reflection"):
                # (a coated face beyond the critical angle: the coating's total reflection has a delay the design does not
                # state -- not the bare interface's)
                pk.delays = (*pk.delays, delay(pk, surf, "coated_tir", float(aoi_deg[0]), from_pos, state=state))
        else:
            pk.gstate = apply_curved_or_flat_interface(pk.gstate, kind="refract", d_in=d_in[0], d_out=res.d_out[0],
                                                       n_or=res.n_oriented[0], cos_i=float(res.cos_i[0]), n1=n1c, n2=n2c,
                                                       cos_t=cos_t0, tir=False, radius_signed_mm=radius_signed, cfg=cfg,
                                                       curvature=curv_refract)
            pk.medium, pk.n = med_to, n2c
            event = "refract"
            if not delay_stated(inter, "transmission"):
                pk.delays = (*pk.delays, delay(pk, surf, event, float(aoi_deg[0]), from_pos, state=state, inter=inter))
        self.accounting.report_gaussian_state(pk, surf)
        incident_power = pk.chief_power()
        pk.jones, pk.e1, pk.e2, pk.d = j_new, e1_new, e2_new, np.where(pk.alive[:, None], res.d_out, pk.d)
        if inter.diffractive is not None:
            term = diffractive_optics.follow_order(self, pk, surf, h, inter.diffractive, incident_W=incident_power, reflected_W=reflected_power,
                                                   media=(med_from, med_to), aoi_deg=float(aoi_deg[0]))
            if term is not None:
                return term
            pk.delays = (*pk.delays, delay(pk, surf, "diffract", float(aoi_deg[0]), from_pos, at=(float(h.u[0]), float(h.v[0]))))
        self.paths.end_event(pk, event, float(aoi_deg[0]))
        pk.lineage.append(f"{surf.surface_id}:{event}")
        if self.accounting.spent(pk):
            return ZERO_POWER
        return None

    def mirror(self, pk: _Packet, surf: SurfaceG, h: Hits, inter: InteractionG) -> str | None:
        cfg = self.cfg
        from_pos, same_side = side(pk, surf, h)
        allowed = inter.reflective_side == "both" or (inter.reflective_side == "positive") == from_pos
        if not allowed:
            transmitted = back_transmittance(self.cfg, pk, surf, h, inter)
            if transmitted is not None:
                t, aoi = transmitted
                self.accounting.issue(make_issue(ErrorCode.OUT_OF_MODEL_SCOPE, Status.OUT_OF_MODEL_SCOPE,
                                       f"The beam ends at the back of a mirror with coating transmittance {t:.6g} at {aoi:.6g} deg.",
                                       location=f"surface:{surf.surface_id}", cause=MIRROR_TRANSMISSION_NOT_TRACED,
                                       reflective_side=inter.reflective_side, transmittance=t, aoi_deg=aoi, path_id=pk.path_id,
                                       suggested_action="Use os-optics project cavity with --inject-power-w or --inject-source to analyse injected light."))
            else:
                self.accounting.issue(make_issue(ErrorCode.BLOCKED_BY_BACK_SIDE, Status.WARNING,
                                       "the beam hits the non-reflective side of a mirror and is blocked",
                                       location=f"surface:{surf.surface_id}", path_id=pk.path_id, reflective_side=inter.reflective_side,
                                       suggested_action="Compare reflective_side with the incident direction in the ray data."))
            self.paths.end_event(pk, "blocked_back_side")
            pk.alive[:] = False
            return BLOCKED_BACK
        pk.alive = pk.alive & same_side
        d_out, n_or, cos_i = reflect_dir(pk.d, h.normal, cfg.zero_vector_tol)
        aoi_deg = incidence_deg(cos_i, pk.d, h.normal)
        term = aoi_guard(self.cfg, self.paths, self.accounting, pk, surf, aoi_deg)
        if term:
            return term
        if inter.coating is not None:
            mirror_side = None if surf.interaction.negative_response is None else ("positive" if from_pos else "negative")
            cc = self.accounting.live_coating(pk, surf, inter.coating, aoi_deg, mirror_side=mirror_side)
            if cc is None:
                return COATING_RANGE
            rs, rp = np.sqrt(cc.rs), np.sqrt(cc.rp)
            crystal_optics.twins_polarized(self.bounding, self.accounting, pk, surf, max(abs(float(cc.rs[0]) - float(cc.rp[0])), abs(float(cc.ts[0]) - float(cc.tp[0]))),
                                  "a coated mirror")
        else:
            rs = rp = np.ones(pk.o.shape[0])
        ph = stated_phases(self.accounting, pk, surf, inter)
        coef_s, coef_p = mirror_reflection(rs, rp, inter.phase_s, inter.phase_p, ph)
        s = s_axis(pk.d, n_or, pk.e1, cfg.zero_vector_tol)
        state = sp_state(pk, s, float(aoi_deg[0])) if inter.coating is not None else None
        if inter.coating is not None:
            t_s0, t_p0 = mirror_transmission(np.sqrt(cc.ts[:1]), np.sqrt(cc.tp[:1]), ph)
            j_t0 = apply_thin_transmission(pk.jones[:1], pk.e1[:1], pk.e2[:1], pk.d[:1], s[:1], t_s0, t_p0)
            self.accounting.losses[SINK_UNTRACED_TRANSMISSION] = pk.power0_W * power2(j_t0[0])

            def transmitted_rays(s: Array = s, ts: Array = cc.ts, tp: Array = cc.tp, jones: CArray = pk.jones, e1: Array = pk.e1,
                                 e2: Array = pk.e2, d: Array = pk.d) -> tuple[Array, Array, Array, CArray]:
                t_s, t_p = mirror_transmission(np.sqrt(ts), np.sqrt(tp), ph)
                return d, e1, e2, apply_thin_transmission(jones, e1, e2, d, s, t_s, t_p)

            # the coating's transmission goes on through the reflector (as thin, like a splitter's transmitted beam)
            self.accounting.branch(pk, SINK_UNTRACED_TRANSMISSION, surf, pk.d[0], pk.gstate, self.accounting.losses[SINK_UNTRACED_TRANSMISSION],
                         jones=j_t0[0], e1=pk.e1[0], e2=pk.e2[0], rays=transmitted_rays,
                         delay=None if delay_stated(inter, "transmission") else
                         delay(pk, surf, "coating_transmission", float(aoi_deg[0]), from_pos, state=state,
                                     inter=inter))
        j_new, e1_new, e2_new = apply_interface(pk.jones, pk.e1, pk.e2, pk.d, s, coef_s, coef_p, d_out)
        conc: float | None = None
        if surf.geometry == "sphere":
            ahead = float(dot((surf.center - h.point[0]), pk.d[0])) > 0.0  # centre beyond the surface: convex toward the beam
            conc = -surf.radius if ahead else surf.radius
        pk.gstate = apply_curved_or_flat_interface(pk.gstate, kind="mirror", d_in=pk.d[0], d_out=d_out[0], n_or=n_or[0],
                                                   cos_i=float(cos_i[0]), n1=pk.n, n2=pk.n, cos_t=float(cos_i[0]), tir=False,
                                                   radius_signed_mm=conc, cfg=cfg,
                                                   curvature=local_curvature(surf, h, pk.d[0], "mirror"))
        self.accounting.report_gaussian_state(pk, surf)
        pk.jones, pk.e1, pk.e2, pk.d = j_new, e1_new, e2_new, np.where(pk.alive[:, None], d_out, pk.d)
        self.paths.end_event(pk, "reflect", float(aoi_deg[0]))
        pk.lineage.append(f"{surf.surface_id}:reflect")
        if not delay_stated(inter, "reflection"):
            pk.delays = (*pk.delays, delay(pk, surf, "reflect", float(aoi_deg[0]), from_pos, state=state, inter=inter))
        if self.accounting.spent(pk):
            return ZERO_POWER
        return None

    def split(self, pk: _Packet, surf: SurfaceG, h: Hits, inter: InteractionG) -> str | None:
        cfg = self.cfg
        assert inter.coating is not None
        from_pos, same_side = side(pk, surf, h)
        pk.alive = pk.alive & same_side
        d_ref, n_or, cos_i = reflect_dir(pk.d, h.normal, cfg.zero_vector_tol)
        aoi_deg = incidence_deg(cos_i, pk.d, h.normal)
        term = aoi_guard(self.cfg, self.paths, self.accounting, pk, surf, aoi_deg)
        if term:
            return term
        cc = self.accounting.live_coating(pk, surf, inter.coating, aoi_deg)
        if cc is None:
            return COATING_RANGE
        ph = stated_phases(self.accounting, pk, surf, inter)
        s = s_axis(pk.d, n_or, pk.e1, cfg.zero_vector_tol)
        state = sp_state(pk, s, float(aoi_deg[0]))
        # A physical reflection: in the (s, d_out x s) triad r_p = -r_s (the ideal metal mirror's (pi, 0) and Fresnel at normal
        # incidence), so the splitter reflects like a mirror (no hidden half-wave plate). For a non-polarizing coating
        # (R_s = R_p, T_s = T_p) the result then never depends on the arbitrary s axis (e1) at normal incidence; a polarizing
        # coating (R_s != R_p or T_s != T_p) there still does: which field component it treats as s is that internal axis
        # (the network export refuses it, POLARIZING_NORMAL_INCIDENCE). reflection_phase is the phase of r_s relative to t; the
        # 2 x 2 splitter stays unitary for each polarization (t r* + r t* = 0 for r = +-i sqrt(R)) on both sides.
        # stated phases, when given, replace these in the same (s, d_out x s) triad
        t_s, t_p, r_s, r_p = splitter_amplitudes(cc.rs, cc.rp, cc.ts, cc.tp, inter.reflection_phase, inter.transmission_phase, ph)
        crystal_optics.twins_polarized(self.bounding, self.accounting, pk, surf, max(abs(float(cc.rs[0]) - float(cc.rp[0])), abs(float(cc.ts[0]) - float(cc.tp[0]))),
                              "a beam splitter")
        d_in = pk.d.copy()
        # reflected branch
        j_ref, e1_ref, e2_ref = apply_interface(pk.jones, pk.e1, pk.e2, d_in, s, r_s, r_p, d_ref)
        reflected_power = pk.power0_W * power2(j_ref[0])
        self.accounting.children_W += reflected_power
        child = self.paths.spawn(pk, surf, "beam_splitter_reflection", reflected_power)
        if child is not None:
            child.d, child.jones, child.e1, child.e2 = d_ref, j_ref, e1_ref, e2_ref
            child.gstate = apply_curved_or_flat_interface(
                pk.gstate, kind="mirror", d_in=d_in[0], d_out=d_ref[0], n_or=n_or[0], cos_i=float(cos_i[0]), n1=pk.n, n2=pk.n,
                cos_t=float(cos_i[0]), tir=False, radius_signed_mm=None, cfg=cfg,
                curvature=local_curvature(surf, h, d_in[0], "mirror"))
            child.lineage.append(f"{surf.surface_id}:split_reflect")
            if not delay_stated(inter, "reflection"):
                child.delays = (*child.delays, delay(pk, surf, "split_reflect", float(aoi_deg[0]), from_pos, state=state,
                                                           inter=inter))
            if self.paths.recorder is not None:
                self.paths.recorder.branch_spawned(pk, child)
            if not self.accounting.spent(child):
                self.paths.enqueue(child)
            else:
                self.paths.finish(child, ZERO_POWER, surf.surface_id)
        # transmitted branch continues in this packet
        pk.jones = apply_thin_transmission(pk.jones, pk.e1, pk.e2, d_in, s, t_s, t_p)
        pk.gstate = apply_flat(pk.gstate, d_in[0], d_in[0], cfg)
        self.accounting.report_gaussian_state(pk, surf)
        self.paths.end_event(pk, "split_transmit", float(aoi_deg[0]))
        pk.lineage.append(f"{surf.surface_id}:split_transmit")
        if not delay_stated(inter, "transmission"):
            pk.delays = (*pk.delays, delay(pk, surf, "split_transmit", float(aoi_deg[0]), from_pos, state=state,
                                                 inter=inter))
        return ZERO_POWER if self.accounting.spent(pk) else None
