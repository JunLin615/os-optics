"""Match uniaxial crystal eigenwaves and transport their polarization across a crystal face."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from ....config import NumericalConfig
from ....errors import ErrorCode, Status, ValidationIssue, make_issue
from ....math.exact_linalg import CArray, cmul, power2
from ....math.exact_trig import incidence_deg
from ....math.vectors import dot
from ....scene.model import InteractionG, Scene, SurfaceG
from ...gaussian import GState, apply_grating
from ...materials.coatings import CoatingCoefficients
from ...materials.library import MaterialLibrary
from ...polarization import field_3d, fresnel, s_axis, uniaxial
from ...polarization.phases import PhaseValues, coated_interface
from ...polarization.uniaxial import Crystal, Waves
from ...surfaces import Hits
from ..operations import PacketOperations, TraceAccounting
from ..packet import _CrystalLeg, _Packet
from ..records import (
    COATING_RANGE,
    MATERIAL_RANGE,
    SINK_BULK_LOSS_UNKNOWN,
    SINK_UNTRACED_REFLECTION,
    ZERO_POWER,
)
from . import interfaces, second_harmonic

if TYPE_CHECKING:
    from .second_harmonic import SecondHarmonic

def crystal_face(scene: Scene, surf: SurfaceG) -> bool:
    """Whether a uniaxial crystal lies on a side of ``surf`` (``scene/lower.py`` checked it is a refracting plane)."""
    return surf.medium_pos in scene.optic_axes or surf.medium_neg in scene.optic_axes


def crystal_at(scene: Scene, library: MaterialLibrary, crystals: dict[tuple[str, float], Crystal], medium: str, wavelength_nm: float, location: str) -> tuple[Crystal | None, ValidationIssue | None]:
    """The uniaxial crystal ``medium`` at a vacuum wavelength: both indices (outside their band: the material issue), its optic
    axis in the scene frame and both indices' group index and dispersion."""
    key = (medium, wavelength_nm)
    if key in crystals:
        return crystals[key], None
    laws = library.uniaxial(medium)
    assert laws is not None
    n_o, issue = laws.ordinary_index.index(wavelength_nm, location=location)
    if issue is not None or n_o is None:
        return None, issue
    n_e, issue = laws.extraordinary_index.index(wavelength_nm, location=location)
    if issue is not None or n_e is None:
        return None, issue
    crystal = Crystal(n_o, n_e, scene.optic_axes[medium], library.crystal_group(laws, False, wavelength_nm),
                      library.crystal_group(laws, True, wavelength_nm), wavelength_nm)
    crystals[key] = crystal
    return crystal, None


def crystal_meets(paths: PacketOperations, accounting: TraceAccounting, pk: _Packet, surf: SurfaceG, inter: InteractionG) -> str:
    """Light inside a crystal meets a surface that is not one of its refracting faces (an element placed inside the
    crystal's volume): outside the model, the path ends there."""
    accounting.issue(make_issue(ErrorCode.BIREFRINGENT_MEDIUM_UNSUPPORTED, Status.OUT_OF_MODEL_SCOPE,
                           f"light travelling in the uniaxial crystal {pk.medium} meets {surf.surface_id} ({inter.kind}) inside "
                           "it: only the crystal's own refracting faces are traced in a crystal, so the light stops there",
                           location=f"surface:{surf.surface_id}", path_id=pk.path_id, material=pk.medium,
                           interaction=inter.kind, suggested_action="place elements outside the crystal's volume"))
    paths.end_event(pk, "birefringent_unsupported")
    pk.alive[:] = False
    return ErrorCode.BIREFRINGENT_MEDIUM_UNSUPPORTED.value


def crystal_event(event: str, waves: Waves) -> str:
    """A lineage event, marked with the crystal wave the light leaves as (``event_o`` / ``event_e``; the one wave along the
    optic axis is ordinary)."""
    return event if waves.mode is None else f"{event}_{uniaxial.ORDINARY if waves.mode == uniaxial.AXIAL else waves.mode}"


def crystal_gaussian(cfg: NumericalConfig, pk: _Packet, surf: SurfaceG, waves: Waves, crystal: Crystal | None, n_iso: float | None,
                      error_mm: float) -> tuple[GState, float]:
    """The Gaussian state of the beam leaving a crystal face as ``waves`` (``optics/polarization/uniaxial.py``): the
    footprint maps from the plane across the incident ray onto the face and across the outgoing ray (a twisted
    astigmatic map is outside the x/y-independent model), and the beam diffracts with the outgoing wave's index. Returns
    the state and its index's error per mm of reduced path; ``error_mm`` (the reduced q error the crystal legs behind it
    accumulated) beyond ``birefringent_gaussian_rel_tol`` of its reduced Rayleigh range puts the state out of model
    scope."""
    index, per_mm = uniaxial.gaussian_index(crystal, waves, n_iso)
    g = apply_grating(pk.gstate, pk.d[0], waves.S[0], surf.normal, pk.gstate.n, index, cfg, diffraction_order=False)
    if g.valid and error_mm > 0.0:
        reach = min(g.qx.imag, g.qy.imag) / g.n
        if error_mm > cfg.birefringent_gaussian_rel_tol * reach:
            g = g.invalidated(ErrorCode.GAUSSIAN_ANISOTROPIC_MEDIUM, (
                f"the beam crossed a uniaxial crystal as an extraordinary wave, whose two transverse axes diffract with "
                f"different indices: one Gaussian index leaves its q-parameter uncertain by {error_mm:.3g} mm of reduced path, "
                f"more than {cfg.birefringent_gaussian_rel_tol:g} of its reduced Rayleigh range {reach:.4g} mm, so its "
                "Gaussian beam metrics are out of model scope (rays and powers are traced)"))
    return g, per_mm


def twins_polarized(bounding: bool, accounting: TraceAccounting, pk: _Packet, surf: SurfaceG, diattenuation: float, what: str) -> None:
    """``pk`` is one of two coherent crystal waves of an earlier split (``_Packet.coherent_twin``; the two leave a crystal
    overlapping, orthogonally polarized) and ``surf`` transmits (or reflects) s and p, or a polarizer's two axes, by
    powers that differ by ``diattenuation``: the power it passes of the two waves' sum is not the sum of what it passes of
    each (their cross term, up to ``diattenuation`` times the line's power, depends on their relative phase, which the
    trace does not carry; a crystal plate between a polarizer pair reads the same power at every thickness by the sum).
    Above the line's negligible level the power behind the surface is out of model scope (``twins_mixed``). A surface
    that treats both polarizations alike (normal incidence on an isotropic interface, an unpolarized coating) mixes
    nothing; neither does a polarization-preserving one (a retarder: its phase delay mixes them only at a later
    diattenuating surface, which this rule meets there). Whether the two waves still overlap there is not tested: two
    waves a displacer has separated are taken as overlapping too."""
    if not pk.coherent_twin or bounding or not (diattenuation * pk.power0_W > accounting.negligible_level(pk)):
        return
    twins_mixed(accounting, pk, surf, what)


def twins_mixed(accounting: TraceAccounting, pk: _Packet, surf: SurfaceG, what: str | None = None) -> None:
    """``pk`` is one of two coherent crystal waves of an earlier split (``_Packet.coherent_twin``) and ``surf`` splits it
    again into two waves: its twin, split there too, feeds the same two waves, and the light leaving in each is their
    fields added with a relative phase the trace does not carry (the two waves stay one coherent field: along the optic
    axis, or near it, their phase indices differ by about ``(n_o - n_e) theta^2``). Adding their powers is no bound of the
    light's: from here on the power is out of model scope (``power_scope``, an ``OUT_OF_MODEL_SCOPE`` issue). A face that
    sends each wave into one wave of the next crystal (a Wollaston or Rochon prism in its own plane) mixes nothing."""
    if surf.surface_id in pk.power_scope:
        return
    pk.power_scope = (*pk.power_scope, surf.surface_id)
    mixing = (f"{surf.surface_id} splits it again into two waves that its twin also feeds" if what is None else
              f"{surf.surface_id} ({what}) passes its two polarizations by different powers, and its twin meets it too")
    accounting.issue(make_issue(
        ErrorCode.OUT_OF_MODEL_SCOPE, Status.OUT_OF_MODEL_SCOPE,
        f"beam {pk.path_id} is one of the two crystal waves an earlier face split the light into, and {mixing}: the light "
        "leaving is the two fields added with a relative phase the trace does not follow, so its power behind this surface "
        "is not computed",
        location=f"surface:{surf.surface_id}", path_id=pk.path_id, surface_ids=[surf.surface_id],
        suggested_action="align the crystals' optic axes with the plane of incidence (or across it) at this face, so that each "
                         "wave passes into one wave of the next crystal"))


@dataclass(eq=False)
class CrystalInteractions:
    """Match uniaxial crystal eigenwaves and transport their polarization across a crystal face."""

    scene: Scene
    library: MaterialLibrary
    cfg: NumericalConfig
    bounding: bool
    paths: PacketOperations
    accounting: TraceAccounting
    converts_harmonics: bool
    crystals: dict[tuple[str, float], Crystal]
    second_harmonic: SecondHarmonic
    crystal_reported: set[str] = field(default_factory=set)

    def cross_face(self, pk: _Packet, surf: SurfaceG, h: Hits, inter: InteractionG, from_pos: bool, med_to: str) -> str | None:
        """A plane face with a uniaxial crystal on a side (``optics/polarization/uniaxial.py``): the light leaving it is up to
        two transmitted and two reflected plane waves -- one per isotropic medium, the ordinary and the extraordinary wave in
        a crystal -- each a beam of its own along its ray direction, with its share of the power. The packet goes on as the
        first transmitted wave that carries power (ordinary before extraordinary); the other transmitted wave is a branch
        (``birefringent_split``); the reflected waves are traced branches (``trace_fresnel_reflection``) or untraced light
        (``UNTRACED_REFLECTION``). Where no wave is transmitted (total internal reflection of the incident wave) the packet
        goes on as the first reflected wave and the other is a branch. Light of a crystal on the far side whose wave is
        evanescent is reflected (its share of the face's reflection)."""
        cfg = self.cfg
        tol = cfg.zero_vector_tol
        location = f"surface:{surf.surface_id}"
        before = None if pk.crystal is None else pk.crystal.crystal
        if before is None and pk.medium in self.scene.optic_axes:
            return crystal_meets(self.paths, self.accounting, pk, surf, inter)  # (light in a crystal without its wave: not one of the model's beams)
        after: Crystal | None = None
        n_after: float | None = None
        if med_to in self.scene.optic_axes:
            after, issue = crystal_at(self.scene, self.library, self.crystals, med_to, pk.wavelength_nm, location)
        else:
            n_after, issue = self.library.evaluator(med_to).index(pk.wavelength_nm, location=location)
        if issue is not None or (after is None and n_after is None):
            if issue is not None:
                self.accounting.issue(issue)
            pk.alive[:] = False
            return MATERIAL_RANGE
        normal = h.normal * (-1.0 if from_pos else 1.0)  # rows: toward the medium beyond the face
        k_in = pk.d * pk.n if pk.crystal is None else pk.crystal.wave
        k_size = np.sqrt(dot(k_in, k_in))
        k_hat = k_in / k_size[:, None]
        cos_i = np.minimum(np.maximum(dot(k_hat, normal), 0.0), 1.0)
        aoi_deg = incidence_deg(cos_i, k_hat, normal)
        term = interfaces.aoi_guard(self.cfg, self.paths, self.accounting, pk, surf, aoi_deg)
        if term:
            return term
        kt = k_in - dot(k_in, normal)[:, None] * normal
        s = s_axis(k_hat, -normal, pk.e1, tol)
        j_s, j_p, p_in = uniaxial.transverse_field(field_3d(pk.jones, pk.e1, pk.e2), k_hat, s, tol)
        k_ref = k_hat - (2.0 * dot(k_hat, normal))[:, None] * normal  # the incident wave normal mirrored in the face
        p_ref = np.cross(k_ref, s)
        floor = np.maximum(cos_i, np.finfo(float).tiny)
        coated = inter.coating is not None
        cc: CoatingCoefficients | None = None
        ph: PhaseValues | None = None
        if coated:
            cc = self.accounting.live_coating(pk, surf, inter.coating, aoi_deg)  # type: ignore[arg-type]
            if cc is None:
                return COATING_RANGE
            ph = interfaces.stated_phases(self.accounting, pk, surf, inter)
        state = interfaces.sp_state(pk, s, float(aoi_deg[0])) if coated else None
        transmitted: list[tuple[Waves, CArray]] = []
        ordinary = None if after is None else uniaxial.outgoing(kt, normal, after, None, uniaxial.ORDINARY, True, s, tol)
        # (along the crystal's optic axis its two waves are one: the light passes as into an isotropic medium of index n_o)
        axial_t = after is not None and uniaxial.axial(after, ordinary)  # type: ignore[arg-type]
        if after is None or axial_t:
            n_t = n_after if after is None else after.n_o
            waves = (uniaxial.outgoing(kt, normal, None, n_t, None, True, s, tol) if after is None
                     else uniaxial.axial_wave(kt, normal, after, True, s, tol))
            fr = fresnel(k_size, float(n_t), floor)  # type: ignore[arg-type]
            tau_s, tau_p, r_s, r_p = fr.tau_s, fr.tau_p, fr.r_s, fr.r_p
            chief_tir = bool(fr.tir[0])
            pk.alive = pk.alive & (fr.tir == chief_tir)
            if coated and not chief_tir:
                tau_s, tau_p, r_s, r_p = coated_interface(cc.rs, cc.rp, cc.ts, cc.tp, tau_s, tau_p, r_s, r_p, ph)  # type: ignore[union-attr]
            if not chief_tir:
                transmitted.append((waves, np.stack([cmul(tau_s, j_s), cmul(tau_p, j_p)], axis=1)))
            field_ref = cmul(r_s, j_s)[:, None] * s + cmul(r_p, j_p)[:, None] * p_ref
        else:
            extraordinary = uniaxial.outgoing(kt, normal, after, None, uniaxial.EXTRAORDINARY, True, s, tol)
            u_o, u_e = uniaxial.split_axes(ordinary.e1, k_hat, s, tol)  # type: ignore[union-attr]
            field_ref = np.zeros((k_in.shape[0], 3), dtype=np.complex128)
            reflected_W = np.zeros(k_in.shape[0])
            for waves, u in ((ordinary, u_o), (extraordinary, u_e)):
                x, c_s, c_p = uniaxial.along(j_s, j_p, s, p_in, u)
                index = np.where(waves.ok, np.sqrt(dot(waves.K, waves.K)), k_size)
                fr = fresnel(k_size, index, floor)
                t_s, t_p, r_s, r_p = fr.T_s, fr.T_p, fr.r_s, fr.r_p
                big_r_s, big_r_p = fr.R_s, fr.R_p
                if coated:
                    t_s, t_p, big_r_s, big_r_p = cc.ts, cc.tp, cc.rs, cc.rp  # type: ignore[union-attr]
                    _ts, _tp, r_s, r_p = coated_interface(cc.rs, cc.rp, cc.ts, cc.tp, fr.tau_s, fr.tau_p, fr.r_s, fr.r_p, ph)  # type: ignore[union-attr]
                share_t = np.where(waves.ok, c_s * c_s * t_s + c_p * c_p * t_p, 0.0)
                # (an evanescent wave reflects its whole part, with a phase the model does not resolve)
                share_r = np.where(waves.ok, c_s * c_s * big_r_s + c_p * c_p * big_r_p, 1.0)
                r_s = np.where(waves.ok, r_s, 1.0)
                r_p = np.where(waves.ok, r_p, 1.0)
                along = uniaxial.oriented(waves, u)
                if bool(waves.ok[0]):
                    transmitted.append((along, uniaxial.mode_jones(along, x * np.sqrt(share_t))))
                field_ref = field_ref + cmul(x * c_s, r_s)[:, None] * s + cmul(x * c_p, r_p)[:, None] * p_ref
                reflected_W = reflected_W + (x.real * x.real + x.imag * x.imag) * share_r
            pk.alive = pk.alive & (ordinary.ok == bool(ordinary.ok[0])) & (extraordinary.ok == bool(extraordinary.ok[0]))  # type: ignore[union-attr]
            # the parts' reflections add to the face's reflected power (its conservation): their sum keeps its polarization
            parts = field_ref.real * field_ref.real + field_ref.imag * field_ref.imag
            size = parts[:, 0] + parts[:, 1] + parts[:, 2]
            field_ref = field_ref * np.sqrt(np.where(size > 0.0, reflected_W, 0.0) / np.where(size > 0.0, size, 1.0))[:, None]
        reflected: list[tuple[Waves, CArray]] = []
        if before is None:
            waves = uniaxial.outgoing(kt, normal, None, pk.n, None, False, s, tol)
            reflected.append((waves, np.stack([second_harmonic._cdot(field_ref, waves.e1), second_harmonic._cdot(field_ref, waves.e2)], axis=1)))
        elif uniaxial.axial(before, back := uniaxial.outgoing(kt, normal, before, None, uniaxial.ORDINARY, False, s, tol)):
            # (reflected along the optic axis: one wave, the reflected field whole on its transverse pair)
            waves = uniaxial.axial_wave(kt, normal, before, False, s, tol)
            v_1, v_2 = uniaxial.split_axes(waves.e1, k_ref, s, tol)
            reflected.append((waves, np.stack([second_harmonic._cdot(field_ref, v_1), second_harmonic._cdot(field_ref, v_2)], axis=1)))
        else:
            ordinary = back
            extraordinary = uniaxial.outgoing(kt, normal, before, None, uniaxial.EXTRAORDINARY, False, s, tol)
            v_o, v_e = uniaxial.split_axes(ordinary.e1, k_ref, s, tol)
            y_o, y_e = second_harmonic._cdot(field_ref, v_o), second_harmonic._cdot(field_ref, v_e)
            # (an evanescent reflected wave: the reflection goes to the other wave)
            total = (y_o.real * y_o.real + y_o.imag * y_o.imag) + (y_e.real * y_e.real + y_e.imag * y_e.imag)
            for waves, y, other_ok in ((ordinary, y_o, extraordinary.ok), (extraordinary, y_e, ordinary.ok)):
                own = y.real * y.real + y.imag * y.imag
                lone = waves.ok & ~other_ok & (own > 0.0)
                y = np.where(lone, y * np.sqrt(total / np.where(own > 0.0, own, 1.0)), y)
                if bool(waves.ok[0]):
                    along = uniaxial.oriented(waves, v_o if waves.mode == uniaxial.ORDINARY else v_e)
                    reflected.append((along, uniaxial.mode_jones(along, y)))
        axes = [c.axis for c in (before, after) if c is not None]
        if (float(aoi_deg[0]) > cfg.birefringent_interface_warn_aoi_deg and not uniaxial.decoupled(axes, s[0])
                and surf.surface_id not in self.crystal_reported):
            self.crystal_reported.add(surf.surface_id)
            self.accounting.issue(make_issue(ErrorCode.BIREFRINGENT_INTERFACE_APPROXIMATE, Status.WARNING,
                                   f"light meets the crystal face {surf.surface_id} at {float(aoi_deg[0]):.3g} deg: its split between the "
                                   "ordinary and extraordinary waves uses the isotropic Fresnel transmittance at each wave's index (exact at "
                                   "normal incidence), so the powers of the waves leaving the face are approximate",
                                   location=location, aoi_deg=float(aoi_deg[0]), warn_deg=cfg.birefringent_interface_warn_aoi_deg,
                                   suggested_action="meet the crystal faces near normal incidence where the wave powers matter"))
        # the crystal legs behind this face: their Gaussian error
        error_mm = pk.gaussian_error_mm
        if pk.crystal is not None:
            error_mm = error_mm + (float(pk.length[0]) - pk.crystal.start_length) * pk.crystal.gaussian_error_per_mm
        # (light that may have generated a second harmonic here goes on with it, unlike the light this face reflects)
        with_harmonic: tuple[str, ...] | None = None
        unknown_modes: tuple[str, ...] = ()
        if after is not None and med_to in self.scene.nonlinear and self.converts_harmonics and not self.bounding:
            transmitted, generated, unknown_modes = self.second_harmonic.generate(pk, surf, med_to, after, transmitted, normal, kt, s, error_mm)
            if generated or unknown_modes:
                with_harmonic = (*pk.harmonic_at, surf.surface_id)

        def power(jones: CArray) -> float:
            return pk.power0_W * power2(jones[0])

        def pass_delay(event: str) -> str:
            # (a coated face beyond the critical angle: the coating's total reflection has a delay the design does not state)
            return (interfaces.delay(pk, surf, event, float(aoi_deg[0]), from_pos, state=state, inter=inter) if event == "refract"
                    else interfaces.delay(pk, surf, "coated_tir", float(aoi_deg[0]), from_pos, state=state))

        def carries(jones: CArray) -> bool:
            return pk.power_bound_W is not None or power(jones) > 0.0

        def take(target: _Packet, waves: Waves, jones: CArray, medium: str, crystal: Crystal | None, n_iso: float | None) -> None:
            alive = pk.alive & waves.ok
            gstate, per_mm = crystal_gaussian(self.cfg, pk, surf, waves, crystal, n_iso, error_mm)
            target.d = np.where(alive[:, None], waves.S, pk.d)
            target.e1 = np.where(alive[:, None], waves.e1, pk.e1)
            target.e2 = np.where(alive[:, None], waves.e2, pk.e2)
            target.jones = jones
            target.alive = alive
            target.medium, target.n = medium, float(waves.ray_index[0])
            target.gstate = gstate
            target.gaussian_error_mm = error_mm
            target.crystal = None if crystal is None else _CrystalLeg(
                waves.mode, crystal, waves.K, waves.ray_index, uniaxial.ray_group(crystal, waves), per_mm,  # type: ignore[arg-type]
                float(pk.length[0]))

        def open_converting_pump(target: _Packet) -> None:
            incident_W = target.chief_power()
            self.accounting.flow(target, SINK_BULK_LOSS_UNKNOWN, incident_W, surf, "second harmonic with unstated bulk absorption")
            # The watts may remain in the pump or change wavelength inside the slab. Keep the full incident power as the
            # bound for this pump wave, without tightening it using attenuation along an unconverted pump's path.
            target.power_bound_W = incident_W
            target.conversion_loss_unknown = True

        # A stated surface scatter share was booked immediately before the interface handler.
        incident_W = pk.chief_power() + self.accounting.children_W if unknown_modes else 0.0
        med_from = pk.medium
        transmits = any(carries(j) for _, j in transmitted)
        if transmits:
            goes_on = [(w, j, med_to, after, n_after, "refract") for w, j in transmitted]
            branches = reflected
        else:
            goes_on = [(w, j, med_from, before, pk.n, "tir") for w, j in reflected]
            branches = []
        lead = next((k for k, (_w, j, *_rest) in enumerate(goes_on) if carries(j)), 0) if goes_on else None
        # (the face splits the light into two crystal waves that both carry more than the negligible level)
        split = sum(1 for w, j, _m, crystal, *_r in goes_on
                    if crystal is not None and w.mode is not None and carries(j) and not self.accounting.negligible(pk, power(j))) >= 2
        if split and pk.coherent_twin:
            twins_mixed(self.accounting, pk, surf)
        # the other wave of the light that goes on: a branch of its own
        for k, (waves, jones, medium, crystal, n_iso, event) in enumerate(goes_on):
            if k == lead or not carries(jones):
                continue
            p = power(jones)
            child = self.paths.spawn(pk, surf, "birefringent_split", p)
            if child is None:
                self.accounting.children_W += p
                continue
            take(child, waves, jones, medium, crystal, n_iso)
            if event == "refract" and waves.mode in unknown_modes:
                open_converting_pump(child)
            if with_harmonic is not None:
                child.harmonic_at = with_harmonic
            if split:
                child.coherent_twin = True
            child.lineage.append(f"{surf.surface_id}:{crystal_event(event, waves)}")
            if coated and not interfaces.delay_stated(inter, "transmission" if event == "refract" else "reflection"):
                child.delays = (*child.delays, pass_delay(event))
            if self.paths.recorder is not None:
                self.paths.recorder.branch_spawned(pk, child)
            self.accounting.children_W += child.chief_power()
            if not self.accounting.spent(child):
                self.paths.enqueue(child)
            else:
                self.paths.finish(child, ZERO_POWER, surf.surface_id)
        # the reflected waves of light that is transmitted
        branch_event = "fresnel_reflection" if not coated else "coating_reflection"
        for waves, jones in branches:
            if not carries(jones):
                continue
            p = power(jones)
            crystal_r = before
            if inter.trace_reflection:
                child = self.paths.spawn(pk, surf, branch_event, p)
                if child is None:
                    self.accounting.children_W += p
                    continue
                take(child, waves, jones, med_from, crystal_r, pk.n)
                child.lineage.append(f"{surf.surface_id}:{crystal_event(branch_event, waves)}")
                if not interfaces.delay_stated(inter, "reflection"):
                    child.delays = (*child.delays, interfaces.delay(pk, surf, branch_event, float(aoi_deg[0]), from_pos, state=state,
                                                               inter=inter))
                if self.paths.recorder is not None:
                    self.paths.recorder.branch_spawned(pk, child)
                self.accounting.children_W += child.chief_power()
                if not self.accounting.spent(child):
                    self.paths.enqueue(child)
                else:
                    self.paths.finish(child, ZERO_POWER, surf.surface_id)
            else:
                self.accounting.losses[SINK_UNTRACED_REFLECTION] = self.accounting.losses.get(SINK_UNTRACED_REFLECTION, 0.0) + p
                self.accounting.detail = "interface reflection (not followed)"
                g_ref, per_mm = crystal_gaussian(self.cfg, pk, surf, waves, crystal_r, pk.n, error_mm)
                leg = None if crystal_r is None else _CrystalLeg(waves.mode, crystal_r, waves.K, waves.ray_index,  # type: ignore[arg-type]
                                                                 uniaxial.ray_group(crystal_r, waves), per_mm, float(pk.length[0]))
                self.accounting.branch(pk, SINK_UNTRACED_REFLECTION, surf, waves.S[0], g_ref, p, jones=jones[0], e1=waves.e1[0], e2=waves.e2[0],
                             rays=lambda waves=waves, jones=jones: (waves.S, waves.e1, waves.e2, jones), alive=pk.alive & waves.ok,
                             delay=None if interfaces.delay_stated(inter, "reflection") else
                             interfaces.delay(pk, surf, branch_event, float(aoi_deg[0]), from_pos, state=state, inter=inter),
                             wave=(float(waves.ray_index[0]), leg))
        if lead is None:  # (no wave leaves the face: nothing is traced on)
            self.paths.end_event(pk, "refract", float(aoi_deg[0]))
            pk.alive[:] = False
            pk.jones = pk.jones * 0.0
            return ZERO_POWER
        waves, jones, medium, crystal, n_iso, event = goes_on[lead]
        take(pk, waves, jones, medium, crystal, n_iso)
        if event == "refract" and waves.mode in unknown_modes:
            # Close the known interface split before opening the transmitted packet's power. The caller's ledger step
            # then skips this packet, as it does for other transitions to unknown power.
            self.accounting.record_interaction_loss(pk, surf, inter.kind, incident_W)
            open_converting_pump(pk)
        if with_harmonic is not None:
            pk.harmonic_at = with_harmonic
        if split:
            pk.coherent_twin = True
        self.accounting.report_gaussian_state(pk, surf)
        self.paths.end_event(pk, event, float(aoi_deg[0]))
        pk.lineage.append(f"{surf.surface_id}:{crystal_event(event, waves)}")
        if coated and not interfaces.delay_stated(inter, "transmission" if event == "refract" else "reflection"):
            pk.delays = (*pk.delays, pass_delay(event))
        return ZERO_POWER if self.accounting.spent(pk) else None
