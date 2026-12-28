"""Reflection, steering, branching and power bounds for LCOS and DMD modulator faces."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ....config import NumericalConfig
from ....errors import EngineInputError, ErrorCode, Status, make_issue
from ....math.exact_linalg import Array, CArray, power2
from ....math.exact_trig import cis, incidence_deg
from ....math.vectors import cross, dot, parallel_transport_basis
from ....scene.model import InteractionG, ModulatorG, SurfaceG
from ....units import NM_TO_MM
from ...complex_transmission import PHASE_RESIDUAL_TOL_RAD, TWO_PI
from ...gaussian import GState, apply_curved_or_flat_interface, apply_grating
from ...modulator import (
    JonesLevels,
    PhaseRamp,
    Spot,
    beam_spot,
    box_spot,
    field_gains,
    level_jones,
    level_phases,
    levels_problem,
    modulated_basis,
    pattern_phases,
    phase_ramp,
    response_at,
    shown_value,
    spot_value,
    state_shares,
    subpixel_at,
)
from ...polarization import apply_interface, s_axis
from ...polarization.phases import mirror_reflection
from ...surfaces import Hits, reflect_dir
from ..operations import PacketOperations, TraceAccounting
from ..packet import _Packet
from ..records import (
    BLOCKED_BACK,
    MODULATOR_BEAM_NOT_FOLLOWED,
    MODULATOR_BEAMS,
    MODULATOR_DIFFRACTION_IN_ANALYSIS,
    MODULATOR_PATTERN_NOT_SUPPLIED,
    MODULATOR_POLARIZATION_COUPLED,
    MODULATOR_POWER_BOUNDED,
    MODULATOR_SUBPIXEL_FIELD,
    SINK_UNMODELLED_RESPONSE,
    ZERO_POWER,
)
from . import crystal, interfaces

#: Why such a beam is bounded (the issue's message).
LATTICE_DIFFRACTION_WHY = ("the pixel lattice spreads this light into diffraction orders (the modulator analysis, MODULATOR_FIELD, "
                           "computes them)")
PATTERN_DIFFRACTION_WHY = ("its pattern sends the modulated light into diffraction orders: the share the steered beam carries is a "
                           "diffraction efficiency, which the modulator analysis (MODULATOR_FIELD) computes")


#: Why the orthogonal beam of a pattern on a device that states its reflection matrix is bounded (the issue's message).
ORTHOGONAL_PATTERN_WHY = ("its stated reflection matrix gives the orthogonal output a different value on the levels its pattern shows, so "
                          "the pattern spreads that light into diffraction orders too (the modulator analysis, MODULATOR_FIELD, computes "
                          "them) and the bound takes the most that output carries over those levels")
#: Why the beams of a device whose pattern states its field finer than one pixel are bounded (the issues' messages).
SUBPIXEL_WHY = ("its pattern states the field finer than one pixel, whose structure inside the pixels spreads the modulated light into "
                "diffraction orders too: the steered beam follows the ramp of each pixel's mean field and is bounded by the most any sample "
                "reflects, and the modulator analysis (MODULATOR_FIELD) computes the orders")
SUBPIXEL_ORTHOGONAL_WHY = ("its pattern's field, stated finer than one pixel, gives the orthogonal output a different value across the samples, "
                           "so it spreads that light into diffraction orders too (the modulator analysis, MODULATOR_FIELD, computes them) and "
                           "the bound takes the most that output carries over the samples")
#: Why a modulator beam's bound holds coupled light (the issue's message, after the diffraction reason).
COUPLING_WHY = ("the device's stated reflection matrix moves light between the polarizations differently on the levels its pattern "
                "shows, so the bound takes the most either output carries over those levels")


def _most_field(own: CArray, other: CArray, j_own: CArray, j_other: CArray, open_power: CArray | None) -> CArray:
    """Per ray, the largest ``|own_g j_own + other_g j_other|`` over the levels ``g`` (one output row of the shown matrices); of
    a beam whose polarization is open (``open_power``: its field's magnitude), that magnitude times the largest row norm
    ``sqrt(|own_g|^2 + |other_g|^2)`` (Cauchy-Schwarz: no polarization reaches more). A real magnitude: the field of a beam
    whose power is a bound."""
    if open_power is not None:
        norm = np.sqrt(np.max(own.real ** 2 + own.imag ** 2 + other.real ** 2 + other.imag ** 2))
        return (open_power * float(norm)).astype(np.complex128)
    field = own[None, :] * j_own[:, None] + other[None, :] * j_other[:, None]
    return np.sqrt(np.max(field.real ** 2 + field.imag ** 2, axis=1)).astype(np.complex128)


def _most_gain(shown: JonesLevels) -> float:
    """The most power any of the ``shown`` matrices reflects of a unit incident field (the largest squared singular value; at
    most 1): the bound of a beam of unknown incident power."""
    return float(np.max(field_gains(shown)[0]))


@dataclass(frozen=True)
class _DeviceBeam:
    """One beam a modulator sends on (``Tracer._do_modulator``): its rays' directions ``d``, basis ``e1`` / ``e2`` and field
    ``jones`` (scaled by the device's power factors; for a beam whose power is not known, by the factors of its bound), which
    rays ``alive`` carry it, its Gaussian state, whether its power is ``known``, the most of an incident power of unknown
    amount it carries (``bound_fraction``), the optical path it adds to each ray (mm; ``None``: not defined), why its power is
    bounded (``why``), its chief ray's angle of incidence on what reflects it, and whether the pixel lattice or the pattern
    spreads its light into diffraction orders (``diffracted``: its power is then a bound, ``MODULATOR_DIFFRACTION_IN_ANALYSIS``)."""

    kind: str  # on | off | modulated | orthogonal | reflected
    d: Array
    e1: Array
    e2: Array
    jones: CArray
    alive: NDArray[np.bool_]
    gstate: GState
    known: bool
    bound_fraction: float
    opl: Array | None
    why: str
    aoi_deg: float
    diffracted: bool = False  # the lattice or the pattern spreads its light into orders (MODULATOR_DIFFRACTION_IN_ANALYSIS)
    coupled: bool = False  # its bound holds light a stated reflection matrix moves between the polarizations (MODULATOR_POLARIZATION_COUPLED)
    subpixel: bool = False  # it leaves a device whose pattern states its field finer than one pixel (MODULATOR_SUBPIXEL_FIELD)
    sampled_ramp: PhaseRamp | None = None


@dataclass(eq=False)
class ModulatorInteractions:
    """Trace the beams that leave one pixel array and book their power to the incident packet."""

    cfg: NumericalConfig
    bounding: bool
    paths: PacketOperations
    accounting: TraceAccounting
    reported: set[tuple[str, float, str]]

    def interact(self, pk: _Packet, surf: SurfaceG, h: Hits, inter: InteractionG) -> str | None:
        """A modulator's active face (``contracts.optics.ModulatorInteraction``; the device arithmetic is ``optics/modulator.py``'s).
        Light from behind meets the back of the device and is blocked. Light on the face (the pixel array:
        the surface's clear aperture; ``_interact`` already cut what falls beside it) is reflected into up to two beams
        (``_lcos_beams``, ``_dmd_beams``); the share ``1 - fill_factor`` on the gaps between the pixels, the share
        ``1 - reflectance`` of the rest and every beam not followed are not delivered (``UNMODELLED_RESPONSE``, through
        ``INTERACTION_LOSS_SINKS``). A beam's power is a value where the stated data give it, else an upper bound
        (``_emit``). The trace gives the beams' directions and geometric powers: the light a pattern diffracts into
        orders, and their efficiencies, are the modulator analyses'."""
        m = inter.modulator
        assert m is not None
        if m.pattern.sha256 is not None and m.pattern.values is None:
            # (a scene lowered without its pattern store: the trace never guesses the pixels of a pattern it was not given)
            raise EngineInputError(ErrorCode.INVALID_INPUT, "the trace was not given the modulator pattern array",
                                   location=f"surface:{surf.surface_id}", reason=MODULATOR_PATTERN_NOT_SUPPLIED,
                                   sha256=m.pattern.sha256)
        unread = next((f for f in m.pattern.subpixel_fields if f.values is None), None)
        if unread is not None:
            raise EngineInputError(ErrorCode.INVALID_INPUT, "the trace was not given the modulator sub-pixel field array",
                                   location=f"surface:{surf.surface_id}", reason=MODULATOR_PATTERN_NOT_SUPPLIED, sha256=unread.sha256)
        from_pos, same_side = interfaces.side(pk, surf, h)
        if not from_pos:
            self.accounting.issue(make_issue(ErrorCode.BLOCKED_BY_BACK_SIDE, Status.WARNING, "the beam hits the back of a modulator and is blocked",
                                   location=f"surface:{surf.surface_id}", path_id=pk.path_id))
            self.paths.end_event(pk, "blocked_back_side")
            pk.alive[:] = False
            return BLOCKED_BACK
        pk.alive = pk.alive & same_side
        cos_i = np.abs(dot(pk.d, surf.normal))
        term = interfaces.aoi_guard(self.cfg, self.paths, self.accounting, pk, surf, incidence_deg(cos_i, pk.d, surf.normal))
        if term:
            return term
        aoi = float(incidence_deg(float(cos_i[0]), pk.d[0], surf.normal))
        gaussian = pk.gstate.valid and not pk.chief_obstructed
        if gaussian:
            g = pk.gstate
            spot = beam_spot(float(h.u[0]), float(h.v[0]), surf.u_axis, surf.v_axis, g.bx, g.by, g.radius("x"), g.radius("y"))
        else:  # (no Gaussian footprint: an even irradiance over its live rays' hits)
            live = np.flatnonzero(pk.alive)
            spot = box_spot(h.u[live], h.v[live])
        self.paths.end_event(pk, "modulator", aoi)
        if m.mechanism == "dmd_binary_tilt":
            beams = self._dmd_beams(pk, surf, m, spot, gaussian, aoi)
        else:
            beams = self._lcos_beams(pk, surf, h, m, spot, aoi)
        return self._emit(pk, surf, beams, from_pos)

    def _report_issue(self, pk: _Packet, surf: SurfaceG, cause: str, why: str, message: str, action: str, **context: Any) -> None:
        """Report every beam's power bound. Only diagnostics without powers can be shared across paths."""
        if cause != MODULATOR_POWER_BOUNDED:
            key = (surf.surface_id, pk.wavelength_nm, f"modulator:{cause}:{why}")
            if key in self.reported:
                return
            self.reported.add(key)
        self.accounting.issue(make_issue(ErrorCode.OUT_OF_MODEL_SCOPE, Status.OUT_OF_MODEL_SCOPE, message, location=f"surface:{surf.surface_id}",
                               cause=cause, path_id=pk.path_id, wavelength_nm=pk.wavelength_nm, suggested_action=action, **context))

    def _lcos_beams(self, pk: _Packet, surf: SurfaceG, h: Hits, m: ModulatorG, spot: Spot, aoi: float) -> list[_DeviceBeam]:
        """The beams of an ``lcos_phase`` device. The field across each ray is split along the modulated axis
        (``modulated_basis``: ``a_t``, the field the liquid crystal retards, and ``b_t = d x a_t``); both components reflect as
        from an ideal metal mirror (phases pi / 0 in the (s, d_out x s) axes, ``mirror_reflection``) and carry ``fill_factor x
        reflectance`` of their power.

        A device whose fill factor is below 1 is a lattice of pixel apertures: it spreads every beam it reflects into the
        lattice's orders (``lambda / pitch`` apart), so each beam's power is bounded by its share of ``fill_factor x
        reflectance`` (``MODULATOR_DIFFRACTION_IN_ANALYSIS``); only a fill factor of exactly 1 reflects a beam whole.

        Where every pixel of the beam's spot shows one value the pattern acts as a uniform retarder: one beam, reflected
        about the face normal, the modulated component times ``amplitude exp(i phase)`` of that value. Its power is known when
        the device states its reflectance, its fill factor is 1, the value has a phase at the light's wavelength and, for an
        amplitude other than 1, the beam's polarization is known; otherwise it is bounded by ``fill_factor x reflectance``
        (reflectance 1 when not stated) of the incident power.

        Otherwise the device splits the light. The orthogonal component reflects about the face normal, its power known when
        the reflectance is stated, the fill factor is 1 and the polarization known. Of a beam whose polarization is open (magnitudes with an
        arbitrary relative phase) either component may carry all of its power: each beam is bounded by ``fill_factor x
        reflectance`` of the whole incident power. The modulated component leaves with the pattern's ramp across the
        spot (``phase_ramp``: ``(g_u, g_v)`` rad / mm) added to its tangential wavevector, ``d_t' = d_t + (lambda / 2 pi n)
        (g_u u + g_v v)`` on the face's side (the local grating equation, reflected), its basis transported from the specular
        direction; its optical path grows by the ramp's phase over ``k0``. Its power is bounded by ``|J_a|^2 x fill_factor x
        reflectance``: how much of it the steered order carries is a diffraction efficiency, the analyses'. A pattern whose
        phase across the spot is not one ramp (``residual`` above ``PHASE_RESIDUAL_TOL_RAD``) leaves no Gaussian beam and no
        optical path (``TRANSMISSION_MAP_PHASE_STRUCTURE``); one without a phase at the light's wavelength (drive levels and no
        response there), or a ramp turning the beam beyond grazing, leaves no beam the trace follows
        (``MODULATOR_BEAM_NOT_FOLLOWED``).

        Drive levels through a table response that states its reflection matrix (``ModulatorResponseG.states_jones``): a
        uniform level reflects ``M (j_a, j_b)`` (``_lcos_matrix_beam``); under a pattern the modulated beam is bounded by the most
        ``|aa j_a + ab j_b|`` over the levels shown, its ramp the a-a element's phase ``phi + psi``, and the orthogonal beam is
        ``_lcos_orthogonal_beam``'s: the coupled light stays in the bounds, never dropped.

        A pattern that states its field finer than one pixel at the light's wavelength (``optics.modulator.SubpixelFieldG``)
        is taken as a pattern whatever its pixels show, since the structure inside each pixel diffracts too: the modulated
        beam follows the ramp of each pixel's mean a-a sample (``SubpixelTrace.mean_phase``) and is bounded by the most a
        sample's a output carries (``aa_max |j_a|``; with coupling, Cauchy-Schwarz ``|J| sqrt(aa_max^2 + ab_max^2)``, at most
        ``|J|``); the orthogonal beam keeps a known specular power where every sample's b output row is the same (the a-a
        form's ideal ``(0, 1)``), else it is bounded by ``|J|`` times the largest b row norm. Both issues carry
        ``subpixel_field = MODULATOR_SUBPIXEL_FIELD``; ``MODULATOR_FIELD`` computes the orders from the samples."""
        cfg = self.cfg
        fill, reflectance = m.fill_factor, (1.0 if m.reflectance is None else m.reflectance)
        unstated = "it states no reflectance" if m.reflectance is None else ""
        lattice = fill != 1.0  # (pixel apertures with gaps between them: a lattice that diffracts every beam)
        d_in = pk.d.copy()
        a_t, b_t, ok = modulated_basis(d_in, m.modulated_axis, cfg.zero_vector_tol)
        alive = pk.alive & ok
        a_t = np.where(ok[:, None], a_t, pk.e1)
        b_t = cross(d_in, a_t)
        j_a = pk.jones[:, 0] * dot(pk.e1, a_t) + pk.jones[:, 1] * dot(pk.e2, a_t)
        j_b = pk.jones[:, 0] * dot(pk.e1, b_t) + pk.jones[:, 1] * dot(pk.e2, b_t)
        d_spec, n_or, cos_i = reflect_dir(d_in, h.normal, cfg.zero_vector_tol)
        ones = np.ones(d_in.shape[0])
        coef_s, coef_p = mirror_reflection(ones, ones, math.pi, 0.0, None)
        s = s_axis(d_in, n_or, a_t, cfg.zero_vector_tol)
        mirrored = apply_curved_or_flat_interface(pk.gstate, kind="mirror", d_in=d_in[0], d_out=d_spec[0], n_or=n_or[0],
                                                  cos_i=float(cos_i[0]), n1=pk.n, n2=pk.n, cos_t=float(cos_i[0]), tir=False,
                                                  radius_signed_mm=None, cfg=cfg, curvature=None)
        scale = math.sqrt(fill * reflectance)
        response = response_at(m.responses, pk.wavelength_nm)
        values = m.pattern.values
        value = shown_value(m.pattern)
        if value is None and values is not None:
            value = spot_value(spot, values, m.pixel_count, m.pitch_mm)

        def reflected(jones: CArray) -> tuple[CArray, Array, Array]:
            return apply_interface(jones, a_t, b_t, d_in, s, coef_s, coef_p, d_spec)

        open_split = "the beam's polarization is not known, nor therefore how its power divides between the modulated and the orthogonal component"
        jones_table = m.pattern.content == "levels" and response is not None and response.states_jones
        finer = subpixel_at(m.pattern.subpixel_fields, pk.wavelength_nm) if m.pattern.subpixel_fields else None
        trace = None if finer is None else finer.trace
        if value is not None and trace is None:
            phase, amplitude = None, 1.0
            matrix: JonesLevels | None = None
            if m.pattern.content == "phase_rad" or (response is not None and levels_problem(np.array([value]), response) is None):
                shown, gain = pattern_phases(m.pattern.content, np.array([value]), response)
                phase, amplitude = float(shown[0]), float(gain[0])
                if jones_table:
                    matrix = level_jones(np.array([value]), response)  # type: ignore[arg-type]
            if matrix is not None:
                return [self._lcos_matrix_beam(pk, m, matrix, j_a, j_b, reflected, scale, alive, mirrored, d_spec, unstated, open_split,
                                               lattice, aoi, surf)]
            why = unstated
            if phase is None:
                why = f"it states no phase response at {pk.wavelength_nm!r} nm for the drive level {value:g} it shows"
            elif amplitude != 1.0 and pk.polarization_open:
                why = f"its response's amplitude {amplitude:.6g} acts on the modulated polarization only, and {open_split}"
            elif lattice and not why:
                why = LATTICE_DIFFRACTION_WHY
            factor = cis(phase) * amplitude if phase is not None and not why else 1.0
            jones, e1, e2 = reflected(np.stack([j_a * factor, j_b], axis=1) * scale)
            if phase is not None and not why:
                crystal.twins_polarized(self.bounding, self.accounting, pk, surf, 1.0 - amplitude * amplitude, "a phase modulator")
            return [_DeviceBeam("reflected", d_spec, e1, e2, jones, alive, mirrored, not why, fill * reflectance,
                                None if phase is None else np.zeros_like(pk.opl), why, aoi, lattice)]

        crystal.twins_polarized(self.bounding, self.accounting, pk, surf, 1.0, "a phase modulator")
        open_power = None
        if pk.polarization_open:  # (magnitudes with an arbitrary relative phase: either component may carry all the power)
            j_a = j_b = open_power = np.sqrt(np.array([power2(row) for row in pk.jones])).astype(np.complex128)
        shown_jones: JonesLevels | None = None
        if trace is None and jones_table and values is not None and levels_problem(values, response) is None:  # type: ignore[arg-type]
            levels = np.flatnonzero(np.bincount(np.asarray(values, dtype=np.float64).astype(np.intp).ravel(), minlength=response.levels))  # type: ignore[union-attr]
            shown_jones = level_jones(levels.astype(np.float64), response)  # type: ignore[arg-type]
        if trace is not None:
            beams = [self._subpixel_orthogonal_beam(pk, trace, j_a, j_b, open_power, reflected, scale, alive, mirrored, d_spec, unstated,
                                                    open_split, lattice, aoi, fill * reflectance)]
        elif shown_jones is None:
            why_b = open_split if pk.polarization_open else unstated or (LATTICE_DIFFRACTION_WHY if lattice else "")
            jones, e1, e2 = reflected(np.stack([np.zeros_like(j_b), j_b], axis=1) * scale)
            beams = [_DeviceBeam("orthogonal", d_spec, e1, e2, jones, alive, mirrored, not why_b, fill * reflectance, np.zeros_like(pk.opl),
                                 why_b, aoi, lattice)]
        else:
            beams = [self._lcos_orthogonal_beam(pk, shown_jones, j_a, j_b, open_power, reflected, scale, alive, mirrored, d_spec, unstated,
                                                open_split, lattice, aoi, fill * reflectance)]
        phases = None
        if trace is not None:  # (the phase of each pixel's mean field: what its zero order carries)
            phases = trace.mean_phase
        elif values is not None and m.pattern.content == "phase_rad":
            phases = values
        elif values is not None and response is not None and levels_problem(values, response) is None:
            phases = level_phases(values, response)[0]
            if shown_jones is not None and response.orthogonal_phase_rad is not None:  # (the a-a element's own phase: phi + psi)
                phases = phases + np.asarray(response.orthogonal_phase_rad, dtype=np.float64)[np.asarray(values, dtype=np.float64).astype(np.intp)]
        ramp = None if phases is None else phase_ramp(spot, phases, m.pixel_count, m.pitch_mm, cfg=cfg)
        if ramp is None:
            self._report_issue(pk, surf, MODULATOR_BEAM_NOT_FOLLOWED, "phase",
                                  f"the modulated light leaving {surf.surface_id} is not traced: its pattern states drive levels and the device "
                                  f"no phase response at {pk.wavelength_nm!r} nm, so its phase across the beam, and the light's direction, are not known",
                                  "state the device's phase response at the light's wavelength, or show a phase_rad pattern", reason="NO_PHASE")
            return beams
        lam_mm = pk.wavelength_nm * NM_TO_MM
        tangential = d_in - dot(d_in, surf.normal)[:, None] * surf.normal[None, :] + (lam_mm / (TWO_PI * pk.n)) * (
            ramp.g_u * surf.u_axis + ramp.g_v * surf.v_axis)[None, :]
        sin2 = dot(tangential, tangential)
        if not float(sin2[0]) < 1.0:
            self._report_issue(pk, surf, MODULATOR_BEAM_NOT_FOLLOWED, "evanescent",
                                  f"the modulated light leaving {surf.surface_id} is not traced: the pattern's phase ramp turns it beyond grazing "
                                  "(evanescent)", "Inspect the phase gradient in the modulator analysis.", reason="EVANESCENT",
                                  tangential_direction=math.sqrt(float(sin2[0])))
            return beams
        d_steer = tangential + np.sqrt(np.maximum(1.0 - sin2, 0.0))[:, None] * surf.normal[None, :]
        # (with a stated matrix the modulated light of a pixel is aa j_a + ab j_b: its bound is the most of it over the levels shown)
        bound_a = j_a if shown_jones is None else _most_field(shown_jones.aa, shown_jones.ab, j_a, j_b, open_power)
        gain_a = 1.0 if shown_jones is None else _most_gain(shown_jones)
        if trace is not None:  # (the most a sample's a output carries: |aa j_a|, or with coupling by Cauchy-Schwarz)
            magnitude = np.sqrt(j_a.real ** 2 + j_a.imag ** 2)
            if trace.ab_max > 0.0 or open_power is not None:
                magnitude = np.sqrt(j_a.real ** 2 + j_a.imag ** 2 + j_b.real ** 2 + j_b.imag ** 2) if open_power is None else open_power.real
            gain_a = min(1.0, trace.aa_max * trace.aa_max + trace.ab_max * trace.ab_max)
            bound_a = (magnitude * (trace.aa_max if trace.ab_max == 0.0 and open_power is None else math.sqrt(gain_a))).astype(np.complex128)
        jones, e1, e2 = reflected(np.stack([bound_a, np.zeros_like(bound_a)], axis=1) * scale)
        e1, e2 = parallel_transport_basis(e1, e2, d_spec, d_steer, cfg.antiparallel_tol)
        steered = apply_grating(pk.gstate, d_in[0], d_steer[0], surf.normal, pk.n, pk.n, cfg, diffraction_order=False)
        opl: Array | None = ramp.at(h.u, h.v) * (lam_mm / TWO_PI)
        if ramp.residual > PHASE_RESIDUAL_TOL_RAD:
            opl = None
            if steered.valid:
                steered = steered.invalidated(ErrorCode.TRANSMISSION_MAP_PHASE_STRUCTURE, (
                    f"the modulator's pattern, less its best-fitting phase ramp, varies by {ramp.residual:.4g} rad RMS across the beam's "
                    f"spot (tolerance {PHASE_RESIDUAL_TOL_RAD:g} rad): the modulated light is not a Gaussian beam and its optical path is not "
                    "defined; its direction is the mean ramp's"),
                    phase_residual_rad=ramp.residual, tolerance_rad=PHASE_RESIDUAL_TOL_RAD)
        why_a = open_split if pk.polarization_open else PATTERN_DIFFRACTION_WHY if trace is None else SUBPIXEL_WHY
        coupled_a = (shown_jones is not None and bool(np.any(shown_jones.ab != 0.0))) or (trace is not None and trace.ab_max > 0.0)
        if coupled_a:
            why_a = f"{why_a}; {COUPLING_WHY}"
        beams.insert(0, _DeviceBeam("modulated", d_steer, e1, e2, jones, alive & (sin2 < 1.0), steered, False,
                                    fill * reflectance * gain_a, opl, why_a, aoi, True, coupled_a, trace is not None,
                                    sampled_ramp=ramp if ramp.stride > 1 else None))
        return beams

    def _subpixel_orthogonal_beam(self, pk: _Packet, trace: Any, j_a: CArray, j_b: CArray, open_power: CArray | None, reflected: Any,
                                  scale: float, alive: NDArray[np.bool_], mirrored: GState, d_spec: Array, unstated: str, open_split: str,
                                  lattice: bool, aoi: float, fraction: float) -> _DeviceBeam:
        """The orthogonal beam of a pattern whose field is stated finer than one pixel (``SubpixelTrace``): where every
        sample's ``b`` output row ``(ba, bb)`` is the same (the a-a form's ideal ``(0, 1)``), the ``b`` field is uniform and
        reflects about the face normal, ``ba j_a + bb j_b``, its power known as the ideal element's orthogonal beam is. Otherwise
        it is spread into orders and bounded by ``|J|`` times the largest row norm over the samples (Cauchy-Schwarz)."""
        if trace.b_row is not None and open_power is None:
            why = unstated or (LATTICE_DIFFRACTION_WHY if lattice else "")
            out_b = trace.b_row[0] * j_a + trace.b_row[1] * j_b
            jones, e1, e2 = reflected(np.stack([np.zeros_like(out_b), out_b], axis=1) * scale)
            return _DeviceBeam("orthogonal", d_spec, e1, e2, jones, alive, mirrored, not why, fraction, np.zeros_like(pk.opl), why, aoi, lattice,
                               subpixel=True)
        coupled = trace.b_row is None or trace.b_row[0] != 0.0
        why = open_split if open_power is not None else SUBPIXEL_ORTHOGONAL_WHY
        gain = min(1.0, trace.b_row_max2)
        magnitude = open_power.real if open_power is not None else np.sqrt(j_a.real ** 2 + j_a.imag ** 2 + j_b.real ** 2 + j_b.imag ** 2)
        out_b = (magnitude * math.sqrt(gain)).astype(np.complex128)
        jones, e1, e2 = reflected(np.stack([np.zeros_like(out_b), out_b], axis=1) * scale)
        return _DeviceBeam("orthogonal", d_spec, e1, e2, jones, alive, mirrored, False, fraction * gain, np.zeros_like(pk.opl), why, aoi,
                           trace.b_row is None or lattice, coupled, True)

    def _lcos_matrix_beam(self, pk: _Packet, m: ModulatorG, matrix: JonesLevels, j_a: CArray, j_b: CArray, reflected: Any, scale: float,
                          alive: NDArray[np.bool_], mirrored: GState, d_spec: Array, unstated: str, open_split: str, lattice: bool,
                          aoi: float, surf: SurfaceG) -> _DeviceBeam:
        """The one beam of a uniform drive level whose response states its reflection matrix ``M`` (``optics.modulator.
        level_jones``): the field across each ray leaves as ``M (j_a, j_b)`` in the reflected ``(a, b)`` axes, its power known
        under the conditions of the ideal element (a stated reflectance, a fill factor of 1) and, for a beam whose
        polarization is open, only where ``M`` neither couples the two components nor reflects them by different amounts (a
        scalar times a diagonal unitary): otherwise the beam is bounded by ``fill_factor x reflectance x`` the most power ``M``
        reflects of any polarization (its largest squared singular value)."""
        fill = m.fill_factor
        reflectance = 1.0 if m.reflectance is None else m.reflectance
        largest, smallest = (float(g[0]) for g in field_gains(matrix))
        coupled = matrix.coupled
        why = unstated
        if pk.polarization_open and (coupled or largest != smallest):
            what = "couples the modulated and the orthogonal polarization" if coupled else "reflects the two polarizations by different amounts"
            why = f"its response's reflection matrix {what}, and {open_split}"
        elif lattice and not why:
            why = LATTICE_DIFFRACTION_WHY
        aa, ab, ba, bb = (complex(e[0]) for e in (matrix.aa, matrix.ab, matrix.ba, matrix.bb))
        if pk.polarization_open and why:  # (a bound: the field's power times the most M reflects of any polarization)
            out_a = np.sqrt(j_a.real ** 2 + j_a.imag ** 2 + j_b.real ** 2 + j_b.imag ** 2) * math.sqrt(largest) + 0j
            out_b = np.zeros_like(out_a)
        else:
            out_a, out_b = aa * j_a + ab * j_b, ba * j_a + bb * j_b
        jones, e1, e2 = reflected(np.stack([out_a, out_b], axis=1) * scale)
        if not why:
            crystal.twins_polarized(self.bounding, self.accounting, pk, surf, largest - smallest, "a phase modulator")
        return _DeviceBeam("reflected", d_spec, e1, e2, jones, alive, mirrored, not why, fill * reflectance * largest, np.zeros_like(pk.opl),
                           why, aoi, lattice, coupled and pk.polarization_open)

    def _lcos_orthogonal_beam(self, pk: _Packet, shown: JonesLevels, j_a: CArray, j_b: CArray, open_power: CArray | None, reflected: Any,
                              scale: float, alive: NDArray[np.bool_], mirrored: GState, d_spec: Array, unstated: str, open_split: str,
                              lattice: bool, aoi: float, fraction: float) -> _DeviceBeam:
        """The orthogonal beam of a pattern of drive levels whose response states its reflection matrix: the ``b`` row of the
        matrices of the levels the pattern shows (``shown``). Where every such level has the same row, the ``b`` field is the
        same on every pixel and reflects about the face normal, ``ba j_a + bb j_b`` (its power known as the ideal element's
        orthogonal beam is). Otherwise the pattern modulates that light too: it is spread into orders and the beam is
        bounded by the most ``|ba j_a + bb j_b|`` over the levels shown (``MODULATOR_POLARIZATION_COUPLED``)."""
        uniform = bool(np.all(shown.ba == shown.ba[0]) and np.all(shown.bb == shown.bb[0]))
        coupled = bool(np.any(shown.ba != 0.0)) or not uniform
        if uniform and open_power is None:
            why = unstated or (LATTICE_DIFFRACTION_WHY if lattice else "")
            out_b = complex(shown.ba[0]) * j_a + complex(shown.bb[0]) * j_b
            jones, e1, e2 = reflected(np.stack([np.zeros_like(out_b), out_b], axis=1) * scale)
            return _DeviceBeam("orthogonal", d_spec, e1, e2, jones, alive, mirrored, not why, fraction, np.zeros_like(pk.opl), why, aoi, lattice)
        why = open_split if open_power is not None else ORTHOGONAL_PATTERN_WHY
        out_b = _most_field(shown.bb, shown.ba, j_b, j_a, open_power)
        jones, e1, e2 = reflected(np.stack([np.zeros_like(out_b), out_b], axis=1) * scale)
        return _DeviceBeam("orthogonal", d_spec, e1, e2, jones, alive, mirrored, False, fraction * _most_gain(shown), np.zeros_like(pk.opl),
                           why, aoi, not uniform or lattice, coupled)

    def _dmd_beams(self, pk: _Packet, surf: SurfaceG, m: ModulatorG, spot: Spot, gaussian: bool, aoi: float) -> list[_DeviceBeam]:
        """The beams of a ``dmd_binary_tilt`` device: the light on the mirrors showing 1 reflects about the on-state mirror
        normal, the light on those showing 0 about the off-state one (``reflect_dir``; ideal metal mirrors, phases pi / 0 in each
        state's (s, d_out x s) axes). Each state's beam carries at most its share ``s`` of the beam's power on the array
        (``state_shares``, over the beam's Gaussian spot) times ``fill_factor x mirror_reflectance`` (the reflectance 1 when not
        stated): an upper bound, never a value, since the mirror lattice is a blazed grating that spreads each state's light
        into diffraction orders (``MODULATOR_DIFFRACTION_IN_ANALYSIS``: the orders nearest the state's reflected direction carry
        most of it; ``MODULATOR_FIELD`` computes them); a state with share 0 sends no beam. Without a Gaussian spot the shares of
        a pattern are not known: each state's beam is bounded by ``fill_factor x mirror_reflectance`` of the incident power. The
        beams' Gaussian state follows the plane footprint (``apply_grating``: the array is a blazed grating). Behind a pattern
        whose mirrors differ across the spot a state's light is not a Gaussian beam and its optical path is not defined
        (``TRANSMISSION_MAP_VARIES_ACROSS_BEAM``); a uniform pattern reflects like a tilted mirror at the face. A state whose
        mirrors turn the beam back into the device sends no beam the trace follows (``MODULATOR_BEAM_NOT_FOLLOWED``)."""
        cfg = self.cfg
        fill, reflectance = m.fill_factor, (1.0 if m.reflectance is None else m.reflectance)
        value = shown_value(m.pattern)
        on_share: float | None = None if value is None else (0.0 if value == 0.0 else 1.0)
        values = m.pattern.values
        if on_share is None and values is not None and gaussian:
            on, off, _outside = state_shares(spot, values != 0.0, m.pixel_count, m.pitch_mm)
            on_share = on / (on + off) if on + off > 0.0 else spot_value(spot, values, m.pixel_count, m.pitch_mm)
        patterned = on_share is None or 0.0 < on_share < 1.0
        why = ("it states no mirror reflectance" if m.reflectance is None else
               LATTICE_DIFFRACTION_WHY if on_share is not None else "the beam has no Gaussian footprint to share among the mirror states")
        d_in = pk.d.copy()
        ones = np.ones(d_in.shape[0])
        coef_s, coef_p = mirror_reflection(ones, ones, math.pi, 0.0, None)
        beams = []
        for state, mirror, share in (("on", m.on_normal, on_share), ("off", m.off_normal, None if on_share is None else 1.0 - on_share)):
            if share == 0.0:
                continue
            normals = np.repeat(np.asarray(mirror, dtype=np.float64)[None, :], d_in.shape[0], 0)
            d_out, n_or, cos_m = reflect_dir(d_in, normals, cfg.zero_vector_tol)
            leaves = dot(d_out, surf.normal) > 0.0
            if not bool(leaves[0]):
                self._report_issue(pk, surf, MODULATOR_BEAM_NOT_FOLLOWED, f"{state}_into_device",
                                      f"the light the {state}-state mirrors of {surf.surface_id} reflect is not traced: at this incidence they turn "
                                      "it back into the device (shadowed by the mirrors)", "light the device closer to its normal",
                                      reason="INTO_DEVICE", state=state.upper())
                continue
            s = s_axis(d_in, n_or, pk.e1, cfg.zero_vector_tol)
            fraction = fill * reflectance * (1.0 if share is None else share)
            jones, e1, e2 = apply_interface(pk.jones * math.sqrt(fraction), pk.e1, pk.e2, d_in, s, coef_s, coef_p, d_out)
            gstate = apply_grating(pk.gstate, d_in[0], d_out[0], surf.normal, pk.n, pk.n, cfg, diffraction_order=False)
            if patterned and gstate.valid:
                gstate = gstate.invalidated(ErrorCode.TRANSMISSION_MAP_VARIES_ACROSS_BEAM, (
                    f"the modulator's mirrors show both states across the beam's spot ({state} share "
                    f"{'not known' if share is None else format(share, '.6g')}): the light each state reflects is not a Gaussian beam "
                    "and its optical path is not defined"), variation_basis="MIRROR_STATES", mirror_state=state, state_share=share)
            beams.append(_DeviceBeam(state, d_out, e1, e2, jones, pk.alive & leaves, gstate, False, fraction,
                                     None if patterned else np.zeros_like(pk.opl), why, float(incidence_deg(float(cos_m[0]), d_in[0], normals[0])), True))
        return beams

    def _emit(self, pk: _Packet, surf: SurfaceG, beams: list[_DeviceBeam], from_pos: bool) -> str | None:
        """Send a modulator's beams on: the first the trace follows continues in ``pk``, the others branch (``PacketOperations.spawn``). A beam
        of known power hands it on (``TraceAccounting.children_W``); a beam whose power is not known (or which meets light of unknown power)
        goes on as geometry with a zero field and ``power_bound_W`` (its field's power, or the incident bound times its
        ``bound_fraction``), and the incident power it may carry is booked once to ``UNMODELLED_RESPONSE`` here (the rest of
        the parent's power through ``INTERACTION_LOSS_SINKS``). A beam at or below the line's negligible level is left out; a
        probe (``bounding``) follows no beam of unknown power. With no beam to follow the path ends here (``MODULATOR_BEAMS``)."""
        known_in = pk.power_bound_W is None
        p_in = pk.chief_power()
        follow: list[tuple[_DeviceBeam, float]] = []
        for beam in beams:
            power = pk.power0_W * power2(beam.jones[0]) if known_in else float(pk.power_bound_W) * beam.bound_fraction  # type: ignore[arg-type]
            if known_in and self.accounting.negligible(pk, power):
                if beam.known:
                    self.accounting.leave_out(pk, power)
                continue
            if not (known_in and beam.known) and not self.paths.geometry_orders():
                continue
            follow.append((beam, power))
            if known_in and not beam.known:
                ramp = beam.sampled_ramp
                sampling = {} if ramp is None else {"max_spot_pixels": self.cfg.max_spot_pixels, "spot_pixels": ramp.spot_pixels,
                                                    "phase_ramp_samples": ramp.samples, "phase_ramp_stride": ramp.stride}
                action = "" if ramp is None else (f". The ramp and residual use {ramp.samples} of {ramp.spot_pixels} pixels. "
                                                  f"Raise max_spot_pixels to {ramp.spot_pixels} to check for missed phase structure")
                self._report_issue(pk, surf, MODULATOR_POWER_BOUNDED, beam.why,
                                      f"the {beam.kind} beam leaving the modulator {surf.surface_id} is followed with its power bounded, as "
                                      f"{beam.why}: at most {power:.6g} W go on", "state the device's reflectance and response, and use the "
                                      "modulator analysis (results modulator) for the light its pixels and pattern diffract" + action,
                                      power_upper_bound_W=power, beam=beam.kind.upper(), **sampling,
                                      **({"branched": True} if len(follow) > 1 else {}),
                                      **({"reason": MODULATOR_DIFFRACTION_IN_ANALYSIS} if beam.diffracted else {}),
                                      **({"polarization_coupling": MODULATOR_POLARIZATION_COUPLED} if beam.coupled else {}),
                                      **({"subpixel_field": MODULATOR_SUBPIXEL_FIELD} if beam.subpixel else {}))
        if not follow:
            pk.jones = np.zeros_like(pk.jones)
            pk.alive[:] = False
            return MODULATOR_BEAMS
        for beam, power in follow[1:]:
            handed = power if known_in and beam.known else 0.0
            self.accounting.children_W += handed
            child = self.paths.spawn(pk, surf, f"modulator_{beam.kind}", handed)
            if child is None:
                self.accounting.unknown_left += known_in and not beam.known  # (a branch of unknown power born of known power)
                continue
            self._apply_beam(child, surf, beam, power, from_pos, known_in)
            if self.paths.recorder is not None:
                self.paths.recorder.branch_spawned(pk, child)
            if self.accounting.spent(child):
                self.paths.finish(child, ZERO_POWER, surf.surface_id)
            else:
                self.paths.enqueue(child)
        beam, power = follow[0]
        if known_in and not beam.known:  # (booked here: _flow books nothing for a packet of unknown power)
            self.accounting.flow(pk, SINK_UNMODELLED_RESPONSE, p_in - self.accounting.children_W, surf, "modulator")
        self._apply_beam(pk, surf, beam, power, from_pos, known_in)
        return ZERO_POWER if self.accounting.spent(pk) else None

    def _apply_beam(self, target: _Packet, surf: SurfaceG, beam: _DeviceBeam, power: float, from_pos: bool, known_in: bool) -> None:
        """Give ``target`` (the packet or a branch) the state of a modulator's ``beam`` (``_emit``)."""
        target.alive = beam.alive.copy()
        target.d = np.where(beam.alive[:, None], beam.d, target.d)
        target.e1, target.e2 = beam.e1, beam.e2
        if known_in and beam.known:
            target.jones = beam.jones
        else:
            target.jones = np.zeros_like(beam.jones)
            target.power_bound_W, target.polarization_open, target.bulk_loss_unknown = power, False, False
        target.gstate = beam.gstate
        if beam.opl is None:
            target.opl_undefined = True
        else:
            target.opl = target.opl + beam.opl
        target.lineage.append(f"{surf.surface_id}:modulator")
        event = f"modulator_{beam.kind}" if beam.opl is not None else f"modulator_open_{beam.kind}"
        target.delays = (*target.delays, interfaces.delay(target, surf, event, beam.aoi_deg, from_pos))
        self.accounting.report_gaussian_state(target, surf)
