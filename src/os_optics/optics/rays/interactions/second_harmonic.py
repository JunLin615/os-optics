"""Generate and report second-harmonic light from a traced fundamental beam."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ....config import NumericalConfig
from ....contracts.results import NonlinearConversionResult
from ....errors import ErrorCode, Status, make_issue
from ....math.exact_linalg import Array, CArray, power2
from ....math.exact_trig import atan2 as exact_atan2
from ....math.exact_trig import exp as exact_exp
from ....math.vectors import correctly_rounded_sum, dot, transverse_basis
from ....scene.model import Scene, SurfaceG, line_coherence_length_mm
from ....units import NM_TO_MM, RAD_TO_MRAD
from ...gaussian import GState, gauss_legendre_rule
from ...materials.library import MaterialLibrary
from ...nonlinear import shg
from ...polarization import uniaxial
from ...polarization.uniaxial import Crystal, Waves
from ..operations import PacketOperations, TraceAccounting
from ..packet import _CrystalLeg, _Packet
from ..path_ids import child_path_id, root_path_id
from ..records import SINK_NONLINEAR_CONVERSION, SINK_PATH_LIMIT, ZERO_POWER, PowerFlow, TraceOutput
from . import crystal as crystal_optics

# central-difference steps of the acceptance bandwidths of second-harmonic generation (``second_harmonic.acceptance``): internal angle
# (rad), temperature (K) and fundamental wavelength (nm), for the first and the second derivative of the phase mismatch
ACCEPTANCE_ANGLE_STEP_RAD = 1e-6
ACCEPTANCE_ANGLE_STEP2_RAD = 1e-4
ACCEPTANCE_TEMPERATURE_STEP_K = 1e-2
ACCEPTANCE_TEMPERATURE_STEP2_K = 1.0
ACCEPTANCE_WAVELENGTH_STEP_NM = 1e-3
ACCEPTANCE_WAVELENGTH_STEP2_NM = 0.1


def _cdot(field: CArray, axis: Array) -> CArray:
    """``field . axis`` per row of a complex 3D field and a real axis (separately rounded products, index order)."""
    return field[:, 0] * axis[:, 0] + field[:, 1] * axis[:, 1] + field[:, 2] * axis[:, 2]


def crystal_with(scene: Scene, library: MaterialLibrary, medium: str, wavelength_nm: float, temperature_c: float | None = None) -> Crystal | None:
    """The crystal ``medium`` at a vacuum wavelength and a temperature (default: its own), indices only (``None`` where an
    index is not stated)."""
    got = library.crystal_indices(medium, wavelength_nm, temperature_c)
    return None if got is None else Crystal(got[0], got[1], scene.optic_axes[medium], None, None, wavelength_nm)


def acceptance(scene: Scene, library: MaterialLibrary, cfg: NumericalConfig, medium: str, k_hat: Array, modes: tuple[str, str], mode_h: str, length_mm: float,
                wavelength_nm: float, grating: Callable[[float | None], float]) -> tuple[float | None, float | None, float | None]:
    """Full widths at half maximum of ``sinc^2(dk L / 2)`` about the traced beam (``NonlinearConversionResult``): internal
    angle (mrad), temperature (K), fundamental vacuum wavelength (nm). Each is the narrower of the widths the first and the
    second derivative of the collinear ``dk`` give (central differences); ``None`` where neither is defined."""

    def mismatch(direction: Array, wl: float, temperature: float | None) -> float | None:
        f, h = crystal_with(scene, library, medium, wl, temperature), crystal_with(scene, library, medium, wl / 2.0, temperature)
        if f is None or h is None:
            return None
        return shg.collinear_mismatch(direction, f, h, modes, mode_h, grating(temperature))

    def width(at: Callable[[float], float | None], step1: float, step2: float) -> float | None:
        values = [at(x) for x in (-step1, step1, -step2, 0.0, step2)]
        if any(v is None for v in values):
            return None
        m1, p1, m2, mid, p2 = values  # type: ignore[misc]
        first = abs((p1 - m1) / (2.0 * step1))
        second = abs((p2 - 2.0 * mid + m2) / (step2 * step2))
        widths = []
        if first > 0.0:
            widths.append(shg.FWHM_DK_L / (length_mm * first))
        if second > 0.0:
            widths.append(2.0 * math.sqrt(shg.FWHM_DK_L / (length_mm * second)))
        return min(widths) if widths else None

    axis = scene.optic_axes[medium]
    toward = axis - float(dot(axis, k_hat)) * k_hat
    size = math.sqrt(float(dot(toward, toward)))
    if size <= cfg.zero_vector_tol:  # (along the optic axis: any plane through it)
        toward = transverse_basis(k_hat, cfg.zero_vector_tol)[0][0]
    else:
        toward = toward / size

    def turned(delta: float) -> float | None:
        d = k_hat + delta * toward
        return mismatch(d / math.sqrt(float(dot(d, d))), wavelength_nm, None)

    angular = width(turned, ACCEPTANCE_ANGLE_STEP_RAD, ACCEPTANCE_ANGLE_STEP2_RAD)
    temperature = None
    state = library.uniaxial(medium).material.temperature  # type: ignore[union-attr]
    if state is not None:
        temperature = width(lambda dt: mismatch(k_hat, wavelength_nm, state.temperature_c + dt), ACCEPTANCE_TEMPERATURE_STEP_K,
                            ACCEPTANCE_TEMPERATURE_STEP2_K)
    spectral = width(lambda dl: mismatch(k_hat, wavelength_nm + dl, None), ACCEPTANCE_WAVELENGTH_STEP_NM,
                     ACCEPTANCE_WAVELENGTH_STEP2_NM)
    return (None if angular is None else angular * RAD_TO_MRAD), temperature, spectral


def line_average(scene: Scene, library: MaterialLibrary, medium: str, k_hat: Array, modes: tuple[str, str], mode_h: str, length_mm: float, wavelength_nm: float,
                  grating: Callable[[float | None], float], phase: float, fwhm_nm: float, rule: tuple[Array, Array]) -> float | None:
    """``sinc^2(dk L / 2)`` averaged over a Gaussian fundamental line of FWHM ``fwhm_nm`` about the traced beam
    (``shg.line_average``): ``dk L / 2`` at an offset wavelength is the traced ``phase`` plus the change of the collinear
    ``dk`` along ``k_hat`` (``None``: an index is not stated over the line)."""

    def mismatch(wl: float) -> float | None:
        f, h = crystal_with(scene, library, medium, wl), crystal_with(scene, library, medium, wl / 2.0)
        if f is None or h is None:
            return None
        return shg.collinear_mismatch(k_hat, f, h, modes, mode_h, grating(None))

    centre = mismatch(wavelength_nm)
    if centre is None:
        return None

    def phase_at(offset_nm: float) -> float | None:
        dk = mismatch(wavelength_nm + offset_nm)
        return None if dk is None else phase + (dk - centre) * length_mm / 2.0

    return shg.line_average(phase_at, fwhm_nm, rule)


@dataclass(eq=False)
class SecondHarmonic:
    """Generate and report second-harmonic light from a traced fundamental beam."""

    scene: Scene
    library: MaterialLibrary
    cfg: NumericalConfig
    quad_rule_nl: tuple[Array, Array] | None
    out: TraceOutput
    paths: PacketOperations
    accounting: TraceAccounting
    crystals: dict[tuple[str, float], Crystal]
    generated: dict[tuple[str, int], list[Any]]

    def generate(self, pk: _Packet, surf: SurfaceG, medium: str, crystal: Crystal, transmitted: list[tuple[Waves, CArray]],
                         normal: Array, kt: Array, s_rows: Array,
                         error_mm: float) -> tuple[list[tuple[Waves, CArray]], bool, tuple[str, ...]]:
        """Light entering a crystal that generates its second harmonic (``optics/nonlinear/shg.py``): the undepleted-pump
        harmonic of the beam's converting waves, generated as a beam of its own -- a new spectral line of the source (index
        ``spectral index + number of the source's lines``, half the wavelength), traced from this face as the crystal's
        ``harmonic_wave`` -- while the fundamental waves go on with the power the harmonic took (``NONLINEAR_CONVERSION`` on
        the fundamental's line, the harmonic line's input). Returns ``transmitted`` with the fundamental waves' fields
        reduced, whether a harmonic beam was generated, and which transmitted modes carry unknown pump power when bulk
        absorption data are missing. Outside the model's conditions the harmonic quantities are out of model scope
        (the beams that go on carry the crystal in ``power_scope``); one ``NonlinearConversionResult`` per pass.

        In an absorbing crystal the harmonic is generated along it while the waves decay (``shg.overlap_factor``):
        ``harmonic_power_W`` is the power reaching the exit face, and the harmonic beam -- traced from the entrance face,
        absorbed over its path -- starts with that power divided by its transmittance through the crystal (the harmonic
        line's input and the fundamental's ``NONLINEAR_CONVERSION``), so it arrives with it."""
        cfg = self.cfg
        nl = self.scene.nonlinear[medium]
        spec = nl.spec
        location = f"surface:{surf.surface_id}"
        modes = (spec.fundamental_waves[0], spec.fundamental_waves[1])
        two_waves = modes[0] != modes[1]
        mode_h = spec.harmonic_wave
        by_mode = {w.mode: (k, w, j) for k, (w, j) in enumerate(transmitted)}

        def power(jones: CArray) -> float:
            return pk.power0_W * power2(jones[0])

        known = pk.power_bound_W is None
        total_W = correctly_rounded_sum(power(j) for _, j in transmitted) if known else 0.0
        p_a = power(by_mode[modes[0]][2]) if modes[0] in by_mode and known else 0.0
        p_b = power(by_mode[modes[1]][2]) if modes[1] in by_mode and known else 0.0
        converting_W = p_a if not two_waves else (p_a + p_b if p_a > 0.0 and p_b > 0.0 else 0.0)
        n_lines = len(pk.src.spectrum)
        h_index = pk.spectral_index + n_lines
        h_wavelength = pk.wavelength_nm / 2.0
        thickness = nl.thickness_mm
        state = self.library.uniaxial(medium).material.temperature  # type: ignore[union-attr]
        base = dict(element_id=surf.owner_id, surface_id=surf.surface_id, path_id=pk.path_id, source_id=pk.src.source_id,
                    spectral_index=pk.spectral_index, wavelength_nm=pk.wavelength_nm, harmonic_spectral_index=h_index,
                    harmonic_wavelength_nm=h_wavelength, fundamental_waves=spec.fundamental_waves, harmonic_wave=mode_h,
                    focusing=spec.focusing, fundamental_power_W=total_W if known else None,
                     converting_power_W=converting_W if known else None, length_mm=thickness,
                    temperature_c=None if state is None else state.temperature_c, qpm_period_um=spec.qpm_period_um)

        def report(reasons: list[str], **context: Any) -> None:
            self.accounting.issue(make_issue(ErrorCode.NONLINEAR_CONVERSION_OUT_OF_SCOPE, Status.OUT_OF_MODEL_SCOPE,
                                   f"the second harmonic generated in {surf.owner_id} is out of model scope: {'; '.join(reasons)}",
                                   location=location, path_id=pk.path_id, wavelength_nm=pk.wavelength_nm,
                                   suggested_action="Use os-optics results nonlinear to inspect each pass and its model checks.",
                                   **context))
            if surf.surface_id not in pk.power_scope:
                pk.power_scope = (*pk.power_scope, surf.surface_id)

        def refuse(reason: str) -> tuple[list[tuple[Waves, CArray]], bool, tuple[str, ...]]:
            self.out.nonlinear_conversions.append(NonlinearConversionResult(status=Status.OUT_OF_MODEL_SCOPE, reason=reason, **base))
            report([reason])
            return transmitted, False, ()

        def unknown_absorption(reason: str, missing: tuple[float, ...] = ()) -> None:
            details = {"missing_bulk_loss_wavelengths_nm": missing} if missing else {}
            self.accounting.issue(make_issue(ErrorCode.BULK_LOSS_NOT_ESTABLISHED, Status.WARNING, reason, location=location,
                                   path_id=pk.path_id, wavelength_nm=missing[0] if missing else pk.wavelength_nm,
                                   suggested_action="supply the missing bulk-loss data or explicitly assume a scalar bulk "
                                   "absorption coefficient", **details))
            self.out.nonlinear_conversions.append(NonlinearConversionResult(status=Status.UNKNOWN, reason=reason, **base))

        if nl.out_of_scope is not None:  # (not a slab between two parallel plane faces: no conversion is computed in it)
            return refuse(nl.out_of_scope)
        # --- the fundamental: one coherent, polarized TEM00 line of known power with a Gaussian state
        if not known:
            if pk.bulk_loss_unknown or pk.conversion_loss_unknown:
                unknown_absorption("upstream bulk absorption is not established, so the fundamental power entering the crystal "
                                   "and its second-harmonic power are unknown")
                return transmitted, False, ()
            return refuse("the fundamental power entering the crystal is not established; an upper bound on it does not "
                          "determine the second-harmonic power")
        if pk.polarization_open:
            return refuse("the fundamental's polarization is not known here")
        if any(w.mode == uniaxial.AXIAL for w, _ in transmitted):
            return refuse("the fundamental travels along the crystal's optic axis, where its ordinary and extraordinary waves are one "
                          "wave: the model converts a fundamental split into the two waves")
        # (the beam's power is out of model scope behind these surfaces -- part of it met an element its chief ray misses, a
        # density or transmission that varies across it, an absorbing plane crossed beside it, an earlier conversion out of
        # scope: the power entering is its chief ray's, not the light's, so no conversion is computed from it)
        scoped_by = pk.scope_behind()
        scope_reason = (f"the fundamental's power entering the crystal is out of model scope behind {', '.join(scoped_by)} "
                        "(power_out_of_scope_at): the power that enters is not computed, and the harmonic grows with its square"
                        ) if scoped_by else None
        if converting_W <= 0.0:  # (none of the fundamental is in the converting waves: nothing is generated)
            if scope_reason is not None:
                return refuse(scope_reason)
            self.out.nonlinear_conversions.append(NonlinearConversionResult(status=Status.PASS, harmonic_power_W=0.0,
                                                                            conversion_efficiency=0.0, **base))
            return transmitted, False, ()
        if n_lines > 1 or pk.src.polarization_component is not None:
            return refuse("the fundamental is a mixture of mutually incoherent parts (spectral lines or polarization components of "
                          "one source): the harmonic of a mixture is not the sum of its parts' harmonics, and sum-frequency mixing "
                          "between lines is not modelled")
        if pk.chief_obstructed or pk.sampling is not None or not pk.gstate.valid:
            return refuse("the fundamental beam has no valid Gaussian state here (the conversion is computed for a Gaussian beam)")
        if max(pk.gstate.m2x, pk.gstate.m2y) > 1.0 + cfg.nonlinear_beam_quality_tol:
            return refuse(f"the fundamental's M^2 ({max(pk.gstate.m2x, pk.gstate.m2y):.4g}) exceeds 1 + "
                          f"{cfg.nonlinear_beam_quality_tol:g}: the conversion is computed for a TEM00 beam")
        # --- conditions under which the harmonic is generated but its power is not the model's (the beam is still traced)
        reasons = [] if scope_reason is None else [scope_reason]
        if pk.spectral_index >= n_lines:
            reasons.append(f"the light entering is the second harmonic of {pk.src.source_id}#{pk.spectral_index - n_lines} generated "
                           "upstream: a cascaded conversion (with its fundamental possibly entering too: sum-frequency mixing, and the "
                           "coherent addition of the harmonics) is not modelled")
        if pk.harmonic_at:
            reasons.append(f"this light already generated a second harmonic at {', '.join(pk.harmonic_at)} that travels with it: "
                           "the harmonic generated here adds to it coherently (cascaded crystals, a second pass), which is not modelled")
        pulse = getattr(pk.src, "pulse", None)
        if pulse is not None:
            reasons.append(f"the source is pulsed ({pulse[1]:.3g} s pulses at {pulse[0]:.3g} Hz): the conversion of a pulse train "
                           "follows its peak power and pulse shape (and, for short pulses, its bandwidth and the group-velocity "
                           "mismatch), not the average power the continuous-wave model uses")
        k_a, wave_a, j_a = by_mode[modes[0]]
        _k_b, wave_b, _j_b = by_mode[modes[1]]
        # --- the harmonic wave and the phase mismatch across the slab
        crystal_h, issue = crystal_optics.crystal_at(self.scene, self.library, self.crystals, medium, h_wavelength, location)
        if crystal_h is None:
            return refuse(f"the crystal's indices are not stated at the harmonic wavelength {h_wavelength:g} nm"
                          + (f" ({issue.message})" if issue is not None else ""))
        tol = cfg.zero_vector_tol
        root2 = math.sqrt(2.0)
        rows = np.arange(kt.shape[0])
        pupil = (rows >= 1) & (rows <= pk.pupil_total)
        kt_h = np.where(pupil[:, None], kt[0] + (kt - kt[0]) / root2, kt)
        waves_h = uniaxial.outgoing(kt_h, normal, crystal_h, None, mode_h, True, s_rows, tol)
        if not bool(waves_h.ok[0]):
            return refuse("no harmonic wave propagates into the crystal at this angle")
        k0 = 2.0 * math.pi / (pk.wavelength_nm * NM_TO_MM)
        n_hat = normal[0]

        def across(waves: Waves) -> float:
            return float(dot(waves.K[0], n_hat))

        def grating(temperature: float | None) -> float:
            if spec.qpm_period_um is None:
                return 0.0
            period = spec.qpm_period_um
            if state is not None:
                t = state.temperature_c if temperature is None else temperature
                period = period * (1.0 + state.thermal_expansion_per_K * (t - state.reference_temperature_c))
            return shg.grating_wavenumber_per_mm(period, spec.qpm_order)

        dk_z = k0 * (2.0 * across(waves_h) - across(wave_a) - across(wave_b)) - grating(None)
        phase = dk_z * thickness / 2.0
        k_drive = wave_a.K[0] + wave_b.K[0]
        k_hat = k_drive / math.sqrt(float(dot(k_drive, k_drive)))
        path = thickness / float(dot(k_hat, n_hat))
        dk_path = 2.0 * phase / path

        # --- walk-off (per unit path, transverse to the driving wave normal) and the Gaussian beam in the crystal
        def drift(waves: Waves) -> Array:
            ray = waves.S[0]
            return ray / float(dot(ray, k_hat)) - k_hat

        s_a, s_b, s_h = drift(wave_a), drift(wave_b), drift(waves_h)
        walk_vector = (s_a + s_b) / 2.0 - s_h
        g_a, _per_mm = crystal_optics.crystal_gaussian(self.cfg, pk, surf, wave_a, crystal, None, error_mm)
        if not g_a.valid:
            return refuse(f"the fundamental beam has no valid Gaussian state in the crystal ({g_a.reason_text})")
        axes = (g_a.bx, g_a.by)
        walk = (float(dot(walk_vector, axes[0])), float(dot(walk_vector, axes[1])))
        pair = (float(dot(s_a - s_b, axes[0])), float(dot(s_a - s_b, axes[1]))) if two_waves else (0.0, 0.0)
        rayleigh = (g_a.rayleigh("x"), g_a.rayleigh("y"))
        offset = (g_a.waist_distance("x"), g_a.waist_distance("y"))
        waist = (g_a.waist_radius("x"), g_a.waist_radius("y"))
        walk_size = math.sqrt(float(dot(walk_vector, walk_vector)))
        walkoff_mrad = float(exact_atan2(np.array([walk_size]), np.array([1.0]))[0]) * RAD_TO_MRAD
        # --- the coefficient: stated, or the d tensor contracted with the traced waves' electric fields
        if spec.d_tensor_pm_per_V is not None:
            d_eff = shg.d_eff_from_tensor(spec.d_tensor_pm_per_V, nl.frame, waves_h.field_axis()[0], wave_a.field_axis()[0],
                                          wave_b.field_axis()[0])
        else:
            d_eff = float(spec.d_eff_pm_per_V)
        if spec.qpm_period_um is not None:
            d_eff = d_eff * 2.0 / (spec.qpm_order * math.pi)
        n_a = math.sqrt(float(dot(wave_a.K[0], wave_a.K[0])))
        n_b = math.sqrt(float(dot(wave_b.K[0], wave_b.K[0])))
        n_h = math.sqrt(float(dot(waves_h.K[0], waves_h.K[0])))
        coupling = shg.coupling_per_W(pk.wavelength_nm, d_eff, n_a, n_b, n_h)
        evaluator = self.library.evaluator(medium)
        unstated = self.library.loss_unstated(medium)
        missing_loss = tuple(wavelength for wavelength in (pk.wavelength_nm, h_wavelength)
                             if unstated or not evaluator.loss_established(wavelength))
        if missing_loss and coupling > 0.0:
            if reasons:
                return refuse("; ".join(reasons))
            wavelengths = ", ".join(f"{wavelength:g} nm" for wavelength in missing_loss)
            reason = (f"bulk absorption in {surf.owner_id} is not established at {wavelengths}; it changes the coherent "
                      "addition of the harmonic generated along the crystal and the power drawn from the pump")
            unknown_absorption(reason, missing_loss)
            return transmitted, False, modes
        # the crystal's attenuation along each wave's ray (as the tracer applies it: exp(-alpha x ray length) in power)
        # (a spectral loss: the fundamental's and the harmonic's own coefficients; a scalar one: the same for both)
        alpha = self.accounting.extinction(pk, medium)
        alpha_h = self.accounting.extinction(pk, medium, h_wavelength) if evaluator.spectral_loss else alpha
        absorption = (0.0, 0.0)
        transmit_h = 1.0
        if alpha > 0.0 or alpha_h > 0.0:
            def ray_length(waves: Waves) -> float:
                return thickness / abs(float(dot(waves.S[0], n_hat)))

            length_h = ray_length(waves_h)
            absorption = (alpha * (ray_length(wave_a) + ray_length(wave_b)) / (2.0 * path), alpha_h * length_h / (2.0 * path))
            amplitude_h = float(exact_exp(np.array([-0.5 * alpha_h * length_h]))[0])
            transmit_h = amplitude_h * amplitude_h
        absorbing = absorption != (0.0, 0.0)
        focused = spec.focusing == "boyd_kleinman"
        rule = self.quad_rule_nl if self.quad_rule_nl is not None else gauss_legendre_rule(shg.PANEL_NODES)
        tol_q = cfg.nonlinear_quadrature_rel_tol

        def integrate(mismatch: float, follow_focus: bool, loss: tuple[float, float]) -> shg.Overlap:
            return shg.overlap_factor(path, mismatch, rayleigh, offset, waist, walk, pair, follow_focus, rule, tol_q, loss, cfg=cfg)

        overlap = integrate(dk_path, focused, absorption)
        focused_here = focused  # (the result taken: the focused one in boyd_kleinman, or near a tuning-curve zero)
        near_error = None
        if not focused:
            exact = integrate(dk_path, True, absorption)
            # (relative to the larger of the focused value and the focused value at phase matching: near a zero of the tuning
            # curve the harmonic is a negligible part of what the crystal gives)
            peak = exact.value if dk_path == 0.0 else integrate(0.0, True, absorption).value
            if exact.value > 0.0 and exact.value >= peak:
                near_error = abs(overlap.value / exact.value - 1.0)
            elif peak > 0.0:
                near_error = abs(overlap.value - exact.value) / peak
                if near_error <= cfg.nonlinear_focusing_rel_tol and \
                        abs(overlap.value - exact.value) > cfg.nonlinear_focusing_rel_tol * exact.value:
                    # near a zero of the tuning curve: the near-field value is close to the focused one against what the crystal
                    # gives at phase matching, but not against itself -- there the focusing fills the zero, and the harmonic is
                    # the focused result (the near-field one would be graded as a value it is not)
                    focused_here = True
                    overlap = exact
        power_a = p_a if two_waves else converting_W
        power_b = p_b if two_waves else converting_W
        harmonic_W = shg.harmonic_power_W(coupling, power_a, power_b, two_waves, path, waist[0], waist[1], overlap.value)
        exit_W = harmonic_W
        if absorbing:  # (the depletion estimate and power check use the lossless reference model)
            clear = integrate(dk_path, focused_here, (0.0, 0.0))
            harmonic_W = shg.harmonic_power_W(coupling, power_a, power_b, two_waves, path, waist[0], waist[1], clear.value)
        depletion = shg.depletion_estimate(harmonic_W / converting_W, power_a, power_b, two_waves)
        quadrature = overlap.quadrature_error / overlap.value if overlap.value > 0.0 else 0.0
        plane = shg.plane_factor(phase)
        angular, temperature_w, spectral = acceptance(self.scene, self.library, self.cfg, medium, k_hat, modes, mode_h, path, pk.wavelength_nm, grating)
        b_min = 2.0 * min(rayleigh)
        coherence = line_coherence_length_mm(pk.src, pk.spectral_index)
        if coherence is not None:  # a line of stated width: sinc^2 averaged over it against its centre's
            fwhm = shg.COHERENCE_PER_LINEWIDTH * pk.wavelength_nm * pk.wavelength_nm * NM_TO_MM / coherence
            average = line_average(self.scene, self.library, medium, k_hat, modes, mode_h, path, pk.wavelength_nm, grating, phase, fwhm, rule)
            if average is None:
                reasons.append(f"the crystal's indices are not stated over the fundamental line's width ({fwhm:.3g} nm FWHM), so "
                               "its effect on the phase matching is not known")
            else:
                # (relative to the larger of the two: the centre's value is graded, so near a zero of the tuning curve the line's
                # average must agree with it, not merely be small against the phase-matched value. Where the near-field run reports
                # the focused value that fills a zero (``focused_here``) that value is graded, not the near-field sinc^2 there: its
                # scale is its share of the focused value at phase matching, in the same units as the sinc^2 average)
                centre = plane
                if focused_here and not focused and peak > 0.0:
                    centre = max(plane, overlap.value / peak)
                spread = abs(average - plane) / max(centre, average) if max(centre, average) > 0.0 else 0.0
                if spread > cfg.nonlinear_linewidth_rel_tol:
                    reasons.append(f"the fundamental line's width ({fwhm:.3g} nm FWHM; spectral acceptance "
                                   + ("not defined" if spectral is None else f"{spectral:.3g} nm")
                                   + f") changes the phase-matching factor sinc^2(dk L / 2) averaged over the line by {spread:.3g}, "
                                   f"more than {cfg.nonlinear_linewidth_rel_tol:g}: the conversion is computed for one frequency")
        if depletion > cfg.nonlinear_depletion_rel_tol:
            reasons.append(f"the undepleted-pump result overstates the harmonic by an estimated {depletion:.3g} of it, more than "
                           f"{cfg.nonlinear_depletion_rel_tol:g} (conversion efficiency {harmonic_W / total_W:.3g}): pump depletion "
                           "is not modelled")
        if near_error is not None and near_error > cfg.nonlinear_focusing_rel_tol:
            reasons.append(f"the beam's radius changes along the crystal (L/b = {path / b_min:.3g}): the near-field result differs "
                           f"from the focused one by {near_error:.3g}, more than {cfg.nonlinear_focusing_rel_tol:g} (boyd_kleinman "
                           "focusing follows it for one fundamental wave)")
        quadrature_facts = {}
        if quadrature > cfg.nonlinear_focusing_rel_tol:
            setting, limit = shg.panel_budget(walk, cfg)
            quadrature_facts = dict(setting=setting, panel_limit=limit, nodes_per_axis=overlap.nodes,
                                    quadrature_error=quadrature, nonlinear_focusing_rel_tol=cfg.nonlinear_focusing_rel_tol)
            reasons.append(f"the overlap integral did not converge (its last two values differ by {quadrature:.3g} of it)")
        available = converting_W if not two_waves else 2.0 * min(p_a, p_b)
        if harmonic_W >= available:
            reasons.append("the undepleted-pump harmonic power reaches the power of the converting fundamental")
            harmonic_W = available / 2.0
            exit_W = min(exit_W, harmonic_W)
        if absorbing:  # (the power the traced harmonic starts with: it reaches the exit face with exit_W)
            harmonic_W = min(exit_W / transmit_h, available / 2.0)
        efficiency = exit_W / total_W
        # --- energy: the converting waves give up the harmonic power (two waves: half each, one photon of each per pair)
        updated = list(transmitted)
        if two_waves:
            for mode in modes:
                k, waves, jones = by_mode[mode]
                p = power(jones)
                updated[k] = (waves, jones * math.sqrt(max(p - harmonic_W / 2.0, 0.0) / p))
        else:
            updated[k_a] = (wave_a, j_a * math.sqrt(max(p_a - harmonic_W, 0.0) / p_a))
        self.accounting.flow(pk, SINK_NONLINEAR_CONVERSION, harmonic_W, surf, "second_harmonic")
        self.accounting.children_W += harmonic_W  # (booked here: not a loss of the interface)
        if reasons:
            report(reasons, **quadrature_facts)
        # --- the harmonic beam
        child_id = self.harmonic_child(pk, surf, medium, h_index, h_wavelength, harmonic_W, crystal_h, waves_h, g_a, walk_vector,
                                        path, normal, pupil)
        entry = self.generated.setdefault((pk.src.source_id, h_index),
                                           [pk.src.owner_id, h_wavelength, 0.0, f"{pk.src.source_id}#{pk.spectral_index}"])
        entry[2] += harmonic_W
        scoped = bool(reasons)
        self.out.nonlinear_conversions.append(NonlinearConversionResult(
            status=Status.OUT_OF_MODEL_SCOPE if scoped else Status.PASS, reason="; ".join(reasons) or None,
            harmonic_path_id=child_id, harmonic_power_W=None if scoped else exit_W,
            conversion_efficiency=None if scoped else efficiency, d_eff_pm_per_V=d_eff, delta_k_per_mm=dk_z,
            phase_mismatch_rad=phase, plane_wave_factor=plane, overlap_factor=overlap.value, focusing_parameter=path / b_min,
            walkoff_mrad=walkoff_mrad, depletion_estimate=depletion, near_field_error=near_error, quadrature_error=quadrature,
            angular_acceptance_mrad=angular, temperature_acceptance_K=temperature_w, spectral_acceptance_nm=spectral,
            path_length_mm=path, **base))
        return updated, harmonic_W > 0.0, ()

    def harmonic_child(self, pk: _Packet, surf: SurfaceG, medium: str, index: int, wavelength_nm: float, power_W: float,
                        crystal: Crystal, waves: Waves, g_f: GState, walk: Array, path: float, normal: Array,
                        pupil: NDArray[np.bool_]) -> str | None:
        """Queue the harmonic beam generated at ``surf`` (``SecondHarmonic.generate``) and return its path id (``None``: the trace
        budget refused it; its power is booked to the harmonic line's ``PATH_LIMIT``). Its rays are the fundamental's, with the
        pupil rays drawn in toward the chief ray by ``1/sqrt 2`` in position and in transverse wave vector (the harmonic of a
        Gaussian beam is a Gaussian beam of the same reduced q-parameter and ``1/sqrt 2`` of its radius; a pupil ray's optical
        path from the chief ray's scales by ``1/2`` on that wavefront); its rays start on the line of the harmonic's power
        centroid (half the walk-off across the crystal from the driving beam's ray); its Gaussian state is the fundamental's
        reduced q-parameter with ``M^2 = 1``, unless walk-off widens the harmonic beyond ``nonlinear_harmonic_gaussian_rel_tol``
        (``HARMONIC_BEAM_NOT_GAUSSIAN``)."""
        cfg = self.cfg
        if not self.paths.schedule.reserve_branch(pk.path_id, pk.src.source_id):
            self.out.power_flows.append(PowerFlow(SINK_PATH_LIMIT, power_W, pk.src.source_id, index, wavelength_nm, None,
                                                  surf.surface_id, surf.owner_id, "second_harmonic"))
            return None
        root_f = root_path_id(pk.src.source_id, pk.spectral_index, pk.src.polarization_component)
        root_h = root_path_id(pk.src.source_id, index, pk.src.polarization_component)
        child = pk.fork(child_path_id(root_h + pk.path_id[len(root_f):], root_h, pk.children), surf.surface_id, "second_harmonic")
        child.interactions = pk.interactions + 1
        pk.children += 1
        root2 = math.sqrt(2.0)
        o = np.where(pupil[:, None], pk.o[0] + (pk.o - pk.o[0]) / root2, pk.o)
        ray = waves.S[0]
        shift = walk * (path / 2.0)
        shift = shift - ray * (float(dot(shift, normal[0])) / float(dot(ray, normal[0])))
        child.o = o + shift
        child.opl = np.where(pupil, pk.opl[0] + (pk.opl - pk.opl[0]) / 2.0, pk.opl)
        alive = pk.alive & waves.ok
        child.d = np.where(alive[:, None], waves.S, pk.d)
        child.e1 = np.where(alive[:, None], waves.e1, pk.e1)
        child.e2 = np.where(alive[:, None], waves.e2, pk.e2)
        child.alive = alive
        child.spectral_index, child.wavelength_nm = index, wavelength_nm
        child.power0_W = power_W
        child.jones = uniaxial.mode_jones(waves, np.ones(waves.K.shape[0], dtype=np.complex128))
        child.medium, child.n = medium, float(waves.ray_index[0])
        index_h, per_mm = uniaxial.gaussian_index(crystal, waves, None)
        scale = index_h / g_f.n
        gstate = g_f.with_(wavelength_nm=wavelength_nm, n=index_h, qx=g_f.qx * scale, qy=g_f.qy * scale, m2x=1.0, m2y=1.0)
        widening = max((float(dot(walk, b)) * path / gstate.waist_radius(a)) ** 2 / 3.0 for a, b in (("x", gstate.bx), ("y", gstate.by)))
        if widening > cfg.nonlinear_harmonic_gaussian_rel_tol:
            gstate = gstate.invalidated(
                ErrorCode.HARMONIC_BEAM_NOT_GAUSSIAN,
                f"Harmonic walk-off widens the beam by about {widening:.3g}, above {cfg.nonlinear_harmonic_gaussian_rel_tol:g}, "
                "so the trace retains its power without a Gaussian state.",
                walkoff_widening=widening, nonlinear_harmonic_gaussian_rel_tol=cfg.nonlinear_harmonic_gaussian_rel_tol)
        child.gstate = gstate
        child.gaussian_error_mm = 0.0
        child.crystal = _CrystalLeg(waves.mode, crystal, waves.K, waves.ray_index, uniaxial.ray_group(crystal, waves), per_mm,  # type: ignore[arg-type]
                                    float(pk.length[0]))
        if child.launch_spread is not None:
            child.launch_spread = (child.launch_spread[0] / root2, child.launch_spread[1] / root2)
        child.lineage.append(f"{surf.surface_id}:{crystal_optics.crystal_event('second_harmonic', waves)}")
        if self.paths.recorder is not None:
            self.paths.recorder.packet_started(child, surf.surface_id)
            self.paths.recorder.branch_spawned(pk, child)
        if self.accounting.spent(child):
            self.paths.finish(child, ZERO_POWER, surf.surface_id)
        else:
            self.paths.enqueue(child)
        return child.path_id
