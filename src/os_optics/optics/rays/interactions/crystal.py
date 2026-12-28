"""Match uniaxial crystal eigenwaves and transport their polarization across a crystal face."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from ....config import NumericalConfig
from ....errors import ErrorCode, Status, ValidationIssue, make_issue
from ....math.exact_linalg import CArray, cmul, cvdot, power2
from ....math.exact_trig import exp_float, incidence_deg
from ....math.vectors import dot
from ....scene.model import EmitterG, InteractionG, Scene, SurfaceG, line_coherence_length_mm
from ....units import NM_TO_MM
from ...gaussian import GState, apply_grating, propagate
from ...materials.coatings import CoatingCoefficients
from ...materials.library import MaterialLibrary
from ...polarization import crystal_interface, field_3d, fresnel, s_axis, uniaxial
from ...polarization.phases import PhaseValues, coated_interface
from ...polarization.uniaxial import Crystal, Waves
from ...surfaces import Hits
from ..held import index_point
from ..operations import PacketOperations, TraceAccounting
from ..packet import _CrystalLeg, _Packet, _Twin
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

Array = NDArray[np.float64]
#: The waves leaving a face on one side, each with its Jones vectors (rows).
LeavingWaves = list[tuple[Waves, CArray]]

#: By how much (share of the incident power) a bare crystal face's solved powers may miss the incident power (their rounding,
#: about 1e-15, grows where two evanescent waves of a crystal nearly coincide).
FACE_BALANCE_TOL = 1e-9
#: The thickest layer between two crystal faces whose interference a run states (mm: the most a joint's cement layer may have),
#: and how far (1 - |cosine|) its faces may be from parallel (as a joint's).
THIN_LAYER_MM = 1.0
PARALLEL_TOL = 1e-12
#: How far (1 - |cosine|: 0.01 rad) a plate's faces may be from parallel for its two waves to leave it as one beam: a wedge turns
#: them apart by about the wedge times the difference of their indices, at most 1.7 mrad in calcite.
PLATE_PARALLEL_TOL = 5e-5


@dataclass
class _LayerRange:
    """What a run states of the interference in a thin layer for one beam that crosses it, over the source's spectral lines."""

    path_id: str
    near_id: str
    medium: str
    thickness_mm: float
    round_trip_mm: float
    low: float
    high: float
    wavelengths_nm: list[float]


@dataclass(frozen=True)
class _CrossTerm:
    """The largest cross term met at a face two coherent waves leave with fields that are not orthogonal."""

    share: float
    aoi_deg: float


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
    diattenuating surface, which this rule meets there). Two waves the first face after their split finds apart (a
    displacer's separated beams, waves a prism's inclined face sends different ways: ``CrystalInteractions._twins_apart``) are
    no longer twins and are traced as two beams; everywhere else the two are taken as overlapping."""
    if not pk.coherent_twin or bounding or not (diattenuation * pk.power0_W > accounting.negligible_level(pk)):
        return
    twins_mixed(accounting, pk, surf, what)


def twins_mixed(accounting: TraceAccounting, pk: _Packet, surf: SurfaceG, what: str | None = None) -> None:
    """``pk`` is one of two coherent crystal waves of an earlier split (``_Packet.coherent_twin``) and ``surf`` splits it
    again into two waves: its twin, split there too, feeds the same two waves, and the light leaving in each is their
    fields added with a relative phase the trace does not carry (the two waves stay one coherent field: along the optic
    axis, or near it, their phase indices differ by about ``(n_o - n_e) theta^2``). Adding their powers is no bound of the
    light's: from here on the power is out of model scope (``power_scope``, an ``OUT_OF_MODEL_SCOPE`` issue). A face that
    sends each wave into one wave of the next crystal (a Wollaston or Rochon prism in its own plane) mixes nothing; nor does one
    that meets the two apart (``CrystalInteractions._twins_apart``)."""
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


def overlap_bound(offset: float, radius_a: float, radius_b: float) -> float:
    """At most how much two unit fields overlap (``|<u_a, u_b>|``) whose magnitudes are Gaussians ``exp(-|x - c|^2 / w(x)^2)``, of
    radii ``w`` at most ``radius_a`` and ``radius_b`` along every direction, with centres ``offset`` apart: the overlap of their
    magnitudes, which bounds that of the fields, is at most ``exp(-offset^2 / (radius_a^2 + radius_b^2))`` (for radii ``A``, ``B``
    along two axes it is ``prod sqrt(2 A B / (A^2 + B^2)) exp(-offset^2 / (A^2 + B^2))``, every factor at most the bound's). It
    holds alike for two footprints on one plane and for two plane-wave spectra over their tangential wave vectors."""
    if radius_a <= 0.0 or radius_b <= 0.0:
        return 1.0
    return exp_float(-offset * offset / (radius_a * radius_a + radius_b * radius_b))


def spectrum_spread(g: GState) -> float | None:
    """The widest half width (1/e of the amplitude, in the trace's wave-vector units of ``k0 = 2 pi / lambda``) of the plane-wave
    spectrum of the Gaussian beam ``g``, across its direction: ``2 / (k0 w0)`` = ``lambda / (pi w0)``, ``w0`` its smaller waist radius
    (``None``: no valid state, or a beam of M^2 above 1, which is not one Gaussian)."""
    if not g.valid or g.m2x != 1.0 or g.m2y != 1.0:
        return None
    waist = min(g.waist_radius("x"), g.waist_radius("y"))
    return g.wavelength_nm * NM_TO_MM / (math.pi * waist) if waist > 0.0 else None


def footprint_radius(g: GState, ray: Array, normal: Array) -> float | None:
    """The largest radius (1/e^2) of the footprint the Gaussian beam ``g`` along ``ray`` leaves on a plane of unit ``normal``: its
    larger radius across the ray, stretched by the plane's obliquity (``None``: no valid state, M^2 above 1, or a ray along the
    plane)."""
    if not g.valid or g.m2x != 1.0 or g.m2y != 1.0:
        return None
    cos_ray = abs(float(ray[0] * normal[0] + ray[1] * normal[1] + ray[2] * normal[2]))
    return max(g.radius("x"), g.radius("y")) / cos_ray if cos_ray > 0.0 else None


def _twin_of(other: _Packet, owner: _Packet, surf: SurfaceG, normal: Array, spread: float | None) -> _Twin:
    """What ``owner``, one of two crystal waves ``surf`` split the light into, keeps of ``other``, the other one, for the next face."""
    assert other.crystal is not None
    return _Twin(surf.surface_id, other.medium, len(owner.lineage), other.o[0].copy(), other.d[0].copy(), other.crystal.wave[0].copy(),
                 other.gstate, other.gaussian_error_mm, other.crystal.gaussian_error_per_mm, spread, normal[0].copy())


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
    #: What ``report`` states when the trace ends: per face, source and beam (the events of its path) the interference of the thin
    #: layer it crossed; per face the largest cross term of two overlapping waves
    layer_ranges: dict[tuple[str, str, tuple[str, ...]], _LayerRange] = field(default_factory=dict)
    cross_terms: dict[str, _CrossTerm] = field(default_factory=dict)

    def _bare_waves(self, pk: _Packet, before: Crystal | None, after: Crystal | None, n_after: float | None, normal: Array,
                    k_in: Array, kt: Array, s: Array, k_hat: Array) -> tuple[LeavingWaves, LeavingWaves, Array]:
        """The transmitted and the reflected waves of an uncoated face and their fields from Maxwell's boundary conditions
        (``optics/polarization/crystal_interface.py``), exact for plane waves at any direction of the optic axes, and per ray by how much
        the face's powers miss the incident power (rounding; more where the solution is ill-conditioned)."""
        tol = self.cfg.zero_vector_tol

        beyond = crystal_interface.leaving(kt, normal, s, after, n_after, True, tol)
        back = crystal_interface.leaving(kt, normal, s, before, pk.n, False, tol)
        if pk.crystal is not None and pk.crystal.mode == uniaxial.EXTRAORDINARY:
            field = field_3d(pk.jones, pk.e1, pk.e2)
            weight = crystal_interface.wave_weight(k_in, pk.e2, normal)
        else:  # (the field is transverse to the wave normal)
            j_s, j_p, p_in = uniaxial.transverse_field(field_3d(pk.jones, pk.e1, pk.e2), k_hat, s, tol)
            field = j_s[:, None] * s + j_p[:, None] * p_in
            weight = np.abs(dot(k_in, normal))
        solved = crystal_interface.solve(field, k_in, weight, normal, s, crystal_interface.side(beyond, kt, normal, s, after, n_after, True),
                                         crystal_interface.side(back, kt, normal, s, before, pk.n, False))

        def fields(waves: list[Waves], amplitudes: CArray) -> LeavingWaves:
            out: LeavingWaves = []
            for k, wave in enumerate(waves):
                pk.alive = pk.alive & (wave.ok == bool(wave.ok[0]))
                if bool(wave.ok[0]):
                    out.append((wave, amplitudes if len(waves) == 1 else uniaxial.mode_jones(wave, amplitudes[:, k])))
            return out

        return fields(beyond, solved.transmitted), fields(back, solved.reflected), solved.balance

    def _coated_waves(self, pk: _Packet, before: Crystal | None, after: Crystal | None, n_after: float | None, normal: Array,
                      kt: Array, s: Array, k_hat: Array, k_size: Array, cos_i: Array, cc: CoatingCoefficients,
                      ph: PhaseValues | None) -> tuple[LeavingWaves, LeavingWaves]:
        """The transmitted and the reflected waves of a coated face and their fields by the per-wave rule: the coating states s
        and p powers, not its layers, so its boundary conditions cannot be solved (``optics/polarization/uniaxial.py``)."""
        tol = self.cfg.zero_vector_tol
        j_s, j_p, p_in = uniaxial.transverse_field(field_3d(pk.jones, pk.e1, pk.e2), k_hat, s, tol)
        k_ref = k_hat - (2.0 * dot(k_hat, normal))[:, None] * normal  # the incident wave normal mirrored in the face
        p_ref = np.cross(k_ref, s)
        floor = np.maximum(cos_i, np.finfo(float).tiny)
        transmitted: LeavingWaves = []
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
            if not chief_tir:
                tau_s, tau_p, r_s, r_p = coated_interface(cc.rs, cc.rp, cc.ts, cc.tp, tau_s, tau_p, r_s, r_p, ph)
            if not chief_tir:
                transmitted.append((waves, np.stack([cmul(tau_s, j_s), cmul(tau_p, j_p)], axis=1)))
            field_ref = cmul(r_s, j_s)[:, None] * s + cmul(r_p, j_p)[:, None] * p_ref
        else:
            extraordinary = uniaxial.outgoing(kt, normal, after, None, uniaxial.EXTRAORDINARY, True, s, tol)
            u_o, u_e = uniaxial.split_axes(ordinary.e1, k_hat, s, tol)  # type: ignore[union-attr]
            field_ref = np.zeros((kt.shape[0], 3), dtype=np.complex128)
            reflected_W = np.zeros(kt.shape[0])
            for waves, u in ((ordinary, u_o), (extraordinary, u_e)):
                x, c_s, c_p = uniaxial.along(j_s, j_p, s, p_in, u)
                index = np.where(waves.ok, np.sqrt(dot(waves.K, waves.K)), k_size)
                fr = fresnel(k_size, index, floor)
                _ts, _tp, r_s, r_p = coated_interface(cc.rs, cc.rp, cc.ts, cc.tp, fr.tau_s, fr.tau_p, fr.r_s, fr.r_p, ph)
                share_t = np.where(waves.ok, c_s * c_s * cc.ts + c_p * c_p * cc.tp, 0.0)
                # (an evanescent wave reflects its whole part, with a phase the model does not resolve)
                share_r = np.where(waves.ok, c_s * c_s * cc.rs + c_p * c_p * cc.rp, 1.0)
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
        reflected: LeavingWaves = []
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
        return transmitted, reflected

    def _entered_by(self, pk: _Packet, n_hat: Array, tol: float) -> tuple[SurfaceG, str] | None:
        """The plane surface the light last met and what it did there (its lineage event), if that surface is parallel (1 - |cosine|
        within ``tol``) to the face of normal ``n_hat`` it meets now."""
        crossed = next((step for step in reversed(pk.lineage) if not step.endswith(":observe")), None)
        if crossed is None:
            return None
        surface_id, event = crossed.rsplit(":", 1)
        index = self.scene.surface_index.get(surface_id)
        if index is None:
            return None
        face = self.scene.surfaces[index]
        return (face, event) if face.geometry == "plane" and abs(float(dot(face.normal, n_hat))) >= 1.0 - tol else None

    def _twin_overlap(self, pk: _Packet, surf: SurfaceG, n_after: float, normal: Array, kt: Array, s: Array, aoi_deg: float) -> None:
        """One of the two coherent waves of an earlier split leaves a crystal plate obliquely through a bare face into an
        isotropic medium: its twin leaves along the same direction (within the turn of a small wedge), and unless the axis lies in or across the plane of
        incidence the two fields are not orthogonal, so the light's power differs from the sum of the two by a cross term of
        unknown phase. Warned once per face (``report``) with the most it may be for any beam met there, the overlap of the two unit
        fields (a share of the two powers' sum)."""
        assert pk.crystal is not None
        if self.bounding or self._entered_by(pk, normal[0], PLATE_PARALLEL_TOL) is None:
            return
        tol, before = self.cfg.zero_vector_tol, pk.crystal.crystal
        kt, normal, s = kt[:1], normal[:1], s[:1]
        sides = (crystal_interface.side(crystal_interface.leaving(kt, normal, s, None, n_after, True, tol), kt, normal, s, None, n_after, True),
                 crystal_interface.side(crystal_interface.leaving(kt, normal, s, before, None, False, tol), kt, normal, s, before, None, False))
        fields = []
        for wave in crystal_interface.leaving(kt, normal, s, before, None, True, tol):  # (the waves travelling toward the face)
            axis = wave.field_axis()
            weight = crystal_interface.wave_weight(wave.K, axis, normal)
            fields.append(crystal_interface.solve(axis.astype(np.complex128), wave.K, weight, normal, s, *sides).transmitted[0])
        if len(fields) < 2:
            return
        size = math.sqrt(power2(fields[0]) * power2(fields[1]))
        cross_term = cvdot(fields[0], fields[1])
        share = math.sqrt(cross_term.real * cross_term.real + cross_term.imag * cross_term.imag) / size if size > 0.0 else 0.0
        if share * pk.power0_W <= self.accounting.negligible_level(pk):
            return
        held = self.cross_terms.get(surf.surface_id)
        if held is None or share > held.share:
            self.cross_terms[surf.surface_id] = _CrossTerm(share, aoi_deg)

    def _within(self, g: GState, error_mm: float) -> bool:
        """Whether the Gaussian state ``g`` of a crystal wave is valid and its reduced q error ``error_mm`` within
        ``birefringent_gaussian_rel_tol`` of its reduced Rayleigh range (``crystal_gaussian``)."""
        return g.valid and error_mm <= self.cfg.birefringent_gaussian_rel_tol * min(g.qx.imag, g.qy.imag) / g.n

    def _twins_apart(self, pk: _Packet, twin: _Twin, point: Array, normal: Array) -> bool:
        """``pk`` is one of two coherent crystal waves of the split ``twin`` records and meets the first face after it, in the crystal
        both travel in: whether the two are apart there. Both ran straight from the split point, so the other one's chief ray meets
        this face's plane at a known point, or not at all (it runs away from it). Two bounds of the overlap ``|<u_a, u_b>|`` of their
        fields on the face, each from Gaussian magnitudes (``overlap_bound``): their footprints on the face (both Gaussian states,
        the offset of the chief rays' points), and their plane-wave spectra over the face's tangential wave vector (the incident
        beam's spread on the split face, ``spectrum_spread``, widened by each wave's obliquity to it, ``1 / |S . N|``; the offset of
        the two waves' tangential wave vectors). Each wave the face sends on carries the two fields' cross term, at most that
        overlap times the sum of their powers: where it is at most the line's negligible level the two are apart, and each goes on
        as a beam of its own."""
        n_hat, split_normal = normal[0], twin.normal
        toward = float(dot(twin.ray, n_hat))
        reach = float(dot(point - twin.point, n_hat)) / toward if toward > 0.0 else -1.0
        if reach < 0.0:  # (the other wave runs away from this face: it does not meet it)
            return True
        if pk.gstate.truncated or twin.gstate.truncated:
            # A hard edge invalidates both Gaussian overlap bounds, even when q is still in scope.
            return False
        # (each width widened by the stated error of one Gaussian index in a crystal, birefringent_gaussian_rel_tol)
        margin = 1.0 + self.cfg.birefringent_gaussian_rel_tol
        bound = 1.0
        assert pk.crystal is not None
        g_twin = propagate(twin.gstate, reach)
        mine = footprint_radius(pk.gstate, pk.d[0], n_hat) if self._within(
            pk.gstate, pk.gaussian_error_mm + (float(pk.length[0]) - pk.crystal.start_length) * pk.crystal.gaussian_error_per_mm) else None
        theirs = footprint_radius(g_twin, twin.ray, n_hat) if self._within(
            g_twin, twin.gaussian_error_mm + reach * twin.gaussian_error_per_mm) else None
        if mine is not None and theirs is not None:
            offset = point - (twin.point + reach * twin.ray)
            bound = min(bound, overlap_bound(math.sqrt(float(dot(offset, offset))), margin * mine, margin * theirs))
        if twin.spread is not None:
            obliquity_mine = abs(float(dot(pk.d[0], split_normal)))
            obliquity_theirs = abs(float(dot(twin.ray, split_normal)))
            if obliquity_mine > 0.0 and obliquity_theirs > 0.0:
                step = pk.crystal.wave[0] - twin.wave
                tangential = step - float(dot(step, n_hat)) * n_hat
                bound = min(bound, overlap_bound(math.sqrt(float(dot(tangential, tangential))), margin * twin.spread / obliquity_mine,
                                                 margin * twin.spread / obliquity_theirs))
        return bound * pk.power0_W <= self.accounting.negligible_level(pk)

    def _layer_interference(self, pk: _Packet, surf: SurfaceG, after: Crystal, normal: Array, kt: Array, s: Array) -> None:
        """Light that crossed a thin isotropic layer (an air gap, a cement) between two parallel bare crystal faces enters the second
        crystal at ``surf``: the trace follows its single passage, so the run states between what factors the layer's
        interference may put the passed wave's power (``crystal_interface.layer_range``), once per layer, source and beam
        (``report``: the range over the source's spectral lines). Nothing for light below the line's negligible level, for light
        that was reflected in the layer (part of the interference), or where the line's coherence length is under a third of the
        layer's round trip (visibility below 1.3e-4)."""
        if self.bounding or isinstance(pk.src, EmitterG) or self.accounting.negligible(pk, pk.chief_power()):
            return
        n_hat = normal[0]
        entered = self._entered_by(pk, n_hat, PARALLEL_TOL)
        if entered is None or not entered[1].startswith("refract"):
            return
        face = entered[0]
        medium = face.medium_neg if face.medium_pos == pk.medium else face.medium_pos
        if medium not in self.scene.optic_axes or face.interaction.coating is not None or face.interaction.kind != "refract":
            return
        thickness = abs(float(dot(surf.origin - face.origin, n_hat)))
        if not 0.0 < thickness <= THIN_LAYER_MM:
            return
        # (the path difference between successive passages: 2 n d cos(theta) = 2 d K_n)
        round_trip = 2.0 * thickness * pk.n * float(dot(pk.d[0], n_hat))
        coherence = line_coherence_length_mm(pk.src, pk.spectral_index)
        if coherence is not None and round_trip > 3.0 * coherence:
            return
        behind, _issue = crystal_at(self.scene, self.library, self.crystals, medium, pk.wavelength_nm, f"surface:{surf.surface_id}")
        if behind is None:
            return
        tol = self.cfg.zero_vector_tol
        forth = crystal_interface.leaving(kt[:1], normal[:1], s[:1], None, pk.n, True, tol)[0]
        field = field_3d(pk.jones[:1], pk.e1[:1], pk.e2[:1])
        jones = np.array([second_harmonic._cdot(field, forth.e1)[0], second_harmonic._cdot(field, forth.e2)[0]])
        factors = crystal_interface.layer_range(jones, kt[:1], normal[:1], s[:1], pk.n, behind, after, tol)
        if factors is None:
            return
        low, high = factors
        held = self.layer_ranges.setdefault((surf.surface_id, pk.src.source_id, tuple(pk.lineage)), _LayerRange(
            pk.path_id, face.surface_id, pk.medium, thickness, round_trip, low, high, []))
        held.round_trip_mm = max(held.round_trip_mm, round_trip)
        held.low, held.high = min(held.low, low), max(held.high, high)
        if pk.wavelength_nm not in held.wavelengths_nm:
            held.wavelengths_nm.append(pk.wavelength_nm)

    def report(self) -> None:
        """State what the finished trace met at its crystal faces: the interference of each thin layer per beam, the largest cross
        term of the overlapping waves per face."""
        for surface_id, cross_term in self.cross_terms.items():
            self.accounting.issue(make_issue(
                ErrorCode.BIREFRINGENT_INTERFACE_APPROXIMATE, Status.WARNING,
                f"the two coherent waves of a crystal leave the face {surface_id}, met at up to {cross_term.aoi_deg:.3g} deg, along one direction "
                "with fields that are not orthogonal: where they overlap, the light's power differs from the sum of the two beams' "
                f"powers by up to {cross_term.share:.3g} of it",
                location=f"surface:{surface_id}", aoi_deg=cross_term.aoi_deg, warn_deg=self.cfg.birefringent_interface_warn_aoi_deg,
                cross_term_share_max=cross_term.share,
                suggested_action="turn the optic axis into the plane of incidence, or across it"))
        for (surface_id, _source, _beam), layer in self.layer_ranges.items():
            first, last = min(layer.wavelengths_nm), max(layer.wavelengths_nm)
            lines = "" if first == last else f" at each of its {len(layer.wavelengths_nm)} wavelengths ({first:.6g}-{last:.6g} nm)"
            waves = {"wavelength_nm": first} if first == last else {"wavelength_min_nm": first, "wavelength_max_nm": last}
            self.accounting.issue(make_issue(
                ErrorCode.CRYSTAL_LAYER_INTERFERENCE, Status.WARNING,
                f"beam {layer.path_id} crosses the {layer.thickness_mm:.4g} mm layer of {layer.medium} between the crystal faces "
                f"{layer.near_id} and {surface_id}: the run follows its single passage, and the interference of its reflections in the "
                "layer, which depends on the layer's thickness to a fraction of the wavelength, puts the beam's passed power between "
                f"{layer.low:.4g} and {layer.high:.4g} times the stated one{lines} (the full range where the light is coherent over "
                f"{layer.round_trip_mm:.4g} mm and its reflections overlap)",
                location=f"surface:{surface_id}", path_id=layer.path_id, **waves,
                surface_ids=[layer.near_id, surface_id], layer_thickness_mm=layer.thickness_mm, round_trip_path_mm=layer.round_trip_mm,
                power_factor_min=layer.low, power_factor_max=layer.high))
        self.cross_terms, self.layer_ranges = {}, {}

    def cross_face(self, pk: _Packet, surf: SurfaceG, h: Hits, inter: InteractionG, from_pos: bool, med_to: str) -> str | None:
        """A plane face with a uniaxial crystal on a side (``optics/polarization/uniaxial.py``): the light leaving it is up to
        two transmitted and two reflected plane waves -- one per isotropic medium, the ordinary and the extraordinary wave in
        a crystal -- each a beam of its own along its ray direction, with its share of the power. The packet goes on as the
        first transmitted wave that carries power above the line's negligible level (ordinary before extraordinary); the other transmitted wave is a branch
        (``birefringent_split``); the reflected waves are traced branches (``trace_fresnel_reflection``) or untraced light
        (``UNTRACED_REFLECTION``). Where no wave is transmitted, or a bare face transmits only below the negligible level (total
        internal reflection of the incident wave), the packet goes on as the first reflected wave and the others are branches. Light of a crystal on the far side whose wave is
        evanescent is reflected (its share of the face's reflection)."""
        cfg = self.cfg
        tol = cfg.zero_vector_tol
        location = f"surface:{surf.surface_id}"
        before = None if pk.crystal is None else pk.crystal.crystal
        if before is None and pk.medium in self.scene.optic_axes:
            return crystal_meets(self.paths, self.accounting, pk, surf, inter)  # (light in a crystal without its wave: not one of the model's beams)
        after: Crystal | None = None
        n_after: float | None = None
        wave = index_point(pk, self.library.evaluator(med_to), surf.surface_id, self.accounting.issue)
        if med_to in self.scene.optic_axes:
            after, issue = crystal_at(self.scene, self.library, self.crystals, med_to, wave, location)
        else:
            n_after, issue = self.library.evaluator(med_to).index(wave, location=location)
        if issue is not None or (after is None and n_after is None):
            if issue is not None:
                self.accounting.issue(issue)
            pk.alive[:] = False
            return MATERIAL_RANGE
        normal = h.normal * (-1.0 if from_pos else 1.0)  # rows: toward the medium beyond the face
        # (the first face after a split: two waves found apart here are two beams from here on)
        twin, pk.twin = pk.twin, None
        if (twin is not None and pk.coherent_twin and pk.crystal is not None and pk.medium == twin.medium
                and len(pk.lineage) == twin.lineage_len and self._twins_apart(pk, twin, h.point[0], normal)):
            pk.coherent_twin = False
        incident_g = pk.gstate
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
        coated = inter.coating is not None
        cc: CoatingCoefficients | None = None
        ph: PhaseValues | None = None
        if coated:
            cc = self.accounting.live_coating(pk, surf, inter.coating, aoi_deg)  # type: ignore[arg-type]
            if cc is None:
                return COATING_RANGE
            ph = interfaces.stated_phases(self.accounting, pk, surf, inter)
        state = interfaces.sp_state(pk, s, float(aoi_deg[0])) if coated else None
        if cc is not None:
            transmitted, reflected = self._coated_waves(pk, before, after, n_after, normal, kt, s, k_hat, k_size, cos_i, cc, ph)
            axes = [c.axis for c in (before, after) if c is not None]
            if (float(aoi_deg[0]) > cfg.birefringent_interface_warn_aoi_deg and not uniaxial.decoupled(axes, s[0])
                    and surf.surface_id not in self.crystal_reported):
                self.crystal_reported.add(surf.surface_id)
                self.accounting.issue(make_issue(ErrorCode.BIREFRINGENT_INTERFACE_APPROXIMATE, Status.WARNING,
                                       f"light meets the crystal face {surf.surface_id} at {float(aoi_deg[0]):.3g} deg: its split between the "
                                       "ordinary and extraordinary waves uses its coating's s and p powers for each wave (exact at normal "
                                       "incidence), so the powers of the waves leaving the face are approximate",
                                       location=location, aoi_deg=float(aoi_deg[0]), warn_deg=cfg.birefringent_interface_warn_aoi_deg,
                                       suggested_action="meet the crystal faces near normal incidence where the wave powers matter"))
        else:
            transmitted, reflected, balance = self._bare_waves(pk, before, after, n_after, normal, k_in, kt, s, k_hat)
            solved = np.abs(balance) <= FACE_BALANCE_TOL
            if not bool(solved[0]):
                self.accounting.issue(make_issue(
                    ErrorCode.OUT_OF_MODEL_SCOPE, Status.OUT_OF_MODEL_SCOPE,
                    f"the boundary conditions at the crystal face {surf.surface_id} have no accurate solution for this wave: its two "
                    "evanescent crystal waves coincide there", location=location, path_id=pk.path_id, surface_ids=[surf.surface_id],
                    suggested_action="turn the crystal or the light slightly"))
                self.paths.end_event(pk, "birefringent_unsupported")
                pk.alive[:] = False
                return ErrorCode.OUT_OF_MODEL_SCOPE.value
            pk.alive = pk.alive & solved
            if before is None and after is not None:
                self._layer_interference(pk, surf, after, normal, kt, s)
            if pk.coherent_twin and n_after is not None and float(aoi_deg[0]) > cfg.birefringent_interface_warn_aoi_deg:
                self._twin_overlap(pk, surf, n_after, normal, kt, s, float(aoi_deg[0]))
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
        # (a wave a face only leaks into, below the line's negligible level, does not take the packet from the light it reflects)
        def shows(jones: CArray) -> bool:
            return carries(jones) and not self.accounting.negligible(pk, power(jones))

        transmits = any(carries(j) for _, j in transmitted)
        leaks = (transmits and not coated and pk.power_bound_W is None and not any(shows(j) for _, j in transmitted)
                 and any(shows(j) for _, j in reflected))
        if leaks:
            goes_on = [*((w, j, med_from, before, pk.n, "tir") for w, j in reflected),
                       *((w, j, med_to, after, n_after, "refract") for w, j in transmitted)]
            branches = []
        elif transmits:
            goes_on = [(w, j, med_to, after, n_after, "refract") for w, j in transmitted]
            branches = reflected
        else:
            goes_on = [(w, j, med_from, before, pk.n, "tir") for w, j in reflected]
            branches = []
        # (the first wave above the line's negligible level, else the first that carries power)
        lead = next((k for k, (_w, j, *_rest) in enumerate(goes_on) if shows(j)),
                    next((k for k, (_w, j, *_rest) in enumerate(goes_on) if carries(j)), 0)) if goes_on else None
        # (the face splits the light into two crystal waves that both carry more than the negligible level)
        split = sum(1 for w, j, _m, crystal, *_r in goes_on
                    if crystal is not None and w.mode is not None and shows(j)) >= 2
        if split and pk.coherent_twin:
            twins_mixed(self.accounting, pk, surf)
        # (the other crystal wave of the split in the lead's medium: each records the other, for the next face)
        twins: list[_Packet] = []
        lead_medium = None if lead is None else goes_on[lead][2]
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
            if split and crystal is not None and waves.mode is not None and shows(jones) and medium == lead_medium:
                twins.append(child)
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
        if split and len(twins) == 1 and crystal is not None and waves.mode is not None:
            spread = spectrum_spread(incident_g)
            pk.twin, twins[0].twin = _twin_of(twins[0], pk, surf, normal, spread), _twin_of(pk, twins[0], surf, normal, spread)
        if coated and not interfaces.delay_stated(inter, "transmission" if event == "refract" else "reflection"):
            pk.delays = (*pk.delays, pass_delay(event))
        return ZERO_POWER if self.accounting.spent(pk) else None
