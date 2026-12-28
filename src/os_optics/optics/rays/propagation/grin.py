"""Transport a ray bundle through a radial gradient-index medium to its next end face."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ....config import NumericalConfig
from ....contracts.optics import RaySegment
from ....errors import ErrorCode, Status, ValidationIssue, make_issue
from ....errors.issue_facts import GaussianAlignment
from ....math.exact_linalg import Array
from ....math.exact_trig import cos_sin
from ....math.vectors import dot
from ....scene.model import GradientFaceG, Scene, SurfaceG
from ...gaussian import GState
from ...gaussian.state import check_divergence
from ...materials.group import NM3_PER_NM2_TO_MM
from ...materials.library import MaterialLibrary
from ...surfaces import intersect
from .. import gradient
from ..computation import attenuate_field, bulk_loss, field_attenuation
from ..footprint import bounds, pupil_cells
from ..operations import PacketOperations, TraceAccounting
from ..packet import _Packet
from ..records import MATERIAL_RANGE, SINK_BULK_ABSORPTION, SINK_TERMINATED_OUT_OF_MODEL, TraceOutput
from . import straight

GRADIENT_SEGMENTS_PER_PERIOD = 16
GRADIENT_MAX_SEGMENTS = 256
GRADIENT_JACOBIAN_STEP = 1e-6
GRADIENT_SYMPLECTIC_TOL = 1e-6

#: A chief ray within this cosine of running along a rod's end face has no first-order transfer through the rod.
GRADIENT_GRAZING_COS = 1e-9

#: Angles per turn of the beam's envelope rays checked against a rod's side (``grin.gradient_envelope``).
GRADIENT_ENVELOPE_STEPS = 16

#: The chief ray's leg in an axial gradient-index medium is recorded as this many straight pieces (at least, with a radial
#: gradient too).
GRADIENT_AXIAL_SEGMENTS = 8

RodProfile = gradient.Profile | gradient.AxialProfile | gradient.CombinedProfile


def _to_scene(grin: Any, local: Array, *, point: bool = True) -> Array:
    """Local gradient-index coordinates (transverse ``ex``, ``ey``, axial; last axis) in the scene frame (a point, or a direction)."""
    out = local[..., 0:1] * grin.ex + local[..., 1:2] * grin.ey + local[..., 2:3] * grin.axis
    return grin.origin + out if point else out


def _is_round_state(state: GState, cfg: NumericalConfig) -> bool:
    """Both axes of a Gaussian state carry the same ``q`` and ``M^2`` (``gaussian_round_tol``): it has no preferred axes."""
    round_q = abs(state.qx - state.qy) <= cfg.gaussian_round_tol * max(abs(state.qx), abs(state.qy))
    round_m2 = abs(state.m2x - state.m2y) <= cfg.gaussian_round_tol * max(state.m2x, state.m2y)
    return round_q and round_m2


def gradient_rays(scene: Scene, library: MaterialLibrary, medium: str, pk: _Packet, points: Array, n: float) -> Array | float:
    """Each ray's index at ``points`` when ``medium`` is a radial gradient-index medium (``n0 sqrt(1 - g^2 r^2)``, ``n0`` its
    index on the axis), else ``n``."""
    grin = scene.gradients.get(medium)
    if grin is None:
        return n
    laws = library.gradient(medium)
    assert laws is not None
    n0, _issue = laws.base_index.index(pk.wavelength_nm)
    n = n if n0 is None else n0  # (outside its band: the caller has already stopped on the medium's evaluator)
    g, _dg = laws.gradient(pk.wavelength_nm)
    rel = np.where(np.isfinite(points), points, 0.0) - grin.origin
    if laws.axial is not None and g == 0.0:  # (an axial medium: its index at each point's position along the axis)
        return gradient.AxialProfile(n, laws.axial).index_z(dot(rel, grin.axis))
    r2 = dot(rel, grin.ex) ** 2 + dot(rel, grin.ey) ** 2
    if laws.axial is not None:
        return gradient.CombinedProfile(n, laws.axial, g).index_at(r2, dot(rel, grin.axis))
    return n * np.sqrt(np.maximum(0.0, 1.0 - (g * g) * r2))


def gradient_profile(library: MaterialLibrary, medium: str, wavelength_nm: float
                     ) -> tuple[RodProfile | None, ValidationIssue | None]:
    """The gradient-index ``medium`` at a vacuum wavelength (``gradient.Profile``, an axial one ``gradient.AxialProfile``, one
    with both gradients ``gradient.CombinedProfile``), or the material issue outside its band."""
    laws = library.gradient(medium)
    assert laws is not None
    n0, issue = laws.base_index.index(wavelength_nm, location=f"material:{medium}")
    if n0 is None:
        return None, issue
    derivatives = library.gradient_derivatives(laws, wavelength_nm, n0)
    g, dg = laws.gradient(wavelength_nm)
    if laws.axial is not None:
        d1, d2 = (0.0, 0.0) if derivatives is None else (derivatives[0], derivatives[1])
        if g == 0.0:
            return gradient.AxialProfile(n0, laws.axial, d1, d2), None
        return gradient.CombinedProfile(n0, laws.axial, g, d1, d2, dg), None
    if derivatives is None:
        return gradient.Profile(n0, g, dg=dg), None
    return gradient.Profile(n0, g, derivatives[0], derivatives[1], dg), None


def gradient_refusal(paths: PacketOperations, accounting: TraceAccounting, pk: _Packet, message: str, location: str, **context: Any) -> bool:
    """The path ends out of model scope in a gradient-index medium (``GRADIENT_INDEX_UNSUPPORTED``)."""
    accounting.issue(make_issue(ErrorCode.GRADIENT_INDEX_UNSUPPORTED, Status.OUT_OF_MODEL_SCOPE, message, location=location,
                           path_id=pk.path_id, material=pk.medium, **context))
    paths.end_event(pk, "gradient_index_unsupported")
    pk.alive[:] = False
    paths.finish(pk, ErrorCode.GRADIENT_INDEX_UNSUPPORTED.value, None)
    return True


def gradient_envelope(accounting: TraceAccounting, pk: _Packet, profile: RodProfile, grin: Any,
                       chief_sign: float) -> float | None:
    """``K`` (``straight.beam_envelope_sigmas``) when the beam's envelope reaches the rod's side on this leg, else ``None``: the rays of
    the beam's family at ``K`` beam radii -- per Gaussian axis, from its waist (``w0``, ``qx`` / ``qy``), the rays at
    ``K w0 cos phi`` across and ``K (w0 / z_R) sin phi`` in angle, carried to where the leg starts (exact for a Gaussian
    beam), and their combinations ``cos psi`` along one axis with ``sin psi`` along the other, 16 values of each angle and
    ``K`` widened by ``1 / cos(pi / 16)^2`` over the gaps between them -- followed in closed form through the rod. Beyond
    ``K`` radii the beam's share past any line is negligible, so a beam whose envelope stays inside loses none there.
    ``None`` too without a valid Gaussian state or a stated ``K``."""
    g = pk.gstate
    k_sigma = straight.beam_envelope_sigmas(accounting, pk)
    if not g.valid or k_sigma is None or k_sigma <= 0.0 or g.qx.imag <= 0.0 or g.qy.imag <= 0.0:
        return None
    steps = GRADIENT_ENVELOPE_STEPS
    angles = np.arange(steps, dtype=np.float64) * (2.0 * math.pi / steps)
    cos_a, sin_a = cos_sin(angles)
    gap = float(cos_sin(np.array([math.pi / steps]))[0][0])
    k = k_sigma / (gap * gap)
    cos_phi, sin_phi = np.repeat(cos_a, steps), np.repeat(sin_a, steps)
    cos_psi, sin_psi = np.tile(cos_a, steps), np.tile(sin_a, steps)
    offset = np.zeros((steps * steps, 3))
    tilt = np.zeros((steps * steps, 3))
    for axis, q, share in (("x", g.qx, cos_psi), ("y", g.qy, sin_psi)):
        w0 = g.waist_radius(axis)
        theta = w0 / q.imag
        across, angle = k * w0 * cos_phi * share, k * theta * sin_phi * share
        frame = g.bx if axis == "x" else g.by
        offset = offset + (across + q.real * angle)[:, None] * frame[None, :]
        tilt = tilt + angle[:, None] * frame[None, :]
    d = pk.d[0][None, :] + tilt
    d = d / np.sqrt(np.sum(d * d, axis=-1, keepdims=True))
    start = pk.o[0][None, :] + offset
    rel = start - grin.origin
    d_local = np.stack([dot(d, grin.ex), dot(d, grin.ey), dot(d, grin.axis)], axis=-1)
    if grin.faces is None:
        z0 = dot(rel, grin.axis)
        # (each ray from where it crosses the plane of the face the leg starts at)
        z_face = grin.z_lo if chief_sign > 0.0 else grin.z_hi
        safe = np.where(np.abs(d_local[:, 2]) > 0.0, d_local[:, 2], 1.0)
        back = (z_face - z0) / safe
    else:  # (a slanted or curved entrance face: from where each crosses its tangent plane at the chief ray's start)
        normal = gradient_normal(grin, grin.faces[0] if chief_sign > 0.0 else grin.faces[1], pk.o[0])
        along_n = dot(d, normal)
        back = dot(pk.o[0] - start, normal) / np.where(np.abs(along_n) > 0.0, along_n, 1.0)
    rel = rel + back[:, None] * d
    leg, along = gradient.legs(profile, dot(rel, grin.ex), dot(rel, grin.ey), dot(rel, grin.axis), d_local, grin.z_lo, grin.z_hi)
    with np.errstate(invalid="ignore", divide="ignore"):
        odd = leg.turns(profile)
        if grin.faces is not None:
            leg, reached = gradient.to_face(leg, grin.faces[1] if chief_sign > 0.0 else grin.faces[0])
            odd = odd | ~reached | leg.turns(profile)
        reach = leg.largest_r2()
        out = ~along | ~np.isfinite(reach) | (reach > grin.radius * grin.radius) | (leg.sign != chief_sign) | odd
    return k_sigma if bool(out.any()) else None


def axial_least(profile: gradient.AxialProfile | gradient.CombinedProfile, grin: Any) -> float:
    """The least index of an axial medium over its rod (between its end faces' outermost axial positions); of a medium with a
    radial gradient too, at the rod's side there (0 where ``n^2`` is not positive)."""
    if isinstance(profile, gradient.CombinedProfile):
        axis, side = axial_least(profile.axis, grin), profile.n0 * profile.g * grin.radius
        return math.sqrt(max(0.0, axis * axis - side * side)) if axis > 0.0 else 0.0
    z_lo, z_hi = (grin.z_lo, grin.z_hi) if grin.faces is None else (grin.faces[0].z_min, grin.faces[1].z_max)
    return float(profile.least(np.array([z_lo]), np.array([z_hi]))[0])


def gradient_normal(grin: Any, face: GradientFaceG, point: Array) -> Array:
    """The unit normal (toward +axis) of a rod's end face at a scene point on it."""
    rel = point - grin.origin
    x, y = float(dot(rel, grin.ex)), float(dot(rel, grin.ey))
    m = gradient.face_normal(face, x, y)
    return m[0] * grin.ex + m[1] * grin.ey + m[2] * grin.axis


def gradient_side(bounding: bool, accounting: TraceAccounting, pk: _Packet, retired: NDArray[np.bool_], side: NDArray[np.bool_], radius_mm: float,
                   face: SurfaceG, envelope: float | None = None, odd: NDArray[np.bool_] | None = None) -> None:
    """Pupil samples a gradient-index leg retires before the end face ``face`` (``retired``: they reach the rod's side --
    ``side`` -- or meet another surface inside it) while the chief ray goes on. The light they carry leaves the model there:
    what the side does with it (refraction out of the rod, or reflection back into it) is not followed. So the beam's
    power behind ``face`` is out of model scope, never a known value: ``face`` joins ``power_scope`` and an
    ``OUT_OF_MODEL_SCOPE`` issue (``GRADIENT_INDEX_UNSUPPORTED``) states the share of the pupil samples retired (equal-power
    samples: an estimate of the power share). On the geometric pupil-sample basis (no valid Gaussian state) the beam's
    power is its samples' share: theirs leaves the beam and is booked ``TERMINATED_OUT_OF_MODEL`` (its fate not
    followed), the beam goes on with the rest. With a valid Gaussian state the beam's power follows its chief ray (the
    leg's first-order transfer has no side), so it keeps its power, whose value behind ``face`` the scope withholds. A
    probe and a beam of unknown power keep their own rules."""
    if bounding or pk.power_bound_W is not None or not pk.pupil_total:
        return
    annulus = pk.pupil_mask()
    live = pk.alive & annulus
    gone = retired & annulus
    n_live, n_gone = int(live.sum()), int(gone.sum())
    if n_live == 0:
        return
    if n_gone == 0:
        if envelope is not None and face.surface_id not in pk.power_scope:
            # (no pupil sample reaches the side, but the beam's envelope does: its tail beyond the samples may leave there)
            pk.power_scope = (*pk.power_scope, face.surface_id)
            accounting.issue(make_issue(
                ErrorCode.GRADIENT_INDEX_UNSUPPORTED, Status.OUT_OF_MODEL_SCOPE,
                f"the envelope of beam {pk.path_id} ({envelope:.3g} beam radii about its chief ray, beyond which its share is "
                f"negligible) reaches the rod's side in the gradient-index medium {pk.medium} (rod radius {radius_mm:.6g} mm), "
                f"though none of its {n_live} pupil rays does: light leaving a rod through its side is not followed, so the "
                f"power the beam carries behind {face.surface_id} is not computed",
                location=f"material:{pk.medium}", path_id=pk.path_id, material=pk.medium, surface_ids=[face.surface_id],
                next_surface_id=face.surface_id, pupil_rays_left=0, pupil_rays_at_side=0, pupil_rays_live=n_live,
                envelope_sigmas=envelope, radius_mm=radius_mm,
                suggested_action="aim the beam closer to the rod's axis, narrow it, or use a rod of larger radius so the beam "
                                 "stays inside the rod; or read the power at a plane before the rod"))
        return
    n_side = int((gone & side).sum())
    p_in = pk.chief_power()
    moved: dict[str, Any] = {}
    if not pk.gstate.valid and n_gone < n_live:
        n_stay = n_live - n_gone
        gone_W = p_in * (n_gone / n_live)
        boundary = int(pupil_cells.boundary_cells(pk, live, gone, outer=False).sum())
        pk.jones = pk.jones.copy()
        pk.jones[0] = pk.jones[0] * math.sqrt(n_stay / n_live)
        accounting.flow(pk, SINK_TERMINATED_OUT_OF_MODEL, gone_W, face, "gradient_index_side")
        pupil_cells.add_sampling(pk, boundary / n_stay)
        moved = {"left_power_W": gone_W}
    if face.surface_id not in pk.power_scope:
        pk.power_scope = (*pk.power_scope, face.surface_id)
    where = ("reach the rod's side" if n_side == n_gone else "meet another surface inside the rod" if n_side == 0 else
             "reach the rod's side or meet another surface inside it")
    if odd is not None and bool((gone & odd).any()):
        where = ("reach the rod's side, meet another surface inside it, turn back along its axis or meet its end face too "
                 "obliquely to cross it once")
    booked = (f"; their share ({moved['left_power_W']:.4g} W) leaves the beam, booked as light whose fate is not followed"
              if moved else "")
    accounting.issue(make_issue(
        ErrorCode.GRADIENT_INDEX_UNSUPPORTED, Status.OUT_OF_MODEL_SCOPE,
        f"{n_gone} of the {n_live} pupil rays of beam {pk.path_id} (about {n_gone / n_live:.3g} of its power by its "
        f"equal-power samples) {where} in the gradient-index medium {pk.medium} (rod radius {radius_mm:.6g} mm) while its "
        f"chief ray goes on to {face.surface_id}: light leaving a rod through its side is not followed, so the power the "
        f"beam carries behind {face.surface_id} is not computed{booked}",
        location=f"material:{pk.medium}", path_id=pk.path_id, material=pk.medium, surface_ids=[face.surface_id],
        next_surface_id=face.surface_id, pupil_rays_left=n_gone, pupil_rays_at_side=n_side, pupil_rays_live=n_live,
        left_fraction=n_gone / n_live, radius_mm=radius_mm, **moved,
        suggested_action="aim the beam closer to the rod's axis, narrow it, or use a rod of larger radius so the beam "
                         "stays inside the rod; or read the power at a plane before the rod"))


def gradient_segments(pk: _Packet, leg: gradient.Legs | gradient.AxialLegs | gradient.CombinedLegs, profile: RodProfile,
                       grin: Any, start: Array,
                       power_start: float, w_start: float | None, face: SurfaceG) -> None:
    """The chief ray's leg as ``GRADIENT_SEGMENTS_PER_PERIOD`` straight pieces per period (at least one), each from one point
    of the curved ray to the next with that stretch's own length and optical path (closed form / quadrature, ``gradient``)."""
    if isinstance(leg, gradient.AxialLegs):
        pieces = GRADIENT_AXIAL_SEGMENTS
    else:
        periods = float(leg.phase()[0]) / gradient.TWO_PI
        least = GRADIENT_AXIAL_SEGMENTS if isinstance(leg, gradient.CombinedLegs) else 1
        pieces = max(least, min(GRADIENT_MAX_SEGMENTS, int(math.ceil(periods * GRADIENT_SEGMENTS_PER_PERIOD))))
    chief = leg.rows(0)
    axial_positions = np.arange(pieces + 1, dtype=np.float64) / pieces * float(chief.z_len[0])
    x, y, z, _dx, _dy = chief.at(axial_positions)
    points = _to_scene(grin, np.stack([x, y, z], axis=-1))
    points[0] = start
    power_end = pk.chief_power()
    for k in range(pieces):
        part = chief.between(float(axial_positions[k]), float(axial_positions[k + 1]))
        length = float(part.lengths(profile)[0])
        opl = float(part.optical_path(profile)[0])
        last = k == pieces - 1
        pk.segments.append(RaySegment(
            start_mm=tuple(float(v) for v in points[k]), end_mm=tuple(float(v) for v in points[k + 1]),  # type: ignore[arg-type]
            length_mm=length, medium_id=pk.medium, refractive_index=opl / length if length > 0.0 else profile.n0,
            optical_path_length_mm=opl, power_start_W=power_start if pk.power_bound_W is None else None,
            power_end_W=power_end if pk.power_bound_W is None else None, end_surface_id=face.surface_id if last else None,
            beam_radius_start_mm=w_start if k == 0 else None, beam_radius_end_mm=bounds._max_radius(pk) if last else None))


def gradient_gaussian(cfg: NumericalConfig, pk: _Packet, profile: RodProfile, grin: Any, exit_point: Array,
                       exit_d: Array, path: Array, tangents: Array) -> GState:
    """The Gaussian beam behind a gradient-index leg: its first-order transfer about the chief ray, from central differences
    of the closed-form leg (``GRADIENT_JACOBIAN_STEP``), in reduced coordinates (``x``, ``n theta``) from the beam's axes at the
    leg's start to those axes carried along the chief ray: ``q'/n_out = (A q/n_in + B / n_in) / (n_out C q/n_in + n_out D /
    n_in)`` per axis. A transfer that couples the axes (a skew chief ray) leaves the x/y-independent model unless the beam
    is round and the chief ray's meridional plane decouples it (``GAUSSIAN_TWISTED_ASTIGMATISM``)."""
    g0 = pk.gstate
    if not g0.valid:
        return g0
    d_in, p_in = pk.d[0], pk.o[0]
    axis = grin.axis
    axial = isinstance(profile, gradient.AxialProfile)

    def carried(v: Array) -> Array:
        if axial:
            return gradient.planar_transport(v[None, :], d_in[None, :], exit_d[None, :], axis)[0]
        return gradient.transported(path[:, None, :], tangents[:, None, :], v[None, :])[0]

    bx_out = carried(g0.bx)
    transfer = gradient_transfer(profile, grin, p_in, d_in, g0.bx, g0.by, exit_point, exit_d, bx_out)
    if transfer is None:
        return g0.invalidated(ErrorCode.GAUSSIAN_LARGE_AOI, "the beam meets a gradient-index rod's end face near grazing", gaussian_check="GRIN_GRAZING")
    jac, bx, by, bx_out = transfer
    coupling = max(abs(jac[i, j]) for i, j in ((0, 1), (0, 3), (1, 0), (1, 2), (2, 1), (2, 3), (3, 0), (3, 2)))
    scale = max(1.0, float(np.max(np.abs(jac))))
    if coupling > cfg.gaussian_astig_align_tol * scale:
        rel = p_in - grin.origin
        # (the chief ray's meridional plane: through the axis and the chief ray's start, or for an axial medium the plane
        # of the axis and its direction, in which it stays)
        across = d_in - float(dot(d_in, axis)) * axis if axial else rel - float(dot(rel, axis)) * axis
        if float(dot(across, across)) == 0.0:
            across = d_in - float(dot(d_in, axis)) * axis
        across = across - float(dot(across, d_in)) * d_in
        norm = math.sqrt(float(dot(across, across)))
        if norm == 0.0 or not _is_round_state(g0, cfg):
            return g0.twisted(GaussianAlignment.GRIN_TRANSFER_COUPLES_BEAM_AXES)
        mx = across / norm
        my = np.cross(d_in, mx)
        mx_out = carried(mx)
        transfer = gradient_transfer(profile, grin, p_in, d_in, mx, my, exit_point, exit_d, mx_out)
        if transfer is None:
            return g0.invalidated(ErrorCode.GAUSSIAN_LARGE_AOI, "the beam meets a gradient-index rod's end face near grazing", gaussian_check="GRIN_GRAZING")
        jac, bx, by, bx_out = transfer
        coupling = max(abs(jac[i, j]) for i, j in ((0, 1), (0, 3), (1, 0), (1, 2), (2, 1), (2, 3), (3, 0), (3, 2)))
        if coupling > cfg.gaussian_astig_align_tol * max(1.0, float(np.max(np.abs(jac)))):
            return g0.twisted(GaussianAlignment.GRIN_TRANSFER_COUPLES_MERIDIONAL_AXES)
    n_in = g0.n
    r_out = exit_point - grin.origin
    if axial:
        n_out = float(profile.index_z(np.array([float(dot(r_out, axis))]))[0])  # type: ignore[union-attr]
    else:
        r2 = float(dot(r_out, grin.ex)) ** 2 + float(dot(r_out, grin.ey)) ** 2
        if isinstance(profile, gradient.CombinedProfile):
            n_out = float(profile.index_at(np.array([r2]), np.array([float(dot(r_out, axis))]))[0])
        else:
            n_out = profile.n0 * math.sqrt(max(0.0, 1.0 - profile.g * profile.g * r2))  # type: ignore[union-attr]
    qs = []
    for k, q in ((0, g0.qx), (1, g0.qy)):
        a, b, c, d = jac[k, k], jac[k, 2 + k] / n_in, n_out * jac[2 + k, k], n_out * jac[2 + k, 2 + k] / n_in
        if abs(a * d - b * c - 1.0) > GRADIENT_SYMPLECTIC_TOL:
            return g0.invalidated(ErrorCode.GAUSSIAN_LARGE_AOI, "the gradient-index rod's first-order transfer about the chief ray "
                                  f"is not resolved (determinant {a * d - b * c:.6g})", gaussian_check="GRIN_TRANSFER",
                                  transfer_determinant=a * d - b * c, determinant_tolerance=GRADIENT_SYMPLECTIC_TOL)
        reduced = q / n_in
        qs.append(n_out * (a * reduced + b) / (c * reduced + d))
    by_out = np.cross(exit_d, bx_out)
    state = g0.with_(qx=qs[0], qy=qs[1], n=n_out, bx=bx_out, by=by_out)
    return check_divergence(state, cfg)


def gradient_transfer(profile: RodProfile, grin: Any, p_in: Array, d_in: Array, bx: Array,
                       by: Array, exit_point: Array, exit_d: Array, bx_out: Array) -> tuple[Array, Array, Array, Array] | None:
    """``J`` (4 x 4) of the leg's map from (position across the chief ray along ``bx``, ``by``; direction tilt toward them) at its
    start to the same at its end (axes ``bx_out``, ``d x bx_out``), by central differences of the closed-form leg; the
    deviated rays start on the chief ray's face plane and end on the end face, then are moved along their own direction
    to the planes across the chief ray. ``None`` when the chief ray runs along a face."""
    normal = grin.axis
    normal_out = grin.axis
    exit_face = None
    if grin.faces is not None:  # (a slanted or curved face: its tangent planes at the chief ray's start and end)
        ahead = float(dot(d_in, grin.axis)) > 0.0
        normal = gradient_normal(grin, grin.faces[0] if ahead else grin.faces[1], p_in)
        exit_face = grin.faces[1] if ahead else grin.faces[0]
        normal_out = gradient_normal(grin, exit_face, exit_point)
    along_in = float(dot(d_in, normal))
    along_out = float(dot(exit_d, normal_out))
    if abs(along_in) < GRADIENT_GRAZING_COS or abs(along_out) < GRADIENT_GRAZING_COS:
        return None
    by_out = np.cross(exit_d, bx_out)
    step = GRADIENT_JACOBIAN_STEP
    starts, dirs = [], []
    for sign in (1.0, -1.0):
        for k in range(4):
            axis_vec = (bx, by, bx, by)[k]
            if k < 2:
                offset = sign * step * axis_vec
                starts.append(p_in + offset - (float(dot(offset, normal)) / along_in) * d_in)
                dirs.append(d_in)
            else:
                tilted = d_in + sign * step * axis_vec
                starts.append(p_in)
                dirs.append(tilted / math.sqrt(float(dot(tilted, tilted))))
    o = np.array(starts)
    d = np.array(dirs)
    rel = o - grin.origin
    d_local = np.stack([dot(d, grin.ex), dot(d, grin.ey), dot(d, grin.axis)], axis=-1)
    leg, _along = gradient.legs(profile, dot(rel, grin.ex), dot(rel, grin.ey), dot(rel, grin.axis), d_local, grin.z_lo, grin.z_hi)
    if exit_face is not None:
        with np.errstate(invalid="ignore", divide="ignore"):
            leg, _reached = gradient.to_face(leg, exit_face)
    x, y, z, dx, dy = leg.at(leg.z_len)
    out_dir = np.stack([dx, dy, leg.sign], axis=-1)
    out_dir = out_dir / np.sqrt(np.sum(out_dir * out_dir, axis=-1, keepdims=True))
    out_point, out_d = _to_scene(grin, np.stack([x, y, z], axis=-1)), _to_scene(grin, out_dir, point=False)
    delta = out_point - exit_point
    moved = delta - (dot(delta, exit_d) / dot(out_d, exit_d))[:, None] * out_d
    cols = np.stack([dot(moved, bx_out), dot(moved, by_out), dot(out_d, bx_out), dot(out_d, by_out)], axis=-1)
    jac = ((cols[:4] - cols[4:]) / (2.0 * step)).T  # rows: outputs, columns: inputs
    return jac, bx, by, bx_out


@dataclass(eq=False)
class GradientPropagation:
    """Transport a ray bundle through a radial gradient-index medium to its next end face."""

    scene: Scene
    library: MaterialLibrary
    cfg: NumericalConfig
    bounding: bool
    out: TraceOutput
    paths: PacketOperations
    accounting: TraceAccounting

    def advance(self, pk: _Packet) -> bool:
        """Light in a radial gradient-index medium (``optics/rays/gradient.py``): every live ray goes in closed form to the end
        face ahead along the rod's axis -- its position, direction, optical path and length there, its polarization carried
        along the ray -- and meets that face (``_interact``). A pupil ray that reaches the rod's side or another surface on
        the way is retired; the chief ray doing so ends the path out of model scope. The Gaussian beam takes the leg's
        first-order transfer about the chief ray (``gradient_gaussian``). Returns whether the path ended."""
        cfg, scene = self.cfg, self.scene
        grin = self.scene.gradients[pk.medium]
        profile, issue = gradient_profile(self.library, pk.medium, pk.wavelength_nm)
        if profile is None:
            if issue is not None:
                self.accounting.issue(issue)
            pk.alive[:] = False
            self.paths.finish(pk, MATERIAL_RANGE, None)
            return True
        rel = pk.o - grin.origin
        d_local = np.stack([dot(pk.d, grin.ex), dot(pk.d, grin.ey), dot(pk.d, grin.axis)], axis=-1)
        leg, along = gradient.legs(profile, dot(rel, grin.ex), dot(rel, grin.ey), dot(rel, grin.axis), d_local, grin.z_lo, grin.z_hi)
        chief_sign = float(leg.sign[0])
        if isinstance(profile, (gradient.AxialProfile, gradient.CombinedProfile)):
            least = axial_least(profile, grin)
            if least < 1.0:
                return gradient_refusal(self.paths, self.accounting,
                    pk, f"at {pk.wavelength_nm:.6g} nm the index of the gradient-index medium {pk.medium} falls to {least:.6g} "
                    "within the rod: below 1 the medium is outside the model", f"material:{pk.medium}", least_index=least)
        # (rays in the rod's frame that do not reach the end face ahead: too oblique to a slanted or curved face to cross it once,
        # or turning back along the axis of an axial medium)
        odd = np.zeros(along.shape, dtype=bool)
        with np.errstate(invalid="ignore", divide="ignore"):
            if grin.faces is not None:
                leg, reached = gradient.to_face(leg, grin.faces[1] if chief_sign > 0.0 else grin.faces[0])
                odd = odd | ~reached
            odd = odd | leg.turns(profile)
            reach = leg.largest_r2()
        side = ~along | (reach > grin.radius * grin.radius) | (leg.sign != chief_sign)
        if bool(odd[0]):
            return gradient_refusal(self.paths, self.accounting,
                pk, f"in the gradient-index medium {pk.medium} the chief ray "
                + ("turns back along the rod's axis or meets its end face too obliquely to cross it once (its slope across the "
                   "axis times the face's largest slope reaches 1)" if grin.faces is not None else
                   f"comes within {gradient.AXIAL_MIN_COS:.3g} of the cosine 0 of its angle to the rod's axis, near where it turns "
                   "back") + ": such light is not followed", f"material:{pk.medium}", radius_mm=grin.radius)
        if bool(side[0]):
            return gradient_refusal(self.paths, self.accounting,
                pk, f"in the gradient-index medium {pk.medium} the chief ray reaches the rod's side ({math.sqrt(float(reach[0])):.6g} mm from "
                f"its axis, radius {grin.radius:.6g} mm): light leaving a rod through its side is not followed",
                f"material:{pk.medium}", radius_mm=grin.radius)
        side = side | odd
        retired = pk.alive & side
        # the leg as points along each ray (scene frame), for the polarization and the check against the scene's other surfaces
        count = leg.point_count()
        local, tangents_local = leg.points(count)
        points = _to_scene(grin, local)
        tangents = _to_scene(grin, tangents_local, point=False)
        faces = (grin.face_lo, grin.face_hi)
        target = faces[1] if chief_sign > 0.0 else faces[0]
        met: dict[int, str] = {}
        starts, chords = points[:-1].reshape(-1, 3), (points[1:] - points[:-1]).reshape(-1, 3)
        length = np.sqrt(np.sum(chords * chords, axis=-1))
        unit = chords / np.where(length > 0.0, length, 1.0)[:, None]
        for si, surf in enumerate(scene.surfaces):
            if si in faces:
                continue
            t = intersect(surf, starts, unit, cfg).t
            hit = (np.isfinite(t) & (t < length)).reshape(count, -1).any(axis=0) & pk.alive
            for ray in np.flatnonzero(hit):
                met.setdefault(int(ray), surf.surface_id)
        if 0 in met:
            return gradient_refusal(self.paths, self.accounting,
                pk, f"light travelling in the gradient-index medium {pk.medium} meets {met[0]} inside it: only the rod's end faces "
                "are traced in a gradient-index medium, so the light stops there", f"surface:{met[0]}", surface_id=met[0],
                suggested_action="place elements and observation planes outside the rod's volume")
        for ray in met:
            retired[ray] = True
        if self.paths.recorder is not None and bool(retired.any()):
            rays = np.flatnonzero(retired)
            self.paths.recorder.pupil_rays_diverged(pk, rays, tuple(met.get(int(r)) for r in rays), np.zeros(rays.size, dtype=bool))
        gradient_side(self.bounding, self.accounting, pk, retired, side, grin.radius, scene.surfaces[target],
                            gradient_envelope(self.accounting, pk, profile, grin, chief_sign), odd)
        pk.alive = pk.alive & ~retired
        # where every ray leaves the leg
        x, y, z, dx, dy = leg.at(leg.z_len)
        exit_local = np.stack([x, y, z], axis=-1)
        exit_dir = np.stack([dx, dy, leg.sign], axis=-1)
        exit_dir = exit_dir / np.sqrt(np.sum(exit_dir * exit_dir, axis=-1, keepdims=True))
        exit_point, exit_d = _to_scene(grin, exit_local), _to_scene(grin, exit_dir, point=False)
        opl = leg.optical_path(profile)
        lengths = leg.lengths(profile)
        if isinstance(leg, gradient.AxialLegs):  # (each ray turns in one plane: its polarization in closed form)
            e1 = gradient.planar_transport(pk.e1, pk.d, exit_d, grin.axis)
        else:
            e1 = gradient.transported(points, tangents, pk.e1)
        e2 = np.cross(exit_d, e1)
        start, power_start, w_start = pk.o[0].copy(), pk.chief_power(), bounds._max_radius(pk)
        extinction = self.accounting.extinction(pk)
        if extinction > 0.0:
            atten = field_attenuation(extinction, lengths)
            self.accounting.flow(pk, SINK_BULK_ABSORPTION, bulk_loss(power_start, extinction, float(lengths[0])),
                       scene.surfaces[target], pk.medium)
            pk.jones = attenuate_field(pk.jones, atten)
        pk.gstate = gradient_gaussian(self.cfg, pk, profile, grin, exit_point[0], exit_d[0], points[:, 0], tangents[:, 0])
        if pk.gpl is not None and profile is not None:
            group = leg.group(profile, pk.wavelength_nm, NM3_PER_NM2_TO_MM)
            disperses = profile.dn0 != 0.0 or profile.d2n0 != 0.0 or getattr(profile, "dg", 0.0) != 0.0
            pk.gpl, pk.gdd, pk.dispersive = pk.gpl + group[0], pk.gdd + group[1], pk.dispersive or disperses
        pk.spread = None  # (the envelope delay's spread over the ray families through a gradient-index rod is not bounded)
        live = pk.alive[:, None]
        pk.o = np.where(live, exit_point, pk.o)
        pk.d = np.where(live, exit_d, pk.d)
        pk.e1, pk.e2 = np.where(live, e1, pk.e1), np.where(live, e2, pk.e2)
        pk.opl = pk.opl + np.where(pk.alive, opl, 0.0)
        pk.length = pk.length + np.where(pk.alive, lengths, 0.0)
        if isinstance(leg, (gradient.AxialLegs, gradient.CombinedLegs)):
            pk.n = float(leg.exit_index()[0])
        else:
            r2_exit = float(leg.r2(leg.z_len[:1])[0])
            pk.n = profile.n0 * math.sqrt(max(0.0, 1.0 - profile.g * profile.g * r2_exit))
        gradient_segments(pk, leg, profile, grin, start, power_start, w_start, scene.surfaces[target])
        pk.segment_mm = 0.0
        # the end face: the rays reach it where the leg ends (the face's own intersection, from just short of it)
        face = scene.surfaces[target]
        back = 2.0 * cfg.ray_min_advance_mm
        h = intersect(face, pk.o - back * pk.d, pk.d, cfg)
        missed = pk.alive & ~np.isfinite(h.t)
        if bool(missed[0]):
            return gradient_refusal(self.paths, self.accounting,
                pk, f"in the gradient-index medium {pk.medium} the chief ray reaches the plane of its end face {face.surface_id} outside "
                "the face: light leaving a rod beside its end face is not followed", f"surface:{face.surface_id}")
        pk.alive = pk.alive & ~missed
        if self.paths.recorder is not None:
            self.paths.recorder.packet_advanced(pk, face.surface_id)
        self.out.trace_events.append({"path": pk.path_id, "surface": face.surface_id, "t": float(lengths[0])})
        if self.paths.schedule.interaction_spent(pk.interactions):
            self.paths.interaction_limit(pk)
            return True
        pk.leg_crossed, pk.leg_partial, pk.leg_t = (), (), 0.0
        terminated = self.paths.interact(pk, face, h)
        if self.paths.recorder is not None:
            self.paths.recorder.packet_interacted(pk)
        if terminated is not None:
            self.paths.finish(pk, terminated, face.surface_id)
            return True
        pk.passes_owner = None
        pk.interactions += 1
        return False
