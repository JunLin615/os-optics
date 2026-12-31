"""Clip the beam at a clear aperture or facet and account for the light that leaves it."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from ....config import NumericalConfig
from ....errors import ErrorCode, Status, make_issue
from ....math.exact_linalg import Array, power2
from ....math.exact_trig import incidence_deg
from ....math.vectors import correctly_rounded_sum, dot, matmul, normalize, parallel_transport_basis
from ....scene.model import ApertureG, Scene, SurfaceG, line_coherence_length_mm
from ... import apertures
from ...gaussian import GState, mark_truncation, transmission_fraction
from ...gaussian.spread import RaySpread, gaussian_ray_spread
from ...gaussian.tail import outside_fraction
from ...surfaces import Hits, aperture_inside, intersect
from ...surfaces.geometry import support_of
from ..computation import path_lengths_after
from ..interactions import interfaces
from ..lower_share import possible_meeting_share
from ..operations import PacketOperations, TraceAccounting
from ..packet import DIFFERENTIAL_RAY_COUNT, _Packet
from ..propagation import straight
from ..records import (
    ANNULUS_NOT_FOLLOWED,
    CLIPPED,
    SINK_APERTURE_TRUNCATION,
    SINK_CLIPPED,
    SINK_TERMINATED_OUT_OF_MODEL,
    SQRT_TWO,
    TRUNCATED_NOT_FOLLOWED,
    ZERO_POWER,
    TraceOutput,
    TurnedShare,
)
from . import bounds, obstruction, pupil_cells

if TYPE_CHECKING:
    from ..propagation.straight import StraightPropagation
    from .beside import LightBeside
    from .obstruction import Obstruction
    from .pupil_cells import PupilCells

#: The geometric pupil-sample basis (``PupilCells.sample_picture``) holds while the diffraction spread its rays do not follow
#: is at most this fraction of the radius they picture (``sqrt(2)`` times the live samples' rms radius about the chief ray,
#: a Gaussian's 1/e^2 radius): the beam's radius then exceeds the rays' picture by at most 3.1 % (``sqrt(1 + 0.25^2)``),
#: which moves the power an edge passes by at most about 2.3 % of the beam (``2 x^2 exp(-x^2) <= 0.74`` per unit of
#: relative scale, ``x`` the edge in radii), below the sampling resolution of a cut through the default sampling (one ring
#: of 12 samples in 96). For a collimated beam of radius ``w`` over a path ``L``: a Fresnel number ``w^2 / (lambda L)`` of
#: about 1.3 or more.
GEOMETRIC_DIFFRACTION_RATIO = 0.25

#: How far before the surface the differential rays are relaunched about a promoted reference ray (mm): far beyond
#: ``ray_min_advance_mm`` and short against any surface's curvature, so each meets the surface at the reference's hit.
RELAUNCH_BACKOFF_MM = 0.1


def _inverse4(m: list[list[float]]) -> list[list[float]] | None:
    """The inverse of a 4 x 4 matrix by Gauss-Jordan elimination with partial pivoting, in IEEE double operations in a
    fixed order (identical bits in every runtime; no LAPACK). ``None`` when a pivot is zero (singular)."""
    a = [list(row) + [1.0 if i == j else 0.0 for j in range(4)] for i, row in enumerate(m)]
    for col in range(4):
        pivot = max(range(col, 4), key=lambda r: abs(a[r][col]))
        if a[pivot][col] == 0.0:
            return None
        a[col], a[pivot] = a[pivot], a[col]
        p = a[col][col]
        a[col] = [x / p for x in a[col]]
        for r in range(4):
            if r != col and a[r][col] != 0.0:
                f = a[r][col]
                a[r] = [x - f * y for x, y in zip(a[r], a[col])]
    return [row[4:] for row in a]


def beyond_share(cfg: NumericalConfig, rule: tuple[Array, Array], state: GState, region: ApertureG, chief_uv: tuple[float, float],
                 u_axis: Array, v_axis: Array, cos_alpha: float, inside: float | None = None) -> float:
    """The share of a beam beyond the clear aperture or support ``region`` (its central obstruction not counted), integrated
    directly (``gaussian.tail.outside_fraction``): ``1 - inside`` of a fraction next to 1 would keep the quadrature's rounding
    of the whole beam, which is all the digits a share of 1e-15 has and which follows the last bits of the poses. ``inside``:
    ``transmission_fraction`` of the same arguments, where the caller has it. A beam that function finds whole
    (``cross_runtime_abs_tol``) has no share beyond."""
    if region.obstruction > 0.0:
        region, inside = replace(region, obstruction=0.0), None
    if inside is None:
        inside = transmission_fraction(state, region, chief_uv, u_axis, v_axis, cos_alpha, cfg, rule)
    if inside >= 1.0:
        return 0.0
    return outside_fraction(state, region, chief_uv, u_axis, v_axis, cos_alpha, cfg, rule, inside=inside)


def facet_diverged(scene: Scene, pk: _Packet, diverged: NDArray[np.bool_], nearest: NDArray[np.intp], surf: SurfaceG) -> int:
    """How many of the pupil samples ``diverged`` retires at this step meet another planar patch of the facet surface of
    ``surf`` first (``nearest``: each ray's first surface): their light falls beyond the edge of ``surf``'s patch."""
    if surf.facet is None or not bool(diverged.any()):
        return 0
    mesh = surf.facet.mesh_id
    surfaces = scene.surfaces
    rays = np.flatnonzero(diverged & pk.pupil_mask())
    return sum(1 for r in rays if nearest[r] >= 0 and (other := surfaces[int(nearest[r])].facet) is not None and other.mesh_id == mesh)


def facet_edge(cfg: NumericalConfig, accounting: TraceAccounting, pk: _Packet, surf: SurfaceG, p_in: float, share: float) -> None:
    """A beam with a valid Gaussian state on a planar patch of a facet surface whose outline cuts part of it: that part
    (``share`` of the power, the Gaussian integral beyond the outline) falls on the neighbouring facets (or, beyond an
    outer edge of the part, past it), which this beam does not follow. Its power goes to ``TERMINATED_OUT_OF_MODEL``
    (its further fate is not known; it may reach any plane), the beam goes on with the rest, and
    ``FACET_EDGE_DIVIDES_BEAM`` states the share. Beyond
    ``gaussian_clip_scope_fraction`` the part on the patch is not a Gaussian beam: its Gaussian state ends (reason
    ``FACET_EDGE_DIVIDES_BEAM``), and the power from there on is the share of its pupil samples (as behind any severe
    truncation)."""

    quantum = cfg.power_ledger_fraction_resolution
    share = round(max(share, 0.0) / quantum) * quantum
    if share <= 0.0:
        return
    pk.jones = pk.jones.copy()
    pk.jones[0] = pk.jones[0] * math.sqrt(max(1.0 - share, 0.0))
    lost = p_in * share
    accounting.flow(pk, SINK_TERMINATED_OUT_OF_MODEL, lost, surf, "facet edge")
    severe = share > cfg.gaussian_clip_scope_fraction
    pk.gstate = pk.gstate.after_aperture(1.0 - share, 1.0 - share)
    if severe:
        pk.gstate = pk.gstate.invalidated(
            ErrorCode.FACET_EDGE_DIVIDES_BEAM,
            f"The facet edge leaves a power fraction of {share:.4g} outside the patch, so the remaining beam lacks Gaussian metrics.",
            loss_fraction=share, facet_surface=surf.facet.mesh_id)
    if accounting.negligible(pk, lost):
        return
    accounting.issue(make_issue(
        ErrorCode.FACET_EDGE_DIVIDES_BEAM, Status.OUT_OF_MODEL_SCOPE if severe else Status.WARNING,
        f"The beam continues on the facet patch with {lost:.4g} W left untraced beyond the edge"
        + (", so Gaussian metrics are unavailable." if severe else "."),
        facet_indices=list(surf.facet.triangles[:8]), facet_count=len(surf.facet.triangles),
        location=f"surface:{surf.surface_id}", path_id=pk.path_id, loss_fraction=share, untraced_power_W=lost,
        facet_surface=surf.facet.mesh_id))


def facet_edge_geometric(bounding: bool, accounting: TraceAccounting, pk: _Packet, surf: SurfaceG, h: Hits, p_in: float) -> str | None:
    """A beam without a valid Gaussian state on a planar patch of a facet surface, some of whose pupil samples this step
    retired toward the surface's other patches (``_Packet.facet_diverged``): on the geometric pupil-sample basis their
    share falls beyond the patch's edge and is not followed (``TERMINATED_OUT_OF_MODEL``, ``FACET_EDGE_DIVIDES_BEAM``);
    the beam goes on with the share of the samples on the patch. No sample on the patch: the power that goes on is not
    computed (``_not_computed``)."""
    here = int((pk.alive & pk.pupil_mask()).sum())
    beyond = pk.facet_diverged
    pk.facet_diverged = 0
    if bounding:  # (a probe goes on with its whole power: an upper bound)
        return None
    if here == 0:
        return accounting.not_computed(pk, surf, f"the edge of the facet patch {surf.surface_id}", pupil_rays_cut=beyond)
    share = beyond / (here + beyond)
    pk.jones = pk.jones.copy()
    pk.jones[0] = pk.jones[0] * math.sqrt(1.0 - share)
    lost = p_in * share
    accounting.flow(pk, SINK_TERMINATED_OUT_OF_MODEL, lost, surf, "facet edge")
    known = pk.power_bound_W is None
    if known and accounting.negligible(pk, lost):
        return None
    reason = pk.gstate.reason or ErrorCode.OUT_OF_MODEL_SCOPE
    accounting.issue(make_issue(
        ErrorCode.FACET_EDGE_DIVIDES_BEAM, Status.OUT_OF_MODEL_SCOPE,
        f"{beyond} of {here + beyond} pupil rays meet other facets, leaving a power fraction of {share:.4g} untraced beyond the patch.",
        reason_code=reason.value,
        location=f"surface:{surf.surface_id}", path_id=pk.path_id, loss_fraction=share, pupil_rays_cut=beyond,
        pupil_rays_live=here + beyond, facet_surface=surf.facet.mesh_id,
        **({"untraced_power_W": lost} if known else {})))
    return None


def aperture_frame(cfg: NumericalConfig, surf: SurfaceG, h: Hits, chief_cos: float) -> tuple[Array, Array, float]:
    """In-plane axes and projection factor of the beam footprint on the aperture coordinates (``transmission_fraction``).

    Planes and spheres: the surface's ``(u, v)`` axes and the chief-ray ``cos``. A sag surface measures its clear
    aperture on the transverse coordinates ``(a, b)``: locally the beam meets the tangent plane at the hit (normal
    ``N``), whose points map to ``(a, b)`` along the axis ``n``; the axes are ``u`` and ``v`` lifted onto that plane
    along ``n`` (``u - (u.N)/(n.N) n``) and the area factor is ``|d.N| / (n.N)``."""
    if surf.geometry != "sag":
        return surf.u_axis, surf.v_axis, chief_cos
    nrm = h.normal[0]
    along = max(float(dot(nrm, surf.normal)), cfg.zero_vector_tol)
    u = surf.u_axis - (float(dot(surf.u_axis, nrm)) / along) * surf.normal
    v = surf.v_axis - (float(dot(surf.v_axis, nrm)) / along) * surf.normal
    return u, v, chief_cos / along


def relaunch_differential(cfg: NumericalConfig, pk: _Packet, surf: SurfaceG, h: Hits, transfer: Array | None) -> None:
    """Relaunch the differential rays about the promoted reference ray (row 0, at its hit on ``surf``; ``h`` is updated
    in place) as ``_root_packet`` launches them about the chief ray: displaced by ``+-dx`` along its basis vectors, and
    tilted by ``+-da``, each started ``RELAUNCH_BACKOFF_MM`` before the surface on its way to it. Their input differences
    on the surface's ``(u, v, l_u, l_v)`` (``D_in``) and the chief ray's transfer up to here (``transfer``, ``M_1``) give
    ``_Packet.transfer_base = D_in^-1 M_1``. Without ``M_1`` (it was not sampled or lost) or where a relaunched ray
    misses the surface, the differential rays retire (no transfer behind the promotion)."""

    n_rays = pk.o.shape[0]
    rows = np.arange(n_rays - pk.differential, n_rays)
    if transfer is None or rows.size != DIFFERENTIAL_RAY_COUNT:
        pk.alive[rows] = False
        return
    d0, e1, e2, p0 = pk.d[0], pk.e1[0], pk.e2[0], h.point[0]
    dx, da = cfg.first_order_position_step_mm, cfg.first_order_angle_step_rad
    shifts = np.array([dx * e1, -dx * e1, dx * e2, -dx * e2])
    d_tilt, _ = normalize(d0 + np.array([da * e1, -da * e1, da * e2, -da * e2]), cfg.zero_vector_tol)
    dirs = np.vstack([np.repeat(d0[None, :], 4, 0), d_tilt])
    ends = np.vstack([p0 + shifts, np.repeat(p0[None, :], 4, 0)])
    hd = intersect(surf, ends - RELAUNCH_BACKOFF_MM * dirs, dirs, cfg)
    if not bool(np.isfinite(hd.t).all()):
        pk.alive[rows] = False
        return
    state = np.column_stack([hd.u, hd.v, dot(dirs, surf.u_axis), dot(dirs, surf.v_axis)])
    d_in = [[float(state[2 * j][i] - state[2 * j + 1][i]) for j in range(4)] for i in range(4)]
    inverse = _inverse4(d_in)
    if inverse is None:
        pk.alive[rows] = False
        return
    pk.transfer_base = matmul(np.array(inverse, dtype=np.float64), np.asarray(transfer, dtype=np.float64))
    e1_rows, e2_rows = parallel_transport_basis(np.repeat(e1[None, :], 8, 0), np.repeat(e2[None, :], 8, 0),
                                                np.repeat(d0[None, :], 8, 0), dirs, cfg.antiparallel_tol)
    step = hd.t - RELAUNCH_BACKOFF_MM
    pk.o[rows], pk.d[rows], pk.e1[rows], pk.e2[rows] = hd.point, dirs, e1_rows, e2_rows
    pk.jones[rows] = pk.jones[0]
    pk.opl[rows], pk.length[rows] = path_lengths_after(pk.opl[0], pk.length[0], pk.n, step)
    pk.alive[rows] = True
    h.t[rows], h.point[rows], h.normal[rows], h.inside[rows], h.u[rows], h.v[rows] = hd.t, hd.point, hd.normal, hd.inside, hd.u, hd.v


def geometric_divergence(bounding: bool, accounting: TraceAccounting, pk: _Packet, surf: SurfaceG, diverged: NDArray[np.bool_]) -> str | None:
    """A beam without a valid Gaussian state some of whose live pupil samples part from it on the way to the surface
    ``surf`` its reference ray meets next (``diverged``: they pass beside that element's support, or meet another surface
    first): on the geometric pupil-sample basis the light they carry leaves the beam there. The beam goes on with the
    share ``n_stay / n_live`` of its power; the rest is booked ``APERTURE_TRUNCATION`` at ``surf`` and handed on as an
    ``UntracedBranch`` with the parted rays (light passing beside the element, followed by the untraced-light bounds).
    The power's sampling resolution grows by the samples whose cells may straddle the parting (a live neighbour with
    the other fate) over those that stay (``GEOMETRIC_POWER_BASIS``). Where every live sample parts, no sample is left to
    share the power the reference ray goes on with: it is not computed and the path ends (``_not_computed``; the
    termination is returned). A probe, a beam behind a central obstruction (its envelope decides), one of unknown power
    or without live samples is left as it is. With a valid Gaussian state the Gaussian integrals at each support and
    aperture decide instead (``ApertureClipping.spill_beside``)."""
    if pk.gstate.valid or bounding or pk.power_bound_W is not None or pk.chief_obstructed or not pk.pupil_total:
        return None
    annulus = pk.pupil_mask()
    live = pk.alive & annulus
    gone = diverged & annulus
    n_live, n_gone = int(live.sum()), int(gone.sum())
    if n_gone == 0 or n_live == 0:
        return None
    if n_gone >= n_live:
        return accounting.not_computed(pk, surf, f"the way to {surf.surface_id}", pupil_rays_parted=n_gone)
    n_stay = n_live - n_gone
    p_in = pk.chief_power()
    gone_W = p_in * (n_gone / n_live)
    boundary = int(pupil_cells.boundary_cells(pk, live, gone, outer=False).sum())
    accounting.branch(pk, SINK_APERTURE_TRUNCATION, surf, pk.d[0], pk.gstate, gone_W, alive=pk.alive & gone)
    pk.jones = pk.jones.copy()
    pk.jones[0] = pk.jones[0] * math.sqrt(n_stay / n_live)
    accounting.flow(pk, SINK_APERTURE_TRUNCATION, gone_W, surf, "beside")
    pupil_cells.add_sampling(pk, boundary / n_stay)
    reason = pk.gstate.reason or ErrorCode.OUT_OF_MODEL_SCOPE
    accounting.issue(make_issue(
        ErrorCode.GEOMETRIC_POWER_BASIS, Status.WARNING,
        f"Without a valid Gaussian profile, the beam loses {gone_W:.4g} W to the {n_gone} of "
        f"{n_live} pupil rays that leave it before this surface.",
        location=f"surface:{surf.surface_id}", path_id=pk.path_id, reason_code=reason.value, pupil_rays_cut=n_gone,
        pupil_rays_live=n_live, pupil_rays_on_boundary=boundary, transmitted_fraction=n_stay / n_live,
        transmitted_power_W=p_in - gone_W, cut_power_W=gone_W, sampling_resolution_W=pk.sampling * (p_in - gone_W),
        suggested_action="read power_W within its sampling resolution; raise compute_budget.pupil_ring_count and pupil_points_per_ring together to narrow it (about as 1 / rings)"))
    return None


def report_clip(accounting: TraceAccounting, pk: _Packet, surf: SurfaceG, h: Hits, chief_cos: float, *,
                 promoted: dict[str, Any] | None = None) -> None:
    """``CLIPPED``: the chief ray falls outside the clear aperture. ``promoted``: the beam goes on as its pupil samples
    that pass (``ApertureClipping.promote_reference``; the numbers: how many pass, the reference ray, the power that passes)."""
    ap = surf.aperture
    aoi = float(incidence_deg(chief_cos, pk.d[0], interfaces.chief_plane_normal(surf, h)))
    u0, v0 = float(h.u[0]), float(h.v[0])
    ctx: dict[str, Any] = {
        "position_mm": [float(x) for x in h.point[0]], "aoi_deg": aoi, "aperture_shape": ap.shape,
        "surface_uv_mm": [u0, v0], "path_id": pk.path_id, "reference_promoted": promoted is not None,
    }
    stated, required = apertures.clip_context(ap, u0, v0, chief_cos)
    # A side-wall AOI cannot be used to foreshorten the end aperture.
    ctx.update({k: v for k, v in stated.items() if not h.chief_on_wall or not k.startswith("projected_")})
    if pk.gstate.valid:
        ctx.update(beam_radius_x_mm=pk.gstate.radius("x"), beam_radius_y_mm=pk.gstate.radius("y"))
    if h.chief_on_wall:
        assert h.wall is not None
        live = pk.alive & pk.pupil_mask()
        ctx.update(contact="side_wall", pupil_rays_live=int(live.sum()), pupil_rays_on_wall=int((live & h.wall).sum()))
        reason = "chief ray meets the opaque side wall"
        action = "Inspect the wall contact in the ray data."
    else:
        ctx["contact"] = "aperture_rim"
        ctx["suggested_min_aperture_radius_mm"] = required + (max(pk.gstate.radius("x"), pk.gstate.radius("y")) if pk.gstate.valid else 0.0)
        reason = "chief ray falls outside the clear aperture"
        action = "Inspect the blocked path in the ray data."
    message = f"{reason}: beam blocked"
    if promoted is not None:
        ctx.update(promoted)
        power = (f"{promoted['transmitted_power_W']:.4g} W" if "transmitted_power_W" in promoted
                 else f"at most {promoted['power_upper_bound_W']:.4g} W")
        message = (f"{reason} and {promoted['pupil_rays_passing']} of {promoted['pupil_rays_live']} pupil rays pass "
                   f"({power}), with the ray nearest their centroid as the new reference and no Gaussian metrics.")
        action = "Inspect the passing pupil rays in the ray data."
    accounting.issue(make_issue(
        # (a physical outcome the calculation completes: the beam is stopped there, a target on what it reaches decides)
        ErrorCode.CLIPPED, Status.WARNING, message,
        location=f"surface:{surf.surface_id}", suggested_action=action, **ctx,
    ))


@dataclass(eq=False)
class ApertureClipping:
    """Clip the beam at a clear aperture or facet and account for the light that leaves it."""

    scene: Scene
    out: TraceOutput
    cfg: NumericalConfig
    bounding: bool
    quad_rule: tuple[Array, Array]
    paths: PacketOperations
    accounting: TraceAccounting
    axicon_ids: frozenset[str]
    interior: dict[str, set[str]]
    tessellated_ids: frozenset[str]
    keep_faint: bool
    pupil_cells: PupilCells
    straight: StraightPropagation
    light_beside: LightBeside

    def aberrated_cut(self, pk: _Packet, h: Hits, region: ApertureG | None, chief_cos: float) -> RaySpread | None:
        """Test the incident pupil before the opening retires rays. An edge beyond both the projected
        envelope and the ray footprint needs no fractional capture model (as in unresolved_reach)."""
        if pk.chief_obstructed or not pk.gstate.valid or region is None or not apertures.bounded(region):
            return None
        rays = np.flatnonzero(pk.alive & pk.pupil_mask())
        if rays.size < 2:
            return None
        g, cfg = pk.gstate, self.cfg
        spread = gaussian_ray_spread(g, h.point[0], pk.d[0], h.point[rays], pk.d[rays], self.pupil_cells.pupil_launch(pk, rays), cfg)
        if spread is None or spread.ratio <= cfg.gaussian_max_ray_spread_ratio:
            return None
        du, dv = h.u[rays] - h.u[0], h.v[rays] - h.v[0]
        far2 = float((du * du + dv * dv).max())
        width = max(g.radius("x"), g.radius("y")) / max(chief_cos, cfg.zero_vector_tol)
        reach = cfg.aperture_quad_extent_sigmas * math.sqrt(far2 + width * width)
        room = apertures.room(region, float(h.u[0]), float(h.v[0]))
        if not region.obstruction and abs(room) >= reach:
            return None
        return spread

    def withhold_capture(self, pk: _Packet, surf: SurfaceG, spread: RaySpread | None) -> None:
        """An invalid envelope gives neither a lower nor an upper estimate of the transmitted fraction.
        Keep the incident power as a passive bound and book it only once, even across successive stops."""
        code = ErrorCode.GAUSSIAN_ABERRATION_DOMINATED if spread else ErrorCode.OUT_OF_MODEL_SCOPE
        facts = spread.facts(self.cfg) if spread else {}
        why = spread.message(self.cfg) if spread else "An upstream rim has changed the incident profile."
        text = why + " The power within the finite opening is unknown, at most the incident power."
        if not self.bounding and pk.gstate.truncated:
            self.out.unresolved_repeated_cut = True
        pk.gstate = pk.gstate.invalidated(code, text, **facts)
        if not self.bounding:
            oid = surf.interaction.observation_id
            power = pk.chief_power() if pk.power_bound_W is None else pk.power_bound_W
            self.accounting.gaussian_reported.add((pk.path_id, code.value))
            self.accounting.issue(make_issue(
                code, Status.OUT_OF_MODEL_SCOPE, text, location=f"observation:{oid}" if oid else f"surface:{surf.surface_id}",
                path_id=pk.path_id, **facts, power_upper_bound_W=power, untraced_power_W=power,
                suggested_action="Read the power bounds and the pupil-ray spot."))
            self.accounting.power_not_computed(pk, surf, TRUNCATED_NOT_FOLLOWED)

    def repeated_cut(self, pk: _Packet, surf: SurfaceG, h: Hits, chief_cos: float, p_in: float, fraction: float) -> float:
        """Carry the power ceiling through a second or later rim. Only the unavoidable
        reduction of that ceiling leaves the ledger. Bound the remaining shortfall
        on this path, including on its subsequent forks.
        """
        if surf.facet is not None:
            self.withhold_capture(pk, surf, None)
            return 1.0
        support = support_of(surf)
        if pk.medium not in self.interior.get(surf.owner_id, ()) and apertures.bounded(support):
            centre = (float(h.u[0]), float(h.v[0]))
            outside = beyond_share(self.cfg, self.quad_rule, pk.gstate, support, centre, *aperture_frame(self.cfg, surf, h, chief_cos))
            if (surf.interaction.kind == "aperture_stop" and surf.interaction.transmittance == 1.0
                    and surf.interaction.scatter is None and surf.geometry == "plane"):
                # A lossless plate passes the opening and the exterior unchanged. Their
                # union is one projection, so their shared ceiling is charged only once.
                # The exterior is a subset of the rejected region, integrated separately.
                fraction += min(outside, 1.0 - fraction)
            else:
                # Restrict the *incident* field to the exterior. Even a zero reference
                # tail permits e² there. The bypass has neither the surface's response
                # nor a Gaussian profile. Its upper bound is not a second ledger flow.
                # A tilted curved support has no established planar shadow, so
                # allow the whole rejected part to bypass it.
                if bounds.off_axis_curved(surf, pk.d[0]):
                    outside = 1.0 - fraction
                bypass = p_in * pk.gstate.capture_bounds(outside)[0]
                if bypass > 0.0 and pk.power_bound_W is None:
                    self.out.turned_shares.append(TurnedShare(
                        pk.src.source_id, pk.spectral_index, pk.wavelength_nm, pk.path_id, surf.surface_id, bypass, p_in,
                        pk.medium, h.point[0].copy(), pk.d[0].copy(), math.inf, 0.5 * math.pi, pk.src.coherence_group,
                        line_coherence_length_mm(pk.src, pk.spectral_index), tuple(pk.lineage), pk.scope_behind(), bypass=True))
        high, extra, _ = pk.gstate.capture_bounds(fraction)
        pk.gstate = pk.gstate.after_aperture(fraction, high, extra)
        if 1.0 - high > self.cfg.gaussian_clip_scope_fraction:
            pk.gstate = pk.gstate.invalidated(ErrorCode.OUT_OF_MODEL_SCOPE,
                                             "The reduction of the power ceiling exceeds the Gaussian truncation limit.",
                                             ceiling_reduction_fraction=1.0 - high)
            if not self.bounding:
                self.accounting.report_gaussian_state(pk, surf)
        if not self.bounding and pk.power_bound_W is None:
            self.record_shortfall(pk, surf, p_in, high, extra)
        return high

    def record_shortfall(self, pk: _Packet, surf: SurfaceG, p_in: float, high: float, extra: float) -> None:
        shortfall = p_in * extra
        if not shortfall:
            return
        pk.take(surf.surface_id, shortfall)
        self.accounting.issue(make_issue(
            ErrorCode.POWER_TAKEN_BEFORE_PLANE, Status.WARNING,
            "An upstream rim changed the Gaussian profile. This opening passes at most "
            f"{p_in * high:.4g} W. The possible shortfall increases by {shortfall:.4g} W.",
            location=f"surface:{surf.surface_id}", path_id=pk.path_id, surface_ids=[surf.surface_id],
            next_surface_id=surf.surface_id, power_upper_bound_W=p_in * high, additional_loss_upper_W=shortfall,
            suggested_action="Read the plane's power interval or propagate the field from before the first rim."))

    def apply(self, pk: _Packet, surf: SurfaceG, h: Hits, plane_normal: Array, chief_cos: float,
              p_in: float, central: Obstruction) -> tuple[Hits, Array, float] | str:
        """Pass the beam through the clear aperture, returning its reference hit or the path termination."""
        cfg = self.cfg
        if pk.chief_obstructed:
            # the chief ray is a reference axis: the annulus must pass whole, else it is not followed
            term = self.annulus_through_aperture(pk, surf, h, chief_cos)
            if term is not None:
                return term
        else:
            pup_out = pk.alive & ~h.inside
            spread = self.aberrated_cut(pk, h, surf.aperture, chief_cos)
            if spread is not None:
                self.withhold_capture(pk, surf, spread)
            elif pk.gstate.valid and pk.gstate.truncated and not h.inside[0]:
                # Promotion or a central obstruction would require a fresh split of the field.
                self.withhold_capture(pk, surf, None)
            if h.wall is not None and pk.gstate.valid and not self.bounding:
                # On the side wall the normal is perpendicular to the aperture axis. A tangent-plane Gaussian
                # cannot give the power crossing the end face. A surviving part takes the usual sampled basis.
                pupils = pk.alive & pk.pupil_mask()
                cut_wall = h.chief_on_wall or bool((pupils & h.wall).any())
                if cut_wall and (h.inside[0] or bool((pupils & h.inside & np.isfinite(h.t)).any())):
                    pk.gstate = pk.gstate.invalidated(ErrorCode.OUT_OF_MODEL_SCOPE,
                        "the opaque side wall cuts the beam outside the aperture plane, so Gaussian transmission is unavailable")
                    self.accounting.report_gaussian_state(pk, surf)
            if not bool(h.inside[0]):
                if not obstruction.in_central_obstruction(self.cfg, surf.aperture, h):
                    promoted = self.promote_reference(pk, surf, h, chief_cos, p_in)
                    if promoted is None:
                        self.accounting.report_clip(pk, surf, h, chief_cos)
                        self.accounting.clipped_branch(pk, surf, h, chief_cos, p_in)
                        self.paths.end_event(pk, "clipped", float(incidence_deg(chief_cos, pk.d[0], plane_normal)))
                        pk.alive[:] = False
                        return CLIPPED
                    term, h = promoted
                    if term is not None:
                        return term
                    # (from here the promoted reference ray is row 0: its hit, its local normal)
                    plane_normal = interfaces.chief_plane_normal(surf, h)
                    chief_cos = abs(float(dot(pk.d[0], plane_normal)))
                    p_in = pk.chief_power()
                else:
                    term = central.pass_obstruction(pk, surf, h, chief_cos, p_in)
                    if term is not None:
                        return term
            else:
                cut = pup_out & pk.pupil_mask()
                if surf.facet is not None and not pk.gstate.valid and pk.facet_diverged:
                    term = facet_edge_geometric(self.bounding, self.accounting, pk, surf, h, p_in)
                    if term is not None:
                        return term
                    p_in = pk.chief_power()
                if not pk.gstate.valid and not self.bounding and spread is None and apertures.bounded(surf.aperture):
                    # no valid Gaussian (e.g. severely truncated upstream): the power this aperture passes is the share of
                    # the equal-power pupil samples that pass it, where they represent the beam (a probe goes on with its
                    # whole power: an upper bound of what passes)
                    term = self.geometric_aperture(pk, surf, h, cut, p_in)
                    if term is not None:
                        return term
                pk.alive = pk.alive & ~pup_out
            if apertures.bounded(surf.aperture) and pk.gstate.valid and not pk.chief_obstructed:
                beside = 0.0  # (the share of the beam that goes on beside the element as a traced branch)
                ap_u, ap_v, ap_cos = aperture_frame(self.cfg, surf, h, chief_cos)
                frac = transmission_fraction(pk.gstate, surf.aperture, (float(h.u[0]), float(h.v[0])), ap_u, ap_v,
                                             ap_cos, cfg, self.quad_rule)
                code = None
                if pk.gstate.truncated:
                    frac = self.repeated_cut(pk, surf, h, chief_cos, p_in, frac)
                elif surf.facet is not None:  # (beyond a patch's edge lie the neighbouring facets, not the surround)
                    facet_edge(self.cfg, self.accounting, pk, surf, p_in, 1.0 - frac)
                    if self.accounting.spent(pk):
                        self.paths.end_event(pk, "zero_power")
                        return ZERO_POWER
                    frac = 1.0
                else:
                    beside = self.spill_beside(pk, surf, h, chief_cos, pk.gstate, p_in, frac)
                    pk.gstate, code = mark_truncation(pk.gstate, 1.0 - frac, cfg)
                if code is not None:
                    status = Status.OUT_OF_MODEL_SCOPE if code is ErrorCode.GAUSSIAN_SEVERE_TRUNCATION else Status.WARNING
                    self.accounting.issue(make_issue(code, status, f"aperture truncates {1.0 - frac:.4g} of the beam power",
                                           location=f"surface:{surf.surface_id}", loss_fraction=1.0 - frac,
                                           beam_radius_x_mm=pk.gstate.radius("x") if pk.gstate.valid else None,
                                           suggested_action="Read the power lost at the aperture in the power ledger."))
                if frac < 1.0:
                    pk.jones = pk.jones.copy()
                    pk.jones[0] = pk.jones[0] * math.sqrt(max(frac, 0.0))
                    quantum = cfg.power_ledger_fraction_resolution
                    self.accounting.flow(pk, SINK_APERTURE_TRUNCATION, p_in * round((1.0 - frac - beside) / quantum) * quantum, surf, "aperture")
                if self.accounting.spent(pk):
                    self.paths.end_event(pk, "zero_power")
                    return ZERO_POWER
            if self.accounting.spent(pk):
                self.paths.end_event(pk, "zero_power")
                return ZERO_POWER
            if apertures.bounded(surf.aperture) and not pk.chief_obstructed:
                pupil_cells.note_opening(self.bounding, pk, surf.surface_id, surf.aperture, h)
        return h, plane_normal, chief_cos

    def spill_beside(self, pk: _Packet, surf: SurfaceG, h: Hits, chief_cos: float, gstate: GState, p_in: float,
                      opening_fraction: float) -> float:
        """The part of a beam whose chief ray passes a clear aperture that falls beyond the element's support (clear
        aperture grown by the mount ring, or the outline): it passes beside the element, booked inside
        ``APERTURE_TRUNCATION`` but going on physically (``UntracedBranch``). Only for light travelling in the element's
        surround: inside the element's own body (a lens's glass) the part beyond the support meets the element's edge or
        mount, an ordinary known loss like the main beam's (booked ``APERTURE_TRUNCATION``, no branch).

        Beside a lens inside the beam that light goes on as a traced branch instead (``LightBeside``). Returns the share of the
        beam's power that branch takes along (0: none): the caller books it nowhere."""
        if not gstate.valid:
            return 0.0
        if pk.medium in self.interior.get(surf.owner_id, ()):
            return 0.0
        support = support_of(surf)
        if not apertures.bounded(support):
            return 0.0
        traced = self.light_beside.go_on(pk, surf, h, p_in)
        if traced > 0.0:
            return traced
        ap_u, ap_v, ap_cos = aperture_frame(self.cfg, surf, h, chief_cos)
        centre = (float(h.u[0]), float(h.v[0]))
        # (at most this much passes beside the support)
        beyond_W = beyond_share(self.cfg, self.quad_rule, gstate, surf.aperture, centre, ap_u, ap_v, ap_cos, opening_fraction) * p_in
        if self.accounting.negligible(pk, beyond_W):
            if self.keep_faint:
                self.accounting.branch(pk, SINK_APERTURE_TRUNCATION, surf, pk.d[0], gstate, beyond_W)
            else:
                self.accounting.leave_out(pk, beyond_W)
            return 0.0
        beside = beyond_share(self.cfg, self.quad_rule, gstate, support, centre, ap_u, ap_v, ap_cos)
        self.accounting.branch(pk, SINK_APERTURE_TRUNCATION, surf, pk.d[0], gstate, beside * p_in)
        return 0.0

    def annulus_through_aperture(self, pk: _Packet, surf: SurfaceG, h: Hits, chief_cos: float) -> str | None:
        """An obstructed packet meets a surface with its reference axis: the annulus passes the clear aperture only when
        every live ray of it does and the whole envelope of the unobstructed beam (its Gaussian state) fits inside it (at
        most ``negligible_power_fraction`` of the envelope's power outside: the annulus is part of that beam). Otherwise the
        power that passes is not computed (``ApertureClipping.annulus_not_followed``: the issue ``ANNULAR_BEAM_NOT_FOLLOWED``; the rays that
        pass go on with a power that is not known)."""
        annulus = pk.alive & pk.pupil_mask()
        cut = annulus & ~h.inside
        if bool(cut.any()):
            term = self.annulus_not_followed(
                pk, surf, f"{int(cut.sum())} of {int(annulus.sum())} pupil rays miss the clear aperture",
                pupil_rays_cut=int(cut.sum()), pupil_rays_live=int(annulus.sum()))
            if term is None:
                pk.alive = pk.alive & ~cut  # (the rays the aperture cuts are retired; the rest goes on)
            return term
        if h.chief_on_wall:
            return self.annulus_not_followed(pk, surf, "the reference axis hits the opaque side wall", contact="side_wall")
        if not apertures.bounded(surf.aperture):
            return None
        if not pk.gstate.valid:
            return self.annulus_not_followed(
                pk, surf, "the unobstructed beam envelope is unknown at the aperture",
                reason_code=(pk.gstate.reason or ErrorCode.OUT_OF_MODEL_SCOPE).value)
        aperture = surf.aperture
        if aperture.holes:
            if not obstruction.holes_in_shadow(self.cfg, pk, surf, h):
                return self.annulus_not_followed(
                    pk, surf, "the aperture holes may extend outside the obstruction's shadow", holes_in_shadow_proven=False)
            aperture = replace(aperture, holes=())  # (inside the shadow: no light of the annulus reaches them)
        ap_u, ap_v, ap_cos = aperture_frame(self.cfg, surf, h, chief_cos)
        inside = transmission_fraction(pk.gstate, aperture, (float(h.u[0]), float(h.v[0])), ap_u, ap_v, ap_cos, self.cfg,
                                       self.quad_rule)
        if not obstruction.whole_annulus_inside(self.cfg, pk, surf, h, surf.aperture, 1.0 - inside):
            return self.annulus_not_followed(
                pk, surf, f"a fraction of {1.0 - inside:.4g} of the unobstructed envelope falls outside the clear aperture",
                envelope_outside_fraction=1.0 - inside)
        return None

    def clipped_branch(self, pk: _Packet, surf: SurfaceG, h: Hits, chief_cos: float, p_in: float) -> None:
        """Book the beam to ``CLIPPED``. Probe the part inside the opening, or bound it by the incident power
        at a side wall or without a valid Gaussian state. The probe contributes no traced arrival."""
        if not pk.gstate.valid or h.chief_on_wall:
            if h.chief_on_wall:
                # The probe's leg starts at the wall contact. The owning face may even be parallel to the
                # ray, in which case using that face can count a plane behind the wall a second time.
                n = h.normal[0]
                pk = replace(pk, segment_normal=(float(n[0]), float(n[1]), float(n[2])), segment_surface=None)
            self.accounting.branch(pk, SINK_CLIPPED, surf, pk.d[0], pk.gstate, p_in)
            return
        ap_u, ap_v, ap_cos = aperture_frame(self.cfg, surf, h, chief_cos)
        opening = transmission_fraction(pk.gstate, surf.aperture, (float(h.u[0]), float(h.v[0])), ap_u, ap_v, ap_cos, self.cfg,
                                        self.quad_rule)
        # (its pupil rays: those inside the opening)
        self.accounting.branch(pk, SINK_CLIPPED, surf, pk.d[0], pk.gstate, opening * p_in, alive=pk.alive & h.inside)
        beside = self.spill_beside(pk, surf, h, chief_cos, pk.gstate, p_in, opening)
        if beside > 0.0:  # (the path ends here with the rest)
            pk.jones = pk.jones.copy()
            pk.jones[0] = pk.jones[0] * math.sqrt(1.0 - beside)

    def promote_reference(self, pk: _Packet, surf: SurfaceG, h: Hits, chief_cos: float,
                           p_in: float) -> tuple[str | None, Hits] | None:
        """The chief ray falls on the opaque rim beyond the clear aperture while live pupil samples pass the opening: the
        beam goes on as those samples, and the passing sample nearest their centroid becomes its reference ray (row 0)
        from here on -- every later decision (the next surface, the interaction coefficients, the plane crossings) is taken
        on it, as on the chief ray before. ``None``: the beam is not continued (the trace keeps the whole-beam ``CLIPPED``
        outcome): a probe, no pupil samples or none passing, a facet patch, a crystal leg, a power or polarization that is
        not known. Otherwise ``(termination, h)``: the hits with the reference's row (``termination`` set: the path ends).

        Power behind the aperture:
        * a valid Gaussian state: the Gaussian power inside the opening (``transmission_fraction``, exact for the incident
          Gaussian beam); the rest is booked ``APERTURE_TRUNCATION`` (the part beyond the element's support handed on as
          light passing beside it, ``ApertureClipping.spill_beside``). The light that passed is not a Gaussian beam about its new reference:
          the state becomes invalid (``GAUSSIAN_SEVERE_TRUNCATION``) and later edges take the geometric pupil-sample basis.
        * no valid Gaussian state: the geometric pupil-sample basis (``ApertureClipping.geometric_aperture``: the share of the equal-power
          samples that pass, with its sampling resolution; not computed where the samples do not follow the beam's
          diffraction).

        The reference's position, direction, polarization basis, Jones vector (scaled to the power that passes), optical
        path and length are the promoted sample's; the arrivals behind it say so (``reference_promoted``). The differential
        rays are relaunched about it, so the samples' diffraction check behind it keeps a first-order transfer (composed with
        the chief ray's up to here: ``pupil_cells.first_order``); an arrival reports no first-order transfer (``TRANSFER_PROMOTED``).
        The group path keeps the chief ray's up to here. Edge diffraction is not modelled, as for every cut."""
        cfg = self.cfg
        if (self.bounding or not pk.pupil_total or surf.facet is not None or pk.crystal is not None
                or pk.power_bound_W is not None or pk.polarization_open):
            return None
        annulus = pk.pupil_mask()
        live = pk.alive & annulus
        passing = live & h.inside & np.isfinite(h.t)
        if not bool(passing.any()):
            return None
        transfer, _why = pupil_cells.first_order(self.cfg, self.axicon_ids, self.tessellated_ids, pk, surf, h, promoted=True)  # (about the chief ray, before its rays retire)
        cut = live & ~passing
        if pk.gstate.valid:
            ap_u, ap_v, ap_cos = aperture_frame(self.cfg, surf, h, chief_cos)
            frac = transmission_fraction(pk.gstate, surf.aperture, (float(h.u[0]), float(h.v[0])), ap_u, ap_v, ap_cos, cfg,
                                         self.quad_rule)
            if frac <= 0.0:
                return None
            beside = self.spill_beside(pk, surf, h, chief_cos, pk.gstate, p_in, frac)
            gstate, _code = mark_truncation(pk.gstate, 1.0 - frac, cfg)
            text = "The chief ray misses the aperture, so the surviving pupil rays have no Gaussian beam metrics."
            behind = gstate if not gstate.valid else gstate.invalidated(ErrorCode.GAUSSIAN_SEVERE_TRUNCATION, text, loss_fraction=1.0 - frac)
            self.accounting.issue(make_issue(ErrorCode.GAUSSIAN_SEVERE_TRUNCATION, Status.OUT_OF_MODEL_SCOPE,
                                   f"aperture truncates {1.0 - frac:.4g} of the beam power", location=f"surface:{surf.surface_id}",
                                   loss_fraction=1.0 - frac, path_id=pk.path_id,
                                   suggested_action="Read the power lost at the aperture in the power ledger."))
            pk.jones = pk.jones.copy()
            pk.jones[0] = pk.jones[0] * math.sqrt(frac)
            quantum = cfg.power_ledger_fraction_resolution
            lost = round((1.0 - frac - beside) / quantum) * quantum
            if lost > 0.0:
                self.accounting.flow(pk, SINK_APERTURE_TRUNCATION, p_in * lost, surf, "aperture")
        else:
            behind = pk.gstate
            term = self.geometric_aperture(pk, surf, h, cut, p_in)
            if term is not None:
                self.accounting.report_clip(pk, surf, h, chief_cos)
                return term, h
        # Keep the incident pupil live until the clip report counts wall and face contacts.
        rows = np.flatnonzero(passing)
        n_pass, n_live = int(rows.size), int(live.sum())
        # the reference: the passing sample nearest the centroid of the passing samples (on the surface's u, v; the lowest
        # row on a tie)
        cu = correctly_rounded_sum(float(x) for x in h.u[rows]) / n_pass
        cv = correctly_rounded_sum(float(x) for x in h.v[rows]) / n_pass
        du, dv = h.u[rows] - cu, h.v[rows] - cv
        k = int(rows[int(np.argmin(du * du + dv * dv))])
        su, sv = float(h.u[k]) - float(h.u[0]), float(h.v[k]) - float(h.v[0])
        shift = math.sqrt(su * su + sv * sv)
        # (the power behind: computed, or -- where the samples do not follow the diffraction -- not computed, at most the bound)
        passed = ({"power_upper_bound_W": pk.power_bound_W, "untraced_power_W": pk.power_bound_W} if pk.power_bound_W is not None
                  else {"transmitted_power_W": pk.chief_power(), "transmitted_fraction": pk.chief_power() / p_in if p_in > 0.0 else 0.0})
        self.accounting.report_clip(pk, surf, h, chief_cos, promoted={
            "pupil_rays_passing": n_pass, "pupil_rays_live": n_live, "reference_pupil_ray": k, "reference_shift_mm": shift,
            **passed})
        pk.gstate = behind
        # row 0 becomes the promoted sample
        pk.o, pk.d, pk.e1, pk.e2 = pk.o.copy(), pk.d.copy(), pk.e1.copy(), pk.e2.copy()
        pk.opl, pk.length, pk.jones, pk.alive = pk.opl.copy(), pk.length.copy(), pk.jones.copy(), pk.alive & ~cut
        for arr in (pk.o, pk.d, pk.e1, pk.e2, pk.opl, pk.length):
            arr[0] = arr[k]
        chief_p, sample_p = power2(pk.jones[0]), power2(pk.jones[k])
        if sample_p > 0.0:
            pk.jones[0] = pk.jones[k] * math.sqrt(chief_p / sample_p)
        pk.alive[0] = True
        h = Hits(h.t.copy(), h.point.copy(), h.normal.copy(), h.inside.copy(), h.u.copy(), h.v.copy())
        for arr in (h.t, h.point, h.normal, h.inside, h.u, h.v):
            arr[0] = arr[k]
        pk.reference_promoted = (*pk.reference_promoted, surf.surface_id)
        pk.transfer_base = None
        if pk.differential:
            relaunch_differential(self.cfg, pk, surf, h, transfer)
        return None, h

    def geometric_aperture(self, pk: _Packet, surf: SurfaceG, h: Hits, cut: NDArray[np.bool_], p_in: float) -> str | None:
        """A beam without a valid Gaussian state whose chief ray passes a bounded clear aperture (``cut``: the live pupil rays
        it cuts): the geometric pupil-sample basis, where its samples represent the beam.

        * The samples do not follow the beam's diffraction (``PupilCells.sample_picture``: the spread of the Gaussian beam they were
          launched from beyond them is more than ``GEOMETRIC_DIFFRACTION_RATIO`` of the radius they picture) and the aperture's
          edge comes within reach of the beam (``ApertureClipping.unresolved_reach``): what passes is not computed, the path ends
          (``_not_computed``). An aperture beyond that reach passes the beam whole.
        * Some samples are cut: ``_geometric_cut``.
        * None is cut, but the edge passes within one sample spacing beyond a sample at the frontier of the live samples
          (``pupil_cells.frontier_cells``): the edge may cut part of that sample's cell, which no sample resolves. The power stays and
          its sampling resolution grows by those samples' shares (``GEOMETRIC_POWER_BASIS``).

        Without differential rays to the surface (an axicon crossed, a differential ray retired) the diffraction spread is
        not known and the samples are taken to represent the beam."""
        live = pk.alive & pk.pupil_mask()
        if not bool(live.any()):
            return None
        why = self.unresolved_reach(pk, surf, h, live, surf.aperture)
        if why is not None:
            return self.accounting.not_computed(pk, surf, f"the clear aperture of {surf.surface_id}", **why)
        if bool(cut.any()):
            return self.accounting.geometric_cut(pk, surf, h, cut, p_in)
        cells = pupil_cells.frontier_cells(self.cfg, pk, live, h, surf.aperture)
        frontier = int(cells.sum())
        if not frontier:
            return None
        pupil_cells.mark_edge_cells(pk, cells)
        n_live = int(live.sum())
        pupil_cells.add_sampling(pk, frontier / n_live)
        known = pk.power_bound_W is None
        reason = pk.gstate.reason or ErrorCode.OUT_OF_MODEL_SCOPE
        power_text = (f"sampled power {p_in:.4g} W at {pk.sampling * p_in:.4g} W resolution" if known else "power unknown")
        self.accounting.issue(make_issue(
            ErrorCode.GEOMETRIC_POWER_BASIS, Status.WARNING,
            f"The aperture cuts no live pupil ray but may clip the cells of {frontier} of the {n_live} samples "
            f"({power_text}).", location=f"surface:{surf.surface_id}", path_id=pk.path_id,
            reason_code=reason.value, pupil_rays_cut=0, pupil_rays_live=n_live, pupil_rays_on_boundary=frontier,
            transmitted_fraction=1.0, **({"transmitted_power_W": p_in, "sampling_resolution_W": pk.sampling * p_in} if known else {}),
            suggested_action="read power_W within its sampling resolution; raise compute_budget.pupil_ring_count and pupil_points_per_ring together to narrow it (about as 1 / rings)"))
        return None

    def met_beside_chief(self, pk: _Packet, diverged: NDArray[np.bool_], nearest: NDArray[np.intp], lead: int,
                          lead_hit: Hits) -> tuple[str, ...]:
        """A beam with a valid Gaussian state some of whose pupil samples meet another physical surface first on the way to
        the surface ``lead`` its chief ray meets, at points where they would have reached ``lead`` inside its clear aperture
        (``diverged`` / ``nearest``: e.g. the back of a Cassegrain secondary mirror beside the chief ray of a decentred beam).
        The beam's power follows its chief ray: the Gaussian integrals at ``lead`` count that light as the beam's, which no
        longer carries it. Where the share of the beam whose energy-flow lines may meet the surface on this leg is bounded
        (``lower_share.possible_meeting_share``, as ``_taken_before`` bounds it for a plane on the leg; not a face of the
        body the beam travels in) the surface joins the shares taken on the way (``_Packet.take``: the beam's own light that
        reaches a plane behind lies between the power stated there less that bound and the power stated) with a
        ``POWER_TAKEN_BEFORE_PLANE`` warning -- only for a surface that stops the light it meets (``straight.stops_light``): light a
        mirror, a lens or plate face, a splitter or a scattering absorber turns may reach a plane behind, where the power
        stated is then no upper end. Otherwise it joins ``power_scope`` (the beam's power behind it is out of model scope,
        never a known value) with an ``OUT_OF_MODEL_SCOPE`` issue. Either issue states the share of the pupil
        samples the surface takes (equal-power samples: an estimate of the power share) and, for a plane or sag surface,
        the Gaussian integral of the beam over its support in the plane of its vertex (``bounds.support_share_beside``). Returns
        the surfaces counted. Samples that would have missed ``lead``'s clear aperture are
        not counted: the Gaussian integral at ``lead`` already takes that light out of the beam. Without a valid Gaussian
        state ``_geometric_divergence`` books their share instead; a beam behind a central obstruction (``Obstruction.obstruct``), a
        probe, a beam of unknown power, an observation plane (``_leg_end``) and another patch of the same facet surface
        (``FACET_EDGE_DIVIDES_BEAM``) keep their own rules."""
        if not pk.gstate.valid or self.bounding or pk.power_bound_W is not None or pk.chief_obstructed or not pk.pupil_total:
            return ()
        surfaces = self.scene.surfaces
        target = surfaces[lead]
        live = pk.alive & pk.pupil_mask()
        met = live & diverged & (nearest >= 0) & (nearest != lead) & np.isfinite(lead_hit.t) & lead_hit.inside
        if not bool(met.any()):
            return ()
        counts: dict[int, int] = {}
        for ray in np.flatnonzero(met):
            si = int(nearest[ray])
            other = surfaces[si]
            if other.interaction.kind == "observe":
                continue
            if target.facet is not None and other.facet is not None and other.facet.mesh_id == target.facet.mesh_id:
                continue
            counts[si] = counts.get(si, 0) + 1
        n_live = int(live.sum())
        counted: list[str] = []
        leg = self.straight.leg(pk, (lead_hit.point[0], lead_hit.normal[0], float(lead_hit.t[0])), lead)
        k_sigma = straight.beam_envelope_sigmas(self.accounting, pk)
        for si in sorted(counts):
            surface_id = surfaces[si].surface_id
            if surface_id in pk.power_scope:
                continue
            count = counts[si]
            counted.append(surface_id)
            p_in = pk.chief_power()
            share = bounds.support_share_beside(self.cfg, self.quad_rule, pk, surfaces[si])
            on_support = {} if share is None else {"support_fraction": share, "support_power_W": p_in * share}
            context = dict(location=f"surface:{surface_id}", path_id=pk.path_id, surface_ids=[surface_id],
                           next_surface_id=target.surface_id, pupil_rays_met=count, pupil_rays_live=n_live,
                           met_fraction=count / n_live, **on_support,
                           suggested_action="Read the incident power at a monitor before the surface.")
            bound = None
            if leg is not None and pk.medium not in self.interior.get(surfaces[si].owner_id, ()):
                bound = possible_meeting_share(surfaces[si], leg, k_sigma, self.cfg,
                                               self.accounting.boxes(pk, self.cfg.max_path_boxes))
            if bound is not None and straight.stops_light(self.scene, surface_id):
                pk.take(surface_id, p_in * bound)
                self.accounting.issue(make_issue(
                    ErrorCode.POWER_TAKEN_BEFORE_PLANE, Status.WARNING,
                    f"This surface intercepts at most {p_in * bound:.4g} W before the next chief-ray hit.",
                    taken_fraction_upper=bound, taken_power_upper_W=p_in * bound, **context))
                continue
            pk.power_scope = (*pk.power_scope, surface_id)
            self.accounting.issue(make_issue(
                ErrorCode.OUT_OF_MODEL_SCOPE, Status.OUT_OF_MODEL_SCOPE,
                f"{count} of {n_live} pupil rays meet this surface first, so downstream power is unknown because "
                + ("the trace cannot bound the intercepted share." if bound is None else "redirected light may reach a later plane."),
                interception="UNRESOLVED" if bound is None else "REDIRECTED", **context))
        return tuple(counted)

    def geometric_cut(self, pk: _Packet, surf: SurfaceG, h: Hits, cut: NDArray[np.bool_], p_in: float) -> str | None:
        """A beam without a valid Gaussian state (``GAUSSIAN_SEVERE_TRUNCATION`` upstream, ``GAUSSIAN_SURFACE_TOO_STRONG``, ...)
        whose chief ray passes a clear aperture that cuts some of its pupil rays (``cut``): the geometric pupil-sample basis.

        The pupil samples carry equal shares of the source line's power (``pupil.py``: equal-power rings and azimuths) and
        each keeps its share along its ray, so the aperture passes the share ``f = n_pass / n_live`` of the live pupil
        samples. The cut rays retire (as with a valid Gaussian state), the packet's power is scaled by ``f`` and the rest,
        ``p_in (1 - f)``, is booked ``APERTURE_TRUNCATION``. Outside the element's own body the cut light beyond the element's
        support goes on physically beside it (as ``ApertureClipping.spill_beside`` for a Gaussian beam): the share of the cut samples that
        land beyond the support, and of those on the support whose cells may reach beyond it, is recorded as an
        ``UntracedBranch`` with the cut rays. The power is a sampled quantity: its resolution grows by the samples whose cell
        may straddle the cut (``pupil_cells.boundary_cells``, and the passing samples at the frontier of the live ones whose cell the
        edge may reach, ``pupil_cells.frontier_cells``) over the samples that pass, as a fraction of the power that passes
        (``_Packet.sampling``). Diffraction at the edge is not modelled. The Gaussian beam metrics stay unavailable behind it
        (the state keeps its reason). With no pupil sample left the power that passes is not computed: ``_not_computed``."""
        annulus = pk.alive & pk.pupil_mask()
        n_live, n_cut = int(annulus.sum()), int(cut.sum())
        n_pass = n_live - n_cut
        if n_pass <= 0:
            return self.accounting.not_computed(pk, surf, f"the clear aperture of {surf.surface_id}", pupil_rays_cut=n_cut)
        cells = pupil_cells.frontier_cells(self.cfg, pk, annulus & ~cut, h, surf.aperture)
        boundary = int((pupil_cells.boundary_cells(pk, annulus, cut) | cells).sum())
        pupil_cells.mark_edge_cells(pk, cells)
        fraction = n_pass / n_live
        cut_W = p_in * (n_cut / n_live)
        support = support_of(surf)
        if pk.medium not in self.interior.get(surf.owner_id, ()) and support.shape != "none":
            # the cut light beyond the element's support passes beside it: the samples cut there, and those cut on the
            # support whose cells may reach beyond it (``pupil_cells.sampling_boundary`` between the two)
            beside = cut & ~aperture_inside(support, h.u, h.v, 0.0)
            reach = int(beside.sum()) + pupil_cells.sampling_boundary(pk, cut, beside)
            if reach:
                self.accounting.branch(pk, SINK_APERTURE_TRUNCATION, surf, pk.d[0], pk.gstate, cut_W * min(reach / n_cut, 1.0),
                             alive=pk.alive & cut)
        pk.jones = pk.jones.copy()
        pk.jones[0] = pk.jones[0] * math.sqrt(fraction)
        self.accounting.flow(pk, SINK_APERTURE_TRUNCATION, cut_W, surf, "aperture")
        pupil_cells.add_sampling(pk, boundary / n_pass)
        known = pk.power_bound_W is None
        reason = pk.gstate.reason or ErrorCode.OUT_OF_MODEL_SCOPE
        power_text = (f"{p_in * fraction:.4g} W transmitted at {pk.sampling * p_in * fraction:.4g} W resolution"
                      if known else "transmitted power unknown")
        self.accounting.issue(make_issue(
            ErrorCode.GEOMETRIC_POWER_BASIS, Status.WARNING,
            f"Without a valid Gaussian profile, power follows the surviving pupil samples after the aperture "
            f"cuts {n_cut} of {n_live} rays ({power_text}).", location=f"surface:{surf.surface_id}", path_id=pk.path_id, reason_code=reason.value,
            pupil_rays_cut=n_cut, pupil_rays_live=n_live, pupil_rays_on_boundary=boundary, transmitted_fraction=fraction,
            **({"transmitted_power_W": p_in * fraction, "cut_power_W": cut_W,
                "sampling_resolution_W": pk.sampling * p_in * fraction} if known else {}),
            suggested_action="read power_W within its sampling resolution, and the ray results (spot, angles of incidence, "
                             "per-ray paths); raise compute_budget.pupil_ring_count and pupil_points_per_ring together to narrow the resolution (about as 1 / rings)"))
        return None

    def geometric_area(self, pk: _Packet, surf: SurfaceG, h: Hits, area: ApertureG,
                        oid: str) -> tuple[float, float] | dict[str, Any]:
        """A beam without a valid Gaussian state whose chief ray falls on the bounded active area ``area`` of the absorbing
        plane ``oid``: the share of its power the area takes on the geometric pupil-sample basis (as ``_geometric_cut``, the
        area the opening; ``GEOMETRIC_POWER_BASIS`` where it is not all), with the packet's sampling resolution compounded
        with that step's (``(share, sampling)``). Where it is not computable, why (a ``dict`` for ``_not_computed``): no live
        pupil sample, none on the area, or samples that do not follow the beam's diffraction while the area's edge is within
        its reach (``ApertureClipping.unresolved_reach``)."""
        live = pk.alive & pk.pupil_mask()
        if not bool(live.any()):
            return {"pupil_rays_live": 0}
        why = self.unresolved_reach(pk, surf, h, live, area)
        if why is not None:
            return why
        on = live & aperture_inside(area, h.u, h.v, self.cfg.aperture_edge_tol_mm)
        off = live & ~on
        n_live, n_on = int(live.sum()), int(on.sum())
        if n_on == 0:
            return {"pupil_rays_live": n_live, "pupil_rays_on_area": 0}
        boundary = pupil_cells.frontier_cells(self.cfg, pk, on, h, area)
        if bool(off.any()):
            boundary = boundary | pupil_cells.boundary_cells(pk, live, off)
        n_b = int(boundary.sum())
        before = 0.0 if pk.sampling is None else pk.sampling
        if not n_b and n_on == n_live:
            return 1.0, pk.sampling  # (the area takes every sample, and no edge reaches a cell)
        added = n_b / n_on
        sampling = before + added + before * added
        share = n_on / n_live
        known = pk.power_bound_W is None
        reason = pk.gstate.reason or ErrorCode.OUT_OF_MODEL_SCOPE
        power = pk.chief_power() * share
        power_text = f"{power:.4g} W at {sampling * power:.4g} W resolution" if known else "power unknown"
        self.accounting.issue(make_issue(
            ErrorCode.GEOMETRIC_POWER_BASIS, Status.WARNING,
            f"Without a valid Gaussian profile, detected power follows the {n_on} of {n_live} pupil rays "
            f"that reach the active area ({power_text}).", location=f"observation:{oid}", path_id=pk.path_id, reason_code=reason.value,
            pupil_rays_on_area=n_on, pupil_rays_live=n_live, pupil_rays_on_boundary=n_b, active_area_power_fraction=share,
            **({"detected_power_W": power, "sampling_resolution_W": sampling * power} if known else {}),
            suggested_action="read the detected power within its sampling resolution; raise compute_budget.pupil_ring_count and pupil_points_per_ring together to narrow it (about as 1 / rings)"))
        return share, sampling

    def unresolved_reach(self, pk: _Packet, surf: SurfaceG, h: Hits, live: NDArray[np.bool_],
                          region: ApertureG) -> dict[str, Any] | None:
        """``None`` where the live pupil samples ``live`` represent the beam for the region ``region`` of the surface (its
        clear aperture, a plane's active area): their picture follows the beam's diffraction (``PupilCells.sample_picture``), or the
        region holds the beam in either picture (a disc about the chief ray of ``aperture_quad_extent_sigmas`` times the
        larger of the samples' farthest radius and the spread beyond them, where the Gaussian tail is nil, fits in it).
        Otherwise the numbers that say why (for ``_not_computed``)."""
        spread, rms, far = self.pupil_cells.sample_picture(pk, surf, h, live)
        if spread is None or spread <= GEOMETRIC_DIFFRACTION_RATIO * SQRT_TWO * rms:
            return None
        reach = self.cfg.aperture_quad_extent_sigmas * math.sqrt(far * far + spread * spread)
        if apertures.room(region, float(h.u[0]), float(h.v[0])) >= reach:
            return None
        return {"diffraction_spread_mm": spread, "pupil_rms_radius_mm": rms}

    def annulus_not_followed(self, pk: _Packet, surf: SurfaceG | None, why: str, **ctx: Any) -> str | None:
        """An obstructed packet whose annulus is cut further on, or whose whole passing cannot be decided: the power that
        continues is not computed. A traced beam goes on as geometry with a power that is not known, at most the annulus's
        (``_power_not_computed``; ``None`` is returned and the caller retires the rays that are cut); a beam whose power is
        already not known raises nothing more. A probe ends there (``ANNULAR_BEAM_NOT_FOLLOWED`` is returned): its light of
        unknown fate is booked whole."""
        if pk.power_bound_W is not None and not self.bounding:
            return None
        location = f"surface:{surf.surface_id}" if surf is not None else f"path:{pk.path_id}"
        power = pk.chief_power()
        self.accounting.issue(make_issue(
            ErrorCode.ANNULAR_BEAM_NOT_FOLLOWED, Status.OUT_OF_MODEL_SCOPE,
            f"Downstream annular power is unknown (at most {power:.4g} W) because {why}.",
            location=location, path_id=pk.path_id, power_upper_bound_W=power, untraced_power_W=power, **ctx,
            suggested_action="Read the incident power at a monitor before the surface."))
        if self.bounding:
            self.paths.end_event(pk, "annulus_not_followed")
            pk.alive[:] = False
            return ANNULUS_NOT_FOLLOWED
        self.accounting.power_not_computed(pk, surf, ANNULUS_NOT_FOLLOWED)
        return None
