"""Carry on the light that passes beside a lens inside the beam, next to the light through the lens."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from ....config import NumericalConfig
from ....errors import ErrorCode, Status, make_issue
from ....math.exact_linalg import Array, CArray
from ....math.vectors import correctly_rounded_sum, dot
from ....scene.model import ApertureG, Scene, SurfaceG
from ... import apertures
from ...gaussian import GState, propagate
from ...surfaces import Hits, rim
from ...surfaces import sag as sg
from ...surfaces.geometry import support_of
from ..computation import attenuate_field, field_attenuation, path_lengths_after, point_along_ray
from ..operations import PacketOperations, TraceAccounting
from ..packet import _Packet
from ..propagation import straight
from . import bounds, clipping, obstruction
from .clipping import GEOMETRIC_DIFFRACTION_RATIO

#: The elements light goes on beside as a traced annulus: the faces of a lens or window, and an ideal thin lens.
LENS_KINDS = frozenset({"refract", "thin_lens"})

#: ``branch_kind`` and lineage event of the light passing beside a lens.
BESIDE = "BESIDE"
BESIDE_EVENT = "beside"


def is_beside(pk: _Packet) -> bool:
    """Is the packet light that passed beside a lens (``LightBeside``), or a branch of it?"""
    return pk.chief_obstructed and any(step.endswith(f":{BESIDE_EVENT}") for step in pk.lineage)


# A curved face's normals are checked at this many radii (a tilted beam must not graze a face inside its rim).
PROFILE_SAMPLES = 32

# The lens's shadow is covered by its widest face's outline grown by at most 2 to this power.
COVER_DOUBLINGS = 8

# The bisection for that factor stops at this relative width (next to the rounding of a double).
COVER_REL_STEP = 1e-15

_CORNERED = frozenset({apertures.RECTANGLE, apertures.POLYGON})


@dataclass(frozen=True)
class _Outline:
    """A region of a face (its support) in the plane of its rim (axis ``axis``), with the beam there: the chief ray's distance to
    it, the beam's state, where the chief ray crosses it (``uv``) and the share of the beam beside it."""

    face: SurfaceG
    region: ApertureG
    axis: Array
    t: float
    state: GState
    uv: tuple[float, float]
    beside: float


@dataclass(frozen=True)
class LensShadow:
    """What a lens takes of a beam whose chief ray crosses all of its faces: the share that passes beside its widest face
    (``beside``, an upper bound of the light passing the whole lens), the most of that share its other faces and its edge
    may still take (``edge``, with the face ``edge_at`` it is stated for), and the faces whose outline along a tilted beam is
    not known (``open_at``)."""

    edge: float
    edge_at: str
    open_at: tuple[str, ...]
    widest: _Outline

    @property
    def beside(self) -> float:
        return self.widest.beside


@dataclass(frozen=True)
class BesideLens:
    """The light passing beside the lens the chief ray is about to meet (``LightBeside.find``): its share of the beam and its
    rays (``alive``; rows of the packet) on the plane across the chief ray at its hit. ``met`` / ``nearest``: the pupil rays
    beside the lens that meet another surface before that plane, and which."""

    surface_id: str
    shadow: LensShadow
    o: Array
    opl: Array
    length: Array
    jones: CArray
    alive: NDArray[np.bool_]
    live: NDArray[np.bool_]
    met: NDArray[np.bool_]
    nearest: NDArray[np.intp]


def _scaled(region: ApertureG, factor: float) -> ApertureG:
    """The region scaled about its offset."""
    return replace(region, p1=region.p1 * factor, p2=region.p2 * factor,
                   vertices=tuple((x * factor, y * factor) for x, y in region.vertices))


def _turn_margin(points: Array) -> float:
    """How far (mm^2, on the squared distance from the origin) an ellipse may lie beyond its ``N`` equally spaced points: the
    squared distance has a first harmonic of at most ``2 c r`` and a second of ``(r_max^2 - r_min^2) / 2`` along the turn, so
    between two points it exceeds them by at most its largest second derivative times ``(pi / N)^2 / 2``."""
    count = points.shape[0]
    cx, cy = (correctly_rounded_sum(float(v) for v in points[:, k]) / count for k in (0, 1))
    dx, dy = points[:, 0] - cx, points[:, 1] - cy
    r2 = dx * dx + dy * dy
    c = math.sqrt(cx * cx + cy * cy)
    first, second = 2.0 * c * math.sqrt(float(np.max(r2))), 0.5 * float(np.max(r2) - np.min(r2))
    half = math.pi / count
    return (first + 4.0 * second) * half * half / 2.0


def _cover(region: ApertureG, points: list[Array]) -> float | None:
    """The factor (at least 1) by which ``region`` must grow about its offset to hold the outlines through ``points`` (each an
    outline's points in the region's plane, relative to its offset): a round region holds round outlines, a region with corners
    the convex hull of theirs. ``None``: it does not hold them within ``2 ** COVER_DOUBLINGS`` of its size."""
    if region.shape == apertures.CIRCLE:
        reach2 = max(float(np.max(p[:, 0] * p[:, 0] + p[:, 1] * p[:, 1])) + _turn_margin(p) for p in points)
        return max(1.0, math.sqrt(reach2) / region.p1)
    corners = np.vstack(points)

    def holds(factor: float) -> bool:
        return bool(apertures.inside(region, corners[:, 0] / factor + region.offset_u, corners[:, 1] / factor + region.offset_v, 0.0).all())

    low, high = 1.0, 1.0
    for _ in range(COVER_DOUBLINGS):
        if holds(high):
            break
        low, high = high, 2.0 * high
    if not holds(high):
        return None
    while high - low > COVER_REL_STEP * high:
        middle = 0.5 * (low + high)
        if middle in (low, high):
            break
        low, high = (low, middle) if holds(middle) else (middle, high)
    return high


def _waist_inside(state: GState, first: float, last: float) -> float:
    """The most a beam between ``first`` and ``last`` (mm ahead) is narrower than at both ends, as a factor: 1 without a waist
    between them."""
    most = 1.0
    start, end = propagate(state, first), propagate(state, last)
    for axis in ("x", "y"):
        if first < -state.waist_distance(axis) < last:
            most = max(most, min(start.radius(axis), end.radius(axis)) / state.waist_radius(axis))
    return most


@dataclass(eq=False)
class LightBeside:
    """Carry on the light that passes beside a lens inside the beam.

    The chief ray meets a lens whose support lies inside the beam. The light through it goes on with the packet; the light
    beside it starts a branch (``BESIDE``): an annulus with the Gaussian share beside the lens, its pupil rays beside the lens
    as geometric rays and the chief ray, straight on through the lens, as an unpowered reference axis. From there the rules
    behind a central obstruction hold (``Obstruction``)."""

    scene: Scene
    cfg: NumericalConfig
    bounding: bool
    include_pupil: bool
    quad_rule: tuple[Array, Array]
    paths: PacketOperations
    accounting: TraceAccounting
    interior: dict[str, set[str]]
    straight: straight.StraightPropagation

    def applies(self, pk: _Packet, surf: SurfaceG, h: Hits) -> bool:
        """May the light beside ``surf`` go on as a traced annulus? For a traced beam with pupil rays, a known power and a valid
        Gaussian state that meets a face of a lens from outside the lens, some of its pupil rays passing beside that face."""
        if (self.bounding or not self.include_pupil or pk.pupil_total == 0 or not pk.gstate.valid or pk.crystal is not None
                or pk.chief_obstructed or pk.power_bound_W is not None):
            return False
        if surf.interaction.kind not in LENS_KINDS or surf.facet is not None or h.chief_on_wall or not bool(np.isfinite(h.t[0])):
            return False
        if pk.medium in self.interior.get(surf.owner_id, ()):
            return False
        return bool((pk.alive & pk.pupil_mask() & ~np.isfinite(h.t)).any())

    def find(self, pk: _Packet, surf: SurfaceG, h: Hits, times: Array, si: int) -> BesideLens | None:
        """The light passing beside the lens of ``surf`` (scene index ``si``), which the chief ray meets at ``h``; ``None`` when no
        pupil ray passes beside the lens, its share is negligible, the element is several bodies (``_one_body``) or the lens's shadow
        is not known (``shadow``): that light then stays an untraced branch (``ApertureClipping.spill_beside``). ``times``: the
        step's complete table."""
        faces = [i for i, s in enumerate(self.scene.surfaces) if s.owner_id == surf.owner_id and s.interaction.kind != "observe"]
        if not self._one_body([self.scene.surfaces[i] for i in faces]):
            return None
        meets = np.isfinite(h.t) | np.isfinite(times[faces]).any(axis=0)
        d0, p_hit = pk.d[0], h.point[0]
        along = dot(pk.d, d0)
        t_plane = np.where(along > 0.0, dot(p_hit - pk.o, d0) / np.where(along > 0.0, along, 1.0), np.inf)
        _t, nearest = self.straight.first_blocking(times, (si,))
        first = np.array([nearest[r] >= 0 and times[nearest[r], r] < t_plane[r] for r in range(times.shape[1])], dtype=bool)
        beside = pk.alive & pk.pupil_mask() & ~meets
        alive = beside & ~first & np.isfinite(t_plane)
        if not bool(alive.any()):
            return None
        shadow = self.shadow(pk, [self.scene.surfaces[i] for i in faces])
        if shadow is None or self.accounting.negligible(pk, shadow.beside * pk.chief_power()):
            return None
        alive[0] = True
        t = np.where(alive, t_plane, 0.0)
        t[0] = float(h.t[0])
        extinction = self.accounting.extinction(pk)
        jones = pk.jones.copy() if extinction == 0.0 else attenuate_field(pk.jones, field_attenuation(extinction, t))
        o = np.where(alive[:, None], point_along_ray(pk.o, pk.d, t[:, None]), pk.o)
        opl, length = path_lengths_after(pk.opl, pk.length, straight.ray_index(pk), t)
        return BesideLens(surf.surface_id, shadow, o, opl, length, jones, alive, pk.alive.copy(), beside & first, nearest)

    def _one_body(self, faces: list[SurfaceG]) -> bool:
        """Are the faces of an element one body along the beam, entered and left once: at most two of their sides stand in its
        surround? With a gap in the surround (an air-spaced objective, two ideal lenses) light may pass beside one part and meet
        another, and a beam in the gap has passed some of the faces already: the widest face is then not the element's outline."""
        inside = self.interior.get(faces[0].owner_id, ())
        return len([m for face in faces for m in (face.medium_pos, face.medium_neg) if m not in inside]) <= 2

    def shadow(self, pk: _Packet, faces: list[SurfaceG]) -> LensShadow | None:
        """The share of the beam a lens takes, from the outlines of its faces (``_outline``).

        The energy of a Gaussian beam keeps its place in units of the beam radii, so the light a face stops is the Gaussian
        integral over its outline where the beam meets it, and faces at different depths compare in those units. The lens stops at
        least the largest of these shares. It stops at most the share on that face's outline grown to hold every other one in those
        units, and with it the straight edge between them. ``None`` where that does not describe the lens: the chief ray passes
        beside one of its faces, a face has holes, no boundary or a reflex corner, or the faces' outlines are of kinds that
        ``_cover`` does not compare."""
        outlines: list[_Outline] = []
        open_at: list[str] = []
        for face in faces:
            outline, known = self._outline(pk, face)
            if outline is None:
                return None
            outlines.append(outline)
            if not known:
                open_at.append(face.surface_id)
        widest = min(range(len(outlines)), key=lambda k: (outlines[k].beside, k))
        lead = outlines[widest]
        if len(outlines) == 1:
            return LensShadow(0.0, lead.face.surface_id, tuple(open_at), lead)
        clear = self._beside_all(pk, lead, outlines)
        if clear is None:
            return None
        other = next(k for k in range(len(outlines)) if k != widest)
        return LensShadow(max(lead.beside - clear, 0.0), outlines[other].face.surface_id, tuple(open_at), lead)

    def _beside_all(self, pk: _Packet, lead: _Outline, outlines: list[_Outline]) -> float | None:
        """At least this share of the beam passes beside all of the faces ``outlines`` and the straight edge between them: the
        share beside the outline ``lead`` grown to hold theirs in units of the beam radii. ``None``: they do not compare
        (``_cover``)."""
        shapes = {lead.region.shape, *(outline.region.shape for outline in outlines)}
        if shapes != {apertures.CIRCLE} and not shapes <= _CORNERED:
            return None
        d0, g = pk.d[0], lead.state
        points = []
        for outline in outlines:
            ring = np.array(apertures.ring(outline.region, obstruction.SHADOW_RING_SEGMENTS), dtype=np.float64)
            du, dv = ring[:, 0] - outline.uv[0], ring[:, 1] - outline.uv[1]
            rel = np.outer(du, outline.face.u_axis) + np.outer(dv, outline.face.v_axis)
            rel = rel - np.outer(dot(rel, d0), d0)
            x = dot(rel, g.bx) * (g.radius("x") / outline.state.radius("x"))
            y = dot(rel, g.by) * (g.radius("y") / outline.state.radius("y"))
            across = np.outer(x, g.bx) + np.outer(y, g.by)
            on_plane = across - np.outer(dot(across, lead.axis) / float(dot(d0, lead.axis)), d0)
            points.append(np.column_stack([lead.uv[0] + dot(on_plane, lead.face.u_axis) - lead.region.offset_u,
                                           lead.uv[1] + dot(on_plane, lead.face.v_axis) - lead.region.offset_v]))
        factor = _cover(lead.region, points)
        if factor is None:
            return None
        depths = [outline.t for outline in outlines]
        factor *= _waist_inside(pk.gstate, min(depths), max(depths))
        return self._beside(lead.state, _scaled(lead.region, factor), lead.uv, lead.face, abs(float(dot(d0, lead.axis))))

    def shades(self, pk: _Packet, faces: list[SurfaceG], region: ApertureG | None = None) -> bool:
        """Do the ``faces`` ahead (``region``: this region of a single plane instead of its support) lie in the shadow of the lens
        ``pk`` passes beside, on the same leg, so that they take at most a negligible part of the light? Only while the shadow is
        geometric: the diffraction spread from the lens's edge stays within ``GEOMETRIC_DIFFRACTION_RATIO`` of its half width in
        units of the beam (for a collimated beam a Fresnel number of 1.3 or more)."""
        lead = pk.lens
        if lead is None or not pk.gstate.valid:
            return False
        outlines = []
        for face in faces:
            outline, known = self._outline(pk, face, region)
            if outline is None or not known:
                return False
            outlines.append(outline)
        half = apertures.room(lead.region, lead.region.offset_u, lead.region.offset_v) * abs(float(dot(pk.d[0], lead.axis)))
        end = propagate(pk.gstate, max(outline.t for outline in outlines))
        for axis in ("x", "y"):
            z1, z2, zr = lead.state.waist_distance(axis), end.waist_distance(axis), end.rayleigh(axis)
            spread = lead.state.radius(axis) / half
            if (z2 - z1) * zr * spread * spread > GEOMETRIC_DIFFRACTION_RATIO * (zr * zr + z1 * z2):
                return False
        clear = self._beside_all(pk, lead, outlines)
        return clear is not None and self.accounting.negligible(pk, max(lead.beside - clear, 0.0) / lead.beside * pk.chief_power())

    def pass_shaded(self, pk: _Packet, times: Array, owners: NDArray[np.object_]) -> None:
        """The reference axis of the light beside a lens goes straight on past an element that stands wholly in the lens's shadow
        (``shades``) and that no ray of the annulus meets, as past the lens itself: its rows of ``times`` become ``inf``."""
        surfaces = self.scene.surfaces
        physical = np.array([s.interaction.kind != "observe" for s in surfaces], dtype=bool)
        while pk.lens is not None:
            for owner in pk.shaded:
                times[physical & (owners == owner)] = np.inf
            ahead = np.where(physical, times[:, 0], np.inf)
            si = int(np.argmin(ahead))
            if not math.isfinite(float(ahead[si])) or surfaces[si].facet is not None:
                return
            faces = np.flatnonzero(physical & (owners == surfaces[si].owner_id))
            if bool(np.isfinite(times[np.ix_(faces, np.flatnonzero(pk.pupil_mask()))]).any()):
                return
            if not self.shades(pk, [surfaces[i] for i in faces]):
                return
            pk.shaded = (*pk.shaded, surfaces[si].owner_id)

    def _outline(self, pk: _Packet, face: SurfaceG, region: ApertureG | None = None) -> tuple[_Outline | None, bool]:
        """The face's support in the plane of its rim, and whether that is its outline along the beam: a rim of one height is
        flat, so it is for any tilt; another curved face's only along its axis. ``None``: the outline does not describe the face
        (``shadow``), or the tilted beam grazes the face inside its rim."""
        region = replace(support_of(face), obstruction=0.0) if region is None else region
        if not apertures.bounded(region) or not apertures.convex(region):
            return None, False
        sphere = face.geometry == "sphere"
        axis, base = (face.cap_axis, face.center) if sphere else (face.normal, face.origin)
        d0 = pk.d[0]
        along = float(dot(d0, axis))
        if abs(along) <= self.cfg.parallel_dot_tol:
            return None, False
        centred = region.offset_u == 0.0 and region.offset_v == 0.0
        height = rim.constant_height(face, region) if centred or face.geometry == "plane" else None
        known = height is not None
        if height is None:
            height = face.radius if sphere else 0.0
            known = not bounds.off_axis_curved(face, d0)
        elif not math.isfinite(height) or not self._clears_profile(face, region, along):
            return None, False
        origin = base + height * axis
        t = float(dot(origin - pk.o[0], axis)) / along
        rel = pk.o[0] + t * d0 - origin
        uv = (float(dot(rel, face.u_axis)), float(dot(rel, face.v_axis)))
        if not bool(apertures.inside(region, np.array([uv[0]]), np.array([uv[1]]), 0.0)[0]):
            return None, False
        state = propagate(pk.gstate, t)
        return _Outline(face, region, axis, t, state, uv, self._beside(state, region, uv, face, abs(along))), known

    def _beside(self, state: GState, region: ApertureG, uv: tuple[float, float], face: SurfaceG, cos_alpha: float) -> float:
        return clipping.beyond_share(self.cfg, self.quad_rule, state, region, uv, face.u_axis, face.v_axis, cos_alpha)

    def _clears_profile(self, face: SurfaceG, region: ApertureG, along: float) -> bool:
        """Does the beam meet the whole curved face from one side (no line of the chief ray's direction touches it inside its
        rim), so that its rim is its outline?"""
        across = math.sqrt(max(1.0 - along * along, 0.0))
        if face.geometry == "plane" or across <= bounds.CURVED_SUPPORT_AXIS_SIN_TOL:
            return True
        reach = region.p1 if face.profile_edge is None else min(region.p1, face.profile_edge.p1)
        radii = reach * (np.arange(1, PROFILE_SAMPLES + 1) / PROFILE_SAMPLES)
        if face.geometry == "sphere":
            sine = radii / face.radius
            cosine = np.sqrt(np.maximum(1.0 - sine * sine, 0.0))
        else:
            cosine = dot(sg.local_normals(face, radii, np.zeros_like(radii)), face.normal)
            sine = np.sqrt(np.maximum(1.0 - cosine * cosine, 0.0))
        return bool(np.all(abs(along) * cosine > across * sine))

    def go_on(self, pk: _Packet, surf: SurfaceG, h: Hits, p_in: float) -> float:
        """Start the branch of the light passing beside the lens at ``surf`` (``find``, ``_Packet.beside``) and return the share of
        the beam's power it takes along (0 where there is none). The caller books only the rest as lost at the lens. Called
        before ``surf`` changes the packet's power or Gaussian state."""
        found, pk.beside = pk.beside, None
        if found is None or found.surface_id != surf.surface_id:
            return 0.0
        shadow, share = found.shadow, found.shadow.beside

        def prepare(child: _Packet) -> None:
            child.o, child.opl, child.length, child.jones = found.o, found.opl, found.length, found.jones.copy()
            child.jones[0] = child.jones[0] * math.sqrt(share)
            child.alive = found.alive.copy()
            child.chief_obstructed, child.annulus_fraction, child.opening = True, share, None
            child.shadow = obstruction.shadow_of(self.cfg, child, surf, h, child.o[0], child.d[0])
            child.passes_owner = surf.owner_id
            child.lens = shadow.widest if not shadow.open_at else None
            child.lineage.append(f"{surf.surface_id}:{BESIDE_EVENT}")

        child = self.paths.spawn(pk, surf, BESIDE, p_in * share, prepare)
        if child is None:  # (the path budget: its power is booked there)
            return share
        obstruction.met_beside_obstruction(self.scene, self.accounting, child, surf, found.met, found.nearest,
                                           int((found.live & pk.pupil_mask()).sum()))
        open_at = [at for at in shadow.open_at if at not in child.power_scope]
        if open_at:
            child.power_scope = (*child.power_scope, *open_at)
            self.accounting.issue(make_issue(
                ErrorCode.OUT_OF_MODEL_SCOPE, Status.OUT_OF_MODEL_SCOPE,
                f"the chief ray of beam {pk.path_id} meets {surf.owner_id} at an angle to its axis, and the rim of {', '.join(open_at)} "
                "is not flat: the lens's outline along the beam is not computed, so the power passing beside the lens is not",
                location=f"surface:{surf.surface_id}", path_id=child.path_id, surface_ids=open_at, obstructed_fraction=1.0 - share,
                suggested_action="meet the element along its axis, or read the power at a plane before it"))
        elif not self.accounting.negligible(pk, p_in * shadow.edge):
            child.take(shadow.edge_at, p_in * shadow.edge)
            self.accounting.issue(make_issue(
                ErrorCode.POWER_TAKEN_BEFORE_PLANE, Status.WARNING,
                f"at most {p_in * shadow.edge:.4g} W of the light beside {surf.surface_id} may meet the edge of {surf.owner_id} "
                f"({shadow.edge_at}) behind it",
                location=f"surface:{shadow.edge_at}", path_id=child.path_id, surface_ids=[shadow.edge_at], next_surface_id=surf.surface_id,
                tail_fraction_upper=shadow.edge, tail_power_upper_W=p_in * shadow.edge,
                suggested_action="read the power at a plane behind the lens as the stated interval"))
        self.accounting.gaussian_reported.add((child.path_id, ErrorCode.GAUSSIAN_CENTRAL_OBSTRUCTION.value))
        self.accounting.issue(make_issue(
            ErrorCode.GAUSSIAN_CENTRAL_OBSTRUCTION, Status.OUT_OF_MODEL_SCOPE,
            f"{surf.owner_id} lies inside beam {pk.path_id}: the light passing beside it ({p_in * share:.4g} W, {share:.4g} of the beam) "
            f"goes on as the annular beam {child.path_id}, next to the light through it; the annulus's power and geometric rays are "
            "traced while it provably passes the apertures and holes whole, its Gaussian beam metrics are not available and "
            "diffraction by the lens's edge is not modelled",
            location=f"surface:{surf.surface_id}", path_id=child.path_id, transmitted_fraction=share, obstructed_fraction=1.0 - share,
            transmitted_power_W=p_in * share, pupil_rays_continuing=int(child.alive[child.pupil_slice()].sum()),
            pupil_ray_count=pk.pupil_total,
            suggested_action="read power_W and the ray data (spot size, per-ray paths) of the light beside the lens; Gaussian beam "
                             "metrics are withheld there"))
        self.paths.enqueue(child)
        return share
