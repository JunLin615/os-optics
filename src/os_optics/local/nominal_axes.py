"""The nominal beam axis of each source of a lowered Project: what ``json_api.project_layout`` draws
(``os_optics.optical_view.layout``) and a headless editor can use to place parts before a run.

The nominal beam axis of a source is a straight-line construction on the lowered surfaces (``scene.lower``), the same
surfaces a run traces, followed only where its direction follows from geometry alone:

* it starts at the source's origin along its emission axis (local +Z) and goes to the nearest surface it meets
  (``optics.surfaces.geometry.intersect``: the exact surface, inside its support);
* at a mirror (a reflecting surface, met on its reflecting side) it turns by the law of reflection about the surface's
  normal at that point; at an ideal thin lens it turns as that lens turns a ray (exact for any ray, ``thin_lens_dir``),
  a lens with a wavelength table by its focal length at the axis's wavelength (met at its centre it goes on straight);
* through any other surface that transmits (a refracting surface, a beam splitter's transmitted side, a polarizer, a
  retarder, a neutral density, a Faraday rotator, an aperture stop's opening, a non-absorbing observation plane) it goes on
  straight where both sides are one medium, and between two media it refracts by Snell's law at the axis's wavelength
  (``optics.surfaces.interaction.refract``, the function the trace uses, with the indices of the Project's materials; on
  total internal reflection it follows the reflected direction, as in a prism);
* at a diffraction grating it leaves along one stated order by the grating equation (``optics.surfaces.grating.diffracted``):
  the order chosen for that component (``orders``), else the only one it states that propagates, else the one its response
  gives most light (the mean of TE and TM, stated at the axis's wavelength and angle), else the only one besides order 0. The
  record names it (``grating_orders``, present only then). Where none of these singles out an order the axis ends there;
* into a uniaxial crystal it refracts, and in it travels, as the ordinary wave (Snell's law with the ordinary index), whatever
  the light's polarization: light polarized as the extraordinary wave walks off this axis;
* through a gradient-index rod it follows the ray's closed-form curve to the end face ahead (``optics.rays.gradient``, as the
  trace) and refracts at the faces with the index where it meets them; its points are those on the faces (between them it is
  drawn as the chord, like a run's chief ray);
* its wavelength is the source's first line (``wavelength_nm`` of the axis record): the line of the chief ray a run
  traces first;
* it ends where it is not followed (``NOT_FOLLOWED``): at a grating without an order to follow, a complex transmission or a
  modulator, at a surface whose medium has no index at that wavelength (outside the material's data) or is not the medium the
  axis is in, at a surface other than its faces inside a crystal or a rod, in a rod it leaves through the side or turns back
  in, and at a tabulated thin lens met off its centre outside its table;
* it ends on an absorbing observation plane or an absorber, on a mount ring or the back of a mirror (``ABSORBED``), when
  it meets one surface for the third time (``RETURNS``: light going round between mirrors), or when it leaves the design
  (``FREE``: drawn on for ``free_ray_display_length_mm``).

A beam splitter's reflected branch is not followed. Where a run's traced beams exist they describe the light; the
nominal axis only helps place things along the design's optical axis before a run.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ..contracts.request import ValidationRequest
from ..errors import EngineInputError, ModelScopeRefusal
from ..math.exact_trig import atan2_deg
from ..math.vectors import dot, normalize
from ..optics import apertures
from ..optics.materials.library import MaterialLibrary
from ..optics.rays import gradient
from ..optics.rays.propagation import grin as rods
from ..optics.surfaces.geometry import intersect
from ..optics.surfaces.grating import GratingG, diffracted, propagating_orders
from ..optics.surfaces.diffractive import diffract, transverse
from ..optics.surfaces.interaction import reflect_dir, refract, thin_lens_dir
from ..optics.surfaces.tabulated_lens import response_at
from ..scene.lower import lower_scene

#: A surface may be met this many times by one axis (a double pass); one more ends the axis (RETURNS).
MAX_MEETINGS_PER_SURFACE = 2
#: How close to a thin lens's centre (mm) a ray passes it undeviated whatever the lens's focal length.
THIN_LENS_CENTRE_TOL_MM = 1e-9

END_FREE = "FREE"
END_ABSORBED = "ABSORBED"
END_NOT_FOLLOWED = "NOT_FOLLOWED"
END_RETURNS = "RETURNS"

#: Surfaces the axis crosses: straight where both sides are one medium, refracted between two media.
_TRANSMITTING = frozenset({"refract", "beam_splitter", "polarizer", "retarder", "neutral_density", "faraday_rotator", "aperture_stop"})


def _round(value: float, decimals: int) -> float:
    return round(float(value), decimals) + 0.0  # (as the scene rounds: -0.0 folded)


def _rv(v: Any, decimals: int) -> tuple[float, float, float]:
    return (_round(v[0], decimals), _round(v[1], decimals), _round(v[2], decimals))


def _order(g: GratingG, v: np.ndarray, normal: np.ndarray, wavelength_nm: float, n1: float, n2: float, chosen: int | None) -> int | None:
    """The order of a grating the axis follows (module docstring), of those it states that propagate; ``None``: none singled out."""

    along_k, across_k, cos_i = float(dot(v[0], g.k_axis)), float(dot(v[0], g.groove_axis)), abs(float(dot(v[0], normal)))
    propagating = propagating_orders(along_k, across_k, wavelength_nm / g.period_nm, n1, n2)
    followed = [m for m in g.orders if m in propagating]
    if chosen is not None:
        return chosen if chosen in followed else None
    if len(followed) <= 1:
        return followed[0] if followed else None
    if g.response is not None:
        reading = g.response.at(wavelength_nm, float(atan2_deg(np.array([along_k]), np.array([cos_i]))[0]))
        if reading is not None:
            light = {m: reading.efficiency_te[m] + reading.efficiency_tm[m] for m in followed if m in reading.efficiency_te}
            strongest = [m for m, value in light.items() if value == max(light.values())]
            if len(strongest) == 1:
                return strongest[0]
    turned = [m for m in followed if m != 0]
    return turned[0] if len(turned) == 1 else None


def _through_rod(rod: Any, o: np.ndarray, v: np.ndarray, scene: Any, cfg: Any, library: MaterialLibrary, wavelength_nm: float
                 ) -> tuple[np.ndarray, np.ndarray, Any] | None:
    """The axis from ``o`` along ``v`` through a gradient-index rod to its end face ahead, as the trace takes its chief ray
    (``optics.rays.propagation.grin``): the point there, its direction and the face; ``None`` where the trace refuses it."""

    profile, _issue = rods.gradient_profile(library, rod.medium, wavelength_nm)
    if profile is None or (isinstance(profile, (gradient.AxialProfile, gradient.CombinedProfile)) and rods.axial_least(profile, rod) < 1.0):
        return None
    rel = o - rod.origin
    local = np.stack([dot(v, rod.ex), dot(v, rod.ey), dot(v, rod.axis)], axis=-1)
    leg, along = gradient.legs(profile, dot(rel, rod.ex), dot(rel, rod.ey), dot(rel, rod.axis), local, rod.z_lo, rod.z_hi, cfg)
    ahead = float(leg.sign[0]) > 0.0
    reached = along
    with np.errstate(invalid="ignore", divide="ignore"):
        if rod.faces is not None:
            leg, reached = gradient.to_face(leg, rod.faces[1] if ahead else rod.faces[0])
        followed = along & reached & ~leg.turns(profile) & (leg.largest_r2() <= rod.radius * rod.radius)
    if not bool(followed[0]):
        return None
    target = rod.face_hi if ahead else rod.face_lo
    way = rods._to_scene(rod, leg.points(leg.point_count())[0])[:, 0]
    chords = way[1:] - way[:-1]
    length = np.sqrt(dot(chords, chords))
    unit = chords / np.where(length > 0.0, length, 1.0)[:, None]
    for i, surface in enumerate(scene.surfaces):
        if i not in (rod.face_lo, rod.face_hi) and bool(np.any(intersect(surface, way[:-1], unit, cfg).t < length)):
            return None  # (only the rod's end faces are traced in it)
    _x, _y, _z, dx, dy = leg.at(leg.z_len)
    out, _ = normalize(rods._to_scene(rod, np.stack([dx, dy, leg.sign], axis=-1), point=False), cfg.zero_vector_tol)
    return way[-1:], out, scene.surfaces[target]


def _axis(start: np.ndarray, direction: np.ndarray, source_id: str, scene: Any, cfg: Any, free_length_mm: float,
          d: int, library: MaterialLibrary, wavelength_nm: float, medium: str, orders: Mapping[str, int]) -> dict[str, Any]:
    """The nominal beam axis of one source (module docstring): at ``wavelength_nm``, starting in ``medium``."""

    surfaces = scene.surfaces
    crystals = scene.optic_axes
    rod_of = {rod.medium: rod for rod in scene.gradients.values()}

    def index(name: str, point: np.ndarray) -> float | None:
        """The index the axis meets in a medium: a crystal's ordinary one, a rod's at ``point``."""

        if name in rod_of:
            rod = rod_of[name]
            profile, _issue = rods.gradient_profile(library, name, wavelength_nm)
            if profile is None:
                return None
            rel = point - rod.origin
            if isinstance(profile, gradient.AxialProfile):
                return float(profile.index_z(dot(rel, rod.axis))[0])
            r2 = dot(rel, rod.ex) ** 2 + dot(rel, rod.ey) ** 2
            if isinstance(profile, gradient.CombinedProfile):
                return float(profile.index_at(r2, dot(rel, rod.axis))[0])
            return float(profile.index(r2)[0])
        laws = library.uniaxial(name) if name in crystals else None
        value, issue = (library.evaluator(name) if laws is None else laws.ordinary_index).index(wavelength_nm)
        return None if issue is not None or value is None else float(value)

    o = np.asarray(start, dtype=np.float64).reshape(1, 3)
    v, _ = normalize(np.asarray(direction, dtype=np.float64).reshape(1, 3), cfg.zero_vector_tol)
    points = [_rv(tuple(float(x) for x in o[0]), d)]
    surface_ids: list[str] = []
    met: dict[str, int] = {}
    grating_orders: list[dict[str, Any]] = []
    end, end_surface = END_FREE, None
    for _ in range(MAX_MEETINGS_PER_SURFACE * len(surfaces) + 1):
        best = None
        if medium in rod_of:
            try:
                through = _through_rod(rod_of[medium], o, v, scene, cfg, library, wavelength_nm)
            except gradient.GradientPanelLimit:
                through = None
            if through is not None:
                reached, v, face = through
                # (the face's own intersection, from just short of where the rod's leg ends, as the trace takes it)
                hit = intersect(face, reached - 2.0 * cfg.ray_min_advance_mm * v, v, cfg)
                if np.isfinite(float(hit.t[0])):
                    best = (0.0, face, hit)
            if best is None:
                end, end_surface = END_NOT_FOLLOWED, surface_ids[-1] if surface_ids else None
                break
        else:
            for surface in surfaces:
                hit = intersect(surface, o, v, cfg)
                t = float(hit.t[0])
                if np.isfinite(t) and (best is None or t < best[0]):
                    best = (t, surface, hit)
            if best is None:
                break
        _, surface, hit = best
        point = hit.point[0]
        points.append(_rv(tuple(float(x) for x in point), d))
        surface_ids.append(surface.surface_id)
        met[surface.surface_id] = met.get(surface.surface_id, 0) + 1
        if met[surface.surface_id] > MAX_MEETINGS_PER_SURFACE:
            end, end_surface = END_RETURNS, surface.surface_id
            break
        inter = surface.interaction
        next_v: np.ndarray | None = v
        if inter.kind == "observe":
            active = inter.active_aperture
            on_active = active is None or bool(apertures.inside(active, hit.u, hit.v, cfg.aperture_edge_tol_mm)[0])
            if inter.absorbing and on_active:
                next_v, end = None, END_ABSORBED
        elif not bool(hit.inside[0]):
            next_v, end = None, END_ABSORBED  # (the mount ring around the clear aperture, or an aperture stop's plate)
        elif inter.kind != "refract" and medium in crystals:
            next_v, end = None, END_NOT_FOLLOWED  # (only a crystal's own refracting faces are traced in it)
        elif inter.kind == "mirror":
            from_positive = float(dot(v, hit.normal)[0]) < 0.0
            if inter.reflective_side == "both" or (inter.reflective_side == "positive") == from_positive:
                next_v = reflect_dir(v, hit.normal, cfg.zero_vector_tol)[0]
            else:
                next_v, end = None, END_ABSORBED
        elif inter.kind == "absorber":
            next_v, end = None, END_ABSORBED
        elif inter.kind == "thin_lens" and inter.table is None and inter.focal_length != 0.0:
            out, ok = thin_lens_dir(hit.point, surface.origin, surface.normal, v, inter.focal_length, cfg.zero_vector_tol)
            next_v = out if bool(ok[0]) else None
            if next_v is None:
                end = END_NOT_FOLLOWED
        elif inter.kind == "thin_lens":
            if abs(float(hit.u[0])) > THIN_LENS_CENTRE_TOL_MM or abs(float(hit.v[0])) > THIN_LENS_CENTRE_TOL_MM:
                # (a tabulated thin lens met off its centre: its focal length at the axis's wavelength, inside its table)
                next_v = None
                if inter.table is not None:
                    focal, _transmittance, in_table = response_at(inter.table, wavelength_nm)
                    if in_table and focal != 0.0:
                        out, ok = thin_lens_dir(hit.point, surface.origin, surface.normal, v, focal, cfg.zero_vector_tol)
                        next_v = out if bool(ok[0]) else None
                if next_v is None:
                    end = END_NOT_FOLLOWED
        elif inter.kind in _TRANSMITTING:
            if surface.medium_pos != surface.medium_neg:
                # between two media: Snell's law at the axis's wavelength, as the trace refracts its chief ray
                from_positive = float(dot(v, hit.normal)[0]) < 0.0
                before, after = (surface.medium_pos, surface.medium_neg) if from_positive else (surface.medium_neg, surface.medium_pos)
                n1, n2 = (index(before, hit.point), index(after, hit.point)) if medium == before else (None, None)
                if n1 is None or n2 is None:
                    next_v, end = None, END_NOT_FOLLOWED
                else:
                    bent = refract(v, hit.normal, n1, n2, cfg.zero_vector_tol)
                    next_v = bent.d_out
                    if not bool(bent.tir[0]):
                        medium = after
            elif medium in crystals or medium in rod_of:
                next_v, end = None, END_NOT_FOLLOWED
            if next_v is not None and inter.diffractive is not None:
                n2 = index(medium, hit.point)
                next_v, _path, ok = diffract(inter.diffractive, wavelength_nm, transverse(surface, hit.point), np.asarray(next_v).reshape(1, 3),
                                             hit.normal, n2, cfg.zero_vector_tol) if n2 is not None else (None, None, [False])
                if not bool(ok[0]):
                    next_v, end = None, END_NOT_FOLLOWED
        elif inter.kind == "diffraction_grating":
            g = inter.grating
            from_positive = float(dot(v, surface.normal)[0]) < 0.0
            before, after = (surface.medium_pos, surface.medium_neg) if from_positive else (surface.medium_neg, surface.medium_pos)
            if g.reflection and not from_positive:
                next_v, end = None, END_ABSORBED
            else:
                after = before if g.reflection else after
                n1, n2 = (index(before, hit.point), index(after, hit.point)) if medium == before else (None, None)
                order = None if n1 is None or n2 is None else _order(g, v, surface.normal, wavelength_nm, n1, n2, orders.get(surface.owner_id))
                if order is None:
                    next_v, end = None, END_NOT_FOLLOWED
                else:
                    next_v, _ok = diffracted(v, surface.normal, g.k_axis, order, wavelength_nm / g.period_nm, n1, n2, g.reflection)
                    grating_orders.append({"surface_id": surface.surface_id, "order": order})
                    medium = after
        else:
            next_v, end = None, END_NOT_FOLLOWED
        if next_v is None:
            end_surface = surface.surface_id
            break
        o, v = point.reshape(1, 3), np.asarray(next_v, dtype=np.float64).reshape(1, 3)
    extension = None
    if end == END_FREE:
        last = tuple(float(x) for x in o[0])
        extension = _rv(tuple(a + free_length_mm * float(b) for a, b in zip(last, v[0])), d)
    axis = {"source_id": source_id, "wavelength_nm": wavelength_nm, "points_mm": [list(p) for p in points], "surface_ids": surface_ids, "end": end,
            "end_surface_id": end_surface, "display_extension_to_mm": None if extension is None else list(extension)}
    return {**axis, "grating_orders": grating_orders} if grating_orders else axis


def nominal_axes(request: ValidationRequest, free_length_mm: float, d: int, orders: Mapping[str, int] | None = None
                 ) -> tuple[list[dict[str, Any]], str | None]:
    """The nominal beam axis of every source of the request, in component order (module docstring), its points rounded to
    ``d`` decimals and a free end drawn on for ``free_length_mm``; and, when the lowered surfaces cannot be built, no axis
    and the reason's code. ``orders``: the order to follow at a grating, by its component's instance id; an id without a
    grating, or an order its grating does not state, is a ``ValueError``."""

    cfg = request.configuration.numerical
    library = MaterialLibrary(request.project.materials, cfg)
    try:
        scene, _ = lower_scene(request.project, cfg, library)
    except (EngineInputError, ModelScopeRefusal) as exc:
        code = getattr(exc, "code", None)
        return [], str(getattr(code, "value", code) or type(exc).__name__)
    orders = dict(orders or {})
    for owner, order in orders.items():
        stated = sorted({m for s in scene.surfaces if s.owner_id == owner and s.interaction.grating is not None for m in s.interaction.grating.orders})
        if not stated:
            raise ValueError(f"grating_orders names {owner!r}, which is not a diffraction grating of the Project")
        if order not in stated:
            raise ValueError(f"grating_orders gives {owner!r} the order {order}, and it follows {stated}")
    #: Per source: where its axis starts, along what, at which wavelength (its first line: the chief ray a run traces first) and in
    #: which medium.
    starts: dict[str, tuple[np.ndarray, np.ndarray, float, str]] = {}
    for emission in (*scene.sources, *scene.emitters):
        starts.setdefault(emission.owner_id, (emission.position, emission.direction, float(emission.spectrum[0][0]), emission.medium))
    axes = []
    for owner in [c.instance_id for c in request.project.components if c.instance_id in starts]:
        position, direction, wavelength_nm, medium = starts[owner]
        axes.append(_axis(position, direction, owner, scene, cfg, free_length_mm, d, library, wavelength_nm, medium, orders))
    return axes, None
