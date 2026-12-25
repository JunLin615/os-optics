"""The imaging analysis at several positions of its plane, with one upstream trace where that is proven enough
(``through_focus_imaging``, ``ThroughFocusImagingRequestV1``).

Every position is a displacement ``delta`` of the observation plane along its own normal ``n``. The lens, the sources and every
other plane stay. A ray that crosses the plane at ``p`` with direction ``d`` crosses the displaced one at ``p + t d``,
``t = delta / (d . n)``, with ``index * t`` more optical path. Its direction, its field and the light it lost before are unchanged. The
imaging analysis (``results.imaging``) then runs on the displaced rays as it runs on any others: the reference point, the image
frame, the focus geometry, the phase and the combined spectrum are all formed again from them.

**When a position may share the trace** (``_Clearance``). The displaced crossing is the same event on the same leg only if nothing
happens to any ray between the two planes. This is proven for the closed slab between them, widened by a margin, and so for every ray
of every path rather than for a chief ray:

* no surface of the scene reaches into the slab: not a face, a mount, a rim or a side wall, an aperture stop, a mesh facet or an
  absorbing plane. A plane without an edge reaches everywhere unless it is parallel to the slab;
* no ray starts in it or meets an event there, on a surface or beside one, and no gradient-index body touches it;
* no chief ray crosses another transparent observation plane in it. Such a plane takes no light but it is a step of the path;
* no chief ray runs through an element's solid body there. The trace knows an element by its faces, and the model-scope findings
  name light that enters one from the side;
* the light arrives in a homogeneous, isotropic medium whose bulk loss is stated and zero;
* the arriving rays all cross the same way, none within ``MIN_CROSSING_COSINE`` of parallel to the plane;
* a plane with an active area counts every beam at both positions: its chief ray is inside the area at each, and an absorbing area has
  nothing behind it. (A beam whose chief ray misses the area still counts where enough of its light falls on it.)

A source that the request does not name and that does not reach the nominal plane is traced as well, on a coarse grid: it could reach
the displaced one.

A leg that starts and ends outside the slab crosses both planes or neither. Order, crossing indices, clipping and vignetting are then
those of the nominal trace.

**When it may not**, the position is retraced (``RETRACED``): the plane is moved in the run's Engine request and the run is evaluated
again there, with the model-scope findings of that place, and analysed with its own rays. A position the Engine cannot evaluate is ``REFUSED`` with
the reason. The other positions are not affected.

Nothing is kept between calls. Within one call the rays of a source are kept while its lines are analysed, read-only."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from pydantic import ValidationError

from ..config import NumericalConfig
from ..contracts.imaging import MIN_LAUNCH_GRID
from ..contracts.request import ValidationRequest
from ..contracts.through_focus import THROUGH_FOCUS_VERSION, ThroughFocusImagingRequestV1
from ..errors import EngineInputError
from ..manifest import engine_build_id, hash_exact
from ..math.pose import Pose
from ..math.vectors import dot
from ..optics import apertures
from ..optics.materials.library import MaterialLibrary
from ..optics.rays.footprint.bounds import cap_extent, sag_extent
from ..optics.rays.path_ids import root_path_id
from ..optics.surfaces.geometry import support_of
from ..scene.lower import lower_scene
from ..scene.model import Scene, SurfaceG
from .imaging import IMAGING_INVALID, ImagingAnalysis, ImagingError, _matches, beam_source_ids
from .imaging_trace import Array, ChiefRoute, FieldRays, LaunchGrid, TraceEvidence, launch_grid, trace_scene_fields
from .model import RUN_INPUT_MISMATCH, RUN_NOT_READABLE, ResultsError
from .own_rays import lowered_again
from .rays import OBSERVATION_PREFIX
from .sequential import axial_extent

THROUGH_FOCUS_SCHEMA = "os-optics.through-focus-imaging"
#: How a position got its rays.
NOMINAL = "NOMINAL"
SHARED = "SHARED"
RETRACED = "RETRACED"
AVAILABLE = "AVAILABLE"
REFUSED = "REFUSED"
#: A shared ray crosses the plane at least this far from parallel (cosine), so no ray moves more than a thousand offsets.
MIN_CROSSING_COSINE = 1e-3
#: The slab between two positions is widened by this many smallest ray steps: events closer than one are a single event.
MARGIN_STEPS = 2.0
#: The launch disc, in beam radii, of a source traced only to see whether it reaches a displaced plane.
PROBE_RADIUS = 1.0

Extent = tuple[float, float]


@dataclass(frozen=True)
class Reason:
    """Why a position does not share the nominal rays."""

    code: str
    message: str
    at: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, **({"at": self.at} if self.at else {})}


class _NotShared(Exception):
    """The rays at the nominal plane do not establish those at the displaced one."""

    def __init__(self, reasons: list[Reason]) -> None:
        super().__init__(reasons[0].code)
        self.reasons = reasons


# ------------------------------------------------------------------------------------------------- where things are


def _hull(parts: Iterable[Extent]) -> Extent:
    lows, highs = zip(*parts, strict=True)
    return min(lows), max(highs)


def _disc(centre: float, reach: float, sine: float) -> Extent:
    return centre - reach * sine, centre + reach * sine


def _surface_extent(surf: SurfaceG, origin: Array, n: Array, cfg: NumericalConfig) -> Extent:
    """The range of ``(x - origin) . n`` over everything ``surf`` can stop or turn a ray with: its profile out to the mount, a flat
    flange and its side walls. Infinite where the support has no edge and leans."""

    support = support_of(surf)
    sine = float(np.linalg.norm(np.cross(surf.cap_axis if surf.geometry == "sphere" else surf.normal, n)))
    if surf.geometry == "sphere":
        parts = [cap_extent(cfg, surf, origin, n)]
    elif surf.geometry == "sag":
        (low, high), whole = sag_extent(cfg, surf, origin, n, math.inf), axial_extent(surf, origin, n, cfg.aperture_edge_tol_mm)
        parts = [(max(low, whole.low), min(high, whole.high))]  # both hold. The second stays close to a strong asphere
    else:
        parts = [_plane_extent(surf, support, origin, n, cfg.parallel_dot_tol)]
    if surf.flange_z is not None and surf.geometry != "sphere":
        parts.append(_plane_extent(replace(surf, origin=surf.origin + surf.flange_z * surf.normal), support, origin, n, cfg.parallel_dot_tol))
    for wall in surf.walls:
        # A wall runs from this face to the edge of the opposite one, so it lies in the hull of both and of its stated ends.
        parts.append(_surface_extent(replace(wall.face, walls=()), origin, n, cfg))
        if wall.axial_limits is not None:
            foot = surf.center if surf.geometry == "sphere" else surf.origin
            reach = apertures.reach(wall.edge) + math.hypot(wall.edge.offset_u, wall.edge.offset_v)
            parts += [_disc(float(dot(foot + z * surf.normal - origin, n)), reach, sine) for z in wall.axial_limits]
    low, high = _hull(parts)
    return (low, high) if low <= high else (-math.inf, math.inf)  # (a NaN bounds nothing)


def _plane_extent(surf: SurfaceG, support: Any, origin: Array, n: Array, tol: float) -> Extent:
    du, dv = float(dot(surf.u_axis, n)), float(dot(surf.v_axis, n))
    at = float(dot(surf.origin - origin, n))
    if not apertures.bounded(support):
        return (at, at) if max(abs(du), abs(dv)) <= tol else (-math.inf, math.inf)
    centre = at + support.offset_u * du + support.offset_v * dv
    return centre - apertures.spread(support, -du, -dv), centre + apertures.spread(support, du, dv)


class _Clearance:
    """What stands near the plane ``monitor`` of a lowered scene, as extents along its normal (module docstring)."""

    def __init__(self, scene: Scene, library: MaterialLibrary, cfg: NumericalConfig, monitor: str) -> None:
        self.plane = scene.surfaces[scene.surface_index[OBSERVATION_PREFIX + monitor]]
        self.origin, self.normal = self.plane.origin, self.plane.normal
        self.margin = MARGIN_STEPS * cfg.ray_min_advance_mm
        self.edge = cfg.aperture_edge_tol_mm
        self.library = library
        self.gradients = set(scene.gradients)
        self.crystals = set(scene.optic_axes)
        self.solid: list[tuple[str, str, Extent]] = []
        self.virtual: dict[str, SurfaceG] = {}
        bodies: dict[str, list[Extent]] = {}
        for surf in scene.surfaces:
            if surf is self.plane:
                continue
            seen = surf.interaction.kind == "observe"
            if seen and not surf.interaction.absorbing and surf.interaction.active_aperture is None:
                self.virtual[surf.surface_id] = surf
                continue
            extent = _surface_extent(surf, self.origin, self.normal, cfg)
            self.solid.append(("PLANE_BETWEEN_POSITIONS" if seen else "SURFACE_BETWEEN_POSITIONS", surf.surface_id, extent))
            for medium in {surf.medium_pos, surf.medium_neg} & self.gradients:
                bodies.setdefault(medium, []).append(extent)
        self.bodies = {medium: _hull(extents) for medium, extents in bodies.items()}

    def _slab(self, offset: float) -> Extent:
        return min(offset, 0.0) - self.margin, max(offset, 0.0) + self.margin

    def _along(self, points: Array) -> Array:
        return dot(points - self.origin, self.normal)

    def scene(self, offset: float) -> list[Reason]:
        """What stands between the plane and its place ``offset`` along the normal, before any ray is traced."""

        low, high = self._slab(offset)
        found = [Reason(code, f"{at} reaches between the two plane positions", at) for code, at, (lo, hi) in self.solid if lo <= high and hi >= low]
        found += [Reason("GRADIENT_MEDIUM_BETWEEN_POSITIONS", f"the gradient-index medium {medium} reaches between the two plane positions", medium)
                  for medium, (lo, hi) in sorted(self.bodies.items()) if lo <= high and hi >= low]
        return found

    def rays(self, offset: float, traced: dict[tuple[str, float], FieldRays], evidence: TraceEvidence) -> list[Reason]:
        """What the traced rays leave open about the displaced plane."""

        low, high = self._slab(offset)
        found = []
        for surface, first, last in evidence.events:
            if surface == self.plane.surface_id or surface in self.virtual or first > high or last < low:
                continue
            found.append(Reason("SOURCE_BETWEEN_POSITIONS", "a ray starts between the two plane positions") if surface is None else
                         Reason("SURFACE_BETWEEN_POSITIONS", f"a ray passes {surface} between the two plane positions", surface))
        for fields in traced.values():
            if fields.crossings:
                found += self._arrival(fields)
                found += self._planes_crossed(fields, low, high)
        if self.plane.interaction.active_aperture is not None:
            found += self._active_area(offset, evidence)
        return list(dict.fromkeys(found))

    def _arrival(self, fields: FieldRays) -> list[Reason]:
        where = f"{fields.source_id} at {fields.wavelength_nm:g} nm"
        found = []
        medium = fields.medium_id
        if medium is None or medium in self.gradients:
            found.append(Reason("MEDIUM_NOT_HOMOGENEOUS", f"{where} does not arrive in a homogeneous medium", medium))
        elif medium in self.crystals:
            found.append(Reason("MEDIUM_NOT_ISOTROPIC", f"{where} arrives in the crystal {medium}, where the index depends on the ray", medium))
        elif self.library.loss_unstated(medium) or not self.library.evaluator(medium).loss_established(fields.wavelength_nm):
            found.append(Reason("MEDIUM_LOSS_NOT_ESTABLISHED", f"the bulk loss of {medium} is not established at {fields.wavelength_nm:g} nm", medium))
        elif self.library.evaluator(medium).extinction_at(fields.wavelength_nm) != 0.0:
            found.append(Reason("MEDIUM_ABSORBS", f"{medium} absorbs at {fields.wavelength_nm:g} nm, so the light depends on the distance", medium))
        cosines = dot(np.vstack((fields.chief_direction[None, :], fields.directions[fields.arrived])), self.normal)
        if not bool((np.abs(cosines) >= MIN_CROSSING_COSINE).all()):
            found.append(Reason("RAY_NEARLY_PARALLEL", f"a ray of {where} runs almost along the plane"))
        elif float(cosines.min()) < 0.0 < float(cosines.max()):
            found.append(Reason("RAYS_CROSS_BOTH_WAYS", f"rays of {where} cross the plane in opposite directions"))
        return found

    def _planes_crossed(self, fields: FieldRays, low: float, high: float) -> list[Reason]:
        """The transparent planes the chief ray's line crosses in the slab, also behind an absorbing plane where it ended."""

        found = []
        speed = float(dot(fields.chief_direction, self.normal))
        for name, surf in self.virtual.items():
            gap, closing = float(dot(surf.origin - fields.chief_point, surf.normal)), float(dot(fields.chief_direction, surf.normal))
            z = 0.0 if gap == 0.0 else math.inf if closing == 0.0 else gap / closing * speed
            if low <= z <= high:
                found.append(Reason("PLANE_BETWEEN_POSITIONS", f"{fields.path_id} crosses {name} between the two plane positions", name))
        return found

    def crossings(self, offset: float, paths: Iterable[Any]) -> list[tuple[Array, Array]]:
        """The stretches in air of the run's chief rays between the plane and its place ``offset`` along the normal."""

        from ..local.compile import ENGINE_SURROUNDINGS

        found = []
        for segment in (segment for path in paths for segment in path.segments):
            if segment.end_surface_id == self.plane.surface_id and segment.medium_id in ENGINE_SURROUNDINGS:
                end = np.array(segment.end_mm)
                along = end - np.array(segment.start_mm)
                speed = float(dot(along, self.normal))
                if speed != 0.0:
                    found.append((end, end + offset / speed * along))
        return found

    def _active_area(self, offset: float, evidence: TraceEvidence) -> list[Reason]:
        """An active area decides whether a crossing counts (and, absorbing, whether the beam ends there) by where the chief ray falls."""

        name = self.plane.surface_id
        if self.plane.interaction.absorbing:
            ends = [extent for _, _, extent in self.solid] + [(first, last) for surface, first, last in evidence.events if surface is None]
            if ends and not (all(hi < 0.0 for _, hi in ends) or all(lo > 0.0 for lo, _ in ends)):
                return [Reason("ACTIVE_AREA_NOT_ESTABLISHED", f"light beside the absorbing area of {name} can go on to a surface behind it", name)]
        for route in evidence.routes:
            if not route.physical or not self._inside_twice(route, offset):
                return [Reason("ACTIVE_AREA_NOT_ESTABLISHED", f"the chief ray of {route.path_id} is not inside the active area of {name} at both positions",
                               name)]
        return []

    def _inside_twice(self, route: ChiefRoute, offset: float) -> bool:
        area = self.plane.interaction.active_aperture
        z, speed = self._along(route.points), dot(route.directions, self.normal)
        turns = [k for k, surface in enumerate(route.surfaces) if surface is None or not surface.startswith(OBSERVATION_PREFIX)]
        for k, following in zip(turns, [*turns[1:], None], strict=True):
            if abs(float(speed[k])) < MIN_CROSSING_COSINE:
                if following is None and abs(float(z[k])) > self.margin:
                    return False  # (a last leg almost along the plane may meet it anywhere)
                continue
            if following is None and route.ended_at is not None and route.ended_at == route.surfaces[k]:
                continue
            for place in (0.0, offset):
                t = (place - float(z[k])) / float(speed[k])
                end = math.inf if following is None else float(dot(route.points[following] - route.points[k], route.directions[k]))
                if not 0.0 < t < end:
                    continue
                rel = route.points[k] + t * route.directions[k] - self.origin
                if apertures.room(area, float(dot(rel, self.plane.u_axis)), float(dot(rel, self.plane.v_axis))) <= self.edge:
                    return False
        return True


def _displaced(fields: FieldRays, offset: float, normal: Array, check: Callable[[FieldRays], None] | None = None) -> FieldRays:
    """``fields`` where the same rays cross the plane ``offset`` further along ``normal``. The arrays of ``fields`` are not written to.
    ``check`` is given the rays on the pupil's rim, traced only when they are read, before they are displaced."""

    if not fields.crossings:
        return fields
    lit = fields.arrived
    t = np.zeros(len(lit))
    t[lit] = offset / dot(fields.directions[lit], normal)
    chief = offset / float(dot(fields.chief_direction, normal))

    def rim(_: LaunchGrid) -> FieldRays | None:
        if fields.rim is None:
            return None
        if check is not None:
            check(fields.rim.rays)
        return _displaced(fields.rim.rays, offset, normal, check)

    return replace(fields, points=fields.points + t[:, None] * fields.directions, opl=None if fields.opl is None else fields.opl + fields.medium_index * t,
                   chief_point=fields.chief_point + chief * fields.chief_direction, retrace=None if fields.retrace is None else rim)


# ------------------------------------------------------------------------------------------------- the traces


class _Traces:
    """The dense traces of one run at its own plane, each made once. Only the source being analysed is kept."""

    def __init__(self, results: Any, monitor: str) -> None:
        request = ValidationRequest.model_validate(results.request)
        self.cfg = request.configuration.numerical
        self.library = MaterialLibrary(request.project.materials, self.cfg)
        self.scene, _ = lower_scene(request.project, self.cfg, self.library, patterns=results.patterns)
        self.monitor = monitor
        self.plane = self.scene.surfaces[self.scene.surface_index[OBSERVATION_PREFIX + monitor]]
        self.arriving = {arrival.beam.path_id for arrival in results._observation(monitor).arrivals}
        self.source: str | None = None
        self.held: dict[tuple[Any, ...], tuple[dict[tuple[str, float], FieldRays], TraceEvidence]] = {}
        self.reads = 0
        self.evidence: list[TraceEvidence] = []

    def bundle(self, source: str, preferred: dict[tuple[str, float], str], count: int, radius: float, crossing: int | None
               ) -> tuple[dict[tuple[str, float], FieldRays], TraceEvidence]:
        if source != self.source:
            self.source, self.held = source, {}
        self.reads += 1
        key = (count, radius, crossing)
        if key not in self.held:
            evidence = TraceEvidence(self.plane.origin, self.plane.normal)
            traced = trace_scene_fields(self.scene, self.library, self.cfg, self.monitor, {source}, preferred, launch_grid(count, radius), crossing,
                                        self.arriving, evidence=evidence)
            for fields in traced.values():
                for array in (fields.points, fields.directions, fields.opl, fields.arrived, fields.irradiance, *fields.component_irradiance,
                              fields.chief_point, fields.chief_direction):
                    if array is not None:
                        array.setflags(write=False)
            self.evidence.append(evidence)  # (the trace of a pupil's rim adds to it when it is read)
            self.held[key] = (traced, evidence)
        return self.held[key]

    def __call__(self, source: str, preferred: dict[tuple[str, float], str], count: int, radius: float, crossing: int | None) -> dict[float, FieldRays]:
        return {wavelength: fields for (_, wavelength), fields in self.bundle(source, preferred, count, radius, crossing)[0].items()}

    def counts(self) -> dict[str, int]:
        calls = rays = 0
        for evidence in self.evidence:
            calls, rays = calls + evidence.traces, rays + evidence.rays
        return {"trace_calls": calls, "rays_launched": rays, "bundles_read": self.reads}


class _Shared:
    """The nominal traces read at a displaced plane, or ``_NotShared``."""

    def __init__(self, traces: _Traces, clearance: _Clearance, offset: float) -> None:
        self.traces, self.clearance, self.offset = traces, clearance, offset

    def __call__(self, source: str, preferred: dict[tuple[str, float], str], count: int, radius: float, crossing: int | None) -> dict[float, FieldRays]:
        traced, evidence = self.traces.bundle(source, preferred, count, radius, crossing)

        def check(rays: dict[tuple[str, float], FieldRays]) -> None:
            reasons = self.clearance.rays(self.offset, rays, evidence)
            if reasons:
                raise _NotShared(reasons)

        check(traced)
        return {key[1]: _displaced(fields, self.offset, self.clearance.normal, lambda rim, key=key: check({key: rim})) for key, fields in traced.items()}


# ------------------------------------------------------------------------------------------------- a run at the displaced plane


def _moved_pose(pose: Any, offset: float) -> dict[str, Any]:
    """The pose ``offset`` further along its own z axis, in the frame it is stated in."""

    axis = Pose.from_quat(np.array(pose.position_mm), np.array(pose.quaternion_wxyz)).rotation[:, 2]
    return {"pose": pose.model_copy(update={"position_mm": tuple(float(p + offset * a) for p, a in zip(pose.position_mm, axis, strict=True))})}


def _moved(document: Any, monitor: str, offset: float) -> Any:
    """``document`` (an Engine project or a Project) with the plane ``monitor`` displaced."""

    return document.model_copy(update={"observations": tuple(
        o.model_copy(update=_moved_pose(o.pose, offset)) if o.observation_id == monitor else o for o in document.observations)})


def _session(results: Any, catalog: Any) -> Any:
    from ..local.evaluate import EvaluationSession

    return EvaluationSession(catalog=catalog, pattern_files=results.pattern_files)


def _same_input(lowered: Any, request: ValidationRequest) -> None:
    if lowered.engine_input_hash != hash_exact(request.model_dump(mode="json")):
        raise ResultsError(RUN_INPUT_MISMATCH, "the run's Project lowers here to another Engine input (another catalog release, model kind or Engine)")


def _project(results: Any) -> Any:
    from ..local.catalog import load_project

    if results.project is None:
        raise ResultsError(RUN_NOT_READABLE, "the model-scope findings at this position need the run's Project (project.json)")
    return load_project(results.project)


def _moved_run(results: Any, monitor: str, offset: float, catalog: Any) -> Any:
    """``results`` as the Engine evaluates them with the plane displaced. Its model-scope findings are those of the displaced
    arrivals, evaluated from the run's Project. A run that never computed findings is evaluated from its Engine request alone."""

    from ..evaluation.capabilities import READINGS
    from ..local.errors import LocalRunError
    from ..validation.pipeline import evaluate

    request = ValidationRequest.model_validate(results.request)
    request = request.model_copy(update={"project": _moved(request.project, monitor, offset)})
    if results._scope_findings() is None:
        result = evaluate(request, capabilities=(READINGS,), patterns=results.patterns)
        return replace(results, result=result, request=request.model_dump(mode="json"), ray_data=None)
    try:
        evaluation = _session(results, catalog).evaluate(_moved(_project(results), monitor, offset))
    except LocalRunError as exc:
        raise _local_failure(exc) from None
    _same_input(evaluation.lowered, request)
    return replace(evaluation.results(), configuration_id=results.configuration_id)


def _local_failure(exc: Any) -> ResultsError:
    return ResultsError(exc.problems[0].code.value, "; ".join(p.message for p in exc.problems))


class _Bodies:
    """The solid bodies of the run's elements, lowered from its Project when the first position asks."""

    def __init__(self, results: Any, catalog: Any) -> None:
        self.results, self.catalog = results, catalog
        self.lowered: Any = None

    def between(self, stretches: list[tuple[Array, Array]]) -> list[Reason]:
        """Why light in air may meet a body on ``stretches``. Nothing where the run computed no model-scope findings."""

        from ..local.errors import LocalRunError
        from ..local.validity import bodies_crossed, element_poses

        if not stretches or self.results._scope_findings() is None:
            return []
        try:
            if self.lowered is None:
                self.lowered = self.results.lowered if self.results.lowered is not None else lowered_again(self.results, self.catalog)
            crossed = bodies_crossed(self.lowered.elements, element_poses(self.lowered), stretches)
        except (LocalRunError, ResultsError) as exc:
            failure = _local_failure(exc) if isinstance(exc, LocalRunError) else exc
            return [Reason("ELEMENT_BODIES_NOT_ESTABLISHED", str(failure))]
        return [Reason("SURFACE_BETWEEN_POSITIONS", f"light runs through the body of {name} between the two plane positions", name) for name in crossed]


# ------------------------------------------------------------------------------------------------- the report


def _problem(exc: ResultsError | EngineInputError) -> dict[str, str]:
    return {"code": getattr(exc.code, "value", exc.code), "message": str(exc)}


class _Position:
    """One offset of the request while its analysis is made."""

    def __init__(self, offset: float, reasons: list[Reason]) -> None:
        self.offset, self.reasons = offset, reasons
        self.path = NOMINAL if offset == 0.0 else RETRACED if reasons else SHARED
        self.analysis: ImagingAnalysis | None = None
        self.problem: dict[str, str] | None = None
        self.document: dict[str, Any] | None = None

    def retrace(self, reasons: list[Reason]) -> None:
        self.path, self.reasons, self.analysis = RETRACED, reasons, None


def parse_through_focus(request: Any) -> ThroughFocusImagingRequestV1:
    if isinstance(request, ThroughFocusImagingRequestV1):
        return request
    try:
        return ThroughFocusImagingRequestV1.model_validate(request)
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(str(p) for p in e['loc']) or 'request'}: {e['msg']}" for e in exc.errors(include_url=False))
        raise ImagingError(IMAGING_INVALID, problems) from None


def _single_routes(results: Any, monitor: str) -> bool:
    """Whether every line reaches the plane on one route. The strongest is analysed, and an active area can change which that is."""

    routes: dict[tuple[str, float], set[str]] = {}
    for arrival in results._observation(monitor).arrivals:
        beam = arrival.beam
        index = next((p.spectral_index for p in results.result.paths if p.path_id == beam.path_id), 0)
        second = root_path_id(beam.source_id, index, 1)
        root = second if beam.path_id.startswith(second) else root_path_id(beam.source_id, index)
        routes.setdefault((beam.source_id, beam.wavelength_nm), set()).add(beam.path_id[len(root):])
    return all(len(branches) == 1 for branches in routes.values())


def through_focus_imaging(results: Any, monitor: str, request: Any, *, catalog: Any = None) -> dict[str, Any]:
    """The imaging analysis of the run ``results`` at every position of the plane ``monitor`` that ``request`` names, with how each
    position got its rays (module docstring). ``catalog``: as for ``evaluate_project``, read where the run's Project is needed: for
    the solid bodies of its elements and to evaluate a position again; omitted, the runtime's own."""

    parsed = parse_through_focus(request)
    if results.request is None or results.integrity_problems:
        raise ResultsError(RUN_NOT_READABLE, "through-focus imaging needs the original Engine request of an intact run")
    frame = results._observation(monitor).plane
    traces = _Traces(results, monitor)
    clearance = _Clearance(traces.scene, traces.library, traces.cfg, monitor)
    always = [] if clearance.plane.interaction.active_aperture is None or _single_routes(results, monitor) else [
        Reason("ACTIVE_AREA_NOT_ESTABLISHED", "a line reaches the plane's active area on several routes", clearance.plane.surface_id)]
    if not parsed.reuse_rays:
        always = [Reason("REUSE_NOT_REQUESTED", "the request asks for a separate trace at every offset other than 0")]
    positions = [_Position(offset, [] if offset == 0.0 else always + (clearance.scene(offset) if parsed.reuse_rays else []))
                 for offset in parsed.focus_offsets_mm]
    bodies = _Bodies(results, catalog)
    for position in positions:
        if position.path == SHARED:
            reasons = bodies.between(clearance.crossings(position.offset, results.result.paths))
            if reasons:
                position.retrace(reasons)
    if parsed.imaging.fields is None and any(p.path == SHARED for p in positions):
        # Which sources arrive decides the fields, the lines and the notes on both. The analysis checks only the sources it traces.
        reached = {arrival.beam.source_id for arrival in results._observation(monitor).arrivals}
        beams = beam_source_ids(results)  # (an extended emitter's sampled rays are run paths too, but it is not traced)
        analysed = {p.source_id for p in results.result.paths if p.source_id in reached and _matches(p.wavelength_nm, parsed.imaging.wavelengths_nm)}
        for source in sorted({path.source_id for path in results.result.paths if path.source_id in beams} - analysed):
            bundle = traces.bundle(source, {}, MIN_LAUNCH_GRID, PROBE_RADIUS, None)
            for position in positions:
                if position.path == SHARED:
                    reasons = clearance.rays(position.offset, *bundle)
                    if reasons:
                        position.retrace(reasons)

    def place(offset: float) -> dict[str, Any]:
        return {"focus_offset_mm": offset, "plane_origin_mm": (clearance.origin + offset * clearance.normal).tolist()}

    for position in positions:
        try:
            if position.path == NOMINAL:
                position.analysis = ImagingAnalysis(results, monitor, parsed.imaging, traces=traces, catalog=catalog)
            elif position.path == SHARED:
                position.analysis = ImagingAnalysis(results, monitor, parsed.imaging, traces=_Shared(traces, clearance, position.offset),
                                                    displacement=place(position.offset), catalog=catalog)
        except ImagingError as exc:  # the sources that arrive here do not suit the request. Others may arrive elsewhere
            position.problem = _problem(exc)
    # Every position reads a source's rays before the next source is traced, so only one source's rays are held.
    started = [p for p in positions if p.analysis is not None]
    for line in started[0].analysis.lines if started else ():
        for position in started:
            if position.analysis is None:
                continue
            try:
                position.analysis.add(*line)
            except _NotShared as refused:
                position.retrace(refused.reasons)
    for position in started:
        if position.analysis is not None:
            position.document = position.analysis.document().model_dump(mode="json", by_alias=True)
            position.analysis = None
    again = {"evaluations": 0, "trace_calls": 0, "rays_launched": 0, "bundles_read": 0}
    for position in positions:
        if position.path == RETRACED:
            _retraced(results, monitor, parsed, position, place(position.offset), catalog, again)
    problems = [p.problem for p in positions]
    if all(problem is not None and problem["code"] == IMAGING_INVALID for problem in problems):  # (the request, not a position)
        raise ImagingError(IMAGING_INVALID, problems[0]["message"])
    return {
        "schema": THROUGH_FOCUS_SCHEMA, "schema_version": THROUGH_FOCUS_VERSION, "request_hash": hash_exact(parsed.model_dump(mode="json")),
        "run": results.identity(), "engine_build_id": results.engine_build_id or engine_build_id(), "monitor": monitor, "request": parsed.model_dump(mode="json"),
        "plane": {"origin_mm": clearance.origin.tolist(), "normal": clearance.normal.tolist(), "u_axis": list(frame.u_axis)},
        "convention": "focus_offset_mm displaces the observation plane along its own normal and nothing else",
        "positions": [{**place(p.offset), "status": AVAILABLE if p.document is not None else REFUSED,
                       "execution": {"path": p.path, "reasons": [reason.as_dict() for reason in p.reasons]},
                       "problem": p.problem, "analysis": p.document} for p in positions],
        "traces": {"nominal": traces.counts(), "retraced": again},
    }


def _retraced(results: Any, monitor: str, parsed: ThroughFocusImagingRequestV1, position: _Position, place: Mapping[str, Any], catalog: Any,
              again: dict[str, int]) -> None:
    """The whole analysis from a run whose plane stands at the position. Nothing of the nominal trace is read."""

    try:
        again["evaluations"] += 1
        moved = _moved_run(results, monitor, position.offset, catalog)
        traces = _Traces(moved, monitor)
        analysis = ImagingAnalysis(moved, monitor, parsed.imaging, traces=traces, displacement=dict(place), catalog=catalog)
        for line in analysis.lines:
            analysis.add(*line)
        position.document = analysis.document().model_dump(mode="json", by_alias=True)
        for key, value in traces.counts().items():
            again[key] += value
    except (ResultsError, EngineInputError) as exc:
        position.problem = _problem(exc)


__all__ = ["THROUGH_FOCUS_SCHEMA", "parse_through_focus", "through_focus_imaging"]
