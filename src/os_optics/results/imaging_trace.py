"""An analysis-only trace of a dense, regular pupil sampling of a run's sources (``results.imaging``).

The run's own Engine request (``engine_request.json``) is lowered again and the chosen sources are traced with a square grid
of launch points over a disc of ``radius`` beam radii in place of their equal-power rings (``SourceG.pupil_layout``; the
tracer's one entry point for it is the launch of a source's pupil rays). Nothing else of the request changes, the untraced-light
probes and interference are not run, and the run's files, result and hashes are untouched. The rays overfill the system's
aperture stop on purpose: the apertures stop the rays outside it, which leaves the vignetted pupil.

The grid is regular, so each ray keeps its grid index for the solid angle its tube fills in image space.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..config import NumericalConfig
from ..contracts.optics import OpticalPath
from ..contracts.request import ValidationRequest
from ..errors.codes import ErrorCode
from ..math.exact_trig import incidence_deg
from ..math.vectors import dot
from ..optics.materials.coatings import CoatingCoefficients, CoatingEvaluator
from ..optics.materials.library import MaterialLibrary
from ..optics.polarization.partial import source_components
from ..optics.rays.hits import HeldData
from ..optics.rays.path_ids import root_path_id
from ..optics.rays.propagation.grin import gradient_rays
from ..optics.rays.records import ANNULUS_NOT_FOLLOWED, TRUNCATED_NOT_FOLLOWED, ZERO_POWER
from ..optics.rays.sampled import SampledScope
from ..optics.rays.tracer import Tracer, _Packet
from ..optics.surfaces import Hits
from ..scene.lower import lower_scene
from ..scene.model import Scene, SourceG, SurfaceG
from ..validation.ray_paths import _RayPathRecorder
from .rays import FORWARD_COS_MIN, OBSERVATION_PREFIX

Array = NDArray[np.float64]


@dataclass(frozen=True)
class LaunchGrid:
    """A square grid of launch points within a disc: ``offsets`` (N, 2) in beam radii, ``index`` (N, 2) the grid columns and
    rows, ``step`` the pitch in beam radii."""

    offsets: Array
    index: NDArray[np.intp]
    step: float
    count: int
    radius: float


def launch_grid(count: int, radius: float) -> LaunchGrid:
    """``count`` points across the disc's diameter (cell centres), those inside the disc of ``radius``."""

    step = 2.0 * radius / count
    axis = (np.arange(count) - 0.5 * (count - 1)) * step
    xx, yy = np.meshgrid(axis, axis)
    inside = xx * xx + yy * yy <= radius * radius
    columns, rows = np.meshgrid(np.arange(count), np.arange(count))
    return LaunchGrid(np.stack((xx[inside], yy[inside]), axis=1), np.stack((columns[inside], rows[inside]), axis=1).astype(np.intp),
                      step, count, radius)


#: Points of a cell of the launch grid (from its middle, in cells) at which the pupil's rim is looked for. Each lies in its own column and
#: row of a 16 x 16 division of the cell, so an edge along the grid is placed to a sixteenth of a cell. A quarter turn maps the pattern on
#: itself. Of the patterns that do both, it is one whose share of points on a side of a straight line is closest to the area there.
RIM_PATTERN = np.array([p for a, b in ((1, 11), (3, -5), (7, -15), (9, 13)) for p in ((a, b), (-b, a), (-a, -b), (b, -a))]) / 32.0
RIM_SAMPLES = len(RIM_PATTERN)


def rim_grid(grid: LaunchGrid, arrived: NDArray[np.bool_]) -> LaunchGrid | None:
    """``RIM_SAMPLES`` launch points in every cell on the rim of the light that arrives: a cell with an arrival beside one without
    or the other way round (across a side). Points beyond the launch disc are left out."""

    lit = np.zeros((grid.count + 2, grid.count + 2), dtype=bool)
    columns, rows = grid.index.T + 1
    lit[rows, columns] = arrived
    beside = np.stack((lit[:-2, 1:-1], lit[2:, 1:-1], lit[1:-1, :-2], lit[1:-1, 2:]))
    own = lit[1:-1, 1:-1]
    rows, columns = np.nonzero(np.where(own, ~beside.all(axis=0), beside.any(axis=0)))
    index = np.repeat(np.stack((columns, rows), axis=1), RIM_SAMPLES, axis=0)
    offsets = (index - 0.5 * (grid.count - 1) + np.tile(RIM_PATTERN, (len(rows), 1))) * grid.step
    inside = (offsets * offsets).sum(axis=1) <= grid.radius * grid.radius
    return LaunchGrid(offsets[inside], index[inside], grid.step, grid.count, grid.radius) if inside.any() else None


@dataclass(frozen=True)
class PupilRim:
    """Which part of each cell on the rim of a pupil is lit: ``cells`` (K, 2) their columns and rows, ``lit`` a bit per point of
    ``RIM_PATTERN``, and ``offset`` (in cells) the mean of those points from the middle of the cell. ``rays`` are the rays of all points,
    each in the cell ``cell``."""

    rays: FieldRays
    cells: NDArray[np.intp]
    lit: NDArray[np.uint16]
    offset: Array
    cell: NDArray[np.intp]

    def mean(self, values: Array) -> Array:
        """The mean of ``values`` (one row per arriving ray) over the lit points of each cell; zero for a dark one."""

        total = np.zeros((len(self.cells), values.shape[1]))
        np.add.at(total, self.cell[self.rays.arrived], values)
        return total / np.maximum(np.bitwise_count(self.lit), 1)[:, None]


@dataclass(frozen=True)
class FieldRays:
    """One field (a source's spectral line) at one crossing of the image plane, from the dense trace.

    ``arrived`` marks the launched rays that reach the plane; ``points`` / ``directions`` are where they cross it and their
    directions after it; ``opl`` their optical path from the source's phase front to the plane (``launch`` term included);
    ``None`` arrays and ``opl_defined`` false when the path's optical path is not defined (an ideal or tabulated thin lens, a
    Faraday rotator, a grating). ``chief_*`` is the source axis's ray (behind a clear aperture whose rim it fell on, the
    passing pupil ray promoted to carry the beam's reference, ``ApertureClipping.promote_reference``); ``previous_point`` where it met
    the last surface before the plane."""

    source_id: str
    wavelength_nm: float
    path_id: str
    crossing_index: int
    crossings: int
    grid: LaunchGrid
    arrived: NDArray[np.bool_]
    points: Array
    directions: Array
    opl: Array | None
    opl_defined: bool
    chief_point: Array
    chief_direction: Array
    previous_point: Array | None
    medium_index: float
    source_jones: NDArray[np.complex128]
    path_power_W: float | None
    # each launched ray's irradiance where it crosses the plane relative to its launch (|J|^2 of the field the trace carries
    # over that of the source's Jones vector: a sample's amplitude, the interfaces' and coatings' s and p transmissions, and
    # the bulk extinction exp(-alpha L) along the ray's own path in each medium of known loss); for
    # a partially polarized or unpolarized source the sum over its two incoherent components, each by its share of the line
    irradiance: NDArray[np.float64] | None = None
    # the same per component that reaches the plane (each times its share of the line): mutually incoherent, each
    # component's field propagates to the image apart and their point spread functions add in irradiance
    component_irradiance: tuple[NDArray[np.float64], ...] = ()
    # why the polarization components arriving on this route cannot be combined (``trace_fields``); None when they can
    problem: str | None = None
    # Primary-route diagnostics used by the geometric scene analysis.
    physical_chief: bool = True
    route_surfaces: tuple[str, ...] = ()
    unresolved_pupil: bool = False
    undefined_power: str | None = None
    # Coating data held for rays reaching this crossing, or missing for a ray retired by the coating.
    out_of_range_coatings: tuple[str, ...] = ()
    # The launch-plane area one grid cell covers. Offsets count beam radii at the source plane, which differ between lines.
    launch_cell_mm2: float | None = None
    # Why the grid's transmission is unknown: (reason, detail). Unstated bulk loss leaves an upper envelope,
    # while a missing element response can leave only placeholder fields.
    unknown_transmission: tuple[str, str] | None = None
    # The surfaces met by a line that never reaches the plane because the last of them extinguishes every pupil ray.
    extinguished_routes: tuple[tuple[str, ...], ...] = ()
    # The medium the light arrives in; None where no leg of the route ends at the plane.
    medium_id: str | None = None
    # How the arriving rays used the elements on the way (``_arrived_scope``), for the model-scope check of this trace's own
    # rays (``results.own_rays``); None where the trace does not record it.
    scope: SampledScope | None = None
    # Traces other launch points of this field on the same route (``rim``); None where the trace does not offer it.
    retrace: Callable[[LaunchGrid], FieldRays | None] | None = field(default=None, repr=False, compare=False)
    held: tuple[HeldData, ...] = ()
    found_rim: list[PupilRim | None] = field(init=False, default_factory=list, repr=False, compare=False)  # ``rim`` once it has been read

    @property
    def rim(self) -> PupilRim | None:
        """The rim of the pupil within the cells of the launch grid, from a second trace of their points (``rim_grid``) when it is first
        read. ``None`` where it cannot be had: a cell then counts whole or not at all, by its own ray."""

        if not self.found_rim:
            self.found_rim.append(self._find_rim())
        return self.found_rim[0]

    def _find_rim(self) -> PupilRim | None:
        grid = None if self.retrace is None else rim_grid(self.grid, self.arrived)
        rays = None if grid is None or self.retrace is None else self.retrace(grid)
        if (rays is None or grid is None or rays.problem is not None or rays.unresolved_pupil or rays.out_of_range_coatings or rays.opl is None
                or (rays.path_id, rays.crossing_index, rays.route_surfaces) != (self.path_id, self.crossing_index, self.route_surfaces)):
            return None
        within = grid.offsets / grid.step + 0.5 * (grid.count - 1) - grid.index
        point = np.argmin(np.abs(within[:, :1] - RIM_PATTERN[:, 0]), axis=1)  # (no two points of the pattern share a column)
        cells, cell = np.unique(grid.index, axis=0, return_inverse=True)
        lit = np.zeros(len(cells), dtype=np.uint16)
        np.bitwise_or.at(lit, cell[rays.arrived], (1 << point[rays.arrived]).astype(np.uint16))
        rim = PupilRim(rays, cells, lit, np.zeros(cells.shape), cell)
        return replace(rim, offset=rim.mean(within[rays.arrived]))

    @property
    def transmitted_area_mm2(self) -> float | None:
        """Power at the plane per unit launch irradiance: the transmitted share of each ray integrated over the launch plane.

        A lossless pupil gives its own area there. The factor of a ray already holds its interfaces, coatings and bulk path."""

        if self.unknown_transmission is not None or self.launch_cell_mm2 is None or self.irradiance is None:
            return None
        return self.launch_cell_mm2 * math.fsum(self.irradiance[self.arrived].tolist())


@dataclass(frozen=True)
class ChiefRoute:
    """The chief ray of one traced path: its steps (``None``: the source), where it was at each and its direction after it."""

    path_id: str
    surfaces: tuple[str | None, ...]
    points: Array
    directions: Array
    physical: bool  # the source axis's own ray all along, never a ray promoted in its place
    ended_at: str | None  # the surface that ended the path


@dataclass
class TraceEvidence:
    """What ``trace_scene_fields`` also records for a caller that reads its rays at a displaced plane (``results.through_focus``).

    ``events``: for every step of every path, its surface (``None``: the source) and the range of ``(x - origin) . normal`` over
    the points ``x`` of its rays."""

    origin: Array
    normal: Array
    events: list[tuple[str | None, float, float]] = field(default_factory=list)
    routes: list[ChiefRoute] = field(default_factory=list)
    rays: int = 0  # pupil rays launched, over every line and polarization component
    traces: int = 0


def _launch_terms(points: Array, directions: Array, origin: Array, axis: Array, n_source: float) -> Array:
    """Optical path from the source's phase front to each ray's start point (``results.rays``' launch term)."""

    rho = points - origin
    rho = rho - dot(rho, axis)[:, None] * axis[None, :]
    cos = dot(directions, axis)
    cos = np.where(cos > FORWARD_COS_MIN, cos, 1.0)
    sigma = (directions - cos[:, None] * axis[None, :]) / cos[:, None]
    return n_source * dot(sigma, rho) / (np.sqrt(1.0 + dot(sigma, sigma)) + 1.0)


#: Two polarization components share a route when their rays cross the plane at the same points within this distance.
ROUTE_TOLERANCE_MM = 1e-9
#: A line whose every pupil ray keeps at most this share of its launch irradiance is dark: rounding of the incident light.
DARK_SHARE = float(np.finfo(float).eps)
#: The beam ends up with a power the trace only bounds (a response the elements' data do not give).
TRANSMITTED_POWER_UNKNOWN = "TRANSMITTED_POWER_UNKNOWN"


#: The segment end event an interaction kind leaves (``local/validity.py``, ``INTERACTION_EVENTS``): the kinds at which light
#: reads an element's published data. A stop, an absorber, a modulator and an observation plane are not among them.
READS_ELEMENT = {"refract": "refract", "mirror": "reflect", "beam_splitter": "split_transmit", "polarizer": "polarizer", "retarder": "retarder",
                  "thin_lens": "thin_lens", "neutral_density": "neutral_density", "faraday_rotator": "faraday_rotator",
                  "diffraction_grating": "grating", "complex_transmission": "complex_transmission"}
#: Every how many grid rows and columns an interior ray's legs are kept for the check against the elements' solid bodies. The
#: rays at the rim of the arriving pupil are all kept: a body reaches into a bundle from its rim, or stops rays inside it,
#: which leaves a rim around it.
LEG_STRIDE = 16


def _outside_coating(pk: _Packet, coating: CoatingEvaluator, aoi_deg: Array, tracer: Tracer | None = None) -> NDArray[np.intp]:
    """Live chief and pupil samples only. Differential rays do not contribute to an image."""

    indices = np.flatnonzero(pk.alive[:1 + pk.pupil_total])
    aoi = aoi_deg[indices]
    valid = coating.in_range(pk.wavelength_nm, aoi)
    if tracer is not None and coating.declared_validity is not None:
        n = gradient_rays(tracer.scene, tracer.library, pk.medium, pk, pk.o, pk.n)
        valid &= coating.in_declared_range(pk.wavelength_nm, aoi, n[indices] if isinstance(n, np.ndarray) else n)
    return indices[~valid]


class _ImagingRecorder(_RayPathRecorder):
    """Follow held samples through forks and snapshot their coverage at each requested crossing."""

    def __init__(self, surface: str) -> None:
        super().__init__(keep_fields=True)
        self.surface = surface
        self.outside: dict[str, list[tuple[str, NDArray[np.intp], bool]]] = {}
        self.at_plane: dict[str, list[tuple[str, ...]]] = {}
        # What the transmitted flux needs besides the rays' fields: beam radii at the source plane, the media on the way,
        # whether the power is only bounded at each crossing and the paths a surface extinguishes.
        self.launch_radii: dict[str, tuple[float, float]] = {}
        self.media: dict[str, tuple[str, ...]] = {}
        self.power_at_plane: dict[str, list[tuple[tuple[str, ...], bool]]] = {}
        self.extinguished: set[str] = set()
        # How each path's rays used the elements: per meeting (surface id, end event, index of the medium they arrive from, each
        # ray's angle of incidence), per leg (medium, start and end points), and how many of both lie before each crossing.
        self.meetings: dict[str, list[tuple[str, str, float, Array, bool]]] = {}
        self.legs: dict[str, list[tuple[str, Array, Array]]] = {}
        self.used_at_plane: dict[str, list[tuple[int, int]]] = {}

    def packet_started(self, pk: _Packet, surface_id: str | None) -> None:
        super().packet_started(pk, surface_id)
        if surface_id is None and pk.src.point_pupil_sine is None:
            self.launch_radii[pk.path_id] = (pk.gstate.radius("x"), pk.gstate.radius("y"))
        self.media[pk.path_id] = self.media.get(pk.parent_path_id or "", ())
        self.power_at_plane[pk.path_id] = []
        self.outside[pk.path_id] = self.outside.get(pk.parent_path_id or "", []).copy()
        self.at_plane[pk.path_id] = []
        # (a branch starts while its parent is at the surface: what the parent has met so far, that surface included)
        self.meetings[pk.path_id] = self.meetings.get(pk.parent_path_id or "", []).copy()
        self.legs[pk.path_id] = self.legs.get(pk.parent_path_id or "", []).copy()
        self.used_at_plane[pk.path_id] = []

    def meeting(self, pk: _Packet, surf: SurfaceG, h: Hits) -> None:
        """The rays of ``pk`` meet ``surf``: each live ray's angle of incidence on its own local normal."""

        event = READS_ELEMENT.get(surf.interaction.kind)
        if event is None or pk.path_id not in self.meetings:
            return
        dn = dot(pk.d, h.normal)
        cos = np.minimum(np.abs(dn), 1.0)
        aoi = np.full(cos.shape, np.nan)
        rows = np.flatnonzero(pk.alive & np.isfinite(cos))
        aoi[rows] = incidence_deg(cos[rows], pk.d[rows], h.normal[rows])
        negative = surf.interaction.negative_response is not None and float(dn[0]) >= 0.0
        self.meetings[pk.path_id].append((surf.surface_id, event, pk.n, aoi, negative))

    def packet_advanced(self, pk: _Packet, surface_id: str | None) -> None:
        super().packet_advanced(pk, surface_id)
        if pk.medium not in self.media[pk.path_id]:
            self.media[pk.path_id] += (pk.medium,)
        points = self._live[pk.path_id].points
        if surface_id is not None and len(points) > 1:
            self.legs[pk.path_id].append((pk.medium, points[-2], points[-1]))
        if surface_id == self.surface:
            self.used_at_plane[pk.path_id].append((len(self.meetings[pk.path_id]), len(self.legs[pk.path_id])))
            self.power_at_plane[pk.path_id].append((self.media[pk.path_id], pk.power_bound_W is not None))
            # A later stop can remove every held sample. Samples retired by missing data,
            # however, have no established transmission and cannot count as ordinary vignetting.
            self.at_plane[pk.path_id].append(tuple(
                surface for surface, indices, retired in self.outside[pk.path_id] if retired or pk.alive[indices].any()
            ))

    def path_finished(self, pk: _Packet, path: OpticalPath) -> None:
        super().path_finished(pk, path)
        if path.termination == ZERO_POWER and pk.power_bound_W is None:
            live = 1 + np.flatnonzero(pk.alive[1:1 + pk.pupil_total])
            if live.size and _relative_irradiance(pk.jones[live], pk.src.jones).max() <= DARK_SHARE:
                self.extinguished.add(path.path_id)


class _PupilTracer(Tracer):
    """Trace the launch grid's fields independently of the integrated beam capture."""

    _follows_beside = False

    def __init__(self, scene: Scene, library: MaterialLibrary, cfg: NumericalConfig, *, recorder: _RayPathRecorder) -> None:
        super().__init__(scene, library, cfg, include_pupil=True, recorder=recorder)
        self.unavailable_response: dict[str, str] = {}

    def _power_not_computed(self, pk: _Packet, surf: SurfaceG | None, detail: str) -> None:
        if surf is not None and detail in (TRUNCATED_NOT_FOLLOWED, ANNULUS_NOT_FOLLOWED):
            # The opening still retires the rays it cuts. Only the beam total is out of scope.
            # Keep the surviving fields for subsequent interactions and the grid's own integral.
            if surf.surface_id not in pk.power_scope:
                pk.power_scope = (*pk.power_scope, surf.surface_id)
            return
        self.unavailable_response[pk.path_id] = detail if surf is None else f"{detail} at {surf.surface_id}"
        super()._power_not_computed(pk, surf, detail)


class _ImagingTracer(_PupilTracer):
    """Record marginal coating failures for spectral analysis, and the rays' use of the elements."""

    def _interact(self, pk: _Packet, surf: SurfaceG, h: Hits) -> str | None:
        if isinstance(self.recorder, _ImagingRecorder):
            self.recorder.meeting(pk, surf, h)
        return super()._interact(pk, surf, h)

    def _live_coating(self, pk: _Packet, surf: SurfaceG, coating: CoatingEvaluator, aoi_deg: Array,
                      *, mirror_side: str | None = None) -> CoatingCoefficients | None:
        outside = _outside_coating(pk, coating, aoi_deg, self)
        response = super()._live_coating(pk, surf, coating, aoi_deg, mirror_side=mirror_side)
        if outside.size and isinstance(self.recorder, _ImagingRecorder):
            self.recorder.outside[pk.path_id].append((surf.surface_id, outside, not bool(pk.alive[outside].all())))
        return response


class _DirectImagingTracer(_PupilTracer):
    """Retain evidence of marginal samples for which the coating response is undefined."""

    def __init__(self, scene: Scene, library: MaterialLibrary, cfg: NumericalConfig, *,
                 recorder: _RayPathRecorder, geometry_only: bool) -> None:
        super().__init__(scene, library, cfg, recorder=recorder)
        self.geometry_only = geometry_only

    def _extinction(self, pk: _Packet, medium: str | None = None, wavelength_nm: float | None = None) -> float:
        return 0.0 if self.geometry_only else super()._extinction(pk, medium, wavelength_nm)

    def _live_coating(self, pk: _Packet, surf: SurfaceG, coating: CoatingEvaluator, aoi_deg: Array,
                      *, mirror_side: str | None = None) -> CoatingCoefficients | None:
        if _outside_coating(pk, coating, aoi_deg).size:
            self.unavailable_response[pk.path_id] = f"coating data do not cover all pupil rays at {surf.surface_id}"
        return super()._live_coating(pk, surf, coating, aoi_deg, mirror_side=mirror_side)


def _legs_kept(arrived: NDArray[np.bool_], grid: LaunchGrid) -> NDArray[np.intp]:
    """The arriving rays whose legs are kept (``LEG_STRIDE``): every one beside a grid point without an arrival, and a sparse grid of the others."""

    lit = np.zeros((grid.count + 2, grid.count + 2), dtype=bool)
    columns, rows = grid.index.T + 1
    lit[rows, columns] = arrived
    inside = lit[rows - 1, columns] & lit[rows + 1, columns] & lit[rows, columns - 1] & lit[rows, columns + 1]
    sparse = np.all(grid.index % LEG_STRIDE == LEG_STRIDE // 2, axis=1)
    return np.flatnonzero(arrived & (~inside | sparse))


def _arrived_scope(recorder: _ImagingRecorder, members: list[tuple[str, int]], arrived: NDArray[np.bool_], grid: LaunchGrid, source_id: str,
                   spectral_index: int) -> SampledScope:
    """What the rays that arrive (``arrived``, by launch grid index) met on the way, over the polarization components ``members``
    (path id, crossing) of their route: per surface the range of their angles of incidence, and the legs of ``_legs_kept``."""

    scope, kept = SampledScope(), _legs_kept(arrived, grid)
    for path_id, crossing in members:
        meetings, legs = recorder.used_at_plane[path_id][crossing]
        for surface_id, event, index, aoi, negative in recorder.meetings[path_id][:meetings]:
            angles = aoi[1:1 + len(arrived)][arrived]
            angles = angles[np.isfinite(angles)]
            if not angles.size:
                continue
            low, high = float(angles.min()), float(angles.max())
            met = scope.meets.setdefault((surface_id, source_id, spectral_index, event, index, negative), [low, high, 0])
            met[0], met[1], met[2] = min(met[0], low), max(met[1], high), met[2] + int(angles.size)
        for medium, start, end in recorder.legs[path_id][:legs]:
            scope.segments.setdefault((source_id, spectral_index, medium), []).extend(
                np.concatenate((start[1 + kept], end[1 + kept]), axis=1).ravel().tolist())
    return scope


def _unknown_loss(library: MaterialLibrary, media: Iterable[str], wavelength_nm: float) -> str | None:
    """The first of ``media`` whose bulk loss is neither stated nor covered by its data at this wavelength."""

    return next((medium for medium in media if library.loss_unstated(medium) or
                 not library.evaluator(medium).loss_established(wavelength_nm)), None)


def trace_fields(request: ValidationRequest | dict, observation_id: str, wanted: set[str], preferred: dict[tuple[str, float], str],
                 grid: LaunchGrid, crossing_index: int | None, arriving: set[str] | None = None, *,
                 patterns: Mapping[str, Any] | None = None) -> dict[tuple[str, float], FieldRays]:
    """Trace the sources ``wanted`` with ``grid`` and read their rays at ``observation_id``: ``{(source id, wavelength):
    FieldRays}``, of the route ``preferred`` names for a line (the run's strongest path at the plane), else of the strongest route
    that reaches the plane. ``crossing_index`` ``None``: the last crossing.

    A route is a line's path less the root of its polarization component: the two components of a partially polarized or
    unpolarized source travel it as ``<source>#<i><branch>`` and ``<source>#<i>:p1<branch>``. Either may reach the plane alone (a
    polarizer passes one). ``arriving``: the path ids of the run's arrivals at the plane, which say which components reach it; a
    component the run has no arrival of there adds nothing, one it has but this trace does not reach is not retraced
    (``POLARIZATION_COMPONENT_NOT_RETRACED``), and two components whose rays do not cross the plane together are not added
    (``POLARIZATION_COMPONENT_ROUTES_DIFFER``). ``patterns``: the run's modulator pattern store (``RunResults.patterns``),
    which a request with a modulator pattern file needs."""

    if not isinstance(request, ValidationRequest):
        request = ValidationRequest.model_validate(request)
    cfg: NumericalConfig = request.configuration.numerical
    project = request.project
    library = MaterialLibrary(project.materials, cfg)
    scene, _poses = lower_scene(project, cfg, library, patterns=patterns)
    return trace_scene_fields(scene, library, cfg, observation_id, wanted, preferred, grid, crossing_index, arriving)


def trace_scene_fields(scene: Scene, library: MaterialLibrary, cfg: NumericalConfig, observation_id: str, wanted: set[str],
                       preferred: dict[tuple[str, float], str], grid: LaunchGrid, crossing_index: int | None,
                       arriving: set[str] | None = None, *, direct_only: bool = False,
                       geometry_only: bool = False, evidence: TraceEvidence | None = None) -> dict[tuple[str, float], FieldRays]:
    """Trace an already lowered analysis scene with the same recorder as the run's imaging analysis. ``evidence``: filled with
    the events and chief ray of every path."""
    sources = [replace(src, pupil_layout=(grid.offsets / max(1., grid.radius) if src.point_pupil_sine is not None else grid.offsets),
                       ring_count=1, points_per_ring=int(grid.offsets.shape[0]))
               for src in scene.sources if src.source_id in wanted]
    whole, scene = scene, replace(scene, sources=sources, emitters=[])
    recorder = _RayPathRecorder(keep_fields=True) if direct_only else _ImagingRecorder(OBSERVATION_PREFIX + observation_id)
    tracer = (_DirectImagingTracer(scene, library, cfg, recorder=recorder, geometry_only=geometry_only) if direct_only else
              _ImagingTracer(scene, library, cfg, recorder=recorder))
    traced = tracer.run()
    held = {(a.path_id, a.crossing_index): a.held for a in traced.arrivals if a.observation_id == observation_id and a.held}
    if evidence is not None:
        evidence.traces += 1
        for path, rec in recorder.finished:
            if path.parent_path_id is None:
                evidence.rays += rec.pupil_count
            for name, points, reached in zip(rec.surfaces, rec.points, rec.reached, strict=True):
                z = dot(points[reached] - evidence.origin, evidence.normal)
                if len(z):
                    evidence.events.append((name, float(z.min()), float(z.max())))
            evidence.routes.append(ChiefRoute(path.path_id, tuple(rec.surfaces), np.array([p[0] for p in rec.points]),
                                              np.array([d[0] for d in rec.directions]), all(rec.physical_chief), path.termination_surface_id))
    by_path = {path.path_id: (path, rec) for path, rec in recorder.finished}
    by_source = {src.source_id: src for src in sources}
    surface = OBSERVATION_PREFIX + observation_id
    count = grid.offsets.shape[0]
    routes: dict[tuple[str, float, int, str], dict[int, tuple]] = {}
    for path, rec in recorder.finished:
        steps = [k for k, s in enumerate(rec.surfaces) if s == surface]
        if not steps or path.source_id not in wanted:
            continue
        root1 = root_path_id(path.source_id, path.spectral_index, 1)
        component = 1 if path.path_id.startswith(root1) else 0
        root = root1 if component else root_path_id(path.source_id, path.spectral_index)
        branch = path.path_id[len(root):]
        if not direct_only or not branch:
            routes.setdefault((path.source_id, path.wavelength_nm, path.spectral_index, branch), {})[component] = (path, rec, steps)
    out: dict[tuple[str, float], FieldRays] = {}
    for (source_id, wavelength, spectral_index, branch), members in sorted(routes.items(), key=lambda item: item[0]):
        key = (source_id, wavelength)
        ids = {c: root_path_id(source_id, spectral_index, c) + branch for c in (0, 1)}
        if key in preferred and preferred[key] not in ids.values():
            continue
        # A chief-ray estimate outside its scope cannot establish a route's integrated power.
        paths = [member[0] for member in members.values()]
        power = (None if any(p.final_power_W is None or p.power_out_of_scope_at for p in paths)
                 else math.fsum(p.final_power_W for p in paths))
        if key in out and (out[key].path_power_W or 0.0) >= (power or 0.0):
            continue
        src = by_source[source_id]
        components = source_components(src)  # ((the source, 1.0),) or its two polarization components with their shares
        reaching = [c for c in range(len(components)) if arriving is None or ids[c] in arriving] or sorted(members)
        problem = None
        if any(c not in members for c in reaching):
            problem = "POLARIZATION_COMPONENT_NOT_RETRACED"
        present = [c for c in reaching if c in members]
        reference = present[0] if present else min(members)
        path, rec, steps = members[reference]
        if direct_only and rec.pupil_count != count:
            continue
        index = len(steps) - 1 if crossing_index is None else crossing_index
        if index < 0 or index >= len(steps):
            continue
        step = steps[index]
        if rec.pupil_count != count:
            ends = [s for s in path.segments if s.end_surface_id == surface]
            medium = ends[min(index, len(ends) - 1)].refractive_index if ends else 1.0
            medium_id = ends[min(index, len(ends) - 1)].medium_id if ends else None
            route_surfaces = tuple(s for s in rec.surfaces[:step] if s is not None and not s.startswith(OBSERVATION_PREFIX))
            out[key] = FieldRays(
                source_id=path.source_id, wavelength_nm=path.wavelength_nm, path_id=path.path_id, crossing_index=index, crossings=len(steps),
                grid=grid, arrived=np.zeros(count, dtype=bool), points=np.zeros((count, 3)), directions=np.zeros((count, 3)),
                opl=None, opl_defined=False, chief_point=rec.points[step][0].copy(), chief_direction=rec.directions[step][0].copy(),
                previous_point=rec.points[step - 1][0].copy() if step > 0 else None, medium_index=float(medium),
                source_jones=np.array(src.jones, dtype=np.complex128), path_power_W=power, irradiance=np.zeros(count),
                component_irradiance=(), problem="PUPIL_RAYS_MISSING", physical_chief=rec.physical_chief[step],
                route_surfaces=route_surfaces, medium_id=medium_id)
            continue
        arrived = rec.reached[step][1:1 + count].copy()
        points = rec.points[step][1:1 + count].copy()
        parts: list[NDArray[np.float64]] = []
        undefined_power = None
        unknown_transmission: tuple[str, str] | None = None
        outside: set[str] = set()
        used: list[tuple[str, int]] = []
        for c in present or [reference]:
            other_path, other, other_steps = members[c]
            if isinstance(tracer, _DirectImagingTracer):
                undefined_power = undefined_power or tracer.unavailable_response.get(other_path.path_id)
                if not geometry_only:
                    media = dict.fromkeys(seg.medium_id for seg in other_path.segments if seg.length_mm)
                    unknown = _unknown_loss(library, media, path.wavelength_nm)
                    if unknown is not None:
                        undefined_power = undefined_power or f"bulk loss of {unknown} is not established"
                if any(event.endswith(":tir") for event in other_path.lineage):
                    problem = problem or "DIRECT_ROUTE_REFLECTED"
            if c != reference:
                other_step = other_steps[index] if len(other_steps) == len(steps) else None
                same = (other_step is not None and other.pupil_count == count
                        and np.array_equal(other.reached[other_step][1:1 + count], arrived)
                        and bool(np.all(np.abs(other.points[other_step][1:1 + count][arrived] - points[arrived]) <= ROUTE_TOLERANCE_MM)))
                if not same:
                    problem = problem or "POLARIZATION_COMPONENT_ROUTES_DIFFER"
                    continue
            else:
                other_step = step
            if isinstance(recorder, _ImagingRecorder):
                used.append((other_path.path_id, index))
                outside.update(recorder.at_plane[other_path.path_id][index])
                crossed, bounded = recorder.power_at_plane[other_path.path_id][index]
                lossy = _unknown_loss(library, crossed, path.wavelength_nm)
                if lossy is not None:
                    unknown_transmission = (ErrorCode.BULK_LOSS_NOT_ESTABLISHED.value, f"the bulk loss of {lossy} is not established")
                elif bounded and unknown_transmission is None:
                    unknown_transmission = (TRANSMITTED_POWER_UNKNOWN, "the trace only bounds the power this line brings to the plane")
            component_src, share = components[c] if c < len(components) else components[0]
            parts.append(share * _relative_irradiance(other.fields[other_step][1:1 + count], component_src.jones))
        irradiance = np.sum(parts, axis=0) if parts else np.zeros(count)
        root_path, root = path, rec
        while root_path.parent_path_id is not None and root_path.parent_path_id in by_path:
            root_path, root = by_path[root_path.parent_path_id]
        source_index = library.evaluator(src.medium)
        n_source = source_index.index(source_index.trace_wavelength(path.wavelength_nm))[0]
        directions = rec.directions[step][1:1 + count].copy()
        opl = None
        if rec.opl_ok[step] and n_source is not None:
            launch = _launch_terms(root.points[0][1:1 + count], root.directions[0][1:1 + count], root.points[0][0], root.directions[0][0],
                                   float(n_source))
            opl = rec.opl[step][1:1 + count] + launch
        ends = [s for s in path.segments if s.end_surface_id == surface]
        medium = ends[min(index, len(ends) - 1)].refractive_index if ends else 1.0
        medium_id = ends[min(index, len(ends) - 1)].medium_id if ends else None
        route_surfaces = tuple(s for s in rec.surfaces[:step] if s is not None and not s.startswith(OBSERVATION_PREFIX))
        cell = None
        if isinstance(recorder, _ImagingRecorder):
            radii = recorder.launch_radii.get(root_path_id(source_id, spectral_index, reference))
            cell = None if radii is None else grid.step * grid.step * radii[0] * radii[1]
        unresolved = any(1 <= ray <= count and overlaps and not arrived[ray - 1]
                         for c in present for ray, (_, overlaps) in members[c][1].diverged_to.items())
        out[key] = FieldRays(
            source_id=path.source_id, wavelength_nm=path.wavelength_nm, path_id=path.path_id, crossing_index=index, crossings=len(steps),
            grid=grid, arrived=arrived, points=points, directions=directions, opl=opl, opl_defined=opl is not None,
            chief_point=rec.points[step][0].copy(), chief_direction=rec.directions[step][0].copy(),
            previous_point=rec.points[step - 1][0].copy() if step > 0 else None, medium_index=float(medium),
            source_jones=np.array(src.jones, dtype=np.complex128), path_power_W=power, irradiance=irradiance,
            component_irradiance=tuple(parts), problem=problem, physical_chief=rec.physical_chief[step],
            route_surfaces=route_surfaces, unresolved_pupil=unresolved, undefined_power=undefined_power,
            scope=_arrived_scope(recorder, used, arrived, grid, source_id, spectral_index) if isinstance(recorder, _ImagingRecorder) else None,
            out_of_range_coatings=tuple(sorted(outside)), launch_cell_mm2=cell, unknown_transmission=unknown_transmission,
            medium_id=medium_id, held=held.get((path.path_id, index), ()))
    if isinstance(recorder, _ImagingRecorder):
        for src in sources:
            _add_extinguished(out, src, recorder, grid)
        for key, rays in out.items():
            def retrace(points: LaunchGrid, key: tuple[str, float] = key, rays: FieldRays = rays) -> FieldRays | None:
                return trace_scene_fields(whole, library, cfg, observation_id, {key[0]}, {key: rays.path_id}, points, rays.crossing_index,
                                          arriving, evidence=evidence).get(key)

            out[key] = replace(rays, retrace=retrace)
    return out


def _add_extinguished(out: dict[tuple[str, float], FieldRays], src: SourceG, recorder: _ImagingRecorder, grid: LaunchGrid) -> None:
    """Lines of ``src`` that do not reach the plane but are followed, in every polarization component, to a surface that
    extinguishes them. They carry no arrival, only the surfaces of those routes."""

    components = range(len(source_components(src)))
    routes: dict[tuple[float, int, str], dict[int, tuple[OpticalPath, tuple[str, ...]]]] = {}
    for path, rec in recorder.finished:
        if path.source_id != src.source_id or path.path_id not in recorder.extinguished or (src.source_id, path.wavelength_nm) in out:
            continue
        second = root_path_id(src.source_id, path.spectral_index, 1)
        component = 1 if path.path_id.startswith(second) else 0
        branch = path.path_id[len(root_path_id(src.source_id, path.spectral_index, component)):]
        surfaces = tuple(s for s in rec.surfaces if s is not None and not s.startswith(OBSERVATION_PREFIX))
        routes.setdefault((path.wavelength_nm, path.spectral_index, branch), {})[component] = (path, surfaces)
    count = grid.offsets.shape[0]
    for (wavelength, _, _), members in sorted(routes.items(), key=lambda item: item[0]):
        if len(members) != len(components):
            continue
        path, surfaces = members[0]
        key = (src.source_id, wavelength)
        earlier = out[key].extinguished_routes if key in out else ()
        out[key] = FieldRays(
            source_id=src.source_id, wavelength_nm=wavelength, path_id=path.path_id, crossing_index=0, crossings=0, grid=grid,
            arrived=np.zeros(count, dtype=bool), points=np.zeros((count, 3)), directions=np.zeros((count, 3)), opl=None, opl_defined=False,
            chief_point=np.array(src.position, dtype=np.float64), chief_direction=np.array(src.direction, dtype=np.float64),
            previous_point=None, medium_index=1.0, source_jones=np.array(src.jones, dtype=np.complex128), path_power_W=0.0,
            irradiance=np.zeros(count), extinguished_routes=(*earlier, surfaces))


def _relative_irradiance(fields: NDArray[np.complex128], launched: tuple[complex, complex]) -> NDArray[np.float64]:
    """|J|^2 of each ray's field over that of the Jones vector it was launched with."""

    jones = np.array(launched, dtype=np.complex128)
    return np.real(np.sum(fields * np.conj(fields), axis=1)) / float(np.real(np.vdot(jones, jones)))


__all__ = ["ChiefRoute", "FieldRays", "LaunchGrid", "PupilRim", "TraceEvidence", "launch_grid", "rim_grid", "trace_fields"]
