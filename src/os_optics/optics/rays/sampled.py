"""The trace of an extended emitter's samples: independent chief-only rays, with the Tracer's physics and a compact record.

A sample (``emitter_samples.py``) is a packet of one ray and no Gaussian beam: it refracts, reflects, splits and is stopped
by the same handlers as every packet (``Tracer._interact``), and a clear aperture takes or passes it whole. ``SampleTracer``
replaces only what a beam needs and a ray does not: the arrival records (one row per crossing instead, ``SampledRows``),
surface hits (one sum per surface), the per-packet ledger entries (one sum per sink), untraced branches and the Gaussian
bounds that come with them.

Composition: samples have no phase relation. Their powers add; nothing here holds or compares a phase.

Budget: a sample takes no part in ``max_paths`` and ``max_trace_steps``, which bound beams and their run files. Its rays are
bounded by the declared ``sample_count`` (``max_emitter_samples`` per line), by ``max_interactions_per_path`` per
ray, and by a ray-step budget of ``max_interactions_per_path`` steps per declared sample over the run, shared by the samples
and their branches (only a partially reflecting surface that sends rays back and forth reaches it). When it is spent the
ray being traced stops, the samples not launched yet are not launched, and their power is booked to the ledger's
``PATH_LIMIT`` with one ``MAX_PATHS`` issue: nothing is dropped from the budget and the estimates stay relative to the
emitted power (``SampledLine.launched`` says how many rays stand behind them).

For each untraced reflection or mirror transmission, the line keeps one enclosing ball and direction cone per surface
and medium (``SampledBranch``). The reach search can then follow them together without retaining one packet per ray.

Model scope: the rays kept as whole paths are a display, so what the validity check (``local/validity.py``) needs of every ray is kept here
in a compact form (``SampledScope``), outside the result: per surface, the range of angles the rays met it at; where rays stopped for want of
data; between which surfaces rays left a medium; each ray's straight segments, which the check clips against the bodies; and for each of these
which planes and surfaces the rays went on to from there, so that an issue marks the light behind it and not the planes the rays crossed on their
way to it.

A ray that meets a diffraction grating goes on in the orders whose power its response gives; the power of the others goes to the
ledger's ``UNMODELLED_RESPONSE``, with no ray: a sampled result is a sum of powers, and a ray of unknown power has none to add.
A ray that loses its known power further on (an order of mixed TE and TM from a table with TE != TM, at a surface whose share depends on it) adds nothing either.

A ray meeting a surface that scatters goes on with the unscattered share; the share it scatters is booked ``SURFACE_SCATTER`` and
not followed (``optics/rays/scatter.py``: one scatter per traced beam).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ...config import NumericalConfig
from ...contracts.optics import OpticalPath
from ...errors import ErrorCode, Status, ValidationIssue, make_issue
from ...math.exact_trig import incidence_deg
from ...math.vectors import correctly_rounded_sum, dot, transverse_basis
from ...scene.model import EmitterG, Scene, SurfaceG
from ..gaussian import initial_state
from ..materials.library import MaterialLibrary
from ..surfaces import Hits
from .decisions import counts_on_active_area
from .emitter_samples import EmitterSamples, global_samples
from .held import index_point
from .hits import HeldData, SurfaceHit
from .path_ids import root_path_id
from .records import SINK_UNTRACED_REFLECTION, SINK_UNTRACED_TRANSMISSION
from .scheduler import TraceScheduler
from .tracer import (
    DETECTED,
    GRATING_ORDERS,
    NOT_ACCEPTED,
    TERMINATION_SINKS,
    SINK_PATH_LIMIT,
    SINK_SOURCE_NOT_TRACED,
    SINK_TERMINATED_OUT_OF_MODEL,
    TRACE_BUDGET,
    PowerFlow,
    SourceInput,
    TraceObserver,
    TakenShares,
    Tracer,
    _Packet,
)

#: Rays of each line kept as whole paths (``ValidationResult.paths``, the ray data): the first ones of the sequence, which
#: are themselves evenly spread over the emitter and its angular law.
DISPLAY_SAMPLES = 32
SAMPLES_NOT_LAUNCHED = "emitter samples not launched (ray-step budget)"
SAMPLE_NOT_GAUSSIAN = "a sampled ray of an extended emitter is not a Gaussian beam"
_PATH_PREFIX = "path:"
_NO_PATH_LIMIT = 2 ** 62
#: The kinds of ``SampledScope.places``.
PLANE, SURFACE = "plane", "surface"
#: Below this length the emitter's x projected off a ray is taken as lying along the ray (its y is used instead).
_BASIS_DEGENERATE = 1e-12


@dataclass
class SampledRows:
    """The crossings of one observation plane by the rays of one source line, as columns (one row per crossing)."""

    sample_index: list[int] = field(default_factory=list)
    u_mm: list[float] = field(default_factory=list)
    v_mm: list[float] = field(default_factory=list)
    direction_u: list[float] = field(default_factory=list)
    direction_v: list[float] = field(default_factory=list)
    direction_n: list[float] = field(default_factory=list)
    # Geometric pupil analyses also retain a crossing with unknown power (None).
    power_W: list[float | None] = field(default_factory=list)
    counted: list[bool] = field(default_factory=list)
    # Additional crossing data retained by an explicit geometric pupil analysis.
    path_ids: list[str] = field(default_factory=list)
    refractive_indices: list[float] = field(default_factory=list)
    held: dict[HeldData, None] = field(default_factory=dict)


@dataclass
class SampledBranch:
    """Rays a surface sends along an untraced branch. Bound their positions and unit directions about the first ray."""

    position: np.ndarray
    direction: np.ndarray
    radius_mm: float = 0.0
    chord: float = 0.0
    power_W: float = 0.0

    def add(self, position: np.ndarray, direction: np.ndarray, power_W: float) -> None:
        self.radius_mm = max(self.radius_mm, math.dist(self.position, position))
        self.chord = max(self.chord, math.dist(self.direction, direction))
        self.power_W += float(power_W)


@dataclass
class SampledLine:
    """One spectral line of one emitter as it was sampled."""

    source_id: str
    owner_id: str
    spectral_index: int
    wavelength_nm: float
    emitted_W: float
    weight_W: float
    sample_count: int
    seed: int
    launched: int = 0
    medium_unknown: bool = False
    # (surface id, kind, medium) -> untraced rays
    branches: dict[tuple[str, str, str], SampledBranch] = field(default_factory=dict)


@dataclass
class SampledScope:
    """What the model-scope check reads of every ray, kept rays or not. ``meets``: (surface id, source id, spectral index, end event, index of the
    medium the light arrives from, uses independent negative response) -> [smallest angle of incidence, largest, rays]
    (``None`` angles: an event that states none). ``stops``: (surface
    id, source id, spectral index, termination, uses independent negative response). ``held`` has the same key with the held data code in place of
    termination. ``exits``: (surface entered by,
    surface the medium ends on or ``None``, source id, spectral index,
    medium) -> rays. ``segments``: (source id, spectral index, medium) -> the straight segments as a flat list of ``x0, y0, z0, x1, y1, z1``.

    Where the rays went on to: ``places`` gives every plane whose active area they crossed (``("plane", observation id)``: its numbers rest on these
    rays, not on those that cross its extension) and surface (``("surface", surface id)``) they came to a
    bit, and the sets are sums of these bits: ``met_behind`` by (surface id, source id, spectral index, uses independent
    negative response), ``exit_behind`` by the key of ``exits`` (from the start of the run),
    ``segment_behind`` by the key of ``segments``, one set per segment. Rays an analysis reads for itself (``results/own_rays.py``) have none."""

    meets: dict[tuple[str, str, int, str, float, bool], list] = field(default_factory=dict)
    held: set[tuple[str, str, int, str, bool]] = field(default_factory=set)
    stops: set[tuple[str, str, int, str, bool]] = field(default_factory=set)
    exits: dict[tuple[str | None, str | None, str, int, str], int] = field(default_factory=dict)
    segments: dict[tuple[str, int, str], list[float]] = field(default_factory=dict)
    places: dict[tuple[str, str], int] = field(default_factory=dict)
    met_behind: dict[tuple[str, str, int, bool], int] = field(default_factory=dict)
    exit_behind: dict[tuple[str | None, str | None, str, int, str], int] = field(default_factory=dict)
    segment_behind: dict[tuple[str, int, str], list[int]] = field(default_factory=dict)

    def behind(self, reached: int) -> tuple[set[str], set[str]]:
        """The observation ids and the surface ids of one set."""

        planes, surfaces = set(), set()
        for (kind, name), bit in self.places.items():
            if reached & bit:
                (planes if kind == PLANE else surfaces).add(name)
        return planes, surfaces


@dataclass
class SampledTrace:
    """The sampled light of a run. ``rows``: (observation id, source id, spectral index) -> its crossings; ``hit_W``:
    (surface id, source id, spectral index) -> the power the rays brought to that physical surface."""

    lines: list[SampledLine] = field(default_factory=list)
    rows: dict[tuple[str, str, int], SampledRows] = field(default_factory=dict)
    hit_W: dict[tuple[str, str, int], float] = field(default_factory=dict)
    hit_scope: dict[tuple[str, str, int], set[str]] = field(default_factory=dict)
    # the path id of the one surface hit each (surface, line) keeps
    hit_paths: set[str] = field(default_factory=set)
    scope: SampledScope = field(default_factory=SampledScope)
    ray_steps: int = 0
    step_budget: int = 0
    budget_reached: bool = False
    # Optional sample history. Like scope, it is separate from the result and its hashes.
    history: dict[str, Any] | None = None


def field_bases(directions: np.ndarray, e1: np.ndarray, e2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The transverse basis of a coherent field's rays: the emitter's x projected off each ray (its y where x lies along the
    ray) and ``d x e1``, so the field's Jones vector keeps its meaning in the emitter frame for rays tilted from its +z."""
    first = e1[None, :] - dot(directions, e1)[:, None] * directions
    norm = np.sqrt(dot(first, first))
    fallback = e2[None, :] - dot(directions, e2)[:, None] * directions
    first = np.where((norm > _BASIS_DEGENERATE)[:, None], first, fallback)
    first = first / np.sqrt(dot(first, first))[:, None]
    return first, np.cross(directions, first)


class _NoEvents(list):
    """The trace's event list of a sampled run: each ray's events are not kept (the line's sums go into the trace hash)."""

    def append(self, _item: object) -> None:
        return None


class SampleTracer(Tracer):
    """Traces the samples of ``scene.emitters`` (module docstring). One instance serves one run."""

    #: a ray's own scatter at a scattering surface is booked (``SURFACE_SCATTER``) and not followed
    _follows_scatter = False
    #: an incoherent sampled ray carries no beam to convert: it passes a crystal that generates a second harmonic as a linear
    #: crystal (``SecondHarmonic.generate`` is for Gaussian beams)
    _converts_harmonics = False
    # Only the history recorder listens here. The observer reads the row just appended, including its actual
    # footprint and cone decisions, before the packet records this observation in its lineage.
    _crossing_observer: Callable[[_Packet, SurfaceG, SampledRows, bool, bool | None], None] | None = None

    def __init__(self, scene: Scene, library: MaterialLibrary, cfg: NumericalConfig, *, recorder: TraceObserver | None = None,
                 quad_rule=None) -> None:
        # Gather directions even for weak branches. Their sum, over all the rays, can be significant.
        super().__init__(scene, library, cfg, include_pupil=False, recorder=None, quad_rule=quad_rule, keep_faint=True)
        self._display_recorder = recorder
        self.sampled = SampledTrace()
        declared = sum(e.sample_count * len(e.spectrum) for e in scene.emitters)
        self.sampled.step_budget = declared * cfg.max_interactions_per_path
        self.schedule = TraceScheduler(_NO_PATH_LIMIT, self.sampled.step_budget, cfg.max_interactions_per_path, self.order_quantum_W)
        self.out.trace_events = _NoEvents()
        self._line: SampledLine | None = None
        self._sample_index = 0
        self._keep = False
        self._geometric_pupil = False
        self._seen: dict[tuple[str, str | None, str | None], int] = {}
        # A child can finish during its parent's interaction, before the parent records its end event.
        self._meeting: tuple[str, float, bool, str] | None = None  # surface, incident index, negative response, path id
        self._entered: dict[str, str | None] = {}  # path id -> the surface its current run through a medium began on
        # path id -> what the ray has done so far, as the entries of ``SampledScope``'s sets (container, key) its next place is added to
        self._done: dict[str, list[tuple[dict | list, object]]] = {}
        self._run_reached: dict[str, int] = {}  # path id -> the planes crossed in its current run through a medium
        self._flows: dict[tuple[str, str, int, float, str | None, str | None, str], float] = {}
        self.pupil_cells.unit_offsets[(0, 0)] = np.zeros((0, 2))  # (a ray has no pupil rings)

    # ------------------------------------------------------------------------------------------------- the run
    def run_samples(self, *, pupil_samples: EmitterSamples | None = None) -> SampledTrace:
        """Trace normal emitter samples or the supplied geometric pupil rays of a single analysis emitter.

        A system pupil supplies each launch point, direction and polarization, and retains every requested path.
        """
        self._geometric_pupil = pupil_samples is not None
        if self._geometric_pupil and len(self.scene.emitters) != 1:
            raise ValueError("explicit pupil samples belong to one emitter")
        cfg = self.cfg
        for emitter in self.scene.emitters:
            coherent = emitter.pattern is not None and emitter.pattern.coherent
            samples = pupil_samples
            if samples is None and not coherent:
                samples = global_samples(emitter)
            for j, (wavelength_nm, weight) in enumerate(emitter.spectrum):
                power = emitter.power_W * weight
                self.out.inputs.append(SourceInput(emitter.source_id, emitter.owner_id, j, wavelength_nm, power))
                line = SampledLine(emitter.source_id, emitter.owner_id, j, wavelength_nm, power, power / emitter.sample_count,
                                   emitter.sample_count, emitter.seed)
                self.sampled.lines.append(line)
                self._line = line
                state = self._sample_state(emitter, wavelength_nm)
                if state is None:
                    line.medium_unknown = True
                    self.out.power_flows.append(PowerFlow(SINK_SOURCE_NOT_TRACED, power, emitter.source_id, j, wavelength_nm,
                                                          None, None, emitter.owner_id, "source"))
                    continue
                gstate, n = state
                if coherent:  # (one line: its rays follow the field's wavevector in this medium)
                    samples = global_samples(emitter, n)
                if coherent or pupil_samples is not None:
                    bases = field_bases(samples.directions, emitter.e1, emitter.e2)
                else:
                    bases = transverse_basis(samples.directions, cfg.zero_vector_tol)
                for k in range(emitter.sample_count):
                    if self.schedule.steps >= self.sampled.step_budget:
                        self.sampled.budget_reached = True
                        self._book(SINK_PATH_LIMIT, line.weight_W * (emitter.sample_count - k), emitter.source_id, j, wavelength_nm,
                                   None, emitter.owner_id, SAMPLES_NOT_LAUNCHED)
                        break
                    line.launched = k + 1
                    self._sample_index = k
                    self._keep = pupil_samples is not None or k < DISPLAY_SAMPLES
                    self.recorder = self._display_recorder if self._keep else None
                    pk = self._packet(emitter, j, k, wavelength_nm, line.weight_W, gstate, n, samples, bases)
                    if self.recorder is not None:
                        self.recorder.packet_started(pk, None)
                    self._enqueue(pk)
                    self._drain()
        self.recorder = None
        self.sampled.ray_steps = self.schedule.steps
        self._close()
        return self.sampled

    def _sample_state(self, emitter: EmitterG, wavelength_nm: float):
        """The invalid Gaussian state every ray of a line carries and the medium's index (``None``: no medium data there, or a
        sampled field whose rays the model does not take, ``PatternG.out_of_scope``: the line is not traced, with the issue)."""
        if emitter.pattern is not None and emitter.pattern.out_of_scope is not None:
            self._issue(emitter.pattern.out_of_scope)
            return None
        evaluator = self.library.evaluator(emitter.medium)
        n, issue = evaluator.index(evaluator.trace_wavelength(wavelength_nm), location=f"source:{emitter.source_id}")
        if issue is not None or n is None:
            if issue is not None:
                self._issue(issue)
            return None
        state = initial_state(wavelength_nm=wavelength_nm, n=n, w0x=1.0, w0y=1.0, z_waist=0.0, m2x=1.0, m2y=1.0, bx=emitter.e1,
                              by=emitter.e2, cfg=self.cfg)
        return state.invalidated(ErrorCode.OUT_OF_MODEL_SCOPE, SAMPLE_NOT_GAUSSIAN), n

    def _packet(self, emitter: EmitterG, j: int, k: int, wavelength_nm: float, weight_W: float, gstate, n: float, samples,
                bases) -> _Packet:
        d = samples.directions[k:k + 1]
        e1, e2 = bases[0][k:k + 1].copy(), bases[1][k:k + 1].copy()
        if samples.jones is not None:
            jones = samples.jones[k:k + 1].copy()
        else:
            jones = np.array([[0.0 + 0.0j, 1.0 + 0.0j]]) if samples.second_state[k] else np.array([[1.0 + 0.0j, 0.0 + 0.0j]])
        opl = np.zeros(1) if samples.opl is None else samples.opl[k:k + 1].copy()
        pk = _Packet(
            path_id=f"{root_path_id(emitter.source_id, j, emitter.polarization_component)}.{k}", src=emitter, spectral_index=j,  # type: ignore[arg-type]
            wavelength_nm=wavelength_nm, power0_W=weight_W, medium=emitter.medium, n=n, o=samples.points[k:k + 1].copy(), d=d.copy(),
            e1=e1, e2=e2, jones=jones, alive=np.ones(1, dtype=bool), opl=opl, length=np.zeros(1), gstate=gstate, lineage=[],
        )
        index_point(pk, self.library.evaluator(emitter.medium), emitter.source_id, self._issue, source=True)
        return pk

    def _close(self) -> None:
        """Turn the sums into the run's ledger entries, surface hits and its one budget issue."""
        self.crystal.report()
        for (kind, source_id, j, wavelength_nm, surface_id, owner_id, detail), power in self._flows.items():
            self.out.power_flows.append(PowerFlow(kind, power, source_id, j, wavelength_nm, None, surface_id, owner_id, detail))
        if not self.sampled.budget_reached and not self.schedule.exhausted:
            return
        self.sampled.budget_reached = True
        untraced_W = correctly_rounded_sum(f.power_W for f in self.out.power_flows if f.kind == SINK_PATH_LIMIT)
        launched_W = correctly_rounded_sum(i.power_W for i in self.out.inputs)
        fraction = untraced_W / launched_W if launched_W > 0.0 else 0.0
        self.out.issues.append(make_issue(
            ErrorCode.MAX_PATHS, Status.WARNING,
            f"The sampled rays reached their limit of {self.sampled.step_budget} steps and left {untraced_W:.4g} W untraced.",
            budget=["max_interactions_per_path"], untraced_power_W=untraced_W, step_budget=self.sampled.step_budget,
            max_interactions_per_path=self.cfg.max_interactions_per_path,
            untraced_power_fraction=fraction, phase="primary", affected_source_ids=sorted({i.source_id for i in self.out.inputs}),
            suggested_action="Raise max_interactions_per_path to increase the sample step budget."))

    # --------------------------------------------------------------------------------- what a ray records instead
    def _issue(self, issue: ValidationIssue) -> None:
        """One issue per code and place, with how many rays met it (a per-ray location names the source's rays together)."""
        location = None if issue.location is None or issue.location.startswith(_PATH_PREFIX) else issue.location
        side = issue.numerical_context.get("mirror_incidence_side")
        key = (issue.code.value, location, side)
        seen = self._seen.get(key, 0)
        self._seen[key] = seen + 1
        if seen == 0:
            self.out.issues.append(issue.model_copy(update={"location": location}))
            return
        for i, kept in enumerate(self.out.issues):
            if kept.code is issue.code and kept.location == location and kept.numerical_context.get("mirror_incidence_side") == side:
                context = {**kept.numerical_context, "sampled_ray_events": seen + 1}
                self.out.issues[i] = kept.model_copy(update={"numerical_context": context})
                return

    def _book(self, kind: str, power_W: float, source_id: str, j: int, wavelength_nm: float, surface_id: str | None,
              owner_id: str | None, detail: str) -> None:
        key = (kind, source_id, j, wavelength_nm, surface_id, owner_id, detail)
        self._flows[key] = self._flows.get(key, 0.0) + float(power_W)

    def _flow(self, pk: _Packet, kind: str, power_W: float, surface: SurfaceG | None, detail: str) -> None:
        if pk.power_bound_W is not None:
            return
        for kind, power_W in self._bulk_split(pk, kind, power_W):
            self._book(kind, power_W, pk.src.source_id, pk.spectral_index, pk.wavelength_nm,
                       None if surface is None else surface.surface_id, None if surface is None else surface.owner_id, detail)

    def _finish(self, pk: _Packet, termination: str, surface_id: str | None) -> None:
        self._entered.pop(pk.path_id, None)
        self._done.pop(pk.path_id, None)
        self._run_reached.pop(pk.path_id, None)
        if surface_id is not None:
            negative = self._meeting is not None and self._meeting[2]
            self.sampled.scope.stops.add((surface_id, pk.src.source_id, pk.spectral_index, termination, negative))
        if self._meeting is not None and self._meeting[3] == pk.path_id:
            self._meeting = None
        surface = None if surface_id is None else self._surface_by_id.get(surface_id)
        if termination != GRATING_ORDERS:  # (a grating's handler booked all of it)
            self._flow(pk, TERMINATION_SINKS.get(termination, SINK_TERMINATED_OUT_OF_MODEL), pk.chief_power(), surface, termination)
        if termination == TRACE_BUDGET:
            self.sampled.budget_reached = True
        if not self._keep:
            return
        self.out.paths.append(OpticalPath(
            path_id=pk.path_id, source_id=pk.src.source_id, spectral_index=pk.spectral_index, wavelength_nm=pk.wavelength_nm,
            parent_path_id=pk.parent_path_id, branch_surface_id=pk.branch_surface_id, branch_kind=pk.branch_kind,
            lineage=tuple(pk.lineage), segments=tuple(pk.segments), termination=termination, termination_surface_id=surface_id,
            final_power_W=None if pk.power_bound_W is not None else pk.chief_power(), geometric_path_length_mm=float(pk.length[0]),
            optical_path_length_mm=None if pk.opl_undefined else float(pk.opl[0])))
        if self.recorder is not None:
            self.recorder.path_finished(pk, self.out.paths[-1])

    def _enqueue(self, pk: _Packet) -> None:
        """A branch goes on from what the ray it left has done up to here."""
        if pk.parent_path_id is not None:
            self._done[pk.path_id] = list(self._done.get(pk.parent_path_id, ()))
        super()._enqueue(pk)

    def _came_to(self, pk: _Packet, kind: str, name: str) -> None:
        """The ray is at this plane or surface: it lies behind everything the ray has done."""
        places = self.sampled.scope.places
        bit = places.get((kind, name))
        if bit is None:
            bit = places[(kind, name)] = 1 << len(places)
        for sets, key in self._done.get(pk.path_id, ()):
            sets[key] |= bit  # type: ignore[index]
        if kind == PLANE:
            self._run_reached[pk.path_id] = self._run_reached.get(pk.path_id, 0) | bit

    def _did(self, pk: _Packet, sets: dict, key: tuple) -> None:
        sets.setdefault(key, 0)
        self._done.setdefault(pk.path_id, []).append((sets, key))

    def _interact(self, pk: _Packet, surf: SurfaceG, h: Hits) -> str | None:
        negative = surf.interaction.negative_response is not None and float(dot(pk.d[0], h.normal[0])) >= 0.0
        self._meeting = (surf.surface_id, pk.n, negative, pk.path_id)
        if surf.interaction.kind != "observe":
            self._came_to(pk, SURFACE, surf.surface_id)
            self._did(pk, self.sampled.scope.met_behind, (surf.surface_id, pk.src.source_id, pk.spectral_index, negative))
        termination = super()._interact(pk, surf, h)
        for hold in pk.held:
            self.sampled.scope.held.add((hold.surface_id, pk.src.source_id, pk.spectral_index, hold.code,
                                         hold.mirror_incidence_side == "negative"))
        if termination is None:  # otherwise _finish needs the side that stopped this ray
            self._meeting = None
        return termination

    def _end_event(self, pk: _Packet, event: str, aoi_deg: float | None = None) -> None:
        super()._end_event(pk, event, aoi_deg)
        if self._meeting is None:
            return
        key = (self._meeting[0], pk.src.source_id, pk.spectral_index, event, self._meeting[1], self._meeting[2])
        met = self.sampled.scope.meets.get(key)
        if met is None:
            self.sampled.scope.meets[key] = [aoi_deg, aoi_deg, 1]
            return
        met[2] += 1
        if aoi_deg is not None:
            met[0] = aoi_deg if met[0] is None else min(met[0], aoi_deg)
            met[1] = aoi_deg if met[1] is None else max(met[1], aoi_deg)

    def _note_segment(self, pk: _Packet, start, end, length, surf) -> None:
        """What the model-scope check needs of this segment (``SampledScope``): its ends, and the medium's run from surface to surface."""
        scope, source_id, j = self.sampled.scope, pk.src.source_id, pk.spectral_index
        if end is not None and length:
            begin = pk.o[0] if start is None else start
            scope.segments.setdefault((source_id, j, pk.medium), []).extend(
                (float(begin[0]), float(begin[1]), float(begin[2]), float(end[0]), float(end[1]), float(end[2])))
            behind = scope.segment_behind.setdefault((source_id, j, pk.medium), [])
            behind.append(0)
            self._done.setdefault(pk.path_id, []).append((behind, len(behind) - 1))
        if surf is not None and surf.interaction.kind == "observe":
            return
        surface_id = None if surf is None else surf.surface_id
        key = (self._entered.get(pk.path_id, pk.branch_surface_id), surface_id, source_id, j, pk.medium)
        scope.exits[key] = scope.exits.get(key, 0) + 1
        self._did(pk, scope.exit_behind, key)
        scope.exit_behind[key] |= self._run_reached.pop(pk.path_id, 0)  # (where in the run a ray left the element is not known)
        self._entered[pk.path_id] = surface_id

    def _segment(self, pk: _Packet, start, end, length, surf, *, power_start=None, w_start=None, w_end=None) -> None:
        self._note_segment(pk, start, end, length, surf)
        if self._keep:
            super()._segment(pk, start, end, length, surf, power_start=power_start, w_start=w_start, w_end=w_end)

    def _record_hit(self, pk: _Packet, surf: SurfaceG, h: Hits, p_in: float) -> None:
        """One ``SurfaceHit`` per surface and line, the first ray's, whose power becomes the sum over the rays
        (``validation/sampled_light.combine_surface_hits``): the exposure reads a power without a beam radius."""
        key = (surf.surface_id, pk.src.source_id, pk.spectral_index)
        if pk.held:
            self.sampled.hit_scope.setdefault(key, set()).update(item.surface_id for item in pk.held)
        if key not in self.sampled.hit_W:
            self.sampled.hit_paths.add(pk.path_id)
            super()._record_hit(pk, surf, h, p_in)
        self.sampled.hit_W[key] = self.sampled.hit_W.get(key, 0.0) + p_in

    def _do_observe(self, pk: _Packet, surf: SurfaceG, h: Hits, inter) -> str | None:
        cos_i = abs(float(dot(pk.d[0], surf.normal)))
        on_area, _fraction = counts_on_active_area(pk.gstate, surf, h, cos_i, self.cfg, self.quad_rule)
        if on_area:  # (light of unknown power reaches the plane too, though no row states it)
            self._came_to(pk, PLANE, inter.observation_id or "")
        if pk.power_bound_W is not None and not self._geometric_pupil:
            if inter.absorbing and on_area:
                pk.alive[:] = False
                return DETECTED
            return None
        if inter.observation_medium is not None and inter.observation_medium != pk.medium:
            self._issue(make_issue(ErrorCode.MEDIUM_MISMATCH, Status.WARNING,
                                   "the beam medium at the observation plane differs from the declared plane medium",
                                   location=f"observation:{inter.observation_id}", path_ids=[pk.path_id], tracked_medium=pk.medium,
                                   declared_medium=inter.observation_medium))
        half = inter.acceptance_half_angle_deg
        accepted = None if half is None else float(incidence_deg(cos_i, pk.d[0], surf.normal)) <= half
        key = (inter.observation_id or "", pk.src.source_id, pk.spectral_index)
        rows = self.sampled.rows.get(key)
        if rows is None:
            rows = self.sampled.rows[key] = SampledRows()
        d = pk.d[0]
        if on_area and pk.held:
            rows.held.update(dict.fromkeys(pk.held))
        rows.sample_index.append(self._sample_index)
        rows.u_mm.append(float(h.u[0]))
        rows.v_mm.append(float(h.v[0]))
        rows.direction_u.append(float(dot(d, surf.u_axis)))
        rows.direction_v.append(float(dot(d, surf.v_axis)))
        rows.direction_n.append(float(dot(d, surf.normal)))
        rows.power_W.append(pk.chief_power() if pk.power_bound_W is None else None)
        rows.counted.append(on_area and accepted is not False)
        if self._crossing_observer is not None:
            self._crossing_observer(pk, surf, rows, on_area, accepted)
        if self._geometric_pupil:
            rows.path_ids.append(pk.path_id)
            rows.refractive_indices.append(pk.n)
        pk.lineage.append(f"{surf.surface_id}:observe")
        self._end_event(pk, "observed")
        if inter.absorbing and on_area:
            pk.alive[:] = False
            return DETECTED if accepted is not False else NOT_ACCEPTED
        return None

    # ------------------------------------------------------------------------- what a beam needs and a ray does not
    def _geometry_orders(self) -> bool:
        return False

    def _branch(self, pk: _Packet, kind: str, surf: SurfaceG, direction, gstate, power_W: float, **_kwargs) -> None:
        if self._line is None or pk.power_bound_W is not None or power_W <= 0.0 or self._geometric_pupil:
            return
        if kind not in (SINK_UNTRACED_REFLECTION, SINK_UNTRACED_TRANSMISSION):
            return
        key = (surf.surface_id, kind, pk.medium)
        branch = self._line.branches.get(key)
        if branch is None:
            branch = self._line.branches[key] = SampledBranch(pk.o[0].copy(), direction.copy())
        branch.add(pk.o[0], direction, power_W)

    def _leave_out(self, pk: _Packet, power_W: float) -> None:
        return None

    def _clipped_branch(self, *_args, **_kwargs) -> None:
        return None

    def _report_clip(self, *_args, **_kwargs) -> None:
        return None

    def _report_gaussian_state(self, *_args, **_kwargs) -> None:
        return None

    def _leg_end(self, *_args, **_kwargs) -> None:
        return None

    def _taken_before(self, *_args, **_kwargs) -> TakenShares:
        return TakenShares((), ())

    def _close_segment(self, *_args, **_kwargs) -> None:
        return None

    def _advance_group(self, pk: _Packet, step: float) -> None:
        return None


__all__ = ["DISPLAY_SAMPLES", "SampleTracer", "SampledLine", "SampledRows", "SampledScope", "SampledTrace"]
