"""Non-sequential 3D tracer: chief ray + deterministic pupil samples, Gaussian q, Jones, OPL, branching.

Each *packet* is a bundle of rays sharing one source, one wavelength, one lineage and one medium; ray 0 is the chief
ray. A packet travels in straight legs from one physical surface to the next. Every step takes the chief ray to its next
crossing: a physical surface, which every live ray then reaches from where the leg began (pupil rays whose first surface
that stops or turns them -- a physical surface or an absorbing plane -- is another one, or none, are retired as
``DIVERGED``: marginal stray light is not followed, the packet's power and Gaussian state stay those of the chief's
path), or observation planes alone. Observation planes are virtual: each samples every live ray that crosses it before
the surface that would stop or turn that ray, where that ray crosses it, and none moves, turns, retires or counts a ray
-- the chief ray too stays where the leg began (``_Packet.leg_t``), so adding a transparent plane changes no other plane's,
target's or exposure's result (it is one more trace step, and an escaping path's length ends at the chief ray's last
event), and planes through one point, coplanar or tilted, sample the beam independently of each other and of their declaration
order. An absorbing plane that counts the beam ends the path. At the end of each leg, every observation plane part of the
beam reaches on the leg while the chief ray does not cross it is recorded (``TraceOutput.partial_crossings``) with a
bound of the power that part carries (the Gaussian beam's share, ``decisions.leg_share``): ``validation/untraced.py`` counts
it as light that may reach the plane instead of reading a known zero, and an absorbing such plane puts the beam's power out
of model scope from there on (``power_scope``). Splitting elements create child packets. Which queued packet is traced next, and whether the trace
budget (``max_paths``, ``max_trace_steps``, ``max_interactions_per_path``) still allows a launch, a branch or a step, is
decided by the ``TraceScheduler`` (``scheduler.py``); the tracer books the power the budget leaves untraced. Which
surfaces a crossing holds, what part of the beam crosses a plane its chief ray does not, which surfaces take part of
the beam before a plane, and what a plane reads of a crossing are decided by pure functions over explicit inputs
(``decisions.py``); the tracer applies what they return. Each step reads every surface's ray parameters (``times``); a sag
surface whose lower bound (``geometry.sag_entry_times``) puts it beyond every live ray's nearest physical surface is left
uncomputed for the step, which changes no result (``Tracer._cull_far_surfaces``, ``_trace``).

A diffraction grating (``optics/surfaces/grating.py``) ends the packet that meets it and starts one branch per order it
follows. Where its response does not give an order's power, the incident power goes to ``UNMODELLED_RESPONSE`` once and the
branch carries no power at all (``_Packet.power_bound_W``: its Jones vector is zero, nothing it does is booked and no power
floor ends it): its rays are geometry -- positions, directions, Gaussian beam -- and every observation plane reads it
with its power not known and bounded, never as a zero. Such a branch follows every branch of its own unconditionally, so
geometric results behind a beam splitter stay available too.

An optional ``recorder`` (``TraceObserver``) is told about each step of each packet so it can copy the per-ray state the
tracer produced (``validation/ray_paths.py`` builds the pupil / chief ray paths from it), including which surface each
retired ``DIVERGED`` ray would have reached instead. It is observation only: the tracer never reads anything back from
it, and with ``recorder=None`` every call site is skipped.

Ray layout of a packet: index 0 is the chief ray, ``1 .. n_pupil`` the pupil samples and, when pupil sampling is on, the
last ``DIFFERENTIAL_RAY_COUNT`` rays are *differential* rays: copies of the chief ray displaced by ``+-dx``, ``+-dy`` at the
source plane (along the source frame x / y) and tilted by ``+-da``, ``+-db`` (toward the source x / y), with
``dx = first_order_position_step_mm`` and ``da = first_order_angle_step_rad``. They are traced exactly like every other
ray and give, by central differences at each observation crossing, the first-order ray-transfer matrix from the source
plane to that plane (``ArrivalRecord.transfer``). They never count as pupil samples.

Power ledger: every place where traced power leaves the modelled beams is recorded as a ``PowerFlow`` (``SINK_*`` kinds:
detected, absorbed, escaped, clipped, truncated at an aperture, a reflection or transmission the trace does not follow,
coating / bulk / polarizer / element losses, and the out-of-model terminations), together with every source's input
power (``TraceOutput.inputs``). ``validation/power.py`` turns them into the public ``PowerBudget``. Light that leaves the
traced beams by a model approximation but goes on physically (an untraced reflection or coating transmission, the part of
a clipped beam inside the opening, light beyond an element's support) is also recorded where it starts
(``TraceOutput.untraced_branches``): ``validation/untraced.py`` decides from it whether a plane no traced beam reaches is
dark. It is never traced on or added to a result.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .held import index_point
from ...config import NumericalConfig
from ...contracts.optics import OpticalPath, RaySegment
from ...errors import ErrorCode, Status, ValidationIssue, make_issue
from ...math.exact_linalg import Array, CArray
from ...math.exact_trig import incidence_deg
from ...math.vectors import correctly_rounded_sum, dot, normalize, parallel_transport_basis
from ...run_control import checkpoint
from ...scene.enclosed import element_around, encloses
from ...scene.model import InteractionG, Scene, SourceG, SurfaceG, line_coherence_length_mm
from ...units import NM_TO_MM
from .. import apertures
from ..gaussian import (
    GState,
    gauss_legendre_rule,
    initial_state,
)
from ..materials.coatings import CoatingCoefficients, CoatingEvaluator
from ..materials.library import MaterialLibrary
from ..nonlinear import shg
from ..polarization import uniaxial
from ..polarization.partial import source_components
from ..polarization.uniaxial import Crystal
from ..surfaces import Hits, PlaneBatch, RimBatch, SphereBatch, intersect, intersect_candidate
from ..surfaces.geometry import sag_entry_times
from .computation import path_lengths_after
from .decisions import PartialCrossing, SceneIndex, crossing_group, widest
from .envelope import PARALLEL_PLATE_TOL, Spread, add_spread, plate_spread
from .footprint import bounds, clipping, obstruction
from .footprint.beside import LightBeside
from .footprint.bounds import FootprintBounds, _max_radius
from .footprint.clipping import GEOMETRIC_DIFFRACTION_RATIO, ApertureClipping
from .footprint.obstruction import Obstruction
from .footprint.pupil_cells import PupilCells
from .hits import HeldData, SurfaceHit
from .interactions import crystal as crystal_optics
from .interactions import interfaces
from .interactions.crystal import CrystalInteractions
from .interactions.grating import GratingInteractions
from .interactions.interfaces import Interfaces
from .interactions.modulator import (
    LATTICE_DIFFRACTION_WHY as LATTICE_DIFFRACTION_WHY,
    PATTERN_DIFFRACTION_WHY as PATTERN_DIFFRACTION_WHY,
    ModulatorInteractions,
)
from .interactions.second_harmonic import SecondHarmonic
from .interactions.thin_elements import ThinElements
from .interactions.transmission import Transmission
from .observations import Observations
from .operations import PacketOperations, TraceAccounting
from .packet import DIFFERENTIAL_RAY_COUNT, _CrystalLeg
from .packet import _Packet as _Packet
from .path_ids import child_path_id, root_path_id
from .propagation import straight
from .propagation.grin import GradientPropagation
from .propagation.straight import StraightPropagation
from .pupil import point_pupil, pupil_offsets
from .records import (
    BLOCKED_BACK as BLOCKED_BACK,
)
from .records import (
    CLIPPED,
    LEFT_THROUGH_SIDE,
    MAX_INTERACTIONS,
    SINK_BULK_ABSORPTION,
    SQRT_TWO,
    TRUNCATED_NOT_FOLLOWED,
    StoppedLight,
)
from .records import (
    DETECTED as DETECTED,
)
from .records import (
    ESCAPED as ESCAPED,
)
from .records import (
    GRATING_ORDERS as GRATING_ORDERS,
)
from .records import (
    INTERACTION_LOSS_SINKS as INTERACTION_LOSS_SINKS,
)
from .records import (
    MODULATOR_BEAMS as MODULATOR_BEAMS,
    MODULATOR_BEAM_NOT_FOLLOWED as MODULATOR_BEAM_NOT_FOLLOWED,
    MODULATOR_DIFFRACTION_IN_ANALYSIS as MODULATOR_DIFFRACTION_IN_ANALYSIS,
    MODULATOR_PATTERN_NOT_SUPPLIED as MODULATOR_PATTERN_NOT_SUPPLIED,
    MODULATOR_POLARIZATION_COUPLED as MODULATOR_POLARIZATION_COUPLED,
    MODULATOR_POWER_BOUNDED as MODULATOR_POWER_BOUNDED,
    MODULATOR_SUBPIXEL_FIELD as MODULATOR_SUBPIXEL_FIELD,
)
from .records import (
    NOT_ACCEPTED as NOT_ACCEPTED,
)
from .records import (
    OBSERVATION_PREFIX as OBSERVATION_PREFIX,
)
from .records import (
    REFLECTION_EVENTS as REFLECTION_EVENTS,
)
from .records import (
    SINK_APERTURE_TRUNCATION as SINK_APERTURE_TRUNCATION,
)
from .records import (
    SINK_BELOW_POWER_FLOOR as SINK_BELOW_POWER_FLOOR,
)
from .records import (
    SINK_BULK_LOSS_UNKNOWN as SINK_BULK_LOSS_UNKNOWN,
)
from .records import (
    SINK_CLIPPED as SINK_CLIPPED,
)
from .records import (
    SINK_DETECTED as SINK_DETECTED,
)
from .records import (
    SINK_ESCAPED as SINK_ESCAPED,
)
from .records import (
    SINK_INTERACTION_LIMIT as SINK_INTERACTION_LIMIT,
)
from .records import (
    SINK_KINDS as SINK_KINDS,
)
from .records import (
    SINK_PATH_LIMIT as SINK_PATH_LIMIT,
)
from .records import (
    SINK_SOURCE_NOT_TRACED as SINK_SOURCE_NOT_TRACED,
)
from .records import (
    SINK_TERMINATED_OUT_OF_MODEL as SINK_TERMINATED_OUT_OF_MODEL,
)
from .records import (
    SINK_UNMODELLED_RESPONSE as SINK_UNMODELLED_RESPONSE,
)
from .records import (
    SINK_UNTRACED_DIFFRACTION_ORDERS as SINK_UNTRACED_DIFFRACTION_ORDERS,
)
from .records import (
    SINK_UNTRACED_REFLECTION as SINK_UNTRACED_REFLECTION,
)
from .records import (
    SINK_UNTRACED_TRANSMISSION as SINK_UNTRACED_TRANSMISSION,
)
from .records import (
    TERMINATION_SINKS as TERMINATION_SINKS,
)
from .records import (
    TRACE_BUDGET as TRACE_BUDGET,
)
from .records import (
    UNKNOWN_FATE_SINKS as UNKNOWN_FATE_SINKS,
)
from .records import (
    ZERO_POWER as ZERO_POWER,
)
from .records import (
    ArrivalRecord as ArrivalRecord,
)
from .records import (
    PowerFlow as PowerFlow,
)
from .records import (
    ProbeOutcome as ProbeOutcome,
)
from .records import (
    SourceInput as SourceInput,
)
from .records import (
    TakenShares as TakenShares,
)
from .records import (
    TraceObserver as TraceObserver,
)
from .records import (
    TraceOutput as TraceOutput,
)
from .records import (
    TurnedShare as TurnedShare,
)
from .records import (
    UntracedBranch as UntracedBranch,
)
from .scatter import (
    SINK_BULK_SCATTER as SINK_BULK_SCATTER,
)
from .scatter import (
    SINK_SURFACE_SCATTER as SINK_SURFACE_SCATTER,
)
from .scatter import (
    bulk_shares,
)
from .scheduler import BRANCH_NOT_TRACED, LINE_NOT_TRACED, TraceScheduler, order_power, order_quantum


#: The budget stops whose beam ``Tracer._stopped`` records: the interaction limit, a path the step budget stopped, a queued branch
#: the step budget left untraced.
_STOPS = frozenset({MAX_INTERACTIONS, TRACE_BUDGET, BRANCH_NOT_TRACED})

class Tracer:
    #: Whether the scattered light of a scattering surface is recorded to be traced as rays (``ScatterOrigin``): for the
    #: beams of a run; a probe's and a sampled ray's scatter is booked and not followed
    _follows_scatter = True
    #: ``_leg_end`` skips an observation plane no live pupil ray reaches first and whose Gaussian share is certainly at or
    #: below the line's negligible level (``decisions.beyond_reach``); False checks every plane in full (the same results, slower)
    _prefilter_leg_ends = True
    #: ``_trace`` leaves a sag surface's row of a step's ray parameters ``inf`` when, for every live ray, a lower bound of its
    #: parameter there (``geometry.sag_entry_times``) lies more than ``ray_min_advance_mm`` beyond the ray's nearest exactly
    #: computed physical surface: no ray meets it first (``_other_times``), and the crossing reuses the hits it computed
    #: (``Obstruction.hits``); False computes every surface for every ray and the crossing's hits again (the same results, slower)
    _cull_far_surfaces = True
    #: Whether light entering a crystal that generates a second harmonic generates it (``SecondHarmonic.generate``): for the beams of a
    #: run; a probe's light and an extended emitter's sampled rays pass the crystal unconverted
    _converts_harmonics = True
    #: Whether the light passing beside a lens inside a beam goes on as a traced branch (``LightBeside``): for the beams of a
    #: run; an analysis of the light through the elements (ghosts, imaging, a sampled field) keeps the untraced branch
    _follows_beside = True

    def __init__(self, scene: Scene, library: MaterialLibrary, cfg: NumericalConfig, *, include_pupil: bool = True,
                 recorder: TraceObserver | None = None, watch: frozenset[str] = frozenset(),
                 quad_rule: tuple[Array, Array] | None = None, follow_W: dict[tuple[str, int], float] | None = None,
                 keep_faint: bool = False, bounding: bool = False, hold_coating_data: bool = True,
                 record_turned: bool = True) -> None:
        self.paths = PacketOperations(self)
        self.power = TraceAccounting(self)
        self.scene, self.library, self.cfg = scene, library, cfg
        # ``hold_coating_data``: a beam whose chief ray meets a coating outside its data goes on with the data's values at
        # the nearest stated point, its power behind marked (``_live_coating``, ``ArrivalRecord.held``). Probes carry this mark too
        # and keep the full root power as their bound.
        self.hold_coating_data = hold_coating_data
        # ``bounding``: a probe trace, whose light only ever raises the bounds of a result -- where a traced beam's power that
        # passes is not computed (a beam without a valid Gaussian state whose pupil rays an aperture cuts) it goes on with its
        # whole power, and a beam whose chief ray falls on a central obstruction goes on without pupil rays (the bounds of
        # its annulus alone decide, ``Obstruction.pass_obstruction``)
        self.bounding = bounding
        # ``record_turned``: record what surfaces beside the chief rays turn out of the beams (``TraceOutput.turned_shares``)
        self.record_turned = record_turned
        # ``follow_W``: per source line, the power at or below which a branch is left out (default: the line's negligible
        # level, ``negligible_power_fraction`` x its input); ``keep_faint``: keep the left-out branches' seeds
        # (``TraceOutput.faint_branches``)
        self.follow_W = dict(follow_W or {})
        self.keep_faint = keep_faint
        # surfaces (ids) a beam whose chief ray misses them but whose footprint reaches them is recorded for (``FootprintBounds.beside``):
        # the rated surfaces of a run with power ratings
        self._watch = [i for i, s in enumerate(scene.surfaces) if s.surface_id in watch and s.interaction.kind != "observe"]
        self.include_pupil = include_pupil
        self.recorder = recorder
        self.out = TraceOutput()
        # Only a validation beam trace can restart after a line fails. A probe or auxiliary trace still raises.
        self.failed_line: tuple[str, int] | None = None
        self.omitted_lines: dict[tuple[str, int], str | ValidationIssue] = {}
        # the packets waiting to be traced and the trace budget: every scheduling decision and its accounting
        # (``scheduler.py``); the tracer books the power the budget leaves untraced
        # the resolution at which beams are ordered by power, one grid for the whole run (``scheduler.order_quantum``): a
        # binary fraction, at most ``power_ledger_fraction_resolution``, of the power its sources and emitters launch
        self.order_quantum_W = order_quantum(cfg.power_ledger_fraction_resolution, correctly_rounded_sum(
            [light.power_W for light in (*scene.sources, *scene.emitters)]))
        self.schedule: TraceScheduler[_Packet] = TraceScheduler(cfg.max_paths, cfg.max_trace_steps, cfg.max_interactions_per_path,
                                                                self.order_quantum_W)
        # the Gauss-Legendre rule of ``cfg.aperture_quad_sector_nodes`` nodes: ``quad_rule`` when the caller built it once for
        # a validation call that traces many times (control), else built here
        self.quad_rule = quad_rule if quad_rule is not None else gauss_legendre_rule(cfg.aperture_quad_sector_nodes)
        # the Gauss-Legendre panel rule of second-harmonic generation's overlap integral (``optics/nonlinear/shg.py``)
        self.quad_rule_nl = gauss_legendre_rule(shg.PANEL_NODES) if scene.nonlinear else None
        self._plane_ids = [i for i, s in enumerate(scene.surfaces) if s.geometry == "plane"]
        self._sphere_ids = [i for i, s in enumerate(scene.surfaces) if s.geometry == "sphere"]
        self._other_ids = [i for i, s in enumerate(scene.surfaces) if s.geometry not in ("plane", "sphere")]
        self._rim_ids = [i for i in self._plane_ids + self._sphere_ids
                         if scene.surfaces[i].walls or scene.surfaces[i].profile_edge is not None]
        self._rim_rows = {i: row for row, i in enumerate(self._rim_ids)}
        self._sphere_rows = {i: row for row, i in enumerate(self._sphere_ids)}
        # the physical surfaces (``_other_times``: the nearest one per ray bounds which surfaces a ray can meet first)
        self._physical = np.array([s.interaction.kind != "observe" for s in scene.surfaces], dtype=bool)
        # the sag surfaces ``_other_times`` may leave uncomputed: those solved by sampling (even-asphere or axicon terms;
        # ``geometry.sag_entry_times`` bounds them), not a two-variable shape (its solves count in the solver statistics),
        # not a rated surface (``FootprintBounds.beside`` reads its row) and not one with holes (``obstruction.filled_chief``)
        holed = {i for i, s in enumerate(scene.surfaces) if s.interaction.kind != "observe" and s.aperture.holes}
        self._cullable = frozenset(i for i in self._other_ids if scene.surfaces[i].freeform is None
                                   and (scene.surfaces[i].coefficients or scene.surfaces[i].odd_coefficients or scene.surfaces[i].linear != 0.0)
                                   and i not in self._watch and i not in holed)
        # observation planes, physical surfaces and the surfaces that stop or turn a ray (every physical surface and the
        # absorbing planes; a transparent observation plane is virtual: it never changes, stops or retires a ray), with the
        # observation planes' frames and active areas: the scene as the decisions see it (``decisions.py``)
        self.index = SceneIndex.of(scene.surfaces, tuple(light.position for light in (*scene.sources, *scene.emitters)),
                                   self.cfg.laboratory_reach_mm)
        # the absorbing planes with an active area: they stop only the rays that cross them on it (``StraightPropagation.blocking_view``)
        absorbing_areas = [i for i in self.index.observe_ids if scene.surfaces[i].interaction.absorbing
                                 and scene.surfaces[i].interaction.active_aperture is not None
                                 and apertures.bounded(scene.surfaces[i].interaction.active_aperture)]
        # the observation planes with an active area (``bounds.off_area_far``)
        self._area_planes = [i for i in self.index.observe_ids if int(self.index.area_shape[i]) != 0]
        self._surface_by_id = {s.surface_id: s for s in scene.surfaces}
        self._surface_index = {s.surface_id: i for i, s in enumerate(scene.surfaces)}
        balls: dict[int, list[tuple[Array, float]]] = {}  # (``FootprintBounds.tail_surfaces``: each surface's bounding balls)
        self._owners = np.array([s.owner_id for s in scene.surfaces], dtype=object)
        # the media inside each element's own body: those of its surfaces that are not the surround (a source's medium or an
        # observation plane's, unless the element encloses it); light in one of them is inside the element (``ApertureClipping.spill_beside``)
        surround = {src.medium for src in scene.sources} | {emitter.medium for emitter in scene.emitters} | {
            s.interaction.observation_medium or "air" for s in scene.surfaces if s.interaction.kind == "observe"}
        interior: dict[str, set[str]] = {}
        faces: dict[str, list[SurfaceG]] = {}
        for s in scene.surfaces:
            if s.interaction.kind != "observe":
                faces.setdefault(s.owner_id, []).append(s)
        for owner, own in faces.items():
            media = {m for s in own for m in (s.medium_pos, s.medium_neg)}
            interior[owner] = (media - surround) | {m for m in (media & surround) - {"air"} if encloses(own, m)}
        # source id -> the element its light starts in (``_leaves_through_side``)
        self._starts_in = {src.source_id: owner for src in (*scene.sources, *scene.emitters) if src.medium != "air"
                           for owner in (element_around(faces, src.medium, src.position),) if owner is not None}
        self._optics = np.array([s.interaction.kind != "observe" for s in scene.surfaces], dtype=bool)
        # Walls are cylinders in either case: solve one table across planes and spheres on the same leg.
        self._planes = PlaneBatch([scene.surfaces[i] for i in self._plane_ids], separate_rims=True) if self._plane_ids else None
        self._spheres = SphereBatch([scene.surfaces[i] for i in self._sphere_ids], separate_rims=True) if self._sphere_ids else None
        self._rims = RimBatch([scene.surfaces[i] for i in self._rim_ids]) if self._rim_ids else None
        # surfaces with an axicon term (no first-order transfer behind them)
        axicon_ids = frozenset(s.surface_id for s in scene.surfaces if s.linear != 0.0)
        # planar patches of facet surfaces that approximate curved ones (no first-order transfer behind them either)
        tessellated_ids = frozenset(s.surface_id for s in scene.surfaces if s.facet is not None and s.facet.tessellated)
        # (surface id, wavelength, what) of grating and modulator response issues already reported
        self._grating_reported: set[tuple[str, float, str]] = set()
        crystals: dict[tuple[str, float], Crystal] = {}
        # the lines crystals generate (a second harmonic): (source id, spectral index) -> [owner, wavelength, power, parent line]
        self._generated: dict[tuple[str, int], list[Any]] = {}
        # surfaces with holes and the same surfaces without them: an annulus's reference axis that crosses a hole while the
        # annulus meets the surface around it takes the surface's continued profile there (``obstruction.filled_chief``)
        self._filled = {i: replace(s, aperture=replace(s.aperture, holes=())) for i, s in enumerate(scene.surfaces)
                        if s.interaction.kind != "observe" and s.aperture.holes}
        self.straight = StraightPropagation(
            scene=self.scene, library=self.library, cfg=self.cfg, index=self.index, bounding=self.bounding,
            quad_rule=self.quad_rule, out=self.out, accounting=self.power,
            absorbing_areas=absorbing_areas,
        )
        self.grin = GradientPropagation(
            scene=self.scene, library=self.library, cfg=self.cfg, bounding=self.bounding, out=self.out,
            paths=self.paths, accounting=self.power,
        )
        self.pupil_cells = PupilCells(
            cfg=self.cfg, axicon_ids=axicon_ids, tessellated_ids=tessellated_ids,
        )
        self.grating = GratingInteractions(
            library=self.library, cfg=self.cfg, bounding=self.bounding, out=self.out, paths=self.paths,
            accounting=self.power, grating_reported=self._grating_reported,
        )
        self.modulator = ModulatorInteractions(
            cfg=self.cfg, bounding=self.bounding, paths=self.paths, accounting=self.power, reported=self._grating_reported,
        )
        self.second_harmonic = SecondHarmonic(
            scene=self.scene, library=self.library, cfg=self.cfg, quad_rule_nl=self.quad_rule_nl,
            out=self.out, paths=self.paths, accounting=self.power, crystals=crystals,
            generated=self._generated,
        )
        self.light_beside = LightBeside(
            scene=self.scene, cfg=self.cfg, bounding=self.bounding, include_pupil=self.include_pupil, quad_rule=self.quad_rule,
            paths=self.paths, accounting=self.power, interior=interior, straight=self.straight,
        )
        self.clipping = ApertureClipping(
            scene=self.scene, out=self.out, cfg=self.cfg, bounding=self.bounding, quad_rule=self.quad_rule,
            paths=self.paths, accounting=self.power, axicon_ids=axicon_ids, interior=interior,
            tessellated_ids=tessellated_ids, keep_faint=self.keep_faint, pupil_cells=self.pupil_cells,
            straight=self.straight, light_beside=self.light_beside,
        )
        self.crystal = CrystalInteractions(
            scene=self.scene, library=self.library, cfg=self.cfg, bounding=self.bounding, paths=self.paths,
            accounting=self.power, converts_harmonics=self._converts_harmonics,
            crystals=crystals, second_harmonic=self.second_harmonic,
        )
        self.footprint_bounds = FootprintBounds(
            scene=self.scene, cfg=self.cfg, index=self.index, bounding=self.bounding, out=self.out,
            paths=self.paths, accounting=self.power, balls=balls, interior=interior,
            surface_index=self._surface_index, watch=self._watch, clipping=self.clipping,
            pupil_cells=self.pupil_cells, straight=self.straight, record_turned=self.record_turned,
        )
        self.interfaces = Interfaces(
            scene=self.scene, library=self.library, cfg=self.cfg, bounding=self.bounding, paths=self.paths,
            accounting=self.power, hold_coating_data=self.hold_coating_data, keep_faint=self.keep_faint,
            crystal=self.crystal,
        )
        self.observations = Observations(
            scene=self.scene, cfg=self.cfg, index=self.index, bounding=self.bounding,
            quad_rule=self.quad_rule, out=self.out, paths=self.paths, accounting=self.power,
            axicon_ids=axicon_ids, interior=interior, surface_index=self._surface_index,
            tessellated_ids=tessellated_ids, bounds=self.footprint_bounds, clipping=self.clipping,
            pupil_cells=self.pupil_cells, straight=self.straight, light_beside=self.light_beside,
        )
        self.obstruction = Obstruction(
            scene=self.scene, cfg=self.cfg, bounding=self.bounding, include_pupil=self.include_pupil,
            quad_rule=self.quad_rule, out=self.out, paths=self.paths, accounting=self.power,
            filled=self._filled, interior=interior, bounds=self.footprint_bounds, clipping=self.clipping,
            straight=self.straight,
        )
        self.thin_elements = ThinElements(
            cfg=self.cfg, bounding=self.bounding, paths=self.paths, accounting=self.power,
            interfaces=self.interfaces,
        )
        self.transmission = Transmission(
            cfg=self.cfg, bounding=self.bounding, quad_rule=self.quad_rule, out=self.out, paths=self.paths,
            accounting=self.power, follows_scatter=self._follows_scatter, interfaces=self.interfaces,
        )

    @property
    def recorder(self) -> TraceObserver | None:
        return self.paths.recorder

    @recorder.setter
    def recorder(self, observer: TraceObserver | None) -> None:
        self.paths.recorder = observer

    @property
    def schedule(self) -> TraceScheduler[_Packet]:
        return self.paths.schedule

    @schedule.setter
    def schedule(self, scheduler: TraceScheduler[_Packet]) -> None:
        self.paths.schedule = scheduler

    def run(self) -> TraceOutput:
        lines = [(src, j, wl, weight) for src in self.scene.sources for j, (wl, weight) in enumerate(src.spectrum)]
        for src, j, wl, weight in lines:
            self.out.inputs.append(SourceInput(src.source_id, src.owner_id, j, wl, src.power_W * weight))
            error = self.omitted_lines.get((src.source_id, j))
            if error is not None:
                if isinstance(error, ValidationIssue):
                    self._issue(error.model_copy(update={"numerical_context": {**error.numerical_context, "wavelength_nm": wl}}))
                else:
                    self._issue(make_issue(ErrorCode.NUMERICAL_FAILURE, Status.UNKNOWN,
                                           "A numerical error left the source line untraced.",
                                           location=f"source:{src.source_id}", spectral_index=j, wavelength_nm=wl,
                                           stage="source_line", error=error, discarded_line=True))
                self.out.power_flows.append(PowerFlow(SINK_SOURCE_NOT_TRACED, src.power_W * weight, src.source_id,
                                                      j, wl, None, None, src.owner_id, ErrorCode.NUMERICAL_FAILURE.value))
        if self.omitted_lines:
            lines = [line for line in lines if (line[0].source_id, line[1]) not in self.omitted_lines]
        # what each line launches: one root, or one per polarization component of a partially polarized source (each with its
        # share of the line's power: ``optics/polarization/partial.py``); a fully polarized line's share is 1.0 (exact)
        launches = [(src_k, j, wl, weight * share) for src, j, wl, weight in lines for src_k, share in source_components(src)]
        # the path budget launches the strongest source lines first (ties in source order); the rest are not traced
        roots: dict[int, _Packet | None] = {}
        for i in sorted(range(len(launches)), key=lambda k: (-launches[k][0].power_W * launches[k][3], k)):
            if not self.schedule.paths_left():
                break
            src, j, wl, weight = launches[i]
            try:
                roots[i] = self._root_packet(src, j, wl, weight)
            except ArithmeticError:
                self.failed_line = (src.source_id, j)
                raise
            if roots[i] is not None:
                self.schedule.admit_root()
        for i, (src, j, wl, weight) in enumerate(launches):
            if i not in roots:  # the path budget is spent: this line is not traced
                self.schedule.refuse_line(src.source_id)
                self.out.power_flows.append(PowerFlow(SINK_PATH_LIMIT, src.power_W * weight, src.source_id, j, wl, None, None,
                                                      src.owner_id, LINE_NOT_TRACED))
                continue
            pk = roots[i]
            if pk is None:
                self.out.power_flows.append(PowerFlow(SINK_SOURCE_NOT_TRACED, src.power_W * weight, src.source_id, j, wl, None,
                                                      None, src.owner_id, "source"))
            else:
                if self.recorder is not None:
                    self.recorder.packet_started(pk, None)
                self._enqueue(pk)
        self._drain()
        for (source_id, index), (owner, wavelength_nm, power_W, parent) in sorted(self._generated.items()):
            self.out.inputs.append(SourceInput(source_id, owner, index, wavelength_nm, power_W, parent))
        self.crystal.report()
        self._report_budget()
        return self.out

    def _drain(self, held: dict[HeldData, None] | None = None) -> None:
        """Trace the queued packets, strongest first, while the step budget lasts."""
        while self.schedule.pending():
            pk, traced = self.schedule.pop()
            if not traced:  # the step budget is spent: queued branches are not traced
                self._flow(pk, SINK_PATH_LIMIT, pk.chief_power(), None, BRANCH_NOT_TRACED)
                if self.recorder is not None:
                    self.recorder.path_dropped(pk)
                continue
            try:
                self._trace(pk)
            except ArithmeticError:
                # A generated second harmonic has the same source and an index offset by its spectrum length.
                self.failed_line = (pk.src.source_id, pk.spectral_index % len(pk.src.spectrum))
                raise
            if held is not None and pk.held:
                held.update(dict.fromkeys(pk.held))
            checkpoint()  # (one more beam path traced: the run's monitor may stop it here, os_optics/run_control.py)

    def trace_probes(self, roots: list[UntracedBranch]) -> list[ProbeOutcome]:
        """Follow each root ``UntracedBranch`` (its one-ray seed packet) through the scene with the same physics, and,
        recursively, every untraced branch its probe makes in turn (a ghost of the ghost, ...) down to the negligible level
        of its line (``_branch``: at most ``negligible_power_fraction`` x the line's input), strongest first over all roots
        (powers equal on the run's ordering grid in the order met, ``scheduler.order_power``).
        Returns per root the observation crossings, physical-surface hits and power flows of it and all its descendants.
        The budget (``max_paths``, ``max_trace_steps``) is the probes' together: a branch met after it is spent is not
        followed (``ProbeOutcome.not_followed_W``; a root itself not followed: ``traced`` False)."""
        traced = [False] * len(roots)
        held: list[dict[HeldData, None]] = [{} for _ in roots]
        arrivals: list[list[ArrivalRecord]] = [[] for _ in roots]
        hits: list[list[SurfaceHit]] = [[] for _ in roots]
        partial: list[list[PartialCrossing]] = [[] for _ in roots]
        turned: list[list[TurnedShare]] = [[] for _ in roots]
        flows: list[list[PowerFlow]] = [[] for _ in roots]
        not_followed = [0.0] * len(roots)
        not_followed_count = [0] * len(roots)
        # (strongest first on the run's ordering grid, ``scheduler.order_power``; equal there: in the order met)
        quantum = self.order_quantum_W
        heap: list[tuple[float, int, int, UntracedBranch]] = [(-order_power(b.power_W, quantum), k, k, b) for k, b in enumerate(roots)]
        heapq.heapify(heap)
        order = len(roots)
        while heap:
            _, ordinal, root, branch = heapq.heappop(heap)
            if not self.schedule.admit_probe(branch.path_id, branch.source_id):  # the budget is spent: not followed
                not_followed[root] += branch.power_W
                not_followed_count[root] += 1
                continue
            if ordinal == root:
                traced[root] = True
            seed = branch.seed
            first_arrival, first_flow, first_branch = len(self.out.arrivals), len(self.out.power_flows), len(self.out.untraced_branches)
            first_hit, first_partial = len(self.out.surface_hits), len(self.out.partial_crossings)
            first_turned = len(self.out.turned_shares)
            self._enqueue(replace(seed, o=seed.o.copy(), d=seed.d.copy(), e1=seed.e1.copy(), e2=seed.e2.copy(),
                                  jones=seed.jones.copy(), alive=seed.alive.copy(), opl=seed.opl.copy(), length=seed.length.copy(),
                                  lineage=list(seed.lineage), segments=[], crossings=dict(seed.crossings)))
            self._drain(held[root])
            arrivals[root].extend(self.out.arrivals[first_arrival:])
            hits[root].extend(self.out.surface_hits[first_hit:])
            partial[root].extend(self.out.partial_crossings[first_partial:])
            turned[root].extend(self.out.turned_shares[first_turned:])
            flows[root].extend(self.out.power_flows[first_flow:])
            for child in self.out.untraced_branches[first_branch:]:
                heapq.heappush(heap, (-order_power(child.power_W, quantum), order, root, child))
                order += 1
        return [ProbeOutcome(traced[k], tuple(arrivals[k]), tuple(flows[k]), not_followed[k], not_followed_count[k], tuple(hits[k]),
                             tuple(partial[k]), tuple(turned[k]), held=tuple(held[k]))
                for k in range(len(roots))]

    def _report_budget(self) -> None:
        """One ``MAX_PATHS`` issue for the whole run when the trace budget left power untraced (``TraceScheduler.report``):
        the power the ledger's ``PATH_LIMIT`` holds, of the launched power."""
        if not self.schedule.exhausted:
            return
        untraced_W = correctly_rounded_sum(f.power_W for f in self.out.power_flows if f.kind == SINK_PATH_LIMIT)
        launched_W = correctly_rounded_sum(i.power_W for i in self.out.inputs)
        issue = self.schedule.report(len(self.out.paths), untraced_W, launched_W, self.power.unknown_left)
        if issue is not None:
            self._issue(issue)

    def _enqueue(self, pk: _Packet) -> None:
        """Queue a packet: the strongest queued packet is traced next (powers equal on the run's ordering grid in queue
        order, ``scheduler.order_power``), so a budget that runs out leaves the weakest branches untraced."""
        self.schedule.push(pk, pk.chief_power(), pk.path_id, pk.src.source_id)

    def _issue(self, issue: ValidationIssue) -> None:
        self.out.issues.append(issue)

    def _root_packet(self, src: SourceG, index: int, wavelength_nm: float, weight: float) -> _Packet | None:
        cfg = self.cfg
        evaluator = self.library.evaluator(src.medium)
        n_src, issue = evaluator.index(evaluator.trace_wavelength(wavelength_nm), location=f"source:{src.source_id}")
        if issue is not None or n_src is None:
            if issue is not None:
                self._issue(issue)
            return None
        gstate = initial_state(
            wavelength_nm=wavelength_nm, n=n_src, w0x=src.w0x, w0y=src.w0y, z_waist=src.z_waist,
            m2x=src.m2x, m2y=src.m2y, bx=src.e1, by=src.e2, cfg=cfg,
        ).located(src.source_id)
        if src.point_pupil_sine is not None and gstate.valid:
            gstate = gstate.invalidated(ErrorCode.GAUSSIAN_POINT_PUPIL, "a point pupil has no paraxial Gaussian envelope",
                                       point_pupil_sine=src.point_pupil_sine)
        if gstate.reason is not None and gstate.status is not Status.PASS:
            self._issue(make_issue(gstate.reason, gstate.status, gstate.reason_text, location=f"source:{src.source_id}",
                                   wavelength_nm=wavelength_nm, **gstate.issue_facts(src.source_id)))
        origin, direction = src.position, src.direction
        n_pupil = 0
        launch_spread = None
        if self.include_pupil and src.point_pupil_sine is not None:
            offsets = point_pupil(src.ring_count, src.points_per_ring) if src.pupil_layout is None else src.pupil_layout
            # Uniform in projected solid angle. The origin and local axes come from the composed source pose.
            xy = offsets * src.point_pupil_sine
            z = np.sqrt(np.maximum(0., 1. - (xy * xy).sum(axis=1, keepdims=True)))
            n_pupil = len(xy)
            o = np.repeat(origin[None, :], 1 + n_pupil, axis=0)
            d = np.vstack([direction, z * direction + xy[:, :1] * src.e1 + xy[:, 1:] * src.e2])
        elif self.include_pupil and gstate.valid:
            offs = (pupil_offsets(src.w0x, src.w0y, src.ring_count, src.points_per_ring) if src.pupil_layout is None
                    else src.pupil_layout * np.array([src.w0x, src.w0y]))  # an analysis-only layout (SourceG.pupil_layout)
            # actual beam radius at the source plane (waist may not sit at the origin)
            offs = offs * np.array([gstate.radius("x") / src.w0x, gstate.radius("y") / src.w0y])
            gx, gy = (1.0 / gstate.qx).real, (1.0 / gstate.qy).real  # wavefront slopes per mm of offset
            lam_mm = wavelength_nm * NM_TO_MM
            launch_spread = (src.m2x * lam_mm / (math.pi * n_src * gstate.radius("x")),
                             src.m2y * lam_mm / (math.pi * n_src * gstate.radius("y")))
            o = np.vstack([origin, origin + offs[:, 0:1] * src.e1 + offs[:, 1:2] * src.e2])
            dirs = direction + (offs[:, 0:1] * gx) * src.e1 + (offs[:, 1:2] * gy) * src.e2
            d_pup, _ = normalize(dirs, cfg.zero_vector_tol)
            d = np.vstack([direction, d_pup])
            n_pupil = offs.shape[0]
        else:
            o, d = origin[None, :].copy(), direction[None, :].copy()
        n_diff = 0
        if self.include_pupil:
            dx, da = cfg.first_order_position_step_mm, cfg.first_order_angle_step_rad
            shifts = np.array([dx * src.e1, -dx * src.e1, dx * src.e2, -dx * src.e2])
            tilts = np.array([da * src.e1, -da * src.e1, da * src.e2, -da * src.e2])
            d_tilt, _ = normalize(direction + tilts, cfg.zero_vector_tol)
            o = np.vstack([o, origin + shifts, np.repeat(origin[None, :], 4, 0)])
            d = np.vstack([d, np.repeat(direction[None, :], 4, 0), d_tilt])
            n_diff = DIFFERENTIAL_RAY_COUNT
        n_rays = o.shape[0]
        e1c, e2c = src.e1[None, :], src.e2[None, :]
        if n_rays > 1:
            e1, e2 = parallel_transport_basis(np.repeat(e1c, n_rays, 0), np.repeat(e2c, n_rays, 0),
                                              np.repeat(direction[None, :], n_rays, 0), d, cfg.antiparallel_tol)
        else:
            e1, e2 = e1c.copy(), e2c.copy()
        pk = _Packet(
            path_id=root_path_id(src.source_id, index, src.polarization_component), src=src, spectral_index=index, wavelength_nm=wavelength_nm,
            power0_W=src.power_W * weight, medium=src.medium, n=n_src, o=o, d=d, e1=e1, e2=e2,
            jones=np.repeat(src.jones[None, :], n_rays, 0).astype(np.complex128), alive=np.ones(n_rays, dtype=bool),
            opl=np.zeros(n_rays), length=np.zeros(n_rays), gstate=gstate, lineage=[], pupil_total=n_pupil, differential=n_diff,
            segment_normal=(float(direction[0]), float(direction[1]), float(direction[2])),  # (the source plane)
            launch_spread=launch_spread,
        )
        index_point(pk, self.library.evaluator(src.medium), src.source_id, self._issue, source=True)
        return pk

    def _flow(self, pk: _Packet, kind: str, power_W: float, surface: SurfaceG | None, detail: str) -> None:
        """Record traced power leaving the beams (``PowerFlow``). A branch whose power is not known books nothing: the power
        it may carry was booked once where it became unknown."""
        if pk.power_bound_W is not None:
            self.power.unknown_left += kind == SINK_PATH_LIMIT
            return
        for kind, power_W in self._bulk_split(pk, kind, power_W):
            self.out.power_flows.append(PowerFlow(
                kind, float(power_W), pk.src.source_id, pk.spectral_index, pk.wavelength_nm, pk.path_id,
                None if surface is None else surface.surface_id, None if surface is None else surface.owner_id, detail))
            if detail in _STOPS:
                self._stopped(pk, kind, float(power_W), detail)

    def _stopped(self, pk: _Packet, kind: str, power_W: float, detail: str) -> None:
        """Record the beam a budget stopped (``StoppedLight``) for the ledger entry just booked: the interaction limit stops it
        as it arrives at a surface, the trace budget as it leaves the last surface it met (``leaves``), or further on its way
        (past the planes it crossed: what of it met a surface before there was recorded with that leg), or at its source. Not for a
        beam without a valid Gaussian state, behind a central obstruction, of no power, or in a crystal or gradient-index
        medium (its light does not travel along the chief ray's straight line there): that light stays of unknown fate on every plane."""
        g = pk.gstate
        if (not g.valid or pk.chief_obstructed or not power_W > 0.0 or pk.medium in self.scene.gradients
                or pk.medium in self.scene.optic_axes or pk.crystal is not None):
            return
        radius, far = widest(g, (0.0,)), bounds._far_field(g)
        if not (math.isfinite(radius) and math.isfinite(far)):
            return
        o, d = pk.o[0], pk.d[0]
        self.out.stopped_light.append(StoppedLight(
            len(self.out.power_flows) - 1, kind, pk.src.source_id, pk.spectral_index, pk.wavelength_nm, pk.path_id, power_W,
            pk.medium, (float(o[0]), float(o[1]), float(o[2])), (float(d[0]), float(d[1]), float(d[2])), radius, far,
            pk.segment_start if detail != MAX_INTERACTIONS and pk.segment_mm == 0.0 else None))

    def _bulk_split(self, pk: _Packet, kind: str, power_W: float) -> tuple[tuple[str, float], ...]:
        """A bulk extinction booked in the packet's medium as its absorbed and scattered parts (``scatter.bulk_shares``); any
        other entry as it is."""
        if kind != SINK_BULK_ABSORPTION:
            return ((kind, power_W),)
        medium = self.library.evaluator(pk.medium)
        return bulk_shares(medium.absorption_at(pk.wavelength_nm) or 0.0, medium.scattering_per_mm, power_W)

    def _negligible(self, pk: _Packet, power_W: float) -> bool:
        """Power at most the negligible level of the packet's source line (``negligible_power_fraction`` x line
        input): light a result leaves out by statement -- or at most the line's ``follow_W`` level when one is given."""
        return power_W <= self._negligible_level(pk)

    def _negligible_level(self, pk: _Packet) -> float:
        """The power at or below which ``_negligible`` holds for the packet's line."""
        level = self.follow_W.get((pk.src.source_id, pk.spectral_index)) if self.follow_W else None
        return self.cfg.negligible_power_fraction * pk.power0_W if level is None else level

    def _leave_out(self, pk: _Packet, power_W: float) -> None:
        """Note a branch of the packet's line left out as negligible (``TraceOutput.left_out_W``: their total per line;
        ``left_out_root``: the sum of their square roots)."""
        if power_W > 0.0:
            key = (pk.src.source_id, pk.spectral_index)
            self.out.left_out_W[key] = self.out.left_out_W.get(key, 0.0) + float(power_W)
            self.out.left_out_root[key] = self.out.left_out_root.get(key, 0.0) + math.sqrt(float(power_W))

    def _branch(self, pk: _Packet, kind: str, surf: SurfaceG, direction: Array, gstate: GState, power_W: float, *,
                jones: CArray | None = None, e1: Array | None = None, e2: Array | None = None,
                rays: Callable[[], tuple[Array, Array, Array, CArray]] | None = None,
                alive: NDArray[np.bool_] | None = None, delay: str | None = None,
                wave: tuple[float, _CrystalLeg | None] | None = None) -> None:
        """Record light that leaves the traced beams by a model approximation but goes on (``UntracedBranch``) from the chief
        hit ``pk.o[0]`` along ``direction``, unless it is negligible for its line. ``jones`` / ``e1`` / ``e2``: its Jones
        vector and basis (default: the packet's chief ray scaled to ``power_W``). In a probe trace (second order: the light
        of a probe that leaves it in turn) it is recorded too and followed by ``trace_probes``.

        The branch keeps the packet's pupil rays (not its differential rays), so a probe trace checks its Gaussian state
        against them where it meets a surface, as the trace checks its own beams (``validation/exposures.py``): ``rays``
        gives every ray's (direction, e1, e2, Jones vector) in the branch (rows as the packet's; default: the packet's rays
        going on unchanged, their Jones vectors scaled as the chief's), ``alive`` which rays carry it (default: the packet's
        live rays); ``delay``: the record of its own pass when the model does not state its group delay (``interfaces.delay``);
        ``wave``: its index along the ray and crystal wave where it leaves as another wave of a crystal (default: the packet's)."""
        if pk.power_bound_W is not None:  # (its power was booked once: nothing separate leaves it)
            return
        faint = self._negligible(pk, power_W)
        if faint:
            self._leave_out(pk, power_W)
            if not self.keep_faint:
                return
        p_chief = pk.chief_power()
        scale = math.sqrt(power_W / p_chief) if p_chief > 0.0 else 0.0
        if jones is None:
            jones = pk.jones[0] * scale if p_chief > 0.0 else pk.jones[0] * 0.0
        e1 = pk.e1[0] if e1 is None else e1
        e2 = pk.e2[0] if e2 is None else e2
        # (an annulus behind a central obstruction leaves its light without pupil rays: its bounds alone decide); a branch
        # keeps the parent's pupil rays of two whole rings (the outermost and the middle one: a symmetric sample, so the
        # aberration check's bound holds for it as for all of them)
        rows = None if pk.chief_obstructed or not pk.pupil_total else self._probe_rows(pk)
        pupil_total = 0 if rows is None else int(rows.size)
        kept = np.concatenate([[0], rows]).astype(np.intp) if rows is not None else np.zeros(1, dtype=np.intp)
        d_rows = np.array(direction, dtype=float)[None, :]
        e1_rows, e2_rows = np.array(e1, dtype=float)[None, :], np.array(e2, dtype=float)[None, :]
        j_rows = np.array(jones, dtype=np.complex128)[None, :]
        live = np.ones(1, dtype=bool)
        o_rows = pk.o[kept]
        if rows is not None:
            # (the chief ray's row as computed for it alone: the probe's chief ray is the same with or without pupil rays)
            with np.errstate(invalid="ignore", divide="ignore", over="ignore"):  # (retired rays' rows may hold no hit)
                d_all, e1_all, e2_all, j_all = rays() if rays is not None else (pk.d, pk.e1, pk.e2, pk.jones * scale)
            d_rows = np.vstack([d_rows, d_all[rows]])
            e1_rows, e2_rows = np.vstack([e1_rows, e1_all[rows]]), np.vstack([e2_rows, e2_all[rows]])
            j_rows = np.vstack([j_rows, np.asarray(j_all, dtype=np.complex128)[rows]])
            live = np.concatenate([live, (pk.alive if alive is None else alive)[rows]])
            finite = (np.isfinite(d_rows).all(axis=1) & np.isfinite(e1_rows).all(axis=1) & np.isfinite(e2_rows).all(axis=1)
                      & np.isfinite(j_rows.real).all(axis=1) & np.isfinite(j_rows.imag).all(axis=1)
                      & np.isfinite(o_rows).all(axis=1))
            if not bool(finite.all()):  # a retired ray without a hit: kept retired, on the chief ray's values
                live = live & finite
                d_rows = np.where(finite[:, None], d_rows, d_rows[0])
                e1_rows, e2_rows = np.where(finite[:, None], e1_rows, e1_rows[0]), np.where(finite[:, None], e2_rows, e2_rows[0])
                j_rows = np.where(finite[:, None], j_rows, 0.0)
                o_rows = np.where(finite[:, None], o_rows, o_rows[0])
        # A probe stays on the parent's path, including its crossing counts. Record the
        # interaction that launched it and skip the bypassed element on the outgoing leg.
        seed = pk.fork(pk.path_id, surf.surface_id, kind)
        seed.crossings = dict(pk.crossings)
        seed.interactions += 1
        seed.lineage.append(f"{surf.surface_id}:{kind.lower()}")
        if kind == SINK_APERTURE_TRUNCATION:
            seed.passes_owner = surf.owner_id
        if delay is not None:
            seed.delays = (*pk.delays, delay)
        # Only the outgoing chief and selected pupil rays travel on. Source-grid
        # evidence (edge cells and previous openings) stays indexed by launch_rows.
        seed.gstate = gstate
        seed.pupil_total, seed.differential = pupil_total, 0
        seed.launch_rows = None if rows is None else (rows - 1 if pk.launch_rows is None else pk.launch_rows[rows - 1])
        seed.o, seed.d, seed.e1, seed.e2 = o_rows, d_rows, e1_rows, e2_rows
        seed.jones, seed.alive = j_rows, live
        seed.opl, seed.length = pk.opl[kept], pk.length[kept]
        # All geometry indexed by packet row follows the same selection, including
        # the reference ray alone for an annulus with no retained pupil evidence.
        seed.n, leg = (pk.n, pk.crystal) if wave is None else wave
        seed.crystal = None if leg is None else leg.rows(kept)
        if pk.opening is not None:
            seed.opening = replace(pk.opening, ray_offsets=pk.opening.ray_offsets[kept])
        if pk.shadow is not None:
            seed.shadow = replace(pk.shadow, ray_points=pk.shadow.ray_points[kept])
        (self.out.faint_branches if faint else self.out.untraced_branches).append(UntracedBranch(
            kind, pk.src.source_id, pk.spectral_index, pk.path_id, surf.surface_id, pk.o[0].copy(),
            np.array(direction, dtype=float), gstate if gstate.valid else None, float(power_W), seed))

    def _probe_rows(self, pk: _Packet) -> NDArray[np.intp] | None:
        """The packet's pupil rays (rows) a branch keeps: those of two whole rings of the source's sampling -- the
        outermost and the middle one -- that the packet still carries (all of its pupil rays when it carries no more)."""
        if pk.launch_rows is not None:
            return np.arange(1, 1 + pk.pupil_total)
        rings, per_ring = pk.src.ring_count, pk.src.points_per_ring
        keep = sorted({rings - 1, rings // 2})
        rows = np.concatenate([1 + ring * per_ring + np.arange(per_ring) for ring in keep]).astype(np.intp)
        return rows[rows <= pk.pupil_total] if rows.size else None

    def _finish(self, pk: _Packet, termination: str, surface_id: str | None) -> None:
        surface = None if surface_id is None else self._surface_by_id.get(surface_id)
        if termination not in (GRATING_ORDERS, MODULATOR_BEAMS):  # these handlers already booked the incident power
            self._flow(pk, TERMINATION_SINKS.get(termination, SINK_TERMINATED_OUT_OF_MODEL), pk.chief_power(), surface, termination)
        if not self.schedule.keep_path(len(self.out.paths)):
            if self.recorder is not None:
                self.recorder.path_dropped(pk)
            return
        self.out.paths.append(
            OpticalPath(
                path_id=pk.path_id, source_id=pk.src.source_id, spectral_index=pk.spectral_index,
                wavelength_nm=pk.wavelength_nm, parent_path_id=pk.parent_path_id, branch_surface_id=pk.branch_surface_id,
                branch_kind=pk.branch_kind, lineage=tuple(pk.lineage), segments=tuple(pk.segments), termination=termination,
                termination_surface_id=surface_id, final_power_W=None if pk.power_bound_W is not None else pk.chief_power(),
                power_out_of_scope_at=pk.scope_behind(), geometric_path_length_mm=float(pk.length[0]),
                optical_path_length_mm=None if pk.opl_undefined else float(pk.opl[0]),
            )
        )
        self.out.trace_events.append({"path": pk.path_id, "end": termination, "surface": surface_id,
                                      "opl": float(pk.opl[0]), "len": float(pk.length[0]), "power": pk.chief_power()})
        if self.recorder is not None:
            self.recorder.path_finished(pk, self.out.paths[-1])

    def _spawn(self, pk: _Packet, surf: SurfaceG, kind: str, power_W: float,
               prepare: Callable[[_Packet], None] | None = None) -> _Packet | None:
        """A branch of ``pk`` the trace follows, born at ``surf`` by the event ``kind`` with ``power_W``: its packet (the
        caller sets its state and queues it; ``prepare``: sets the state its record starts with), or ``None`` when the path
        budget refuses it -- its power is then booked to the
        ledger's ``PATH_LIMIT`` here."""
        if not self.schedule.reserve_branch(pk.path_id, pk.src.source_id):
            self._flow(pk, SINK_PATH_LIMIT, power_W, surf, kind)
            return None
        root = root_path_id(pk.src.source_id, pk.spectral_index, pk.src.polarization_component)
        child = pk.fork(child_path_id(pk.path_id, root, pk.children), surf.surface_id, kind)
        # the branch is born at a physical interaction (a split, a traced reflection): it counts toward
        # max_interactions_per_path for the branch as it does for the parent (counted after the handler), so a cavity
        # followed through its reflected branches stops at the limit like one followed by a single path
        child.interactions = pk.interactions + 1
        pk.children += 1
        if prepare is not None:
            prepare(child)
        if self.recorder is not None:
            self.recorder.packet_started(child, surf.surface_id)
        return child

    def _trace(self, pk: _Packet) -> None:
        """Trace one packet step by step until its path ends.

        Each step builds ``times``, the ray parameters per surface (rows) and ray (columns). A sag surface's row is exact,
        or ``inf`` where ``_other_times`` left it out: then every live ray's exact parameter there is ``inf`` or more than
        ``ray_min_advance_mm`` beyond the ray's nearest physical surface. The readers of ``times`` read the same with or
        without that: the chief ray's nearest surface and the surfaces within ``ray_min_advance_mm`` of it
        (``crossing_group``, ``next_surface``), each ray's first surface that stops or turns it with only observation planes
        left out (``first_blocking`` in ``stays``, the leg ends, observation events and the escape), observation-plane
        rows, rated surfaces' rows and an obstructed packet's rows (never left out). ``Obstruction.obstruct`` leaves out the
        physical surface it stops at, so it gets the table completed first (``_complete_times``). A new reader of ``times``
        must keep to this, or complete the table."""
        cfg, scene = self.cfg, self.scene
        surfaces = scene.surfaces
        # A branch can lose alignment at the split. Remember where, even if its first reading is much later.
        # An unused branch that escapes or is dumped has no Gaussian reading to qualify.
        if pk.branch_surface_id is not None and pk.gstate.failed_alignment is not None:
            pk.gstate = pk.gstate.located(pk.branch_surface_id)
        # Keep the unfiltered distances while observation-only steps leave the rays on the same leg.
        plane_times: Array | None = None
        sphere_times: Array | None = None
        rim_times: Array | None = None
        sag_times: dict[int, Array] = {}
        # (on the same leg too: the sag surfaces' hits and entry bounds ``_other_times`` computed)
        sag_hits: dict[int, tuple[Array, Array, Hits]] = {}
        sag_entries: dict[int, Array] = {}
        while True:
            if pk.pending_observers and self.observations.pending_crossings(pk):
                return
            if not self.schedule.take_step(pk.path_id, pk.src.source_id):  # the step budget is spent: the path stops here
                straight.to_cursor(self.paths, self.power, pk)
                self._finish(pk, TRACE_BUDGET, None)
                return
            if pk.medium in self.scene.gradients:  # (in a GRIN rod: one closed-form leg to the end face ahead, then that face)
                if self.grin.advance(pk):
                    return
                continue
            n_rays = pk.o.shape[0]
            times = np.full((len(surfaces), n_rays), np.inf)
            if self._planes is not None:
                if plane_times is None:
                    plane_times = self._planes.times(pk.o, pk.d, cfg)
                times[self._plane_ids] = plane_times
            if self._spheres is not None:
                if sphere_times is None:
                    sphere_times = self._spheres.times(pk.o, pk.d, cfg)
                times[self._sphere_ids] = sphere_times
            if self._rims is not None:
                if rim_times is None:
                    rim_times = self._rims.apply(times[self._rim_ids], pk.o, pk.d, cfg)
                times[self._rim_ids] = rim_times
            culled = self._other_times(pk, times, sag_times, sag_hits, sag_entries) if self._other_ids else []
            times[:, ~pk.alive] = np.inf
            if pk.leg_crossed:  # (planes the chief ray crossed on this leg: no ray meets them again before the leg ends)
                times[list(pk.leg_crossed)] = np.inf
            if pk.passes_owner is not None:  # light beside an element: none of its surfaces is met on this pass
                times[self._owners == pk.passes_owner] = np.inf
            if pk.lens is not None:
                self.light_beside.pass_shaded(pk, times, self._owners)
            if self._area_planes:
                bounds.off_area_far(self.index, self._area_planes, pk, times)
            if pk.chief_obstructed and self._filled:
                obstruction.filled_chief(self.cfg, self._filled, pk, times)
            self.straight.set_blocking(pk, times)
            if pk.chief_obstructed and self.footprint_bounds.annulus_diverges(pk, times):
                return
            if self._watch and pk.power_bound_W is None:  # (also for a beam that leaves the scene: its tail may still meet a rated element on the way)
                self.footprint_bounds.beside(pk, times, float(np.min(times[:, 0])))
            if self._starts_in and self._leaves_through_side(pk, times):
                straight.to_cursor(self.paths, self.power, pk)
                self._finish(pk, LEFT_THROUGH_SIDE, None)
                return
            if not surfaces or not np.isfinite(times[:, 0]).any():
                self._leg_end(pk, times, pk.leg_crossed, None, None)
                # the beam leaves the scene: a pupil ray a surface stops or turns on the way leaves the beam there
                _t, nearest = self.straight.first_blocking(times, pk.leg_crossed)
                diverged = pk.alive & (nearest >= 0)
                self.footprint_bounds.turned_on_the_way(pk, None)
                self.footprint_bounds.rays_turned(pk, diverged, nearest, None, math.inf)
                if self.recorder is not None and bool(diverged.any()):
                    rays = np.flatnonzero(diverged)
                    self.recorder.pupil_rays_diverged(pk, rays, tuple(surfaces[int(nearest[r])].surface_id for r in rays),
                                                      np.ones(rays.size, dtype=bool))
                pk.alive = pk.alive & ~diverged
                straight.to_cursor(self.paths, self.power, pk)
                self._segment(pk, None, None, None, None)
                if self.recorder is not None:
                    self.recorder.packet_advanced(pk, None)
                self._finish(pk, ESCAPED, None)
                return
            crossing, lead = crossing_group(self.index, int(np.argmin(times[:, 0])), times, self.cfg)
            if lead is None:
                if self.observations.observation_event(pk, crossing, times):
                    return
                continue
            # A physical surface closes the straight leg, including the path through a central obstruction.
            known = {i: sag_hits[i][2] for i in crossing if i in sag_hits and sag_hits[i][0] is pk.o and sag_hits[i][1] is pk.d}
            # Compare with the original candidate rows, before filtering dead rays, owners or obstructions.
            if sphere_times is not None or rim_times is not None:
                for i in crossing:
                    cap_t = sphere_times[self._sphere_rows[i]] if sphere_times is not None and i in self._sphere_rows else None
                    rim_t = rim_times[self._rim_rows[i]] if rim_times is not None and i in self._rim_rows else None
                    if cap_t is not None or rim_t is not None:
                        known[i] = intersect_candidate(surfaces[i], pk.o, pk.d, cfg, cap_t=cap_t, rim_t=rim_t)
            plane_times = sphere_times = rim_times = None
            if sag_times or sag_entries:
                sag_times.clear()
                sag_hits.clear()
                sag_entries.clear()
            coincident = len(crossing) > 1
            chief_s = crossing[0]
            surf = surfaces[chief_s]
            hits = [self.obstruction.hits(pk, i, known.get(i)) for i in crossing]
            h = hits[0]
            # every ray advances to the physical surface; coincident planes sample it on the way
            crossing_times = hits[-1].t
            stays, nearest, _t = self.straight.stays(pk, times, crossing, lead)
            # the straight leg ends at this surface: the observation planes part of the beam crosses on it, before that
            # surface, while the chief ray does not
            lead_hit = hits[-1]
            self._leg_end(pk, times, (*pk.leg_crossed, *crossing[:-1]), (lead_hit.point[0], lead_hit.normal[0], float(lead_hit.t[0])),
                          surfaces[lead].surface_id, lead)
            if not coincident and not pk.chief_obstructed and self.obstruction.obstructs(pk, surf, h):
                if culled:
                    self._complete_times(pk, times, culled)
                if self.obstruction.obstruct(pk, surf, h, times, chief_s):
                    return
                continue
            pk.beside = None
            if self._follows_beside and self.light_beside.applies(pk, surfaces[lead], lead_hit):
                if culled:
                    self._complete_times(pk, times, culled)
                pk.beside = self.light_beside.find(pk, surfaces[lead], lead_hit, times, lead)
            diverged = pk.alive & ~stays
            self.footprint_bounds.rays_turned(pk, diverged, nearest, lead, float(lead_hit.t[0]))
            if self.recorder is not None and bool(diverged.any()):
                rays = np.flatnonzero(diverged)
                self.recorder.pupil_rays_diverged(pk, rays, tuple(
                    surfaces[int(nearest[r])].surface_id if nearest[r] >= 0 else None for r in rays),
                    np.isfinite(hits[-1].t[rays]) & hits[-1].inside[rays])
            pk.facet_diverged = clipping.facet_diverged(self.scene, pk, diverged, nearest, surfaces[lead])
            if surfaces[lead].facet is None:
                parted = self._geometric_divergence(pk, surfaces[lead], diverged)
                if parted is not None:  # (every sample parted: the power the reference ray goes on with is not computed)
                    straight.to_cursor(self.paths, self.power, pk)
                    self._finish(pk, parted, None)
                    return
            met = self.clipping.met_beside_chief(pk, diverged, nearest, lead, hits[-1])
            self.footprint_bounds.tail_beside_chief(pk, lead, hits[-1], met)
            pk.alive = pk.alive & ~diverged
            step_t = straight.advance_to_surface(self.paths, self.power, pk, hits[-1], surf)
            crossing_alive = pk.alive.copy()
            first_arrival = len(self.out.arrivals)
            counted_here: list[int] = []  # (the planes of this crossing that counted an arrival: they read the power here)
            for ordinal, (si, hit) in enumerate(zip(crossing, hits)):
                observed = surfaces[si]
                if ordinal:
                    self._segment(pk, pk.o[0], pk.o[0], 0.0, observed,
                                  w_start=_max_radius(pk), w_end=_max_radius(pk))
                if coincident:
                    pk.alive = crossing_alive & np.isfinite(hit.t)
                physical = observed.interaction.kind != "observe"
                held = None
                if coincident and not physical:
                    # the plane samples each ray where it crosses the plane, not where it meets the (tilted or curved) surface
                    held = (pk.o, pk.opl, pk.length, pk.gpl, pk.gdd, pk.dispersive, pk.segment_mm)
                    on_plane = pk.alive & np.isfinite(hit.t)
                    # (the difference only where the ray is on the plane: a dead ray's times may both be inf, inf - inf)
                    dt = np.zeros(np.broadcast(hit.t, crossing_times).shape)
                    np.subtract(hit.t, crossing_times, out=dt, where=on_plane)
                    pk.o = np.where(on_plane[:, None], hit.point, pk.o)
                    pk.opl, pk.length = path_lengths_after(pk.opl, pk.length, straight.ray_index(pk), dt)
                    self._advance_group(pk, float(dt[0]))
                if self.recorder is not None:
                    self.recorder.packet_advanced(pk, observed.surface_id)
                self.out.trace_events.append({"path": pk.path_id, "surface": observed.surface_id,
                                              "t": step_t if ordinal == 0 else 0.0})
                # The allowance counts interactions, not free propagation. Record the arrival at
                # the next optic in both path segments and ray data, then stop before interacting.
                if physical and self.schedule.interaction_spent(pk.interactions):
                    self._interaction_limit(pk)
                    return
                if physical:
                    # a new straight leg starts at the surface (for the branches it makes too); its coincident planes lie at
                    # that start: crossed (``StraightPropagation.stays``), and crossed again by a beam leaving toward their incident side
                    pk.leg_crossed, pk.leg_partial = tuple(counted_here), ()
                    if coincident:
                        pk.pending_observers = tuple((i, float(dot(pk.d[0], surfaces[i].normal)), lead) for i in crossing[:-1])
                    arriving_d, arriving_W, marked = pk.d[0].copy(), pk.chief_power(), self.out.arrivals[first_arrival:]
                elif coincident:
                    pk.coincidence = self.straight.arriving(pk, observed, hit, surfaces[lead], lead_hit)
                terminated = self._interact(pk, observed, hit)
                pk.coincidence = None
                if physical and coincident:
                    self._settle_surface_event(pk, observed, lead_hit, arriving_d, arriving_W, terminated, marked)
                elif coincident and terminated is None and self.out.arrivals and self.out.arrivals[-1].counted:
                    counted_here.append(si)
                if coincident and terminated is None and not physical:
                    pk.alive = crossing_alive.copy()
                if self.recorder is not None:
                    self.recorder.packet_interacted(pk)
                if held is not None and terminated is None:  # back to the surface the rays go on to
                    pk.o, pk.opl, pk.length, pk.gpl, pk.gdd, pk.dispersive, pk.segment_mm = held
                if terminated is not None:
                    self._finish(pk, terminated, observed.surface_id)
                    return
                if physical:  # observation planes are virtual: they never use the per-path interaction budget
                    pk.passes_owner, pk.lens, pk.shaded = None, None, ()
                    pk.interactions += 1

    def _leaves_through_side(self, pk: _Packet, times: Array) -> bool:
        """Whether light still in the element its source stands in has left it through its side: the next optical surface ahead
        is not one of the element's (or there is none), and the next observation plane, if any, does not lie in the element's
        medium. Its fate is not known (``LEFT_THROUGH_SIDE``). ``times``: the step's, whose chief-ray column decides."""
        home = self._starts_in.get(pk.src.source_id)
        if home is None or pk.medium != pk.src.medium or any(step.rpartition(":")[2] == "refract" for step in pk.lineage):
            return False
        ahead = times[:, 0]
        optics = np.where(self._optics, ahead, np.inf)
        k = int(np.argmin(optics)) if optics.size else -1
        if k >= 0 and np.isfinite(optics[k]) and self._owners[k] == home:
            return False
        nearest = int(np.argmin(ahead)) if ahead.size else -1
        if nearest >= 0 and np.isfinite(ahead[nearest]) and not self._optics[nearest] \
                and self.scene.surfaces[nearest].interaction.observation_medium == pk.medium:
            return False
        self._issue(make_issue(
            ErrorCode.OUT_OF_MODEL_SCOPE, Status.WARNING,
            f"light of source {pk.src.source_id} leaves {home} through its side, which the scene does not describe: it is not followed, and "
            "whether it reaches a plane is not known", location=f"component:{home}", path_id=pk.path_id, cause=LEFT_THROUGH_SIDE,
            suggested_action="describe the side as surfaces of the element (a SURFACE_SET) if the light it returns or passes matters"))
        return True

    def _other_times(self, pk: _Packet, times: Array, sag_times: dict[int, Array], sag_hits: dict[int, tuple[Array, Array, Hits]],
                     sag_entries: dict[int, Array]) -> list[int]:
        """Fill the rows of ``times`` of the surfaces that are neither planes nor spheres (``_other_ids``: sag surfaces) for
        this step, from the rows already computed on this leg (``sag_times``; the rays have not moved) or by ``intersect``.
        Returns the surfaces whose rows it left ``inf`` (``_cull_far_surfaces``), which ``_complete_times`` computes.

        A surface ``_cullable`` holds is left out when, for every live ray, its lower bound there (``sag_entry_times``, kept
        in ``sag_entries`` for the leg) is ``inf`` (then so is the exact parameter) or exceeds ``U + ray_min_advance_mm``:
        ``U`` is the ray's least parameter over the physical surfaces whose rows are exact so far -- planes, spheres, the
        other sag surfaces, then each surface computed here, nearest chief-ray bound first --, leaving out those of an
        element the packet passes beside (``_trace`` sets their rows ``inf``). The exact parameter of every live ray there
        is then ``inf`` or more than ``ray_min_advance_mm`` beyond the ray's nearest physical surface: never the ray's first
        surface that stops or turns it, never the chief ray's next physical surface nor within ``ray_min_advance_mm`` of it
        (the coincidence window, ``decisions.coincident_crossing``) -- all ``_trace`` reads of it but in
        ``Obstruction.obstruct`` (``_trace``). The rule is checked again at every step, so nothing rests on which rays live
        on later steps of the leg. A NaN bound leaves out nothing; with no live ray every row is ``inf`` anyway. An
        obstructed packet (``chief_obstructed``: ``filled_chief`` and ``annulus_diverges`` read the rows of every surface)
        computes every row.

        The exact rows and hits of every sag surface but a two-variable one (whose solves count in the solver statistics,
        ``SolverStats``) are kept for the leg: the crossing reuses the hits of the surface it meets (``Obstruction.hits``),
        computed by the same ``intersect`` from the same ray arrays."""
        cfg, surfaces = self.cfg, self.scene.surfaces
        cull = self._cull_far_surfaces and bool(self._cullable) and not pk.chief_obstructed
        pending: list[int] = []
        for si in self._other_ids:
            distances = sag_times.get(si)
            if distances is None:
                if cull and si in self._cullable:
                    pending.append(si)
                    continue
                surface = surfaces[si]
                hits = intersect(surface, pk.o, pk.d, cfg)
                distances = hits.t
                if surface.freeform is None:  # freeform solves contribute to the recorded solver statistics
                    sag_times[si] = distances
                    if self._cull_far_surfaces:
                        sag_hits[si] = (pk.o, pk.d, hits)
            times[si] = distances
        if not pending:
            return []
        exact = self._physical if pk.passes_owner is None else self._physical & (self._owners != pk.passes_owner)
        # (the rows not filled yet are still ``inf``: the least over the physical rows is that over the exact ones)
        nearest = np.min(times[exact], axis=0) if bool(exact.any()) else np.full(pk.o.shape[0], np.inf)
        for si in pending:
            if si not in sag_entries:
                sag_entries[si] = sag_entry_times(surfaces[si], pk.o, pk.d, cfg)

        def chief_entry(si: int) -> tuple[float, int]:
            first = float(sag_entries[si][0])
            return (first if first == first else -math.inf, si)

        culled: list[int] = []
        alive = pk.alive
        for si in sorted(pending, key=chief_entry):
            entry = sag_entries[si]
            if bool(np.all(((entry == np.inf) | (entry > nearest + cfg.ray_min_advance_mm))[alive])):
                culled.append(si)  # (its row stays ``inf``)
                continue
            hits = intersect(surfaces[si], pk.o, pk.d, cfg)
            times[si] = sag_times[si] = hits.t
            sag_hits[si] = (pk.o, pk.d, hits)
            if exact[si]:
                nearest = np.minimum(nearest, hits.t)
        return culled

    def _complete_times(self, pk: _Packet, times: Array, culled: list[int]) -> None:
        """Put the exact rows of the surfaces ``_other_times`` left out this step into ``times`` (masked as ``_trace`` masks
        every row: ``inf`` for retired rays; an element the packet passes beside keeps ``inf``), and form the step's
        blocking view of it again (``StraightPropagation.set_blocking``): the table every reader sees with
        ``_cull_far_surfaces`` False. The rays have not moved or retired since the step's table was built."""
        surfaces = self.scene.surfaces
        for si in culled:
            if pk.passes_owner is not None and surfaces[si].owner_id == pk.passes_owner:
                continue
            times[si] = intersect(surfaces[si], pk.o, pk.d, self.cfg).t
            times[si, ~pk.alive] = np.inf
        self.straight.set_blocking(pk, times)

    def _settle_surface_event(self, pk: _Packet, surf: SurfaceG, h: Hits, arriving_d: Array, arriving_W: float, terminated: str | None,
                              marked: list[ArrivalRecord]) -> None:
        """What the chief ray did at the surface, for the arrivals of the planes through its hit point (they sampled the beam
        before it acted): a chief ray that left on the side it came from (a mirror, total internal reflection) was reflected,
        so was one a coated refracting face sent back more of than it passed; a mirror's back side or a stop's plate stopped it."""
        normal = h.normal[0]
        event = None
        if float(dot(arriving_d, normal)) * float(dot(pk.d[0], normal)) < 0.0:
            event = "REFLECTIVE"
        elif terminated in (BLOCKED_BACK, CLIPPED):
            event = "ABSORBING"
        elif surf.interaction.kind == "refract" and surf.interaction.coating is not None and pk.chief_power() < 0.5 * arriving_W:
            event = "REFLECTIVE"
        if event is None:
            return
        for rec in marked:
            if rec.coincidence is not None and rec.coincidence.event != "ABSORBING":
                rec.coincidence = replace(rec.coincidence, event=event)

    def _interaction_limit(self, pk: _Packet) -> None:
        """End a path that met ``max_interactions_per_path`` physical surfaces (the guard against endless cavity loops;
        observation planes do not count). Its remaining power is not followed (the ledger's ``INTERACTION_LIMIT``): the
        trace is incomplete there, so the issue is ``UNKNOWN`` and so is every result that light could still change."""
        self._issue(self.schedule.interaction_issue(pk.path_id, pk.src.source_id, pk.chief_power(), float(pk.length[0]), pk.power_bound_W))
        self._finish(pk, MAX_INTERACTIONS, None)

    def _segment(self, pk: _Packet, start: Array | None, end: Array | None, length: float | None, surf: SurfaceG | None,
                 *, power_start: float | None = None, w_start: float | None = None, w_end: float | None = None) -> None:
        if start is None:
            start = pk.o[0]
        p_start = pk.chief_power() if power_start is None else power_start
        known = pk.power_bound_W is None
        pk.segments.append(
            RaySegment(
                start_mm=tuple(float(v) for v in start), end_mm=None if end is None else tuple(float(v) for v in end),  # type: ignore[arg-type]
                length_mm=length, medium_id=pk.medium, refractive_index=pk.n,
                optical_path_length_mm=None if length is None else pk.n * length, power_start_W=p_start if known else None,
                power_end_W=pk.chief_power() if known else None, end_surface_id=None if surf is None else surf.surface_id,
                beam_radius_start_mm=w_start, beam_radius_end_mm=w_end,
                crystal_mode=None if pk.crystal is None else uniaxial.MODE_NAMES[pk.crystal.mode],  # type: ignore[arg-type]
            )
        )

    def _end_event(self, pk: _Packet, event: str, aoi_deg: float | None = None) -> None:
        if pk.segments:
            seg = pk.segments[-1]
            pk.segments[-1] = seg.model_copy(update={"end_event": event, "angle_of_incidence_deg": aoi_deg})

    def _interact(self, pk: _Packet, surf: SurfaceG, h: Hits) -> str | None:
        """Apply the surface interaction. Returns a termination reason (the path ends) or ``None`` (continues)."""
        inter = surf.interaction
        if pk.gstate.limit is not None and pk.gstate.limit.at is None:  # (a branch: the limit was exceeded where it began)
            pk.gstate = pk.gstate.located(pk.branch_surface_id or pk.src.source_id)
        plane_normal = interfaces.chief_plane_normal(surf, h)
        chief_cos = abs(float(dot(pk.d[0], plane_normal)))

        p_in = pk.chief_power()
        if inter.kind != "observe":
            self._close_segment(pk, surf)
            if pk.power_bound_W is None:  # (the exposures read the ledger's unknown power for a branch without one)
                self._record_hit(pk, surf, h, p_in)
            aperture = self.clipping.apply(pk, surf, h, plane_normal, chief_cos, p_in, self.obstruction)
            if isinstance(aperture, str):
                return aperture
            h, plane_normal, chief_cos = aperture

        if inter.negative_response is not None:
            # Select by incidence on the local normal before weighing polarization, phases and energy.
            from_positive = float(dot(pk.d[0], h.normal[0])) < 0.0
            inter = inter.from_side(from_positive)
            if pk.segments:
                pk.segments[-1] = pk.segments[-1].model_copy(
                    update={"mirror_incidence_side": "positive" if from_positive else "negative"})
        if pk.polarization_open and (interfaces.weighs_polarization(inter, incidence_deg(chief_cos, pk.d[0], plane_normal))
                                     or crystal_optics.crystal_face(self.scene, surf)):
            self._open_power(pk, surf)
        if pk.crystal is not None and inter.kind not in ("refract", "observe"):
            return crystal_optics.crystal_meets(self.paths, self.power, pk, surf, inter)
        handler = {
            "refract": self._do_refract, "mirror": self.interfaces.mirror, "thin_lens": self.thin_elements.thin_lens,
            "beam_splitter": self.interfaces.split, "polarizer": self.thin_elements.polarizer, "retarder": self.thin_elements.retarder,
            "absorber": self.transmission.absorb, "aperture_stop": self.transmission.aperture_stop, "observe": self._do_observe,
            "neutral_density": self.transmission.neutral_density, "faraday_rotator": self.thin_elements.faraday_rotator,
            "diffraction_grating": self.grating.diffract, "complex_transmission": self.transmission.complex_transmission,
            "modulator": self._do_modulator,
        }[inter.kind]
        p_before = pk.chief_power()
        self.power.children_W, self.power.losses, self.power.detail = 0.0, {}, ""
        annulus_before = int((pk.alive & pk.pupil_mask()).sum()) if pk.chief_obstructed else 0
        if inter.scatter is not None:  # (a rough surface: its scattered share leaves first, optics/rays/scatter.py)
            self.transmission.scatter_off(pk, surf, h, inter)
        termination = handler(pk, surf, h, inter)
        pk.gstate = pk.gstate.located(surf.surface_id)  # (an accuracy limit first exceeded here)
        self._record_interaction_loss(pk, surf, inter.kind, p_before)
        if termination is None and pk.chief_obstructed and inter.kind != "observe":
            left = int((pk.alive & pk.pupil_mask()).sum())
            if left < annulus_before:  # the interaction retired rays of the annulus (other side, TIR, grazing, coating range)
                return self.clipping.annulus_not_followed(
                    pk, surf, f"{annulus_before - left} of {annulus_before} pupil rays diverge from the reference interaction",
                    pupil_rays_cut=annulus_before - left, pupil_rays_live=annulus_before)
        return termination

    def _geometry_orders(self) -> bool:
        """Whether a grating's orders of unknown power are followed as geometry and its passes reported: for a traced beam. A
        probe's light of unknown fate may reach anything, and an extended emitter's rays have nothing to report per ray."""
        return not self.bounding

    def _spent(self, pk: _Packet) -> bool:
        """The path ends at the power floor: its power is known and at or below it (a branch whose power is not known is
        followed whatever it may carry)."""
        return pk.power_bound_W is None and pk.chief_power() <= self.cfg.power_epsilon_W

    def _open_power(self, pk: _Packet, surf: SurfaceG) -> None:
        """A beam of known power and unknown polarization meets a surface whose share depends on it: its power goes to the
        ledger's ``UNMODELLED_RESPONSE`` and from here on is not known, at most what it is now."""
        power = pk.chief_power()
        key = (surf.surface_id, pk.wavelength_nm, "polarization")
        if key not in self._grating_reported:
            self._grating_reported.add(key)
            self._issue(make_issue(ErrorCode.GRATING_RESPONSE_UNAVAILABLE, Status.UNKNOWN,
                                   "Power after this polarization-dependent surface is unknown because the grating response "
                                   "omits the relative phase of the TE and TM components.",
                                   location=f"surface:{surf.surface_id}", path_id=pk.path_id, wavelength_nm=pk.wavelength_nm, incident_power_W=power, reason="POLARIZATION"))
        self._flow(pk, SINK_UNMODELLED_RESPONSE, power, surf, "grating order of unknown polarization")
        pk.jones = np.zeros_like(pk.jones)
        pk.power_bound_W, pk.polarization_open = power, False
        pk.bulk_loss_unknown = False  # Jones has been cleared; preserve this bound, not its zero envelope.

    def _record_hit(self, pk: _Packet, surf: SurfaceG, h: Hits, p_in: float) -> None:
        """The beam arriving at a physical surface (``SurfaceHit``): power, Gaussian state, chief AOI on the local normal."""
        normal = h.normal[0]
        cos_aoi = min(1.0, abs(float(dot(pk.d[0], normal))))
        aoi = float(incidence_deg(cos_aoi, pk.d[0], normal))  # libm-free: the exposure results hold it (identical bits in every runtime)
        alive_pupil = np.zeros_like(pk.alive)
        alive_pupil[pk.pupil_slice()] = pk.alive[pk.pupil_slice()] & np.isfinite(h.t[pk.pupil_slice()])
        rays = np.flatnonzero(alive_pupil)
        self.out.surface_hits.append(SurfaceHit(
            surface_id=surf.surface_id, owner_id=surf.owner_id, path_id=pk.path_id, source_id=pk.src.source_id,
            spectral_index=pk.spectral_index, wavelength_nm=pk.wavelength_nm, power_W=p_in, gstate=pk.gstate,
            position=h.point[0].copy(), direction=pk.d[0].copy(), normal=np.array(normal, dtype=float), aoi_deg=aoi,
            cos_aoi=cos_aoi, chief_obstructed=pk.chief_obstructed, pupil_points=h.point[rays], pupil_directions=pk.d[rays],
            pupil_launch=self.pupil_cells.pupil_launch(pk, rays), lineage=tuple(pk.lineage), power_scope=pk.scope_behind(),
            surface_flat=surf.geometry == "plane" and not h.chief_on_wall,
            **self._hit_taken(pk), **self._hit_field(pk, float(pk.opl[0]))))

    @staticmethod
    def _hit_taken(pk: _Packet) -> dict[str, Any]:
        """For a ``SurfaceHit``: the surfaces that took a bounded share of the beam before it and their bound, where no
        other surface puts its power out of model scope (the beam's power is then an upper value of the light's)."""
        if not pk.taken_path_at or pk.power_scope or pk.power_bound_W is not None:
            return {}
        taken_W = correctly_rounded_sum(entry[1] for entry in pk.taken_path)
        return {"power_taken_at": pk.taken_path_at, "power_taken_upper_W": min(taken_W, pk.chief_power())}

    def _hit_field(self, pk: _Packet, opl_mm: float, *, step: float = 0.0) -> dict[str, Any]:
        """The ``SurfaceHit`` field and coherence entries of the packet's chief ray at a surface (optical path ``opl_mm``;
        ``step``: the chief ray's distance beyond the packet's position there, in its medium)."""
        gpl, gdd, dispersive = straight.group_after(self.library, pk, step)
        # (a hit beside a surface inside a dispersive medium: the spread of its unfinished segment is not bounded)
        spread = pk.spread if step == 0.0 or not straight.in_dispersive(self.library, pk) else None
        return {"jones": pk.jones[0].copy(), "e1": pk.e1[0].copy(), "e2": pk.e2[0].copy(), "opl_mm": opl_mm,
                "opl_defined": not pk.opl_undefined, "coherence_group": pk.src.coherence_group,
                "coherence_length_mm": line_coherence_length_mm(pk.src, pk.spectral_index),
                "group_opl_mm": gpl, "gdd_mm2": gdd, "dispersive": dispersive, "envelope_spread": spread,
                "delays": pk.delays}

    def _close_segment(self, pk: _Packet, surf: SurfaceG) -> None:
        """The packet meets a physical surface: the segment it travelled since the last one ends. Through a dispersive
        medium between two parallel planes it adds its ``plate_spread`` to the envelope delay's spread (otherwise the
        spread is no longer bounded); the next segment begins at this surface."""
        normal = (float(surf.normal[0]), float(surf.normal[1]), float(surf.normal[2])) if surf.geometry == "plane" else None
        if pk.spread is not None and pk.segment_mm != 0.0 and straight.in_dispersive(self.library, pk):
            start = pk.segment_normal
            group = straight.medium_group(self.library, pk)
            added: Spread | None = None
            # (an extraordinary wave's group index changes with its direction: the plate bound does not hold for it)
            extraordinary = pk.crystal is not None and pk.crystal.mode == uniaxial.EXTRAORDINARY
            if (not extraordinary and start is not None and normal is not None and group is not None and pk.gstate.valid and not pk.chief_obstructed
                    and abs(start[0] * normal[0] + start[1] * normal[1] + start[2] * normal[2]) >= 1.0 - PARALLEL_PLATE_TOL):
                d = pk.d[0]
                cos_chief = min(1.0, abs(float(d[0]) * normal[0] + float(d[1]) * normal[1] + float(d[2]) * normal[2]))
                slope = 0.0
                for q, axis in ((pk.gstate.qx, "x"), (pk.gstate.qy, "y")):
                    inverse = 1.0 / q
                    slope = max(slope, pk.gstate.radius(axis) * math.sqrt(inverse.real * inverse.real + inverse.imag * inverse.imag))
                ng, k2 = group
                added = plate_spread(abs(ng - pk.n), abs(k2), abs(pk.segment_mm), cos_chief, slope)
            pk.spread = add_spread(pk.spread, added)
        pk.segment_normal = normal
        pk.segment_surface = None if normal is not None else self._surface_index.get(surf.surface_id)
        pk.segment_start = surf.surface_id
        pk.segment_mm = 0.0

    def _advance_group(self, pk: _Packet, step: float) -> None:
        """Advance the chief ray's group optical path by ``step`` mm in its medium (``_Packet.gpl``)."""
        pk.gpl, pk.gdd, pk.dispersive = straight.group_after(self.library, pk, step)
        pk.segment_mm = pk.segment_mm + step

    def _power_not_computed(self, pk: _Packet, surf: SurfaceG | None, detail: str) -> None:
        """The power the packet carries from here on is not computed. Its present power goes once to the ledger's
        ``TERMINATED_OUT_OF_MODEL`` (light of unknown fate), its Jones vector to zero, and ``power_bound_W`` holds what it had
        (what passes a passive element is at most what arrives). The packet goes on as geometry: nothing more is booked
        for it (``_flow``; inside a handler too, so ``_record_interaction_loss`` books nothing after it), no power floor
        ends it (``_spent``), and every plane reads it with a null power and ``power_upper_bound_W``."""
        if pk.power_bound_W is None:
            power = pk.chief_power()
            self._flow(pk, SINK_TERMINATED_OUT_OF_MODEL, power, surf, detail)
            pk.power_bound_W = power
        pk.jones = np.zeros_like(pk.jones)
        pk.polarization_open = False

    def _not_computed(self, pk: _Packet, surf: SurfaceG, where: str, **ctx: Any) -> str | None:
        """A beam without a valid Gaussian state (``GAUSSIAN_SEVERE_TRUNCATION`` upstream, or another reason) whose power at
        ``where`` (a clear aperture, a plane's active area) the geometric pupil-sample basis does not give: every pupil
        sample is cut while the chief ray passes, no sample falls on the area, none is left, or the samples do not follow
        the beam's diffraction there (``ctx``: the numbers). The power that passes is not computed (the Gaussian integral
        needs a Gaussian): from here on the beam goes on as geometry with a power that is not known, at most what arrived
        (``_power_not_computed``). Returns ``None`` (the caller goes on and retires the rays the surface cuts). A beam whose
        power is already not known raises nothing more."""
        reason = pk.gstate.reason or ErrorCode.OUT_OF_MODEL_SCOPE
        if "diffraction_spread_mm" in ctx and pk.samples_unresolved is None:
            # (the first surface where the samples do not follow the diffraction: arrivals behind state their radius as an estimate)
            pk.samples_unresolved = (surf.surface_id, float(ctx["diffraction_spread_mm"]),
                                     GEOMETRIC_DIFFRACTION_RATIO * SQRT_TWO * float(ctx["pupil_rms_radius_mm"]), reason.value)
        if pk.power_bound_W is not None:
            return None
        if "diffraction_spread_mm" in ctx:
            why = (f"its pupil rays do not follow its diffraction within reach of {where} (it spreads "
                   f"{ctx['diffraction_spread_mm']:.3g} mm beyond them, against their rms radius of {ctx['pupil_rms_radius_mm']:.3g} mm)")
        elif ctx.get("pupil_rays_parted"):
            why = f"all {ctx['pupil_rays_parted']} of its live pupil rays part from it on {where}"
        elif ctx.get("pupil_rays_cut"):
            why = f"{where} cuts all {ctx['pupil_rays_cut']} of its live pupil rays"
        else:
            why = f"no pupil ray of it falls on {where}"
        power = pk.chief_power()
        if pk.gstate.failed_alignment is not None and not self.bounding:
            # A stop can be the first place the branch needs its Gaussian state.
            self._report_gaussian_state(pk, surf)
        self._issue(make_issue(
            reason, Status.OUT_OF_MODEL_SCOPE,
            f"the power of beam {pk.path_id} behind {surf.surface_id} is not computed, at most {power:.4g} W: {why}",
            location=f"surface:{surf.surface_id}", path_id=pk.path_id, power_upper_bound_W=power, untraced_power_W=power,
            reason_code=reason.value, **pk.gstate.issue_facts(surf.surface_id), **ctx,
            suggested_action="Read numerical_context.power_upper_bound_W and inspect the geometry with os-optics results rays RUN --path PATH_ID."))
        self._power_not_computed(pk, surf, TRUNCATED_NOT_FOLLOWED)
        return None

    def _record_interaction_loss(self, pk: _Packet, surf: SurfaceG, kind: str, p_before: float) -> None:
        """Ledger of one interaction: the power it removed from this path beyond what it handed to child paths, split into
        the parts the handler attributed (``self.power.losses``) and the rest (``INTERACTION_LOSS_SINKS`` of its kind)."""
        loss = p_before - pk.chief_power() - self.power.children_W
        for sink, power in self.power.losses.items():
            if power > 0.0:
                self._flow(pk, sink, power, surf, self.power.detail or kind)
                loss -= power
        if abs(loss) > self.cfg.energy_conservation_tol * p_before and kind in INTERACTION_LOSS_SINKS:
            self._flow(pk, INTERACTION_LOSS_SINKS[kind], loss, surf, kind)

    def _report_gaussian_state(self, pk: _Packet, surf: SurfaceG) -> None:
        g = pk.gstate
        if not g.valid and g.reason is not None:
            key = (pk.path_id, g.reason.value)
            if key not in self.power.gaussian_reported:
                self.power.gaussian_reported.add(key)
                details = g.issue_facts(surf.surface_id)
                if g.failed_alignment is not None:
                    pk.gstate = g.located(surf.surface_id)
                    details["suggested_action"] = g.failed_alignment.suggested_action
                self._issue(make_issue(g.reason, g.status, g.reason_text, location=f"surface:{g.failed_alignment_at or surf.surface_id}",
                                       path_id=key[0], **details))

    # Extension points shared by sampled, ghost and imaging traces.
    def _extinction(self, pk: _Packet, medium: str | None = None, wavelength_nm: float | None = None) -> float:
        return self.straight.extinction(pk, medium, wavelength_nm)

    def _leg_end(self, pk: _Packet, times: Array, crossed: tuple[int, ...], end: tuple[Array, Array, float] | None,
                 ends_at: str | None, end_si: int | None = None) -> None:
        return self.straight.leg_end(pk, times, crossed, end, ends_at, end_si, prefilter=self._prefilter_leg_ends)

    def _taken_before(self, pk: _Packet, times: Array, si: int, hit: Hits, t_block: Array,
                      nearest: NDArray[np.intp]) -> TakenShares:
        return self.observations.taken_before(pk, times, si, hit, t_block, nearest)

    def _clipped_branch(self, pk: _Packet, surf: SurfaceG, h: Hits, chief_cos: float, p_in: float) -> None:
        return self.clipping.clipped_branch(pk, surf, h, chief_cos, p_in)

    def _geometric_divergence(self, pk: _Packet, surf: SurfaceG, diverged: NDArray[np.bool_]) -> str | None:
        return clipping.geometric_divergence(self.bounding, self.power, pk, surf, diverged)

    def _geometric_cut(self, pk: _Packet, surf: SurfaceG, h: Hits, cut: NDArray[np.bool_], p_in: float) -> str | None:
        return self.clipping.geometric_cut(pk, surf, h, cut, p_in)

    def _report_clip(self, pk: _Packet, surf: SurfaceG, h: Hits, chief_cos: float, *,
                     promoted: dict[str, Any] | None = None) -> None:
        return clipping.report_clip(self.power, pk, surf, h, chief_cos, promoted=promoted)

    def _live_coating(self, pk: _Packet, surf: SurfaceG, coating: CoatingEvaluator, aoi_deg: Array,
                      *, mirror_side: str | None = None) -> CoatingCoefficients | None:
        return self.interfaces.live_coating(pk, surf, coating, aoi_deg, mirror_side=mirror_side)

    def _do_refract(self, pk: _Packet, surf: SurfaceG, h: Hits, inter: InteractionG) -> str | None:
        return self.interfaces.refract(pk, surf, h, inter)

    def _do_modulator(self, pk: _Packet, surf: SurfaceG, h: Hits, inter: InteractionG) -> str | None:
        return self.modulator.interact(pk, surf, h, inter)

    def _do_observe(self, pk: _Packet, surf: SurfaceG, h: Hits, inter: InteractionG) -> str | None:
        return self.observations.observe(pk, surf, h, inter)
