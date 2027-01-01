"""Independent equal-area rays for the optional ghost sensor measurement.

SampleTracer finds the next surface and handles intersections, extinction, refraction, Jones transport and branching.
A sensor replaces only the selected virtual monitor in this scene. It records incident light before each reflection.
The entrance mask and the direct-stop mask keep the launch index, including for ghosts born upstream of the stop.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from ..config import NumericalConfig
from ..contracts.ghosts import GhostRadiometryV1, GhostRequestV1
from ..contracts.materials import ConstantCoating
from ..errors import ErrorCode, Status
from ..math.exact_trig import incidence_deg
from ..math.vectors import dot
from ..optics import apertures
from ..optics.materials.coatings import CoatingCoefficients, CoatingEvaluator
from ..optics.materials.library import MaterialLibrary
from ..optics.rays.emitter_samples import global_samples
from ..optics.rays.records import (
    ABSORBED, CLIPPED, COATING_RANGE, DETECTED, REFLECTION_EVENTS, SINK_BULK_ABSORPTION,
    SINK_COATING_ABSORPTION, SINK_UNTRACED_REFLECTION, SINK_UNTRACED_TRANSMISSION, UNKNOWN_FATE_SINKS,
)
from ..optics.rays.sampled import SampleTracer
from ..optics.rays.scheduler import TraceScheduler
from ..optics.rays.tracer import _Packet
from ..optics.surfaces import Hits
from ..scene.model import EmitterG, InteractionG, Scene, SourceG, SurfaceG
from ..validation.coating_use import OUTSIDE_VALIDITY, OUTSIDE_WAVELENGTH, is_air, judge
from .ghost_trace import BELOW_FLOOR, BOUNCE_LIMIT

Pixel = tuple[int, int]
Route = tuple[tuple[str, str], ...]


@dataclass
class Samples:
    """One line and Jones component. Each position carries the same launch power."""

    launched: int = 0
    entrance: dict[int, float] = field(default_factory=dict)
    stop: set[int] = field(default_factory=set)
    hits: list[tuple[int, Route, Pixel, float]] = field(default_factory=list)
    failures: set[str] = field(default_factory=set)
    losses: dict[str, float] = field(default_factory=dict)
    # Per face and incident medium, the extrema over the actual calls to the coating evaluator.
    responses: dict[tuple[str, str, str], dict[str, list[float]]] = field(default_factory=dict)


def sensor_scene(scene: Scene, monitor: str, spec: GhostRadiometryV1, cfg: NumericalConfig) -> tuple[Scene, SurfaceG]:
    """Install a planar specular return with a black surround. Keep the original monitor for its acceptance."""
    plane = next(s for s in scene.surfaces if s.interaction.observation_id == monitor)
    response = spec.sensor_reflectance
    if isinstance(response, float):
        response = ConstantCoating(reflectance_s=response, reflectance_p=response, transmittance_s=0, transmittance_p=0)
    # The p axis of the outgoing (s, d x s) basis is reversed at normal incidence.
    mirror = InteractionG("mirror", reflective_side="both", coating=CoatingEvaluator(response, cfg), phase_p=math.pi)
    surfaces = [replace(s, interaction=mirror) if s is plane else s for s in scene.surfaces]
    return replace(scene, surfaces=surfaces, sources=[], emitters=[]), plane


def pixel_of(spec: GhostRadiometryV1, u: float, v: float) -> Pixel | None:
    """Cell on the full-pitch sensor. The low edges are included, the high edges excluded."""
    model = spec.detector
    assert model.pixel_pitch_mm is not None and model.pixel_count is not None
    u0, v0 = model.center_uv_mm or (0.0, 0.0)
    nu, nv = model.pixel_count
    du, dv = model.pixel_pitch_mm
    x, y = (u - u0) / du + 0.5 * nu, (v - v0) / dv + 0.5 * nv
    return (int(x), int(y)) if 0.0 <= x < nu and 0.0 <= y < nv else None


def _route(pk: _Packet) -> Route:
    # Here every physical reflection counts (including TIR and a return from the sensor). Parity alone never scores a hit.
    return tuple((face, event) for face, _, event in (entry.rpartition(":") for entry in pk.lineage)
                 if event in REFLECTION_EVENTS)


def _declared_range(coating: CoatingEvaluator, wavelength: float, aoi: float, n: float) -> str | None:
    declared = coating.declared_validity
    if declared is None:
        return None
    if declared.aoi_reference == "AIR_EQUIVALENT" and not is_air(n):
        angle = math.radians(aoi)
        return judge(angle, angle, n, declared, wavelength)[1]
    if not declared.min_deg - declared.slack_deg <= aoi <= declared.max_deg + declared.slack_deg:
        return OUTSIDE_VALIDITY
    bands = declared.wavelength_bands_nm
    if bands and not any(lo <= wavelength <= hi for lo, hi in bands):
        return OUTSIDE_WAVELENGTH
    return None


class GhostSampleTracer(SampleTracer):
    """A single spectral line and one polarization component, with the study's shared branch and step budgets."""

    def __init__(self, scene: Scene, plane: SurfaceG, library: MaterialLibrary, cfg: NumericalConfig,
                 request: GhostRequestV1, schedule: TraceScheduler[_Packet], spectral_index: int) -> None:
        super().__init__(scene, library, cfg)
        assert request.radiometry is not None
        self.spec = request.radiometry
        self._spectral_index = spectral_index
        self.plane = plane
        self.max_order = request.max_bounce_order
        self.schedule = schedule
        self.sampled.step_budget = schedule.max_trace_steps
        self.samples = Samples()
        self.floor_W = scene.emitters[0].power_W * request.relative_power_floor / self.spec.sample_count
        self._coatings = {
            entry.surface_id: (CoatingEvaluator(entry.from_positive, cfg), CoatingEvaluator(entry.from_negative, cfg))
            for entry in self.spec.coatings
        }

    def measure(self, source: SourceG) -> Samples:
        emitter = self.scene.emitters[0]
        launch = replace(global_samples(emitter), jones=np.tile(source.jones, (emitter.sample_count, 1)))
        self.samples.launched = self.run_samples(pupil_samples=launch).lines[0].launched
        for issue in self.out.issues:
            if issue.status in (Status.FAIL, Status.UNKNOWN, Status.OUT_OF_MODEL_SCOPE) or issue.code == ErrorCode.BULK_LOSS_NOT_ESTABLISHED:
                self.samples.failures.add(issue.code.value)
        for flow in self.out.power_flows:
            if flow.kind in UNKNOWN_FATE_SINKS and flow.power_W > 0:
                self.samples.failures.add(flow.kind)
            if flow.kind == SINK_UNTRACED_REFLECTION:
                self._loss(BOUNCE_LIMIT, flow.power_W)
            elif flow.kind == SINK_UNTRACED_TRANSMISSION:
                self._loss("SENSOR_TRANSMISSION", flow.power_W)
            elif flow.kind in (SINK_BULK_ABSORPTION, SINK_COATING_ABSORPTION):
                sensor = flow.kind == SINK_COATING_ABSORPTION and flow.surface_id == self.plane.surface_id
                self._loss("SENSOR_RESIDUAL" if sensor else flow.kind, flow.power_W)
        if self.sampled.budget_reached:
            self.samples.failures.add("PATH_BUDGET")
        return self.samples

    def _packet(self, emitter: EmitterG, j: int, *args, **kwargs) -> _Packet:
        # Keep the original spectral index in path IDs even though each temporary emitter has a single line.
        self._keep = False
        return super()._packet(emitter, self._spectral_index, *args, **kwargs)

    def _note_segment(self, *_args, **_kwargs) -> None:
        # No display paths or second pass over every segment. Scope checks here operate on live samples.
        return None

    def _loss(self, kind: str, power: float) -> None:
        if power > 0.0:
            self.samples.losses[kind] = self.samples.losses.get(kind, 0.0) + power

    def _spawn(self, pk: _Packet, surf: SurfaceG, kind: str, power_W: float) -> _Packet | None:
        if power_W <= self.floor_W:
            self._loss(BELOW_FLOOR, power_W)
            return None
        return super()._spawn(pk, surf, kind, power_W)

    def _live_coating(self, pk: _Packet, surf: SurfaceG, coating: CoatingEvaluator,
                      aoi_deg: np.ndarray, *, mirror_side: str | None = None) -> CoatingCoefficients | None:
        angle = float(aoi_deg[0])
        result = super()._live_coating(pk, surf, coating, aoi_deg, mirror_side=mirror_side)
        refusal = _declared_range(coating, pk.wavelength_nm, angle, pk.n)
        if refusal:
            self.samples.failures.add(refusal)
        key = (surf.surface_id, pk.medium, self._side)
        row = self.samples.responses.setdefault(key, {"data_aoi_deg": list(coating.aoi_range()),
                                                      "data_wavelength_nm": list(coating.wavelength_range())})
        values = {"aoi_deg": angle}
        if result is not None and result.held is not None:
            self.samples.failures.add(ErrorCode.COATING_OUT_OF_RANGE.value)
        elif result is not None and not refusal:
            rs, rp, ts, tp = (float(x[0]) for x in (result.rs, result.rp, result.ts, result.tp))
            values.update(R_s=rs, R_p=rp, T_s=ts, T_p=tp, A_s=max(0.0, 1 - rs - ts), A_p=max(0.0, 1 - rp - tp))
        for name, value in values.items():
            span = row.setdefault(name, [value, value])
            span[0], span[1] = min(span[0], value), max(span[1], value)
        return None if refusal else result

    def _do_refract(self, pk: _Packet, surf: SurfaceG, h: Hits, inter: InteractionG) -> str | None:
        # The kernel calls this only after the actual clear-aperture and mount tests.
        i = self._sample_index
        if i not in self.samples.entrance:
            if surf.surface_id != self.spec.first_surface_id:
                return CLIPPED
            self.samples.entrance[i] = pk.chief_power()
        route = _route(pk)
        if surf.surface_id == self.spec.stop_surface_id and not route:
            self.samples.stop.add(i)
        positive = float(dot(pk.d[0], h.normal[0])) < 0.0
        self._side = "positive" if positive else "negative"
        if surf.surface_id in self._coatings:
            # A replacement pair has no phase data. Do not retain phases belonging to the original coating.
            inter = replace(inter, coating=self._coatings[surf.surface_id][0 if positive else 1], phases=None)
        inter = replace(inter, trace_reflection=len(route) < self.max_order)
        term = super()._do_refract(pk, surf, h, inter)
        if term is None and pk.lineage[-1].endswith(":tir"):
            if inter.coating is not None:
                # The kernel's bare total-reflection rule cannot characterize a potentially absorbing coating here.
                self.samples.failures.add("COATED_TIR_NOT_CHARACTERIZED")
                return COATING_RANGE
            if len(route) >= self.max_order:
                self._loss(BOUNCE_LIMIT, pk.chief_power())
                return ABSORBED
        return term

    def _interact(self, pk: _Packet, surf: SurfaceG, h: Hits) -> str | None:
        if pk.power_bound_W is not None or set(pk.power_scope).difference(h.surface_id for h in pk.held):
            self.samples.failures.add("POWER_NOT_KNOWN")
        if surf.surface_id == self.plane.surface_id:
            return self._sensor(pk, surf, h)
        term = super()._interact(pk, surf, h)
        if (surf.interaction.kind == "aperture_stop" and surf.surface_id == self.spec.stop_surface_id
                and term is None and self._sample_index in self.samples.entrance and not _route(pk)):
            self.samples.stop.add(self._sample_index)
        return term

    def _sensor(self, pk: _Packet, surf: SurfaceG, h: Hits) -> str | None:
        if self._sample_index not in self.samples.entrance:
            return CLIPPED
        inter = self.plane.interaction
        if inter.observation_medium is not None and pk.medium != inter.observation_medium:
            self.samples.failures.add("SENSOR_MEDIUM_MISMATCH")
            return ABSORBED
        cell = pixel_of(self.spec, float(h.u[0]), float(h.v[0]))
        active = inter.active_aperture
        if cell is None or (active is not None and not apertures.inside(active, h.u, h.v, self.cfg.aperture_edge_tol_mm)[0]):
            return CLIPPED
        signed = float(dot(pk.d[0], surf.normal))
        self._side = "positive" if signed < 0.0 else "negative"
        route = _route(pk)
        half = inter.acceptance_half_angle_deg
        if half is None or float(incidence_deg(abs(signed), pk.d[0], surf.normal)) <= half:
            self.samples.hits.append((self._sample_index, route, cell, pk.chief_power()))
        # Acceptance restricts the scored incident power only. Every ray on the physical sensor can reflect.
        term = super()._interact(pk, surf, h)
        if term is None and len(route) >= self.max_order:
            self._loss(BOUNCE_LIMIT, pk.chief_power())
            return DETECTED
        if term is None and pk.chief_power() <= self.floor_W:
            self._loss(BELOW_FLOOR, pk.chief_power())
            return DETECTED
        return term


def launch_disc(source: SourceG, wavelength: float, power: float, spec: GhostRadiometryV1, radius_mm: float) -> EmitterG:
    return EmitterG(source.source_id, source.owner_id, source.position, source.direction, source.e1, source.e2,
                    ((wavelength, 1.0),), power, source.medium, "disc", radius_mm, radius_mm,
                    "COLLIMATED", spec.sample_count, spec.seed, polarization_component=source.polarization_component)
