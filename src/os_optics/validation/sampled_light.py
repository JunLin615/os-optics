"""The results of an extended emitter's sampled rays, from ``optics/rays/sampled.py``.

Each source line's rays have equal weight ``emitted / sample_count``. On a plane, a crossing counts when the ray lands on the
active area (the whole plane without one) inside the acceptance cone; ``power_W`` is the sum of the counted crossings' powers
and ``collection_fraction = power_W / emitted_W``. The estimate from the first half of the sequence (a stratified sample by
itself) stands next to it; their absolute difference is the sampling-error indication the results report.

Accounting (``sampled_reach``): the ledger holds every emitted watt (``emitted = sum of its sinks``). Light a ray leaves
behind at an interface whose reflection is not followed may still reach a plane. Only planes its outgoing cone may reach
are charged for that light. A plane that no ray of a line is counted on reads that line as a sampled zero
(``sampled_at_plane``: power 0.0, no counted crossing), whose resolution is one ray's weight: the plane's power is ``KNOWN``
with ``power_sampling_resolution_W`` beside it (never ``KNOWN_ZERO``: a finite number of rays does not prove a plane dark).
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from ..config import NumericalConfig
from ..contracts.detection import SampleEmission, SampleEmissionLine
from ..contracts.request import ProjectSnapshot
from ..contracts.results import PI_SR, SampledCrossings, SampledLightAtPlane, SampledSourceLine
from ..optics.materials.library import MaterialLibrary
from ..optics.rays.emitter_samples import SEQUENCE_ID
from ..optics.rays.sample_history import HistoryTracer, SampleHistory
from ..optics.rays.sampled import SampledLine, SampledRows, SampledTrace, SampleTracer
from ..optics.rays.records import SINK_SOURCE_NOT_DERIVED
from ..optics.rays.tracer import (
    PowerFlow,
    SourceInput,
    TraceObserver,
    TraceOutput,
)
from ..scene.model import EmitterG, Scene
from .held import held_basis
from .stopped_light import scattering_possible
from .turned_light import TurnedLight
from .untraced import SAMPLED_BRANCH, PlaneReach

_FULL_SPHERE_SR = 4.0 * PI_SR
_MM2_PER_M2 = 1e6


def trace_sampled_light(scene: Scene, library: MaterialLibrary, cfg: NumericalConfig, trace: TraceOutput, quad_rule,
                        recorder: TraceObserver | None = None) -> SampledTrace:
    """Trace the emitters' samples and add what they booked to ``trace``: inputs, ledger, issues, kept paths and surface hits,
    and one trace-hash event per line and plane (their rows are not events)."""
    policy = getattr(recorder, "sample_history_request", None)
    tracer: SampleTracer
    if isinstance(policy, SampleHistory):
        tracer = HistoryTracer(scene, library, cfg, history=policy, recorder=recorder, quad_rule=quad_rule)
    else:
        tracer = SampleTracer(scene, library, cfg, recorder=recorder, quad_rule=quad_rule)
    sampled = tracer.run_samples()
    trace.inputs.extend(tracer.out.inputs)
    trace.power_flows.extend(tracer.out.power_flows)
    trace.issues.extend(tracer.out.issues)
    trace.paths.extend(tracer.out.paths)
    trace.surface_hits.extend(tracer.out.surface_hits)
    for line in sampled.lines:
        trace.trace_events.append({"path": f"{line.source_id}#{line.spectral_index}", "launched": line.launched,
                                   "seed": line.seed, "steps": sampled.ray_steps})
    for (oid, source_id, j), rows in sorted(sampled.rows.items()):
        trace.trace_events.append({"path": f"{source_id}#{j}", "observe": oid, "crossings": len(rows.power_W),
                                   "power": float(np.sum(rows.power_W)), "u": float(np.sum(rows.u_mm)), "v": float(np.sum(rows.v_mm))})
    if recorder is not None:
        recorder.sampled_finished(sampled)
    return sampled


def underived_lines(record: SampleEmission) -> list[SampleEmissionLine]:
    """The lines a sample emits or may emit, by source line: its emitter's first, in their order, then those only light that is
    not traced may excite."""
    emitted = [line for line in record.lines if line.power_W > 0.0]
    possible = [line for line in record.lines if line.power_W == 0.0 and line.photons_per_excitation_photon > 0.0
                and (record.excitation_unbounded_reason or (line.power_max_W or 0.0) > 0.0)]
    return emitted + possible


def book_underived_emission(project: ProjectSnapshot, trace: TraceOutput) -> None:
    """Add to ``trace`` what each sample may emit beyond its traced emission (``SampleEmission.excitation_power_max_W``), as power its
    lines launch whose fate is not known (``SOURCE_NOT_DERIVED``). Where the upper end is open, mark the lines with the
    reason instead. A sample whose excitation may be 0 traces no ray and has these lines alone."""
    rows = {(line.source_id, line.spectral_index): k for k, line in enumerate(trace.inputs)}
    for component in project.components:
        record = component.sample_emission
        if record is None or (record.excitation_power_max_W is None and not record.excitation_unbounded_reason):
            continue
        for j, line in enumerate(underived_lines(record)):
            source_id = component.instance_id
            k = rows.get((source_id, j))
            if record.excitation_unbounded_reason:
                # No invented wattage in the ledger. Only the launched lower end enters the energy balance.
                entry = SourceInput(source_id, source_id, j, line.wavelength_nm, 0.0) if k is None else trace.inputs[k]
                marked = replace(entry, emission_unbounded_reason=record.excitation_unbounded_reason)
                if k is None:
                    trace.inputs.append(marked)
                else:
                    trace.inputs[k] = marked
                continue
            added = (line.power_max_W or 0.0) - line.power_W
            if added <= 0.0:
                continue
            if k is None:
                trace.inputs.append(SourceInput(source_id, source_id, j, line.wavelength_nm, added))
            else:
                trace.inputs[k] = replace(trace.inputs[k], power_W=trace.inputs[k].power_W + added)
            trace.power_flows.append(PowerFlow(SINK_SOURCE_NOT_DERIVED, added, source_id, j, line.wavelength_nm, None, None, source_id,
                                               "emission excited by light that may reach the sample"))


def _plane_line(line, rows: SampledRows | None) -> SampledLightAtPlane:
    """One line's sampled light at a plane; ``rows`` ``None`` (no ray of it crosses the plane): the sampled zero."""
    rows = SampledRows() if rows is None else rows
    power = np.array(rows.power_W, dtype=float)
    counted = np.array(rows.counted, dtype=bool)
    index = np.array(rows.sample_index, dtype=int)
    half_count = line.sample_count // 2
    received = float(power[counted].sum())
    first_half = float(power[counted & (index < half_count)].sum())
    fraction = received / line.emitted_W
    half_fraction = first_half / (line.emitted_W / 2.0)
    # (each ray's own contribution, its branches together: the spread of those over the rays traced)
    traced = max(line.launched, 1)
    contributions = np.bincount(index[counted], weights=power[counted], minlength=traced) / line.weight_W
    sigma = float(contributions.std()) / np.sqrt(traced)
    basis = held_basis((), rows.held)
    return SampledLightAtPlane(
        value_basis={"power_W": basis, "collection_fraction": basis, "collection_fraction_half_samples": basis,
                     "collection_fraction_difference": basis, "collection_fraction_sigma": basis} if basis else None,
        power_out_of_scope_at=tuple(dict.fromkeys(item.surface_id for item in rows.held)),
        source_id=line.source_id, spectral_index=line.spectral_index, wavelength_nm=line.wavelength_nm, emitted_W=line.emitted_W,
        sample_count=line.sample_count, samples_traced=line.launched, power_W=received, collection_fraction=fraction,
        half_sample_count=half_count, collection_fraction_half_samples=half_fraction,
        collection_fraction_difference=abs(fraction - half_fraction), collection_fraction_sigma=float(sigma), crossing_count=int(power.size),
        counted_crossing_count=int(counted.sum()),
        crossings=SampledCrossings(sample_index=tuple(rows.sample_index), u_mm=tuple(rows.u_mm), v_mm=tuple(rows.v_mm),
                                   direction_u=tuple(rows.direction_u), direction_v=tuple(rows.direction_v),
                                   direction_n=tuple(rows.direction_n), power_W=tuple(rows.power_W), counted=tuple(rows.counted)))


def sampled_at_plane(sampled: SampledTrace | None, observation_id: str) -> tuple[SampledLightAtPlane, ...]:
    """The sampled light of every line at the plane, a line none of whose rays crosses it as the sampled zero."""
    if sampled is None:
        return ()
    return tuple(_plane_line(line, sampled.rows.get((observation_id, line.source_id, line.spectral_index))) for line in sampled.lines)


#: A sampled pattern's name in the results.
_PATTERNS = {"map": "INTENSITY_MAP", "field": "SAMPLED_FIELD", "speckle": "SPECKLE"}


def _source_line(emitter: EmitterG, line) -> SampledSourceLine:
    if emitter.shape == "disc":
        area = PI_SR * emitter.half_x * emitter.half_x
    else:
        area = 4.0 * emitter.half_x * emitter.half_y
    pattern = emitter.pattern
    law = "FIELD_WAVEVECTOR" if pattern is not None and pattern.coherent else emitter.law
    cone_sr = PI_SR * emitter.cone_sine * emitter.cone_sine
    domain = {"LAMBERTIAN": PI_SR, "ISOTROPIC": _FULL_SPHERE_SR, "COSINE_POWER": 2.0 * PI_SR, "UNIFORM_CONE": cone_sr,
              "COLLIMATED": 0.0, "FIELD_WAVEVECTOR": None}[law]
    radiance = None
    if pattern is None and law in ("LAMBERTIAN", "UNIFORM_CONE"):
        radiance = line.emitted_W / (domain * area / _MM2_PER_M2)
    intensity = None
    if law == "ISOTROPIC":
        intensity = line.emitted_W / _FULL_SPHERE_SR
    elif law == "COSINE_POWER":
        intensity = line.emitted_W * (emitter.exponent + 1.0) / (2.0 * PI_SR)
    extra: dict = {}
    if pattern is not None:
        mass = float(pattern.weights.sum()) * pattern.grid.cell_area
        if pattern.interpolation == "BILINEAR":
            w = pattern.weights
            mass = float(0.25 * (w[:-1, :-1] + w[:-1, 1:] + w[1:, :-1] + w[1:, 1:]).sum()) * pattern.grid.cell_area
        extra = {"pattern": _PATTERNS[pattern.kind], "exitance_mean_W_per_mm2": line.emitted_W / area,
                 "exitance_peak_W_per_mm2": line.emitted_W * float(pattern.weights.max()) / mass}
        if pattern.kind == "speckle":
            extra["realizations"] = pattern.realizations
    if law == "UNIFORM_CONE":
        extra["cone_half_angle_deg"] = emitter.cone_half_angle_deg
    if law == "COSINE_POWER":
        extra["exponent"] = emitter.exponent
    return SampledSourceLine(
        source_id=line.source_id, spectral_index=line.spectral_index, wavelength_nm=line.wavelength_nm, emitted_W=line.emitted_W,
        shape="DISC" if emitter.shape == "disc" else "RECTANGLE", area_mm2=area, angular_law=law,
        solid_angle_measure="PROJECTED_SOLID_ANGLE" if law in ("LAMBERTIAN", "UNIFORM_CONE", "COLLIMATED") else "SOLID_ANGLE",
        domain_sr=domain, radiance_W_per_m2_sr=radiance, intensity_W_per_sr=intensity,
        sample_count=line.sample_count, samples_traced=line.launched, seed=line.seed, sequence=SEQUENCE_ID,
        ray_weight_W=line.weight_W, **extra)


def sampled_sources(scene: Scene, sampled: SampledTrace | None) -> tuple[SampledSourceLine, ...]:
    """What each emitter line is and how it was sampled."""
    if sampled is None:
        return ()
    emitters = {e.source_id: e for e in scene.emitters}
    return tuple(_source_line(emitters[line.source_id], line) for line in sampled.lines)


def sampled_reach(reach: PlaneReach, lines: list[SampledLine], observation_ids: list[str],
                  cfg: NumericalConfig, turned: TurnedLight) -> PlaneReach:
    """Add the emitter and scatter rays' untraced branches to the planes they can reach. The ledger still books
    the light once at the surface. The cones affect only whether a plane may receive it, never its traced value."""
    if not observation_ids or not any(line.branches for line in lines):
        return reach
    out = {oid: {key: dict(kinds) for key, kinds in entries.items()} for oid, entries in reach.items()}
    # Origins of scattered light can share a beam's source line. Keep the whole line's original threshold
    # test, including a sum of branches that are individually negligible.
    levels: dict[tuple[str, int], float] = {}
    totals: dict[tuple[str, int], float] = {}
    for line in lines:
        key = (line.source_id, line.spectral_index)
        levels[key] = min(levels.get(key, line.emitted_W), line.emitted_W)
        totals[key] = totals.get(key, 0.0) + math.fsum(b.power_W for b in line.branches.values())
    scatters = scattering_possible(turned.scene, turned.library, {medium for line in lines for _, _, medium in line.branches})
    for line in lines:
        key = (line.source_id, line.spectral_index)
        if totals[key] <= levels[key] * cfg.negligible_power_fraction:
            continue
        for (surface, _, medium), branch in line.branches.items():
            planes = None if scatters else turned.sampled_reach(line.wavelength_nm, surface, medium, branch)
            for oid in observation_ids:
                if planes is None or oid in planes:
                    kinds = out.setdefault(oid, {}).setdefault(key, {})
                    kinds[SAMPLED_BRANCH] = kinds.get(SAMPLED_BRANCH, 0.0) + branch.power_W
    return out


def combine_surface_hits(hits: list, sampled: SampledTrace | None) -> list:
    """The trace's surface hits with each sampled line's one hit per surface holding the power of all its rays there."""
    if sampled is None or not sampled.hit_W:
        return hits
    return [replace(hit, power_W=sampled.hit_W[key],
                    power_scope=tuple(dict.fromkeys((*hit.power_scope, *sorted(sampled.hit_scope.get(key, ())))))) if (key := (hit.surface_id, hit.source_id, hit.spectral_index)) in sampled.hit_W
            and hit.path_id in sampled.hit_paths else hit for hit in hits]

