"""Sensor-window ghost estimates on a uniform, collimated launch disc.

One sparse pixel histogram per route avoids allocating the full detector for every path. First sum coincident
powers (including the selected spectrum or orthogonal polarization components), then take the peak. Stop selection
happens *before* any such sum. No interpolation, coherent addition or detector-response correction is applied.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import replace
from typing import Any

from ..analysis import completed, document, partial
from ..config import NumericalConfig
from ..contracts.analysis import (
    AnalysisResultV1, Completeness, Convergence, ConvergenceMethod, ModelBasis, NotFollowed, Quantity, QuantityScope,
)
from ..contracts.basis import Assumed, ValueBasis
from ..contracts.ghosts import GhostRadiometryV1, GhostRequestV1
from ..contracts.outcome import BudgetUsage, budget_limits
from ..contracts.request import ValidationRequest
from ..errors import ErrorCode
from ..errors.status import AssumedInput, QuantityState, TerminationReason, ValueKind
from ..math.vectors import correctly_rounded_sum, dot
from ..optics import apertures
from ..optics.materials.library import MaterialLibrary
from ..optics.polarization.partial import source_components
from ..optics.rays.emitter_samples import SEQUENCE_ID
from ..optics.rays.scheduler import MAX_TRACE_STEPS, TraceScheduler
from ..scene.lower import lower_scene
from ..scene.model import Scene, SourceG, SurfaceG
from .geometric_psf import _entrance_radius
from .ghost_samples import GhostSampleTracer, Pixel, Route, Samples, launch_disc, sensor_scene
from .ghost_trace import BELOW_FLOOR, BOUNCE_LIMIT, PATH_BUDGET
from .ghosts import GHOST_ANALYSIS, GHOSTS_INVALID, NOT_LISTED, WAVELENGTH_MATCH_NM, GhostError, _line_findings
from .imaging import NOT_CHECKED, _sig

_MODEL = ModelBasis(model_id="sampled_sensor_ghosts", version="1.0", name="Sampled incoherent reflected paths at a planar sensor",
                    assumptions=(
                        "A uniform collimated disc in the source plane replaces the Gaussian beam profile. Only the illuminated footprint counts.",
                        "Non-sequential specular paths. Every reflection counts, including the sensor and total internal reflection.",
                        "Jones transport per ray. An external coating pair uses the phases of the bare interface. Sensor s and p have equal physical phase.",
                        "Full-pitch cell incidence before detector response. Powers add within a cell before taking the peak.",
                        "Finite samples, selected field directions, reflection orders and floor. No continuous-domain bound, diffraction or scattering."))
_ESTIMATE = ValueBasis(kind=ValueKind.ESTIMATE, assumed=(Assumed(input=AssumedInput.UNIFORM_PUPIL),))
_FIRST, _STOP = "first_surface", "direct_stop"
_PPM = 1e6
Raster = dict[Pixel, float]


def _validate(scene: Scene, spec: GhostRadiometryV1) -> None:
    faces = {s.surface_id: s for s in scene.surfaces}
    if scene.gradients or scene.optic_axes:
        raise GhostError(GHOSTS_INVALID, "sensor radiometry requires homogeneous isotropic media")
    for face in scene.surfaces:
        if face.interaction.kind not in {"refract", "aperture_stop", "observe", "absorber"} or face.interaction.scatter or face.interaction.diffractive:
            raise GhostError(GHOSTS_INVALID, f"unsupported sensor radiometry interaction at {face.surface_id}")
    for sid in [spec.first_surface_id, *(item.surface_id for item in spec.coatings)]:
        if sid not in faces or faces[sid].interaction.kind != "refract":
            raise GhostError(GHOSTS_INVALID, f"{sid} must identify a refracting face")
    if not apertures.bounded(faces[spec.first_surface_id].aperture):
        raise GhostError(GHOSTS_INVALID, "first_surface_id requires a bounded clear aperture")
    if spec.stop_surface_id is not None:
        stop = faces.get(spec.stop_surface_id)
        if stop is None or stop.interaction.kind not in ("aperture_stop", "refract") or not apertures.bounded(stop.aperture):
            raise GhostError(GHOSTS_INVALID, "stop_surface_id must identify a finite stop or clear refracting face")


def _replaced_coating_finding(row: dict[str, Any], replaced: set[str]) -> bool:
    """Discard only findings proved to concern the old coating of one replaced face.

    The sampled trace checks the incident side's replacement response at each encounter. Keep findings
    from older runs with missing or ambiguous surface evidence.
    """
    from ..local.validity import COATING_AOI_OUTSIDE_RANGE, COATING_DATA_OUTSIDE_RANGE, COATING_WAVELENGTH_OUTSIDE_BANDS

    if row["code"] not in {COATING_AOI_OUTSIDE_RANGE, COATING_DATA_OUTSIDE_RANGE, COATING_WAVELENGTH_OUTSIDE_BANDS}:
        return False
    if not row.get("surface_id") or not row.get("validity"):
        return False
    surface = f"{row['instance_id']}/{row['surface_id']}"
    return surface in replaced and all(check.get("code") == row["code"] and check.get("at") == [surface]
                                       for check in row["validity"])


def _covering_radius(face: SurfaceG, source: SourceG, cfg: NumericalConfig) -> float:
    """Use the geometric PSF's clear-aperture bound about the point on the axis nearest the face vertex."""
    vertex = face.origin if face.geometry != "sphere" else face.center + abs(face.radius) * face.cap_axis
    pivot = source.position + float(dot(vertex - source.position, source.direction)) * source.direction
    radius = _entrance_radius(face, pivot, source, cfg) * min(source.w0x, source.w0y)
    if radius <= 0 or not math.isfinite(math.pi * radius * radius):
        raise GhostError(GHOSTS_INVALID, "cannot bound the illuminated entrance disc")
    return radius


def _line_indices(source: SourceG, wavelengths: tuple[float, ...] | None) -> list[int]:
    """Require one distinct match per requested line at each source before tracing a spectral sum."""
    if wavelengths is None:
        return list(range(len(source.spectrum)))
    selected: set[int] = set()
    for w in wavelengths:
        matches = [j for j, (line, _) in enumerate(source.spectrum) if abs(w - line) <= WAVELENGTH_MATCH_NM]
        if len(matches) != 1 or matches[0] in selected:
            raise GhostError(GHOSTS_INVALID, f"each requested wavelength must match one distinct line of {source.source_id} ({w} nm)")
        selected.add(matches[0])
    return sorted(selected)


def _scores(pixels: Raster, incident: float) -> dict[str, Any]:
    peak = min(pixels, key=lambda p: (-pixels[p], p)) if pixels else None
    power = correctly_rounded_sum(pixels.values())
    top = pixels[peak] if peak is not None else 0.0
    return {"window_W": _sig(power), "window_ppm": _sig(_PPM * power / incident),
            "peak_pixel_W": _sig(top), "peak_pixel_ppm": _sig(_PPM * top / incident),
            "peak_pixel_uv": list(peak) if peak is not None else None, "occupied_pixels": len(pixels)}


def _window(samples: list[Samples], mode: str, count: int, req: GhostRequestV1,
            source_window: dict[str, Any] | None = None) -> dict[str, Any]:
    """A matching numerator and denominator for a full sample or its first Sobol prefix."""
    spec = req.radiometry
    assert spec is not None
    primary, in_power = [], []
    full = count == spec.sample_count
    paths: dict[Route, Raster] = defaultdict(lambda: defaultdict(float))
    total: Raster = defaultdict(float)
    orders: dict[int, Raster] = {order: defaultdict(float) for order in range(1, req.max_bounce_order + 1)}
    for group in samples:
        selected = group.stop if mode == _STOP else group.entrance.keys()
        in_power.extend(group.entrance[i] for i in selected if i < count)
        for index, route, pixel, power in group.hits:
            if index >= count or index not in selected:
                continue
            if not route:
                primary.append(power)
                continue
            if full:
                paths[route][pixel] += power
                orders[len(route)][pixel] += power
            total[pixel] += power
    incident = correctly_rounded_sum(in_power)
    if incident <= 0.0:
        return {"reason": "NO_INCIDENT_SAMPLES", "incident_W": 0.0}
    scores = _scores(total, incident)
    if not full:
        # The prefix uses the full sample's launch weights. Only ratios cancel this common factor.
        return {k: scores[k] for k in ("window_ppm", "peak_pixel_ppm")}
    scores.update(incident_W=_sig(incident), primary_window_W=_sig(correctly_rounded_sum(primary)))
    ranked = sorted(paths, key=lambda path: (-correctly_rounded_sum(paths[path].values()), path))
    # Peaks of different routes and wavelengths need not coincide. Also read all of them at one shared pixel.
    peak = (scores if source_window is None else source_window).get("peak_pixel_uv")
    if peak is not None:
        scores["source_peak_pixel_uv"] = peak
        scores["at_source_peak_W"] = _sig(total.get(tuple(peak), 0.0))
        scores["unlisted_at_source_peak_W"] = _sig(correctly_rounded_sum(
            paths[route].get(tuple(peak), 0.0) for route in ranked[req.max_listed:]))

    def details(pixels: Raster) -> dict[str, Any]:
        row = _scores(pixels, incident)
        if peak is not None:
            row["at_source_peak_W"] = _sig(pixels.get(tuple(peak), 0.0))
        return row

    scores["by_order"] = [{"bounce_order": n, **details(order)} for n, order in orders.items()]
    scores["path_count"] = len(ranked)
    scores["paths"] = [
        {"bounce_surfaces": [s for s, _ in route], "events": [event for _, event in route], "bounce_order": len(route),
         **details(paths[route])} for route in ranked[:req.max_listed]]
    scores["unlisted_window_W"] = _sig(correctly_rounded_sum(
        power for route in ranked[req.max_listed:] for power in paths[route].values()))
    return scores


def _report(key: str, scope: QuantityScope, groups: list[Samples], req: GhostRequestV1,
            quantities: list[Quantity], record: dict[str, Any], source: dict[str, Any] | None = None) -> None:
    spec = req.radiometry
    assert spec is not None
    failures = sorted(set().union(*(g.failures for g in groups)))
    record["failures"] = failures
    for mode in (_FIRST, _STOP) if spec.stop_surface_id is not None else (_FIRST,):
        joint = source[mode] if source is not None else None
        fine = {"reason": failures[0]} if failures else _window(groups, mode, spec.sample_count, req, joint)
        record[mode] = fine
        coarse = _window(groups, mode, spec.sample_count // 2, req) if req.convergence and not failures else {}
        for metric in ("peak_pixel_ppm", "window_ppm"):
            convergence = NOT_CHECKED
            if req.convergence and metric in fine:
                low, high = coarse.get(metric), fine[metric]
                convergence = Convergence(method=ConvergenceMethod.REFINEMENT, parameter="Sobol prefix N/2 to N",
                                          coarse=low, fine=high, difference=None if low is None else _sig(abs(high - low)))
            reason = fine.get("reason", "SAMPLED_ESTIMATE")
            state = QuantityState.UNKNOWN
            if failures and PATH_BUDGET not in failures and not any("UNKNOWN" in f or "NOT_KNOWN" in f for f in failures):
                state = QuantityState.OUT_OF_MODEL_SCOPE
            quantities.append(Quantity(quantity_id=f"{key}.{mode}.{metric}", scope=scope, state=state, reason=reason,
                                       name=f"Sampled ghost {metric.removesuffix('_ppm')} over {mode} incident power",
                                       unit="ppm", value=fine.get(metric), basis=_MODEL.model_id, convergence=convergence,
                                       value_basis=_ESTIMATE if metric in fine else None,
                                       message="Finite sampling can miss or displace a peak between samples." if metric in fine
                                       else "The trace did not establish this quantity." if failures
                                       else "No direct launch sample resolved this normalization."))


def _component(group: Samples, spec: GhostRadiometryV1, share: float, radius_mm: float) -> dict[str, Any]:
    area = math.pi * radius_mm**2 / spec.sample_count
    row: dict[str, Any] = {"share": share, "launched": group.launched, "sampled_entrance_count": len(group.entrance),
                           "sampled_entrance_area_mm2": None if group.failures else _sig(area * len(group.entrance)),
                           "power_by_sink_W": {name: _sig(power) for name, power in sorted(group.losses.items())},
                           "coating_ranges": [
                               {"surface_id": sid, "incident_medium": medium, "incident_side": side,
                                **{name: [_sig(v) for v in span] for name, span in ranges.items()}}
                               for (sid, medium, side), ranges in sorted(group.responses.items())]}
    if spec.stop_surface_id is not None:
        row.update(sampled_stop_count=len(group.stop), sampled_stop_area_mm2=None if group.failures else _sig(area * len(group.stop)))
    return row


def sampled_ghosts(results: Any, monitor: str, request: GhostRequestV1) -> AnalysisResultV1:
    """A separate sampled analysis. The Gaussian analysis and its unlisted-power bound keep their original scope."""
    spec = request.radiometry
    assert spec is not None
    if results.integrity_problems:
        raise GhostError(GHOSTS_INVALID, "sensor radiometry requires an intact run")
    validated = ValidationRequest.model_validate(results.request)
    # The per-sample relative floor stays invariant under refinement. An absolute floor would depend on N.
    cfg = validated.configuration.numerical.model_copy(update={"power_epsilon_W": 0.0})
    library = MaterialLibrary(validated.project.materials, cfg)
    scene, _ = lower_scene(validated.project, cfg, library, patterns=results.patterns)
    _validate(scene, spec)
    sources = {s.source_id: s for s in scene.sources}
    wanted = sorted(set(request.fields or sources))
    if not wanted or set(wanted) - sources.keys():
        raise GhostError(GHOSTS_INVALID, "sensor radiometry needs beam sources with a stated axis and spectrum")
    if request.fields and len(request.fields) != len(wanted):
        raise GhostError(GHOSTS_INVALID, "requested source ids must be distinct")
    selected = {sid: _line_indices(sources[sid], request.wavelengths_nm) for sid in wanted}
    first_face = scene.surfaces[scene.surface_index[spec.first_surface_id]]
    scene, plane = sensor_scene(scene, monitor, spec, cfg)
    schedule = TraceScheduler(request.max_paths, request.max_trace_steps, cfg.max_interactions_per_path)
    settings = {"request": request.model_dump(mode="json"), "monitor": monitor, "sampling": SEQUENCE_ID,
                "power_epsilon_W": 0.0, "random_seed": spec.seed}
    quantities: list[Quantity] = []
    arrays: dict[str, Any] = {}
    issues, omitted = [], []
    affected: set[str] = set()
    enumerated = 0
    findings = results._scope_findings() or ()
    if spec.coatings:
        replaced = {item.surface_id for item in spec.coatings}
        findings = [row for row in findings if not _replaced_coating_finding(row, replaced)]
    for sid in wanted:
        source = sources[sid]
        radius = spec.launch_radius_mm or _covering_radius(first_face, source, cfg)
        if spec.polarization == "UNPOLARIZED_JONES":
            source = replace(source, degree_of_polarization=0.0)
        lines: list[tuple[str, dict[str, Any], list[Samples]]] = []
        scope = QuantityScope(source_id=sid, observation_id=monitor)
        for j in selected[sid]:
            wavelength, weight = source.spectrum[j]
            line: list[Samples] = []
            key = f"{sid}#{j}"
            record: dict[str, Any] = {"wavelength_nm": wavelength, "line_input_W": source.power_W * weight, "components": []}
            relevant = _line_findings(findings, (sid, j), wavelength)  # (its launch disc is wider than the run's beam: no element is ruled out)
            if relevant:
                record["model_scope"] = relevant
            for component, share in source_components(source):
                emitter = launch_disc(component, wavelength, source.power_W * weight * share, spec, radius)
                tracer = GhostSampleTracer(replace(scene, emitters=[emitter]), plane, library, cfg, request, schedule, j)
                group = tracer.measure(component)
                issues.extend(i for i in tracer.out.issues if i.code != ErrorCode.MAX_PATHS)
                if PATH_BUDGET in group.failures:
                    affected.add(sid)
                group.failures.update(row["code"] for row in relevant)
                line.append(group)
                record["components"].append(_component(group, spec, share, radius))
            lines.append((key, record, line))
        spectrum = [group for _, _, line in lines for group in line]
        if not spectrum:
            raise GhostError(GHOSTS_INVALID, f"no selected spectral line for {sid}")
        combined: dict[str, Any] = {"direction": source.direction.tolist(), "launch_radius_mm": radius,
                                    "selected_wavelengths_nm": [source.spectrum[j][0] for j in selected[sid]],
                                    "pupil_basis": "entrance_bound" if spec.launch_radius_mm is None else "explicit_launch"}
        _report(sid, scope, spectrum, request, quantities, combined)
        arrays[sid + ".radiometry"] = combined
        for key, record, line in lines:
            line_scope = scope.model_copy(update={"wavelength_nm": record["wavelength_nm"]})
            _report(key, line_scope, line, request, quantities, record, combined)
            arrays[key + ".radiometry"] = record
            first = record[_FIRST]
            enumerated += first.get("path_count", 0)
            reasons = {name for g in line for name in g.losses if name in (BOUNCE_LIMIT, BELOW_FLOOR)}
            if first.get("path_count", 0) > request.max_listed:
                reasons.add(NOT_LISTED)
            for reason in sorted(reasons | set(record["failures"])):
                omitted.append(NotFollowed(item_id=f"{key}:{reason}", reason=reason))
    exhausted = set(schedule.exhausted)
    # SampleTracer can stop before the next launch, without a take_step refusal from the scheduler.
    if any(item.reason == PATH_BUDGET for item in omitted) and schedule.steps >= request.max_trace_steps:
        exhausted.add(MAX_TRACE_STEPS)
    limits = budget_limits(max_paths=request.max_paths, max_trace_steps=request.max_trace_steps,
                           max_interactions_per_path=cfg.max_interactions_per_path)
    budgets = BudgetUsage(limits=limits, exhausted=tuple(k for k in limits if k in exhausted),
                          affected_source_ids=tuple(sorted(affected.union(schedule.affected_source_ids))),
                          affected_path_ids=schedule.affected_path_ids)
    execution = (partial(TerminationReason.BUDGET_EXHAUSTED, "The sampled ghost trace exhausted its budget.", budgets)
                 if exhausted else completed(budgets))
    completeness = Completeness(statement="Counts distinct scored reflection routes per source line. All routes enter the "
                               "histograms before listing. Samples cannot bound missed ghosts or the continuous peak.",
                                enumerated=enumerated, not_followed=tuple(omitted), proven=False)
    identity = results.identity()
    return document(GHOST_ANALYSIS, _MODEL.version, settings, execution, engine_input_hash=identity.get("engine_input_hash"),
                    run_result_hash=identity.get("result_hash"), models=(_MODEL,), quantities=quantities, arrays=arrays,
                    completeness=completeness, issues=issues, engine_build_id=results.engine_build_id,
                    configuration_id=identity.get("configuration_id"))
