"""Opt-in diffraction targets. Resolve them once Project scope is available, before recording the run."""

from collections import Counter

from ..contracts.basis import ValidityCheck, ValueBasis
from ..errors import Status, worst
from ..errors.status import QuantityState, ValueKind
from ..manifest.streaming import hash_quantized_parts, model_parts
from ..validation.descriptors import MTF_METRICS
from ..validation.metrics import MetricValue, _graded
from ..validation.outcome import requirement_record


def _sample(run, target, catalog):
    from ..results.imaging import MTF_TOLERANCE
    from ..results.model import ResultsError

    frequency = target.parameters["frequency_lp_per_mm"]
    facts = dict(source_id=target.source_id, wavelength_nm=target.wavelength_nm, observation_id=target.observation_id,
                 direction=target.metric[4:], frequency_lp_per_mm=frequency, minimum=target.minimum,
                 method="diffraction", sampling="direct", image_plane="BEAM_NORMAL", reference="CENTROID",
                 crossing="last", margin=None)

    def unknown(reason):
        return MetricValue(None, "1", Status.UNKNOWN, message=reason, numerical_context=facts)

    try:
        analysis = run.imaging(target.observation_id, {
            "fields": [target.source_id], "wavelengths_nm": [target.wavelength_nm],
            "frequencies_cyc_per_mm": [frequency], "mtf_only": True,
        }, catalog=catalog)
    except ResultsError as exc:
        return unknown(str(exc))
    candidates = [q for q in analysis.quantities if q.quantity_id.endswith("." + target.metric)
                  and q.scope.source_id == target.source_id and q.scope.wavelength_nm == target.wavelength_nm]
    if len(candidates) != 1:
        return unknown("No unique imaging field at the requested wavelength")
    q = candidates[0]
    facts.update(quantity_id=q.quantity_id, field_angle_deg=q.scope.field_angle_deg,
                 object_height_mm=q.scope.object_height_mm, model=q.basis)
    if q.state != QuantityState.KNOWN or not q.values_ref:
        return unknown(q.reason or q.message or "MTF unavailable")
    facts.update(refinement=q.convergence.parameter, difference=q.convergence.difference)
    if q.convergence.converged is not True:
        return unknown("MTF refinement did not establish convergence")
    value = analysis.arrays[q.values_ref][0]
    if value is None:
        return unknown("No direct sample at the requested frequency")
    facts["margin"] = value - target.minimum
    check = ValidityCheck(parameter="MTF refinement difference", maximum=MTF_TOLERANCE, observed=q.convergence.difference, within=True)
    return MetricValue(value, "1", basis=ValueBasis(kind=ValueKind.MODEL, validity=(check,)), numerical_context=facts,
                       message=f"Direct diffraction sample at {frequency:g} lp/mm")


def assess_mtf(document, lowered, request, result, scope_issues, catalog):
    """Leave scalar results untouched. Rebind the completed results to the original run's inputs and trace."""
    if not any(t.metric in MTF_METRICS for t in result.targets):
        return result
    from ..results.model import RunResults

    cfg = request.configuration.numerical
    run = RunResults(result=result, numerical=cfg, request=request.model_dump(mode="json"), project=document.payload(),
                     recorded={"status": {"model_scope_issues": [x.as_dict() for x in scope_issues]}},
                     lowered=lowered, pattern_files=dict(lowered.pattern_files))
    selected = {t.target_id: t for t in request.project.targets if t.metric in MTF_METRICS and t.not_assessable is None}
    targets = tuple(_graded(t, _sample(run, t, catalog)) if (t := selected.get(row.target_id)) else row for row in result.targets)
    counts = dict(sorted(Counter(t.status.value for t in targets).items()))
    statuses = [x.status for x in (*targets, *result.issues, *result.observations)]
    if result.control is not None:
        statuses.append(result.control.status)
    updated = result.model_copy(update={
        "targets": targets, "status": worst(statuses),
        "summary": result.summary.model_copy(update={"target_counts": counts}),
        "outcome": result.outcome.model_copy(update={"requirements": requirement_record(targets)}),
    })
    digest = hash_quantized_parts(model_parts(updated, update={"manifest": None}), cfg.hash_float_sig_digits, cfg.hash_float_abs_floor)
    return updated.model_copy(update={"manifest": result.manifest.model_copy(update={"result_hash": digest})})


def mtf_targets(prefix, *, source_id, observation_id, wavelength_nm, direction, points, curve=False):
    """Expand ordered (lp/mm, minimum) points into Project targets. A curve adds each segment's midpoint."""
    import math

    metric = f"mtf_{direction}"
    knots = list(points)
    if metric not in MTF_METRICS or not knots or (curve and len(knots) < 2):
        raise ValueError("Choose tangential or sagittal and supply at least one point (two for a curve)")
    samples = []
    for f, m in knots:
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in (f, m)) or f < 0:
            raise ValueError("Use finite numeric frequencies and minima, with nonnegative frequencies")
        if samples and curve:
            left, limit = samples[-1]
            middle = left + (f - left) / 2
            if not left < middle < f:
                raise ValueError("Curve frequencies must increase and admit an interior sample")
            samples.append((middle, limit / 2 + m / 2))
        samples.append((f, m))
    return [dict(target_id=f"{prefix}_{i}", metric=metric, source_id=source_id, observation_id=observation_id,
                 wavelength_nm=wavelength_nm, minimum=m, parameters=[dict(key="frequency_lp_per_mm", value=f)])
            for i, (f, m) in enumerate(samples)]


def mtf_summary(rows):
    """Joint assessment over the declared samples only. Use the effective, model-scope-aware assessments."""
    points = [row for row in rows if row["metric"] in MTF_METRICS]
    if not points:
        return {}
    missing = [r["target_id"] for r in points if r["assessment"] not in ("MET", "UNMET")]
    known = [r for r in points if r["target_id"] not in missing and r.get("mtf", {}).get("margin") is not None]
    limiting = min(known, key=lambda r: r["mtf"]["margin"], default=None)
    assessment = "UNMET" if any(r["assessment"] == "UNMET" for r in points) else "INDETERMINATE" if missing else "MET"
    return {"mtf_summary": {"assessment": assessment, "coverage": "declared samples only",
                            "uncovered_target_ids": missing,
                            "limiting": None if limiting is None else {"target_id": limiting["target_id"], **limiting["mtf"]}}}
