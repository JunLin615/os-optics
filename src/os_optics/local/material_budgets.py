"""Project-bound material budget scenarios and their comparison with the physical trace."""

from __future__ import annotations

from decimal import Decimal
from math import isclose
from typing import Any

from ..budget_options import budget_option, coverage, discover, material_family, option_content_sha256
from ..budget_physics import evaluate_budget, evaluate_budget_lines
from ..contracts.request import ValidationRequest
from ..project_document import parse_project_document
from ..units import NM_PER_UM

# Reference coating and numerical checks used for a single-pass throughput budget.
_UNIT_COATING_BAND_NM = (1, 1e9)
_INCIDENCE_MATCH_DEG = 1e-6  # compare traced angles with the stated incidence
_MONITOR_SUM_REL_TOL = 1e-10  # direct arrival sum versus the monitor's reported power
_AXIAL_NORMAL_TOL = 1e-9  # allowable rounding of an axial unit normal


def _medium(request, instance_id, material_id):
    component = next((part for part in request.project.components if part.instance_id == instance_id), None)
    if component is None:
        raise ValueError(f"unknown optical component {instance_id!r}")
    media = {name for face in component.surfaces for name in
             (getattr(face, "medium_positive", None), getattr(face, "medium_negative", None)) if name is not None}
    matches = [name for name in media if name.partition(":")[2] == material_id and name.startswith(("catalog:", "project:"))]
    if len(matches) != 1 or material_family(material_id) is None:
        raise ValueError(f"{instance_id} must use the specified Si, Ge or ZnSe material ID {material_id!r}")
    return component, matches[0]


def check_budget_component(project: dict, instance_id: str, material_id: str):
    """Check against the material the optical model actually uses, including a material copied from a catalog."""
    from .lowering import lower_project

    document = parse_project_document({k: v for k, v in project.items() if k != "material_budget_selections"})
    if document.configurations:
        # Configurations move components, change sources and select targets. Their material identities are shared.
        document = document.configured(document.configurations[0].configuration_id)
    lower = lower_project(document, require_source=False, require_pattern_files=False)  # (the media alone)
    _medium(lower.request, instance_id, material_id)
    return lower.request


def project_budget_options(project: dict, instance_id: str, material_id: str, band_nm) -> dict:
    """Separate source conditions already contradicted by the chosen design from those still applicable."""
    request = check_budget_component(project, instance_id, material_id)
    component, medium = _medium(request, instance_id, material_id)
    temperature = parse_project_document(project).effective_environment.temperature_c
    found = discover(material_id, band_nm)
    options = []
    requires_change = []
    for option in found["options"]:
        try:
            _check_conditions(component, medium, temperature, option)
        except ValueError as exc:
            requires_change.append({**option, "applicability": "requires_change", "reason": str(exc)})
        else:
            options.append({**option, "applicability": "conditional"})
    return {**found, "instance_id": instance_id, "options": options, "requires_change": requires_change}


def _selection_option(choice, request):
    component, medium = _medium(request, choice.instance_id, choice.material_id)
    if choice.option_id is None:
        return None, component, medium
    option = budget_option(choice.option_id)
    if option_content_sha256(option) != choice.source_sha256:
        raise ValueError(f"{choice.option_id}: the source changed; review the evidence and select it again")
    if material_family(choice.material_id) != option["material"]:
        raise ValueError(f"{choice.option_id} does not apply to {choice.material_id}")
    scope = coverage(option, choice.band_nm)
    if scope == "none":
        raise ValueError(f"{choice.option_id} has no applicable evidence for the selected band")
    if option["spectral_scope"] == "band_average":
        if not choice.manufacturer_average or scope != "manufacturer_average":
            raise ValueError("a band average requires the complete manufacturer band and explicit manufacturer weighting")
    elif choice.manufacturer_average:
        raise ValueError("manufacturer_average applies only to a manufacturer band-average option")
    return option, component, medium


def validate_selections(project, request):
    for choice in project.material_budget_selections or ():
        _selection_option(choice, request)


def set_budget_selection(project: dict, *, instance_id: str, material_id: str, band_nm: tuple[float, float],
                         option_id: str | None, manufacturer_average: bool = False) -> dict:
    """Replace one component selection, leaving every other material and component as the designer specified."""
    request = check_budget_component(project, instance_id, material_id)
    selections = [s for s in project.get("material_budget_selections") or () if s["instance_id"] != instance_id]
    choice = {"instance_id": instance_id, "material_id": material_id, "band_nm": list(band_nm)}
    if option_id is not None:
        choice.update(option_id=option_id, source_sha256=option_content_sha256(budget_option(option_id)))
    if manufacturer_average:
        choice["manufacturer_average"] = True
    validated = parse_project_document({**project, "material_budget_selections": [*selections, choice]})
    validate_selections(validated, request)
    return validated.payload()


def _reference(request, instance_id, medium, external, patterns):
    """Change only the chosen instance. Keep geometry and material dispersion, including in a window's two faces.
    ``patterns``: the run's modulator pattern arrays, which its trace needs as the run's did."""
    from ..validation.pipeline import evaluate

    doc = request.model_dump(mode="json")
    parts = doc["project"]["components"]
    part = next(c for c in parts if c["instance_id"] == instance_id)
    materials = doc["project"]["materials"]
    original = next(m for m in materials if m["material_id"] == medium)
    unique = "budget:unit"
    while any(m["material_id"] == unique for m in materials):
        unique += "_"
    unit = {k: v for k, v in original.items() if k != "bulk_loss"}
    unit.update(material_id=unique, absorption_coefficient_per_mm=0)
    materials.append(unit)
    for face in part["surfaces"]:
        for side in ("medium_positive", "medium_negative"):
            if face.get(side) == medium:
                face[side] = unique
        if external:
            face["interaction"] = {"kind": "refract", "coating": {"kind": "constant", "valid_wavelength_nm": _UNIT_COATING_BAND_NM}}
    reference = evaluate(ValidationRequest.model_validate(doc), capabilities=("plane_bounds",), patterns=patterns)
    return reference, unique


def _baseline(observation):
    if observation.quantity_state in ("KNOWN", "KNOWN_ZERO") and observation.total_power_W is not None:
        return observation.total_power_W, observation.total_power_W
    if observation.quantity_state == "BOUNDED" and observation.power_upper_bound_W is not None:
        low = observation.power_lower_bound_W
        return (observation.total_power_W or 0.0) if low is None else low, observation.power_upper_bound_W
    raise ValueError("the skipped physical run has no finite monitor-power interval")


def _line_inputs(reference, observation, instance, medium, band_nm, option):
    if observation.quantity_state not in ("KNOWN", "BOUNDED") or observation.total_power_W is None:
        raise ValueError("unit-response monitor power is not established")
    if observation.quantity_state == "BOUNDED" and (observation.power_upper_bound_W is None or
            observation.power_lower_bound_W is not None or not observation.untraced_power_W):
        raise ValueError("unit-response monitor power is not established")
    arrivals = observation.arrivals
    if not arrivals:
        raise ValueError("no transmitted arrival at this monitor")
    lines = []
    paths = {p.path_id: p for p in reference.paths}
    for arrival in arrivals:
        beam = arrival.beam
        path = paths[beam.path_id]
        if arrival.crossing_index != 0:
            raise ValueError("a branched or returning path needs its own throughput budget")
        # Limit the traversal to this specific monitor, including a nonabsorbing intermediate plane.
        prefix = []
        for segment in path.segments:
            prefix.append(segment)
            if segment.end_surface_id == f"observation/{observation.observation_id}":
                break
        else:
            raise ValueError("the arrival cannot be associated with its recorded path to this monitor")
        interior = [s for s in prefix if s.medium_id == medium]
        crossings = [s for s in prefix if (s.end_surface_id or "").startswith(f"{instance}/")]
        if len(interior) != 1 or len(crossings) != 2 or any(s.end_event != "refract" for s in crossings):
            raise ValueError("this arrival does not make one transmitted pass through the selected component")
        if option.get("incidence_deg") is not None:
            angle = crossings[0].angle_of_incidence_deg
            if angle is None or abs(angle - float(option["incidence_deg"])) > _INCIDENCE_MATCH_DEG:
                raise ValueError("the actual incidence angle is outside the source specification")
        if beam.power_W is None or not band_nm[0] <= Decimal(str(beam.wavelength_nm)) <= band_nm[1]:
            raise ValueError("an arriving line has unknown power or falls outside the selected band")
        lines.append((Decimal(str(beam.wavelength_nm)) / NM_PER_UM, interior[0].length_mm, beam.power_W))
    # A coherent sum, clipping or another receiver response needs more than per-arrival scalar transmission.
    if len({(a.beam.source_id, a.beam.spectral_index) for a in arrivals}) != len(arrivals):
        raise ValueError("multiple paths contribute to one source line at this monitor")
    if len({(a.coherence_group, a.beam.wavelength_nm) for a in arrivals}) != len(arrivals):
        raise ValueError("coherent arrivals at the same wavelength require a field calculation")
    if not isclose(sum(v for _, _, v in lines), observation.total_power_W, rel_tol=_MONITOR_SUM_REL_TOL, abs_tol=0):
        raise ValueError("the monitor response differs from the sum of its transmitted arrivals")
    extra = max(0.0, observation.power_upper_bound_W - observation.total_power_W) if observation.quantity_state == "BOUNDED" else 0.0
    return lines, extra


def _finished_geometry(component, medium, option):
    faces = component.surfaces
    if (len(faces) != 2 or any(f.geometry != "plane" or f.interaction.kind != "refract"
                              or f.interaction.diffractive is not None for f in faces)
            or any(medium not in (f.medium_positive, f.medium_negative) for f in faces)):
        raise ValueError("a finished-window specification requires a plane-parallel window of this material")
    if any(abs(abs(f.normal[2]) - 1.0) > _AXIAL_NORMAL_TOL for f in faces):
        raise ValueError("finished-window specification requires parallel axial faces")
    thickness = abs(faces[1].origin_mm[2] - faces[0].origin_mm[2])
    ranges = option.get("thickness_ranges_mm")
    if ranges and not any(float(lo) <= thickness <= float(hi) for lo, hi in ranges):
        allowed = ", ".join(str(lo) if lo == hi else f"{lo} to {hi}" for lo, hi in ranges)
        raise ValueError(f"window thickness {thickness:g} mm is outside the manufacturer specification ({allowed} mm)")
    variants = option.get("component_variants", ())
    if variants:
        # The compiled radius is the clear semi-aperture; mount_margin_mm completes the mechanical radius.
        if any(f.aperture is None or f.aperture.shape != "circle" for f in faces):
            raise ValueError("the selected finished part has a circular outline")
        if faces[0].mount_outline is not None:
            if faces[0].mount_outline.shape != "circle":
                raise ValueError("the selected finished part has a circular outline")
            diameter = 2 * faces[0].mount_outline.radius_mm
        else:
            diameter = 2 * (faces[0].aperture.radius_mm + faces[0].mount_margin_mm)
        if not any(float(v["thickness_range_mm"][0]) <= thickness <= float(v["thickness_range_mm"][1])
                   and float(v["diameter_range_mm"][0]) <= diameter <= float(v["diameter_range_mm"][1]) for v in variants):
            raise ValueError(f"no manufacturer variant matches both the diameter ({diameter:g} mm) and thickness ({thickness:g} mm)")
    return thickness


def _check_conditions(component, medium, temperature, option):
    if option["quantity"] == "external_transmittance":
        _finished_geometry(component, medium, option)
    if option.get("temperature_c") is not None and Decimal(str(temperature)) != Decimal(option["temperature_c"]):
        raise ValueError(f"design temperature {temperature} C differs from the source temperature {option['temperature_c']} C")


def _target_limits(target):
    if target.minimum is not None or target.maximum is not None:
        return target.minimum, target.maximum
    if target.target_value is not None and target.tolerance is not None:
        return max(0, target.target_value - target.tolerance), target.target_value + target.tolerance
    raise ValueError("the target does not specify supported power limits")


def material_budget_reports(project, request, result, scope_issues=(), patterns=None):
    """Persist per-choice comparisons for this actual run. Each choice is evaluated independently against its physical baseline.
    ``patterns``: the arrays of the run's modulator pattern files by SHA-256 (``LoweredProject.patterns``)."""
    reports = []
    for choice in project.material_budget_selections or ():
        option, component, medium = _selection_option(choice, request)
        report = {"instance_id": choice.instance_id, "material_id": choice.material_id, "band_nm": list(choice.band_nm),
                  "option_id": choice.option_id, "source_sha256": choice.source_sha256, "evidence": option,
                  "comparison": "independent component scenario versus the original physical run", "observations": []}
        reports.append(report)
        try:
            _report_observations(report, choice, component, medium, option, project, request, result, scope_issues, patterns)
        except ValueError as exc:
            report.update(status="UNAVAILABLE", reason=str(exc))
    return tuple(reports)


def _report_observations(report, choice, component, medium, option, project, request, result, scope_issues, patterns):
    band = tuple(map(Decimal, choice.band_nm))
    if option:
        external = option["quantity"] == "external_transmittance"
        _check_conditions(component, medium, project.effective_environment.temperature_c, option)
        if choice.manufacturer_average:
            if option.get("incidence_deg") is not None:
                entrance = f"{choice.instance_id}/{component.surfaces[0].surface_id}"
                angles = [seg.angle_of_incidence_deg for path in result.paths for seg in path.segments if seg.end_surface_id == entrance]
                if not angles or any(angle is None or abs(angle - float(option["incidence_deg"])) > _INCIDENCE_MATCH_DEG for angle in angles):
                    raise ValueError("the manufacturer-average incidence condition is not established for this window")
            # This is the manufacturer's own weighting; a project's lines or detector impose a different weighting.
            report.update(status="MANUFACTURER_BAND_AVERAGE", component_transmission=evaluate_budget(
                option, band_um=tuple(x / NM_PER_UM for x in band), path_mm=0, incident_power_W=1,
                manufacturer_average=True)["transmission"], reason="original manufacturer weighting only; no monitor target reassessed")
            return
        if scope_issues or result.outcome is None or not result.outcome.execution.complete:
            raise ValueError("physical run incomplete or outside model scope")
        reference, ref_medium = _reference(request, choice.instance_id, medium, external, patterns)
        if reference.outcome is None or not reference.outcome.execution.complete:
            raise ValueError("the unit-response comparison could not complete")
    else:
        reference, ref_medium = result, medium
    if not result.observations:
        raise ValueError("place an observation behind the selected component to compare transmitted power")
    reference_obs = {o.observation_id: o for o in reference.observations}
    criteria = {t.target_id: t for t in request.project.targets}
    for obs in result.observations:
        row = {"observation_id": obs.observation_id, "targets": []}
        report["observations"].append(row)
        try:
            baseline = _baseline(obs)
            if option:
                lines, extra = _line_inputs(reference, reference_obs[obs.observation_id], choice.instance_id, ref_medium, band, option)
                if extra and external:
                    raise ValueError("other untraced light prevents treating finished-window transmission as total monitor power")
                def compare(minimum=None, maximum=None):
                    return evaluate_budget_lines(option, lines=lines, baseline_power_W=baseline, minimum_W=minimum, maximum_W=maximum,
                                                 additional_upper_W=extra)
            else:
                def compare(minimum=None, maximum=None):
                    return evaluate_budget(None, band_um=tuple(v / NM_PER_UM for v in band), path_mm=0, incident_power_W=baseline[1],
                                           baseline_power_W=baseline, minimum_W=minimum, maximum_W=maximum)
            comparison = compare()
            row.update({k: v for k, v in comparison.items() if k not in ("evidence", "target")}, status="AVAILABLE")
            for target in result.targets:
                if target.observation_id != obs.observation_id or target.metric != "power_W":
                    continue
                declared = criteria[target.target_id]
                baseline_assessment = str(target.assessment)
                if option is None:
                    decision = {"baseline_assessment": baseline_assessment, "selected_assessment": baseline_assessment,
                                "assessment_changed": False}
                elif (declared.parameters or declared.not_assessable or declared.source_id or declared.wavelength_nm
                      or target.status in ("OUT_OF_MODEL_SCOPE", "NOT_APPLICABLE") or target.unit not in (None, "W")):
                    decision = {"baseline_assessment": baseline_assessment, "selected_assessment": "NOT_EVALUATED",
                                "assessment_changed": None, "reason": "this target does not assess the whole monitor power in watts"}
                else:
                    try:
                        minimum, maximum = _target_limits(target)
                        decision = compare(minimum, maximum)["target"]
                        decision["baseline_assessment"] = baseline_assessment
                        decision["assessment_changed"] = decision["selected_assessment"] != baseline_assessment
                    except ValueError as exc:
                        decision = {"baseline_assessment": baseline_assessment, "selected_assessment": "NOT_EVALUATED",
                                    "assessment_changed": None, "reason": str(exc)}
                row["targets"].append({"target_id": target.target_id, **decision})
        except ValueError as exc:
            row.update(status="UNAVAILABLE", reason=str(exc))
    report["status"] = "SKIPPED" if option is None else (
        "AVAILABLE" if any(row["status"] == "AVAILABLE" for row in report["observations"]) else "UNAVAILABLE")
