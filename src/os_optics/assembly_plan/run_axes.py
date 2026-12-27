"""Bind a split beam's verified chief paths and match them to a board without replaying the optical run."""

from __future__ import annotations

from itertools import groupby
from math import dist
from pathlib import Path

from .contract import AssemblyPlanError, AssemblyPlanErrorCode, RunChiefAxisV1
from .kernel.beam import is_child_key
from .kernel.geometry import PREVIEW_POSITION_TOL_MM


def _detected(path, components, detectors, parents):
    """Keep refracting surfaces, including both faces of the splitter. Passive observation planes
    may be crossed by unrelated paths and have no optical power. They don't define a visit.
    """
    if path.termination != "DETECTED" or not path.segments:
        return None
    start = path.segments[0].start_mm
    first = path.source_id
    if path.parent_path_id is not None:
        parent = parents.get(path.parent_path_id)
        if (parent is None or parent.source_id != path.source_id or not path.branch_surface_id
                or not any(s.end_surface_id == path.branch_surface_id and s.end_mm is not None
                           and dist(s.end_mm, start) <= PREVIEW_POSITION_TOL_MM for s in parent.segments)):
            return None
        first = path.branch_surface_id.partition("/")[0]
    if first not in components:
        return None
    points = [start]
    names = [first]
    last = start
    for i, s in enumerate(path.segments):
        if not s.end_surface_id or s.end_mm is None or dist(last, s.start_mm) > PREVIEW_POSITION_TOL_MM:
            return None
        last = s.end_mm
        name, _, surface = s.end_surface_id.partition("/")
        if name == "observation" and s.end_event == "observed":
            # A ray can cross even an absorbing detector's plane outside its active area.
            # Only the terminal hit defines the destination of a DETECTED path.
            if i + 1 != len(path.segments):
                continue
            if surface not in detectors:
                return None
            name = surface
        elif name not in components:
            return None
        points.append(last)
        names.append(name)
    if names[-1] not in detectors or points[-1] != last:
        return None
    return RunChiefAxisV1(path_id=path.path_id, parent_path_id=path.parent_path_id, wavelength_nm=path.wavelength_nm,
                          points_design_mm=tuple(points), through=tuple(names))


def verified_axes(run, record, context):
    """An old record alone carries no trace. A complete run must pass the normal results verifier."""
    project = context.project
    keys = [beam.path_key for beam in context.beam_axes]
    # A dichroic used as a filter can split the beam too. The kernel already knows the routes.
    if (not isinstance(run, (str, Path)) or not (Path(run) / "manifest.json").is_file()
            or record.project.project_hash.digest != project.content_hash()
            or not any(is_child_key(parent, key) for parent in keys for key in keys)):
        return None
    from ..results import ResultsError, load_run

    try:
        results = load_run(run, verify=True)
    except ResultsError as exc:
        raise AssemblyPlanError(AssemblyPlanErrorCode.PROJECT_REJECTED, "Cannot verify the bound optical run.",
                                {"reason": exc.code}) from None
    manifest = results.result.manifest
    if (results.integrity_problems != () or manifest is None or manifest.input_hash != record.input_hash.digest
            or manifest.result_hash != record.result_hash.digest):
        raise AssemblyPlanError(AssemblyPlanErrorCode.PROJECT_REJECTED, "Inconsistent run for assembly chief rays.",
                                {"problems": list(results.integrity_problems or ())[:3]})
    paths = results.result.paths
    components = {c.instance_id for c in project.components}
    detectors = {o.observation_id for o in project.observations if o.absorbing}
    if not paths or detectors & components:
        return None
    parents = {p.path_id: p for p in paths}
    axes = [_detected(path, components, detectors, parents) for path in paths]
    if any(a is None for a in axes) or len(parents) != len(paths):
        return None
    return [a.model_dump(mode="json", exclude_none=True) for a in axes]


def matched_axes(revision, context):
    """Require a one-to-one match of *all* routes, including the reflected arms and their destinations.
    An absent, partial, stale or ambiguous trace leaves the original nominal screen intact.
    """
    bound = revision.bindings.optics_run
    if (bound is None or not bound.chief_axes or context.local_validation is None
            or revision.status.optics_results != "CURRENT"
            or context.project.content_hash() != bound.project_hash.digest
            or context.local_validation.record_hash() != bound.local_validation_hash.digest
            or len(bound.chief_axes) != len(context.beam_axes)):
        return {}
    passive = {o.observation_id for o in context.project.observations if not o.absorbing}
    if passive.intersection(c.instance_id for c in context.project.components):
        return {}
    routes = {}
    for axis in bound.chief_axes:
        # Successive surfaces of a single optic form one visit. Never fold a return pass.
        route = tuple(k for k, _ in groupby(axis.through))
        if route in routes:
            return {}
        routes[route] = axis
    matched = {}
    for beam in context.beam_axes:
        route = tuple(k for k in beam.through or () if k not in passive)
        hit = routes.pop(route, None)
        if hit is None:
            return {}
        matched[beam.path_key] = hit
    # Sharing a splitter does not make the reflected arms of different sources interchangeable.
    for key, hit in matched.items():
        parents = [axis.path_id for k, axis in matched.items() if is_child_key(k, key)]
        if parents != ([] if hit.parent_path_id is None else [hit.parent_path_id]):
            return {}
    return matched
