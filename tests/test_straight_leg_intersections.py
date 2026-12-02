"""Candidate distances survive observation crossings and expire at physical surfaces."""

from collections import Counter

import numpy as np
import pytest

from os_optics import NumericalConfig, builders as B
from os_optics.contracts import (
    AbsorberInteraction, CircularAperture, EngineeringComponentSnapshot, Pose3D, ProjectSnapshot,
    SagSurface, ZernikeSag, ZernikeSagTerm,
)
from os_optics.optics.materials.library import MaterialLibrary
from os_optics.optics.rays import tracer as rays
from os_optics.optics.surfaces.geometry import PlaneBatch, SphereBatch
from os_optics.scene.lower import lower_scene

X = (1.0, 0.0, 0.0)


def _source():
    return B.laser("L", wavelength_nm=780.0, waist_radius_mm=0.5, position=(0, 0, 0), direction=X)


def _plane(name, x, normal=X, *, absorbing=False):
    return B.observation_plane(name, position=(x, 0, 0), normal=normal, radius_mm=10.0, absorbing=absorbing)


def _tracer(components, observations, max_steps=2048):
    project = ProjectSnapshot(components=(_source(), *components), observations=observations)
    cfg = NumericalConfig(max_trace_steps=max_steps)
    library = MaterialLibrary(project.materials, cfg)
    scene, _ = lower_scene(project, cfg, library)
    return rays.Tracer(scene, library, cfg)


def _record_batch(monkeypatch, batch):
    calls = []
    solve = batch.times

    def times(self, origin, direction, cfg):
        calls.append((origin[0, 0], direction[0, 0]))
        result = solve(self, origin, direction, cfg)
        result.setflags(write=False)
        return result

    monkeypatch.setattr(batch, "times", times)
    return calls


@pytest.mark.parametrize(("steps", "reached", "termination"), [
    (4, ["B", "C", "D"], "ESCAPED"),
    (2, ["B", "C"], "TRACE_BUDGET"),
])
def test_observation_steps_reuse_distances_and_keep_their_budget(monkeypatch, steps, reached, termination):
    calls = _record_batch(monkeypatch, PlaneBatch)
    planes = (_plane("B", 10.0), _plane("C", 20.0, B.unit((1, 0.5, 0))), _plane("D", 30.0))
    tracer = _tracer((), planes, steps)
    trace = tracer.run()

    assert [arrival.observation_id for arrival in trace.arrivals] == reached
    assert tracer.schedule.steps == steps
    (path,) = trace.paths
    assert path.termination == termination
    tilted = trace.arrivals[1]
    assert tilted.pupil_points.size
    np.testing.assert_allclose((tilted.pupil_points - tilted.plane_origin) @ tilted.plane_normal, 0.0, atol=1e-12)
    assert calls == [(0.0, 1.0)]


def test_reflection_recomputes_both_plane_and_sphere_distances(monkeypatch):
    plane_calls = _record_batch(monkeypatch, PlaneBatch)
    sphere_calls = _record_batch(monkeypatch, SphereBatch)
    mirror = B.spherical_mirror("M", position=(50, 0, 0), normal=(-1, 0, 0),
                               radius_of_curvature_mm=200, clear_radius_mm=10)
    trace = _tracer((mirror,), (_plane("B", 10.0), _plane("C", 25.0), _plane("D", 50.0))).run()

    assert [arrival.observation_id for arrival in trace.arrivals] == ["B", "C", "D", "D", "C", "B"]
    assert [arrival.direction[0] for arrival in trace.arrivals] == [1.0, 1.0, 1.0, -1.0, -1.0, -1.0]
    returning = trace.arrivals[3]
    assert returning.crossing_index == 1 and returning.pupil_points.size > 0
    np.testing.assert_array_equal(returning.pupil_points[:, 0], 50.0)
    assert returning.length_mm == returning.opl_mm == 50.0
    (path,) = trace.paths
    assert path.termination == "ESCAPED"
    assert path.geometric_path_length_mm == path.optical_path_length_mm == 90.0
    assert plane_calls == sphere_calls == [(0.0, 1.0), (50.0, -1.0)]


def _curved_absorber(name, x, sag_shape=None):
    face = SagSurface(surface_id="face", origin_mm=(x, 0, 0), normal=X, u_axis=(0, 1, 0),
                      curvature_per_mm=0.01, sag_shape=sag_shape, aperture=CircularAperture(radius_mm=5.0),
                      interaction=AbsorberInteraction())
    return EngineeringComponentSnapshot(instance_id=name, pose=Pose3D(), surfaces=(face,))


def test_sag_distances_are_reused_while_freeform_solves_are_recorded(monkeypatch):
    calls = Counter()
    solve = rays.intersect

    def intersect(surface, origin, direction, cfg):
        if len(origin) > 1:  # the table, apart from the single-ray probes for power bounds
            calls[surface.surface_id] += 1
        return solve(surface, origin, direction, cfg)

    monkeypatch.setattr(rays, "intersect", intersect)
    shape = ZernikeSag(indexing="NOLL", normalization="RMS_ORTHONORMAL", normalization_radius_mm=5.0,
                       terms=(ZernikeSagTerm(index=4, value_mm=0.01),))
    tracer = _tracer((_curved_absorber("S", 50), _curved_absorber("F", 60, shape)),
                     (_plane("B", 10), _plane("C", 20), _plane("D", 30, absorbing=True)))
    trace = tracer.run()

    assert [arrival.observation_id for arrival in trace.arrivals] == ["B", "C", "D"]
    (path,) = trace.paths
    assert path.termination == "DETECTED"
    assert calls["F/face"] == tracer.schedule.steps == 3
    freeform = tracer.scene.surfaces[tracer.scene.surface_index["F/face"]].freeform
    assert freeform is not None and freeform.stats.solved_rays > 0
    assert calls["S/face"] == 1
