"""Automatic imaging launch discs against the analytic projection of a tilted, decentered circular stop."""

from __future__ import annotations

import math

import pytest

from os_optics.errors.status import QuantityState
from os_optics.results import load_run

from declared_helpers import declared_component, stop_model, with_models
from local_helpers import ALONG_X, plane, project, quat_multiply, run, source, turn_about_z

RADIUS_MM = 1.5
TILT = math.radians(30.0)


@pytest.fixture(scope="module")
def stopped():
    # Parallel rays, waist radius 1 mm. The tilted axis crosses x=0 at y=1.25 mm, still inside
    # the stop. A disc of radius 2 mm cuts off the far side of the tilted field alone.
    rotation = turn_about_z(math.cos(TILT / 2), math.sin(TILT / 2))
    axial = source("AXIS", (-12.0, 0.0, 0.0))
    tilted = source("TILT", (-12.0, 1.25 - 12.0 * math.tan(TILT), 0.0), quaternion=quat_multiply(rotation, ALONG_X))
    stop = declared_component("STOP", "aperture", "stop")
    image = plane("image", (10.0, 0.0, 0.0), radius_mm=20.0)
    model = stop_model(opening_radius_mm=str(RADIUS_MM), edge_radius_mm="16")
    return load_run(run(with_models(project([axial, tilted, stop], [image]), [model])))


def _check_pupil(doc, source_id, tilt):
    # At the stop, y = offset + u / cos(tilt), z = v in launch coordinates u,v.
    # Back projection gives a uniform ellipse with semiaxes a,b. The spot is measured
    # normal to the parallel rays, so it has the same variances a^2/4 and b^2/4.
    a, b = RADIUS_MM * math.cos(tilt), RADIUS_MM
    prefix = source_id + "#0."
    rays = doc.arrays[prefix + "rays"]
    pitch_mm = 2 * rays["launch_radius_beam_radii"] / rays["launch_grid"][-1]
    assert rays["pupil"] == "APERTURE"
    assert not any(rays["launch_rim_arrivals"])
    assert rays["rays_arrived"][-1] * pitch_mm**2 == pytest.approx(math.pi * a * b, rel=0.01)
    spot = doc.quantity(prefix + "geometric_spot_rms_radius")
    assert spot.state is QuantityState.KNOWN and spot.unit == "um"
    assert spot.value == pytest.approx(1000 * math.hypot(a, b) / 2, rel=0.005)
    return spot


def test_vignetted_field_grows_past_the_first_blocked_ray(stopped):
    doc = stopped.imaging("image", {"diffraction": False})
    assert _check_pupil(doc, "AXIS", 0.0).convergence.converged
    assert _check_pupil(doc, "TILT", TILT).convergence.converged
    assert doc.arrays["AXIS#0.rays"]["pupil_search_radii"] == 2.0
    assert doc.arrays["TILT#0.rays"]["pupil_search_radii"] == 3.0


def test_a_stated_radius_remains_the_callers_pupil(stopped):
    request = {"fields": ["TILT"], "diffraction": False}
    small = stopped.imaging("image", {**request, "launch_radius_beam_radii": 2.0})
    rays = small.arrays["TILT#0.rays"]
    assert rays["pupil_search_radii"] is None and rays["launch_radius_beam_radii"] == 2.0
    assert all(rays["launch_rim_arrivals"])
    # Doubling the grid on a truncated disc can converge to an underestimate.
    spot = small.quantity("TILT#0.geometric_spot_rms_radius")
    assert spot.state is QuantityState.KNOWN and spot.convergence.converged
    for radius in (3.0, 4.0):
        wide = stopped.imaging("image", {**request, "launch_radius_beam_radii": radius})
        assert spot.value < 0.95 * _check_pupil(wide, "TILT", TILT).value


def test_search_limit_is_local_to_the_unresolved_field(stopped):
    doc = stopped.imaging("image", {"max_launch_radius_beam_radii": 2.0})
    _check_pupil(doc, "AXIS", 0.0)
    field = doc.quantity("TILT#0.field")
    assert field.state is QuantityState.OUT_OF_MODEL_SCOPE and field.reason == "PUPIL_UNDERSAMPLED"
    assert "max_launch_radius_beam_radii" in field.message and field.value is None
    assert not any(q.value is not None or q.values_ref for q in doc.quantities if q.scope.source_id == "TILT")
    # The limit lies between two growth steps. Use it if it can enclose the pupil.
    enough = stopped.imaging("image", {"fields": ["TILT"], "max_launch_radius_beam_radii": 2.7,
                                        "diffraction": False, "convergence": False})
    assert enough.arrays["TILT#0.rays"]["pupil_search_radii"] == 2.7
    assert _check_pupil(enough, "TILT", TILT).convergence.converged is None


@pytest.mark.parametrize(("opening", "count"), [
    # At 16 samples, the nearest launch rows lie 0.125 mm off axis. They miss the ends of
    # the ellipse. At 32 samples, the closer rows reveal that the pupil reaches the rim.
    ({"opening_shape": {"kind": "ELLIPSE"}, "opening_half_widths_mm": ["2.1", "0.2"]}, 16),
    # A wider disc misses this narrow slit entirely at 16 samples.
    ({"opening_half_widths_mm": ["2.4", "0.16"]}, 16),
    # Only the central row of an odd grid passes. Its doubled grid misses the slit.
    ({"opening_half_widths_mm": ["0.8", "0.02"]}, 17),
])
def test_a_narrow_pupil_must_stay_resolved_after_growth_and_refinement(opening, count):
    stop = declared_component("STOP", "aperture", "stop")
    doc = project([source(), stop], [plane("image", (10.0, 0.0, 0.0))])
    results = load_run(run(with_models(doc, [stop_model(edge_radius_mm="12", **opening)])))
    coarse = results.imaging("image", {"launch_grid": count, "diffraction": False})
    assert coarse.quantity("SRC#0.field").reason == "PUPIL_UNDERSAMPLED"
    resolved = results.imaging("image", {"launch_grid": 128, "diffraction": False})
    assert resolved.arrays["SRC#0.rays"]["launch_rim_arrivals"] == [0, 0]
    assert resolved.quantity("SRC#0.geometric_spot_rms_radius").state is QuantityState.KNOWN
