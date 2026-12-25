"""Light that passes beside the active area of the absorbing plane a beam ends on (issue #321): the planes it may reach read a
bound that holds it, and the planes it cannot reach stay known zeros (``FootprintBounds.passed_beside``, ``validation/turned_light.py``).

The references do not use the tracer's bounds: the closed form of a Gaussian beam's power beside a centred disc, a direct sum over
the beam's cross-section, and narrow beams launched inside the wide one, whose chief rays the tracer follows past the plane."""

from __future__ import annotations

import math

import numpy as np
import pytest

from os_optics import ValidationRequest, builders as B, validate
from os_optics.contracts import (
    ApertureStopInteraction,
    CircularAperture,
    EngineeringComponentSnapshot,
    PlaneSurface,
    ProjectSnapshot,
    Target,
)
from os_optics.contracts.optics import SagSurface

Q = math.sqrt(0.5)
WAIST_MM = 0.5
POWER_W = 1e-3
X = (1.0, 0.0, 0.0)


def _laser(y=0.0, z=0.0, waist=WAIST_MM):
    return B.laser("L", wavelength_nm=780.0, waist_radius_mm=waist, power_W=POWER_W, position=(0.0, y, z), direction=X)


def _detector(radius=1.0, y=0.0, **more):
    return B.observation_plane("detector", position=(20.0, y, 0.0), normal=X, radius_mm=radius, absorbing=True, **more)


def _plane(name, position, normal, radius=20.0, **more):
    return B.observation_plane(name, position=position, normal=normal, radius_mm=radius, **more)


BEHIND = _plane("behind", (50.0, 0.0, 0.0), X)


def _run(*components, planes, targets=()):
    return validate(ValidationRequest(project=ProjectSnapshot(components=components, observations=planes, targets=targets)))


def _observation(result, name):
    return next(o for o in result.observations if o.observation_id == name)


def _power(plane, **limit):
    return Target(target_id=f"{plane}-power", metric="power_W", observation_id=plane, unit="W", **limit)


@pytest.mark.parametrize("radius", [0.75, 1.0, 1.4])
def test_a_plane_behind_a_detector_reads_a_bound_that_holds_the_light_passing_beside_it(radius):
    passed = POWER_W * math.exp(-2.0 * radius**2 / WAIST_MM**2)
    result = _run(_laser(), planes=(_detector(radius), BEHIND), targets=(_power("behind", maximum=0.5 * passed),))
    behind = _observation(result, "behind")
    assert behind.quantity_state.value == "BOUNDED" and behind.total_power_W is None and behind.power_lower_bound_W == 0.0
    # (the beam is 20 mm from its waist: its radius on the detector is a hair above the waist radius)
    assert 0.999 * passed <= behind.power_upper_bound_W <= 1.02 * passed
    (light,) = behind.followed_light
    assert (light.kind, light.surface_id, light.path_id) == ("PAST_ACTIVE_AREA", "observation/detector", "L#0")
    assert result.targets[0].assessment.value == "INDETERMINATE"
    assert _observation(result, "detector").total_power_W == pytest.approx(POWER_W - passed, rel=1e-3)


def test_a_limit_the_bound_proves_is_still_decided():
    result = _run(_laser(), planes=(_detector(), BEHIND), targets=(_power("behind", maximum=1e-6),))
    assert result.targets[0].assessment.value == "MET"


@pytest.mark.parametrize("detector", [_detector(3.0), B.observation_plane("detector", position=(20.0, 0.0, 0.0), normal=X, absorbing=True)],
                         ids=["a detector wider than the beam", "a detector without an edge"])
def test_a_plane_behind_a_detector_that_takes_the_whole_beam_stays_a_known_zero(detector):
    result = _run(_laser(), planes=(detector, BEHIND), targets=(_power("behind", maximum=1e-12),))
    behind = _observation(result, "behind")
    assert behind.quantity_state.value == "KNOWN_ZERO" and behind.power_upper_bound_W == 0.0
    assert result.targets[0].assessment.value == "MET"


def test_planes_the_light_beside_the_detector_does_not_reach_stay_known_zeros():
    planes = (_detector(), BEHIND, _plane("before", (-30.0, 0.0, 0.0), X), _plane("above", (50.0, 60.0, 0.0), (0.0, 1.0, 0.0)),
              _plane("off axis", (50.0, 40.0, 0.0), X))
    result = _run(_laser(), planes=planes)
    assert {o.observation_id for o in result.observations if o.quantity_state.value == "KNOWN_ZERO"} == {"before", "above", "off axis"}


def test_a_second_detector_behind_takes_the_light_and_the_plane_after_it_is_dark():
    planes = (_detector(), _plane("second", (50.0, 0.0, 0.0), X, absorbing=True), _plane("last", (80.0, 0.0, 0.0), X))
    result = _run(_laser(), planes=planes)
    assert _observation(result, "second").quantity_state.value == "BOUNDED"
    assert _observation(result, "last").quantity_state.value == "KNOWN_ZERO"


def _half(y, tilt=0.0):
    """A detector whose edge cuts the beam: its centre ``y`` beside the axis, turned by ``tilt`` about ``z``."""
    return B.observation_plane("detector", position=(20.0, y, 0.0), normal=(math.cos(tilt), math.sin(tilt), 0.0), radius_mm=2.0, absorbing=True)


def _share_beside(y, tilt, lit=lambda across, along_z: np.ones_like(across, dtype=bool)):
    """The power of the beam beside ``_half``'s area, on the part ``lit`` of its cross-section."""
    u, v = np.meshgrid(np.linspace(-3.0, 3.0, 2401), np.linspace(-3.0, 3.0, 2401))
    density = 2.0 * POWER_W / (math.pi * WAIST_MM**2) * np.exp(-2.0 * (u * u + v * v) / WAIST_MM**2)
    beside = ((u - y) / math.cos(tilt)) ** 2 + v * v > 2.0**2
    return float(np.sum(density[beside & lit(u, v)])) * 0.0025**2


@pytest.mark.parametrize("tilt", [0.0, 0.6])
def test_a_mirror_behind_a_detector_that_cuts_the_beam_sends_the_rest_to_a_plane(tilt):
    y = 1.8 * math.cos(tilt)  # (the area's lower edge crosses the beam 0.2 mm below its axis)
    mirror = B.mirror("M", position=(45.0, 0.0, 0.0), normal=(-Q, Q, 0.0), reflectance=1.0, clear_radius_mm=5.0)
    planes = (_half(y, tilt), _plane("up", (45.0, 30.0, 0.0), (0.0, 1.0, 0.0)), _plane("down", (45.0, -30.0, 0.0), (0.0, 1.0, 0.0)))
    result = _run(_laser(), mirror, planes=planes)
    passed = _share_beside(y, tilt)
    assert passed > 0.1 * POWER_W
    up = _observation(result, "up")
    assert up.quantity_state.value == "BOUNDED" and 0.98 * passed <= up.power_upper_bound_W <= 1.05 * passed
    assert _observation(result, "down").quantity_state.value == "KNOWN_ZERO"
    # (a narrow beam inside the wide one passes the detector and lights the plane)
    narrow = _run(_laser(y=-0.9, waist=0.05), mirror, planes=planes)
    assert _observation(narrow, "up").total_power_W == pytest.approx(POWER_W, rel=1e-6)


def test_the_light_beside_a_detector_is_never_more_than_the_beam():
    behind = _observation(_run(_laser(), planes=(_half(1.8), BEHIND)), "behind")
    assert behind.quantity_state.value == "BOUNDED"
    assert _share_beside(1.8, 0.0) <= behind.power_upper_bound_W <= POWER_W * (1.0 + 1e-9)


def test_a_lens_and_a_window_behind_the_detector_pass_the_light_on():
    lens = B.singlet_lens("lens", position=(40.0, 0.0, 0.0), clear_radius_mm=6.0, r1_mm=30.0, r2_mm=-30.0, thickness_mm=3.0, material="N-BK7")
    result = _run(_laser(), lens, planes=(_detector(), _plane("behind", (60.0, 0.0, 0.0), X), _plane("back", (-40.0, 0.0, 0.0), X, 60.0)))
    passed = POWER_W * math.exp(-8.0)
    behind, back = _observation(result, "behind"), _observation(result, "back")
    assert behind.quantity_state.value == "BOUNDED" and behind.power_upper_bound_W >= 0.9 * passed
    # (two uncoated faces return some of it, past the detector again)
    assert back.quantity_state.value == "BOUNDED" and 0.0 < back.power_upper_bound_W < 0.5 * passed


def test_a_detector_inside_a_cone_of_light_lets_the_rest_of_the_rays_pass():
    """Behind an axicon the rays form a cone and no Gaussian beam: the pupil rays beside the detector tell how much passes."""
    plate = B.window("AX", position=(5.0, 0.0, 0.0), clear_radius_mm=5.0, thickness_mm=5.0, material="N-BK7")
    front, back = plate.surfaces
    cone = SagSurface(surface_id="cone", origin_mm=back.origin_mm, normal=back.normal, u_axis=X, curvature_per_mm=0.0,
                      linear_sag_coefficient=-0.2, aperture=back.aperture, medium_positive=back.medium_positive,
                      medium_negative=back.medium_negative, interaction=back.interaction)
    axicon = plate.model_copy(update={"surfaces": (front, cone)})
    mirror = B.mirror("M", position=(45.0, 0.0, 0.0), normal=(-Q, Q, 0.0), reflectance=1.0, clear_radius_mm=12.0)
    reaching = _observation(_run(_laser(), axicon, planes=(_plane("detector", (20.0, 0.0, 0.0), X),)), "detector").total_power_W
    for radius in (0.8, 1.2):
        planes = (_detector(radius), _plane("up", (45.0, 30.0, 0.0), (0.0, 1.0, 0.0), 40.0), _plane("down", (45.0, -30.0, 0.0), (0.0, 1.0, 0.0)))
        result = _run(_laser(), axicon, mirror, planes=planes)
        detected = _observation(result, "detector").total_power_W
        (past,) = [f for f in _observation(result, "up").followed_light if f.kind == "PAST_ACTIVE_AREA"]
        assert 0.0 < detected < reaching
        # (nothing bounds the width of such a beam, so the light may cross the plane before the mirror as well as after it)
        assert (1.0 - 1e-9) * (reaching - detected) <= past.power_W <= (2.0 + 1e-9) * (reaching - detected)
        assert not [f for f in _observation(result, "down").followed_light if f.kind == "PAST_ACTIVE_AREA"]


def test_an_annulus_a_detector_counts_whole_leaves_a_bound_of_what_lies_beside_it():
    """Behind a central obstruction a detector that takes all but a small part of the annulus counts it whole."""
    stop = PlaneSurface(surface_id="stop", origin_mm=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), mount_margin_mm=10.0,
                        aperture=CircularAperture(radius_mm=4.0, obstruction_radius_mm=0.25), medium_positive="air", medium_negative="air",
                        interaction=ApertureStopInteraction())
    obstruction = EngineeringComponentSnapshot(instance_id="stop", role="aperture", pose=B._pose((5.0, 0.0, 0.0), X), surfaces=(stop,))
    behind = _observation(_run(_laser(), obstruction, planes=(_detector(1.4), BEHIND)), "behind")
    beside = POWER_W * math.exp(-2.0 * 1.4**2 / WAIST_MM**2)
    assert behind.quantity_state.value == "BOUNDED" and beside <= behind.power_upper_bound_W <= 2.0 * beside
