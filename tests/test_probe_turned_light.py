"""What a surface beside its chief ray turns out of a ghost, or out of the annulus behind a central obstruction, is in the bound of
the planes it may reach (issue #301; ``FootprintBounds.turn_aside``, ``validation/turned_light.py``).

References: the Gaussian share on a tilted disc by direct integration, and the annulus as the unobstructed beam's share there."""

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

Q = math.sqrt(0.5)
X = (1.0, 0.0, 0.0)
WAIST_MM, WAVELENGTH_NM, POWER_W = 0.5, 780.0, 1e-3
TILT = math.radians(5.0)
#: The direction of the window's reflections, and the direction across it a mirror beside them sends light to.
GHOST = (-math.cos(2.0 * TILT), -math.sin(2.0 * TILT), 0.0)
ACROSS = (-GHOST[1], GHOST[0], 0.0)


def _laser(waist=WAIST_MM):
    return B.laser("L", wavelength_nm=WAVELENGTH_NM, waist_radius_mm=waist, power_W=POWER_W, position=(-30.0, 0.0, 0.0), direction=X)


def _run(*components, planes, targets=()):
    return validate(ValidationRequest(project=ProjectSnapshot(components=components, observations=planes, targets=targets)))


def _observation(result, name):
    return next(o for o in result.observations if o.observation_id == name)


def _radius(z_mm):
    return WAIST_MM * math.sqrt(1.0 + (z_mm * WAVELENGTH_NM * 1e-6 / (math.pi * WAIST_MM**2)) ** 2)


def _share_on_mirror(offset, w):
    """The part of a round Gaussian beam of radius ``w`` on a 45 deg mirror's 1 mm disc centred ``offset`` beside its axis."""
    u, v = np.meshgrid(np.linspace(-1.0, 1.0, 2001), np.linspace(-1.0, 1.0, 2001))
    inside = u * u + v * v <= 1.0
    across, along = offset + Q * u[inside], v[inside]
    return float(np.sum(2.0 / (math.pi * w * w) * np.exp(-2.0 * (across**2 + along**2) / w**2))) * Q * 1e-6


def _mirror_beside_the_ghosts(offset, *targets, extra=()):
    """A window tilted by 5 deg sends a reflection from each face back; a mirror 60 mm on stands ``offset`` beside them."""
    window = B.window("W", position=(40.0, 0.0, 0.0), axis=(math.cos(TILT), math.sin(TILT), 0.0), clear_radius_mm=10.0, thickness_mm=2.0,
                      material="N-BK7")
    at = tuple(c + 60.0 * g + offset * a for c, g, a in zip((40.0, 0.0, 0.0), GHOST, ACROSS))
    mirror = B.mirror("M", position=at, normal=tuple((a - g) * Q for g, a in zip(GHOST, ACROSS)), reflectance=1.0, clear_radius_mm=1.0)
    planes = (B.observation_plane("E", position=tuple(p + 30.0 * a for p, a in zip(at, ACROSS)), normal=ACROSS, radius_mm=8.0),
              B.observation_plane("other", position=tuple(p - 30.0 * a for p, a in zip(at, ACROSS)), normal=ACROSS, radius_mm=8.0),
              B.observation_plane("D", position=(80.0, 0.0, 0.0), normal=X, radius_mm=20.0, absorbing=True))
    return _run(_laser(), window, mirror, *extra, planes=planes, targets=targets)


@pytest.mark.parametrize("offset", [1.0, 1.4])
def test_the_part_of_a_ghost_a_mirror_beside_it_turns_is_in_the_planes_bound(offset):
    n = 1.5112  # (N-BK7 at 780 nm)
    face = ((n - 1.0) / (n + 1.0)) ** 2
    turned = POWER_W * face * _share_on_mirror(offset, _radius(130.0))  # (the front face's ghost, whose axis runs through the window's centre)
    limit = Target(target_id="dark", metric="power_W", observation_id="E", unit="W", maximum=0.5 * turned)
    result = _mirror_beside_the_ghosts(offset, limit)
    seen = _observation(result, "E")
    assert seen.quantity_state.value == "BOUNDED" and turned <= seen.power_upper_bound_W <= 50.0 * turned
    assert {f.kind for f in seen.followed_light} == {"UNTRACED_REFLECTION"}
    assert result.targets[0].assessment.value == "INDETERMINATE"


def test_a_mirror_the_ghosts_clear_turns_nothing_and_another_direction_stays_dark():
    for offset, plane in ((4.0, "E"), (1.0, "other")):
        dark = _observation(_mirror_beside_the_ghosts(offset), plane)
        # What is left is light below the tracing floor, which has no place and bounds every plane it may cross.
        assert dark.followed_light == () and dark.power_upper_bound_W < 1e-8 * POWER_W


def _obstructed(mirror_y, *targets):
    """A stop with a 0.25 mm obstruction on the axis 20 mm before a mirror whose centre lies ``mirror_y`` beside the axis."""
    stop = PlaneSurface(surface_id="stop", origin_mm=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), mount_margin_mm=0.0,
                        aperture=CircularAperture(radius_mm=4.0, obstruction_radius_mm=0.25), medium_positive="air", medium_negative="air",
                        interaction=ApertureStopInteraction())
    obstruction = EngineeringComponentSnapshot(instance_id="stop", role="aperture", pose=B._pose((-20.0, 0.0, 0.0), X), surfaces=(stop,))
    mirror = B.mirror("M", position=(0.0, mirror_y, 0.0), normal=(-Q, Q, 0.0), reflectance=1.0, clear_radius_mm=1.0)
    planes = (B.observation_plane("up", position=(0.0, 60.0, 0.0), normal=(0.0, 1.0, 0.0), radius_mm=50.0),
              B.observation_plane("down", position=(0.0, -60.0, 0.0), normal=(0.0, 1.0, 0.0), radius_mm=50.0),
              B.observation_plane("ahead", position=(60.0, 0.0, 0.0), normal=X, radius_mm=50.0, absorbing=True))
    return _run(_laser(), obstruction, mirror, planes=planes, targets=targets)


@pytest.mark.parametrize("y", [1.4, 1.6])
def test_the_part_of_an_annulus_a_mirror_beside_it_turns_is_in_the_planes_bound(y):
    turned = POWER_W * _share_on_mirror(y, _radius(30.0))  # (the obstruction's shadow ends 0.25 mm off the axis, the mirror begins farther out)
    result = _obstructed(y, Target(target_id="dark", metric="power_W", observation_id="up", unit="W", maximum=0.5 * turned))
    up = _observation(result, "up")
    assert up.quantity_state.value == "BOUNDED" and turned <= up.power_upper_bound_W <= 8.0 * turned
    assert result.targets[0].assessment.value == "INDETERMINATE"
    assert _observation(result, "down").quantity_state.value == "KNOWN_ZERO"


def test_an_annulus_that_clears_the_mirror_leaves_the_plane_dark():
    assert _observation(_obstructed(4.0), "up").quantity_state.value == "KNOWN_ZERO"


def test_a_ghost_that_passes_beside_a_detector_is_in_the_bound_of_the_plane_behind():
    """The window's ghosts fall partly beside a small detector they end on."""
    window = B.window("W", position=(40.0, 0.0, 0.0), axis=(math.cos(TILT), math.sin(TILT), 0.0), clear_radius_mm=10.0, thickness_mm=2.0,
                      material="N-BK7")

    def plane(name, distance, radius, absorbing=False):
        at = tuple(c + distance * g for c, g in zip((40.0, 0.0, 0.0), GHOST))
        return B.observation_plane(name, position=at, normal=GHOST, radius_mm=radius, absorbing=absorbing)

    dump = B.observation_plane("D", position=(80.0, 0.0, 0.0), normal=X, radius_mm=20.0, absorbing=True)
    result = _run(_laser(), window, planes=(plane("small", 60.0, 0.8, absorbing=True), plane("behind", 75.0, 6.0), dump))
    n = 1.5112
    passed = POWER_W * ((n - 1.0) / (n + 1.0)) ** 2 * math.exp(-2.0 * 0.8**2 / _radius(130.0) ** 2)
    behind = _observation(result, "behind")
    assert behind.quantity_state.value == "BOUNDED" and behind.power_upper_bound_W >= 0.98 * passed


def _rotated_ellipse(mirror_x, *targets):
    """A beam of 0.3 and 0.6 mm waist whose axes lie 45 deg off the plane of incidence of a fold: behind the fold no Gaussian state is
    carried (twisted astigmatism), and the pupil rays reach about 1.1 beam radii. It goes on along +y past a 45 deg mirror whose centre
    lies ``mirror_x`` beside it 60 mm behind the fold, which turns what it meets along +x."""
    source = B.laser("L", wavelength_nm=780.0, waist_radius_mm=0.3, waist_radius_y_mm=0.6, power_W=POWER_W, position=(-50.0, 0.0, 0.0),
                     direction=X, up=(0.0, 1.0, 1.0))
    fold = B.mirror("F", position=(0.0, 0.0, 0.0), normal=(-Q, Q, 0.0), clear_radius_mm=10.0, reflectance=1.0)
    beside = B.mirror("M", position=(mirror_x, 60.0, 0.0), normal=(Q, -Q, 0.0), clear_radius_mm=1.0, reflectance=1.0)
    planes = (B.observation_plane("aside", position=(60.0, 60.0, 0.0), normal=X, radius_mm=20.0),
              B.observation_plane("other", position=(-60.0, 60.0, 0.0), normal=X, radius_mm=20.0),
              B.observation_plane("ahead", position=(0.0, 120.0, 0.0), normal=(0.0, 1.0, 0.0), radius_mm=20.0, absorbing=True))
    return _run(source, fold, beside, planes=planes, targets=targets)


def _share_of_ellipse(mirror_x):
    """The part of the 45 deg rotated elliptical Gaussian beam on the mirror's disc, by direct integration (110 mm from its waist)."""
    u, v = np.meshgrid(np.linspace(-1.0, 1.0, 1501), np.linspace(-1.0, 1.0, 1501))
    inside = u * u + v * v <= 1.0
    x, z = mirror_x + Q * u[inside], v[inside]
    wx, wy = (w * math.sqrt(1.0 + (110.0 * 780e-6 / (math.pi * w * w)) ** 2) for w in (0.3, 0.6))
    density = [2.0 / (math.pi * wx * wy) * np.exp(-2.0 * (((x + s * z) * Q / wx) ** 2 + ((z - s * x) * Q / wy) ** 2)) for s in (1.0, -1.0)]
    first, second = (float(np.sum(part)) * Q * (2.0 / 1500) ** 2 for part in density)
    assert first == pytest.approx(second, rel=1e-3)  # (the mirror is symmetric: either sense of the rotation)
    return first


@pytest.mark.parametrize("x", [1.6, 1.9])
def test_the_tail_of_a_beam_without_a_gaussian_state_a_mirror_beside_it_turns_is_in_the_planes_bound(x):
    """None of the pupil rays meets the mirror (issue #333)."""
    turned = POWER_W * _share_of_ellipse(x)
    result = _rotated_ellipse(x, Target(target_id="dark", metric="power_W", observation_id="aside", unit="W", maximum=0.5 * turned))
    aside = _observation(result, "aside")
    (light,) = [f for f in aside.followed_light if f.surface_id == "M/face"]
    assert light.kind == "TURNED_LIGHT" and turned <= light.power_W
    assert aside.quantity_state.value == "BOUNDED" and light.power_W <= aside.power_upper_bound_W < 0.2 * POWER_W
    assert result.targets[0].assessment.value == "INDETERMINATE"
    assert _observation(result, "other").quantity_state.value == "KNOWN_ZERO"


def test_a_mirror_the_beam_without_a_gaussian_state_clears_turns_nothing():
    assert _observation(_rotated_ellipse(6.0), "aside").quantity_state.value == "KNOWN_ZERO"
