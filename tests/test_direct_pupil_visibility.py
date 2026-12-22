"""Direct pupil visibility at finite faces. All dimensions are synthetic, in mm."""

from __future__ import annotations

import math

import numpy as np
import pytest

from os_optics import ValidationRequest
from os_optics.contracts import CircularAperture
from os_optics.results.direct_pupil import PupilLine, direct_pupil

from test_radiometry import _request, _slab, _stop
from test_sag_surfaces import sag


def _line(*faces, distance=2.0):
    materials = _slab(alpha=0)["project"]["materials"]
    request = ValidationRequest.model_validate(_request(*faces, materials=materials, distance=distance))
    return PupilLine(direct_pupil(request, "image", 90.0, None), 550.0)


@pytest.mark.parametrize("depth,coeffs,clear,distance,passes", [
    (1, (1,), 0.75, 2, False),  # second root in the opaque part on the way to the image
    (1, (1,), 1.00, 2, False),  # even another clear crossing would be an extra interaction
    (3, (-2,), 0.75, 2, False),  # second root inside glass on the way back to the plane
    (1, (4, -3.3), 0.65, 2, False),  # two more roots before the edge, despite equal endpoint signs
    (1, (1,), 0.75, 0.5, True),  # a return beyond the image cannot clip this segment
    (1, (0.5,), 0.75, 2, True),  # no continuation of the quartic beyond the edge
])
def test_second_contact_between_successive_hits(depth, coeffs, clear, distance, passes):
    # Aim at the quartic vertex with sin(theta) = 1/2 in glass and 3/4 in air. On the image side
    # z/r = sqrt(7)/3, so z=r^4 is met again at r=0.959. On the object side z/r = -sqrt(3),
    # so z=-2r^4 is met again at r=0.953. Both opaque crossings are inside the 1 mm profile.
    radius = max(1.5, depth / math.sqrt(3) + 0.1)
    front = dict(_stop(radius), surface_id="front", medium_positive="glass", interaction={"kind": "refract"},
                 origin_mm=[0, 0, -depth])
    back = sag("back", coeffs=coeffs, neg="glass", aperture=CircularAperture(radius_mm=clear),
               margin=radius - clear).model_dump()
    back["profile_edge"] = {"edge": {"shape": "circle", "radius_mm": 1}, "walls_to": ["front"]}
    line = _line(front, back, distance=distance)
    landing = 3 * distance / math.sqrt(7)
    forward, _ = line.forward(np.array([[(depth / radius)**2 / 3, 0.5, 0.75**2], [0, 0, 0]]))
    assert forward.passed.tolist() == [passes, True]
    assert forward.radius_mm == pytest.approx([landing if passes else math.inf, 0])
    for power in (False, True):
        reverse = line.reverse(landing, np.array([0.]), np.array([-0.75]), power=power)
        assert reverse.passed.tolist() == [passes]
    assert line.pupil.failures == 0


def test_entrance_shadow_can_belong_to_a_later_face():
    # A narrow stop at z=0 fits inside a flared profile z=0.25-1.25r^4. The incoming ray r=-1.2z
    # meets its opaque flange at z=-1, r=1.2 before it could reach the stop centre. The outgoing
    # line r=1.2z would meet the clear part of that same profile between z=0 and z=0.25.
    back = sag("back", z=0.25, coeffs=(-1.25,), aperture=CircularAperture(radius_mm=0.5), margin=1).model_dump()
    back["profile_edge"] = {"edge": {"shape": "circle", "radius_mm": 1}}
    line = _line(_stop(0.1), back, distance=0.5)
    sine = 1.2 / math.hypot(1, 1.2)
    forward, _ = line.forward(np.array([[0, 0, sine**2], [0, 0, 0]]))
    assert forward.passed.tolist() == [False, True]
    for power in (False, True):
        assert not line.reverse(0.6, np.array([0.]), np.array([-sine]), power=power).passed.any()


def test_curved_face_can_block_a_nonadjacent_segment_in_either_direction():
    # The stop at z=0.5 clears r=0.567. It ends before the quartic reaches its plane. The earlier
    # face nevertheless returns to the ray between the stop and the image, at r=0.959.
    front = sag("front", coeffs=(1,), aperture=CircularAperture(radius_mm=0.75), margin=0.25)
    line = _line(front, dict(_stop(0.65), origin_mm=[0, 0, 0.5]))
    forward, _ = line.forward(np.array([[0, 0, 0.75**2], [0, 0, 0]]))
    assert forward.passed.tolist() == [False, True]
    for power in (False, True):
        reverse = line.reverse(6 / math.sqrt(7), np.array([0.]), np.array([-0.75]), power=power)
        assert not reverse.passed.any()


@pytest.mark.parametrize("wall", [False, True])
def test_side_wall_between_two_planes_clips_an_intermediate_leg(wall):
    # Isolate the wall by bending the ray at r=1.1, z=1 between the two plane openings of radius 1.
    # The plane owning the wall has zero slope. Its own plane cannot be hit a second time.
    front = _stop(1)
    if wall:
        front["profile_edge"] = {"walls_to": ["back"]}
    middle = sag("middle", z=1 - 1.1 * 0.9 / 2, c=0.9 / 1.1, k=-1, pos="glass",
                 aperture=CircularAperture(radius_mm=1.2))
    back = dict(_stop(1), surface_id="back", origin_mm=[0, 0, 2], medium_negative="glass",
                interaction={"kind": "refract"})
    line = _line(front, middle, back, distance=3)
    incident, tilt = math.atan(0.2), math.atan(0.9)
    glass = math.asin(math.sin(incident + tilt) / 1.5) - tilt
    air = math.asin(1.5 * math.sin(glass))
    landing = 1.1 + math.tan(glass) + math.tan(air)
    forward, _ = line.forward(np.array([[0.9**2, 0, math.sin(incident)**2], [0, 0, 0]]))
    assert forward.passed.tolist() == [not wall, True]
    assert forward.radius_mm == pytest.approx([math.inf if wall else landing, 0])
    for power in (False, True):
        reverse = line.reverse(landing, np.array([0.]), np.array([-math.sin(air)]), power=power)
        assert reverse.passed.tolist() == [not wall]
