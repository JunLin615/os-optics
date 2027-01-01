"""Conservative rectangular separation under placement, with the original sampled search as a control."""

from __future__ import annotations

import math
from dataclasses import replace
from itertools import product
from types import SimpleNamespace

import pytest

from os_optics.optical_solids import bodies, checks
from os_optics.optical_solids.checks import TOLERANCE_MM

ORIGIN = (0.0, 0.0, 0.0)
IDENTITY = (1.0, 0.0, 0.0, 0.0)
TILT = (0.9, 0.4, -0.2, 0.1)


def _box(half=(0.75, 0.75, 1.0), center=ORIGIN):
    return SimpleNamespace(kind="BOX", center_mm=center, half_extents_mm=half)


def _placed(name, geometry, position=ORIGIN, orientation=IDENTITY):
    return checks.PlacedBody(bodies.envelope_body(name, geometry), position, orientation)


def _full_grid(piece, patch):
    for u, v in patch.parameters():
        p = patch.point(u, v)
        if p is not None:
            yield p


def _unpruned(monkeypatch):
    monkeypatch.setattr(checks, "_box", lambda _: None)
    monkeypatch.setattr(bodies, "_boundary_extrema", _full_grid)


def test_tilted_array_uses_plane_separation_even_when_world_boxes_and_spheres_intersect(monkeypatch):
    def unexpected(*args):
        pytest.fail("a proved separation or containment must not build a surface grid")

    monkeypatch.setattr(checks, "_samples", unexpected)
    monkeypatch.setattr(checks, "_sampled_contact", unexpected)
    base = _placed("A", _box(), (6.0, -8.0, 45.0), TILT)
    unit = _box((4.0, 4.0, 1.0))
    members = [_placed(f"M{i}{j}", _box(), base.to_world((2.0*i, 2.0*j, 0.0)), TILT)
               for i, j in product((-1, 0, 1), repeat=2)]
    assert not checks.envelope_issues("U", unit, base.position_mm, TILT, members)
    assert not checks.intrusion_issues("V", unit, base.to_world((8.0, 0.0, 0.0)), TILT, members)
    for i, member in enumerate(members):
        for other in members[:i]:
            assert not checks.pair_issues(member, other)
        assert "samples" not in member.memo


@pytest.mark.parametrize("gap, expected", [
    (-1.1, "OPTICAL_BODIES_OVERLAP"), (-0.9, "OPTICAL_BODIES_TOUCH"), (0.0, "OPTICAL_BODIES_TOUCH"),
    (0.9, "OPTICAL_BODIES_TOUCH"), (1.1, None),
])
def test_near_tolerance_contacts_match_the_unpruned_search_in_both_orders(monkeypatch, gap, expected):
    def findings():
        a = _placed("A", _box(), (-13.0, 24.0, -2.0), TILT)
        b = _placed("B", _box(center=(-0.25, 0.0, 0.0)), a.to_world((1.75 + gap*TOLERANCE_MM, 0.0, 0.0)), TILT)
        return checks.pair_issues(a, b), checks.pair_issues(b, a)

    actual = findings()
    _unpruned(monkeypatch)
    assert actual == findings()
    for issues in actual:
        assert [issue.code for issue in issues] == ([] if expected is None else [expected])


@pytest.mark.parametrize("offset", [0.25, 1e9])
def test_different_rotations_and_large_translations_keep_intrusions_and_outliers(monkeypatch, offset):
    def findings():
        p = (offset, -offset, offset)
        a = _placed("A", _box(), p, TILT)
        b = _placed("B", _box(), a.to_world((1.1, 0.0, 0.0)))
        return (checks.pair_issues(a, b), checks.intrusion_issues("U", _box(), p, TILT, [b]),
                checks.envelope_issues("V", _box(), p, TILT, [b]))

    result = findings()
    assert all(result)
    _unpruned(monkeypatch)
    assert result == findings()


def test_axis_contact_is_independent_of_box_separation():
    a, b = _placed("a", _box()), _placed("b", _box(), (0.0, 0.0, 2.5))
    # A plane is allowed to be offset from the design body's origin.
    left = replace(a, body=replace(a.body, thin_plane=(1.25, 1.0)))
    right = replace(b, body=replace(b.body, thin_plane=(-1.25, 1.0)))
    assert checks.contact(left, right) is None
    issue, = checks.pair_issues(left, right)
    assert issue.code == "OPTICAL_BODIES_TOUCH" and issue.severity == "ERROR"


def test_exact_planes_required_and_clipped_faces_fall_back_to_full_extrema(monkeypatch):
    offset = (0.338, -6.71, 4.12)
    body = _placed("offset", _box((2.34, 0.007, 0.16), offset))
    assert body.exact_box is not None
    cylinder = _placed("cylinder", SimpleNamespace(kind="CYLINDER", diameter_mm=2, z_min_mm=-1, z_max_mm=1))
    tri = _placed("tetra", SimpleNamespace(kind="CONVEX_POLYHEDRON", vertices_mm=[
        (0.0, 0.0, 0.0), (1.2, 0.0, 0.3), (0.2, 0.9, 0.0), (0.4, 0.1, 2.0)]))
    assert cylinder.exact_box is None and tri.exact_box is None
    assert replace(body, body=replace(body.body, pieces=body.body.pieces * 2)).exact_box is None
    _unpruned(monkeypatch)
    for placed in (body, cylinder, tri):
        assert (placed.body.radius, placed.body.box) == bodies._radius_bound(placed.body.pieces)


def test_near_box_plane_or_chord_is_not_an_exact_box():
    a = _placed("A", _box())
    piece, = a.body.pieces
    slanted = (((1.0, math.ulp(1.0), 0.0), 0.75), *piece.solid.planes[1:])
    assert replace(piece, solid=replace(piece.solid, planes=slanted)).rectangular_bounds() is None
    assert replace(piece, solid=replace(piece.solid, side_radius=2.0)).rectangular_bounds() is None
