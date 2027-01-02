"""The contact point and the diagnostic must survive every shortcut in a rectangular search."""
from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import pytest

from os_optics.optical_solids import bodies, checks

I = (1.0, 0.0, 0.0, 0.0)
QUARTER = (math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5))
FLIP = (0.0, 0.0, 1.0, 0.0)
ZERO = (0.0, 0.0, 0.0)


def _placed(name, position, rotation=I, half=(0.00025, 3.6, 0.04), center=ZERO):
    geometry = SimpleNamespace(kind="BOX", center_mm=center, half_extents_mm=half)
    return checks.PlacedBody(bodies.envelope_body(name, geometry), position, rotation)


def _control(a, b, monkeypatch):
    # No ceiling means the scalar grid, both directions, every candidate and every refinement step.
    with monkeypatch.context() as m:
        m.setattr(checks, "_contact_ceiling", lambda left, right: math.inf)
        return checks.contact(a, b), checks.pair_issues(a, b)


@pytest.mark.parametrize("orientation,offset,gap", [
    (QUARTER, 0.0, 0.0), (FLIP, 0.0, -0.5e-6), (QUARTER, 0.0, 0.99e-6),
    (QUARTER, 0.0, -2.0e-6), (QUARTER, 0.0, 1.01e-6),
    ((1.0, 0.0, 1.e-13, 1.0), 0.0, 0.0), (QUARTER, 1.e9, 0.0),
    ((1.0, 0.03, -0.2, 0.4), -2.0, 0.0),
])
def test_box_witness_and_plane_depths_match_both_search_orders(monkeypatch, orientation, offset, gap):
    a = _placed("A", (offset, 0.0, -0.04))
    b = _placed("B", (offset, 0.575, 0.04 + gap), orientation)
    assert math.isfinite(checks._contact_ceiling(a, b))
    for src, dst in ((a, b), (b, a)):
        assert list(checks._box_depths(src, dst)) == list(checks._sample_depths(src, dst))
        contact, issues = _control(src, dst, monkeypatch)
        assert checks.contact(src, dst) == contact
        assert checks.pair_issues(src, dst) == issues
        if contact is not None:
            assert checks._contact_ceiling(src, dst) >= contact.depth


def test_reaching_the_first_bound_retains_the_original_witness_and_contact_error(monkeypatch):
    a = _placed("A", (0.0, 0.0, -0.04), half=(1.0, 1.0, 0.04))
    b = _placed("B", (0.0, 0.0, 0.04), half=(1.0, 1.0, 0.04))
    a = replace(a, body=replace(a.body, thin_plane=(0.04, 4.0)))
    b = replace(b, body=replace(b.body, thin_plane=(-0.04, 4.0)))
    expected, issues = _control(a, b, monkeypatch)
    assert expected is not None and expected.depth == 0.0
    assert [(issue.code, issue.severity) for issue in issues] == [("OPTICAL_BODIES_TOUCH", "ERROR")]
    calls = []
    climb = checks._climb

    def counted(*args, **kwargs):
        calls.append(kwargs["ceiling"])
        return climb(*args, **kwargs)

    monkeypatch.setattr(checks, "_climb", counted)
    assert checks.contact(a, b) == expected
    assert calls == [0.0]
    assert checks.pair_issues(a, b) == issues
    moved = replace(a, position_mm=(0.0, 0.0, -0.0401))
    assert not moved.memo and checks._contact_ceiling(moved, b) < 0.0


def test_non_box_flat_or_clipped_patch_uses_original_search(monkeypatch):
    a = _placed("A", (0.0, 0.0, -0.04))
    b = _placed("B", (0.0, 0.0, 0.04), QUARTER)
    cylinder = SimpleNamespace(kind="CYLINDER", diameter_mm=1., z_min_mm=-0.04, z_max_mm=0.04)
    c = replace(b, body=bodies.envelope_body("C", cylinder))
    assert checks._contact_ceiling(a, c) == math.inf
    flat = _placed("F", ZERO, half=(0.5, 0.5, 0.0))
    assert checks._contact_ceiling(a, flat) == math.inf
    original = bodies.Convex.patches

    def clipped(piece):
        patches = original(piece)
        point = patches[0].point
        patches[0] = replace(patches[0], point=lambda u, v: None if u == v == 0 else point(u, v))
        return patches

    monkeypatch.setattr(bodies.Convex, "patches", clipped)
    assert checks._contact_ceiling(b, a) == math.inf
    monkeypatch.setattr(checks, "_box_depths", lambda *_: pytest.fail("unproved bounds used"))
    assert checks.contact(b, a) == _control(b, a, monkeypatch)[0]
