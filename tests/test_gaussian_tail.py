"""The share of a Gaussian beam outside an aperture, against references that never subtract from the whole beam."""

from __future__ import annotations

import math
from dataclasses import replace
from decimal import Decimal, localcontext

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import erfc

from os_optics.config import DEFAULT_NUMERICAL_CONFIG as CFG
from os_optics.errors.status import Status
from os_optics.optics.gaussian.state import GState
from os_optics.optics.gaussian.tail import outside_fraction
from os_optics.optics.gaussian.truncation import transmission_fraction
from os_optics.scene.model import ApertureG

U, V = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])


def beam(wx=1.0, wy=1.0, turn_deg=0.0):
    """A state at its waist with the radii ``wx`` and ``wy`` (mm), its axes turned about the beam."""

    a = math.radians(turn_deg)
    lam = 1e-3
    return GState(True, Status.PASS, None, "", 1000.0, 1.0, 1j * math.pi * wx * wx / lam, 1j * math.pi * wy * wy / lam, 1.0, 1.0,
                  np.array([math.cos(a), math.sin(a), 0.0]), np.array([-math.sin(a), math.cos(a), 0.0]))


def outside(state, aperture, at=(0.0, 0.0)):
    return outside_fraction(state, aperture, at, U, V, 1.0, CFG)


def circle(radius, **options):
    return ApertureG("circle", radius, **options)


def marcum(offset, radius):
    """Power beyond ``radius`` of a round beam of radius 1 displaced by ``offset``: a Poisson sum of positive terms, 60 digits."""

    with localcontext() as context:
        context.prec = 60
        a, b = (2 * Decimal(repr(x)) ** 2 for x in (offset, radius))
        weight, term = (-a).exp(), (-b).exp()
        inner, total = term, Decimal(0)
        for k in range(1, 4000):
            total += weight * inner
            weight, term = weight * a / k, term * b / k
            inner += term
            if k > a and k > b and weight < total * Decimal(10) ** -40:
                return float(total)
    raise AssertionError("the reference did not converge")


@pytest.mark.parametrize("radius, offset", [(r, e) for r in (1.6, 2.5, 4.0, 5.5, 8.0, 14.0) for e in (0.0, 1e-3, 0.4, 1.7, 3.1, 6.0) if e < r])
def test_an_offset_round_beam_on_a_circle_follows_the_marcum_function(radius, offset):
    expected = marcum(offset, radius)
    found = outside(beam(), circle(radius), (offset * 0.6, offset * 0.8))
    assert found == pytest.approx(expected, rel=1e-12, abs=0.0)


def test_the_references_reach_below_the_rounding_of_a_whole_beam():
    assert 0.0 < marcum(0.4, 5.5) < 1e-15 and marcum(0.4, 8.0) < 1e-40


@pytest.mark.parametrize("half_u, half_v", [(2.0, 2.0), (3.0, 1.9), (4.5, 6.0), (9.0, 9.5)])
@pytest.mark.parametrize("at", [(0.0, 0.0), (0.3, -0.2), (0.7, 0.4)])
@pytest.mark.parametrize("wx, wy", [(1.0, 1.0), (1.0, 0.05)])
def test_a_rectangle_along_the_beam_axes_follows_erfc(half_u, half_v, at, wx, wy):
    def missed(half, centre, w):
        return 0.5 * (erfc(math.sqrt(2) * (half - centre) / w) + erfc(math.sqrt(2) * (half + centre) / w))

    u, v = missed(half_u, at[0], wx), missed(half_v, at[1], wy)
    found = outside(beam(wx, wy), ApertureG("rectangle", half_u, half_v), at)
    assert found == pytest.approx(u + v - u * v, rel=1e-12, abs=0.0)


def beyond_circle(wx, wy, x0, y0, radius):
    """Power of an elliptical beam at ``(x0, y0)`` outside a centred circle, by positive parts across ``x``."""

    def density(x):
        half = math.sqrt(max(0.0, (radius - x) * (radius + x)))
        beside = 0.5 * (erfc(math.sqrt(2) * (half - y0) / wy) + erfc(math.sqrt(2) * (half + y0) / wy)) if abs(x) < radius else 1.0
        return math.sqrt(2 / math.pi) / wx * math.exp(-2 * ((x - x0) / wx) ** 2) * beside

    def turned(t):
        return density(radius * math.sin(t)) * radius * math.cos(t)

    cuts = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 65)
    inner = math.fsum(quad(turned, a, b, epsrel=1e-13, epsabs=0.0, limit=200)[0] for a, b in zip(cuts, cuts[1:], strict=False))
    return inner + 0.5 * (erfc(math.sqrt(2) * (radius - x0) / wx) + erfc(math.sqrt(2) * (radius + x0) / wx))


@pytest.mark.parametrize("wx, wy", [(1.0, 0.7), (1.0, 0.2), (0.01, 1.0)])
@pytest.mark.parametrize("at", [(0.0, 0.0), (0.5, 0.3)])
@pytest.mark.parametrize("turn", [0.0, 90.0])
def test_an_astigmatic_beam_on_a_circle(wx, wy, at, turn):
    along = at if turn == 0.0 else (at[1], -at[0])  # the point in the axes of the beam
    expected = beyond_circle(wx, wy, *along, 3.5)
    assert outside(beam(wx, wy, turn), circle(3.5), at) == pytest.approx(expected, rel=1e-11, abs=0.0)


def test_shapes_that_describe_one_region_agree():
    state, at = beam(1.0, 0.6, 25.0), (0.3, 0.2)
    square = ApertureG("polygon", 0.0, vertices=((-4.0, -3.0), (4.0, -3.0), (4.0, 3.0), (-4.0, 3.0)))
    assert outside(state, square, at) == pytest.approx(outside(state, ApertureG("rectangle", 4.0, 3.0), at), rel=1e-13, abs=0.0)
    round_ellipse = ApertureG("ellipse", 4.0, 4.0, axis=(0.6, 0.8))
    assert outside(state, round_ellipse, at) == pytest.approx(outside(state, circle(4.0), at), rel=1e-12, abs=0.0)
    turn = 2 * math.pi * np.arange(4000) / 4000
    flat = 3.0
    half = math.acos(flat / 4.0)
    angles = [half, *turn[(turn > half) & (turn < 2 * math.pi - half)], 2 * math.pi - half]
    outline = ApertureG("polygon", 0.0, vertices=tuple((4.0 * math.cos(a), 4.0 * math.sin(a)) for a in angles))
    cut = ApertureG("d_shape", 4.0, flat, axis=(1.0, 0.0))
    assert outside(state, cut, at) == pytest.approx(outside(state, outline, at), rel=1e-4, abs=0.0)


def test_obstructions_and_holes_add_what_they_take():
    state = beam()
    hole = replace(circle(0.5), offset_u=2.6)
    expected = marcum(0.0, 6.0) + (1.0 - marcum(0.0, 0.02))
    assert outside(state, circle(6.0, obstruction=0.02)) == pytest.approx(expected, rel=1e-9)
    with_hole = outside(state, replace(circle(6.0), holes=(hole,)))
    assert with_hole - marcum(0.0, 6.0) == pytest.approx(transmission_fraction(state, hole, (0.0, 0.0), U, V, 1.0, CFG), rel=1e-9)


@pytest.mark.parametrize("at", [(0.0, 0.0), (1.4, 0.3), (3.0, 0.0), (5.0, 1.0)])
@pytest.mark.parametrize("region", [circle(3.0), ApertureG("rectangle", 3.0, 2.0), ApertureG("ellipse", 3.0, 2.0),
                                    ApertureG("d_shape", 3.0, 2.0)])
def test_the_two_shares_add_to_the_whole_beam(region, at):
    state = beam(1.0, 0.8, 10.0)
    assert outside(state, region, at) + transmission_fraction(state, region, at, U, V, 1.0, CFG) == pytest.approx(1.0, abs=5e-13)
