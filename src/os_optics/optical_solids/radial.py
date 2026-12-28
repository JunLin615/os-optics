"""Interior extrema of rotational profile differences on a smooth radial section.

A single grid cell may contain several turns, particularly near a conic's domain
limit. Use the analytic slopes to locate candidates, then measure their actual
heights with the same surfaces as the rest of the solid check.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable

from ..optical_view.surface_mesh import Profile
from ..optics.radial import radial_a2

# Allow extra halvings near the axis, where the squared radius can be tiny
# compared with the initial bracket. Adjacent floats terminate refinement early.
_MAX_BISECTIONS = 80

# An affine radicand a + b u in the squared radius u.
Radicals = dict[tuple[float, float], float]


def crossings(f: Callable[[float], float | None], lo: float, hi: float, turns: Iterable[float]) -> list[float]:
    """Isolate zeros between successive turning points. A constant interval needs only its ends."""

    roots = []
    a, fa = lo, f(lo)
    for b in [*turns, hi]:
        fb = f(b)
        if b < hi and fb == 0:
            roots.append(b)
        if fa is not None and fb is not None and (fa < 0 < fb or fb < 0 < fa):
            left, right = a, b
            for _ in range(_MAX_BISECTIONS):
                mid = (left + right) * 0.5
                if mid == left or mid == right:
                    break
                value = f(mid)
                if value is None or value == 0:
                    break
                if (value < 0) == (fa < 0):
                    left = mid
                else:
                    right = mid
            roots.append(mid)
        a, fa = b, fb
    return roots


def _zeros(poly: list[float], terms: Radicals, order: int, lo: float, hi: float, odd: list[float] | None = None) -> list[float]:
    """Zeros of F = P(u) + sum c_i q_i(u)^(-p), with p = order + 1/2.

    For any remaining q = a + b u, q^p F has the same interior zeros.
    Its derivative times q^(1-p) has polynomial part q P' + p b P.
    Each radical coefficient becomes p c_i (b a_i - b_i a), eliminating
    q itself. Recurse to a polynomial, then bisect between derivative zeros.
    No squaring or division by the difference between nearly equal conics.
    """

    # With odd sag terms the slope also contains sqrt(u) times a polynomial.
    # At depth d store it as u^(1/2-d) O(u). Applying q F' + p b F
    # lowers the exponent by one and keeps O polynomial. Once the conic
    # radicals are gone, clear negative powers and solve directly in r.
    if odd and not terms:
        shift = max(0, 2 * order - 1)
        result = [0.0] * (shift + 2 * max(len(poly), len(odd)) + 1)
        for i, c in enumerate(poly):
            result[shift + 2 * i] = c
        for i, c in enumerate(odd):
            result[shift + 1 - 2 * order + 2 * i] = c
        return [r * r for r in _zeros(result, {}, 0, math.sqrt(lo), math.sqrt(hi))]
    while poly and poly[-1] == 0:
        poly.pop()
    if terms:
        a, b = next(iter(terms))
        p = order + 0.5
        reduced = [(i + p) * b * c + (i + 1) * a * d for i, (c, d) in enumerate(zip(poly, poly[1:] + [0.0]))]
        remaining = {(x, y): p * c * (b * x - y * a) for (x, y), c in terms.items() if (x, y) != (a, b)}
        next_odd = None
        if odd:
            next_odd = [0.0] * (len(odd) + 1)
            for i, c in enumerate(odd):
                next_odd[i] += (i + 0.5 - order) * a * c
                next_odd[i + 1] += (i + 1) * b * c
        turns = _zeros(reduced, remaining, order + 1, lo, hi, next_odd)
    elif len(poly) > 1:
        turns = _zeros([i * c for i, c in enumerate(poly) if i], {}, order, lo, hi)
    else:
        return []

    def value(u: float) -> float:
        result = 0.0
        for c in reversed(poly):
            result = result * u + c
        if odd:
            # Scale by r^(2d-1) when d > 0, keeping finite values at zero.
            factor = math.sqrt(u)
            for _ in range(1, order):
                factor *= u
            extra = 0.0
            for c in reversed(odd):
                extra = extra * u + c
            result = result * factor + extra if order else result + factor * extra
        for (a, b), c in terms.items():
            q = a + b * u
            if q <= 0.0:
                return math.copysign(math.inf, c)
            term = c / math.sqrt(q)
            for _ in range(order):
                term /= q
            result += term * factor if odd and order else term
        return result

    return crossings(value, lo, hi, turns)


def stationary(profiles: Iterable[tuple[float, Profile]], lo: float, hi: float) -> list[float]:
    """Candidate radii for a signed sum of profiles, including any interior domain endpoint."""

    # Twice d(z)/d(u). Combine identical terms first, including parabola and normalized A2.
    poly = [0.0]
    odd: list[float] = []
    terms: Radicals = {}
    end = hi
    for weight, profile in profiles:
        end = min(end, profile.domain_rho)
        c = profile.curvature
        k = (1.0 + profile.conic) * c * c
        if k == 0:
            poly[0] += weight * c
        else:
            terms[1.0, -k] = terms.get((1.0, -k), 0.0) + weight * c
        if profile.linear:
            terms[0.0, 1.0] = terms.get((0.0, 1.0), 0.0) + weight * profile.linear
        poly[0] += 2 * weight * (radial_a2(profile.form) or 0.0)
        for i, coeff in enumerate(profile.odd_coefficients):
            if i == len(odd):
                odd.append(0.0)
            odd[i] += weight * (2 * i + 3) * coeff
        for i, coeff in enumerate(profile.coefficients, 1):
            if i == len(poly):
                poly.append(0.0)
            poly[i] += weight * (2 * i + 2) * coeff
    if end <= lo:
        return []
    roots = _zeros(poly, {key: c for key, c in terms.items() if c}, 0, lo * lo, end * end, odd)
    return [math.sqrt(u) for u in roots] + ([end] if end < hi else [])
