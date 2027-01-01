"""Finite holes in an aperture. Shared by the Project contracts and the tracer.

The shapes are simple counter-clockwise polygons (including rectangles), ellipses
(including discs), or discs cut by a flat. Work in one surface frame, in mm.
Keep straight edges and conic arcs analytic: a display tessellation can both
miss an overlap and spuriously reject a hole close to an edge.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from decimal import Context, Decimal, localcontext

Point = tuple[Decimal, Decimal]
Ring = tuple[Point, ...]
_ZERO, _ONE = Decimal(0), Decimal(1)
_ORIGIN = (_ZERO, _ZERO)
# Extra precision for roots and cancellation in the implicit conic test. The
# physical edge tolerance is a separate argument, in mm.
_GEOMETRY = Context(prec=40)
_ROUNDOFF = Decimal("1e-34")


def _delta(p: Point, q: Point) -> Point:
    return p[0] - q[0], p[1] - q[1]


def _dot(p: Point, q: Point) -> Decimal:
    return p[0] * q[0] + p[1] * q[1]


def _cross(p: Point, q: Point) -> Decimal:
    return p[0] * q[1] - p[1] * q[0]


def _edges(ring: Ring) -> Iterator[tuple[Point, Point]]:
    return zip(ring, ring[1:] + ring[:1])


def _intervals(knots: list[Decimal]) -> Iterator[tuple[Decimal, Decimal]]:
    for i in range(1, len(knots)):
        if knots[i] > knots[i - 1]:
            yield knots[i - 1], knots[i]


@dataclass(frozen=True)
class Contour:
    """A region with no holes. Polygon vertices are relative to its centre.
    In a D shape b is the signed distance to the flat along its outward axis.
    In an ellipse a and b are the semi-axes along the axis and across it.
    """

    shape: str
    center: Point
    a: Decimal = _ZERO
    b: Decimal = _ZERO
    axis: Point = (_ONE, _ZERO)
    vertices: Ring = ()

    def __post_init__(self) -> None:
        # A binary64 rotation converted to decimal may be very slightly long
        # or short. Its length must not change either radius at zero tolerance.
        if self.axis[0] and self.axis[1]:
            with localcontext(_GEOMETRY):
                length = _dot(self.axis, self.axis).sqrt()
                object.__setattr__(self, "axis", (self.axis[0] / length, self.axis[1] / length))

    def corners(self) -> Ring:
        x, y = self.center
        if self.shape == "rectangle":
            a, b = self.a, self.b
            return ((x - a, y - b), (x + a, y - b), (x + a, y + b), (x - a, y + b))
        return tuple((x + u, y + v) for u, v in self.vertices)

    def support(self, normal: Point) -> Decimal:
        """Largest projection relative to the centre, including a D shape's flat."""
        if self.shape == "rectangle":
            return self.a * abs(normal[0]) + self.b * abs(normal[1])
        if self.shape == "polygon":
            return max(_dot(p, normal) for p in self.vertices)
        x, y = _dot(self.axis, normal), _cross(self.axis, normal)
        if self.shape == "ellipse":
            return ((self.a * x) ** 2 + (self.b * y) ** 2).sqrt()
        length = _dot(normal, normal).sqrt()
        if self.shape == "d_shape" and self.a * x > self.b * length:
            return self.b * x + (self.a * self.a - self.b * self.b).sqrt() * abs(y)
        return self.a * length

    def local(self, p: Point) -> Point:
        d = _delta(p, self.center)
        return _dot(self.axis, d), _cross(self.axis, d)

    def interior(self, p: Point, tol: Decimal) -> bool:
        """Strict membership. A hole's rim, including the edge band, belongs to the surface."""
        with localcontext(_GEOMETRY):
            if self.shape == "rectangle":
                x, y = _delta(p, self.center)
                return abs(x) < self.a - tol and abs(y) < self.b - tol
            if self.shape == "polygon":
                return _point_in_polygon(p, self.corners(), tol, strict=True)
            return _enters(p, p, self, tol)

    def bounds(self) -> tuple[Decimal, Decimal, Decimal, Decimal]:
        x, y = self.center
        return (
            x - self.support((-_ONE, _ZERO)),
            x + self.support((_ONE, _ZERO)),
            y - self.support((_ZERO, -_ONE)),
            y + self.support((_ZERO, _ONE)),
        )

    def witness(self) -> Point:
        """A strictly interior point of a curved region, including a cap smaller than a semicircle."""
        if self.shape != "d_shape":
            return self.center
        t = (self.b - self.a) / 2
        return self.center[0] + t * self.axis[0], self.center[1] + t * self.axis[1]

    def chord(self) -> tuple[Point, Point]:
        x, y = self.center
        u, v = self.axis
        r = (self.a * self.a - self.b * self.b).sqrt()
        return (x + self.b * u - r * v, y + self.b * v + r * u), (x + self.b * u + r * v, y + self.b * v - r * u)

    @property
    def radius_y(self) -> Decimal:
        return self.b if self.shape == "ellipse" else self.a


def _point_in_polygon(p: Point, ring: Ring, tol: Decimal, *, strict: bool = False) -> bool:
    inside = False
    for a, b in _edges(ring):
        d, q = _delta(b, a), _delta(p, a)
        projection = _dot(q, d)
        if projection <= 0:
            near = _dot(q, q) <= tol * tol
        elif projection >= _dot(d, d):
            end = _delta(p, b)
            near = _dot(end, end) <= tol * tol
        else:
            near = _cross(d, q) ** 2 <= tol * tol * _dot(d, d)
        if near:
            return not strict
        if (a[1] > p[1]) != (b[1] > p[1]) and (_cross(d, q) > 0) == (d[1] > 0):
            inside = not inside
    return inside


def _segment_matches(a: Point, b: Point, ring: Ring, tol: Decimal, *, overlap: bool) -> bool:
    """For containment, the whole segment must be inside or in the edge band.
    For overlap, look for any portion inside. Collinear edges facing the same
    way also bound a common interior. Split at line crossings and at the band
    boundaries (parallel lines and circular end caps), then test each interval.
    """
    d = _delta(b, a)
    dd = _dot(d, d)
    if not dd:
        return _point_in_polygon(a, ring, tol, strict=overlap)
    cuts = {_ZERO, _ONE}
    shared = []
    for p, q in _edges(ring):
        e, r = _delta(q, p), _delta(p, a)
        den, cross = _cross(d, e), _cross(r, e)
        if den:
            cuts.add(cross / den)
            if tol:
                reach = tol * _dot(e, e).sqrt()
                cuts.update(((cross - reach) / den, (cross + reach) / den))
        elif not cross:
            lo, hi = _dot(r, d), _dot(_delta(q, a), d)
            if overlap and max(0, lo) < min(dd, hi):
                return True
            start, end = min(lo, hi) / dd, max(lo, hi) / dd
            cuts.update((start, end))
            shared.append((start, end))
        if tol:
            disc = dd * tol * tol - _cross(r, d) ** 2
            if disc >= 0:
                s, t = _dot(r, d), disc.sqrt()
                cuts.update(((s - t) / dd, (s + t) / dd))
    parameters = sorted(t for t in cuts if 0 <= t <= 1)
    for lo, hi in _intervals(parameters):
        t = (lo + hi) / 2
        # A point on a shared edge is on the boundary by construction.
        # Re-interpolating it may round a non-terminating fraction to one side.
        if any(start <= t <= end for start, end in shared):
            continue
        p = (a[0] + t * d[0], a[1] + t * d[1])
        if _point_in_polygon(p, ring, tol, strict=overlap) == overlap:
            return overlap
    return not overlap


def _enters(a: Point, b: Point, curve: Contour, inset: Decimal = _ZERO) -> bool:
    """Does the segment enter the interior of a disc, ellipse or D shape?
    Clip to the open half-plane first, then minimize the quadratic on the segment.
    """
    x, y = curve.local(a)
    u, v = curve.local(b)
    ax, ay = curve.a - inset, curve.radius_y - inset
    if ax <= 0 or ay <= 0:
        return False
    lo, hi = _ZERO, _ONE
    if curve.shape == "d_shape":
        flat = curve.b - inset
        # Projecting an oblique chord back to its own normal can leave a
        # last-digit residual. Apply the same dimensionless roundoff guard
        # as on the circular part before clipping to the open half-plane.
        if min(x, u) >= flat - curve.a * _ROUNDOFF:
            return False
        if max(x, u) > flat:
            cut = (flat - x) / (u - x)
            if x > flat:
                lo = cut
            else:
                hi = cut
    p, d = (x / ax, y / ay), ((u - x) / ax, (v - y) / ay)
    dd = _dot(d, d)
    t = max(lo, min(hi, -_dot(p, d) / dd)) if dd else lo
    q = p[0] + t * d[0], p[1] + t * d[1]
    return _dot(q, q) < _ONE - _ROUNDOFF


Polynomial = tuple[Decimal, ...]  # ascending powers


def _value(poly: Polynomial, t: Decimal) -> Decimal:
    result = poly[-1]
    for coefficient in reversed(poly[:-1]):
        result = result * t + coefficient
    return result


def _derivative(poly: Polynomial) -> Polynomial:
    return tuple(i * c for i, c in enumerate(poly) if i)


def _roots(poly: Polynomial, lo: Decimal, hi: Decimal) -> Iterator[Decimal]:
    """Sign-changing roots in (lo, hi), by bisection on monotone intervals.
    Even roots change neither a constraint's sign nor a derivative's direction.
    """
    if len(poly) == 2:
        if poly[1]:
            root = -poly[0] / poly[1]
            if lo < root < hi:
                yield root
        return
    bounds = [lo, *_roots(_derivative(poly), lo, hi), hi]
    for a, b in _intervals(bounds):
        fa, fb = _value(poly, a), _value(poly, b)
        if not fa and a > lo:
            yield a
        if fa * fb >= 0:
            continue
        while b - a > _ROUNDOFF:
            middle = (a + b) / 2
            fm = _value(poly, middle)
            if not fm:
                a = b = middle
            elif fa * fm > 0:
                a = middle
            else:
                b = middle
        yield (a + b) / 2


def _arcs(curve: Contour) -> Iterator[tuple[int, Decimal, Decimal]]:
    """The rational semicircles (sign*(1−t²), 2t)/(1+t²), clipped by the flat."""
    if curve.shape != "d_shape":
        yield -1, -_ONE, _ONE
        yield 1, -_ONE, _ONE
    elif curve.b <= 0:
        t = ((curve.a + curve.b) / (curve.a - curve.b)).sqrt()
        yield -1, -t, t
    else:
        t = ((curve.a - curve.b) / (curve.a + curve.b)).sqrt()
        yield -1, -_ONE, _ONE
        yield 1, -_ONE, -t
        yield 1, t, _ONE


def _radial(p: Point, q: Point, r: Point, radius: Decimal) -> Polynomial:
    """Squared norm minus radius squared for (p + qt + rt²)/(1+t²), after clearing the denominator."""
    rr = radius * radius
    return (_dot(p, p) - rr, 2 * _dot(p, q), 2 * _dot(p, r) + _dot(q, q) - 2 * rr, 2 * _dot(q, r), _dot(r, r) - rr)


def _curve_in_polygon(curve: Contour, ring: Ring, tol: Decimal) -> bool:
    """The whole curve must fit, even for an ellipse thinner than the edge band."""
    witness = curve.witness()
    if not _point_in_polygon(witness, ring, tol):
        return False
    # A connected region stays inside a simple contour if the latter does
    # not enter its interior. A centre outside a small D cap is no witness.
    if _point_in_polygon(witness, ring, _ZERO) and not any(_enters(a, b, curve) for a, b in _edges(ring)):
        return True
    if not tol:
        return False
    # A crossing may still lie within the tolerance. Partition the exact arc
    # at edges, their parallel offsets and their circular end caps, just as
    # for a straight segment. No part of the opening is shrunk for this test.
    if curve.shape == "d_shape" and not _segment_matches(*curve.chord(), ring, tol, overlap=False):
        return False
    x, y = curve.center
    c, s = curve.axis
    q = -2 * curve.radius_y * s, 2 * curve.radius_y * c
    for sign, lo, hi in _arcs(curve):
        dx, dy = sign * curve.a * c, sign * curve.a * s
        p, r = (x + dx, y + dy), (x - dx, y - dy)
        cuts = {lo, hi}
        for a, b in _edges(ring):
            e, u, v = _delta(b, a), _delta(p, a), _delta(r, a)
            reach = tol * _dot(e, e).sqrt()
            for offset in (-reach, _ZERO, reach):
                cuts.update(_roots((_cross(e, u) + offset, _cross(e, q), _cross(e, v) + offset), lo, hi))
            cuts.update(_roots(_radial(u, q, v, tol), lo, hi))
        for start, end in _intervals(sorted(cuts)):
            t = (start + end) / 2
            scale = 1 + t * t
            point = (p[0] + t * (q[0] + t * r[0])) / scale, (p[1] + t * (q[1] + t * r[1])) / scale
            if not _point_in_polygon(point, ring, tol):
                return False
    return True


def _arc_matches(curve: Contour, region: Contour, tol: Decimal, *, overlap: bool) -> bool:
    """Check any arc inside the region for overlap or all arcs for containment.
    In the region's unit-disc coordinates, multiplying the implicit test by (1+t²)²
    gives a quartic. Its endpoint and stationary values settle each interval.
    For containment the caller has already checked the region's flat by support.
    """
    x, y = region.local(curve.center)
    c, s = _dot(region.axis, curve.axis), _cross(region.axis, curve.axis)
    u, v = region.a + tol, region.radius_y + tol
    for sign, lo, hi in _arcs(curve):
        dx, dy = sign * curve.a * c, sign * curve.a * s
        p = (x + dx) / u, (y + dy) / v
        q = -2 * curve.radius_y * s / u, 2 * curve.radius_y * c / v
        r = (x - dx) / u, (y - dy) / v
        poly = _radial(p, q, r, _ONE)
        flat = (
            (x + dx - region.b, -2 * curve.radius_y * s, x - dx - region.b)
            if overlap and region.shape == "d_shape"
            else None
        )
        bounds = [lo, *_roots(flat, lo, hi), hi] if flat else [lo, hi]
        for left, right in _intervals(bounds):
            if flat and _value(flat, (left + right) / 2) >= 0:
                continue
            values = (_value(poly, t) for t in (left, right, *_roots(_derivative(poly), left, right)))
            if overlap:
                if min(values) < -_ROUNDOFF:
                    return True
            elif max(values) > _ROUNDOFF:
                return False
    return not overlap


def _relative_pair(first: Contour, second: Contour) -> tuple[Contour, Contour]:
    # Subtract the common offset before constructing corners, witnesses and
    # chord endpoints. Otherwise translating two microscopic holes far from
    # the origin can turn an exactly shared flat into a spurious overlap.
    if first.center == _ORIGIN:
        return first, second
    return replace(first, center=_ORIGIN), replace(second, center=_delta(second.center, first.center))


def _fits(outer: Contour, inner: Contour, tol: Decimal) -> bool:
    d = _delta(inner.center, outer.center)
    if outer.shape == "rectangle":
        if inner.shape == "rectangle":
            return abs(d[0]) + inner.a <= outer.a + tol and abs(d[1]) + inner.b <= outer.b + tol
        if inner.shape == "circle":
            return abs(d[0]) + inner.a <= outer.a + tol and abs(d[1]) + inner.a <= outer.b + tol
        return (
            d[0] + inner.support((_ONE, _ZERO)) <= outer.a + tol
            and inner.support((-_ONE, _ZERO)) - d[0] <= outer.a + tol
            and d[1] + inner.support((_ZERO, _ONE)) <= outer.b + tol
            and inner.support((_ZERO, -_ONE)) - d[1] <= outer.b + tol
        )
    if outer.shape == "polygon" or inner.shape in ("rectangle", "polygon"):
        inner, outer = _relative_pair(inner, outer)
    corners = inner.corners()
    if outer.shape == "polygon":
        ring = outer.corners()
        if corners:
            return all(_point_in_polygon(p, ring, tol) for p in corners) and all(
                _segment_matches(a, b, ring, tol, overlap=False) for a, b in _edges(corners)
            )
        return _curve_in_polygon(inner, ring, tol)
    if (
        outer.shape == "d_shape"
        and _dot(d, outer.axis) + inner.support(outer.axis) > outer.b + tol + outer.a * _ROUNDOFF
    ):
        return False
    if corners:
        for p in corners:
            x, y = outer.local(p)
            if (x / (outer.a + tol)) ** 2 + (y / (outer.radius_y + tol)) ** 2 > _ONE + _ROUNDOFF:
                return False
        return True
    if outer.shape != "ellipse" and inner.shape == "circle":
        radius = outer.a + tol - inner.a
        return radius >= 0 and _dot(d, d) <= radius * radius
    return _arc_matches(inner, outer, tol, overlap=False)


def _overlap(first: Contour, second: Contour) -> bool:
    """Positive-area intersection. Touching edges alone may be shared."""
    d = _delta(first.center, second.center)
    if first.shape == second.shape == "circle":
        return _dot(d, d) < (first.a + second.a) ** 2
    if first.shape == second.shape == "rectangle":
        return abs(d[0]) < first.a + second.a and abs(d[1]) < first.b + second.b
    first, second = _relative_pair(first, second)
    left, right = first.corners(), second.corners()
    if left and right:
        return any(_segment_matches(p, q, right, _ZERO, overlap=True) for p, q in _edges(left)) or any(
            _segment_matches(p, q, left, _ZERO, overlap=True) for p, q in _edges(right)
        )
    if left or right:
        ring, curve = (left, second) if left else (right, first)
        return _point_in_polygon(curve.witness(), ring, _ZERO, strict=True) or any(
            _enters(p, q, curve) for p, q in _edges(ring)
        )
    # If the second region lies inside the first, its interior witness suffices. Otherwise
    # overlapping interiors put some point of the first boundary inside the second region.
    if first.interior(second.witness(), _ZERO):
        return True
    if first.shape == "d_shape" and _enters(*first.chord(), second):
        return True
    return _arc_matches(first, second, _ZERO, overlap=True)


def contains(outer: Contour, inner: Contour, tolerance: Decimal) -> bool:
    """Whether the outer contour covers the inner one within the edge tolerance."""
    with localcontext(_GEOMETRY):
        return _fits(outer, inner, tolerance)


@dataclass(frozen=True)
class HoleProblem:
    """A hole outside the aperture or two intersecting holes, identified in input order."""

    index: int
    other: int | None = None

    def __str__(self) -> str:
        if self.other is None:
            return f"hole {self.index} does not lie inside the clear aperture"
        return f"holes {self.index} and {self.other} are not apart (their interiors overlap)"


def hole_issue(aperture: Contour, holes: tuple[Contour, ...], tolerance: Decimal) -> HoleProblem | None:
    """Validate the unmodified physical holes. A shared rim has zero area."""
    with localcontext(_GEOMETRY):
        boxes = []
        for i, hole in enumerate(holes):
            if not _fits(aperture, hole, tolerance):
                return HoleProblem(i)
            if len(holes) == 1:
                break
            left, right, bottom, top = box = hole.bounds()
            for j, (x0, x1, y0, y1) in enumerate(boxes):
                if right <= x0 or x1 <= left or top <= y0 or y1 <= bottom:
                    continue
                if _overlap(holes[j], hole):
                    return HoleProblem(j, i)
            boxes.append(box)
    return None


def hole_problem(aperture: Contour, holes: tuple[Contour, ...], tolerance: Decimal) -> str | None:
    """Text of the first contour violation, for Project and catalog validators."""
    issue = hole_issue(aperture, holes, tolerance)
    return None if issue is None else str(issue)
