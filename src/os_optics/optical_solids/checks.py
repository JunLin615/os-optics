"""Optical-solid validity of placed optical bodies: per element (profile domain, thickness, medium chain), per pair
(shared volume) and per compound unit (members inside the envelope). Pure Python; no ray is traced.

Numbers are element-frame or design-frame millimetres. ``TOLERANCE_MM`` separates touching from overlapping and a knife
edge from crossing surfaces.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from itertools import pairwise, product
from typing import Any

from ..optical_view.surface_mesh import Circle, Polygon, Profile
from .bodies import ON_FACE_MM as PATCH_TOLERANCE_MM
from .bodies import (AIR, SURROUNDINGS, UNIT_ENVELOPE, CoaxialSurface, Convex, Facets, OpticalBody, Patch, Plate, Slab,
                     Vec3, design_solid, envelope_body, material_name, outline_point)
from .radial import crossings, stationary
from .report import (ERROR, INFO, UNDETERMINED_CONTACT, WARNING, WITHIN_CHORD_DEVIATION, ZONE_CLEAR_APERTURE, ZONE_OUTSIDE_CLEAR_APERTURE,
                     ZONE_UNIT_ENVELOPE, SolidIssue)

#: Two bodies closer than this (mm) touch; deeper they overlap. Two surfaces of one element closer than this meet.
TOLERANCE_MM = 1e-6
#: Rational points per quarter turn of a round outline where a two-variable profile must be defined.
SHAPE_RIM_STEPS = 64
RADIAL_SAMPLES = 1024
#: Minimum subdivisions per radial interval, even for a narrow shoulder or bevel between two joins.
MIN_SECTION_SAMPLES = 32
GRID_SAMPLES = 96
PERIMETER_SAMPLES = 1024
GOLDEN = (math.sqrt(5.0) - 1.0) / 2.0
REFINE_ITERATIONS = 80
CANDIDATES = 6
PARALLEL_TOLERANCE = 1e-9
COAXIAL_TOLERANCE_MM = 1e-9
#: The sampled search skips a boundary point farther than this share of the other body's box diagonal (plus
#: BOX_ALLOWANCE_MM) outside that box: it lies outside the other body, deeper candidates come from nearer points.
BOX_MARGIN = 0.1
BOX_ALLOWANCE_MM = 1e-3
#: Above this scale fall back to the general intersection test. The outward rounding bound for two
#: frame transforms is derived in _project_box and expressed in units of the last place of the scale.
MAX_BOX_SCALE_MM = 1e300
BOX_PROJECTION_ULPS = 4096
#: The pattern search stops below this step (fraction of a patch).
MIN_STEP = 1e-9
#: A surface lies on a face this close to its plane (mm, and in the cosine of their normals); a point is on an outline or in
#: an aperture this close to it (mm).
ON_FACE_MM = 1e-6
ON_EDGE_MM = 1e-12
ON_APERTURE_MM = 1e-9
#: Plausibility of an edged element (warnings, never refusals): a glass gap whose edge thickness exceeds a multiple of the
#: clear diameter it serves (``EdgeThicknessBand``), and a surface whose glass outline reaches beyond this multiple of its
#: clear radius and by more than EDGE_MARGIN_MIN_MM. ``EDGE_THICKNESS_RATIO_LIMIT`` and ``EDGE_TO_CLEAR_RATIO_LIMIT`` are
#: set above every product of the published catalog (its extremes are molded aspheres with wide flanges: an edge
#: thickness of 1.30 clear diameters, a glass outline of 2.73 clear radii), so a manufactured element does not trigger
#: them; an outline taken from the largest surface for every surface does. A declared model (a Project's own lens, an
#: imported prescription) is reviewed against ``EDGE_THICKNESS_REVIEW_RATIO``: of the published catalog's 1872 glass
#: gaps, the median is 0.12 and 93 % are at most 0.35.
EDGE_THICKNESS_RATIO_LIMIT = 1.5
EDGE_THICKNESS_REVIEW_RATIO = 0.35
_PERCENT = 100
EDGE_THICKNESS_REFERENCE = "For comparison, a typical mounted lens has an edge thickness of 4% to 12% of its clear diameter."
EDGE_TO_CLEAR_RATIO_LIMIT = 3.0
EDGE_MARGIN_MIN_MM = 2.0


@dataclass(frozen=True)
class EdgeThicknessBand:
    """When a glass gap's edge thickness over its clear diameter is reported (``EDGE_THICKNESS_IMPLAUSIBLE``): a warning
    above ``catalog_ratio`` (beyond every published product) for any model; for a declared model an INFO finding between
    ``review_ratio`` and that. A review threshold of the check, not a fact of the design: it changes no Project, hash or run."""

    review_ratio: float = EDGE_THICKNESS_REVIEW_RATIO
    catalog_ratio: float = EDGE_THICKNESS_RATIO_LIMIT

    def limit(self, catalog: bool) -> float:
        return self.catalog_ratio if catalog else self.review_ratio


DEFAULT_EDGE_BAND = EdgeThicknessBand()


def edge_ratio_above(ratio: float, limit: float, *, position_roundoff: float = 0.0) -> bool:
    """Allow one rounding step for each of thickness, diameter, their quotient and the limit.

    A decimal 2.1 mm edge on a 6 mm diameter is exactly 35%. Binary division alone can put it just above.
    Solids also subtract two binary z positions. The importer uses decimal positions instead.
    This allowance applies only to the review levels. Crossings and specified thickness limits are separate.
    """

    return ratio - limit > 4 * math.ulp(limit) + position_roundoff


def edge_ratio_text(ratio: float, limit: float) -> str:
    """Keep extra digits when the rounded ratio would read as the threshold it exceeded."""

    if f"{ratio:.0%}" != f"{limit:.0%}":
        return f"{ratio:.0%}"
    value, threshold = f"{_PERCENT * ratio:.10g}%", f"{_PERCENT * limit:.10g}%"
    return value if value != threshold else f"just over {threshold}"


def _r(value: float, digits: int = 6) -> float:
    return round(value, digits) + 0.0


def _rv(values, digits: int = 6) -> tuple[float, ...]:
    return tuple(_r(v, digits) for v in values)


# ------------------------------------------------------------------------------------------------ placement


@dataclass(frozen=True)
class _Box:
    """Exact local half-spaces and transformed corners covering the points its face patches can return."""

    low: Vec3
    high: Vec3
    corners: tuple[Vec3, ...]
    scale: float


def _box(placed: PlacedBody) -> _Box | None:
    pieces = placed.body.pieces
    if len(pieces) != 1 or not isinstance(pieces[0], Convex):
        return None
    bounds = pieces[0].rectangular_bounds()
    if bounds is None:
        return None
    # A boundary point accepted by a face patch is in this box. Round outward for both the plane
    # subtraction in Convex.depth and the addition below.
    pad = math.nextafter(PATCH_TOLERANCE_MM, math.inf)
    lo = tuple(math.nextafter(x - pad, -math.inf) for x in bounds[0])
    hi = tuple(math.nextafter(x + pad, math.inf) for x in bounds[1])
    scale = max(1.0, *map(abs, lo + hi), *map(abs, placed.position_mm))
    if not scale <= MAX_BOX_SCALE_MM or not all(abs(c) <= 2 for row in placed.rotation for c in row):
        return None
    points = tuple(placed.to_world(vertex) for vertex in product(*zip(lo, hi)))
    return _Box(*bounds, points, scale)


def _project_box(source: _Box, dst: PlacedBody) -> Iterator[tuple[float, float]]:
    """Outward bounds in the target frame, avoiding the loose world box of a tilted assembly.

    Each exact affine projection takes its extrema at corners. Bound rounding for *both* the corner
    and the tested point, including large translations. In units of ulp(scale), with every matrix entry
    bounded by 2, each to_world coordinate has error below 64 (three products, three sums of magnitude
    below 8 * scale). Subtracting dst's origin gives error below 80. The second dot product magnifies
    that by at most 6 and adds five roundings below 128 each. Twice the total is below 4096.
    """

    scale = max(source.scale, *map(abs, dst.position_mm))
    if not scale <= MAX_BOX_SCALE_MM or not all(abs(c) <= 2 for row in dst.rotation for c in row):
        yield from ((-math.inf, math.inf),) * 3
        return
    error = BOX_PROJECTION_ULPS * math.ulp(scale)
    corners = [dst.to_local(w) for w in source.corners]
    for axis in zip(*corners):
        yield math.nextafter(min(axis) - error, -math.inf), math.nextafter(max(axis) + error, math.inf)


def _misses_box(source: _Box, dst: PlacedBody, target: _Box) -> bool:
    """At least one target half-space excludes the whole source, contact tolerance included."""

    for i, (left, right) in enumerate(_project_box(source, dst)):
        if target.high[i] - left < -TOLERANCE_MM or right - target.low[i] < -TOLERANCE_MM:
            return True
    return False


def _inside_box(source: _Box, dst: PlacedBody, bounds: tuple[Vec3, Vec3]) -> bool:
    """Every source point satisfies all six envelope planes within the accepted tolerance."""

    lo, hi = bounds
    return all(hi[i] - right >= -TOLERANCE_MM and left - lo[i] >= -TOLERANCE_MM
               for i, (left, right) in enumerate(_project_box(source, dst)))


def _matrix(q: tuple[float, float, float, float]) -> tuple[Vec3, Vec3, Vec3]:
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return ((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
            (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
            (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)))


@dataclass(frozen=True)
class PlacedBody:
    """An optical body at its design-frame pose (``x_world = R(q) x_local + position``)."""

    body: OpticalBody
    position_mm: Vec3
    quaternion_wxyz: tuple[float, float, float, float]

    #: Derived data belongs to this placement alone. Replacing the pose or body must start fresh.
    memo: dict[str, Any] = field(default_factory=dict, init=False, compare=False, repr=False)

    @property
    def rotation(self) -> tuple[Vec3, Vec3, Vec3]:
        if "rotation" not in self.memo:
            self.memo["rotation"] = _matrix(self.quaternion_wxyz)
        return self.memo["rotation"]

    @property
    def samples(self) -> list[tuple[Patch, float, float, Vec3]]:
        """Every sampled boundary point of the body (patch, u, v, design-frame point), computed once per placement."""

        if "samples" not in self.memo:
            self.memo["samples"] = _samples(self)
        return self.memo["samples"]

    @property
    def exact_box(self) -> _Box | None:
        if "exact_box" not in self.memo:
            self.memo["exact_box"] = _box(self)
        return self.memo["exact_box"]

    @property
    def axis_crossings(self) -> list[tuple[str, float]]:
        if "axis_crossings" not in self.memo:
            self.memo["axis_crossings"] = self.body.axis_crossings()
        return self.memo["axis_crossings"]

    def box_margin(self) -> float:
        if "box_margin" not in self.memo:
            assert self.body.box is not None
            lo, hi = self.body.box
            self.memo["box_margin"] = BOX_MARGIN * math.sqrt(sum((h - l) ** 2 for l, h in zip(lo, hi))) + BOX_ALLOWANCE_MM
        return self.memo["box_margin"]

    def near_box(self, local: Vec3, slack_mm: float = 0.0) -> bool:
        """Whether an element-frame point lies within the body's sampled box grown by ``BOX_MARGIN`` of its diagonal (and by
        ``slack_mm``: the chord deviation of tessellated facets, within which a gap is not determined)."""

        box = self.body.box
        if box is None:
            return True
        lo, hi = box
        grow = self.box_margin() + slack_mm  # slack is specific to the pair being inspected
        return (lo[0] - grow <= local[0] <= hi[0] + grow
                and lo[1] - grow <= local[1] <= hi[1] + grow
                and lo[2] - grow <= local[2] <= hi[2] + grow)

    def to_world(self, p: Vec3) -> Vec3:
        m, t = self.rotation, self.position_mm
        return (m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + t[0], m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + t[1],
                m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + t[2])

    def to_local(self, p: Vec3) -> Vec3:
        m, t = self.rotation, self.position_mm
        d = (p[0] - t[0], p[1] - t[1], p[2] - t[2])
        return (m[0][0] * d[0] + m[1][0] * d[1] + m[2][0] * d[2], m[0][1] * d[0] + m[1][1] * d[1] + m[2][1] * d[2],
                m[0][2] * d[0] + m[1][2] * d[1] + m[2][2] * d[2])

    @property
    def axis(self) -> Vec3:
        m = self.rotation
        return (m[0][2], m[1][2], m[2][2])


# ------------------------------------------------------------------------------------------------ 1D / 2D search


def _maximize_1d(f: Callable[[float], float | None], lo: float, hi: float, samples: int = RADIAL_SAMPLES) -> tuple[float, float] | None:
    """Refine every sampled peak and both end cells. A narrower peak may lose the initial sample comparison."""

    points = [lo + (hi - lo) * k / samples for k in range(samples)] + [hi]
    values = [f(t) for t in points]
    best = max(((t, v) for t, v in zip(points, values) if v is not None), key=lambda p: p[1], default=None)
    if best is None or hi <= lo:
        return best
    for k, value in enumerate(values):
        if value is None:
            continue
        if 0 < k < samples:
            left, right = values[k - 1], values[k + 1]
            if left is not None and right is not None and (value < max(left, right) or left == value == right):
                continue
        a, b = points[max(k - 1, 0)], points[min(k + 1, samples)]
        c, d = b - GOLDEN * (b - a), a + GOLDEN * (b - a)
        fc, fd = f(c), f(d)
        for _ in range(REFINE_ITERATIONS):
            if (fc is None and fd is None) or c >= d:
                break
            if fd is None or (fc is not None and fc >= fd):
                b, d, fd = d, c, fc
                c = b - GOLDEN * (b - a)
                fc = f(c)
            else:
                a, c, fc = c, d, fd
                d = a + GOLDEN * (b - a)
                fd = f(d)
        t = 0.5 * (a + b)
        v = f(t)
        if v is not None and v > best[1]:
            best = (t, v)
    return best


def _climb(f: Callable[[float, float], float | None], u: float, v: float, step: float, *,
           wrap_v: bool = False, ceiling: float = math.inf) -> tuple[float, float, float]:
    """Pattern search for the largest ``f`` on the unit square from ``(u, v)``: ``(u, v, f)``."""

    best = f(u, v)
    if best is None:
        return u, v, -math.inf
    while step > MIN_STEP and best < ceiling:
        moved = False
        for du, dv in ((step, 0.0), (-step, 0.0), (0.0, step), (0.0, -step), (step, step), (-step, -step), (step, -step), (-step, step)):
            nu = min(1.0, max(0.0, u + du))
            nv = (v + dv) % 1.0 if wrap_v else min(1.0, max(0.0, v + dv))
            value = f(nu, nv)
            if value is not None and value > best:
                u, v, best, moved = nu, nv, value, True
                break
        if not moved:
            step *= 0.5
    return u, v, best


# ------------------------------------------------------------------------------------------------ per element


def _reach(outline: Circle | Polygon, cylinder_axis: str | None) -> tuple[float, tuple[float, float]]:
    """The largest profile coordinate over an outline and the outline point where it is reached."""

    if isinstance(outline, Circle):
        if cylinder_axis == "X":
            return abs(outline.cy) + outline.r, (outline.cx, outline.cy + math.copysign(outline.r, outline.cy or 1.0))
        if cylinder_axis == "Y":
            return abs(outline.cx) + outline.r, (outline.cx + math.copysign(outline.r, outline.cx or 1.0), outline.cy)
        d = math.sqrt(outline.cx * outline.cx + outline.cy * outline.cy)
        ux, uy = (outline.cx / d, outline.cy / d) if d > 0.0 else (1.0, 0.0)
        return d + outline.r, (outline.cx + ux * outline.r, outline.cy + uy * outline.r)
    best = (-1.0, (0.0, 0.0))
    for x, y in outline.points:
        value = abs(y) if cylinder_axis == "X" else abs(x) if cylinder_axis == "Y" else math.sqrt(x * x + y * y)
        if value > best[0]:
            best = (value, (x, y))
    return best


def _outline_samples(outline: Circle | Polygon) -> list[tuple[float, float]]:
    """Points of an outline's boundary (a circle: the rational points of ``SHAPE_RIM_STEPS`` per quarter turn; a polygon: its
    corners and edge midpoints)."""

    if isinstance(outline, Circle):
        out = []
        for k in range(SHAPE_RIM_STEPS + 1):
            t = k / SHAPE_RIM_STEPS
            c, s = (1.0 - t * t) / (1.0 + t * t), 2.0 * t / (1.0 + t * t)
            out += [(outline.cx + sx * c * outline.r, outline.cy + sy * s * outline.r) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)]
        return out
    points = list(outline.points)
    return points + [((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0) for a, b in zip(points, points[1:] + points[:1])]


def _zone(in_clear: bool) -> str:
    """The zone of a domain or thickness finding (``report.ZONES``): inside a clear aperture, or beyond them."""

    return ZONE_CLEAR_APERTURE if in_clear else ZONE_OUTSIDE_CLEAR_APERTURE


def _shape_domain_issue(body: OpticalBody, surface_id: str, profile, outline: Circle | Polygon, what: str,
                        aperture: Circle | Polygon | None) -> SolidIssue | None:
    """A two-variable profile that is not defined somewhere on the boundary it must reach. ``aperture``: the surface's
    clear aperture (the finding's zone is ``CLEAR_APERTURE`` when the profile also ends at one of its boundary points)."""

    for x, y in _outline_samples(outline):
        if profile.sag(x, y) is None:
            in_clear = aperture is None or any(profile.sag(a, b) is None for a, b in _outline_samples(aperture))
            return SolidIssue("SAG_DOMAIN_INSIDE_OUTLINE", ERROR, f"surface {surface_id}'s profile is not defined at ({_r(x, 4):g}, {_r(y, 4):g}) mm on "
                              f"{what}: the surface does not exist over its whole outline", body.instance_id, body.member_id, surface_id,
                              zone=_zone(in_clear))
    return None


def _domain_issues(body: OpticalBody) -> list[SolidIssue]:
    issues = []
    for surface in body.surfaces:
        profile = surface.profile
        if profile.form is not None:
            outline = surface.edge_outline or body.outline
            found = None if outline is None else _shape_domain_issue(body, surface.surface_id, profile, outline,
                                                                     "its edge" if surface.edge is not None else "the element outline",
                                                                     surface.aperture)
            if found is not None:
                issues.append(found)
            continue
        limit = profile.domain_rho
        # a surface with its own edge exists out to that edge (held flat beyond it); else out to the element outline
        outline = surface.edge_outline or body.outline
        if math.isinf(limit) or outline is None:
            continue
        reach, (x, y) = _reach(outline, profile.cylinder_axis)
        # A contact tolerance cannot extend a conic's domain. Its endpoint also defines the entire platform.
        if profile.sag(x, y) is None:
            what = "its edge" if surface.edge is not None else "the element outline"
            issues.append(SolidIssue(
                "SAG_DOMAIN_INSIDE_OUTLINE", ERROR,
                f"surface {surface.surface_id}'s profile is defined out to {limit:.15g} mm from its axis, but {what} "
                f"reaches {reach:.15g} mm: the surface does not exist over its whole outline",
                body.instance_id, body.member_id, surface.surface_id, local_position_mm=_rv((x, y, surface.vertex_z)), value_mm=_r(limit),
                limit_mm=_r(reach), zone=_zone(_ends_inside(profile, surface.aperture))))
    for surface in body.posed:
        if surface.radius_mm is None and surface.sag is None:
            continue
        from .bodies import _aperture, _profile  # the posed surface's profile (same float conversion as the coaxial ones)

        profile = _profile(surface)
        limit = profile.domain_rho
        outline = _posed_outline(body, surface)
        if profile.form is not None:
            found = None if outline is None else _shape_domain_issue(body, surface.surface_id, profile, outline, "the face it lies on",
                                                                     _aperture(surface))
            if found is not None:
                issues.append(found)
            continue
        if math.isinf(limit) or outline is None:
            continue
        reach, (x, y) = _reach(outline, profile.cylinder_axis)
        if profile.sag(x, y) is None:
            issues.append(SolidIssue(
                "SAG_DOMAIN_INSIDE_OUTLINE", ERROR,
                f"surface {surface.surface_id}'s profile is defined out to {limit:.15g} mm from its axis, but the face it lies on "
                f"reaches {reach:.15g} mm: the surface does not exist over its whole face",
                body.instance_id, body.member_id, surface.surface_id, value_mm=_r(limit), limit_mm=_r(reach),
                zone=_zone(_ends_inside(profile, _aperture(surface)))))
    return issues


def _ends_inside(profile: Profile, aperture: Circle | Polygon) -> bool:
    """Whether a conic is undefined at the farthest point of the clear aperture."""

    _, (x, y) = _reach(aperture, profile.cylinder_axis)
    return profile.sag(x, y) is None


def _posed_outline(body: OpticalBody, surface: Any) -> Polygon | None:
    """The body face (or section) a posed surface lies on, in the surface's (u, v) coordinates."""

    from ..optical_view.solids import face_polygon, section_polygon
    from .bodies import _f

    if body.solid is None:
        return None
    origin = tuple(_f(v) for v in surface.origin_mm)
    normal = tuple(_f(v) for v in surface.normal)
    u = tuple(_f(v) for v in surface.u_axis)
    v = (normal[1] * u[2] - normal[2] * u[1], normal[2] * u[0] - normal[0] * u[2], normal[0] * u[1] - normal[1] * u[0])
    on_face = [i for i, (n, d) in enumerate(body.solid.planes)
               if abs(sum(a * b for a, b in zip(n, origin)) - d) <= ON_FACE_MM and abs(abs(sum(a * b for a, b in zip(n, normal))) - 1.0) <= ON_FACE_MM]
    polygon = face_polygon(body.solid, on_face[0]) if on_face else section_polygon(body.solid, origin, normal)
    if len(polygon) < 3:
        return None
    flat = [(sum((p[k] - origin[k]) * u[k] for k in range(3)), sum((p[k] - origin[k]) * v[k] for k in range(3))) for p in polygon]
    area = sum(flat[i][0] * flat[(i + 1) % len(flat)][1] - flat[(i + 1) % len(flat)][0] * flat[i][1] for i in range(len(flat)))
    return Polygon(tuple(flat if area >= 0.0 else flat[::-1]))


def _radial_intervals(knots: set[float], limit: float) -> list[tuple[float, float, int]]:
    """Always search both sides of a finish boundary, even for an arc thinner than one sample step."""

    stops = sorted({0.0, limit} | {r for r in knots if 0 < r < limit})
    return [(a, b, max(MIN_SECTION_SAMPLES, math.ceil(RADIAL_SAMPLES * (b - a) / limit)))
            for a, b in zip(stops, stops[1:])]


def _part(surface: Any, r: float) -> str:
    rim = surface.rim
    if rim is None:
        return "PLATFORM" if surface.edge is not None and r > surface.edge[0] else "PROFILE"
    if r <= rim.profile_stop_mm:
        return "PROFILE"
    if r < rim.platform_start_mm:
        return "SHOULDER"
    return "BEVEL" if r > rim.bevel_start_mm else "PLATFORM"


def _section_profile(surface: CoaxialSurface, r: float) -> Profile | None:
    """Profile with the correct derivative on this section. A shoulder is an off-axis arc."""

    part = _part(surface, r)
    if part == "SHOULDER":
        return None
    if part == "PROFILE":
        return surface.profile
    return Profile(linear=surface.rim.bevel_slope if part == "BEVEL" else 0.0)


def _section_maximum(f: Callable[[float], float | None], faces: tuple[CoaxialSurface, CoaxialSurface],
                     lo: float, hi: float, samples: int) -> tuple[float, float] | None:
    """Test the physical gap at each turn, even if a second turn hides it from golden-section refinement."""

    front, back = (_section_profile(s, (lo + hi) / 2) for s in faces)
    # Equal profiles differ by a constant. Roundoff in the subtraction can
    # otherwise send hundreds of false grid peaks to golden-section search.
    if front is not None and front == back:
        return max(((r, v) for r in (lo, hi) if (v := f(r)) is not None), key=lambda p: p[1], default=None)
    best = _maximize_1d(f, lo, hi, samples)
    if front is not None and back is not None:
        for r in stationary(((1, front), (-1, back)), lo, hi):
            value = f(r)
            if value is not None and (best is None or value > best[1]):
                best = (r, value)
    return best


def _radial_gap(slab: Slab, thickness: Callable[[float, float], float | None]) -> dict[str, Any]:
    """Minimum on each common radial interval of two finite faces, including the endpoints."""

    def negative(r: float) -> float | None:
        t = thickness(r, 0.0)
        return None if t is None else -t

    limit = slab.outline.r  # type: ignore[union-attr]
    faces = (slab.front, slab.back)
    knots = {r for s in faces for r in s.radial_knots}
    sections = []
    low = None
    for a, b, samples in _radial_intervals(knots, limit):
        best = _section_maximum(negative, faces, a, b, samples)
        if best is not None and (low is None or best[1] > low[1]):
            low = best
        if knots or (best is not None and best[1] > TOLERANCE_MM):
            mid = (a + b) / 2
            sections.append({
                "start_radius_mm": a, "end_radius_mm": b,
                "front": _part(slab.front, mid), "back": _part(slab.back, mid),
                "min_thickness_mm": None if best is None else -best[1],
                "min_at_radius_mm": None if best is None else best[0],
            })
    return {"centre": thickness(0.0, 0.0), "minimum": None if low is None else -low[1],
            "at": None if low is None else (low[0], 0.0), "edge": thickness(limit, 0.0), "sections": sections}


def _gap_thickness(slab: Slab) -> dict[str, Any]:
    """Centre, minimum (and where) and edge thickness of the medium between two consecutive surfaces over the outline."""

    front, back, outline = slab.front, slab.back, slab.outline

    def t(x: float, y: float) -> float | None:
        a, b = front.z(x, y), back.z(x, y)
        return None if a is None or b is None else b - a

    if slab.rotational:
        return _radial_gap(slab, t)
    centre = t(0.0, 0.0)
    best: tuple[float, float, float] | None = None
    for i in range(GRID_SAMPLES + 1):
        for j in range(GRID_SAMPLES + 1):
            x, y = outline_point(outline, i / GRID_SAMPLES, j / GRID_SAMPLES)
            if _outside(outline, x, y):
                continue
            value = t(x, y)
            if value is not None and (best is None or value < best[0]):
                best = (value, i / GRID_SAMPLES, j / GRID_SAMPLES)
    if best is None:
        return {"centre": centre, "minimum": None, "at": None, "edge": None}

    def neg(u: float, v: float) -> float | None:
        x, y = outline_point(outline, u, v)
        if _outside(outline, x, y):
            return None
        value = t(x, y)
        return None if value is None else -value

    u, v, value = _climb(neg, best[1], best[2], 1.0 / GRID_SAMPLES, wrap_v=isinstance(outline, Circle))
    at = outline_point(outline, u, v)
    edge = None
    for k in range(PERIMETER_SAMPLES):
        x, y = _perimeter(outline, k / PERIMETER_SAMPLES)
        value_e = t(x, y)
        if value_e is not None and (edge is None or value_e < edge):
            edge = value_e
    return {"centre": centre, "minimum": -value, "at": at, "edge": edge}


def _outside(outline: Circle | Polygon, x: float, y: float) -> bool:
    from .bodies import outline_margin

    return outline_margin(outline, x, y) < -ON_EDGE_MM


def _perimeter(outline: Circle | Polygon, u: float) -> tuple[float, float]:
    if isinstance(outline, Circle):
        a = 2.0 * math.pi * u
        return outline.cx + outline.r * math.cos(a), outline.cy + outline.r * math.sin(a)
    pts = outline.points
    s = (u % 1.0) * len(pts)
    i = int(s)
    f = s - i
    (ax, ay), (bx, by) = pts[i % len(pts)], pts[(i + 1) % len(pts)]
    return ax + (bx - ax) * f, ay + (by - ay) * f


def _in_aperture(aperture: Circle | Polygon, x: float, y: float) -> bool:
    return aperture.contains(x, y, margin=-ON_APERTURE_MM)


def _clear_minimum(t: Callable[[float, float], float | None], surface: Any, rotational: bool,
                   faces: tuple[CoaxialSurface, CoaxialSurface]) -> tuple[float, tuple[float, float]] | None:
    """The smallest ``t(x, y)`` over ``surface``'s clear aperture (holes left out) and where: on the radius for a centred
    round aperture between rotational profiles (``rotational``), else on a grid of the aperture's box refined by a
    pattern search that stays in the aperture."""

    aperture = surface.aperture
    if rotational:
        def negative(rho: float) -> float | None:
            thickness = t(rho, 0.0)
            return None if thickness is None else -thickness

        knots = {r for s in faces for r in s.radial_knots}
        sections = (_section_maximum(negative, faces, a, b, n) for a, b, n in _radial_intervals(knots, aperture.r))
        low = max((point for point in sections if point is not None), key=lambda p: p[1], default=None)
        return None if low is None else (-low[1], (low[0], 0.0))
    if isinstance(aperture, Circle):
        x0, x1, y0, y1 = aperture.cx - aperture.r, aperture.cx + aperture.r, aperture.cy - aperture.r, aperture.cy + aperture.r
    else:
        xs, ys = [p[0] for p in aperture.points], [p[1] for p in aperture.points]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)

    def at(u: float, v: float) -> tuple[float, float]:
        return x0 + (x1 - x0) * u, y0 + (y1 - y0) * v

    grid = [at(i / GRID_SAMPLES, j / GRID_SAMPLES) for i in range(GRID_SAMPLES + 1) for j in range(GRID_SAMPLES + 1)]
    inside = surface.in_clear([p[0] for p in grid], [p[1] for p in grid], -ON_APERTURE_MM)
    best: tuple[float, float, float] | None = None
    for k, (x, y) in enumerate(grid):
        if not inside[k]:
            continue
        value = t(x, y)
        if value is not None and (best is None or value < best[0]):
            best = (value, (k // (GRID_SAMPLES + 1)) / GRID_SAMPLES, (k % (GRID_SAMPLES + 1)) / GRID_SAMPLES)
    if best is None:
        return None

    def neg(u: float, v: float) -> float | None:
        x, y = at(u, v)
        if not surface.in_clear([x], [y], -ON_APERTURE_MM)[0]:
            return None
        value = t(x, y)
        return None if value is None else -value

    u, v, value = _climb(neg, best[1], best[2], 1.0 / GRID_SAMPLES)
    return -value, at(u, v)


def _profile_crossing(front: Any, back: Any, *, respect_rims: bool = False) -> tuple[float, tuple[float, float], Any] | None:
    """Smallest profile gap over either clear aperture. Only a named, explicit rim can terminate its profile here."""

    def checked(s: CoaxialSurface) -> CoaxialSurface:
        if (respect_rims and s.rim is not None) or (s.rim is None and s.edge is None):
            return s
        return replace(s, edge=None, rim=None)

    faces = checked(front), checked(back)
    first = faces[0].z if faces[0].rim is not None else front.profile_z
    last = faces[1].z if faces[1].rim is not None else back.profile_z

    def t(x: float, y: float) -> float | None:
        a, b = first(x, y), last(x, y)
        return None if a is None or b is None else b - a

    best: tuple[float, tuple[float, float], Any] | None = None
    for surface in (front, back):
        aperture = surface.aperture
        rotational = (surface.region is None and isinstance(aperture, Circle) and aperture.cx == 0.0 and aperture.cy == 0.0
                      and front.profile.rotational and back.profile.rotational)
        found = _clear_minimum(t, surface, rotational, faces)
        if found is not None and (best is None or found[0] < best[0]):
            best = (found[0], found[1], surface)
        if rotational and back.region is None and front.aperture == back.aperture:
            break  # same clear disc, same objective, same first witness
    return best


def _profile_comparison(slab: Slab, sections: list[dict[str, Any]], untrimmed: tuple[float, tuple[float, float], Any],
                        checked: tuple[float, tuple[float, float], Any] | None) -> dict[str, Any]:
    """Keep the conservative measurement and the finite section at the *same* point, independent of the global minimum."""

    value, (x, y), holder = untrimmed
    faces = (slab.front, slab.back)
    rims = {s.surface_id: s.rim.as_dict() for s in faces if s.rim is not None}
    a, b = (s.held_z(x, y) for s in faces)
    c, d = (s.z(x, y) for s in faces)
    common = sections[0]
    return {
        "basis": "EXPLICIT_RIM" if rims else "CONSERVATIVE",
        "search": "RADIAL_SAMPLING_WITH_GOLDEN_SECTION",
        "rims": rims,
        "common_radius_mm": common["end_radius_mm"],
        "common_min_thickness_mm": common["min_thickness_mm"],
        "common_min_at_radius_mm": common["min_at_radius_mm"],
        "sections": sections,
        "checked_clear_min_thickness_mm": None if checked is None else checked[0],
        "at_untrimmed_minimum": {
            "xy_mm": [x, y], "clear_surface": holder.surface_id,
            "beyond_edge": [s.surface_id for s in faces if s.edge is not None and math.hypot(x, y) > s.edge[0] + ON_EDGE_MM],
            "untrimmed_thickness_mm": value,
            "platform_thickness_mm": None if a is None or b is None else b - a,
            "finite_thickness_mm": None if c is None or d is None else d - c,
        },
    }


def _thickness_issues(body: OpticalBody, band: EdgeThicknessBand = DEFAULT_EDGE_BAND) -> tuple[list[SolidIssue], list[dict[str, Any]]]:
    issues: list[SolidIssue] = []
    facts: list[dict[str, Any]] = []
    surfaces = body.surfaces
    if body.model_kind != "SURFACE_SEQUENCE" or len(surfaces) < 2 or body.outline is None:
        return issues, facts
    for k, medium in enumerate(body.media):
        slab = Slab(medium, surfaces[k], surfaces[k + 1], body.gap_outlines[k] if body.gap_outlines else body.outline)
        info = _gap_thickness(slab)
        if info["minimum"] is None:
            continue
        x, y = info["at"]
        glass = medium not in SURROUNDINGS
        untrimmed = _profile_crossing(slab.front, slab.back) if glass else None
        explicit = slab.front.rim is not None or slab.back.rim is not None
        crossing = _profile_crossing(slab.front, slab.back, respect_rims=True) if explicit else untrimmed
        fact = {"from_surface": surfaces[k].surface_id, "to_surface": surfaces[k + 1].surface_id, "medium": medium,
                "centre_thickness_mm": None if info["centre"] is None else _r(info["centre"]),
                "min_thickness_mm": _r(info["minimum"]), "min_at_mm": list(_rv((x, y))),
                "edge_thickness_mm": None if info["edge"] is None else _r(info["edge"])}
        if untrimmed is not None:
            fact["clear_aperture_min_thickness_mm"] = _r(untrimmed[0])
            if info.get("sections"):
                fact["profile_comparison"] = _profile_comparison(slab, info["sections"], untrimmed, crossing)
        facts.append(fact)
        zone = "inside the clear aperture" if _in_aperture(surfaces[k].aperture, x, y) and _in_aperture(surfaces[k + 1].aperture, x, y) \
            else "between the clear aperture and the outline"
        z = surfaces[k].z(x, y)
        where = _rv((x, y, z if z is not None else surfaces[k].vertex_z))
        what = f"the {medium} between {surfaces[k].surface_id} and {surfaces[k + 1].surface_id}" if glass \
            else f"the air gap between {surfaces[k].surface_id} and {surfaces[k + 1].surface_id}"
        if info["minimum"] < -TOLERANCE_MM:
            # the finding concerns a clear aperture when the body is negative at a point of one, or the two profiles cross
            # inside one (the minimum reported may then lie farther out)
            own = crossing if glass else _profile_crossing(surfaces[k], surfaces[k + 1])
            in_clear = (_in_aperture(surfaces[k].aperture, x, y) or _in_aperture(surfaces[k + 1].aperture, x, y)
                        or (own is not None and own[0] < -TOLERANCE_MM))
            issues.append(SolidIssue(
                "SURFACES_INTERSECT", ERROR,
                f"surfaces {surfaces[k].surface_id} and {surfaces[k + 1].surface_id} cross: {what} is {info['minimum']:.9g} mm thick "
                f"at ({x:.12g}, {y:.12g}) mm, {zone}",
                body.instance_id, body.member_id, surfaces[k].surface_id, other_surface_id=surfaces[k + 1].surface_id,
                local_position_mm=where, value_mm=_r(info["minimum"]), zone=_zone(in_clear), reason="FINITE_BODY_INTERSECTION"))
        elif crossing is not None and crossing[0] < -TOLERANCE_MM:
            issues.append(_crossing_issue(body, surfaces[k], surfaces[k + 1], crossing, info["minimum"], what))
        elif glass and info["minimum"] <= TOLERANCE_MM:
            issues.append(SolidIssue(
                "KNIFE_EDGE", WARNING,
                f"{what} thins to zero at ({_r(x, 4):g}, {_r(y, 4):g}) mm: the surfaces meet in a knife edge",
                body.instance_id, body.member_id, surfaces[k].surface_id, other_surface_id=surfaces[k + 1].surface_id,
                local_position_mm=where, value_mm=_r(info["minimum"])))
        elif glass and info["edge"] is not None:
            diameter = 2.0 * min(_clear_half(surfaces[k].aperture), _clear_half(surfaces[k + 1].aperture))
            limit = band.limit(body.catalog)
            if diameter <= 0.0:
                continue
            ratio = info["edge"] / diameter
            # Moving both faces away from the origin can cost more precision than the division itself.
            position_roundoff = (math.ulp(slab.front.vertex_z) + math.ulp(slab.back.vertex_z)) / diameter
            if edge_ratio_above(ratio, band.catalog_ratio, position_roundoff=position_roundoff):
                # beyond every published product: the sign of an outline that is not the element's edge
                issues.append(SolidIssue(
                    "EDGE_THICKNESS_IMPLAUSIBLE", WARNING,
                    f"{_element(body)}: {what} is {_r(info['edge'], 4):g} mm thick at its edge, "
                    f"{edge_ratio_text(ratio, band.catalog_ratio)} of its clear diameter {_r(diameter, 4):g} mm "
                    f"(more than {_PERCENT * band.catalog_ratio:.10g}%). {EDGE_THICKNESS_REFERENCE} A surface edged smaller "
                    f"than the outline states its own {'edge_radius_mm' if isinstance(body.outline, Circle) else 'edge_half_widths_mm'}",
                    body.instance_id, body.member_id, surfaces[k].surface_id, other_surface_id=surfaces[k + 1].surface_id,
                    value_mm=_r(info["edge"]), limit_mm=_r(band.catalog_ratio * diameter)))
            elif edge_ratio_above(ratio, limit, position_roundoff=position_roundoff):
                # a declared model above the review ratio: a fact for review, not a warning
                issues.append(SolidIssue(
                    "EDGE_THICKNESS_IMPLAUSIBLE", INFO,
                    f"{_element(body)}: {what} is {_r(info['edge'], 4):g} mm thick at its edge, "
                    f"{edge_ratio_text(ratio, limit)} of its clear diameter {_r(diameter, 4):g} mm, "
                    f"above the review ratio {_PERCENT * limit:.10g}%. {EDGE_THICKNESS_REFERENCE}",
                    body.instance_id, body.member_id, surfaces[k].surface_id, other_surface_id=surfaces[k + 1].surface_id,
                    value_mm=_r(info["edge"]), limit_mm=_r(limit * diameter)))
    issues += _edge_margin_issues(body)
    return issues, facts


def _element(body: OpticalBody) -> str:
    return f"element {body.instance_id}" if body.member_id is None else f"element {body.instance_id} member {body.member_id}"


def _crossing_issue(body: OpticalBody, front: Any, back: Any, crossing: tuple[float, tuple[float, float], Any], drawn: float,
                    what: str) -> SolidIssue:
    """``SURFACES_INTERSECT`` inside a clear aperture: the two profiles cross there, and the drawn body stays positive
    only because a surface is held flat beyond its own edge."""

    value, (x, y), holder = crossing
    held = [s for s in (front, back) if s.rim is None and s.edge is not None and not s.edge_outline.contains(x, y, margin=-ON_EDGE_MM)]
    a, b = front.z(x, y), back.z(x, y)
    finite = None if a is None or b is None else b - a
    because = ""
    if held and finite is not None:
        names = " and ".join(s.surface_id for s in held)
        verb = "is" if len(held) == 1 else "are"
        limits = ", ".join(f"{_r(s.edge[0], 4):g} mm" for s in held)
        because = (f". If {names} {verb} held flat beyond the stated edge ({limits}), the body is "
                   f"{_r(finite):.9g} mm thick at this point and {drawn:.9g} mm at its minimum")
    z = a if front.rim is not None else front.profile_z(x, y)
    return SolidIssue(
        "SURFACES_INTERSECT", ERROR,
        f"surfaces {front.surface_id} and {back.surface_id} cross inside the clear aperture of {holder.surface_id}: {what} is "
        f"{value:.9g} mm thick at ({x:.12g}, {y:.12g}) mm between their profiles{because}. "
        f"Review the profile extents and the physical rim before tracing.", body.instance_id, body.member_id, front.surface_id,
        other_surface_id=back.surface_id, local_position_mm=_rv((x, y, z if z is not None else front.vertex_z)),
        value_mm=_r(value), zone=ZONE_CLEAR_APERTURE, reason="PROFILE_EXTRAPOLATION" if held else "FINITE_BODY_INTERSECTION",
        finite_thickness_mm=None if finite is None else _r(finite))


def _clear_half(aperture: Circle | Polygon) -> float:
    """The smaller half width of a clear aperture (a circle: its radius)."""

    if isinstance(aperture, Circle):
        return aperture.r
    xs, ys = [p[0] for p in aperture.points], [p[1] for p in aperture.points]
    return min(max(xs) - min(xs), max(ys) - min(ys)) / 2.0


def _edge_margin_issues(body: OpticalBody) -> list[SolidIssue]:
    """``EDGE_FAR_BEYOND_CLEAR_APERTURE`` (warning): a surface bounding glass whose glass outline reaches more than
    ``EDGE_TO_CLEAR_RATIO_LIMIT`` times its clear radius out, and by more than ``EDGE_MARGIN_MIN_MM`` (round elements with
    centred circular apertures)."""

    issues: list[SolidIssue] = []
    if not isinstance(body.outline, Circle):
        return issues
    last = len(body.surfaces) - 1
    for k, surface in enumerate(body.surfaces):
        glass = [g for g in ((k - 1) if k > 0 else None, k if k < last else None) if g is not None and body.media[g] not in SURROUNDINGS]
        aperture = surface.aperture
        if not glass or not isinstance(aperture, Circle) or aperture.cx != 0.0 or aperture.cy != 0.0:
            continue
        outlines = [body.gap_outlines[g] if body.gap_outlines else body.outline for g in glass]
        reach = max(o.r for o in outlines if isinstance(o, Circle))
        if reach > EDGE_TO_CLEAR_RATIO_LIMIT * aperture.r and reach - aperture.r > EDGE_MARGIN_MIN_MM:
            issues.append(SolidIssue(
                "EDGE_FAR_BEYOND_CLEAR_APERTURE", WARNING,
                f"surface {surface.surface_id}'s glass reaches {_r(reach, 4):g} mm from the axis, {reach / aperture.r:.2f} times its clear "
                f"radius {_r(aperture.r, 4):g} mm (more than {EDGE_TO_CLEAR_RATIO_LIMIT:g} times); a surface edged smaller than the "
                "outline states its own edge_radius_mm",
                body.instance_id, body.member_id, surface.surface_id, value_mm=_r(reach), limit_mm=_r(EDGE_TO_CLEAR_RATIO_LIMIT * aperture.r)))
    return issues


def _coaxial_sides(surface: Any) -> tuple[str, str] | None:
    """(medium on the -Z side, medium on the +Z side) of a compiled coaxial Engine surface (``None`` when it is not one)."""

    positive, negative = material_name(surface.medium_positive), material_name(surface.medium_negative)
    if getattr(surface, "geometry", None) == "sphere":
        axis = surface.cap_axis
        if abs(axis[0]) > PARALLEL_TOLERANCE or abs(axis[1]) > PARALLEL_TOLERANCE:
            return None
        # positive side = outside the sphere; near the vertex that is the side away from the centre
        return (positive, negative) if axis[2] < 0.0 else (negative, positive)
    normal = getattr(surface, "normal", None)
    if normal is None or abs(normal[0]) > PARALLEL_TOLERANCE or abs(normal[1]) > PARALLEL_TOLERANCE:
        return None
    return (negative, positive) if normal[2] > 0.0 else (positive, negative)


def _medium_issues(body: OpticalBody) -> list[SolidIssue]:
    issues: list[SolidIssue] = []
    if body.model_kind == "SURFACE_SEQUENCE" and body.engine_surfaces:
        sides = [_coaxial_sides(s) for s in body.engine_surfaces]
        last = len(sides) - 1
        expected = [((AIR if k == 0 else body.media[k - 1]), (AIR if k == last else body.media[k])) for k in range(len(sides))]
        for k, (side, surface) in enumerate(zip(sides, body.engine_surfaces, strict=True)):
            if side is None:
                continue
            if side != tuple(expected[k]):
                issues.append(SolidIssue(
                    "MEDIUM_BOUNDARY_INCONSISTENT", ERROR,
                    f"surface {surface.surface_id} separates {side[0]} (-Z side) from {side[1]} (+Z side), but the element's media "
                    f"put {expected[k][0]} before it and {expected[k][1]} after it",
                    body.instance_id, body.member_id, surface.surface_id))
            elif k < last and sides[k + 1] is not None and side[1] != sides[k + 1][0]:  # type: ignore[index]
                issues.append(SolidIssue(
                    "MEDIUM_BOUNDARY_INCONSISTENT", ERROR,
                    f"surface {surface.surface_id} has {side[1]} after it but surface {body.engine_surfaces[k + 1].surface_id} has "
                    f"{sides[k + 1][0]} before it", body.instance_id, body.member_id, surface.surface_id))  # type: ignore[index]
    if body.model_kind == "SURFACE_SET":
        solid = body.solid
        for surface in body.engine_surfaces:
            front, back = material_name(surface.medium_positive), material_name(surface.medium_negative)
            if solid is None:
                if front not in SURROUNDINGS or back not in SURROUNDINGS:
                    issues.append(SolidIssue(
                        "MEDIUM_BOUNDARY_INCONSISTENT", ERROR,
                        f"surface {surface.surface_id} has {front} in front and {back} behind but the element has no solid body to hold them",
                        body.instance_id, body.member_id, surface.surface_id))
                continue
            normal, origin = surface.normal, surface.origin_mm
            on = [(n, d) for n, d in solid.planes if abs(sum(a * b for a, b in zip(n, origin)) - d) <= ON_FACE_MM
                  and abs(abs(sum(a * b for a, b in zip(n, normal))) - 1.0) <= ON_FACE_MM]
            medium = material_name(solid.medium)
            if on:
                outward = sum(a * b for a, b in zip(on[0][0], normal)) > 0.0
                want = (AIR, medium) if outward else (medium, AIR)
            else:
                want = (medium, medium)
            if (front, back) != want:
                issues.append(SolidIssue(
                    "MEDIUM_BOUNDARY_INCONSISTENT", ERROR,
                    f"surface {surface.surface_id} has {front} in front and {back} behind, but it {'lies on a face' if on else 'lies inside'} of "
                    f"the {medium} body (expected {want[0]} in front and {want[1]} behind)", body.instance_id, body.member_id, surface.surface_id))
    return issues


def element_issues(body: OpticalBody, edge_band: EdgeThicknessBand = DEFAULT_EDGE_BAND) -> tuple[list[SolidIssue], list[dict[str, Any]]]:
    """The checks of one body on its own: profile domain over the outline, thickness between consecutive surfaces over the
    whole outline (glass and air) and between their own profiles over each clear aperture, and the medium chain of its
    compiled surfaces. Returns the issues and the thickness facts of every gap."""

    thickness, facts = _thickness_issues(body, edge_band)
    return _domain_issues(body) + thickness + _medium_issues(body), facts


# ------------------------------------------------------------------------------------------------ pairs


@dataclass(frozen=True)
class Contact:
    """The deepest shared point of two bodies: ``depth`` (mm, positive: overlap), its design-frame ``position`` and
    what of each body meets there."""

    depth: float
    position: Vec3
    where_a: str
    where_b: str


def _coaxial(a: PlacedBody, b: PlacedBody) -> int:
    """+1 / -1 when the two bodies' local Z axes lie on one line (same / opposite direction), else 0."""

    xa, xb = a.axis, b.axis
    cross = (xa[1] * xb[2] - xa[2] * xb[1], xa[2] * xb[0] - xa[0] * xb[2], xa[0] * xb[1] - xa[1] * xb[0])
    if math.sqrt(sum(c * c for c in cross)) > PARALLEL_TOLERANCE:
        return 0
    d = tuple(pb - pa for pa, pb in zip(a.position_mm, b.position_mm))
    along = sum(c * x for c, x in zip(d, xa))
    off = tuple(c - along * x for c, x in zip(d, xa))
    if math.sqrt(sum(c * c for c in off)) > COAXIAL_TOLERANCE_MM:
        return 0
    return 1 if sum(p * q for p, q in zip(xa, xb)) > 0.0 else -1


@dataclass(frozen=True)
class _RadialPiece:
    """Axial span of one rotational piece in the first body's frame."""

    radius: float
    span: Callable[[float], tuple[float, float] | None]
    where: str
    knots: tuple[float, ...]
    faces: tuple[CoaxialSurface, CoaxialSurface] | None = None

    def profiles(self, r: float) -> tuple[Profile | None, Profile | None]:
        if self.faces is None:
            return Profile(), Profile()
        return _section_profile(self.faces[0], r), _section_profile(self.faces[1], r)


def _radial(piece: Slab | Plate | Convex, sign: int = 1, offset: float = 0.0) -> _RadialPiece:
    if isinstance(piece, Slab):
        lower, upper = (piece.front, piece.back) if sign > 0 else (piece.back, piece.front)

        def span(rho: float) -> tuple[float, float] | None:
            lo, hi = lower.z(rho, 0.0), upper.z(rho, 0.0)
            return None if lo is None or hi is None else (offset + sign * lo, offset + sign * hi)

        label = f"{piece.front.surface_id}-{piece.back.surface_id} {piece.medium}"
        return _RadialPiece(piece.outline.r, span, label, lower.radial_knots + upper.radial_knots, (lower, upper))
    bottom, top = piece.z_range()
    flat = (offset + bottom, offset + top) if sign > 0 else (offset - top, offset - bottom)
    if isinstance(piece, Plate):
        joins = (piece.opening.r,) if piece.obstruction is None else (piece.opening.r, piece.obstruction.r)
        return _RadialPiece(piece.solid.side_radius, lambda r: flat if piece.radial_span(r) is not None else None,
                            "stop plate", joins)
    return _RadialPiece(piece.solid.side_radius, lambda r: flat, "body", ())


def _pair_candidates(a: _RadialPiece, b: _RadialPiece, sign: int, lo: float, hi: float, samples: int) -> set[float]:
    """Find turns before taking the maximum across disjoint slabs.

    min(top_a, top_b) - max(bottom_a, bottom_b) selects one of four
    differences. The selected difference can change when the tops or
    bottoms cross. A different slab can mask all neighbouring samples.
    """

    mid = (lo + hi) * 0.5
    if a.span(mid) is None or b.span(mid) is None:
        return set()
    left, right = a.profiles(mid), b.profiles(mid)
    if None in left or None in right:
        # A tangent shoulder is a circular arc about an offset centre.
        def depth(r: float) -> float | None:
            sa, sb = a.span(r), b.span(r)
            return None if sa is None or sb is None else min(sa[1], sb[1]) - max(sa[0], sb[0])

        peak = _maximize_1d(depth, lo, hi, samples)
        return set() if peak is None else {peak[0]}

    radii = set()
    for lower, upper in (left, right):
        radii.update(stationary(((1, upper), (-1, lower)), lo, hi))
    for i in (0, 1):
        for j in (0, 1):
            turns = stationary(((1, left[i]), (-sign, right[j])), lo, hi)
            if i != j:
                radii.update(turns)

            def difference(r: float, ia: int = i, ib: int = j) -> float | None:
                sa, sb = a.span(r), b.span(r)
                return None if sa is None or sb is None else sa[ia] - sb[ib]

            # Equal top or bottom changes the limiting face. Equal opposite
            # faces change whether this pair contributes to the sum.
            radii.update(crossings(difference, lo, hi, turns))
    return radii


def _shared_turns(pairs: list[tuple[_RadialPiece, _RadialPiece]], sign: int, lo: float, hi: float) -> list[float]:
    """Between face crossings the same set of spans contributes to the shared length."""

    mid = (lo + hi) * 0.5
    terms = []
    for a, b in pairs:
        sa, sb = a.span(mid), b.span(mid)
        if sa is None or sb is None or min(sa[1], sb[1]) <= max(sa[0], sb[0]):
            continue
        left, right = a.profiles(mid), b.profiles(mid)
        terms.append((1, left[1]) if sa[1] <= sb[1] else (sign, right[1]))
        terms.append((-1, left[0]) if sa[0] >= sb[0] else (-sign, right[0]))
    if len(terms) < 4 or any(profile is None for _, profile in terms):
        return []
    return stationary(terms, lo, hi)


def _coaxial_contact(a: PlacedBody, b: PlacedBody, sign: int) -> Contact | None:
    """Maximize the total shared axial length, or the closest signed gap when disjoint."""

    s0 = sum((pb - pa) * x for pa, pb, x in zip(a.position_mm, b.position_mm, a.axis))
    pieces_a = [_radial(p) for p in a.body.pieces]
    pieces_b = [_radial(p, sign, s0) for p in b.body.pieces]
    limit = min(max(p.radius for p in pieces_a), max(p.radius for p in pieces_b))
    plate_walls = {r for p in pieces_a + pieces_b if p.faces is None for r in p.knots}

    def pairs(rho: float):
        for pa in pieces_a:
            if pa.radius < rho or (sa := pa.span(rho)) is None:
                continue
            for pb in pieces_b:
                if pb.radius < rho or (sb := pb.span(rho)) is None:
                    continue
                lo, hi = max(sa[0], sb[0]), min(sa[1], sb[1])
                depth = hi - lo
                if depth > 0.0 and rho in plate_walls:
                    # Coincident side walls alone have no shared volume. Both
                    # spans must exist on the same side of this circle.
                    sides = (math.nextafter(rho, 0.0), math.nextafter(rho, math.inf))
                    if not any(r <= min(pa.radius, pb.radius) and pa.span(r) and pb.span(r) for r in sides):
                        depth = 0.0
                yield depth, lo, hi, pa.where, pb.where

    def shared(rho: float) -> float | None:
        values = [v for v, *_ in pairs(rho)]
        if not values:
            return None
        positive = [v for v in values if v > 0.0]
        return sum(positive) if positive else max(values)

    knots = {r for piece in pieces_a + pieces_b for r in (piece.radius, *piece.knots)}
    found = None
    for lo, hi, samples in _radial_intervals(knots, limit):
        best = _maximize_1d(shared, lo, hi, samples)
        if best is not None and (found is None or best[1] > found[1]):
            found = best
        active = [(pa, pb) for pa in pieces_a for pb in pieces_b if hi <= min(pa.radius, pb.radius)]
        radii = set()
        for pa, pb in active:
            radii.update(_pair_candidates(pa, pb, sign, lo, hi, samples))
        if len(active) > 1:
            for start, end in pairwise([lo, *sorted(radii), hi]):
                radii.update(_shared_turns(active, sign, start, end))
        for r in sorted(radii):
            overlap = shared(r)
            if overlap is not None and (found is None or overlap > found[1]):
                found = (r, overlap)
    if found is None:
        return None
    rho, depth = found
    _, lo, hi, wa, wb = max(pairs(rho), key=lambda item: item[0])
    return Contact(depth, a.to_world((rho, 0.0, 0.5 * (lo + hi))), wa, wb)


def _samples(placed: PlacedBody) -> list[tuple[Patch, float, float, Vec3]]:
    out = []
    for piece in placed.body.pieces:
        for patch in piece.patches():
            for u, v in patch.parameters():
                p = patch.point(u, v)
                if p is not None:
                    out.append((patch, u, v, placed.to_world(p)))
    return out


def _boundary_box(placed: PlacedBody) -> tuple[Vec3, ...] | None:
    """Enclose every valid point of the six face patches, including intermediate steps of _climb.

    On a planar Convex patch each coordinate is monotone in each parameter, even with rounding:
    each of u and v occurs once. Require all corners to be present. Each coordinate of to_world
    and to_local is also monotone in each input taken separately. Make a new interval box after
    each transform, evaluating its corners with the same operations as the actual search.
    """

    box = placed.exact_box
    if box is None or any(lo >= hi for lo, hi in zip(box.low, box.high)):
        return None
    faces = placed.body.pieces[0].patches()
    if len(faces) != 6:
        return None
    corners = []
    for face in faces:
        for u, v in product((0.0, 1.0), repeat=2):
            p = face.point(u, v)
            if p is None or not all(abs(x) <= MAX_BOX_SCALE_MM for x in p):
                return None
            corners.append(p)
    local = product(*((min(axis), max(axis)) for axis in zip(*corners)))
    world = [placed.to_world(p) for p in local]
    return tuple(product(*((min(axis), max(axis)) for axis in zip(*world))))


def _contact_ceiling(a: PlacedBody, b: PlacedBody) -> float:
    """Upper bound on both searches. Attaining it fixes the witness: neither search replaces a tie."""

    if a.exact_box is None or b.exact_box is None:
        return math.inf
    ceiling = -math.inf
    for src, dst in ((a, b), (b, a)):
        if "boundary_box" not in src.memo:
            src.memo["boundary_box"] = _boundary_box(src)
        corners = src.memo["boundary_box"]
        if corners is None:
            return math.inf
        # Convex.depth is the minimum over the six signed plane depths. Bound each independently.
        box = dst.exact_box
        assert box is not None
        axes = zip(*(dst.to_local(p) for p in corners))
        ceiling = max(ceiling, min(min(hi - min(axis), max(axis) - lo)
                                   for axis, lo, hi in zip(axes, box.low, box.high)))
    return ceiling


def _sampled_contact(a: PlacedBody, b: PlacedBody) -> Contact | None:
    """Two bodies in any placement: every sampled boundary point of each is tested inside the other, and the deepest
    candidates are refined on their boundary patch (pattern search) until the step is below 1e-9 of the patch."""

    best: Contact | None = None
    slack = a.body.allowance_mm + b.body.allowance_mm
    ceiling = _contact_ceiling(a, b)
    for src, dst in ((a, b), (b, a)):
        heap: list[tuple[float, int, Patch, float, float]] = []
        samples = (_box_depths(src, dst) if math.isfinite(ceiling) and dst.body.box is not None
                   else _sample_depths(src, dst, slack))
        for n, patch, u, v, d in samples:
            if d == -math.inf:
                continue
            item = (d, n, patch, u, v)
            if len(heap) < CANDIDATES:
                heapq.heappush(heap, item)
            elif d > heap[0][0]:
                heapq.heapreplace(heap, item)
        for _, _, patch, u, v in heap:
            def depth(uu: float, vv: float, patch=patch) -> float | None:
                p = patch.point(uu, vv)
                if p is None:
                    return None
                return dst.body.depth(dst.to_local(src.to_world(p)))

            uu, vv, d = _climb(depth, u, v, 1.0 / max(patch.grid), ceiling=ceiling)
            if best is None or d > best.depth:
                p = patch.point(uu, vv)
                point = src.to_world(p)  # type: ignore[arg-type]
                where_dst = _deepest_piece(dst, point)
                best = Contact(d, point, patch.where if src is a else where_dst, where_dst if src is a else patch.where)
                if d == ceiling:
                    return best
    return best


def _box_depths(src: PlacedBody, dst: PlacedBody):
    """Same sample order, near-box test and depths as _sample_depths for two exact rectangular boxes.

    Keep the order of the scalar operations of to_local (no matrix multiply or fused operations).
    Ordered sample indices matter for equal depths: the heap and the subsequent search keep ties.
    """

    import numpy as np

    box = dst.exact_box
    assert box is not None and dst.body.box is not None
    if "sample_xyz" not in src.memo:
        src.memo["sample_xyz"] = np.asarray([p for _, _, _, p in src.samples], dtype=np.float64).T.copy()
    lo, hi = dst.body.box
    grow = dst.box_margin()
    m, t = dst.rotation, dst.position_mm
    with np.errstate(under="ignore"):
        x, y, z = (axis - offset for axis, offset in zip(src.memo["sample_xyz"], t))
        near = np.ones(len(x), dtype=bool)
        depth = np.full(len(x), math.inf)
        for i in range(3):
            local = m[0][i] * x + m[1][i] * y + m[2][i] * z
            near &= (lo[i] - grow <= local) & (local <= hi[i] + grow)
            depth = np.minimum(depth, np.minimum(box.high[i] - local, local - box.low[i]))
    samples = src.samples
    for n, d in zip(np.flatnonzero(near).tolist(), depth[near].tolist()):
        patch, u, v, _ = samples[n]
        yield n, patch, u, v, d


def _sample_depths(src: PlacedBody, dst: PlacedBody, slack: float = 0.0):
    """``(n, patch, u, v, depth in dst)`` of each sample of ``src`` near ``dst``'s box: one point at a time, or measured
    together when ``dst`` has a facet solid (its depths are array operations over the facets)."""

    if not any(isinstance(piece, Facets) for piece in dst.body.pieces):
        for n, (patch, u, v, w) in enumerate(src.samples):
            local = dst.to_local(w)
            if dst.near_box(local, slack):
                yield n, patch, u, v, dst.body.depth(local)
        return
    near = [(n, patch, u, v, local) for n, (patch, u, v, w) in enumerate(src.samples) if dst.near_box(local := dst.to_local(w), slack)]
    for (n, patch, u, v, _local), d in zip(near, dst.body.depths([item[4] for item in near]), strict=True):
        yield n, patch, u, v, d


def _deepest_piece(placed: PlacedBody, world: Vec3) -> str:
    local = placed.to_local(world)
    pieces = sorted(placed.body.pieces, key=lambda p: -p.depth(local))
    if not pieces:
        return "body"
    piece = pieces[0]
    if isinstance(piece, Slab):
        return f"{piece.front.surface_id}-{piece.back.surface_id} {piece.medium}"
    if isinstance(piece, Convex):
        return {"MODEL_BODY": "body", UNIT_ENVELOPE: "envelope"}.get(piece.source, "design body")
    if isinstance(piece, Plate):
        return "stop plate"
    if isinstance(piece, Facets):
        return "facets"
    return piece.surface_id


def contact(a: PlacedBody, b: PlacedBody) -> Contact | None:
    """The deepest shared point of two placed bodies (``None`` when they are clearly apart: farther than the tolerance and
    the chord deviations of their tessellated facets)."""

    gap = math.sqrt(sum((p - q) ** 2 for p, q in zip(a.position_mm, b.position_mm)))
    if gap > a.body.radius + b.body.radius + TOLERANCE_MM + a.body.allowance_mm + b.body.allowance_mm:
        return None
    # Only skip the two boundary searches when both can be proved irrelevant. The independent
    # axial surface check in pair_issues still runs even if a surface lies outside its design body.
    first, second = a.exact_box, b.exact_box
    if first and second and _misses_box(first, b, second) and _misses_box(second, a, first):
        return None
    sign = _coaxial(a, b)
    if sign and a.body.rotational and b.body.rotational:
        return _coaxial_contact(a, b, sign)
    return _sampled_contact(a, b)


def _crossing_contact(a: PlacedBody, b: PlacedBody, found: Contact | None) -> tuple[Vec3, str, str] | None:
    """Where two touching bodies meet on a traced surface of each inside its clear aperture -- light would cross there
    from one body into the other with no air between them: ``(design-frame point, surface of a, surface of b)``, else
    ``None``. Checked at the deepest contact point and, for two bodies on one axis, at the axial points of their traced
    surfaces (a beam along the axis passes there)."""

    candidates = [] if found is None else [found.position]
    if a.axis_crossings and b.axis_crossings and _coaxial(a, b):
        for _, za in a.axis_crossings:
            pa = a.to_world((0.0, 0.0, za))
            for _, zb in b.axis_crossings:
                pb = b.to_world((0.0, 0.0, zb))
                if math.sqrt(sum((p - q) ** 2 for p, q in zip(pa, pb))) <= TOLERANCE_MM:
                    candidates.append(pa)
    for point in candidates:
        sa = a.body.traced_surface_at(a.to_local(point), TOLERANCE_MM)
        sb = b.body.traced_surface_at(b.to_local(point), TOLERANCE_MM)
        if sa is not None and sb is not None:
            return point, sa, sb
    return None


def pair_issues(a: PlacedBody, b: PlacedBody) -> list[SolidIssue]:
    found = contact(a, b)
    if found is None or found.depth <= TOLERANCE_MM:
        # not overlapping: is it a contact where light would cross from one body into the other?
        crossing = _crossing_contact(a, b, found if found is not None and found.depth >= -TOLERANCE_MM else None)
        if crossing is not None:
            point, sa, sb = crossing
            where = _rv(point)
            return [SolidIssue(
                "OPTICAL_BODIES_TOUCH", ERROR,
                f"{a.body.label} and {b.body.label} touch at ({', '.join(f'{v:g}' for v in _rv(where, 4))}) mm where light crosses "
                f"from one into the other ({a.body.label}: surface {sa}; {b.body.label}: surface {sb}) with no air gap: the trace "
                f"cannot pass two surfaces at one point. Merge them into one SURFACE_SEQUENCE with a shared (cemented) surface, "
                f"or separate them by more than {TOLERANCE_MM:g} mm", a.body.instance_id, a.body.member_id, surface_id=sa,
                other_instance_id=b.body.instance_id, other_member_id=b.body.member_id, other_surface_id=sb, position_mm=where,
                value_mm=0.0)]
    if found is None:
        return []
    # (tessellated facets lie within their chord deviation of the part's true surface: the parts' true shared depth lies
    # within the summed deviation of the facets' measured one; where that range reaches both sides of the tolerance the
    # check cannot tell an overlap from a contact or a clearance)
    allowance = a.body.allowance_mm + b.body.allowance_mm
    if found.depth < -(TOLERANCE_MM + allowance):
        return []
    position = _rv(found.position)
    at = ", ".join(f"{v:.12g}" for v in position)
    tessellated = " and ".join(body.label for body in (a.body, b.body) if body.allowance_mm > 0.0)
    if found.depth > TOLERANCE_MM + allowance:
        beyond = (f", more than the {_r(allowance, 6):g} mm the tessellated facets of {tessellated} may lie from the part's true surface"
                  if allowance > 0.0 else "")
        return [SolidIssue(
            "OPTICAL_BODIES_OVERLAP", ERROR,
            f"{a.body.label} and {b.body.label} overlap by {found.depth:.9g} mm at ({at}) mm "
            f"({a.body.label}: {found.where_a}; {b.body.label}: {found.where_b}){beyond}: two optical bodies cannot share volume",
            a.body.instance_id, a.body.member_id, other_instance_id=b.body.instance_id, other_member_id=b.body.member_id,
            position_mm=position, value_mm=_r(found.depth), limit_mm=_r(allowance) if allowance > 0.0 else None)]
    if allowance > 0.0:
        overlap_possible = found.depth + allowance > TOLERANCE_MM
        return [SolidIssue(
            UNDETERMINED_CONTACT, WARNING if overlap_possible else INFO,
            f"{a.body.label} and {b.body.label}: overlap, contact or clearance not determined at ({at}) mm -- "
            f"{_measured(found.depth)}, and the tessellated facets of {tessellated} may lie up to {_r(allowance, 6):g} mm "
            f"(max_chord_deviation_mm, summed) from the parts' true surfaces, so the parts share between "
            f"{_r(found.depth - allowance, 6):g} and {_r(found.depth + allowance, 6):g} mm (positive: overlap; negative: a gap)"
            + (": they may overlap, touch or be clear. State facets closer to the true surface (a smaller "
               "max_chord_deviation_mm), check the parts' true geometry, or separate them by more than the deviation"
               if overlap_possible else ": they do not overlap, but whether they touch or are clear is not determined"),
            a.body.instance_id, a.body.member_id, other_instance_id=b.body.instance_id, other_member_id=b.body.member_id,
            position_mm=position, value_mm=_r(found.depth), limit_mm=_r(allowance), reason=WITHIN_CHORD_DEVIATION)]
    return [SolidIssue(
        "OPTICAL_BODIES_TOUCH", INFO,
        f"{a.body.label} and {b.body.label} touch at ({at}) mm",
        a.body.instance_id, a.body.member_id, other_instance_id=b.body.instance_id, other_member_id=b.body.member_id,
        position_mm=position, value_mm=_r(found.depth))]


def _measured(depth: float) -> str:
    """The facets' measured shared depth in words (a gap when negative)."""

    if depth > TOLERANCE_MM:
        return f"their facets share {_r(depth, 6):g} mm"
    if depth < -TOLERANCE_MM:
        return f"their facets are {_r(-depth, 6):g} mm apart"
    return "their facets touch"


# ------------------------------------------------------------------------------------------------ envelopes


def intrusion_issues(instance_id: str, envelope: Any, position_mm: Vec3, quaternion_wxyz: tuple[float, float, float, float],
                     others: Sequence[PlacedBody]) -> list[SolidIssue]:
    """No optical body other than the unit's own members lies inside a compound unit's ``envelope`` (its whole-unit
    boundary, a design geometry in the unit frame): the same shared-volume measure as ``pair_issues`` (exact on one axis,
    sampled and refined otherwise); touching the envelope is allowed. Reported as ``OPTICAL_BODIES_OVERLAP`` on the
    intruding component with ``other_instance_id`` the unit and ``other_region`` ``UNIT_ENVELOPE``."""

    body = envelope_body(instance_id, envelope)
    if body is None:
        return []
    hull = PlacedBody(body, position_mm, quaternion_wxyz)
    issues = []
    for other in others:
        found = contact(other, hull)
        allowance = other.body.allowance_mm
        # (touching the envelope is allowed: an intrusion is determined when the true depth, within the facets' chord
        # deviation of the measured one, is beyond the tolerance -- or within it -- whatever the facets' error)
        if found is None or found.depth + allowance <= TOLERANCE_MM:
            continue
        position = _rv(found.position)
        if found.depth <= TOLERANCE_MM + allowance:
            issues.append(SolidIssue(
                UNDETERMINED_CONTACT, WARNING,
                f"whether {other.body.label} lies inside the envelope of compound unit {instance_id} is not determined at "
                f"({', '.join(f'{v:g}' for v in _rv(position, 4))}) mm -- its facets "
                + (f"reach {_r(found.depth, 6):g} mm into it" if found.depth > 0.0 else f"stay {_r(-found.depth, 6):g} mm outside it")
                + f", and may lie up to {_r(allowance, 6):g} mm (max_chord_deviation_mm) from the part's true surface, so the part "
                f"reaches between {_r(found.depth - allowance, 6):g} and {_r(found.depth + allowance, 6):g} mm into the envelope "
                f"(negative: outside it). State facets closer to the true surface, check the part's true geometry, or place "
                f"{other.body.instance_id} farther from the unit", other.body.instance_id, other.body.member_id,
                other_instance_id=instance_id, other_region=UNIT_ENVELOPE, position_mm=position, value_mm=_r(found.depth),
                limit_mm=_r(allowance), zone=ZONE_UNIT_ENVELOPE, reason=WITHIN_CHORD_DEVIATION))
            continue
        issues.append(SolidIssue(
            "OPTICAL_BODIES_OVERLAP", ERROR,
            f"{other.body.label} lies {found.depth:.9g} mm inside the envelope of compound unit {instance_id} at "
            f"({', '.join(f'{v:g}' for v in _rv(position, 4))}) mm ({other.body.label}: {found.where_a}): the envelope is the unit's "
            f"whole boundary and only its members may occupy it -- place {other.body.instance_id} outside the unit (before its entrance "
            f"or past its exit along its axis) or make it a member", other.body.instance_id, other.body.member_id,
            other_instance_id=instance_id, other_region=UNIT_ENVELOPE, position_mm=position, value_mm=_r(found.depth),
            limit_mm=_r(allowance) if allowance > 0.0 else None, zone=ZONE_UNIT_ENVELOPE))
    return issues


def envelope_issues(instance_id: str, envelope: Any, position_mm: Vec3, quaternion_wxyz: tuple[float, float, float, float],
                    members: Sequence[PlacedBody]) -> list[SolidIssue]:
    """Every member body of a compound unit lies inside the unit's ``envelope`` (a design geometry in the unit frame, the
    unit placed at ``position_mm`` / ``quaternion_wxyz``): the largest distance of a member's boundary outside it, found
    by sampling and refinement. A tessellated member whose measured distance lies within its chord deviation of the
    tolerance may or may not reach outside: ``OPTICAL_BODIES_CONTACT_UNDETERMINED`` (WARNING), as ``intrusion_issues``."""

    solid = design_solid(envelope)
    if solid is None:
        return []
    hull = Convex(solid, None, "DESIGN_GEOMETRY")
    hull_box = hull.rectangular_bounds()
    unit = PlacedBody(OpticalBody(instance_id, None, "COMPOUND", ()), position_mm, quaternion_wxyz)
    issues = []
    for member in members:
        if hull_box is not None and member.exact_box is not None and _inside_box(member.exact_box, unit, hull_box):
            continue
        worst: tuple[float, Vec3] | None = None
        # Reuse the exact pair-check grid. For a member visited here alone, retain it only for this check.
        samples = member.memo.get("samples")
        for patch, u, v, w in (_samples(member) if samples is None else samples):
            outside = -hull.depth(unit.to_local(w))
            if worst is None or outside > worst[0]:
                worst = (outside, w)
                best_patch, best_u, best_v = patch, u, v
        if worst is None:
            continue

        def out(uu: float, vv: float, patch=best_patch) -> float | None:  # noqa: B023 (bound at definition)
            p = patch.point(uu, vv)
            return None if p is None else -hull.depth(unit.to_local(member.to_world(p)))

        uu, vv, value = _climb(out, best_u, best_v, 1.0 / max(best_patch.grid))
        # (the member's true surface lies within its facets' chord deviation of the measured one: decided beyond it)
        allowance = member.body.allowance_mm
        if value + allowance <= TOLERANCE_MM:
            continue
        p = best_patch.point(uu, vv)
        position = _rv(member.to_world(p))  # type: ignore[arg-type]
        at = ", ".join(f"{c:g}" for c in _rv(position, 4))
        if value <= TOLERANCE_MM + allowance:
            issues.append(SolidIssue(
                UNDETERMINED_CONTACT, WARNING,
                f"whether member {member.body.member_id} reaches outside the envelope of {instance_id} is not determined at ({at}) mm "
                f"-- its facets " + (f"reach {_r(value, 6):g} mm outside it" if value > 0.0 else f"stay {_r(-value, 6):g} mm inside it")
                + f", and may lie up to {_r(allowance, 6):g} mm (max_chord_deviation_mm) from the part's true surface, so the part "
                f"reaches between {_r(value - allowance, 6):g} and {_r(value + allowance, 6):g} mm outside the envelope (negative: "
                "inside it). State facets closer to the true surface, check the part's true geometry, or keep the member farther "
                "inside the envelope", instance_id, member.body.member_id, other_region=UNIT_ENVELOPE, position_mm=position,
                value_mm=_r(value), limit_mm=_r(allowance), zone=ZONE_UNIT_ENVELOPE, reason=WITHIN_CHORD_DEVIATION))
            continue
        beyond = (f", more than the {_r(allowance, 6):g} mm its tessellated facets may lie from the part's true surface"
                  if allowance > 0.0 else "")
        issues.append(SolidIssue(
            "MEMBER_OUTSIDE_ENVELOPE", ERROR,
            f"member {member.body.member_id} reaches {_r(value, 4):g} mm outside the envelope of {instance_id} at ({at}) mm{beyond}",
            instance_id, member.body.member_id, position_mm=position, value_mm=_r(value),
            limit_mm=_r(allowance) if allowance > 0.0 else None, zone=ZONE_UNIT_ENVELOPE))
    return issues
