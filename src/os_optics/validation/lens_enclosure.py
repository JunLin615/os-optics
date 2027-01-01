"""A continuous, all-orders exposure enclosure for spherical singlets.

A beam sample can witness trapping but cannot rule it out. For coaxial biconvex and plano-convex lenses,
n times axial angular momentum is conserved on every flight, reflection and refraction: the surface
normal is in the meridional plane. Bound this invariant over every omitted branch's full launch ellipsoid
(or the hull of its scaled pupil offsets). Use it to prove that any uninterrupted run of total internal
reflections must leave the aperture after finitely many steps. No cutoff in reflected power or order.
The checks below are sufficient. A failed inequality means no certificate, not a trapped ray.

At a cap let x be transverse position, u the transverse part of the unit direction and v = x dot u.
Write J for the magnitude of x cross u inside the glass, a for the clear radius, R for the smallest
curvature radius, b = a/R, c = sqrt(1-b*b), D for the minimum axial gap. A chord returning to the
same cap needs cosine of incidence at most b (its length is at most 2a). Entry through a face and
the left-out initial reflections exclude that cosine. For arrival from the other cap with axial speed
z > 0 the cosine is at least c z + (D |u|^2/z - a |u|)/R_face. For |u| <= 0.8 use just c z - b |u|.
For larger |u| bound the sum of the two positive terms by AM-GM. On a sphere the cosine then has
the lower bound 2 sqrt(c D / R_face) |u| - b_face |u|. A plane cannot return to itself. Thus every
internal step connects opposite caps.

At total internal reflection |u| >= w = sin(critical angle - asin b) on both sides. In flight v
increases by at least d = D w². At reflection it drops by 2 cos(i) |x|²/R_face, at most
k(v) = 2 cos(critical) (v² + J²)/(R w²), evaluated before reflection. The function v - k(v) is
concave. Pick h = 1.5 d. On [-h,h+d] require k < d*0.75, and on [h+d,a] require v-k(v) >= h
(test both ends). Thus v after reflection advances by d/4 in the middle region and cannot leave
the outward region v >= h. A step ending with v <= -h must have arrived with v < -h/2. Along
its flight |x|² decreases by at least D h. Once v >= h it increases by at least 2 D h per flight.
The three regions are visited in order. Their lengths give the bound in _visits.

For a piece inside a lens, a block of total reflections ending with one partial reflection has at
most M visits. At each partial reflection at most one branch continues inside, of amplitude at most
r times its parent's. The internal visits therefore sum to at most M/(1-r), and the exits to
1/(1-r). Between separated singlets a first transmission goes forward (_Walk._forward_train).
Each forward sweep visits at most N lenses. The externally reflected branch and all exits after a
partial reflection can start new sweeps in either direction, with total amplitude at most
N (r + r/(1-r)) per sweep. Sum these sweeps geometrically where this is less than one.
"""

from __future__ import annotations

import math

import numpy as np

from .coating_use import left_out
from .resonance import EITHER, INDEX_TOL, NEGATIVE, POSITIVE, SQRT_TWO, _HALF_PI, _aperture_radius, _coefficients, _dot, _unit

# Direction split and progress bounds from the proof above.
_TRANSVERSE_SPLIT = 0.8
_AXIAL_AT_SPLIT = 0.6
_PROGRESS_FACTOR = 1.5
_KICK_LIMIT = 0.75
_PROJECTION_ROUNDOFF = 1e-13

# Leave a margin at the strict inequalities, relative to the aperture for lengths.
_PAD = 1e-7


def _norm(v) -> float:
    return math.sqrt(_dot(v, v))


def _visits(a: float, gap: float, radii: list[float], ratio: float, angular: float) -> int | None:
    """Maximum visits up to and including the next subcritical incidence (module proof)."""
    radius = min(radii)
    b = a / radius
    if not 0.0 < b < ratio < 1.0:
        return None
    c = math.sqrt(1.0 - b * b)
    critical_cos = math.sqrt(1.0 - ratio * ratio)
    if min(critical_cos, _AXIAL_AT_SPLIT * c - _TRANSVERSE_SPLIT * b) <= b + _PAD:
        return None
    for r in radii:
        if _TRANSVERSE_SPLIT * (2.0 * math.sqrt(c * gap / r) - a / r) <= a / r + _PAD:
            return None
    w = ratio * c - critical_cos * b - _PAD
    if w <= 0.0:
        return None
    d = gap * w * w
    h = _PROGRESS_FACTOR * d

    def kick(v):
        return 2.0 * critical_cos * (v * v + angular * angular) / (radius * w * w)

    if kick(h + d) + a * _PAD >= _KICK_LIMIT * d or (h + d <= a and a - kick(a) <= h + a * _PAD):
        return None
    return 3 + math.ceil(a * a / (gap * h)) + math.ceil(8 * h / d) + math.ceil(a * a / (2 * gap * h))


def _isolated(walk, axis, centre, depth, width):
    """Other optics cannot feed the lens again if each preserves a common projection and lies outside the lens there."""
    # A plain stop transmits straight through its opening. Neither it nor an
    # absorber can turn a departing ray back towards the glass.
    other = [walk.surfaces[i] for i in walk.met if i not in walk.faces
             and (walk.surfaces[i].interaction.kind not in ("absorber", "aperture_stop")
                  or walk.surfaces[i].interaction.diffractive is not None)]
    if not other:
        return True
    normal = other[0].normal
    along = axis - _dot(axis, normal) * normal
    if _norm(along) < _PAD:
        return False
    along = _unit(along)
    # Mirrors and splitters preserve the direction along a common projection, up to
    # twice their normal's projection at every reflection. If it starts at least
    # `speed`, each hop advances by half that speed times the minimum distance.
    # Bound the accumulated change over all such hops before leaving the array.
    speed, span, drift, step = 1.0, 0.0, 0.0, math.inf
    for j, s in enumerate(other):
        if s.geometry != "plane" or s.interaction.kind not in ("mirror", "beam_splitter") or s.interaction.diffractive is not None:
            return False
        drift = max(drift, 2 * abs(_dot(s.normal, along)) + _PAD)
        clear = _aperture_radius(s.aperture) + walk.cfg.aperture_edge_tol_mm
        reach = clear + depth + width
        gap = abs(_dot(s.origin - centre, along)) - reach
        if not _PAD < gap < math.inf:
            return False
        speed = min(speed, gap / (_norm(s.origin - centre) + reach))
        span = max(span, _norm(s.origin - centre) + reach)
        for t in other[:j]:
            step = min(step, _norm(s.origin - t.origin) - clear - _aperture_radius(t.aperture) - walk.cfg.aperture_edge_tol_mm)
    return step > _PAD and speed > _PAD and drift * (1 + 4 * span / (speed * step)) < 0.5 * speed


def _launch(walk, hits, inputs, open_lines, indices, centre, axis, glass, width, b, levels):
    """Upper bound on |x cross u| inside the glass by the triangle inequality applied at launch.

    Offsets and slopes are bounded before bringing the rays onto their starting surface. Translating
    the start along the ray does not change its angular momentum. Position on a clear aperture gives
    a second bound. A glass-side launch must exclude a near-tangent first chord.
    """
    missing = set(levels)
    angular = transverse = 0.0
    for hit in hits:
        i = indices.get(hit.surface_id)
        if i is None:
            continue
        side = POSITIVE if _dot(hit.direction, hit.normal) < 0 else NEGATIVE
        n1, n2 = walk.index[i] if side == POSITIVE else walk.index[i][::-1]
        if n1 is None or n2 is None:
            return None
        line = (hit.source_id, hit.spectral_index)
        level = levels.get(line, walk.cfg.negligible_power_fraction * inputs.get(line, 0.0))
        reflection, transmission = left_out(hit, walk.surfaces[i], side, n1, n2, level, line in open_lines)
        if reflection or transmission:
            missing.discard(line)
        glass_side = i in walk.faces and n1 == glass
        if not (reflection or transmission or glass_side):
            continue
        if i not in walk.faces:
            return None
        displacement, slope = walk.extent(hit, level)
        if not (slope < 1.0 - _PAD and math.isfinite(displacement)):
            return None
        p = np.asarray(hit.position) - centre
        direction = np.asarray(hit.direction)
        u = _norm(np.cross(direction, axis))
        upper = min(1.0, u + 2 * slope + _PAD)
        if glass_side:
            # A chief ray's weak reflected power cannot pay for a totally reflected
            # part of its own launch envelope. At a sphere the sine equals impact
            # parameter / radius, unchanged by advancing to the intersection.
            face = walk.surfaces[i]
            sine = _norm(np.cross(direction, hit.normal))
            if face.geometry == "sphere":
                sine += displacement * (1 + slope) / face.radius
            if min(upper + b, sine + 2 * slope) >= n2 / n1 - _PAD:
                return None
            if not (reflection or transmission):
                continue
            transverse = max(transverse, upper + (2 * b if walk.surfaces[i].geometry == "sphere" else 0.0))
        elif transmission:
            transverse = max(transverse, n1 / glass * upper + b)
        cross = abs(_dot(np.cross(p, direction), axis))
        error = _norm(np.cross(p, axis)) * slope + displacement * (u + slope)
        limit = min(width * upper, (cross + error) / (1.0 - slope - _PAD))
        angular = max(angular, n1 / glass * limit)
    return None if missing else (angular + _PAD * width, transverse)


def enclosure(walk, hits, inputs, open_lines, indices, levels) -> tuple[float | None, str]:
    """An amplitude bound per piece at any lens face, or the missing part of the proof."""
    bodies = list(walk.bodies.values())
    if any(len(pair) != 2 for pair in bodies) or (len(bodies) > 1 and not walk.forward):
        return None, "the faces do not form separated singlets with a proved forward transmission"
    first_index = next(i for i in bodies[0] if walk.surfaces[i].geometry != "plane")
    first = walk.surfaces[first_index]
    if first.geometry != "sphere":
        return None, "a curved face is not spherical"
    axis = np.array(_unit(first.cap_axis))
    centre = first.center
    outer, glass = walk.index[first_index]
    if outer is None or glass is None or not 0.0 < outer < glass - INDEX_TOL:
        return None, "the index contrast is unknown or does not enclose a denser body"
    radii = []
    width = depth = reflectance = 0.0
    gap = math.inf
    for pair in bodies:
        limits = []
        for i in pair:
            s = walk.surfaces[i]
            # Plane normals may point into the glass. Use the outward normal
            # for the axial gap, retaining the actual media for ray incidence.
            inward = s.geometry == "plane" and walk.index[i] == (glass, outer)
            if (s.geometry not in ("sphere", "plane") or s.interaction.diffractive is not None
                    or (not inward and walk.index[i] != (outer, glass)) or s.profile_edge is not None
                    or walk.library.uniaxial(s.medium_neg) is not None or walk.library.uniaxial(s.medium_pos) is not None):
                return None, "the spherical singlet construction does not enclose these surfaces or media"
            normal = s.normal if s.geometry == "plane" else s.cap_axis
            if inward:
                normal = -normal
            sign = 1 if _dot(normal, axis) > 0 else -1
            if not np.array_equal(normal, sign * first.cap_axis):
                return None, "the lens faces do not share an axis"
            if s.geometry == "sphere":
                raw = float(s.aperture_radius)
                if not math.isfinite(s.radius) or (abs(_dot(s.center, axis)) + s.radius) * _PROJECTION_ROUNDOFF >= _PAD * raw:
                    return None, "the surface coordinates are too large to establish an axial gap"
                vertex = s.center + sign * axis * s.radius
                radii.append(s.radius)
                if _norm(np.cross(s.center - centre, axis)) != 0.0 or raw >= s.radius:
                    return None, "the spherical centres or apertures do not share the enclosed axis"
            else:
                raw = _aperture_radius(s.aperture)
                vertex = s.origin
                if _norm(np.cross(vertex - centre, axis)) > _PAD * raw:
                    return None, "the plane aperture is off axis"
            if not 0 < raw < math.inf or not math.isfinite(_dot(vertex - centre, axis)):
                return None, "the aperture radius is unknown"
            if abs(raw - first.aperture_radius) > _PAD * raw:
                return None, "the caps have different clear apertures"
            width = first.aperture_radius * (1 + 3 * _PAD) + walk.cfg.aperture_edge_tol_mm
            limits.append((sign, _dot(vertex - centre, axis), s.radius if s.geometry == "sphere" else None))
            r, _ = _coefficients(s, EITHER, 0.0, _HALF_PI, walk.library, walk.wavelength_nm)
            reflectance = max(reflectance, r)
        if limits[0][0] == limits[1][0] or width >= min(radii):
            return None, "the caps do not face opposite ways"
        length = math.fsum(sign * z for sign, z, _ in limits)
        depth = max(depth, length)
        gap = min(gap, length - math.fsum(r - math.sqrt((r - width) * (r + width)) for _, _, r in limits if r))
    if gap <= _PAD * width:
        return None, "the caps have no positive axial separation"
    if not _isolated(walk, axis, first.center + axis * first.radius, depth, width):
        return None, "other optics can redirect an emerging branch back into the lens"
    r = reflectance + _PAD
    if r >= 1.0:
        return None, "the subcritical amplitude reflectance has no bound below one"
    launch = _launch(walk, hits, inputs, open_lines, indices, centre, axis, glass, width, width / min(radii), levels)
    if launch is None:
        return None, "the launch envelopes are missing or do not exclude grazing chords or other feeds"
    angular, transverse = launch
    visits = _visits(width, gap - _PAD * width, radii, outer / glass, angular)
    if visits is None:
        return None, "the aperture and angular momentum do not bound successive total reflections"
    # Every other visit can reach a given cap. Before the first possible total
    # reflection use the fact that each partial reflection adds at most 2b to
    # the transverse direction. Truncate this optional tightening at four visits.
    inside = ((visits + 1) // 2) / (1.0 - r)
    initial = inside
    b = width / min(radii)
    for k in range(4):
        if transverse + (2 * k + 1) * b >= outer / glass - _PAD:
            break
        initial = 1 + r * initial
    if len(bodies) == 1:
        return SQRT_TWO * (1 + initial), ""
    # On later sweeps the forward cone proves at least one partial incidence.
    inside = 1 + r * inside
    gain = len(bodies) * (r + r / (1 - r))
    if gain >= 1.0:
        return None, "the possible returns between singlets have no convergent series"
    return SQRT_TWO * (initial + (1 + inside) / ((1 - r) * (1 - gain))), ""
