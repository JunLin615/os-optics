"""Nominal or traced chief axis checks for straight openings in static accessory previews."""

from itertools import pairwise
from math import dist, hypot

from .kernel.geometry import PREVIEW_DIRECTION_TOL, PREVIEW_POSITION_TOL_MM, q_conj, rotate, sub


def _diameter(part, placement):
    if part["kind"] == "IRIS_DIAPHRAGM":
        # The setting of the bound Project stop, never the housing's maximum opening.
        minimum, maximum = part["aperture_range_mm"]
        setting = placement["opening_diameter_mm"]
        return setting if minimum <= setting <= maximum else None
    # Both the clamp and the tube carry the loaded tube. Its trial fit already intersects
    # the optical aperture, retaining rings and any inserts. An unknown insert stays unknown.
    clear = placement["fit"]["trial_clear_aperture_mm"]
    if not clear:
        return None
    if part["kind"] == "TUBE_CLAMP":
        return min(clear, part["clamp_inner_diameter_mm"])
    return min(clear, part["ring_opening_mm"], part["bore_diameter_mm"])


def _visit(beams, index, instance, traced):
    """Join one visit only, never different paths or separate return passes."""
    key, a, b, ends = beams[index]
    if len(ends) != 2 or instance not in ends:
        return ()
    if traced:
        # A thick optic has intermediate surface hits. Traverse every such segment, including
        # both exterior legs, so a deflection inside a tube cannot disappear in a chord.
        lo = hi = index
        while lo and beams[lo][3][0] == instance and beams[lo-1][0] == key and beams[lo-1][2] == beams[lo][1]:
            lo -= 1
        while (hi+1 < len(beams) and beams[hi][3][-1] == instance and beams[hi+1][0] == key
               and beams[hi+1][1] == beams[hi][2]):
            hi += 1
        return [beams[lo][1], *(beams[i][2] for i in range(lo, hi + 1))]
    before = index if ends[1] == instance else index - 1
    if 0 <= before < len(beams) - 1:
        left, start, p, incoming = beams[before]
        right, q, end, outgoing = beams[before + 1]
        if left == key == right and p == q and incoming[-1:] == outgoing[:1] == (instance,):
            return start, p, end
    return a, b


def _traverse(points, low, high):
    """Measure a complete passage across the part's local X slab, in either direction."""
    if points[0][0] > points[-1][0]:
        points.reverse()
    if points[0][0] >= low or points[-1][0] <= high:
        return None
    worst = tilt = 0.0
    for a, b in pairwise(points):
        dx, dy, dz = sub(b, a)
        if dx <= PREVIEW_POSITION_TOL_MM:
            return None
        if b[0] < low or a[0] > high:
            continue
        tilt = max(tilt, hypot(dy, dz) / dx)
        # Radial offset is convex on each straight segment. Include a bend inside the part.
        for x in (max(a[0], low), min(b[0], high)):
            t = (x - a[0]) / dx
            worst = max(worst, hypot(a[1] + t * dy, a[2] + t * dz))
    return worst, tilt


def opening_checks(beams, instance, part, placement, frame, *, traced=False):
    """Return evidence by layout segment. Missing evidence leaves the envelope warning in place."""
    kind = part["kind"]
    if kind == "MOUNT":
        if part.get("mount_kind") != "SELF_CENTERING":
            return {}
        _, y, z = part["self_centering"]["optic_axis_origin_mm"]
        centre = frame.apply((0.0, y, z))
        diameter = placement.get("verified_bore_mm")
    else:
        height = 0.0 if kind == "LENS_TUBE" else part["centre_height_mm"]
        centre = frame.apply((0.0, 0.0, height))
        reference = {"IRIS_DIAPHRAGM": "optic_mm", "TUBE_CLAMP": "clamp_center_mm", "LENS_TUBE": "tube_start_mm"}
        if (dist(centre, placement[reference[kind]]) > PREVIEW_POSITION_TOL_MM
                or dist(rotate(frame.rotation, (1.0, 0.0, 0.0)), placement["axis"]) > PREVIEW_DIRECTION_TOL):
            return {}
        diameter = _diameter(part, placement)
    if not diameter or diameter <= 0:
        return {}
    bounds = part["collision"]["bounds_mm"]
    low, high = bounds[0], bounds[3]
    inverse = q_conj(frame.rotation)
    checks = {}
    for index in range(len(beams)):
        visit = _visit(beams, index, instance, traced)
        if not visit:
            continue
        local = [rotate(inverse, sub(p, centre)) for p in visit]
        result = _traverse(local, low, high)
        if result is None:
            continue
        offset, tilt = result
        clearance = diameter / 2 - offset
        risk = None
        if clearance <= PREVIEW_POSITION_TOL_MM:
            risk = "BEAM_OPENING_MARGIN_EXHAUSTED"
        elif tilt > PREVIEW_DIRECTION_TOL:
            risk = "BEAM_AXIS_OBLIQUE"
        elif offset > PREVIEW_POSITION_TOL_MM:
            risk = "BEAM_AXIS_OFF_CENTER"
        checks[index] = dict(
            scope="RUN_CHIEF_AXIS_ONLY" if traced else "NOMINAL_AXIS_ONLY", instance=instance, segment=index,
            axial_interval_mm=[low, high], opening_diameter_mm=diameter,
            max_axis_offset_mm=offset, axis_clearance_mm=clearance, risk=risk,
        )
    return checks
