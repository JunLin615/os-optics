"""Nominal two-ring placement in the board frame. No fastening or travel claim."""

from __future__ import annotations

from dataclasses import dataclass, fields
from math import dist, hypot, isfinite

from .catalog import KBoard, KernelCatalog, KLaserClamp
from .resolve import _hole_xy

# Only for mapping world coordinates to the grid. Never enlarge the clamp range.
_ALIGNMENT_MM = 1e-6
_AXIS_TOLERANCE = 1e-12
_DEFAULT_SPACER_HEIGHT_MM = 25
_DEFAULT_SPACER_DIAMETER_MM = 16
_DEFAULT_RING_SPACING_MM = 117


@dataclass(frozen=True)
class _Span:
    start_mm: float
    end_mm: float
    diameter_mm: float
    grippable: bool


_SECTION_KEYS = frozenset(f.name for f in fields(_Span))


def _number(value):
    return type(value) in (int, float) and isfinite(value)


def _housing(sections, offset):
    if sections is None or sections == [] or sections == ():
        raise ValueError("HOUSING_REQUIRED")
    if not isinstance(sections, list):
        raise ValueError("INVALID_HOUSING")
    end = 0
    spans = []
    for row in sections:
        if not isinstance(row, dict) or row.keys() != _SECTION_KEYS:
            raise ValueError("INVALID_HOUSING")
        span = _Span(**row)
        if not (all(_number(v) for v in (span.start_mm, span.end_mm, span.diameter_mm))
                and type(span.grippable) is bool and span.start_mm == end < span.end_mm and span.diameter_mm > 0):
            raise ValueError("INVALID_HOUSING")
        spans.append(span)
        end = span.end_mm
    if not _number(offset) or not 0 <= offset <= end:
        raise ValueError("INVALID_HOUSING")
    return spans


def _grip_windows(clamp, spans, insertion_end):
    """At ring coordinate x, the full band s - x ± width/2 must fit a single land."""
    rear, front = clamp.ring_centres_x_mm
    w = clamp.ring_width_mm / 2
    low, high = clamp.clamp_diameter_range_mm
    lands = [p for p in spans if p.grippable]
    covered = False
    # Both lists of translated spans are sorted and non-overlapping.
    i = j = 0
    windows = []
    while i < len(lands) and j < len(lands):
        a, b = lands[i], lands[j]
        start = max(a.start_mm + rear, b.start_mm + front) + w
        stop = min(a.end_mm + rear, b.end_mm + front) - w
        if start <= stop:
            covered = True
            if all(low <= p.diameter_mm <= high for p in (a, b)):
                windows.append((start, stop, [a.diameter_mm, b.diameter_mm]))
        if a.end_mm + rear <= b.end_mm + front:
            i += 1
        else:
            j += 1
    if not windows:
        raise ValueError("DIAMETER_OUT_OF_RANGE" if covered else "INSUFFICIENT_GRIP")
    # Clip the allowed depth interval at the first shoulder too large to pass.
    obstructions = [p for p in spans if p.diameter_mm > clamp.ring_bore_diameter_mm]
    if obstructions:
        if insertion_end == "FRONT":
            limit = obstructions[0].start_mm + rear - w
            windows = [(a, min(b, limit), ds) for a, b, ds in windows if a <= limit]
        else:
            limit = obstructions[-1].end_mm + front + w
            windows = [(max(a, limit), b, ds) for a, b, ds in windows if b >= limit]
        if not windows:
            raise ValueError("INSERTION_BLOCKED")
    return windows


def _hole(pair, board):
    if (not isinstance(pair, (list, tuple)) or len(pair) != 2
            or not all(type(i) is int and 0 <= i < n for i, n in zip(pair, board.hole_count))):
        raise ValueError("NO_FREE_HOLE_PAIR")
    return tuple(pair)


def _on_board(board, clamp, base, axis):
    for coord, along, across, limit in zip(base, axis, (-axis[1], axis[0]), (board.size_x_mm, board.size_y_mm)):
        extent = (abs(along) * clamp.base_length_mm + abs(across) * clamp.base_width_mm) / 2
        if min(coord, limit - coord) < extent:
            return False
    return True


def _positions(board, clamp, front, axis, holes, occupied, windows, length):
    if isinstance(occupied, (str, bytes, dict)):
        raise ValueError("NO_FREE_HOLE_PAIR")
    try:
        busy = {_hole(pair, board) for pair in occupied}
    except TypeError as exc:
        raise ValueError("NO_FREE_HOLE_PAIR") from exc
    nx, ny = board.hole_count
    first, second = clamp.support_hole_x_mm
    stride = [(second - first) * d / board.pitch_mm for d in axis[:2]]
    if any(abs(v - round(v)) * board.pitch_mm > _ALIGNMENT_MM for v in stride):
        raise ValueError("NO_FREE_HOLE_PAIR")
    if holes is None:
        pairs = (((i, j), (i + round(stride[0]), j + round(stride[1]))) for i in range(nx) for j in range(ny))
    else:
        if not isinstance(holes, (list, tuple)) or len(holes) != 2:
            raise ValueError("NO_FREE_HOLE_PAIR")
        pairs = [tuple(_hole(pair, board) for pair in holes)]
    for a, b in pairs:
        if a in busy or b in busy or a == b or not (0 <= b[0] < nx and 0 <= b[1] < ny):
            continue
        anchor = _hole_xy(board, *a)
        base = [v - first * d for v, d in zip(anchor, axis)]
        if dist([v + second * d for v, d in zip(base, axis)], _hole_xy(board, *b)) > _ALIGNMENT_MM:
            continue
        depth = sum((p - c) * d for p, c, d in zip(front, base, axis))
        if dist([v + depth * d for v, d in zip(base, axis)], front[:2]) > _ALIGNMENT_MM:
            continue
        # Keep the optical origin fixed even at the grid alignment tolerance.
        base = [v - depth * d for v, d in zip(front[:2], axis)]
        for lo, hi, diameters in windows:
            if lo <= depth <= hi:
                yield abs(depth - length / 2), [list(a), list(b)], depth, diameters, base


def _support(clamp, height, diameter):
    radius = diameter / 2
    if height <= clamp.knob_drop_mm:
        raise ValueError("BOARD_INTERFERENCE")
    taps = clamp.support_hole_x_mm
    side = min(abs(clamp.knob_x_mm - x) for x in taps) - radius - clamp.knob_radius_mm
    if side <= 0 or diameter >= taps[1] - taps[0]:
        raise ValueError("SPACER_INTERFERENCE")
    if (diameter > clamp.base_width_mm or max(map(abs, taps)) + radius > clamp.base_length_mm / 2
            or diameter <= clamp.support_pilot_diameter_mm):
        raise ValueError("INVALID_SUPPORT")
    gap = min(hypot(x - y, clamp.ring_hole_offset_y_mm) for x in taps for y in clamp.ring_station_x_mm)
    return side, gap - radius - clamp.lower_entry_diameter_mm / 2


def grid_offsets(board, clamp, origin, axis, request, radius, *, holes=None):
    """Suggest rigid XY offsets to each reachable foot pair at the current source pose.

    Project onto each allowed axial grip interval. Sample the nearest point and
    centre as well as its ends. The ordinary clamp solver still checks every fit.
    """
    if abs(axis[2]) > _AXIS_TOLERANCE or abs(hypot(*axis[:2]) - 1) > _AXIS_TOLERANCE:
        raise ValueError("HORIZONTAL_UNIT_AXIS_REQUIRED")
    first, second = clamp.support_hole_x_mm
    stride = [(second - first) * v / board.pitch_mm for v in axis[:2]]
    if any(abs(v - round(v)) * board.pitch_mm > _ALIGNMENT_MM for v in stride):
        return
    if holes is not None:
        if not isinstance(holes, list) or len(holes) != 2:
            raise ValueError("NO_FREE_HOLE_PAIR")
        holes = [_hole(ij, board) for ij in holes]
    offset = request.get("emission_depth_mm", 0)
    spans = _housing(request["sections"], offset)
    windows = _grip_windows(clamp, spans, request.get("insertion_end", "FRONT"))
    nx, ny = board.hole_count
    for i in range(nx):
        for j in range(ny):
            second_grid = i + round(stride[0]), j + round(stride[1])
            if not (0 <= second_grid[0] < nx and 0 <= second_grid[1] < ny):
                continue
            if holes is not None and holes != [(i, j), second_grid]:
                continue
            delta = [v - origin[k] - (first + offset) * axis[k] for k, v in enumerate(_hole_xy(board, i, j))]
            projected = -sum(v * axis[k] for k, v in enumerate(delta))
            for lo, hi, _ in windows:
                for depth in (min(hi, max(lo, projected)), (lo + hi) / 2, lo, hi):
                    shift = tuple(v + depth * axis[k] for k, v in enumerate(delta))
                    if hypot(*shift) <= radius + _ALIGNMENT_MM:
                        yield shift, ((i, j), second_grid)


def place_laser_clamp(catalog: KernelCatalog, *, clamp_sku, board_sku, origin_mm, axis,
                      sections=None, emission_depth_mm=0, spacer_height_mm=_DEFAULT_SPACER_HEIGHT_MM,
                      spacer_diameter_mm=_DEFAULT_SPACER_DIAMETER_MM, holes=None, occupied=(),
                      insertion_end="FRONT", tilt_deg=0, ring_spacing_mm=_DEFAULT_RING_SPACING_MM) -> dict:
    """Fit a stepped housing about a fixed optical ray, then reserve an ordered pair of board holes."""
    spans = _housing(sections, emission_depth_mm)
    if not isinstance(clamp_sku, str) or not isinstance(board_sku, str):
        raise ValueError("INVALID_SUPPORT")
    holder, board = catalog.member(clamp_sku), catalog.member(board_sku)
    if not isinstance(holder, KLaserClamp):
        raise ValueError("UNSUPPORTED_POSE")
    if not isinstance(board, KBoard):
        raise ValueError("INVALID_SUPPORT")
    c = holder.laser_clamp
    if not all(isinstance(v, (tuple, list)) and len(v) == 3 and all(map(_number, v)) for v in (origin_mm, axis)):
        raise ValueError("HORIZONTAL_UNIT_AXIS_REQUIRED")
    if abs(axis[2]) > _AXIS_TOLERANCE or abs(hypot(*axis) - 1) > _AXIS_TOLERANCE:
        raise ValueError("HORIZONTAL_UNIT_AXIS_REQUIRED")
    if not (_number(tilt_deg) and tilt_deg == 0 and _number(ring_spacing_mm) and ring_spacing_mm == c.ring_spacing_mm):
        raise ValueError("UNSUPPORTED_POSE")
    if insertion_end not in ("FRONT", "REAR"):
        raise ValueError("UNSUPPORTED_POSE")
    norm = hypot(*axis[:2])
    axis = [axis[0] / norm, axis[1] / norm, 0.0]
    windows = _grip_windows(c, spans, insertion_end)
    if not (_number(spacer_diameter_mm) and spacer_diameter_mm > 0 and _number(spacer_height_mm)
            and spacer_height_mm >= 0 and board.thread == c.support_thread):
        raise ValueError("INVALID_SUPPORT")
    base_z = origin_mm[2] - c.ring_axis_height_mm
    if abs(base_z - spacer_height_mm) > _ALIGNMENT_MM:
        raise ValueError("HEIGHT_MISMATCH")
    side, gap = _support(c, base_z, spacer_diameter_mm)
    front = [v + emission_depth_mm * d for v, d in zip(origin_mm, axis)]
    length = spans[-1].end_mm
    options = _positions(board, c, front, axis, holes, occupied, windows, length)
    rejection = "NO_FREE_HOLE_PAIR"
    for _, pair, depth, diameters, base in sorted(options):
        if not _on_board(board, c, base, axis):
            if rejection == "NO_FREE_HOLE_PAIR":
                rejection = "BOARD_INTERFERENCE"
            continue
        # Check the final pose independently of the insertion sweep. The
        # rear end plate projects beyond the ring and is part of the stack.
        half = c.base_length_mm / 2
        if any(span.diameter_mm / 2 > c.ring_axis_height_mm - c.base_stack_height_mm
               and depth - span.end_mm < half
               and depth - span.start_mm > -half - c.end_plate_thickness_mm for span in spans):
            rejection = "HOUSING_INTERFERENCE"
            continue
        bands = [[depth - x - c.ring_width_mm / 2, depth - x + c.ring_width_mm / 2] for x in c.ring_centres_x_mm]
        start, end = (0, bands[0][1]) if insertion_end == "FRONT" else (bands[1][0], length)
        swept = max(p.diameter_mm for p in spans if p.start_mm < end and p.end_mm > start)
        clearance = (c.ring_bore_diameter_mm - swept) / 2
        if clearance < 0:
            rejection = "INSERTION_BLOCKED"
            continue
        centres = [[base[0] + axis[0] * x, base[1] + axis[1] * x, origin_mm[2]] for x in c.ring_centres_x_mm]
        contacts = []
        for (x, y, z), diameter in zip(centres, diameters):
            radius = diameter / 2
            for lateral, up in c.contact_directions_yz:
                contacts.append([x - axis[1] * lateral * radius, y + axis[0] * lateral * radius, z + up * radius])
        warnings = ["COAXIAL_ASSEMBLY_ASSUMPTION", "TIP_TRAVEL_UNVERIFIED", "FASTENING_UNVERIFIED",
                    "TOOL_CLEARANCE_UNVERIFIED"]
        if clearance == 0:
            warnings.append("ZERO_INSERTION_CLEARANCE")
        if gap <= 0:
            warnings.append("SPACER_OVERLAPS_OPENING")
        return dict(clamp_sku=clamp_sku, board_sku=board_sku, origin_mm=list(origin_mm), axis=list(axis),
                    sections=[dict(row) for row in sections], emission_depth_mm=emission_depth_mm,
                    spacer_height_mm=spacer_height_mm, spacer_diameter_mm=spacer_diameter_mm,
                    insertion_end=insertion_end, depth_mm=depth, base_origin_mm=[*base, base_z],
                    holes=pair, ring_centres_mm=centres, ring_diameters_mm=diameters, contacts_mm=contacts,
                    grip_bands_mm=bands, tip_retraction_mm=[d / 2 - c.tip_plane_radius_mm for d in diameters],
                    insertion_clearance_mm=clearance, board_clearance_mm=base_z - c.knob_drop_mm,
                    spacer_clearance_mm=side, opening_clearance_mm=gap, warnings=warnings)
    raise ValueError(rejection)
