"""Nominal stage placement and payload envelope checks in the board frame."""

from __future__ import annotations

from dataclasses import dataclass
from math import dist, isfinite

from ..mechanical.model import QUARTER_TURN_DEG
from .catalog import KBoard, KernelCatalog, KTranslationStage
from .geometry import cross
from .resolve import _hole_xy

_Vector = tuple[float, float, float]
_Box = tuple[_Vector, _Vector]
_ZERO = (0.0, 0.0, 0.0)
_UNIT = {"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}
_NORMALS = {sign + axis: tuple(s * v for v in direction)
            for sign, s in (("+", 1), ("-", -1)) for axis, direction in _UNIT.items()}
_PAYLOAD = "VIRTUAL_PLATE_50X50X8"
_PAYLOAD_HALF_WIDTH_MM = 25.0
_PAYLOAD_THICKNESS_MM = 8.0
# Centres of the four Ø6.6 mm through-holes in the plate's UV plane.
_PAYLOAD_HOLES = {(u, v) for u in (-12.5, 12.5) for v in (-12.5, 12.5)}
_ALIGNMENT_MM = 1e-6  # Hole pattern matching only.
STAGE_YAWS_DEG = tuple(turn * QUARTER_TURN_DEG for turn in range(4))
_REQUEST_FIELDS = {
    "stage_sku", "board_sku", "holes", "payload", "yaw_deg", "occupied", "control", "required_axes",
    "required_normal", "require_lock", "counterbore_side", "use_auxiliary", "positions_mm",
    "start_positions_mm", "reference_from_min_mm", "order", "obstacles",
}


@dataclass(frozen=True)
class StagePayload:
    """Geometry supplied by the planner, never taken from request fields.

    Datum at the stage-facing centre, U along the stage X axis, V = normal × U.
    Bounds are relative to the datum and include any outward rounding in the profile.
    """

    sku: str
    thickness_mm: float
    holes_uv_mm: tuple[tuple[float, float], ...]
    bounds: _Box | None


_HALF = _PAYLOAD_HALF_WIDTH_MM
VIRTUAL_PLATE = StagePayload(_PAYLOAD, _PAYLOAD_THICKNESS_MM, tuple(sorted(_PAYLOAD_HOLES)),
                             ((-_HALF, -_HALF, 0), (_HALF, _HALF, _PAYLOAD_THICKNESS_MM)))
EMPTY_STAGE = StagePayload("EMPTY", 0.0, (), None)


def stage_taps(per_hole, uniform_uv, uniform_thread):
    """Ordered (UV, thread) pairs for the stage output. A lift has individually designated taps."""
    if per_hole is not None:
        return tuple((tuple(t["uv_mm"]), t["thread"]) if isinstance(t, dict)
                     else (t.uv_mm, t.thread) for t in per_hole)
    return tuple((tuple(uv), uniform_thread) for uv in uniform_uv or ())


def stage_m6_indices(taps, holes):
    """Require four distinct matching receiver holes. An M4 on a mixed face cannot take an M6 screw."""
    indices = []
    for hole in holes:
        at = [i for i, (point, _) in enumerate(taps) if dist(hole, point) <= _ALIGNMENT_MM]
        if len(at) != 1 or at[0] in indices:
            raise ValueError("STAGE_HOLE_MISMATCH")
        if taps[at[0]][1] not in ("M6", "M6-6H"):
            raise ValueError("STAGE_THREAD_MISMATCH")
        indices.append(at[0])
    return indices


def _number(value):
    return type(value) is int or (type(value) is float and isfinite(value))


def _rotate(vector: _Vector, yaw: int) -> _Vector:
    x, y, z = vector
    return ((x, y, z), (-y, x, z), (-x, -y, z), (y, -x, z))[yaw // QUARTER_TURN_DEG]


def _add(a: _Vector, b: _Vector) -> _Vector:
    return a[0] + b[0], a[1] + b[1], a[2] + b[2]


def _shift(point: _Vector, direction: _Vector, amount: float) -> _Vector:
    return tuple(p + d * amount for p, d in zip(point, direction))


def _hole_indices(value, board: KBoard) -> set[tuple[int, int]]:
    if type(value) is not list:
        raise ValueError("INVALID_HOLES")
    nx, ny = board.hole_count
    indices = []
    for pair in value:
        if (type(pair) is not list or len(pair) != 2 or not all(type(i) is int for i in pair)
                or not (0 <= pair[0] < nx and 0 <= pair[1] < ny)):
            raise ValueError("INVALID_HOLES")
        indices.append((pair[0], pair[1]))
    unique = set(indices)
    if len(unique) != len(indices):
        raise ValueError("INVALID_HOLES")
    return unique


def _axis_values(value, axes: tuple[str, ...]) -> dict[str, float]:
    if type(value) is not dict or any(type(k) is not str or k not in axes or not _number(v) for k, v in value.items()):
        raise ValueError("INVALID_REQUEST")
    return {axis: value[axis] for axis in axes if axis in value}


def _remaining(start, positions, references, travel):
    if any(not 0 <= h <= travel for h in references.values()):
        raise ValueError("INVALID_REQUEST")
    endpoints = [*start.items(), *positions.items()]
    if any(abs(q) > travel or (axis in references and not -references[axis] <= q <= travel - references[axis])
           for axis, q in endpoints):
        raise ValueError("TRAVEL_EXCEEDED")
    # A single stroke must contain both endpoints even with an unknown datum.
    if any(abs(positions[a] - start[a]) > travel for a in positions if a not in references):
        raise ValueError("TRAVEL_EXCEEDED")
    if any(q and axis not in references for axis, q in endpoints):
        raise ValueError("UNKNOWN_REFERENCE")
    return {axis: [-references[axis] - q, travel - references[axis] - q] if axis in references else None
            for axis, q in positions.items()}


def _obstacle_boxes(value) -> list[_Box]:
    if type(value) is not list:
        raise ValueError("INVALID_REQUEST")
    boxes = []
    for row in value:
        if type(row) is not dict or row.keys() != {"min_mm", "max_mm"}:
            raise ValueError("INVALID_REQUEST")
        lo, hi = row["min_mm"], row["max_mm"]
        if (any(type(p) is not list or len(p) != 3 or not all(map(_number, p)) for p in (lo, hi))
                or any(a >= b for a, b in zip(lo, hi))):
            raise ValueError("INVALID_REQUEST")
        boxes.append((tuple(lo), tuple(hi)))
    return boxes


def payload_box(center, normal, yaw, bounds) -> _Box:
    """Cardinal stage and plate axes make the transformed opposite corners sufficient."""
    u = _rotate(_UNIT["X"], yaw)
    v = cross(normal, u)
    a, b = (_shift(_shift(_shift(center, u, x), v, y), normal, z) for x, y, z in bounds)
    return tuple(map(min, a, b)), tuple(map(max, a, b))


class StageObstacle(ValueError):
    """Keep the first blocking input index without adding user-supplied labels to the kernel."""

    def __init__(self, reason: str, index: int):
        super().__init__(reason)
        self.index = index


def _first_overlap(box: _Box, obstacles: list[_Box]) -> int | None:
    lo, hi = box
    return next((i for i, (other_lo, other_hi) in enumerate(obstacles)
                 if all(a < d and c < b for a, b, c, d in zip(lo, hi, other_lo, other_hi))), None)


def _sweep_box(start: _Box, end: _Box) -> _Box:
    # With one world-aligned translation, the hull of the endpoint boxes is the exact swept envelope.
    return tuple(map(min, start[0], end[0])), tuple(map(max, start[1], end[1]))


def _motion_path(start, target, order, directions):
    """Cumulative body offsets at each waypoint, in physical layer order."""
    positions = start.copy()
    path = []
    for move in (None, *order):
        if move is not None:
            positions[move] = target[move]
        offset = _ZERO
        bodies = {"base": offset}
        for key, direction in directions.items():
            offset = _shift(offset, direction, positions[key])
            bodies[key] = offset
        path.append(bodies)
    return path


def _outside_board(box, board):
    lo, hi = box
    return lo[0] < 0 or lo[1] < 0 or hi[0] > board.size_x_mm or hi[1] > board.size_y_mm


def _check_payload(board, centers, normal, obstacles, yaw, bounds):
    boxes = [payload_box(center, normal, yaw, bounds) for center in centers]
    start, target = boxes[0], boxes[-1]
    # Distinct cardinal guides make each world coordinate monotone over the move.
    if _outside_board(start, board) or _outside_board(target, board):
        raise ValueError("BOARD_EDGE")
    for box in (start, target):
        if (index := _first_overlap(box, obstacles)) is not None:
            raise StageObstacle("PAYLOAD_COLLISION", index)
    for a, b in zip(boxes, boxes[1:]):
        if (index := _first_overlap(_sweep_box(a, b), obstacles)) is not None:
            raise StageObstacle("PATH_COLLISION", index)


# T25 preview dimensions only. The embedded collision envelope is checked separately.
_BASE_HEIGHT_MM = 8
_BASE_BOX_MM = ((-33, -33, 0), (33, 33, _BASE_HEIGHT_MM))
_UPRIGHT_BELOW_OUTPUT_MM = 38
_UPRIGHT_ABOVE_OUTPUT_MM = 32.5
_UPRIGHT_BACK_MM = 43
_UPRIGHT_FRONT_MM = 14
_RAIL_HALF_SIZE_MM = (29, 22)  # along and across the guide
_RAIL_HEIGHT_MM = 4
_VERTICAL_RAIL_FRONT_MM = 10
_MICROMETER_SPAN_MM = (25, 48)  # near and far distances along the guide
_VERTICAL_MICROMETER_BACK_MM = 16
_SLIDE_HALF_WIDTH_MM = 31
_OUTPUT_THICKNESS_MM = 9


def _preview_envelopes(stage):
    """Yield each preview box in CAD coordinates and the body that carries it."""
    x, y, z = stage.output_origin_mm
    half_u, half_v = (span / 2 for span in stage.output_size_mm)
    if stage.guide_axes == ("Z",):
        # Contact-face previews only. Body and guide clearance require engineering geometry.
        extent = max(abs(value) for uv in stage.base_holes_uv_mm for value in uv)
        half_base = extent + stage.base_bore_diameter_mm
        yield "base", "base", ((-half_base, -half_base, 0), (half_base, half_base, 1))
        yield "slide.Z", "Z", ((x - half_u, y - half_v, z - 1), (x + half_u, y + half_v, z))
        return
    yield "base", "base", _BASE_BOX_MM
    vertical = stage.output_normal == "+Y"
    top = z - _UPRIGHT_BELOW_OUTPUT_MM if vertical else z
    horizontal_count = sum(guide != "Z" for guide in stage.guide_axes)
    step = (top - _BASE_HEIGHT_MM) / horizontal_count
    along, across = _RAIL_HALF_SIZE_MM
    near, far = _MICROMETER_SPAN_MM
    parent = "base"
    for i, (key, guide) in enumerate(zip(stage.axis_keys, stage.guide_axes)):
        d = _BASE_HEIGHT_MM + i * step
        if guide == "Z":
            yield "upright", parent, ((x - half_u, y - _UPRIGHT_BACK_MM, top),
                                      (x + half_u, y - _UPRIGHT_FRONT_MM, z + _UPRIGHT_ABOVE_OUTPUT_MM))
            rail = ((x - across, y - _UPRIGHT_FRONT_MM, z - along),
                    (x + across, y - _VERTICAL_RAIL_FRONT_MM, z + along))
            micrometer = ((x - 5, y - _VERTICAL_MICROMETER_BACK_MM, z + near), (x + 5, y - 6, z + far))
        elif guide == "X":
            rail = ((-along, -across, d), (along, across, d + _RAIL_HEIGHT_MM))
            micrometer = ((-far, -5, d - 2), (-near, 5, d + 8))
        else:
            rail = ((-across, -along, d), (across, along, d + _RAIL_HEIGHT_MM))
            micrometer = ((-5, -far, d - 2), (5, -near, d + 8))
        yield f"rail.{key}", parent, rail
        yield f"micrometer.{key}", parent, micrometer

        if key != stage.axis_keys[-1]:
            slide = ((-_SLIDE_HALF_WIDTH_MM, -_SLIDE_HALF_WIDTH_MM, d + _RAIL_HEIGHT_MM),
                     (_SLIDE_HALF_WIDTH_MM, _SLIDE_HALF_WIDTH_MM, d + step))
        elif vertical:
            slide = ((x - half_u, y - _OUTPUT_THICKNESS_MM, z - half_v), (x + half_u, y, z + half_v))
        else:
            slide = ((x - half_u, y - half_v, z - _OUTPUT_THICKNESS_MM), (x + half_u, y + half_v, z))
        yield f"slide.{key}", key, slide
        parent = key


def _preview_risks(stage, board, base, yaw, path, obstacles):
    risks = set()
    for part_id, body, (lo, hi) in _preview_envelopes(stage):
        # Cardinal yaw preserves axis alignment. Two opposite corners determine the rotated box.
        a, b = _rotate(lo, yaw), _rotate(hi, yaw)
        local_lo, local_hi = tuple(map(min, a, b)), tuple(map(max, a, b))
        origins = [_add(base, pose[body]) for pose in path]
        boxes = [(_add(origin, local_lo), _add(origin, local_hi)) for origin in origins]
        for left, right in zip(boxes, boxes[1:]):
            swept = _sweep_box(left, right)
            if _first_overlap(swept, obstacles) is not None:
                risks.add(f"OBSTACLE:{part_id}")
            if _outside_board(swept, board) or swept[0][2] < 0:
                risks.add(f"BOARD:{part_id}")
    return sorted(risks)


def _screen_stage(bounds, base, yaw, path, board, obstacles):
    """Conservatively cover each stage layer without assuming body names or a travel datum.

    The reference envelope contains every layer. Translate that entire box by each
    layer's offsets. Between waypoints only one linear drive moves. A refusal
    means the envelopes overlap, which can overestimate actual contact.
    """
    a, b = _rotate(bounds[:3], yaw), _rotate(bounds[3:], yaw)
    low, high = _add(base, tuple(map(min, a, b))), _add(base, tuple(map(max, a, b)))
    for start, end in zip(path, path[1:]):
        for key, offset in start.items():
            box = _sweep_box((_add(low, offset), _add(high, offset)),
                             (_add(low, end[key]), _add(high, end[key])))
            if _outside_board(box, board):
                raise ValueError("STAGE_ENVELOPE_BOARD_EDGE")
            if (index := _first_overlap(box, obstacles)) is not None:
                raise StageObstacle("STAGE_ENVELOPE_OBSTACLE", index)


def place_translation_stage(catalog: KernelCatalog, /, **req) -> dict:
    """Legacy virtual-plate entry point. JSON cannot inject a different payload definition."""
    return place_stage_payload(catalog, VIRTUAL_PLATE, **req)


def place_stage_payload(catalog: KernelCatalog, load: StagePayload, /, **req) -> dict:
    """Place one stage and move its payload by an ordered list of axis moves.

    Check the plate's exterior box and the embedded stage envelope, when supplied.
    The legacy illustrative bodies still provide advisory risks.
    """
    stage_sku, board_sku = req.get("stage_sku"), req.get("board_sku")
    yaw = req.get("yaw_deg", 0)
    control = req.get("control", "MANUAL")
    required_axes = req.get("required_axes", [])
    required_normal = req.get("required_normal")
    require_lock = req.get("require_lock", False)
    counterbore_side = req.get("counterbore_side", "TOP")
    use_auxiliary = req.get("use_auxiliary", False)
    if (req.keys() - _REQUEST_FIELDS or any(type(s) is not str for s in (stage_sku, board_sku, control, counterbore_side))
            or not _number(yaw) or yaw not in STAGE_YAWS_DEG
            or type(required_axes) is not list or any(type(a) is not str or a not in _UNIT for a in required_axes)
            or (required_normal is not None and (type(required_normal) is not str or required_normal not in _NORMALS))
            or type(require_lock) is not bool or type(use_auxiliary) is not bool):
        raise ValueError("INVALID_REQUEST")
    yaw = int(yaw)

    payload = req.get("payload")
    if type(payload) is not str or payload != load.sku:
        raise ValueError("INVALID_PAYLOAD")

    obstacles = _obstacle_boxes(req.get("obstacles", []))

    member, board = catalog.member(stage_sku), catalog.member(board_sku)
    if not isinstance(member, KTranslationStage):
        raise ValueError("UNKNOWN_STAGE")
    if not isinstance(board, KBoard):
        raise ValueError("UNKNOWN_BOARD")
    stage = member.translation_stage
    holes = sorted(_hole_indices(req.get("holes"), board))
    if len(holes) != 4:
        raise ValueError("INVALID_HOLES")
    occupied = _hole_indices(req.get("occupied", []), board)
    centers = sorted(_hole_xy(board, *hole) for hole in holes)
    base = (sum(x / 4 for x, _ in centers), sum(y / 4 for _, y in centers), 0.0)
    pattern = sorted(_add(base, _rotate((u, -v, 0), yaw))[:2] for u, v in stage.base_holes_uv_mm)
    if board.thread != stage.base_fastener or any(dist(a, b) > _ALIGNMENT_MM for a, b in zip(centers, pattern)):
        raise ValueError("BASE_PATTERN_MISMATCH")
    if occupied.intersection(holes):
        raise ValueError("HOLE_OCCUPIED")
    if any(min(x, y, board.size_x_mm - x, board.size_y_mm - y) < 3.0 for x, y in centers):
        raise ValueError("BOARD_EDGE")

    axes = stage.axis_keys
    positions = dict.fromkeys(axes, 0) | _axis_values(req.get("positions_mm", {}), axes)
    start = dict.fromkeys(axes, 0) | _axis_values(req.get("start_positions_mm", {}), axes)
    references = _axis_values(req.get("reference_from_min_mm", {}), axes)
    order = req.get("order", list(axes))
    if (type(order) is not list or not all(type(a) is str for a in order)
            or sorted(order) != sorted(axes)):
        raise ValueError("INVALID_REQUEST")
    directions = {axis: _rotate(_UNIT[guide], yaw) for axis, guide in zip(axes, stage.guide_axes)}
    covered = {tuple(map(abs, direction)) for direction in directions.values()}
    normal_b = _NORMALS[stage.output_normal]
    normal = _rotate(normal_b, yaw)
    if control != stage.control:
        raise ValueError("CONTROL_MISMATCH")
    if any(_UNIT[axis] not in covered for axis in required_axes):
        raise ValueError("AXIS_MISMATCH")
    if required_normal is not None and normal != _NORMALS[required_normal]:
        raise ValueError("FACE_MISMATCH")
    if require_lock:
        raise ValueError("LOCK_UNVERIFIED")
    if counterbore_side != "TOP":
        raise ValueError("COUNTERBORE_ORIENTATION")
    if use_auxiliary:
        raise ValueError("AUXILIARY_UNVERIFIED")

    remaining = _remaining(start, positions, references, stage.total_travel_mm)
    path = _motion_path(start, positions, order, directions)
    reference = _add(base, _rotate(stage.output_origin_mm, yaw))
    centers = [_add(reference, pose[axes[-1]]) for pose in path]
    output = centers[-1]
    if load.bounds is not None:
        _check_payload(board, centers, normal, obstacles, yaw, load.bounds)
    if member.collision is not None:
        _screen_stage(member.collision.bounds_mm, base, yaw, path, board, obstacles)
    risks = _preview_risks(stage, board, base, yaw, path, obstacles)
    body_offsets = {key: list(value) for key, value in path[-1].items()}

    u_direction = _rotate(_UNIT["X"], yaw)
    # In B, V = N × U and U is +X for both output face orientations.
    v_direction = _rotate((0, normal_b[2], -normal_b[1]), yaw)
    anchor = _shift(output, normal, load.thickness_mm)
    taps, payload_holes = [], []
    threaded = stage_taps(stage.output_taps, stage.output_taps_uv_mm, stage.output_thread)
    try:
        stage_m6_indices(threaded, load.holes_uv_mm)
    except ValueError as exc:
        if load is VIRTUAL_PLATE:
            raise ValueError("PAYLOAD_PATTERN_MISMATCH") from exc
        raise
    for (u, v), _ in threaded:
        tap = _shift(_shift(output, u_direction, u), v_direction, v)
        taps.append(list(tap))
    for u, v in load.holes_uv_mm:
        hole = _shift(_shift(output, u_direction, u), v_direction, v)
        payload_holes.append(list(_shift(hole, normal, load.thickness_mm)))

    warnings = ["FULL_BODY_INTERFERENCE_UNVERIFIED", "FASTENERS_UNVERIFIED", "LOCK_AND_LOAD_UNVERIFIED"]
    if member.collision is not None:
        warnings.append("STAGE_ENVELOPE_SCREEN")
    if references:
        warnings.append("PREVIEW_ASSUMPTION")
    if stage.thread_scope == "SERIES":
        warnings.append("SERIES_THREAD_ONLY")
    if risks:
        warnings.append("PREVIEW_ENVELOPE_RISK")
    return dict(stage_sku=stage_sku, board_sku=board_sku, holes=[list(hole) for hole in holes], yaw_deg=yaw,
                base_mm=list(base), axis_keys=list(axes), order=list(order), positions_mm=positions,
                start_positions_mm=start, start_anchor_mm=list(_shift(centers[0], normal, load.thickness_mm)),
                reference_from_min_mm=references, remaining_mm=remaining, body_offsets_mm=body_offsets,
                output_mm=list(output), normal=list(normal), anchor_mm=list(anchor), taps_mm=taps,
                payload_holes_mm=payload_holes, preview_risks=risks, warnings=warnings)
