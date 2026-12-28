"""Automatic selection of a translation stage and mounting position for a known load."""

from __future__ import annotations

from itertools import product
from math import dist, hypot

from ..mechanical.model import STAGE_BASE_PITCH_MM
from .catalog import KBoard, KernelCatalog
from .resolve import _hole_xy
from .translation_stage import (
    STAGE_YAWS_DEG,
    VIRTUAL_PLATE,
    StagePayload,
    _NORMALS,
    _UNIT,
    _axis_values,
    _hole_indices,
    _number,
    _obstacle_boxes,
    _remaining,
    _rotate,
    place_stage_payload,
)

_TOLERANCE = 1e-6
_KEYS = set("""
board_sku payload required_normal local_axes quaternion_wxyz stage_sku holes yaw_deg
occupied obstacles control require_lock assume_midstroke assume_reference_at_min target_anchor_mm start_positions_mm
""".split())


def _coordinates(raw, dimension):
    if not isinstance(raw, list) or len(raw) != dimension or not all(map(_number, raw)):
        raise ValueError("INVALID_REQUEST")
    try:
        return tuple(map(float, raw))
    except OverflowError:
        raise ValueError("INVALID_REQUEST") from None


def _basis(raw):
    quaternion = _coordinates(raw, 4)
    length = hypot(*quaternion)
    if abs(1 - length) > _TOLERANCE:
        raise ValueError("INVALID_REQUEST")
    w, x, y, z = (value / length for value in quaternion)
    return dict(
        X=(1 - 2 * (y*y + z*z), 2 * (x*y + w*z), 2 * (x*z - w*y)),
        Y=(2 * (x*y - w*z), 1 - 2 * (x*x + z*z), 2 * (y*z + w*x)),
        Z=(2 * (x*z + w*y), 2 * (y*z - w*x), 1 - 2 * (x*x + y*y)),
    )


def _square_groups(board):
    stride = round(STAGE_BASE_PITCH_MM / board.pitch_mm)
    width, height = board.hole_count
    if not 0 < stride < min(width, height) or abs(stride * board.pitch_mm - STAGE_BASE_PITCH_MM) > _TOLERANCE:
        raise ValueError("BASE_PATTERN_MISMATCH")
    for i, j in product(range(width - stride), range(height - stride)):
        yield [(i, j), (i, j + stride), (i + stride, j), (i + stride, j + stride)]


def _solve_anchor(target, base, face, normal, guides, *, thickness_mm, lift_travel_mm=None):
    zero = dict.fromkeys(guides, 0)
    if target is None:
        return zero
    anchor = tuple(origin + offset + thickness_mm * n for origin, offset, n in zip(base, face, normal))
    exact_lift_position = None
    if lift_travel_mm is not None:
        lower_z = anchor[2]
        upper_z = lower_z + lift_travel_mm
        # Validate the world interval before the reference pose can absorb a small delta.
        if not lower_z <= target[2] <= upper_z:
            raise ValueError("TRAVEL_EXCEEDED")
        if lower_z < target[2] == upper_z:
            # Subtracting the reference at the upper endpoint can round past the stroke.
            exact_lift_position = lift_travel_mm
    if exact_lift_position is None and dist(target, anchor) <= _TOLERANCE:
        return zero
    delta = [value - datum for value, datum in zip(target, anchor)]
    if exact_lift_position is not None:
        delta[2] = exact_lift_position
    result = {}
    for key, guide in guides.items():
        index = next(i for i, component in enumerate(guide) if component)
        result[key] = guide[index] * delta[index]
        delta[index] = 0
    if hypot(*delta) > _TOLERANCE:
        raise ValueError("TARGET_UNREACHABLE")
    return result


def select_translation_stage(catalog: KernelCatalog, /, **req) -> dict:
    """Preserve the virtual observation-plate contract for existing plans."""
    return select_stage_payload(catalog, VIRTUAL_PLATE, **req)


def select_stage_payload(catalog: KernelCatalog, load: StagePayload, /, **req) -> dict:
    """Select a mount and ask the placement kernel to check its complete move."""
    normal = req.get("required_normal")
    local_axes = req.get("local_axes")
    control = req.get("control", "MANUAL")
    assumed = req.get("assume_midstroke", False)
    low_reference = req.get("assume_reference_at_min", False)
    lock = req.get("require_lock", False)
    if (req.keys() - _KEYS or req.get("payload") != load.sku or type(req.get("board_sku")) is not str
            or type(normal) is not str or normal not in _NORMALS
            or type(local_axes) is not list or not local_axes
            or any(type(axis) is not str or axis not in _UNIT for axis in local_axes)
            or len(set(local_axes)) != len(local_axes)
            or type(control) is not str or type(assumed) is not bool or type(lock) is not bool
            or type(low_reference) is not bool or (low_reference and assumed)
            or ("stage_sku" in req and type(req["stage_sku"]) is not str)
            or ("yaw_deg" in req and (not _number(req["yaw_deg"]) or req["yaw_deg"] not in STAGE_YAWS_DEG))
            or ("start_positions_mm" in req and not {"stage_sku", "yaw_deg", "holes"}.issubset(req))):
        raise ValueError("INVALID_REQUEST")
    frame = _basis(req.get("quaternion_wxyz"))
    target = _coordinates(req["target_anchor_mm"], 3) if "target_anchor_mm" in req else None
    obstacles = req.get("obstacles", [])
    _obstacle_boxes(obstacles)
    members = [member for member in catalog.translation_stages
               if "stage_sku" not in req or member.identity == req["stage_sku"]]
    if not members:
        raise ValueError("UNKNOWN_STAGE")
    board = catalog.member(req["board_sku"])
    if not isinstance(board, KBoard):
        raise ValueError("UNKNOWN_BOARD")

    occupied = req.get("occupied", [])
    try:
        taken = _hole_indices(occupied, board)
        fixed = sorted(_hole_indices(req["holes"], board)) if "holes" in req else None
    except ValueError as exc:
        raise ValueError("INVALID_REQUEST") from exc
    if fixed is not None and len(fixed) != 4:
        raise ValueError("INVALID_REQUEST")
    initial = req.get("start_positions_mm", {})
    if "start_positions_mm" in req:
        _axis_values(initial, members[0].translation_stage.axis_keys)
    hole_groups = [fixed] if fixed is not None else list(_square_groups(board))
    angles = (int(req["yaw_deg"]),) if "yaw_deg" in req else STAGE_YAWS_DEG
    world_normal = _NORMALS[normal]
    mounts = []
    for holes in hole_groups:
        centers = [_hole_xy(board, *hole) for hole in holes]
        base = (*(sum(column) / 4 for column in zip(*centers)), 0)
        x, y, _ = base
        center_distance_sq = (x - board.size_x_mm / 2)**2 + (y - board.size_y_mm / 2)**2
        mounts.append((holes, base, center_distance_sq))

    orientation_errors = set()
    failures = set()
    queue = []
    for member, angle in product(members, angles):
        stage = member.translation_stage
        guides = {key: _rotate(_UNIT[axis], angle) for key, axis in zip(stage.axis_keys, stage.guide_axes)}
        missing = [i for i in range(3) if all(direction[i] == 0 for direction in guides.values())]
        spans = all(hypot(*(frame[axis][i] for i in missing)) <= _TOLERANCE for axis in local_axes)
        if _rotate(_NORMALS[stage.output_normal], angle) != world_normal:
            orientation_errors.add("FACE_MISMATCH")
            continue
        if not spans:
            orientation_errors.add("AXIS_MISMATCH")
            continue
        if control != stage.control:
            orientation_errors.add("CONTROL_MISMATCH")
            continue
        if lock:
            orientation_errors.add("LOCK_UNVERIFIED")
            continue

        lift = stage.guide_axes == ("Z",)
        if (lift and assumed) or (low_reference and not lift):
            orientation_errors.add("STROKE_ASSUMPTION_MISMATCH")
            continue
        reference = {}
        if low_reference:
            reference = dict.fromkeys(guides, 0)
        elif assumed:
            reference = dict.fromkeys(guides, stage.total_travel_mm / 2)
        start = dict.fromkeys(guides, 0) | initial
        face = _rotate(stage.output_origin_mm, angle)
        for holes, base, center_distance_sq in mounts:
            if taken.intersection(holes):
                failures.add("HOLE_OCCUPIED")
                continue
            try:
                positions = _solve_anchor(
                    target, base, face, world_normal, guides, thickness_mm=load.thickness_mm,
                    lift_travel_mm=stage.total_travel_mm if low_reference else None,
                )
                _remaining(start, positions, reference, stage.total_travel_mm)
            except ValueError as error:
                failures.add(str(error))
                continue
            rank = (len(guides), sum(value * value for value in positions.values()), center_distance_sq,
                    member.identity, angle, holes)
            queue.append((rank, guides, positions, reference))

    queue.sort(key=lambda candidate: candidate[0])
    for rank, guides, positions, reference in queue:
        _, _, _, sku, angle, holes = rank
        try:
            result = place_stage_payload(
                catalog, load, stage_sku=sku, board_sku=board.identity, payload=load.sku,
                holes=[list(hole) for hole in holes], yaw_deg=angle, occupied=occupied,
                obstacles=obstacles, control=control, require_lock=lock, required_normal=normal,
                start_positions_mm=initial, positions_mm=positions, reference_from_min_mm=reference,
            )
        except ValueError as error:
            failures.add(str(error))
            continue
        if target is not None and dist(target, result["anchor_mm"]) > _TOLERANCE:
            failures.add("TARGET_UNREACHABLE")
            continue
        result["directions_mm"] = {key: list(direction) for key, direction in guides.items()}
        result["local_directions"] = {
            key: [sum(a*b for a, b in zip(direction, axis)) for axis in frame.values()]
            for key, direction in guides.items()
        }
        return result
    if not failures:
        for code in ("STROKE_ASSUMPTION_MISMATCH", "LOCK_UNVERIFIED", "CONTROL_MISMATCH", "AXIS_MISMATCH", "FACE_MISMATCH"):
            if code in orientation_errors:
                raise ValueError(code)
    raise ValueError(failures.pop() if len(failures) == 1 else "NO_STAGE_FIT")
