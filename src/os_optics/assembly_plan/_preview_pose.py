"""Project observation placement and snapshot replay for pinned mount previews."""

from math import dist, isfinite

from ..local.catalog import load_project
from .kernel.geometry import (
    PREVIEW_DIRECTION_TOL, PREVIEW_NORM_SQ_TOL, PREVIEW_POSITION_TOL_MM, add, q_normalize, rotate,
)
from .translation_stage_plan import _digest


def numbers(values, count, error):
    if (not isinstance(values, (list, tuple)) or len(values) != count
            or any(type(value) not in (int, float) or not isfinite(value) for value in values)):
        raise ValueError(error)
    return tuple(values)


def pose(position, quaternion):
    return {"position_mm": list(position), "quaternion_wxyz": list(quaternion)}


def base_pose(position, quaternion, *, prefix):
    position = numbers(position, 3, f"INVALID_{prefix}_NUMBERS")
    quaternion = numbers(quaternion, 4, f"INVALID_{prefix}_NUMBERS")
    if abs(sum(value * value for value in quaternion) - 1) > PREVIEW_NORM_SQ_TOL:
        raise ValueError(f"INVALID_{prefix}_QUATERNION")
    return position, q_normalize(quaternion)


def observation_frame(project, instance_id, position, quaternion, reference_local, *, prefix):
    axis = rotate(quaternion, (1, 0, 0))
    reference = add(position, rotate(quaternion, reference_local))
    observation = next((item for item in project.observations if item.observation_id == instance_id), None)
    if observation is None or observation.device_instance_id is not None:
        raise ValueError(f"{prefix}_REQUIRES_FREE_OBSERVATION")
    rotation = observation.pose.unit_quaternion()
    if (dist(observation.pose.position_mm, reference) > PREVIEW_POSITION_TOL_MM
            or dist(rotate(rotation, (0, 0, 1)), axis) > PREVIEW_DIRECTION_TOL):
        raise ValueError(f"{prefix}_PROJECT_REFERENCE_MISMATCH")
    return axis, reference, rotation


def observation_at(project, instance_id, centre, rotation):
    payload = project.payload()
    observation = next(item for item in payload["observations"] if item["observation_id"] == instance_id)
    observation["pose"] = pose(centre, rotation)
    return load_project(payload)


def reopen_snapshot(snapshot, plan, request, *, stale):
    if not isinstance(snapshot, dict):
        raise ValueError(stale)
    try:
        actual = _digest({key: value for key, value in snapshot.items() if key != "digest"})
    except (ValueError, TypeError, RecursionError) as exc:
        raise ValueError(stale) from exc
    if actual != snapshot.get("digest"):
        raise ValueError(stale)
    rebuilt = plan(**request)
    if actual != rebuilt["digest"]:
        raise ValueError(stale)
    return rebuilt
