"""Replay a three-adjuster mirror mount as a scoped kinematic preview."""

from copy import deepcopy
from math import cos, dist, isfinite, radians, sin, sqrt

from ..local.catalog import load_project
from .kernel.catalog import KThreePoint, KernelCatalog, THREE_POINT_SUPPORT_UNSUPPORTED
from .kernel.geometry import (
    IDENTITY, PREVIEW_DIRECTION_TOL, PREVIEW_NORM_SQ_TOL, PREVIEW_POSITION_TOL_MM,
    add, dot, q_conj, q_mul, q_normalize, rotate, sub,
)
from .mechanical.model import MechanicalSources
from .translation_stage_plan import _digest, parse_stage_json


_PREVIEW_MAX_ABS_ANGLE_DEG = 0.25


def _numbers(values, count):
    if (not isinstance(values, (list, tuple)) or len(values) != count
            or any(type(value) not in (int, float) or not isfinite(value) for value in values)):
        raise ValueError("INVALID_THREE_POINT_NUMBERS")
    return tuple(values)


def _mount_face(catalog, sku, installation_face):
    mount = catalog.member(sku)
    if not isinstance(mount, KThreePoint):
        raise ValueError("NOT_A_THREE_POINT_MOUNT")
    faces = mount.three_point.installation_faces
    if installation_face == "Y_LOW":
        return mount.three_point, faces.y_low, IDENTITY, "base.bottom"
    if installation_face == "X_LOW":
        # Side axes (X, -Z, Y) expressed in the primary frame.
        half = sqrt(0.5)
        return mount.three_point, faces.x_low, (half, -half, 0, 0), "base.side"
    raise ValueError("THREE_POINT_INSTALLATION_FACE_UNKNOWN")


def three_point_support(catalog, sku, *, receiver_sku, installation_face="Y_LOW"):
    """Refuse real chain placement while bearing and fastening are unverified."""
    _mount_face(catalog, sku, installation_face)
    if catalog.member(receiver_sku) is None:
        raise ValueError("THREE_POINT_RECEIVER_UNKNOWN")
    raise ValueError(THREE_POINT_SUPPORT_UNSUPPORTED)


def _trial_motion(adjuster_centres, tip, tilt):
    if max(abs(tip), abs(tilt)) > _PREVIEW_MAX_ABS_ANGLE_DEG:
        raise ValueError(
            f"THREE_POINT_ANGLE_OUTSIDE_PREVIEW_DOMAIN (±{_PREVIEW_MAX_ABS_ANGLE_DEG}° per axis, inclusive)"
        )
    tip_half, tilt_half = radians(tip) / 2, radians(tilt) / 2
    joint = q_mul((cos(tilt_half), 0, 0, sin(tilt_half)), (cos(tip_half), 0, sin(tip_half), 0))
    pivot = adjuster_centres[0]
    shift = sub(pivot, rotate(joint, pivot))
    # Intersect each fixed +X line with the plane rotated about adjuster 0.
    normal = rotate(joint, (1, 0, 0))
    displacements = [0.0]
    for centre in adjuster_centres[1:]:
        lateral = (0, centre[1] - pivot[1], centre[2] - pivot[2])
        displacements.append(-dot(normal, lateral) / normal[0] + 0.0)
    return joint, shift, displacements


class ThreePointPlanner:
    """Component preview against a fixed, unactuated free Project observation."""

    def __init__(self, mechanical, project):
        sources = MechanicalSources.of(mechanical)
        self.catalog = KernelCatalog.for_component_planning(sources)
        self._mechanical_digests = [loaded.document.content_digest for loaded in sources.documents]
        self._project = load_project(parse_stage_json(project) if isinstance(project, bytes) else project)
        if self._project.configurations:
            raise ValueError("CONFIGURATION_NOT_SELECTED")

    def plan(self, *, sku, instance_id, trial_thickness_mm, installation_face="Y_LOW",
             position_mm=(0, 0, 0), quaternion_wxyz=IDENTITY, virtual_reference=False,
             preview_assumption=False, tip_deg=0, tilt_deg=0):
        config, face, face_q, support_key = _mount_face(self.catalog, sku, installation_face)
        tip, tilt, thickness = _numbers((tip_deg, tilt_deg, trial_thickness_mm), 3)
        if virtual_reference is not True:
            raise ValueError("THREE_POINT_RETENTION_UNESTABLISHED")
        if preview_assumption is not True or thickness <= 0:
            raise ValueError("THREE_POINT_POSITIVE_TRIAL_THICKNESS_AND_ASSUMPTION_REQUIRED")
        obs = next((item for item in self._project.observations if item.observation_id == instance_id), None)
        if obs is None or obs.device_instance_id is not None:
            raise ValueError("THREE_POINT_REQUIRES_FREE_OBSERVATION")
        position = _numbers(position_mm, 3)
        lab_q = _numbers(quaternion_wxyz, 4)
        if abs(sum(value * value for value in lab_q) - 1) > PREVIEW_NORM_SQ_TOL:
            raise ValueError("INVALID_THREE_POINT_QUATERNION")
        lab_q = q_normalize(lab_q)
        base_q = q_normalize(q_mul(lab_q, q_conj(face_q)))
        base_position = sub(position, rotate(base_q, face.origin_mm))
        seat = add(config.seat_centre_mm, (thickness, 0, 0))
        reference = add(base_position, rotate(base_q, seat))
        reference_axis = rotate(base_q, (1, 0, 0))
        obs_q = obs.pose.unit_quaternion()
        if (dist(obs.pose.position_mm, reference) > PREVIEW_POSITION_TOL_MM
                or dist(rotate(obs_q, (0, 0, 1)), reference_axis) > PREVIEW_DIRECTION_TOL):
            raise ValueError("THREE_POINT_PROJECT_REFERENCE_MISMATCH")

        joint, shift, displacements = _trial_motion(config.adjuster_centres_mm, tip, tilt)
        carrier_q = q_normalize(q_mul(base_q, joint))
        carrier_position = add(base_position, rotate(base_q, shift))
        front = add(carrier_position, rotate(carrier_q, seat))
        projected = self._project
        if tip or tilt:
            project = deepcopy(self._project.payload())
            bound = next(item for item in project["observations"] if item["observation_id"] == instance_id)
            bound["pose"] = {
                "position_mm": list(front),
                "quaternion_wxyz": list(q_normalize(q_mul(q_mul(carrier_q, q_conj(base_q)), obs_q))),
            }
            projected = load_project(project)

        payload = dict(
            schema="opensci.assembly_plan.three_point_preview", schema_version="1.0",
            status="INCOMPLETE", basis="PREVIEW_ASSUMPTION", binding_kind="VIRTUAL_REFERENCE_PLANE",
            sku=sku, instance_id=instance_id, installation_face=installation_face,
            installation_pose=dict(position_mm=list(position), quaternion_wxyz=list(lab_q)),
            support_interface=dict(key=support_key, kind="SLOT", status="FASTENING_UNVERIFIED"),
            retention_interface=dict(key="carrier.seat", kind="SEAT", status="CLAMP_RANGE_UNKNOWN"),
            tip_deg=tip, tilt_deg=tilt, trial_thickness_mm=thickness,
            trial_seat_mm=list(seat), virtual_reference_mm=list(reference),
            optical_axis_lab=list(rotate(carrier_q, (1, 0, 0))),
            body_poses={
                "base": dict(position_mm=list(base_position), quaternion_wxyz=list(base_q)),
                "carrier": dict(position_mm=list(carrier_position), quaternion_wxyz=list(carrier_q)),
            },
            pivot_adjuster_index=0, pivot_mm=list(config.adjuster_centres_mm[0]),
            actuator_displacements_mm=displacements, mechanical_limits_deg=None,
            mechanical_digest=self._mechanical_digests[0], mechanical_digests=list(self._mechanical_digests),
            reference_project_hash=self._project.content_hash(), project=projected.payload(),
            project_hash=projected.content_hash(), purchase_bom=[],
            warnings=["FIXED_PIVOT_AND_PLANAR_CONTACT_ASSUMED", "ADJUSTERS_AND_SPRINGS_HELD_AT_CAD_REFERENCE"],
            unverified=["SUPPORT_CHAIN", "RETENTION", "MECHANICAL_TRAVEL", "CONTACT_AND_PRELOAD", "FULL_BODY_INTERFERENCE"],
        )
        return {**payload, "digest": _digest(payload)}

    def reopen(self, snapshot, **request):
        error = "STALE_OR_INCONSISTENT_THREE_POINT_PLAN"
        if not isinstance(snapshot, dict):
            raise ValueError(error)
        try:
            actual = _digest({key: value for key, value in snapshot.items() if key != "digest"})
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError(error) from exc
        if actual != snapshot.get("digest"):
            raise ValueError(error)
        rebuilt = self.plan(**request)
        if actual != rebuilt["digest"]:
            raise ValueError(error)
        return rebuilt

    def edit(self, snapshot, request, **changes):
        """Replay before applying absolute angles or changing the reference placement."""
        self.reopen(snapshot, **request)
        return self.plan(**(request | changes))
