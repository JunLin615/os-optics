"""Replay fixed clear-edge CAD poses against a Project and a mechanical catalog."""

from copy import deepcopy
from math import dist, isfinite, sqrt

from ..local.catalog import load_project
from .kernel.catalog import CLEAR_EDGE_SUPPORT_UNSUPPORTED, KClearEdge, KernelCatalog
from .kernel.geometry import (
    PREVIEW_DIRECTION_TOL, PREVIEW_NORM_SQ_TOL, PREVIEW_POSITION_TOL_MM, add, q_conj, q_mul, q_normalize, rotate, sub,
)
from .mechanical.model import MechanicalSources
from .translation_stage_plan import _digest, parse_stage_json


def _numbers(values, count):
    if (not isinstance(values, (list, tuple)) or len(values) != count
            or any(type(v) not in (int, float) or not isfinite(v) for v in values)):
        raise ValueError("INVALID_CLEAR_EDGE_NUMBERS")
    return tuple(values)


def _mount_face(catalog, sku, installation_face):
    mount = catalog.member(sku)
    if not isinstance(mount, KClearEdge):
        raise ValueError("NOT_A_CLEAR_EDGE_MOUNT")
    faces = mount.clear_edge.installation_faces
    if installation_face == "Z_LOW":
        return mount, faces.z_low, (1, 0, 0, 0), "base.bottom"
    if installation_face == "Y_LOW":
        # +90° about primary X maps side-local (x, y, z) onto primary (x, z, -y) axes.
        return mount, faces.y_low, (sqrt(0.5), sqrt(0.5), 0, 0), "base.side"
    raise ValueError("CLEAR_EDGE_INSTALLATION_FACE_UNKNOWN")


def clear_edge_support(catalog, sku, *, receiver_sku, installation_face="Z_LOW"):
    """Reject mounting claims at a CAD bore whose thread/engagement has no evidence."""
    _mount_face(catalog, sku, installation_face)
    if catalog.member(receiver_sku) is None:
        raise ValueError("CLEAR_EDGE_RECEIVER_UNKNOWN")
    raise ValueError(CLEAR_EDGE_SUPPORT_UNSUPPORTED)


class ClearEdgePlanner:
    """An observation-only component preview, with no production fit or motion claim."""

    def __init__(self, mechanical, project):
        sources = MechanicalSources.of(mechanical)
        self.catalog = KernelCatalog.for_component_planning(sources)
        self._mechanical_digest = sources.documents[0].document.content_digest
        self._project = load_project(parse_stage_json(project) if isinstance(project, bytes) else project)
        if self._project.configurations:
            raise ValueError("CONFIGURATION_NOT_SELECTED")

    def plan(self, *, sku, instance_id, installation_face="Z_LOW", position_mm=(0, 0, 0),
             quaternion_wxyz=(1, 0, 0, 0), trial_seat_mm=None, trial_seat_source=None,
             virtual_reference=False, preview_assumption=False, pitch_deg=0, yaw_deg=0):
        mount, face, face_q, support_key = _mount_face(self.catalog, sku, installation_face)
        if any(_numbers((pitch_deg, yaw_deg), 2)):
            raise ValueError("CLEAR_EDGE_MOTION_UNESTABLISHED")
        if virtual_reference is not True:
            raise ValueError("CLEAR_EDGE_RETENTION_UNESTABLISHED")
        if preview_assumption is not True or not isinstance(trial_seat_source, str) or not trial_seat_source.strip():
            raise ValueError("CLEAR_EDGE_TRIAL_SEAT_REQUIRES_PROVENANCE")
        seat = _numbers(trial_seat_mm, 3)
        obs = next((o for o in self._project.observations if o.observation_id == instance_id), None)
        if obs is None or obs.device_instance_id is not None:
            raise ValueError("CLEAR_EDGE_REQUIRES_FREE_OBSERVATION")
        position = _numbers(position_mm, 3)
        lab_q = _numbers(quaternion_wxyz, 4)
        if abs(sum(v * v for v in lab_q) - 1) > PREVIEW_NORM_SQ_TOL:
            raise ValueError("INVALID_CLEAR_EDGE_QUATERNION")
        lab_q = q_normalize(lab_q)

        # The selected face's pose is given in lab. Place both CAD bodies in the primary frame.
        body_q = q_normalize(q_mul(lab_q, q_conj(face_q)))
        body_position = sub(position, rotate(body_q, face.origin_mm))
        reference = add(body_position, rotate(body_q, seat))
        optical_axis = rotate(body_q, (1, 0, 0))
        opening = rotate(lab_q, (0, face.opening_direction_y, 0))
        if (dist(obs.pose.position_mm, reference) > PREVIEW_POSITION_TOL_MM
                or dist(rotate(obs.pose.unit_quaternion(), (0, 0, 1)), optical_axis) > PREVIEW_DIRECTION_TOL):
            raise ValueError("CLEAR_EDGE_PROJECT_REFERENCE_MISMATCH")
        body_pose = dict(position_mm=list(body_position), quaternion_wxyz=list(body_q))
        payload = dict(
            schema="opensci.assembly_plan.clear_edge_preview", schema_version="1.0",
            status="INCOMPLETE", basis="PREVIEW_ASSUMPTION", binding_kind="VIRTUAL_REFERENCE_PLANE",
            sku=sku, instance_id=instance_id, installation_face=installation_face,
            installation_pose=dict(position_mm=list(position), quaternion_wxyz=list(lab_q)),
            handedness=mount.clear_edge.handedness,
            support_interface=dict(key=support_key, kind="BORE", status="THREAD_UNVERIFIED"),
            retention_interface=dict(key="carrier.seat", kind="SEAT", status="CLAMP_RANGE_UNKNOWN"),
            optical_axis_lab=list(optical_axis), opening_direction_lab=list(opening),
            virtual_reference_mm=list(reference), trial_seat_mm=list(seat), trial_seat_source=trial_seat_source,
            body_poses={"base": body_pose, "carrier": deepcopy(body_pose)},
            mechanical_digest=self._mechanical_digest, project=self._project.payload(),
            reference_project_hash=self._project.content_hash(), project_hash=self._project.content_hash(),
            purchase_bom=[],
            warnings=["SUPPORT_PLANE_CLEARANCE_UNVERIFIED"],
            unverified=["SUPPORT_CHAIN", "RETENTION", "MECHANICAL_TRAVEL", "FULL_BODY_INTERFERENCE"],
        )
        return {**payload, "digest": _digest(payload)}

    def reopen(self, snapshot, **request):
        if not isinstance(snapshot, dict):
            raise ValueError("STALE_OR_INCONSISTENT_CLEAR_EDGE_PLAN")
        declared = snapshot.get("digest")
        try:
            actual = _digest({key: value for key, value in snapshot.items() if key != "digest"})
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError("STALE_OR_INCONSISTENT_CLEAR_EDGE_PLAN") from exc
        if actual != declared:
            raise ValueError("STALE_OR_INCONSISTENT_CLEAR_EDGE_PLAN")
        rebuilt = self.plan(**request)
        if actual != rebuilt["digest"]:
            raise ValueError("STALE_OR_INCONSISTENT_CLEAR_EDGE_PLAN")
        return rebuilt

    def edit(self, snapshot, request, **changes):
        """Replay the original snapshot and validate the new placement against the same Project."""
        self.reopen(snapshot, **request)
        if changes.get("sku", request["sku"]) != request["sku"] and not {
            "trial_seat_mm", "trial_seat_source"
        } <= changes.keys():
            raise ValueError("CLEAR_EDGE_SWAP_REQUIRES_NEW_TRIAL_SEAT")
        return self.plan(**(request | changes))
