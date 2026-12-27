"""Discrete self-centering lens mount previews bound to independently pinned fit evidence."""

from dataclasses import dataclass
from hashlib import sha256
from math import cos, radians, sin
import re

from ..local.catalog import load_project
from ._preview_pose import base_pose, numbers, observation_at, observation_frame, pose as _pose, reopen_snapshot
from .kernel.catalog import KSelfCentering, KernelCatalog, SELF_CENTERING_SUPPORT_UNSUPPORTED
from .kernel.geometry import IDENTITY, add, q_mul, q_normalize, rotate, sub
from .mechanical.model import HALF_TURN_DEG, MechanicalSources
from .translation_stage_plan import _digest, parse_stage_json

_SHA256 = re.compile(r"[0-9a-f]{64}")
_STALE = "STALE_OR_INCONSISTENT_SELF_CENTERING_PLAN"


def jaw_pose(position, base_q, pivot, degrees):
    """Transform a nominal jaw point by p + R(q - p), then place the base."""
    half_angle = radians(degrees) / 2
    joint = (cos(half_angle), sin(half_angle), 0, 0)
    shift = sub(pivot, rotate(joint, pivot))
    return _pose(add(position, rotate(base_q, shift)), q_normalize(q_mul(base_q, joint)))


def _numbers(values, count):
    return numbers(values, count, "INVALID_SELF_CENTERING_NUMBERS")


def _mount(catalog, sku):
    mount = catalog.member(sku)
    if not isinstance(mount, KSelfCentering):
        raise ValueError("NOT_A_SELF_CENTERING_MOUNT")
    return mount


def self_centering_support(catalog, sku, *, receiver_sku):
    """Refuse support placement while bearing and engagement remain unverified."""
    _mount(catalog, sku)
    if catalog.member(receiver_sku) is None:
        raise ValueError("SELF_CENTERING_RECEIVER_UNKNOWN")
    raise ValueError(SELF_CENTERING_SUPPORT_UNSUPPORTED)


@dataclass(frozen=True)
class _Case:
    dimensions: tuple[float, float, float]
    pose: str
    status: str
    centre_x_mm: float | None
    angles_deg: tuple[float, ...]
    report_sha256: str

    @classmethod
    def read(cls, row, config):
        status, pose = row.get("status"), row.get("pose")
        if status not in ("CAD_REFERENCE", "CONTACT_VERIFIED", "REJECTED") or pose not in ("reference", "trial"):
            raise ValueError("INVALID_SELF_CENTERING_EVIDENCE_CASE")
        report_sha256 = row.get("evidence_sha256")
        if not isinstance(report_sha256, str) or not _SHA256.fullmatch(report_sha256):
            raise ValueError("SELF_CENTERING_REPORT_DIGEST_REQUIRED")
        dimensions = _numbers(tuple(row.get(key) for key in ("diameter_mm", "thickness_mm", "axial_offset_mm")), 3)
        if status == "REJECTED":
            return cls(dimensions, pose, status, None, (), report_sha256)
        diameter, thickness, offset = dimensions
        centre, = _numbers((row.get("optic_centre_x_mm"),), 1)
        angles = _numbers(row.get("jaw_angles_deg"), 3)
        if diameter <= 0 or thickness <= 0 or offset != 0 or any(abs(angle) >= HALF_TURN_DEG for angle in angles):
            raise ValueError("INVALID_SELF_CENTERING_PREVIEW_GEOMETRY")
        if status == "CAD_REFERENCE" and (pose != "reference" or any(angles)):
            raise ValueError("INVALID_SELF_CENTERING_CAD_REFERENCE")
        if status == "CONTACT_VERIFIED" and not config.diameter_min_mm <= diameter <= config.diameter_max_mm:
            raise ValueError("SELF_CENTERING_CONTACT_OUTSIDE_NOMINAL_DIAMETER")
        if pose == "reference" and any(angles):
            raise ValueError("INVALID_SELF_CENTERING_CAD_REFERENCE")
        return cls(dimensions, pose, status, centre, angles, report_sha256)


class SelfCenteringPlanner:
    """Apply a pinned, discrete local fit result to a free Project observation.

    A trusted caller supplies the independent pin. The public mechanical catalog
    alone is insufficient to produce a contact preview.
    """

    def __init__(self, mechanical, project, evidence, *, trusted_evidence_sha256):
        sources = MechanicalSources.of(mechanical)
        self.catalog = KernelCatalog.for_component_planning(sources)
        self._mechanical_digests = {
            item.identity: document.document.content_digest
            for document in sources.documents
            for item in self.catalog.self_centering_mounts
            if document.document.identity(item.identity) is not None
        }
        self._project = load_project(parse_stage_json(project) if isinstance(project, bytes) else project)
        if self._project.configurations:
            raise ValueError("CONFIGURATION_NOT_SELECTED")
        actual = sha256(evidence).hexdigest() if isinstance(evidence, bytes) else _digest(evidence)
        if actual != trusted_evidence_sha256:
            raise ValueError("SELF_CENTERING_EVIDENCE_DIGEST_MISMATCH")
        self._evidence_digest = actual
        evidence = parse_stage_json(evidence) if isinstance(evidence, bytes) else evidence
        if not isinstance(evidence, dict) or not isinstance(rows := evidence.get("cases"), list) or not rows:
            raise ValueError("INVALID_SELF_CENTERING_EVIDENCE")
        self._cases = {}
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("INVALID_SELF_CENTERING_EVIDENCE_CASE")
            sku, case_id = row.get("sku"), row.get("case_id")
            if not all(isinstance(key, str) and key for key in (sku, case_id)) or (sku, case_id) in self._cases:
                raise ValueError("INVALID_SELF_CENTERING_EVIDENCE_CASE_KEY")
            mount = _mount(self.catalog, sku)
            if evidence.get("mechanical_digest") != self._mechanical_digests[sku]:
                raise ValueError("SELF_CENTERING_EVIDENCE_MECHANICAL_MISMATCH")
            self._cases[sku, case_id] = _Case.read(row, mount.self_centering)

    def plan(self, *, sku, instance_id, case_id, diameter_mm, thickness_mm, axial_offset_mm, pose,
             position_mm=(0, 0, 0), quaternion_wxyz=IDENTITY):
        config = _mount(self.catalog, sku).self_centering
        dimensions = _numbers((diameter_mm, thickness_mm, axial_offset_mm), 3)
        case = self._cases.get((sku, case_id))
        if case is None or dimensions != case.dimensions or pose != case.pose:
            raise ValueError("SELF_CENTERING_OUTSIDE_EVIDENCE_DOMAIN")
        if case.status == "REJECTED":
            raise ValueError("SELF_CENTERING_GEOMETRY_REJECTED")
        position, base_q = base_pose(position_mm, quaternion_wxyz, prefix="SELF_CENTERING")
        axis, reference, obs_q = observation_frame(
            self._project, instance_id, position, base_q, config.optic_axis_origin_mm, prefix="SELF_CENTERING",
        )

        bodies = {"base": _pose(position, base_q)}
        for jaw, angle in zip(config.jaws, case.angles_deg, strict=True):
            bodies[jaw.body_key] = jaw_pose(position, base_q, jaw.pivot_mm, angle)

        centre_x = case.centre_x_mm
        assert centre_x is not None
        centre = add(position, rotate(base_q, add(config.optic_axis_origin_mm, (centre_x, 0, 0))))
        half_thickness = dimensions[1] / 2
        face_centres = [
            list(add(centre, rotate(base_q, (direction * half_thickness, 0, 0))))
            for direction in (-1, 1)
        ]
        projected = observation_at(self._project, instance_id, centre, obs_q)
        payload = dict(
            schema="opensci.assembly_plan.self_centering_preview", schema_version="1.0",
            status="INCOMPLETE", basis="PREVIEW_ASSUMPTION", binding_kind="VIRTUAL_REFERENCE_PLANE",
            sku=sku, instance_id=instance_id, case_id=case_id, geometry_status=case.status,
            diameter_mm=dimensions[0], thickness_mm=dimensions[1], axial_offset_mm=dimensions[2], pose=pose,
            installation_pose=_pose(position, base_q), body_poses=bodies,
            support_interface=dict(key="base.bottom", kind="TAPPED_HOLE", status="FASTENING_UNVERIFIED"),
            jaw_angles_deg=dict(zip((jaw.body_key for jaw in config.jaws), case.angles_deg, strict=True)),
            virtual_reference_mm=list(reference), optical_axis_lab=list(axis),
            optic_centre_mm=list(centre), optic_face_centres_mm=face_centres,
            mechanical_digest=self._mechanical_digests[sku], evidence_digest=self._evidence_digest,
            fit_report_sha256=case.report_sha256,
            reference_project_hash=self._project.content_hash(), project=projected.payload(),
            project_hash=projected.content_hash(), purchase_bom=[],
            warnings=["GEOMETRIC_PIVOT_ASSUMPTION", "ELASTIC_AND_RING_GEOMETRY_FROZEN"],
            unverified=["SUPPORT_CHAIN", "RETENTION_FORCE", "PHYSICAL_LINKAGE", "MECHANICAL_TRAVEL",
                        "CONTINUOUS_SWEEP", "FULL_BODY_INTERFERENCE"],
        )
        return {**payload, "digest": _digest(payload)}

    def reopen(self, snapshot, **request):
        return reopen_snapshot(snapshot, self.plan, request, stale=_STALE)

    def edit(self, snapshot, request, **changes):
        """Reopen the previous snapshot before applying another discrete case."""
        self.reopen(snapshot, **request)
        return self.plan(**(request | changes))
