"""Pinned discrete trials for fixed rectangular filter mounts."""

from hashlib import sha256
from math import dist, isclose
import re

from ..local.catalog import load_project
from ._preview_pose import base_pose, numbers, observation_at, observation_frame, pose, reopen_snapshot
from .kernel.catalog import KRectangularFilter, KernelCatalog, RECTANGULAR_FILTER_SUPPORT_UNSUPPORTED
from .kernel.geometry import IDENTITY, PREVIEW_DIRECTION_TOL, add, rotate
from .mechanical.model import FACT_AGREEMENT_MM, MechanicalSources
from .translation_stage_plan import _digest, parse_stage_json

_PREFIX = "RECTANGULAR_FILTER"
_STALE = "STALE_OR_INCONSISTENT_RECTANGULAR_FILTER_PLAN"
_DIMENSIONS = ("width_mm", "height_mm", "thickness_mm", "lift_mm")


def _canonical_floats(values):
    return tuple(0.0 if value == 0 else float(value) for value in values)


def _dimensions(values):
    return _canonical_floats(numbers(values, len(_DIMENSIONS), "INVALID_RECTANGULAR_FILTER_NUMBERS"))


def _mount(catalog, sku):
    member = catalog.member(sku)
    if not isinstance(member, KRectangularFilter):
        raise ValueError("NOT_A_RECTANGULAR_FILTER_MOUNT")
    return member


def rectangular_filter_support(catalog, sku, *, receiver_sku):
    """Refuse a support chain for the counterbored clearance hole."""
    _mount(catalog, sku)
    if catalog.member(receiver_sku) is None:
        raise ValueError("RECTANGULAR_FILTER_RECEIVER_UNKNOWN")
    raise ValueError(RECTANGULAR_FILTER_SUPPORT_UNSUPPORTED)


def _case_geometry(case_id, dimensions, config):
    width, height, thickness, lift = dimensions
    if (lift != 0 or height <= 0 or thickness <= 0
            or not config.clamp_spacing_mm - FACT_AGREEMENT_MM <= width <= config.base_width_mm + FACT_AGREEMENT_MM
            or not isclose(thickness, config.reference_gap_mm, rel_tol=0, abs_tol=FACT_AGREEMENT_MM)):
        return False
    if case_id == "square":
        return width == height and isclose(width, config.base_width_mm, rel_tol=0, abs_tol=FACT_AGREEMENT_MM)
    return case_id == "rectangle" and width != height


class RectangularFilterPlanner:
    """Place the static base and a virtual filter midplane using independently pinned fit cases."""

    def __init__(self, mechanical, project, evidence, *, trusted_evidence_sha256):
        sources = MechanicalSources.of(mechanical)
        self.catalog = KernelCatalog.for_component_planning(sources)
        self._mechanical_digests = {
            item.opensci_sku: loaded.document.content_digest
            for loaded in sources.documents
            for item in loaded.document.identities
            if isinstance(self.catalog.member(item.opensci_sku), KRectangularFilter)
        }
        self._project = load_project(parse_stage_json(project) if isinstance(project, bytes) else project)
        if self._project.configurations:
            raise ValueError("CONFIGURATION_NOT_SELECTED")
        self._evidence_digest = sha256(evidence).hexdigest() if isinstance(evidence, bytes) else _digest(evidence)
        if self._evidence_digest != trusted_evidence_sha256:
            raise ValueError("RECTANGULAR_FILTER_EVIDENCE_DIGEST_MISMATCH")
        evidence = parse_stage_json(evidence) if isinstance(evidence, bytes) else evidence
        if not isinstance(evidence, dict) or not isinstance(rows := evidence.get("cases"), list) or not rows:
            raise ValueError("INVALID_RECTANGULAR_FILTER_EVIDENCE")
        self._cases = {}
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("INVALID_RECTANGULAR_FILTER_EVIDENCE_CASE")
            sku, case_id, status = row.get("sku"), row.get("case_id"), row.get("status")
            if not all(isinstance(key, str) and key for key in (sku, case_id)) or (sku, case_id) in self._cases:
                raise ValueError("INVALID_RECTANGULAR_FILTER_EVIDENCE_CASE_KEY")
            if status not in ("CONTACT_VERIFIED", "REJECTED"):
                raise ValueError("INVALID_RECTANGULAR_FILTER_EVIDENCE_CASE")
            mount = _mount(self.catalog, sku)
            if evidence.get("mechanical_digest") != self._mechanical_digests[sku]:
                raise ValueError("RECTANGULAR_FILTER_EVIDENCE_MECHANICAL_MISMATCH")
            report = row.get("evidence_sha256")
            if not isinstance(report, str) or not re.fullmatch(r"[0-9a-f]{64}", report):
                raise ValueError("RECTANGULAR_FILTER_REPORT_DIGEST_REQUIRED")
            dimensions = _dimensions(tuple(row.get(key) for key in _DIMENSIONS))
            if status == "CONTACT_VERIFIED" and not _case_geometry(case_id, dimensions, mount.rectangular_filter):
                raise ValueError("INVALID_RECTANGULAR_FILTER_PREVIEW_GEOMETRY")
            self._cases[sku, case_id] = (dimensions, status, report)

    def plan(self, *, sku, instance_id, case_id, width_mm, height_mm, thickness_mm, lift_mm=0,
             position_mm=(0, 0, 0), quaternion_wxyz=IDENTITY):
        config = _mount(self.catalog, sku).rectangular_filter
        dimensions = _dimensions((width_mm, height_mm, thickness_mm, lift_mm))
        case = self._cases.get((sku, case_id))
        if case is None or dimensions != case[0]:
            raise ValueError("RECTANGULAR_FILTER_OUTSIDE_EVIDENCE_DOMAIN")
        dimensions, status, report = case
        if status == "REJECTED":
            raise ValueError("RECTANGULAR_FILTER_GEOMETRY_REJECTED")

        position, base_q = base_pose(position_mm, quaternion_wxyz, prefix=_PREFIX)
        position, base_q = _canonical_floats(position), _canonical_floats(base_q)
        axis_height = config.seat_height_mm + dimensions[1] / 2
        axis, reference, obs_q = observation_frame(
            self._project, instance_id, position, base_q, (0, 0, axis_height), prefix=_PREFIX,
        )
        # A rectangular coupon has a width direction as well as a surface normal.
        if dist(rotate(obs_q, (0, 1, 0)), rotate(base_q, (0, 1, 0))) > PREVIEW_DIRECTION_TOL:
            raise ValueError("RECTANGULAR_FILTER_PROJECT_REFERENCE_MISMATCH")
        centre = add(position, rotate(base_q, (config.reference_centre_x_mm, 0, axis_height)))
        faces = [
            list(add(centre, rotate(base_q, (sign * dimensions[2] / 2, 0, 0))))
            for sign in (-1, 1)
        ]
        projected = observation_at(self._project, instance_id, centre, obs_q)
        payload = dict(
            schema="opensci.assembly_plan.rectangular_filter_preview", schema_version="1.0",
            status="INCOMPLETE", basis="PREVIEW_ASSUMPTION", binding_kind="VIRTUAL_REFERENCE_PLANE",
            sku=sku, instance_id=instance_id, case_id=case_id, geometry_status=status,
            **dict(zip(_DIMENSIONS, dimensions, strict=True)),
            axis_height_mm=axis_height, installation_pose=pose(position, base_q),
            body_poses={"base": pose(position, base_q)},
            support_interface=dict(key="base.bottom", kind="COUNTERBORED_CLEARANCE_HOLE", status="FASTENING_UNVERIFIED"),
            virtual_reference_mm=list(reference), optical_axis_lab=list(axis),
            optic_centre_mm=list(centre), optic_face_centres_mm=faces,
            mechanical_digest=self._mechanical_digests[sku], evidence_digest=self._evidence_digest,
            fit_report_sha256=report, reference_project_hash=self._project.content_hash(),
            project=projected.payload(), project_hash=projected.content_hash(), purchase_bom=[],
            warnings=["CENTRED_LOWER_EDGE_SEAT_ASSUMPTION"],
            unverified=["SUPPORT_CHAIN", "RETENTION_FORCE", "FULL_APERTURE", "FULL_BODY_INTERFERENCE"],
        )
        return {**payload, "digest": _digest(payload)}

    def reopen(self, snapshot, **request):
        return reopen_snapshot(snapshot, self.plan, request, stale=_STALE)

    def edit(self, snapshot, request, **changes):
        self.reopen(snapshot, **request)
        return self.plan(**(request | changes))
