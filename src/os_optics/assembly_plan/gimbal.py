"""Native component preview for round reflective mounts with a spherical carrier."""

from copy import deepcopy
from math import copysign, cos, dist, isfinite, radians, sin
from typing import NoReturn

from ..local.catalog import load_project, load_public_catalog
from .kernel.catalog import KBoard, KGimbal, KernelCatalog, KTranslationStage, OpticMechanicsV1
from .kernel.geometry import (
    PREVIEW_DIRECTION_TOL, PREVIEW_NORM_SQ_TOL, PREVIEW_POSITION_TOL_MM, add, q_conj, q_mul, q_normalize, rotate, sub,
)
from .mechanical.model import FACT_AGREEMENT_MM, MechanicalSources, MountIdentityV1
from .optics import mechanics_of
from .translation_stage_plan import _digest, parse_stage_json


def _numbers(values, n):
    if len(values) != n or any(type(v) not in (int, float) or not isfinite(v) for v in values):
        raise ValueError("INVALID_GIMBAL_NUMBERS")
    return tuple(values)


def _config(identity):
    if not isinstance(identity, (KGimbal, MountIdentityV1)) or identity.gimbal is None:
        raise ValueError("NOT_A_GIMBAL")
    return identity.gimbal


def gimbal_pose(identity, *, pitch_deg=0, yaw_deg=0, preview_assumption=False,
                position_mm=(0, 0, 0), quaternion_wxyz=(1, 0, 0, 0)):
    """Two active fixed-frame rotations about one pivot, pitch +Y followed by yaw +Z."""
    config = _config(identity)
    pitch, yaw = _numbers((pitch_deg, yaw_deg), 2)
    position = _numbers(position_mm, 3)
    base = _numbers(quaternion_wxyz, 4)
    if abs(sum(v * v for v in base) - 1) > PREVIEW_NORM_SQ_TOL:
        raise ValueError("INVALID_GIMBAL_QUATERNION")
    if (pitch or yaw) and (preview_assumption is not True or config.pivot_mm is None):
        raise ValueError("GIMBAL_PREVIEW_ASSUMPTION_AND_PIVOT_REQUIRED")
    pitch_half, yaw_half = radians(pitch) / 2, radians(yaw) / 2
    joint = q_mul((cos(yaw_half), 0, 0, sin(yaw_half)), (cos(pitch_half), 0, sin(pitch_half), 0))
    pivot = config.pivot_mm or (0, 0, 0)
    shift = sub(pivot, rotate(joint, pivot))
    return {
        "status": "INCOMPLETE",
        "basis": "PREVIEW_ASSUMPTION" if pitch or yaw else "CAD_REFERENCE",
        "mechanical_limits_deg": None,
        "body_poses": {
            "base": {"position_mm": list(position), "quaternion_wxyz": list(q_normalize(base))},
            "carrier": {
                "position_mm": list(add(position, rotate(base, shift))),
                "quaternion_wxyz": list(q_normalize(q_mul(base, joint))),
            },
        },
    }


def gimbal_support(catalog, sku, *, receiver_sku, hole, fastener):
    """Check a nominal concentric through-slot connection to a named real internal thread."""
    config = _config(catalog.member(sku))
    if fastener != config.slot_fastener:
        raise ValueError("GIMBAL_SLOT_FASTENER_MISMATCH")
    if not config.has_slot_clearance():
        raise ValueError("GIMBAL_SLOT_CLEARANCE_NOT_ESTABLISHED")
    receiver = catalog.member(receiver_sku)
    u, v = _numbers(hole, 2)
    if isinstance(receiver, KBoard):
        nx, ny = receiver.hole_count
        if type(u) is not int or type(v) is not int or not (0 <= u < nx and 0 <= v < ny):
            raise ValueError("GIMBAL_RECEIVER_HOLE_UNKNOWN")
        thread = receiver.thread
        centre = [receiver.edge_offset_mm + index * receiver.pitch_mm for index in (u, v)]
        centre.append(0)
    elif isinstance(receiver, KTranslationStage):
        stage = receiver.translation_stage
        if stage.output_normal != "+Z":
            raise ValueError("GIMBAL_RECEIVER_FACE_UNSUPPORTED")
        thread = next((tap.thread for tap in stage.output_taps or () if tap.uv_mm == (u, v)), None)
        if thread is None:
            raise ValueError("GIMBAL_RECEIVER_HOLE_UNKNOWN")
        centre = list(add(stage.output_origin_mm, (u, v, 0)))
    else:
        raise ValueError("GIMBAL_RECEIVER_INTERNAL_THREAD_UNESTABLISHED")
    if thread not in (fastener, f"{fastener}-6H"):
        raise ValueError("GIMBAL_RECEIVER_THREAD_MISMATCH")
    return dict(status="NOMINAL_ONLY", receiver_sku=receiver_sku, hole=list(hole), thread=thread,
                fastener=fastener, slot_width_mm=config.slot_width_mm, reference_mm=centre,
                reference_frame="BOARD_TOP_CORNER" if isinstance(receiver, KBoard) else "STAGE_BASE_INSTALLATION",
                unverified=["BEARING_CONTACT", "TOOL_ACCESS", "ENGAGEMENT", "LOCKING", "LOAD", "INTERFERENCE"])


def _clip_geometry(identity, diameter_mm, thickness_mm, flat_back):
    _numbers((diameter_mm, thickness_mm), 2)
    if type(flat_back) is not bool or min(diameter_mm, thickness_mm) <= 0:
        raise ValueError("INVALID_GIMBAL_OPTIC")
    holds = identity.holds
    if abs(diameter_mm - holds.size_mm) > holds.size_tolerance_mm:
        raise ValueError("GIMBAL_OPTIC_DIAMETER_MISMATCH")


def gimbal_clip(identity, *, diameter_mm, thickness_mm, flat_back) -> NoReturn:
    """Conservative production fit gate. Trial geometry is not a compatibility range."""
    _config(identity)
    _clip_geometry(identity, diameter_mm, thickness_mm, flat_back)
    raise ValueError("GIMBAL_RETAINER_FIT_UNESTABLISHED")


def gimbal_trial_clip(identity, *, diameter_mm, thickness_mm, shoulder_x_mm, entry_x_mm, shoulder_bore_mm,
                      ring_bore_mm, ring_thickness_mm, recess_mm, source):
    """Check a concentric flat virtual disc and ring in the supplied reference geometry."""
    config = _config(identity)
    _clip_geometry(identity, diameter_mm, thickness_mm, True)
    if config.flat_back_interference:
        # The risk flag carries no geometry for recognizing the witnessed configuration.
        raise ValueError("GIMBAL_RETAINER_FIT_UNESTABLISHED")
    _numbers((shoulder_x_mm, entry_x_mm, shoulder_bore_mm, ring_bore_mm, ring_thickness_mm, recess_mm), 6)
    if (not isinstance(source, str) or not source.strip()
            or min(shoulder_bore_mm, ring_bore_mm, ring_thickness_mm) <= 0 or recess_mm < 0):
        raise ValueError("INVALID_GIMBAL_TRIAL_STACK")
    radial_overlap = (diameter_mm - max(shoulder_bore_mm, ring_bore_mm)) / 2
    if radial_overlap <= 0:
        raise ValueError("GIMBAL_TRIAL_SUPPORT_OVERLAP_MISSING")
    span = entry_x_mm - shoulder_x_mm
    if abs(abs(span) - thickness_mm - ring_thickness_mm - recess_mm) > FACT_AGREEMENT_MM:
        raise ValueError("GIMBAL_TRIAL_AXIAL_STACK_MISMATCH")
    rear_or_front = shoulder_x_mm + copysign(thickness_mm, span)
    front = max(shoulder_x_mm, rear_or_front)
    return dict(status="VIRTUAL_TRIAL_ONLY", source=source, seat_mm=[front, 0, identity.centre_height_mm],
                radial_overlap_mm=radial_overlap, unverified=["OUTER_RING_FIT", "RETAINER_THREAD", "PRODUCTION_FIT"])


class GimbalPlanner:
    """Digest-bound component preview, replayed against the original Project and mechanical catalog."""

    def __init__(self, mechanical, project, *, optical_catalog=None):
        sources = MechanicalSources.of(mechanical)
        self.catalog = KernelCatalog.for_component_planning(sources)
        self._mechanical_digest = sources.documents[0].document.content_digest
        self._optical_catalog = None if optical_catalog is None else load_public_catalog(optical_catalog)
        self._project = load_project(parse_stage_json(project))
        if self._project.configurations:
            raise ValueError("CONFIGURATION_NOT_SELECTED")

    def plan(self, *, sku, instance_id, pitch_deg=0, yaw_deg=0, preview_assumption=False,
             position_mm=(0, 0, 0), quaternion_wxyz=(1, 0, 0, 0), trial_seat_mm=None,
             trial_seat_source=None, virtual_reference=False):
        mount = self.catalog.member(sku)
        config = _config(mount)
        if virtual_reference is not True:
            component = next((c for c in self._project.components if c.instance_id == instance_id), None)
            if component is None or component.optical_role != "mirror":
                raise ValueError("GIMBAL_REQUIRES_PROJECT_MIRROR")
            ref = component.product
            if ref is None or self._optical_catalog is None:
                raise ValueError("GIMBAL_PROJECT_OPTIC_GEOMETRY_UNKNOWN")
            if ref.catalog_version is not None and ref.catalog_version != self._optical_catalog.catalog_version:
                raise ValueError("CATALOG_VERSION_MISMATCH")
            product = self._optical_catalog.get(ref.optical_sku)
            optic = mechanics_of(product) if product is not None else None
            if not isinstance(optic, OpticMechanicsV1) or optic.category != "MIRROR" or optic.shape != "ROUND":
                raise ValueError("GIMBAL_PROJECT_OPTIC_GEOMETRY_UNKNOWN")
            return gimbal_clip(mount, diameter_mm=optic.size_mm, thickness_mm=optic.thickness_mm,
                               flat_back=not optic.curved)
        obs = next((o for o in self._project.observations if o.observation_id == instance_id), None)
        if obs is None or obs.device_instance_id is not None:
            raise ValueError("GIMBAL_REQUIRES_FREE_OBSERVATION")
        pose = obs.pose
        seat = config.seat_mm
        if trial_seat_mm is not None:
            if preview_assumption is not True or not isinstance(trial_seat_source, str) or not trial_seat_source.strip():
                raise ValueError("GIMBAL_TRIAL_SEAT_REQUIRES_PROVENANCE")
            seat = _numbers(trial_seat_mm, 3)
        if seat is None:
            raise ValueError("GIMBAL_PROJECT_SEAT_UNKNOWN")
        result = gimbal_pose(mount, pitch_deg=pitch_deg, yaw_deg=yaw_deg, preview_assumption=preview_assumption,
                             position_mm=position_mm, quaternion_wxyz=quaternion_wxyz)
        base, carrier = (result["body_poses"][key] for key in ("base", "carrier"))
        base_q = tuple(base["quaternion_wxyz"])
        reference = add(base["position_mm"], rotate(base_q, seat))
        if (dist(pose.position_mm, reference) > PREVIEW_POSITION_TOL_MM
                or dist(rotate(pose.unit_quaternion(), (0, 0, 1)), rotate(base_q, (1, 0, 0))) > PREVIEW_DIRECTION_TOL):
            raise ValueError("GIMBAL_PROJECT_REFERENCE_MISMATCH")
        carrier_q = tuple(carrier["quaternion_wxyz"])
        project = deepcopy(self._project.payload())
        bound = next(row for row in project["observations"] if row["observation_id"] == instance_id)
        if pitch_deg or yaw_deg:
            bound["pose"] = {
                "position_mm": list(add(carrier["position_mm"], rotate(carrier_q, seat))),
                "quaternion_wxyz": list(q_normalize(q_mul(q_mul(carrier_q, q_conj(base_q)),
                                                           pose.unit_quaternion()))),
            }
        projected = load_project(project)
        payload = dict(
            **result, schema="opensci.assembly_plan.gimbal_preview", schema_version="1.0",
            sku=sku, instance_id=instance_id, binding_kind="VIRTUAL_REFERENCE_PLANE",
            pitch_deg=pitch_deg, yaw_deg=yaw_deg,
            reference_project_hash=self._project.content_hash(), mechanical_digest=self._mechanical_digest,
            trial_seat_source=trial_seat_source, project=projected.payload(),
            project_hash=projected.content_hash(), purchase_bom=[],
            unverified=["SUPPORT_CHAIN", "RETAINER_FIT", "MECHANICAL_TRAVEL", "FULL_BODY_INTERFERENCE"],
        )
        return {**payload, "digest": _digest(payload)}

    def reopen(self, snapshot, **request):
        rebuilt = self.plan(**request)
        if snapshot != rebuilt:
            raise ValueError("STALE_OR_INCONSISTENT_GIMBAL_PLAN")
        return rebuilt

    def edit(self, snapshot, request, *, pitch_deg=None, yaw_deg=None, sku=None, replacement=None):
        """Reopen first; apply absolute settings or a swap at the fixed reference installation."""
        self.reopen(snapshot, **request)
        if replacement is not None:
            if sku is None or sku == request["sku"] or set(replacement) != {
                "position_mm", "trial_seat_mm", "trial_seat_source"
            }:
                raise ValueError("GIMBAL_SWAP_REQUIRES_NEW_TRIAL_SEAT")
            request = request | replacement
        elif sku is not None and sku != request["sku"] and request.get("trial_seat_mm") is not None:
            raise ValueError("GIMBAL_SWAP_REQUIRES_NEW_TRIAL_SEAT")
        changes = dict(pitch_deg=pitch_deg, yaw_deg=yaw_deg, sku=sku)
        return self.plan(**(request | {key: value for key, value in changes.items() if value is not None}))
