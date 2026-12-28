"""Place a reviewed mount face on a horizontal receiver without changing ordinary support eligibility.

The caller authenticates the evidence and the component trial. A mount trial's installation
frame is the child of the returned pose. Do not apply the selected face transform twice.
"""

from math import cos, pi, radians, sin
from typing import Literal

from pydantic import StrictInt

from .._vendor.shared_contracts.base import StrictContractModel
from .kernel.geometry import IDENTITY, add, rotate, sub, yaw_quaternion
from .kernel.translation_stage import stage_taps
from .mechanical.model import (
    FACT_AGREEMENT_MM,
    BreadboardIdentityV1,
    Finite,
    MountIdentityV1,
    NonNegative,
    Positive,
    TranslationStageIdentityV1,
    Vector3,
)
from .translation_stage_plan import _digest

# Resolution of the dimensional evidence. The datum correction accounts for catalog rounding.
_DATUM_MM = 0.001
_POSITION_DIGITS = 7
_MARGIN_DIGITS = 6


class _Selection(StrictContractModel):
    case_id: str
    installation_face: str


class _Fastener(_Selection):
    hole_uv_mm: tuple[Finite, Finite] | None = None
    grid: tuple[StrictInt, StrictInt] | None = None
    yaw_deg: Finite
    slot_offset_x_mm: Finite
    slot_offset_y_mm: Finite = 0
    thread: Literal["M4", "M6"]
    underhead_mm: Positive
    head_diameter_mm: Positive
    head_height_mm: Positive


class _Binding(StrictContractModel):
    identity_digest: str
    receiver_digest: str
    tested_request: dict


class _Bore(_Binding):
    bore_interval_mm: tuple[NonNegative, Positive]
    protrusion_bounds_mm: tuple[Finite, Finite, Finite, Finite, Finite, Finite]


class _Measurements(_Binding):
    tap_correction_mm: Vector3
    mount_datum_mm: Vector3
    bearing_bounds_mm: tuple[Finite, Finite, Finite, Finite]
    slot_run_mm: Positive | None = None
    bore_span_mm: Positive
    entry_relief_mm: NonNegative
    wall_mm: Positive
    base_contact_mm2: Positive
    base_area_mm2: Positive
    head_contact_mm2: Positive
    shank_margin_mm: Positive
    head_gap_mm: Positive


def _receiver_hole(receiver, req):
    """Nominal hole centre. Board coordinates start at its top corner. Stage coordinates start at its base."""
    if receiver.get("kind") == "BREADBOARD":
        board = BreadboardIdentityV1.model_validate(receiver)
        if req.hole_uv_mm is not None or req.grid is None or any(
            not 0 <= index < count for index, count in zip(req.grid, board.hole_count, strict=True)
        ):
            raise ValueError("INVALID_RECEIVER_GRID")
        x, y = (board.edge_offset_mm + i * board.pitch_mm for i in req.grid)
        return "BOARD_TOP", (x, y, 0), board.thread, (0, 0, board.size_x_mm, board.size_y_mm)
    stage = TranslationStageIdentityV1.model_validate(receiver)
    if req.grid is not None or req.hole_uv_mm is None or stage.output_normal != "+Z":
        raise ValueError("HORIZONTAL_STAGE_TAP_REQUIRED")
    taps = dict(stage_taps(stage.output_taps, stage.output_taps_uv_mm, stage.output_thread))
    if req.hole_uv_mm not in taps:
        raise ValueError("UNKNOWN_RECEIVER_TAP")
    x, y, _ = stage.output_origin_mm
    u, v = (span / 2 for span in stage.output_size_mm)
    face = (x - u, y - v, x + u, y + v)
    return "STAGE", add(stage.output_origin_mm, (*req.hole_uv_mm, 0)), taps[req.hole_uv_mm], face


def _opening(mount, req, measured, checks):
    x, y = req.slot_offset_x_mm, req.slot_offset_y_mm
    if mount.gimbal:
        slot = mount.gimbal
        if req.installation_face != "BOTTOM" or req.thread != slot.slot_fastener or not slot.has_slot_clearance():
            raise ValueError("INVALID_OPEN_SLOT")
        if measured.slot_run_mm is None or not -measured.slot_run_mm <= x <= 0 or y:
            raise ValueError("OFFSET_OUTSIDE_OPEN_SLOT")
        return slot.slot_width_mm
    if mount.three_point:
        faces = mount.three_point.installation_faces
        slot = {"X_LOW": faces.x_low, "Y_LOW": faces.y_low}.get(req.installation_face)
        if not slot or x or abs(y) > slot.slot_center_distance_mm / 2:
            raise ValueError("INVALID_OBROUND_SLOT")
        return slot.slot_width_mm
    plate = mount.rectangular_filter
    if not plate or req.installation_face != "BOTTOM" or x or y or req.thread != "M4":
        raise ValueError("INVALID_COUNTERBORE_CONNECTION")
    hole = plate.bottom_hole
    if abs(plate.seat_height_mm - hole.counterbore_depth_mm - measured.wall_mm) > FACT_AGREEMENT_MM:
        raise ValueError("COUNTERBORE_WALL_MISMATCH")
    radial = (hole.counterbore_diameter_mm - req.head_diameter_mm) / 2
    axial = hole.counterbore_depth_mm - req.head_height_mm
    if min(radial, axial) <= 0:
        raise ValueError("COUNTERBORE_HEAD_CLEARANCE_REQUIRED")
    checks.update(head_radial_margin_mm=radial, head_recess_mm=round(axial, _MARGIN_DIGITS))
    return hole.clearance_diameter_mm


def _pose(point, rotation=IDENTITY):
    return dict(position_mm=[round(x, _POSITION_DIGITS) + 0.0 for x in point], quaternion_wxyz=list(rotation))


def _overhang(bounds, origin, rotation, face):
    """Conservative overhang of the bearing rectangle along -X, -Y, +X, +Y."""
    x0, y0, x1, y1 = bounds
    if x0 >= x1 or y0 >= y1:
        raise ValueError("INVALID_BEARING_RECTANGLE")
    corners = [add(origin, rotate(rotation, (x, y, 0))) for x in (x0, x1) for y in (y0, y1)]
    xs, ys, _ = zip(*corners, strict=True)
    margins = (min(xs) - face[0], min(ys) - face[1], face[2] - max(xs), face[3] - max(ys))
    return [round(max(0.0, -d), _MARGIN_DIGITS) for d in margins]


def solve_receiver(identity: dict, receiver: dict, request: dict, evidence: dict) -> dict:
    """Compute the selected installation and screw poses in the receiver reference frame.

    Keep untyped bores local. A drilled span only bounds insertion, not usable thread.
    Head gap measures separation from other mount bodies, excluding its bearing surface.
    """
    if evidence.get("identity_digest") != _digest(identity) or evidence.get("receiver_digest") != _digest(receiver):
        raise ValueError("RECEIVER_IDENTITY_MISMATCH")
    if _digest(request) != _digest(evidence.get("tested_request")):
        raise ValueError("UNREVIEWED_RECEIVER_REQUEST")
    mount = MountIdentityV1.model_validate(identity)
    common = dict(
        status="INCOMPLETE", physical_fit="UNVERIFIED", collision_status="NOT_RUN", purchase_bom=[],
        sku=mount.opensci_sku, receiver_sku=receiver["opensci_sku"],
    )
    if mount.clear_edge:
        selection = _Selection.model_validate(request)
        bore = _Bore.model_validate(evidence)
        lo, hi = bore.bore_interval_mm
        bounds = bore.protrusion_bounds_mm
        if (selection.installation_face not in ("Z_LOW", "Y_LOW") or lo >= hi
                or any(a >= b for a, b in zip(bounds[:3], bounds[3:], strict=True))):
            raise ValueError("INVALID_UNVERIFIED_BORE")
        return dict(
            **common, geometry_status="LOCAL_ONLY", frame="MOUNT", pose=None, screw_pose=None,
            installation_face=selection.installation_face, accessories=[], hole_uv_mm=None, grid=None,
            checks=dict(bore_diameter_mm=mount.clear_edge.bore_diameter_mm, bore_interval_mm=[lo, hi],
                        protrusion_bounds_mm=list(bounds), below_plane_mm=max(0, -bounds[2])),
            missing=["CONNECTION_TYPE", "MATCHING_FASTENER", "AVAILABLE_INSERTION", "SUPPORT_CLEARANCE"],
            warnings=["UNVERIFIED_BORE", "SUPPORT_UNRESOLVED"],
        )

    req = _Fastener.model_validate(request)
    measured = _Measurements.model_validate(evidence)
    frame, nominal, tap, face = _receiver_hole(receiver, req)
    if tap not in (req.thread, f"{req.thread}-6H"):
        raise ValueError("RECEIVER_THREAD_MISMATCH")
    if max(map(abs, (*measured.mount_datum_mm, *measured.tap_correction_mm))) > _DATUM_MM:
        raise ValueError("RECEIVER_DATUM_MISMATCH")
    checks = {}
    width = _opening(mount, req, measured, checks)
    margin = (width - int(req.thread[1:])) / 2
    overlap = (req.head_diameter_mm - width) / 2
    if margin <= 0 or measured.shank_margin_mm - margin > FACT_AGREEMENT_MM or overlap <= 0:
        raise ValueError("FASTENER_DIAMETER_MISMATCH")
    insertion = req.underhead_mm - measured.wall_mm
    remaining = measured.entry_relief_mm + measured.bore_span_mm - insertion
    if insertion <= measured.entry_relief_mm or remaining < -FACT_AGREEMENT_MM:
        raise ValueError("FASTENER_INSERTION_OUT_OF_RANGE")
    if (measured.base_contact_mm2 > measured.base_area_mm2 + FACT_AGREEMENT_MM
            or measured.head_contact_mm2 > pi * (req.head_diameter_mm / 2) ** 2):
        raise ValueError("INVALID_BEARING_AREA")

    yaw = radians(req.yaw_deg)
    rotation = yaw_quaternion((cos(yaw), sin(yaw)))
    hole = add(nominal, measured.tap_correction_mm)
    offset = add(measured.mount_datum_mm, (req.slot_offset_x_mm, req.slot_offset_y_mm, 0))
    origin = sub(hole, rotate(rotation, offset))
    screw = add(hole, (0, 0, measured.wall_mm))
    checks.update(
        wall_mm=measured.wall_mm, shank_margin_mm=measured.shank_margin_mm,
        head_overlap_mm=round(overlap, _MARGIN_DIGITS), head_gap_mm=measured.head_gap_mm,
        head_contact_mm2=measured.head_contact_mm2, base_contact_mm2=measured.base_contact_mm2,
        base_area_mm2=measured.base_area_mm2, insertion_mm=round(insertion, _MARGIN_DIGITS),
        insertion_margin_mm=round(remaining, _MARGIN_DIGITS), receiver_thread=tap,
    )
    warnings = ["EFFECTIVE_THREAD_DEPTH_UNVERIFIED", "TOOL_ACCESS_UNVERIFIED", "LOCK_AND_LOAD_UNVERIFIED",
                "FULL_BODY_INTERFERENCE_UNVERIFIED"]
    checks["bearing_overhang_mm"] = _overhang(measured.bearing_bounds_mm, origin, rotation, face)
    if max(checks["bearing_overhang_mm"]) > _DATUM_MM:
        warnings.append("BEARING_OVERHANG")
    if remaining <= FACT_AGREEMENT_MM:
        warnings.append("AT_AXIAL_LIMIT")
    if mount.gimbal and mount.gimbal.flat_back_interference:
        warnings.append("EMPTY_MOUNT_ONLY")
    accessory = dict(
        purpose="ASSUMED_FASTENER", thread=req.thread, length_mm=req.underhead_mm,
        head_diameter_mm=req.head_diameter_mm, head_height_mm=req.head_height_mm,
        quantity=1, basis="PREVIEW_ASSUMPTION",
    )
    return dict(
        **common, geometry_status="CONDITIONAL", frame=frame, pose=_pose(origin, rotation),
        installation_face=req.installation_face, screw_pose=_pose(screw), screw_axis="-Z",
        grid=list(req.grid) if req.grid is not None else None,
        hole_uv_mm=list(req.hole_uv_mm) if req.hole_uv_mm is not None else None,
        accessories=[accessory], checks=checks, warnings=warnings, missing=[],
    )
