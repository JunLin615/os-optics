"""Compose one stage with a reviewed adapter or an empty output face, without changing its catalog."""

from math import sqrt

from .kernel.geometry import IDENTITY, q_mul, q_normalize, yaw_quaternion
from .kernel.translation_stage import (
    EMPTY_STAGE,
    VIRTUAL_PLATE,
    StagePayload,
    _number,
    _rotate,
    payload_box,
    stage_m6_indices,
    stage_taps,
)
from .mechanical.model import DetectorAdapterIdentityV1
from .translation_stage_plan import TranslationStagePlanner, _digest, _encode, parse_stage_json


def _plate(planner, adapter):
    part = DetectorAdapterIdentityV1.model_validate(adapter)
    incumbent = planner.document.identity(part.opensci_sku)
    if incumbent is not None and incumbent != part:
        raise ValueError("COMPONENT_IDENTITY_CONFLICT")
    if part.stage_clearance_diameter_mm < 6:
        raise ValueError("STAGE_THREAD_MISMATCH")
    width, height, thickness = part.overall_size_mm
    x, y = part.mounting_pitch_mm
    holes = tuple((i * x / 2, j * y / 2) for i in (-1, 1) for j in (-1, 1))
    low, high = (-width / 2, -height / 2, 0), (width / 2, height / 2, thickness)
    profile = part.collision
    if profile is None:
        if planner.document.schema_version == "1.3":
            raise ValueError("ADAPTER_COLLISION_REQUIRED")
    else:
        if profile.mode == "unverified":
            raise ValueError("ADAPTER_COLLISION_UNVERIFIED")
        # Both the actual dimensions and the directional rounding of the local profile matter.
        low = tuple(map(min, low, profile.bounds_mm[:3]))
        high = tuple(map(max, high, profile.bounds_mm[3:]))
    return StagePayload(part.opensci_sku, thickness, holes, (low, high)), part


def _adapter_pose(part, load, stage, placement, ports, selected):
    # The output point already includes every parent translation and the rotated reference offset.
    center = placement["output_mm"]
    yaw = placement["yaw_deg"]
    rotation = yaw_quaternion(_rotate((1, 0, 0), yaw)[:2])
    local = IDENTITY if stage.output_normal == "+Z" else (sqrt(0.5), -sqrt(0.5), 0, 0)
    bounds = payload_box(center, placement["normal"], yaw, load.bounds)
    overhang = [max(0.0, (size - span) / 2) for size, span in zip(part.overall_size_mm[:2], stage.output_size_mm)]
    if any(overhang):
        placement["warnings"].append("PAYLOAD_OVERHANG")
    placement["warnings"].append("DETECTOR_ATTACHMENT_UNVERIFIED")
    return dict(
        sku=load.sku, position_mm=list(center), quaternion_wxyz=list(q_normalize(q_mul(rotation, local))),
        overall_size_mm=list(part.overall_size_mm), outer_face_mm=list(placement["anchor_mm"]),
        hole_uv_mm=list(map(list, load.holes_uv_mm)), tap_keys=[ports[i]["key"] for i in selected],
        holes_mm=[list(ports[i]["position_mm"]) for i in selected], bounds_mm=[*bounds[0], *bounds[1]],
        overhang_mm=overhang, radial_clearance_mm=(part.stage_clearance_diameter_mm - 6) / 2,
        detector_attachment="UNVERIFIED", counterbore_side="OUTWARD",
    )


def _output_ports(stage, placement, load, occupied):
    taps = stage_taps(stage.output_taps, stage.output_taps_uv_mm, stage.output_thread)
    ports = [
        dict(key=f"output.tap.{i}", uv_mm=list(uv), thread=thread, position_mm=list(position))
        for i, ((uv, thread), position) in enumerate(zip(taps, placement["taps_mm"], strict=True), 1)
    ]
    selected = stage_m6_indices(taps, load.holes_uv_mm)
    if not isinstance(occupied, list) or any(
        not isinstance(point, list) or len(point) != 2 or not all(map(_number, point)) for point in occupied
    ):
        raise ValueError("INVALID_OUTPUT_HOLES")
    taken = set(map(tuple, occupied))
    if len(taken) != len(occupied) or not taken <= {uv for uv, _ in taps}:
        raise ValueError("INVALID_OUTPUT_HOLES")
    if any(taps[i][0] in taken for i in selected):
        raise ValueError("OUTPUT_HOLE_OCCUPIED")
    return ports, selected


def solve_stage(mechanical: bytes, request: dict, *, adapter: dict | None = None) -> dict:
    """Use an independently authenticated identity supplied by the caller, never geometry from the request.

    The payload field names the adapter, EMPTY, or the legacy virtual plate. Occupied output UVs
    belong to a specified stage. Board holes remain independent and use board grid indices.
    """
    if not isinstance(request, dict) or any(not isinstance(key, str) for key in request):
        raise ValueError("INVALID_REQUEST")
    choices = parse_stage_json(_encode(request))
    fields = choices.get("select", choices)
    if not isinstance(fields, dict):
        raise ValueError("INVALID_REQUEST")
    planner = TranslationStagePlanner(mechanical)
    if adapter is None and fields.get("payload") == VIRTUAL_PLATE.sku:
        return planner.plan(choices)
    load, part = (EMPTY_STAGE, None) if adapter is None else _plate(planner, adapter)
    if fields.get("payload") != load.sku:
        raise ValueError("INVALID_PAYLOAD")
    occupied = fields.pop("occupied_output_uv_mm", [])
    if occupied and not fields.get("stage_sku"):
        raise ValueError("OUTPUT_OCCUPANCY_REQUIRES_STAGE")
    snapshot = planner._snapshot(choices, load)
    snapshot.update(schema_version="1.1", request=parse_stage_json(_encode(request)), status="INCOMPLETE",
                    physical_fit="UNVERIFIED")
    placement = snapshot["placement"]
    stage = planner.catalog.member(placement["stage_sku"]).translation_stage
    ports, selected = _output_ports(stage, placement, load, occupied)
    snapshot["output_taps"] = ports
    if part:
        snapshot["adapter_sha256"] = _digest(adapter)
        snapshot["adapter"] = _adapter_pose(part, load, stage, placement, ports, selected)
        snapshot["unverified"].append("DETECTOR_ATTACHMENT")
    return {**snapshot, "digest": _digest(snapshot)}


def reopen_stage(mechanical: bytes, saved: dict, request: dict, *, adapter: dict | None = None) -> dict:
    """Replay with the original external references, including plate dimensions and the requested position."""
    current = solve_stage(mechanical, request, adapter=adapter)
    if _encode(saved) != _encode(current):
        raise ValueError("STALE_OR_INCONSISTENT_STAGE_PLAN")
    return current
