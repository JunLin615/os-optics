"""Checks for the nominal centred, upright configuration of a cube platform."""

from __future__ import annotations

import math
from typing import Any

from ..mechanical.model import FACT_BASES, MountIdentityV1, OpticShapeV1
from .beam import cube_ports
from .catalog import KMount, OpticMechanicsV1
from .geometry import Pose, Quat, YawBox, add, q_conj, q_mul, rotate, scale, segment_box_hit, snap_vec, yaw_quaternion
from .models import PortRequest

SEAT_TOLERANCE_MM = 1e-5
AXIS_TOLERANCE = 1e-6


def cube_seat_details(mount: KMount, optic: OpticMechanicsV1, rotation: Quat,
                      ports: tuple[PortRequest, ...]) -> tuple[str | None, dict[str, Any]]:
    """Check nominal geometry and outward port centre lines in the mount frame.

    Catalog visual proxies carry no verified solid geometry unless explicitly marked with a factual visual basis.
    Even a clear centre line gives no conclusion about the beam footprint, the clamp or screw engagement.
    """

    seat = mount.cube_seat
    assert seat is not None
    half = optic.size_mm / 2
    body = optic.visual[0]
    if (optic.shape is not OpticShapeV1.CUBE or abs(optic.size_mm - mount.holds.size_mm) > SEAT_TOLERANCE_MM
            or len(optic.visual) != 1 or body.kind != "BOX"
            or math.dist(body.min_mm, (-half, -half, -half)) > SEAT_TOLERANCE_MM
            or math.dist(body.max_mm, (half, half, half)) > SEAT_TOLERANCE_MM):
        return "CUBE_SEAT_GEOMETRY", {}
    if seat.groove_width_mm is not None and optic.size_mm > seat.groove_width_mm + SEAT_TOLERANCE_MM:
        return "CUBE_SEAT_GROOVE_WIDTH", {}
    axis = rotate(rotation, (0., 0., 1.))
    up = rotate(rotation, (0., 1., 0.))
    if abs(axis[2]) > AXIS_TOLERANCE or math.dist(up, (0., 0., 1.)) > AXIS_TOLERANCE:
        return "CUBE_SEAT_ORIENTATION", {}
    relative = q_mul(q_conj(yaw_quaternion(axis[:2])), rotation)
    centre = (0., 0., mount.centre_height_mm)
    solids = []
    if mount.basis_of("visual") in FACT_BASES:
        solids = [YawBox(mount.identity, v.min_mm, v.max_mm, Pose((0., 0., 0.)))
                  for v in mount.visual if v.kind == "BOX"]
    lo, hi = mount.envelope.min_mm, mount.envelope.max_mm
    reach = math.dist(lo, hi) + max(math.dist(centre, lo), math.dist(centre, hi)) + optic.size_mm
    results = []
    for port in ports or cube_ports(optic.size_mm):
        point = add(centre, rotate(relative, port.point_mm))
        propagation = rotate(relative, port.direction)
        outward = scale(propagation, -1.) if port.port_id == "IN" else propagation
        face = tuple(coordinate - centre[i] for i, coordinate in enumerate(point))
        leaves_side = any(abs(abs(face[i]) - half) <= SEAT_TOLERANCE_MM and face[i] * outward[i] > 0 for i in (0, 1))
        if (not leaves_side or max(map(abs, face)) > half + SEAT_TOLERANCE_MM
                or point[2] <= seat.support_height_mm + SEAT_TOLERANCE_MM or abs(outward[2]) > AXIS_TOLERANCE):
            return "CUBE_SEAT_PORT_DIRECTION", {"port_id": port.port_id}
        end = add(point, scale(outward, reach))
        if any(segment_box_hit(point, end, box) for box in solids):
            return "CUBE_SEAT_PORT_BLOCKED", {"port_id": port.port_id}
        results.append({"port_id": port.port_id, "point_in_mount_mm": list(snap_vec(point)),
                        "direction_in_mount": list(snap_vec(propagation)), "clearance": "NOT_RUN"})
    return None, {**seat.model_dump(exclude_none=True), "ports": results,
                  "intrusion_status": "DETECTED" if seat.intrusion_mm else "NOT_DETECTED",
                  "port_geometry": "PUBLISHED" if ports else "NOMINAL_CUBE",
                  "centre_height_mm": mount.centre_height_mm, "post_thread": mount.post_thread,
                  "datum_alignment": "NOT_RUN", "drill_span": "MISSING_DRILL_SPAN", "locking": "NOT_RUN"}


def cube_contact_datums(mount: KMount | MountIdentityV1, edge_mm: float) -> tuple[Pose, Pose]:
    """Coincident optic and mount seat frames at the nominal bottom-face centre."""

    assert mount.cube_seat is not None
    return Pose((0., -edge_mm / 2, 0.), (0.5, -0.5, -0.5, -0.5)), Pose((0., 0., mount.cube_seat.support_height_mm))
