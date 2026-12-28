"""Local fork contact checks for the tube support chain."""

from math import hypot

from ..mechanical.model import RoundBaseV1
from .catalog import KBoard, KClamp, KHolder
from .geometry import Pose, YawBox, overlap_depth, q_conj, rotate, yaw_quaternion

_CONTACT_EPS = 1e-8
_SCREW_BASE_TOLERANCE_MM = 1e-7


def fork_on_board(board: KBoard, fork: KClamp, axis_xy, hole_xy) -> bool:
    """Check the shoulder, actual yawed fork footprint and known screw head for this hole."""
    g = fork.fork
    x, y = axis_xy
    u, v = hole_xy
    if min(x, y, board.size_x_mm - x, board.size_y_mm - y) < g.shoulder_diameter_mm / 2:
        return False
    radius = (g.screw_head_diameter_mm or float(g.thread[1:])) / 2
    if min(u, v, board.size_x_mm - u, board.size_y_mm - v) < radius:
        return False
    frame = Pose((x, y, 0.), yaw_quaternion((u - x, v - y)))
    for body in (g.body, g.arm_solid_mm):
        if body is not None:
            lo_x, lo_y, _, hi_x, hi_y, _ = YawBox("fork", body.min_mm, body.max_mm, frame).bounds
            if min(lo_x, lo_y, board.size_x_mm - hi_x, board.size_y_mm - hi_y) < -_CONTACT_EPS:
                return False
    return True


def _cylinder_box(box: YawBox, xy: tuple[float, float], radius: float, low: float, high: float) -> bool:
    """Check a vertical cylinder against a yaw-only box."""
    x, y, _ = rotate(q_conj(box.pose.rotation), (xy[0] - box.pose.position[0], xy[1] - box.pose.position[1], 0.))
    dx = max(box.lo[0] - x, x - box.hi[0], 0.)
    dy = max(box.lo[1] - y, y - box.hi[1], 0.)
    bottom, top = box.z_range()
    return min(high, top) - max(low, bottom) > _CONTACT_EPS and radius - hypot(dx, dy) > _CONTACT_EPS


def fork_contact(holder: KHolder, fork: KClamp, axis_xy: tuple[float, float],
                 hole_xy: tuple[float, float]) -> tuple[str, ...]:
    """Return local outline uncertainties or raise with the reason for known interference.

    Inputs are board-plane coordinates in mm. The stepped holder is upright at yaw zero.
    The fork is seated at the same axis, with its slot directed at the hole.
    """
    g = fork.fork
    base = holder.base if isinstance(holder.base, RoundBaseV1) else holder.round_base
    if base is None:
        raise ValueError("CLAMP_INTERFACE_MISMATCH")
    direction = (hole_xy[0] - axis_xy[0], hole_xy[1] - axis_xy[1])
    along = hypot(*direction)
    if along < (base.diameter_mm + float(g.thread[1:])) / 2 - _SCREW_BASE_TOLERANCE_MM:
        raise ValueError("SCREW_BASE_INTERFERENCE")
    if not (holder.knob_solid_mm or holder.tool_space_mm or g.arm_solid_mm or g.contact_thickness_mm):
        return ()

    holder_pose = Pose((*axis_xy, 0.))
    fork_pose = Pose(holder_pose.position, yaw_quaternion(direction))
    length = g.body.max_mm[0]
    back = min(0., g.slot_end_mm + g.slot_width_mm / 2 - length)
    outline = YawBox("fork", (back, g.body.min_mm[1], 0.),
                     (length, g.body.max_mm[1], g.contact_thickness_mm or g.shoulder_height_mm), fork_pose)
    arm = g.arm_solid_mm
    solid = YawBox("fork", arm.min_mm, arm.max_mm, fork_pose) if arm else None
    screw = []
    if (seat := g.screw_seat_height_mm) is not None:
        screw.append((float(g.thread[1:]) / 2, 0., seat))
        if g.screw_head_diameter_mm is not None and g.screw_head_height_mm is not None:
            screw.append((g.screw_head_diameter_mm / 2, seat, seat + g.screw_head_height_mm))

    uncertainties = []
    for region, label in ((holder.knob_solid_mm, "KNOB"), (holder.tool_space_mm, "LOCK_TOOL")):
        if region is None:
            continue
        box = YawBox("holder", region.min_mm, region.max_mm, holder_pose)
        if ((solid is not None and overlap_depth(box, solid) > _CONTACT_EPS)
                or any(_cylinder_box(box, hole_xy, *shape) for shape in screw)):
            raise ValueError(label + "_INTERFERENCE")
        if overlap_depth(box, outline) > _CONTACT_EPS:
            uncertainties.append(label + "_OUTLINE_OVERLAP")

    for diameter, height in ((base.diameter_mm, base.thickness_mm), (holder.tube_diameter_mm, holder.height_mm)):
        radius = diameter / 2
        if ((solid is not None and _cylinder_box(solid, axis_xy, radius, 0., height))
                or any(min(height, top) - low > _CONTACT_EPS and radius + r - along > _CONTACT_EPS
                       for r, low, top in screw)):
            raise ValueError("CLAMP_HOLDER_INTERFERENCE")
    return tuple(uncertainties)
