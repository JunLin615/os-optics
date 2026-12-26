"""Single horizontal tube on a stepped support. Positions in the board frame, in mm."""
from __future__ import annotations

import math
from typing import Annotated, Literal

from pydantic import Field, StrictBool, StrictFloat, StrictInt

from ..._vendor.shared_contracts.base import StrictContractModel
from .catalog import KClamp, KLensTube, KTubeClamp, KernelCatalog
from .geometry import AXIS_NORM_TOL, _SNAP_DIGITS
from .lens_seat import LensProfile
from .lens_tube import LensTubeFit, solve_lens_tube

Vector = tuple[StrictFloat, StrictFloat, StrictFloat]
Pair = tuple[StrictFloat, StrictFloat]
Index = Annotated[StrictInt, Field(ge=0)]
Hole = tuple[Index, Index]
Positive = Annotated[StrictFloat, Field(gt=0)]

_DEFAULT_SCREW_LENGTH_MM = 8.
_DEFAULT_HEAD_HEIGHT_MM = 4.
_DEFAULT_HEAD_DIAMETER_MM = 7.


class TubeRequest(StrictContractModel):
    """Preserve the design origin and the one global transform; never move a lens to fit a post."""

    optical_sku: str
    tube_sku: str
    clamp_sku: str
    board_sku: str
    fork_sku: str
    post_sku: str | None = None
    holder_sku: str | None = None
    origin_mm: Vector
    axis: Vector = (1., 0., 0.)
    translation_mm: Vector = (0., 0., 0.)
    rotation_deg: StrictFloat = 0.
    a_mm: StrictFloat | None = None
    flipped: StrictBool = False
    post_xy_mm: Pair | None = None
    center_mm: StrictFloat | None = None
    end_keepouts_mm: Pair = (0., 0.)
    radial_obstacles_mm: tuple[Pair, ...] = ()
    hole: Hole | None = None
    occupied: tuple[Hole, ...] = ()
    remove_stud: StrictBool = True
    fastening: Literal["M4_THROUGH"] = "M4_THROUGH"
    screw_length_mm: Positive = _DEFAULT_SCREW_LENGTH_MM
    head_height_mm: Positive = _DEFAULT_HEAD_HEIGHT_MM
    head_diameter_mm: Positive = _DEFAULT_HEAD_DIAMETER_MM


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b, strict=True))


def _shift(origin, axis, length):
    return tuple(x + length * v for x, v in zip(origin, axis, strict=True))


def frame(req: TubeRequest) -> tuple[Vector, Vector]:
    if req.axis[2] != 0 or not math.isclose(math.hypot(*req.axis), 1., abs_tol=AXIS_NORM_TOL):
        raise ValueError("HORIZONTAL_UNIT_AXIS_REQUIRED")
    theta = math.radians(req.rotation_deg)
    c, s = math.cos(theta), math.sin(theta)

    def rotate(v):
        x, y, z = v
        return (c * x - s * y, s * x + c * y, z)

    return _shift(rotate(req.origin_mm), req.translation_mm, 1.), rotate(req.axis)


def locate(req: TubeRequest, tube: KLensTube, clamp: KTubeClamp, profile: LensProfile):
    body, jaw = tube.tube, clamp.clamp
    if jaw.clamp_inner_diameter_mm != body.outer_diameter_mm:
        raise ValueError("TUBE_DIAMETER_MISMATCH")
    if not jaw.body_thickness_mm:
        raise ValueError("CLAMP_WIDTH_UNKNOWN")
    left, right = req.end_keepouts_mm
    if min(left, right) < 0:
        raise ValueError("NEGATIVE_KEEPOUT")
    half = jaw.body_thickness_mm / 2
    lo, hi = round(left + half, _SNAP_DIGITS), round(body.length_mm - right - half, _SNAP_DIGITS)
    if lo > hi:
        raise ValueError("NO_CLAMP_INTERVAL")
    intervals = [(lo, hi)]
    for a, b in req.radial_obstacles_mm:
        if not 0 <= a < b <= body.length_mm:
            raise ValueError("INVALID_TUBE_OBSTACLE")
        limit, resume = round(a - half, _SNAP_DIGITS), round(b + half, _SNAP_DIGITS)
        intervals = [(x, y) for lft, rgt in intervals
                     for x, y in ((lft, min(rgt, limit)), (max(lft, resume), rgt)) if x <= y]
    if not intervals:
        raise ValueError("NO_CLAMP_INTERVAL")
    lo, hi = min(intervals, key=lambda pair: (pair[0] - pair[1], abs(sum(pair) - body.length_mm), pair[0]))
    fit = solve_lens_tube(body, profile, mode="DUAL_RING", a_mm=req.a_mm, flipped=req.flipped)
    origin, axis = frame(req)
    center = req.center_mm
    if req.post_xy_mm is not None:
        dx, dy = _sub(req.post_xy_mm, origin[:2])
        if round(dx * axis[1] - dy * axis[0], _SNAP_DIGITS) != 0:
            raise ValueError("POST_OFF_AXIS")
        fixed = dx * axis[0] + dy * axis[1] + fit.origin_s_mm
        if center is not None and round(center, _SNAP_DIGITS) != round(fixed, _SNAP_DIGITS):
            raise ValueError("CONFLICTING_CLAMP_POSITION")
        center = fixed
    center = round((lo + hi) / 2 if center is None else center, _SNAP_DIGITS)
    region = next((pair for pair in intervals if pair[0] <= center <= pair[1]), None)
    if region is None:
        raise ValueError(f"CLAMP_OUT_OF_RANGE: {center} outside {intervals}")
    start = _shift(origin, axis, -fit.origin_s_mm)
    xyz = _shift(start, axis, center)
    if req.post_xy_mm is not None:
        xyz = (*req.post_xy_mm, xyz[2])
    return fit, origin, axis, start, xyz, center, region


def _screw(req: TubeRequest, clamp: KTubeClamp) -> tuple[float, float]:
    jaw = clamp.clamp
    if not req.remove_stud:
        raise ValueError("STUD_NOT_REMOVED")
    seat = jaw.mounting_lower_cylinder_span_cad_mm
    if ("counterbore", "M4") not in {(h.kind, h.spec) for h in jaw.mounting_holes or ()}:
        raise ValueError("MISSING_M4_COUNTERBORE")
    through = jaw.mounting_clearance_diameter_cad_mm
    recess = jaw.mounting_counterbore_diameter_cad_mm
    if seat is None or through is None or recess is None:
        raise ValueError("SCREW_SEAT_UNKNOWN")
    if not 4. <= through < req.head_diameter_mm <= recess:
        raise ValueError("HEAD_SEAT_MISMATCH")
    extension = round(req.screw_length_mm - seat, _SNAP_DIGITS)
    clearance = round(jaw.centre_height_mm - jaw.clamp_inner_diameter_mm / 2 - seat - req.head_height_mm, _SNAP_DIGITS)
    if extension <= 0 or clearance < 0:
        raise ValueError("SCREW_INTERFERENCE_OR_NO_REACH")
    return extension, clearance


def support_candidates(req: TubeRequest, catalog: KernelCatalog, clamp: KTubeClamp, fork: KClamp, top: float):
    extension, clearance = _screw(req, clamp)
    options = []
    for post in catalog.posts:
        if req.post_sku is not None and post.identity != req.post_sku:
            continue
        if not post.top_stud_removable or post.upper_tapped_thread != "M4":
            continue
        limits = (post.upper_thread_marked_depth_mm, post.upper_effective_thread_depth_mm)
        if extension >= post.length_mm or any(limit is not None and extension > limit for limit in limits):
            continue
        for holder in catalog.holders:
            if req.holder_sku is not None and holder.identity != req.holder_sku:
                continue
            paired = holder.paired(post, fork)
            if paired is None or post.diameter_mm != paired.post_diameter_mm:
                continue
            depth = round(paired.height_mm + post.length_mm - top, _SNAP_DIGITS)
            low, high = round(paired.insertion_min_mm, _SNAP_DIGITS), round(paired.insertion_max_mm, _SNAP_DIGITS)
            if low <= depth <= high:
                rank = (-round(min(depth - low, high - depth), _SNAP_DIGITS), post.length_mm, paired.height_mm,
                        post.identity, paired.identity)
                options.append((rank, post, paired, depth))
    if not options:
        raise ValueError("NO_COMPATIBLE_POST_HOLDER")
    for _, post, holder, depth in sorted(options, key=lambda item: item[0]):
        yield post, holder, depth, extension, clearance


class TubePlacement(StrictContractModel):
    """Derived values, checked on every reopen. No purchasing authority."""

    optical_sku: str
    tube_sku: str
    clamp_sku: str
    post_sku: str
    holder_sku: str
    fork_sku: str
    board_sku: str
    optic_mm: Vector
    tube_start_mm: Vector
    clamp_center_mm: Vector
    post_top_mm: Vector
    axis: Vector
    a_mm: float
    flipped: bool
    fit: LensTubeFit
    center_mm: float
    center_range_mm: Pair
    insertion_mm: float
    insertion_range_mm: Pair
    hole: Hole
    hole_xy_mm: Pair
    yaw_deg: float
    contact_uncertainties: tuple[str, ...]
    screw_reach_mm: float
    head_clearance_mm: float
    head_diameter_mm: float
    head_height_mm: float
    screw_length_mm: float
