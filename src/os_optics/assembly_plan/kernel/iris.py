"""Nominal placement of one adjustable iris in the breadboard frame."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import ConfigDict, StrictInt, field_validator

from ..._vendor.shared_contracts.base import StrictContractModel
from .catalog import KBoard, KClamp, KernelCatalog
from .geometry import AXIS_NORM_TOL
from .resolve import _hole_xy
from .tube_clamp import Pair, Positive, Vector
from .tube_contact import fork_contact

Hole = tuple[StrictInt, StrictInt]

_DEFAULT_ORIGIN_MM = (100., 100., 105.)
_REFERENCE_STUD_LENGTH_MM = 10.
_REFERENCE_STUD_PROJECTION_MM = 5.
_SLOT_TOLERANCE_MM = 1e-9
_AXIAL_ROUNDOFF_MM = 1e-12
_INSERTION_RANK_DIGITS = 12


class IrisRequest(StrictContractModel):
    model_config = ConfigDict(strict=True)

    board_sku: str
    fork_sku: str
    iris_sku: str | None = None
    post_sku: str | None = None
    holder_sku: str | None = None
    origin_mm: Vector = _DEFAULT_ORIGIN_MM
    axis: Vector = (1., 0., 0.)
    opening_diameter_mm: Positive
    hole: Hole | None = None
    occupied: tuple[Hole, ...] = ()
    stud_mode: Literal["REFERENCE", "REPLACEMENT"] = "REFERENCE"
    stud_length_mm: Positive | None = None
    stud_projection_mm: Positive | None = None

    @field_validator("stud_length_mm", "stud_projection_mm", mode="before")
    @classmethod
    def _positive_stud_dimension(cls, value):
        if value is not None and (type(value) not in (int, float) or not 0 < value < math.inf):
            raise ValueError("INVALID_STUD")
        return value


class IrisPlacement(StrictContractModel):
    """Nominal trial geometry. Engagement is an insertion distance."""

    model_config = ConfigDict(strict=True)

    iris_sku: str
    post_sku: str
    holder_sku: str
    fork_sku: str
    board_sku: str
    optic_mm: Vector
    axis: Vector
    post_top_mm: Vector
    opening_diameter_mm: Positive
    insertion_mm: float
    insertion_range_mm: Pair
    hole: Hole
    hole_xy_mm: Pair
    yaw_deg: float
    stud_length_mm: Positive
    stud_projection_mm: Positive
    post_engagement_mm: Positive
    core_clearance_mm: Positive
    contact_uncertainties: tuple[str, ...]


def _stud_dimensions(request: IrisRequest) -> tuple[float, float]:
    length, projection = request.stud_length_mm, request.stud_projection_mm
    if request.stud_mode == "REFERENCE":
        if length is not None or projection is not None:
            raise ValueError("INVALID_STUD")
        # The #08 STEP pose is a rejection probe, independent of the selected post.
        return _REFERENCE_STUD_LENGTH_MM, _REFERENCE_STUD_PROJECTION_MM
    if length is None or projection is None or not 0 < projection < length:
        raise ValueError("INVALID_STUD")
    return length, projection


def _reachable_holes(request: IrisRequest, board: KBoard, fork: KClamp):
    g = fork.fork
    x, y, _ = request.origin_mm
    nx, ny = board.hole_count
    radius = max(g.shoulder_diameter_mm / 2,
                 math.hypot(g.body.max_mm[0] - g.body.min_mm[0], g.body.max_mm[1] - g.body.min_mm[1]))
    if board.thread != g.thread or min(x, y, board.size_x_mm - x, board.size_y_mm - y) < radius:
        return []
    if g.screw_head_diameter_mm is not None and g.screw_head_diameter_mm <= g.slot_width_mm:
        return []
    occupied = set(request.occupied)
    holes = (request.hole,) if request.hole is not None else ((i, j) for i in range(nx) for j in range(ny))
    middle = (g.slot_start_mm + g.slot_end_mm) / 2
    options = []
    for hole in holes:
        if hole in occupied or not (0 <= hole[0] < nx and 0 <= hole[1] < ny):
            continue
        hx, hy = _hole_xy(board, *hole)
        distance = math.hypot(hx - x, hy - y)
        if (distance > _SLOT_TOLERANCE_MM
                and g.slot_start_mm - _SLOT_TOLERANCE_MM <= distance <= g.slot_end_mm + _SLOT_TOLERANCE_MM):
            options.append((abs(distance - middle), hole, (hx, hy)))
    return sorted(options)


def place_iris_chain(request: IrisRequest, catalog: KernelCatalog) -> IrisPlacement:
    """Find a feasible iris, support, replacement stud and board fixation."""
    opening = request.opening_diameter_mm
    irises = [view for view in catalog.irises
             if request.iris_sku in (None, view.identity)
             and view.iris.aperture_range_mm[0] <= opening <= view.iris.aperture_range_mm[1]]
    if not irises:
        raise ValueError("APERTURE_OUT_OF_RANGE")
    axis = request.axis
    if axis[2] != 0 or not math.isclose(math.hypot(*axis), 1., rel_tol=0., abs_tol=AXIS_NORM_TOL):
        raise ValueError("HORIZONTAL_UNIT_AXIS_REQUIRED")

    fork = catalog.member(request.fork_sku)
    if not isinstance(fork, KClamp):
        raise ValueError("NO_REACHABLE_FREE_HOLE")

    supports = []
    x, y, z = request.origin_mm
    for view in irises:
        top = z - view.iris.centre_height_mm
        for post in catalog.posts:
            if request.post_sku not in (None, post.identity):
                continue
            for holder in catalog.holders:
                if request.holder_sku not in (None, holder.identity) or post.diameter_mm != holder.post_diameter_mm:
                    continue
                paired = holder.paired(post, fork)
                if paired is None:
                    continue
                low, high = paired.insertion_min_mm, paired.insertion_max_mm
                depth = paired.height_mm + post.length_mm - top
                # The inclusive boundaries can differ by a few ulps after subtracting the centre height.
                if not low - _AXIAL_ROUNDOFF_MM <= depth <= high + _AXIAL_ROUNDOFF_MM:
                    continue
                depth = min(max(depth, low), high)
                rank = (view.iris.aperture_range_mm[1], -round(min(depth - low, high - depth), _INSERTION_RANK_DIGITS),
                        post.length_mm, paired.height_mm, post.identity, paired.identity, view.identity)
                supports.append((rank, view, post, paired, top, depth))
    if not supports:
        raise ValueError("HEIGHT_OUT_OF_RANGE")

    length, projection = _stud_dimensions(request)
    engagement = length - projection
    clear = [candidate for candidate in supports
             if candidate[1].iris.first_contact_mm - projection > _AXIAL_ROUNDOFF_MM]
    if not clear:
        raise ValueError("STUD_AXIAL_INTERFERENCE")
    if request.stud_mode == "REFERENCE":
        raise ValueError("INVALID_STUD")

    compatible = [
        candidate for candidate in clear
        if candidate[2].top_stud_removable is True
        and candidate[2].upper_tapped_thread == "M4"
        and candidate[2].upper_thread_marked_depth_mm is not None
    ]
    if not compatible:
        raise ValueError("INVALID_STUD")
    usable = []
    for candidate in compatible:
        post = candidate[2]
        if (engagement < post.length_mm and engagement <= post.upper_thread_marked_depth_mm
                and (post.upper_effective_thread_depth_mm is None or engagement <= post.upper_effective_thread_depth_mm)):
            usable.append(candidate)
    if not usable:
        raise ValueError("POST_STUD_DEPTH_EXCEEDED")

    board = catalog.member(request.board_sku)
    if not isinstance(board, KBoard):
        raise ValueError("NO_REACHABLE_FREE_HOLE")
    holes = _reachable_holes(request, board, fork)
    for _, view, post, holder, top, depth in sorted(usable, key=lambda candidate: candidate[0]):
        fixation = None
        for _, hole, xy in holes:
            try:
                doubts = fork_contact(holder, fork, (x, y), xy)
            except ValueError:
                continue
            if fixation is None or not doubts:
                fixation = (hole, xy, doubts)
            if not doubts:
                break
        if fixation is not None:
            hole, xy, doubts = fixation
            return IrisPlacement(
                iris_sku=view.identity, post_sku=post.identity, holder_sku=holder.identity,
                fork_sku=fork.identity, board_sku=board.identity, optic_mm=request.origin_mm,
                axis=axis, post_top_mm=(x, y, top), opening_diameter_mm=opening,
                insertion_mm=depth, insertion_range_mm=(holder.insertion_min_mm, holder.insertion_max_mm),
                hole=hole, hole_xy_mm=xy, yaw_deg=math.degrees(math.atan2(xy[1] - y, xy[0] - x)),
                stud_length_mm=length, stud_projection_mm=projection, post_engagement_mm=engagement,
                core_clearance_mm=view.iris.first_contact_mm - projection, contact_uncertainties=doubts,
            )
    raise ValueError("NO_REACHABLE_FREE_HOLE")
