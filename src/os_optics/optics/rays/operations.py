"""Kernel operations available to the physical models of a trace."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .packet import _Packet
from .records import TraceObserver
from .scheduler import TraceScheduler

if TYPE_CHECKING:
    from .tracer import Tracer


class PacketOperations:
    """Packet lifecycle, surface dispatch and the active recorder and scheduler."""

    recorder: TraceObserver | None
    schedule: TraceScheduler[_Packet]

    def __init__(self, tracer: Tracer) -> None:
        self.advance_group = tracer._advance_group
        self.close_segment = tracer._close_segment
        self.end_event = tracer._end_event
        self.enqueue = tracer._enqueue
        self.finish = tracer._finish
        self.geometry_orders = tracer._geometry_orders
        self.interact = tracer._interact
        self.interaction_limit = tracer._interaction_limit
        self.leg_end = tracer._leg_end
        self.segment = tracer._segment
        self.spawn = tracer._spawn
        self.taken_before = tracer._taken_before


@dataclass
class BoxBudget:
    """Remaining cell and stretch tests on one path, shared by surface and region bounds."""

    remaining: int

    def take(self, count: int) -> bool:
        """Admit only complete batches. A partial grid cannot prove the bound."""
        if count > self.remaining:
            return False
        self.remaining -= count
        return True


class TraceAccounting:
    """Book power and diagnostics in the current trace, including one interaction's attributed losses."""

    def boxes(self, pk: _Packet, limit: int) -> BoxBudget:
        """Start each branch with a fresh allowance. Repeated visits on that path draw from the same one."""
        if pk.path_id not in self._boxes:
            self._boxes[pk.path_id] = BoxBudget(limit)
        return self._boxes[pk.path_id]

    def __init__(self, tracer: Tracer) -> None:
        self._boxes: dict[str, BoxBudget] = {}
        self.children_W = 0.0
        self.losses: dict[str, float] = {}
        self.detail = ""
        self.unknown_left = 0
        self.gaussian_reported: set[tuple[str, str]] = set()
        self.diffractive_reported: set[tuple[object, ...]] = set()
        #: (surface id, wavelength) of the diffractive faces behind which a beam's power is only bounded.
        self.diffractive_open: set[tuple[str, float]] = set()
        self.branch = tracer._branch
        self.clipped_branch = tracer._clipped_branch
        self.extinction = tracer._extinction
        self.flow = tracer._flow
        self.geometric_cut = tracer._geometric_cut
        self.hit_field = tracer._hit_field
        self.hit_taken = tracer._hit_taken
        self.issue = tracer._issue
        self.leave_out = tracer._leave_out
        self.live_coating = tracer._live_coating
        self.negligible = tracer._negligible
        self.negligible_level = tracer._negligible_level
        self.not_computed = tracer._not_computed
        self.power_not_computed = tracer._power_not_computed
        self.record_hit = tracer._record_hit
        self.record_interaction_loss = tracer._record_interaction_loss
        self.report_clip = tracer._report_clip
        self.report_gaussian_state = tracer._report_gaussian_state
        self.spent = tracer._spent
