"""Optional observations of an extended emitter trace, independent of the display paths.

``SampleHistory`` selects the evidence to keep. ``HistoryTracer`` uses the ordinary sample tracer for every
decision and reads its packets at launch, at a physical interaction, on crossing a monitor and at termination.
Each sample drains all its branches before the next launch, and each packet runs to completion. Thus a summary
can count distinct launches and paths of one spectral line by remembering only the latest one of each.

A packet's lineage gives the ordered physical interactions up to a crossing. Children inherit the same prefix,
including the *cursor* of each selected monitor when they split. No parent crossing is emitted a second time.
A new crossing points to its predecessor, which is then no longer a last crossing even if the parent has ended.
Only a representative or an explicit event history needs the physical states at intermediate points.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from types import MappingProxyType
from typing import Any

from ...scene.model import SurfaceG
from ..surfaces import Hits
from .packet import _Packet
from .records import MAX_INTERACTIONS, REFLECTION_EVENTS, SINK_PATH_LIMIT
from .sampled import SampledRows, SampleTracer
from .scheduler import BRANCH_NOT_TRACED

# Keep recorder output separate from the line's internal, tuple-keyed untraced branch data.
_LINE_FIELDS = ("source_id", "owner_id", "spectral_index", "wavelength_nm", "emitted_W", "weight_W",
                "sample_count", "seed", "launched", "medium_unknown")

# Neutral-density attenuators have their own reflected branch. A thin transmitting element can change the ray.
_REFLECT = REFLECTION_EVENTS | {"attenuator_reflect"}
_TRANSMIT = {"refract", "refract_o", "refract_e", "split_transmit", "grating_transmit", "aperture_stop",
             "neutral_density", "complex_transmission", "thin_lens", "polarizer", "retarder", "faraday_rotator"}


def _ids(value: Iterable[str], name: str) -> tuple[str, ...]:
    names = (value,) if isinstance(value, str) else tuple(value)
    if any(not isinstance(v, str) or not v.strip() for v in names):
        raise ValueError(f"{name} must contain nonempty strings")
    return tuple(sorted(set(names)))


@dataclass(frozen=True, kw_only=True)
class SampleHistory:
    """Recording policy for ``EvaluationSession(sample_history=...)``. Omitting the policy disables recording.

    ``observation_ids`` selects planes (None for every plane, an empty sequence for none). ``surface_groups``
    maps arbitrary group names to sets of exact scene surface ids. Groups can overlap. ``detail`` selects
    ``summary`` (counts and powers), ``crossings`` (also one row per native crossing with ordered interactions)
    or ``events`` (also intermediate states and individual paths, including those that missed all monitors).
    ``max_crossings`` and ``max_paths`` limit the respective detailed lists only. ``representatives`` keeps
    up to that many example crossings with intermediate states independently of the two lists. No setting
    modifies the physics, chooses an evaluation output or starts a trace.
    """

    observation_ids: Iterable[str] | None = None
    surface_groups: Mapping[str, Iterable[str]] = field(default_factory=dict)
    detail: str = "crossings"
    max_crossings: int | None = None
    max_paths: int | None = None
    representatives: int = 0

    def __post_init__(self) -> None:
        if self.detail not in ("summary", "crossings", "events"):
            raise ValueError("detail must be summary, crossings or events")
        for name in ("max_crossings", "max_paths", "representatives"):
            n = getattr(self, name)
            if n is None and name != "representatives":
                continue
            if type(n) is not int or n < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.observation_ids is not None:
            object.__setattr__(self, "observation_ids", _ids(self.observation_ids, "observation_ids"))
        if not isinstance(self.surface_groups, Mapping):
            raise TypeError("surface_groups must map names to surface ids")
        groups = {name: _ids(self.surface_groups[name], "surface_groups")
                  for name in _ids(self.surface_groups, "surface_groups")}
        object.__setattr__(self, "surface_groups", MappingProxyType(groups))

    def as_dict(self) -> dict[str, Any]:
        """The normalized policy as JSON data, suitable for recording with the results or replaying with **kwargs."""
        return {
            "observation_ids": None if self.observation_ids is None else list(self.observation_ids),
            "surface_groups": {name: list(ids) for name, ids in self.surface_groups.items()},
            "detail": self.detail, "max_crossings": self.max_crossings, "max_paths": self.max_paths,
            "representatives": self.representatives,
        }


@dataclass
class _Summary:
    row: dict[str, Any]
    last_sample: int = -1
    last_path: str | None = None
    last_counted_sample: int = -1
    last_counted_path: str | None = None
    correction: float = 0.0

    def add(self, sample: int, path: str, counted: bool, power: float) -> None:
        row = self.row
        row["crossing_count"] += 1
        row["sample_count"] += sample != self.last_sample
        row["path_count"] += path != self.last_path
        self.last_sample, self.last_path = sample, path
        if counted:
            row["counted_crossing_count"] += 1
            row["counted_sample_count"] += sample != self.last_counted_sample
            row["counted_path_count"] += path != self.last_counted_path
            self.last_counted_sample, self.last_counted_path = sample, path
            # Compensated summation without retaining per-ray powers in summary mode.
            add = power - self.correction
            total = row["power_W"] + add
            self.correction = (total - row["power_W"]) - add
            row["power_W"] = total


@dataclass(slots=True)
class _Cursor:
    index: int
    ordinal: int
    rows: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class _Branch:
    # For a multi-plane crossing table the insertion order is the order of each plane's latest crossing.
    # A copy on split preserves that order as well as the cursors. The next packet the scheduler chooses is irrelevant.
    previous: dict[str, _Cursor] = field(default_factory=dict)
    awaiting_end: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] | None = None
    path: dict[str, Any] | None = None


def _vec(v: Any) -> list[float]:
    return [float(x) for x in v]


def _identity(pk: _Packet) -> dict[str, Any]:
    return {"source_id": pk.src.source_id, "spectral_index": pk.spectral_index, "wavelength_nm": pk.wavelength_nm}


def _power(pk: _Packet) -> float | None:
    return float(pk.chief_power()) if pk.power_bound_W is None else None


def _signature(events: list[dict[str, Any]]) -> tuple:
    """Counts alone, with no special status for a particular set of groups or reflection orders."""
    groups: dict[str, list[int]] = {}
    nr = nt = 0
    for event in events:
        reflected, transmitted = event["kind"] == "reflection", event["kind"] == "transmission"
        nr += reflected
        nt += transmitted
        for group in event["groups"]:
            counts = groups.setdefault(group, [0, 0, 0])
            counts[0] += 1
            counts[1] += reflected
            counts[2] += transmitted
    return len(events), nr, nt, tuple((g, *counts) for g, counts in sorted(groups.items()))


class HistoryTracer(SampleTracer):
    """The explicitly selected, instrumented sample tracer. A session never changes its recording policy."""

    def __init__(self, *args: Any, history: SampleHistory, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._options = history
        self._crossing_observer = self._crossing
        planes = {s.interaction.observation_id for s in self.scene.surfaces if s.interaction.kind == "observe"}
        self._selected = planes if history.observation_ids is None else set(history.observation_ids)
        self._groups: dict[str, list[str]] = {}
        for name, ids in history.surface_groups.items():
            for sid in ids:
                self._groups.setdefault(sid, []).append(name)
        self._summaries: dict[tuple, _Summary] = {}
        self._terminations: dict[tuple, dict[str, Any]] = {}
        self._representatives: dict[tuple, dict[str, Any]] = {}
        self._crossings: list[dict[str, Any]] = []
        self._paths: list[dict[str, Any]] = []
        self._coverage: dict[tuple, dict[str, Any]] = {}
        self._branches: dict[str, _Branch] = {}
        self._catalog: dict[str, dict[str, Any]] = {}
        self._launch: dict[str, Any] = {}
        self._incident: dict[str, Any] = {}
        self._lineage_start = 0
        self._crossings_truncated = False
        self._paths_truncated = False
        self._interaction_limit_reached = False
        self._metadata = {
            "schema": "opensci.sample_history", "version": 1, "selection": history.as_dict(),
            "observation_ids": sorted(self._selected & planes),
            "unmatched_observation_ids": sorted(self._selected - planes),
            "unmatched_surface_ids": sorted(self._groups.keys() - self._surface_by_id.keys()),
        }
        self._link_planes = history.detail != "summary" and len(self._metadata["observation_ids"]) > 1

    def _event(self, token: str) -> dict[str, Any]:
        event = self._catalog.get(token)
        if event is None:
            sid, name = token.rsplit(":", 1)
            surface = self._surface_by_id.get(sid)
            kind = "reflection" if name in _REFLECT else "transmission" if name in _TRANSMIT else "other"
            event = self._catalog[token] = {
                "surface_id": sid, "owner_id": surface.owner_id if surface is not None else None,
                "event": name, "kind": kind, "groups": self._groups.get(sid, []),
            }
        return event

    def _room(self) -> bool:
        n = self._options.max_crossings
        return n is None or len(self._crossings) < n

    def _begin(self, pk: _Packet) -> None:
        """A child inherits its parent's cursors and physical states *before* the parent's outgoing event."""
        opts = self._options
        branch = self._branches[pk.path_id] = _Branch()
        keep_path = opts.detail == "events" and (opts.max_paths is None or len(self._paths) < opts.max_paths)
        if pk.parent_path_id is None:
            if ((opts.detail == "events" and (keep_path or self._room()))
                    or len(self._representatives) < opts.representatives):
                branch.events = []
            if branch.events is not None or (opts.detail == "crossings" and self._room()):
                self._launch = {
                    **_identity(pk), "sample_index": self._sample_index, "source_owner_id": pk.src.owner_id,
                    "origin_mm": _vec(pk.o[0]), "launch_direction": _vec(pk.d[0]), "launch_power_W": _power(pk),
                }
        else:
            parent = self._branches[pk.parent_path_id]
            branch.previous.update(parent.previous)
            if parent.events is not None:
                branch.events = parent.events.copy()
                self._outgoing(pk, branch.events, pk.branch_surface_id, None)
        if keep_path:
            branch.path = {
                **self._launch, "path_id": pk.path_id, "parent_path_id": pk.parent_path_id, "branch_kind": pk.branch_kind,
                "branch_surface_id": pk.branch_surface_id,
                "inherited_event_count": 0 if pk.parent_path_id is None else len(branch.events or ()) - 1,
            }
            self._paths.append(branch.path)
        elif opts.detail == "events":
            self._paths_truncated = True

    def _enqueue(self, pk: _Packet) -> None:
        self._begin(pk)
        super()._enqueue(pk)

    def _outgoing(self, pk: _Packet, events: list, surface_id: str | None, termination: str | None) -> None:
        """The event of the outgoing branch, which can differ from the event of its parent at the same surface."""
        if len(pk.lineage) > self._lineage_start:
            event = self._event(pk.lineage[-1])
        else:  # A stop without an outgoing lineage entry, e.g. the back of a mirror.
            event = self._event(f"{surface_id}:{termination or 'unrecorded'}")
        events.append({
            **event, **self._incident, "path_id": pk.path_id, "direction_out": _vec(pk.d[0]) if termination is None else None,
            "medium_out": pk.medium if termination is None else None, "power_out_W": _power(pk) if termination is None else None,
        })

    def _interact(self, pk: _Packet, surf: SurfaceG, h: Hits) -> str | None:
        if surf.interaction.kind == "observe":
            if pk.power_bound_W is not None and surf.interaction.observation_id in self._selected:
                self._counts(pk, surf)["unknown_power_crossings"] += 1
            return super()._interact(pk, surf, h)
        events = self._branches[pk.path_id].events
        if events is None:
            return super()._interact(pk, surf, h)
        self._lineage_start = len(pk.lineage)
        self._incident = {"point_mm": _vec(pk.o[0]), "direction_in": _vec(pk.d[0]),
                          "medium_in": pk.medium, "power_in_W": _power(pk)}
        termination = super()._interact(pk, surf, h)
        self._outgoing(pk, events, surf.surface_id, termination)
        return termination

    def _counts(self, pk: _Packet, surf: SurfaceG) -> dict[str, Any]:
        oid = surf.interaction.observation_id
        key = (oid, pk.src.source_id, pk.spectral_index)
        if key not in self._coverage:
            self._coverage[key] = {
                **_identity(pk), "observation_id": oid, "crossing_count": 0, "counted_crossing_count": 0,
                "retained_crossings": 0, "unknown_power_crossings": 0,
            }
        return self._coverage[key]

    def _crossing(self, pk: _Packet, surf: SurfaceG, rows: SampledRows, on_area: bool, accepted: bool | None) -> None:
        oid = surf.interaction.observation_id or ""
        if oid not in self._selected:
            return
        counted = bool(rows.counted[-1])
        power = rows.power_W[-1]
        assert power is not None  # The native sample tracer omits crossings of unknown power.
        branch = self._branches[pk.path_id]
        events = [self._event(token) for token in pk.lineage if not token.endswith(":observe")]
        complete = len(events) == pk.interactions
        signature = _signature(events)
        key = (oid, pk.src.source_id, signature, complete)
        line_key = (*key, pk.spectral_index)
        if line_key not in self._summaries:
            hits, reflections, transmissions, groups = signature
            self._summaries[line_key] = _Summary({
                **_identity(pk), "observation_id": oid, "history_complete": complete,
                "hits": hits, "reflections": reflections, "transmissions": transmissions,
                "group_counts": {g: {"hits": n, "reflections": r, "transmissions": t} for g, n, r, t in groups},
                "crossing_count": 0, "counted_crossing_count": 0, "sample_count": 0, "counted_sample_count": 0,
                "path_count": 0, "counted_path_count": 0, "power_W": 0.0,
            })
        self._summaries[line_key].add(self._sample_index, pk.path_id, counted, power)
        counts = self._counts(pk, surf)
        counts["crossing_count"] += 1
        counts["counted_crossing_count"] += counted
        opts = self._options
        if opts.detail == "summary" and not opts.representatives:
            return
        # Advance even past the retention cap. This can disqualify a kept row as a last crossing.
        if self._link_planes:
            # Read the preceding crossing across selected planes. Re-insert this plane last below, including on
            # repeated visits. A new branch can thus link back through any number of ancestors with no crossings.
            preceding = next(reversed(branch.previous), None)
            preceding_index = branch.previous[preceding].index if preceding is not None else None
            previous = branch.previous.pop(oid, None)
        else:
            previous = branch.previous.get(oid)
        if previous is not None:
            for row in previous.rows:
                row["is_last"] = False
        cursor = branch.previous[oid] = _Cursor(len(rows.sample_index) - 1, previous.ordinal + 1 if previous else 0)
        keep = opts.detail != "summary" and self._room()
        if opts.detail != "summary" and not keep:
            self._crossings_truncated = True
        example = counted and len(self._representatives) < opts.representatives and key not in self._representatives
        if not keep and not example:
            return
        values = {
            **self._launch, "observation_id": oid, "path_id": pk.path_id, "parent_path_id": pk.parent_path_id,
            "row_index": cursor.index, "crossing_index": cursor.ordinal,
            "previous_row_index": previous.index if previous else None, "is_last": True,
            "point_mm": _vec(pk.o[0]), "direction": _vec(pk.d[0]),
            "u_mm": rows.u_mm[-1], "v_mm": rows.v_mm[-1], "direction_u": rows.direction_u[-1],
            "direction_v": rows.direction_v[-1], "direction_n": rows.direction_n[-1],
            "power_W": power, "counted": counted, "on_area": bool(on_area),
            "accepted": None if accepted is None else bool(accepted), "history_complete": complete,
        }
        if self._link_planes:
            values["preceding_observation_id"] = preceding
            values["preceding_row_index"] = preceding_index
        if keep:
            if opts.detail == "events":
                assert branch.events is not None
                events = branch.events.copy()
            row = {**values, "events": events}
            cursor.rows.append(row)
            self._crossings.append(row)
            counts["retained_crossings"] += 1
        if example:
            assert branch.events is not None
            row = self._representatives[key] = {**values, "events": branch.events.copy()}
            cursor.rows.append(row)
        branch.awaiting_end.extend(cursor.rows)

    def _ended(self, pk: _Packet, termination: str, surface_id: str | None) -> None:
        branch = self._branches.pop(pk.path_id)
        end = {"termination": termination, "termination_surface_id": surface_id}
        for row in branch.awaiting_end:
            row.update(end)
        if branch.path is not None:
            assert branch.events is not None
            own = branch.events[branch.path["inherited_event_count"]:]
            branch.path.update(end, events=own, final_power_W=_power(pk))
        key = (pk.src.source_id, pk.spectral_index, termination, surface_id)
        if key not in self._terminations:
            self._terminations[key] = {**_identity(pk), **end, "path_count": 0}
        self._terminations[key]["path_count"] += 1
        if termination == MAX_INTERACTIONS:
            self._interaction_limit_reached = True

    def _finish(self, pk: _Packet, termination: str, surface_id: str | None) -> None:
        # A child below the power floor finishes in the interaction handler, before it ever enters the queue.
        if pk.path_id not in self._branches:
            self._begin(pk)
        self._ended(pk, termination, surface_id)
        super()._finish(pk, termination, surface_id)

    def _flow(self, pk: _Packet, kind: str, power_W: float, surface: SurfaceG | None, detail: str) -> None:
        if kind == SINK_PATH_LIMIT and detail == BRANCH_NOT_TRACED:
            # A queued branch dropped by Tracer._drain never enters _trace or _finish.
            self._ended(pk, "NOT_TRACED", None)
        super()._flow(pk, kind, power_W, surface, detail)

    def _close(self) -> None:
        super()._close()
        self.sampled.history = {
            **self._metadata, "truncated": self._crossings_truncated or self._paths_truncated,
            "crossings_truncated": self._crossings_truncated, "paths_truncated": self._paths_truncated,
            "step_budget_reached": self.sampled.budget_reached, "interaction_limit_reached": self._interaction_limit_reached,
            "trace_budget_reached": self.sampled.budget_reached or self._interaction_limit_reached,
            "step_budget": self.sampled.step_budget, "ray_steps": self.sampled.ray_steps,
            "lines": [{name: getattr(line, name) for name in _LINE_FIELDS} for line in self.sampled.lines],
            "coverage": list(self._coverage.values()), "summaries": [s.row for s in self._summaries.values()],
            "crossings": self._crossings, "representatives": list(self._representatives.values()),
            "paths": self._paths, "terminations": list(self._terminations.values()),
            "sinks": [asdict(flow) for flow in self.out.power_flows],
        }
