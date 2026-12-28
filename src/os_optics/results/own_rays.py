"""The model-scope check of the rays an analysis traces itself.

A run's model-scope findings (``model_scope_issues``) come from the run's own beams, each judged at its chief ray. An analysis
that traces the run's light again sends rays the run did not: the imaging pupil's marginal rays, the ghost branches, the rays of
a field's phase space. ``OwnRays`` judges those by the same rules (``local.validity``) against the same elements: the ones the
evaluation compiled where the results come from memory, else the run's Project lowered again. What it finds marks the
quantities that read that light, as the run's findings do (``imaging.outside_model``), and changes no number.

Nothing is checked where the run itself computed no model scope (a bare Engine result, an evaluation without it). Where the
elements cannot be had -- the run's catalog release is not on this device, or its Project lowers to another Engine input here --
the analysis is still made and its document says so (``arrays["own_ray_scope"]``: ``NOT_CHECKED`` and why).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from ..contracts.request import ValidationRequest
from ..manifest import hash_exact
from ..optics.rays.hits import HeldData
from ..optics.rays.sampled import SampledLine, SampledScope
from .model import RUN_INPUT_MISMATCH, RUN_NOT_READABLE, ResultsError

#: The key an analysis document states an unchecked trace under.
NOT_CHECKED_KEY = "own_ray_scope"
#: Two observed values (an angle, a wavelength) are the same fact within this relative difference.
SAME_VALUE_REL = 1e-9


def held_marks(held: Iterable[HeldData]) -> list[tuple[str, frozenset[Any], tuple]]:
    """The estimates an analysis trace made on the way to a crossing, even for a bare Engine request."""
    from ..errors import ErrorCode
    from ..local.validity import ScopeChecks
    from ..validation.held import held_basis
    from ..validation.quantity_kinds import ALL_QUANTITY_KINDS, QuantityKind

    marks = []
    for item in dict.fromkeys(held):
        basis = held_basis((), (item,))
        assert basis is not None
        kinds = ALL_QUANTITY_KINDS if item.code == ErrorCode.MATERIAL_OUT_OF_RANGE else frozenset({QuantityKind.POWER, QuantityKind.POLARIZATION})
        marks.append((item.code, kinds, ScopeChecks(basis.validity, basis.assumed)))
    return marks


@dataclass(frozen=True)
class _Beam:
    path_id: str
    geometric_length_mm: float


@dataclass(frozen=True)
class _Arrival:
    beam: _Beam
    crossing_index: int


@dataclass(frozen=True)
class _Plane:
    observation_id: str
    arrivals: tuple[_Arrival, ...]
    sampled_light: tuple[Any, ...] = ()


@dataclass(frozen=True)
class _Traced:
    """What ``local.validity`` reads of a result, for beams of another trace than the run's."""

    paths: tuple[Any, ...]
    issues: tuple[Any, ...]
    observations: tuple[_Plane, ...]
    targets: tuple[Any, ...] = ()
    nonlinear_conversions: tuple[Any, ...] = ()


class OwnRays:
    """The elements of the run ``results``, read when the first rays are checked. ``catalog``: the public optical catalog of
    the run, for results that do not hold its compiled elements; omitted, the runtime's own."""

    def __init__(self, results: Any, catalog: Any = None) -> None:
        self.results, self.catalog = results, catalog
        self.wanted = results._scope_findings() is not None
        #: Why the rays are not checked (``{"status", "code", "message"}``), once that is known.
        self.problem: dict[str, str] | None = None
        self._elements: tuple[Any, Any] | None = None

    def _lowered(self) -> tuple[Any, Any] | None:
        """``(elements, poses)``, or ``None`` with ``problem`` set."""

        if self._elements is None and self.problem is None:
            from ..local.errors import LocalRunError
            from ..local.validity import element_poses

            try:
                lowered = self.results.lowered if self.results.lowered is not None else lowered_again(self.results, self.catalog)
            except (LocalRunError, ResultsError) as exc:
                code, message = ((exc.problems[0].code.value, "; ".join(p.message for p in exc.problems))
                                 if isinstance(exc, LocalRunError) else (str(exc.code), str(exc)))
                self.problem = {"status": "NOT_CHECKED", "code": code,
                                "message": f"the rays this analysis traced itself were not checked against the elements' models: {message}"}
                return None
            self._elements = lowered.elements, element_poses(lowered)
        return self._elements

    def of_scopes(self, scopes: Iterable[SampledScope | None], source_id: str, spectral_index: int, wavelength_nm: float) -> list[dict[str, Any]]:
        """The findings of the rays of one line in ``scopes`` (``handoff.model_scope`` entries)."""

        from ..local.validity import ray_scope_findings

        scope = merged(scopes)
        if not self.wanted or not (scope.meets or scope.segments):
            return []
        held = self._lowered()
        if held is None:
            return []
        line = SampledLine(source_id, source_id, spectral_index, wavelength_nm, 0.0, 0.0, 0, 0)
        return ray_scope_findings(*held, line, scope)

    def of_paths(self, paths: Sequence[Any], arrivals: Sequence[tuple[str, str, int, float]], issues: Sequence[Any]) -> list[dict[str, Any]]:
        """The findings of the beams of another trace, as the rows of ``model_scope_issues``. ``arrivals``: their crossings
        ``(observation id, path id, crossing index, geometric length from the source, mm)``; ``issues``: that trace's own."""

        from ..local.validity import element_scope_issues

        held = self._lowered() if self.wanted and paths else None
        if held is None:
            return []
        planes: dict[str, list[_Arrival]] = {}
        for observation_id, path_id, crossing, length in arrivals:
            planes.setdefault(observation_id, []).append(_Arrival(_Beam(path_id, length), crossing))
        traced: Any = _Traced(tuple(paths), tuple(issues), tuple(_Plane(oid, tuple(rows)) for oid, rows in planes.items()))
        elements, poses = held
        return [issue.as_dict() for issue in element_scope_issues(traced, elements, poses=poses, targets=(), numerical=self.results.numerical)]


def lowered_again(results: Any, catalog: Any) -> Any:
    """The run's Project lowered here (``LoweredProject``), refused where that is not the run's Engine input."""

    from ..local.catalog import load_project
    from ..local.lowering import lower_project

    if results.project is None:
        raise ResultsError(RUN_NOT_READABLE, "the elements' published models need the run's Project (project.json)")
    # (the run checked its optical solids; the elements and the Engine input hash do not depend on that check)
    lowered = lower_project(load_project(results.project), catalog, check_solids=False, inspect_solids=False, pattern_files=results.pattern_files)
    if lowered.engine_input_hash != hash_exact(ValidationRequest.model_validate(results.request).model_dump(mode="json")):
        raise ResultsError(RUN_INPUT_MISMATCH, "the run's Project lowers here to another Engine input (another catalog release, model kind or Engine)")
    return lowered


def beyond(stated: list[dict[str, Any]], own: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The findings ``own`` (``handoff.model_scope`` entries) without the checks ``stated`` holds already: the same code at the
    same place, observed at the same value up to the rounding of another trace."""

    def known(check: dict[str, Any], code: str) -> bool:
        return any(finding["code"] == code and any(
            c["at"] == check["at"] and (c.get("observed") == check.get("observed") or (
                c.get("observed") is not None and check.get("observed") is not None
                and abs(c["observed"] - check["observed"]) <= SAME_VALUE_REL * abs(check["observed"]))) for c in finding["validity"])
            for finding in stated)

    left = [{**finding, "validity": [c for c in finding["validity"] if not known(c, finding["code"])]} for finding in own]
    return [finding for finding in left if finding["validity"]]


def merged(scopes: Iterable[SampledScope | None]) -> SampledScope:
    """The use several traces of the same line made of the elements, as one (``meets``, ``segments``)."""

    out = SampledScope()
    for scope in {id(s): s for s in scopes if s is not None}.values():
        out.held.update(scope.held)
        for key, (low, high, count) in scope.meets.items():
            met = out.meets.setdefault(key, [low, high, 0])
            if low is not None:
                met[0], met[1] = low if met[0] is None else min(met[0], low), high if met[1] is None else max(met[1], high)
            met[2] += count
        for name, ends in scope.segments.items():
            out.segments.setdefault(name, []).extend(ends)
    return out


__all__ = ["NOT_CHECKED_KEY", "OwnRays", "beyond", "lowered_again", "merged"]
