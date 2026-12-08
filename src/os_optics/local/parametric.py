"""Candidates of one Project that differ in a few numbers: ``ParametricSession`` (an optimizer's inner loop).

A ``ParametricSession`` holds a base Project and named variables, each one number of it, resolved once::

    from os_optics.local import ParametricSession

    ps = ParametricSession(project, variables={
        "r1": "optical_models/objective/model/surfaces/S1/radius_mm",   # any number by its address (local.project_address)
        "img": {"pose_of": "focal_plane", "axis": "x"},              # a component's or a plane's position
    }, outputs=("requirements",))
    ev = ps.evaluate({"r1": 50.1, "img": 95.2})        # an Evaluation, as EvaluationSession.evaluate returns it
    evs = ps.evaluate_batch([{...}, {...}])             # in input order, each equal to its evaluation one by one
    ps.edited_payload({"r1": 50.1, "img": 95.2})       # the edited Project those numbers stand for

The evaluation of a candidate equals ``EvaluationSession().evaluate(ps.edited_payload(values), outputs, exclude,
targets)``: the same Project, Engine input hash and values, bit for bit. Only what it costs differs:

* A candidate whose numbers other than positions equal those of the candidate before it is lowered by moving poses
  (``lowering.reposed_lowering``): no Project document is parsed or validated, no element is compiled, the lowering's
  other products are kept (``statistics()["reposed"]``; ``prepared`` does not grow). Its optical solids are checked again
  when the outputs ask for the check, each body the session's ``CompiledElementCache`` holds taken from it (only the
  checks between bodies and against unit envelopes run again). The positions are written into the Project by validated construction of each moved
  pose. A Project the lowering derives more from the poses (``lowering.repose_refusal``: samples, plane detection, material
  budget selections, ``FILE`` modulator patterns) is lowered in full for every candidate instead, and so is any candidate
  after the session's catalog or model kind changed.
* Any other candidate is the base Project edited at the variables' addresses (``project_address.set_value``), read and
  validated as a whole (``load_project``) and evaluated by the session (``EvaluationSession``: its catalogs, compiled
  elements and Engine products are reused as far as they stay valid).

Variables: an address string (the ``project_address`` grammar: list items by their id, ``surfaces/S1``, not their
position) of a number the Project holds -- a JSON number, or a decimal string such as a declared model's radius -- that
``set_value`` may write (``components/<id>/model/...`` is read-only: write the declared model at the reply's
``write_address``); or ``{"pose_of": ID, "axis": "x" | "y" | "z"}`` for the position of component ``ID`` (its
``nominal_pose``) or of observation plane ``ID`` (its ``pose``; in its component's frame when it is attached to one),
with ``"of": "component" | "observation"`` when ``ID`` names both. A variable is a ``POSE_POSITION`` when its address is
a component's ``nominal_pose/position_mm/i`` or a plane's ``pose/position_mm/i``, else a ``VALUE`` (prescriptions,
materials, sources, targets, budgets, the poses of a compound model's members). Rotations are no pose variables: a
quaternion component is a ``VALUE``.

Values are numbers (``int``, ``float``, ``Decimal``, a NumPy integer or float) in the unit of the addressed member
(conversions are the caller's); a decimal-string member is written as ``canonical_decimal(float(value))`` -- what the
Project stores for ``float(value)`` or its ``repr`` --, an integer member (a count, a seed: a member the Project types
``int``) as ``int(value)`` when ``value`` is integral (an ``int``, or a float or ``Decimal`` without a fraction; any other
value is ``VALUE_INVALID``), and any other number member as ``float(value)``. A Project that declares
configurations is refused (``CONFIGURATIONS_UNSUPPORTED``): evaluate its configured Project (``configured(id)``) instead.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np

from .._vendor.shared_contracts.common.decimal_string import canonical_decimal, read_decimal
from .._vendor.shared_contracts.optical_design import ProjectDocumentV2
from ..evaluation.capabilities import LOCAL, READINGS
from ..evaluation.plan import EvaluationPlanError, plan_evaluation
from . import run as stages
from .catalog import load_project
from .errors import LocalRunError
from .evaluate import Evaluation, EvaluationSession
from .lowering import repose_refusal, reposed_lowering
from .patterns import project_directory
from .project_address import format_address, parse_address, resolve_value, set_value

POSE_POSITION = "POSE_POSITION"
VALUE = "VALUE"
#: The pose field of each holder list, and the axis names of a position.
POSE_FIELDS = {"components": "nominal_pose", "observations": "pose"}
HOLDERS = {"component": "components", "observation": "observations"}
AXES = ("x", "y", "z")
#: The keys a ``pose_of`` variable may state.
POSE_KEYS = frozenset({"pose_of", "axis", "of"})

VARIABLE_INVALID = "VARIABLE_INVALID"
DUPLICATE_ADDRESS = "DUPLICATE_ADDRESS"
CONFIGURATIONS_UNSUPPORTED = "CONFIGURATIONS_UNSUPPORTED"
VARIABLE_UNKNOWN = "VARIABLE_UNKNOWN"
VARIABLE_MISSING = "VARIABLE_MISSING"
VALUE_INVALID = "VALUE_INVALID"
SESSION_ARGUMENTS = "SESSION_ARGUMENTS"


class ParametricError(ValueError):
    """A variable or a candidate refused before anything runs: ``code`` -- ``VARIABLE_INVALID`` (not a number the Project
    holds, read-only, an unknown or ambiguous ``pose_of`` id, an axis other than x / y / z), ``DUPLICATE_ADDRESS``,
    ``CONFIGURATIONS_UNSUPPORTED``, ``VARIABLE_UNKNOWN``, ``VARIABLE_MISSING``, ``VALUE_INVALID`` (not a finite real
    number, a boolean, or a number with a fraction for an integer member), ``SESSION_ARGUMENTS`` (a session given with arguments of its own) --, ``message`` and
    ``context``. An address that names nothing raises the ``AddressError`` of ``project_address`` itself."""

    def __init__(self, code: str, message: str, **context: Any) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.context = context

    def as_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, **self.context}


@dataclass(frozen=True)
class ParametricVariable:
    """One resolved variable: its ``name``, canonical ``address`` (``project_address.format_address``), ``kind``
    (``POSE_POSITION`` / ``VALUE``), for a position its ``holder`` (``component`` / ``observation``), ``holder_id`` and
    ``axis`` (0, 1, 2), whether the member holds a decimal string (``decimal``) or an integer (``integer``) and the base
    Project's value as a float (``nominal``)."""

    name: str
    address: str
    kind: str
    holder: str | None
    holder_id: str | None
    axis: int | None
    decimal: bool
    nominal: float
    integer: bool = False


@dataclass(frozen=True)
class _Written:
    """A candidate's values as written into the Project, in variable order, and the key of its ``VALUE`` variables
    (``repr``: bit for bit, ``-0.0`` apart from ``0.0``)."""

    values: tuple[Any, ...]
    key: tuple[str, ...]


@dataclass(frozen=True)
class _Held:
    """The latest candidate evaluated: its key, Project and lowering, and what its group of pose-only candidates was
    lowered with (the catalog object, the model kind) and whether the group may be reposed (``refusal``)."""

    key: tuple[str, ...]
    document: ProjectDocumentV2
    lowered: Any
    catalog: Any
    model_kind: str | None
    refusal: str | None


def _same_bits(a: float, b: float) -> bool:
    return a == b and math.copysign(1.0, a) == math.copysign(1.0, b)


class ParametricSession:
    """Evaluations of candidates of ``project`` that differ in the numbers ``variables`` name (module docstring).

    ``project``: a ``ProjectDocumentV2``, its JSON document or text, or a file path. ``variables``: ``{name: address or
    {"pose_of": ID, "axis": AXIS[, "of": HOLDER]}}``. ``outputs``, ``exclude``, ``targets``, ``readings``: what each
    candidate's evaluation computes, as for ``EvaluationSession.evaluate``. ``session``: the ``EvaluationSession`` the
    candidates are evaluated in (default: a new one with ``catalog``, ``model_kind``, ``pattern_files`` and
    ``pattern_dir``; a session given is used with its own, and those arguments are refused, ``SESSION_ARGUMENTS``). Its
    ``paraxial_analysis`` and ``statistics`` serve the candidates too.

    Raises ``ParametricError`` and ``AddressError`` for the variables, ``LocalRunError`` for a Project that is not valid
    and ``EvaluationPlanError`` for outputs that cannot be planned."""

    def __init__(self, project: Any, variables: Mapping[str, str | Mapping[str, Any]],
                 outputs: Iterable[str] | str = (READINGS,), targets: Iterable[str] | None = None, catalog: Any = None, *,
                 exclude: Iterable[str] | str = (), readings: Any = None, model_kind: str | None = None,
                 session: EvaluationSession | None = None, pattern_files: Mapping[str, bytes] | None = None,
                 pattern_dir: Path | str | None = None) -> None:
        if session is not None:
            given = [n for n, v in (("catalog", catalog), ("model_kind", model_kind), ("pattern_files", pattern_files),
                                    ("pattern_dir", pattern_dir)) if v is not None]
            if given:
                raise ParametricError(SESSION_ARGUMENTS, f"a session is given: it evaluates with its own {', '.join(given)} "
                                      "(set them on the session instead)", arguments=given)
        self.outputs = (outputs,) if isinstance(outputs, str) else tuple(outputs)
        self.exclude = (exclude,) if isinstance(exclude, str) else tuple(exclude)
        self.targets = None if targets is None else ((targets,) if isinstance(targets, str) else tuple(targets))
        self.readings = readings
        plan_evaluation(self.outputs, level=LOCAL, what="outputs")  # (unknown ids refused before anything is read)
        self._origin_dir = project_directory(project)
        self.base: ProjectDocumentV2 = load_project(project)
        if self.base.configurations:
            ids = ", ".join(c.configuration_id for c in self.base.configurations)
            raise ParametricError(CONFIGURATIONS_UNSUPPORTED, f"the Project declares configurations ({ids}): give the Project of "
                                  "one configuration (ProjectDocumentV2.configured(id))", configurations=ids.split(", "))
        # (without pattern_dir, FILE patterns are read beside a Project given as a file: _evaluate_written)
        self.session = session if session is not None else EvaluationSession(
            catalog=catalog, model_kind=model_kind, pattern_files=pattern_files, pattern_dir=pattern_dir)
        self._payload = self.base.payload()
        resolved: dict[str, ParametricVariable] = {}
        by_address: dict[str, str] = {}
        if not isinstance(variables, Mapping):
            raise ParametricError(VARIABLE_INVALID, "variables is a mapping {name: address or {pose_of, axis}}")
        for name, spec in variables.items():
            variable = self._variable(name, spec)
            if variable.address in by_address:
                raise ParametricError(DUPLICATE_ADDRESS, f"variables {by_address[variable.address]!r} and {name!r} both address "
                                      f"{variable.address}", address=variable.address, variables=[by_address[variable.address], name])
            by_address[variable.address] = name
            resolved[name] = variable
        self.variables: Mapping[str, ParametricVariable] = resolved
        self._order = tuple(resolved.values())
        self._held: _Held | None = None
        self._counts = {"evaluated": 0, "lowered": 0, "reposed": 0, "identical": 0}

    # ------------------------------------------------------------------------------------------------------ public
    def nominal(self) -> dict[str, float]:
        """The base Project's value of every variable (``ParametricVariable.nominal``)."""

        return {v.name: v.nominal for v in self._order}

    def edited_payload(self, values: Mapping[str, Any]) -> dict[str, Any]:
        """The Project JSON document ``values`` stand for: the base Project's payload with each variable's written value
        set at its address (``project_address.set_value``). Its evaluation is what ``evaluate(values)`` equals."""

        return self._payload_of(self._written(values))

    def document(self, values: Mapping[str, Any]) -> ProjectDocumentV2:
        """The candidate Project of ``values`` (``load_project(edited_payload(values))``), evaluated by nothing."""

        return load_project(self.edited_payload(values))

    def evaluate(self, values: Mapping[str, Any], *, monitor: Any = None) -> Evaluation:
        """The evaluation of the candidate ``values`` (``{name: number}``, every variable named once): an ``Evaluation``
        whose ``project`` is the candidate Project (``extend``, ``run``, ``results``, ``requirements`` and ``identity``
        work as for any). ``monitor``: progress, cancellation and limits as for ``EvaluationSession.evaluate``. Raises
        ``ParametricError`` for the values, before anything runs, and as ``EvaluationSession.evaluate`` raises."""

        return self._evaluate_written(self._written(values), monitor)

    def evaluate_batch(self, candidates: Sequence[Mapping[str, Any]], *, monitor: Any = None,
                       return_exceptions: bool = False) -> list[Any]:
        """The evaluations of ``candidates``, in their order: each equals ``evaluate`` of that candidate alone. Every
        candidate's values are checked before anything runs (``ParametricError``). The candidates are evaluated one after
        another, those that share their ``VALUE`` numbers together (the group of the latest candidate evaluated first, then
        the others in the order they first appear), so a group is lowered once and its other members by moving poses. ``return_exceptions``: a candidate refused by its evaluation
        (``LocalRunError``, ``EvaluationPlanError``) holds that exception in its place and the others are evaluated;
        without it the first refusal raises. A stop (``RunStopped``) always raises."""

        checked = [self._written(c) for c in candidates]
        out: list[Any] = [None] * len(checked)
        for index in self._batch_order(checked):
            try:
                out[index] = self._evaluate_written(checked[index], monitor)
            except (LocalRunError, EvaluationPlanError) as refused:
                if not return_exceptions:
                    raise
                out[index] = refused
        return out

    def statistics(self) -> dict[str, Any]:
        """The session's ``statistics()`` and ``candidates``: ``evaluated``; ``lowered`` (the edited Project read and lowered
        by the session), ``reposed`` (lowered by moving poses) and ``identical`` (every value the previous candidate's:
        its lowering kept). The session's ``reposed`` counts the last two."""

        return {**self.session.statistics(), "candidates": dict(self._counts)}

    # ------------------------------------------------------------------------------------------------------ internals
    def _variable(self, name: Any, spec: Any) -> ParametricVariable:
        if not isinstance(name, str) or not name:
            raise ParametricError(VARIABLE_INVALID, f"a variable name is a non-empty string, not {name!r}", variable=name)
        if isinstance(spec, Mapping):
            address = self._pose_address(name, spec)
        elif isinstance(spec, str):
            address = spec
        else:
            raise ParametricError(VARIABLE_INVALID, f"variable {name!r} is an address or {{pose_of, axis}}, not {spec!r}",
                                  variable=name)
        segments = parse_address(address)
        text = format_address(segments)
        if len(segments) >= 3 and segments[0] == "components" and segments[2] == "model":
            set_value(self._payload, text, None)  # (refused: ADDRESS_READ_ONLY with the address to write, or NOT_FOUND)
        found = resolve_value(self.base, text)
        value = found.value
        if isinstance(value, bool) or not (isinstance(value, (int, float)) or (isinstance(value, str) and read_decimal(value) is not None)):
            raise ParametricError(VARIABLE_INVALID, f"variable {name!r}: {text} holds {value!r}, not a number", variable=name,
                                  address=text)
        decimal = isinstance(value, str)
        pose = (len(segments) == 5 and segments[0] in POSE_FIELDS and segments[2] == POSE_FIELDS[segments[0]]
                and segments[3] == "position_mm")
        holder = {"components": "component", "observations": "observation"}[segments[0]] if pose else None
        return ParametricVariable(name=name, address=text, kind=POSE_POSITION if pose else VALUE, holder=holder,
                                  holder_id=segments[1] if pose else None, axis=int(segments[4]) if pose else None,
                                  decimal=decimal, nominal=float(read_decimal(value)) if decimal else float(value),
                                  integer=isinstance(value, int))

    def _pose_address(self, name: str, spec: Mapping[str, Any]) -> str:
        unknown = sorted(str(k) for k in spec if k not in POSE_KEYS)
        if unknown:
            raise ParametricError(VARIABLE_INVALID, f"variable {name!r}: a pose variable states pose_of, axis and of, not "
                                  f"{', '.join(unknown)}", variable=name)
        target, axis, of = spec.get("pose_of"), spec.get("axis"), spec.get("of")
        if axis not in AXES:
            raise ParametricError(VARIABLE_INVALID, f"variable {name!r}: axis is one of x, y, z, not {axis!r}", variable=name)
        if of is not None and of not in HOLDERS:
            raise ParametricError(VARIABLE_INVALID, f"variable {name!r}: of is component or observation, not {of!r}", variable=name)
        components = [c.instance_id for c in self.base.components]
        planes = [o.observation_id for o in self.base.observations]
        found = [h for h, ids in (("component", components), ("observation", planes)) if target in ids and of in (None, h)]
        if not found:
            raise ParametricError(VARIABLE_INVALID, f"variable {name!r}: pose_of {target!r} names no "
                                  f"{of or 'component or observation'}", variable=name,
                                  candidates={"component": components, "observation": planes})
        if len(found) > 1:
            raise ParametricError(VARIABLE_INVALID, f"variable {name!r}: {target!r} is both a component and an observation: "
                                  "state of: component or of: observation", variable=name)
        holder = HOLDERS[found[0]]
        return format_address((holder, target, POSE_FIELDS[holder], "position_mm", str(AXES.index(axis))))

    def _written(self, values: Mapping[str, Any]) -> _Written:
        if not isinstance(values, Mapping):
            raise ParametricError(VALUE_INVALID, f"a candidate is a mapping {{variable name: number}}, not {type(values).__name__}")
        unknown = [str(n) for n in values if n not in self.variables]
        if unknown:
            raise ParametricError(VARIABLE_UNKNOWN, f"no variable {', '.join(map(repr, unknown))}; variables: "
                                  f"{', '.join(self.variables)}", variables=unknown)
        missing = [n for n in self.variables if n not in values]
        if missing:
            raise ParametricError(VARIABLE_MISSING, f"the candidate gives no value of {', '.join(map(repr, missing))}",
                                  variables=missing)
        written = []
        for variable in self._order:
            value = values[variable.name]
            if isinstance(value, bool) or not isinstance(value, (int, float, Decimal, np.integer, np.floating)):
                raise ParametricError(VALUE_INVALID, f"{variable.name} is a real number, not {value!r}", variable=variable.name)
            if variable.integer:
                written.append(_integral(variable, value))
                continue
            number = float(value)
            if not math.isfinite(number):
                raise ParametricError(VALUE_INVALID, f"{variable.name} is a finite number, not {value!r}", variable=variable.name)
            written.append(canonical_decimal(number) if variable.decimal else number)
        key = tuple(repr(w) for v, w in zip(self._order, written) if v.kind == VALUE)
        return _Written(tuple(written), key)

    def _payload_of(self, written: _Written) -> dict[str, Any]:
        document = self._payload
        for variable, value in zip(self._order, written.values):
            document = set_value(document, variable.address, value)
        return document

    def _batch_order(self, checked: list[_Written]) -> list[int]:
        """The order candidates are evaluated in: grouped by their ``VALUE`` key, groups in order of first appearance and
        the candidates of a group in input order (the group the session holds goes first)."""

        groups: dict[tuple[str, ...], list[int]] = {}
        if self._held is not None:
            groups[self._held.key] = []
        for index, written in enumerate(checked):
            groups.setdefault(written.key, []).append(index)
        return [index for members in groups.values() for index in members]

    def _evaluate_written(self, written: _Written, monitor: Any) -> Evaluation:
        session = self.session
        return session._monitored(monitor, self._origin_dir, lambda facts: self._evaluation(written, facts))

    def _evaluation(self, written: _Written, facts: dict[str, Any]) -> Evaluation:
        session, held = self.session, self._held
        if held is not None and held.key == written.key and held.refusal is None and self._current(held):
            document, components, planes = self._posed(held.document, written)
            lowered = reposed_lowering(held.lowered, document, components=components, observations=planes)
            session._count_reposed()
            evaluation = session.evaluation(document, self.outputs, self.exclude, self.targets, facts=facts, lowered=lowered,
                                            readings=self.readings)
            self._counts["identical" if document is held.document else "reposed"] += 1
            self._held = _Held(held.key, document, evaluation.lowered, held.catalog, held.model_kind, held.refusal)
        else:
            document = load_project(self._payload_of(written))
            evaluation = session.evaluation(document, self.outputs, self.exclude, self.targets, facts=facts,
                                            readings=self.readings)
            self._counts["lowered"] += 1
            self._held = _Held(written.key, document, evaluation.lowered, evaluation.catalog, session.model_kind,
                               repose_refusal(document, evaluation.lowered))
        self._counts["evaluated"] += 1
        return evaluation

    def _current(self, held: _Held) -> bool:
        """Whether the held lowering is still what the session lowers the Project with: the same model kind and the same
        catalog object (``run.project_catalog``: a release installed or made active since, an edited catalog file or
        another catalog given to the session is not)."""

        session = self.session
        return (session.model_kind == held.model_kind
                and stages.project_catalog(held.document, session.catalog, session._catalogs) is held.catalog)

    def _posed(self, document: ProjectDocumentV2, written: _Written) -> tuple[ProjectDocumentV2, list[str], list[str]]:
        """``document`` with the written positions, and the components and planes they move (``document`` itself when
        none moves): each moved pose built by validated construction, its rotation kept."""

        positions: dict[tuple[str, str], dict[int, float]] = {}
        for variable, value in zip(self._order, written.values):
            if variable.kind == POSE_POSITION:
                assert variable.holder is not None and variable.holder_id is not None and variable.axis is not None
                positions.setdefault((HOLDERS[variable.holder], variable.holder_id), {})[variable.axis] = value
        moved: dict[str, dict[str, Any]] = {"components": {}, "observations": {}}
        for holder in POSE_FIELDS:
            id_field = "instance_id" if holder == "components" else "observation_id"
            for item in getattr(document, holder):
                axes = positions.get((holder, getattr(item, id_field)))
                if not axes:
                    continue
                pose = getattr(item, POSE_FIELDS[holder])
                position = tuple(axes.get(i, old) for i, old in enumerate(pose.position_mm))
                if all(_same_bits(a, b) for a, b in zip(position, pose.position_mm)):
                    continue
                moved[holder][getattr(item, id_field)] = item.model_copy(update={
                    POSE_FIELDS[holder]: type(pose)(position_mm=position, quaternion_wxyz=pose.quaternion_wxyz)})
        if not moved["components"] and not moved["observations"]:
            return document, [], []
        update = {holder: tuple(moved[holder].get(getattr(item, "instance_id" if holder == "components" else "observation_id"), item)
                                for item in getattr(document, holder)) for holder in POSE_FIELDS if moved[holder]}
        return document.model_copy(update=update), list(moved["components"]), list(moved["observations"])


__all__ = ["POSE_POSITION", "VALUE", "ParametricError", "ParametricSession", "ParametricVariable"]


def _integral(variable: ParametricVariable, value: Any) -> int:
    """The ``int`` an integer member is written as: ``value`` itself, or a float or ``Decimal`` without a fraction."""

    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, Decimal):
        integral = value.is_finite() and value == value.to_integral_value()
    else:
        integral = math.isfinite(float(value)) and float(value).is_integer()
    if not integral:
        raise ParametricError(VALUE_INVALID, f"{variable.name} is an integer member: an integral number, not {value!r}",
                              variable=variable.name)
    return int(value)
