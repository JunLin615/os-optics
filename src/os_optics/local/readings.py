"""Readings of quantities on a Project evaluation or a run (os-optics#59; ``contracts/readings.py``).

A reading is a target without a comparison. It is lowered as a declared target of the same metric and selectors is
(``lowering._target_problems``: a source reference that is not a source, a metric that does not exist, a parameter its
metric does not take refuse that reading alone, with the target's code), measured by the targets' measurement path
(``validation.pipeline.measure_readings``) on the products the evaluation computed, and answered as a ``Quantity``:

* a value the measurement calls the model's (``PASS`` / ``WARNING``, no entry or a ``MODEL`` one): ``KNOWN`` (with a
  ``SAMPLING`` interval where a pupil-sampled power is known to its sampling resolution);
* a value known to lie in an interval (light the trace did not follow, an annular beam on an active area): ``BOUNDED``
  (``PROVEN`` interval, an upper end nothing bounds ``null``); a one-sided bound (``LOWER_BOUND`` / ``UPPER_BOUND``): ``BOUNDED``
  open on the other side;
* no value: ``NOT_COMPUTED`` where a capability the evaluation did not run would read it (``CAPABILITY_NOT_COMPUTED``, or an
  exclusion keeps it from running), ``NOT_APPLICABLE`` / ``OUT_OF_MODEL_SCOPE`` / ``UNKNOWN`` as the measurement says;
* an estimate (outside a validity limit, a stand-in input) or an undecided measurement: ``OUT_OF_MODEL_SCOPE`` / ``UNKNOWN``
  with the number kept where its ``value_basis`` says what it is.

The model-scope findings of the evaluation qualify a reading as they qualify a target that reads the same light
(``validity.reading_scope_checks``): its number becomes the model's number outside its validity (``OUT_OF_MODEL_SCOPE``, an
``ESTIMATE`` entry with the findings' checks). A selection that matches more than one beam (pair, operand) is refused for that
reading alone (``READING_AMBIGUOUS``), naming each candidate.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError

from .._vendor.shared_contracts.optical_design import ProjectDocumentV2
from .._vendor.shared_contracts.optical_design.design_content import TargetV1
from ..contracts.analysis import Interval, IntervalKind, Quantity, QuantityScope
from ..contracts.basis import ValueBasis, merge_bases
from ..contracts.project import Target
from ..contracts.readings import ReadingCandidate, ReadingRefusal, ReadingResultV1, ReadingV1
from ..errors import ErrorCode, Status
from ..errors.status import QuantityState, ValueKind
from .errors import LocalRunErrorCode, fail

#: What the measurement says of an interval that is a sampling resolution, not a bound (``validation/metrics.py``:
#: ``_power_interval``, ``_sampled_resolution``).
SAMPLING_SUBJECT = "within that resolution"
#: The comparison a reading's target is validated with and then drops (``Target`` requires one; a reading states none).
_DROPPED_MINIMUM = 0.0


def parse_readings(readings: Any) -> tuple[ReadingV1, ...]:
    """The readings of a request: a list of reading objects (``ReadingV1``), a mapping ``{"readings": [...]}`` or their JSON
    text. Refused whole (``READINGS_INVALID``) when it is not such a list, an item is not a reading or two share an id."""

    if isinstance(readings, (str, bytes)):
        try:
            readings = json.loads(readings)
        except ValueError as exc:
            raise fail(LocalRunErrorCode.READINGS_INVALID, f"readings are not JSON: {exc}", "readings") from None
    if isinstance(readings, Mapping) and set(readings) == {"readings"}:
        readings = readings["readings"]
    if not isinstance(readings, (list, tuple)):
        raise fail(LocalRunErrorCode.READINGS_INVALID, "readings are a list of reading objects ({reading_id, metric, ...}) or "
                   "{\"readings\": [...]}", "readings")
    parsed: list[ReadingV1] = []
    for index, item in enumerate(readings):
        try:
            parsed.append(item if isinstance(item, ReadingV1) else ReadingV1.model_validate(item))
        except ValidationError as exc:
            first = exc.errors()[0]
            where = ".".join(str(p) for p in first["loc"])
            raise fail(LocalRunErrorCode.READINGS_INVALID, f"reading {index}: {where + ': ' if where else ''}{first['msg']}",
                       f"readings[{index}]") from None
    seen: set[str] = set()
    for reading in parsed:
        if reading.reading_id in seen:
            raise fail(LocalRunErrorCode.READINGS_INVALID, f"reading_id {reading.reading_id!r} is given twice", "readings")
        seen.add(reading.reading_id)
    return tuple(parsed)


def reading_targets(readings: tuple[ReadingV1, ...], project: ProjectDocumentV2) -> tuple[dict[str, Target], dict[str, ReadingRefusal]]:
    """Each reading lowered to the Engine target it is read as (no comparison), or the refusal of a reading a declared target
    of the same metric and selectors could not be read as."""

    from .lowering import OpticalRoleV1, _target_problems

    sources = {c.instance_id for c in project.components if c.optical_role is OpticalRoleV1.SOURCE}
    targets: dict[str, Target] = {}
    refused: dict[str, ReadingRefusal] = {}
    for reading in readings:
        stated = reading.model_dump(exclude={"reading_id", "parameters"}, exclude_none=True)
        try:
            declared = TargetV1.model_validate({"target_id": reading.reading_id, **stated, "minimum": _DROPPED_MINIMUM,
                                                "parameters": [{"key": k, "value": v} for k, v in sorted(reading.parameters.items())]})
        except ValidationError as exc:
            refused[reading.reading_id] = ReadingRefusal(code=LocalRunErrorCode.TARGET_INVALID.value, message=_first(exc))
            continue
        problems = _target_problems(declared, project, sources)
        if problems:
            refused[reading.reading_id] = ReadingRefusal(code=problems[0].code.value, message="; ".join(p.message for p in problems))
            continue
        try:
            targets[reading.reading_id] = target_without_comparison(reading)
        except ValidationError as exc:
            refused[reading.reading_id] = ReadingRefusal(code=LocalRunErrorCode.TARGET_INVALID.value, message=_first(exc))
    return targets, refused


def target_without_comparison(reading: ReadingV1) -> Target:
    """The Engine target a reading is measured as: its metric and selectors, no comparison. ``Target`` requires a
    comparison of a declared requirement, so the target is validated with a minimum that is then dropped."""

    target = Target(target_id=reading.reading_id, metric=reading.metric, device_id=reading.device_instance_id,
                    observation_id=reading.observation_id, source_id=reading.source_id, source_id_b=reading.source_id_b,
                    wavelength_nm=reading.wavelength_nm, wavelength_nm_b=reading.wavelength_nm_b, parameters=dict(reading.parameters),
                    minimum=_DROPPED_MINIMUM)
    return target.model_copy(update={"minimum": None})


def _first(exc: ValidationError) -> str:
    first = exc.errors()[0]
    where = ".".join(str(p) for p in first["loc"])
    return f"{where + ': ' if where else ''}{first['msg']}"


def _scope(reading: ReadingV1, configuration_id: str | None) -> QuantityScope:
    path = reading.parameters.get("path_id")
    return QuantityScope(configuration_id=configuration_id, observation_id=reading.observation_id, source_id=reading.source_id,
                         path_id=path if isinstance(path, str) else None, surface_id=None, wavelength_nm=reading.wavelength_nm)


#: The clause a target's grading adds to the message of a value known to lie in an interval (``metrics._graded``): a
#: reading has no comparison, so its message keeps the interval and drops the verdict.
GRADED_CLAUSE = ": the target is met"


def _reading_message(message: str | None) -> str | None:
    """A reading's message: its comparison-free target's, less the verdict on a target that does not exist."""

    if message and message.endswith(GRADED_CLAUSE):
        return message[:-len(GRADED_CLAUSE)]
    return message


def reading_quantity(reading: ReadingV1, mv: Any, result: Any, configuration_id: str | None = None,
                     marks: tuple[tuple[str, tuple[Any, ...]], ...] = ()) -> ReadingResultV1:
    """The answer to ``reading`` from its measurement ``mv`` (``MetricValue``) and the result of its comparison-free target
    (``TargetResult``), qualified by the model-scope findings ``marks`` (``(code, validity checks)``) that touch the light it
    reads (module docstring)."""

    from ..results.basis import basis_of

    codes = tuple(code for code in result.issue_codes if code != ErrorCode.TARGET_NOT_MET.value)
    if mv.candidates and result.value is None:
        return ReadingResultV1(reading_id=reading.reading_id, metric=reading.metric, refusal=ReadingRefusal(
            code=LocalRunErrorCode.READING_AMBIGUOUS.value, message=result.message or mv.message,
            candidates=tuple(ReadingCandidate.model_validate(c) for c in mv.candidates)))
    common = dict(quantity_id=reading.reading_id, name=reading.metric, unit=result.unit or mv.unit or None,
                  scope=_scope(reading, configuration_id), message=_reading_message(result.message), depends_on=codes)
    reason = codes[0] if codes else result.status.value
    basis: ValueBasis | None = basis_of(result, "value")
    status = result.status
    bounds = mv.untraced if mv.untraced is not None else ((mv.lower, mv.value) if mv.lower is not None and mv.value is not None else None)
    if status is Status.NOT_APPLICABLE:
        quantity = Quantity(state=QuantityState.NOT_APPLICABLE, reason=reason, **common)
    elif status is Status.OUT_OF_MODEL_SCOPE:
        valued = result.value is not None and basis is not None
        quantity = Quantity(state=QuantityState.OUT_OF_MODEL_SCOPE, reason=reason, value=result.value if valued else None,
                            value_basis=basis if valued else None, **common)
    elif result.value is None and bounds is None:
        computed = ErrorCode.CAPABILITY_NOT_COMPUTED.value not in codes
        quantity = Quantity(state=QuantityState.UNKNOWN if computed else QuantityState.NOT_COMPUTED, reason=reason, **common)
    elif bounds is not None:
        low, high = bounds
        sampling = mv.subject.startswith(SAMPLING_SUBJECT)
        interval = Interval(lower=low, upper=high if math.isfinite(high) else None,
                            kind=IntervalKind.SAMPLING if sampling else IntervalKind.PROVEN)
        known = sampling and status in (Status.PASS, Status.WARNING) and (basis is None or basis.kind is ValueKind.MODEL)
        if known and result.value is not None:
            quantity = Quantity(state=QuantityState.KNOWN, value=result.value, interval=interval, value_basis=basis, **common)
        else:
            quantity = Quantity(state=QuantityState.BOUNDED, value=result.value, interval=interval,
                                value_basis=basis if result.value is not None else None, **common)
    else:
        kind = ValueKind.MODEL if basis is None else basis.kind
        if status in (Status.PASS, Status.WARNING) and kind is ValueKind.MODEL:
            quantity = Quantity(state=QuantityState.KNOWN, value=result.value, value_basis=basis, **common)
        elif status in (Status.PASS, Status.WARNING) and kind in (ValueKind.LOWER_BOUND, ValueKind.UPPER_BOUND):
            lower = kind is ValueKind.LOWER_BOUND
            quantity = Quantity(state=QuantityState.BOUNDED, value=result.value, value_basis=basis, **common, interval=Interval(
                lower=result.value if lower else None, upper=None if lower else result.value, kind=IntervalKind.PROVEN))
        else:
            out = status is Status.OUT_OF_MODEL_SCOPE or (basis is not None and basis.out_of_validity)
            quantity = Quantity(state=QuantityState.OUT_OF_MODEL_SCOPE if out else QuantityState.UNKNOWN, reason=reason,
                                value=result.value if basis is not None else None, value_basis=basis, **common)
    return ReadingResultV1(reading_id=reading.reading_id, metric=reading.metric, quantity=_outside_model(quantity, marks))


def _outside_model(quantity: Quantity, marks: tuple[tuple[str, tuple[Any, ...]], ...]) -> Quantity:
    """``quantity`` with the model-scope findings ``marks`` that touch its light: a number becomes the model's number outside
    its validity (``OUT_OF_MODEL_SCOPE``, reason the first finding's code, an ``ESTIMATE`` entry with their checks and the
    stand-ins they state the number was computed with -- ``ScopeChecks.assumed`` -- beside what qualified it); a quantity
    without a number keeps its state and names the findings in ``depends_on``."""

    if not marks:
        return quantity
    found = tuple(dict.fromkeys(code for code, _ in marks))
    depends_on = (*quantity.depends_on, *(code for code in found if code not in quantity.depends_on))
    if quantity.value is None:
        return quantity.model_copy(update={"depends_on": depends_on})
    scope = ValueBasis(kind=ValueKind.ESTIMATE, validity=tuple(check for _, checks in marks for check in checks),
                       assumed=tuple(dict.fromkeys(a for _, checks in marks for a in getattr(checks, "assumed", ()))))
    out_of_scope = quantity.state is QuantityState.OUT_OF_MODEL_SCOPE
    return Quantity.model_validate({**quantity.model_dump(mode="python"), "state": QuantityState.OUT_OF_MODEL_SCOPE,
                                    "reason": quantity.reason if out_of_scope else found[0], "depends_on": depends_on,
                                    "value_basis": merge_bases(quantity.value_basis, scope, monotone=None)})


def not_computed(reading: ReadingV1, excluded: tuple[str, ...], configuration_id: str | None = None) -> ReadingResultV1:
    """The answer to a reading whose metric reads a capability the evaluation excluded: ``NOT_COMPUTED``."""

    return ReadingResultV1(reading_id=reading.reading_id, metric=reading.metric, quantity=Quantity(
        quantity_id=reading.reading_id, name=reading.metric, scope=_scope(reading, configuration_id), state=QuantityState.NOT_COMPUTED,
        reason=ErrorCode.CAPABILITY_NOT_COMPUTED.value,
        message=f"the evaluation excludes {', '.join(excluded)}, which metric {reading.metric} reads: evaluate without that exclusion"))


def read_quantities(readings: tuple[ReadingV1, ...], project: ProjectDocumentV2, request: Any, result: Any, *, state: Any,
                    executed: tuple[str, ...], excluded: dict[str, tuple[str, ...]] | None = None, scope_rows: Any = None,
                    configuration_id: str | None = None) -> tuple[ReadingResultV1, ...]:
    """The answer to each reading of an evaluation of ``request`` (the lowering of ``project``) that executed the Engine
    capabilities ``executed`` over ``state`` and produced ``result``, in the order given: ``excluded`` holds, per reading id,
    the excluded capabilities its metric reads (it is not computed); ``scope_rows`` the model-scope findings (their rows, or
    ``ModelScopeIssue`` objects; ``None``: not computed)."""

    from ..validation.pipeline import measure_readings
    from .validity import reading_scope_checks

    excluded = excluded or {}
    targets, refused = reading_targets(readings, project)
    measured_ids = [r.reading_id for r in readings if r.reading_id in targets and not excluded.get(r.reading_id)]
    measured = dict(zip(measured_ids, measure_readings(request, tuple(targets[i] for i in measured_ids), state=state,
                                                        executed=executed), strict=True)) if measured_ids else {}
    rows = None if scope_rows is None else [row.as_dict() if hasattr(row, "as_dict") else row for row in scope_rows]
    numerical = request.configuration.numerical
    answers = []
    for reading in readings:
        rid = reading.reading_id
        if rid in refused:
            answers.append(ReadingResultV1(reading_id=rid, metric=reading.metric, refusal=refused[rid]))
        elif excluded.get(rid):
            answers.append(not_computed(reading, excluded[rid], configuration_id))
        else:
            mv, target_result = measured[rid]
            marks = () if rows is None else reading_scope_checks(targets[rid], rows, result, numerical)
            answers.append(reading_quantity(reading, mv, target_result, configuration_id, marks))
    return tuple(answers)


__all__ = ["SAMPLING_SUBJECT", "not_computed", "parse_readings", "read_quantities", "reading_quantity", "reading_targets",
           "target_without_comparison"]
