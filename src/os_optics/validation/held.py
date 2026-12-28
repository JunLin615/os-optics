"""Per-path validity for optical data read at the nearest stated point."""

from __future__ import annotations

from typing import Any

from ..contracts.basis import Assumed, Omitted, ValidityCheck, ValueBasis, WHOLE_RECORD, merge_bases
from ..errors import ErrorCode
from ..errors.status import AssumedInput, OmittedPart, ValueKind


#: The kinds of quantity a Gaussian beam state's numbers are read as (its radii, waists, Rayleigh ranges, divergences,
#: curvature radii: ``GEOMETRY_ONLY_METRICS``).
GAUSSIAN_KINDS = frozenset({"GEOMETRY"})
_ARRIVAL_PREFIX = "monitor:arrivals[]."
#: Arrival fields stated in the lab frame that no metric reads by that name: the chief ray's position and direction (the
#: geometry ``position_u_mm`` / ``direction_cosine_u`` read in the plane's frame).
_LAB_FRAME_FIELDS = {"beam.position_mm": GAUSSIAN_KINDS, "beam.direction": GAUSSIAN_KINDS}
def arrival_field_kinds() -> dict[str, frozenset[str]]:
    """An arrival's numbers beside its power and its Gaussian state, by the path ``monitor()`` gives them (``uv_mm``,
    ``pupil_rms_radius_mm``, ``polarization_state.s1``, ``beam.optical_path_length_mm`` ...), each with the kinds of
    quantity the metrics that read it read (``RESULT_FIELDS``, ``metric_quantity_kinds``), and the chief ray's lab-frame
    position and direction (``GEOMETRY``)."""

    from .descriptors import RESULT_FIELDS
    from .quantity_kinds import metric_quantity_kinds

    kinds: dict[str, set[str]] = {}
    for metric, paths in RESULT_FIELDS.items():
        for path in paths:
            if not path.startswith(_ARRIVAL_PREFIX):
                continue
            field = path.removeprefix(_ARRIVAL_PREFIX).split("[", 1)[0]
            if field.startswith("beam.gaussian.") or field in ("beam.power_W", "detected_power_W"):
                continue
            kinds.setdefault(field, set()).update(kind.value for kind in metric_quantity_kinds(metric))
    return {**{field: frozenset(k) for field, k in sorted(kinds.items()) if k}, **_LAB_FRAME_FIELDS}


def value_at(record: Any, field: str) -> Any:
    """The number (or vector of numbers) a dotted ``field`` names on ``record``, or ``None``."""

    value = record
    for name in field.split("."):
        value = getattr(value, name, None)
        if value is None:
            return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) or (isinstance(value, tuple) and value and all(isinstance(v, (int, float)) for v in value)):
        return value
    return None


def held_basis(scope: tuple[str, ...] | list[str], held) -> ValueBasis | None:
    """The entry of a power behind the surfaces ``scope`` (``power_out_of_scope_at``) some of which are there because the
    beam met optical data outside its domain and went on with the data's values at the nearest stated point (``held``:
    ``ArrivalRecord.held``). An ``ESTIMATE``: per held surface and parameter one ``HELD_AT_NEAREST_STATED_POINT`` assumption
    with the value the data was read at and one failed validity check with the stated range and the value asked for;
    ``BEAM_PART_ELSEWHERE`` for the other surfaces of ``scope``. ``None`` when no surface is held (the flat field says it)."""
    assumed: list[Assumed] = []
    validity: list[ValidityCheck] = []
    for item in held:
        at = (item.surface_id,)
        for parameter, unit, asked, read_at, minimum, maximum in item.parameters:
            assumed.append(Assumed(input=AssumedInput.HELD_AT_NEAREST_STATED_POINT, at=at, value=read_at, unit=unit, code=item.code))
            validity.append(ValidityCheck(parameter=parameter, unit=unit, minimum=minimum, maximum=maximum, observed=asked,
                                          within=False, at=at, code=item.code))
    if not assumed:
        return None
    held_at = {item.surface_id for item in held}
    rest = tuple(surface for surface in scope if surface not in held_at)
    return ValueBasis(kind=ValueKind.ESTIMATE, assumed=tuple(assumed), validity=tuple(validity),
                      omitted=(Omitted(part=OmittedPart.BEAM_PART_ELSEWHERE, at=rest),) if rest else ())


def qualify_arrival(arrival, held):
    """An index enters geometry and phase. Polarization tables enter polarization and power only."""
    index = held_basis((), [h for h in held if h.code == ErrorCode.MATERIAL_OUT_OF_RANGE.value])
    optical = held_basis((), [h for h in held if h.code != ErrorCode.COATING_OUT_OF_RANGE.value])
    if optical is None:
        return arrival
    bases = dict(arrival.value_basis or {})
    for field in arrival_field_kinds():
        basis = optical if field.startswith("polarization_state.") else index
        if basis and value_at(arrival, field) is not None:
            bases[field] = merge_bases(bases.get(field), basis, monotone=None)
    if index:
        for field in ("relative_path_mm", "group_delay_dispersion_mm2", "first_order.mirror_axis_deg",
                      "beam.basis.direction", "beam.basis.e1", "beam.basis.e2"):
            if value_at(arrival, field) is not None:
                bases[field] = index
        if arrival.first_order:
            bases["first_order.matrix"] = index
    if arrival.polarization_state and arrival.polarization_state.major_axis is not None:
        bases["polarization_state.major_axis"] = optical
    if arrival.beam.polarization:
        bases["beam.polarization.ex"] = bases["beam.polarization.ey"] = optical
    beam = arrival.beam
    gaussian = beam.gaussian
    if index and gaussian and gaussian.valid:
        entries = dict(gaussian.value_basis or {})
        entries.setdefault(WHOLE_RECORD, None)
        qualified = {key: merge_bases(entry, index, monotone=None) for key, entry in entries.items()}
        beam = beam.model_copy(update={"gaussian": gaussian.model_copy(update={"value_basis": qualified})})
    return arrival.model_copy(update={"beam": beam, "value_basis": bases})
