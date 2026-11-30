"""Conditional transmission and target comparisons for a selected engineering evidence row.

All powers refer to one observation and one illumination. The caller supplies the optical
response with just the selected loss mechanism removed. The physical trace and its energy
ledger are left intact. In particular, internal attenuation can include scattering.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from .units import MM_PER_CM


@dataclass(frozen=True)
class _Interval:
    low: float
    high: float
    low_closed: bool = True
    high_closed: bool = True

    def document(self, kind: str) -> dict[str, Any]:
        return {"kind": kind, "minimum": self.low, "maximum": self.high,
                "minimum_inclusive": self.low_closed, "maximum_inclusive": self.high_closed}

    def scaled(self, power: float) -> _Interval:
        if power == 0:
            return _Interval(0, 0)
        return _Interval(power * self.low, power * self.high, self.low_closed, self.high_closed)

    def minus(self, other: _Interval) -> _Interval:
        return _Interval(self.low - other.high, self.high - other.low,
                         self.low_closed and other.high_closed, self.high_closed and other.low_closed)


def _nonnegative(value: float, label: str) -> float:
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{label} must be finite and nonnegative")
    return value


def _assess(interval: _Interval, minimum: float | None, maximum: float | None) -> str:
    if minimum is None and maximum is None:
        return "NO_TARGET"
    if minimum is not None and (interval.high < minimum or
                                (interval.high == minimum and not interval.high_closed)):
        return "UNMET"
    if maximum is not None and (interval.low > maximum or
                                (interval.low == maximum and not interval.low_closed)):
        return "UNMET"
    if (minimum is None or interval.low >= minimum) and (maximum is None or interval.high <= maximum):
        return "MET"
    return "INDETERMINATE"


def _evidence_value(option: dict[str, Any], band: tuple[Decimal, Decimal], manufacturer_average: bool) -> str:
    scope = option["spectral_scope"]
    if scope == "listed_wavelengths":
        if band[0] == band[1]:
            for wavelength, value in option["points_um"]:
                if Decimal(wavelength) == band[0]:
                    return value
        raise ValueError("a listed wavelength must match the evaluation wavelength exactly")
    native_band = tuple(Decimal(value) for value in option["band_um"])
    if scope == "band_average":
        if not manufacturer_average or band != native_band:
            raise ValueError("a manufacturer band average requires the complete stated band and original weighting")
    elif scope == "continuous_band":
        if band[0] < native_band[0] or band[1] > native_band[1]:
            raise ValueError("requested wavelengths extend outside the selected evidence")
    else:
        raise ValueError(f"unsupported evidence spectral scope {scope!r}")
    return option["value"]


def _transmission(option: dict[str, Any], value: str, path_mm: float) -> tuple[_Interval, str]:
    quantity, relation = option["quantity"], option["relation"]
    number = _nonnegative(float(value), "evidence value")
    if quantity in ("attenuation", "bulk_absorption") and option["unit"] == "cm^-1":
        if path_mm == 0:
            return _Interval(1, 1), "EXACT"
        number = math.exp(-number * (path_mm / MM_PER_CM))
        relation = {"<=": ">=", "<": ">", ">=": "<=", ">": "<", "=": "=", "~": "~"}[relation]
    elif quantity == "external_transmittance" and option["unit"] == "1":
        if number > 1:
            raise ValueError("external transmittance must be between zero and one")
    else:
        raise ValueError(f"unsupported budget quantity or unit: {quantity} {option['unit']}")
    if relation in (">", ">="):
        return _Interval(number, 1, relation == ">=", True), "LOWER_BOUND"
    if relation in ("<", "<="):
        return _Interval(0, number, True, relation == "<="), "UPPER_BOUND"
    if relation in ("~", "="):
        # A typical value or a fixed design allowance is an estimate of the actual component.
        return _Interval(number, number), "ESTIMATE"
    raise ValueError(f"unsupported evidence relation {relation!r}")


def _baseline(reference: float, bounds: tuple[float, float] | None) -> tuple[_Interval, str]:
    if bounds is None:
        interval = _Interval(0, reference)
    else:
        low, high = bounds
        interval = _Interval(_nonnegative(low, "baseline minimum"), _nonnegative(high, "baseline maximum"))
        if interval.low > interval.high:
            raise ValueError("baseline minimum exceeds maximum")
    return interval, "TRACE_VALUE" if interval.low == interval.high else "INTERVAL"


def _comparison(baseline: _Interval, selected: _Interval, kind: str, skip: bool,
                minimum_W: float | None, maximum_W: float | None) -> dict[str, Any]:
    if minimum_W is not None:
        minimum_W = _nonnegative(minimum_W, "minimum_W")
    if maximum_W is not None:
        maximum_W = _nonnegative(maximum_W, "maximum_W")
    if minimum_W is not None and maximum_W is not None and minimum_W > maximum_W:
        raise ValueError("target minimum exceeds maximum")
    assessment = _assess(selected, minimum_W, maximum_W)
    if kind in ("ESTIMATE", "ESTIMATED_INTERVAL") and assessment in ("MET", "UNMET"):
        assessment = f"ESTIMATED_{assessment}"
    original = _assess(baseline, minimum_W, maximum_W)
    if skip:
        delta, delta_kind = _Interval(0, 0), "EXACT"
    else:
        delta = selected.minus(baseline)
        delta_kind = "VALUE" if delta.low == delta.high else "INTERVAL"
        if kind in ("ESTIMATE", "ESTIMATED_INTERVAL"):
            delta_kind = "ESTIMATE" if delta.low == delta.high else "ESTIMATED_INTERVAL"
    # Compare the reported floors and ceilings separately. These are movements of the
    # budget endpoints, not a measured gain or loss of optical power.
    return {"selected_power_W": selected.document(kind), "delta_power_W": delta.document(delta_kind),
            "budget_endpoint_change_W": {"minimum": selected.low - baseline.low,
                                         "maximum": selected.high - baseline.high},
            "target": {"minimum_W": minimum_W, "maximum_W": maximum_W, "baseline_assessment": original,
                       "selected_assessment": assessment, "assessment_changed": original != assessment}}


def evaluate_budget(option: dict[str, Any] | None, *, band_um: tuple[Decimal, Decimal], path_mm: float,
                    incident_power_W: float, minimum_W: float | None = None, maximum_W: float | None = None,
                    baseline_power_W: tuple[float, float] | None = None, transmission_scale: float = 1.0,
                    manufacturer_average: bool = False) -> dict[str, Any]:
    """Compare a conditional power budget with the original (skip) power or interval.

    incident_power_W times transmission_scale is the collected power with the selected
    mechanism at unit transmission. For an internal coefficient the reference retains both
    faces. For external transmission the reference bypasses both faces and the substrate.
    The original physical run may differ in its surface model from a specified finished
    component. Supply its actual observation power interval as baseline_power_W when known.
    With no baseline, pass an incident power that bounds the original response and leave
    transmission_scale at one, or supply the physical baseline interval explicitly.

    A point query repeats the wavelength in band_um. A band-average query represents the
    manufacturer's own interval and weighting, and must explicitly request manufacturer_average.
    """
    band = tuple(Decimal(str(value)) for value in band_um)
    if len(band) != 2 or not all(v.is_finite() and v > 0 for v in band) or band[0] > band[1]:
        raise ValueError("band_um must be a positive ordered pair")
    path_mm = _nonnegative(path_mm, "path_mm")
    power = _nonnegative(incident_power_W, "incident_power_W")
    scale = _nonnegative(transmission_scale, "transmission_scale")
    if scale > 1:
        raise ValueError("transmission_scale must be at most one")
    reference = power * scale
    baseline, base_kind = _baseline(reference, baseline_power_W)
    report = {
        "option_id": None, "evidence": option, "band_um": [str(v) for v in band], "path_mm": path_mm,
        "unit_response_power_W": reference, "baseline_power_W": baseline.document(base_kind),
        "spectral_scope": None, "input_quantity": None, "transmission": None,
    }
    if option is None:
        selected, selected_kind = baseline, base_kind
    else:
        value = _evidence_value(option, band, manufacturer_average)
        transmission, kind = _transmission(option, value, path_mm)
        selected = transmission.scaled(reference)
        selected_kind = "EXACT" if reference == 0 else kind
        report.update(option_id=option["option_id"], spectral_scope=option["spectral_scope"],
                      input_quantity={"quantity": option["quantity"], "unit": option["unit"], "relation": option["relation"],
                                      "value": value}, transmission=transmission.document(kind))
    report.update(_comparison(baseline, selected, selected_kind, option is None, minimum_W, maximum_W))
    return report


def evaluate_budget_lines(option: dict[str, Any] | None, *, lines: list[tuple[Decimal, float, float]],
                          baseline_power_W: tuple[float, float] | None, minimum_W: float | None = None,
                          maximum_W: float | None = None, additional_upper_W: float = 0.0) -> dict[str, Any]:
    """Sum independent arrivals using their own wavelength (um), traversed length (mm) and unit-response power (W).

    additional_upper_W bounds passive, unresolved contributions for which no change of
    throughput can be inferred. The caller must establish this cap for the scenario.
    The transmission ratio refers to the traced direct arrivals only.

    No spectral weights are inferred. A manufacturer's native band average cannot substitute
    for the response at any one of these wavelengths. Interfering arrivals must be handled
    by a field calculation and must not be passed as incoherent powers.
    """
    if not lines:
        raise ValueError("at least one independent arrival is required")
    additional_upper_W = _nonnegative(additional_upper_W, "additional_upper_W")
    row_reports = []
    intervals = []
    kinds = set()
    for wavelength, path, reference in lines:
        result = evaluate_budget(option, band_um=(wavelength, wavelength), path_mm=path, incident_power_W=reference)
        row_reports.append({key: result[key] for key in ("band_um", "path_mm", "unit_response_power_W", "input_quantity",
                                                         "transmission", "selected_power_W")})
        power = result["selected_power_W"]
        intervals.append(_Interval(power["minimum"], power["maximum"], power["minimum_inclusive"], power["maximum_inclusive"]))
        kinds.add(power["kind"])
    reference = math.fsum(row["unit_response_power_W"] for row in row_reports)
    baseline, base_kind = _baseline(reference + additional_upper_W, baseline_power_W)
    selected = _Interval(math.fsum(v.low for v in intervals), math.fsum(v.high for v in intervals),
                         all(v.low_closed for v in intervals), all(v.high_closed for v in intervals))
    if option is None:
        kind, selected = base_kind, baseline
    else:
        # One source statistic applies across all rows; zero incident power or path may be exact.
        nonexact = kinds - {"EXACT"}
        kind = nonexact.pop() if nonexact else "EXACT"
    weighted_t = None
    if option is not None and reference > 0:
        weighted_t = _Interval(selected.low / reference, selected.high / reference,
                               selected.low_closed, selected.high_closed).document(kind)
    if option is not None and additional_upper_W > 0:
        selected = _Interval(selected.low, selected.high + additional_upper_W, selected.low_closed, selected.high_closed)
        if kind == "ESTIMATE":
            kind = "ESTIMATED_INTERVAL"
        elif kind == "EXACT":
            kind = "INTERVAL"
    wavelengths = [Decimal(str(line[0])) for line in lines]
    return {"option_id": option["option_id"] if option else None, "evidence": option,
            "additional_upper_W": additional_upper_W,
            "spectral_scope": option["spectral_scope"] if option else None, "lines": row_reports,
            "band_um": [str(min(wavelengths)), str(max(wavelengths))], "unit_response_power_W": reference,
            "transmission": weighted_t, "baseline_power_W": baseline.document(base_kind),
            **_comparison(baseline, selected, kind, option is None, minimum_W, maximum_W)}
