"""Text view of an imaging analysis. The JSON document remains the source of every displayed sample."""

from __future__ import annotations

import math
from operator import itemgetter

from .contracts.analysis import AnalysisResultV1

# Display frequencies only. The request still determines the grid used by the analysis.
_DISPLAY_FREQUENCIES_CYC_PER_MM = (50, 100)


def _point_count(values: object) -> int:
    """Count samples, including null slots. A focal-field pixel can carry both irradiance and flux."""
    if isinstance(values, dict):
        if "electric_irradiance_W_per_um2" in values:
            return _point_count(values["electric_irradiance_W_per_um2"])
        return sum(_point_count(v) for k, v in values.items() if k not in ("x_um", "y_um", "z_um"))
    if isinstance(values, (list, tuple)):
        if values and isinstance(values[0], (list, tuple, dict)):
            return sum(_point_count(row) for row in values)
        return len(values)
    return 0


def _finite(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _curve(ref: str, arrays: dict[str, object]) -> str:
    values = arrays[ref]
    count = _point_count(values)
    parts = ["1 pt" if count == 1 else f"{count} pts"]
    prefix, dot, name = ref.rpartition(".")
    axis = arrays.get(f"{prefix}{dot}frequencies_cyc_per_mm")
    if not ("mtf" in name.split("_")
            and isinstance(axis, (list, tuple)) and axis and all(_finite(f) for f in axis)
            and isinstance(values, (list, tuple)) and len(values) == len(axis)):
        return parts[0]

    # The request can specify frequencies in any order. Keep null samples in place so interpolation
    # never crosses an unavailable point (e.g. beyond the PSF map's Nyquist frequency).
    samples = sorted(zip(axis, values), key=itemgetter(0))
    parts.append(f"{samples[0][0]}-{samples[-1][0]} cyc/mm")
    for frequency in _DISPLAY_FREQUENCIES_CYC_PER_MM:
        i = next((j for j, (x, _) in enumerate(samples) if x >= frequency), None)
        if i is None:
            continue
        x, y = samples[i]
        if not _finite(y):
            continue
        if x != frequency:
            if i == 0 or not _finite(samples[i - 1][1]):
                continue
            left, previous = samples[i - 1]
            y = previous + (y - previous) * (frequency - left) / (x - left)
        parts.append(f"@{frequency}={y:.6g}")
    return ", ".join(parts)


def imaging_summary(doc: AnalysisResultV1) -> str:
    """One line per referenced array, with the qualifications of the quantity that cites it."""
    rows = [q for q in doc.quantities if q.values_ref is not None]
    if not rows:
        return "No curves or maps in this analysis. Use --format json for scalar quantities and reasons."
    width = max(len(q.quantity_id) for q in rows)
    state_width = max(len(q.state.value) for q in rows)
    lines = []
    for q in rows:
        details = _curve(q.values_ref, doc.arrays)
        if q.value_basis is not None:
            details += f" [{q.value_basis.kind.value}]"
        note = ": ".join(part for part in (q.reason, q.message) if part)
        if note:
            details += f"  ({' '.join(note.splitlines())})"
        lines.append(f"{q.quantity_id:<{width}}  {q.state.value:<{state_width}}  {details}")
    return "\n".join(lines)
