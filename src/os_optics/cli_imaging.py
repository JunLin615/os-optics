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
        if "map_per_um2" in values:
            return _point_count(values["map_per_um2"])
        return sum(_point_count(v) for k, v in values.items() if k not in ("x_um", "y_um", "z_um"))
    if isinstance(values, (list, tuple)):
        if values and isinstance(values[0], (list, tuple, dict)):
            return sum(_point_count(row) for row in values)
        return len(values)
    return 0


def _finite(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _components(sample: object, otf: bool) -> tuple[float, ...] | None:
    """An OTF sample is one (real, imaginary) pair. A missing component leaves a gap."""
    if otf:
        if isinstance(sample, (list, tuple)) and len(sample) == 2 and all(_finite(x) for x in sample):
            return tuple(sample)
        return None
    return (sample,) if _finite(sample) else None


def _curve(ref: str, arrays: dict[str, object]) -> str:
    values = arrays[ref]
    prefix, dot, name = ref.rpartition(".")
    tokens = name.split("_")
    otf = "otf" in tokens
    transfer = (otf or "mtf" in tokens) and isinstance(values, (list, tuple))
    count = len(values) if transfer else _point_count(values)
    parts = ["1 pt" if count == 1 else f"{count} pts"]
    axis = arrays.get(f"{prefix}{dot}frequencies_cyc_per_mm")
    if not (transfer and isinstance(axis, (list, tuple)) and axis and len(axis) == count and all(_finite(f) for f in axis)):
        return parts[0]

    # The request can specify frequencies in any order. Keep null samples in place so interpolation
    # never crosses an unavailable point (e.g. beyond the PSF map's Nyquist frequency).
    samples = sorted(zip(axis, values), key=itemgetter(0))
    parts.append(f"{samples[0][0]}-{samples[-1][0]} cyc/mm")
    for frequency in _DISPLAY_FREQUENCIES_CYC_PER_MM:
        i = next((j for j, (x, _) in enumerate(samples) if x >= frequency), None)
        if i is None:
            continue
        x, sample = samples[i]
        components = _components(sample, otf)
        if components is None:
            continue
        if x != frequency:
            if i == 0:
                continue
            left, sample = samples[i - 1]
            previous = _components(sample, otf)
            if previous is None:
                continue
            weight = (frequency - left) / (x - left)
            components = tuple(a + (b - a) * weight for a, b in zip(previous, components))
        value = ",".join(f"{y:.6g}" for y in components)
        parts.append(f"@{frequency}=({value})" if otf else f"@{frequency}={value}")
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
