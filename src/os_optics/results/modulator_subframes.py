"""Time-average the Fourier-lens irradiance of a fixed LCOS pattern using static tables."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any, Protocol

import numpy as np

from os_optics._vendor.shared_contracts.design_catalog.modulator import ModulatorModelV1, TabulatedPhaseResponseV1
from os_optics.results.modulator_field import IncidentBeam, ModulatorFieldResult, modulator_field, parse_request


WEIGHT_SUM_ATOL = 1e-12  # Absolute rounding allowance for one period of normalized quadrature weights.


class Subframe(Protocol):
    """One quadrature sample, as supplied by os-optics-lc's iter_subframe_phase_responses."""

    @property
    def time_s(self) -> float: ...

    @property
    def weight(self) -> float: ...

    @property
    def response(self) -> dict: ...


def _number(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    return float(value)


def mean_focal_irradiance(
    model: ModulatorModelV1,
    pattern: int | np.ndarray,
    beams: Sequence[IncidentBeam],
    request: Any,
    frames: Iterable[Subframe],
    *,
    period_s: float,
    max_frames: int,
) -> ModulatorFieldResult:
    """Propagate one synchronized period of LEVELS and average relative irradiance, never complex fields.

    Each sample replaces the model's phase responses for that call alone. The caller sets a propagation
    budget and supplies quadrature weights summing to one. Inspect each sample's static validity and
    normalization in scalars["frames"] before interpreting the mean. No temporal convergence is implied.
    """
    period = _number(period_s, "period_s")
    if period <= 0 or type(max_frames) is not int or max_frames < 1:
        raise ValueError("period_s and the integer max_frames must be positive")
    req = parse_request(request)
    if req.output.kind != "FOURIER_LENS" or req.include_complex_field:
        raise ValueError("mean focal irradiance requires a FOURIER_LENS intensity request")
    if model.mechanism != "LCOS_PHASE":
        raise ValueError("phase tables require LCOS_PHASE")
    fixed_pattern = pattern.copy() if isinstance(pattern, np.ndarray) else pattern
    fixed_beams = tuple(beams)
    device = model.model_dump(mode="json", exclude={"phase_responses"})
    samples = []
    previous = -1.0
    signature = None
    arrays = {}
    for i, frame in enumerate(frames):
        if i >= max_frames:
            raise ValueError("sequence exceeds max_frames")
        time = _number(frame.time_s, "time_s")
        weight = _number(frame.weight, "weight")
        if not previous < time < period or time < 0:
            raise ValueError("sample times must strictly increase in [0, period_s)")
        if weight < 0 or weight > 1 + WEIGHT_SUM_ATOL:
            raise ValueError("sample weights must be nonnegative fractions of one exposure")
        previous = time
        table = TabulatedPhaseResponseV1.model_validate(frame.response)
        current = (float(table.wavelength_nm), len(table.phase_rad))
        if signature is not None and current != signature:
            raise ValueError("all tables must share wavelength and level count")
        signature = current
        sample = {"time_s": time, "weight": weight, "source": table.source}
        samples.append(sample)
        if weight == 0:
            continue
        instant = ModulatorModelV1.model_validate(dict(device, phase_responses=[table]))
        result = modulator_field(instant, fixed_pattern, "LEVELS", fixed_beams, req)
        sample["scalars"] = result.scalars
        intensity = result.arrays["relative_irradiance_per_mm2"]
        if not arrays:
            arrays = {key: result.arrays[key] for key in ("u_mm", "v_mm")}
            arrays["relative_irradiance_per_mm2"] = np.zeros_like(intensity)
        arrays["relative_irradiance_per_mm2"] += weight * intensity
    if abs(math.fsum(s["weight"] for s in samples) - 1.0) > WEIGHT_SUM_ATOL:
        raise ValueError("sample weights must sum to one")
    return ModulatorFieldResult(scalars={"period_s": period, "frames": samples}, arrays=arrays)
