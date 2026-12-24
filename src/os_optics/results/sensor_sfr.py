"""Spatial frequency response of a lens on a pixel array: the optical MTF times the MTF of a pixel's light-sensitive area.

The light-sensitive area is the rectangle of the detector response (``results.detector``): centred in its cell, ``sqrt(fill)`` of the pitch
on each axis. Averaging the image over it multiplies the transfer at the frequency ``f (e_u, e_v)`` by
``sinc(f e_u w_u) sinc(f e_v w_v)``, with ``sinc(x) = sin(pi x) / (pi x)`` and the widths ``w``. The response is a magnitude, as a
slanted-edge measurement gives it: a contrast reversal of the lens or of the pixel reads positive.

The pixel array resolves frequencies up to half a cycle per pitch along each of its axes. Along a direction the limit is where the
direction leaves that rectangle, so a diagonal of square pixels reaches ``sqrt(2)`` times further than a row.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .._vendor.shared_contracts.optical_design.detector import DetectorModelV1
from .quantity import modeled, unavailable

HALF = 0.5
ABOVE_HALF = "SFR_ABOVE_HALF"
_BISECTIONS = 60
_BASIS = "optical MTF times the MTF of the pixel's light-sensitive area"

Point = tuple[float, dict[str, Any]]  # a frequency and the quantity that states the optical MTF there


def _widths(detector: DetectorModelV1) -> tuple[float, float]:
    share = math.sqrt(detector.fill_factor)  # type: ignore[arg-type]
    u, v = detector.pixel_pitch_mm  # type: ignore[misc]
    return share * u, share * v


def pixel_mtf(detector: DetectorModelV1, along: NDArray[np.float64], frequency: float) -> float:
    """Magnitude of the pixel's transfer at a frequency along the unit vector ``along`` in the detector's ``(u, v)`` axes."""

    return abs(math.prod(float(np.sinc(frequency * float(e) * w)) for e, w in zip(along, _widths(detector), strict=True)))


def nyquist(detector: DetectorModelV1, along: NDArray[np.float64]) -> float:
    """The largest frequency along a direction that the pixel array samples without aliasing."""

    return min(0.5 / (pitch * abs(float(e))) for e, pitch in zip(along, detector.pixel_pitch_mm, strict=True) if e)  # type: ignore[arg-type]


def model(detector: DetectorModelV1) -> dict[str, Any]:
    return {"quantity": "|optical transfer| x |pixel transfer|", "light_sensitive_width_mm": list(_widths(detector)),
            "assumptions": ["the light-sensitive area is a rectangle centred in each cell, sqrt(fill_factor) of the pitch on both axes, with uniform response",
                            "the response is a magnitude, so a contrast reversal reads positive; mtf[].transfer keeps the sign",
                            "the colours keep the weights of the request, and the detector's quantum efficiency is not applied",
                            "no aliased light, crosstalk, charge diffusion, demosaicing, sharpening or other image processing"]}


def _scaled(optical: dict[str, Any], factor: float) -> dict[str, Any]:
    """The optical quantity's status with its value and its readings times the pixel's MTF."""

    if optical["status"] == "MODELED":
        doc = modeled("1", _BASIS, value=factor * optical["value"])
    else:
        doc = {**unavailable("1", optical["reason"], optical["message"]), "cause": optical["cause"]}
    if "numerical" in optical:
        found = optical["numerical"]
        doc["numerical"] = {"pupil_samples": found["pupil_samples"], "values": [None if v is None else factor * v for v in found["values"]]}
    return doc


def _half(detector: DetectorModelV1, along: NDArray[np.float64], points: Sequence[Point]) -> dict[str, Any]:
    """The lowest frequency where the response falls to one half, between the two computed frequencies that enclose it.

    The optical MTF is linear between them and the pixel's MTF is exact. A frequency without a value leaves open where the response fell."""

    low, before = 0.0, 1.0
    for frequency, optical in points:
        if optical["status"] != "MODELED":
            return {**unavailable("cycles/mm", optical["reason"], f"no MTF at {frequency:g} cycles/mm: {optical['message']}"), "cause": optical["cause"]}
        after = optical["value"]
        if pixel_mtf(detector, along, frequency) * after < HALF:
            a, b = low, frequency
            for _ in range(_BISECTIONS):
                middle = 0.5 * (a + b)
                between = before + (after - before) * (middle - low) / (frequency - low)
                a, b = (middle, b) if pixel_mtf(detector, along, middle) * between >= HALF else (a, middle)
            return {**modeled("cycles/mm", "the optical MTF is linear between the enclosing computed frequencies", value=0.5 * (a + b)),
                    "between_cyc_per_mm": [low, frequency]}
        low, before = frequency, after
    return {**unavailable("cycles/mm", ABOVE_HALF, f"the response is still at least one half at {low:g} cycles/mm, the highest computed frequency"),
            "cause": "MODEL", "between_cyc_per_mm": [low, None]}


def response(detector: DetectorModelV1, along: NDArray[np.float64], curve: Sequence[Point], limit: Point) -> dict[str, Any]:
    """One direction's response at the requested frequencies and at its Nyquist frequency ``limit``."""

    frequency, optical = limit
    factor = pixel_mtf(detector, along, frequency)
    return {"nyquist_cyc_per_mm": frequency,
            "sfr_at_nyquist": {**_scaled(optical, factor), "pixel_mtf": factor, "optical_mtf": optical},
            "sfr50_frequency": _half(detector, along, sorted((*curve, limit), key=lambda point: point[0])),
            "curve": [{"frequency_cyc_per_mm": f, "pixel_mtf": pixel_mtf(detector, along, f), "sfr": _scaled(q, pixel_mtf(detector, along, f))}
                      for f, q in curve]}


__all__ = ["ABOVE_HALF", "model", "nyquist", "pixel_mtf", "response"]
