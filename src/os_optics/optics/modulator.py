"""Spatial light modulator device arithmetic: the single source of the pixel, response, tilt and footprint conventions.

The conventions are the Project contract's (``_vendor/shared_contracts/design_catalog/modulator.py``, module docstring), in
the lowered plane frame: ``u`` (the surface's ``u_axis``) is the device's +X, ``v = normal x u`` its +Y and the surface
normal its +Z, the outward normal of the active face. Coordinates ``(u, v)`` are in mm from the centre of the pixel array.

* Pixels: arrays are ``[row][column]``; column ``c`` (``0 .. Nx - 1``) is centred at ``u = (c - (Nx - 1) / 2) pitch_u``
  and row ``r`` (``0 .. Ny - 1``) at ``v = ((Ny - 1) / 2 - r) pitch_v``: column 0 lies at -u, row 0 at +v (the top row seen
  from +Z with +v up). A point belongs to the pixel whose centre is nearest (``footprint_pixels``).
* Response: a drive level ``g`` of a ``linear`` response is the phase ``stroke_rad g / levels`` with unit amplitude; of a
  ``table`` response the table's entry ``g`` (``level_phases``). A ``phase_rad`` pattern is its own phase (amplitude 1). A
  response holds at its own wavelength only (``response_at``: equal within ``RESPONSE_WAVELENGTH_REL_TOL``).
* Tilt: a mirror tilt ``t`` turns the normal ``n`` about the in-plane unit axis ``a`` right-handedly,
  ``n' = n cos t + (a x n) sin t`` (``a . n = 0``): a positive tilt about +v (+Y) turns the normal toward +u (+X)
  (``tilted_normal``; ``dmd_normals`` gives the on and off mirror normals).
* In-plane directions (the modulated polarization axis, the tilt axis) are at an angle from +u toward +v
  (``in_plane_axis``).
* Footprint shares: the weight of a beam's footprint nodes (``optics/complex_transmission.footprint``) in each pixel state,
  every node taken by its nearest pixel (``binary_shares``, ``weighted_share``).
* Region of interest: the pixels whose centres lie within a reach of given points, as offsets into the full array
  (``illuminated_roi``; ``crop`` keeps the original indices as the region's offsets).

Every step is ``+ - x /`` and ``sqrt``, and the angles go through ``math.exact_trig.cis``: the same bits in every runtime
(``docs/engine/NUMERICAL_CONVENTIONS.md`` section 4).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..math.exact_trig import cis
from ..math.vectors import cross, dot

Array = NDArray[np.float64]
IntArray = NDArray[np.intp]

#: Radians per degree (pi / 180, the nearest double).
DEG_TO_RAD = 0.017453292519943295
#: A phase response holds at a line whose vacuum wavelength equals its own within this relative difference (the two are
#: the same decimal value converted to binary64: they differ at most in the last bits).
RESPONSE_WAVELENGTH_REL_TOL = 1e-12


@dataclass(frozen=True)
class ModulatorResponseG:
    """A phase response at one vacuum wavelength (``contracts.optics.ModulatorLinearResponse`` / ``ModulatorTableResponse``):
    ``kind`` ``linear`` (``levels``, ``stroke_rad``) or ``table`` (``phase_rad`` and ``amplitude`` per level; ``amplitude``
    ``None``: 1)."""

    kind: str
    wavelength_nm: float
    levels: int
    data_kind: str
    stroke_rad: float = 0.0
    phase_rad: tuple[float, ...] = ()
    amplitude: tuple[float, ...] | None = None


@dataclass(frozen=True)
class PixelRoi:
    """A rectangle of pixels: ``columns`` x ``rows`` pixels from column ``column0`` and row ``row0`` of the full array (the
    original indices of its first pixel)."""

    column0: int
    row0: int
    columns: int
    rows: int


def pixel_centers(columns: IntArray, rows: IntArray, pixel_count: tuple[int, int], pitch_mm: tuple[float, float]) -> tuple[Array, Array]:
    """``(u, v)`` (mm) of the centres of the pixels at ``columns`` and ``rows`` (arrays of the same shape, or broadcastable):
    ``u = (c - (Nx - 1) / 2) pitch_u``, ``v = ((Ny - 1) / 2 - r) pitch_v``."""

    nx, ny = pixel_count
    u = (np.asarray(columns, dtype=np.float64) - (nx - 1) * 0.5) * pitch_mm[0]
    v = ((ny - 1) * 0.5 - np.asarray(rows, dtype=np.float64)) * pitch_mm[1]
    return u, v


def footprint_pixels(u: Array, v: Array, pixel_count: tuple[int, int], pitch_mm: tuple[float, float]) -> tuple[IntArray, IntArray, NDArray[np.bool_]]:
    """The nearest pixel of each point ``(u, v)``: its column and row (clipped into the array) and whether the point lies on
    the pixel array (within half a pitch of an edge pixel's centre)."""

    nx, ny = pixel_count
    column = np.rint(np.asarray(u, dtype=np.float64) / pitch_mm[0] + (nx - 1) * 0.5)
    row = np.rint((ny - 1) * 0.5 - np.asarray(v, dtype=np.float64) / pitch_mm[1])
    inside = (column >= 0.0) & (column <= nx - 1) & (row >= 0.0) & (row <= ny - 1)
    return (np.clip(column, 0, nx - 1).astype(np.intp), np.clip(row, 0, ny - 1).astype(np.intp), inside)


def pixel_values(pattern: float | NDArray, columns: IntArray, rows: IntArray) -> Array:
    """The pattern's values at ``(rows, columns)``: a uniform pattern's value everywhere, else ``pattern[row, column]``."""

    if isinstance(pattern, np.ndarray):
        return np.asarray(pattern[rows, columns], dtype=np.float64)
    return np.full(np.shape(columns), float(pattern))


def weighted_share(weight: Array, mask: NDArray[np.bool_]) -> float:
    """The share of the total ``weight`` that the ``mask`` nodes carry (an ordered sum: the same bits in every runtime)."""

    part = 0.0
    total = 0.0
    for w, m in zip(np.asarray(weight, dtype=np.float64).tolist(), np.asarray(mask).tolist()):
        total += w
        if m:
            part += w
    return part / total if total > 0.0 else 0.0


def binary_shares(u: Array, v: Array, weight: Array, pattern: float | NDArray, pixel_count: tuple[int, int],
                  pitch_mm: tuple[float, float]) -> tuple[float, float, float]:
    """``(on, off, outside)``: the shares of a footprint's weight (nodes ``(u, v)``, ``weight``) on pixels showing 1, on
    pixels showing 0 and off the pixel array (each node taken by its nearest pixel); they sum to 1."""

    columns, rows, inside = footprint_pixels(u, v, pixel_count, pitch_mm)
    on = inside & (pixel_values(pattern, columns, rows) != 0.0)
    on_share = weighted_share(weight, on)
    in_share = weighted_share(weight, inside)
    return on_share, in_share - on_share, 1.0 - in_share


def shown_value(pattern) -> float | None:
    """The one value every pixel of ``pattern`` shows (``scene.model.ModulatorPatternG``): a uniform pattern's value, or an
    array's when all its pixels are equal; ``None`` when its pixels differ or its array was not read."""

    if pattern.uniform_value is not None:
        return float(pattern.uniform_value)
    values = pattern.values
    if values is None or values.size == 0:
        return None
    first = float(values.flat[0])
    return first if bool(np.all(values == first)) else None


def response_at(responses: tuple[ModulatorResponseG, ...], wavelength_nm: float) -> ModulatorResponseG | None:
    """The response stated at the vacuum wavelength ``wavelength_nm`` (``None``: none holds there)."""

    for response in responses:
        if abs(response.wavelength_nm - wavelength_nm) <= RESPONSE_WAVELENGTH_REL_TOL * response.wavelength_nm:
            return response
    return None


def levels_problem(levels: Array, response: ModulatorResponseG) -> str | None:
    """Why ``levels`` are no drive levels of ``response`` (``None``: they all are): each is an integer in ``0 .. levels - 1``."""

    values = np.asarray(levels, dtype=np.float64)
    if values.size == 0:
        return None
    if not bool(np.all(np.isfinite(values))) or bool(np.any(values != np.floor(values))):
        return "drive levels are integers"
    low, high = float(values.min()), float(values.max())
    if low < 0.0 or high > response.levels - 1:
        return f"drive levels lie in 0 .. {response.levels - 1} (the response at {response.wavelength_nm:g} nm), found {low:g} .. {high:g}"
    return None


def level_phases(levels: Array, response: ModulatorResponseG) -> tuple[Array, Array]:
    """``(phase_rad, amplitude)`` of drive ``levels`` (valid levels: ``levels_problem`` is ``None``) through ``response``."""

    g = np.asarray(levels, dtype=np.float64)
    if response.kind == "linear":
        return response.stroke_rad * g / response.levels, np.ones_like(g)
    index = g.astype(np.intp)
    phase = np.asarray(response.phase_rad, dtype=np.float64)[index]
    amplitude = np.ones_like(g) if response.amplitude is None else np.asarray(response.amplitude, dtype=np.float64)[index]
    return phase, amplitude


def pattern_phases(content: str, values: Array, response: ModulatorResponseG | None) -> tuple[Array, Array]:
    """``(phase_rad, amplitude)`` of pattern ``values`` of ``content``: a ``phase_rad`` pattern is its own phase (amplitude
    1); a ``levels`` pattern goes through ``response`` (it must hold at the light's wavelength and take the levels:
    ``response_at``, ``levels_problem``)."""

    if content == "phase_rad":
        phase = np.asarray(values, dtype=np.float64)
        return phase, np.ones_like(phase)
    if content != "levels" or response is None:
        raise ValueError(f"a {content} pattern has no phase without a response at the light's wavelength")
    return level_phases(values, response)


def in_plane_axis(u_axis: Array, v_axis: Array, angle_deg: float) -> Array:
    """The unit in-plane direction at ``angle_deg`` from ``u_axis`` toward ``v_axis``."""

    c = cis(angle_deg * DEG_TO_RAD)
    return c.real * np.asarray(u_axis, dtype=np.float64) + c.imag * np.asarray(v_axis, dtype=np.float64)


def tilted_normal(normal: Array, axis: Array, tilt_deg: float) -> Array:
    """``normal`` turned by ``tilt_deg`` about the in-plane unit ``axis`` (right-handed): ``n cos t + (a x n) sin t``; a
    positive tilt about +v turns +normal toward +u."""

    c = cis(tilt_deg * DEG_TO_RAD)
    n = np.asarray(normal, dtype=np.float64)
    turned = c.real * n + c.imag * cross(np.asarray(axis, dtype=np.float64), n)
    return turned / math.sqrt(float(dot(turned, turned)))


def dmd_normals(normal: Array, u_axis: Array, v_axis: Array, tilt_axis_angle_deg: float, on_tilt_deg: float,
                off_tilt_deg: float) -> tuple[Array, Array, Array]:
    """``(on_normal, off_normal, tilt_axis)`` of a micromirror array whose face has ``normal`` and in-plane axes ``u_axis``,
    ``v_axis``: the mirror normals of the on (pattern 1) and off (pattern 0) states and the tilt axis."""

    axis = in_plane_axis(u_axis, v_axis, tilt_axis_angle_deg)
    return tilted_normal(normal, axis, on_tilt_deg), tilted_normal(normal, axis, off_tilt_deg), axis


def illuminated_roi(u: Array, v: Array, reach_mm: Array, pixel_count: tuple[int, int], pitch_mm: tuple[float, float]) -> PixelRoi | None:
    """The smallest rectangle of pixels holding every pixel whose centre lies within ``reach_mm`` (per point, along u and v)
    of a point ``(u, v)``, in original indices (``None``: no pixel centre lies within reach)."""

    nx, ny = pixel_count
    u, v, reach = (np.atleast_1d(np.asarray(a, dtype=np.float64)) for a in (u, v, reach_mm))
    u_low, u_high = float(np.min(u - reach)), float(np.max(u + reach))
    v_low, v_high = float(np.min(v - reach)), float(np.max(v + reach))
    column0 = max(0, math.ceil(u_low / pitch_mm[0] + (nx - 1) * 0.5))
    column1 = min(nx - 1, math.floor(u_high / pitch_mm[0] + (nx - 1) * 0.5))
    row0 = max(0, math.ceil((ny - 1) * 0.5 - v_high / pitch_mm[1]))
    row1 = min(ny - 1, math.floor((ny - 1) * 0.5 - v_low / pitch_mm[1]))
    if column1 < column0 or row1 < row0:
        return None
    return PixelRoi(column0, row0, column1 - column0 + 1, row1 - row0 + 1)


def crop(pattern: float | NDArray, roi: PixelRoi) -> NDArray:
    """The ``roi``'s part of a pattern array (``[row][column]``; a uniform value: a filled array of the region's shape);
    its element ``[i, j]`` is pixel ``(row0 + i, column0 + j)`` of the full array."""

    if isinstance(pattern, np.ndarray):
        return pattern[roi.row0:roi.row0 + roi.rows, roi.column0:roi.column0 + roi.columns]
    return np.full((roi.rows, roi.columns), float(pattern))


__all__ = ["DEG_TO_RAD", "ModulatorResponseG", "PixelRoi", "RESPONSE_WAVELENGTH_REL_TOL", "binary_shares", "crop", "dmd_normals",
           "footprint_pixels", "illuminated_roi", "in_plane_axis", "level_phases", "levels_problem", "pattern_phases", "pixel_centers",
           "pixel_values", "response_at", "tilted_normal", "weighted_share"]
