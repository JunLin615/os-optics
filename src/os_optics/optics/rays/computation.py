"""Pure homogeneous-segment arithmetic on resolved distances and material values."""

from __future__ import annotations

from typing import overload

import numpy as np
from numpy.typing import NDArray

from ...math.exact_trig import exp, exp_float, expm1

Array = NDArray[np.float64]
CArray = NDArray[np.complex128]
Scalar = float | np.float64
Distance = Scalar | Array


def point_along_ray(origin: Array, direction: Array, distance: Distance) -> Array:
    """Position at a scalar distance or at one already broadcast along the vector axes."""
    return origin + distance * direction


@overload
def optical_path_after(path: Distance, index: Distance, distance: Array) -> Array: ...


@overload
def optical_path_after(path: Scalar, index: Scalar, distance: Scalar) -> Scalar: ...


@overload
def optical_path_after(path: Distance, index: Distance, distance: Distance) -> Distance: ...


def optical_path_after(path: Distance, index: Distance, distance: Distance) -> Distance:
    return path + index * distance


@overload
def path_lengths_after(opl: Distance, length: Distance, index: Distance, distance: Array) -> tuple[Array, Array]: ...


@overload
def path_lengths_after(opl: Scalar, length: Scalar, index: Scalar, distance: Scalar) -> tuple[Scalar, Scalar]: ...


def path_lengths_after(opl: Distance, length: Distance, index: Distance, distance: Distance) -> tuple[Distance, Distance]:
    """Optical and geometric path lengths, with the caller's phase index and distance."""
    return optical_path_after(opl, index, distance), length + distance


def segment_arrival(
    origin: Array, point: Array, rows: NDArray[np.bool_], opl: Array, length: Array, index: Distance, distance: Array,
) -> tuple[Array, Array, Array]:
    """Positions and lengths at resolved hits. Inactive rows have zero input distance."""
    reached = np.where(rows[:, None], point, origin)
    optical, geometric = path_lengths_after(opl, length, index, distance)
    return reached, optical, geometric


@overload
def field_attenuation(extinction: float, distance: Array) -> Array: ...


@overload
def field_attenuation(extinction: float, distance: Scalar) -> float: ...


def field_attenuation(extinction: float, distance: Distance) -> Array | float:
    """Beer–Lambert amplitude factor. Keep the scalar path free of array allocations."""
    exponent = -0.5 * extinction * distance
    return exp(exponent) if isinstance(exponent, np.ndarray) else exp_float(exponent)


def attenuate_field(jones: CArray, attenuation: Array | float) -> CArray:
    return jones * (attenuation[:, None] if isinstance(attenuation, np.ndarray) else attenuation)


def power_after(power: float, extinction: float, distance: float) -> float:
    """Direct power at a distance, with its original rounding path."""
    return power * exp_float(-extinction * distance)


def bulk_loss(power: float, extinction: float, distance: float) -> float:
    """Power taken out of the beam, including absorption and bulk scattering."""
    return power * -float(expm1(-extinction * distance))
