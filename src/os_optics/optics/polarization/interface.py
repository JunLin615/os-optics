"""Isotropic dielectric interface arithmetic shared by tracing and nominal routing."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ..surfaces.interaction import RefractionResult, reflect_dir
from .fresnel import FresnelResult, fresnel
from .jones import apply_interface
from .phases import PhaseValues, coated_interface

Array = NDArray[np.float64]
CArray = NDArray[np.complex128]
CoatingPowers = tuple[Array, Array, Array, Array]


def interface_fresnel(n1: float | Array, n2: float | Array, refraction: RefractionResult) -> FresnelResult:
    """Bare interface response for the shared Snell result, with the grazing floor."""
    return fresnel(n1, n2, np.maximum(refraction.cos_i, np.finfo(float).tiny))


def interface_amplitudes(
    bare: FresnelResult, coating: CoatingPowers | None = None, phases: PhaseValues | None = None,
) -> tuple[CArray, CArray, CArray, CArray]:
    """Transmission and reflection amplitudes, using the caller's resolved coating data."""
    tau_s, tau_p, r_s, r_p = bare.tau_s, bare.tau_p, bare.r_s, bare.r_p
    if coating is None:
        return tau_s, tau_p, r_s, r_p
    return coated_interface(*coating, tau_s, tau_p, r_s, r_p, phases)


def reflected_candidate(
    direction: Array, normal: Array, jones: CArray, e1: Array, e2: Array,
    s: Array, r_s: CArray, r_p: CArray, zero_tol: float,
) -> tuple[Array, CArray, Array, Array]:
    """Reflected direction and field for the requested incident rows."""
    reflected, _, _ = reflect_dir(direction, normal, zero_tol)
    field, b1, b2 = apply_interface(jones, e1, e2, direction, s, r_s, r_p, reflected)
    return reflected, field, b1, b2
