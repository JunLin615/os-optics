"""Real-domain convention for the conic shared by radial and additive sag profiles."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from ...scene.model import SurfaceG

Array = NDArray[np.float64]
_EQUATOR_ROUNDOFF = 8.0 * np.finfo(float).eps


def sqrt_term(surf: SurfaceG, s: Array) -> tuple[Array, NDArray[np.bool_]]:
    """``S = sqrt(1 - (1 + k) c^2 s)`` and the domain mask (``S`` is 0 outside the domain)."""
    arg = 1.0 - (1.0 + surf.conic) * surf.curvature * surf.curvature * s
    # Several products enter the radicand. At the exact domain edge even 1 - 0.2**2 * 5**2 can be
    # negative by one ulp. Treat roundoff at zero as the equator, leaving larger violations invalid.
    arg = np.where(np.abs(arg) <= _EQUATOR_ROUNDOFF, 0.0, arg)
    ok = arg >= 0.0
    return np.sqrt(np.where(ok, arg, 0.0)), ok


def cap_contains(radius: float, reach: float) -> bool:
    """A cap reconstructed from clear radius plus margin can lie an ulp beyond its true equator."""
    ratio = reach / radius
    return ratio * ratio <= 1.0 + _EQUATOR_ROUNDOFF


def cap_height(radius: float, rho2: Array) -> Array:
    """Axial distance from the sphere centre, with radicand roundoff measured relative to radius squared."""
    r2 = radius * radius
    delta = r2 - rho2
    return np.sqrt(np.where(delta > _EQUATOR_ROUNDOFF * r2, delta, 0.0))


def bounded_root(arg: float, scale: float = 1.0) -> float:
    """The same square root at a scalar endpoint already restricted to the domain."""
    return math.sqrt(arg) if arg > _EQUATOR_ROUNDOFF * scale else 0.0
