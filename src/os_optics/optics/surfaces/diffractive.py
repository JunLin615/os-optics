"""A diffractive structure on a refracting face (``contracts.optics.DiffractivePhase``): the direction and optical path of the
followed order, and its scalar efficiency.

Direction. The face first refracts by Snell's law; the structure then adds a tangential wavevector in the medium behind it.
With ``phi(r) = sum A_i (r / R)^(2 i)`` and ``psi = m (lambda / 2 pi) phi`` (a length), a unit direction ``d`` in the medium of
index ``n`` leaves with the tangential part ``t' = t + (grad psi)_t / n`` and the normal part that makes it a unit vector, on
the same side of the face: together with Snell's law this is ``n2 t2 = n1 t1 + (grad psi)_t``. ``|t'| >= 1`` is a
nonpropagating order. The optical path grows by ``psi``. ``psi`` is proportional to the wavelength: this gives the structure
its negative dispersion. The optical path in the relief, ``(n2 - n1) x depth``, decides the efficiency and not the direction.

Efficiency. A sawtooth relief that delays the light by ``alpha`` waves over each zone sends the share ``sinc^2(m - alpha)`` of
the transmitted light into the order ``m`` (``sinc x = sin(pi x) / (pi x)``); made of ``N`` equal steps,
``sinc^2(m / N) [sin(pi (alpha - m)) / (N sin(pi (alpha - m) / N))]^2``. Both hold at normal incidence for zones much wider
than the wavelength.

Everything here uses ``+ - * /``, ``sqrt`` and ``math/exact_trig`` only, so every runtime computes the same bits.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from ...math.exact_trig import cos_sin
from ...math.vectors import dot, normalize
from ...units import NM_TO_MM, UM_TO_MM
from .sag import principal_curvatures

if TYPE_CHECKING:
    from ...contracts.optics import DiffractivePhase
    from ...scene.model import SurfaceG
    from ..materials.library import MaterialLibrary

Array = NDArray[np.float64]

TWO_PI = 2.0 * math.pi
#: The tangential part of the followed order must stay below 1 by this margin to give it a usable direction.
PROPAGATION_MARGIN = 1e-12
#: Zone period, in vacuum wavelengths, below which the scalar efficiency is reported as an estimate: the light the sawtooth's
#: steps shadow is a share of order wavelength / period, which the scalar formula leaves out.
SCALAR_PERIOD_WAVES = 10.0


@dataclass(frozen=True)
class ReliefG:
    """The relief of a diffractive face (``contracts.optics.DiffractiveRelief``)."""

    depth_mm: float | None
    design_wavelength_nm: float | None
    blaze_order: int
    levels: int | None

    def delay_waves(self, wavelength_nm: float, index_step: float, design_index_step: float | None) -> float | None:
        """``alpha``: the waves of delay over one zone at ``wavelength_nm``, signed towards the blazed order. ``index_step``
        and ``design_index_step``: the index difference across the face there and at the design wavelength (``None`` or 0:
        no answer for a relief stated by its design wavelength)."""
        if self.depth_mm is not None:
            waves = abs(index_step) * self.depth_mm / (wavelength_nm * NM_TO_MM)
            return waves if self.blaze_order > 0 else -waves
        if not design_index_step:
            return None
        return self.blaze_order * (self.design_wavelength_nm / wavelength_nm) * (index_step / design_index_step)  # type: ignore[operator]


@dataclass(frozen=True)
class DiffractiveG:
    """A diffractive face's structure in the lowered scene: ``phi = sum coefficients[i] (r / radius_mm)^(2 (i + 1))``."""

    radius_mm: float
    coefficients: tuple[float, ...]
    order: int
    relief: ReliefG | None = None
    ideal: bool = False

    def path_terms(self, r_sq: Array, wavelength_nm: float) -> tuple[Array, Array, Array]:
        """``(psi, psi', psi'')`` in mm, 1/mm and 1/mm^3: the order's optical path and its first two derivatives with respect
        to ``r^2``, at squared distances ``r_sq`` (mm^2) from the axis."""
        scale = 1.0 / (self.radius_mm * self.radius_mm)
        s = r_sq * scale
        value = np.zeros_like(s)
        first = np.zeros_like(s)
        half_second = np.zeros_like(s)
        for a in reversed((0.0, *self.coefficients)):  # (Horner's rule for the polynomial and its two derivatives)
            half_second = half_second * s + first
            first = first * s + value
            value = value * s + a
        waves = self.order * (wavelength_nm * NM_TO_MM) / TWO_PI
        return waves * value, waves * first * scale, waves * (2.0 * half_second) * (scale * scale)

    def paraxial_power(self, wavelength_nm: float) -> float:
        """The structure's paraxial power ``-m lambda A_1 / (pi R^2)`` (1/mm): ``n2 u2 = n1 u1 - (refracting power + this) h``."""
        return -2.0 * self.order * (wavelength_nm * NM_TO_MM) / TWO_PI * self.coefficients[0] / (self.radius_mm * self.radius_mm)

    def zone_period_mm(self, r_sq: Array) -> float:
        """The smallest zone period ``2 pi / |d phi / d r|`` over the given squared distances (``inf`` where phi is flat)."""
        scale = 1.0 / (self.radius_mm * self.radius_mm)
        s = r_sq * scale
        slope = np.zeros_like(s)
        for i in range(len(self.coefficients), 0, -1):
            slope = slope * s + i * self.coefficients[i - 1]
        steepest = float(np.max(np.abs(slope) * 2.0 * np.sqrt(r_sq) * scale)) if r_sq.size else 0.0
        return TWO_PI / steepest if steepest > 0.0 else math.inf


def lower_diffractive(spec: DiffractivePhase | None) -> DiffractiveG | None:
    """The contract's structure in the lowered scene (``None``: none stated)."""
    if spec is None:
        return None
    relief = None
    if spec.relief is not None:
        r = spec.relief
        relief = ReliefG(None if r.depth_um is None else r.depth_um * UM_TO_MM, r.design_wavelength_nm,
                         r.blaze_order if r.blaze_order is not None else spec.order or 1, r.levels)
    return DiffractiveG(spec.normalization_radius_mm, spec.coefficients_rad, spec.order, relief, spec.ideal_efficiency)


def _sin_pi(x: float) -> float:
    """``sin(pi x)``, exactly 0 at an integer ``x``."""
    x = x - 2.0 * round(x / 2.0)
    if x in (-1.0, 0.0, 1.0):
        return 0.0
    return float(cos_sin(np.array(math.pi * x))[1])


def _sinc(x: float) -> float:
    return 1.0 if x == 0.0 else _sin_pi(x) / (math.pi * x)


def order_efficiency(order: int, delay_waves: float, levels: int | None = None) -> float:
    """The share of the transmitted light a sawtooth of ``delay_waves`` sends into ``order`` (module docstring)."""
    miss = delay_waves - order
    if levels is None:
        amplitude = _sinc(miss)
    else:
        step = _sin_pi(miss / levels)
        amplitude = _sinc(order / levels) * (1.0 if step == 0.0 else _sin_pi(miss) / (levels * step))
    return min(1.0, amplitude * amplitude)


def stated_efficiency(spec: DiffractiveG, library: MaterialLibrary, media: tuple[str, str], wavelength_nm: float) -> float | None:
    """The followed order's share of the light a face between ``media`` transmits at ``wavelength_nm`` (``None``: the structure
    states no relief, or one by a design wavelength at which the two media have no index difference or no index data)."""
    if spec.ideal:
        return 1.0
    relief = spec.relief
    if relief is None:
        return None

    def step(at_nm: float) -> float | None:
        before, after = (library.evaluator(m).index(at_nm)[0] for m in media)
        return None if before is None or after is None else float(after) - float(before)

    here = step(wavelength_nm)
    designed = None if relief.design_wavelength_nm is None else step(relief.design_wavelength_nm)
    waves = None if here is None else relief.delay_waves(wavelength_nm, here, designed)
    return None if waves is None else order_efficiency(spec.order, waves, relief.levels)


def axis_frame(surf: SurfaceG) -> tuple[Array, Array]:
    """A point on a face's axis and the axis's unit vector."""
    return (surf.center, surf.cap_axis) if surf.geometry == "sphere" else (surf.origin, surf.normal)


def transverse(surf: SurfaceG, points: Array) -> Array:
    """The points' distance vectors from the face's axis."""
    base, axis = axis_frame(surf)
    rel = points - base
    return rel - dot(rel, axis)[:, None] * axis


def diffract(spec: DiffractiveG, wavelength_nm: float, r_vec: Array, d: Array, normal: Array, n: float | Array, zero_tol: float,
             ) -> tuple[Array, Array, NDArray[np.bool_]]:
    """The followed order behind the face: ``(d_out, psi, ok)`` of rays already refracted into ``d`` in the medium of index
    ``n``, at distance vectors ``r_vec`` from the axis (``ok`` False: nonpropagating; ``d`` is returned)."""
    psi, first, _ = spec.path_terms(dot(r_vec, r_vec), wavelength_nm)
    grad = (2.0 * first)[:, None] * r_vec
    along = dot(d, normal)
    index = n[:, None] if np.ndim(n) else n
    t = d - along[:, None] * normal + (grad - dot(grad, normal)[:, None] * normal) / index
    rest = 1.0 - dot(t, t)
    ok = rest > PROPAGATION_MARGIN
    root = np.sqrt(np.where(ok, rest, 1.0))
    out, _ = normalize(t + np.where(along < 0.0, -root, root)[:, None] * normal, zero_tol)
    return np.where(ok[:, None], out, d), psi, ok


def phase_form(spec: DiffractiveG, surf: SurfaceG, wavelength_nm: float, point: Array, normal: Array, d_in: Array, d_out: Array,
               n: float) -> Callable[[Array, Array], float]:
    """``form(p, p')`` of ``gaussian.apply_surface_phase`` at one point of a face with unit normal ``normal`` there: along a path
    on the face through the point with tangent ``p`` and curvature ``kappa`` towards ``normal``, the second derivative of ``psi
    - n (d_out - d_in) . x`` is ``p . (Hessian psi) p + kappa (grad psi - n (d_out - d_in)) . normal``."""
    r = transverse(surf, point[None, :])[0]
    axis = axis_frame(surf)[1]
    _, first_arr, second_arr = spec.path_terms(np.array([float(dot(r, r))]), wavelength_nm)
    first, second = float(first_arr[0]), float(second_arr[0])
    pull = 2.0 * first * float(dot(r, normal)) - n * float(dot(d_out - d_in, normal))
    if surf.geometry == "sphere":
        k = float(dot(surf.center - point, normal)) / (surf.radius * surf.radius)

        def bend(p: Array, q: Array) -> float:
            return k * float(dot(p, q))
    elif surf.geometry == "sag" and (geo := principal_curvatures(surf, point)) is not None:
        side = 1.0 if float(dot(geo.normal, normal)) > 0.0 else -1.0
        k1, k2, dir1, dir2 = side * geo.k1, side * geo.k2, geo.dir1, geo.dir2

        def bend(p: Array, q: Array) -> float:
            return k1 * float(dot(p, dir1)) * float(dot(q, dir1)) + k2 * float(dot(p, dir2)) * float(dot(q, dir2))
    else:

        def bend(p: Array, q: Array) -> float:
            return 0.0

    def form(p: Array, q: Array) -> float:
        flat = float(dot(p, q)) - float(dot(p, axis)) * float(dot(q, axis))
        return 2.0 * first * flat + 4.0 * second * float(dot(r, p)) * float(dot(r, q)) + pull * bend(p, q)

    return form


__all__ = ["SCALAR_PERIOD_WAVES", "DiffractiveG", "ReliefG", "axis_frame", "diffract", "lower_diffractive", "order_efficiency", "phase_form",
           "stated_efficiency", "transverse"]
