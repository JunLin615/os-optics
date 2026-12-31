"""Check a paraxial envelope against the live geometric rays before using it for capture or beam metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ...config import NumericalConfig
from ...math.exact_linalg import Array
from ...math.vectors import dot
from .state import GState


@dataclass(frozen=True)
class RaySpread:
    """The worst ratio of one arrival's pupil-ray spread to the Gaussian bound (``gaussian_ray_spread``)."""

    ratio: float
    axis: str  # "x" | "y": the Gaussian beam axis
    at_waist: bool  # False: at the observation plane; True: on the plane of that axis' Gaussian waist
    distance_mm: float  # axial position of that plane from the chief-ray hit point (along the beam)
    geometric_rms_mm: float
    gaussian_bound_mm: float

    def facts(self, cfg: NumericalConfig) -> dict[str, float | str]:
        return dict(ray_spread_ratio=self.ratio, ray_spread_limit=cfg.gaussian_max_ray_spread_ratio, beam_axis=self.axis,
                    at_waist=self.at_waist, axial_distance_mm=self.distance_mm, geometric_rms_mm=self.geometric_rms_mm,
                    gaussian_bound_rms_mm=self.gaussian_bound_mm)

    def message(self, cfg: NumericalConfig) -> str:
        where = f"at the {self.axis} waist" if self.at_waist else "on the measurement plane"
        return (f"The pupil ray spread {where} is {self.ratio:.4g} times the aberration-free bound, "
                f"above the limit of {cfg.gaussian_max_ray_spread_ratio:g} for Gaussian metrics.")


def gaussian_ray_spread(g: GState, position: Array, direction: Array, pupil_points: Array, pupil_directions: Array,
                        pupil_launch: Array, cfg: NumericalConfig) -> RaySpread | None:
    """Compare the arrival's live pupil rays with its Gaussian beam.

    The pupil rays are launched on the source's Gaussian envelope (ring radii ``rho_k w``, slopes of its wavefront
    curvature). In any aberration-free first-order system a Gaussian beam is exactly the pair of real rays of the
    two-ray (complex-ray) decomposition, ``w^2 = x_A^2 + x_B^2`` per axis, and every geometric pupil ray is ``a_i x_A``
    (``a_i`` its launch offset in units of the source radius), so on every transverse plane its RMS spread is at most
    ``sqrt(m_a) w`` (``m_a``: the rays' launch second moment along that axis). Divided by the rotation-invariant
    ``sqrt(m) w``, ``m = mean((a_x^2 + a_y^2) / 2)``, the aberration-free ratio is <= 1 for a complete or symmetrically
    truncated sample and <= sqrt(2) for any subset of rays or rotation of the axes (``m_a <= 2 m``).
    This returns, per Gaussian axis, the RMS spread of the rays about their centroid divided by that bound, on the
    observation plane and on the plane of that axis' Gaussian waist (the rays extended along straight lines in the
    medium of the plane, as the Gaussian's own waist is), and keeps the largest. ``None``: no valid Gaussian state or
    fewer than two live pupil rays. A ray travelling against the beam gives an infinite ratio.
    """
    if not g.valid or pupil_points.shape[0] < 2:
        return None
    # (plain ufunc reductions: this runs for every arrival of every run, so numpy call overhead matters)
    count = pupil_points.shape[0]
    d0 = direction / math.sqrt(float(dot(direction, direction)))
    rel = pupil_points - position
    along = dot(pupil_directions, d0)
    if float(along.min()) <= cfg.zero_vector_tol:
        return RaySpread(math.inf, "x", False, 0.0, math.inf, 0.0)
    z = dot(rel, d0)
    second_moment = float((pupil_launch * pupil_launch).sum()) / (2.0 * count)
    # every (axis, plane) case at once, columns: x on the plane, x on its waist plane, y on the plane, y on its waist plane
    distances = np.array((0.0, -g.waist_distance("x"), 0.0, -g.waist_distance("y")))
    rel_x, rel_y = dot(rel, g.bx), dot(rel, g.by)  # (each axis projected once: the x and y columns repeat)
    dir_x, dir_y = dot(pupil_directions, g.bx), dot(pupil_directions, g.by)
    spread = np.stack((rel_x, rel_x, rel_y, rel_y), axis=1) + np.stack((dir_x, dir_x, dir_y, dir_y), axis=1) / along[:, None] * (
        distances - z[:, None])
    spread -= spread.sum(axis=0) / count
    rms_cases = np.sqrt((spread * spread).sum(axis=0) / count)
    worst_spread: RaySpread | None = None
    for column, (axis, at_waist) in enumerate((("x", False), ("x", True), ("y", False), ("y", True))):
        distance = float(distances[column])
        rms = float(rms_cases[column])
        # the Gaussian radius on that plane: the arrival's own, or the waist radius (no state propagation needed)
        bound = math.sqrt(second_moment) * (g.waist_radius(axis) if at_waist else g.radius(axis))
        ratio = rms / bound if bound > 0.0 else math.inf
        if worst_spread is None or ratio > worst_spread.ratio:
            worst_spread = RaySpread(ratio, axis, at_waist, distance, rms, bound)
    return worst_spread
