"""Direct geometric image-plane samples of a uniformly illuminated infinity-object pupil."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import ValidationError

from ..config import NumericalConfig
from ..contracts.request import ValidationRequest
from ..contracts.result_limits import GeometricPSFLimits
from ..math.vectors import dot
from ..optics import apertures
from ..optics.materials.library import MaterialLibrary
from ..optics.surfaces.diffractive import stated_efficiency
from ..optics.surfaces.geometry import intersect
from ..optics.surfaces.sag import sag_bounds
from ..scene.lower import lower_scene
from ..scene.model import Scene, SourceG, SurfaceG
from .imaging_trace import launch_grid as pupil_launch_grid
from .imaging_trace import trace_scene_fields
from .rays import OBSERVATION_PREFIX

if TYPE_CHECKING:
    from .model import RunResults

Array = NDArray[np.float64]
Weighting = Literal["transmitted", "uniform"]
DEFAULT_GEOMETRIC_LAUNCH_GRID = 64
MIN_GEOMETRIC_LAUNCH_GRID = 4
MAX_FIELD_ANGLE_DEG = 90.0
_TRANSMISSIVE = frozenset({"refract", "thin_lens", "aperture_stop"})
_BUDGET_TOL = 1e-10


class GeometricPSFError(ValueError):
    """A geometric trace request or the model needed to answer it is unavailable."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _invalid(message: str) -> GeometricPSFError:
    return GeometricPSFError("GEOMETRIC_PSF_INVALID", message)


def _scope(message: str) -> GeometricPSFError:
    return GeometricPSFError("GEOMETRIC_PSF_OUT_OF_SCOPE", message)


def _axis(values: Sequence[float], name: str, *, angle: bool = False) -> tuple[float, ...]:
    try:
        out = tuple(float(v) for v in values)
    except (TypeError, ValueError, OverflowError):
        raise _invalid(f"{name} must be a sequence of finite numbers") from None
    if not out or not all(map(math.isfinite, out)):
        raise _invalid(f"{name} must be a nonempty sequence of finite numbers")
    if angle and (any(abs(v) >= MAX_FIELD_ANGLE_DEG for v in out) or any(a >= b for a, b in zip(out, out[1:]))):
        raise _invalid(f"{name} must increase strictly within (-90, 90) degrees")
    if not angle and (min(out) <= 0.0 or len(set(out)) != len(out)):
        raise _invalid(f"{name} must contain distinct positive wavelengths")
    return out


def _readonly(values: Array) -> Array:
    result = np.array(values, dtype=np.float64, copy=True)
    result.flags.writeable = False
    return result


@dataclass(frozen=True)
class GeometricPSFCell:
    """One angle and spectral line. Each weight is a share of the declared incident pupil-light basis.

    ``uv_mm`` contains absolute coordinates on the observation plane, in its +u and +v axes. No sensor
    extent has been applied. The chief is a physical reference ray on the same plane. ``untraced_weight``
    is zero for the native tracer, which requires a complete direct-route result.
    """

    field_x_deg: float
    field_y_deg: float
    wavelength_nm: float
    uv_mm: Array
    weights: Array
    chief_uv_mm: tuple[float, float]
    launched_weight: float
    untraced_weight: float = 0.0

    def __post_init__(self) -> None:
        (x,) = _axis((self.field_x_deg,), "field_x_deg", angle=True)
        (y,) = _axis((self.field_y_deg,), "field_y_deg", angle=True)
        (wavelength,) = _axis((self.wavelength_nm,), "wavelength_nm")
        uv, weights = _readonly(self.uv_mm), _readonly(self.weights)
        chief = np.asarray(self.chief_uv_mm, dtype=np.float64)
        launched, untraced = float(self.launched_weight), float(self.untraced_weight)
        if uv.ndim != 2 or uv.shape[1] != 2 or weights.shape != (len(uv),) or chief.shape != (2,):
            raise _invalid("uv_mm, weights and chief_uv_mm must have shapes (N, 2), (N,) and (2,)")
        if not np.isfinite(uv).all() or not np.isfinite(weights).all() or not np.isfinite(chief).all():
            raise _invalid("positions and weights must be finite")
        if not math.isfinite(launched) or not math.isfinite(untraced) or launched <= 0 or untraced < 0 or (weights < 0).any():
            raise _invalid("launched_weight must be positive and weights and untraced_weight must be nonnegative")
        if math.fsum(weights) / launched + untraced / launched > 1.0 + _BUDGET_TOL:
            raise _invalid("arrived and untraced weight exceed launched weight")
        object.__setattr__(self, "field_x_deg", x)
        object.__setattr__(self, "field_y_deg", y)
        object.__setattr__(self, "wavelength_nm", wavelength)
        object.__setattr__(self, "uv_mm", uv)
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "chief_uv_mm", (float(chief[0]), float(chief[1])))
        object.__setattr__(self, "launched_weight", launched)
        object.__setattr__(self, "untraced_weight", untraced)

    @property
    def arrived_weight(self) -> float:
        return math.fsum(self.weights)

    @property
    def lost_weight(self) -> float:
        """Weight outside the direct route or lost to optical attenuation, before detector cropping."""
        return max(0.0, self.launched_weight - self.arrived_weight - self.untraced_weight)


@dataclass(frozen=True)
class GeometricPSFGrid:
    """An angular and spectral PSF mesh. Cells advance in (field y, field x, wavelength) order."""

    field_x_deg: tuple[float, ...]
    field_y_deg: tuple[float, ...]
    wavelengths_nm: tuple[float, ...]
    cells: tuple[GeometricPSFCell, ...]
    launch_radius_beam_radii: float | None = None
    pupil_basis: str | None = None
    weighting: Weighting | None = None

    def __post_init__(self) -> None:
        x = _axis(self.field_x_deg, "field_x_deg", angle=True)
        y = _axis(self.field_y_deg, "field_y_deg", angle=True)
        wavelength = _axis(self.wavelengths_nm, "wavelengths_nm")
        cells = tuple(self.cells)
        expected = ((a, b, line) for b in y for a in x for line in wavelength)
        if len(cells) != len(x) * len(y) * len(wavelength) or any(
                (cell.field_x_deg, cell.field_y_deg, cell.wavelength_nm) != key for cell, key in zip(cells, expected)):
            raise _invalid("cells must cover the grid in (field y, field x, wavelength) order")
        object.__setattr__(self, "field_x_deg", x)
        object.__setattr__(self, "field_y_deg", y)
        object.__setattr__(self, "wavelengths_nm", wavelength)
        object.__setattr__(self, "cells", cells)


def _entrance(scene: Scene, source: SourceG, cfg: NumericalConfig) -> tuple[SurfaceG | None, Array, float]:
    """The pivot is the nominal launch axis's first optical intersection."""
    physical = [surface for surface in scene.surfaces if surface.interaction.kind != "observe"]
    if not physical:
        return None, source.position, 0.0
    hits = [intersect(surface, source.position[None, :], source.direction[None, :], cfg) for surface in physical]
    first = min(range(len(physical)), key=lambda i: hits[i].t[0])
    hit = hits[first]
    if not math.isfinite(hit.t[0]) or not hit.inside[0]:
        raise _scope("the nominal source axis must enter an optical clear aperture")
    return physical[first], hit.point[0], float(hit.t[0])


def _entrance_radius(entrance: SurfaceG | None, pivot: Array, source: SourceG, cfg: NumericalConfig) -> float:
    """A conservative bound of the clear entrance in any tilted launch plane through the pivot."""
    if entrance is None or not apertures.bounded(entrance.aperture):
        raise _scope("the direct entrance has no finite clear aperture; specify launch_radius_beam_radii")
    ap = entrance.aperture
    reach = apertures.reach(ap) + math.hypot(ap.offset_u, ap.offset_v) + cfg.aperture_edge_tol_mm
    vertex = entrance.origin
    depth = 0.0
    if entrance.geometry == "sphere":
        radius = abs(entrance.radius)
        vertex = entrance.center + radius * entrance.cap_axis
        rho = min(reach, radius)
        depth = rho * rho / (radius + math.sqrt(max(0.0, radius * radius - rho * rho)))
    if entrance.geometry == "sag":
        depth = max(map(abs, sag_bounds(entrance, reach)))
    return (float(np.linalg.norm(vertex - pivot)) + math.hypot(reach, depth)) / min(source.w0x, source.w0y)


def _field_source(source: SourceG, pivot: Array, setback_mm: float, x_deg: float, y_deg: float) -> SourceG:
    x, y = (math.tan(math.radians(a)) for a in (x_deg, y_deg))
    direction = source.direction + x * source.e1 + y * source.e2
    direction /= np.linalg.norm(direction)
    # Parallel transport the transverse axes from the nominal source to this direction.
    transport = (source.direction + direction) / (1.0 + dot(source.direction, direction))
    e1 = source.e1 - dot(source.e1, direction) * transport
    e2 = source.e2 - dot(source.e2, direction) * transport
    return replace(source, position=pivot - setback_mm * direction, direction=direction, e1=e1, e2=e2, z_waist=0.0, point_pupil_sine=None)


def _scope_scene(scene: Scene, library: MaterialLibrary, weighting: Weighting) -> None:
    if scene.optic_axes or scene.gradients:
        raise _scope("infinity-object geometric PSFs require isotropic media without index gradients")
    for surface in scene.surfaces:
        inter = surface.interaction
        if inter.kind == "observe":
            continue
        if inter.kind not in _TRANSMISSIVE or surface.facet is not None or inter.scatter is not None or inter.table is not None:
            raise _scope(f"surface {surface.surface_id!r} is outside the direct, transmissive imaging model")
        if weighting == "transmitted" and inter.diffractive is not None:
            media = (surface.medium_pos, surface.medium_neg)
            if any(stated_efficiency(inter.diffractive, library, media, line) is None for source in scene.sources for line, _ in source.spectrum):
                raise _scope(f"diffractive surface {surface.surface_id!r} states no efficiency at every line: the lines' transmitted "
                             "powers are not known (state its relief, or use weighting uniform)")


def trace_geometric_psf_grid(
    run: RunResults,
    monitor: str,
    *,
    source_id: str,
    field_x_deg: Sequence[float],
    field_y_deg: Sequence[float],
    launch_grid: int = DEFAULT_GEOMETRIC_LAUNCH_GRID,
    work_limits: dict[str, int] | None = None,
    launch_radius_beam_radii: float | None = None,
    wavelengths_nm: Sequence[float] | None = None,
    weighting: Weighting = "transmitted",
) -> GeometricPSFGrid:
    """Retrace a saved Engine request for an angular grid of collimated, incoherent point objects.

    The saved source's frame and wavelength values define the object directions and spectral lines. Its
    waist radii scale the uniform launch disc and its spectral powers are not multiplied into the line
    weights. The directions are the normalized source-local vectors ``(tan(x), tan(y), 1)``. Their
    reference rays pivot at the first nominal optical hit. The beam radii are used as two length scales:
    unequal radii describe an elliptical launch. With an omitted radius the disc bounds the projection of
    the clear entrance aperture. An explicit radius declares the incident pupil and can underfill it.

    The result contains the direct transmitted path at the first crossing of the unbounded monitor plane.
    ``transmitted`` retains the per-ray power throughput. ``uniform`` counts each geometrically arriving
    pupil ray at equal weight. An unavailable chief, route, or pupil is reported as an error.
    """
    x_axis = _axis(field_x_deg, "field_x_deg", angle=True)
    y_axis = _axis(field_y_deg, "field_y_deg", angle=True)
    try:
        limits = GeometricPSFLimits.model_validate({} if work_limits is None else work_limits)
    except ValueError as exc:
        raise _invalid(str(exc)) from None
    if type(launch_grid) is not int or not MIN_GEOMETRIC_LAUNCH_GRID <= launch_grid <= limits.launch_grid:
        raise _invalid(f"launch_grid must be an integer from {MIN_GEOMETRIC_LAUNCH_GRID} through {limits.launch_grid}")
    if weighting not in ("transmitted", "uniform"):
        raise _invalid("weighting must be transmitted or uniform")
    if launch_radius_beam_radii is not None and (not math.isfinite(launch_radius_beam_radii) or launch_radius_beam_radii <= 0):
        raise _invalid("launch_radius_beam_radii must be finite and positive")
    if run.request is None or run.integrity_problems:
        raise _scope("the original Engine request of an intact run is required for geometric retracing")
    try:
        request = ValidationRequest.model_validate(run.request)
    except ValidationError:
        raise _scope("the run does not have a readable Engine request") from None
    cfg = request.configuration.numerical
    library = MaterialLibrary(request.project.materials, cfg)
    scene, _ = lower_scene(request.project, cfg, library, patterns=run.patterns)
    _scope_scene(scene, library, weighting)
    source = next((s for s in scene.sources if s.source_id == source_id), None)
    if source is None:
        raise _invalid(f"no collimated point-object source template with source_id {source_id!r}")
    line_values = tuple(line for line, _ in source.spectrum)
    lines = _axis(line_values if wavelengths_nm is None else wavelengths_nm, "wavelengths_nm")
    if any(line not in line_values for line in lines):
        raise _invalid(f"wavelengths_nm must be selected from the source's configured lines {line_values}")
    index = scene.surface_index.get(OBSERVATION_PREFIX + monitor)
    if index is None:
        raise _invalid(f"no observation plane {monitor!r} in the run's Engine request")
    camera = scene.surfaces[index]
    surfaces = [replace(s, interaction=replace(s.interaction, trace_reflection=False,
                                               coating=s.interaction.coating if weighting == "transmitted" else None))
                if s.interaction.kind == "refract" else s for s in scene.surfaces]
    surfaces[index] = replace(camera, interaction=replace(camera.interaction, absorbing=True, active_aperture=None,
                                                          acceptance_half_angle_deg=None))
    entrance, pivot, setback = _entrance(scene, source, cfg)
    radius = _entrance_radius(entrance, pivot, source, cfg) if launch_radius_beam_radii is None else float(launch_radius_beam_radii)
    if not math.isfinite(radius) or radius <= 0.0:
        raise _scope("the entrance pupil bound is unavailable; specify launch_radius_beam_radii")
    pupil = pupil_launch_grid(launch_grid, radius)
    if len(pupil.offsets) == 0:
        raise _invalid("the launch disc cannot be sampled at the requested scale")
    # The image window and the run's beam-power reporting floors cannot discard PSF samples.
    cfg = cfg.model_copy(update={"negligible_power_fraction": 0.0, "power_epsilon_W": 0.0})
    uv_axes = np.stack([camera.u_axis, camera.v_axis])
    selected = tuple((line, 1.0 / len(lines)) for line in line_values if line in lines)
    coherence = source.coherence_lengths_mm
    if coherence is not None:
        coherence = tuple(length for length, line in zip(coherence, line_values) if line in lines)
    source = replace(source, spectrum=selected, coherence_lengths_mm=coherence, power_W=1.0)
    cells = []
    reference_route = None
    entrance_id = None if entrance is None else entrance.surface_id
    for y in y_axis:
        for x in x_axis:
            steered = _field_source(source, pivot, setback, x, y)
            steered_scene = replace(scene, sources=[steered], surfaces=surfaces)
            traced = trace_scene_fields(steered_scene, library, cfg, monitor, {source_id}, {}, pupil, 0,
                                        direct_only=True, geometry_only=weighting == "uniform")
            if any(surface.freeform is not None and surface.freeform.stats.non_converged_rays for surface in surfaces):
                raise _scope(f"a freeform surface intersection did not converge for field ({x:g}, {y:g}) deg")
            for line in lines:
                key = f"field ({x:g}, {y:g}) deg at {line:g} nm"
                rays = traced.get((source_id, line))
                if rays is None or not rays.physical_chief:
                    raise _scope(f"no physical direct chief reaches {monitor!r} for {key}")
                if rays.problem:
                    raise _scope(f"the direct route for {key} is unavailable ({rays.problem})")
                if rays.unresolved_pupil:
                    raise _scope(f"the direct route has unresolved pupil samples for {key}")
                traced_entrance = next(iter(rays.route_surfaces), None)
                if traced_entrance != entrance_id or (reference_route is not None and reference_route != rays.route_surfaces):
                    raise _scope(f"the entrance or direct optical route changes for {key}")
                reference_route = rays.route_surfaces
                keep = rays.arrived
                if not keep.any():
                    raise _scope(f"no sampled pupil ray reaches {monitor!r} for {key}; increase launch_grid")
                if weighting == "transmitted":
                    if rays.undefined_power:
                        raise _scope(f"the direct route for {key} has undefined optical throughput ({rays.undefined_power}); "
                                     "use uniform weighting for the geometric PSF")
                    assert rays.irradiance is not None
                    weights = rays.irradiance[keep] / len(pupil.offsets)
                else:
                    weights = np.full(int(keep.sum()), 1.0 / len(pupil.offsets))
                uv = np.stack([dot(rays.points[keep] - camera.origin, axis) for axis in uv_axes], axis=1)
                chief = rays.chief_point - camera.origin
                chief_uv = (float(dot(chief, camera.u_axis)), float(dot(chief, camera.v_axis)))
                cells.append(GeometricPSFCell(x, y, line, uv, weights, chief_uv, 1.0))
    pupil_basis = "entrance_bound" if launch_radius_beam_radii is None else "explicit_launch"
    return GeometricPSFGrid(x_axis, y_axis, lines, tuple(cells), radius, pupil_basis, weighting)


def export_geometric_psf(
    path: str | Path,
    run: RunResults,
    monitor: str,
    *,
    source_id: str,
    field_x_deg: float,
    field_y_deg: float,
    wavelength_nm: float,
    detector_shape: tuple[int, int],
    pixel_pitch_mm: float,
    center_uv_mm: tuple[float, float] = (0.0, 0.0),
    launch_grid: int = DEFAULT_GEOMETRIC_LAUNCH_GRID,
    work_limits: dict[str, int] | None = None,
    launch_radius_beam_radii: float | None = None,
    weighting: Weighting = "transmitted",
) -> dict:
    """Write a float64 single-field PSF archive containing raw rays, raster and a JSON energy ledger."""
    from .geometric_scene import deposit_geometric_psf

    grid = trace_geometric_psf_grid(
        run, monitor, source_id=source_id, field_x_deg=(field_x_deg,), field_y_deg=(field_y_deg,),
        wavelengths_nm=(wavelength_nm,), launch_grid=launch_grid, work_limits=work_limits,
        launch_radius_beam_radii=launch_radius_beam_radii, weighting=weighting,
    )
    (cell,) = grid.cells
    try:
        image = deposit_geometric_psf(
            cell, detector_shape=detector_shape, pixel_pitch_mm=pixel_pitch_mm, center_uv_mm=center_uv_mm,
        )
    except (TypeError, ValueError) as exc:
        raise _invalid(str(exc)) from None
    support = None if not len(cell.weights) else {
        "minimum_uv_mm": cell.uv_mm.min(axis=0).tolist(),
        "maximum_uv_mm": cell.uv_mm.max(axis=0).tolist(),
    }
    metadata = {
        "schema": "opensci.geometric_psf",
        "schema_version": "1.0",
        "model": "direct_geometric_infinity",
        "run": run.identity(),
        "monitor": monitor,
        "source_id": source_id,
        "field_x_deg": cell.field_x_deg,
        "field_y_deg": cell.field_y_deg,
        "wavelength_nm": cell.wavelength_nm,
        "launch_grid": launch_grid,
        **({"work_limits": dict(work_limits)} if work_limits is not None else {}),
        "launch_radius_beam_radii": grid.launch_radius_beam_radii,
        "pupil_basis": grid.pupil_basis,
        "weighting": grid.weighting,
        "weight_basis": "fraction_of_incident_uniform_launch_pupil",
        "chief_uv_mm": list(cell.chief_uv_mm),
        "support": support,
        "arrived_samples": len(cell.weights),
        "detector": {
            "shape": list(image.pixels.shape),
            "pixel_pitch_mm": float(pixel_pitch_mm),
            "center_uv_mm": [float(v) for v in center_uv_mm],
            "axes": ["-v", "+u"],
            "deposition": "bilinear",
        },
        "energy": {
            "launched_weight": cell.launched_weight,
            "arrived_weight": cell.arrived_weight,
            "lost_weight": cell.lost_weight,
            "untraced_weight": cell.untraced_weight,
            "inside_weight": image.inside_weight,
            "outside_weight": image.outside_weight,
        },
    }
    with Path(path).open("wb") as handle:
        np.savez_compressed(handle, uv_mm=cell.uv_mm, weights=cell.weights, pixels=image.pixels,
                            metadata_json=np.array(json.dumps(metadata, ensure_ascii=True, allow_nan=False)))
    return metadata


__all__ = ["GeometricPSFCell", "GeometricPSFError", "GeometricPSFGrid", "export_geometric_psf", "trace_geometric_psf_grid"]
