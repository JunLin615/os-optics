"""A ghost-path analysis request (``ghost-request``): the ghost images of a run's image plane, with a bound on what is not listed.

The selected beam source lines are traced again with the reflection of every transmitting interface (a lens or window face: its bare Fresnel
reflection, or its coating's stated reflectance) followed as a ghost branch, up to ``max_bounce_order`` such reflections per
path. An even number of bounces sends the light on toward the image side, an odd number back toward the source. Ghost
reflections at or below ``relative_power_floor`` of their line's input are not traced; they, the reflections beyond the bounce
order, whatever the trace budget leaves out and the light the trace does not follow (scattered light, light ended outside the
model) are summed into an upper bound on the power of every ghost not listed, proven where every ghost surface met a valid
Gaussian beam.
"""

from __future__ import annotations

import math
from typing import Annotated, ClassVar, Literal

from pydantic import Field, model_validator

from .._vendor.shared_contracts.optical_design.detector import DetectorModelV1
from .._vendor.shared_contracts.common.work_limits import WorkLimits, limit
from .base import OmitAbsentFields, StrictModel
from .materials import CoatingModel, TabulatedCoating

GHOST_REQUEST_KIND = "ghost-request"
DEFAULT_GHOST_PATHS = 4096
DEFAULT_GHOST_TRACE_STEPS = 16384


class GhostCoatingV1(StrictModel):
    """The two incident-side responses of one coated interface in a radiometry study."""

    surface_id: str = Field(min_length=1)
    from_positive: CoatingModel = Field(description="R/T for incidence from the positive-normal side, at the actual angle in the incident medium.")
    from_negative: CoatingModel = Field(description="R/T from the negative-normal side at its own incident angles.")
    thickness_scale: float | None = Field(None, gt=0, description="Thickness relative to nominal for these externally evaluated responses. Metadata only.")


class GhostRadiometryV1(StrictModel):
    """Sample a uniform, collimated disc perpendicular to each source direction. Pixel and window powers are incident powers."""

    first_surface_id: str = Field(min_length=1, description="First refracting face. Normalize to power incident within its clear aperture before reflection.")
    stop_surface_id: str | None = Field(None, min_length=1, description="Also normalize to the same entrance samples whose unreflected rays reach this clear stop.")
    launch_radius_mm: float | None = Field(
        None, gt=0, description="Radius of the illuminated disc in the source plane, centred on its axis. Omit to cover the first clear aperture.")
    sample_count: int = Field(256, ge=2, le=2**31, strict=True, description="Power of two. Equal-area Sobol positions per source line and polarization component.")
    seed: int = Field(0, ge=0, le=2**32 - 1, strict=True, description="Digital shift shared by all lines and polarization components.")
    detector: DetectorModelV1 = Field(description="Pixel pitch and count are required. Centre defaults to the monitor origin. The full cells receive incident power.")
    sensor_reflectance: Annotated[float, Field(ge=0, le=1, strict=True)] | TabulatedCoating = Field(
        description="Explicit specular power reflection at the sensor. A scalar is flat for both polarizations. Use 0 for a black sensor.")
    polarization: Literal["SOURCE_JONES", "UNPOLARIZED_JONES"] = "SOURCE_JONES"
    coatings: tuple[GhostCoatingV1, ...] = Field((), description="Optional pairs of incident-side R/T responses, replacing the named faces in this study only.")

    @model_validator(mode="after")
    def _validate_grid(self) -> GhostRadiometryV1:
        if self.sample_count & (self.sample_count - 1):
            raise ValueError("sample_count must be a power of two")
        if self.detector.pixel_count is None or self.detector.pixel_pitch_mm is None:
            raise ValueError("detector requires pixel_count and pixel_pitch_mm")
        if self.launch_radius_mm is not None:
            area = math.pi * self.launch_radius_mm * self.launch_radius_mm
            if not math.isfinite(area) or area <= 0.0:
                raise ValueError("launch disc area must be finite and positive")
        if any(not math.isfinite(n * d) for n, d in zip(self.detector.pixel_count, self.detector.pixel_pitch_mm)):
            raise ValueError("detector dimensions must be finite")
        if len({c.surface_id for c in self.coatings}) != len(self.coatings):
            raise ValueError("coatings must name distinct surfaces")
        return self


class GhostLimits(WorkLimits):
    fields: int = limit(32, "Explicit source IDs.", "Each selected field contributes its selected lines.")
    max_bounce_order: int = limit(4, "Reflections per path.", "Branch count can grow exponentially up to the path budget.")
    max_listed: int = limit(4096, "Listed paths.", "One output row per listed path.")
    max_paths: int = limit(65536, "Traced paths or sampled branches.", "One path record per traced path.")
    max_trace_steps: int = limit(1048576, "Trace steps across paths.", "One surface event per step.")
    sample_count: int = limit(65536, "Sobol samples per line and polarization.", "N launch samples plus any reflected branches.")


# Keep the previous Python names as aliases of the default limits.
MAX_BOUNCE_ORDER = GhostLimits().max_bounce_order


class GhostRequestV1(OmitAbsentFields, StrictModel):
    """The fields, bounce order, floor and budgets of a ghost-path analysis (module docstring)."""

    work_limits: GhostLimits | None = Field(None, description="Override the default input size limits for this analysis.")

    @property
    def limits(self) -> GhostLimits:
        return self.work_limits or GhostLimits()

    absent_omitted: ClassVar[tuple[str, ...]] = ("radiometry", "work_limits")

    radiometry: GhostRadiometryV1 | None = Field(None, description="Select a separate sampled sensor analysis, including sensor returns. Omitted: the original beam-path analysis.")
    fields: tuple[str, ...] | None = Field(None, min_length=1,
                                           description="Source ids of the fields. Omitted: every beam source of the run.")
    wavelengths_nm: tuple[float, ...] | None = Field(None, min_length=1, description="Only these spectral lines. Omitted: every line of each field.")
    max_bounce_order: int = Field(2, ge=1,
                                  description="Maximum reflections followed per path. Sensor radiometry counts sensor reflections and TIR as well.")
    relative_power_floor: float = Field(1e-9, gt=0.0, lt=1.0,
                                        description="Reflection cutoff as a share of line input power (sensor radiometry uses each incident sample component). Higher orders are omitted.")
    max_listed: int = Field(64, ge=1,
                            description="List the strongest paths first. Sensor radiometry includes all traced paths in its pixel totals.")
    max_paths: int = Field(DEFAULT_GHOST_PATHS, ge=1, description="Budget of beam paths, or of spawned interface branches in sampled radiometry.")
    max_trace_steps: int = Field(DEFAULT_GHOST_TRACE_STEPS, ge=1,
                                 description="Trace budget of the ghost trace: chief-ray steps over all paths.")
    convergence: bool = Field(
        True, description="Trace again with twice the pupil rings and twice the points per ring: the values are the finer trace's, "
        "each with how far the two traces differ (its convergence). False: one trace with the sources' own pupil sampling, the "
        "values that trace's and each value's convergence NONE (not checked). Sensor radiometry compares N/2 and N positions when enabled.")

    @model_validator(mode="after")
    def _values(self) -> GhostRequestV1:
        self.limits.check(fields=len(self.fields or ()), max_bounce_order=self.max_bounce_order, max_listed=self.max_listed,
                          max_paths=self.max_paths, max_trace_steps=self.max_trace_steps,
                          sample_count=self.radiometry.sample_count if self.radiometry else 0)
        if self.wavelengths_nm is not None and any(w <= 0.0 for w in self.wavelengths_nm):
            raise ValueError("wavelengths_nm must be positive")
        return self


__all__ = ["GHOST_REQUEST_KIND", "GhostRequestV1", "GhostRadiometryV1", "GhostCoatingV1", "MAX_BOUNCE_ORDER"]
