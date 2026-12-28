"""A through-focus imaging request (``through-focus-imaging-request``): one imaging analysis at several positions of its plane.

Each position is the run's observation plane displaced along its own normal. Nothing else moves: not the lens, not another
plane and not a component the plane is attached to.
"""

from __future__ import annotations

import math
from typing import ClassVar, Annotated, Literal

from pydantic import Field, model_validator

from .._vendor.shared_contracts.common.work_limits import WorkLimits, limit
from .base import OmitAbsentFields, StrictModel
from .imaging import ImagingRequestV1

THROUGH_FOCUS_REQUEST_KIND = "through-focus-imaging-request"
THROUGH_FOCUS_VERSION: Literal["1.0"] = "1.0"
MAX_FOCUS_OFFSET_MM = 1e6


class ThroughFocusImagingLimits(WorkLimits):
    focus_offsets_mm: int = limit(101, "Focus positions.", "One imaging analysis per offset with possible ray reuse.")


# Keep the previous Python names as aliases of the default limits.
MAX_FOCUS_OFFSETS = ThroughFocusImagingLimits().focus_offsets_mm


class ThroughFocusImagingRequestV1(OmitAbsentFields, StrictModel):
    """The imaging request and the plane positions to repeat it at (module docstring)."""

    absent_omitted: ClassVar[tuple[str, ...]] = ("work_limits",)
    work_limits: ThroughFocusImagingLimits | None = Field(None, description="Override the default input size limits for this analysis.")

    @property
    def limits(self) -> ThroughFocusImagingLimits:
        return self.work_limits or ThroughFocusImagingLimits()

    schema_version: Literal["1.0"] = THROUGH_FOCUS_VERSION
    focus_offsets_mm: tuple[Annotated[float, Field(strict=True)], ...] = Field(
        min_length=1, description="Displacements of the observation plane along its own normal in mm, positive the way "
        "the normal points, whichever way the light travels. 0 is the plane as the run has it. The report keeps this order.")
    reuse_rays: bool = Field(True, description="Share the nominal trace where that is proven exact. False evaluates and traces every offset "
                             "other than 0 on its own.")
    imaging: ImagingRequestV1 = Field(default_factory=ImagingRequestV1, description="The imaging request, applied unchanged at every position.")

    @model_validator(mode="after")
    def _offsets(self) -> ThroughFocusImagingRequestV1:
        self.limits.check(focus_offsets_mm=len(self.focus_offsets_mm))
        if not all(math.isfinite(offset) and abs(offset) <= MAX_FOCUS_OFFSET_MM for offset in self.focus_offsets_mm):
            raise ValueError(f"focus_offsets_mm must be finite and at most {MAX_FOCUS_OFFSET_MM:g} mm from the plane")
        if len(set(self.focus_offsets_mm)) != len(self.focus_offsets_mm):
            raise ValueError("focus_offsets_mm values must be unique")
        return self


__all__ = ["MAX_FOCUS_OFFSETS", "MAX_FOCUS_OFFSET_MM", "THROUGH_FOCUS_REQUEST_KIND", "THROUGH_FOCUS_VERSION", "ThroughFocusImagingRequestV1"]
