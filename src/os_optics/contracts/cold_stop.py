"""A cold-stop request (``cold-stop-request``): how the exit pupil of an infrared lens meets the cold stop of a cooled detector.

The cold stop is a planar ``aperture_stop`` surface of the Project in front of the detector plane. The detector sees the
scene through it, and everything it sees through it that is not the scene is warm. ``DetectorInterfaceV1`` states the facts of
the detector's drawing. The Engine measures the assembled geometry against them and holds no acceptance criteria of its own.
"""

from __future__ import annotations

from enum import StrEnum
from typing import ClassVar, Literal

from pydantic import Field, model_validator

from .._vendor.shared_contracts.common.work_limits import WorkLimits, limit
from .._vendor.shared_contracts.optical_design.detector import DetectorModelV1
from .base import OmitAbsentFields, StrictModel

COLD_STOP_REQUEST_KIND = "cold-stop-request"
COLD_STOP_REQUEST_VERSION: Literal["1.0"] = "1.0"
MIN_DIRECTION_SAMPLES = 16

Pair = tuple[float, float]


class HeightDatum(StrEnum):
    """Where a stated cold-shield height starts. Drawings of one detector use several of these, and their heights differ."""

    COLD_STOP = "COLD_STOP"
    COLD_FILTER = "COLD_FILTER"
    LAST_LENS_SURFACE = "LAST_LENS_SURFACE"
    MOUNTING_FLANGE = "MOUNTING_FLANGE"


class ColdStopV1(StrictModel):
    """The opening of the cold shield."""

    surface_id: str = Field(min_length=1, description="Qualified id (component/surface) of the planar aperture_stop surface that is the cold stop.")
    opening_diameter_mm: float | None = Field(None, gt=0, description="Nominal opening diameter on the drawing. It must equal the surface's circular "
                                              "clear aperture. Omitted: the surface's aperture alone defines the opening.")
    opening_tolerance_mm: Pair | None = Field(None, description="Lower and upper deviation of the opening diameter, e.g. [0.05, 0.10].")
    axial_tolerance_mm: float | None = Field(None, gt=0, description="The cold stop may lie this far from its nominal position, either way along the axis.")

    @model_validator(mode="after")
    def _ordered(self) -> ColdStopV1:
        if self.opening_tolerance_mm is not None and self.opening_tolerance_mm[0] > self.opening_tolerance_mm[1]:
            raise ValueError("opening_tolerance_mm is [lower, upper]")
        return self


class ColdShieldHeightV1(StrictModel):
    """The stated distance from a named datum to the detector plane."""

    value_mm: float = Field(gt=0)
    datum: HeightDatum = Field(description="What the drawing measures the height from. There is no default.")
    datum_surface_id: str | None = Field(None, min_length=1, description="The surface that stands for the datum. Not needed for COLD_STOP. Without it, "
                                         "the height from any other datum is recorded and not checked.")
    tolerance_mm: float | None = Field(None, gt=0, description="Stated deviation, either way.")


class DetectorLayerV1(StrictModel):
    """A window or cold filter between the lens and the detector, named by its faces in the Project."""

    role: Literal["WINDOW", "COLD_FILTER"]
    surface_ids: tuple[str, ...] = Field(min_length=1, description="Its optical faces. A direction that misses a COLD_FILTER face counts as "
                                         "blocked by a cold mount, one that misses a WINDOW face as warm.")


class DetectorInterfaceV1(StrictModel):
    """The optical and mechanical interface of a cooled detector."""

    observation_id: str = Field(min_length=1, description="The observation plane that stands for the detector's focal plane array.")
    cold_stop: ColdStopV1
    cold_shield_height: ColdShieldHeightV1 | None = None
    layers: tuple[DetectorLayerV1, ...] = ()
    detector: DetectorModelV1 | None = Field(None, description="The pixel array. Only pixel_pitch_mm, pixel_count and center_uv_mm (default [0, 0]) are used.")


class ColdStopLimits(WorkLimits):
    detector_points: int = limit(256, "Detector sites in points_uv_mm or the product of point_grid dimensions.",
                                 "One direction study per site and configuration, repeated at tolerance extremes.")
    direction_samples: int = limit(256, "Initial direction samples per axis.",
                                   "Each coarse frame traces N² directions per site. Doubling N quadruples grid storage.")
    refinements: int = limit(6, "Number of direction grid refinements per site.",
                             "At level R the classification and edge mask each use N² × 4^R bytes for N initial samples per axis. Only edges are retraced.")
    layers: int = limit(8, "Detector window and filter layers.",
                        "One geometry record per layer and configuration. Face lookup and output scale with the number of faces.")
    faces_per_layer: int = limit(8, "Surface references in a detector layer.",
                                 "Each reference requires a face lookup and adds one distance record per configuration.")


class ColdStopRequestV1(OmitAbsentFields, StrictModel):
    """What to compute (module docstring)."""

    absent_omitted: ClassVar[tuple[str, ...]] = ("work_limits",)
    work_limits: ColdStopLimits | None = Field(None, description="Override selected work limits for this cold-stop analysis.")
    schema_version: Literal["1.0"] = COLD_STOP_REQUEST_VERSION
    interface: DetectorInterfaceV1
    wavelength_nm: float = Field(gt=0, description="Vacuum wavelength in nm.")
    stop_surface_id: str | None = Field(None, min_length=1, description="The lens's own aperture stop, whose image is the exit pupil. Omitted: its only "
                                        "aperture_stop surface besides the cold stop, else the face that limits the axial beam most.")
    optical_axis: tuple[float, float, float] | None = Field(None, description="Nominal axis from object to image in the Project frame. Omitted: the detector normal.")
    points_uv_mm: tuple[Pair, ...] | None = Field(None, min_length=1,
                                                  description="Detector points. Omitted: pixel centres of the detector (point_grid), or the origin without one.")
    point_grid: tuple[int, int] = Field((3, 3), description="Pixels [along u, along v] spread evenly over the array, first and last included. One takes the middle.")
    direction_samples: int = Field(64, strict=True, ge=MIN_DIRECTION_SAMPLES,
                                   description="Directions across the seen cone at the coarsest level.")
    refinements: int = Field(4, strict=True, ge=2, description="How often the directions beside an edge are halved in spacing, at most.")
    convergence_absolute: float | None = Field(None, gt=0, lt=1, description="Stop refining a point once both fractions change by no more than this in two successive steps. "
                                               "Omitted: every refinement is made and the last change is reported.")

    @model_validator(mode="after")
    def _points(self) -> ColdStopRequestV1:
        if min(self.point_grid) < 1:
            raise ValueError("point_grid must name two positive dimensions")
        detector = self.interface.detector
        points = len(self.points_uv_mm) if self.points_uv_mm else self.point_grid[0] * self.point_grid[1] if detector else 1
        limits = self.work_limits or ColdStopLimits()
        limits.check(detector_points=points, direction_samples=self.direction_samples, refinements=self.refinements,
                     layers=len(self.interface.layers), faces_per_layer=max((len(layer.surface_ids) for layer in self.interface.layers), default=0))
        if detector is not None and self.points_uv_mm is None and (detector.pixel_pitch_mm is None or detector.pixel_count is None):
            raise ValueError("detector needs pixel_pitch_mm and pixel_count")
        return self


__all__ = ["COLD_STOP_REQUEST_KIND", "COLD_STOP_REQUEST_VERSION", "ColdShieldHeightV1", "ColdStopRequestV1", "ColdStopV1", "DetectorInterfaceV1",
           "DetectorLayerV1", "HeightDatum"]
