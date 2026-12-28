"""A sensor-imaging request (``sensor-imaging-request``): image quality of an assembled lens at stated points of its sensor.

The object is at infinity. Every field is a direction, given by its angle from the optical axis and an azimuth about it, so
opposite sides of a tilted or decentred assembly are separate fields. The caller states the spectrum, the frequencies, the pupil
densities and the differences between densities it accepts. The Engine holds no acceptance criteria of its own.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import Field, SerializerFunctionWrapHandler, model_serializer, model_validator

from .._vendor.shared_contracts.optical_design.detector import DetectorModelV1
from .._vendor.shared_contracts.common.work_limits import WorkLimits, limit
from .base import StrictModel

SENSOR_IMAGING_REQUEST_KIND = "sensor-imaging-request"
SENSOR_IMAGING_VERSION: Literal["1.0"] = "1.0"
MIN_PUPIL_SAMPLES = 16

Vector = tuple[float, float, float]


class SensorSpectralLineV1(StrictModel):
    """One colour. All colours are mutually incoherent."""

    wavelength_nm: float = Field(gt=0, description="Vacuum wavelength in nm.")
    weight: float = Field(gt=0, description="Relative incident power per unit area across the light, before the lens. Losses in the lens "
                          "are applied by the calculation and must not be included here.")


class SensorFieldV1(StrictModel):
    """One object direction at infinity. Its light travels along ``cos(angle) a + sin(angle) (cos(azimuth) x + sin(azimuth) y)``, with
    ``a`` the optical axis towards the image, ``x`` the azimuth axis and ``y`` the vector product of ``a`` and ``x``, so a positive-focal-length lens images it towards ``+x`` at
    azimuth 0."""

    field_id: str = Field(min_length=1, max_length=128)
    angle_deg: float = Field(ge=0, lt=90)
    azimuth_deg: float = Field(0.0, ge=-360, le=360)


class SensorConvergenceV1(StrictModel):
    """Largest accepted absolute change between two successive pupil densities. A quantity without a tolerance is measured at every requested
    density and not compared between them."""

    mtf_absolute: float | None = Field(None, gt=0, lt=1)
    relative_illumination_absolute: float | None = Field(None, gt=0, lt=1)


class SensorCrossingLevelsV1(StrictModel):
    """Values the caller compares results with. A quantity that lies on different sides of one of them at two successive densities is refined
    even when the change is small. The Engine reports the crossing and never a verdict. Equality counts as reaching the level."""

    mtf: tuple[Annotated[float, Field(ge=0, le=1)], ...] = Field((), max_length=16)
    relative_illumination: tuple[Annotated[float, Field(ge=0)], ...] = Field((), max_length=16)


class SensorImagingLimits(WorkLimits):
    pupil_samples: int = limit(1025, "Samples across the pupil.", "N² candidate sites per level, field and wavelength.")
    levels: int = limit(6, "Refinement levels.", "Sum the grid costs of requested levels.")
    fields: int = limit(512, "Sensor field directions.", "One refinement sequence per field.")
    frequencies: int = limit(32, "Sensor spatial frequencies.", "Two MTF directions per frequency.")
    spectrum: int = limit(64, "Spectral lines.", "One pupil trace per line per density and field.")
    sensor_shifts_mm: int = limit(101, "Sensor positions.", "One measurement per position with possible ray reuse.")


class SensorImagingRequestV1(StrictModel):
    """What to compute on one observation plane of a Project (module docstring)."""

    work_limits: SensorImagingLimits | None = Field(None, description="Override the default input size limits for this analysis.")

    @property
    def limits(self) -> SensorImagingLimits:
        return self.work_limits or SensorImagingLimits()

    schema_version: Literal["1.0"] = SENSOR_IMAGING_VERSION
    observation_id: str = Field(min_length=1, description="The observation plane that stands for the physical sensor. Its pose is used as built.")
    spectrum: tuple[SensorSpectralLineV1, ...] = Field(min_length=1)
    reference_wavelength_nm: float = Field(gt=0, description="Wavelength of the chief rays, the distortion and the focal length.")
    fields: tuple[SensorFieldV1, ...] = Field(min_length=1)
    optical_axis: Vector | None = Field(None, description="Nominal axis from object to image in the Project frame. Omitted: the sensor normal. "
                                        "State it when the sensor is tilted. Field angles, focus shifts and the order of the surfaces follow it.")
    azimuth_axis: Vector | None = Field(None, description="Direction of azimuth 0. Its part across the optical axis is used. Omitted: the sensor's x axis.")
    stop_surface_id: str | None = Field(None, description="Qualified surface id (component/surface) of the aperture stop whose centre defines the chief "
                                        "rays. Omitted: the only aperture_stop surface.")
    frequencies_cyc_per_mm: tuple[Annotated[float, Field(gt=0)], ...] = Field(
        (), description="Spatial frequencies on the sensor in cycles/mm. Required for the transfer function.")
    pupil_samples: tuple[Annotated[int, Field(ge=MIN_PUPIL_SAMPLES, strict=True)], ...] = Field(
        min_length=1, description="Samples across the lit pupil, one entry per refinement level, increasing. A field stops at the "
        "first level that agrees with the one before it. A requested quantity without a tolerance never stops it.")
    convergence: SensorConvergenceV1 = Field(default_factory=SensorConvergenceV1, description="Accepted changes between densities. Omitted: a fixed "
                                             "measurement at each density, with no statement about convergence.")
    crossing_levels: SensorCrossingLevelsV1 = Field(default_factory=SensorCrossingLevelsV1)
    sensor_shifts_mm: tuple[float, ...] = Field(
        (0.0,), min_length=1, description="Sensor displacements along the optical axis in mm, positive away from the lens. "
        "The lens stays as built.")
    reuse_rays: bool = Field(True, description="Let sensor positions share one trace where nothing lies between them. False traces every position "
                             "on its own, for example to check the shared result.")
    interface_loss: bool = Field(True, description="Weigh light by the surfaces' Fresnel or coating transmission.")
    bulk_loss: bool = Field(True, description="Weigh light by the internal transmission along each ray's path.")
    mtf: bool = True
    relative_illumination: bool = True
    colour_evidence: bool = Field(False, description="Also list what each colour contributes at every pupil density: transmitted DC, complex "
                                  "transfer and projected irradiance. These are the terms of the sums, not values with established convergence.")
    detector: DetectorModelV1 | None = Field(
        None, description="The sensor's pixels, for the spatial frequency response (sfr): the optical MTF times the MTF of the light-sensitive area. "
        "Only pixel_pitch_mm and fill_factor are used, and both are required. The pixel rows follow the observation plane's u and v axes. "
        "Weigh the spectrum by the detector's response yourself, because quantum_efficiency is not applied.")
    prescribed_focal_length_mm: float | None = Field(
        None, gt=0, description="Nominal focal length. When stated, distortion is also given against it, next to the one against the measured focal length.")

    @model_validator(mode="after")
    def _consistent(self) -> SensorImagingRequestV1:
        self.limits.check(pupil_samples=max(self.pupil_samples), levels=len(self.pupil_samples), fields=len(self.fields),
                          spectrum=len(self.spectrum), frequencies=len(self.frequencies_cyc_per_mm), sensor_shifts_mm=len(self.sensor_shifts_mm))
        def rising(values: tuple[float, ...]) -> bool:
            return all(b > a for a, b in zip(values, values[1:], strict=False))

        if not rising(self.pupil_samples):
            raise ValueError("pupil_samples must increase")
        if not rising(self.frequencies_cyc_per_mm):
            raise ValueError("frequencies_cyc_per_mm must increase")
        for name, values in (("field_id", [f.field_id for f in self.fields]), ("wavelength_nm", [s.wavelength_nm for s in self.spectrum]),
                             ("sensor_shifts_mm", list(self.sensor_shifts_mm))):
            if len(set(values)) != len(values):
                raise ValueError(f"{name} values must be unique")
        if self.mtf and not self.frequencies_cyc_per_mm:
            raise ValueError("frequencies_cyc_per_mm is required when mtf is requested")
        if self.detector is not None:
            if not self.mtf:
                raise ValueError("detector needs mtf true: its spatial frequency response is computed from the MTF")
            if self.detector.pixel_pitch_mm is None or self.detector.fill_factor is None:
                raise ValueError("detector needs pixel_pitch_mm and fill_factor")
        return self

    @model_serializer(mode="wrap")
    def _without_absent_detector(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        doc = handler(self)
        if self.work_limits is None:
            doc.pop("work_limits", None)
        if self.detector is None:
            doc.pop("detector", None)
        return doc


__all__ = ["SENSOR_IMAGING_REQUEST_KIND", "SENSOR_IMAGING_VERSION", "SensorConvergenceV1", "SensorCrossingLevelsV1", "SensorFieldV1",
           "SensorImagingRequestV1", "SensorSpectralLineV1"]
