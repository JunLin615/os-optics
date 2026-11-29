"""The declared system aperture of a centered sequential design in its initial +Z frame."""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import Field, model_validator

from ..base import OmitAbsentFields, StrictContractModel


class SystemApertureV1(OmitAbsentFields, StrictContractModel):
    """Object-side pupil used to launch geometric analysis rays, with the primary vacuum wavelength for pupil aiming.

    ``value`` is a diameter in mm, a finite object's numerical aperture, or a paraxial image-space f-number. For
    ``FLOAT_BY_STOP`` the component-qualified ``stop_surface_id`` identifies the physical opening imaged by the entrance
    optics. Earlier documents can carry its projected radius and plane as a snapshot.
    The entrance pupil plane is perpendicular to the design Z axis and centered on it. Its Z coordinate may be virtual.
    Component surfaces, holes and stops continue to clip the rays in the geometric trace.
    """

    kind: Literal["ENTRANCE_PUPIL_DIAMETER", "OBJECT_NA", "IMAGE_F_NUMBER", "FLOAT_BY_STOP"]
    value: float | None = Field(None, gt=0, allow_inf_nan=False)
    object_conjugate: Literal["FINITE", "INFINITE"]
    _omit_when_none: ClassVar[tuple[str, ...]] = ("stop_surface_id", "entrance_pupil_z_mm")
    entrance_pupil_z_mm: float | None = Field(None, allow_inf_nan=False)
    stop_surface_id: str | None = Field(None, pattern=r"^[^/\s]+/[^/\s]+$")
    primary_wavelength_nm: float = Field(gt=0, allow_inf_nan=False)
    entrance_pupil_radius_mm: float | None = Field(None, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _definition(self) -> SystemApertureV1:
        if self.kind == "FLOAT_BY_STOP":
            if self.value is not None or (self.stop_surface_id is None and
                                          (self.entrance_pupil_z_mm is None or self.entrance_pupil_radius_mm is None)):
                raise ValueError("FLOAT_BY_STOP requires a stop_surface_id or the projected stop radius and plane, and takes no numeric aperture value")
        elif self.value is None or self.entrance_pupil_z_mm is None or self.entrance_pupil_radius_mm is not None or self.stop_surface_id is not None:
            raise ValueError(f"{self.kind} requires its declared value and entrance pupil plane and derives its entrance pupil radius")
        if self.kind == "OBJECT_NA" and self.object_conjugate != "FINITE":
            raise ValueError("OBJECT_NA requires a finite object")
        return self
