"""A modulator-field request (``modulator-field-request``): the light a placed spatial light modulator returns, from its pixels.

The analysis (``results/modulator_field.py``, analysis ``MODULATOR_FIELD``) takes the beams that reach the modulator's active
face, builds their field at the centres of the illuminated pixels (a beam narrower than four pitches: its values out of
the model's domain; narrower than two, its irradiance integrated over each pixel), applies the device response (an LCOS phase
modulator's pixel phases on the modulated polarization, split from the orthogonal one as the ray trace splits it; a
micromirror array's per-mirror tilt) and transforms it by a scalar Fraunhofer integral to the requested output.

Frames and signs (the device conventions of ``design_catalog.modulator``). Directions are direction cosines ``(alpha,
beta)`` along the device's +X and +Y (the outgoing light leaves toward +Z). The reference direction ``(alpha_0, beta_0)``
is the specular (zero-order) direction of the reference beam, the flat face's reflection. A phase rising along +X sends
its first order toward +X. Pixel rows run along -Y (row 0 at +Y): a pattern period of ``P_y`` rows has its order ``q``
at ``beta_0 + q lambda / (P_y pitch_y)``, ``q > 0`` toward +Y.

Outputs (``output.kind``):

* ``FOURIER_LENS``: the back focal plane of an ideal lens whose axis is the reference direction: ``u = f (alpha -
  alpha_0)``, ``v = f (beta - beta_0)`` (u along the device's +X, v along +Y), a grid of ``samples`` points over
  ``[-half_extent_mm, +half_extent_mm]`` per axis.
* ``DIRECTIONS``: the angular power density over ``alpha - alpha_0``, ``beta - beta_0`` in ``[-half_extent_sine,
  +half_extent_sine]``.
* ``ORDERS``: for a pattern of period ``period_px`` (columns, rows), the power of each order ``(p, q)`` with ``|p|, |q|``
  up to ``max_order``: the power density summed over the directions nearer that order than any other.
* ``COLLECTION``: the power through the active area of observation plane ``observation_id``, each outgoing direction
  projected straight from the beam's hit point to the plane.
* ``DEVICE_PLANE``: the reflected complex field at the pixel centres of the illuminated region, with its original pixel
  indices.
"""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal

from pydantic import Field, model_validator

from .._vendor.shared_contracts.common.work_limits import WorkLimits, limit
from .base import Id, OmitAbsentFields, StrictModel

MODULATOR_FIELD_REQUEST_KIND = "modulator-field-request"
#: The illuminated region holds every pixel within this many beam radii (1/e^2 intensity) of a beam's centre by default.
DEFAULT_ROI_BEAM_RADII = 3.0
MIN_ROI_BEAM_RADII = 1.5
MAX_ROI_BEAM_RADII = 12.0
#: The most points of an output grid along one axis.
MAX_OUTPUT_SAMPLES = 2049
MIN_OUTPUT_SAMPLES = 3
#: The largest order index of an order table, and the longest pattern period in pixels.
MAX_ORDER = 64
MAX_PERIOD_PX = 8192

PositiveExtent = Annotated[float, Field(gt=0)]
Samples = Annotated[int, Field(ge=MIN_OUTPUT_SAMPLES)]


class FourierLensOutputV1(StrictModel):
    """The back focal plane of an ideal lens of focal length ``focal_length_mm`` along the reference direction."""

    kind: Literal["FOURIER_LENS"]
    focal_length_mm: float = Field(gt=0, description="Focal length f of the ideal lens in mm.")
    half_extent_mm: PositiveExtent | tuple[PositiveExtent, PositiveExtent] = Field(
        description="Half width of the focal-plane grid in mm: one value for u and v, or [u, v].")
    samples: Samples | tuple[Samples, Samples] = Field(
        201, description="Grid points along each axis: one count for u and v, or [u, v]. An odd count puts a point on the axis.")


class DirectionsOutputV1(StrictModel):
    """The angular power density over the direction cosines relative to the reference direction."""

    kind: Literal["DIRECTIONS"]
    half_extent_sine: Annotated[float, Field(gt=0, le=2)] | tuple[Annotated[float, Field(gt=0, le=2)], Annotated[float, Field(gt=0, le=2)]] = Field(
        description="Half width of the grid in direction cosine (alpha - alpha_0, beta - beta_0): one value or [alpha, beta].")
    samples: Samples | tuple[Samples, Samples] = Field(201, description="Grid points along each axis: one count or [alpha, beta].")


class OrdersOutputV1(StrictModel):
    """The diffraction orders of a pattern of a stated period."""

    kind: Literal["ORDERS"]
    period_px: tuple[Annotated[int, Field(ge=1)], Annotated[int, Field(ge=1)]] = Field(
        description="Pattern period in pixels [columns, rows] (1: the pixel lattice alone along that axis).")
    max_order: Annotated[int, Field(ge=0)] | tuple[Annotated[int, Field(ge=0)], Annotated[int, Field(ge=0)]] = Field(
        description="Largest |p| and |q| of the table: one value or [p, q].")


class CollectionOutputV1(StrictModel):
    """The power an observation plane's active area collects."""

    kind: Literal["COLLECTION"]
    observation_id: Id = Field(description="The observation plane of the run whose active area collects the light.")


class DevicePlaneOutputV1(StrictModel):
    """The reflected complex field at the centres of the illuminated pixels."""

    kind: Literal["DEVICE_PLANE"]


ModulatorFieldOutputV1 = Annotated[
    FourierLensOutputV1 | DirectionsOutputV1 | OrdersOutputV1 | CollectionOutputV1 | DevicePlaneOutputV1, Field(discriminator="kind")]


class ModulatorFieldLimits(WorkLimits):
    samples: int = limit(MAX_OUTPUT_SAMPLES, "Requested output samples per axis.", "X × Y samples take 8XY bytes per float64 density map.")
    period_px: int = limit(MAX_PERIOD_PX, "Order period in pixels per axis.", "At least four bins per order per axis, or ceil(ROI pixels / period) if larger.")
    max_order: int = limit(MAX_ORDER, "Absolute order index per axis.", "Indices P, Q give (2P + 1)(2Q + 1) output rows.")
    roi_beam_radii: float = Field(MAX_ROI_BEAM_RADII, ge=MIN_ROI_BEAM_RADII, strict=True, description="Region radius in beam radii.",
                                  json_schema_extra={"preflight_cost": "Doubling the radius can quadruple the pixel count before device clipping."})
    grid_points: int = limit(4194304, "Collection bins or narrow-beam samples per beam, and target order tile size.",
                             "8 bytes per float64 bin. Tiling takes at least one row of one period.")
    order_table_points: int = limit(1 << 28, "Direction bins of one order table.", "Rows × bins per order, including tiled evaluations.")
    order_fine_points: int = limit(1 << 20, "Bins permitting fine sampling near a horizon.",
                                   "Fine tables use at least ceil(256 / period) bins per order along each axis.")
    zone_samples: int = limit(1024, "Normalization samples per lattice period per axis, rounded down to a power of two.",
                              "A square N × N real weight takes 8N² bytes.")
    zone_evaluations: int = limit(1 << 24, "Envelope evaluation budget above the 64 × 64 minimum normalization grid.",
                                  "Each doubling per axis multiplies evaluations by four.")
    polarization_cells: int = limit(4096, "New cells per polarization refinement after the initial 128.",
                                    "Four cells per selected parent. Each stored cell takes five float64 values.")
    polarization_rounds: int = limit(40, "Rounds of polarization bounding, including the initial partition.",
                                     "At most 128 + (rounds - 1) × polarization_cells cells per extreme.")

    @model_validator(mode="after")
    def _minimum_sizes(self) -> ModulatorFieldLimits:
        if self.zone_samples < 64 or self.polarization_cells < 4:
            raise ValueError("zone_samples must be at least 64 and polarization_cells at least 4")
        return self


class ModulatorFieldRequestV1(OmitAbsentFields, StrictModel):
    """The field a placed modulator returns (module docstring)."""

    absent_omitted: ClassVar[tuple[str, ...]] = ("work_limits",)
    work_limits: ModulatorFieldLimits | None = Field(None, description="Override work budgets for this analysis.")

    @property
    def limits(self) -> ModulatorFieldLimits:
        return self.work_limits or ModulatorFieldLimits()

    wavelength_nm: float | None = Field(
        None, gt=0, description="Vacuum wavelength in nm of the light analysed. Omitted: the only wavelength reaching the device.")
    roi_beam_radii: float = Field(
        DEFAULT_ROI_BEAM_RADII, ge=MIN_ROI_BEAM_RADII,
        description="The illuminated region holds the pixels within this many beam radii (1/e^2 intensity) of a beam's centre.")
    output: ModulatorFieldOutputV1 = Field(description="What to compute.")
    include_complex_field: bool = Field(False, description="Also return the complex field of each beam (FOURIER_LENS, DIRECTIONS).")

    @model_validator(mode="after")
    def _check_size(self) -> ModulatorFieldRequestV1:
        limits = self.limits
        if self.roi_beam_radii > limits.roi_beam_radii:
            raise ValueError(f"roi_beam_radii exceeds work_limits.roi_beam_radii ({limits.roi_beam_radii})")
        if isinstance(self.output, (FourierLensOutputV1, DirectionsOutputV1)):
            samples = self.output.samples
            limits.check(samples=max(samples) if isinstance(samples, tuple) else samples)
        if isinstance(self.output, OrdersOutputV1):
            order = self.output.max_order
            limits.check(period_px=max(self.output.period_px), max_order=max(order) if isinstance(order, tuple) else order)
        return self


__all__ = [
    "CollectionOutputV1", "DEFAULT_ROI_BEAM_RADII", "DevicePlaneOutputV1", "DirectionsOutputV1", "FourierLensOutputV1",
    "MAX_ORDER", "MAX_OUTPUT_SAMPLES", "MAX_PERIOD_PX", "MAX_ROI_BEAM_RADII", "MIN_OUTPUT_SAMPLES", "MIN_ROI_BEAM_RADII",
    "MODULATOR_FIELD_REQUEST_KIND", "ModulatorFieldOutputV1", "ModulatorFieldRequestV1", "OrdersOutputV1",
]
