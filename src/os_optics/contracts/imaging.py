"""An imaging-analysis request (``imaging-request``): point spread function, MTF and encircled energy of a run's image plane.

Each field is a source of the run (its spectral lines): its light, traced again with a dense regular grid of rays that fills
the system's aperture stop with uniform irradiance (a point object), reaches the image plane, the observation plane the
analysis names. The geometric wavefront there, on a reference sphere about the image point, gives the point spread function
by the Debye integral over the traced rays; its Fourier transform gives the MTF.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import Field, SerializerFunctionWrapHandler, model_serializer, model_validator

from .._vendor.shared_contracts.common.work_limits import WorkLimits, limit
from .base import StrictModel

IMAGING_REQUEST_KIND = "imaging-request"
MIN_LAUNCH_GRID = 16
MIN_PSF_SAMPLES = 16
#: The search for the system's aperture grows the launch disc up to this many beam radii by default; a request states at least
#: the disc the search starts from and at most ``LAUNCH_SEARCH_MAX_RADII``.
LAUNCH_SEARCH_DEFAULT_RADII = 16.0
LAUNCH_SEARCH_MIN_RADII = 2.0
LAUNCH_SEARCH_MAX_RADII = 1024.0
#: Options that a request names only when it uses them, so a request without them reads and hashes as it always has.
_ADDED_OPTIONS = {"work_limits": None, "polychromatic_psf": False, "image_plane": "BEAM_NORMAL", "mtf_only": False}


class ImagingLimits(WorkLimits):
    launch_grid: int = limit(256, "Initial rays across the launch disc.", "N² candidate sites per disc, 4N² for doubled sampling.")
    psf_samples: int = limit(512, "Points per axis including automatic PSF refinement.", "N² map points per image.")
    fields: int = limit(32, "Explicit source IDs.", "Repeat the trace for each selected field and line.")
    frequencies: int = limit(128, "Explicit spatial frequencies.", "Two MTF directions per frequency and curve.")

    @model_validator(mode="after")
    def _even(self) -> ImagingLimits:
        if self.psf_samples % 2:
            raise ValueError("work_limits.psf_samples must be even")
        return self


# Keep the previous Python names as aliases of the default limits.
MAX_LAUNCH_GRID = ImagingLimits().launch_grid
MAX_FIELDS = ImagingLimits().fields


class ImagingRequestV1(StrictModel):
    """The fields, sampling and output of an imaging analysis (module docstring)."""

    work_limits: ImagingLimits | None = Field(None, description="Override the default input size limits for this analysis.")

    @property
    def limits(self) -> ImagingLimits:
        return self.work_limits or ImagingLimits()

    fields: tuple[str, ...] | None = Field(None, min_length=1,
                                           description="Source ids of the fields. Omitted: every beam source whose light reaches the image plane.")
    wavelengths_nm: tuple[float, ...] | None = Field(None, min_length=1, description="Only these spectral lines. Omitted: every line of each field.")
    crossing_index: int | None = Field(None, ge=0, description="Which crossing of the image plane by the light (0 = first). Omitted: the last one.")
    launch_grid: int = Field(64, ge=MIN_LAUNCH_GRID,
                             description="Rays across the launch disc; the convergence check also runs twice as many per axis.")
    launch_radius_beam_radii: float | None = Field(
        None, gt=0, description="Radius of the launch disc in the source's beam radii: the pupil, when stated. Omitted: grown from 2 beam radii "
        "until the outermost grid pitch has no arrivals, then fitted to the light that passes. A partially vignetted pupil still touching "
        "the rim at max_launch_radius_beam_radii or after fitting gives PUPIL_UNDERSAMPLED. With no clipping, the analysis uses a disc "
        "of 2 beam radii, stated as a stand-in pupil on every quantity. For a point pupil the radius is a fraction "
        "of the declared direction-cosine radius, up to one. The default covers the full cone.")
    max_launch_radius_beam_radii: float = Field(
        LAUNCH_SEARCH_DEFAULT_RADII, ge=LAUNCH_SEARCH_MIN_RADII, le=LAUNCH_SEARCH_MAX_RADII,
        description="How far the search for the system's aperture grows the launch disc, in the source's beam radii (not read when launch_radius_beam_radii is stated).")
    psf_samples: int = Field(64, ge=MIN_PSF_SAMPLES, description="Points per axis of the point spread function map.")
    psf_half_width_um: float | None = Field(
        None, gt=0, description="Half width of the point spread function map in micrometres. Omitted: sixteen Airy radii, or twice the geometric spot when that is larger.")
    frequencies_cyc_per_mm: tuple[float, ...] | None = Field(
        None, min_length=1, description="Spatial frequencies in cycles/mm. Omitted: 33 samples from 0 to the cut-off 2 NA / lambda (largest selected cut-off for the combined curve).")
    reference: Literal["CENTROID", "CHIEF"] = Field(
        "CENTROID", description="Centre of the reference sphere and of the maps: the centroid of the traced rays on the image plane, or the source axis's ray (where that ray fell beside a clear aperture, the passing pupil ray that carries the beam's reference from there).")
    include_psf_map: bool = Field(False, description="Also return the point spread function map of every field.")
    image_plane: Literal["BEAM_NORMAL", "OBSERVATION"] = Field(
        "BEAM_NORMAL", description="The plane of the spot, the point spread function and the MTF. BEAM_NORMAL: through the reference point, "
        "normal to the light's mean direction. OBSERVATION: the observation plane itself, such as a tilted detector. Lengths and "
        "frequencies are then measured on it, and light counts by its flux through it.")
    polychromatic: bool = Field(
        False, description="Also combine the selected spectral lines of each source in a common image plane. Each complex optical "
        "transfer function is normalized at zero frequency before spectral weighting. No pixel response is applied.")
    spectral_weights: tuple[Annotated[float, Field(gt=0, strict=True)], ...] | None = Field(
        None, min_length=1, description="Positive relative weights in wavelengths_nm order for polychromatic imaging. "
        "Omitted: the source's relative powers, normalized over the selected lines.")
    spectral_normalization: Literal["PER_LINE_DC", "TRANSMITTED_FLUX"] = Field(
        "PER_LINE_DC", description="How polychromatic imaging weighs the lines. PER_LINE_DC: the spectral weights alone, each line "
        "normalized at zero frequency. TRANSMITTED_FLUX: the weights are incident power per unit area of the launch plane and each "
        "line also counts by the area-integrated transmission of its pupil (interfaces, coatings, samples and bulk loss along each ray).")
    polychromatic_psf: bool = Field(
        False, description="Also return the point spread function map and the encircled energy of each source's combined lines, with the "
        "weights, reference point and plane of the combined transfer function. Needs polychromatic true.")
    convergence: bool = Field(
        True, description="Repeat the analysis with twice the rays per axis: each value is the finer grid's, with how far the two "
        "grids differ (its convergence). False: the analysis runs once, on launch_grid rays: the values are that grid's, each "
        "value's convergence is NONE (not checked), and on that coarser pupil a diffraction quantity can be OUT_OF_MODEL_SCOPE "
        "(PUPIL_UNDERSAMPLED) where the default computes it; raise launch_grid for a finer pupil.")
    diffraction: bool = Field(
        True, description="Compute the diffraction quantities: the point spread function, Strehl ratio, MTF, diffraction-limited MTF "
        "and encircled energy. False: the geometric and wavefront quantities alone; the diffraction quantities are NOT_COMPUTED "
        "(reason NOT_REQUESTED), and a field without a wavefront states it as the full analysis does.")
    mtf_only: bool = Field(
        False, description="Of the diffraction quantities, compute the MTF and the diffraction-limited MTF alone, from pairs of pupil "
        "points without a point spread function map: much cheaper, above all for a short list of frequencies_cyc_per_mm. The Strehl "
        "ratio and the encircled radii are NOT_COMPUTED (reason NOT_REQUESTED). Where a pupil has no smooth map to its rays the "
        "MTF still comes from the map, as in the full analysis. Not with include_psf_map or polychromatic_psf.")

    @model_validator(mode="after")
    def _values(self) -> ImagingRequestV1:
        self.limits.check(launch_grid=self.launch_grid, psf_samples=self.psf_samples, fields=len(self.fields or ()),
                          frequencies=len(self.frequencies_cyc_per_mm or ()))
        if self.psf_samples % 2:
            raise ValueError("psf_samples must be even")
        if self.mtf_only and (not self.diffraction or self.include_psf_map or self.polychromatic_psf):
            raise ValueError("mtf_only needs diffraction true and computes no map: not with include_psf_map or polychromatic_psf")
        if self.include_psf_map and not self.diffraction:
            raise ValueError("include_psf_map needs the diffraction quantities (diffraction true)")
        if self.polychromatic and not self.diffraction:
            raise ValueError("polychromatic needs diffraction true")
        if self.polychromatic_psf and not self.polychromatic:
            raise ValueError("polychromatic_psf needs polychromatic true")
        if self.spectral_normalization != "PER_LINE_DC" and not self.polychromatic:
            raise ValueError("spectral_normalization TRANSMITTED_FLUX needs polychromatic true")
        if self.spectral_weights is not None:
            if not self.polychromatic or self.wavelengths_nm is None or len(self.wavelengths_nm) != len(self.spectral_weights):
                raise ValueError("spectral_weights needs polychromatic true and one weight per entry in wavelengths_nm")
        if self.frequencies_cyc_per_mm is not None and any(f < 0.0 for f in self.frequencies_cyc_per_mm):
            raise ValueError("frequencies_cyc_per_mm must not be negative")
        if self.wavelengths_nm is not None and any(w <= 0.0 for w in self.wavelengths_nm):
            raise ValueError("wavelengths_nm must be positive")
        return self

    @model_serializer(mode="wrap")
    def _without_unused_options(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        doc = handler(self)
        return {k: v for k, v in doc.items() if k not in _ADDED_OPTIONS or v != _ADDED_OPTIONS[k]}


__all__ = ["IMAGING_REQUEST_KIND", "ImagingRequestV1"]
