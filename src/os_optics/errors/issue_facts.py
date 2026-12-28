"""The facts an issue carries as structured fields, by code.

An issue's ``message`` is the English sentence for a person; a local kit or headless Agent reads the facts of
an issue from its ``numerical_context``, never from the sentence. ``ISSUE_FACTS`` lists, for each code a client words or
routes on, the context keys every issue of that code carries: the key, its unit (``None`` for a fraction, a count, a word
or a flag) and what it holds. A key's name ends with its unit (``_deg``, ``_rad``, ``_mm``, ``_W``, ``_nm``) unless it is
dimensionless.

The rule: a producer that states a fact in a message also gives it as a context key; a code whose facts a client needs
is listed here with those keys, in the same change that makes its producers carry them. ``tests/test_issue_facts.py``
runs a scene for every listed code and compares each key with the value computed independently in the test. A test of an
issue asserts the code, the location and these keys, not the sentence.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from .codes import ErrorCode


@dataclass(frozen=True)
class IssueFact:
    """One context key of an issue: its name, its unit (``None`` when dimensionless) and what it holds."""

    key: str
    unit: str | None
    meaning: str


class GaussianAlignment(StrEnum):
    """The axes that could not be separated at the first loss of the Gaussian state."""

    BEAM_AXES_VS_INCIDENCE_PLANE = "BEAM_AXES_VS_INCIDENCE_PLANE"
    SURFACE_PRINCIPAL_DIRECTIONS_VS_BEAM_AXES = "SURFACE_PRINCIPAL_DIRECTIONS_VS_BEAM_AXES"
    SURFACE_PRINCIPAL_DIRECTIONS_VS_INCIDENCE_PLANE = "SURFACE_PRINCIPAL_DIRECTIONS_VS_INCIDENCE_PLANE"
    SURFACE_PRINCIPAL_DIRECTION_UNRESOLVED = "SURFACE_PRINCIPAL_DIRECTION_UNRESOLVED"
    GRATING_PRINCIPAL_DIRECTIONS_VS_BEAM_AXES = "GRATING_PRINCIPAL_DIRECTIONS_VS_BEAM_AXES"
    PROJECTION_PRINCIPAL_DIRECTIONS_VS_BEAM_AXES = "PROJECTION_PRINCIPAL_DIRECTIONS_VS_BEAM_AXES"
    GRIN_TRANSFER_COUPLES_BEAM_AXES = "GRIN_TRANSFER_COUPLES_BEAM_AXES"
    GRIN_TRANSFER_COUPLES_MERIDIONAL_AXES = "GRIN_TRANSFER_COUPLES_MERIDIONAL_AXES"

    @property
    def suggested_action(self) -> str:
        if self in (self.GRIN_TRANSFER_COUPLES_BEAM_AXES, self.GRIN_TRANSFER_COUPLES_MERIDIONAL_AXES):
            return ("The Gaussian model has no alternative for this rod's coupled axes. For geometry at monitor crossings, "
                    "use 'os-optics results rays RUN --path PATH_ID' on a saved run with full ray data.")
        if self is self.GRATING_PRINCIPAL_DIRECTIONS_VS_BEAM_AXES:
            return ("Use 'os-optics results grating-orders RUN' on the saved run to inspect the ray-traced order "
                    "directions. The Gaussian state remains unavailable.")
        if self is self.PROJECTION_PRINCIPAL_DIRECTIONS_VS_BEAM_AXES:
            return ("Save the run with --out-dir RUN --ray-data full. Inspect the projected rays at monitor crossings "
                    "with 'os-optics results rays RUN --path PATH_ID'.")
        return ("For tilt or decenter studies, save the run with --out-dir RUN --ray-data full. Use "
                "'os-optics results rays RUN --path PATH_ID' for this path's monitor crossings. "
                "'os-optics results imaging RUN --monitor ID' may select another path. Check the path and "
                "the state of the ray-traced geometric_spot_rms_radius.")


_TRUNCATION = (IssueFact("loss_fraction", None, "share of the beam's power the aperture takes"),)

ISSUE_FACTS: Mapping[ErrorCode, tuple[IssueFact, ...]] = {
    ErrorCode.GAUSSIAN_HIGH_NA: (
        IssueFact("far_field_half_angle_rad", "rad", "larger far-field half angle of the two beam axes"),
        IssueFact("gaussian_scope_divergence_rad", "rad", "paraxial divergence limit in force"),
    ),
    ErrorCode.GAUSSIAN_NEAR_HIGH_NA: (
        IssueFact("far_field_half_angle_rad", "rad", "larger far-field half angle of the two beam axes"),
        IssueFact("gaussian_warn_divergence_rad", "rad", "paraxial divergence warning threshold in force"),
    ),
    ErrorCode.GAUSSIAN_SURFACE_TOO_STRONG: (
        IssueFact("beam_radius_mm", "mm", "larger beam radius on the focusing surface"),
        IssueFact("focusing_length_mm", "mm", "smallest absolute local radius of curvature or diffractive focal length"),
        IssueFact("beam_radius_over_surface_radius", None, "beam radius divided by the focusing length"),
        IssueFact("gaussian_max_w_over_radius", None, "largest allowed ratio in the Gaussian model"),
    ),
    ErrorCode.GAUSSIAN_LARGE_AOI: (
        IssueFact("gaussian_check", None, "INCIDENCE, GRAZING_EXIT, GRIN_GRAZING or GRIN_TRANSFER"),
        IssueFact("aoi_deg", "deg", "incidence angle for INCIDENCE, otherwise null"),
        IssueFact("gaussian_max_aoi_deg", "deg", "incidence limit for INCIDENCE, otherwise null"),
        IssueFact("transfer_determinant", None, "first-order determinant for GRIN_TRANSFER, otherwise null"),
        IssueFact("determinant_tolerance", None, "maximum deviation from unity for GRIN_TRANSFER, otherwise null"),
    ),
    ErrorCode.GAUSSIAN_TRUNCATION: _TRUNCATION,
    ErrorCode.GAUSSIAN_SEVERE_TRUNCATION: _TRUNCATION,
    ErrorCode.GAUSSIAN_TWISTED_ASTIGMATISM: (
        IssueFact("failed_alignment", None, "GaussianAlignment identifying the failed axis alignment or coupling check"),
        IssueFact("failed_alignment_surface_id", None, "surface where the alignment first failed on this path or its parent"),
    ),
    ErrorCode.RETARDER_OBLIQUE_INCIDENCE: (
        IssueFact("aoi_deg", "deg", "angle of incidence on the polarizing element"),
        IssueFact("warn_deg", "deg", "angle above which the thin-element polarization model is reported (retarder_warn_aoi_deg)"),
    ),
    ErrorCode.CRYSTAL_LAYER_INTERFERENCE: (
        IssueFact("layer_thickness_mm", "mm", "thickness of the layer between the two parallel crystal faces"),
        IssueFact("round_trip_path_mm", "mm", "optical path difference between successive passages of the layer"),
        IssueFact("power_factor_min", None, "least multiple of the stated power the passed beam may have, over every phase of the layer"),
        IssueFact("power_factor_max", None, "largest multiple of the stated power the passed beam may have, over every phase of the layer"),
    ),
    ErrorCode.GRATING_RESPONSE_UNAVAILABLE: (
        IssueFact("path_id", None, "incident beam path"),
        IssueFact("wavelength_nm", "nm", "incident wavelength"),
        IssueFact("incident_power_W", "W", "incident power bounding all order powers together"),
        IssueFact("reason", None, "response limitation that leaves the power unknown"),
    ),
    ErrorCode.GRATING_ORDER_NONPROPAGATING: (
        IssueFact("path_id", None, "incident beam path"),
        IssueFact("wavelength_nm", "nm", "incident wavelength"),
        IssueFact("order", None, "signed diffraction order with no propagating solution"),
        IssueFact("incidence_deg", "deg", "signed in-plane angle to the grating normal"),
    ),
    ErrorCode.POWER_RATING_EXCEEDED: (
        IssueFact("element_id", None, "rated element"),
        IssueFact("surface_id", None, "surface with the excessive exposure"),
        IssueFact("rating_index", None, "zero-based index of the most exceeded rating on this surface"),
        IssueFact("regime", None, "continuous or pulsed rating"),
        IssueFact("unit", None, "unit shared by the rated value, exposure and threshold"),
        IssueFact("rating_value", None, "stated rating in unit"),
        IssueFact("rating_wavelength_nm", "nm", "test wavelength"),
        IssueFact("exposure_value", None, "surface exposure or its lower bound in unit"),
        IssueFact("exposure_is_lower_bound", None, "whether exposure_value is a lower bound"),
        IssueFact("utilization", None, "exposure divided by the stated rating"),
        IssueFact("damage_threshold", None, "applicable damage threshold in unit"),
        IssueFact("threshold_ratio", None, "exposure divided by the damage threshold"),
        IssueFact("utilization_target", None, "whether a utilization target assesses this element"),
        IssueFact("rating_status", None, "fact status of the rating"),
        IssueFact("rating_basis", None, "source of the rating"),
        IssueFact("rating_origin", None, "product or model stating the rating"),
        IssueFact("exceeded_ratings", None, "number of exceeded ratings on this surface"),
    ),
    # Target and comparison codes have no standalone ValidationIssue context.
    ErrorCode.POWER_RATING_MISSING: (),
    ErrorCode.POWER_RATING_CONDITIONS_MISMATCH: (),
    ErrorCode.POWER_RATING_CONDITIONS_NOT_VERIFIED: (),
    ErrorCode.INCOMPLETE_TRACE: (
        IssueFact("observation_id", None, "plane of the undecided power target"),
        IssueFact("untraced_power_W", "W", "power that untraced branches can bring to the plane"),
        IssueFact("untraced_causes", None, "codes identifying the untraced light"),
        IssueFact("untraced_light", None, "kinds of untraced branches"),
    ),
    # Exposure, observation and omission reason codes, carried directly by those records.
    ErrorCode.COHERENT_BEAMS_BOUNDED: (),
    ErrorCode.FAINT_LIGHT_BOUNDED: (),
    ErrorCode.FAINT_LIGHT_RECIRCULATES: (),
    ErrorCode.UNTRACED_LIGHT_BOUNDED: (),
    ErrorCode.SCATTERED_LIGHT_NOT_FOLLOWED: (
        IssueFact("scattered_power_W", "W", "power scattered at this surface or in this medium and left untraced"),
    ),
    ErrorCode.EXPOSURE_BOUND_WITHHELD: (
        IssueFact("quantity", None, "exposure or plane power upper bound withheld"),
        IssueFact("wavelength_nm", "nm", "list of affected wavelengths"),
        IssueFact("cause", None, "obstacle to computing the upper bound"),
    ),
    ErrorCode.SURFACE_COINCIDENT_ARRIVAL: (
        IssueFact("surface_id", None, "physical surface hit on the observation plane"),
        IssueFact("roles", None, "arrival roles at the hit, in sorted order"),
    ),
    ErrorCode.POWER_INCOHERENT_SUM: (),  # target code for the power basis of the observation
    ErrorCode.GEOMETRIC_POWER_BASIS: (
        IssueFact("path_id", None, "sampled beam path"),
        IssueFact("reason_code", None, "reason Gaussian power integration was unavailable"),
        IssueFact("pupil_rays_live", None, "live equal-power samples before the selection"),
        IssueFact("pupil_rays_on_boundary", None, "samples whose cells may straddle the boundary"),
    ),
    ErrorCode.POWER_TAKEN_BEFORE_PLANE: (
        IssueFact("path_id", None, "beam path whose power can be reduced"),
        IssueFact("surface_ids", None, "surfaces that can intercept part of the beam"),
        IssueFact("next_surface_id", None, "surface reached by the chief ray"),
    ),
    ErrorCode.ND_DENSITY_VARIES_ACROSS_BEAM: (
        IssueFact("footprint_basis", None, "GAUSSIAN for a 1/e² footprint or PUPIL_RAYS for the live pupil samples"),
        IssueFact("density_defined", None, "whether density was available throughout the sampled footprint"),
        IssueFact("transmission_error_estimate", None, "relative transmission error estimate for a linear gradient when defined"),
        IssueFact("od_min", None, "least optical density across the beam's footprint"),
        IssueFact("od_max", None, "greatest optical density across the beam's footprint"),
        IssueFact("od_variation", None, "od_max - od_min"),
        IssueFact("od_variation_tolerance", None, "variation above which the chief ray's transmittance does not stand for the beam"),
    ),
}


def issue_fact_keys(code: ErrorCode) -> tuple[str, ...]:
    """The context keys every issue of ``code`` carries (empty for a code not listed)."""

    return tuple(fact.key for fact in ISSUE_FACTS.get(code, ()))
