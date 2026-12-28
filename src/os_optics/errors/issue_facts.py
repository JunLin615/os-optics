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


_PAIR = IssueFact("pair", None, "the two path ids with crossing indices, in analysis order")
_SOURCES = IssueFact("source_ids", None, "distinct sources of this pair, sorted by id")
_PLANE = IssueFact("observation_id", None, "observation plane id")
_PAIR_COUNT = IssueFact("pair_count", None, "number of beam pairs covered by this finding")
_PATH = IssueFact("path_id", None, "id of the affected beam path")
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
    ErrorCode.COHERENCE_UNDEFINED: (_PAIR, _SOURCES),
    ErrorCode.NO_FRINGES: (_PAIR, IssueFact("crossing_angle_deg", "deg", "angle between the incident directions")),
    ErrorCode.BEAMS_NOT_OVERLAPPING: (
        _PAIR, IssueFact("spatial_overlap_ratio", None, "normalized overlap of the beam envelopes on the plane"),
    ),
    ErrorCode.INCOHERENT_SOURCES: (
        _PLANE, _PAIR_COUNT, IssueFact("coherence_group_count", None, "coherence groups represented on the plane or in this pair"),
    ),
    ErrorCode.WAVELENGTH_MISMATCH: (
        _PAIR,
        IssueFact("wavelength_a_nm", "nm", "vacuum wavelength of the first beam"),
        IssueFact("wavelength_b_nm", "nm", "vacuum wavelength of the second beam"),
    ),
    ErrorCode.ORTHOGONAL_POLARIZATION: (
        _PAIR, IssueFact("polarization_overlap", None, "absolute overlap of the two polarization vectors"),
    ),
    ErrorCode.PHASE_UNDEFINED: (
        _PAIR, _SOURCES, IssueFact("passes", None, "unshared passes without a stated phase, up to the reporting limit"),
    ),
    ErrorCode.PARTIAL_POLARIZATION_COMPONENTS: (_PLANE, _PAIR_COUNT),
    # These are metric or result codes, without a separate ValidationIssue.
    ErrorCode.GROUP_DELAY_UNDEFINED: (),
    ErrorCode.UNSUPPORTED_METRIC: (),
    ErrorCode.SUPERPOSITION_WHOLE_PLANE: (),
    ErrorCode.NO_TRACED_ARRIVAL: (),
    ErrorCode.OUT_OF_MODEL_SCOPE: (),  # Independent model refusals have different contexts.
    ErrorCode.OBSERVATION_NOT_REACHED: (
        _PLANE, IssueFact("beams_crossing_outside_active_area", None, "beam crossings rejected by the active area"),
    ),
    ErrorCode.POWER_BALANCE_RESIDUAL: (
        IssueFact("spectral_index", None, "zero-based source line index"),
        IssueFact("residual_W", "W", "input power less the sum of the ledger sinks"),
        IssueFact("input_power_W", "W", "power launched in this line"),
    ),
    ErrorCode.GAUSSIAN_CENTRAL_OBSTRUCTION: (
        _PATH,
        IssueFact("transmitted_fraction", None, "incident power fraction in the annulus"),
        IssueFact("obstructed_fraction", None, "incident power fraction intercepted by the obstruction"),
        IssueFact("transmitted_power_W", "W", "power in the annulus"),
        IssueFact("pupil_rays_continuing", None, "pupil rays continuing in the annulus"),
        IssueFact("pupil_ray_count", None, "pupil rays launched"),
    ),
    ErrorCode.ANNULAR_BEAM_NOT_FOLLOWED: (
        _PATH,
        IssueFact("power_upper_bound_W", "W", "power available before the next unresolved interaction"),
        IssueFact("untraced_power_W", "W", "annular power the trace no longer follows"),
    ),
    ErrorCode.GAUSSIAN_UNDEFINED_AFTER_AXICON: (_PATH,),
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
