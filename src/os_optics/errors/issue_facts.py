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

_DIFFRACTIVE_ORDER = (
    IssueFact("order", None, "signed order followed by the trace"),
    IssueFact("wavelength_nm", "nm", "vacuum wavelength of the incident beam"),
)
_DIFFRACTIVE_SHARE = (*_DIFFRACTIVE_ORDER, IssueFact("efficiency", None, "share of transmitted power in the followed order"))
_SOURCE_GRID = (
    IssueFact("pitch_mm", "mm", "source field grid spacing along each axis"),
    IssueFact("realizations", None, "number of realizations of the field"),
)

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
    ErrorCode.SAG_SHAPE_COMBINATION_NOT_SUPPORTED: (
        IssueFact("sag_kind", None, "two-variable shape family"),
        IssueFact("incompatible_fields", None, "surface fields that conflict with the stated shape"),
    ),
    ErrorCode.SAG_NORMALIZATION_MISMATCH: (
        IssueFact("indexing", None, "Zernike indexing convention"),
        IssueFact("normalization", None, "declared coefficient normalization"),
        IssueFact("expected_normalization", None, "coefficient normalization required for this indexing"),
    ),
    ErrorCode.SAG_TERM_NOT_SUPPORTED: (
        IssueFact("term_family", None, "NOLL, FRINGE or XY_POLYNOMIAL"),
        IssueFact("term", None, "one Zernike index or the ordered pair of XY powers"),
        IssueFact("term_min", None, "minimum permitted value of each entry"),
        IssueFact("term_max", None, "maximum permitted index or sum of powers"),
        IssueFact("term_problem", None, "DUPLICATE or OUT_OF_RANGE"),
    ),
    # No issue is emitted. Zernike terms extend beyond normalization and surface_profiles records the aperture reach.
    ErrorCode.SAG_APERTURE_BEYOND_NORMALIZATION: (),
    ErrorCode.SAG_OUTSIDE_DOMAIN: (
        IssueFact("sag_kind", None, "two-variable shape family"),
        IssueFact("u_mm", "mm", "first transverse coordinate where the profile is undefined"),
        IssueFact("v_mm", "mm", "second transverse coordinate where the profile is undefined"),
        IssueFact("region", None, "CLEAR_APERTURE or PROFILE_EDGE"),
    ),
    ErrorCode.SAG_INTERSECTION_NOT_CONVERGED: (
        IssueFact("non_converged_rays", None, "ray intersections traced as misses after failed refinement"),
        IssueFact("max_iterations", None, "most refinement steps used at this surface"),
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
    ErrorCode.ND_UNCOATED_REGION: (
        IssueFact("wavelength_nm", "nm", "vacuum wavelength of the incident beam"),
        IssueFact("power_upper_bound_W", "W", "upper bound on the power behind the attenuator"),
    ),
    ErrorCode.TRANSMISSION_MAP_PHASE_STRUCTURE: (
        IssueFact("phase_residual_rad", "rad", "RMS phase variation after subtracting the best fitting plane"),
        IssueFact("tolerance_rad", "rad", "largest RMS residual allowed for a Gaussian beam"),
    ),
    ErrorCode.TRANSMISSION_MAP_VARIES_ACROSS_BEAM: (
        IssueFact("variation_basis", None, "QUADRATURE or PUPIL_RAYS for an amplitude map, MIRROR_STATES for a patterned device"),
    ),
    ErrorCode.TRANSMISSION_MAP_EVANESCENT: (
        IssueFact("wavelength_nm", "nm", "vacuum wavelength of the incident beam"),
    ),
    ErrorCode.DIFFRACTIVE_EFFICIENCY_NOT_STATED: _DIFFRACTIVE_ORDER,
    ErrorCode.DIFFRACTIVE_ORDERS_NOT_TRACED: _DIFFRACTIVE_SHARE,
    ErrorCode.DIFFRACTIVE_EFFICIENCY_APPROXIMATE: (
        *_DIFFRACTIVE_SHARE,
        IssueFact("zone_period_mm", "mm", "smallest zone period sampled by the beam"),
    ),
    ErrorCode.DIFFRACTIVE_ORDER_NONPROPAGATING: _DIFFRACTIVE_ORDER,
    ErrorCode.FACET_SURFACE_NOT_TRACED: (
        IssueFact("refusal", None, "OPEN_REFRACTING_SHEET, CRYSTAL, PATCH_BUDGET or TOPOLOGY"),
        IssueFact("triangle_count", None, "number of triangles in the mesh"),
        IssueFact("approximation", None, "FACETED_EXACT or TESSELLATED_FROM_CAD"),
    ),
    ErrorCode.FACET_EDGE_DIVIDES_BEAM: (
        IssueFact("facet_surface", None, "mesh containing the patch the chief ray meets"),
        IssueFact("loss_fraction", None, "share of the beam falling beyond the patch"),
    ),
    ErrorCode.GAUSSIAN_UNDEFINED_AFTER_FACETS: (
        IssueFact("facet_surface", None, "mesh approximating a curved surface"),
        IssueFact("max_chord_deviation_mm", "mm", "declared chord deviation of the tessellation"),
    ),
    # These are reasons on a target metric, without their own ValidationIssue context.
    ErrorCode.DETECTION_QUANTITY_UNAVAILABLE: (),
    ErrorCode.CAPABILITY_NOT_COMPUTED: (),
    ErrorCode.FACET_FACE_FITTED: (
        IssueFact("faces", None, "first fitted faces above the notice threshold"),
        IssueFact("face_count", None, "total fitted faces above the notice threshold"),
        IssueFact("max_face_deviation_mm", "mm", "greatest distance of a corner from its fitted plane"),
        IssueFact("part_size_mm", "mm", "diagonal of the mesh bounding box"),
        IssueFact("notice_fraction", None, "notice threshold as a fraction of the part size"),
        IssueFact("coplanar_tolerance_mm", "mm", "distance within which corners count as coplanar"),
    ),
    ErrorCode.U_AXIS_PROJECTED: (
        IssueFact("axis_field", None, "surface field holding the stated direction"),
        IssueFact("tilt_deg", "deg", "angle removed by projecting the axis onto the surface plane"),
        IssueFact("tolerance_rad", "rad", "angular tolerance for the projection notice"),
    ),
    ErrorCode.SOURCE_FIELD_UNDERSAMPLED: (
        *_SOURCE_GRID,
        IssueFact("largest_phase_step_rad", "rad", "greatest phase step between lit neighbours"),
        IssueFact("phase_step_limit_rad", "rad", "largest allowed phase step"),
        IssueFact("realization", None, "zero-based index of the realization with the greatest phase step"),
    ),
    ErrorCode.SOURCE_FIELD_EVANESCENT: (
        *_SOURCE_GRID,
        IssueFact("largest_transverse_sine", None, "largest transverse phase gradient divided by the medium wavenumber"),
    ),
}


def issue_fact_keys(code: ErrorCode) -> tuple[str, ...]:
    """The context keys every issue of ``code`` carries (empty for a code not listed)."""

    return tuple(fact.key for fact in ISSUE_FACTS.get(code, ()))
