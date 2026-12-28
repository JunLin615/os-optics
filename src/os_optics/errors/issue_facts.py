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


# The local listing aggregates many engine issues or traced interactions per (element, surface, code).
# Its keys therefore differ from ISSUE_FACTS even when the same code occurs in both places.
_MODEL = IssueFact("model_label", None, "Catalog product or declared model name.")
_WAVES = IssueFact("wavelengths_nm", "nm", "Distinct offending wavelengths, ascending.")
_BAND = IssueFact("model_band_nm", "nm", "Element model band endpoints, or null if unrestricted.")
_TOL = IssueFact("tolerance_rel", None, "Fractional tolerance for a single-wavelength band, or null when inapplicable.")
_ANGLES = (
    _MODEL,
    IssueFact("angles_deg", "deg", "Distinct offending angles of incidence, ascending."),
    IssueFact("valid_aoi_deg", "deg", "Stated angle range endpoints."),
    IssueFact("table_aoi_deg", "deg", "Angular spectrum endpoints, or null without an angular spectrum."),
    IssueFact("aoi_reference", None, "Incident medium or air equivalent."),
    IssueFact("tolerance_deg", "deg", "Absolute tolerance applied to a single design angle, otherwise zero."),
)
_DOMAIN = IssueFact("paths", None, "Path ID, wavelength and engine numerical_context per domain violation, empty for a model band.")
MODEL_SCOPE_FACTS: Mapping[str, tuple[IssueFact, ...]] = {
    "MODEL_WAVELENGTH_OUTSIDE_BAND": (_MODEL, _WAVES, _BAND, _TOL, _DOMAIN),
    "COATING_WAVELENGTH_OUTSIDE_BANDS": (
        _MODEL, _WAVES, _TOL,
        IssueFact("bands_nm", "nm", "Coating wavelength intervals or spectrum endpoints."),
        IssueFact("data_kind", None, "BANDS, SPECTRUM or ANGULAR_SPECTRUM."),
    ),
    "COATING_AOI_OUTSIDE_RANGE": _ANGLES,
    "ELEMENT_AOI_OUTSIDE_RANGE": _ANGLES,
    "MATERIAL_DATA_OUTSIDE_RANGE": (_MODEL, _WAVES, _BAND),
    "COATING_DATA_OUTSIDE_RANGE": (_MODEL, _WAVES, _BAND),
    "BEAM_PARTIALLY_INTERCEPTED": (_MODEL, IssueFact("paths", None, "Path ID, wavelength, intercepted and total pupil ray counts.")),
    "RAY_LEFT_ELEMENT_THROUGH_EDGE": (_MODEL, IssueFact("paths", None, "Path or sampled rays, wavelength, end surface and crossed observations.")),
    "RAY_CROSSES_ELEMENT_BODY": (_MODEL, IssueFact("paths", None, "Path or sampled rays and wavelength.")),
    "ELEMENT_MET_FROM_BEHIND": (_MODEL, IssueFact("paths", None, "Path ID, wavelength and whether the front was also illuminated.")),
    "MODEL_FIELD_ANGLE_EXCEEDED": (_MODEL, _DOMAIN),
    "MODEL_BEAM_SIZE_EXCEEDED": (_MODEL, _DOMAIN),
    "MODEL_POLARIZATION_NOT_VALIDATED": (_MODEL, _DOMAIN),
    "SAMPLE_OUTSIDE_THIN_LIMIT": (
        IssueFact("process", None, "Sample emission process."),
        IssueFact("checks", None, "Validity checks including parameter, limit and observed value."),
    ),
}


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

# LayoutIssue stores its facts directly, keyed by kind. Some keepout and sweep variants
# omit a distance or threshold, so only register the fields common to each kind.
_DEVICES = IssueFact("device_ids", None, "affected devices in check order, including the baseplate when involved")
_CLEARANCE = IssueFact("clearance_mm", "mm", "distance between footprints or from a region, zero on intersection")
_REQUIRED = IssueFact("required_clearance_mm", "mm", "minimum separation for this check")
_DEFICIT = IssueFact("deficit_mm", "mm", "shortfall relative to the required separation, floored at zero")
_REGION = IssueFact("region_id", None, "obstructed region on the first device")
_LAYOUT_PATH = IssueFact("path_id", None, "traced path at the obstruction or optical element")
_DISTURBANCE = (
    IssueFact("outcome", None, "controller outcome for this disturbance"),
    IssueFact("disturbance", None, "actuator reference=value labels in reference order"),
)
# SolidIssue stores its facts directly and passes them to LocalRunProblem.details on refusal.
_INSTANCE = IssueFact("instance_id", None, "component containing the optical body or member")
_SURFACE = IssueFact("surface_id", None, "affected surface in the component or member")
_ZONE = IssueFact("zone", None, "aperture, rim or unit envelope containing the finding")
_THICKNESS = (
    _INSTANCE, _SURFACE, IssueFact("other_surface_id", None, "next surface in the sequence"),
    IssueFact("local_position_mm", "mm", "local point on the first profile at the measured thickness"),
    IssueFact("value_mm", "mm", "signed axial thickness between profiles"),
)
_WORLD_POINT = IssueFact("position_mm", "mm", "world coordinates of the finding")
_CONTACT = (
    _INSTANCE, IssueFact("other_instance_id", None, "second body or unit envelope owner"), _WORLD_POINT,
    IssueFact("value_mm", "mm", "shared depth of the two bodies or of a body and a unit envelope"),
)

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
    ErrorCode.UNSUPPORTED_SCHEMA_VERSION: (
        IssueFact("supported", None, "engine Project schema version"),
        IssueFact("received", None, "requested Project schema version"),
    ),
    ErrorCode.GRAZING_INCIDENCE: (IssueFact("aoi_deg", "deg", "incidence angle from the normal, larger angle for a pair"),),
    ErrorCode.PARALLEL_RAY: (IssueFact("path_id", None, "path parallel to the lens plane"),),
    ErrorCode.TIR_BOUNDARY: (IssueFact("critical_margin", None, "one minus the squared Snell sine of transmission"),),
    ErrorCode.MAX_INTERACTIONS: (
        IssueFact("phase", None, "trace phase that reached the limit"),
        IssueFact("budget", None, "exhausted work settings"),
        IssueFact("limit", None, "per-path surface interaction limit"),
        IssueFact("affected_path_ids", None, "identified paths stopped at the limit"),
        IssueFact("affected_source_ids", None, "sources of the stopped light"),
    ),
    ErrorCode.MAX_PATHS: (
        IssueFact("phase", None, "trace phase that reached the limit"),
        IssueFact("budget", None, "exhausted work settings"),
        IssueFact("affected_source_ids", None, "sources affected by the trace cutoff"),
    ),
    ErrorCode.MAX_BEAM_PAIRS: (
        IssueFact("pair_count", None, "eligible beam pairs at the plane"),
        IssueFact("limit", None, "maximum analysed pairs at the plane"),
    ),
    ErrorCode.RETURN_ANALYSIS_BUDGET: (
        IssueFact("phase", None, "analysis phase that reached the limit"),
        IssueFact("budget", None, "exhausted work settings"),
        IssueFact("limit", None, "run-wide return analysis work limit"),
        IssueFact("wavelength_nm", "nm", "wavelengths with withheld bounds"),
        IssueFact("work_done", None, "work units spent at each listed wavelength"),
        IssueFact("stage", None, "stage interrupted at each listed wavelength"),
        IssueFact("skipped_pair_work_min", None, "lower bound on skipped pair work at each listed wavelength"),
        IssueFact("affected_observation_ids", None, "planes whose bounds read the interrupted analysis"),
        IssueFact("power_bound_observation_ids", None, "planes whose power bounds were withheld"),
        IssueFact("affected_surface_ids", None, "surfaces whose exposure bounds were withheld"),
    ),
    ErrorCode.MEDIUM_MISMATCH: (IssueFact("path_ids", None, "incident path or the pair of paths in different media"),),
    ErrorCode.BLOCKED_BY_BACK_SIDE: (IssueFact("path_id", None, "path stopped on the back of the element"),),
    ErrorCode.ZERO_POWER: (
        IssueFact("power_floor_W", "W", "power at or below which the trace stops"),
        IssueFact("source_power_W", "W", "highest source power"),
        IssueFact("setting", None, "numerical setting for the power floor"),
    ),
    ErrorCode.NUMERICAL_FAILURE: (IssueFact("stage", None, "operation that could not return a valid number"),),
    ErrorCode.INVALID_FOOTPRINT: (_DEVICES,),
    ErrorCode.PHYSICAL_INTERSECTION: (
        _DEVICES, _CLEARANCE, _REQUIRED, _DEFICIT,
        IssueFact("overlap_area_mm2", "mm2", "area shared by the two placed footprints"),
    ),
    ErrorCode.KEEPOUT_VIOLATION: (_DEVICES, _CLEARANCE),
    ErrorCode.BEAM_ENVELOPE_BLOCKED: (
        _DEVICES, _LAYOUT_PATH, _DEFICIT,
        IssueFact("beam_envelope_k", None, "beam radius multiplier"),
        IssueFact("clearance_mm", "mm", "distance of the obstacle from the projected beam centre line"),
        IssueFact("required_clearance_mm", "mm", "beam envelope radius for the segment"),
    ),
    ErrorCode.PLATE_BOUNDARY_VIOLATION: (
        _DEVICES, _REQUIRED, _DEFICIT, IssueFact("clearance_mm", "mm", "negative overshoot beyond the usable plate"),
    ),
    ErrorCode.OPTICAL_HEIGHT_MISMATCH: (
        _DEVICES, _LAYOUT_PATH,
        IssueFact("height_offset_mm", "mm", "beam height minus nominal optical height"),
        IssueFact("clearance_mm", "mm", "absolute height offset"),
        IssueFact("required_clearance_mm", "mm", "allowed height error"),
    ),
    ErrorCode.MOVING_ENVELOPE_VIOLATION: (_DEVICES,),
    ErrorCode.TOOL_ACCESS_BLOCKED: (_DEVICES, _REGION, _CLEARANCE),
    ErrorCode.CABLE_KEEPOUT_VIOLATION: (_DEVICES, _REGION, _CLEARANCE),
    ErrorCode.DEPENDENCY_UNAVAILABLE: (IssueFact("detail", None, "layout dependency import error"),),
    ErrorCode.JACOBIAN_ILL_CONDITIONED: (
        IssueFact("condition_number", None, "ratio of largest to smallest singular value of the weighted Jacobian"),
    ),
    ErrorCode.UNOBSERVABLE_DOF: (
        IssueFact("rank", None, "numerical rank of the weighted Jacobian"),
        IssueFact("dof_count", None, "number of controlled degrees of freedom"),
        IssueFact("unobservable", None, "actuator references with significant null space participation"),
    ),
    ErrorCode.DOF_SATURATED: (
        *_DISTURBANCE, IssueFact("saturated_actuators", None, "actuator references at travel limits"),
    ),
    ErrorCode.BEAM_LOST: (IssueFact("detected_fraction", None, "smallest nominal detected fraction among sensors"),),
    ErrorCode.NOT_RECOVERABLE: _DISTURBANCE,
    ErrorCode.CAPTURE_RANGE_INSUFFICIENT: _DISTURBANCE,
    ErrorCode.LM_NOT_CONVERGED: (),  # Disturbance nonconvergence uses NOT_RECOVERABLE.
    ErrorCode.SEED_REQUIRED: (),  # Monte Carlo supplies a default seed when omitted.
    ErrorCode.MECHANICAL_LIMIT_NOT_DECLARED: (),  # A target reason code with no issue payload.
    ErrorCode.SAG_DOMAIN_INSIDE_OUTLINE: (_INSTANCE, _SURFACE, _ZONE),
    ErrorCode.SURFACES_INTERSECT: (
        *_THICKNESS, _ZONE, IssueFact("reason", None, "finite body intersection or profile extrapolation"),
    ),
    ErrorCode.KNIFE_EDGE: _THICKNESS,
    ErrorCode.MEDIUM_BOUNDARY_INCONSISTENT: (_INSTANCE, _SURFACE),
    ErrorCode.OPTICAL_BODIES_OVERLAP: _CONTACT,
    ErrorCode.OPTICAL_BODIES_TOUCH: _CONTACT,
    ErrorCode.MEMBER_OUTSIDE_ENVELOPE: (
        _INSTANCE, IssueFact("member_id", None, "member of the compound unit"), _WORLD_POINT, _ZONE,
        IssueFact("value_mm", "mm", "distance outside the unit envelope"),
    ),
    ErrorCode.BULK_LOSS_NOT_ESTABLISHED: (
        IssueFact("wavelength_nm", "nm", "vacuum wavelength for the missing bulk loss or unestablished pump power"),
    ),
    ErrorCode.GAUSSIAN_POINT_PUPIL: (
        IssueFact("point_pupil_sine", None, "sine of the source cone half angle"),
    ),
    ErrorCode.GAUSSIAN_PLANE_AXIAL_SPREAD: (
        IssueFact("pair", None, "two path and crossing identifiers in analysis order"),
        IssueFact("path_id", None, "path whose footprint spans the axial range"),
        IssueFact("axial_spread_mm", "mm", "axial extent of the tilted footprint over the larger beam diameter"),
        IssueFact("rayleigh_range_mm", "mm", "shorter Rayleigh range of the two axes"),
    ),
    ErrorCode.GAUSSIAN_INVALIDATED_UPSTREAM: (),  # Reserved code. The tracer carries the original loss of validity forward.
    ErrorCode.GAUSSIAN_ABERRATION_DOMINATED: (
        IssueFact("path_id", None, "beam with excessive geometric spread"),
        IssueFact("ray_spread_ratio", None, "geometric RMS spread divided by the Gaussian bound"),
        IssueFact("ray_spread_limit", None, "largest accepted spread ratio"),
        IssueFact("beam_axis", None, "transverse Gaussian axis with the greatest ratio"),
        IssueFact("at_waist", None, "whether the comparison was on the waist plane"),
        IssueFact("axial_distance_mm", "mm", "signed axial distance to the comparison plane from the monitor"),
        IssueFact("geometric_rms_mm", "mm", "centred RMS of the projected live pupil rays"),
        IssueFact("gaussian_bound_rms_mm", "mm", "Gaussian radius scaled by the RMS launch offset per axis"),
    ),
    ErrorCode.POLARIZATION_BASIS_DRIFT: (
        IssueFact("path_id", None, "path whose polarization basis was restored"),
        IssueFact("deviation", None, "largest orthogonality or squared unit length error before correction"),
    ),
    ErrorCode.BIREFRINGENT_MEDIUM_UNSUPPORTED: (
        IssueFact("material", None, "uniaxial medium outside the supported geometry"),
    ),
    ErrorCode.BIREFRINGENT_INTERFACE_APPROXIMATE: (
        IssueFact("aoi_deg", "deg", "incidence angle or largest incidence angle for overlapping waves"),
        IssueFact("warn_deg", "deg", "active incidence angle warning threshold"),
    ),
    ErrorCode.GAUSSIAN_ANISOTROPIC_MEDIUM: (
        IssueFact("path_id", None, "crystal path reported without a valid Gaussian state"),
        IssueFact("reduced_path_error_mm", "mm", "accumulated reduced path uncertainty from anisotropic diffraction"),
        IssueFact("reduced_rayleigh_range_mm", "mm", "shorter reduced Rayleigh range"),
        IssueFact("birefringent_gaussian_rel_tol", None, "allowed error as a fraction of that range"),
    ),
    ErrorCode.NONLINEAR_CONVERSION_OUT_OF_SCOPE: (
        IssueFact("path_id", None, "fundamental path entering the converter"),
        IssueFact("wavelength_nm", "nm", "vacuum wavelength of the fundamental"),
    ),
    ErrorCode.HARMONIC_BEAM_NOT_GAUSSIAN: (
        IssueFact("path_id", None, "harmonic path reported without a valid Gaussian state"),
        IssueFact("walkoff_widening", None, "largest estimated relative widening of a harmonic waist by walk-off"),
        IssueFact("nonlinear_harmonic_gaussian_rel_tol", None, "maximum accepted relative widening"),
    ),
    ErrorCode.GRADIENT_INDEX_UNSUPPORTED: (
        IssueFact("material", None, "gradient-index medium outside the supported geometry or propagation model"),
    ),
    ErrorCode.CLIPPED: (
        IssueFact("path_id", None, "beam path at the contact"),
        IssueFact("position_mm", "mm", "world coordinates of the chief ray at contact"),
        IssueFact("surface_uv_mm", "mm", "chief ray coordinates in the surface frame"),
        IssueFact("aoi_deg", "deg", "angle of incidence at contact"),
        IssueFact("aperture_shape", None, "shape of the clear aperture"),
        IssueFact("contact", None, "side_wall or aperture_rim"),
        IssueFact("reference_promoted", None, "whether a passing pupil ray continues as the reference"),
    ),
    # Reserved code without an issue producer. A blocked chief ray is reported as CLIPPED.
    ErrorCode.BEAM_CENTER_OUTSIDE_APERTURE: (),
    ErrorCode.INCOMPLETE_ENVELOPE: (
        IssueFact("path_id", None, "beam path crossing the observation plane"),
        IssueFact("capture_margin_mm", "mm", "active area clearance of the beam edge, null for an annulus bound"),
        IssueFact("active_area_power_fraction", None, "power share on the active area, null where only a bound is known"),
        IssueFact("chief_ray_inside", None, "whether the chief ray lies on the active area"),
    ),
    ErrorCode.MONITOR_MISSED: (
        IssueFact("path_id", None, "beam path outside the acceptance cone"),
        IssueFact("aoi_deg", "deg", "angle of incidence on the detector"),
        IssueFact("acceptance_half_angle_deg", "deg", "detector acceptance half angle"),
        IssueFact("detected_power_W", "W", "power detected from this arrival after angular rejection"),
    ),
    ErrorCode.MATERIAL_OUT_OF_RANGE: (
        IssueFact("material", None, "material name without its namespace"),
        IssueFact("wavelength_nm", "nm", "requested vacuum wavelength"),
        IssueFact("valid_min_nm", "nm", "shortest wavelength of the index law"),
        IssueFact("valid_max_nm", "nm", "longest wavelength of the index law"),
    ),
    ErrorCode.MATERIAL_INVALID: (
        IssueFact("material_id", None, "identifier of the material whose index could not be evaluated"),
        IssueFact("wavelength_nm", "nm", "requested vacuum wavelength"),
        IssueFact("index_failure", None, "failed index check, such as SELLMEIER_POLE or NONPOSITIVE_INDEX_SQUARED"),
    ),
    ErrorCode.COATING_OUT_OF_RANGE: (
        IssueFact("wavelength_nm", "nm", "requested vacuum wavelength"),
        IssueFact("valid_wavelength_nm", "nm", "wavelength endpoints of the coefficient or phase data"),
    ),
    ErrorCode.UNKNOWN_MATERIAL: (
        IssueFact("material_id", None, "requested material identifier"),
        IssueFact("known", None, "available material identifiers in sorted order"),
    ),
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
    ErrorCode.MODEL_WAVELENGTH_OUTSIDE_BAND: (
        IssueFact("path_id", None, "path incident on the tabulated element"),
        IssueFact("wavelength_nm", "nm", "wavelength of the incident line"),
        IssueFact("table_wavelengths_nm", "nm", "ordered wavelengths of the response table"),
        IssueFact("points_only", None, "whether at least one quantity is stated only at discrete wavelengths"),
        IssueFact("point_tolerance_rel", None, "relative tolerance for matching a discrete wavelength, zero for an exact match"),
        IssueFact("nearest_row_quantities", None, "quantities taken from the nearest row"),
        IssueFact("held_wavelength_nm", "nm", "nearest table wavelength used for the estimate"),
    ),
    ErrorCode.MODEL_FIELD_ANGLE_EXCEEDED: (
        IssueFact("path_id", None, "path incident on the lens"),
        IssueFact("field_angle_deg", "deg", "chief ray angle to the lens axis"),
        IssueFact("max_field_angle_deg", "deg", "largest validated field angle"),
    ),
    ErrorCode.MODEL_BEAM_SIZE_EXCEEDED: (
        IssueFact("path_id", None, "path incident on the lens"),
        IssueFact("beam_radius_mm", "mm", "larger incident radius, null without a valid Gaussian state"),
        IssueFact("max_beam_radius_mm", "mm", "largest validated beam radius"),
    ),
    ErrorCode.MODEL_POLARIZATION_NOT_VALIDATED: (
        IssueFact("path_id", None, "path incident on the lens"),
        IssueFact("validated_polarizations", None, "validated orientations in the local lens frame"),
        IssueFact("orthogonal_power_fraction", None, "least fraction orthogonal to a validated polarization"),
    ),
    # Target-only findings use TargetResult.numerical_context. Comparison values use the enclosing metric's unit.
    ErrorCode.METRIC_NOT_VALIDATED_FOR_ELEMENT: (
        IssueFact("unvalidated_surface_ids", None, "crossed surfaces lacking validation for the target"),
        IssueFact("validated_metric_surface_ids", None, "surface for each item in validated_metrics, in the same order"),
        IssueFact("validated_metrics", None, "metrics validated at the corresponding surface"),
        IssueFact("exposure", None, "whether the target needs an exposure at rated surfaces behind the element"),
    ),
    ErrorCode.TARGET_NOT_MET: (
        IssueFact("comparison_end", None, "point, lower or upper according to the compared value"),
        IssueFact("compared_value", None, "value that proves failure against the target's stated limits"),
    ),
    ErrorCode.TARGET_SELECTION_EMPTY: (
        IssueFact("selector", None, "selector without a match, including the unit for a wavelength"),
        IssueFact("requested", None, "requested selector value"),
        IssueFact("available", None, "corresponding values present in the run"),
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
        IssueFact("path_id", None, "representative beam path crossing the layer"),
        IssueFact("surface_ids", None, "entrance and exit faces of the layer in traversal order"),
        IssueFact("material", None, "medium between the crystal faces"),
        IssueFact("wavelength_count", None, "number of spectral lines covered by the reported range"),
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
    # Request and scene validation. More specific values (e.g. an aperture reach) depend on the reason.
    ErrorCode.INVALID_INPUT: (IssueFact("reason", None, "input check that failed, such as REQUEST_CONTRACT or SOURCE_BUDGET"),),
    ErrorCode.ZERO_LENGTH_VECTOR: (IssueFact("vector_name", None, "the direction or quaternion that cannot be normalized"),),
    # Retained code names. Scene lowering normalizes nonzero directions and quaternions, so neither emits a finding.
    ErrorCode.NON_UNIT_VECTOR: (),
    ErrorCode.NON_UNIT_QUATERNION: (),
    ErrorCode.DEGENERATE_SURFACE: (IssueFact("reason", None, "failed surface geometry or axis check"),),
    ErrorCode.DUPLICATE_ID: (IssueFact("duplicate_ids", None, "sorted distinct surface IDs or actuator references used more than once"),),
    ErrorCode.UNKNOWN_REFERENCE: (
        IssueFact("reference_kind", None, "kind of unresolved reference (ACTUATOR, COMPONENT or WALL_ENDPOINT)"),
        IssueFact("reference", None, "the identifier supplied by the caller"),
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
