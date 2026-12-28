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
