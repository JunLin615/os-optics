"""The registry of caller settings: every ``NumericalConfig`` field a Project may set, where it is set and what it means.

A Project sets two kinds of value. Its ``compute_budget`` holds the work limits of a run (how much the trace, the return
analysis or the scatter trace may do); its ``numerical_settings`` holds the limits and levels that decide whether or how
a value is reported (validity limits of a model, the levels below which light is left out, the match windows of a power
rating, the tolerances of published design points). Each is a ``NumericalConfig`` field of the same name (a
``design_point`` field maps to its ``design_point_*`` field), its default is the ``NumericalConfig`` default, and the
value in force is recorded with every run in ``manifest.numerical_tolerances``.

``SETTINGS`` is the one place that lists them: per name its ``home`` (the Project block), its Project ``path``, its
default, unit, ``direction`` (which way widens what the Engine accepts or reports) and a one-line ``meaning``.
The headless capabilities and settings reference derive from it. ``NOT_SETTABLE`` names the fields a Project may never set,
with the reason.

Recording rule: a quantity computed under a setting names it -- ``ValidityCheck.setting`` for a validity limit (written
when the case is outside the limit, or when the limit in force is not the default), ``Omitted.setting`` for a level that
decides what is left out -- and every name a result carries is a key of its run's ``manifest.numerical_tolerances``
(``unrecorded_settings`` checks it).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from ._vendor.shared_contracts.optical_design.compute_budget import BUDGET_RANGES
from ._vendor.shared_contracts.optical_design.numerical_settings import SETTING_NAMES, SETTING_PATHS
from .config import DEFAULT_NUMERICAL_CONFIG


class SettingHome(StrEnum):
    """The Project block a setting is stated in."""

    #: ``ProjectDocumentV2.compute_budget`` (and per configuration): a work limit of the run.
    COMPUTE_BUDGET = "compute_budget"
    #: ``ProjectDocumentV2.numerical_settings`` (and per configuration): a limit or level a reported value depends on.
    NUMERICAL_SETTINGS = "numerical_settings"


class SettingDirection(StrEnum):
    """Which way of changing a setting widens what the Engine accepts or reports."""

    #: A larger value accepts more: a validity limit or match window that admits more cases, a level that leaves more out.
    RAISE_ACCEPTS_MORE = "RAISE_ACCEPTS_MORE"
    #: A smaller value accepts more: a floor or minimum below which a value is not computed or a case not admitted.
    LOWER_ACCEPTS_MORE = "LOWER_ACCEPTS_MORE"
    #: A work limit: a larger value lets the run compute more of the result and costs time and memory.
    WORK_LIMIT = "WORK_LIMIT"
    #: A resolution of a computation: a finer value costs time and narrows the numerical error, and admits nothing more.
    ACCURACY_COST = "ACCURACY_COST"


@dataclass(frozen=True)
class Setting:
    """One caller setting (module docstring)."""

    name: str
    home: SettingHome
    path: str
    unit: str
    direction: SettingDirection
    meaning: str

    @property
    def default(self) -> float | int:
        """The Engine default (``NumericalConfig``)."""

        return getattr(DEFAULT_NUMERICAL_CONFIG, self.name)

    @property
    def preflight_cost(self) -> str:
        """How the input changes computational work, in operations rather than host-dependent wall time."""
        return _COSTS.get(self.name, "One scalar comparison per use. No additional samples are allocated by this limit.")

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "home": self.home.value, "path": self.path, "default": self.default, "unit": self.unit,
                "direction": self.direction.value, "meaning": self.meaning, "preflight_cost": self.preflight_cost}


_COSTS = {
    "max_probe_paths": "One traced branch per admitted path, up to max_paths.",
    "max_probe_steps": "Each step intersects the candidate surfaces, up to max_trace_steps.",
    "max_shg_panels_1d": "Eight nodes per panel at each refinement. Up to four overlap integrals per crossing.",
    "max_shg_panels_2d": "P panels evaluate an 8P by 8P kernel per refinement. Up to four overlap integrals per crossing.",
    "max_spot_pixels": "N weighted samples per LCOS spot require 8N bytes per float64 grid plus neighbor reads and temporary grids. The input pattern is separate.",
    "max_coherence_intervals": "Each grid point requires a wavenumber, spectral weight and complex phase.",
    "max_gradient_points": "P chords per ray require 48(P+1) bytes per frame for points and tangents and P crossing checks per candidate surface.",
    "max_axial_panels": "Eight Gauss-Legendre nodes per ray per panel.",
    "max_combined_panels": "Eight nodes per panel. Combined length and dispersion can require an axial integration per node.",
    "max_gradient_segments": "One record per segment with recomputed geometric and optical path lengths.",
    "max_scatter_samples": "Five Sobol coordinates (40 bytes) per ray before transforming directions and constructing polarization bases.",
    "max_lens_live_rays": "Each live ray carries two 3-vectors, a refractive index, a reflection counter and a flag per face.",
    "max_fold_cones": "Adding a direction compares it with up to this many cones.",
    "max_fold_widenings": "Widening a cone can repeat its mirror images across every face.",
    "max_fold_levels": "Each unresolved cell pair splits into 16 child pairs until the pair count or floating point resolution stops refinement.",
    "max_fold_child_pairs": "Each additional child needs two 3D points (48 bytes) plus angle and mask arrays.",
    "max_fold_rounds": "Each closed-walk round visits every state and each outgoing step.",
    "max_emitter_samples": "Five Sobol coordinates (40 bytes) per ray before conversion to position, direction and polarization.",
    "max_density_lines": "One wavelength and weight per bin. A convergence check also integrates twice as many bins.",
    "max_density_rows": "Two values per row and up to one pass through the rows per bin edge.",
    "max_source_grid_samples": "Rows times columns values per plane, 8 bytes each as a float64 array. A field has two planes.",
    "max_speckle_grid_samples": "Each screen adds a margin of three correlation lengths on each side before convolution.",
    "max_speckle_realizations": "One generated phase screen per realization over the extended grid.",
    "power_epsilon_W": "Lowering the floor may extend each path to max_interactions_per_path.",
    "negligible_power_fraction": "Lowering the fraction can increase branching up to max_paths and max_trace_steps.",
    "aperture_quad_sector_nodes": "For N nodes, quadratic rule construction, 8 N bytes per float array and N samples per sector.",
    "nonlinear_quadrature_rel_tol": "Tighter agreement can require more integration nodes for each focused overlap.",
    "interference_wavelength_tol_nm": "Wider matching admits more pairs, up to max_interference_pairs per observation.",
    "max_paths": "One packet per active path, up to max_trace_steps total steps.",
    "max_trace_steps": "Each step intersects candidate surfaces with the path's rays.",
    "max_interactions_per_path": "One physical interaction per step at most, shared run limit max_trace_steps.",
    "max_interference_pairs": "Up to N pair calculations per plane for a budget of N.",
    "max_return_analysis_work": "One unit per cone test, 1000 per reflecting pair, plus solid-fold tests.",
    "pupil_ring_count": "9 + pupil_ring_count times pupil_points_per_ring rays per beam.",
    "pupil_points_per_ring": "9 + pupil_ring_count times pupil_points_per_ring rays per beam.",
    "max_scatter_origins": "One scatter sample sequence per admitted origin within the trace step limit.",
    "max_mesh_patches": "One intersection per candidate patch per ray.",
    "max_lower_boxes": "Four children per refined cell, each charged for its stretches against max_path_boxes.",
    "max_region_boxes": "One test per cell and longitudinal interval, shared with max_path_boxes.",
    "max_path_boxes": "At most N cell and interval tests per traced path for a budget of N.",
    "max_deeper_passes": "Up to N additional probe traces, each with its own path and step limits.",
}


_R, _L, _W, _A = (SettingDirection.RAISE_ACCEPTS_MORE, SettingDirection.LOWER_ACCEPTS_MORE, SettingDirection.WORK_LIMIT,
                  SettingDirection.ACCURACY_COST)

#: ``name -> (unit, direction, meaning)`` of every Project-settable ``NumericalConfig`` field, budgets first.
_TABLE: dict[str, tuple[str, SettingDirection, str]] = {
    # ---- compute_budget -------------------------------------------------------------------------------------------
    "max_interactions_per_path": ("1", _W, "physical surface interactions one beam path may meet before it stops"),
    "max_paths": ("1", _W, "beam paths one run traces, the strongest first"),
    "max_trace_steps": ("1", _W, "chief-ray steps over all paths of one run"),
    "max_interference_pairs": ("1", _W, "beam pairs analysed per observation plane"),
    "max_return_analysis_work": ("1", _W, "work units of the return-light analysis over the whole run"),
    "pupil_ring_count": ("1", _A, "equal-power rings of pupil rays per Gaussian beam"),
    "pupil_points_per_ring": ("1", _A, "points on each pupil ring"),
    "max_scatter_origins": ("1", _W, "scattering origins whose scattered light is traced as rays, the strongest first"),
    "max_mesh_patches": ("1", _W, "traced planar patches one faceted surface may have"),
    "max_lower_boxes": ("1", _W, "boxes across the whole leg for one refinement of a possible surface crossing"),
    "max_region_boxes": ("1", _W, "boxes examined in a sag surface region before using a coarser bound"),
    "max_path_boxes": ("1", _W, "boxes examined over all surface crossing bounds on one beam path"),
    "max_deeper_passes": ("1", _W, "extra probe passes to decide a power rating limited by faint light"),
    "max_emitter_samples": ("1", _W, "sampled rays per emitter spectral line"),
    "max_density_lines": ("1", _W, "quadrature lines per continuous spectrum"),
    "max_density_rows": ("1", _W, "input rows per tabulated spectral density"),
    "max_source_grid_samples": ("1", _W, "points per axis of a sampled intensity or field grid"),
    "max_speckle_grid_samples": ("1", _W, "points per axis of a generated speckle field"),
    "max_speckle_realizations": ("1", _W, "realizations per speckle source"),
    "max_scatter_samples": ("1", _W, "sampled rays per surface scatter event"),
    "max_lens_live_rays": ("1", _W, "live rays after one step of a lens return batch"),
    "max_fold_cones": ("1", _W, "direction cones per plane-faced solid"),
    "max_fold_widenings": ("1", _W, "cone widenings per plane-faced solid"),
    "max_fold_levels": ("1", _W, "refinement levels per fold aperture pair"),
    "max_fold_child_pairs": ("1", _W, "child cell pairs per refinement of a fold step"),
    "max_fold_rounds": ("1", _W, "rounds per cone closure or closed-walk iteration"),
    "max_shg_panels_1d": ("1", _W, "panels per one-dimensional second-harmonic overlap integral"),
    "max_shg_panels_2d": ("1", _W, "panels per axis of a second-harmonic overlap integral with walk-off"),
    "max_spot_pixels": ("1", _W, "pixel sampling target for fitting a modulator phase ramp"),
    "max_coherence_intervals": ("1", _W, "Simpson intervals for spectral coherence of a beam pair"),
    "max_gradient_points": ("1", _W, "samples along a gradient-index ray for crossing checks"),
    "max_axial_panels": ("1", _W, "panels in an axial gradient-index path integral"),
    "max_combined_panels": ("1", _W, "panels in a combined radial and axial gradient-index path integral"),
    "max_gradient_segments": ("1", _W, "line segments representing one gradient-index chief-ray leg"),
    "max_probe_paths": ("1", _W, "paths per probe pass without a power rating or bound-dependent target"),
    "max_probe_steps": ("1", _W, "steps per probe pass without a power rating or bound-dependent target"),
    # ---- numerical_settings ---------------------------------------------------------------------------------------
    "power_epsilon_W": ("W", _L, "absolute power at or below which a path ends"),
    "negligible_power_fraction": ("1", _R, "share of a source line's power below which light is not followed, probed or listed"),
    "gaussian_warn_divergence_rad": ("rad", _R, "far-field half angle above which a Gaussian state warns"),
    "gaussian_scope_divergence_rad": ("rad", _R, "far-field half angle above which the paraxial Gaussian model is out of scope"),
    "gaussian_max_w_over_radius": ("1", _R, "beam radius over surface radius of curvature above which Gaussian transfer is out of scope"),
    "gaussian_max_aoi_deg": ("deg", _R, "angle of incidence above which Gaussian transfer on a tilted surface is out of scope"),
    "gaussian_max_ray_spread_ratio": ("1", _R, "pupil-ray spread over the Gaussian envelope's above which a beam is aberration dominated"),
    "gaussian_clip_warn_fraction": ("1", _R, "share of a Gaussian beam's power cut by an aperture above which the cut warns"),
    "gaussian_clip_scope_fraction": ("1", _R, "share of a Gaussian beam's power cut by an aperture above which its Gaussian state is out of scope"),
    "aperture_quad_sector_nodes": ("1", _A, "quadrature nodes per sector of the off-axis aperture truncation integral"),
    "capture_min_power_fraction": ("1", _L, "detected over available power below which a beam counts as lost"),
    "interference_min_crossing_deg": ("deg", _L, "crossing angle below which two beams have no defined fringe period"),
    "interference_wavelength_tol_nm": ("nm", _R, "wavelength difference within which two arrivals interfere"),
    "interference_min_overlap": ("1", _L, "spatial overlap ratio below which two beams count as not overlapping"),
    "nonlinear_depletion_rel_tol": ("1", _R, "overstatement of harmonic power by the undepleted pump above which conversion is out of scope"),
    "nonlinear_focusing_rel_tol": ("1", _R, "difference of near-field and focused conversion above which the near-field result is out of scope"),
    "nonlinear_quadrature_rel_tol": ("1", _A, "relative agreement at which the focused-conversion overlap integral stops refining"),
    "nonlinear_harmonic_gaussian_rel_tol": ("1", _R, "walk-off growth of the harmonic's width above which it has no Gaussian state"),
    "nonlinear_beam_quality_tol": ("1", _R, "excess of the fundamental's M^2 over 1 above which conversion is out of scope"),
    "nonlinear_linewidth_rel_tol": ("1", _R, "line-averaged against line-centre phase matching difference above which conversion is out of scope"),
    "rating_wavelength_tol_rel": ("1", _R, "relative window around a rating's test wavelength that counts as matched"),
    "rating_pulse_duration_tol_rel": ("1", _R, "relative window around a rating's test pulse duration that counts as matched"),
    "rating_repetition_rate_tol_rel": ("1", _R, "relative window around a rating's test repetition rate that counts as matched"),
    "rating_beam_diameter_tol_rel": ("1", _R, "relative window around a rating's test beam diameter that counts as matched"),
    "rating_polarization_fraction_tol": ("1", _R, "share of a beam's power outside a rating's polarization that still matches"),
    "rating_unlocated_light_share": ("1", _R, "share of a surface's light that unlocated light may carry for a rating condition to be verified"),
    "design_point_wavelength_rel": ("1", _R, "relative distance from a single design wavelength within which published values are used"),
    "design_point_retarder_wavelength_rel": ("1", _R, "relative distance from a multi-order retarder design wavelength within which published values are used"),
    "design_point_angle_metallic_reflector_deg": ("deg", _R, "distance from a metallic reflector's single design angle within which its values are used"),
    "design_point_angle_dielectric_high_reflector_deg": ("deg", _R, "distance from a dielectric high reflector's single design angle within which its values are used"),
    "design_point_angle_anti_reflection_deg": ("deg", _R, "distance from an anti-reflection coating's single design angle within which its values are used"),
    "design_point_angle_beamsplitter_deg": ("deg", _R, "distance from a beamsplitter coating's single design angle within which its values are used"),
    "design_point_interference_shift_fraction": ("1", _R, "share of an interference filter's narrowest band width its angle shift may reach"),
    "design_point_interference_angle_max_deg": ("deg", _R, "largest single-design-angle tolerance of an interference filter"),
}


def _home(name: str) -> SettingHome:
    return SettingHome.COMPUTE_BUDGET if name in BUDGET_RANGES else SettingHome.NUMERICAL_SETTINGS


#: Every caller setting, budgets first, then ``numerical_settings`` in contract order.
SETTINGS: dict[str, Setting] = {
    name: Setting(name=name, home=_home(name),
                  path=f"compute_budget.{name}" if name in BUDGET_RANGES else SETTING_PATHS[name],
                  unit=_TABLE[name][0], direction=_TABLE[name][1], meaning=_TABLE[name][2])
    for name in (*BUDGET_RANGES, *SETTING_NAMES)
}

#: ``NumericalConfig`` fields a Project never sets, with the reason.
NOT_SETTABLE: dict[str, str] = {
    "config_version": "the version of the defaults set, not a setting",
    "laboratory_reach_mm": "a declared numerical choice of the run, fixed and recorded with it",
    "hash_float_sig_digits": "the result-hash quantization: identity, not physics",
    "hash_float_abs_floor": "the result-hash quantization: identity, not physics",
    "cross_runtime_rel_tol": "the cross-runtime comparison tolerance: identity, not physics",
    "cross_runtime_abs_tol": "the cross-runtime comparison tolerance: identity, not physics",
    "first_order_unitless_resolution": "a reported resolution, chosen so a result is identical on every runtime",
    "first_order_b_resolution_mm": "a reported resolution, chosen so a result is identical on every runtime",
    "first_order_c_resolution_per_mm": "a reported resolution, chosen so a result is identical on every runtime",
    "power_ledger_fraction_resolution": "a reported resolution, chosen so a result is identical on every runtime",
}


def setting(name: str) -> Setting:
    """The registry entry of ``name`` (``KeyError`` for a name a Project cannot set)."""

    return SETTINGS[name]


def named_settings(document: Any) -> set[str]:
    """Every setting name a result document (a model or its JSON) carries: the ``setting`` of each ``Omitted`` and
    ``ValidityCheck`` anywhere in it."""

    if hasattr(document, "model_dump"):
        document = document.model_dump(mode="json")
    found: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            name = node.get("setting")
            if isinstance(name, str) and ("part" in node or "parameter" in node):
                found.add(name)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(document)
    return found


def unrecorded_settings(result: Any) -> tuple[str, ...]:
    """The setting names a ``ValidationResult`` (or its JSON) carries that are not keys of its run-level settings record,
    ``manifest.numerical_tolerances`` (sorted; empty when the recording rule holds). A result without a manifest records
    nothing, so every name it carries is unrecorded."""

    document = result.model_dump(mode="json") if hasattr(result, "model_dump") else result
    recorded = set(((document.get("manifest") or {}).get("numerical_tolerances") or {}))
    return tuple(sorted(named_settings(document) - recorded))


__all__ = ["NOT_SETTABLE", "SETTINGS", "Setting", "SettingDirection", "SettingHome", "named_settings", "setting",
           "unrecorded_settings"]
