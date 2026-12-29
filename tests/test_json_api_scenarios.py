"""Scientific outcomes, saved runs and measurements through the local JSON API."""
from __future__ import annotations

import json
import math
from functools import cache

import pytest

from os_optics.local import json_api

from catalog_store_helpers import REAL_CATALOG
from json_api_projects import json_api_cases

# (the extended emitter: no sampled ray is counted on the focal plane, a sampled zero; its beam-metric targets describe
# one beam, which an extended emitter's independent rays are not: out of model scope, undecided)
EXPECTED = {"reference": "UNKNOWN", "extended_emitter": "OUT_OF_MODEL_SCOPE",
            # a Project with configurations
            "zoom_configurations": "CONFIGURATIONS",
            # stated DOF limits (a drift UNMET) beside an out-of-scope metric target
            "retained_dof_limits": "FAIL",
            # four independent lasers on one plane: their pairs counted, the named pair's visibility 0
            "independent_sources": "PASS",
            "lens_shift_fail": "FAIL", "band_oos": "OUT_OF_MODEL_SCOPE", "refused_role": "REFUSED",
            "rotated_beam_y": "UNKNOWN", "folded": "UNKNOWN", "beam_expander": "UNKNOWN", "relay_4f": "UNKNOWN", "folded_expander": "UNKNOWN",
            "dichroic_routing": "PASS", "polarization": "PASS", "two_color_dichroic": "PASS", "dichroic_combiner": "PASS",
            # the interferometer's arms cross the catalog splitter's and fold mirrors' coatings, whose group delay the
            # catalog does not state: its visibility and coherence margin have no value, and its targets are those
            # it decides (fringe period, intensity balance, polarization overlap, coherence length)
            "two_beam_interference": "UNKNOWN",
            "interference_coherence_undeclared": "UNKNOWN", "partial_interception": "OUT_OF_MODEL_SCOPE",
            "aberration_dominated": "OUT_OF_MODEL_SCOPE", "edge_exit": "UNKNOWN", "edge_exit_untraced": "OUT_OF_MODEL_SCOPE",
            # Observation evidence now follows omitted light independently of optional thresholds.
            # These multi-surface assemblies exhaust the auxiliary trace-step budget: recorded per phase, a notice
            "declared_copy": "UNKNOWN", "declared_objective": "PASS", "declared_compound_unit": "PASS",
            "declared_thin_lens_slit": "OUT_OF_MODEL_SCOPE", "declared_axicon": "OUT_OF_MODEL_SCOPE",
            "declared_tabulated_thin_lens": "PASS", "declared_attenuator_ratings": "PASS",
            # the cavity's reflected branches count their splits: stopped at max_interactions_per_path (UNKNOWN)
            "native_splitter_cavity": "UNKNOWN",
            # every field of the F/1.2 objective arrives (the stop's severe truncation keeps the aggregate out of
            # scope); the monitor near the fold reads an interval and its minimum is not decided
            "geometric_power_basis": "OUT_OF_MODEL_SCOPE", "taken_before_fold": "UNKNOWN", "taken_after_fold": "UNKNOWN",
            # rays that do not follow a small beam's diffraction: the stop's power withheld; a small detector area
            # detects its pupil samples' share (the stop's severe truncation keeps both aggregates out of scope)
            "geometric_basis_withheld": "OUT_OF_MODEL_SCOPE", "geometric_area_share": "OUT_OF_MODEL_SCOPE",
            # fields whose chief rays fall beyond an opening go on (CLIPPED is a WARNING; the stop's severe
            # truncation keeps the aggregate out of scope)
            "promoted_reference": "OUT_OF_MODEL_SCOPE",
            # a singlet whose ghost paths we also read (run_results kind "ghosts")
            "ghost_singlet": "UNKNOWN",
            # reached only by a ghost of a ghost: not a known zero
            "double_ghost": "UNKNOWN",
            # a beam's tail on a detector whose acceptance cone rejects it is a known zero: its target is met and the
            # known-dark plane is PASS (its finding a notice); inside the cone it may arrive
            "tail_outside_acceptance": "PASS", "tail_inside_acceptance": "UNKNOWN",
            # elliptical source, angle-resolved coating with tabulated phases, banded waveplate and polarizer
            "coatings_phases_polarization": "PASS",
            # oblique exposures and a turned rotary attenuator; a rated window only untraced light reaches
            "rated_oblique_window_rotary_nd": "PASS", "rated_untraced_transmission": "UNKNOWN",
            # ratings stating a test beam (smaller, larger, between the readings) or a pulse count, none of them
            # pulses per tested site: not verified, not decided
            "rated_test_beam_and_pulse_count": "UNKNOWN",
            # a rated window only the light left out as negligible of a pulsed line reaches: within the value,
            # but the rating states no pulse count, so it is not verified
            "rated_left_out_light_only": "UNKNOWN",
            # three bare windows bounded by the alternating series of their reflections; the light left out
            # as negligible, of unknown size and state, leaves the rating's conditions not verified
            "rated_window_stack": "UNKNOWN",
            # per-site pulse counts of two trains and the rated-value readings: a single-pulse peak value and a
            # 50-on-1 value stated as the total over the 1/e^2 area (threshold twice it), both at most rated,
            # are exceeded by each pulse; the others are not verified
            "rated_pulse_counts_and_value_readings": "FAIL",
            # an elliptical source in that interferometer: overlap and phase difference of complex fields (its
            # coherent power UNKNOWN: the arms' degree of coherence is not known through the coatings)
            "coherent_elliptical_interference": "UNKNOWN",
            # PV-F1: oblique observation planes, the wedge prism, whole benches turned about an oblique axis
            "oblique_plane_free_beam": "PASS", "wedge_prism_two_lines": "UNKNOWN",
            "turned_rated_oblique_window_rotary_nd": "PASS", "turned_coatings_phases_polarization": "PASS",
            "turned_coherent_elliptical_interference": "UNKNOWN",
            # a line focus partly captured by a pinhole / slit (INCOMPLETE_ENVELOPE notices)
            "cylinder_line_focus": "UNKNOWN", "turned_cylinder_line_focus": "UNKNOWN",
            # a tabulated thin lens outside its table's wavelengths / beyond its field angle (the spot
            # behind it INDETERMINATE, a plane before it and one only a beam beside it reaches still decided)
            "faraday_isolator": "PASS", "faraday_outside_table": "OUT_OF_MODEL_SCOPE", "faraday_before_a_detector": "PASS",
            "grating_without_response": "UNKNOWN", "grating_with_response": "PASS", "grating_before_a_detector": "UNKNOWN",
            "tabulated_lens_outside_band": "OUT_OF_MODEL_SCOPE", "tabulated_lens_beyond_field_angle": "OUT_OF_MODEL_SCOPE",
            "tabulated_lens_beside_and_before": "OUT_OF_MODEL_SCOPE",
            # coatings with group-delay bounds: the visibility target is met over its whole range, the
            # coherence-factor minimum 0.9999 lies inside the degree of coherence's range (not decided)
            "interference_bounded_coatings": "UNKNOWN",
            # lossless test-only Project copies isolate coating-phase physics (open UNKNOWN; stated
            # dark fringe FAIL). Untouched public parts leave coherent power UNKNOWN from bulk loss.
            "michelson_open_phase": "UNKNOWN", "michelson_stated_phases": "FAIL", "michelson_public_unstated_bulk": "UNKNOWN",
            # Public parts' route geometry/delay stay available, but the unstated glass absorption withholds
            # their numeric power and hence the overall status.
            "michelson_partially_polarized_delays": "UNKNOWN",
            # a plane the tail or a ghost reaches is not decided on its bound; a plane through a hit point reads
            # the arrival, and says so. The test-only lossless copy retains its plane's power bound
            # while a refused coating use withholds surface exposure bounds.
            "tail_energy_flow": "UNKNOWN", "ghost_on_a_plane": "PASS", "coincident_normal_mirror": "PASS",
            "coincident_splitter": "WARNING", "coating_use_refused": "PASS",
            "triangle_stop": "PASS", "window_hole": "PASS", "lens_array": "PASS",
            # a dual-wavelength retarder turned by its rotation parameter, then a circular polarizer
            "polarization_families": "PASS",
            # (the scattered light the run does not trace: a notice, its bound at the planes)
            "scattering_plate": "PASS", "complex_transmission_sample": "OUT_OF_MODEL_SCOPE",
            # a Project-declared calcite displacer lit by a partially polarized continuous spectrum
            "crystal_displacer_continuous_spectrum": "PASS",
            # a catalog polarizing cube's internal folds bounded (the plane's bound reads them); the
            # cube's rating does not state the light's polarization: not verified, not decided
            "solid_fold_pbs_cube": "UNKNOWN",
            # a corner cube declared as a facet solid: its six faces traced as planes
            "facet_solid_corner_cube": "PASS",
            # a fluorescence sample excited by a chopped laser, read by a detector and a lock-in
            "weak_signal_chain": "PASS",
            # a sampled intensity map and a sampled field (its field propagation read too)
            "sampled_intensity_map": "PASS", "field_sampled_tilt": "PASS",
            # a d-tensor BBO doubler on a bench turned about an oblique axis: both targets met; the harmonic
            # walks off its Gaussian state (HARMONIC_BEAM_NOT_GAUSSIAN, its power known)
            "shg_d_tensor_turned": "OUT_OF_MODEL_SCOPE",
            # an axial gradient rod with spherical faces and a radial rod with a slanted face, turned
            "grin_axial_curved_turned": "PASS", "grin_slanted_face_turned": "PASS",
            # the same two turned about design Z (runtime-identical placement of the samples)
            "sampled_intensity_map_turned": "PASS", "field_sampled_tilt_turned": "PASS"}


@pytest.fixture(scope="module")
def projects():
    documents = json_api_cases()
    assert set(documents) == set(EXPECTED)
    return documents


@pytest.fixture
def run(projects, real_catalog_store, tmp_path):
    @cache
    def run_case(name):
        return json_api.run_project(projects[name], output_dir=str(tmp_path / name))

    return run_case


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_project_outcome_and_saved_run(name, run):
    reply = run(name)
    if EXPECTED[name] == "REFUSED":
        assert not reply["ok"] and reply["error"]["code"]
        return
    assert reply["ok"], reply.get("error")
    assert reply["verify"] == []
    if EXPECTED[name] == "CONFIGURATIONS":
        assert reply["configurations"]
        assert all(c["summary"]["runtime_kind"] == "PYTHON_LOCAL" for c in reply["configurations"])
        return
    assert reply["status"] == EXPECTED[name]
    summary, files = reply["summary"], reply["files"]
    assert summary["runtime_kind"] == "PYTHON_LOCAL"
    assert json.loads(files["local_validation.json"]) == reply["local_validation"] == summary["local_validation"]
    result = json.loads(files["simulation_result.json"])
    assert result["manifest"]["result_hash"] == summary["engine_result_hash"]
    if name in {"edge_exit", "edge_exit_untraced"}:
        _assert_window_edge(name, summary, result)
    if name in {"declared_objective", "declared_compound_unit"}:
        execution = summary["local_validation"]["simulation"]["outcome"]["execution"]
        assert execution["outcome"] == "COMPLETED"
        assert execution["budgets"]["exhausted_by_phase"] == {"untraced_light": ["max_trace_steps"]}
    if name.startswith("field_"):
        assert json_api.run_results(files, {"kind": "field", "monitor": "P"})["ok"]


def _assert_window_edge(name: str, summary: dict, result: dict):
    """An opaque wall stops the beam. An untraced exit leaves an arrival in the wrong medium."""
    (path,) = result["paths"]
    (plane,) = result["observations"]
    issues = {i["code"]: i for i in result["issues"]}
    assert "BULK_LOSS_NOT_ESTABLISHED" in issues and plane["total_power_W"] is None
    if name == "edge_exit":
        assert (path["termination"], path["termination_surface_id"]) == ("CLIPPED", "W/S2")
        assert issues["CLIPPED"]["numerical_context"]["contact"] == "side_wall"
        assert not plane["arrivals"] and "MEDIUM_MISMATCH" not in issues
        assert summary["model_scope_issues"] == []
    else:
        assert path["termination"] == "ESCAPED" and "CLIPPED" not in issues
        assert len(plane["arrivals"]) == 1 and "MEDIUM_MISMATCH" in issues
        (edge,) = summary["model_scope_issues"]
        assert (edge["instance_id"], edge["surface_id"], edge["code"]) == ("W", "S1", "RAY_LEFT_ELEMENT_THROUGH_EDGE")
        assert edge["affected_observation_ids"] == [plane["observation_id"]]


def test_ghost_singlet_queries_and_through_focus_paths(run):
    files = run("ghost_singlet")["files"]
    assert json_api.run_results(files, {"kind": "ghosts", "monitor": "image"})["ok"]
    readings = json_api.run_results(files, {"kind": "readings", "readings": [
        {"reading_id": "power", "metric": "power_W", "observation_id": "image", "source_id": "SRC"},
        {"reading_id": "radius", "metric": "beam_radius_mm", "observation_id": "image"},
        {"reading_id": "stranger", "metric": "power_W", "observation_id": "image", "source_id": "NOPE"}]})
    assert [r["quantity"]["state"] if "quantity" in r else r["refusal"]["code"] for r in readings["result"]] == [
        "BOUNDED", "KNOWN", "UNKNOWN_SOURCE_REFERENCE"]
    focus = json_api.run_results(files, {"kind": "through_focus_imaging", "monitor": "image", "request": {
        "focus_offsets_mm": [-0.05, 0.05, -40.0], "imaging": {"launch_grid": 24, "psf_samples": 24, "frequencies_cyc_per_mm": [0, 20]}}})
    assert [p["execution"]["path"] for p in focus["result"]["positions"]] == ["SHARED", "SHARED", "RETRACED"]


def test_out_of_band_tabulated_lens_targets_stay_undecided(run):
    expected = {"tabulated_lens_outside_band": {"spot": ("INDETERMINATE", ["MODEL_WAVELENGTH_OUTSIDE_BAND"])},
                "tabulated_lens_beyond_field_angle": {"spot": ("INDETERMINATE", ["MODEL_FIELD_ANGLE_EXCEEDED"])},
                "tabulated_lens_beside_and_before": {"spot": ("INDETERMINATE", ["MODEL_WAVELENGTH_OUTSIDE_BAND"]),
                                                     "before": ("MET", []), "beside": ("MET", [])}}
    for name, targets in expected.items():
        rows = {t["target_id"]: t for t in run(name)["summary"]["targets"]}
        assert {k: (rows[k]["assessment"], rows[k]["applicability_issue_codes"]) for k in targets} == targets, name
        assert all(rows[k]["status"] == "PASS" for k in targets), name


def test_faraday_isolator_against_hand_derivation(run, projects):
    from test_faraday_rotator import POWER_W, TF, _hand_ports

    lines = {line["source_id"]: line for line in json_api.run_results(run("faraday_isolator")["files"], {"kind": "power_budget"})["result"]["lines"]}
    forward, reverse = _hand_ports(45.0, TF)
    assert lines["FWD"]["observed_W"]["OUT"] == pytest.approx(POWER_W * forward, rel=1e-12)
    assert lines["REV"]["observed_W"]["IN"] == pytest.approx(POWER_W * reverse, rel=1e-12)
    assert {p["code"] for p in json_api.linear_optical_network(projects["faraday_before_a_detector"])["error"]["problems"]} == {"PHASE_UNDEFINED_FARADAY_ROTATOR"}
    outside = run("faraday_outside_table")
    assert outside["status"] == "OUT_OF_MODEL_SCOPE"
    (target,) = outside["summary"]["targets"]
    assert target["value"] == pytest.approx(0.00094) and target["assessment"] == "INDETERMINATE", target
    assert "MODEL_WAVELENGTH_OUTSIDE_BAND" in target["applicability_issue_codes"]
    basis = target["value_basis"]["value"]
    assert basis["kind"] == "ESTIMATE" and target["status"] == "OUT_OF_MODEL_SCOPE"
    (held,) = basis["assumed"]
    assert (held["input"], held["value"], held["unit"]) == ("HELD_AT_NEAREST_STATED_POINT", 1090.0, "nm")


def test_grating_against_hand_derivation(run, projects):
    from test_diffraction_grating import POWER_W, theta_m

    unknown = run("grating_without_response")
    assert unknown["status"] == "UNKNOWN"
    (screen,) = unknown["summary"]["observations"]
    assert screen["quantity_state"] == "UNKNOWN" and all(a["power_W"] is None for a in screen["arrivals"])
    assert len(screen["arrivals"]) == 5
    positions = sorted(a["position_mm"][1] for a in screen["arrivals"])
    expected = sorted(120.0 * math.tan(math.radians(theta_m(0.0, m, 550.0, 300.0))) for m in (-2, -1, 0, 1, 2))
    assert positions == pytest.approx(expected, abs=1e-6)  # (the summary's positions are quantized to the hash's digits)
    (line,) = json_api.run_results(unknown["files"], {"kind": "power_budget"})["result"]["lines"]
    assert line["sinks"] == {"UNMODELLED_RESPONSE": pytest.approx(POWER_W, rel=1e-12)}
    (stated,) = run("grating_with_response")["summary"]["observations"]
    assert sorted(a["power_W"] for a in stated["arrivals"]) == pytest.approx(sorted(POWER_W * v for v in (0.15, 0.2, 0.45)), rel=1e-9)
    assert {p["code"] for p in json_api.linear_optical_network(projects["grating_before_a_detector"])["error"]["problems"]} == {"PHASE_UNDEFINED_GRATING"}


def test_plane_states_coincident_arrivals_and_withheld_bounds(run):
    """Independent integration gives a tail flux of 2.71e-7 W (see test_tail_dark_planes_and_surface_coincidence)."""
    def summary(name: str) -> dict:
        return run(name)["summary"]

    # (a plane only followed light reaches: BOUNDED from 0 with no value; a maximum at or above the bound is met on it, one
    # below it is not decided)
    for name, target, assessment in (("tail_energy_flow", "side", "INDETERMINATE"), ("ghost_on_a_plane", "ghost", "MET")):
        (row,) = summary(name)["observations"]
        assert row["quantity_state"] == "BOUNDED" and row["total_power_W"] is None and row["untraced_power_W"] > 0.0
        assert row["power_lower_bound_W"] == 0.0 and row["power_upper_bound_W"] is not None and row["status"] == "PASS"
        (outcome,) = summary(name)["targets"]
        assert (outcome["target_id"], outcome["assessment"], outcome["value"]) == (target, assessment, None)
    (row,) = summary("ghost_on_a_plane")["observations"]
    assert row["power_upper_bound_W"] <= 1e-3
    imaging = json_api.run_results(run("ghost_on_a_plane")["files"], {"kind": "imaging", "monitor": "T",
                                    "request": {"wavelengths_nm": [780.0, 779.0]}})["result"]
    assert not imaging["quantities"]
    (outside,) = imaging["arrays"]["omitted_fields"]
    assert (outside["reason"], outside["line_id"]) == ("OUTSIDE_ACTIVE_AREA", "SRC#0")
    (unmatched,) = imaging["arrays"]["unmatched_wavelengths"]
    assert (unmatched["reason"], unmatched["wavelength_nm"], unmatched["nearest_wavelength_nm"]) == ("WAVELENGTH_NOT_MATCHED", 779.0, 780.0)
    (row,) = summary("tail_energy_flow")["observations"]
    assert 2.71e-7 <= row["power_upper_bound_W"] <= 2.76e-7

    (row,) = summary("coating_use_refused")["observations"]
    assert row["quantity_state"] == "BOUNDED" and row["power_upper_bound_W"] is not None  # a refusal leaves a plane's bound on the record's value
    (row,) = summary("coincident_normal_mirror")["observations"]
    assert [(a["crossing_index"], a["surface_coincidence"]["surface_id"], a["surface_coincidence"]["role"]) for a in row["arrivals"]] == [
        (0, "M/S1", "ARRIVING"), (1, "M/S1", "RETURNING")]
    assert "SURFACE_COINCIDENT_ARRIVAL" in summary("coincident_normal_mirror")["targets"][0]["issue_codes"]
    (row,) = summary("coincident_splitter")["observations"]
    (arrival,) = row["arrivals"]
    assert arrival["power_W"] == pytest.approx(1e-3) and arrival["surface_coincidence"]["role"] == "ARRIVING"
    assert arrival["surface_coincidence"]["surface_event"] == "REFLECTIVE"  # (a splitter: the chief ray leaves on the side it came from)
    assert arrival["surface_coincidence"]["crossing_power_upper_bound_W"] == pytest.approx(0.5e-3, rel=1e-3)  # half the beam at 45 deg

    refused = [i for i in summary("coating_use_refused")["issues"] if i["code"] == "EXPOSURE_BOUND_WITHHELD"
               and i["numerical_context"]["cause"] == "COATING_USE_REFUSED"]
    assert {i["location"] for i in refused} == {"surface:L1/S1", "surface:L1/S2", "surface:L2/S1", "surface:L2/S2"}
    assert {i["status"] for i in refused} == {"NOT_APPLICABLE"}


def test_open_phase_range_and_stated_phase_value(run):
    from michelson_helpers import expected

    want = expected(json.loads(REAL_CATALOG.read_text(encoding="utf-8")))

    def parts(name: str) -> tuple[dict, dict, dict]:
        (row,) = run(name)["summary"]["observations"]
        document = json.loads(run(name)["files"]["simulation_result.json"])
        (pair,) = document["interference"]
        return row, row["superpositions"][0], pair

    public = run("michelson_public_unstated_bulk")
    (public_row,) = public["summary"]["observations"]
    public_result = json.loads(public["files"]["simulation_result.json"])
    assert public["status"] == "UNKNOWN" and public_row["quantity_state"] == "UNKNOWN"
    assert public_row["total_power_W"] is None and public_row.get("superpositions", []) == []
    assert public_result["interference"] == []
    assert "BULK_LOSS_NOT_ESTABLISHED" in {i["code"] for i in public["summary"]["issues"]}
    assert len(public_row["arrivals"]) == 2
    public_bounds = sorted(a["power_upper_bound_W"] for a in public_row["arrivals"])
    assert public_bounds == pytest.approx(sorted((want.power_t_W, want.power_r_W)), rel=1e-9)

    row, superposition, pair = parts("michelson_open_phase")
    assert row["total_power_W"] == pytest.approx(want.sum_W, rel=1e-9)
    # (the coherent sum at the trace's default interface phases: an estimate whose entry names the passes that state no
    # phase, inside the range over every phase)
    assert "PHASE_UNDEFINED" not in superposition["issue_codes"] and superposition.get("phase_statement") is None
    assert superposition["total_power_W"] == pytest.approx(pair["combined_power_collinear_W"], rel=1e-8, abs=1e-12)
    assert superposition["total_power_min_W"] <= superposition["total_power_W"] <= superposition["total_power_max_W"]
    entry = superposition["value_basis"]["total_power_W"]
    assert entry["kind"] == "ESTIMATE"
    assert {a["input"]: a.get("at") for a in entry["assumed"]}["UNSTATED_PHASE_AS_INTERFACE"] == sorted(want.open_passes)
    assert superposition["total_power_min_W"] == pytest.approx(want.sum_W - want.largest_cross_term_W, abs=1e-10)
    assert superposition["total_power_max_W"] == pytest.approx(want.sum_W + want.largest_cross_term_W, rel=1e-8)
    assert pair["combined_power_collinear_min_W"] == pytest.approx(want.sum_W - want.largest_cross_term_W, abs=1e-10)
    assert pair["combined_power_collinear_max_W"] == pytest.approx(want.sum_W + want.largest_cross_term_W, rel=1e-8)
    assert pair.get("phase_statement") is None and pair["value_basis"]["combined_power_collinear_W"]["kind"] == "ESTIMATE"

    row, superposition, pair = parts("michelson_stated_phases")
    assert row["total_power_W"] == pytest.approx(want.sum_W, rel=1e-9)
    assert pair["combined_power_collinear_W"] < 2e-3 * want.sum_W and "phase_statement" not in pair
    assert superposition["total_power_W"] == pytest.approx(pair["combined_power_collinear_W"], rel=1e-5) and "phase_statement" not in superposition


def _left_fold(iterable, /, start=0):
    total = start
    for value in iterable:
        total = total + value
    return total


def _correctly_rounded(iterable, /, start=0):
    values = list(iterable)
    return math.fsum(values) if start == 0 and values and all(isinstance(v, float) for v in values) else _left_fold(values, start)


@pytest.mark.parametrize("name", ["declared_objective", "turned_coatings_phases_polarization"])
def test_run_files_do_not_depend_on_how_the_interpreter_sums_floats(name, projects, real_catalog_store, monkeypatch, tmp_path):
    """A left fold (Python 3.11) and compensated summation (3.12+) must yield identical run files."""
    import builtins

    document = projects[name]
    files = {}
    for label, implementation in (("left_fold", _left_fold), ("correctly_rounded", _correctly_rounded)):
        with monkeypatch.context() as patch:
            patch.setattr(builtins, "sum", implementation)
            files[label] = json_api.run_project(document, output_dir=str(tmp_path / label))["files"]
    assert files["left_fold"] == files["correctly_rounded"]
