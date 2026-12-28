"""Every code listed in ``os_optics.errors.issue_facts.ISSUE_FACTS`` carries its facts as context keys: a scene produces an
issue of the code and each key equals the value computed here without Engine code. A headless client reads these
structured keys rather than parsing human-readable sentences."""

from __future__ import annotations

import json
import math
import re

import pytest

from os_optics import builders as B
from os_optics import validate
from os_optics.cli import main as cli
from os_optics.config import NumericalConfig
from os_optics.contracts import ProjectSnapshot
from os_optics.errors import ErrorCode
from os_optics.errors.issue_facts import ISSUE_FACTS, issue_fact_keys
from os_optics.local import apply_project_ops, example_project_of_kind, run_optical_project
from os_optics.optics.attenuation import ND_FOOTPRINT_OD_TOLERANCE

from helpers import run
from test_exposure_bounds import _gradient_nd_document

CFG = NumericalConfig()
UNIT_SUFFIXES = ("_deg", "_rad", "_mm", "_W", "_nm")


def _issues(result, code: ErrorCode) -> list:
    found = [issue for issue in result.issues if issue.code is code]
    assert found, f"the scene produced no {code.value}"
    return found


def _laser_to_plane(*parts) -> ProjectSnapshot:
    return ProjectSnapshot(
        components=(B.laser("L", wavelength_nm=532.0, waist_radius_mm=1.0, position=(0, 0, 20), direction=(1, 0, 0)), *parts),
        observations=(B.observation_plane("d", position=(100, 0, 20), normal=(1, 0, 0), radius_mm=50.0),),
    )


def test_every_listed_key_is_named_with_its_unit():
    for code, facts in ISSUE_FACTS.items():
        keys = [fact.key for fact in facts]
        assert len(set(keys)) == len(keys), code
        for fact in facts:
            assert re.fullmatch(r"[a-z][a-z0-9_]*(_W)?", fact.key), fact.key
            assert fact.meaning, fact.key
            if fact.unit is None:
                assert not fact.key.endswith(UNIT_SUFFIXES), fact.key
            else:
                assert fact.key.endswith(f"_{fact.unit}"), fact.key
    assert issue_fact_keys(ErrorCode.TARGET_NOT_MET) == ("comparison_end", "compared_value")


@pytest.mark.parametrize(("waist_mm", "code", "setting"), [
    (0.0003, ErrorCode.GAUSSIAN_HIGH_NA, "gaussian_scope_divergence_rad"),
    (0.0007, ErrorCode.GAUSSIAN_NEAR_HIGH_NA, "gaussian_warn_divergence_rad"),
])
def test_divergence_states_the_far_field_half_angle_and_active_limit(waist_mm, code, setting):
    source = B.laser("S", wavelength_nm=405, waist_radius_mm=waist_mm, position=(0, 0, 20), direction=(1, 0, 0))
    result = run(_laser_to_plane().model_copy(update={"components": (source,)}))
    issue = _issues(result, code)[0]
    assert issue.location == "source:S"
    assert set(issue_fact_keys(code)) <= set(issue.numerical_context)
    assert issue.numerical_context["far_field_half_angle_rad"] == pytest.approx(405e-6 / (math.pi * waist_mm))
    assert issue.numerical_context[setting] == getattr(CFG, setting)


def test_request_and_scene_fact_keys():
    # The scenes in test_control, test_aperture_shapes and test_robustness check the field values.
    assert issue_fact_keys(ErrorCode.ZERO_LENGTH_VECTOR) == ("vector_name",)
    assert issue_fact_keys(ErrorCode.DEGENERATE_SURFACE) == ("reason",)
    assert issue_fact_keys(ErrorCode.DUPLICATE_ID) == ("duplicate_ids",)
    assert issue_fact_keys(ErrorCode.UNKNOWN_REFERENCE) == ("reference_kind", "reference")
    for code in (ErrorCode.NON_UNIT_VECTOR, ErrorCode.NON_UNIT_QUATERNION):
        assert ISSUE_FACTS[code] == ()  # normalized on input, no finding


def test_contract_errors_expose_the_number_and_kind_of_input_failures():
    from os_optics.validation.pipeline import validate_json

    (issue,) = json.loads(validate_json('{"project": {"extra_a": 1, "extra_b": 2}}'))["issues"]
    assert issue["code"] == ErrorCode.INVALID_INPUT
    assert issue_fact_keys(ErrorCode.INVALID_INPUT) == ("reason",)
    ctx = issue["numerical_context"]
    assert ctx["reason"] == "REQUEST_CONTRACT"
    assert ctx["error_count"] == len(ctx["errors"]) == 2


def test_strong_surface_states_the_radii_and_ratio_at_the_mirror():
    mirror = B.spherical_mirror("M", position=(50, 0, 20), normal=(-1, 0, 0), radius_of_curvature_mm=4, clear_radius_mm=3)
    code = ErrorCode.GAUSSIAN_SURFACE_TOO_STRONG
    issue = _issues(run(_laser_to_plane(mirror)), code)[0]
    assert issue.location == "surface:M/face"
    ctx = issue.numerical_context
    assert set(issue_fact_keys(code)) <= set(ctx)
    radius = math.sqrt(1.0 + (50.0 * 532e-6 / math.pi)**2)
    assert ctx["beam_radius_mm"] == pytest.approx(radius)
    assert ctx["focusing_length_mm"] == 4.0
    assert ctx["beam_radius_over_surface_radius"] == pytest.approx(radius / 4.0)
    assert ctx["gaussian_max_w_over_radius"] == CFG.gaussian_max_w_over_radius


def test_large_aoi_distinguishes_the_incidence_limit_from_a_grazing_exit():
    a = math.radians(65.0)
    mirror = B.spherical_mirror("M", position=(50, 0, 20), normal=(-math.cos(a), math.sin(a), 0),
                                radius_of_curvature_mm=300, clear_radius_mm=10)
    code = ErrorCode.GAUSSIAN_LARGE_AOI
    issue = _issues(run(_laser_to_plane(mirror)), code)[0]
    assert issue.location == "surface:M/face"
    ctx = issue.numerical_context
    assert set(issue_fact_keys(code)) <= set(ctx)
    assert ctx["gaussian_check"] == "INCIDENCE"
    assert ctx["aoi_deg"] == pytest.approx(65.0)
    assert ctx["gaussian_max_aoi_deg"] == CFG.gaussian_max_aoi_deg
    assert ctx["transfer_determinant"] is ctx["determinant_tolerance"] is None


@pytest.mark.parametrize(("radius_mm", "code"), [(1.6, ErrorCode.GAUSSIAN_TRUNCATION), (0.6, ErrorCode.GAUSSIAN_SEVERE_TRUNCATION)])
def test_a_truncating_stop_states_the_share_it_takes(radius_mm: float, code: ErrorCode):
    """A 1 mm (1/e^2) beam 10 mm from its waist (Rayleigh range 5.9 m) through a circular stop of radius r loses
    exp(-2 r^2 / w^2): 6.0e-3 at 1.6 mm (above the warning fraction), 0.49 at 0.6 mm (above the scope fraction)."""
    stop = B.aperture_stop("A", position=(10, 0, 20), axis=(1, 0, 0), radius_mm=radius_mm)
    (issue,) = _issues(run(_laser_to_plane(stop)), code)
    assert issue.location.startswith("surface:A")
    assert set(issue_fact_keys(code)) <= set(issue.numerical_context)
    assert issue.numerical_context["loss_fraction"] == pytest.approx(math.exp(-2.0 * radius_mm**2), rel=1e-4)


@pytest.mark.parametrize("kind", ["polarizer", "waveplate"])
def test_an_oblique_polarizing_element_states_the_angle_and_the_limit(kind: str):
    """The element's axis is turned 10 deg beyond the warning angle in the plane of the beam: the angle of incidence is that
    turn (geometry), the limit the configuration's ``retarder_warn_aoi_deg``."""
    turn = CFG.retarder_warn_aoi_deg + 10.0
    a = math.radians(turn)
    axis = (math.cos(a), math.sin(a), 0)
    part = (B.polarizer("E", position=(30, 0, 20), axis=axis, angle_deg=0.0) if kind == "polarizer" else
            B.waveplate("E", position=(30, 0, 20), axis=axis, fast_axis_angle_deg=0.0, retardance_rad=math.pi, design_wavelength_nm=532.0))
    issues = _issues(run(_laser_to_plane(part)), ErrorCode.RETARDER_OBLIQUE_INCIDENCE)
    for issue in issues:
        assert issue.location.startswith("surface:E")
        assert set(issue_fact_keys(ErrorCode.RETARDER_OBLIQUE_INCIDENCE)) <= set(issue.numerical_context)
        assert issue.numerical_context["aoi_deg"] == pytest.approx(turn, abs=1e-9)
        assert issue.numerical_context["warn_deg"] == CFG.retarder_warn_aoi_deg


def test_an_attenuator_whose_density_varies_across_the_beam_states_the_densities():
    """OD 0 -> 4 over x -2..2 mm (1 OD per mm) at the centre of a beam of 1/e^2 radius 1.5 mm (waist 120 mm before it, Rayleigh
    range several metres): the footprint spans OD 2 -/+ 1.5, a variation of 3 (2 w x the slope)."""
    (issue,) = _issues(run_optical_project(_gradient_nd_document(with_axicon=False)).result, ErrorCode.ND_DENSITY_VARIES_ACROSS_BEAM)
    assert issue.location == "surface:ND/attenuator"
    ctx = issue.numerical_context
    assert set(issue_fact_keys(ErrorCode.ND_DENSITY_VARIES_ACROSS_BEAM)) <= set(ctx)
    assert ctx["od_min"] == pytest.approx(0.5, abs=0.01) and ctx["od_max"] == pytest.approx(3.5, abs=0.01)
    assert ctx["od_variation"] == pytest.approx(ctx["od_max"] - ctx["od_min"], abs=1e-12)
    assert ctx["od_variation_tolerance"] == ND_FOOTPRINT_OD_TOLERANCE
    assert ctx["density_defined"] is True and ctx["footprint_basis"] == "GAUSSIAN"
    expected = math.expm1((math.log(10) * ctx["od_variation"] / 2)**2 / 8)
    assert ctx["transmission_error_estimate"] == pytest.approx(expected)


def test_a_later_aperture_reuses_the_attenuators_density_facts():
    req = run_optical_project(_gradient_nd_document(with_axicon=False)).request
    stop = B.aperture_stop("A", position=(40, 0, 0), axis=(1, 0, 0), radius_mm=0.02)
    project = req.project.model_copy(update={"components": (*req.project.components, stop)})
    code = ErrorCode.ND_DENSITY_VARIES_ACROSS_BEAM
    first, later = _issues(validate(req.model_copy(update={"project": project})), code)
    assert first.location == "surface:ND/attenuator" and later.location == "surface:A/stop"
    for key in issue_fact_keys(code):
        assert later.numerical_context[key] == first.numerical_context[key]
    assert later.numerical_context["pupil_rays_cut"] > 0


def _twist(result, location, path, alignment, command="results imaging"):
    code = ErrorCode.GAUSSIAN_TWISTED_ASTIGMATISM
    (issue,) = _issues(result, code)
    assert issue.location == location
    assert {"failed_alignment", "failed_alignment_surface_id"} <= set(issue_fact_keys(code))
    assert issue.numerical_context["path_id"] == path
    assert issue.numerical_context["failed_alignment"] == alignment
    assert issue.numerical_context["failed_alignment_surface_id"] == location.removeprefix("surface:")
    assert command in issue.suggested_action
    if command != "results grating-orders":
        assert "results grating-orders" not in issue.suggested_action


@pytest.mark.parametrize("radius", [None, 200.0])
def test_astigmatic_axes_turned_30_degrees_from_a_fold_plane(radius):
    """A 45 degree fold cannot transport an elliptical beam rotated off its tangential and sagittal axes."""
    from test_golden_astigmatism import _rotated_source_project

    result = run(_rotated_source_project(30.0, 0.3, 0.6, radius))
    _twist(result, "surface:M/face", "L#0", "BEAM_AXES_VS_INCIDENCE_PLANE")


@pytest.mark.parametrize("branch", ["escape", "dump", "wide", "partial", "blocked", "monitor", "miss", "miss_absorbing",
                                     "outside_cone", "miss_then_hit"])
def test_a_twisted_reflection_only_qualifies_the_arm_that_reads_it(branch):
    """An unused reflected arm cannot change the run status of a valid transmitted beam."""
    from os_optics.contracts import Target
    from test_golden_astigmatism import _rotated_source_project

    source = _rotated_source_project(30.0, 0.3, 0.6, 200.0).components[0]
    axis = 1 / math.sqrt(2)
    split = B.npbs("BS", position=(50, 0, 20), normal=(-axis, axis, 0))
    through = B.observation_plane("T", position=(110, 0, 20), normal=(-1, 0, 0), radius_mm=20)
    missed = branch in ("miss", "miss_absorbing", "miss_then_hit")
    reflected = B.observation_plane("R", position=(80 if missed else 50, 68, 20), radius_mm=2, absorbing=branch == "miss_absorbing",
                                    normal=(axis, -axis, 0) if branch == "outside_cone" else (0, -1, 0),
                                    acceptance_half_angle_deg=1.0 if branch == "outside_cone" else None)
    parts = [source, split]
    if branch == "dump":
        parts.append(B.beam_dump("D", position=(50, 40, 20), axis=(0, 1, 0)))
    if branch in ("wide", "partial", "blocked"):
        aperture = {"wide": 12.0, "partial": 0.22, "blocked": 0.02}[branch]
        x = 52 if branch == "blocked" else 50
        parts.append(B.aperture_stop("STOP", position=(x, 24, 20), axis=(0, 1, 0), radius_mm=aperture))
    target = Target(target_id="radius", metric="beam_radius_mm", observation_id="T", maximum=1.0, unit="mm")
    observations = (through, reflected) if missed or branch in ("monitor", "blocked", "outside_cone") else (through,)
    if branch == "miss_then_hit":
        observations += (B.observation_plane("R2", position=(50, 90, 20), normal=(0, -1, 0), radius_mm=2),)
    result = run(ProjectSnapshot(components=tuple(parts), observations=observations, targets=(target,)))
    assert result.targets[0].status.value == "PASS"
    assert result.targets[0].value == pytest.approx(0.4309627296494909)
    if missed:
        plane = next(o for o in result.observations if o.observation_id == "R")
        assert not plane.arrivals and len(plane.outside_active_area) == 1
    if branch in ("monitor", "outside_cone", "miss_then_hit"):
        assert result.status.value == "OUT_OF_MODEL_SCOPE"
        _twist(result, "surface:BS/coating", "L#0.0", "BEAM_AXES_VS_INCIDENCE_PLANE")
    else:
        assert not any(i.code == ErrorCode.GAUSSIAN_TWISTED_ASTIGMATISM for i in result.issues)
        assert result.status.value == ("WARNING" if branch in ("partial", "blocked") else "PASS")


@pytest.mark.parametrize("split", [False, True])
def test_a_power_refusal_at_a_later_stop_identifies_the_original_misalignment(split):
    """A fold invalidates the Gaussian state. A later stop cuts all samples used for geometric power."""
    from test_golden_astigmatism import _rotated_source_project

    project = _rotated_source_project(30.0, 0.3, 0.6, 200.0)
    source, fold = project.components
    if split:
        axis = 1 / math.sqrt(2)
        fold = B.npbs("BS", position=(50, 0, 20), normal=(-axis, axis, 0))
    stop = B.aperture_stop("STOP", position=(50, 20, 20), axis=(0, 1, 0), radius_mm=0.02)
    result = run(project.model_copy(update={"components": (source, fold, stop)}))
    code = ErrorCode.GAUSSIAN_TWISTED_ASTIGMATISM
    first, later = _issues(result, code)
    surface, path = ("BS/coating", "L#0.0") if split else ("M/face", "L#0")
    assert first.location == f"surface:{surface}" and later.location == "surface:STOP/stop"
    for issue in (first, later):
        facts = issue.numerical_context
        assert set(issue_fact_keys(code)) <= set(facts)
        assert facts["failed_alignment"] == "BEAM_AXES_VS_INCIDENCE_PLANE"
        assert facts["failed_alignment_surface_id"] == surface and facts["path_id"] == path
        assert "results rays" in issue.suggested_action
    assert later.numerical_context["pupil_rays_cut"] == 96
    assert later.numerical_context["power_upper_bound_W"] == pytest.approx(0.0005 if split else 0.001)
    assert "power_upper_bound_W" in later.suggested_action


def test_a_reflected_branch_inherits_the_first_loss_of_alignment():
    from test_golden_astigmatism import _rotated_source_project

    project = _rotated_source_project(30.0, 0.3, 0.6, 200.0)
    axis = 1 / math.sqrt(2)
    split = B.npbs("BS", position=(50, 20, 20), normal=(axis, -axis, 0))
    mirror = B.mirror("M2", position=(80, 20, 20), normal=(-axis, axis, 0))
    result = run(project.model_copy(update={"components": (*project.components, split, mirror)}))
    issues = _issues(result, ErrorCode.GAUSSIAN_TWISTED_ASTIGMATISM)
    assert {i.numerical_context["path_id"] for i in issues} == {"L#0", "L#0.0"}
    assert {i.location for i in issues} == {"surface:M/face"}


def test_a_dmd_mirror_reports_a_projection_failure_and_an_existing_ray_path(tmp_path, capsys):
    from test_modulator_run import DMD_PARAMETERS, native_project

    project = native_project("modulator.dmd_tilt", DMD_PARAMETERS, {"kind": "UNIFORM", "content": "BINARY", "value": "1"})
    project["components"][0]["source_model"]["waist_radius_y_mm"] = 0.6
    result = run_optical_project(project, catalog=None, output_dir=tmp_path).result
    _twist(result, "surface:M/modulator", "SRC#0", "PROJECTION_PRINCIPAL_DIRECTIONS_VS_BEAM_AXES", "results rays")
    assert cli(["results", "rays", str(tmp_path), "--path", "SRC#0"]) == 0
    assert any(r["observation_id"] == "OUT" and r["chief"] for r in json.loads(capsys.readouterr().out))


def test_a_crystal_projection_is_lost_at_the_extraordinary_branch_entrance():
    from test_birefringent_crystals import displacer, out_plane, project, source

    material, body = displacer((1, 1, 1))
    result = run(project([material], [source(waist_radius_y_mm=0.6), body], out_plane()))
    _twist(result, "surface:X/front", "L#0.0", "PROJECTION_PRINCIPAL_DIRECTIONS_VS_BEAM_AXES", "results rays")


def test_a_diagonal_phase_ramp_on_a_transmission_map_projects_the_beam():
    from os_optics.contracts import ComplexTransmissionInteraction, LinearPhaseRamp
    from test_complex_transmission_sample import _scene

    ramp = LinearPhaseRamp(gradient_rad_per_mm=(50.0, 50.0))
    sample = _scene(ComplexTransmissionInteraction(phase_terms=(ramp,)))
    src = B.laser("S", wavelength_nm=633.0, waist_radius_mm=1.0, waist_radius_y_mm=0.6, position=(0, 0, -100), direction=(0, 0, 1))
    result = run(sample.model_copy(update={"components": (src, sample.components[1])}))
    _twist(result, "surface:SAMPLE/t", "S#0", "PROJECTION_PRINCIPAL_DIRECTIONS_VS_BEAM_AXES", "results rays")


def test_a_diagonal_phase_ramp_on_a_modulator_projects_the_beam():
    from os_optics import EngineConfiguration, ValidationRequest, evaluate
    from os_optics.contracts import EngineeringComponentSnapshot, JonesVector, ModulatorPattern
    from test_modulator_trace import DIGEST, _blaze, face, lcos, plane

    surface = face(lcos(pattern=ModulatorPattern(content="phase_rad", sha256=DIGEST)))
    src = B.laser("S", wavelength_nm=532.0, waist_radius_mm=0.3, waist_radius_y_mm=0.4, position=(0, 0, 30),
                  direction=(0, 0, -1), up=(0, 1, 0), polarization=JonesVector.linear(180.0))
    device = EngineeringComponentSnapshot(instance_id="SLM", role="other_optical", surfaces=(surface,))
    project = ProjectSnapshot(components=(src, device), observations=(plane("D", 60.0, absorbing=True),))
    request = ValidationRequest(project=project, configuration=EngineConfiguration(run_layout=False, run_control=False))
    ramp = (_blaze("x", 1.0) + _blaze("y", 1.0)) % (2 * math.pi)
    result = evaluate(request, patterns={DIGEST: ramp})
    _twist(result, "surface:SLM/modulator", "S#0", "PROJECTION_PRINCIPAL_DIRECTIONS_VS_BEAM_AXES", "results rays")


def test_principal_directions_are_checked_against_different_axes_at_normal_and_oblique_incidence():
    """At normal incidence a cylinder turned 30 degrees misses the elliptical beam axes. At the off-axis
    Zernike hit even a round beam sees the principal axes turned from the plane of incidence."""
    from fixture_scenes import trace_freeform_surfaces
    from test_sag_surfaces import _cyl_project

    cylinder, _ = _cyl_project(w0x=0.4, w0y=0.6, rotation_deg=30.0)
    _twist(run(cylinder), "surface:Cyl/front", "L#0", "SURFACE_PRINCIPAL_DIRECTIONS_VS_BEAM_AXES")
    _twist(validate(trace_freeform_surfaces()), "surface:Z/back", "L#0", "SURFACE_PRINCIPAL_DIRECTIONS_VS_INCIDENCE_PLANE")


def test_grating_order_identifies_the_anamorphic_axes(tmp_path, capsys):
    """At normal incidence the first order stretches along a grating vector 45 degrees from the elliptical beam axes."""
    from declared_helpers import declared_component
    from local_helpers import ALONG_X
    from test_diffraction_grating import grating, laser, run as grating_run

    src = laser(550.0)
    src["source_model"]["waist_radius_y_mm"] = 0.6
    model = grating(mode="TRANSMISSION", density="300", orders=(1,), grating_vector_angle_deg="45")
    part = declared_component("G", "other_optical", "g", (0, 0, 0), ALONG_X)
    result = grating_run([src, part], [], [model], output_dir=tmp_path).result
    _twist(result, "surface:G/grating", "SRC#0.0", "GRATING_PRINCIPAL_DIRECTIONS_VS_BEAM_AXES", "results grating-orders")
    assert cli(["results", "grating-orders", str(tmp_path)]) == 0
    order = next(row for row in json.loads(capsys.readouterr().out) if row["order"] == 1)
    assert order["order_path_id"] == "SRC#0.0" and order["direction"] is not None


@pytest.mark.parametrize("round_in_rod", [False, True])
def test_skew_rod_identifies_coupling_before_or_after_the_meridional_retry(round_in_rod, tmp_path, capsys):
    """A 0.2 mm offset across the entrance tilt gives a skew ray. For a round beam inside the rod, compensate
    the entrance's tangential magnification cos(t)/cos(i) at the waist. Even the meridional frame couples."""
    from test_gradient_index_axial_faces import G, N0, radial_material, rod_project, slanted_rod

    rod = rod_project(slanted_rod("GRIN", 8.0), radial_material(), start=(0.2, 0.0))
    if round_in_rod:
        angle = math.radians(8.0)
        n = N0 * math.sqrt(1 - (G * 0.2)**2)
        cos_t = math.sqrt(1 - (math.sin(angle) / n)**2)
        rod["components"][0]["source_model"]["waist_radius_y_mm"] = 0.05 * math.cos(angle) / cos_t
    expected = "GRIN_TRANSFER_COUPLES_MERIDIONAL_AXES" if round_in_rod else "GRIN_TRANSFER_COUPLES_BEAM_AXES"
    result = run_optical_project(rod, catalog=None, output_dir=tmp_path).result
    _twist(result, "surface:G1/S2", "SRC#0", expected, "results rays")
    assert cli(["results", "rays", str(tmp_path), "--path", "SRC#0"]) == 0
    assert any(row["observation_id"] == "OUT" and row["chief"] for row in json.loads(capsys.readouterr().out))


def test_tilted_mirror_reports_the_ray_traced_route_in_the_cli_and_saved_result(tmp_path, capsys):
    """Tilting M1 rotates the fold plane away from the beam axes. Its Gaussian state is unavailable,
    but retracing the rays still measures the geometric spot at the crossing plane."""
    from test_local_run_artifacts import _artifact_catalog_file

    project = example_project_of_kind("two_beam_interference").payload()
    tilted = apply_project_ops(project, [{"op": "transform", "selector": {"ids": ["M1"]},
                                          "rotation": {"axis": [0, 1, 0], "angle_deg": 0.002}}])
    path, out = tmp_path / "tilted.json", tmp_path / "run"
    path.write_text(json.dumps(tilted), encoding="utf-8")
    assert cli(["project", "run", str(path), "--catalog", str(_artifact_catalog_file(tmp_path)), "--out-dir", str(out),
                "--status-contract", "requirements"]) == 2
    summary = json.loads(capsys.readouterr().out)
    saved = json.loads((out / "simulation_result.json").read_bytes())
    (issue,) = [i for i in summary["issues"] if i["code"] == "GAUSSIAN_TWISTED_ASTIGMATISM"]
    assert issue in saved["issues"] and issue["location"] == "surface:M1/S1"
    assert issue["numerical_context"]["failed_alignment"] == "BEAM_AXES_VS_INCIDENCE_PLANE"
    assert issue["numerical_context"]["path_id"] == "SRC#0"
    assert "results imaging" in issue["suggested_action"] and "results rays" in issue["suggested_action"]
    assert next(t for t in summary["targets"] if t["target_id"] == "intensity_balance")["status"] == "OUT_OF_MODEL_SCOPE"

    path_id = issue["numerical_context"]["path_id"]
    assert cli(["results", "rays", str(out), "--path", path_id]) == 0
    rays = json.loads(capsys.readouterr().out)
    assert {r["path_id"] for r in rays} == {path_id}
    assert any(r["observation_id"] == "crossing_plane" and r["chief"] for r in rays)
    request = tmp_path / "imaging.json"
    request.write_text(json.dumps({"launch_grid": 16, "diffraction": False, "convergence": False}), encoding="utf-8")
    assert cli(["results", "imaging", str(out), "--monitor", "crossing_plane", "--request", str(request)]) == 0
    quantities = json.loads(capsys.readouterr().out)["quantities"]
    spot = next(q for q in quantities if q["quantity_id"] == "SRC#0.geometric_spot_rms_radius")
    assert spot["state"] == "KNOWN" and spot["basis"] == "geometric_ray_bundle"
