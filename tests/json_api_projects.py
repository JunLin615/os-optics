"""Optical projects for the local JSON API and numerical regression tests."""
from __future__ import annotations

import json
import math

from catalog_store_helpers import REAL_CATALOG

SQRT_HALF = 0.7071067811865476
BEAM_ALONG_Y = [0.0, 0.0, SQRT_HALF, SQRT_HALF]  # (Rz 90 deg) * example roll: local +Z -> design +Y, local +Y -> design +Z


def json_api_cases() -> dict[str, dict]:
    """Projects run through os_optics.local.json_api: bounded UNKNOWN on public glass, FAIL,
    OUT_OF_MODEL_SCOPE (a wavelength just beyond the lens model's band), a refusal (a lens placed as a mirror), the reference design rotated by 90 deg about
    Z (beam along +Y) with edited DOF intent and target bounds, and every other reference design kind (a mirror fold, a
    two-lens beam expander, a 4f relay of one product used twice, a folded expander, dichroic wavelength routing through
    tabulated coatings, a waveplate + polarizer chain, a one-laser two-arm interferometer with a declared linewidth), and
    that interferometer without its linewidth (UNKNOWN: its visibility / coherence targets need it), Projects of
    declared optical models (``_declared_cases``) and one with an elliptical source, an angle-resolved coating with
    tabulated phases and banded polarization elements."""
    from decimal import Decimal

    from os_optics.local import EXAMPLE_KINDS, example_project, example_project_of_kind, load_public_catalog

    from declared_helpers import declared_project

    reference = example_project(REAL_CATALOG).payload()
    failing = json.loads(json.dumps(reference))
    failing["components"][1]["nominal_pose"]["position_mm"] = [5.0, 0.0, 0.0]
    lens = load_public_catalog(REAL_CATALOG).get(reference["components"][1]["product"]["optical_sku"])
    band_oos = json.loads(json.dumps(reference))
    band_oos["components"][0]["source_model"]["wavelength_nm"] = float(Decimal(lens.simulation_models[0].valid_band_nm.max_nm) + 1)
    band_oos["targets"] = [{"target_id": "power", "metric": "power_W", "observation_id": "focal_plane", "minimum": 0.0, "unit": "W"}]
    refused = json.loads(json.dumps(reference))
    refused["components"][1]["optical_role"] = "mirror"
    rotated = json.loads(json.dumps(reference))
    for pose in [c["nominal_pose"] for c in rotated["components"]] + [o["pose"] for o in rotated["observations"]]:
        x, y, z = pose["position_mm"]
        pose["position_mm"] = [-y, x, z]
        assert pose["quaternion_wxyz"] == [0.5, 0.5, 0.5, 0.5]
        pose["quaternion_wxyz"] = BEAM_ALONG_Y
    rotated["components"][1]["retained_dofs"] = [{"axis": "Tz", "control": "NUMERICAL"}, {"axis": "Rx", "control": "MANUAL"}]
    rotated["targets"][1]["maximum"] = 0.04  # the focus spot is ~25 um
    # the interferometer without its declared linewidth -- the coherence-length target is UNKNOWN in both runtimes
    undeclared = example_project_of_kind("two_beam_interference", REAL_CATALOG).payload()
    undeclared["components"][0]["source_model"].pop("linewidth_nm")
    # sampled rays of an extended emitter through a lens, with a beam metric that has no value for them
    # a lens whose retained DOFs state limits, assessed by dof_* targets, beside an out-of-scope metric target
    limits = json.loads(json.dumps(reference))
    limits["components"][1]["retained_dofs"] = [
        {"axis": "Tz", "control": "NUMERICAL", "travel": {"min": -1.5, "max": 2.5}, "hard_limits": {"min": -2.0, "max": 3.0},
         "repeatability": 0.003, "drift": {"per_kelvin": 0.0011, "per_hour": 0.0007}, "unit": "mm"},
        {"axis": "Rx", "control": "MANUAL"}]
    lens_id = limits["components"][1]["instance_id"]
    limits["targets"] += [
        {"target_id": "dof_travel", "metric": "dof_travel_margin_mm", "device_instance_id": lens_id, "minimum": 0.0,
         "parameters": [{"key": "axis", "value": "Tz"}, {"key": "required_max", "value": 0.7}, {"key": "required_min", "value": -0.3}]},
        {"target_id": "dof_drift", "metric": "dof_drift_mm", "device_instance_id": lens_id, "maximum": 0.01,
         "parameters": [{"key": "axis", "value": "Tz"}, {"key": "duration_h", "value": 3.3}, {"key": "temperature_span_K", "value": 7.1}]},
        {"target_id": "dof_tilt", "metric": "dof_travel_margin_deg", "device_instance_id": lens_id, "minimum": 0.0,
         "parameters": [{"key": "axis", "value": "Rx"}, {"key": "required_max", "value": 0.2}]},
        {"target_id": "lock_in", "metric": "spectral_resolution_nm", "observation_id": "focal_plane", "maximum": 1.0}]
    emitter = json.loads(json.dumps(reference))
    emitter["components"][0]["source_model"] = {
        "model_kind": "EXTENDED_EMITTER", "wavelength_nm": 550.0, "power_w": 0.1, "emitting_surface": {"shape": "RECTANGLE", "width_mm": 2.0, "height_mm": 1.0},
        "angular_law": "LAMBERTIAN", "sampling": {"sample_count": 256, "seed": 3}}
    # Keep the public window and a declared copy with the same prescription but no opaque side wall.
    beam_scope = _beam_scope_cases(reference)
    untraced = declared_project(beam_scope["edge_exit"], REAL_CATALOG)
    untraced["optical_models"][0]["model"]["approximations"].remove("EDGE_AS_OPAQUE_RIM")
    return {"reference": reference, "extended_emitter": emitter, "retained_dof_limits": limits, "lens_shift_fail": failing, "band_oos": band_oos, "refused_role": refused, "rotated_beam_y": rotated,
            **{kind: example_project_of_kind(kind, REAL_CATALOG).payload() for kind in EXAMPLE_KINDS if kind != "focus"},  # focus = reference
            "interference_coherence_undeclared": undeclared,
            **beam_scope, **_declared_cases(reference), "native_splitter_cavity": _native_splitter_cavity(),
            "tail_outside_acceptance": _tail_project(10.0), "tail_inside_acceptance": _tail_project(30.0),
            "coatings_phases_polarization": _coating_and_polarization_project(),
            "rated_oblique_window_rotary_nd": _rated_oblique_rotary_case(), "rated_untraced_transmission": _rated_untraced_case(),
            "rated_test_beam_and_pulse_count": _rated_conditions_case(), "rated_left_out_light_only": _rated_left_out_only_case(),
            "rated_window_stack": _rated_window_stack_case(),
            "rated_pulse_counts_and_value_readings": _rated_counts_case(),
            "coherent_elliptical_interference": _coherent_elliptical_case(), **_oblique_cases(), **_line_focus_cases(),
            **_tabulated_scope_cases(), "interference_bounded_coatings": _bounded_coatings_case(), **_faraday_cases(), **_grating_cases(), "facet_solid_corner_cube": _facet_solid_case(),
            "weak_signal_chain": _weak_signal_chain_case(),
            **_michelson_cases(), **_result_semantics_cases(), **_aperture_shape_cases(), "independent_sources": _independent_sources_case(),
            **_power_interval_cases(), "polarization_families": _polarization_families_case(),
            # the 35 / 70 / 105 mm zoom as one Project with configurations, its 105 mm configuration limited to two
            # interactions per path (PARTIAL beside the two complete configurations)
            "zoom_configurations": _zoom_configurations_case(), "ghost_singlet": _ghost_singlet_case(),
            **_scatter_and_sample_cases(), **_sampled_source_cases(),
            "crystal_displacer_continuous_spectrum": _crystal_spectrum_case(), "solid_fold_pbs_cube": _solid_fold_case(),
            "shg_d_tensor_turned": _shg_turned_case(), **_gradient_rod_cases(),
            "edge_exit_untraced": untraced}


def _gradient_rod_cases() -> dict:
    """An axial gradient-index rod with spherical end faces, and a radial rod whose round body has an end face slanted by
    8 deg, each on a bench turned about an oblique axis: the axial legs' quadrature, the face crossings by bisection and the
    Gaussian transfer on the faces' tangent planes are exercised together (see test_gradient_index_axial_faces)."""
    from test_gradient_index_axial_faces import axial_material, radial_material, rod_project, sequence_rod, slanted_rod

    axial = rod_project(sequence_rod("AGRIN", "10", "8", "-12", edge="2", clear="1.9"), axial_material(), start=(0.4, -0.2), out_at=14.0)
    slanted = rod_project(slanted_rod("GRIN", 8.0), radial_material(), start=(0.0, 0.3))
    return {"grin_axial_curved_turned": _turned(axial), "grin_slanted_face_turned": _turned(slanted)}


def _zoom_configurations_case() -> dict:
    from test_project_configurations import _budget_limited

    return _budget_limited()


def _ghost_singlet_case() -> dict:
    """A biconvex N-BK7 singlet focusing on its image plane, whose ghost-path analysis (every face's reflections up to two
    bounces, ``test_ghosts``) the scenario suite also runs: ``run_results`` kind ``ghosts``, and ``through_focus_imaging`` of the same plane."""
    from test_ghosts import _paraxial_ghost_focus, _prescription
    from test_imaging import _lens_project, _nbk7

    bfl, _ghost = _paraxial_ghost_focus(_nbk7(587.5618), 40.0, -40.0, 5.0)
    return _lens_project(_prescription(40.0, -40.0, 5.0, bfl), waist_mm=0.5)


def _sampled_source_cases() -> dict:
    """A Gaussian intensity map emitting into a 5-degree cone, and a tilted sampled field whose coherent propagation the
    scenario suite also reads (``run_results`` kind ``field``, ``test_sampled_sources``)."""
    from local_helpers import plane, project
    from test_sampled_sources import _component, _gaussian_rows, _intensity, _tilted_field

    intensity = _intensity(_gaussian_rows(16, 0.1, 0.5), 0.1, law="UNIFORM_CONE", cone_half_angle_deg=5.0, rays=256)
    cases = {"sampled_intensity_map": project([_component(intensity)], [plane("P", (10.0, 0.0, 0.0), radius_mm=5.0)]),
             "field_sampled_tilt": project([_component(_tilted_field(0.1, n=32, pitch=0.01, w=0.08))], [plane("P", (5.0, 0.0, 0.0), radius_mm=5.0)])}
    # the same two designs turned about design Z (47 and 30 degrees): the samples' placement in the design frame is no longer an
    # exact product of 0 and 1, so their arithmetic must be runtime-identical (no fused or BLAS kernels)
    cases["sampled_intensity_map_turned"] = _turned_about_z(cases["sampled_intensity_map"], 47.0)
    cases["field_sampled_tilt_turned"] = _turned_about_z(cases["field_sampled_tilt"], 30.0)
    return cases


def _turned_about_z(document: dict, degrees: float) -> dict:
    """``document`` with every component and observation turned about design Z through the origin by ``degrees``."""
    import copy

    from local_helpers import quat_multiply, turn_about_z

    turned = copy.deepcopy(document)
    half = math.radians(degrees) / 2.0
    turn = turn_about_z(math.cos(half), math.sin(half))
    c, s = math.cos(2.0 * half), math.sin(2.0 * half)
    for pose in [c_["nominal_pose"] for c_ in turned["components"]] + [o["pose"] for o in turned["observations"]]:
        x, y, z = pose["position_mm"]
        pose["position_mm"] = [c * x - s * y, s * x + c * y, z]
        pose["quaternion_wxyz"] = list(quat_multiply(turn, pose["quaternion_wxyz"]))
    return turned


def _scatter_and_sample_cases() -> dict:
    """Scattered light and thin samples: a plate of a scattering glass whose front face scatters (traced scatter rays, bulk
    scattering booked and not followed: ``test_surface_and_bulk_scatter``), and an aperture stop holding a sample with a
    linear amplitude map and a Zernike phase (``test_complex_transmission_sample``)."""
    from decimal import Decimal

    from test_complex_transmission_sample import _sample_document
    from test_surface_and_bulk_scatter import _milky_plate_document

    xs = [i - 5 for i in range(11)]
    sample = {"amplitude": "0.95", "phase_terms": [{"kind": "ZERNIKE", "indexing": "NOLL", "normalization": "RMS_ORTHONORMAL",
                                                    "normalization_radius_mm": "8", "zernike_indices": [4, 11], "zernike_values_rad": ["-3", "0.2"]}],
              "sampled_map": {"nodes_x": 11, "nodes_y": 11, "pitch_mm": ["1", "1"], "amplitude": [str((Decimal(50) + x) / 100) for _y in xs for x in xs]}}
    return {"scattering_plate": _milky_plate_document(scatter={"bsdf": "COSINE_POWER", "exponent": "2", "fraction": "0.05", "side": "REFLECT",
                                                               "sample_count": 256}),
            "complex_transmission_sample": _sample_document(sample)}


def _aperture_shape_cases() -> dict:
    """Aperture regions: a triangular stop (the boundary-integral Gaussian power), a window with a hole a beam passes
    through, and a lens array whose cells focus three beams (``test_declared_aperture_shapes``)."""
    from test_declared_aperture_shapes import _array_project, _array_unit, _window
    from declared_helpers import declared_component, nbk7, stop_model, with_models
    from local_helpers import ALONG_X, project, source

    stop = stop_model(opening_radius_mm="1.2", edge_radius_mm="12.7",
                      opening_shape={"kind": "POLYGON", "vertices_mm": [["-0.9", "-0.6"], ["1", "-0.5"], ["0", "1.1"]]})
    after = [{"observation_id": "after", "pose": {"position_mm": [30.0, 0.0, 0.0], "quaternion_wxyz": list(ALONG_X)}}]
    triangle = with_models(project([source(position=(-50.0, 0.1, 0.0), wavelength_nm=632.8, waist_mm=0.25), declared_component("A", "aperture", "stop")],
                                   after), [stop])
    holed = with_models(project([source(position=(-50.0, 4.0, 0.0), wavelength_nm=632.8, waist_mm=0.3), declared_component("W", "window", "window")],
                                after), [_window([{"center_mm": ["4", "0"], "radius_mm": "2"}])], [nbk7()])
    return {"triangle_stop": triangle, "window_hole": holed, "lens_array": _array_project([-2.5, 0.0, 2.5], _array_unit())}


def _independent_sources_case() -> dict:
    """Four independent lasers of one wavelength on one plane, a fringe-visibility target on two of them: the plane's
    six pairs are counted (``incoherent_pairs``), the target's pair alone is analysed (``test_scale_outputs``)."""
    from local_helpers import plane, project, source

    lasers = [source(f"L{i}", position=(-200.0, 3.0 * i, 0.0), waist_mm=0.5) for i in range(4)]
    return project(lasers, [plane("P", (0.0, 4.5, 0.0), radius_mm=20.0)],
                   [{"target_id": "vis", "metric": "fringe_visibility", "observation_id": "P", "source_id": "L1",
                     "source_id_b": "L2", "maximum": 0.5}])


def _solid_fold_case() -> dict:
    """The real catalog's 532 nm polarizing cube lit by a 15 um waist (a 5.2 deg cone): its internal folds (faces and
    diagonal) are bounded by their certified closed walks (``validation/solid_folds.py``, ``test_solid_folds``), which the
    plane's power upper bound and the cube's exposure bounds read."""
    from catalog_store_helpers import catalog_version_of
    from local_helpers import plane, project, source

    laser = source(position=(-62.7, 0.0, 0.0), wavelength_nm=532.0, waist_mm=0.015, power_w=1.0, waist_position_mm=50.0)
    cube = {"instance_id": "P", "optical_role": "splitter",
            "product": {"optical_sku": "OS-OPT-PBS-CUBE-A25P4-532-ER3000-TP95RS99P5-UVFS-CA20P32",
                        "catalog_version": catalog_version_of(REAL_CATALOG)},
            "nominal_pose": {"position_mm": [0.0, 0.0, 0.0], "quaternion_wxyz": [0.5, 0.5, 0.5, 0.5]}}
    return project([laser, cube], [plane("far", (60.0, 0.0, 0.0), radius_mm=20.0)],
                   [{"target_id": "util", "metric": "power_rating_utilization", "device_instance_id": "P", "maximum": 1}])


def _power_interval_cases() -> dict:
    """The geometric pupil-sample power basis (an F/1.2 objective whose 12 deg field a later clear aperture cuts after
    the stop truncated it severely: ``test_geometric_power_basis``) and a share taken before a plane (a monitor 0.5 mm
    before the folded reference design's mirror reads the beam within the share the mirror meets first:
    ``test_taken_before_interval``)."""
    from test_geometric_power_basis import _fast_project

    from os_optics.local import example_project_of_kind

    folded = example_project_of_kind("folded", REAL_CATALOG).payload()
    folded["observations"].append({"observation_id": "near_fold", "pose": {"position_mm": [-0.5, 0.0, 0.0], "quaternion_wxyz": [0.5, 0.5, 0.5, 0.5]},
                                   "aperture": {"shape": "circle", "radius_mm": 10.0}})
    folded["targets"].append({"target_id": "near_fold_power", "metric": "power_W", "observation_id": "near_fold", "minimum": 0.9e-3, "unit": "W"})
    # a monitor 0.3 mm after the same fold: the share the mirror sends beyond it bounded by the energy flow's lines at their
    # own crossing of the mirror's plane (``test_start_and_certain_shares``): the 0.5 mW minimum is met on the interval
    after = example_project_of_kind("folded", REAL_CATALOG).payload()
    after["observations"].append({"observation_id": "after_fold", "pose": {"position_mm": [0.0, 0.3, 0.0], "quaternion_wxyz": [0.0, 0.0, 0.7071067811865476, 0.7071067811865476]},
                                  "aperture": {"shape": "circle", "radius_mm": 10.0}})
    after["targets"].append({"target_id": "after_fold_power", "metric": "power_W", "observation_id": "after_fold", "minimum": 0.5e-3, "unit": "W"})
    # rays launched at a 20 um waist do not follow its diffraction: a later stop's power is withheld; a stop-filled beam's
    # share on a small absorbing active area comes from its pupil samples (``test_geometric_basis_soundness``)
    from declared_helpers import declared_component, stop_model, with_models
    from local_helpers import ALONG_X, plane, project, source

    stops = [declared_component("A", "aperture", "S1", position=(0.0, 0.0, 0.0), quaternion=ALONG_X),
             declared_component("B", "aperture", "S2", position=(30.0, 0.0, 0.0), quaternion=ALONG_X)]
    withheld = with_models(project([source(position=(-20.0, 0.0, 0.0), waist_mm=0.02), *stops],
                                   [plane("OUT", (150.0, 0.0, 0.0), radius_mm=40.0)]),
                           [stop_model("S1", opening_radius_mm="0.2", edge_radius_mm="20"),
                            stop_model("S2", opening_radius_mm="0.5", edge_radius_mm="20")])
    detector = plane("DET", (50.0, 0.0, 0.0), radius_mm=0.2)
    detector["absorbing"] = True
    area = with_models(project([source(position=(-20.0, 0.0, 0.0), waist_mm=1.0), *stops], [detector],
                               [{"target_id": "det_power", "metric": "power_W", "observation_id": "DET", "minimum": 0.3e-3, "unit": "W"}]),
                       [stop_model("S1", opening_radius_mm="1", edge_radius_mm="20"),
                        stop_model("S2", opening_radius_mm="0.8", edge_radius_mm="20")])
    # the F/1.4 objective's fields launched from the axis: their chief rays fall beyond the stop's opening or a lens's, and a
    # passing pupil ray carries each field's reference (``test_promoted_reference``), on a Project's 16 x 24 pupil sampling
    from test_promoted_reference import _fast_project as _vignetted_project

    return {"geometric_power_basis": _fast_project("fast_f1p2.csv"), "taken_before_fold": folded, "taken_after_fold": after,
            "geometric_basis_withheld": withheld, "geometric_area_share": area,
            "promoted_reference": _vignetted_project("fast_f1p4.csv", (12.0, 13.0, 14.0), False, 16, 24)}


def _bounded_coatings_case() -> dict:
    """The reference interferometer of declared copies of the test catalog's parts whose coatings state a group-delay
    bound: its visibility and degree of coherence are stated within the bound, and a target on the coherence factor is
    judged on the interval (``test_bounded_coating_coherence``)."""
    from declared_helpers import declared_project
    from local_helpers import bounded_catalog_document

    from os_optics.local import example_project_of_kind

    catalog = bounded_catalog_document()
    document = example_project_of_kind("two_beam_interference", catalog).payload()
    document["targets"] += [
        {"target_id": "visibility", "metric": "fringe_visibility", "observation_id": "crossing_plane", "minimum": 0.5, "unit": "1"},
        {"target_id": "coherence", "metric": "coherence_factor", "observation_id": "crossing_plane", "minimum": 0.9999, "unit": "1"},
    ]
    return declared_project(document, catalog)


def _polarization_families_case() -> dict:
    """A dual-wavelength retarder (stated per wavelength) turned by its rotation parameter, then a circular polarizer, with a
    power target behind (``test_polarization_families``)."""
    from local_helpers import source
    from test_polarization_families import _rotatable, _with_angle, chain, circular, tabulated_retarder

    plate = _rotatable(tabulated_retarder([("532", "1"), ("1064", "0.5")], design=("1064", "0.5")))
    document = _with_angle(chain(source(wavelength_nm=1064.0), ("W", "waveplate", plate, 0.0), ("C", "polarizer", circular(), 0.0)), "W", 22.5)
    document["targets"] = [{"target_id": "power", "metric": "power_W", "observation_id": "OUT", "minimum": 0.0, "unit": "W"}]
    return document


def _crystal_spectrum_case() -> dict:
    """A calcite beam displacer declared in the Project (a crystal material and the element's optic axis), lit by a partially
    polarized source of a continuous Gaussian spectrum (8 quadrature lines; its coherence reported in source_spectra), with a
    power target behind (``test_project_crystals``, ``test_continuous_spectrum``)."""
    from test_project_crystals import displacer, partial, scene

    laser = partial(0.4)
    del laser["source_model"]["wavelength_nm"]
    laser["source_model"]["spectral_density"] = {"shape": {"kind": "GAUSSIAN", "center_nm": 780.0, "fwhm_nm": 20.0}, "line_count": 8}
    document = scene(laser, ("BD", displacer(), 0.0))
    document["targets"] = [{"target_id": "power", "metric": "power_W", "observation_id": "OUT", "minimum": 0.0, "unit": "W"}]
    return document


def _shg_turned_case() -> dict:
    """The BBO type I doubler of ``test_nonlinear_crystal_project`` with a d tensor (d22, d31 test values; crystal X off
    the plane of the wave normal and the optic axis), the input polarized 13 deg off the ordinary axis, and the whole bench
    turned about an oblique axis: the contraction with the traced fields and the overlap integral run on oblique vectors, and
    the harmonic's power and the efficiency are graded behind the crystal."""
    from test_nonlinear_crystal_project import _design, _theta

    theta = _theta()
    document = _design([{"target_id": "eta", "metric": "shg_conversion_efficiency", "device_instance_id": "X", "minimum": 1e-8},
                        {"target_id": "p532", "metric": "power_W", "observation_id": "out", "wavelength_nm": 532.0, "minimum": 0.0,
                         "unit": "W"}])
    model = document["optical_models"][0]["model"]
    del model["d_eff_pm_per_V"]
    model["d_tensor_pm_per_V"] = [["0", "0", "0", "0", "0.08", "-2.2"], ["-2.2", "2.2", "0", "0.08", "0", "0"],
                                  ["0.08", "0.08", "0", "0", "0", "0"]]
    a = 0.96
    b = math.sqrt(1.0 - a * a)
    model["crystal_x_axis"] = [repr(b * math.cos(theta)), repr(a), repr(-b * math.sin(theta))]
    document["components"][0]["source_model"]["polarization"]["angle_deg"] = 13.0
    return _turned(document)


def _assume_test_only_lossless_materials(document: dict) -> dict:
    """Isolate coating/phase physics on declared Project copies, never on public catalog materials.

    The seed catalog gives glass index data but no bulk-loss evidence. Explicit zero absorption here is a test hypothesis,
    not a claimed measurement or an alteration to the installed release.
    """
    assert document.get("model_materials"), "Only declared Project materials may assume zero bulk loss"
    for material in document["model_materials"]:
        assert "absorption_coefficient_per_mm" not in material and "bulk_loss" not in material
        material["absorption_coefficient_per_mm"] = "0"
    return document


def _michelson_cases() -> dict[str, dict]:
    """Explicitly lossless declared copies isolate the exact open/stated-phase power experiment; a separate copy of the
    real catalog Michelson retains bounded/UNKNOWN power (``test_interferometer_open_phase``)."""
    from declared_helpers import declared_project
    from michelson_helpers import expected, michelson, stated_phase_michelson

    catalog = json.loads(REAL_CATALOG.read_text(encoding="utf-8"))
    dark = expected(catalog).bright_extra_mm() + 780e-6 / 4.0
    # The partially polarized experiment remains on public parts: its route geometry and delay survive, while unstated
    # substrate absorption withholds numeric power and the aggregate status.
    partial = michelson(catalog, targets=[
        {"target_id": "dop", "metric": "degree_of_polarization", "observation_id": "out", "minimum": 0.3, "unit": "1",
         "parameters": [{"key": "path_id", "value": "SRC#0.0"}]},
        {"target_id": "delay", "metric": "time_delay_ps", "observation_id": "out", "minimum": -20.0, "unit": "ps",
         "parameters": [{"key": "path_id_a", "value": "SRC#0:p1.0"}, {"key": "path_id_b", "value": "SRC#0:p1.1"}]},
        {"target_id": "arrival", "metric": "group_delay_ps", "observation_id": "out", "minimum": 0.0, "unit": "ps",
         "parameters": [{"key": "path_id", "value": "SRC#0.1"}]}])
    partial["components"][0]["source_model"]["polarization"] = {
        "kind": "PARTIAL", "degree_of_polarization": 0.4, "polarized": {"kind": "ELLIPTICAL", "orientation_deg": 30.0, "ellipticity_deg": -12.0}}
    return {"michelson_open_phase": _assume_test_only_lossless_materials(declared_project(michelson(catalog), catalog)),
            "michelson_stated_phases": _assume_test_only_lossless_materials(stated_phase_michelson(catalog, dark)),
            "michelson_public_unstated_bulk": michelson(catalog), "michelson_partially_polarized_delays": partial}


def _result_semantics_cases() -> dict[str, dict]:
    """Partial-beam residuals and ring returns at plane level. ``tail_energy_flow``: the recorded tail, a beam of 20 um waist that leaves the scene past a 5 mm
    disc parallel to it, 2 mm off axis (``test_tail_dark_planes_and_surface_coincidence``). ``ghost_on_a_plane``: a tilted window's
    ghost, on a plane no traced beam reaches. ``coincident_normal_mirror`` and ``coincident_splitter``: a plane through a surface's
    chief-ray hit point (the arriving and the returning beam; the arriving beam alone, with its literal crossing bound).
    ``coating_use_refused``: the beam expander of declared copies of its catalog lens, rated: ghosts fill the lenses, and each
    face's coating record is refused from the glass (``test_coating_use``)."""
    from declared_helpers import declared_project, nbk7, sequence, surface, with_models
    from local_helpers import AGAINST_X, ALONG_X, ALONG_Y, FOLD_X_TO_Y, element, plane, project, quat_multiply, source
    from michelson_helpers import BS_PLATE, FLAT_MIRROR_R95
    from os_optics.local import example_project_of_kind

    catalog = json.loads(REAL_CATALOG.read_text(encoding="utf-8"))
    version = catalog["catalog_version"]
    tail = project([source(position=(0.0, 0.0, 0.0), waist_mm=0.02)], [plane("T", (90.0, 2.0, 0.0), ALONG_Y, radius_mm=5.0)],
                   [{"target_id": "side", "metric": "power_W", "observation_id": "T", "maximum": 1e-7, "unit": "W"}])
    half = math.radians(2.5)
    tilted = quat_multiply((math.cos(half), 0.0, 0.0, math.sin(half)), ALONG_X)  # (the window's axis turned 5 deg about Z)
    ghost = with_models(project([source(position=(0.0, 0.0, 0.0), waist_mm=0.5),
                                 {"instance_id": "W", "optical_role": "window", "custom_part": {"custom_part_key": "own-w", "description": "Uncoated window."},
                                  "nominal_pose": {"position_mm": [50.0, 0.0, 0.0], "quaternion_wxyz": list(tilted)}, "optical_model_id": "win"}],
                                [plane("T", (20.0, -30.0 * math.tan(math.radians(10.0)), 0.0), ALONG_X, radius_mm=4.0)],
                                [{"target_id": "ghost", "metric": "power_W", "observation_id": "T", "maximum": 1e-3, "unit": "W"}]),
                        [{"model_id": "win", "model": sequence([surface(1, "0", clear="12"), surface(2, "3", clear="12")], ["N-BK7"], edge="13")}], [nbk7()])
    mirror = project([source(position=(-100.0, 0.0, 0.0), waist_mm=0.5), element("M", "mirror", FLAT_MIRROR_R95, (0.0, 0.0, 0.0), AGAINST_X, catalog_version=version)],
                     [plane("T", (0.0, 0.0, 0.0), ALONG_X)],
                     [{"target_id": "arrival", "metric": "power_W", "observation_id": "T", "minimum": 9e-4, "unit": "W"}])
    splitter = project([source(position=(-100.0, 0.0, 0.0), waist_mm=0.5, polarization_deg=90.0), element("BS", "splitter", BS_PLATE, (0.0, 0.0, 0.0), FOLD_X_TO_Y, catalog_version=version)],
                       [plane("T", (0.0, 0.0, 0.0), ALONG_X)],
                       [{"target_id": "arrival", "metric": "power_W", "observation_id": "T", "minimum": 9e-4, "unit": "W"}])
    refused = _assume_test_only_lossless_materials(
        declared_project(example_project_of_kind("beam_expander", REAL_CATALOG).payload(), catalog))
    rating = {"regime": "CW", "value": "10000", "unit": "W/cm2", "wavelength_nm": "780", "value_definition": "PEAK", "beam_diameter_mm": "50",
              "beam_diameter_definition": "1/E2", "polarization_condition": "linear", "status": "DECLARED", "basis": "fixture data"}
    for model in refused["optical_models"]:
        model["power_ratings"] = [rating]
    return {"tail_energy_flow": tail, "ghost_on_a_plane": ghost, "coincident_normal_mirror": mirror, "coincident_splitter": splitter, "coating_use_refused": refused}


def _faraday_cases() -> dict[str, dict]:
    """An isolator (polarizer, Faraday rotator, analyzer, one source from each end), a rotator met by a line its table does
    not cover and one in front of a detector, whose network is refused (``test_faraday_rotator``)."""
    from local_helpers import ALONG_X
    from test_faraday_rotator import LAMBDA_NM, _single, isolator, rotator_model

    detector = _single(rotator_model(), LAMBDA_NM)
    detector["observations"][0].update(absorbing=True, medium="air")
    return {"faraday_isolator": isolator(rotator_model(), ALONG_X), "faraday_outside_table": _single(rotator_model(), 1200.0),
            "faraday_before_a_detector": detector}


def _facet_solid_case() -> dict:
    """A declared N-BK7 corner cube (FACET_SOLID) retroreflecting a beam (``test_facet_solid_project``): its facets traced as planes."""
    from test_facet_solid_project import _corner_cube_design

    return _corner_cube_design()


def _weak_signal_chain_case() -> dict:
    """Laser, fluorescence of a sample excited by it, collection lens, detector with its noise, chopper and lock-in
    (``test_weak_signal_chain``): the sample's emission derived from a first trace, the detection targets graded."""
    from test_weak_signal_chain import CHAIN_TARGETS, chain_detection, chain_project, fluorescence

    return chain_project(fluorescence(absorbance=1e-4, sampling={"sample_count": 1024, "seed": 1}), chain_detection(), CHAIN_TARGETS[:3])


def _grating_cases() -> dict[str, dict]:
    """A grating without a response (its orders' powers not known, their positions at the closed form), one with a stated table, and one
    in front of a detector, whose network is refused (``test_diffraction_grating``)."""
    from declared_helpers import declared_component, with_models
    from local_helpers import ALONG_X, plane, project
    from test_diffraction_grating import NORMAL_ROWS, grating, laser, table

    def case(model: dict, *, absorbing: bool = False) -> dict:
        screen = plane("SCREEN", (120.0, 0.0, 0.0), ALONG_X, radius_mm=300.0)
        if absorbing:
            screen.update(absorbing=True, medium="air")
        return with_models(project([laser(550.0, polarization_deg=90.0), declared_component("G", "other_optical", "g", (0.0, 0.0, 0.0), ALONG_X)], [screen]), [model],
                           design_intent="OPTICAL_SYSTEM")

    return {"grating_without_response": case(grating(mode="TRANSMISSION", density="300", orders=(-2, -1, 0, 1, 2))),
            "grating_with_response": case(grating(mode="TRANSMISSION", density="300", response=table(NORMAL_ROWS))),
            "grating_before_a_detector": case(grating(mode="TRANSMISSION", density="300", orders=(0,)), absorbing=True)}


def _tabulated_scope_cases() -> dict[str, dict]:
    """A tabulated thin lens used outside its domain (450 nm below its table, 8 deg beyond its 2 deg field
    angle) leaves the spot behind it INDETERMINATE (``applicability_issue_codes``); a plane before the lens and a plane only
    a beam beside it reaches stay decided (``test_tabulated_lens_applicability``)."""
    from test_tabulated_lens_applicability import _model, _tilted_project, _waist, beside_and_before_project
    from test_tabulated_thin_lens import ttl_project

    return {"tabulated_lens_outside_band": ttl_project(((450.0, 0.001),), model=_model(), targets=[_waist()]),
            "tabulated_lens_beyond_field_angle": _tilted_project(8.0),
            "tabulated_lens_beside_and_before": beside_and_before_project()}


#: A turn of a whole bench about an oblique axis (1, 2, 3) by 23 deg: every surface, beam and plane oblique to the design axes.
OBLIQUE_TURN = (math.cos(math.radians(11.5)), *(math.sin(math.radians(11.5)) * c / math.sqrt(14.0) for c in (1.0, 2.0, 3.0)))


def _turned(document: dict, turn: tuple[float, float, float, float] = OBLIQUE_TURN) -> dict:
    """``document`` with every component and free observation plane turned by ``turn`` about the design origin."""
    from local_helpers import quat_multiply

    w, x, y, z = turn
    rot = [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
           [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
           [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]
    out = json.loads(json.dumps(document))
    poses = [c["nominal_pose"] for c in out["components"]] + [o["pose"] for o in out["observations"] if not o.get("device_instance_id")]
    for pose in poses:
        p = pose["position_mm"]
        pose["position_mm"] = [sum(rot[i][j] * p[j] for j in range(3)) for i in range(3)]
        pose["quaternion_wxyz"] = list(quat_multiply(turn, pose["quaternion_wxyz"]))
    return out


def _oblique_cases() -> dict[str, dict]:
    """PV-F1: beams crossing observation planes that are not square to a design axis. A beam 3 deg off +X to a plane 150 mm
    away tilted 10 deg further (no optics: the ray / plane intersection and k0 OPL alone); the catalog wedge prism with two
    lines and a plane 150 mm behind it facing the mean exit direction (the physics evidence's c5_wedge); and the oblique
    window / rotary attenuator, the coating + polarization chain and the elliptical two-arm interferometer turned as a
    whole by 23 deg about (1, 2, 3)."""
    from local_helpers import plane, project, source
    from test_coating_tables_and_phases import _quaternion

    beam, tilt = math.radians(3.0), math.radians(13.0)
    d = (math.cos(beam), -math.sin(beam), 0.0)
    facing = (math.cos(tilt), -math.sin(tilt), 0.0)
    free = project([source(position=(0.0, 0.0, 0.0), wavelength_nm=633.0, waist_mm=0.5,
                           quaternion=_quaternion(x_axis=(-d[1], d[0], 0.0), z_axis=d))],
                   [plane("P", tuple(150.0 * c for c in d), _quaternion(x_axis=(-facing[1], facing[0], 0.0), z_axis=facing))],
                   [{"target_id": "phase", "metric": "phase_rad", "observation_id": "P", "minimum": -4.0, "maximum": 4.0, "unit": "rad"},
                    {"target_id": "power", "metric": "power_W", "observation_id": "P", "minimum": 0.0, "unit": "W"}])
    return {"oblique_plane_free_beam": free, "wedge_prism_two_lines": _wedge_case(),
            "turned_rated_oblique_window_rotary_nd": _turned(_rated_oblique_rotary_case()),
            "turned_coatings_phases_polarization": _turned(_coating_and_polarization_project()),
            "turned_coherent_elliptical_interference": _turned(_coherent_elliptical_case())}


def _line_focus_cases() -> dict[str, dict]:
    """The catalog's rectangular cylindrical lens focusing a 0.5 mm beam to a line, captured by an off-centre pinhole, a
    turned slit and a wider pinhole at the focus (the truncation integrals of strongly astigmatic footprints: closed-form
    erf chord / edge integrals, principal-frame disk, turned rectangle), and that bench turned about an oblique axis."""
    from test_gaussian_truncation_astigmatic import line_focus_project

    return {"cylinder_line_focus": line_focus_project(), "turned_cylinder_line_focus": _turned(line_focus_project())}


def _wedge_case() -> dict:
    """The catalog wedge prism (N-BK7, entrance at normal incidence, exit face tilted) with a 633 nm + 532 nm source and a
    plane 150 mm behind the exit point facing the mean of the two exit directions (pose from the physics evidence's
    c5_wedge, PV-F1)."""
    from os_optics.local import load_public_catalog

    catalog = load_public_catalog(REAL_CATALOG)
    sku = "OS-OPT-PRISM-WEDGE-D25P4-W11P367-NBK7-UNC-350-2000-T5P555-CA22P86"
    along_x = [0.5, 0.5, 0.5, 0.5]
    laser = {"instance_id": "SRC", "optical_role": "source", "custom_part": {"custom_part_key": "laser-src", "description": "two-line laser (fixture)"},
             "nominal_pose": {"position_mm": [-50.0, 0.0, 0.0], "quaternion_wxyz": along_x},
             "source_model": {"model_kind": "GAUSSIAN_BEAM", "waist_radius_mm": 0.5, "waist_position_mm": 0.0, "m2": 1.0,
                              "polarization": {"kind": "LINEAR", "angle_deg": 0.0},
                              "spectral_lines": [{"wavelength_nm": 633.0, "power_w": 0.001}, {"wavelength_nm": 532.0, "power_w": 0.001}]}}
    prism = {"instance_id": "WP", "optical_role": "prism", "product": {"optical_sku": sku, "catalog_version": catalog.catalog_version},
             "nominal_pose": {"position_mm": [0.0, 0.0, 0.0], "quaternion_wxyz": along_x}}
    screen = {"observation_id": "P", "aperture": {"shape": "circle", "radius_mm": 12.5},
              "pose": {"position_mm": [151.80004623807028, -15.765260392002356, 0.0],
                       "quaternion_wxyz": [0.525619095911355, 0.525619095911355, 0.472995312887273, 0.472995312887273]}}
    targets = [{"target_id": f"power_{w}", "metric": "power_W", "observation_id": "P", "wavelength_nm": float(w), "minimum": 0.0, "unit": "W"}
               for w in (633, 532)]
    return {"schema": "opensci.project", "project_schema_version": "2.0", "design_intent": "OPTICAL_SYSTEM",
            "components": [laser, prism], "observations": [screen], "targets": targets}


def _coherent_elliptical_case() -> dict:
    """The two-arm interferometer with an elliptical source (complex Jones vectors, phase-shifted arms): coherent power,
    polarization overlap, visibility and phase difference from FMA-free complex dot products."""
    from os_optics.local import example_project_of_kind

    document = example_project_of_kind("two_beam_interference", REAL_CATALOG).payload()
    document["components"][0]["source_model"]["polarization"] = {"kind": "ELLIPTICAL", "orientation_deg": 20.0, "ellipticity_deg": -30.0}
    plane_id = document["observations"][0]["observation_id"]
    for target in document["targets"]:
        if target["metric"] == "polarization_overlap":
            target["minimum"] = 0.2  # (the arms' polarizations overlap by about 0.31)
        if target["metric"] == "intensity_balance":
            target["minimum"] = 0.0  # (the splitter's s and p reflectances differ)
    document["targets"] += [{"target_id": "coherent", "metric": "coherent_power_W", "observation_id": plane_id, "minimum": 0.0, "unit": "W"},
                            {"target_id": "overlap", "metric": "polarization_overlap", "observation_id": plane_id, "minimum": 0.0},
                            {"target_id": "phase", "metric": "phase_difference_rad", "observation_id": plane_id, "minimum": -4.0,
                             "maximum": 4.0}]
    return document


def _rated_oblique_rotary_case() -> dict:
    """Exposures at oblique incidence and a turned rotary attenuator (libm-free AOI, footprint, azimuth and 10^-OD): a beam
    3 mm off the wheel's centre (azimuth 90 deg) through a LINEAR_ROTARY ND turned 35 deg, then a CW-rated N-BK7 window tilted 30 deg (fixture
    rating, its value stated as a peak irradiance for linear light, with a test beam three times the beam's 1/e^2 diameter at
    the window -- larger than its footprint on either face: a threshold at least the rated value) with a utilization and a
    power target."""
    from declared_helpers import declared_component, nbk7, sequence, surface, with_models
    from local_helpers import plane, project, source
    from test_coating_tables_and_phases import _quaternion

    nd = declared_component("ND", "filter", "wheel", (-60.0, 0.0, 0.0))
    nd["selected_parameters"] = [{"semantic_key": "nd_rotation_deg", "value_kind": "DECIMAL", "value": "35", "unit_code": "deg"}]
    tilt = math.radians(30.0)
    window = declared_component("W", "window", "win", (20.0, 0.0, 0.0),
                                quaternion=_quaternion(x_axis=(0.0, 1.0, 0.0), z_axis=(math.cos(tilt), 0.0, math.sin(tilt))))
    targets = [{"target_id": "util", "metric": "power_rating_utilization", "device_instance_id": "W", "maximum": 1.0},
               {"target_id": "p", "metric": "power_W", "observation_id": "det", "minimum": 0.0001}]
    document = project([source(position=(-150.0, 0.0, 3.0), waist_mm=0.3, power_w=0.5), nd, window],
                       [plane("det", (80.0, 0.0, 3.0), radius_mm=20.0)], targets)
    wheel = {"model_id": "wheel", "model": {
        "model_kind": "NEUTRAL_DENSITY", "model_version": "1", "fidelity": "IDEAL_THIN_ELEMENT", "status": "SPECIFIED",
        "law": {"kind": "LINEAR_ROTARY", "od_start": "0.1", "od_end": "2.1", "arc_start_deg": "0", "arc_end_deg": "300"},
        "clear_radius_mm": "20", "edge_radius_mm": "22", "valid_band_nm": {"min_nm": "400", "max_nm": "1100", "status": "SPECIFIED"},
        "position_parameter": "nd_rotation_deg", "approximations": ["THIN_ELEMENT"]}}
    win = {"model_id": "win", "model": sequence([surface(1, "0"), surface(2, "3")], ["N-BK7"]),
           "power_ratings": [{"regime": "CW", "value": "500", "unit": "W/cm2", "wavelength_nm": "780", "value_definition": "PEAK",
                              "beam_diameter_mm": f"{3.0 * _beam_mm(0.3, 170.0, 780.0):.6f}", "beam_diameter_definition": "1/E2",
                              "polarization_condition": "linear", "status": "DECLARED", "basis": "fixture data"}]}
    return with_models(document, [wheel, win], [nbk7()])


def _beam_mm(waist_mm: float, path_mm: float, wavelength_nm: float) -> float:
    """A fixture source's 1/e^2 diameter ``path_mm`` of air from its waist: 2 w0 sqrt(1 + (z / z_R)^2)."""
    return 2.0 * waist_mm * math.sqrt(1.0 + (path_mm / (math.pi * waist_mm ** 2 / (wavelength_nm * 1e-6))) ** 2)


def _rated_conditions_case() -> dict:
    """Pulsed light (10 ns, 10 Hz, a 2 mm beam) on an N-BK7 window with ratings that state a test beam or a pulse count
    (fixture data, values stated as peaks): a test beam smaller than the beam (a threshold at most the rated value), one
    larger (at least), one whose unstated definition leaves the beam between its readings, one over 100 pulses without a
    protocol, with a utilization target. None states pulses per tested site, so none is verified: not decided."""
    from declared_helpers import declared_component, nbk7, sequence, surface, with_models
    from local_helpers import plane, project, source

    laser = source(position=(-200.0, 0.0, 0.0), waist_mm=1.0, power_w=0.5)
    laser["source_model"]["pulse"] = {"repetition_rate_hz": 10.0, "pulse_duration_s": 1e-8, "duration_definition": "FWHM"}
    targets = [{"target_id": "util", "metric": "power_rating_utilization", "device_instance_id": "W", "maximum": 1.0}]
    document = project([laser, declared_component("W", "window", "win", (0.0, 0.0, 0.0))], [plane("det", (60.0, 0.0, 0.0), radius_mm=20.0)],
                       targets)

    def rating(**extra) -> dict:
        return {"regime": "PULSED", "value": "5", "unit": "J/cm2", "wavelength_nm": "780", "pulse_duration_s": "0.00000001",
                "repetition_rate_hz": "10", "value_definition": "PEAK", "status": "DECLARED", "basis": "fixture data", **extra}

    win = {"model_id": "win", "model": sequence([surface(1, "0"), surface(2, "3")], ["N-BK7"]),
           "power_ratings": [rating(beam_diameter_mm="0.05", beam_diameter_definition="NOT_STATED"),
                             rating(value="0.5", beam_diameter_mm="5", beam_diameter_definition="1/E2"),
                             rating(beam_diameter_mm="1.5"), rating(pulse_count=100)]}
    return with_models(document, [win], [nbk7()])


def _rated_counts_case() -> dict:
    """Two pulsed sources (10 ns, 10 Hz) through one N-BK7 window, one that keeps pulsing (UNLIMITED) and one that sends 60
    pulses (from 60 to unboundedly many per site), with fixture ratings: undecidable -- 100 pulses with neither a protocol
    nor a value definition (not verifiable), 100-on-1 of a peak value (pulses per site undetermined), a typical value --
    and decidable -- a single pulse of a peak value and 50-on-1 of a value stated as the total over the test beam's 1/e^2
    area (threshold twice it), both for linear light with the beams' own 1/e^2 diameter at the window as their test beam,
    at most rated and exceeded by each pulse: the per-site pulse counts and the rated-value readings."""
    from declared_helpers import declared_component, nbk7, sequence, surface, with_models
    from local_helpers import plane, project, source

    pulse = {"repetition_rate_hz": 10.0, "pulse_duration_s": 1e-8, "duration_definition": "FWHM"}
    a = source("A", position=(-200.0, 0.0, 0.0), waist_mm=1.0, power_w=0.5)
    a["source_model"]["pulse"] = dict(pulse, total_pulses="UNLIMITED")
    b = source("B", position=(-200.0, 2.0, 0.0), waist_mm=1.0, power_w=0.5)
    b["source_model"]["pulse"] = dict(pulse, total_pulses=60)
    targets = [{"target_id": "util", "metric": "power_rating_utilization", "device_instance_id": "W", "maximum": 1.0}]
    document = project([a, b, declared_component("W", "window", "win", (0.0, 0.0, 0.0))], [plane("det", (60.0, 0.0, 0.0), radius_mm=20.0)],
                       targets)
    # (both beams' 1/e^2 diameter at the window, 200 mm from their 1 mm waists; both linear)
    stated = {"beam_diameter_mm": f"{_beam_mm(1.0, 200.0, 780.0):.6f}", "beam_diameter_definition": "1/E2",
              "polarization_condition": "linear"}

    def rating(**extra) -> dict:
        return {"regime": "PULSED", "value": "5", "unit": "J/cm2", "wavelength_nm": "780", "pulse_duration_s": "0.00000001",
                "repetition_rate_hz": "10", "status": "DECLARED", "basis": "fixture data", **extra}

    win = {"model_id": "win", "model": sequence([surface(1, "0"), surface(2, "3")], ["N-BK7"]),
           "power_ratings": [rating(pulse_count=100), rating(pulse_count=100, test_protocol="S_ON_1", value_definition="PEAK"),
                             rating(pulse_count=1, value="0.5", value_definition="PEAK", **stated), rating(status="TYPICAL"),
                             rating(value="0.05", pulse_count=50, test_protocol="S_ON_1", value_definition="TOTAL_PER_1E2_AREA",
                                    **stated)]}
    return with_models(document, [win], [nbk7()])


def _rated_left_out_only_case() -> dict:
    """A pulsed beam (10 ns, 10 Hz) crossing an uncoated N-BK7 window and, 60 mm beside it, a second window rated for that
    line (fixture data, a peak value) that only the light left out as negligible reaches: its conditions are compared with
    that light's line and pulse train, and its exposure is bounded by that light's diffraction limit, within the value; the
    rating states no pulse count (nor a test beam or polarization), so it is not verified and the target is not decided."""
    from declared_helpers import declared_component, nbk7, sequence, surface, with_models
    from local_helpers import plane, project, source

    laser = source(position=(-200.0, 0.0, 0.0), waist_mm=1.0, power_w=0.5)
    laser["source_model"]["pulse"] = {"repetition_rate_hz": 10.0, "pulse_duration_s": 1e-8, "duration_definition": "FWHM"}
    targets = [{"target_id": "util", "metric": "power_rating_utilization", "device_instance_id": "R", "maximum": 1.0}]
    document = project([laser, declared_component("W", "window", "win", (0.0, 0.0, 0.0)),
                        declared_component("R", "window", "rated", (0.0, 60.0, 0.0))],
                       [plane("det", (60.0, 0.0, 0.0), radius_mm=20.0)], targets)
    plate = sequence([surface(1, "0"), surface(2, "3")], ["N-BK7"])
    rating = {"regime": "PULSED", "value": "1000000", "unit": "J/cm2", "wavelength_nm": "780", "pulse_duration_s": "0.00000001",
              "repetition_rate_hz": "10", "value_definition": "PEAK", "status": "DECLARED", "basis": "fixture data"}
    return with_models(document, [{"model_id": "win", "model": plate}, {"model_id": "rated", "model": plate, "power_ratings": [rating]}],
                       [nbk7()])


def _rated_window_stack_case() -> dict:
    """Three uncoated N-BK7 windows in a row, the last one rated (fixture data, a peak value): the stack's faces
    reflect more than the sufficient all-orders series allows (A > 1), so its
    left-out light is bounded by the alternating series of its reflections (see validation/closed_returns.py)."""
    from declared_helpers import declared_component, nbk7, sequence, surface, with_models
    from local_helpers import plane, project, source

    targets = [{"target_id": "util", "metric": "power_rating_utilization", "device_instance_id": "W3", "maximum": 1.0}]
    document = project([source(position=(-200.0, 0.0, 0.0), waist_mm=1.0, power_w=0.5),
                        declared_component("W1", "window", "win", (0.0, 0.0, 0.0)),
                        declared_component("W2", "window", "win", (30.0, 0.0, 0.0)),
                        declared_component("W3", "window", "rated", (60.0, 0.0, 0.0))],
                       [plane("det", (120.0, 0.0, 0.0), radius_mm=20.0)], targets)
    plate = sequence([surface(1, "0"), surface(2, "3")], ["N-BK7"])
    rating = {"regime": "CW", "value": "1000000000000000", "unit": "W/cm2", "wavelength_nm": "780", "value_definition": "PEAK",
              "status": "DECLARED", "basis": "fixture data"}
    return with_models(document, [{"model_id": "win", "model": plate}, {"model_id": "rated", "model": plate, "power_ratings": [rating]}],
                       [nbk7()])


def _rated_untraced_case() -> dict:
    """A rated window reached only by a flat mirror coating's transmission (light the trace does not follow, followed to the
    surfaces by probe traces): its utilization is bounded, not a known 0 (UNKNOWN)."""
    from test_exposure_bounds import _mirror_window

    return _mirror_window("0.5", "0.5")


def _coating_and_polarization_project() -> dict:
    """An elliptical source, an angle-resolved coating with tabulated phases, a banded waveplate and polarizer."""
    from test_polarization_extensions import coating_and_polarization_project

    return coating_and_polarization_project()


def _tail_project(half_angle_deg: float) -> dict:
    """A 1 mW, w0 1 mm beam 2.2 mm beside a 0.5 mm detector at 40 mm whose normal is tilted 25 deg, with a 1 nW maximum: the
    Gaussian tail on the area arrives at 25 deg -- outside a 10 deg acceptance cone (a known zero, PASS), inside a 30 deg one
    (it may arrive, UNKNOWN)."""
    from local_helpers import project, source

    half = math.radians(25.0) / 2  # the plane frame (local +Z along +X) turned 25 deg about design Z
    w1, x1, y1, z1 = (0.5, 0.5, 0.5, 0.5)
    w2, z2 = math.cos(half), math.sin(half)
    quaternion = [float(format(v, ".15g")) for v in (w2 * w1 - z2 * z1, w2 * x1 - z2 * y1, w2 * y1 + z2 * x1, w2 * z1 + z2 * w1)]
    detector = {"observation_id": "DET", "pose": {"position_mm": [40.0, 0.0, 0.0], "quaternion_wxyz": quaternion},
                "aperture": {"shape": "circle", "radius_mm": 0.5}, "absorbing": True, "acceptance_half_angle_deg": half_angle_deg, "medium": "air"}
    return project([source(position=(0.0, 2.2, 0.0), wavelength_nm=633.0, waist_mm=1.0, power_w=0.001)], [detector],
                   [{"target_id": "det_max", "metric": "power_W", "observation_id": "DET", "maximum": 1e-9, "unit": "W"}])


def _native_splitter_cavity() -> dict:
    """A Fabry-Perot of two native plate splitters (R = 0.7): deep branches get compacted path ids, the run
    and its scene bind, and the network export refuses with a network code."""
    from test_path_ids import native_splitter_cavity

    return native_splitter_cavity("0.7")


def _declared_cases(reference: dict) -> dict[str, dict]:
    """Declared optical models: the reference design with its lens as a
    declared copy (no catalog component left), an air-spaced objective of one declared model, the same objective as a
    ``COMPOUND`` unit with an aperture stop, an ideal thin lens with an off-axis slit (OUT_OF_MODEL_SCOPE: a severe
    truncation), a plano-axicon (OUT_OF_MODEL_SCOPE: the Gaussian beam is undefined behind a cone; its power is traced)
    and a tabulated thin lens (WARNING: its unmodelled response may reach the plane)."""

    from declared_helpers import (
        compound_model,
        cylinder,
        declared_component,
        declared_project,
        doublet_model,
        flint,
        nbk7,
        objective_model,
        plano_convex_model,
        stop_model,
        thin_lens_model,
        with_models,
    )

    copied = declared_project(reference, REAL_CATALOG)
    base = json.loads(json.dumps(reference))
    base["components"] = base["components"][:1]
    base["targets"] = [{"target_id": "power", "metric": "power_W", "observation_id": "focal_plane", "minimum": 0.0003, "unit": "W"}]
    objective = json.loads(json.dumps(base))
    objective["components"].append(declared_component("OBJ", "lens", "objective"))
    objective = with_models(objective, [objective_model()], [nbk7(), flint()], design_intent="OPTICAL_SYSTEM")
    unit = json.loads(json.dumps(base))
    unit["components"].append(declared_component("OBJ", "lens", "unit"))
    unit = with_models(unit, [doublet_model(), plano_convex_model(), stop_model(opening_radius_mm="6", edge_radius_mm="10"),
                              compound_model("unit", [("L1", "doublet", (0, 0, 0), (1, 0, 0, 0)), ("STOP", "stop", (0, 0, 14.0), (1, 0, 0, 0)),
                                                      ("L2", "pcx", (0, 0, 25.0), (0.0, 1.0, 0.0, 0.0))], cylinder("22", "-1", "30"))],
                       [nbk7(), flint()], design_intent="OPTICAL_SYSTEM")
    thin = json.loads(json.dumps(base))
    thin["components"] += [declared_component("T", "lens", "thin"), declared_component("S", "aperture", "slit", (20.0, 0.0, 0.0))]
    thin = with_models(thin, [thin_lens_model(focal_length_mm="80"), stop_model("slit", opening_half_widths_mm=["0.2", "3"], opening_center_mm=["0.1", "0"],
                                                                               edge_half_widths_mm=["10", "10"])])
    from declared_helpers import sequence, surface

    axicon = json.loads(json.dumps(base))
    axicon["components"].append(declared_component("AX", "lens", "ax"))
    axicon = with_models(axicon, [{"model_id": "ax", "model": sequence([surface(1, "0"), surface(2, "5", linear_sag_coefficient="-0.2")], ["N-BK7"])}],
                         [nbk7()])
    tabulated = json.loads(json.dumps(base))
    tabulated["components"].append(declared_component("ML", "lens", "ml"))
    evidence = {"method": "fixture response", "tools": [{"name": "fixture", "version": "1"}], "source_data_sha256": "0" * 64,
                "fit_model": "fixture", "validation_summary": "fixture", "date": "2026-10-15"}
    tabulated = with_models(tabulated, [{"model_id": "ml", "model": {
        "model_kind": "TABULATED_THIN_LENS", "model_version": "1", "status": "DERIVED", "evidence": evidence,
        "rows": [{"wavelength_nm": "760", "focal_length_mm": "103", "transmittance": "0.85"},
                 {"wavelength_nm": "800", "focal_length_mm": "98", "transmittance": "0.9"}],
        "focal_interpolation": "LINEAR_IN_OPTICAL_POWER", "transmittance_interpolation": "LINEAR", "clear_radius_mm": "10",
        "edge_radius_mm": "12.7", "max_field_angle_deg": "5", "max_beam_radius_mm": "2", "validated_polarizations": ["ANY"],
        "supported_metrics": [{"metric": "transmittance", "abs_error": "0.05", "basis": "fixture"}]}}])
    return {"declared_copy": copied, "declared_objective": objective, "declared_compound_unit": unit, "declared_thin_lens_slit": thin,
            "declared_axicon": axicon, "declared_tabulated_thin_lens": tabulated, "declared_attenuator_ratings": _attenuator_ratings_case()}


def _attenuator_ratings_case() -> dict:
    """A pulsed two-line source (a single shot) through a position-dependent attenuator (gradient shifted by its position
    parameter) and a thin lens with a declared single-pulse power rating of a peak value (fixture data: the source's rate,
    the beam's 1/e^2 diameter at the lens, linear light), with a utilization and a two-colour overlap target."""

    from declared_helpers import declared_component, thin_lens_model, with_models
    from local_helpers import plane, project, source

    laser = source(position=(-100.0, 0.0, 0.0), waist_mm=0.5)
    model = laser["source_model"]
    del model["wavelength_nm"], model["power_w"]
    model["spectral_lines"] = [{"wavelength_nm": 532.0, "power_w": 0.002}, {"wavelength_nm": 540.0, "power_w": 0.001}]
    model["pulse"] = {"repetition_rate_hz": 1000.0, "pulse_duration_s": 1e-8, "duration_definition": "FWHM", "total_pulses": 1}
    nd = declared_component("ND", "filter", "nd", (-50.0, 0.0, 0.0))
    nd["selected_parameters"] = [{"semantic_key": "nd_offset_mm", "value_kind": "DECIMAL", "value": "2", "unit_code": "mm"}]
    targets = [{"target_id": "util", "metric": "power_rating_utilization", "device_instance_id": "T", "maximum": 1.0},
               {"target_id": "overlap", "metric": "geometric_overlap_ratio", "observation_id": "det", "wavelength_nm": 532.0,
                "wavelength_nm_b": 540.0, "minimum": 0.9}]
    document = project([laser, nd, declared_component("T", "lens", "thin")], [plane("det", (60.0, 0.0, 0.0), radius_mm=20.0)], targets)
    lens = thin_lens_model("thin", "100")
    lens["power_ratings"] = [{"regime": "PULSED", "value": "5", "unit": "J/cm2", "wavelength_nm": "532", "pulse_duration_s": "0.00000001",
                              "pulse_count": 1, "value_definition": "PEAK", "repetition_rate_hz": "1000",
                              "beam_diameter_mm": f"{_beam_mm(0.5, 100.0, 532.0):.6f}", "beam_diameter_definition": "1/E2",
                              "polarization_condition": "linear", "status": "DECLARED", "basis": "fixture data"}]
    attenuator = {"model_id": "nd", "model": {
        "model_kind": "NEUTRAL_DENSITY", "model_version": "1", "fidelity": "IDEAL_THIN_ELEMENT", "status": "SPECIFIED",
        "law": {"kind": "LINEAR_GRADIENT", "od_start": "0", "od_end": "1", "x_start_mm": "-10", "x_end_mm": "10"},
        "clear_radius_mm": "12", "edge_radius_mm": "12.7", "valid_band_nm": {"min_nm": "400", "max_nm": "700", "status": "SPECIFIED"},
        "position_parameter": "nd_offset_mm", "approximations": ["THIN_ELEMENT"]}}
    return with_models(document, [lens, attenuator])


def _beam_scope_cases(reference: dict) -> dict[str, dict]:
    """The v0.14 physics review's reproducers, built from the seed catalog release by query (no generated SKU is pinned): a
    window half over the beam its chief ray misses (R1), a plano-convex lens turned flat side first focusing an
    aberration-dominated spot (R2) and a window turned 70 deg (R3). Its opaque wall stops the beam. Only the
    control without that wall in ``json_api_cases`` reproduces the original untraced exit."""
    from decimal import Decimal

    from os_optics.local import load_public_catalog

    from local_helpers import quat_multiply

    catalog = load_public_catalog(REAL_CATALOG)
    ordered = sorted(catalog.products, key=lambda product: product.optical_sku)

    def covers(product, nm: int) -> bool:
        band = product.simulation_models[0].valid_band_nm
        return Decimal(band.min_nm) <= nm <= Decimal(band.max_nm)

    def uncoated(product) -> bool:
        return all(surface.coating_id is None for surface in product.simulation_models[0].surfaces)

    along_x, against_x = [0.5, 0.5, 0.5, 0.5], [0.5, 0.5, -0.5, -0.5]
    window = next(p for p in ordered if p.category.value == "WINDOW" and uncoated(p) and covers(p, 633) and covers(p, 780))
    model = window.simulation_models[0]
    edge, clear = float(model.edge_radius_mm), float(model.clear_radius_mm)
    thickness = float(Decimal(model.surfaces[-1].vertex_z_mm) - Decimal(model.surfaces[0].vertex_z_mm))

    def with_window(pose_position, quaternion, source_position, waist_mm, wavelength_nm) -> dict:
        document = json.loads(json.dumps(reference))
        document["components"][0]["nominal_pose"]["position_mm"] = source_position
        document["components"][0]["source_model"].update(waist_radius_mm=waist_mm, wavelength_nm=wavelength_nm)
        document["components"].append({"instance_id": "W", "optical_role": "window",
                                       "product": {"optical_sku": window.optical_sku, "catalog_version": catalog.catalog_version},
                                       "nominal_pose": {"position_mm": pose_position, "quaternion_wxyz": quaternion}})
        return document

    # R1: the chief ray passes 0.01 mm beside the window's edge; about half of the 1 mm beam goes through it
    partial = with_window([-100.0, edge + 0.01, 0.0], along_x, [-200.0, 0.0, 0.0], 1.0, 780.0)
    # R3: turned 70 deg about the vertical, entered inside its clear aperture close enough to the edge that the refracted
    # ray (any index 1.4 - 1.8) reaches the plane of the back face beyond the edge
    tilt = 70.0
    shortest_shift = thickness * math.tan(math.asin(math.sin(math.radians(tilt)) / 1.8))
    entry = (edge - shortest_shift + clear) / 2.0
    assert edge - shortest_shift < entry < clear
    half = math.radians(tilt) / 2.0
    tilted = list(quat_multiply(along_x, (math.cos(half), 0.0, math.sin(half), 0.0)))
    edge_exit = with_window([0.0, 0.0, 0.0], tilted, [-100.0, -entry * math.cos(math.radians(tilt)), 0.0], 0.1, 633.0)
    edge_exit["components"] = [c for c in edge_exit["components"] if c["instance_id"] != "L1"]
    edge_exit["observations"][0]["pose"]["position_mm"] = [100.0, 0.0, 0.0]
    edge_exit["observations"][0]["aperture"]["radius_mm"] = 200.0
    # Inspect the edge exit and affected observations directly, without a target.
    edge_exit["targets"] = []
    # R2: the shortest plano-convex lens (curved face = its first surface) turned flat side first, a beam at ~f/5.5
    lens = min((p for p in ordered if p.form.value == "PLANO_CONVEX_LENS" and covers(p, 780) and p.simulation_models[0].surfaces[0].radius_mm),
               key=lambda p: (Decimal(p.specifications.focal_length_mm.value), p.optical_sku))
    focal = float(Decimal(lens.specifications.focal_length_mm.value))
    aberrated = json.loads(json.dumps(reference))
    aberrated["components"][0]["source_model"]["waist_radius_mm"] = min(0.09 * focal, 0.3 * float(lens.simulation_models[0].clear_radius_mm))
    aberrated["components"][1]["product"]["optical_sku"] = lens.optical_sku
    aberrated["components"][1]["nominal_pose"]["quaternion_wxyz"] = against_x
    aberrated["observations"][0]["pose"]["position_mm"] = [3.0 * focal, 0.0, 0.0]
    aberrated["targets"] = [{"target_id": "spot", "metric": "beam_radius_mm", "observation_id": "focal_plane", "maximum": 10.0, "unit": "mm"},
                            {"target_id": "power", "metric": "power_W", "observation_id": "focal_plane", "minimum": 0.0, "unit": "W"}]
    return {"partial_interception": partial, "aberration_dominated": aberrated, "edge_exit": edge_exit,
            "double_ghost": _double_ghost(reference, window, catalog)}


def _double_ghost(reference: dict, window, catalog) -> dict:
    """Round-3 review F1: the uncoated window turned 10 deg in the beam, its ghost onto a second one turned 15 deg to it, and
    that window's reflection of the ghost onto an absorbing detector no traced beam reaches: the probe traces follow the
    ghost of the ghost there (UNKNOWN with its power)."""

    def unit(v):
        return [c / math.sqrt(sum(x * x for x in v)) for c in v]

    def reflect(d, n):
        k = 2.0 * sum(a * b for a, b in zip(d, n))
        return [a - k * b for a, b in zip(d, n)]

    def facing(n):  # the quaternion that turns the frame's +z onto n
        w, x, y, z = 1.0 + n[2], -n[1], n[0], 0.0
        norm = math.sqrt(w * w + x * x + y * y + z * z)
        return [w / norm, x / norm, y / norm, z / norm]

    t1, t2 = math.radians(10.0), math.radians(15.0)
    n1 = [math.cos(t1), math.sin(t1), 0.0]
    r1 = reflect([1.0, 0.0, 0.0], n1)
    w2 = [50.0 + 60.0 * r1[0], 60.0 * r1[1], 0.0]
    n2 = unit([-math.cos(t2) * r1[0] + math.sin(t2) * r1[1], -math.sin(t2) * r1[0] - math.cos(t2) * r1[1], 0.0])
    r2 = reflect(r1, n2)
    document = json.loads(json.dumps(reference))
    source = document["components"][0]
    source["nominal_pose"]["position_mm"] = [0.0, 0.0, 0.0]
    source["source_model"].update(waist_radius_mm=0.5, wavelength_nm=633.0)
    product = {"optical_sku": window.optical_sku, "catalog_version": catalog.catalog_version}
    document["components"] = [source] + [
        {"instance_id": iid, "optical_role": "window", "product": product, "nominal_pose": {"position_mm": pos, "quaternion_wxyz": facing(n)}}
        for iid, pos, n in (("W1", [50.0, 0.0, 0.0], n1), ("W2", w2, n2))]
    plane = document["observations"][0]
    plane["pose"] = {"position_mm": [w2[0] + 60.0 * r2[0], w2[1] + 60.0 * r2[1], 0.0], "quaternion_wxyz": facing(r2)}
    plane["aperture"] = {"shape": "circle", "radius_mm": 8.0, "center_offset_mm": [0.0, 0.0], "obstruction_radius_mm": 0.0}
    plane["absorbing"] = True
    document["observations"] = [plane]
    document["targets"] = [{"target_id": "ghost_max", "metric": "power_W", "observation_id": plane["observation_id"],
                            "maximum": 1e-9, "unit": "W"}]
    return document
