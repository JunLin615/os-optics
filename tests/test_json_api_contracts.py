"""Local JSON API contracts for analysis, evaluation, import, composition and network export."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest

from os_optics.local import json_api
from os_optics.local.prepared import PREPARED_EVALUATIONS

from catalog_store_helpers import REAL_CATALOG
from generate_fixtures import REQ_DIR


@pytest.fixture(autouse=True)
def installed_catalog():
    assert json_api.install_catalog(REAL_CATALOG.read_bytes())["ok"] is True


def network_cases() -> dict[str, dict]:
    """Engine requests exported as linear optical networks: the frozen mzi_window / hwp_pbs / interference_405_500
    requests, a Michelson and a two-source Hong-Ou-Mandel splitter, a Michelson with both ports and sub-micron positions
    (per-beam reference phases), and refusals (mixed wavelengths, gain, a PBS at normal incidence)."""
    from os_optics import ValidationRequest
    from os_optics import builders as B
    from os_optics.contracts import ProjectSnapshot

    from test_network_accuracy_and_scope import _hom_with_phase, _michelson_both_ports
    from test_network_export import _hom, _michelson

    cases = {name: json.loads((REQ_DIR / f"{name}.json").read_text(encoding="utf-8")) for name in ("mzi_window", "hwp_pbs", "interference_405_500",
                                                                                                    "multi_laser")}
    michelson = _michelson()
    cases["michelson"] = ValidationRequest(project=michelson.model_copy(update={"observations": michelson.observations[:1]})).model_dump(mode="json")
    cases["hom"] = ValidationRequest(project=_hom(45.0)).model_dump(mode="json")
    cases["michelson_both_ports"] = ValidationRequest(project=_michelson_both_ports(80.0003, 80.2501234, 50.0004, 70.0007)).model_dump(mode="json")
    cases["gain"] = ValidationRequest(project=_hom_with_phase(0.0)).model_dump(mode="json")
    cases["pbs_normal_incidence"] = ValidationRequest(project=ProjectSnapshot(
        components=(B.laser("L", wavelength_nm=633.0, waist_radius_mm=0.5, position=(0, 0, 20), direction=(1, 0, 0), power_W=1e-3),
                    B.pbs("P", position=(50, 0, 20), normal=(-1, 0, 0))),
        observations=(B.observation_plane("fwd", position=(100, 0, 20), normal=(1, 0, 0)),))).model_dump(mode="json")
    return cases


def _field_calls() -> dict[str, list]:
    """The pupil field and detector stages: the worked chain's spot, a ramp on pixels, a binary grating, a spot array, independent tones, a mask read from
    its file (its bytes as a JSON list of integers), the refusal above the scalar limit and a detector with a parameter left out. A transform is not bitwise the same across runtimes:
    these compare within 1e-9."""
    import io

    import numpy as np

    from test_modulator_chain import CAMERA, slm

    def grid(pixels: int, pitch: float, **more: object) -> dict:
        return {"wavelength_nm": 852.0, "focal_length_mm": 200.0, "sampling": {"pixel_count": [pixels, pixels], "pitch_mm": [pitch, pitch], **more}}

    spot = slm(1e-9, half=(0.1, 0.1), fft=2048)
    ramp = {**grid(128, 0.0125, fill_factor=1.0, fft_size=[512, 512]), "illumination": {"kind": "UNIFORM", "power_w": 1e-3},
            "mask": {"kind": "BLAZED_RAMP", "sin_theta": [8.52e-3, 0.0]}, "output": {"half_extent_mm": [2.0, 0.1], "include_field": True}}
    grating = {**grid(128, 0.0125, fill_factor=0.9, fft_size=[512, 512]), "illumination": {"kind": "UNIFORM", "power_w": 1e-3},
               "mask": {"kind": "BINARY_GRATING", "period_mm": 0.2, "axis": "X"}, "output": {"half_extent_mm": [2.0, 0.1]}}
    array = {**grid(64, 0.1, fft_size=[256, 256]), "aperture": {"shape": "CIRCLE", "diameter_mm": 6.0}, "illumination": {"kind": "UNIFORM", "power_w": 1e-3},
             "mask": {"kind": "SPOT_ARRAY", "spots": [{"u_mm": u, "v_mm": v} for u in (-0.3, 0.3) for v in (-0.3, 0.3)], "iterations": 10}}
    tones = {**grid(128, 0.05, fft_size=[512, 512]), "illumination": {"kind": "BEAMS", "composition": "INCOHERENT", "beams": [
        {"label": f"tone {i}", "power_w": 1e-3, "radius_mm": [1.2, 1.2], "direction_cosines": [i * 1e-3, 0.0]} for i in range(3)]}}
    above = {**grid(256, 0.2, fft_size=[512, 512]), "focal_length_mm": 100.0, "aperture": {"shape": "CIRCLE", "diameter_mm": 50.0}, "illumination": {"kind": "UNIFORM", "power_w": 1e-3},
             "output": {"half_extent_mm": [0.1, 0.1]}}
    buffer = io.BytesIO()
    np.savez(buffer, phase_rad=np.full((8, 8), 0.7), amplitude=np.full((8, 8), 0.5))
    data = buffer.getvalue()
    from_file = {**grid(8, 0.1, fft_size=[32, 32]), "illumination": {"kind": "UNIFORM", "power_w": 1e-3}, "output": {"include_field": True},
                 "mask": {"kind": "FILE", "file_name": "mask.npz", "sha256": hashlib.sha256(data).hexdigest(), "source": {"kind": "CUSTOMER_STATEMENT", "reference": "test mask"}}}
    field = json.loads(json.dumps(json_api_field(spot)))
    from local_helpers import plane, run
    from os_optics.results import load_run
    from test_acousto_optic import aod, bench, table

    handoff = load_run(run(bench(aod(efficiency=table()), [plane("PUPIL", (5.0, 0.0, 0.0), radius_mm=40.0)]))).handoff("PUPIL")
    tones_only = sorted(handoff["beams"], key=lambda beam: beam["chief_ray"]["uv_mm"][0])[1:4]
    deflector = {**grid(256, 0.01, fft_size=[1024, 1024]), "illumination": {"kind": "HANDOFF_BEAMS", "composition": "INCOHERENT", "path_ids": [beam["path_id"] for beam in tones_only]},
                 "output": {"center_uv_mm": [7.0, 0.0], "half_extent_mm": [2.0, 0.5]}}
    return {"field_deflector_tones": ["pupil_field", [deflector, None, json.loads(json.dumps(handoff))]], "field_from_file": ["pupil_field", [from_file, {"mask.npz": list(data)}]], "field_spot": ["pupil_field", [spot]], "field_ramp": ["pupil_field", [ramp]], "field_grating": ["pupil_field", [grating]], "field_array": ["pupil_field", [array]],
            "field_tones": ["pupil_field", [tones]], "field_above_limit": ["pupil_field", [above]],
            "field_refused": ["pupil_field", [{"wavelength_nm": 852.0}]],
            "field_detector": ["detector_response", [field, {**CAMERA, "pixel_count": [9, 9]}]],
            "field_detector_partial": ["detector_response", [field, {"pixel_pitch_mm": [0.0065, 0.0065], "fill_factor": 1.0, "pixel_count": [9, 9]}]],
            "field_detector_refused": ["detector_response", [field, {"bit_depth": 0}]],
            **_focal_calls()}


def _focal_calls() -> dict[str, list]:
    """The vector focal field: a rotationally symmetric pupil (Bessel reduction), a tilted one (grid transform) with a window and an
    invalid request. Quadratures and transforms compare within 1e-9."""

    def focus(**more: object) -> dict:
        body = {"wavelength_nm": 852.0, "objective": {"model": "IDEAL_APLANATIC", "numerical_aperture": 0.65, "focal_length_mm": 20.0},
                "illumination": {"kind": "GAUSSIAN", "power_w": 1e-3, "radius_mm": 10.0}, "polarization": {"kind": "LINEAR", "angle_deg": 0.0},
                "output": {"samples": 9}}
        body.update(more)
        return body

    tilted = focus(illumination={"kind": "GAUSSIAN", "power_w": 1e-3, "radius_mm": 10.0, "direction_cosines": [0.002, 0.0]},
                   objective={"model": "IDEAL_APLANATIC", "numerical_aperture": 0.5, "focal_length_mm": 20.0, "window": {"thickness_mm": 0.5, "refractive_index": 1.45}},
                   sampling={"theta_nodes": 24, "phi_nodes": 24, "grid_cells": 48}, polarization={"kind": "CIRCULAR", "handedness": "RIGHT"})
    return {"field_focal_symmetric": ["focal_field", [focus()]], "field_focal_tilted_window": ["focal_field", [tilted]],
            "field_focal_refused": ["focal_field", [{"wavelength_nm": 852.0}]]}


def json_api_field(request: dict) -> dict:
    from os_optics.local import json_api

    return json_api.pupil_field(request)


def _sensor_imaging_calls() -> dict[str, list]:
    """The tilted and decentred example lens at its axis and one side, at a low pupil density, and a request for an unknown plane."""

    folder = Path(__file__).resolve().parents[1] / "examples" / "sensor_imaging"
    project, request = (json.loads((folder / name).read_text(encoding="utf-8")) for name in ("project.json", "request.json"))
    request.update(fields=request["fields"][:2], pupil_samples=[33, 65],
                   convergence={"mtf_absolute": 0.05, "relative_illumination_absolute": 0.05})
    return {"sensor_imaging": ["sensor_imaging", [project, request]],
            "sensor_imaging_refused": ["sensor_imaging", [project, {**request, "observation_id": "nowhere"}]]}


def json_api_calls() -> dict[str, list]:
    """json_api entry points other than Project runs as
    ``{name: [function, args]}``: both prescription fixtures (mm and inch) and two refusals, every native component class
    built with real parameters plus two more designs and a refusal, ``native_components``, the pupil field and detector stages (``_field_calls``), exact sections of an imported
    unit (XZ with its SVG, YZ) and of a native unit, a catalog cube as a declared model, and ``inspect_optical_solids`` /
    ``check_project`` of placed declared lenses: two coincident (INVALID) and tilted near neighbours."""
    from local_helpers import project, plane, source
    from declared_helpers import declared_component, nbk7, sequence, surface, with_models
    from test_native_library import ALL_CLASSES

    fixtures = Path(__file__).resolve().parent / "fixtures" / "prescriptions"
    cooke = (fixtures / "cooke_triplet.csv").read_text(encoding="utf-8")
    inch = (fixtures / "doublet_singlet_inch.csv").read_text(encoding="utf-8")
    air_band = ("#! wavelengths_in = AIR\n#! temperature_c = 20\n#! pressure_pa = 101325\n"
                "#! wavelength_min_nm = 486.1327\n#! wavelength_max_nm = 656.2725\n")
    calls: dict[str, list] = {
        "import_cooke": ["import_prescription", [cooke, {"model_id": "cooke"}]],
        "import_air_band": ["import_prescription", [air_band + cooke, {"model_id": "fc"}]],
        "import_inch": ["import_prescription", [inch, {"model_id": "ds"}]],
        "import_refused_label": ["import_prescription", ["surface,radius,thickness,material,semi_diameter\nFl\u00e4che1,50,5,N-BK7,10\n"
                                                         "2,-50,5,,10\n", {}]],
        "import_refused_units": ["import_prescription", [inch, {"units": "mm"}]],
        "native_components": ["native_components", []],
        **_field_calls(),
        **_sensor_imaging_calls(),
    }
    native = json.loads(json.dumps(ALL_CLASSES))  # the native library's own cases, with a coating the seed catalog publishes
    native["plate.window"]["ar_coating"] = "AR_400-1100R0.01T0.99_AOI0-10"
    for class_id, parameters in native.items():
        calls[f"native_{class_id}"] = ["build_native_model", [class_id, parameters]]
    calls["native_achromat_shape_-2"] = ["build_native_model", ["lens.achromat", {**native["lens.achromat"], "crown_shape_factor": "-2"}]]
    calls["native_singlet_1064"] = ["build_native_model", ["lens.singlet", {"focal_length_mm": "25", "material": "N-SF11",
                                                                            "design_wavelength_nm": "1064", "diameter_mm": "12.7"}]]
    calls["native_refused"] = ["build_native_model", ["lens.achromat", {**native["lens.achromat"], "focal_length_mm": "40"}]]
    src = source(position=(-100.0, 0.0, 0.0), wavelength_nm=632.8, waist_mm=0.5)
    screen = [plane("scr", (100.0, 0.0, 0.0), radius_mm=100.0)]
    from os_optics.local import json_api

    assert json_api.install_catalog(REAL_CATALOG.read_bytes())["ok"] is True
    imported = json_api.import_prescription(cooke, {"model_id": "cooke", "into": project([src], screen), "instance_id": "OBJ"})["project"]
    calls["native_into_project"] = ["build_native_model", ["aperture.circular", native["aperture.circular"],
                                                           {"into": project([src], screen), "instance_id": "STOP", "position_mm": [50, 0, 0]}]]
    calls["section_import_xz_svg"] = ["optical_section", [imported, "OBJ", "XZ", True]]
    calls["section_import_yz"] = ["optical_section", [imported, "OBJ", "YZ", False]]
    relay = json_api.build_native_model("compound.relay_4f", native["compound.relay_4f"])
    relay_project = with_models(project([src, {**relay["component_template"], "instance_id": "RELAY",
                                               "nominal_pose": {"position_mm": [0.0, 0.0, 0.0], "quaternion_wxyz": [0.5, 0.5, 0.5, 0.5]}}],
                                        screen), [relay["optical_model"], *relay["member_models"]], relay["model_materials"], relay["model_coatings"])
    calls["section_native_relay"] = ["optical_section", [relay_project, "RELAY", "XZ", True]]
    # the layout of a design without a run (elements, planes, nominal beam axes and its GLB bytes): REVIEW2 D-4
    calls["layout_folded"] = ["project_layout", [json_api.example_project_document(folded=True)["project"]]]
    calls["layout_relay"] = ["project_layout", [relay_project]]
    calls["catalog_model_cube"] = ["catalog_model", ["OS-OPT-BS-CUBE-A10-R10T90-700-1100-NBK7-CA8"]]
    meniscus = {"model_id": "men", "model": sequence([surface(1, "0", radius="20", clear="9"), surface(2, "3", radius="25", clear="9")], ["N-BK7"])}
    biconvex = {"model_id": "bic", "model": sequence([surface(1, "0", radius="30", clear="9"), surface(2, "5", radius="-30", clear="9")], ["N-BK7"])}
    along_x = (0.5, 0.5, 0.5, 0.5)
    coincident = with_models(project([src, declared_component("M", "lens", "bic", (0, 0, 0), along_x),
                                      declared_component("B", "lens", "bic", (1.0, 0.0, 0.0), along_x)], screen), [biconvex], [nbk7()])
    calls["solids_invalid"] = ["inspect_optical_solids", [coincident]]
    calls["check_solids_invalid"] = ["check_project", [coincident]]
    for index, (dx, degrees) in enumerate(((5.5, 20.0), (6.5, 25.0), (4.0, 40.0))):
        half = math.radians(degrees) / 2  # the lens frame's turn, then a tilt about the lens's own X axis
        w1, x1, y1, z1 = along_x
        w2, x2, y2, z2 = (math.cos(half), math.sin(half), 0.0, 0.0)
        quaternion = tuple(float(format(v, ".15g")) for v in (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                                                               w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2))
        tilted = with_models(project([src, declared_component("M", "lens", "men", (0, 0, 0), along_x),
                                      declared_component("B", "lens", "bic", (dx, 0.3, 0.0), quaternion)], screen), [meniscus, biconvex], [nbk7()])
        calls[f"solids_tilted_{index}"] = ["inspect_optical_solids", [tilted]]
        calls[f"check_tilted_{index}"] = ["check_project", [tilted]]
    # a convex mirror's substrate holds its face (default) or is refused (a given thickness below the face's depth)
    convex = {"diameter_mm": "25.4", "reflectance": "1", "valid_band_nm": ["400", "1000"]}
    calls["native_convex_mirror"] = ["build_native_model", ["mirror.curved", {**convex, "focal_length_mm": "-6.5"}]]
    calls["native_convex_mirror_refused"] = ["build_native_model", ["mirror.curved", {**convex, "focal_length_mm": "-100",
                                                                                      "substrate_thickness_mm": "0.1"}]]
    # the network export checks the published models on the light it exports only: an unselected 800 nm source beside a
    # 600-700 nm retarder does not refuse the 633 nm export; selected, it does
    from test_network_project import retarder_two_source_project

    two_sources = retarder_two_source_project(("GOOD", 633, 0), ("OTHER", 800, 3))
    calls["network_selected_in_band"] = ["linear_optical_network", [two_sources, {"source_ids": ["GOOD"], "wavelength_nm": 633}]]
    calls["network_selected_out_of_band"] = ["linear_optical_network", [two_sources, {"source_ids": ["OTHER"], "wavelength_nm": 800}]]
    # A review can be edited and checked locally without importing the commercial client.
    from os_optics.local.bom_review import review_document

    lines = [{"line_id": "L1", "opensci_sku": "OS-OPT-TEST", "quantity": 1},
             {"line_id": "L2", "opensci_sku": "OS-MECH-TR-40", "quantity": 1}]
    review = {"status": "CHANGES_REQUIRED", "lines": [{**lines[0], "status": "OK"}, {**lines[1], "status": "NOT_ORDERABLE"}]}
    for label in ("bom_remove", "bom_extra_field"):
        edited = review_document({"lines": lines}, review, "00000000-0000-4000-8000-000000000116")
        if label == "bom_extra_field":
            edited["proposed_confirmation"]["confirmed_changes"]["decisions"][0]["quantity"] = 3
        calls[label] = ["check_bom_review", [{"lines": lines}, edited]]

    # the interop capability catalog (whole, one entry, an unknown id) and the paraxial analysis of declared lenses (BB1-02's
    # afocal pair, a collimation with a source, a refusal)
    from test_paraxial_analysis import _bb102_project

    calls["interop_catalog"] = ["interop_catalog", []]
    calls["interop_entry"] = ["interop_catalog", ["metasurface-virtual-element"]]
    calls["interop_unknown"] = ["interop_catalog", ["nope"]]
    bb102 = _bb102_project(200.0)
    calls["paraxial_afocal"] = ["paraxial_analysis", [bb102, {"components": ["L1", "L2"], "wavelength_nm": 780, "solve": "afocal"}]]
    calls["paraxial_collimate"] = ["paraxial_analysis", [bb102, {"components": ["L1"], "wavelength_nm": "780", "solve": "collimate",
                                                                 "source_id": "SRC"}]]
    thermal = {"temperatures_c": [-20, 20, 60], "expansion": {"material_cte_per_K": {"N-BK7": 7.1e-6}, "mount_cte_per_K": 23.6e-6},
               "first_order": {"components": ["L1", "L2"], "wavelength_nm": 780}, "evaluate": {}, "include_projects": True}
    calls["thermal_sweep"] = ["thermal_sweep", [bb102, thermal]]
    calls["thermal_refused"] = ["thermal_sweep", [bb102, {**thermal, "expansion": {"material_cte_per_K": {"N-SF11": 1e-6}}}]]
    calls["paraxial_refused"] = ["paraxial_analysis", [bb102, {"components": ["L9"], "wavelength_nm": 780}]]
    sourceless = {**bb102, "components": [c for c in bb102["components"] if c["optical_role"] != "source"], "targets": []}
    calls["paraxial_afocal_no_source"] = ["paraxial_analysis", [sourceless, {"components": ["L1", "L2"], "wavelength_nm": 780,
                                                                             "solve": "afocal"}]]
    # the cavity analysis: a stable two-mirror cavity with a stated input beam, an unstable one, a lens between plane mirrors, a refusal
    from declared_helpers import plano_convex_model
    from test_cavity_analysis import _lens_cavity, two_mirror_cavity

    calls["cavity_stable"] = ["cavity_analysis", [two_mirror_cavity("200", "300", 120.0), {"components": ["M1", "M2"], "wavelength_nm": 1064,
                                                                                           "input_beam": {"waist_radius_mm": 0.2, "waist_after_reference_mm": 40}}]]
    calls["cavity_unstable"] = ["cavity_analysis", [two_mirror_cavity("50", "50", 120.0), {"components": ["M1", "M2"], "wavelength_nm": 1064}]]
    calls["cavity_lens"] = ["cavity_analysis", [_lens_cavity(plano_convex_model("pcx"), 40.0, 130.0), {"components": ["M1", "L", "M2"], "wavelength_nm": 1064}]]
    calls["cavity_refused"] = ["cavity_analysis", [two_mirror_cavity("200", "300", 120.0), {"components": ["M1", "M1"], "wavelength_nm": 1064}]]
    # light injected through the first mirror: a mismatched beam split into Hermite-Gauss modes, bounded over every detuning (none stated), a scan
    calls["cavity_injected"] = ["cavity_analysis", [two_mirror_cavity("200", "300", 120.0), {
        "components": ["M1", "M2"], "wavelength_nm": 1064, "reflectances": {"M1": 0.98, "M2": 0.995}, "transmittances": {"M1": 0.019, "M2": 0.004},
        "input_beam": {"waist_radius_mm": 0.2, "waist_after_reference_mm": 40},
        "injection": {"power_w": 1.5, "beam": "INPUT_BEAM", "mode_order_max": 8, "scan": {"from_Hz": -3e8, "to_Hz": 3e8, "points": 31}},
        "targets": [{"target_id": "t", "quantity_id": "transmission", "minimum": 0.01}]}]]
    # a Project source traced to the input mirror, its own beam injected at a length offset from the resonance
    from test_cavity_injection import _fed as fed_cavity

    calls["cavity_source"] = ["cavity_analysis", [fed_cavity(), {"components": ["M1", "M2"], "wavelength_nm": 1064.0,
                                                                 "injection": {"source_id": "S", "beam": "SOURCE", "length_offset_nm": 50.0}}]]
    # the same source, part of its beam taken by a round absorbing plane beside its chief ray
    screened = fed_cavity()
    screened["observations"].append({"observation_id": "beside", "absorbing": True, "aperture": {"shape": "circle", "radius_mm": 12.0},
                                     "pose": {"position_mm": [-40.0, 12.1, 0.0], "quaternion_wxyz": screened["observations"][0]["pose"]["quaternion_wxyz"]}})
    calls["cavity_screened"] = ["cavity_analysis", [screened, {"components": ["M1", "M2"], "wavelength_nm": 1064.0,
                                                               "injection": {"source_id": "S", "beam": "SOURCE", "length_offset_nm": 50.0}}]]
    calls.update(composition_calls())
    calls.update(project_update_calls())
    calls.update(evaluation_calls())
    return calls


#: The selective-evaluation calls that are refusals (``evaluation_calls``).
EVALUATION_REFUSED = {"evaluate_excluded_refused", "evaluate_malformed_readings_refused", "evaluate_unknown_target_refused", "scene_glb_refused"}


#: Quantities of the example Project's image plane read without a target (``readings``): its power, radius and centroid, and
#: a source that is not one (refused alone).
FOCUS_READINGS = [{"reading_id": "power", "metric": "power_W", "observation_id": "focal_plane", "source_id": "SRC"},
                  {"reading_id": "radius", "metric": "beam_radius_mm", "observation_id": "focal_plane"},
                  {"reading_id": "centroid", "metric": "spot_centroid_u_mm", "observation_id": "focal_plane"},
                  {"reading_id": "stranger", "metric": "power_W", "observation_id": "focal_plane", "source_id": "NOPE"}]


def evaluation_calls() -> dict[str, list]:
    """Selective evaluations of a Project (``evaluate_project``) as a JSON host makes them: the default readings, the
    requirements of the example Project, one selected target of two, a source outside a declared lens's published band
    (its target undecided, the model-scope finding), a view with every pupil ray and the GLBs of both the default and
    full views; readings without a target: the example's beam, the same source outside and inside the lens's band read on
    the lens, and a pair of mutually incoherent sources no target pairs (``test_readings``). Also refuse an exclusion a
    requested capability needs, an unknown target and an invalid scene."""
    from test_readings import PAIR, SCOPED, _crossed_sources, _two_lines, reading

    from os_optics.local import json_api

    focus = json_api.example_project_document()["project"]
    all_rays = {"pupil_ray_selection": "ALL"}
    default_scene = json_api.evaluate_project(focus, ["view"])["optical_scene"]
    full_scene = json_api.evaluate_project(focus, ["view"], view_settings=all_rays)["optical_scene"]
    lens = json.loads((Path(__file__).resolve().parent / "fixtures" / "ideal_lens_band.project.json").read_text(encoding="utf-8"))
    lens["components"][0]["source_model"]["wavelength_nm"] = 1200
    lens["targets"] = [{"target_id": "spot", "metric": "spot_rms_mm", "observation_id": "early", "maximum": 1.0, "unit": "mm"}]
    return {
        "evaluate_readings": ["evaluate_project", [focus]],
        "evaluate_requirements": ["evaluate_project", [focus, ["readings", "requirements"]]],
        "evaluate_one_target": ["evaluate_project", [focus, None, None, ["spot_radius"]]],
        "evaluate_out_of_band": ["evaluate_project", [lens, ["readings", "requirements"]]],
        "evaluate_focus_readings": ["evaluate_project", [focus, None, None, None, None, None, FOCUS_READINGS]],
        "evaluate_scoped_readings": ["evaluate_project", [_two_lines(), ["readings", "requirements"], None, None, None, None, [
            *SCOPED, reading("ambiguous", "position_u_mm", observation_id="image")]]],
        "evaluate_pair_readings": ["evaluate_project", [_crossed_sources(1.0, declared=False), ["complete"], None, None, None, None, PAIR]],
        "evaluate_malformed_readings_refused": ["evaluate_project", [focus, None, None, None, None, None, [{"metric": "power_W"}]]],
        "evaluate_view": ["evaluate_project", [focus, ["view"], None, None, all_rays]],
        "scene_glb": ["optical_scene_glb", [default_scene]],
        "scene_glb_all": ["optical_scene_glb", [full_scene]],
        "scene_glb_refused": ["optical_scene_glb", [{"schema": "opensci.optical_simulation_scene"}]],
        "evaluate_excluded_refused": ["evaluate_project", [focus, ["record"], ["untraced_light"]]],
        "evaluate_unknown_target_refused": ["evaluate_project", [focus, None, None, ["nope"]]],
    }


def _prepared_sequence(documents):
    focus, moved, readings = documents["focus"], documents["moved"], documents["readings"]
    out = {"bound": json_api.evaluation_handles(2)}
    out["prepare_a"] = json_api.prepare_evaluation(focus)
    out["prepare_b"] = json_api.prepare_evaluation(focus)
    assert out["prepare_a"]["ok"] and out["prepare_b"]["ok"]
    a, b = out["prepare_a"]["handle"], out["prepare_b"]["handle"]
    out["requirements"] = json_api.evaluate_prepared(a, ["readings", "requirements"])
    out["fresh_requirements"] = json_api.evaluate_project(focus, ["readings", "requirements"])
    out["again"] = json_api.evaluate_prepared(a, ["readings", "requirements"])
    out["candidate"] = json_api.evaluate_prepared(a, ["readings"], None, None, None, moved)
    out["fresh_candidate"] = json_api.evaluate_project(moved, ["readings"])
    out["view"] = json_api.evaluate_prepared(a, ["view"], None, None, {"pupil_ray_selection": "ALL"})
    out["fresh_view"] = json_api.evaluate_project(moved, ["view"], None, None, {"pupil_ray_selection": "ALL"})
    out["read"] = json_api.evaluate_prepared(a, None, None, None, None, None, None, readings)
    out["fresh_read"] = json_api.evaluate_project(moved, None, None, None, None, None, readings)
    out["prepare_c"] = json_api.prepare_evaluation(focus)
    out["evicted"] = json_api.evaluate_prepared(b)
    out["cancel_idle"] = json_api.cancel_evaluation(a)
    out["release"] = json_api.release_evaluation(a)
    out["released"] = json_api.evaluate_prepared(a)
    out["listing"] = json_api.evaluation_handles()
    json_api.release_evaluation(out["prepare_c"]["handle"])
    json_api.evaluation_handles(4)
    text = json.dumps(out, sort_keys=True)
    for name, handle in (("<A>", a), ("<B>", b), ("<C>", out["prepare_c"]["handle"])):
        text = text.replace(handle, name)
    return json.loads(text)


def prepared_documents() -> dict[str, dict]:
    """The example Project on the installed catalog and the same Project with its
    lens moved 0.4 mm along the beam, with the readings asked of it."""
    from os_optics.local import example_project

    focus = example_project(REAL_CATALOG).payload()
    moved = json.loads(json.dumps(focus))
    next(c for c in moved["components"] if c["optical_role"] == "lens")["nominal_pose"]["position_mm"][0] += 0.4
    return {"focus": focus, "moved": moved, "readings": FOCUS_READINGS}


#: The Project update / freshness calls that are refusals (``project_update_calls``).
PROJECT_UPDATE_REFUSED = {"update_project_op_refused", "update_project_rejected", "update_project_changed", "update_project_transform_refused",
                          "update_project_set_value_refused", "read_project_value_refused"}


def project_update_calls() -> dict[str, list]:
    """Engine 0.9.0's calls the Designer makes for its Project edits (``update_project``: field operations, a rigid
    transform, a retried add and every refusal), the advisory warnings of ``check_project`` and ``run_freshness`` of a
    Local Validation record; on a catalog-free Project of a declared lens."""
    from declared_helpers import declared_component, nbk7, plano_convex_model, with_models
    from local_helpers import plane, project, source
    from os_optics.local import json_api

    doc = with_models(project([source(), declared_component("L1", "lens", "pcx")], [plane("out", (100.0, 0.0, 0.0))],
                              [{"target_id": "T", "metric": "beam_radius_mm", "observation_id": "out", "maximum": 5.0, "unit": "mm"}]),
                      [plano_convex_model("pcx")], [nbk7()])
    current = json_api.check_project(doc)["project_hash"]
    fields = [{"op": "set_source_model", "instance_id": "SRC", "changes": {"wavelength_nm": 1500.0}},
              {"op": "set_target", "target_id": "T", "changes": {"unit": "um"}},
              {"op": "set_retained_dof", "instance_id": "L1", "axis": "Rz", "control": "MANUAL"}]
    transform = {"op": "transform", "selector": {"ids": ["L1"]}, "rotation": {"axis": [0, 1, 0], "angle_deg": 37}, "translation_mm": [0, 0, 2.5],
                 "frame": {"component": "L1"}, "pivot": "selection_centroid"}
    extra = {**doc["observations"][0], "observation_id": "extra"}
    with_extra = json_api.update_project(doc, [{"op": "add_observation", "observation": extra}])["project"]
    record = json_api.run_project(doc)["local_validation"]
    moved = json_api.update_project(doc, [transform])["project"]
    return {
        "update_project_fields": ["update_project", [doc, fields, {"expected_project_hash": current}]],
        "update_project_axis_angle": ["update_project", [doc, [
            {"op": "set_component_pose", "instance_id": "L1", "rotation": {"axis": [1, 0, 0], "angle_deg": 0.02}},
            {"op": "set_observation_pose", "observation_id": "out", "rotation": {"axis": [1, -2, 3], "angle_deg": -37}},
        ]]],
        "update_project_transform": ["update_project", [doc, [transform, {"op": "set_design_intent", "design_intent": "OPTICAL_SYSTEM"}]]],
        "update_project_retry_add": ["update_project", [with_extra, [{"op": "add_observation", "observation": extra}]]],
        "update_project_op_refused": ["update_project", [doc, [fields[0], {"op": "remove_target", "target_id": "nope"}]]],
        "update_project_rejected": ["update_project", [doc, [{"op": "set_source_model", "instance_id": "SRC", "changes": {"waist_radius_mm": -1}}]]],
        "update_project_changed": ["update_project", [doc, fields, {"expected_project_hash": "0" * 64}]],
        "update_project_transform_refused": ["update_project", [doc, [{**transform, "selector": {"ids": ["NOPE"]}}]]],
        # any value by its stable-id address (os_optics.local.project_address): set, read through the component, refused
        "update_project_set_value": ["update_project", [doc, [{"op": "set_value", "address": "optical_models/pcx/model/surfaces/S1/radius_mm",
                                                               "value": "55"}]]],
        "update_project_set_value_refused": ["update_project", [doc, [{"op": "set_value", "address": "optical_models/pcx/model/surfaces/S9/radius_mm",
                                                                       "value": "55"}]]],
        "read_project_value": ["read_project_value", [doc, "components/L1/model/surfaces/S1/radius_mm"]],
        "read_project_value_refused": ["read_project_value", [doc, "components/L9/nominal_pose"]],
        "check_project_warnings": ["check_project", [json_api.update_project(doc, fields)["project"]]],
        "run_freshness_current": ["run_freshness", [doc, record]],
        "run_freshness_historical": ["run_freshness", [moved, record]],
    }


#: The composition calls that are refusals (``json_api_calls``).
COMPOSITION_REFUSED = {"ws_import_stale_base", "ws_replace_deleted_refused", "ws_replace_enclosing_after_nested_deletion_refused",
                       "ws_replace_nested_with_lacked_members_added_refused", "ws_replace_nested_reserved_own_member_refused",
                       "ws_replace_defining_a_used_definition_differently_refused"}


def composition_calls() -> dict[str, list]:
    """The composition calls with real modules: init with a module descriptor, imports at an identity, a rotated and
    an arbitrary placement, coordinated rotations (a quarter turn, 37 degrees about a tilted axis in a group frame with a
    pivot, a quaternion in a component frame, a 270 degree turn without op_id), selection, groups, a batch, replacements
    (also of a composed module's instance), export / re-import of a composed workspace, status, history, a recorded
    validation and two refusals. Every reply carries the resulting workspace, so
    byte-identical replies mean byte-identical Projects and workspace digests in both runtimes."""

    import math as _math

    from composition_helpers import FOLD_DESCRIPTOR, LENS_DESCRIPTOR, fold_module, lens_module, project_of, screen, system_with_laser

    from os_optics.local import json_api

    def ok(reply):
        assert reply["ok"], reply
        return reply

    fold_ws = ok(json_api.workspace_init(fold_module(), {"module": FOLD_DESCRIPTOR}))["workspace"]
    fold = ok(json_api.workspace_export_module(fold_ws, FOLD_DESCRIPTOR))["module"]
    lens50 = ok(json_api.workspace_export_module(ok(json_api.workspace_init(lens_module("50"), {"module": LENS_DESCRIPTOR}))["workspace"],
                                                 LENS_DESCRIPTOR))["module"]
    lens60 = ok(json_api.workspace_export_module(ok(json_api.workspace_init(lens_module("60"), {"module": LENS_DESCRIPTOR}))["workspace"],
                                                 LENS_DESCRIPTOR))["module"]
    parent = system_with_laser()
    rebind = {"rebind": {"SRC": "LASER"}}
    half = _math.sqrt(0.5)
    calls: dict[str, list] = {"ws_init": ["workspace_init", [fold_module(), {"module": FOLD_DESCRIPTOR}]],
                              "ws_export": ["workspace_export_module", [fold_ws, FOLD_DESCRIPTOR]]}
    first = {"instance_key": "fa", "fixtures": rebind, "op_id": "imp-fa"}
    calls["ws_import"] = ["workspace_import", [parent, fold, first]]
    ws = ok(json_api.workspace_import(parent, fold, first))["workspace"]
    second = {"instance_key": "fb", "fixtures": rebind, "op_id": "imp-fb",
              "placement": {"position_mm": [0.0, 200.0, 0.0], "quaternion_wxyz": [half, 0.0, 0.0, half]}}
    calls["ws_import_quarter_turn"] = ["workspace_import", [ws, fold, second]]
    ws = ok(json_api.workspace_import(ws, fold, second))["workspace"]
    tilted = {"instance_key": "foc", "fixtures": rebind, "op_id": "imp-foc",
              "placement": {"position_mm": [0.3, 120.7, -0.2], "quaternion_wxyz": [0.7064, 0.0123, -0.0217, 0.7072]}}
    tilted["placement"]["quaternion_wxyz"] = [c / _math.sqrt(sum(v * v for v in tilted["placement"]["quaternion_wxyz"]))
                                              for c in tilted["placement"]["quaternion_wxyz"]]
    calls["ws_import_arbitrary_placement"] = ["workspace_import", [ws, lens50, tilted]]
    ws = ok(json_api.workspace_import(ws, lens50, tilted))["workspace"]
    calls["ws_import_retry"] = ["workspace_import", [ws, lens50, tilted]]
    calls["ws_import_stale_base"] = ["workspace_import", [ws, lens50, {**tilted, "op_id": "imp-again", "instance_key": "fd",
                                                                       "expected_base": "0" * 64}]]
    calls["ws_select"] = ["workspace_select", [ws, {"instances": ["fa", "fb"], "groups": ["fb"], "ids": ["LASER", "foc_L1"]}]]
    group = {"group_id": "g", "members": {"instances": ["fb"]}, "frame": {"instance": "fb"}, "op_id": "grp"}
    calls["ws_group_create"] = ["workspace_group_create", [ws, group]]
    ws = ok(json_api.workspace_group_create(ws, group))["workspace"]
    rotate = {"selector": {"groups": ["g"]}, "rotation": {"axis": [0.2, 0.3, 1.0], "angle_deg": 37.0}, "translation_mm": [1.0, 2.0, -0.5],
              "frame": {"group": "g"}, "pivot": {"point_mm": [3.0, -4.0, 1.5]}, "op_id": "rot37"}
    calls["ws_transform_37deg_group_frame"] = ["workspace_transform", [ws, rotate]]
    calls["ws_transform_quarter_turn_centroid"] = ["workspace_transform", [ws, {"selector": {"instances": ["fb"]}, "op_id": "q",
                                                                                "rotation": {"axis": [0, 0, 1], "angle_deg": -90},
                                                                                "pivot": "selection_centroid"}]]
    calls["ws_transform_quaternion_component_frame"] = ["workspace_transform", [ws, {
        "selector": {"ids": ["foc_L1", "foc_FOCUS"]}, "rotation": {"quaternion_wxyz": [0.9998477, 0.0174524, 0.0, 0.0]},
        "frame": {"component": "foc_L1"}, "pivot": "frame_origin", "op_id": "tip"}]]
    calls["ws_transform_overlap"] = ["workspace_transform", [ws, {"selector": {"instances": ["fb"]}, "translation_mm": [0.0, -200.0, 0.0]}]]
    moved = ok(json_api.workspace_transform(ws, rotate))["workspace"]
    calls["ws_batch"] = ["workspace_batch", [moved, {"op_id": "b", "operations": [
        {"kind": "group_add", "request": {"group_id": "g", "members": {"ids": ["foc_L1"]}}},
        {"kind": "transform", "request": {"selector": {"groups": ["g"]}, "rotation": {"axis": [1, 1, 1], "angle_deg": 0.25}}},
        {"kind": "group_dissolve", "request": {"group_id": "fa"}}]}]]
    calls["ws_replace"] = ["workspace_replace_instance", [moved, lens60, {"instance_key": "foc", "fixtures": rebind, "op_id": "rep"}]]
    composed = ok(json_api.workspace_export_module(moved, {"module_id": "composed", "title": "Composed layout", "fixtures": [
        {"object_kind": "COMPONENT", "object_id": "LASER", "role": "TEST_SOURCE", "default_action": "REMOVE"}]}))["module"]
    host = system_with_laser((-100.0, 0.0, 400.0))
    composed_import = {"instance_key": "sys", "fixtures": {"rebind": {"LASER": "LASER"}},
                       "placement": {"position_mm": [0.0, 0.0, 400.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}}
    calls["ws_import_composed"] = ["workspace_import", [host, composed, composed_import]]
    # replacing an instance of a composed module replaces its nested instances (parent_instance)
    sys_ws = ok(json_api.workspace_import(host, composed, composed_import))["workspace"]
    calls["ws_replace_composed"] = ["workspace_replace_instance", [sys_ws, composed, {"instance_key": "sys", "fixtures": {"rebind": {"LASER": "LASER"}}}]]
    # no op_id: always applied, recorded under an id generated from the journal; a turn whose quaternion is written with w >= 0
    calls["ws_transform_without_op_id"] = ["workspace_transform", [moved, {"selector": {"instances": ["fb"]}, "rotation": {"axis": [0, 0, 1], "angle_deg": 270},
                                                                           "pivot": "selection_centroid"}]]
    calls["ws_status"] = ["workspace_status", [moved]]
    calls["ws_history"] = ["workspace_history", [moved, {"op_id": "rot37"}]]
    record = json_api.run_project(moved["project"])["local_validation"]
    calls["ws_record_validation"] = ["workspace_record_validation", [moved, {"local_validation": record}]]
    # a member deleted from the Project stays an edit of its instance: status, the refused and the discarding
    # replacement, and the member added back
    without_mirror = {**ws["project"], "components": [c for c in ws["project"]["components"] if c["instance_id"] != "fa_M1"]}
    calls["ws_update_project_deleting_a_member"] = ["workspace_update_project", [ws, {"project": without_mirror, "op_id": "del"}]]
    deleted = ok(json_api.workspace_update_project(ws, {"project": without_mirror, "op_id": "del"}))["workspace"]
    calls["ws_status_after_deletion"] = ["workspace_status", [deleted]]
    calls["ws_replace_deleted_refused"] = ["workspace_replace_instance", [deleted, fold, {"instance_key": "fa", "fixtures": rebind}]]
    calls["ws_replace_deleted_discarded"] = ["workspace_replace_instance", [deleted, fold, {"instance_key": "fa", "fixtures": rebind,
                                                                                            "discard_edits": True, "op_id": "back"}]]
    calls["ws_update_project_re_adding"] = ["workspace_update_project", [deleted, {"project": ws["project"], "op_id": "undo"}]]
    # the rest of the instance moved as a whole, then the member added back: an edit (its digest no longer matches)
    shift = {"selector": {"instances": ["fa"]}, "translation_mm": [0.0, 0.0, -30.0], "op_id": "mv"}
    calls["ws_transform_after_deletion"] = ["workspace_transform", [deleted, shift]]
    shifted = ok(json_api.workspace_transform(deleted, shift))["workspace"]
    mirror = next(c for c in ws["project"]["components"] if c["instance_id"] == "fa_M1")
    readd = {**shifted["project"], "components": [*shifted["project"]["components"], mirror]}
    calls["ws_update_project_re_adding_after_move"] = ["workspace_update_project", [shifted, {"project": readd, "op_id": "readd"}]]
    # an edited member brought back onto its import digest by a move of the whole instance: still an edit
    lowered = ok(json_api.workspace_transform(ws, {"selector": {"ids": ["fa_M1"]}, "translation_mm": [0.0, 0.0, -10.0], "op_id": "low"}))["workspace"]
    calls["ws_transform_edited_member_back"] = ["workspace_transform", [lowered, {"selector": {"instances": ["fa"]}, "translation_mm": [0.0, 0.0, 10.0],
                                                                                  "op_id": "up"}]]
    # a retained test source deleted: no port names it as its beam reference
    retained = ok(json_api.workspace_import(parent, fold, {"instance_key": "fr", "fixtures": {"policy": "retain_all"},
                                                           "placement": {"position_mm": [0.0, 0.0, 50.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}}))["workspace"]
    no_source = {**retained["project"], "components": [c for c in retained["project"]["components"] if c["instance_id"] != "fr_SRC"],
                 "targets": [t for t in retained["project"]["targets"] if t["target_id"] != "fr_T_OUT"]}
    calls["ws_status_deleted_beam_reference"] = ["workspace_status", [ok(json_api.workspace_update_project(retained, {"project": no_source}))["workspace"]]]
    # a module whose component and observation plane share an id: one digest each (with its kind)
    same_id = fold_module()
    same_id["observations"].append(screen("M1", (0.0, 30.0, 0.0), radius_mm=10.0))
    same_id_module = ok(json_api.workspace_export_module(ok(json_api.workspace_init(same_id, {"module": FOLD_DESCRIPTOR}))["workspace"], {}))["module"]
    calls["ws_import_same_id_members"] = ["workspace_import", [parent, same_id_module, {"instance_key": "fs", "fixtures": rebind, "op_id": "imp-fs"}]]
    same_ws = ok(json_api.workspace_import(parent, same_id_module, {"instance_key": "fs", "fixtures": rebind}))["workspace"]
    no_plane = {**same_ws["project"], "observations": [o for o in same_ws["project"]["observations"] if o["observation_id"] != "fs_M1"]}
    calls["ws_update_project_deleting_a_same_id_member"] = ["workspace_update_project", [same_ws, {"project": no_plane, "op_id": "del-fs"}]]
    # a nested instance replaced on its own by a revision adding a plane: its enclosing instance records the plane as
    # added; the plane deleted or edited is an edit of the enclosing instance too (refused, then discarded)
    extra = fold_module()
    extra["observations"].append(screen("EXTRA", (0.0, 70.0, 0.0), (half, -half, 0.0, 0.0), radius_mm=15.0))
    fold_r3 = ok(json_api.workspace_export_module(ok(json_api.workspace_init(extra, {"module": {**FOLD_DESCRIPTOR, "revision": "r3"}}))["workspace"],
                                                  {}))["module"]
    nested_ws = ok(json_api.workspace_replace_instance(sys_ws, fold_r3, {"instance_key": "sys_fa", "fixtures": rebind}))["workspace"]
    calls["ws_replace_nested_adding_a_member"] = ["workspace_replace_instance", [sys_ws, fold_r3, {"instance_key": "sys_fa", "fixtures": rebind,
                                                                                                   "op_id": "nested-r3"}]]
    calls["ws_status_nested_added_member"] = ["workspace_status", [nested_ws]]
    calls["ws_transform_enclosing_after_nested_replacement"] = ["workspace_transform", [nested_ws, {"selector": {"instances": ["sys"]},
                                                                                                    "translation_mm": [0.0, 0.0, 10.0], "op_id": "mv-sys"}]]
    no_extra = {**nested_ws["project"], "observations": [o for o in nested_ws["project"]["observations"] if o["observation_id"] != "sys_fa_EXTRA"]}
    nested_deleted = ok(json_api.workspace_update_project(nested_ws, {"project": no_extra}))["workspace"]
    enclosing = {"instance_key": "sys", "fixtures": {"rebind": {"LASER": "LASER"}}}
    calls["ws_replace_enclosing_after_nested_deletion_refused"] = ["workspace_replace_instance", [nested_deleted, composed, enclosing]]
    calls["ws_replace_enclosing_after_nested_deletion_discarded"] = ["workspace_replace_instance", [nested_deleted, composed, {
        **enclosing, "discard_edits": True, "op_id": "discard-sys"}]]
    edited_extra = json.loads(json.dumps(nested_ws["project"]))
    next(o for o in edited_extra["observations"] if o["observation_id"] == "sys_fa_EXTRA")["aperture"]["radius_mm"] = 9.0
    nested_edited = ok(json_api.workspace_update_project(nested_ws, {"project": edited_extra}))["workspace"]
    calls["ws_replace_enclosing_after_nested_edit_discarded"] = ["workspace_replace_instance", [nested_edited, composed, {
        **enclosing, "discard_edits": True}]]
    # a nested revision lacking the monitor plane and its target: the nested record keeps them as lacked; added back they
    # are members added to it (its replacement refused, then discarded)
    no_monitor = fold_module()
    no_monitor["observations"] = [o for o in no_monitor["observations"] if o["observation_id"] != "MON"]
    no_monitor["targets"] = [t for t in no_monitor["targets"] if t["target_id"] != "T_MON_CENTER"]
    fold_rm = ok(json_api.workspace_export_module(ok(json_api.workspace_init(no_monitor, {"module": {**FOLD_DESCRIPTOR, "revision": "rm",
                                                                                                      "requirements": []}}))["workspace"], {}))["module"]
    calls["ws_replace_nested_lacking_members"] = ["workspace_replace_instance", [sys_ws, fold_rm, {"instance_key": "sys_fa", "fixtures": rebind,
                                                                                                  "op_id": "nested-rm"}]]
    lacked_ws = ok(json_api.workspace_replace_instance(sys_ws, fold_rm, {"instance_key": "sys_fa", "fixtures": rebind}))["workspace"]
    monitor = [o for o in sys_ws["project"]["observations"] if o["observation_id"] == "sys_fa_MON"]
    monitor_target = [t for t in sys_ws["project"]["targets"] if t["target_id"] == "sys_fa_T_MON_CENTER"]
    back_project = {**lacked_ws["project"], "observations": [*lacked_ws["project"]["observations"], *monitor],
                    "targets": [*lacked_ws["project"]["targets"], *monitor_target]}
    calls["ws_update_project_adding_back_lacked_members"] = ["workspace_update_project", [lacked_ws, {"project": back_project, "op_id": "add-mon"}]]
    lacked_back = ok(json_api.workspace_update_project(lacked_ws, {"project": back_project}))["workspace"]
    calls["ws_replace_nested_with_lacked_members_added_refused"] = ["workspace_replace_instance", [lacked_back, fold, {"instance_key": "sys_fa",
                                                                                                                     "fixtures": rebind}]]
    calls["ws_replace_nested_with_lacked_members_added_discarded"] = ["workspace_replace_instance", [lacked_back, fold, {
        "instance_key": "sys_fa", "fixtures": rebind, "discard_edits": True, "op_id": "back-r1"}]]
    # the enclosing instance rotated as a whole, then an unedited nested instance replaced by its own revision: its
    # members keep their exact content
    turned = ok(json_api.workspace_transform(sys_ws, {"selector": {"instances": ["sys"]}, "rotation": {"axis": [1, 1, 0], "angle_deg": 37.0},
                                                      "frame": {"instance": "sys"}}))["workspace"]
    calls["ws_replace_nested_same_revision_after_rotation"] = ["workspace_replace_instance", [turned, fold, {"instance_key": "sys_fb",
                                                                                                            "fixtures": rebind, "op_id": "same-fb"}]]
    # a deleted plane of a composed module whose id lies in its nested instance's namespace stays reserved
    own = ok(json_api.workspace_import(system_with_laser(), fold, {"instance_key": "a", "fixtures": rebind}))["workspace"]
    own_project = json.loads(json.dumps(own["project"]))
    own_project["observations"].append(screen("a_Z", (0.0, 70.0, 0.0), (half, -half, 0.0, 0.0), radius_mm=15.0))
    own = ok(json_api.workspace_update_project(own, {"project": own_project}))["workspace"]
    own_module = ok(json_api.workspace_export_module(own, {"module_id": "own", "title": "Fold and a plane", "fixtures": [
        {"object_kind": "COMPONENT", "object_id": "LASER", "role": "TEST_SOURCE", "default_action": "REMOVE"}]}))["module"]
    z_ws = ok(json_api.workspace_import(host, own_module, {"instance_key": "z", "fixtures": {"rebind": {"LASER": "LASER"}}}))["workspace"]
    z_ws = ok(json_api.workspace_update_project(z_ws, {"project": {**z_ws["project"], "observations": [
        o for o in z_ws["project"]["observations"] if o["observation_id"] != "z_a_Z"]}}))["workspace"]
    with_z = fold_module()
    with_z["observations"].append(screen("Z", (0.0, 70.0, 0.0), (half, -half, 0.0, 0.0), radius_mm=15.0))
    fold_rz = ok(json_api.workspace_export_module(ok(json_api.workspace_init(with_z, {"module": {**FOLD_DESCRIPTOR, "revision": "rz"}}))["workspace"],
                                                  {}))["module"]
    calls["ws_replace_nested_reserved_own_member_refused"] = ["workspace_replace_instance", [z_ws, fold_rz, {"instance_key": "z_a", "fixtures": rebind,
                                                                                                           "discard_edits": True}]]
    # a revision changing values far below 1 (pulse duration, power, a power target's minimum) reaches the Project; after
    # a rotation the plane the revision has unchanged keeps its exact turned content
    from local_helpers import source as gaussian_source

    def pulsed(revision, duration_s, power_w, minimum_w):
        src = gaussian_source("SRC", (-50.0, 0.0, 0.0), wavelength_nm=1064.0, waist_mm=0.5, power_w=power_w)
        src["source_model"]["pulse"] = {"repetition_rate_hz": 80000000.0, "pulse_duration_s": duration_s, "duration_definition": "FWHM"}
        project = project_of([src], [screen("MON", (50.0, 0.0, 0.0), radius_mm=10.0)],
                             [{"target_id": "T_P", "metric": "power_W", "observation_id": "MON", "minimum": minimum_w, "source_id": "SRC"}])
        pulsed_ws = ok(json_api.workspace_init(project, {"module": {"module_id": "pulsed", "title": "Pulsed source", "revision": revision}}))["workspace"]
        return ok(json_api.workspace_export_module(pulsed_ws, {}))["module"]

    pulsed_r1, pulsed_r2 = pulsed("r1", 1e-13, 1e-10, 1e-11), pulsed("r2", 1e-12, 9e-10, 5e-10)
    p_ws = ok(json_api.workspace_import(parent, pulsed_r1, {"instance_key": "p", "placement": {"position_mm": [0.0, 0.0, 300.0],
                                                                                              "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}}))["workspace"]
    calls["ws_replace_small_value_revision"] = ["workspace_replace_instance", [p_ws, pulsed_r2, {"instance_key": "p", "op_id": "p-r2"}]]
    p_turned = ok(json_api.workspace_transform(p_ws, {"selector": {"instances": ["p"]}, "rotation": {"axis": [1, 1, 0], "angle_deg": 37.0},
                                                      "frame": {"instance": "p"}}))["workspace"]
    calls["ws_replace_small_value_revision_after_rotation"] = ["workspace_replace_instance", [p_turned, pulsed_r2, {"instance_key": "p"}]]
    # a nested instance moved on its own by 0.2 um (an edit of the enclosing instance), discarded exactly
    nudged = ok(json_api.workspace_transform(sys_ws, {"selector": {"instances": ["sys_fa"]}, "translation_mm": [0.0, 0.0, 2e-7]}))["workspace"]
    calls["ws_replace_discarding_a_tiny_move"] = ["workspace_replace_instance", [nudged, composed, {**enclosing, "discard_edits": True}]]
    # three levels: the middle instance replaced by a revision whose fold lacks the monitor plane; the fold, unedited,
    # back at its own revision
    nest_ws = ok(json_api.workspace_import(system_with_laser(), composed, {"instance_key": "c", "fixtures": {"rebind": {"LASER": "LASER"}}}))["workspace"]
    nest = ok(json_api.workspace_export_module(nest_ws, {"module_id": "nest", "title": "Nest", "fixtures": [
        {"object_kind": "COMPONENT", "object_id": "LASER", "role": "TEST_SOURCE", "default_action": "REMOVE"}]}))["module"]
    d_ws = ok(json_api.workspace_import(host, nest, {**composed_import, "instance_key": "d"}))["workspace"]
    lacking_fa = ok(json_api.workspace_replace_instance(moved, fold_rm, {"instance_key": "fa", "fixtures": rebind}))["workspace"]
    composed_rm = ok(json_api.workspace_export_module(lacking_fa, {"module_id": "composed", "title": "Composed layout", "revision": "c3",
                                                                   "fixtures": [{"object_kind": "COMPONENT", "object_id": "LASER",
                                                                                 "role": "TEST_SOURCE", "default_action": "REMOVE"}]}))["module"]
    middle = {"instance_key": "d_c", "fixtures": {"rebind": {"LASER": "LASER"}}}
    calls["ws_replace_middle_lacking_nested_members"] = ["workspace_replace_instance", [d_ws, composed_rm, {**middle, "op_id": "d-c3"}]]
    d_lacking = ok(json_api.workspace_replace_instance(d_ws, composed_rm, middle))["workspace"]
    calls["ws_replace_nested_back_at_its_revision"] = ["workspace_replace_instance", [d_lacking, fold, {"instance_key": "d_c_fa", "fixtures": rebind}]]
    # a definition of the instance that the system's own mirror uses: kept with the instance, reported
    shared = json.loads(json.dumps(ws["project"]))
    own_mirror = json.loads(json.dumps(next(c for c in shared["components"] if c["instance_id"] == "fa_M1")))
    own_mirror["instance_id"] = "U1"
    own_mirror["nominal_pose"]["position_mm"] = [0.0, 0.0, -500.0]
    shared["components"].append(own_mirror)
    next(c for c in shared["model_coatings"] if c["coating_id"].startswith("FA_"))["bands"][0]["reflectance"] = "0.9"
    shared_ws = ok(json_api.workspace_update_project(ws, {"project": shared}))["workspace"]
    fold_rb = ok(json_api.workspace_export_module(ok(json_api.workspace_init(fold_module(mirror_model_id="fold-mirror-b", reflectance="0.95"), {
        "module": {**FOLD_DESCRIPTOR, "revision": "rb"}}))["workspace"], {}))["module"]
    calls["ws_status_kept_definitions"] = ["workspace_status", [shared_ws]]
    calls["ws_replace_keeping_definitions_others_use"] = ["workspace_replace_instance", [shared_ws, fold_rb, {"instance_key": "fa", "fixtures": rebind,
                                                                                                            "op_id": "fa-rb"}]]
    # the same without the coating edit: replacing the instance by its own revision changes nothing (its model and coating
    # are the ones the Project has); with the edit, the revision defines the coating differently (refused)
    used = json.loads(json.dumps(ws["project"]))
    used["components"].append(own_mirror)
    used_ws = ok(json_api.workspace_update_project(ws, {"project": used}))["workspace"]
    calls["ws_replace_by_its_revision_while_definitions_are_used_outside"] = ["workspace_replace_instance", [used_ws, fold, {
        "instance_key": "fa", "fixtures": rebind, "op_id": "fa-r1"}]]
    calls["ws_replace_defining_a_used_definition_differently_refused"] = ["workspace_replace_instance", [shared_ws, fold, {
        "instance_key": "fa", "fixtures": rebind, "discard_edits": True}]]
    # the kept definitions once the system's mirror is gone: additions to the instance
    kept_ws = ok(json_api.workspace_replace_instance(used_ws, fold_rb, {"instance_key": "fa", "fixtures": rebind}))["workspace"]
    unused = {**kept_ws["project"], "components": [c for c in kept_ws["project"]["components"] if c["instance_id"] != "U1"]}
    calls["ws_update_project_leaving_kept_definitions_unused"] = ["workspace_update_project", [kept_ws, {"project": unused, "op_id": "drop-u1"}]]
    # a composed module exported while its instance keeps definitions for the module's own mirror: imported, the nested
    # instance keeps them the same way, replacing it by its own revision changes nothing and its enclosing instance
    # stays unedited
    bench = ok(json_api.workspace_export_module(kept_ws, {"module_id": "bench", "title": "Bench", "revision": "x1", "fixtures": [
        {"object_kind": "COMPONENT", "object_id": "LASER", "role": "TEST_SOURCE", "default_action": "REMOVE"}]}))["module"]
    bench_import = {"instance_key": "k", "fixtures": {"rebind": {"LASER": "LASER"}},
                    "placement": {"position_mm": [0.0, 0.0, 600.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}}
    calls["ws_import_module_keeping_nested_definitions"] = ["workspace_import", [parent, bench, {**bench_import, "op_id": "bench"}]]
    k_ws = ok(json_api.workspace_import(parent, bench, bench_import))["workspace"]
    calls["ws_replace_nested_keeping_definitions_by_its_revision"] = ["workspace_replace_instance", [k_ws, fold_rb, {
        "instance_key": "k_fa", "fixtures": rebind, "op_id": "k-fa-rb"}]]
    k_same = ok(json_api.workspace_replace_instance(k_ws, fold_rb, {"instance_key": "k_fa", "fixtures": rebind}))["workspace"]
    calls["ws_status_after_nested_replacement_keeping_definitions"] = ["workspace_status", [k_same]]
    # a nested instance whose members were all deleted turns with its enclosing instance; replaced, its members are
    # where the turn puts them
    fa_ids = {e["parent_id"] for e in next(i for i in sys_ws["instances"] if i["instance_key"] == "sys_fa")["id_map"]
              if e["kind"] in ("COMPONENT", "OBSERVATION", "TARGET")}
    emptied = {**sys_ws["project"], **{name: [x for x in sys_ws["project"][name] if x[ident] not in fa_ids]
                                       for name, ident in (("components", "instance_id"), ("observations", "observation_id"),
                                                           ("targets", "target_id"))}}
    emptied_ws = ok(json_api.workspace_update_project(sys_ws, {"project": emptied}))["workspace"]
    turn_sys = {"selector": {"instances": ["sys"]}, "rotation": {"axis": [1, 1, 0], "angle_deg": 37.0}, "translation_mm": [0.0, 0.0, 10.0],
                "frame": {"instance": "sys"}, "op_id": "turn-sys"}
    calls["ws_transform_enclosing_with_an_emptied_nested_instance"] = ["workspace_transform", [emptied_ws, turn_sys]]
    turned_emptied = ok(json_api.workspace_transform(emptied_ws, turn_sys))["workspace"]
    calls["ws_replace_emptied_nested_after_enclosing_turn"] = ["workspace_replace_instance", [turned_emptied, fold, {
        "instance_key": "sys_fa", "fixtures": rebind, "discard_edits": True}]]
    # after the enclosing instance turned as a whole: a nested instance replaced by a revision moving its mirror (the
    # enclosing record names the object and placement it had), back at its revision, and an edit discarded at it
    sys_turned = ok(json_api.workspace_transform(sys_ws, {"selector": {"instances": ["sys"]}, "rotation": {"axis": [1, 1, 0], "angle_deg": 37.0},
                                                          "frame": {"instance": "sys"}}))["workspace"]
    shifted = fold_module()
    next(c for c in shifted["components"] if c["instance_id"] == "M1")["nominal_pose"]["position_mm"][1] += 1.0
    fold_r2m = ok(json_api.workspace_export_module(ok(json_api.workspace_init(shifted, {"module": {**FOLD_DESCRIPTOR, "revision": "r2m"}}))["workspace"],
                                                   {}))["module"]
    calls["ws_replace_nested_changing_a_member_after_a_turn"] = ["workspace_replace_instance", [sys_turned, fold_r2m, {
        "instance_key": "sys_fb", "fixtures": rebind, "op_id": "fb-r2m"}]]
    changed = ok(json_api.workspace_replace_instance(sys_turned, fold_r2m, {"instance_key": "sys_fb", "fixtures": rebind}))["workspace"]
    calls["ws_status_nested_revision_named"] = ["workspace_status", [changed]]
    calls["ws_replace_nested_back_after_a_turn"] = ["workspace_replace_instance", [changed, fold, {"instance_key": "sys_fb", "fixtures": rebind,
                                                                                                   "op_id": "fb-back"}]]
    nudged = json.loads(json.dumps(sys_turned["project"]))
    next(c for c in nudged["components"] if c["instance_id"] == "sys_fb_M1")["nominal_pose"]["position_mm"][2] += 1.0
    nudged_ws = ok(json_api.workspace_update_project(sys_turned, {"project": nudged}))["workspace"]
    calls["ws_replace_nested_discarding_after_a_turn"] = ["workspace_replace_instance", [nudged_ws, fold, {
        "instance_key": "sys_fb", "fixtures": rebind, "discard_edits": True, "op_id": "fb-discard"}]]
    # definitions sys and sys_fa keep for the system's own mirror (sys replaced by a revision whose fold fa lacks them),
    # left once the mirror is gone: replacing sys_fa with discard_edits removes them from the Project and from every
    # record, so sys_fa takes its first revision again
    moved_rb = ok(json_api.workspace_replace_instance(moved, fold_rb, {"instance_key": "fa", "fixtures": rebind}))["workspace"]
    composed_rb = ok(json_api.workspace_export_module(moved_rb, {"module_id": "composed", "title": "Composed layout", "revision": "cb",
                                                                 "fixtures": [{"object_kind": "COMPONENT", "object_id": "LASER",
                                                                               "role": "TEST_SOURCE", "default_action": "REMOVE"}]}))["module"]
    sys_used = json.loads(json.dumps(sys_ws["project"]))
    sys_mirror = json.loads(json.dumps(next(c for c in sys_used["components"] if c["instance_id"] == "sys_fa_M1")))
    sys_mirror["instance_id"] = "U1"
    sys_mirror["nominal_pose"]["position_mm"] = [0.0, 0.0, -500.0]
    sys_used["components"].append(sys_mirror)
    sys_kept = ok(json_api.workspace_replace_instance(ok(json_api.workspace_update_project(sys_ws, {"project": sys_used}))["workspace"], composed_rb,
                                                      enclosing))["workspace"]
    sys_left = ok(json_api.workspace_update_project(sys_kept, {"project": {**sys_kept["project"], "components": [
        c for c in sys_kept["project"]["components"] if c["instance_id"] != "U1"]}}))["workspace"]
    calls["ws_replace_nested_releasing_kept_definitions"] = ["workspace_replace_instance", [sys_left, fold_rb, {
        "instance_key": "sys_fa", "fixtures": rebind, "discard_edits": True, "op_id": "fa-release"}]]
    released = ok(json_api.workspace_replace_instance(sys_left, fold_rb, {"instance_key": "sys_fa", "fixtures": rebind, "discard_edits": True}))["workspace"]
    calls["ws_replace_nested_after_kept_definitions_left"] = ["workspace_replace_instance", [released, fold, {
        "instance_key": "sys_fa", "fixtures": rebind, "op_id": "fa-r1-again"}]]
    return calls


def test_local_json_api_entry_points():
    calls = json_api_calls()
    replies = {}
    for name, (function, args) in calls.items():
        reply = getattr(json_api, function)(*args)
        if function == "optical_scene_glb" and reply["ok"]:
            assert reply["files"]["optical_scene.glb"].startswith(b"glTF"), name
        replies[name] = reply
    assert replies["bom_remove"]["ok"] and [line["line_id"] for line in replies["bom_remove"]["confirmation"]["lines"]] == ["L1"]
    assert replies["bom_extra_field"]["error"]["code"] == "PART_LIST_INVALID"
    assert replies["bom_extra_field"]["error"]["details"]["fields"] == ["quantity"]
    # test_modulator_chain derives the reference values for the worked chain.
    assert replies["field_ramp"]["status"] == "OK" and replies["field_above_limit"]["status"] == "PARTIAL"
    assert replies["field_deflector_tones"]["status"] == "OK" and replies["field_deflector_tones"]["spots"][0]["u_mm"] == pytest.approx(6.55385, rel=1e-5)
    assert replies["field_from_file"]["power"]["after_mask_W"] == pytest.approx(0.25e-3, rel=1e-9)
    assert replies["field_above_limit"]["quantities"]["focal_irradiance"]["reason"] == "NA_ABOVE_SCALAR_LIMIT"
    assert replies["field_tones"]["composition"] == "INCOHERENT_SUM" and replies["field_tones"]["array"]["spot_count"] == 3
    assert replies["field_spot"]["power"]["window_W"] + replies["field_spot"]["power"]["higher_orders_W"] == pytest.approx(1e-9, rel=1e-9)
    camera = replies["field_detector"]
    assert camera["status"] == "OK" and camera["unavailable_quantities"] == [] and camera["quantities"]["snr"]["values"][4][4] == pytest.approx(134.5, rel=0.02)
    assert "photons" in replies["field_detector_partial"]["unavailable_quantities"]
    assert {t["status"] for f in replies["sensor_imaging"]["fields"] for t in f["traces"]} == {"LIT"}
    refused = {"sensor_imaging_refused", "import_refused_label", "import_refused_units", "native_refused", "check_solids_invalid", "native_convex_mirror_refused", "field_refused", "field_detector_refused", "field_focal_refused",
               "network_selected_out_of_band", "interop_unknown", "paraxial_refused", "thermal_refused", "cavity_refused", *COMPOSITION_REFUSED, *PROJECT_UPDATE_REFUSED,
               "bom_extra_field", *EVALUATION_REFUSED}
    assert not any(replies[name]["ok"] for name in refused)
    # (a transform that makes two bodies overlap is applied, and its check names the overlap)
    check = replies["ws_transform_overlap"]["result"]["check"]
    assert (check["ok"], [p["code"] for p in check["new_problems"]]) == (False, ["OPTICAL_BODIES_OVERLAP"])
    assert all(replies[name]["ok"] for name in calls if name not in refused and not name.startswith("check_tilted"))
    assert replies["solids_invalid"]["status"] == "INVALID" and replies["section_import_xz_svg"]["svg"].startswith("<svg")
    assert replies["import_refused_label"]["error"]["problems"][0]["code"] == "VALUE_INVALID"
    assert replies["import_refused_units"]["error"]["problems"][0]["code"] == "UNITS_CONFLICT"
    band = replies["import_air_band"]["report"]["wavelength_band_nm"]
    assert (band["min_nm"], band["max_nm"]) == ("486.266176", "656.450687")
    # (an answered analysis completed, the unstable cavity too: its quantities outside the model say so themselves)
    assert replies["cavity_stable"]["execution"]["outcome"] == "COMPLETED" and replies["cavity_unstable"]["execution"]["outcome"] == "COMPLETED"
    assert replies["cavity_refused"]["error"]["code"] == "CAVITY_ANALYSIS_INVALID"
    assert replies["cavity_injected"]["arrays"]["injection"]["power_budget"]["injected_W"] == 1.5
    assert replies["cavity_source"]["arrays"]["injection"]["traced_arrival"]["arriving_W"] == 2.0
    assert replies["cavity_screened"]["arrays"]["injection"]["traced_arrival"]["screen"]["surface_id"] == "observation/beside"
    # (selective evaluations: what each computed, decided and refused)
    assert replies["evaluate_readings"]["targets"] == [] and replies["evaluate_readings"]["monitors"][0]["quantity_state"] == "NOT_COMPUTED"
    assert {t["target_id"]: t["assessment"] for t in replies["evaluate_requirements"]["targets"]} == {"focus_position": "MET", "spot_radius": "MET"}
    assert [t["target_id"] for t in replies["evaluate_one_target"]["evaluation"]["targets_not_evaluated"]] == ["focus_position"]
    assert [t["assessment"] for t in replies["evaluate_out_of_band"]["targets"]] == ["INDETERMINATE"]
    assert [i["code"] for i in replies["evaluate_out_of_band"]["model_scope_issues"]] == ["MODEL_WAVELENGTH_OUTSIDE_BAND"]
    read = {name: {r["reading_id"]: r for r in replies[f"evaluate_{name}_readings"]["readings"]} for name in ("focus", "scoped", "pair")}
    assert [r["quantity"]["state"] for r in list(read["focus"].values())[:3]] == ["BOUNDED", "KNOWN", "KNOWN"]
    assert read["focus"]["stranger"]["refusal"]["code"] == "UNKNOWN_SOURCE_REFERENCE"
    assert {k: r["quantity"]["state"] for k, r in read["scoped"].items() if "quantity" in r} == {
        "out": "OUT_OF_MODEL_SCOPE", "in": "KNOWN", "out_radius": "OUT_OF_MODEL_SCOPE"}
    assert read["scoped"]["ambiguous"]["refusal"]["code"] == "READING_AMBIGUOUS"
    assert read["pair"]["fringe_visibility"]["quantity"]["value"] == 0.0 and read["pair"]["beam_crossing_angle_deg"]["quantity"]["value"] == pytest.approx(1.0)
    view = replies["evaluate_view"]
    assert view["optical_scene"]["engine_run"]["result_hash"]["digest"] == view["identity"]["result_hash"] and not view["evaluation"]["complete"]
    assert replies["scene_glb"]["files"] != replies["scene_glb_all"]["files"]
    assert replies["scene_glb_refused"]["error"]["code"] == "INPUT_INVALID"
    assert replies["evaluate_excluded_refused"]["error"]["code"] == "EXCLUDED_CAPABILITY_REQUIRED"
    assert replies["evaluate_unknown_target_refused"]["error"]["code"] == "UNKNOWN_TARGET"


def test_prepared_evaluations_match_fresh_evaluations_and_expire():
    PREPARED_EVALUATIONS.clear()
    try:
        replies = _prepared_sequence(prepared_documents())
    finally:
        PREPARED_EVALUATIONS.clear()

    def without_handle(reply: dict) -> dict:
        return {k: v for k, v in reply.items() if k not in {"handle", "reuse", "notices"}}

    assert without_handle(replies["requirements"]) == replies["fresh_requirements"]
    assert without_handle(replies["again"]) == replies["fresh_requirements"] and "beam_trace" in replies["again"]["reuse"]["reused"]
    assert without_handle(replies["candidate"]) == replies["fresh_candidate"]
    assert without_handle(replies["view"]) == replies["fresh_view"] and "optical_scene" in replies["view"]
    assert without_handle(replies["read"]) == replies["fresh_read"]
    assert [r["quantity"]["state"] if "quantity" in r else r["refusal"]["code"] for r in replies["read"]["readings"]] == [
        "BOUNDED", "KNOWN", "KNOWN", "UNKNOWN_SOURCE_REFERENCE"]
    assert [(n["code"], n["handle"]) for n in replies["prepare_c"]["notices"]] == [("EVALUATION_HANDLE_EVICTED", "<B>")]
    assert replies["evicted"]["error"]["problems"][0]["context"] == {"handle": "<B>", "reason": "EVICTED"}
    assert replies["released"]["error"]["problems"][0]["context"] == {"handle": "<A>", "reason": "RELEASED"}
    assert replies["cancel_idle"]["cancelled"] is False and [row["handle"] for row in replies["listing"]["handles"]] == ["<C>"]


def test_network_export_hashes_and_refusals():
    codes = {}
    for name, document in network_cases().items():
        reply = json_api.linear_optical_network(document)
        codes[name] = reply["contract_hash"] if reply["ok"] else reply["error"]["problems"][0]["code"]
    assert codes["multi_laser"] == "MIXED_WAVELENGTHS" and all(len(codes[n]) == 64 for n in ("mzi_window", "hwp_pbs", "michelson", "hom",
                                                                                           "michelson_both_ports"))
    assert (codes["gain"], codes["pbs_normal_incidence"]) == ("NETWORK_NOT_PASSIVE", "POLARIZING_NORMAL_INCIDENCE")
