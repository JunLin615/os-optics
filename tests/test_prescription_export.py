"""Sequential prescription export (os-optics#199, #204): Project -> SurfaceTable -> .zmx, with its report.

The round trips use the repository's .zmx fixtures: P0 = import(file), Z = export(P0), P1 = import(Z). P0 and P1 must hold
the same optics (surface table, models, materials, system aperture, image plane, environment), the same first-order
properties and traced rays, and export(P1) must be Z byte for byte. The reader that reopens Z is the engine's own; the
negative cases check that each unsupported feature is refused by name and that no text is written for it.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

from os_optics.cli import main
from os_optics.local import json_api, load_public_catalog
from os_optics.local.paraxial import paraxial_analysis
from os_optics.local.system_aperture import trace_system_pupil
from os_optics.prescription import WRITE_FORMATS, export_prescription, extract_surface_table, read_prescription_project
from os_optics.prescription.zmx_writer import air_wavelength_um, curvature_text
from os_optics.prescription.ir import air_to_vacuum_nm, reciprocal
from decimal import Decimal

FIXTURES = Path(__file__).parent / "fixtures" / "zmx"
MICROSCOPE = FIXTURES / "microscope-glasses.json"
ZOOM = FIXTURES / "zoom" / "US20130335830_Example01P.zmx"
D_LINE = 587.721865  # vacuum nm of the d line (587.5618 nm in standard air)


@pytest.fixture(scope="module")
def microscope():
    return load_public_catalog(MICROSCOPE)


@pytest.fixture(scope="module")
def zoom_catalog():
    return load_public_catalog(FIXTURES / "zoom" / "catalog.json")


@pytest.fixture(scope="module")
def projects(microscope, zoom_catalog):
    return {
        "5000548a": (read_prescription_project(FIXTURES / "5000548a.zmx", catalog=microscope), microscope),
        "US04384765-1": (read_prescription_project(FIXTURES / "US04384765-1.zmx", catalog=microscope), microscope),
        "zoom": (read_prescription_project(ZOOM, catalog=zoom_catalog), zoom_catalog),
    }


def _reopen(text: str, catalog, tmp_path: Path, name: str = "export.zmx"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8", newline="")
    return read_prescription_project(path, catalog=catalog)


def _without_descriptions(project) -> dict:
    data = copy.deepcopy(project.payload())
    for model in data.get("optical_models") or ():
        model.pop("display_name", None)
    for component in data["components"]:
        (component.get("custom_part") or {}).pop("description", None)
    return data


CASES = [("5000548a", None), ("US04384765-1", None), ("zoom", "config-1"), ("zoom", "config-2"), ("zoom", "config-3")]


@pytest.mark.parametrize(("name", "configuration"), CASES)
def test_fixture_round_trip_reproduces_the_project(projects, tmp_path, name, configuration):
    p0, catalog = projects[name]
    exported = export_prescription(p0, configuration_id=configuration, catalog=catalog)
    assert exported.ok, exported.report["entries"]
    report = exported.report
    assert report["status"] == "DEGRADED" and not report["refused"]
    degraded = {e["code"] for e in report["entries"] if e["status"] == "DEGRADED"}
    # The original F/0.6 fixture passes the native pupil. Its last lens ends before an extrapolated
    # second intersection behind the image. See test_finite_last_face_does_not_clip_the_exported_pupil.
    assert degraded == {"EDGE_AS_OPAQUE_RIM", "DESCRIPTION_CHANGED"}
    assert report["read_back"]["opened"] and report["read_back"]["surface_table_equal"]
    assert report["read_back"]["max_index_difference"] == 0
    assert report["read_back"]["source_pose_max_difference"] <= 1e-12

    p1 = _reopen(exported.text, catalog, tmp_path)
    base = p0.configured(configuration) if configuration else p0
    a, b = _without_descriptions(base), _without_descriptions(p1)
    for key in ("optical_models", "model_materials", "environment"):
        assert a.get(key) == b.get(key), key
    assert [o["pose"] for o in a["observations"]] == [o["pose"] for o in b["observations"]]
    aperture_a, aperture_b = dict(a["system_aperture"]), dict(b["system_aperture"])
    assert math.isclose(aperture_a.pop("entrance_pupil_z_mm"), aperture_b.pop("entrance_pupil_z_mm"), rel_tol=1e-12)
    assert aperture_a == aperture_b
    sources_a = [c for c in a["components"] if c.get("source_model")]
    sources_b = [c for c in b["components"] if c.get("source_model")]
    assert len(sources_a) == len(sources_b)
    for x, y in zip(sources_a, sources_b):
        values_x = [*x["nominal_pose"]["position_mm"], *x["nominal_pose"]["quaternion_wxyz"]]
        values_y = [*y["nominal_pose"]["position_mm"], *y["nominal_pose"]["quaternion_wxyz"]]
        assert max(abs(u - v) for u, v in zip(values_x, values_y)) <= 1e-12
    table0, _ = extract_surface_table(p0, configuration_id=configuration)
    table1, _ = extract_surface_table(p1)
    assert table0.optics() == table1.optics()  # decimal strings compared exactly

    lenses = [c.instance_id for c in base.components if c.optical_model_id and c.instance_id.startswith("L")]
    first = paraxial_analysis(base, {"components": lenses, "wavelength_nm": D_LINE}, catalog=catalog)["system"]
    second = paraxial_analysis(p1, {"components": lenses, "wavelength_nm": D_LINE}, catalog=catalog)["system"]
    for key in ("efl_mm", "bfl_mm", "ffd_mm"):
        assert math.isclose(first[key], second[key], rel_tol=1e-10), key

    again = export_prescription(p1, catalog=catalog)
    assert again.text == exported.text  # idempotent: export(P1) is Z byte for byte


@pytest.mark.parametrize("focus_shift_mm", [0, 1])
def test_traced_rays_agree_after_the_round_trip(projects, tmp_path, focus_shift_mm):
    p0, catalog = projects["5000548a"]
    if focus_shift_mm:
        data = copy.deepcopy(p0.payload())
        position = data["observations"][0]["pose"]["position_mm"]
        position[2] = float(Decimal(str(position[2])) + focus_shift_mm)
        p0 = type(p0).model_validate(data)
    p1 = _reopen(export_prescription(p0, catalog=catalog).text, catalog, tmp_path)
    pupil = ((0.0, 0.0), (0.0, 0.9), (0.9, 0.0), (0.0, -0.9))
    for source in ("SRC1", "SRC2"):
        first, second = (trace_system_pupil(p, source_id=source, pupil_coordinates=pupil, catalog=catalog)["rays"] for p in (p0, p1))
        assert len(first) == len(second) == len(pupil) * 3  # every pupil point at each of the three wavelengths
        for x, y in zip(first, second):
            assert (x["pupil_coordinate"], x["wavelength_nm"]) == (y["pupil_coordinate"], y["wavelength_nm"])
            hits_x = [(hit["u_mm"], hit["v_mm"]) for hit in x["observations"]]
            hits_y = [(hit["u_mm"], hit["v_mm"]) for hit in y["observations"]]
            assert len(hits_x) == len(hits_y) == 1
            assert max(abs(u - v) for a, b in zip(hits_x, hits_y) for u, v in zip(a, b)) <= 1e-9  # image intercepts, mm


def test_the_zmx_text_states_order_stop_conjugates_and_air_wavelengths(projects):
    p0, catalog = projects["US04384765-1"]
    text = export_prescription(p0, catalog=catalog).text
    lines = text.split("\r\n")
    assert "FNUM 0.6 0" in lines and "ENVD 20 1 0" in lines and "PWAV 2" in lines
    assert "WAVM 2 0.5875618 1" in lines  # the d line, back in standard air
    assert "FTYP 0 0 2 3 0 0 0" in lines and "YFLN 0 5" in lines
    comments = [line.split()[1] for line in lines if line.startswith("  COMM ")]
    assert comments == ["L1/S1", "L1/S2", "L2/S1", "L2/S2", "L2/S3", "L3/S1", "L3/S2", "L3/S3", "STOP/stop",
                        "L4/S1", "L4/S2", "L4/S3", "L5/S1", "L5/S2", "L5/S3", "L6/S1", "L6/S2"]
    stop = lines.index("  COMM STOP/stop")
    assert lines[stop + 1] == "  STOP"
    # The stop lies inside the sag of L4's first surface: the file keeps it between L3 and L4 with the negative spacing
    # it was read with, where sorting the vertices by z would put it after L4/S1.
    assert "  DISZ 0.5244476161923" in lines and "  DISZ -0.02444761619235" in lines
    assert text.startswith("MODE SEQ\r\n") and text.endswith("\r\n") and text.isascii()


def test_curvature_and_air_wavelengths_convert_back_exactly():
    for radius in ("-13.612000000000000900896608", "7.27799999999999888850384", "100", "3"):
        assert reciprocal(Decimal(curvature_text(Decimal(radius))))[0] == Decimal(radius)
    for vacuum in ("486.266176", "587.721865", "656.450687", "1064.291234"):
        air, exact = air_wavelength_um(Decimal(vacuum), Decimal(20), Decimal(101325))
        assert exact
        assert air_to_vacuum_nm(air * 1000, Decimal(20), Decimal(101325)).quantize(Decimal("0.000001")) == Decimal(vacuum)


def test_surface_table_json_is_deterministic(projects):
    p0, catalog = projects["5000548a"]
    first = export_prescription(p0, format="surface-table-json", catalog=catalog)
    second = export_prescription(p0.payload(), format="surface-table-json/1", catalog=catalog)
    assert first.ok and first.text == second.text
    table = json.loads(first.text)
    assert table["schema"] == "opensci.surface_table" and table["version"] == 1
    assert table["aperture"] == {"kind": "OBJECT_NA", "value": "0.25", "stop_surface_index": 5}
    assert table["object"] == {"at_infinity": False, "distance_mm": "12.893"}
    assert table["fields"]["type"] == "height" and table["fields"]["points"] == [["0", "0"], ["0", "0.5"]]
    assert [m["nd"] for m in table["materials"]] == ["1.6515987832", "1.4338492788"]  # docs/ZMX_IMPORT.md reference values
    assert first.report["read_back"] is None


# --- refusals: the feature is named, and no text is written


def _refused(result, *codes: str) -> list[dict]:
    assert not result.ok and result.text is None
    assert result.report["status"] == "REFUSED" and not result.report["written"]
    assert set(codes) <= set(result.report["refused"]), result.report["refused"]
    return [e for e in result.report["entries"] if e["status"] == "REFUSED"]


def test_a_folded_reflecting_system_is_refused(microscope):
    keck = read_prescription_project(FIXTURES / "Keck_f13.zmx", catalog=microscope)
    entries = _refused(export_prescription(keck, catalog=microscope), "REFLECTION_UNSUPPORTED", "NON_COAXIAL_POSE")
    assert {"M1", "M2/S1"} <= {e["where"] for e in entries}


def test_a_project_with_configurations_needs_one_selected(projects):
    p0, catalog = projects["zoom"]
    entries = _refused(export_prescription(p0, catalog=catalog), "CONFIGURATION_REQUIRED")
    assert "config-1, config-2, config-3" in entries[0]["detail"]
    _refused(export_prescription(p0, configuration_id="wide", catalog=catalog), "CONFIGURATION_UNKNOWN")


def _edited(project, edit) -> dict:
    data = copy.deepcopy(project.payload())
    edit(data)
    return data


def _component(data: dict, instance_id: str) -> dict:
    return next(c for c in data["components"] if c["instance_id"] == instance_id)


def _model(data: dict, model_id: str) -> dict:
    return next(m for m in data["optical_models"] if m["model_id"] == model_id)["model"]


def test_a_decentred_element_is_refused_not_skipped(projects):
    p0, catalog = projects["5000548a"]
    data = _edited(p0, lambda d: _component(d, "L2")["nominal_pose"]["position_mm"].__setitem__(0, 0.05))
    entries = _refused(export_prescription(data, catalog=catalog), "NON_COAXIAL_POSE")
    assert [e["where"] for e in entries] == ["L2"]


def test_a_plate_crossing_an_element_has_no_sequential_place(projects):
    p0, catalog = projects["US04384765-1"]
    data = _edited(p0, lambda d: _component(d, "STOP")["nominal_pose"]["position_mm"].__setitem__(2, 35.0))
    entries = _refused(export_prescription(data, catalog=catalog), "ORDER_UNPROVEN")
    assert entries[0]["where"] == "STOP" and "crosses element L4" in entries[0]["detail"]


@pytest.mark.parametrize("format", WRITE_FORMATS)
def test_a_rectangular_lens_face_is_refused_by_name_with_a_report(projects, format):
    """Each face that states a rectangle is named, and the circular faces around them stay readable."""
    p0, catalog = projects["5000548a"]

    def edit(d):
        for face in faces(d)[:2]:
            radius = Decimal(face.pop("clear_radius_mm"))
            face["clear_half_widths_mm"] = [str(radius / 2), str(radius / 4)]

    def faces(d):
        return _model(d, _component(d, "L2")["optical_model_id"])["surfaces"]

    data = _edited(p0, edit)
    assert json_api.check_project(data, catalog=catalog)["ok"]
    entries = _refused(export_prescription(data, format=format, catalog=catalog), "SURFACE_TYPE_UNREPRESENTABLE")
    assert [(e["where"], e["field"]) for e in entries] == [(f"L2/{face['surface_id']}", "clear_half_widths_mm") for face in faces(data)[:2]]


def test_a_zernike_surface_is_refused(projects):
    p0, catalog = projects["5000548a"]

    def zernike(d):
        _model(d, "prescription-L2")["surfaces"][0]["sag"] = {
            "kind": "ZERNIKE", "indexing": "FRINGE", "normalization": "PEAK_UNIT", "normalization_radius_mm": "4",
            "terms": [{"index": 9, "value_mm": "0.0001"}]}

    entries = _refused(export_prescription(_edited(p0, zernike), catalog=catalog), "SURFACE_TYPE_UNREPRESENTABLE")
    assert entries[0]["where"] == "L2/S1" and entries[0]["field"] == "sag"


def test_a_gradient_index_medium_is_refused(projects):
    p0, catalog = projects["5000548a"]

    def grin(d):
        d["model_materials"].append({"material_id": "GRIN", "display_name": "radial GRIN", "valid_band_nm": {
            "min_nm": "400", "max_nm": "1700", "status": "SPECIFIED"}, "dispersion": {"kind": "CONSTANT_INDEX", "refractive_index": "1.6"},
            "gradient": {"kind": "RADIAL_QUADRATIC", "gradient_constant_per_mm": "0.01"}})
        _model(d, "prescription-L4")["media"] = ["GRIN"]

    entries = _refused(export_prescription(_edited(p0, grin), catalog=catalog), "GRIN_UNSUPPORTED")
    assert entries[0]["where"] == "GRIN" and entries[0]["field"] == "gradient"


def test_a_compound_unit_is_refused():
    from os_optics.prescription import import_prescription, merge_into_project

    text = (FIXTURES.parent / "prescriptions" / "double_gauss_6.csv").read_text(encoding="utf-8")
    imported = import_prescription(text, glass_source="inline", model_id="gauss")
    project = merge_into_project({"schema": "opensci.project", "project_schema_version": "2.0", "components": []}, imported)
    entries = _refused(export_prescription(project, read_back=False), "COMPOUND_UNSUPPORTED")
    assert entries[0]["where"] == "gauss"


def test_a_constant_index_glass_has_no_model_glass_form(projects):
    p0, catalog = projects["5000548a"]

    def constant(d):
        # A glass after the stop, so the system aperture's entrance pupil still images the stop.
        d["model_materials"].append({"material_id": "CONST", "display_name": "constant", "valid_band_nm": {
            "min_nm": "400", "max_nm": "1700", "status": "SPECIFIED"}, "dispersion": {"kind": "CONSTANT_INDEX", "refractive_index": "1.43"}})
        _model(d, "prescription-L4")["media"] = ["CONST"]

    entries = _refused(export_prescription(_edited(p0, constant), catalog=catalog), "MODEL_GLASS_CONSTANT")
    assert entries[0]["where"] == "CONST"
    table = export_prescription(_edited(p0, constant), format="surface-table-json", catalog=catalog)
    assert table.ok  # the table itself states the material; only the .zmx glass record has no form for it


FLAT_GLASS_SINGLET = """RDM
DIM M
EPD 2
WL 550
PRV
  PWL 400 700
  'FLAT' 1.5 1.5
END
SO 0 INF
S 20 3 'FLAT'
STO
CIR 2
S -20 18
CIR 2
SI 0 0
GO
"""


def test_a_glass_without_dispersion_has_no_model_glass_form(tmp_path):
    source = tmp_path / "flat.seq"
    source.write_text(FLAT_GLASS_SINGLET, encoding="utf-8")
    project = read_prescription_project(source)
    entries = _refused(export_prescription(project, read_back=False), "MODEL_GLASS_CONSTANT")
    assert entries[0]["where"] == "FLAT" and "same at the F and C lines" in entries[0]["detail"]
    assert export_prescription(project, format="surface-table-json").ok  # the table states the material as it is


def test_two_image_planes_are_ambiguous(projects):
    p0, catalog = projects["5000548a"]

    def second(d):
        d["observations"].append({"observation_id": "relay", "pose": {"position_mm": [0, 0, 100], "quaternion_wxyz": [1, 0, 0, 0]}})

    _refused(export_prescription(_edited(p0, second), catalog=catalog), "OBSERVATION_AMBIGUOUS")


def _no_aperture(d):
    d.pop("system_aperture")


def _no_field_probes(d):
    d["components"] = [c for c in d["components"] if not c["instance_id"].startswith("SRC")]


def _pupil_imaging_no_surface(d):
    d["system_aperture"]["entrance_pupil_z_mm"] += 3.0


def _evacuated_gap(d):
    _model(d, "prescription-L4")["media"] = ["VACUUM"]


def _obstructed_stop(d):
    next(m for m in d["optical_models"] if m["model"]["model_kind"] == "APERTURE_STOP")["model"]["obstruction_radius_mm"] = "1"


@pytest.mark.parametrize(("name", "edit", "code", "where", "field"), [
    ("5000548a", _no_aperture, "APERTURE_UNDEFINED", "system_aperture", None),
    ("5000548a", _no_field_probes, "FIELDS_UNDETERMINED", "fields", None),
    ("5000548a", _pupil_imaging_no_surface, "STOP_UNDETERMINED", "system_aperture", "entrance_pupil_z_mm"),
    ("5000548a", _evacuated_gap, "VACUUM_GAP_UNSUPPORTED", "L4/S1", "media"),
    ("US04384765-1", _obstructed_stop, "APERTURE_UNREPRESENTABLE", "STOP", "obstruction_radius_mm"),
])
def test_what_a_zmx_file_cannot_state_is_refused_by_name(projects, name, edit, code, where, field):
    p0, catalog = projects[name]
    entries = _refused(export_prescription(_edited(p0, edit), catalog=catalog), code)
    assert any(e["code"] == code and e["where"] == where and e["field"] == field for e in entries), entries


def test_model_glasses_are_degraded_and_the_read_back_says_how(projects):
    p0, catalog = projects["5000548a"]
    exported = export_prescription(p0, glass="model", catalog=catalog)
    assert exported.ok and exported.report["status"] == "DEGRADED"
    codes = [e["code"] for e in exported.report["entries"]]
    assert codes.count("MODEL_GLASS") == 2 and "GLASS_CATALOG_NAME" not in codes
    assert "GLAS ___BLANK 1 0 1.6515987832 58.40390691 0 0 0 0 0 0" in exported.text
    differs = [e for e in exported.report["entries"] if e["code"] == "READBACK_DIFFERS"]
    assert {e["where"] for e in differs} >= {"refractive index"}  # this engine reads a model glass as a constant index
    assert exported.report["read_back"]["max_index_difference"] > 0


def test_coatings_and_extra_components_are_reported(projects):
    p0, catalog = projects["5000548a"]

    def extras(d):
        d["components"].append({"instance_id": "MOUNT", "optical_role": "other_optical",
                                "custom_part": {"custom_part_key": "mount", "description": "a lens barrel"},
                                "nominal_pose": {"position_mm": [0, 0, 5], "quaternion_wxyz": [1, 0, 0, 0]}})

    exported = export_prescription(_edited(p0, extras), catalog=catalog)
    assert exported.ok
    entry = next(e for e in exported.report["entries"] if e["code"] == "COMPONENT_NOT_OPTICAL")
    assert entry["status"] == "DEGRADED" and entry["where"] == "MOUNT"


def test_a_catalog_product_refusal_names_its_part_number(projects):
    """A catalog product has no sequential form here: the refusal names its optical_sku (os-optics#599)."""
    p0, catalog = projects["5000548a"]

    def product(d):
        d["components"].append({"instance_id": "FOLD", "optical_role": "mirror",
                                "product": {"optical_sku": "OS-OPT-TEST-MIR-FLAT"},
                                "nominal_pose": {"position_mm": [0, 0, 5], "quaternion_wxyz": [1, 0, 0, 0]}})

    entries = _refused(export_prescription(_edited(p0, product), catalog=catalog, read_back=False), "PRODUCT_UNSUPPORTED")
    entry = next(e for e in entries if e["code"] == "PRODUCT_UNSUPPORTED")
    assert entry["where"] == "FOLD" and "catalog product OS-OPT-TEST-MIR-FLAT is not exported" in entry["detail"]


# --- interfaces


def test_capabilities_and_json_api(projects):
    assert json_api.capabilities()["prescription_write_formats"] == list(WRITE_FORMATS) == ["zemax-zmx/1", "surface-table-json/1", "codev-seq/1", "csv-surface-table/1", "zemax-agf/1"]
    p0, _ = projects["5000548a"]
    refused = json_api.export_prescription(p0.payload(), {"format": "zmx", "colour": "red"})
    assert refused["ok"] is False and refused["error"]["code"] == "PRESCRIPTION_EXPORT_INVALID"
    keck = read_prescription_project(FIXTURES / "Keck_f13.zmx", catalog=None)
    reply = json_api.export_prescription(keck.payload(), {"format": "zmx", "read_back": False})
    assert reply["ok"] is False and reply["text"] is None and "REFLECTION_UNSUPPORTED" in reply["report"]["refused"]


def test_cli_writes_the_file_and_the_report(projects, tmp_path, capsys):
    p0, _ = projects["5000548a"]
    project = tmp_path / "lens.project.json"
    project.write_text(json.dumps(p0.payload()), encoding="utf-8")
    out, report = tmp_path / "lens.zmx", tmp_path / "report.json"
    assert main(["project", "export-prescription", str(project), "--out", str(out), "--report", str(report),
                 "--catalog", str(MICROSCOPE)]) == 0
    reply = json.loads(capsys.readouterr().out)
    assert reply["status"] == "DEGRADED" and reply["written"] == str(out)
    assert out.read_bytes() == export_prescription(p0, catalog=load_public_catalog(MICROSCOPE)).text.encode("ascii")
    assert json.loads(report.read_text(encoding="utf-8"))["read_back"]["surface_table_equal"] is True

    edited = _edited(p0, lambda d: _component(d, "L2")["nominal_pose"]["position_mm"].__setitem__(1, 0.1))
    project.write_text(json.dumps(edited), encoding="utf-8")
    refused_out = tmp_path / "refused.zmx"
    assert main(["project", "export-prescription", str(project), "--out", str(refused_out), "--catalog", str(MICROSCOPE)]) == 65
    assert not refused_out.exists()
    assert "NON_COAXIAL_POSE" in json.loads(capsys.readouterr().out)["report"]["refused"]


def test_a_project_off_the_origin_reports_the_frame_shift(projects):
    p0, catalog = projects["5000548a"]

    def moved(z: float) -> float:
        return float(Decimal(repr(z)) + 10)  # the same decimal positions, 10 mm further along the axis

    def shift(d):
        for component in d["components"]:
            component["nominal_pose"]["position_mm"][2] = moved(component["nominal_pose"]["position_mm"][2])
        for observation in d["observations"]:
            observation["pose"]["position_mm"][2] = moved(observation["pose"]["position_mm"][2])
        d["system_aperture"]["entrance_pupil_z_mm"] = moved(d["system_aperture"]["entrance_pupil_z_mm"])

    exported = export_prescription(_edited(p0, shift), catalog=catalog)
    assert exported.ok
    codes = {e["code"]: e for e in exported.report["entries"]}
    assert codes["FRAME_ORIGIN"]["status"] == "DEGRADED" and "shifted by -10 mm" in codes["FRAME_ORIGIN"]["detail"]
    assert exported.report["read_back"]["surface_table_equal"]  # the optics are unchanged
    assert exported.text == export_prescription(p0, catalog=catalog).text


# --- review findings: each was a wrong file, a crash or a silent loss before it was fixed


def test_an_r2_term_round_trips_as_evenasph_parm_1(projects, microscope, tmp_path):
    p0, catalog = projects["5000548a"]
    lines = export_prescription(p0, catalog=catalog).text.split("\r\n")
    at = lines.index("  COMM L1/S1")
    lines[at + 1] = "  TYPE EVENASPH"
    lines[at + 3:at + 3] = ["  PARM 1 0.001", "  PARM 2 0.00001"]
    p1 = _reopen("\r\n".join(lines), microscope, tmp_path, "r2.zmx")
    exported = export_prescription(p1, catalog=catalog)
    assert exported.ok and exported.report["read_back"]["surface_table_equal"], exported.report["entries"]
    assert "  PARM 1 0.001" in exported.text and "  PARM 2 0.00001" in exported.text


def test_optics_after_the_image_plane_have_no_sequential_place(projects):
    p0, catalog = projects["5000548a"]
    data = _edited(p0, lambda d: d["observations"][0]["pose"]["position_mm"].__setitem__(2, 5.0))  # between L2 and L3
    entries = _refused(export_prescription(data, catalog=catalog, read_back=False), "ORDER_UNPROVEN")
    assert entries[0]["where"] == "image" and "before the back of the last element" in entries[0]["detail"]


@pytest.mark.parametrize(("name", "z"), [("5000548a", 1.5), ("US04384765-1", 5.0)])  # a finite and an infinite object
def test_field_sources_inside_the_lens_are_refused(projects, name, z):
    p0, catalog = projects[name]

    def inside(d):
        for component in d["components"]:
            if component["instance_id"].startswith("SRC"):
                component["nominal_pose"]["position_mm"][2] = z

    entries = _refused(export_prescription(_edited(p0, inside), catalog=catalog, read_back=False), "ORDER_UNPROVEN")
    assert entries[0]["where"] == "SRC1, SRC2"


def test_an_image_plane_attached_to_a_component_is_placed_through_it(projects):
    p0, catalog = projects["5000548a"]

    def attached(d):
        d["observations"][0]["device_instance_id"] = "L4"
        d["observations"][0]["pose"]["position_mm"][2] -= _component(d, "L4")["nominal_pose"]["position_mm"][2]

    exported = export_prescription(_edited(p0, attached), catalog=catalog)
    assert exported.ok
    lines = exported.text.splitlines()
    last_surface = lines[lines.index("SURF 8") + 1:lines.index("SURF 9")]
    assert [line for line in last_surface if line.startswith("  DISZ ")] == ["  DISZ 170"]


def test_a_floating_stop_needs_the_components_listed_in_axial_order(projects):
    p0, catalog = projects["US04384765-1"]

    def floating(d, listed_first: bool):
        aperture = d["system_aperture"]
        d["system_aperture"] = {"kind": "FLOAT_BY_STOP", "object_conjugate": aperture["object_conjugate"],
                                "stop_surface_id": "STOP/stop", "primary_wavelength_nm": aperture["primary_wavelength_nm"]}
        if listed_first:
            stop = _component(d, "STOP")
            d["components"].remove(stop)
            d["components"].insert(0, stop)

    assert export_prescription(_edited(p0, lambda d: floating(d, False)), catalog=catalog).ok
    entries = _refused(export_prescription(_edited(p0, lambda d: floating(d, True)), catalog=catalog), "STOP_UNDETERMINED")
    assert "listed order (STOP, L1, L2, L3)" in entries[0]["detail"]


def _narrow_stop(d):
    next(m for m in d["optical_models"] if m["model"]["model_kind"] == "APERTURE_STOP")["model"]["opening_radius_mm"] = "3.0"


def _narrow_last_face(d):
    last = next(m for m in d["optical_models"] if m["model_id"] == "prescription-L6")
    last["model"]["surfaces"][-1]["clear_radius_mm"] = "0.31"


@pytest.mark.parametrize(("edit", "where", "share"), [
    (_narrow_stop, "STOP/stop", "96%"),
    (_narrow_last_face, "L6/S2", "96%"),
])
def test_a_pupil_the_optics_clip_natively_is_reported(projects, edit, where, share):
    p0, catalog = projects["US04384765-1"]
    exported = export_prescription(_edited(p0, edit), catalog=catalog)
    entry = next(e for e in exported.report["entries"] if e["code"] == "PUPIL_CLIPPED")
    assert exported.ok and entry["status"] == "DEGRADED" and entry["where"] == where
    assert f"rays from {share} of the pupil radius outward" in entry["detail"]


def test_finite_last_face_does_not_clip_the_exported_pupil(projects):
    project, catalog = projects["US04384765-1"]
    rays = trace_system_pupil(project, source_id="SRC1", pupil_coordinates=[(0, 0.96), (0, 1.0)],
                              wavelength_nm=D_LINE, catalog=catalog)["rays"]
    for ray in rays:
        path = ray["paths"][0]
        assert path["termination"] == "ESCAPED" and ray["observations"]
        last, image, _ = path["segments"][-3:]
        assert last["end_surface_id"] == "L6/S2" and image["end_surface_id"] == "observation/image"
        _, y, z = last["end_mm"]
        _, iy, iz = image["end_mm"]
        slope = (iy - y) / (iz - z)
        # The second root of the *full* sphere is behind the image and outside the polished radius.
        # At the flange plane the ray is well inside its central opening.
        centre, radius, edge = 46.923, 1.143, 0.7
        assert y * y + (z - centre)**2 == pytest.approx(radius**2, abs=1e-10)
        dz = -2 * (slope * y + z - centre) / (1 + slope * slope)
        flange = centre - math.sqrt(radius**2 - edge**2)
        assert z < flange < iz < z + dz < centre
        assert abs(y + slope * (flange - z)) < edge < abs(y + slope * dz)


def test_pupil_rim_passing_beside_a_lens_does_not_hide_interior_clipping(projects):
    project, catalog = projects["US04384765-1"]
    wide = _edited(project, lambda d: d["system_aperture"].__setitem__("value", 0.3))
    exported = export_prescription(wide, catalog=catalog)
    assert exported.ok
    clips = {e["where"]: e["detail"] for e in exported.report["entries"] if e["code"] == "PUPIL_CLIPPED"}
    assert set(clips) == {"STOP/stop", "L2/S2", "L1/S2"}
    assert "51% to 63%" in clips["STOP/stop"]
    assert "65% to 86%" in clips["L2/S2"]
    assert "88% to 98%" in clips["L1/S2"]
    # The old 48% case is the same physical launch as 96% at F/0.6. At 100% the launch radius
    # exceeds L1's outer radius. Neither sample is clipped, despite the three intervening bands.
    rays = trace_system_pupil(wide, source_id="SRC1", pupil_coordinates=[(0, v) for v in (0.48, 0.50, 0.51, 1.0)],
                              wavelength_nm=D_LINE, catalog=catalog)["rays"]
    assert [r["paths"][0]["termination"] for r in rays] == ["ESCAPED", "ESCAPED", "CLIPPED", "ESCAPED"]
    assert rays[2]["paths"][0]["termination_surface_id"] == "STOP/stop"
    assert rays[3]["origin_mm"][1] > 3.0
    assert rays[3]["paths"][0]["segments"][0]["end_surface_id"] == "L2/S1"

    # Keep the F/0.3 L6/S2 clipping control at 48% by narrowing only the real clear aperture.
    _narrow_last_face(wide)
    before, cut = trace_system_pupil(wide, source_id="SRC1", pupil_coordinates=[(0, 0.47), (0, 0.48)],
                                     wavelength_nm=D_LINE, catalog=catalog)["rays"]
    assert before["observations"] and not cut["observations"]
    assert cut["paths"][0]["termination"] == "CLIPPED" and cut["paths"][0]["termination_surface_id"] == "L6/S2"


def _catalog_file(tmp_path: Path, edit) -> Path:
    data = json.loads(MICROSCOPE.read_text(encoding="utf-8"))
    edit(data)
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_a_glass_name_another_listed_catalogue_holds_is_a_model_glass(projects, tmp_path):
    p0, _ = projects["5000548a"]

    def twin(data):  # INFRARED also publishes a glass called LAC7, and the file lists INFRARED for its CaF2
        record = copy.deepcopy(next(m for m in data["materials"] if m["material_id"] == "INFRARED_CAF2"))
        record["material_id"] = "INFRARED_LAC7"
        record["identity"]["designation"] = "LAC7"
        data["materials"].append(record)

    exported = export_prescription(p0, catalog=load_public_catalog(_catalog_file(tmp_path, twin)), read_back=False)
    lac7 = next(e for e in exported.report["entries"] if e["where"] == "HOYA_LAC7")
    assert lac7["code"] == "MODEL_GLASS" and "also names INFRARED_LAC7" in lac7["detail"]
    assert "GCAT INFRARED\r\n" in exported.text and "GLAS CAF2 0 0" in exported.text


def test_a_designation_the_format_cannot_hold_is_a_model_glass(projects, tmp_path):
    p0, _ = projects["5000548a"]

    def spaced(data):
        next(m for m in data["materials"] if m["material_id"] == "HOYA_LAC7")["identity"]["designation"] = "LAC 7"

    exported = export_prescription(p0, catalog=load_public_catalog(_catalog_file(tmp_path, spaced)), read_back=False)
    lac7 = next(e for e in exported.report["entries"] if e["where"] == "HOYA_LAC7")
    assert lac7["code"] == "MODEL_GLASS" and "not a single token" in lac7["detail"]


def test_material_data_the_glass_record_cannot_hold_is_reported(projects):
    p0, catalog = projects["5000548a"]

    def scattering(d):
        material = next(m for m in d["model_materials"] if m["material_id"] == "HOYA_LAC7")
        material.update({"scattering_coefficient_per_mm": "0.5", "anisotropy_g": "0.3"})

    exported = export_prescription(_edited(p0, scattering), catalog=catalog)
    entry = next(e for e in exported.report["entries"] if e["code"] == "MATERIAL_DETAIL_NOT_EXPORTED")
    assert entry["status"] == "DEGRADED" and entry["where"] == "HOYA_LAC7" and entry["field"] == "scattering_coefficient_per_mm"


def test_one_entry_per_finding(projects):
    p0, catalog = projects["5000548a"]
    report = export_prescription(_edited(p0, _no_aperture), catalog=catalog).report
    codes = [e["code"] for e in report["entries"]]
    assert codes.count("APERTURE_UNDEFINED") == codes.count("FIELDS_UNDETERMINED") == 1
    assert all(e["status"] == "REFUSED" for e in report["entries"] if e["code"] in ("APERTURE_UNDEFINED", "FIELDS_UNDETERMINED"))


def test_a_vacuum_wavelength_beyond_the_reader_quantum_is_reported():
    assert air_wavelength_um(Decimal("587.721865"), Decimal(20), Decimal(0)) == (Decimal("0.587721865"), True)
    assert air_wavelength_um(Decimal("587.7218651234"), Decimal(20), Decimal(0))[1] is False


def test_the_cli_refuses_a_catalog_it_cannot_use(projects, tmp_path, capsys):
    p0, _ = projects["5000548a"]
    project, broken = tmp_path / "lens.project.json", tmp_path / "broken.json"
    project.write_text(json.dumps(p0.payload()), encoding="utf-8")
    broken.write_text('{"not": "a catalog"}', encoding="utf-8")
    out = tmp_path / "lens.zmx"
    assert main(["project", "export-prescription", str(project), "--out", str(out), "--catalog", str(broken)]) == 64
    assert not out.exists() and "cannot be used" in capsys.readouterr().err


def test_input_that_cannot_be_exported_is_refused(projects):
    p0, catalog = projects["5000548a"]
    _refused(export_prescription(p0, format="oslo-len", catalog=catalog), "FORMAT_UNSUPPORTED")
    _refused(export_prescription(p0, glass="nearest", catalog=catalog), "OPTIONS_INVALID")
    _refused(export_prescription({"schema": "opensci.project"}, catalog=catalog), "PROJECT_INVALID")
    no_optics = _edited(p0, lambda d: d.update(components=[c for c in d["components"] if c["instance_id"].startswith("SRC")]))
    _refused(export_prescription(no_optics, catalog=catalog), "NO_OPTICS")


def test_an_identity_rotation_with_w_minus_one_is_coaxial(projects):
    p0, catalog = projects["5000548a"]
    attached = _edited(p0, lambda d: d["observations"][0].update(device_instance_id="L3", pose={
        "position_mm": [0, 0, 170], "quaternion_wxyz": [1, 0, 0, 0]}))

    def flipped(d):  # -q is the same rotation as q
        _component(d, "L1")["nominal_pose"]["quaternion_wxyz"] = [-1, 0, 0, 0]
        d["observations"][0]["pose"]["quaternion_wxyz"] = [-1, 0, 0, 0]

    base, flipped_export = (export_prescription(d, catalog=catalog, read_back=False) for d in (attached, _edited_dict(attached, flipped)))
    assert base.ok and flipped_export.ok and flipped_export.text == base.text


def _edited_dict(data: dict, edit) -> dict:
    data = copy.deepcopy(data)
    edit(data)
    return data


def test_each_unwritten_image_detail_is_its_own_entry(projects):
    p0, catalog = projects["US04384765-1"]
    report = export_prescription(_edited(p0, lambda d: d["observations"][0].update(
        aperture={"shape": "rectangle", "half_width_mm": 2, "half_height_mm": 1}, absorbing=True)), catalog=catalog).report
    fields = sorted(e["field"] for e in report["entries"] if e["code"] == "IMAGE_DETAIL_NOT_EXPORTED")
    assert fields == ["absorbing", "aperture"]


def test_a_centred_circular_image_aperture_is_written(projects, tmp_path):
    p0, catalog = projects["US04384765-1"]
    exported = export_prescription(_edited(p0, lambda d: d["observations"][0].update(aperture={"shape": "circle", "radius_mm": 2})),
                                   catalog=catalog)
    assert exported.ok and exported.report["surface_table"]["image"]["semi_diameter_mm"] == "2"
    assert not [e for e in exported.report["entries"] if e["code"] == "IMAGE_DETAIL_NOT_EXPORTED"]
    image = exported.text.split("SURF ")[-1]
    assert "DIAM 2 " in image


def test_a_dispersive_glass_whose_band_misses_f_or_c_is_not_called_constant(projects):
    p0, catalog = projects["US04384765-1"]

    def tabulated(d):  # a measured table over 520-700 nm holds d and C but not F; the field is traced at d alone
        for component in d["components"]:
            if component.get("source_model"):
                component["source_model"].pop("spectral_lines", None)
                component["source_model"].update(wavelength_nm=D_LINE, power_w=0.001)
        d["system_aperture"] = {"kind": "FLOAT_BY_STOP", "object_conjugate": "INFINITE", "stop_surface_id": "STOP/stop",
                                "primary_wavelength_nm": D_LINE}
        material = next(m for m in d["model_materials"] if m["material_id"] == "SCHOTT_BAF52")
        for key in ("copied_from", "index_reference", "identity"):
            material.pop(key, None)
        material["dispersion"] = {"kind": "TABULATED", "origin": "SOURCE_TABLE", "wavelength_nm": ["520", "560", "600", "640", "700"],
                                  "refractive_index": ["1.6150", "1.6120", "1.6098", "1.6081", "1.6062"]}
        material["valid_band_nm"] = {"min_nm": "520", "max_nm": "700", "status": "SPECIFIED"}
        for model in d["optical_models"]:
            if "valid_band_nm" in model["model"]:
                model["model"]["valid_band_nm"] = {"min_nm": "520", "max_nm": "700", "status": "SPECIFIED"}

    entries = _refused(export_prescription(_edited(p0, tabulated), catalog=catalog), "MATERIAL_UNREPRESENTABLE")
    assert entries[0]["where"] == "SCHOTT_BAF52"


def test_a_name_clash_is_found_whatever_the_maker_case(projects, tmp_path):
    p0, _ = projects["5000548a"]

    def mixed_case(data):  # HOYA spelled "Hoya" with no catalogue tags, and a second Hoya record answering to LAC7
        for record in data["materials"]:
            if (record.get("identity") or {}).get("manufacturer") == "HOYA":
                record["identity"].update(manufacturer="Hoya", catalogue_tags=[])
        twin = copy.deepcopy(next(m for m in data["materials"] if m["material_id"] == "INFRARED_CAF2"))
        twin["material_id"] = "HOYA_LAC7_OLD"
        twin["identity"] = {"designation": "LAC7", "manufacturer": "Hoya", "source_edition": "2010-01-01"}
        data["materials"].append(twin)

    exported = export_prescription(p0, catalog=load_public_catalog(_catalog_file(tmp_path, mixed_case)), read_back=False)
    lac7 = next(e for e in exported.report["entries"] if e["where"] == "HOYA_LAC7")
    assert lac7["code"] == "MODEL_GLASS" and "also names HOYA_LAC7_OLD" in lac7["detail"]
    assert "GCAT" in exported.text and " Hoya" not in exported.text.split("GCAT", 1)[1].split("\r\n", 1)[0]


def test_a_material_id_the_reader_would_match_is_a_clash(projects, tmp_path):
    p0, _ = projects["5000548a"]

    def by_id(data):  # an INFRARED record (a listed catalogue) whose stable id is LAC7: the reader matches ids as names
        record = copy.deepcopy(next(m for m in data["materials"] if m["material_id"] == "INFRARED_CAF2"))
        record["material_id"] = "LAC7"
        record["identity"]["designation"] = "CAF2-OLD"
        data["materials"].append(record)

    exported = export_prescription(p0, catalog=load_public_catalog(_catalog_file(tmp_path, by_id)), read_back=False)
    lac7 = next(e for e in exported.report["entries"] if e["where"] == "HOYA_LAC7")
    assert lac7["code"] == "MODEL_GLASS" and "also names LAC7" in lac7["detail"] and "GLAS LAC7 " not in exported.text


@pytest.mark.parametrize("designation", ["AIR", "MIRROR", "VACUUM", "___LAC7", "ID:LAC7"])
def test_a_designation_the_reader_reserves_is_a_model_glass(projects, tmp_path, designation):
    p0, _ = projects["5000548a"]

    def reserved(data):
        next(m for m in data["materials"] if m["material_id"] == "HOYA_LAC7")["identity"]["designation"] = designation

    exported = export_prescription(p0, catalog=load_public_catalog(_catalog_file(tmp_path, reserved)), read_back=False)
    lac7 = next(e for e in exported.report["entries"] if e["where"] == "HOYA_LAC7")
    assert lac7["code"] == "MODEL_GLASS" and "the format's reader takes as" in lac7["detail"]
    assert f"GLAS {designation} " not in exported.text


@pytest.mark.parametrize("pressure", [Decimal(0), Decimal(101325)])
def test_a_wavelength_too_large_for_the_quantum_is_not_exact(pressure):
    assert air_wavelength_um(Decimal("1E30"), Decimal(20), pressure)[1] is False


def test_a_huge_wavelength_is_refused_not_raised(projects):
    p0, catalog = projects["5000548a"]

    def huge(d):
        for component in d["components"]:
            for line in (component.get("source_model") or {}).get("spectral_lines") or ():
                line["wavelength_nm"] = 1e30

    exported = export_prescription(_edited(p0, huge), catalog=catalog)
    assert exported.text is None and exported.report["status"] == "REFUSED"


def _aimed(quaternion):
    def edit(d):
        for component in d["components"]:
            if component.get("source_model"):
                component["nominal_pose"]["quaternion_wxyz"] = quaternion
    return edit


@pytest.mark.parametrize("read_back", [False, True])
@pytest.mark.parametrize("quaternion", [[0.0, 0.0, 1.0, 0.0], [math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0]])  # -Z, +X
def test_a_finite_field_source_not_pointing_forward_is_refused(projects, read_back, quaternion):
    p0, catalog = projects["5000548a"]  # a finite object: the file states only the object heights
    exported = export_prescription(_edited(p0, _aimed(quaternion)), catalog=catalog, read_back=read_back)
    entries = _refused(exported, "FIELDS_UNDETERMINED")
    assert exported.text is None and entries[0]["where"] == "SRC1, SRC2" and entries[0]["field"] == "nominal_pose"


@pytest.mark.parametrize("read_back", [False, True])
def test_a_field_probe_aimed_off_the_pupil_centre_is_reported(projects, read_back):
    p0, catalog = projects["5000548a"]  # SRC2 (height 0.5 mm) pointed along +Z instead of at the entrance pupil centre
    exported = export_prescription(_edited(p0, _aimed([1.0, 0.0, 0.0, 0.0])), catalog=catalog, read_back=read_back)
    aims = [e for e in exported.report["entries"] if e["code"] == "FIELD_AIM_NOT_EXPORTED"]
    assert exported.ok and [(e["status"], e["where"]) for e in aims] == [("DEGRADED", "SRC2")]


@pytest.mark.parametrize("collide", ["report", "alias", "project", "catalog", "hard link"])
def test_the_cli_refuses_outputs_that_would_overwrite_each_other_or_an_input(projects, tmp_path, capsys, collide):
    p0, _ = projects["5000548a"]
    project, catalog = tmp_path / "lens.project.json", tmp_path / "glasses.json"
    project.write_text(json.dumps(p0.payload()), encoding="utf-8")
    catalog.write_bytes(MICROSCOPE.read_bytes())
    out, report = tmp_path / "lens.zmx", tmp_path / "report.json"
    if collide == "report":
        report = out
    elif collide == "alias":
        (tmp_path / "sub").mkdir()
        report = tmp_path / "sub" / ".." / "lens.zmx"
    elif collide == "project":
        out = project
    elif collide == "catalog":
        report = catalog
    else:
        out.write_text("old", encoding="utf-8")
        (tmp_path / "linked.json").hardlink_to(out)
        report = tmp_path / "linked.json"
    before = {p: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    assert main(["project", "export-prescription", str(project), "--out", str(out), "--report", str(report),
                 "--catalog", str(catalog)]) == 64
    assert "name the same file" in capsys.readouterr().err
    assert {p: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()} == before


def test_placed_table_follows_the_keck_ray_and_keeps_the_annulus(microscope):
    keck = read_prescription_project(FIXTURES / "Keck_f13.zmx", catalog=microscope)
    data = keck.payload()
    data["components"].reverse()
    result = export_prescription(data, format="surface-table-json")
    assert result.ok, result.report["entries"]
    rows = json.loads(result.text)["surfaces"]
    fields = json.loads(result.text)["fields"]
    assert dict(zip(fields["sources"], fields["weights"], strict=True)) == {"SRC1": "40", "SRC2": "5"}
    assert [s["element"] for s in rows] == ["M1", "M2"]
    assert [s["kind"] for s in rows] == ["REFLECTIVE", "REFLECTIVE"]
    assert rows[0]["stop"] and not rows[1]["stop"]
    assert rows[0]["holes"][0]["radius_mm"] == "1000"
    assert rows[0]["pose"]["quaternion_wxyz"] == [0, 0, 1, 0]
    assert Decimal(rows[0]["thickness_mm"]) == Decimal("-15394.985")
    assert result.table.image_pose["position_mm"] == [0, 0, 20000.019428058]
    data["components"] = [c for c in data["components"] if not c.get("source_model")]
    assert _refused(export_prescription(data, format="surface-table-json"), "ORDER_UNPROVEN")[0]["where"]


def test_table_keeps_displaced_element_and_located_stop(projects):
    p0, _ = projects["5000548a"]
    data = _edited(p0, lambda d: _component(d, "L2")["nominal_pose"]["position_mm"].__setitem__(0, 0.05))
    result = export_prescription(data, format="surface-table-json")
    assert result.ok, result.report["entries"]
    assert result.table.stop_index == extract_surface_table(p0)[0].stop_index
    assert all(Decimal(s.pose["position_mm"][0]) == Decimal("0.05") for s in result.table.surfaces if s.element == "L2")


@pytest.mark.parametrize(("name", "configuration"), CASES)
def test_edited_labels_are_located_and_do_not_change_the_optics(projects, tmp_path, name, configuration):
    project, catalog = projects[name]
    base = project.configured(configuration) if configuration else project
    edited = copy.deepcopy(base.payload())
    first = _component(edited, "L1")
    model = next(m for m in edited["optical_models"] if m["model_id"] == first["optical_model_id"])
    model["display_name"] = "Front group"
    first["custom_part"]["description"] = "Bench alignment reference"
    result = export_prescription(edited, catalog=catalog)
    assert result.ok
    entries = [e for e in result.report["entries"] if e["code"] == "DESCRIPTION_CHANGED" and e["where"] == "L1"]
    assert {e["field"] for e in entries} == {"display_name", "custom_part.description"}
    assert all(e["status"] == "DEGRADED" for e in entries)
    assert {"project": "L1", "reopened": "L1"} in result.report["read_back"]["element_correspondence"]
    reopened = _reopen(result.text, catalog, tmp_path)
    assert extract_surface_table(edited)[0].optics() == extract_surface_table(reopened)[0].optics()
    assert export_prescription(reopened, catalog=catalog).text == result.text


@pytest.mark.parametrize(("fmt", "command"), [("zmx", "FWGN"), ("seq", "WTF")])
def test_field_merit_weight_edits_round_trip_without_changing_probe_power(microscope, tmp_path, fmt, command):
    project = read_prescription_project(FIXTURES / "5000548a.zmx", catalog=microscope)
    data = copy.deepcopy(project.payload())
    for cid, value in (("SRC1", "0"), ("SRC2", "2.375")):
        parameter, = _component(data, cid)["selected_parameters"]
        assert parameter == {"semantic_key": "field_merit_weight", "value_kind": "DECIMAL", "value": "1"}
        parameter["value"] = value
    result = export_prescription(data, format=fmt, catalog=microscope)
    assert result.ok and f"{command} 0 2.375" in result.text.splitlines()
    assert result.report["read_back"]["surface_table_equal"]
    assert result.report["surface_table"]["fields"]["weights"] == ["0", "2.375"]
    reopened = _reopen(result.text, microscope, tmp_path, "edited." + fmt)
    for cid in ("SRC1", "SRC2"):
        before = _component(data, cid)
        after = _component(reopened.payload(), cid)
        assert before["selected_parameters"] == after["selected_parameters"]
        assert before["source_model"] == after["source_model"]
    assert export_prescription(reopened, format=fmt, catalog=microscope, read_back=False).text == result.text


def test_partial_field_weights_are_located_and_legacy_prose_is_never_parsed(microscope):
    data = read_prescription_project(FIXTURES / "5000548a.zmx", catalog=microscope).payload()
    _component(data, "SRC1")["selected_parameters"][0]["value"] = "-0.25"
    invalid, = _refused(export_prescription(data, catalog=microscope), "FIELD_WEIGHTS_INVALID")
    assert invalid["where"] == "SRC1"
    del _component(data, "SRC1")["selected_parameters"]
    entry, = _refused(export_prescription(data, catalog=microscope), "FIELD_WEIGHTS_INVALID")
    assert (entry["where"], entry["field"]) == ("SRC1", "field_merit_weight")
    del _component(data, "SRC2")["selected_parameters"]
    result = export_prescription(data, catalog=microscope, read_back=False)
    assert result.ok and "FWGN" not in result.text
    assert any(e["code"] == "FIELD_WEIGHTS_UNKNOWN" for e in result.report["entries"])


def test_cli_optical_match_withholds_changed_glass_but_allows_renamed_lens(microscope, tmp_path, capsys):
    data = read_prescription_project(FIXTURES / "5000548a.zmx", catalog=microscope).payload()
    data["optical_models"][0]["display_name"] = "Bench reference"
    project = tmp_path / "edited.json"
    project.write_text(json.dumps(data), encoding="utf-8")
    args = ["project", "export-prescription", str(project), "--catalog", str(MICROSCOPE), "--require-optical-match"]
    changed = tmp_path / "changed.zmx"
    assert main([*args, "--out", str(changed), "--glass", "model"]) == 65
    refused = json.loads(capsys.readouterr().out)["report"]
    assert "MODEL_GLASS" in refused["refused"] and not changed.exists()
    assert any(e["code"] == "MODEL_GLASS" and e["where"] for e in refused["entries"])
    out = tmp_path / "named.zmx"
    assert main([*args, "--out", str(out)]) == 0
    report = json.loads(capsys.readouterr().out)["report"]
    assert report["read_back"]["prescription_hash_equal"] and out.exists()
    assert any(e["code"] == "DESCRIPTION_CHANGED" and e["status"] == "DEGRADED" for e in report["entries"])


def test_optical_match_requires_system_readback():
    for options in ({"read_back": False}, {"format": "surface-table-json"}, {"format": "csv"}, {"format": "agf"}):
        result = json_api.export_prescription({}, {**options, "require_optical_match": True})
        assert result["text"] is None and result["report"]["refused"] == ["OPTIONS_INVALID"]


@pytest.mark.parametrize("fmt", ["zmx", "seq"])
def test_non_air_observation_discloses_the_medium_loss_and_blocks_strict_export(projects, fmt):
    air, catalog = projects["5000548a"]
    options = dict(format=fmt, catalog=catalog)
    assert export_prescription(air, require_optical_match=True, **options).ok
    edited = _edited(air, lambda d: d["observations"][0].update(medium=air.model_materials[0].material_id))
    for strict, status in ((False, "DEGRADED"), (True, "REFUSED")):
        result = export_prescription(edited, require_optical_match=strict, **options)
        assert result.ok == (not strict) and bool(result.text) == (not strict)
        assert any(e["code"] == "IMAGE_DETAIL_NOT_EXPORTED" and e["status"] == status
                   and e["where"] == air.observations[0].observation_id and e["field"] == "medium"
                   for e in result.report["entries"])
