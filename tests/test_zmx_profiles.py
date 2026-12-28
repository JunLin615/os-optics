"""Sequential surface identity, extended even powers and the radial chip zone."""

from dataclasses import replace
from decimal import Decimal as D
from pathlib import Path

import numpy as np
import pytest

from os_optics.local import load_public_catalog
from os_optics.local.lowering import lower_project
from os_optics.local.system_aperture import trace_system_pupil
from os_optics.optics.materials.library import MaterialLibrary
from os_optics.optics.surfaces.sag import sag, sag_ds, sqrt_term
from os_optics.prescription import PrescriptionImportError, export_prescription, extract_surface_table, read_prescription_project
from os_optics.prescription.ir import EdgeLimits
from os_optics.prescription import _import_models, project_from_prescription
from os_optics.prescription.zmx import read_zmx
from os_optics.prescription.zmx_writer import write_zmx
from os_optics.scene.lower import lower_scene


@pytest.fixture(scope="module")
def catalog():
    return load_public_catalog(Path(__file__).parent / "fixtures" / "zmx" / "microscope-glasses.json")


def _lens(front, back="CURV -.025\nDIAM 2 1\nMEMA 2 1", *, thickness="1", unit="MM", glass="LAC7"):
    return f"""MODE SEQ
UNIT {unit}
FLOA
FTYP 0 0 1 1 0 0 0
XFLN 0
YFLN 0
WAVM 1 .546 1
PWAV 1
SURF 0
DISZ INFINITY
SURF 1
STOP
{front}
DISZ {thickness}
GLAS {glass}
SURF 2
{back}
DISZ 5
SURF 3
DIAM 4 1
"""


@pytest.mark.parametrize("form", [
    "TYPE EVENASPH\nPARM 1 -.25\nPARM 2 .125",
    "TYPE XASPHERE\nXDAT 1 2\nXDAT 2 2\nXDAT 3 -1\nXDAT 4 2",
    "TYPE XASPHERE\nXDAT 1 2\nXDAT 2 3.2\nXDAT 3 -2.56\nXDAT 4 13.1072",
])
def test_import_encloses_quadratic_xy_extremum_between_sample_rings(form, catalog):
    edge = "CURV 0\nDIAM 1.24 1\nMEMA 1.24 1"
    rx = read_zmx(_lens(f"{form}\n{edge}", edge))
    unit = _import_models(rx, catalog=catalog).optical_models[0].model
    # All three forms state z = -r²/4 + r⁴/8. A 64-ring sample misses the minimum at 1 mm.
    assert D("-.125002") <= D(unit.envelope.z_min_mm) <= D("-.125")


@pytest.mark.parametrize("stop", ["2", "3"])
def test_either_half_of_a_split_cemented_interface_can_carry_the_stop(catalog, stop):
    face = "CURV -.025\nDIAM 1.9 1\nOEMA .1\nMEMA 2 1"
    source = _lens("CURV .05\nDIAM 2 1\nMEMA 2 1", "CURV -.01\nDIAM 2 1\nMEMA 2 1", thickness="1.5")
    source = source.replace("STOP\n", "").replace("SURF 3", "SURF 5").replace(
        "SURF 2", f"SURF 2\n{face}\nCLAP 0 1.7 0\nDISZ 0\nSURF 3\n{face}\nDISZ 1.5\nGLAS ___BLANK 1 0 1.5 60\nSURF 4")
    report = {}
    project = project_from_prescription(read_zmx(source.replace(f"SURF {stop}", f"SURF {stop}\nSTOP")), catalog=catalog,
                                        require_full_rims=True, report=report)
    assert project.system_aperture.stop_surface_id == "L1/S2"
    assert report["members"][0]["surfaces"] == ["1", stop, "4"]
    assert report["counts"]["cemented_elements"] == 1
    table, _ = extract_surface_table(project)
    assert table.stop_index == 1
    assert table.surfaces[1].clear_semi_diameter_mm == D("1.7")
    probe = next(c for c in project.components if c.source_model)
    assert probe.source_model.waist_radius_mm == pytest.approx(1.7 / 25)


def test_two_marked_stops_report_the_second_record():
    source = _lens("CURV .05\nDIAM 2 1").replace("SURF 2", "SURF 2\nSTOP")
    with pytest.raises(PrescriptionImportError) as caught:
        read_zmx(source)
    problem, = caught.value.problems
    assert problem.code == "SURFACE_ORDER_INVALID"
    assert problem.location.surface == "2" and problem.location.column == "STOP"
    assert source.splitlines()[problem.location.row - 1] == "STOP"


@pytest.mark.parametrize("mark", ["", "\nMEMA 2 1"])
@pytest.mark.parametrize("thickness", [".19999", ".19999999999", ".20"])
def test_interior_crossing_or_contact_with_or_without_a_declared_outline(catalog, mark, thickness):
    # Both clear radii are 2 mm. The minimum of .05 (r² - 2)² + thickness - .2 lies between sample rings.
    source = _lens("CURV 0\nDIAM 2 1" + mark,
                   "TYPE XASPHERE\nCURV 0\nXDAT 1 2\nXDAT 2 1\nXDAT 3 -.2\nXDAT 4 .05\nDIAM 2 1" + mark,
                   thickness=thickness)
    with pytest.raises(PrescriptionImportError) as caught:
        project_from_prescription(read_zmx(source), catalog=catalog, require_full_rims=True)
    problem = caught.value.problems[0]
    assert problem.code in {"EDGE_INVALID", "SURFACES_INTERSECT"}
    assert problem.location.surface in {"1", "2"}


def test_side_wall_changes_the_identity_only_when_it_changes_the_physical_gap(catalog):
    from os_optics.local import load_project
    from os_optics.prescription import prescription_identity

    def pair(front):
        source = _lens(front, "DIAM 2 1\nMEMA 2 1", thickness="3").replace("XFLN 0", "XFLN 20")
        closed = project_from_prescription(read_zmx(source), catalog=catalog)
        data = closed.payload()
        data["optical_models"][0]["model"]["approximations"].remove("EDGE_AS_OPAQUE_RIM")
        return closed, load_project(data)

    closed, opened = pair("DIAM 2 1\nMEMA 2 1")
    for project, termination in ((closed, "CLIPPED"), (opened, "ESCAPED")):
        rays = trace_system_pupil(project, source_id="SRC1", pupil_coordinates=[(.9, 0)])
        assert rays["rays"][0]["paths"][0]["termination"] == termination
    assert prescription_identity(opened)["prescription_hash"] != prescription_identity(closed)["prescription_hash"]
    assert "open_side_wall" not in extract_surface_table(closed)[0].surfaces[0].as_dict()
    raw = export_prescription(opened, format="surface-table-json")
    assert raw.ok and raw.report["surface_table"]["surfaces"][0]["open_side_wall"]
    assert all(e["code"] != "EDGE_AS_OPAQUE_RIM" for e in raw.report["entries"])
    result = export_prescription(opened, catalog=catalog)
    assert result.ok and not result.report["read_back"]["surface_table_equal"]
    assert not result.report["read_back"]["prescription_hash_equal"]
    assert result.report["surface_table"]["surfaces"][0]["open_side_wall"]
    assert any("side wall" in e["detail"] for e in result.report["entries"] if e["code"] == "EDGE_AS_OPAQUE_RIM")
    # Unequal profile radii always close the gap, even without the approximation marker.
    closed, opened = pair("DIAM 1.9 1\nMEMA 2 1")
    assert prescription_identity(opened)["prescription_hash"] == prescription_identity(closed)["prescription_hash"]


def _extended(norm="2", a2="0"):
    # Deliberately keep interior zeros before the final A18.
    values = ["9", norm, a2, ".001", "-.0002", "0", "0", "0", "0", "0", ".0007"]
    data = "\n".join(f'XDAT {i} {value} 0 0 1 0 0 ""' for i, value in enumerate(values, 1))
    return f"TYPE XASPHERE\nCURV .02\nCONI -.8\n{data}\nDIAM 2\nMEMA 2 1"


def _flange(thickness, *, oema=""):
    # Regression for #226. For 1 <= r <= 2, t = .05 (r² - 2)² + thickness - .1.
    return _lens(f"TYPE EVENASPH\nCURV -.2\nCONI -1\nDIAM 1 1 0 0 1\n{oema}\nMEMA 2 1",
                 "TYPE EVENASPH\nCURV -.4\nCONI -1\nPARM 2 .05\nDIAM 2 1 0 0 1\nMEMA 2 1",
                 thickness=thickness, glass="___BLANK 1 0 1.5 60")


@pytest.mark.parametrize("thickness", [".09", ".09999", ".09999999999", ".10"])
def test_zero_chip_zone_reveals_an_interior_crossing(tmp_path, catalog, thickness):
    path = tmp_path / "intersect.zmx"
    path.write_text(_flange(thickness), encoding="ascii")
    with pytest.raises(PrescriptionImportError) as caught:
        read_prescription_project(path, catalog=catalog)
    problem = caught.value.problems[0]
    assert problem.code in {"EDGE_INVALID", "SURFACES_INTERSECT"}
    assert problem.location.row and problem.location.surface in {"1", "2"}


@pytest.mark.parametrize("thickness", [".10000000001", ".100001"])
def test_a_positive_minimum_near_the_solid_tolerance_is_preserved(catalog, thickness):
    rx = read_zmx(_flange(thickness, oema="OEMA 0"))
    model = project_from_prescription(rx, catalog=catalog, require_full_rims=True).optical_models[0].model
    radius = D(2).sqrt()
    gap = D(thickness) + model.held_sag_at(1, radius) - model.held_sag_at(0, radius)
    assert 0 < gap <= D(".00000100000000000000000001")


def test_surfaces_cross_only_when_extrapolated_past_the_profile(catalog):
    source = _lens("TYPE EVENASPH\nCURV 1\nCONI -1\nDIAM 1\nOEMA 0\nMEMA 2 1",
                   "TYPE EVENASPH\nCURV .2\nCONI -1\nDIAM 2\nMEMA 2 1", thickness=".8")
    report = {}
    project = project_from_prescription(read_zmx(source), catalog=catalog, report=report, require_full_rims=True)
    model = project.optical_models[0].model
    assert D(".8") + model.held_sag_at(1, D(1)) - model.held_sag_at(0, D(1)) == D(".4")
    assert D(".8") + model.held_sag_at(1, D(2)) - model.held_sag_at(0, D(2)) == D(".7")
    warning, = [w for w in report["warnings"] if w["code"] == "PROFILE_EXTRAPOLATION"]
    assert warning["location"]["surface"] == "1"


def test_zero_chip_zone_preserves_the_positive_minimum_and_edge(tmp_path, catalog):
    path = tmp_path / "flange.zmx"
    path.write_text(_flange(".11", oema="OEMA 0"), encoding="ascii")
    report = {}
    project = read_prescription_project(path, catalog=catalog, require_full_rims=True, report=report)
    model = project.optical_models[0].model
    assert [model.surface_edge_mm(i)[0] for i in (0, 1)] == [1, 2]
    assert model.glass_outline_mm(0) == (2, 2)
    for radius, expected in [(D(2).sqrt(), D(".01")), (D(2), D(".21"))]:
        thickness = D(".11") + model.held_sag_at(1, radius) - model.held_sag_at(0, radius)
        assert abs(thickness - expected) < D("1e-24")
    assert D(report["members"][0]["edge_thickness"][0]["edge_thickness_mm"]) == D(".21")


@pytest.mark.parametrize(("oema", "edge"), [("", "1"), ("OEMA 0", "1"), ('OEMA .25 0 0 0 1 ""', "1.25"), ("OEMA 1", "2")])
def test_separate_aperture_profile_and_outline_round_trip(catalog, oema, edge):
    source = _lens(f"CURV .05\nDIAM 1 1\n{oema}\nMEMA 2 1\nCLAP 0 1 0")
    rx = read_zmx(source)
    project = project_from_prescription(rx, catalog=catalog, require_full_rims=True)
    first = project.optical_models[0].model
    assert first.held_sag_at(0, D(2)) == first.surfaces[0].sag_at(D(edge))
    table, _ = extract_surface_table(project)
    surface = table.surfaces[0]
    assert (surface.clear_semi_diameter_mm, surface.profile_radius_mm, surface.mechanical_semi_diameter_mm) == (1, D(edge), 2)
    exported = export_prescription(project, catalog=catalog)
    assert exported.ok, exported.report["entries"]
    assert exported.report["read_back"]["surface_table_equal"]
    actual = read_zmx(exported.text).surfaces[0]
    assert (actual.clear_semi_diameter_mm, actual.profile_semi_diameter_mm, actual.mechanical_semi_diameter_mm) == (1, D(edge), 2)
    assert "CLAP 0 1 0" in exported.text
    if D(edge) > 1:
        assert f"OEMA {D(edge) - 1} " in exported.text


def test_legacy_profile_needs_an_explicit_extent_even_when_the_glass_outline_matches(tmp_path, catalog):
    text = _lens('CURV .25\nDIAM 1 1 0 0 1 ""\nMEMA 2 1', thickness="1.5")
    path = tmp_path / "legacy.zmx"
    path.write_text(text, encoding="ascii")
    report = {}
    project = read_prescription_project(path, catalog=catalog, report=report)
    model = project.optical_models[0].model
    assert model.glass_outline_mm(0) == (2, 2)
    assert model.held_sag_at(0, D(2)) == model.surfaces[0].sag_at(D(1))
    issue, = [w for w in report["warnings"] if w["code"] == "PROFILE_EXTENT_AMBIGUOUS"]
    assert issue["location"]["surface"] == "1" and issue["location"]["column"] == "MEMA"
    assert text.splitlines()[issue["location"]["row"] - 1] == "MEMA 2 1"
    assert "OEMA 0" in issue["message"] and "MEMA - DIAM" in issue["message"]
    assert "OEMA" in project.components[-1].custom_part.description
    with pytest.raises(PrescriptionImportError, match="OEMA") as caught:
        read_prescription_project(path, catalog=catalog, require_full_rims=True)
    assert caught.value.problems[0].location.as_dict() == issue["location"]
    for width in (0, 1):
        fixed = text.replace("MEMA 2 1", f"OEMA {width}\nMEMA 2 1", 1)
        restored = project_from_prescription(read_zmx(fixed), catalog=catalog, require_full_rims=True)
        body = restored.optical_models[0].model
        assert body.held_sag_at(0, D(2)) == body.surfaces[0].sag_at(D(1 + width))
        result = export_prescription(restored, catalog=catalog)
        assert result.ok and result.report["read_back"]["surface_table_equal"]
        assert result.text.count("OEMA ") == 1 and f"OEMA {width} " in result.text
        assert not any(w.code == "PROFILE_EXTENT_AMBIGUOUS" for w in read_zmx(result.text).warnings)


def test_migration_advice_uses_file_units_and_ignores_the_title():
    source = _lens("DIAM .1\nMEMA .2 1", unit="CM")
    rx = read_zmx(source.replace("MODE SEQ", "MODE SEQ\nNAME Exported from an OS Optics Project"))
    assert rx.surfaces[0].profile_semi_diameter_mm == 1
    warning, = [w for w in rx.warnings if w.code == "PROFILE_EXTENT_AMBIGUOUS"]
    assert "OEMA 0.1 " in warning.message


@pytest.mark.parametrize("record", ["CLAP 0 1 0", "FLAP 0 1 0"])
def test_explicit_aperture_does_not_need_a_legacy_profile_warning(record, catalog):
    text = _lens(f"CURV .25\nDIAM 1 1\nMEMA 2 1\n{record}", thickness="1.5")
    text = text.replace("MODE SEQ", "MODE SEQ\nNAME Exported from an OS Optics Project")
    project = project_from_prescription(read_zmx(text), catalog=catalog, require_full_rims=True)
    assert project.optical_models[0].model.surface_edge_mm(0) == (1, 1)


def test_mechanical_ratio_uses_the_outline_instead_of_the_profile_end(catalog):
    rx = read_zmx(_lens("DIAM 1\nOEMA .2\nMEMA 2 1"))
    report = {}
    project_from_prescription(rx, catalog=catalog, report=report, require_full_rims=True)
    member = report["members"][0]
    assert member["profiled_edges"][0]["profile_semi_diameter_mm"] == "1.2"
    assert D(member["mechanical_to_clear"][0]["ratio"]) == 2
    limited = replace(rx, edge_limits=EdgeLimits(ratio_max=D("1.5")))
    with pytest.raises(PrescriptionImportError) as caught:
        project_from_prescription(limited, catalog=catalog, require_full_rims=True)
    assert caught.value.problems[0].code == "EDGE_INVALID"


def test_external_flat_land_is_located_and_can_be_refused(tmp_path, catalog):
    text = _lens("CURV .05\nDIAM 1\nOEMA .2\nMEMA 3 1", "CURV -.025\nDIAM 2 1\nOEMA 0\nMEMA 3 1")
    path = tmp_path / "land.zmx"
    path.write_text(text, encoding="ascii")
    report = {}
    project = read_prescription_project(path, catalog=catalog, report=report)
    details = report["members"][0]["profiled_edges"]
    assert [(e["surface_id"], e["profile_semi_diameter_mm"], e["mechanical_semi_diameter_mm"], e["model_outline_radius_mm"])
            for e in details] == [("S1", "1.2", "3", "2"), ("S2", "2", "3", "2")]
    assert "outer flat land" in project.components[-1].custom_part.description
    locations = [w["location"] for w in report["warnings"] if w["code"] == "MECHANICAL_RIM_NOT_MODELLED"]
    assert len(locations) == 2
    assert all(text.splitlines()[loc["row"] - 1] == "MEMA 3 1" for loc in locations)
    with pytest.raises(PrescriptionImportError) as caught:
        read_prescription_project(path, catalog=catalog, require_full_rims=True)
    assert [p.location.as_dict() for p in caught.value.problems] == locations
    assert all(p.code == "UNSUPPORTED_FEATURE" for p in caught.value.problems)


def test_ir_adapter_keeps_rowless_locations_and_rejects_invalid_options(catalog):
    rx = read_zmx(_lens("DIAM 1.2\nOEMA .3\nMEMA 2 1\nCLAP 0 .9 0"))
    assert rx.wavelengths_air_nm == (546,)
    surfaces = tuple(replace(s, location=replace(s.location, row=None),
                             profile_location=replace(s.profile_location, row=None),
                             mechanical_location=replace(s.mechanical_location, row=None)) for s in rx.surfaces)
    rx = replace(rx, surfaces=surfaces)
    report = {}
    project = project_from_prescription(rx, catalog=catalog, report=report, require_full_rims=True)
    member = report["members"][0]
    assert not member["rows"] and "row " not in project.optical_models[0].display_name
    edge = member["profiled_edges"][0]
    assert not edge["location"].get("row")
    assert (edge["clear_semi_diameter_mm"], edge["profile_semi_diameter_mm"]) == ("0.9", "1.5")
    with pytest.raises(PrescriptionImportError) as caught:
        project_from_prescription(rx, catalog=catalog, require_full_rims="false")
    assert caught.value.problems[0].code == "OPTIONS_INVALID"


def test_explicit_aperture_wins_over_automatic_diameter_and_pupil_fit():
    rx = read_zmx(_lens("DIAM 0 1\nCLAP 0 .9999 0").replace("FLOA", "ENPD 2"))
    assert rx.surfaces[0].clear_semi_diameter_mm == D(".9999")
    assert not rx.surfaces[0].automatic_clear_aperture
    assert not {w.code for w in rx.warnings} & {"APERTURE_FITTED", "CLEAR_APERTURE_AUTOMATIC"}


def test_xasphere_sag_slope_and_real_rays_survive_unit_radius_export(catalog):
    front_profile = _extended().replace("MEMA 2 1", "OEMA .2\nMEMA 2.2 1")
    rx = read_zmx(_lens(front_profile, "CURV -.025\nDIAM 2 1\nMEMA 2.2 1"))
    front = rx.surfaces[0]
    assert front.aspheric_mm == (D(".001") / 2**4, D("-.0002") / 2**6, 0, 0, 0, 0, 0, D(".0007") / 2**18)
    project = project_from_prescription(rx, catalog=catalog)
    request = lower_project(project, catalog).request
    cfg = request.configuration.numerical
    scene, _ = lower_scene(request.project, cfg, MaterialLibrary(request.project.materials, cfg))
    face = next(s for s in scene.surfaces if s.surface_id.endswith("/S1"))
    r = np.array([0., .125, .7, 1.4, 1.96, 2.])
    u = r / 2
    q = np.sqrt(1 - .2 * (.02 * r)**2)
    expected_sag = .02 * r**2 / (1 + q) + .001 * u**4 - .0002 * u**6 + .0007 * u**18
    expected_slope = .02 * r / q + (.004 * u**3 - .0012 * u**5 + .0126 * u**17) / 2
    height, domain = sag(face, r**2)
    slope = 2 * r * sag_ds(face, r**2, sqrt_term(face, r**2)[0])
    assert domain.all()
    np.testing.assert_allclose(height, expected_sag, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(slope, expected_slope, rtol=1e-13, atol=1e-15)

    exported = export_prescription(project, catalog=catalog)
    assert exported.ok, exported.report["entries"]
    assert exported.report["read_back"]["surface_table_equal"]
    assert "TYPE XASPHERE" in exported.text and "PARM" not in exported.text
    assert "XDAT 1 9 " in exported.text and "XDAT 2 1 " in exported.text and "XDAT 3 0 " in exported.text
    reopened = read_zmx(exported.text)
    assert reopened.surfaces[0].aspheric_mm == front.aspheric_mm
    other = project_from_prescription(reopened, catalog=catalog)
    # Outside the stop but still inside its opaque rim, so the last ray must be blocked.
    pupil = [(0, .25), (0, .7), (0, .99), (0, 1.01)]
    before, after = (trace_system_pupil(p, source_id="SRC1", pupil_coordinates=pupil, catalog=catalog)["rays"]
                     for p in (project, other))
    for a, b in zip(before[:-1], after[:-1], strict=True):
        hit, = a["observations"]
        copy, = b["observations"]
        assert hit["v_mm"] == pytest.approx(copy["v_mm"], abs=1e-12)
        assert hit["direction_v"] == pytest.approx(copy["direction_v"], abs=1e-12)
    assert not before[-1]["observations"] and not after[-1]["observations"]


def test_extended_quadratic_and_eighteenth_power_round_trip(catalog):
    rx = read_zmx(_lens(_extended(a2=".001")))
    project = project_from_prescription(rx, catalog=catalog)
    exported = export_prescription(project, catalog=catalog)
    assert exported.ok, exported.report["entries"]
    assert exported.report["read_back"]["surface_table_equal"]
    copy = read_zmx(exported.text).surfaces[0]
    assert copy.sag == rx.surfaces[0].sag
    assert copy.aspheric_mm == rx.surfaces[0].aspheric_mm


def test_non_mm_normalization_and_quadratic_match_evenasph():
    source = _lens(_extended(".2", ".001"), unit="CM")
    rx = read_zmx(source)
    surface = rx.surfaces[0]
    assert surface.sag.terms == ((2, 0, D(".01") / 4), (0, 2, D(".01") / 4))
    assert surface.aspheric_mm[-1] == D(".007") / 2**18
    even = read_zmx(_lens("TYPE EVENASPH\nPARM 1 .025\nPARM 2 .625\nDIAM 2", unit="CM")).surfaces[0]
    assert even.sag == surface.sag
    assert even.aspheric_mm[0] == surface.aspheric_mm[0]
    assert any(w.code == "CONVERSION_ROUNDED" and w.location.column == "XDAT"
               for w in read_zmx(_lens(_extended("3"))).warnings)


@pytest.mark.parametrize(("source", "column"), [
    (_extended("0"), "XDAT"), (_extended("-1"), "XDAT"),
    (_extended().replace("XDAT 1 9", "XDAT 1 10"), "XDAT"),
    (_extended().replace("XDAT 1 9", "XDAT 1 8"), "XDAT"),
    (_extended().replace("XDAT 6 0", "XDAT 7 0"), "XDAT"),
    (_extended().replace('XDAT 6 0 0 0 1 0 0 ""', ''), "XDAT"),
    (_extended().replace("XDAT 3 0 0", "XDAT 3 0 1"), "XDAT"),
    (_extended() + "\nPARM 2 1", "PARM"),
    ("TYPE EVENASPH\nPARM 9 .01\nDIAM 1", "PARM"),
    ("TYPE STANDARD\nXDAT 4 .03\nDIAM 1", "XDAT"),
    ("TYPE STANDARD\nBLNK\nXDAT 4 .03\nDIAM 1", "XDAT"),
    ("DIAM 1\nOEMA 0.2 1\nMEMA 2", "OEMA"),
    ("DIAM 1\nOEMA -0.2\nMEMA 2", "OEMA"),
    ("DIAM 1\nOEMA 0.2\nMEMA 1.1", "OEMA"),
    ("DIAM 1\nOEMA NaN\nMEMA 2", "OEMA"),
    ("DIAM 0 1\nCLAP 0 1 0\nMEMA 1.5 1", "DIAM"),
    ("DIAM -1 1\nCLAP 0 1 0", "DIAM"),
    ("DIAM 1\nCLAP 0 1.5 0", "CLAP"),
    ("DIAM 1\nCLAP 0 1.5 0\nMEMA 2", "CLAP"),
])
def test_unknown_or_inconsistent_profile_data_are_refused(source, column):
    with pytest.raises(PrescriptionImportError) as caught:
        read_zmx(_lens(source))
    where = caught.value.problems[0].location
    assert where.column == column and where.surface == "1" and where.row


def test_independent_radius_errors_on_an_extended_surface_are_collected():
    source = _lens("TYPE XASPHERE\nXDAT 1 1\nXDAT 2 0\nXDAT 3 1\nDIAM 1\nOEMA -1\nMEMA -2 1")
    with pytest.raises(PrescriptionImportError) as caught:
        read_zmx(source)
    assert [p.location.column for p in caught.value.problems] == ["XDAT", "OEMA", "MEMA"]


def test_legacy_annular_mirror_without_a_rim_uses_the_explicit_opening():
    source = _lens("DIAM 1\nCLAP .2 1.2 0", glass="MIRROR")
    rx = read_zmx(source)
    front = rx.surfaces[0]
    assert front.clear_semi_diameter_mm == D("1.2") and front.hole_radius_mm == D(".2")
    assert any(w.code == "MIRROR_APERTURE_OVERRIDES_DIAM" and w.location.column == "CLAP" for w in rx.warnings)


def test_report_multiple_blockers_in_file_order():
    source = _lens("TYPE BICONIC\nDIAM 1\nOEMA .2 1\nOBSC 0 1", "DIAM 2\nOEMA .1 1\nUNHANDLED 1")
    source = source.replace("PWAV 1", "PWAV 1\nOTHER 2")
    with pytest.raises(PrescriptionImportError) as caught:
        read_zmx(source)
    locations = [p.location for p in caught.value.problems]
    assert [p.column for p in locations] == ["OTHER", "TYPE", "OEMA", "OBSC", "OEMA", "UNHANDLED"]
    assert [p.surface for p in locations] == [None, "1", "1", "1", "2", "2"]
    assert all(source.splitlines()[p.row - 1].split()[0] == p.column for p in locations)


@pytest.mark.parametrize("field, power", [("aspheric_mm", "A22"), ("odd_aspheric_mm", "A21")])
def test_writer_refuses_terms_beyond_native_limit(catalog, field, power):
    project = project_from_prescription(read_zmx(_lens(_extended())), catalog=catalog)
    table, _ = extract_surface_table(project)
    high = replace(table.surfaces[0], **{field: (D(0),) * 9 + (D("1e-16"),)})
    text, entries = write_zmx(replace(table, surfaces=(high, *table.surfaces[1:])))
    assert text is None
    assert any(e.code == "SURFACE_TYPE_UNREPRESENTABLE" and power in e.detail for e in entries)
