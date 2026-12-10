"""The codev-seq/1 and csv-surface-table/1 prescription writers (os-optics#199): Project -> SurfaceTable -> text.

Round trips on the repository's fixtures: P0 = import(fixture), Z = export(P0), P1 = import(Z) with the format's own reader.
P0 and P1 must hold the same surface table (exactly, for what the format states), the same indices at the design
wavelengths, the same stop, the same paraxial properties and traced rays, and export(P1) must be Z byte for byte. Each new
refusal and degradation code has a negative case: it is named in the report, and no text is written for a refusal.
"""

from __future__ import annotations

import copy
import json
import math
from decimal import Decimal
from pathlib import Path

import pytest

from os_optics.local import load_public_catalog
from os_optics.local.paraxial import paraxial_analysis
from os_optics.local.system_aperture import trace_system_pupil
from os_optics.native_library.materials import design_index
from os_optics.prescription import WRITE_FORMATS, export_prescription, extract_surface_table, import_prescription, read_prescription_project
from os_optics.prescription.csv_table import read_csv_surface_table
from os_optics.prescription.project import _standalone
from os_optics.prescription.seq import read_seq

FIXTURES = Path(__file__).parent / "fixtures"
ZMX = FIXTURES / "zmx"
ZOOM = ZMX / "zoom" / "US20130335830_Example01P.zmx"
CSV_FIXTURES = FIXTURES / "prescriptions"
#: CSV fixtures that import alone (their glasses defined in the file) as coaxial Projects; lens_cylindrical is not
#: coaxial (its export is refused, below), the others name catalogue glasses this test does not load.
CSV_CASES = sorted(p.stem for p in CSV_FIXTURES.glob("*.csv")
                   if p.stem not in {"lens_cylindrical", "doublet_singlet", "doublet_singlet_inch", "cooke_triplet"})


@pytest.fixture(scope="module")
def catalogs():
    return {"microscope": load_public_catalog(ZMX / "microscope-glasses.json"), "zoom": load_public_catalog(ZMX / "zoom" / "catalog.json"),
            "kingslake": load_public_catalog(FIXTURES / "len" / "catalog.json")}


def _csv_project(name: str):
    return _standalone(import_prescription((CSV_FIXTURES / f"{name}.csv").read_text(encoding="utf-8"), glass_source="inline"))


@pytest.fixture(scope="module")
def projects(catalogs):
    m = catalogs["microscope"]
    found = {
        "5000548a": (read_prescription_project(ZMX / "5000548a.zmx", catalog=m), m),
        "US04384765-1": (read_prescription_project(ZMX / "US04384765-1.zmx", catalog=m), m),
        "zoom": (read_prescription_project(ZOOM, catalog=catalogs["zoom"]), catalogs["zoom"]),
        "asphere": (read_prescription_project(FIXTURES / "seq" / "asphere.seq", catalog=None), None),
        "kingslake": (read_prescription_project(FIXTURES / "len" / "kingslake.len", catalog=catalogs["kingslake"]), catalogs["kingslake"]),
    }
    found.update({name: (_csv_project(name), None) for name in CSV_CASES})
    return found


def _reopen(fmt: str, text: str, catalog, tmp_path: Path):
    if fmt == "csv":  # (a CSV surface table is imported as a unit; a Project opened from it alone is ``_standalone``)
        return _standalone(import_prescription(text, catalog=catalog))
    path = tmp_path / "export.seq"
    path.write_text(text, encoding="utf-8", newline="")
    return read_prescription_project(path, catalog=catalog)


def _lenses(project) -> list[str]:
    return [c.instance_id for c in project.components if c.optical_model_id and c.instance_id.startswith("L")]


def _codes(report, status: str) -> set[str]:
    return {e["code"] for e in report["entries"] if e["status"] == status}


STATES = [("5000548a", None), ("zoom", "config-1"), ("zoom", "config-2"), ("zoom", "config-3"), ("asphere", None),
          ("kingslake", None)] + [(name, None) for name in CSV_CASES]
#: Fixtures whose glasses the .seq file names (catalogue names) or copies node for node (a private table): exact.
SEQ_EXACT = {"5000548a", "zoom", "asphere"}


@pytest.mark.parametrize(("name", "configuration"), STATES)
def test_seq_round_trip(projects, tmp_path, name, configuration):
    p0, catalog = projects[name]
    exported = export_prescription(p0, format="seq", configuration_id=configuration, catalog=catalog)
    report = exported.report
    assert exported.ok, report["entries"]
    assert report["format"] == "codev-seq/1" and report["status"] == "DEGRADED" and not report["refused"]
    read_back = report["read_back"]
    assert read_back["opened"] and read_back["independent"] is False and "seq" in read_back["reader"]
    degraded = _codes(report, "DEGRADED")
    allowed = {"FIELD_WEIGHTS_UNKNOWN", "EDGE_AS_OPAQUE_RIM", "IMAGE_DETAIL_NOT_EXPORTED"}
    if name in SEQ_EXACT:
        assert degraded <= allowed and read_back["surface_table_equal"] and read_back["max_index_difference"] == 0
    else:  # a Sellmeier glass sampled as a private table: the indices at the design wavelengths to the reader's 28 digits
        assert degraded <= allowed | {"PRIVATE_GLASS", "READBACK_DIFFERS"} and "PRIVATE_GLASS" in degraded
        assert read_back["max_index_difference"] < 1e-20

    p1 = _reopen("seq", exported.text, catalog, tmp_path)
    base = p0.configured(configuration) if configuration else p0
    table0, _ = extract_surface_table(p0, configuration_id=configuration)
    table1, _ = extract_surface_table(p1)
    a, b = table0.optics(), table1.optics()
    a["image"].pop("semi_diameter_mm"), b["image"].pop("semi_diameter_mm")  # (SI takes no aperture: IMAGE_DETAIL_NOT_EXPORTED)
    materials_a, materials_b = a.pop("materials"), b.pop("materials")
    assert a == b  # surfaces, stop, conjugates, wavelengths, fields, aperture, environment: decimal strings, exactly
    if name in SEQ_EXACT:
        assert materials_a == materials_b
    else:
        assert [m["material_id"] for m in materials_a] == [m["material_id"] for m in materials_b]
        for x, y in zip(materials_a, materials_b):
            assert y["dispersion_kind"] == "TABULATED" and abs(Decimal(x["nd"]) - Decimal(y["nd"])) < Decimal("1e-6")
    before = {m.material_id: m for m in base.model_materials}
    after = {m.material_id: m for m in p1.model_materials}
    for mid in before:
        for wave in table0.wavelengths_vacuum_nm:
            delta = abs(design_index(before[mid], before[mid].dispersion, wave) - design_index(after[mid], after[mid].dispersion, wave))
            assert delta == 0 if name in SEQ_EXACT else delta < Decimal("1e-20"), (mid, wave)

    primary = float(table0.wavelengths_vacuum_nm[table0.primary_wavelength_index])
    first = paraxial_analysis(base, {"components": _lenses(base), "wavelength_nm": primary}, catalog=catalog)["system"]
    second = paraxial_analysis(p1, {"components": _lenses(p1), "wavelength_nm": primary}, catalog=catalog)["system"]
    for key in ("efl_mm", "bfl_mm", "ffd_mm"):
        assert math.isclose(first[key], second[key], rel_tol=1e-10), key
    pa, pb = base.system_aperture, p1.system_aperture
    assert (pa.kind, pa.value) == (pb.kind, pb.value)
    if pa.entrance_pupil_z_mm is not None:  # (P1's frame starts at the file's first surface)
        assert math.isclose(float(pa.entrance_pupil_z_mm) - float(table0.origin_z_mm), float(pb.entrance_pupil_z_mm), abs_tol=1e-9)

    again = export_prescription(p1, format="seq", catalog=catalog)
    assert again.text == exported.text  # idempotent: export(P1) is Z byte for byte
    assert export_prescription(p0, format="codev-seq/1", configuration_id=configuration, catalog=catalog).text == exported.text


@pytest.mark.parametrize(("name", "configuration"), STATES)
def test_csv_round_trip(projects, tmp_path, name, configuration):
    p0, catalog = projects[name]
    exported = export_prescription(p0, format="csv", configuration_id=configuration, catalog=catalog)
    report = exported.report
    if name == "asphere":  # a tabulated private glass has no [materials] form
        assert not exported.ok and report["refused"] == ["MATERIAL_UNREPRESENTABLE"] and exported.text is None
        return
    assert exported.ok, report["entries"]
    assert report["format"] == "csv-surface-table/1" and report["status"] == "DEGRADED"
    read_back = report["read_back"]
    assert read_back["opened"] and read_back["surface_table_equal"] and read_back["max_index_difference"] == 0
    assert read_back["not_compared"] == ["wavelengths", "fields", "aperture.kind", "aperture.value", "image.semi_diameter_mm"]
    assert _codes(report, "DEGRADED") <= {"FIELDS_NOT_EXPORTED", "WAVELENGTHS_NOT_EXPORTED", "SYSTEM_APERTURE_NOT_EXPORTED",
                                           "IMAGE_DETAIL_NOT_EXPORTED"}
    assert {"FIELDS_NOT_EXPORTED", "WAVELENGTHS_NOT_EXPORTED", "SYSTEM_APERTURE_NOT_EXPORTED"} <= _codes(report, "DEGRADED")
    assert _codes(report, "EXACT") & {"GLASS_CATALOG_NAME", "MATERIAL_DEFINED_IN_FILE"}

    p1 = _reopen("csv", exported.text, catalog, tmp_path)
    base = p0.configured(configuration) if configuration else p0
    table0, _ = extract_surface_table(p0, configuration_id=configuration)
    table1, _ = extract_surface_table(p1)
    a, b = table0.optics(), table1.optics()
    for data in (a, b):
        for key in ("wavelengths", "fields"):
            data.pop(key)
        data["aperture"].pop("kind"), data["aperture"].pop("value"), data["image"].pop("semi_diameter_mm")
    assert a == b  # surfaces, stop, conjugates, materials, environment: decimal strings, exactly
    before = {m.material_id: m for m in base.model_materials}
    after = {m.material_id: m for m in p1.model_materials}
    for mid in before:
        for wave in (*table0.wavelengths_vacuum_nm, Decimal("550")):
            if Decimal(before[mid].valid_band_nm.min_nm) <= wave <= Decimal(before[mid].valid_band_nm.max_nm):
                assert design_index(before[mid], before[mid].dispersion, wave) == design_index(after[mid], after[mid].dispersion, wave)

    primary = float(table0.wavelengths_vacuum_nm[table0.primary_wavelength_index])
    first = paraxial_analysis(base, {"components": _lenses(base), "wavelength_nm": primary}, catalog=catalog)["system"]
    second = paraxial_analysis(p1, {"components": _lenses(p1), "wavelength_nm": primary}, catalog=catalog)["system"]
    for key in ("efl_mm", "bfl_mm", "ffd_mm"):
        assert math.isclose(first[key], second[key], rel_tol=1e-10), key

    again = export_prescription(p1, format="csv", catalog=catalog)
    assert again.text == exported.text  # idempotent: export(P1) is Z byte for byte
    assert exported.text.isascii() and exported.text.startswith("#! format = csv-surface-table/1\n")


def _hits(project, catalog, source: str):
    rays = trace_system_pupil(project, source_id=source, pupil_coordinates=((0.0, 0.0), (0.0, 0.9), (0.9, 0.0), (0.0, -0.9)),
                              catalog=catalog)["rays"]
    return [(r["pupil_coordinate"], r["wavelength_nm"], [(h["u_mm"], h["v_mm"]) for h in r["observations"]]) for r in rays]


@pytest.mark.parametrize(("fmt", "name"), [("seq", "5000548a"), ("seq", "asphere"), ("seq", "double_gauss_6"), ("csv", "double_gauss_6"),
                                           ("csv", "lens_even_asphere")])
def test_traced_rays_agree_after_the_round_trip(projects, tmp_path, fmt, name):
    p0, catalog = projects[name]
    p1 = _reopen(fmt, export_prescription(p0, format=fmt, catalog=catalog).text, catalog, tmp_path)
    sources = [c.instance_id for c in p0.components if c.source_model]
    assert sources == [c.instance_id for c in p1.components if c.source_model]
    for source in sources:
        first, second = _hits(p0, catalog, source), _hits(p1, catalog, source)
        assert len(first) == len(second) > 0
        for (pupil_a, wave_a, hits_a), (pupil_b, wave_b, hits_b) in zip(first, second):
            assert (pupil_a, wave_a) == (pupil_b, wave_b) and len(hits_a) == len(hits_b) == 1
            assert max(abs(u - v) for x, y in zip(hits_a, hits_b) for u, v in zip(x, y)) <= 1e-9  # image intercepts, mm


# --- the texts


def test_the_seq_text_states_the_subset(projects):
    p0, catalog = projects["5000548a"]
    text = export_prescription(p0, format="seq", catalog=catalog).text
    lines = text.split("\n")
    assert lines[1:5] == ["RDM", "LEN", "TITLE 'Exported from an OS Optics Project'", "DIM M"]
    assert "NAO 0.25" in lines and "TEM 20" in lines and "REF 2" in lines and "WTW 1 1 1" in lines
    assert "WL 486.1327 587.5618 656.2725" in lines  # the F, d and C lines, back in standard air
    assert "XOB 0 0" in lines and "YOB 0 0.5" in lines and "SO 0 12.893" in lines
    assert "S 15.387000000000000150869535 1.106 'LAC7_HOYA'" in lines and "S 7.59600000000000041778 2.902 'CAF2_INFRARED'" in lines
    stop = lines.index('  SLB "L3/S2"')
    assert lines[stop + 1] == "  STO"
    assert "  CIR 3.729296436505" in lines and "  CIR EDG 3.798622685871" in lines
    assert lines[-3:] == ["SI 0 0", "GO", ""] and text.isascii() and "\r" not in text
    zoom, zoom_catalog = projects["zoom"]
    text = export_prescription(zoom, format="seq", configuration_id="config-1", catalog=zoom_catalog).text
    assert "EPD 3.6" in text and "  ASP\n  K " in text and "\n  A " in text
    # a glass is named under its manufacturer (the catalogue tag OHARA-2018-10-19 also holds it)
    assert "'S-NPH53_OHARA'" in text and "OHARA-2018" not in text


def test_the_seq_private_glass_table(projects):
    p0, _ = projects["asphere"]
    exported = export_prescription(p0, format="seq", catalog=None)
    entry = next(e for e in exported.report["entries"] if e["code"] == "PRIVATE_GLASS")
    assert entry["status"] == "EXACT" and entry["where"] == "E48"
    assert "PRV\n  PWL 400 404.7 440 460 480 &\n" in exported.text and "  'E48' 1.5484 1.5476 1.5427 1.5404 1.5384 &\n" in exported.text
    lens, _ = projects["lens_biconvex"]
    exported = export_prescription(lens, format="seq", catalog=None)
    entry = next(e for e in exported.report["entries"] if e["code"] == "PRIVATE_GLASS")
    assert entry["status"] == "DEGRADED" and "PCHIP" in entry["detail"] and "within" in entry["detail"]
    assert "28 significant digits" in entry["detail"]


def test_the_csv_text_states_the_subset(projects):
    p0, catalog = projects["5000548a"]
    exported = export_prescription(p0, format="csv", catalog=catalog)
    lines = exported.text.split("\n")
    assert lines[:5] == ["#! format = csv-surface-table/1", "#! units = mm", "#! wavelengths_in = VACUUM", "#! temperature_c = 20",
                         "#! pressure_pa = 101325"]
    assert "OBJ,,12.893,,,,,,,object" in lines and lines[-2] == "IMA,,,,,,,,,image"
    assert "1,15.387000000000000150869535,1.106,ID:HOYA_LAC7,3.729296436505,3.798622685871,,,,L1/S1" in lines
    assert "6,9.33799999999999964590304,0.1,,4.084267179051,4.084267179051,,yes,,L3/S2" in lines
    king, king_catalog = projects["kingslake"]
    text = export_prescription(king, format="csv", catalog=king_catalog).text
    assert "[materials]" in text and ",AIR\n" in text  # SK4 and F4: glass-catalogue Sellmeier laws on air wavelengths


def test_write_formats_and_aliases():
    assert list(WRITE_FORMATS) == ["zemax-zmx/1", "surface-table-json/1", "codev-seq/1", "csv-surface-table/1"]


# --- refusals and degradations: named, and no text for a refusal


def _refused(result, *codes: str) -> list[dict]:
    assert not result.ok and result.text is None
    assert result.report["status"] == "REFUSED" and not result.report["written"]
    assert set(codes) <= set(result.report["refused"]), result.report["refused"]
    return [e for e in result.report["entries"] if e["status"] == "REFUSED" and e["code"] in codes]


def _entry(result, code: str, status: str) -> dict:
    return next(e for e in result.report["entries"] if e["code"] == code and e["status"] == status)


def _edited(project, edit) -> dict:
    data = copy.deepcopy(project.payload())
    edit(data)
    return data


@pytest.mark.parametrize("fmt", ["seq", "csv"])
def test_a_negative_spacing_is_refused(projects, fmt):
    p0, catalog = projects["US04384765-1"]  # its stop lies inside the sag of L4's first surface: spacing -0.0244 mm
    entries = _refused(export_prescription(p0, format=fmt, catalog=catalog), "SPACING_UNREPRESENTABLE")
    assert entries[0]["where"] == "STOP/stop" and "-0.02444761619235" in entries[0]["detail"]


@pytest.mark.parametrize("fmt", ["seq", "csv"])
def test_a_folded_reflecting_system_and_a_cylinder_are_refused(catalogs, fmt):
    keck = read_prescription_project(ZMX / "Keck_f13.zmx", catalog=catalogs["microscope"])
    _refused(export_prescription(keck, format=fmt, catalog=catalogs["microscope"]), "REFLECTION_UNSUPPORTED")
    _refused(export_prescription(_csv_project("lens_cylindrical"), format=fmt, catalog=None), "SURFACE_TYPE_UNREPRESENTABLE")


def test_seq_refuses_another_environment(projects):
    p0, _ = projects["lens_biconvex"]
    warm = _edited(p0, lambda d: d.__setitem__("environment", {"temperature_c": "25", "pressure_pa": "101325",
                                                                "air_model": "EDLEN_1953_OPTICSTUDIO"}))
    entries = _refused(export_prescription(warm, format="seq", catalog=None), "ENVIRONMENT_UNREPRESENTABLE")
    assert "TEM 20" in entries[0]["detail"]
    exported = export_prescription(warm, format="csv", catalog=None)  # the CSV states the environment
    assert exported.ok and "#! temperature_c = 25\n" in exported.text and exported.report["read_back"]["surface_table_equal"]


def test_seq_refuses_a_wavelength_outside_the_air_range(projects):
    p0, _ = projects["lens_biconvex"]

    def deep_ultraviolet(d):  # 180.02 nm in vacuum is 179.96 nm in air: below the reader's 180 nm
        d["model_materials"][0]["dispersion"] = {"kind": "CONSTANT_INDEX", "refractive_index": "1.5"}
        d["model_materials"][0]["valid_band_nm"]["min_nm"] = "180"
        d["optical_models"][0]["model"]["valid_band_nm"]["min_nm"] = "180"
        d["system_aperture"]["primary_wavelength_nm"] = 180.02
        for component in d["components"]:
            if component.get("source_model"):
                component["source_model"]["wavelength_nm"] = 180.02

    entries = _refused(export_prescription(_edited(p0, deep_ultraviolet), format="seq", catalog=None), "WAVELENGTH_UNREPRESENTABLE")
    assert entries[0]["where"] == "wavelength 1" and "180.02" in entries[0]["detail"]


def test_seq_refuses_a_project_without_an_image_plane(projects):
    p0, catalog = projects["5000548a"]
    entries = _refused(export_prescription(_edited(p0, lambda d: d.__setitem__("observations", [])), format="seq", catalog=catalog),
                       "IMAGE_NOT_STATED")
    assert "afocal" in entries[0]["detail"]


def test_seq_refuses_a_reserved_private_glass_name(projects):
    p0, _ = projects["lens_biconvex"]
    old = p0.model_materials[0].material_id
    renamed = json.loads(json.dumps(p0.payload()).replace(f'"{old}"', '"END"'))
    entries = _refused(export_prescription(renamed, format="seq", glass="model", catalog=None), "MATERIAL_UNREPRESENTABLE")
    assert entries[0]["where"] == "END"


def test_csv_refuses_a_law_it_has_no_row_for(projects):
    p0, catalog = projects["5000548a"]  # HOYA_LAC7 is a power series
    entries = _refused(export_prescription(p0, format="csv", glass="model", catalog=catalog), "MATERIAL_UNREPRESENTABLE")
    assert entries[0]["where"] == "HOYA_LAC7" and "POWER_SERIES" in entries[0]["detail"]
    assert _entry(export_prescription(p0, format="csv", glass="model", catalog=catalog), "MATERIAL_DEFINED_IN_FILE", "EXACT")["where"] == "INFRARED_CAF2"


def test_seq_degrades_glasses_to_private_tables_under_model(projects):
    p0, catalog = projects["5000548a"]
    exported = export_prescription(p0, format="seq", glass="model", catalog=catalog)
    assert exported.ok and "GLASS_CATALOG_NAME" not in {e["code"] for e in exported.report["entries"]}
    entries = [e for e in exported.report["entries"] if e["code"] == "PRIVATE_GLASS"]
    assert [e["where"] for e in entries] == ["HOYA_LAC7", "INFRARED_CAF2"] and {e["status"] for e in entries} == {"DEGRADED"}
    assert "'HOYA_LAC7'" in exported.text and "'INFRARED_CAF2'" in exported.text
    p1 = read_seq(exported.text)
    assert {m.name for m in p1.materials} == {"HOYA_LAC7", "INFRARED_CAF2"}


def test_csv_states_what_it_does_not_hold(projects):
    p0, catalog = projects["5000548a"]
    exported = export_prescription(p0, format="csv", catalog=catalog)
    assert "on-axis" in _entry(exported, "FIELDS_NOT_EXPORTED", "DEGRADED")["detail"]
    assert "550 nm" in _entry(exported, "WAVELENGTHS_NOT_EXPORTED", "DEGRADED")["detail"]
    assert "OBJECT_NA 0.25" in _entry(exported, "SYSTEM_APERTURE_NOT_EXPORTED", "DEGRADED")["detail"]
    king, king_catalog = projects["kingslake"]
    assert _entry(export_prescription(king, format="csv", catalog=king_catalog), "IMAGE_DETAIL_NOT_EXPORTED", "DEGRADED")


def test_csv_degrades_differing_element_bands(projects):
    p0, catalog = projects["5000548a"]
    narrowed = _edited(p0, lambda d: d["optical_models"][0]["model"]["valid_band_nm"].__setitem__("max_nm", "650"))
    exported = export_prescription(narrowed, format="csv", catalog=catalog)
    entry = _entry(exported, "VALID_BAND_NOT_EXPORTED", "DEGRADED")
    assert entry["where"] == "optical_models" and "wavelength_min_nm" not in exported.text


def test_csv_coatings_by_catalog_name_and_by_definition(projects, catalogs, tmp_path):
    p0, catalog = projects["5000548a"]
    published = catalog.coatings[0]

    def coated(d):
        d["model_coatings"] = [published.model_dump(mode="json", exclude_none=True)]
        d["optical_models"][0]["model"]["surfaces"][0]["coating_id"] = published.coating_id

    exported = export_prescription(_edited(p0, coated), format="csv", catalog=catalog)
    assert _entry(exported, "COATING_CATALOG_NAME", "EXACT")["where"] == "L1/S1"
    assert f",ID:HOYA_LAC7,3.729296436505,3.798622685871,,,{published.coating_id},L1/S1" in exported.text
    assert exported.report["read_back"]["surface_table_equal"]
    assert _entry(export_prescription(_edited(p0, coated), format="seq", catalog=catalog), "COATING_NOT_EXPORTED", "DEGRADED")

    defined = """#! format = csv-surface-table/1
#! wavelength_min_nm = 400
#! wavelength_max_nm = 1100
surface,radius,thickness,material,semi_diameter,coating,stop
1,50,5,GLASS1,10,SP_AR,yes
2,-50,40,,10,TABLE_AR,
[materials]
name,kind,index,min_nm,max_nm
GLASS1,CONSTANT_INDEX,1.5,400,1100
[coatings]
name,kind,wavelength_nm,aoi_deg,r_s,r_p,t_s,t_p,transmission_phase_s,transmission_phase_p,basis,min_aoi_deg,max_aoi_deg
TABLE_AR,ANTI_REFLECTION,400,0,0.01,0.01,0.99,0.99,0.1,0.3,Fixture table,,
TABLE_AR,,400,30,0.02,0.005,0.97,0.994,0.1,0.3,,,
TABLE_AR,,1100,0,0.012,0.012,0.988,0.988,0.2,0.5,,,
TABLE_AR,,1100,30,0.022,0.006,0.968,0.993,0.2,0.5,,,
SP_AR,ANTI_REFLECTION,400,,0.02,0.01,0.97,0.98,0,0,,0,10
SP_AR,,1100,,0.03,0.02,0.96,0.97,0,0,,,
"""
    lens = _standalone(import_prescription(defined, glass_source="inline"))
    exported = export_prescription(lens, format="csv", catalog=None)
    assert exported.ok, exported.report["entries"]
    assert {e["where"] for e in exported.report["entries"] if e["code"] == "COATING_DEFINED_IN_FILE"} == {"L1/S1", "L1/S2"}
    assert exported.report["read_back"]["surface_table_equal"]
    reopened = _standalone(import_prescription(exported.text, glass_source="inline"))
    assert ({c.coating_id: c.model_dump(mode="json") for c in reopened.model_coatings}
            == {c.coating_id: c.model_dump(mode="json") for c in lens.model_coatings})
    assert export_prescription(reopened, format="csv", catalog=None).text == exported.text


def test_csv_reads_back_with_its_own_reader(projects):
    p0, catalog = projects["double_gauss_6"]
    text = export_prescription(p0, format="csv-surface-table/1", catalog=None).text
    rx = read_csv_surface_table(text)
    assert [s.label for s in rx.surfaces][:2] == ["1", "2"] and rx.band_nm == (Decimal("320"), Decimal("2500"))
