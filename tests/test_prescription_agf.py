"""Synthetic AGF files exercise matching, the native material contracts and complete prescription round trips."""

from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal

import pytest

from os_optics.catalog_materials import lookup_material
from os_optics.local.system_aperture import trace_system_pupil
from os_optics.prescription import (
    AgfSource,
    PrescriptionImportError,
    compare_agf_materials,
    export_prescription,
    extract_surface_table,
    import_prescription,
    merge_into_project,
    prescription_identity,
    read_agf_catalog,
    read_prescription_project,
)

# One powered element, a separate aperture plate and a window fixed relative to the image. Dimensions are in mm.
LENS = """MODE SEQ
UNIT MM
GCAT LAB-A
FLOA
ENVD 20 1 0
FTYP 0 0 1 3
XFLN 0
YFLN 0
WAVM 1 0.47 1
WAVM 2 0.55 2
WAVM 3 0.65 1
PWAV 2
SURF 0
 DISZ INFINITY
SURF 1
 CURV .05
 DIAM 5 1
 GLAS TEST-A
 DISZ 3
SURF 2
 CURV -.02
 DIAM 5 1
 DISZ 1
SURF 3
 STOP
 DIAM 1 1
 MEMA 2 1
 DISZ 15
SURF 4
 DIAM 6 1
 GLAS TEST-A
 DISZ .5
SURF 5
 DIAM 6 1
 DISZ 2
SURF 6
 DIAM 4 1
"""
LINES = (440, 490, 550, 590, 670)


def _index(formula, wave, offset=0):
    q = (wave / 1000) ** 2
    if formula == 1:
        return math.sqrt(2.25 + offset + 0.01 / q)
    if formula == 2:
        return math.sqrt(1 + (1.25 + offset) * q / (q - 0.01))
    return 1.49 + offset + 0.005 / (q - 0.028)


def _text(formula=1, *, name="TEST-A", offset=0):
    nd, nf, nc = [_index(formula, wave, offset) for wave in (587.5618, 486.1327, 656.2725)]
    cd = {1: f"{2.25 + offset} 0 .01 0 0 0", 2: f"{1.25 + offset} .01 0 0 0 0",
          3: f"{1.49 + offset} .005 0 0 0 0"}[formula]
    return f"""NM {name} {formula} 0 {nd} {(nd - 1) / (nf - nc)}
CD {cd} 0 0 0 0
TD 1e-5 0 0 0 0 0 20
LD .4 .8
IT .68 .99 5
IT .44 .98 5
"""


def _source(text, *, encoding="utf-8", maker="LAB"):
    data = text.encode(encoding)
    return AgfSource(data, hashlib.sha256(data).hexdigest(), maker, encoding if encoding == "gb18030" else None)


def _catalog(text=None, **kwargs):
    return read_agf_catalog({"lab-a": _source(text or _text())}, catalog_version="2025-01-02.1",
                            materials={"TEST-A": "LAB-A:TEST-A"}, **kwargs)


def _project(tmp_path, text, catalog, **kwargs):
    path = tmp_path / "example.zmx"
    path.write_text(text, encoding="utf-8", newline="")
    return read_prescription_project(path, catalog=catalog, **kwargs)


@pytest.mark.parametrize("formula,encoding", [(1, "utf-16"), (2, "utf-8-sig"), (3, "gb18030")])
def test_agf_laws_and_references(formula, encoding):
    source = _source("CC 测试\n" + _text(formula), encoding=encoding)
    catalog = read_agf_catalog({"LAB-A": source}, catalog_version="2025-01-02.1", materials={"M": "LAB-A:TEST-A"})
    material = catalog.material("M")
    assert material.index_reference.source_band_nm == ("400", "800")
    assert material.index_reference.relative_to_air and material.index_reference.air_wavelength
    assert material.bulk_loss.wavelength_nm == ("440", "680")
    assert material.bulk_loss.internal_transmittance == ("0.98", "0.99")
    assert material.bulk_loss.thickness_mm == ("5", "5")
    assert material.thermo_optic.reference_temperature_c == "20"
    assert material.thermo_optic.valid_temperature_c is None
    values = catalog.indices("M", LINES)
    assert list(map(float, values)) == pytest.approx([_index(formula, wave) for wave in LINES], abs=1e-14)
    assert lookup_material(catalog, "LAB:TEST-A", at_nm=550)["resolution"]["resolved"] == "M"
    assert lookup_material(catalog, "ID:M")["resolution"]["resolved"] == "M"
    assert catalog.record("M")["source_row"] == 2
    with pytest.raises(PrescriptionImportError, match="MATERIAL_OUTSIDE_BAND"):
        catalog.indices("M", [399.999])
    with pytest.raises(PrescriptionImportError, match="GLASS_UNKNOWN"):
        catalog.indices("ABSENT", [550])


@pytest.mark.parametrize("edit,detail", [
    (lambda text: text.replace("TEST-A 1", "TEST-A 9"), "unsupported AGF formula"),
    (lambda text: text.replace("CD 2.25", "CD 2.26"), "NM n_d"),
    (lambda text: text.replace("CD 2.25", "CD NaN"), "invalid AGF number"),
    (lambda text: text.replace("IT .44 .98", "IT .44 0"), "internal_transmittance"),
    (lambda text: text.replace("LD .4 .8", "LD .4 .8\nLD .45 .78"), "duplicate LD"),
    (lambda text: text.replace("TD 1e-5", "TD"), "TD needs"),
    (lambda text: text.replace("CD 2.25 0", "CD 2.25 0 0"), "NM n_d"),
    (lambda text: text + text, "GLASS_AMBIGUOUS"),
    (lambda text: text.replace("TEST-A", "OTHER"), "GLASS_UNKNOWN"),
])
def test_bad_selected_record_is_never_skipped(edit, detail):
    with pytest.raises(PrescriptionImportError, match=detail):
        _catalog(edit(_text()))


def test_checked_version_includes_unselected_records_and_precedes_decoding(tmp_path):
    source = _source(_text())
    broken = AgfSource(source.data + b"\x80", source.sha256)
    with pytest.raises(PrescriptionImportError, match="SHA-256 mismatch"):
        read_agf_catalog({"LAB-A": broken}, catalog_version="2025-01-02.1", materials={"TEST-A": "LAB-A:TEST-A"})
    catalog = _catalog()
    project = _project(tmp_path, LENS, catalog)
    other = _catalog("CC New edition\n" + _text())
    unavailable = export_prescription(project, read_back=False)
    assert not unavailable.ok and unavailable.report["refused"] == ["MATERIAL_UNREPRESENTABLE"]
    result = export_prescription(project, catalog=other, read_back=False)
    assert not result.ok and "MATERIAL_UNREPRESENTABLE" in result.report["refused"]
    row, = compare_agf_materials(catalog, other, wavelengths_air_nm=LINES)
    assert row["record_equal"] and row["max_abs_delta_n"] == "0"
    assert row["before"]["source_sha256"] != row["after"]["source_sha256"]
    revised, = compare_agf_materials(catalog, _catalog(_text(offset=0.01)), wavelengths_air_nm=LINES)
    assert not revised["record_equal"] and Decimal(revised["max_abs_delta_n"]) > 0


@pytest.mark.parametrize("td,expected", [("TD 1e-5 0 0 0 0 0 25", "25"), ("", "20")])
def test_reference_air_follows_td_or_defaults_to_standard(td, expected):
    material = _catalog(_text().replace("TD 1e-5 0 0 0 0 0 20", td)).material("TEST-A")
    air = material.index_reference.reference_air
    assert (air.temperature_c, air.pressure_pa) == (expected, "101325")


def test_named_glass_uses_the_agf_reference_temperature_for_its_saved_constants(tmp_path):
    catalog = _catalog(_text().replace("TD 1e-5 0 0 0 0 0 20", "TD 3e-5 0 0 0 0 0 25"))
    project = _project(tmp_path, LENS, catalog)
    nd, nf, nc = catalog.indices("TEST-A", ["587.5618", "486.1327", "656.2725"])
    vd = (nd - 1) / (nf - nc)
    table, _ = extract_surface_table(project)
    # The design table stays at 20 C. A named GLAS must instead agree with the law at the TD reference.
    assert abs(table.materials[0].nd - nd) > Decimal(".00005")
    result = export_prescription(project, catalog=catalog)
    assert result.ok and result.report["read_back"]["prescription_hash_equal"]
    assert result.report["read_back"]["max_index_difference"] == 0
    lines = [line.split() for line in result.text.splitlines() if "GLAS TEST-A" in line]
    assert len(lines) == 2
    for line in lines:
        assert Decimal(line[4]) == nd.quantize(Decimal("1e-10"))
        assert Decimal(line[5]) == vd.quantize(Decimal("1e-8"))
    with pytest.raises(PrescriptionImportError, match="MATERIAL_INVALID"):
        _project(tmp_path, result.text.replace(lines[0][4], str(table.materials[0].nd)), catalog)
    model = export_prescription(project, catalog=catalog, glass="model", read_back=False)
    blank = next(line.split() for line in model.text.splitlines() if "GLAS ___BLANK" in line)
    assert (Decimal(blank[4]), Decimal(blank[5])) == (table.materials[0].nd, table.materials[0].vd)


def test_zmx_named_glass_defaults_require_a_resolved_material(tmp_path, empty_catalog_store):
    import material_catalog36

    named = LENS.replace("GLAS TEST-A", "GLAS TEST-A 0 0 1.50000 40.0")
    # S-FPL51 is close enough to S-FPL53 for ordinary nearest-name substitution.
    with pytest.raises(PrescriptionImportError, match="GLASS_UNKNOWN"):
        _project(tmp_path, named.replace("TEST-A", "S-FPL51"), material_catalog36.catalog())
    short_first = named.replace(" 0 0 1.50000 40.0", "", 1)
    with pytest.raises(PrescriptionImportError, match="GLASS_UNKNOWN"):
        _project(tmp_path, short_first.replace("TEST-A", "S-FPL51"), material_catalog36.catalog())
    with pytest.raises(PrescriptionImportError, match="GLASS_UNKNOWN"):
        _project(tmp_path, named, None)
    catalog = _catalog()
    original = _project(tmp_path, LENS, catalog)
    assert _project(tmp_path, named, catalog).model_materials == original.model_materials
    missing = named.replace("TEST-A", "TEST-X")
    with pytest.raises(PrescriptionImportError, match="GLASS_UNKNOWN"):
        _project(tmp_path, missing, catalog)
    replacement = _catalog(substitutions={"TEST-X": "TEST-A"})
    assert _project(tmp_path, missing, replacement).model_materials == original.model_materials
    with pytest.raises(PrescriptionImportError, match="MATERIAL_INVALID"):
        _project(tmp_path, named.replace("40.0", "41.0"), catalog)


@pytest.mark.parametrize("declaration", ["MOD 1", "___BLANK 0", "___BLANK 1"])
def test_zmx_explicit_model_keeps_default_index_and_abbe(tmp_path, declaration, empty_catalog_store):
    model = LENS.replace("GLAS TEST-A", f"GLAS {declaration} 0 1.5 40")
    project = _project(tmp_path, model, None)
    material, = project.model_materials
    assert Decimal(material.dispersion.refractive_index) == Decimal("1.5")


def test_missing_or_wrong_record_does_not_fall_back_to_saved_or_nearest_index(tmp_path):
    catalog = _catalog()
    bad = LENS.replace("GLAS TEST-A", "GLAS TESTA 0 0 1.5 80")
    with pytest.raises(PrescriptionImportError, match="GLASS_UNKNOWN"):
        _project(tmp_path, bad, catalog)
    with pytest.raises(PrescriptionImportError, match="outside the prescription"):
        _project(tmp_path, LENS.replace("GCAT LAB-A", "GCAT LAB-B"), catalog)
    first, last = LENS.rsplit("GLAS TEST-A", 1)
    with pytest.raises(PrescriptionImportError, match="MATERIAL_INVALID") as error:
        _project(tmp_path, first + "GLAS TEST-A 0 0 1.8 50" + last, catalog)
    assert error.value.problems[0].location.surface == "4"
    report = {}
    project = _project(tmp_path, bad, _catalog(substitutions={"TESTA": "TEST-A"}), report=report, unknown_glass="refuse")
    assert report["glasses"][0]["substituted_for"] == "TESTA"
    assert "GLASS_SUBSTITUTED" in {w["code"] for w in report["warnings"]}
    assert "explicitly replaced" in next(c.custom_part.description for c in project.components if c.instance_id == "L1")


@pytest.mark.parametrize("fmt,redirect", [("zmx", "glass-x"), ("seq", "lab:glass-x")])
@pytest.mark.parametrize("read_back", [False, True])
def test_agf_export_refuses_a_redirect_of_the_written_name(tmp_path, fmt, redirect, read_back):
    catalog = read_agf_catalog(
        {"LAB-A": _source(_text(name="GLASS-X") + _text(name="GLASS-Y", offset=.1 if fmt == "zmx" else 0))},
        catalog_version="2025-01-02.1", materials={"X": "LAB-A:GLASS-X", "Y": "LAB-A:GLASS-Y"},
        substitutions={"TEST-A": "X", redirect: "Y"})
    project = _project(tmp_path, LENS, catalog)
    assert project.model_materials[0].material_id == "X"
    result = export_prescription(project, format=fmt, catalog=catalog, read_back=read_back)
    assert not result.ok and result.report["refused"] == ["MATERIAL_UNREPRESENTABLE"]
    assert not any(e["code"] == "GLASS_CATALOG_NAME" for e in result.report["entries"])
    problem, = [e for e in result.report["entries"] if e["status"] == "REFUSED"]
    assert problem["where"] == "X" and redirect.upper() in problem["detail"] and "'Y'" in problem["detail"]


def test_agf_export_checks_only_the_key_used_by_each_reader(tmp_path):
    catalog = read_agf_catalog(
        {"LAB-A": _source(_text(name="GLASS-X") + _text(name="GLASS-Y"))},
        catalog_version="2025-01-02.1", materials={"X": "LAB-A:GLASS-X", "Y": "LAB-A:GLASS-Y"},
        substitutions={"TEST-A": "X", "GLASS-X": "X", "LAB-A:GLASS-X": "Y", "X": "Y"})
    project = _project(tmp_path, LENS, catalog)
    for fmt, token in (("zmx", "GLAS GLASS-X "), ("seq", "GLASS-X_LAB"), ("csv", "ID:X")):
        result = export_prescription(project, format=fmt, catalog=catalog)
        assert result.ok and token in result.text, result.report["entries"]
        assert result.report["read_back"]["surface_table_equal"]
        assert any(e["code"] == "GLASS_CATALOG_NAME" and e["status"] == "EXACT" for e in result.report["entries"])


@pytest.mark.parametrize("change", [
    {"absorption_coefficient_per_mm": "0"},
    {"scattering_coefficient_per_mm": "0"},
    {"scattering_coefficient_per_mm": "0.25", "anisotropy_g": "0.3"},
])
def test_pinned_agf_loss_declarations_cannot_be_replaced_on_export_or_merge(tmp_path, change):
    catalog = _catalog(_text().split("IT ")[0])
    project = _project(tmp_path, LENS, catalog).payload()
    project["model_materials"][0].update(change)
    for read_back in (False, True):
        result = export_prescription(project, catalog=catalog, read_back=read_back)
        assert not result.ok and result.report["refused"] == ["MATERIAL_UNREPRESENTABLE"]
        problem, = [e for e in result.report["entries"] if e["status"] == "REFUSED"]
        assert all(key in problem["detail"] for key in change)
    source = "surface,radius,thickness,material,semi_diameter\n1,20,4,TEST-A,3\n2,-20,12,,3\n"
    imported = import_prescription(source, catalog=catalog, model_id="second")
    with pytest.raises(PrescriptionImportError, match="different physics") as caught:
        merge_into_project(project, imported)
    assert all(key in str(caught.value) for key in change)


def test_same_designation_needs_an_unambiguous_catalogue():
    catalog = read_agf_catalog(
        {"LAB-A": _source(_text()), "LAB-B": _source(_text(2))}, catalog_version="2025-01-02.1",
        materials={"OLD": "LAB-A:TEST-A", "NEW": "LAB-B:TEST-A"})
    csv = "surface,radius,thickness,material,semi_diameter\n1,20,4,TEST-A,3\n2,-20,12,,3\n"
    with pytest.raises(PrescriptionImportError, match="GLASS_AMBIGUOUS"):
        import_prescription(csv, catalog=catalog)
    result = import_prescription("#! glass_catalogs = LAB-B LAB-A\n" + csv, catalog=catalog)
    assert result.report["glasses"][0]["material_id"] == "NEW"
    assert set(result.report["glasses"][0]["candidates"]) == {"OLD", "NEW"}
    assert result.report["glasses"][0]["formula"] == 2
    candidates = result.report["glasses"][0]["candidate_sources"]
    assert candidates["NEW"]["source_sha256"] != candidates["OLD"]["source_sha256"]
    assert result.model_materials[0].copied_from.source_edition == catalog.material("NEW").identity.source_edition
    assert "local AGF" in result.model_materials[0].basis
    assert json.loads(json.dumps(result.as_dict()))["report"]["catalog_version"] == catalog.catalog_version


@pytest.mark.parametrize("distance", [None, 100, 1000, 2000, 5000])
def test_named_round_trip_preserves_lens_window_and_geometric_probes(tmp_path, distance):
    catalog = _catalog()
    shift = Decimal(0) if distance is None else Decimal(10) / distance
    text = LENS.replace("DISZ 15", f"DISZ {15 + shift}")
    if distance is not None:
        text = text.replace("DISZ INFINITY", f"DISZ {distance}").replace("FTYP 0", "FTYP 1")
    report = {}
    original = _project(tmp_path, text, catalog, report=report)
    record, = report["glasses"]
    assert record["source_sha256"] == _source(_text()).sha256 and record["catalogue_tag"] == "LAB-A"
    exported = export_prescription(original, catalog=catalog)
    assert exported.ok, exported.report["entries"]
    assert "GCAT LAB-A" in exported.text
    assert exported.report["read_back"]["prescription_hash_equal"]
    assert exported.report["read_back"]["max_index_difference"] == 0
    reopened = _project(tmp_path, exported.text, catalog)
    table, _ = extract_surface_table(reopened)
    assert table.object_distance_mm == distance and table.object_at_infinity == (distance is None)
    assert [s.radius_mm for s in table.surfaces] == [20, -50, None, None, None]
    assert [s.thickness_mm for s in table.surfaces] == [3, 1, 15 + shift, Decimal(".5"), 2]
    assert [s.clear_semi_diameter_mm for s in table.surfaces] == [5, 5, 1, 6, 6]
    assert table.stop_index == 2
    assert prescription_identity(reopened)["prescription_hash"] == exported.report["identity"]["prescription_hash"]
    # The selected material data are embedded in the Project. No catalog is needed to trace the saved system.
    def probes(project):
        return trace_system_pupil(project, source_id="SRC1", pupil_coordinates=((0, 0), (0.1, 0.3)))["rays"]

    before, after = probes(original), probes(reopened)
    assert len(before) == len(after) == 6
    for p, q in zip(before, after, strict=True):
        assert len(p["observations"]) == len(q["observations"]) == 1
        for key in ("u_mm", "v_mm", "direction_u", "direction_v"):
            assert p["observations"][0][key] == pytest.approx(q["observations"][0][key], abs=1e-12)


def test_identity_separates_project_metadata_and_material_physics(tmp_path):
    project = _project(tmp_path, LENS, _catalog())
    first = prescription_identity(project)
    assert first["project_hash"] == project.content_hash()
    payload = project.payload()
    payload["components"][-1]["custom_part"]["description"] = "Another label"
    second = prescription_identity(payload)
    assert first["project_hash"] != second["project_hash"]
    assert first["prescription_hash"] == second["prescription_hash"]
    payload["model_materials"][0]["bulk_loss"]["internal_transmittance"][0] = "0.75"
    assert prescription_identity(payload)["prescription_hash"] != first["prescription_hash"]
    with pytest.raises(PrescriptionImportError, match="CONFIGURATION_UNKNOWN"):
        prescription_identity(project, configuration_id="missing")


def test_private_air_table_endpoints_are_rounded_inward_without_extrapolation(tmp_path):
    path = tmp_path / "private.seq"
    seq = ("rdm; dim m; wl 436 550 656; epd 2; prv; pwl 656 550 436; 'LAB' 1.5 1.51 1.52; end; "
           "so 0 inf; s 20 3 'LAB'; sto; cir 2; s -20 18; cir 2; si 0 0; go")
    path.write_text(seq, encoding="utf-8")
    report = {}
    project = read_prescription_project(path, report=report)
    glass, = project.model_materials
    assert glass.index_reference.source_band_nm == ("436", "656")
    band = glass.valid_band_nm
    assert (band.min_nm, band.max_nm) == ("436.120449", "656.178114")
    assert glass.index_reference.check_vacuum_band(Decimal(band.min_nm), Decimal(band.max_nm)) is None
    assert any(w["code"] == "CONVERSION_ROUNDED" and "rounded inward" in w["message"] for w in report["warnings"])
    rays = trace_system_pupil(project, source_id="SRC1", pupil_coordinates=[(0, 0)])["rays"]
    assert len(rays) == 3 and all(r["observations"] for r in rays)
    # This line rounds to the same vacuum number as the original upper endpoint. Its source is beyond the last node.
    path.write_text(seq.replace("wl 436 550 656", "wl 436 550 656.0000001"), encoding="utf-8")
    with pytest.raises(PrescriptionImportError, match="before rounding"):
        read_prescription_project(path)


def test_missing_record_in_comparison_is_not_an_equal_curve():
    a = _catalog()
    b = read_agf_catalog({"LAB-A": _source(_text())}, catalog_version="2025-01-02.2", materials={"ONLY": "LAB-A:TEST-A"})
    added, removed = compare_agf_materials(a, b, wavelengths_air_nm=LINES)
    assert added["before"] is None and removed["after"] is None
    assert added["record_equal"] is None and removed["max_abs_delta_n"] is None


def test_pinned_merge_preserves_edition_even_when_dispersion_is_unchanged(tmp_path):
    project = _project(tmp_path, LENS, _catalog())
    source = "surface,radius,thickness,material,semi_diameter\n1,20,4,TEST-A,3\n2,-20,12,,3\n"
    identical = import_prescription(source, catalog=_catalog(), model_id="second")
    assert len(merge_into_project(project, identical).model_materials) == 1
    newer = import_prescription(source, catalog=_catalog("CC Revision\n" + _text()), model_id="second")
    with pytest.raises(PrescriptionImportError, match="different provenance"):
        merge_into_project(project, newer)


def test_material_selection_rejects_bad_options():
    with pytest.raises(PrescriptionImportError, match="OPTIONS_INVALID"):
        _catalog(substitutions={"ID:OLD": "TEST-A"})
    with pytest.raises(PrescriptionImportError, match="OPTIONS_INVALID"):
        _catalog(substitutions={"OLD": "ABSENT"})
    with pytest.raises(PrescriptionImportError, match="OPTIONS_INVALID"):
        read_agf_catalog({"LAB-A": _source(_text())}, catalog_version="unknown", materials={"M": "LAB-A:TEST-A"})
    with pytest.raises(PrescriptionImportError, match="OPTIONS_INVALID"):
        read_agf_catalog({"lab-a": _source(_text()), "LAB-A": _source(_text())},
                         catalog_version="2025-01-02.1", materials={"M": "LAB-A:TEST-A"})


def test_prescription_hash_is_for_the_selected_state_and_project_hash_is_for_the_whole_design(tmp_path):
    catalog = _catalog()
    text = (LENS + 'MNUM 2 1\nTHIC 3 1 15 0 0 0 1 1 1 0 0 "" 0\n'
            'THIC 3 2 16 0 0 0 2 1 1 0 0 "" 0\n')
    project = _project(tmp_path, text, catalog)
    with pytest.raises(PrescriptionImportError, match="CONFIGURATION_REQUIRED"):
        prescription_identity(project)
    a, b = [prescription_identity(project, configuration_id=f"config-{i}") for i in (1, 2)]
    assert a["project_hash"] == b["project_hash"] == project.content_hash()
    assert a["prescription_hash"] != b["prescription_hash"]
    result = export_prescription(project, catalog=catalog, configuration_id="config-2")
    assert result.ok and result.report["identity"] == b
    assert result.report["read_back"]["prescription_hash_equal"]


@pytest.mark.parametrize("angle", ["87.2", "36.12345678901234", "-42.16180339887499"])
def test_nearby_angle_is_only_used_if_it_rebuilds_the_exact_rotation(angle):
    from os_optics.composition.rotation import normalize_quaternion
    from os_optics.prescription.illumination import _slope
    from os_optics.prescription.surface_table import _Extraction

    def rotation(y):
        dy = _slope(y, None)
        length = math.hypot(0.0, dy, 1.0)
        return normalize_quaternion((1.0 + 1.0 / length, -dy / length, 0.0, 0.0))

    target = rotation(Decimal(angle))
    # The inverse of the rounded quaternion can miss the original decimal by two binary64 steps.
    estimate = math.nextafter(math.nextafter(float(angle), math.inf), math.inf)
    values = _Extraction.field_angles([0.0, estimate], target, _slope)
    assert values is not None and values[0] == 0 and rotation(values[1]) == target
    # A probe with roll cannot be reproduced by the two field angles alone.
    assert _Extraction.field_angles([0.0, estimate], (*target[:3], 1e-10), _slope) is None


@pytest.mark.parametrize("formula", [1, 2, 3])
def test_export_agf_retains_law_and_reference_lines(tmp_path, formula):
    source = _catalog(_text(formula))
    project = _project(tmp_path, LENS, source)
    result = export_prescription(project, format="agf")
    assert result.ok, result.report
    assert result.report["read_back"]["max_index_difference"] <= 1e-9
    restored = _catalog(result.text)
    waves = (Decimal("587.5618"), *LINES)
    for wave, actual in zip(waves, restored.indices("TEST-A", waves)):
        assert float(actual) == pytest.approx(_index(formula, float(wave)), abs=1e-9)
    assert restored.material("TEST-A").bulk_loss == source.material("TEST-A").bulk_loss
    assert restored.material("TEST-A").thermo_optic == source.material("TEST-A").thermo_optic


def test_export_agf_refuses_nonstandard_reference_temperature(tmp_path):
    catalog = _catalog(_text().replace("0 20\nLD", "0 25\nLD"))
    project = _project(tmp_path, LENS, catalog)
    result = export_prescription(project, format="agf")
    assert result.text is None
    entry, = [e for e in result.report["entries"] if e["status"] == "REFUSED"]
    assert entry["where"] == "TEST-A" and "20 C" in entry["detail"]
