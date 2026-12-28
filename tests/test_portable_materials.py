"""Synthetic, self-contained material definitions for offline calculations."""

from decimal import Decimal

import pytest

from os_optics.local.paraxial import paraxial_analysis
from os_optics.native_library.materials import dispersion_index
from os_optics.prescription import PrescriptionImportError, export_prescription, import_prescription, merge_into_project
from os_optics.prescription.project import _standalone
from os_optics.project_document import parse_project_document

LENS = """#! format = csv-surface-table/1
surface,radius,thickness,material,semi_diameter,stop
OBJ,inf,inf,,,
1,50,4,LAB,5,yes
2,-50,45,,5,
IMA,,,,,
[materials]
"""
TABLE = """name,kind,wavelengths_nm,indices,min_nm,max_nm,source,data_version,wavelength_unit,measurement_temperature_c,measurement_pressure_pa,conditions,attribution,license
LAB,TABULATED,400;550;700,1.6;1.55;1.5,410,690,lab study,2,nm,23,95000,dry,"Example, A.",local only
"""
MODEL = """name,kind,nd,vd,index_reference,min_nm,max_nm
LAB,CAUCHY_ND_VD,1.52,60,AIR,400,700
"""


def _project(definition):
    return _standalone(import_prescription(LENS + definition, glass_source="inline"))


@pytest.mark.parametrize("definition", [TABLE, MODEL])
def test_project_and_csv_recalculate_without_catalog(definition):
    original = _project(definition)
    project = parse_project_document(original.payload())
    export = export_prescription(project, format="csv", catalog=None)
    assert export.ok, export.report
    restored = _project(export.text.split("[materials]\n")[1])
    assert original.model_materials == project.model_materials == restored.model_materials
    material, = restored.model_materials
    law = material.dispersion
    if definition == TABLE:
        source = material.material_source
        assert (source.source, source.data_version, source.wavelength_unit) == ("lab study", "2", "nm")
        assert (source.measurement_temperature_c, source.measurement_pressure_pa, source.conditions) == ("23", "95000", "dry")
        assert (source.attribution, source.license) == ("Example, A.", "local only")
        assert (material.valid_band_nm.min_nm, material.valid_band_nm.max_nm) == ("410", "690")
        assert [dispersion_index(law, Decimal(w)) for w in (475, 550, 625)] == list(map(Decimal, ("1.575", "1.55", "1.525")))
    else:
        assert material.model_glass.kind == "CAUCHY_ND_VD"
        d, f, c = (dispersion_index(law, Decimal(w)) for w in ("587.5618", "486.1327", "656.2725"))
        assert abs(d - Decimal("1.52")) < Decimal("1e-23")
        assert abs((d-1)/(f-c) - 60) < Decimal("1e-20")
        edited = restored.payload()
        edited["model_materials"][0]["model_glass"]["vd"] = "55"
        with pytest.raises(ValueError, match="disagrees"):
            parse_project_document(edited)
    for wave in (450, 550, 650):
        def focal_length(p):
            return paraxial_analysis(p, {"components": ["L1"], "wavelength_nm": wave}, catalog=None)["system"]["efl_mm"]
        assert 35 < focal_length(original) == focal_length(restored) < 65


@pytest.mark.parametrize("text,message", [
    (MODEL.replace("1.52", "0.9"), "nd > 1"),
    (MODEL.replace("AIR", "VACUUM"), "index_reference AIR"),
    (TABLE.replace(",nm,", ",um,"), "wavelength_unit"),
    (TABLE.replace("550;700", "550;550"), "strictly increasing"),
    (TABLE.replace("410,690", "410,710"), "inside the tabulated range"),
    (TABLE.replace(",23,", ",-274,"), "absolute zero"),
    (TABLE + TABLE.splitlines()[1], "defined twice"),
])
def test_bad_external_record_reports_the_material_row(text, message):
    with pytest.raises(PrescriptionImportError, match=message) as error:
        _project(text)
    assert error.value.problems[0].location.section == "materials"


def test_no_overlap_or_loss_of_source_terms():
    with pytest.raises(PrescriptionImportError, match="MATERIAL_OUTSIDE_BAND"):
        import_prescription(LENS + TABLE, wavelength_band_nm=(Decimal(700), Decimal(710)))
    other = import_prescription(LENS + TABLE.replace("local only", "other terms"), model_id="OTHER")
    with pytest.raises(PrescriptionImportError, match="source terms"):
        merge_into_project(_project(TABLE), other)
