"""Check the powers on a vendor drawing against imported profiles and command-line sag readings."""

from copy import deepcopy
from decimal import Decimal as D
import json

import pytest

from declared_helpers import NBK7_SELLMEIER
from os_optics.cli import main
from os_optics.local.compile import _xy_vertex_curvature
from os_optics.prescription import PrescriptionImportError
from os_optics.prescription.csv_table import read_csv_surface_table
from os_optics.prescription.lowering import _profile
from os_optics.prescription.zmx import read_zmx
from test_imaging import _lens_project
from test_zmx_profiles import _lens

# The drawing calls these a1, a2, a3 in order of increasing even power.
RADIUS, K = D("48.81649"), D("-0.3901432")
A2, A4, A6 = D("-3.4000e-4"), D("5.160633e-6"), D("-3.3022e-11")
HEIGHTS = tuple(map(D, "0 3 6 9 12 13.8 14.2".split()))
DRAWING = tuple(map(D, "0 0.0896 0.3640 0.8403 1.5467 2.0971 2.2336".split()))


def _table(columns="a2,a4,a6", values=f"{A2},{A4},{A6}", kind="EVENASPH", unit="mm"):
    return (f"#! units = {unit}\n#! wavelength_min_nm = 500\n#! wavelength_max_nm = 900\n"
            f"surface,type,radius,thickness,material,semi_diameter,conic,{columns}\n"
            f"S1,{kind},{RADIUS},5,N-BK7,15,{K},{values}\n"
            "S2,,inf,,,15\n"
            "[materials]\nname,kind,b1,b2,b3,c1,c2,c3,min_nm,max_nm\n"
            f"N-BK7,SELLMEIER,{','.join(NBK7_SELLMEIER['b'])},{','.join(NBK7_SELLMEIER['c_um2'])},400,1100\n")


def _native(prescription):
    return _profile(prescription.surfaces[0], "S1", D(0), None, None)


def _drawing_sag(r):
    base = r**2 / (RADIUS * (1 + (1 - (1 + K) * (r / RADIUS)**2).sqrt()))
    return base + A2 * r**2 + A4 * r**4 + A6 * r**6


def test_drawing_and_the_plausible_but_wrong_power_shift():
    for r, expected in zip(HEIGHTS, DRAWING, strict=True):
        assert abs(_drawing_sag(r) - expected) < D("1e-4")
    wrong = _native(read_csv_surface_table(_table(columns="a4,a6,a8")))
    assert wrong.sag_at(D(0), HEIGHTS[-1]) > 30


@pytest.mark.parametrize("source", ["a2", "implicit", "xy", "zmx"])
def test_quadratic_changes_both_vertex_powers_and_recovers_the_drawing(source):
    if source == "zmx":
        front = (f"TYPE EVENASPH\nCURV {1 / RADIUS}\nCONI {K}\nPARM 1 {A2}\n"
                 f"PARM 2 {A4}\nPARM 3 {A6}\nDIAM 15")
        prescription = read_zmx(_lens(front, back="CURV 0\nDIAM 15", thickness="5"))
    elif source == "xy":
        prescription = read_csv_surface_table(_table("a4,a6,norm_radius,sag_terms",
                                                     f"{A4},{A6},1,X2Y0={A2}; X0Y2={A2}", "XY_POLY"))
    else:
        prescription = read_csv_surface_table(_table(kind="" if source == "implicit" else "EVENASPH"))
    face = _native(prescription)
    assert tuple(map(D, face.aspheric_coefficients)) == (A4, A6)
    assert face.sag.kind == "XY_POLYNOMIAL"
    assert D(face.sag.normalization_radius_mm) == 1
    assert {(t.x_power, t.y_power): D(t.value_mm) for t in face.sag.terms} == {(2, 0): A2, (0, 2): A2}
    for axis in ("X", "Y"):
        assert 1 / _xy_vertex_curvature(face, axis) == pytest.approx(50.4926, abs=1e-5)
    for r, z in zip(HEIGHTS, DRAWING, strict=True):
        for x, y in ((r, D(0)), (D(0), r), (D("0.6") * r, D("-0.8") * r)):
            assert abs(face.sag_at(x, y) - z) < D("1e-4")
            assert abs(face.sag_at(x, y) - _drawing_sag(r)) < D("1e-15")


def test_quadratic_uses_inverse_lens_units_and_zero_leaves_the_profile_alone():
    cm = read_csv_surface_table(_table("a2", "0.0125", unit="cm"))
    assert cm.surfaces[0].sag.terms == ((2, 0, D("0.00125")), (0, 2, D("0.00125")))
    for value in ("", "0", "-0e-3"):
        assert read_csv_surface_table(_table("a2", value)).surfaces[0].sag is None


@pytest.mark.parametrize("column,value,notice", [("A1", "0.002", True), ("a1", "0", False),
                                                  ("linear_sag", "0.002", False), ("axicon", "0.002", False)])
def test_a1_remains_a_cone_and_warns_about_vendor_numbering(column, value, notice):
    result = read_csv_surface_table(_table(column, value, ""))
    assert (result.surfaces[0].linear_sag or 0) == D(value)
    warnings = [w for w in result.warnings if w.code == "A1_IS_LINEAR_SAG"]
    assert len(warnings) == int(notice)
    if notice:
        assert warnings[0].location.column == "a1" and warnings[0].location.surface == "S1"
        assert "linear_sag" in warnings[0].message and "a2, a4, a6" in warnings[0].message


@pytest.mark.parametrize("kind,columns,values", [("STANDARD", "a2", "1e-5"), ("", "a2,cylinder_axis", "1e-5,X"),
                                                ("XY_POLY", "a2,norm_radius,sag_terms", "1e-5,1,X0Y2=1e-5")])
def test_quadratic_cannot_overwrite_or_duplicate_another_shape(kind, columns, values):
    with pytest.raises(PrescriptionImportError, match="a2"):
        read_csv_surface_table(_table(columns, values, kind))


def test_sag_command_resolves_member_and_instance_without_changing_the_project(tmp_path, capsys):
    project = _lens_project(_table(), waist_mm=1)
    path = tmp_path / "drawing.json"
    path.write_text(json.dumps(project), encoding="utf-8")
    args = ["surface", "sag", str(path), "--surface", "S1", "--at", ",".join(map(str, HEIGHTS))]
    assert main(args) == 0
    reading = json.loads(capsys.readouterr().out)
    assert (reading["component_id"], reading["surface_id"], reading["axis"]) == ("LENS", "L1-S1", "Y")
    assert reading["at_mm"] == list(map(float, HEIGHTS))
    assert reading["sag_mm"] == pytest.approx(list(map(float, DRAWING)), abs=1e-4)
    other = deepcopy(next(c for c in project["components"] if c["instance_id"] == "LENS"))
    other["instance_id"] = "OTHER"
    other["nominal_pose"]["position_mm"] = [0, 50, 0]
    project["components"].append(other)
    path.write_text(json.dumps(project), encoding="utf-8")
    assert main(args) == 64
    assert "--component" in capsys.readouterr().err
    args[4] = "L1-S1"
    assert main([*args, "--component", "OTHER", "--axis", "X"]) == 0
    second = json.loads(capsys.readouterr().out)
    assert second["component_id"] == "OTHER" and second["axis"] == "X"
    assert second["sag_mm"] == reading["sag_mm"]
    assert json.loads(path.read_text(encoding="utf-8")) == project


def test_sag_command_refuses_bad_lists_or_a_point_outside_the_aperture_as_a_whole(tmp_path, capsys):
    path = tmp_path / "drawing.json"
    path.write_text(json.dumps(_lens_project(_table(), waist_mm=1)), encoding="utf-8")
    args = ["surface", "sag", str(path), "--surface", "S1"]
    for value in ("0,,2", "nan", "0,inf", "1e309", "bad", "0,16"):
        assert main([*args, f"--at={value}"]) == (65 if value == "0,16" else 64)
        output = capsys.readouterr()
        assert output.out == "" and "error:" in output.err
