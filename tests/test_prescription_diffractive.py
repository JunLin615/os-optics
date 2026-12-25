"""Diffractive phases read from ``.zmx`` text (``BINARY_2``) and from the CSV surface table."""

from __future__ import annotations

import copy
import math
from decimal import Decimal as D
from pathlib import Path

import pytest

from os_optics.local import load_public_catalog, paraxial_analysis, run_optical_project
from os_optics.prescription import PrescriptionImportError, export_prescription, project_from_prescription
from os_optics.prescription.csv_table import read_csv_surface_table
from os_optics.prescription.zmx import read_zmx

NM = 1e-6


@pytest.fixture(scope="module")
def catalog():
    return load_public_catalog(Path(__file__).parent / "fixtures" / "zmx" / "microscope-glasses.json")


#: The record layout of files that carry this surface: order, eight profile terms, term count, radius, radians (marked as variables).
PHASE = """TYPE BINARY_2
CURV 0.02 1 0 0 0
PARM 0 1
PARM 1 0
PARM 2 1.0E-5
PARM 3 0
XDAT 1 2.000000000000E+000 0 0 1.000000000000E+000 0.000000000000E+000 0
XDAT 2 5.000000000000E+000 0 0 1.000000000000E+000 0.000000000000E+000 0
XDAT 3 -1.200000000000E+002 1 0 1.000000000000E+000 0.000000000000E+000 0
XDAT 4 9.000000000000E+000 1 0 1.000000000000E+000 0.000000000000E+000 0
DIAM 4 1"""


def lens(front=PHASE, back="CURV 0\nDIAM 4 1", *, unit="MM", glass="GLAS LAC7", tail="", stop_after=False):
    stop = "SURF 3\nSTOP\nCURV 0\nDISZ 40\nDIAM 2 1\nSURF 4" if stop_after else "SURF 3"
    mark = "" if stop_after else "STOP\n"
    return f"""MODE SEQ
UNIT {unit}
ENPD 4
FTYP 0 0 1 1 0 0 0
XFLN 0
YFLN 0
WAVM 1 .546 1
PWAV 1
SURF 0
DISZ INFINITY
SURF 1
{mark}{front}
DISZ 3
{glass}
SURF 2
{back}
DISZ 10
{stop}
DIAM 4 1
{tail}"""


def table(row, *, columns="norm_radius,phase_terms,diffraction_order,relief_design_nm,relief_depth_um,relief_levels"):
    return (f"#! units = mm\nsurface,type,radius,thickness,material,semi_diameter,a4,{columns}\nOBJ,,inf,inf,,,,,,,,,\n"
            f"STO,{row}\n2,,inf,10,,4,,,,,,,\nIMA,,inf,,,4,,,,,,,\n")


def phase_of(project):
    """The one diffractive phase of an imported Project."""
    (found,) = [s["diffractive"] for m in project["optical_models"] for s in m["model"].get("surfaces", ()) if s.get("diffractive")]
    return found


def opened(prescription, catalog):
    """The Project document of a parsed prescription."""
    return project_from_prescription(prescription, catalog=catalog).payload()


def codes(prescription):
    return [w.code for w in prescription.warnings]


def test_binary_2_keeps_its_profile_order_radius_and_radians():
    prescription = read_zmx(lens())
    front = prescription.surfaces[0]
    assert front.radius_mm == 50 and front.aspheric_mm == (D("1.0E-5"),)
    phase = front.diffractive
    assert (phase.normalization_radius_mm, phase.coefficients_rad, phase.order) == (5, (-120, 9), 1)
    assert not phase.states_relief
    assert codes(prescription) == []


def test_only_the_normalization_radius_scales_with_the_length_unit():
    phase = read_zmx(lens(unit="IN")).surfaces[0].diffractive
    assert phase.normalization_radius_mm == 127 and phase.coefficients_rad == (-120, 9)


def test_a_file_without_an_order_is_read_in_the_first_and_says_so():
    prescription = read_zmx(lens(PHASE.replace("PARM 0 1\n", "")))
    assert prescription.surfaces[0].diffractive.order == 1
    assert codes(prescription) == ["DIFFRACTION_ORDER_ASSUMED"]
    assert read_zmx(lens(PHASE.replace("PARM 0 1", "PARM 0 -2"))).surfaces[0].diffractive.order == -2


@pytest.mark.parametrize("change", [("-1.200000000000E+002", "0"), ("XDAT 1 2.0", "XDAT 1 0.0")])
def test_a_phase_of_zeros_is_none(change):
    front = PHASE.replace(*change).replace("XDAT 4 9.0", "XDAT 4 0.0")
    if change[0].startswith("XDAT"):
        front = "\n".join(line for line in front.splitlines() if not line.startswith(("XDAT 3", "XDAT 4")))
    assert read_zmx(lens(front)).surfaces[0].diffractive is None


@pytest.mark.parametrize("front, column", [
    (PHASE.replace("XDAT 1 2.0", "XDAT 1 3.0"), "XDAT"),  # a term missing
    (PHASE.replace("XDAT 1 2.0", "XDAT 1 1.0"), "XDAT"),  # a term beyond the count
    (PHASE.replace("XDAT 2 5.0", "XDAT 2 0.0"), "XDAT"),
    (PHASE.replace("E+002 1 0", "E+002 2 3"), "XDAT"),  # a pickup
    (PHASE.replace("PARM 0 1", "PARM 0 1.5"), "PARM"),
    (PHASE.replace("PARM 1 0", "PARM 1 0.001"), "PARM"),
    ("TYPE EVENASPH\nCURV 0.02\nPARM 0 1\nDIAM 4 1", "PARM"),
])
def test_records_that_do_not_state_one_phase_are_refused(front, column):
    with pytest.raises(PrescriptionImportError) as caught:
        read_zmx(lens(front))
    assert column in {p.location.column for p in caught.value.problems}


@pytest.mark.parametrize("glass", ("GLAS MIRROR", ""))
def test_a_phase_on_a_mirror_or_in_air_is_refused(glass, catalog):
    with pytest.raises(PrescriptionImportError, match="diffractive phase"):
        opened(read_zmx(lens(glass=glass)), catalog)


def test_the_imported_lens_has_the_power_of_its_glass_and_its_phase(catalog):
    imported = opened(read_zmx(lens()), catalog)
    assert phase_of(imported) == {"normalization_radius_mm": "5", "coefficients_rad": ["-120", "9"], "order": 1}
    plain = opened(read_zmx(lens("TYPE EVENASPH\nCURV 0.02\nPARM 2 1.0E-5\nDIAM 4 1")), catalog)
    nm = imported["system_aperture"]["primary_wavelength_nm"]

    def power(project):
        names = [c["instance_id"] for c in project["components"] if c["optical_role"] != "source"]
        return -paraxial_analysis(project, {"components": names, "wavelength_nm": nm}, catalog=catalog)["system"]["abcd"][1][0]

    assert power(imported) - power(plain) == pytest.approx(nm * NM * 120 / (math.pi * 25) / 1.00027, rel=1e-5)  # (in air)


def test_an_import_without_a_relief_says_its_power_is_open(catalog):
    project = opened(read_zmx(lens()), catalog)
    result = run_optical_project(project, catalog=catalog).result
    assert "DIFFRACTIVE_EFFICIENCY_NOT_STATED" in {i.code for i in result.issues}
    (image,) = result.observations
    assert image.arrivals and image.total_power_W is None


def test_the_entrance_pupil_is_imaged_through_the_phase(catalog):
    """The stop 10 mm behind the lens, seen through it: the axial zero of the paraxial ray through its centre."""
    project = opened(read_zmx(lens(stop_after=True)), catalog)
    plain = opened(read_zmx(lens("CURV 0.02\nDIAM 4 1", stop_after=True)), catalog)
    nm = project["system_aperture"]["primary_wavelength_nm"]
    positions = [p["system_aperture"]["entrance_pupil_z_mm"] for p in (plain, project)]
    # The front face adds its powers at one vertex: 1 / z falls by the phase's power (in the space ahead of it).
    assert 1 / positions[0] - 1 / positions[1] == pytest.approx(nm * NM * 120 / (math.pi * 25), rel=1e-3)


def test_a_csv_row_states_the_same_surface_and_its_relief(catalog):
    text = table("DIFFRACTIVE,50,3,LAC7,4,1.0E-5,5,A1=-120; A2=9,,546.2,,8")
    csv = read_csv_surface_table(text)
    ours, theirs = csv.surfaces[0], read_zmx(lens()).surfaces[0]
    assert (ours.radius_mm, ours.aspheric_mm) == (theirs.radius_mm, theirs.aspheric_mm)
    assert (ours.diffractive.normalization_radius_mm, ours.diffractive.coefficients_rad, ours.diffractive.order) == (5, (-120, 9), 1)
    project = opened(csv, catalog)
    assert phase_of(project)["relief"] == {"design_wavelength_nm": "546.2", "levels": 8}


@pytest.mark.parametrize("row, column", [
    ("DIFFRACTIVE,50,3,LAC7,4,,5,,,,,", "phase_terms"),
    ("DIFFRACTIVE,50,3,LAC7,4,,,A1=-120,,,,", "norm_radius"),
    ("DIFFRACTIVE,50,3,LAC7,4,,5,A0=-120,,,,", "phase_terms"),
    ("DIFFRACTIVE,50,3,LAC7,4,,5,A1=-120,1.5,,,", "diffraction_order"),
    ("DIFFRACTIVE,50,3,LAC7,4,,5,A1=-120,,546,1.1,", "relief_depth_um"),
    ("DIFFRACTIVE,50,3,LAC7,4,,5,A1=-120,,,,8", "relief_levels"),
    ("STANDARD,50,3,LAC7,4,,,A1=-120,,,,", "phase_terms"),
    ("GRATING,50,3,LAC7,4,,,,,,,", "type"),
])
def test_csv_rows_that_do_not_state_one_phase_are_refused(row, column):
    with pytest.raises(PrescriptionImportError) as caught:
        read_csv_surface_table(table(row))
    assert column in {p.location.column for p in caught.value.problems}


# --- export


def with_light(project, **light):
    """``project`` with its phase's ``relief`` or ``ideal_efficiency`` stated."""
    changed = copy.deepcopy(project)
    phase_of(changed).update(light)
    return changed


def exported_as(project, kind, catalog):
    exported = export_prescription(project, catalog=catalog, format=kind)
    assert exported.ok, exported.report["entries"]
    return exported


def reopened_from(exported, kind, catalog):
    return opened((read_zmx if kind == "zmx" else read_csv_surface_table)(exported.text), catalog)


def entries_of(exported, code):
    return [e for e in exported.report["entries"] if e["code"] == code]


RELIEF = {"design_wavelength_nm": "546.2", "levels": 8}


@pytest.mark.parametrize("stop_after", (False, True))
def test_a_zmx_export_opens_as_the_same_phase_and_power(stop_after, catalog):
    project = opened(read_zmx(lens(PHASE.replace("PARM 0 1", "PARM 0 -2"), stop_after=stop_after)), catalog)
    exported = exported_as(project, "zmx", catalog)
    assert exported.report["read_back"]["surface_table_equal"] and not entries_of(exported, "DIFFRACTIVE_RELIEF_NOT_EXPORTED")
    again = reopened_from(exported, "zmx", catalog)
    assert phase_of(again) == phase_of(project)
    # With the stop behind the lens the pupil is imaged through the phase on both ways.
    pupils = [p["system_aperture"]["entrance_pupil_z_mm"] for p in (project, again)]
    assert pupils[1] == pytest.approx(pupils[0], rel=1e-12)
    assert export_prescription(again, catalog=catalog, format="zmx").text == exported.text


def test_a_zmx_export_says_that_the_relief_is_left_out(catalog):
    exported = exported_as(with_light(opened(read_zmx(lens()), catalog), relief=RELIEF), "zmx", catalog)
    (entry,) = entries_of(exported, "DIFFRACTIVE_RELIEF_NOT_EXPORTED")
    assert entry["status"] == "DEGRADED" and "546.2 nm" in entry["detail"] and "8 levels" in entry["detail"]
    assert "relief" in str(entries_of(exported, "READBACK_DIFFERS"))
    assert "relief" not in phase_of(reopened_from(exported, "zmx", catalog))


@pytest.mark.parametrize("light", [{}, {"relief": RELIEF}, {"relief": {"depth_um": "1.1"}}])
def test_a_csv_export_keeps_the_phase_and_its_relief(light, catalog):
    project = with_light(opened(read_zmx(lens(PHASE.replace("PARM 0 1", "PARM 0 3"))), catalog), **light)
    exported = exported_as(project, "csv", catalog)
    assert exported.report["read_back"]["surface_table_equal"], entries_of(exported, "READBACK_DIFFERS")
    assert phase_of(reopened_from(exported, "csv", catalog)) == phase_of(project)


@pytest.mark.parametrize("light, kept", [
    ({"relief": {**RELIEF, "blaze_order": 1}}, True),  # the traced order, which a relief is blazed for anyway
    ({"relief": {"depth_um": "1.1", "blaze_order": 4}}, True),  # of a stated depth only the sign counts
    ({"relief": {**RELIEF, "blaze_order": 2}}, False),
    ({"relief": {"depth_um": "1.1", "blaze_order": -1}}, False),
    ({"ideal_efficiency": True}, False),
])
def test_a_csv_export_leaves_out_what_its_columns_cannot_say(light, kept, catalog):
    exported = exported_as(with_light(opened(read_zmx(lens()), catalog), **light), "csv", catalog)
    assert bool(entries_of(exported, "DIFFRACTIVE_RELIEF_NOT_EXPORTED")) is not kept
    assert exported.report["read_back"]["surface_table_equal"] is kept
    assert ("relief" in phase_of(reopened_from(exported, "csv", catalog))) is kept


def test_a_relief_blazed_for_the_traced_order_gives_the_same_light_after_a_csv_export(catalog):
    project = with_light(opened(read_zmx(lens()), catalog), relief={**RELIEF, "blaze_order": 1})
    again = reopened_from(exported_as(project, "csv", catalog), "csv", catalog)
    # The table states no fields or spectrum: light the reopened lens with the first Project's source.
    again["components"] = [c for c in again["components"] if c["optical_role"] != "source"] \
        + [c for c in project["components"] if c["optical_role"] == "source"]
    others = [run_optical_project(p, catalog=catalog).result.power_budget.lines[0].sinks["UNTRACED_DIFFRACTION_ORDERS"] for p in (project, again)]
    assert 0.0 < others[0] < 0.2e-3 and others[1] == pytest.approx(others[0], rel=1e-12)


def test_an_export_refuses_a_phase_its_format_cannot_hold(catalog):
    project = opened(read_zmx(lens()), catalog)
    refused = export_prescription(project, catalog=catalog, format="seq")
    assert not refused.ok
    assert any(e["status"] == "REFUSED" and "diffractive" in e["detail"] for e in refused.report["entries"])
    (surface,) = [s for m in project["optical_models"] for s in m["model"].get("surfaces", ()) if s.get("diffractive")]
    surface["aspheric_coefficients"] = ["1E-5", *["0"] * 6, "1E-20"]  # A18, which BINARY_2 has no parameter for
    refused = export_prescription(project, catalog=catalog, format="zmx")
    assert not refused.ok and any(e["code"] == "SURFACE_TYPE_UNREPRESENTABLE" for e in refused.report["entries"])
    exported_as(project, "csv", catalog)
