"""Mirrors, coordinate breaks and off-axis sections in the CSV surface table.

References. The same designs as ``.zmx`` rows, whose frames and light ``test_zmx_coordinate_breaks`` and
``test_prescription_off_axis_apertures`` compare with separate sequential traces, and the patent telescope of the latter.
"""

from __future__ import annotations

from decimal import Decimal

import numpy as np
import pytest

from os_optics.local import run_optical_project
from os_optics.prescription import PrescriptionErrorCode as E
from os_optics.prescription import PrescriptionImportError, import_prescription, read_prescription_project
from os_optics.prescription.csv_table import read_csv_surface_table
from os_optics.prescription.placement import places
from os_optics.prescription.zmx import read_zmx
from test_prescription_off_axis_apertures import FOUR_MIRROR, four_mirror
from test_zmx_coordinate_breaks import arrivals, back, brk, dummy, frames, glass, matrix_of, mirror
from test_zmx_coordinate_breaks import opened as opened_zmx

COLUMNS = ("surface", "type", "radius", "thickness", "material", "semi_diameter", "conic", "stop", "decenter_x", "decenter_y", "tilt_x",
           "tilt_y", "tilt_z", "tilts_first", "half_width_x", "half_width_y", "aperture_decenter_x", "aperture_decenter_y", "hole_semi_diameter",
           "a4", "a6", "a8", "a10")
MATERIALS = "[materials]\nname,kind,index,min_nm,max_nm\nG,CONSTANT_INDEX,1.5,500,600\n"
BAND = "#! wavelength_min_nm = 500\n#! wavelength_max_nm = 600\n"


def table(rows, *, head=BAND, tail="", object_mm="inf") -> str:
    lines = [",".join(COLUMNS), f"OBJ,,,{object_mm}"]
    for number, row in enumerate(rows, 1):
        lines.append(",".join(str(row.get(c, number if c == "surface" else "")) for c in COLUMNS))
    return head + "\n".join([*lines, "IMA"]) + "\n" + tail


def as_csv(row) -> dict:
    """A row of the shared ``.zmx`` helpers as a table row."""

    if row["kind"] == "break":
        dx, dy, tx, ty, tz, order = row["values"]
        return {"type": "COORDBRK", "decenter_x": dx, "decenter_y": dy, "tilt_x": tx, "tilt_y": ty, "tilt_z": tz, "tilts_first": "yes" if order else "",
                "thickness": row["gap"]}
    material = {"mirror": "MIRROR", "glass": "G"}.get(row["kind"], "")
    return {"radius": repr(1 / row["curvature"]) if row["curvature"] else "", "thickness": row["gap"], "material": material,
            "semi_diameter": row["semi"], "stop": "yes" if row["stop"] else ""}


def opened(tmp_path, text):
    path = tmp_path / "design.csv"
    path.write_text(text, encoding="utf-8")
    report: dict = {}
    return read_prescription_project(path, catalog=None, report=report), report


@pytest.mark.parametrize("unit", ["mm", "in"])
def test_break_rows_move_the_frame_as_in_a_zmx_file(unit):
    rows = [dummy(3.0), brk(1.0, 2.0, 20.0, -30.0, 40.0, gap=7.0), mirror(-0.005, -9.0), brk(tz=5.0, gap=2.0), brk(-1.0, 3.0, 10.0, 25.0, -15.0, 1, gap=4.0),
            mirror(0.004, 6.0), brk(0.5, 0.0, 0.0, 12.0, gap=-8.0)]
    rx = read_csv_surface_table(table([as_csv(r) for r in rows], head=f"#! units = {unit}\n{BAND}"))
    scale = 25.4 if unit == "in" else 1.0
    at, image = places(rx)
    found, end = frames(rows)
    expected = [f for row, f in zip(rows, found) if row["kind"] != "break"]
    assert len(at) == len(expected) == 3
    for place, (origin, turn) in [*zip(at, expected), (image, end)]:
        np.testing.assert_allclose(place.vertex_mm, scale * origin, atol=1e-11)
        np.testing.assert_allclose(matrix_of(place.frame.quaternion), turn, atol=1e-14)


def test_a_folded_lens_images_as_the_same_zmx_file(tmp_path):
    rows = [{**glass(0.01, 4.0), "stop": True}, back(-0.01, 60.0), brk(tx=45.0), mirror(), brk(tx=45.0, gap=-37.0)]
    project, report = opened(tmp_path, table([as_csv(r) for r in rows], head="", tail=MATERIALS))
    reference, _ = opened_zmx(tmp_path, rows, header=("ENPD 10",))
    ours, theirs = arrivals(project)["SRC1"], arrivals(reference)["SRC1"]
    assert ours.lineage == theirs.lineage and ours.uv_mm == pytest.approx(theirs.uv_mm, abs=1e-9)
    assert project.observations[0].pose.position_mm == pytest.approx(reference.observations[0].pose.position_mm, abs=1e-12)
    assert "SEQUENCE_NOT_FOLLOWED" not in {w["code"] for w in report["warnings"]}


def test_a_cassegrain_passes_its_hole(tmp_path):
    p, q = 275.0, 825.0  # the hyperbola's distances from the parabola's focus and from the image
    rows = [{"radius": -2000, "conic": -1, "thickness": -725, "material": "MIRROR", "semi_diameter": 101, "hole_semi_diameter": 35, "stop": "yes"},
            {"radius": repr(-2 / (1 / p - 1 / q)), "conic": repr(-((q / p + 1) / (q / p - 1)) ** 2), "thickness": 825, "material": "MIRROR",
             "semi_diameter": 32}]
    project, _ = opened(tmp_path, table(rows))
    (arrival,) = run_optical_project(project, catalog=None).result.observations[0].arrivals
    assert arrival.lineage == ("M1/S1:reflect", "M2/S1:reflect") and arrival.uv_mm == pytest.approx((0.0, 0.0), abs=1e-8)


def test_off_axis_sections_read_as_in_the_zmx_file():
    rows = [{"thickness": 400, "semi_diameter": 850}]
    for curvature, conic, even, gap, section in FOUR_MIRROR:
        row = {"radius": 1 / Decimal(curvature), "conic": conic, "thickness": gap, "material": "MIRROR", **dict(zip(("a4", "a6", "a8", "a10"), even))}
        row |= ({"half_width_x": section[0], "half_width_y": section[1], "aperture_decenter_y": section[2]} if section
                else {"semi_diameter": 58.50393517472, "stop": "yes"})
        rows.append(row)
    rows.append({"type": "COORDBRK", "decenter_y": 140, "thickness": 379.9995994472})
    ours, theirs = read_csv_surface_table(table(rows)), read_zmx(four_mirror())
    for a, b in zip(ours.surfaces, theirs.surfaces, strict=True):
        assert (a.clear_half_widths_mm, a.aperture_center_mm, a.is_mirror, a.is_stop) == (b.clear_half_widths_mm, b.aperture_center_mm, b.is_mirror, b.is_stop)
        assert [float(v) for v in a.aspheric_mm] == [float(v) for v in b.aspheric_mm] and float(a.radius_mm or 0) == float(b.radius_mm or 0)
    assert [p and p.vertex_mm for p in (places(ours)[1],)] == [places(theirs)[1].vertex_mm]


def test_an_off_axis_parabola_is_aimed_and_followed(tmp_path):
    text = table([{"thickness": 50, "semi_diameter": 1},
                  {"radius": -200, "conic": -1, "thickness": -100, "material": "MIRROR", "half_width_x": 12, "half_width_y": 8, "aperture_decenter_y": 60, "stop": "yes"}])
    project, _ = opened(tmp_path, text)
    native = arrivals(project)
    assert native["SRC1"].uv_mm == pytest.approx((0.0, 0.0), abs=1e-9) and native["SRC1"].lineage == ("M1/S1:reflect",)


def test_a_unit_whose_light_leaves_the_axis_says_its_order_is_not_checked():
    rows = [glass(0.01, 4.0), back(-0.01, 60.0), brk(tx=45.0), mirror(), brk(tx=45.0, gap=-37.0)]
    unit = import_prescription(table([as_csv(r) for r in rows], head="", tail=MATERIALS), catalog=None)
    (note,) = [w for w in unit.report["warnings"] if w["code"] == "SEQUENCE_NOT_TRACED"]
    assert "read_prescription_project" in note["message"]
    out = next(p for p in unit.optical_models[0].model.ports if p.port_id == "OUT")
    assert [float(c) for c in out.direction] == pytest.approx([0.0, 1.0, 0.0], abs=1e-12)  # along the reflected light
    straight = import_prescription(table([as_csv(r) for r in rows[:2]], head="", tail=MATERIALS), catalog=None)
    assert "SEQUENCE_NOT_TRACED" not in {w["code"] for w in straight.report["warnings"]}


@pytest.mark.parametrize(("row", "code", "column"), [
    ({"type": "COORDBRK", "tilt_x": 5, "material": "MIRROR"}, E.VALUE_INVALID, "material"),
    ({"type": "COORDBRK", "tilt_x": 5, "stop": "yes"}, E.VALUE_INVALID, "stop"),
    ({"type": "COORDBRK", "tilt_x": 5, "thickness": "inf"}, E.VALUE_INVALID, "thickness"),
    ({"type": "TILTSURF", "tilt_x": 5}, E.UNSUPPORTED_FEATURE, "type"),
    ({"thickness": 5, "semi_diameter": 5, "tilts_first": "yes"}, E.UNSUPPORTED_FEATURE, "tilts_first"),
])
def test_a_break_row_that_is_not_read_names_its_cell(row, code, column):
    with pytest.raises(PrescriptionImportError) as error:
        read_csv_surface_table(table([row, as_csv(mirror(-0.005, -20.0))]))
    problem = error.value.problems[0]
    assert (problem.code, problem.location.column, problem.location.surface) == (code, column, "1")


def test_a_break_inside_an_element_is_refused(tmp_path):
    rows = [glass(0.01, 4.0), brk(tx=1.0), back(-0.01, 60.0)]
    with pytest.raises(PrescriptionImportError, match="inside one element"):
        opened(tmp_path, table([as_csv(r) for r in rows], head="", tail=MATERIALS))
