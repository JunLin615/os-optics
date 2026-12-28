"""Prescriptions whose object or image space is a liquid or a glass: a camera under water, a sensor on its cover glass.

References are traced here, ray by ray, with Snell's law at spheres and planes (``trace``), and one closed form: a single face of
radius ``R`` images infinity at ``n R / (n - 1)`` inside the glass. Every index is a constant of the test."""

from __future__ import annotations

import math
from decimal import Decimal

import pytest

from local_helpers import source

from os_optics.local import run_optical_project, trace_system_pupil
from os_optics.prescription import PrescriptionImportError, import_prescription, merge_into_project, read_prescription_project
from os_optics.prescription.len_reader import read_len
from os_optics.prescription.seq import read_seq
from os_optics.prescription.zmx import read_zmx

WATER, GLASS, AIR = 1.33, 1.5, 1.0
TAIL = """
[materials]
name,kind,index,min_nm,max_nm
"""
MATERIALS = {"WATER": f"WATER,CONSTANT_INDEX,{WATER},400,900\n", "GL": f"GL,CONSTANT_INDEX,{GLASS},400,900\n"}
#: Zero pressure: the space outside the elements has the index 1.
HEAD = "#! pressure_pa = 0\n[surfaces]\nsurface,radius,thickness,material,semi_diameter,stop\n"


def table(*rows: str) -> str:
    body = "\n".join(rows)
    return HEAD + body + "\n" + TAIL + "".join(line for name, line in MATERIALS.items() if name in body)


def opened(tmp_path, text: str, suffix: str = ".csv", **options):
    path = tmp_path / f"design{suffix}"
    path.write_text(text, encoding="utf-8")
    report: dict = {}
    return read_prescription_project(path, report=report, **options), report


def trace(origin, direction, faces, image_z):
    """The height at which a meridional ray ``(z, y)`` meets the plane ``z = image_z``; ``faces``: ``(z, radius, index after)``,
    the first entry the index the ray starts in."""

    (z, y), (dz, dy), before = origin, direction, faces[0]
    for vertex, radius, after in faces[1:]:
        if radius is None:
            way, normal = (vertex - z) / dz, (1.0, 0.0)
        else:
            oz, oy = z - (vertex + radius), y
            b, c = oz * dz + oy * dy, oz * oz + oy * oy - radius * radius
            root = math.sqrt(b * b - c)
            way = min((-b - root, -b + root), key=lambda t: abs(z + t * dz - vertex))
            normal = ((vertex + radius - z - way * dz) / radius, -(y + way * dy) / radius)
        z, y = z + way * dz, y + way * dy
        cosine, ratio = dz * normal[0] + dy * normal[1], before / after
        turn = math.sqrt(1.0 - ratio * ratio * (1.0 - cosine * cosine)) - ratio * cosine
        dz, dy, before = ratio * dz + turn * normal[0], ratio * dy + turn * normal[1], after
    return y + (image_z - z) * dy / dz


def pupil_heights(project, source_id="SRC1", coordinates=((0.0, 1.0), (0.0, 0.5), (0.0, -1.0))):
    """Each pupil ray's launch ``(z, y)``, direction ``(z, y)`` and height on the image."""

    found = []
    for ray in trace_system_pupil(project, source_id=source_id, pupil_coordinates=coordinates)["rays"]:
        (crossing,) = ray["observations"]
        origin, direction = ray["origin_mm"], ray["direction"]
        found.append(((origin[2], origin[1]), (direction[2], direction[1]), crossing["v_mm"], crossing["refractive_index"]))
    return found


def test_a_sensor_on_its_cover_glass_sees_the_image_formed_in_the_glass(tmp_path):
    project, report = opened(tmp_path, table("OBJ,inf,inf,,,", "1,10,30,GL,2,yes", "IMA,,,,,"))
    (image,) = project.observations
    assert report["image_space_medium"] == image.medium == "GL" and image.absorbing and report["image_plane_z_mm"] == "30"
    assert report["counts"]["surfaces"] == 1 and "object_space_medium" not in report
    for origin, direction, height, index in pupil_heights(project):
        assert index == GLASS
        assert height == pytest.approx(trace(origin, direction, [AIR, (0.0, 10.0, GLASS)], 30.0), abs=1e-12)
    # n R / (n - 1): the paraxial rays meet on the axis there
    (row,) = pupil_heights(project, coordinates=[(0.0, 1e-3)])
    assert abs(row[2]) < 1e-9


def test_a_camera_under_water_follows_the_field_angles_and_heights_of_the_water(tmp_path):
    """A flat port before a lens: the object is in water, the stop behind the lens."""

    lens = ("1,inf,2,GL,9,", "2,inf,5,,9,", "3,20,3,GL,6,", "4,-20,2,,6,", "STO,inf,{},,1.5,yes", "IMA,,,,,")
    faces = [WATER, (0.0, None, GLASS), (2.0, None, AIR), (7.0, 20.0, GLASS), (10.0, -20.0, AIR)]
    near = table("OBJ,inf,60,WATER,,", *lens).format(28)
    project, report = opened(tmp_path, near)
    assert report["object_space_medium"] == "WATER" and [c.medium for c in project.components] == ["WATER", None, None, None]
    assert project.components[0].nominal_pose.position_mm == (0.0, 0.0, -60.0)
    assert project.system_aperture.kind == "ENTRANCE_PUPIL_DIAMETER"
    for origin, direction, height, index in pupil_heights(project):
        assert index == 1.0 and origin == (-60.0, 0.0)
        assert height == pytest.approx(trace(origin, direction, faces, 40.0), abs=1e-11)
        assert abs(trace(origin, direction, faces, 12.0)) <= 1.5 * 1.01  # (the pupil is the stop's image in water)
    far, _ = opened(tmp_path, table("OBJ,inf,inf,WATER,,", *lens).format(18))
    for origin, direction, height, _ in pupil_heights(far):
        assert direction == (1.0, 0.0) and height == pytest.approx(trace(origin, direction, faces, 30.0), abs=1e-11)


def test_an_eye_like_design_has_a_medium_on_both_sides(tmp_path):
    project, report = opened(tmp_path, table("OBJ,inf,40,WATER,,", "1,8,4,GL,3,yes", "2,-8,45,WATER,3,", "IMA,,,,,"))
    assert (report["object_space_medium"], report["image_space_medium"]) == ("WATER", "WATER") and len(report["members"]) == 1
    faces = [WATER, (0.0, 8.0, GLASS), (4.0, -8.0, WATER)]
    for origin, direction, height, index in pupil_heights(project, coordinates=[(0.0, 0.4), (0.0, -0.2)]):
        assert index == WATER and height == pytest.approx(trace(origin, direction, faces, 49.0), abs=1e-11)


def test_a_folded_design_ends_in_its_image_medium(tmp_path):
    """A 45 degree mirror, then a face into glass on the turned axis: the light meets the image on that axis."""

    head = "[surfaces]\nsurface,type,radius,thickness,material,semi_diameter,stop,decenter_x,decenter_y,tilt_x,tilt_y,tilt_z\n"
    body = head + "\n".join(["OBJ,,inf,inf,,,,,,,,", "1,COORDBRK,,0,,,,,,45,,", "2,,inf,0,MIRROR,8,,,,,,", "3,COORDBRK,,-20,,,,,,45,,",
                             "4,,-10,-30,GL,3,yes,,,,,", "IMA,,,,,,,,,,,"]) + "\n" + TAIL + MATERIALS["GL"]
    project, report = opened(tmp_path, "#! pressure_pa = 0\n" + body)
    (image,) = project.observations
    assert image.medium == "GL" and image.absorbing
    (arrival,) = run_optical_project(project).result.observations[0].arrivals
    assert arrival.uv_mm == pytest.approx((0.0, 0.0), abs=1e-9)
    assert abs(arrival.beam.direction[1]) == pytest.approx(1.0) and abs(image.pose.position_mm[1]) == pytest.approx(50.0)


def test_a_unit_says_which_medium_its_planes_and_sources_state(tmp_path):
    imported = import_prescription(table("OBJ,inf,20,WATER,,", "1,8,4,GL,3,yes", "2,-8,45,WATER,3,", "IMA,,,,,"), format="csv-surface-table/1")
    assert imported.report["object_space_medium"] == "WATER" and any("object space is WATER" in line for line in imported.report["assumptions"])
    light = {**source("S", (0.0, 0.0, -20.0), quaternion=(1.0, 0.0, 0.0, 0.0), wavelength_nm=550.0, waist_mm=0.2), "medium": "WATER"}
    screen = {"observation_id": "P", "medium": "WATER", "absorbing": True,
              "pose": {"position_mm": [0.0, 0.0, 49.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}}
    project = merge_into_project({"schema": "opensci.project", "project_schema_version": "2.0", "components": [light], "observations": [screen]}, imported)
    (arrival,) = run_optical_project(project).result.observations[0].arrivals
    assert arrival.beam.optical_path_length_mm == pytest.approx(WATER * 65.0 + GLASS * 4.0, rel=1e-13)


ZMX = """MODE SEQ
UNIT MM
WAVM 1 0.55 1
ENPD 2
SURF 0
  TYPE STANDARD
  {object}
  DISZ 40
SURF 1
  STOP
  TYPE STANDARD
  CURV 0.1
  DIAM 2
  GLAS ___BLANK 1 0 1.5 60
  DISZ 45
SURF 2
  TYPE STANDARD
  {image}
  DIAM 0
"""


def test_a_zmx_file_names_its_object_medium_on_the_object_row(tmp_path):
    rx = read_zmx(ZMX.format(object="GLAS WATER 0 0 1.333 55.8", image=""))
    assert rx.object_medium.name == "WATER" and rx.object_medium.source_index == Decimal("1.333")
    project, report = opened(tmp_path, ZMX.format(object="GLAS LIQUID 1 0 1.333 55.8", image=""), ".zmx")
    assert project.components[0].medium == report["object_space_medium"] == "LIQUID-1.333-55.8"
    assert report["image_space_medium"] == project.observations[0].medium
    assert not [w for w in report["warnings"] if w["code"] == "END_MEDIUM_NOT_MODELLED"]


def test_a_zmx_medium_that_changes_nothing_or_that_nothing_answers_to_is_reported(tmp_path):
    behind = read_zmx(ZMX.format(object="", image="GLAS N-BK7 0 0 1.5168 64.2"))
    assert [w.code for w in behind.warnings] == ["END_MEDIUM_NOT_MODELLED"] and "behind the image" in behind.warnings[0].message
    project, report = opened(tmp_path, ZMX.format(object="GLAS NO-SUCH-LIQUID", image=""), ".zmx")
    (warning,) = [w for w in report["warnings"] if w["code"] == "END_MEDIUM_NOT_MODELLED"]
    assert "read as air" in warning["message"] and project.components[0].medium is None and "object_space_medium" not in report


def test_the_seq_and_len_readers_read_both_media():
    seq = read_seq("RDM; WL 550\nSO 0 20 G1_CAT\nS 10 5 G2_CAT\n STO; CIR 2\nSI 0 0\nNAO 1.1\n")
    assert (seq.object_medium.name, seq.object_medium.manufacturer) == ("G1", "CAT") and seq.surfaces[-1].material.name == "G2"
    assert seq.object_na == Decimal("1.1")
    lens = read_len('LEN NEW "oil" 0 2\nTH 5; GLA OIL; NAO 1.2\nNXT; GLA SK4; RD 4; TH 6; AP 0.8\nNXT; END 2\n')
    assert lens.object_medium.name == "OIL" and lens.surfaces[-1].material.name == "SK4" and lens.object_na == Decimal("1.2")


@pytest.mark.parametrize(("rows", "message"), [
    (("OBJ,inf,inf,,,", "1,10,,GL,2,yes", "IMA,,,,,"), "no finite distance to the image"),
    (("OBJ,inf,inf,,,", "1,10,inf,GL,2,yes", "IMA,,,,,"), "no finite distance to the image"),
    (("OBJ,inf,inf,VACUUM,,", "1,10,3,GL,2,yes", "2,inf,20,,2,", "IMA,,,,,"), "an evacuated object space"),
    (("OBJ,inf,inf,,,", "1,10,3,GL,2,yes", "2,inf,20,VACUUM,2,", "IMA,,,,,"), "VACUUM"),
    (("OBJ,inf,inf,MIRROR,,", "1,10,3,GL,2,yes", "2,inf,20,,2,", "IMA,,,,,"), "not a mirror"),
    (("OBJ,inf,inf,NO-SUCH,,", "1,10,3,GL,2,yes", "2,inf,20,,2,", "IMA,,,,,"), "NO-SUCH"),
])
def test_what_a_space_cannot_be_is_refused_where_it_is_written(tmp_path, rows, message):
    with pytest.raises(PrescriptionImportError) as error:
        opened(tmp_path, table(*rows))
    assert message in error.value.problems[0].message and error.value.problems[0].location is not None


def test_mirror_and_both_planes_in_water(tmp_path):
    design, report = opened(tmp_path, table("OBJ,inf,4,WATER,,", "1,inf,-10,MIRROR,3,yes", "IMA,,,,,"))
    assert report["image_space_medium"] == report["object_space_medium"] == "WATER"
    assert design.observations[0].absorbing
    ray, = run_optical_project(design).result.observations[0].arrivals
    assert ray.beam.direction == pytest.approx((0., 0., -1.))
    assert ray.beam.optical_path_length_mm == pytest.approx(14 * WATER, abs=1e-11)
