"""Coordinate breaks of a ``.zmx`` prescription: where they put the elements, and the light that follows.

References. ``sequential_chief`` below is a sequential ray trace of the rows, written here with numpy: frames by the published
matrices, spheres and planes by their quadratic, mirrors by reflection. The convention it encodes: tilts right-handed, order 0
``Rx Ry Rz`` after the decentres. Two published designs fix the signs without it: a tilted-component telescope whose file states
the image decentre that catches the beam, and a four-mirror telescope whose file states the image height of its 9 deg field
(both in the Handbook of Optics, vol. II (1995), ch. 18, by L. Jones; the numbers are those of the designs' ``.zmx`` files).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from os_optics.local import run_optical_project
from os_optics.local.compile import environment_air, surrounding_index
from os_optics.prescription import PrescriptionImportError
from os_optics.prescription import read_prescription_project
from os_optics.prescription.errors import PrescriptionErrorCode as E
from os_optics.prescription.placement import places
from os_optics.prescription.zmx import read_zmx

AIR_WAVE_UM = 0.55


def brk(dx=0.0, dy=0.0, tx=0.0, ty=0.0, tz=0.0, order=0, gap=0.0) -> dict:
    return {"kind": "break", "values": (dx, dy, tx, ty, tz, order), "gap": gap}


def mirror(curvature=0.0, gap=0.0, semi=20.0, stop=False) -> dict:
    return {"kind": "mirror", "curvature": curvature, "gap": gap, "semi": semi, "stop": stop}


def dummy(gap=0.0) -> dict:
    return {"kind": "dummy", "curvature": 0.0, "gap": gap, "semi": 50.0, "stop": False}


def glass(curvature, gap, semi=10.0) -> dict:
    return {"kind": "glass", "curvature": curvature, "gap": gap, "semi": semi, "stop": False}


def back(curvature, gap, semi=10.0) -> dict:
    return {"kind": "back", "curvature": curvature, "gap": gap, "semi": semi, "stop": False}


def text(rows, *, fields=((0.0, 0.0),), header=("ENPD 10",), image=("DIAM 0 0",), object_gap="INFINITY") -> str:
    out = ["MODE SEQ", "UNIT MM", f"FTYP 0 0 {len(fields)} 1", "XFLN " + " ".join(str(f[0]) for f in fields),
           "YFLN " + " ".join(str(f[1]) for f in fields), f"WAVM 1 {AIR_WAVE_UM} 1", *header, "SURF 0", f"DISZ {object_gap}"]
    for number, row in enumerate(rows, 1):
        out.append(f"SURF {number}")
        if row["kind"] == "break":
            out += ["TYPE COORDBRK", *(f"PARM {i} {v!r}" for i, v in enumerate(row["values"], 1)), "DIAM 0 0"]
        else:
            out += ["TYPE STANDARD", f"CURV {row['curvature']!r}", f"DIAM {row['semi']!r}"]
            out += ["STOP"] if row["stop"] else []
            out += {"mirror": ["GLAS MIRROR"], "glass": ["GLAS ___BLANK 1 0 1.5 60"]}.get(row["kind"], [])
        out.append(f"DISZ {row['gap']!r}")
    return "\n".join([*out, f"SURF {len(rows) + 1}", *image]) + "\n"


def opened(tmp_path, rows, **options):
    path = tmp_path / "design.zmx"
    path.write_text(text(rows, **options), encoding="utf-8")
    report: dict = {}
    return read_prescription_project(path, catalog=None, report=report), report


def rotation(axis: int, deg: float) -> np.ndarray:
    """Right-handed, about a coordinate axis."""

    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    i, j = (axis + 1) % 3, (axis + 2) % 3
    m = np.eye(3)
    m[i, i], m[i, j], m[j, i], m[j, j] = c, -s, s, c
    return m


def frames(rows):
    """Per row, the origin and matrix of the frame its surface stands in (a break's: after it), and the image's."""

    origin, turn, found = np.zeros(3), np.eye(3), []
    for row in rows:
        if row["kind"] == "break":
            dx, dy, tx, ty, tz, order = row["values"]
            x, y, z = rotation(0, tx), rotation(1, ty), rotation(2, tz)
            if order:
                turn = turn @ z @ y @ x
                origin = origin + turn @ [dx, dy, 0.0]
            else:
                origin = origin + turn @ [dx, dy, 0.0]
                turn = turn @ x @ y @ z
        found.append((origin.copy(), turn.copy()))
        origin = origin + turn @ [0.0, 0.0, row["gap"]]
    return found, (origin, turn)


def sequential_chief(rows, start, direction):
    """The image-plane coordinates (x, y in the image row's frame) of one ray through mirrors, breaks and dummies."""

    found, image = frames(rows)
    p, d = np.asarray(start, float), np.asarray(direction, float) / np.linalg.norm(direction)
    for row, (origin, turn) in zip(rows, found):
        if row["kind"] != "mirror":
            continue
        q, u, c = turn.T @ (p - origin), turn.T @ d, row["curvature"]
        # c |r|^2 - 2 z = 0 along q + t u: the root near the vertex
        a, b, k = c, c * (q @ u) - u[2], c * (q @ q) - 2.0 * q[2]
        t = k / (-b + math.copysign(math.sqrt(b * b - a * k), -b))
        r = q + t * u
        n = np.array([-c * r[0], -c * r[1], 1.0 - c * r[2]])
        n = n / np.linalg.norm(n)
        p, d = origin + turn @ r, turn @ (u - 2.0 * (u @ n) * n)
    origin, turn = image
    q, u = turn.T @ (p - origin), turn.T @ d
    return (q - q[2] / u[2] * u)[:2]


def arrivals(project) -> dict[str, object]:
    (image,) = run_optical_project(project, catalog=None).result.observations
    return {a.beam.source_id: a for a in image.arrivals}


def matrix_of(quaternion) -> np.ndarray:
    w, x, y, z = quaternion
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


# --------------------------------------------------------------------------------------------------- frames


@pytest.mark.parametrize("order", [0, 1])
def test_a_break_places_the_next_vertex_by_its_order(order):
    rows = [dummy(gap=5.0), brk(3.0, -2.0, 30.0, 40.0, 50.0, order, gap=7.0), dummy(gap=11.0)]
    at, image = places(read_zmx(text(rows)))
    found, (origin, turn) = frames(rows)
    np.testing.assert_allclose(at[1].vertex_mm, found[1][0] + 7.0 * found[1][1][:, 2], atol=1e-12)
    np.testing.assert_allclose(matrix_of(at[1].frame.quaternion), found[1][1], atol=1e-14)
    np.testing.assert_allclose(image.vertex_mm, origin, atol=1e-12)
    if order == 0:  # Rx(30) Ry(40) Rz(50), as the program's own prescription report states it
        np.testing.assert_allclose(matrix_of(at[1].frame.quaternion)[0], [0.492404, -0.586824, 0.642788], atol=1e-6)


def test_the_reversed_break_with_opposite_signs_undoes_the_first():
    rows = [dummy(), brk(3.0, -2.0, 30.0, 40.0, 50.0), dummy(), brk(-3.0, 2.0, -30.0, -40.0, -50.0, 1), dummy(gap=10.0)]
    _at, image = places(read_zmx(text(rows)))
    np.testing.assert_allclose(image.vertex_mm, (0.0, 0.0, 10.0), atol=1e-13)
    np.testing.assert_allclose(matrix_of(image.frame.quaternion), np.eye(3), atol=1e-15)


def test_a_break_that_only_moves_along_z_is_a_spacing():
    rx = read_zmx(text([mirror(gap=-10.0), brk(gap=-15.0)]))
    assert not rx.has_breaks and len(rx.surfaces) == 1 and rx.surfaces[0].thickness_mm == -25


# --------------------------------------------------------------------------------------------------- traced designs

#: M1 and M2 tilted 3.5 and 3.32 deg, the second turned back; the file decentres its image by 24.0739 mm to catch the beam.
TILTED_COMPONENT = [dummy(160.0), brk(tx=-3.5), mirror(-9.852216748768472e-4, semi=10.02, stop=True), brk(tx=-3.5), dummy(-160.36), brk(tx=-3.32),
                    mirror(9.562789274375550e-4, semi=9.65),
                    brk(tx=3.32), dummy(206.80004397784717), brk(dy=24.073899767516576)]
_T = (16.440000000000001, 12.0, 15.939999999989485, 5.9999999994997468)
#: An off-axis four-mirror telescope: spherical mirrors, each between two equal tilts.
FOUR_MIRROR = [dummy(70.0),
               brk(tx=_T[0]), mirror(6.325110689437066e-3), brk(tx=_T[0]), dummy(-71.21),
               brk(tx=-_T[1]), mirror(5.353319057815845e-3, semi=20.024298845, stop=True), brk(tx=-_T[1]), dummy(74.25),
               brk(tx=_T[2]), mirror(2.963841138114997e-3), brk(tx=_T[2]), dummy(-111.4),
               brk(tx=-_T[3]), mirror(4.182350480970306e-3, semi=33.0), brk(tx=-_T[3]), dummy(121.4)]


def test_a_published_design_fixes_the_sign_of_the_tilt(tmp_path):
    """The image row is decentred to where the beam falls: a tilt of the other hand would miss its centre by 48 mm."""

    project, _report = opened(tmp_path, TILTED_COMPONENT)
    assert arrivals(project)["SRC1"].uv_mm == pytest.approx((0.0, 0.0), abs=1e-4)


def test_a_published_four_mirror_telescope_follows_the_sequential_trace(tmp_path):
    fields = ((0.0, 0.0), (0.0, 1.0), (0.0, -1.0), (9.0, 0.0), (-9.0, 0.0))
    project, report = opened(tmp_path, FOUR_MIRROR, fields=fields, header=("ENPD 20",))
    found = arrivals(project)
    for source in project.components[:len(fields)]:
        pose = source.nominal_pose
        expected = sequential_chief(FOUR_MIRROR, pose.position_mm, matrix_of(pose.quaternion_wxyz)[:, 2])
        assert found[source.instance_id].uv_mm == pytest.approx(expected, abs=1e-8), source.instance_id
        assert found[source.instance_id].lineage == ("M1/S1:reflect", "M2/S1:reflect", "M3/S1:reflect", "M4/S1:reflect")
    assert found["SRC1"].uv_mm == pytest.approx((0.0, 0.0), abs=1e-8)
    # the file saves an image semi-diameter of 14.3796 mm over these fields, spot included
    assert 14.3 < abs(found["SRC4"].uv_mm[0]) < 14.3796
    # M1 is curved and tilted before the stop: no paraxial entrance pupil is claimed
    assert project.system_aperture is None
    assert "ENTRANCE_PUPIL_NOT_LOCATED" in {w["code"] for w in report["warnings"]}
    assert "SEQUENCE_NOT_FOLLOWED" not in {w["code"] for w in report["warnings"]}


@pytest.mark.parametrize("tilts", [(45.0, 0.0), (0.0, 45.0), (30.0, 0.0)])
def test_a_folded_lens_images_as_the_straight_one(tmp_path, tilts):
    """A fold mirror 60 mm behind a lens, between two equal tilts: the image heights and the beam's q equal those of the
    unfolded file, and the entrance pupil is the same."""

    lens = [glass(0.01, 4.0), back(-0.01, 60.0)]
    straight, _ = opened(tmp_path, [*lens, dummy(37.0)], fields=((0.0, 0.0), (0.0, 1.0)), header=("ENPD 10",))
    folded, report = opened(tmp_path, [*lens, brk(tx=tilts[0], ty=tilts[1]), mirror(), brk(tx=tilts[0], ty=tilts[1], gap=-37.0)],
                            fields=((0.0, 0.0), (0.0, 1.0)), header=("ENPD 10",))
    a, b = arrivals(straight), arrivals(folded)
    for name in ("SRC1", "SRC2"):
        assert math.hypot(*b[name].uv_mm) == pytest.approx(math.hypot(*a[name].uv_mm), abs=1e-9)
    assert complex(*b["SRC1"].beam.gaussian.q_x_mm) == pytest.approx(complex(*a["SRC1"].beam.gaussian.q_x_mm), rel=1e-9)
    assert folded.system_aperture == straight.system_aperture
    (fold,) = [c for c in folded.components if c.optical_role == "mirror"]
    assert fold.nominal_pose.position_mm == pytest.approx((0.0, 0.0, 64.0))
    row = next(m for m in report["members"] if m["member_id"] == "M1")
    assert row["frame"]["coordinate_break"] == "3" and row["frame"]["vertex_mm"] == pytest.approx([0.0, 0.0, 64.0])
    assert report["image_plane_z_mm"] is None and report["image_plane_pose"]["position_mm"] == pytest.approx(folded.observations[0].pose.position_mm)


def test_a_stop_behind_a_plane_fold_has_the_unfolded_pupil(tmp_path):
    stop = {**dummy(20.0), "semi": 3.0, "stop": True}
    straight, _ = opened(tmp_path, [glass(0.01, 4.0), back(-0.01, 60.0), dummy(30.0), stop], header=("ENPD 6",))
    folded, _ = opened(tmp_path, [glass(0.01, 4.0), back(-0.01, 60.0), brk(tx=45.0), mirror(), brk(tx=45.0, gap=-30.0), {**stop, "gap": -20.0}],
                       header=("ENPD 6",))
    assert folded.system_aperture.entrance_pupil_z_mm == pytest.approx(straight.system_aperture.entrance_pupil_z_mm, rel=1e-12)


def test_a_decentred_lens_steers_the_beam_as_its_offset_says(tmp_path):
    """A thin prism of the lens: the chief ray 1 mm off a lens of focal length f is turned by 1 / f to first order."""

    rows = [brk(dy=1.0), glass(0.01, 2.0), back(-0.01, 0.0), brk(dy=-1.0, gap=50.0), dummy()]
    project, _ = opened(tmp_path, rows)
    # two spherical refractions of a ray 1 mm below the lens axis, n = 1.5 (paraxial: y' and u' in the lens's frame)
    y, u = -1.0, 0.0
    u = (u - y * 0.01 * 0.5) / 1.5
    y += 2.0 * u
    u = 1.5 * u - y * -0.01 * -0.5
    assert arrivals(project)["SRC1"].uv_mm == pytest.approx((0.0, 1.0 + y + 50.0 * u), rel=1e-3)


# --------------------------------------------------------------------------------------------------- limits and refusals


def refused(tmp_path, rows, **options):
    with pytest.raises(PrescriptionImportError) as error:
        opened(tmp_path, rows, **options)
    return error.value.problems[0]


def test_a_break_inside_a_curved_element_is_refused(tmp_path):
    problem = refused(tmp_path, [glass(0.01, 4.0), brk(tx=5.0), back(0.0, 20.0)])
    assert problem.code == E.UNSUPPORTED_FEATURE and problem.location.surface == "2" and "inside one element" in problem.message


def test_a_break_carries_no_surface_data_and_a_finite_spacing():
    rows = text([brk(tx=5.0), mirror(gap=-20.0)])
    for record, column in (("STOP", "STOP"), ("GLAS MIRROR", "GLAS"), ("CLAP 0 3 0", "CLAP"), ("PARM 7 1", "PARM")):
        with pytest.raises(PrescriptionImportError) as error:
            read_zmx(rows.replace("TYPE COORDBRK", f"TYPE COORDBRK\n{record}"))
        assert (error.value.problems[0].location.surface, error.value.problems[0].location.column) == ("1", column)
    with pytest.raises(PrescriptionImportError, match="infinite spacing"):
        read_zmx(rows.replace("DISZ 0.0", "DISZ INFINITY"))


def test_a_design_whose_light_misses_its_rows_is_refused(tmp_path):
    """One 45 deg break without the second: the next mirror stands off the reflected beam."""

    problem = refused(tmp_path, [brk(tx=45.0), mirror(gap=-60.0), mirror(gap=30.0)])
    assert problem.code == E.UNSUPPORTED_FEATURE and "follows the rows" in problem.message and problem.location.surface == "3"


def test_an_image_plane_an_earlier_leg_crosses_is_bounded(tmp_path):
    """A periscope back along the incoming beam, 40 mm beside it: the image plane at z = 0 is crossed on the way in."""

    rows = [dummy(50.0), brk(tx=45.0), mirror(), brk(tx=45.0, gap=-40.0), brk(tx=45.0), mirror(), brk(tx=45.0, gap=50.0)]
    project, report = opened(tmp_path, rows)
    (note,) = [w for w in report["warnings"] if w["code"] == "IMAGE_APERTURE_BOUNDED"]
    (image,) = project.observations
    assert image.aperture.radius_mm == pytest.approx(20.0) and "20 mm" in note["message"]
    found = run_optical_project(project, catalog=None).result.observations[0].arrivals
    assert [a.uv_mm for a in found] == [pytest.approx((0.0, 0.0), abs=1e-9)]


def test_a_virtual_image_behind_a_tilted_mirror_is_not_recorded(tmp_path):
    project, report = opened(tmp_path, [brk(tx=20.0), mirror(), brk(tx=20.0, gap=30.0)])
    assert not project.observations and "IMAGE_NOT_RECORDED" in {w["code"] for w in report["warnings"]}


def test_two_plane_faces_with_distinct_axes_refract_as_a_wedge(tmp_path):
    design, _ = opened(tmp_path, [glass(0., 4.), brk(ty=5.), back(0., 20.)])
    ray = arrivals(design)["SRC1"]
    n = 1.5 / surrounding_index(environment_air(design.environment), ray.beam.wavelength_nm)
    angle = math.radians(5)
    assert ray.beam.direction[0] == pytest.approx(math.sin(angle - math.asin(n * math.sin(angle))), abs=1e-10)


@pytest.mark.parametrize("tilt", [0., 3.])
def test_silvered_rear_plane_returns_through_glass(tmp_path, tilt):
    rows = [glass(0., 4.), brk(ty=tilt), mirror(semi=10.), brk(ty=-tilt, gap=-4.), back(0., -30.)]
    design, report = opened(tmp_path, rows)
    assert report["members"][0]["return_surface"] == "5"
    ray = arrivals(design)["SRC1"]
    n = 1.5 / surrounding_index(environment_air(design.environment), ray.beam.wavelength_nm)
    assert ray.beam.direction[0] == pytest.approx(-n * math.sin(math.radians(2 * tilt)), abs=1e-10)

    # Same source, glass and image, replacing the imported optic and pose by an independently
    # declared native plate. The silvered face's front (reflecting side) is inside the glass.
    reference = design.payload()
    glass_id = reference["model_materials"][0]["material_id"]
    c, s = str(math.cos(math.radians(tilt))), str(math.sin(math.radians(tilt)))
    inward = [str(-float(s)), "0", str(-float(c))]
    origin, rear = ["0", "0", "0"], ["0", "0", "4"]
    front = ["0", "0", "-1"]
    part = next(item for item in reference["components"] if item.get("optical_model_id"))
    part["nominal_pose"] = {"position_mm": [0, 0, 0], "quaternion_wxyz": [1, 0, 0, 0]}
    reference["optical_models"] = [dict(model_id=part["optical_model_id"], model=dict(
        model_kind="SURFACE_SET", fidelity="SURFACE_PRESCRIPTION", status="SPECIFIED",
        valid_band_nm=reference["model_materials"][0]["valid_band_nm"],
        approximations=["NOMINAL_PRESCRIPTION", "EDGE_AS_OPAQUE_RIM", "IDEAL_SURFACE_FIGURE", "GHOST_REFLECTIONS_NOT_TRACED"],
        body=dict(medium=glass_id, side_radius_mm="10", faces=[
            dict(point_mm=rear, outward_normal=[s, "0", c]), dict(point_mm=origin, outward_normal=front)]),
        surfaces=[dict(surface_id="S1", origin_mm=origin, normal=front, u_axis=["1", "0", "0"], medium_front="AIR",
                       medium_back=glass_id, clear_radius_mm="10", traced="TRANSMITTED", status="SPECIFIED"),
                  dict(surface_id="S2", origin_mm=rear, normal=inward, u_axis=[c, "0", str(-float(s))], medium_front=glass_id,
                       medium_back="AIR", clear_radius_mm="10", traced="REFLECTED", status="SPECIFIED")]))]
    native = arrivals(reference)["SRC1"]
    assert ray.uv_mm == pytest.approx(native.uv_mm, abs=1e-11)
    assert ray.beam.optical_path_length_mm == pytest.approx(native.beam.optical_path_length_mm, abs=1e-11)
