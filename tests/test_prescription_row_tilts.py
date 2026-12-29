"""Decentres, tilts and mirrors written on the surfaces of ``.seq`` and ``.len`` files.

References. The frames and the sequential ray trace are those of ``test_zmx_coordinate_breaks`` (numpy, separate from the engine):
each case states the same design as rows with right-handed coordinate breaks. The conventions of ``.len`` are those of the OSLO
Optics Reference and Program Reference; its five-mirror telescope and penta prism are lenses distributed with that program. The
sign of ``ADE`` in ``.seq`` is fixed by a published off-axis three-mirror telescope, which images with one sign only (the file is
the RayOptics example ``threemir.seq``, BSD 3-Clause, with circular apertures and its image defocus in the last spacing).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from os_optics.local import run_optical_project
from os_optics.prescription import PrescriptionErrorCode as E
from os_optics.prescription import PrescriptionImportError, read_prescription_project
from os_optics.prescription.len_reader import read_len
from os_optics.prescription.placement import places
from os_optics.prescription.seq import read_seq
from test_zmx_coordinate_breaks import arrivals, brk, dummy, frames, matrix_of, mirror, sequential_chief

SEQ_HEAD = "RDM N; DIM M; EPD 10; WL 550; XAN 0 0; YAN 0 1; SO 0 INF"
SEQ_GLASS = "PRV; PWL 500 600; 'G' 1.5 1.5; END; "


def opened(tmp_path, text, suffix):
    path = tmp_path / f"design{suffix}"
    path.write_text(text, encoding="utf-8")
    report: dict = {}
    return read_prescription_project(path, catalog=None, report=report), report


def same_places(rx, rows):
    """The reader's vertices and axes against the reference frames of the same rows with coordinate breaks."""

    at, image = places(rx)
    found, end = frames(rows)
    expected = [f for row, f in zip(rows, found) if row["kind"] != "break"]
    assert len(at) == len(expected)
    for place, (origin, turn) in [*zip(at, expected), (image, end)]:
        np.testing.assert_allclose(place.vertex_mm, origin, atol=1e-12)
        np.testing.assert_allclose(matrix_of(place.frame.quaternion), turn, atol=1e-14)


# --------------------------------------------------------------------------------------------------- frames

_DATA = "XDE 1; YDE 2; ZDE 3; ADE 20; BDE 30; CDE 40"
_THERE = [dummy(3.0), brk(1.0, 2.0, -20.0, -30.0, 40.0)]  # (ZDE as a spacing before the decentre)
_BACK = [brk(-1.0, -2.0, 20.0, 30.0, -40.0, 1, gap=-3.0)]


@pytest.mark.parametrize(("kind", "rows"), [
    ("", [*_THERE, dummy(5.0)]),
    ("DAR", [*_THERE, dummy(), *_BACK, dummy(5.0)]),
    ("REV", [dummy(3.0), dummy(-3.0), *_BACK, dummy(5.0)]),
])
def test_a_seq_decentre_type_says_what_the_next_rows_see(kind, rows):
    rx = read_seq(f"{SEQ_HEAD}; S 0 7; S 0 5; {_DATA}; {kind}; SI 0 0; ADE 10; YDE 4".replace("; ;", ";"))
    expected = frames([dummy(7.0), *rows, brk(0.0, 4.0, -10.0)])[1]
    _at, image = places(rx)
    np.testing.assert_allclose(image.vertex_mm, expected[0], atol=1e-12)
    np.testing.assert_allclose(matrix_of(image.frame.quaternion), expected[1], atol=1e-14)


def test_a_bend_repeats_the_tilt_behind_the_mirror_without_its_decentre():
    rx = read_seq(f"{SEQ_HEAD}; S 0 7; S 0 -5 REFL; CIR 9; YDE 2; ADE 30; BEN; S 0 6 REFL; CIR 9; BDE -20; BEN; SI 0 0")
    same_places(rx, [dummy(7.0), brk(0.0, 2.0, -30.0), mirror(), brk(tx=-30.0, gap=-5.0), brk(ty=20.0), mirror(), brk(ty=20.0, gap=6.0)])


@pytest.mark.parametrize("order", [1, -1])
def test_len_tilts_and_their_return(order):
    """``DT -1`` tilts first; ``RCO`` measures the thickness from the frame before the surface's own decentre."""

    data = f"DT {order}; DCX 1; DCY 2; TLA 20; TLB 30; TLC 40"
    there = brk(1.0, 2.0, -20.0, -30.0, 40.0, order < 0)
    back = brk(-1.0, -2.0, 20.0, 30.0, -40.0, order > 0)
    head = 'LEN NEW "t" 0 3; EBR 1; TH 1e20'
    kept = read_len(f"{head}; NXT; RFL; AP 5; TH 7; NXT; TH 5; {data}; NXT; END 3")
    same_places(kept, [mirror(gap=7.0), there, dummy(5.0)])
    returned = read_len(f"{head}; NXT; RFL; AP 5; TH 7; NXT; TH 5; {data}; RCO; NXT; END 3")
    same_places(returned, [mirror(gap=7.0), there, dummy(), {**back, "gap": 5.0}])


def test_len_return_to_an_earlier_surface():
    text = ('LEN NEW "t" 0 4; EBR 1; TH 1e20; NXT; AP 5; TH 7; DCY 1; TLA 10; NXT; TH 4; TLA 20; NXT; DCX 2; TLB 5; RCO {0}; TH 11;'
            ' NXT; END 4')
    expected = frames([brk(0.0, 1.0, -10.0), dummy(11.0)])[1]
    for name in ("1", "-2"):  # from the object, and from this surface
        _at, image = places(read_len(text.format(name)))
        np.testing.assert_allclose(image.vertex_mm, expected[0], atol=1e-12)
        np.testing.assert_allclose(matrix_of(image.frame.quaternion), expected[1], atol=1e-14)


def test_the_penta_prism_has_one_geometry_in_local_and_global_coordinates():
    """OSLO distributes the prism twice: with ``BEN`` on its two mirrors, and with every face given from the first (``GC``)."""

    head = 'LEN NEW "penta" 0 5; EBR 0.9; TH 1e20; NXT; AP 1; {0}; NXT; RFL; AP 1.0824; {1}; NXT; RFL; AP 1.0824; {2}; NXT; {3}; NXT; END 5'
    bent = read_len(head.format("TH 2.414213562373095", "TH -2; TLA 22.5; BEN", "TH 2.414213562373095; TLA 22.5; BEN", "TH 1"))
    globally = read_len(head.format(
        "TH 99", "GC 1; DCZ 2.414213562373; TLA 22.5", "GC -2; DCY -1.4142135623731; DCZ 0.9999999999999; TLA 67.5",
        "TH 1; GC 1; DCY 0.9999999999999; DCZ 0.9999999999999; TLA 90"))
    for one, other in zip([*places(bent)[0], places(bent)[1]], [*places(globally)[0], places(globally)[1]]):
        np.testing.assert_allclose(one.vertex_mm, other.vertex_mm, atol=1e-11)
        np.testing.assert_allclose(matrix_of(one.frame.quaternion), matrix_of(other.frame.quaternion), atol=1e-14)


# --------------------------------------------------------------------------------------------------- traced designs

THREE_MIRROR = """RDM Y; DIM MM; WL 500; EPD 100
SO 0 1E11
S 0 300
S -1058.98937 -276.006853 REFL
CIR 200; CON; K -1.314566; DAR; YDE 48.695345; ADE 8.438645
S 0 -0.981318
S -324.06500 319.160560 REFL
CIR 50; CON; K 0.889123; DAR; YDE 17.561821; ADE 9.661580
S -453.96516 -306.213110 REFL
CIR 200; ASP; K 0.226106; A 0.368950E-10; DAR; YDE 67.500535; ADE 9.514418
SI 0 0
YDE -47.681342; ADE 8.716957
"""


def image_point(rx, start, direction):
    """One ray through the conic and aspheric mirrors of ``rx`` at the reader's places, by Newton steps on the sag."""

    at, image = places(rx)
    p, d = np.array(start, float), np.array(direction, float)
    for surface, place in zip(rx.surfaces, at):
        if not surface.is_mirror:
            continue
        turn, origin = matrix_of(place.frame.quaternion), np.array(place.vertex_mm)
        q, u, c, k = turn.T @ (p - origin), turn.T @ d, 1.0 / float(surface.radius_mm), float(surface.conic or 0)
        a4 = float(surface.aspheric_mm[0]) if surface.aspheric_mm else 0.0
        t = -q[2] / u[2]
        for _ in range(30):
            r = q + t * u
            square = r[0] ** 2 + r[1] ** 2
            root = math.sqrt(1.0 - (1.0 + k) * c * c * square)
            n = np.array([0.0, 0.0, 1.0]) - (c / root + 4.0 * a4 * square) * np.array([r[0], r[1], 0.0])
            t -= (r[2] - c * square / (1.0 + root) - a4 * square ** 2) / (n @ u)
        n /= np.linalg.norm(n)
        p, d = origin + turn @ (q + t * u), turn @ (u - 2.0 * (u @ n) * n)
    turn = matrix_of(image.frame.quaternion)
    q, u = turn.T @ (p - np.array(image.vertex_mm)), turn.T @ d
    return (q - q[2] / u[2] * u)[:2]


def test_a_published_three_mirror_telescope_fixes_the_sign_of_ade():
    """An f/4, 100 mm telescope (focal length 400 mm): its 4 degree field spans 28 mm, sharp to a fraction of a millimetre. With
    tilts of the other hand the axial ray lands 300 mm away."""

    rx = read_seq(THREE_MIRROR)
    height = []
    for field in (-2.0, 0.0, 2.0):
        towards = (0.0, math.sin(math.radians(field)), math.cos(math.radians(field)))
        spot = np.array([image_point(rx, (r * math.cos(a), r * math.sin(a), 0.0), towards)
                         for r in (25.0, 50.0) for a in np.arange(8) * math.pi / 4])
        assert np.sqrt(((spot - spot.mean(axis=0)) ** 2).sum(axis=1).mean()) < 0.5
        height.append(spot.mean(axis=0)[1])
    assert (height[2] - height[0]) / (2.0 * math.tan(math.radians(2.0))) == pytest.approx(400.0, rel=0.01)
    wrong = image_point(read_seq(THREE_MIRROR.replace("ADE ", "ADE -")), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    assert abs(height[1]) < 0.3 and abs(wrong[1]) > 300.0


#: Radius, thickness, aperture radius (cm) and tilt (deg) of each mirror; the image is tilted by 19 deg.
FIVE_MIRROR = ((-239.5, -160.2, 11.0, 6.4), (-228.9, 48.69, 4.0, -22.0), (-75.94, -37.24, 10.0, 12.19), (-39.81, 39.24, 5.0, -22.0),
               (-78.72, -74.5, 9.0, 10.27))


def test_a_published_five_mirror_telescope_follows_the_sequential_trace(tmp_path):
    """D. Shafer's unobscured objective as OSLO distributes it (focal length 901.15 mm, field 1 deg)."""

    text = 'LEN NEW "Shafer Five-Mirror Objective" 90.115 6\nEBR 10.0\nANG 1.0\nDES "D. Shafer"\nUNI 10.0\nAIR\nTH 1.0e+20\nAP 1.7e+18\n'
    for i, (radius, thickness, aperture, tilt) in enumerate(FIVE_MIRROR):
        text += f"NXT\nRFH\nRD {radius}\nTH {thickness}\nAP {aperture}\n{'AST' if i == 3 else ''}\nDT 1\nTLA {tilt}\nBEN\n"
    text += "NXT\nAIR\nDT 1\nTLA 19.0\nWV 10.0\nWW 1.0\nEND 6\nDLID 150.0\nDLNF 1\nSDTF 5.0\n"
    project, report = opened(tmp_path, text, ".len")
    rows = []
    for radius, thickness, _aperture, tilt in FIVE_MIRROR:
        rows += [brk(tx=-tilt), mirror(1.0 / (10.0 * radius)), brk(tx=-tilt, gap=10.0 * thickness)]
    rows.append(brk(tx=-19.0))
    found = arrivals(project)
    lineage = tuple(f"M{i}/S1:reflect" for i in range(1, 6))
    for source in [c for c in project.components if c.optical_role == "source"]:
        pose = source.nominal_pose
        x, y = sequential_chief(rows, pose.position_mm, matrix_of(pose.quaternion_wxyz)[:, 2])
        # after an odd number of mirrors the observation faces the light: the image row's frame turned half about X
        assert found[source.instance_id].uv_mm == pytest.approx((x, -y), abs=1e-8)
        assert found[source.instance_id].lineage == lineage
    codes = [w["code"] for w in report["warnings"]]
    assert codes.count("APERTURE_NOT_CHECKED") == 4  # (the fourth mirror is the stop)
    # the chief rays, 1 deg apart, meet the image 901.15 tan(1 deg) mm apart across the beam, more on the tilted plane
    assert abs(found["SRC2"].uv_mm[1]) == pytest.approx(901.15 * math.tan(math.radians(1.0)) / math.cos(math.radians(19.0)), rel=0.02)


@pytest.mark.parametrize("tilt", ["ADE 45", "BDE -30"])
def test_a_fold_mirror_in_a_seq_file_images_as_the_straight_lens(tmp_path, tilt):
    lens = f"{SEQ_GLASS}{SEQ_HEAD}; S 0.01 4 G; STO; CIR 10; S -0.01 60; CIR 10; "
    straight, _ = opened(tmp_path, lens + "S 0 37; SI 0 0", ".seq")
    folded, report = opened(tmp_path, lens + f"S 0 -37 REFL; CIR 20; {tilt}; BEN; SI 0 0; CIR 15", ".seq")
    a, b = arrivals(straight), arrivals(folded)
    for name in ("SRC1", "SRC2"):
        assert math.hypot(*b[name].uv_mm) == pytest.approx(math.hypot(*a[name].uv_mm), abs=1e-9)
    assert folded.system_aperture == straight.system_aperture
    assert folded.observations[0].aperture.radius_mm == 15
    assert report["image_plane_pose"]["position_mm"] == pytest.approx(folded.observations[0].pose.position_mm)


@pytest.mark.parametrize("suffix", [".seq", ".len"])
def test_a_cassegrain_passes_its_primary_through_the_stated_hole(tmp_path, suffix):
    """A parabola of 1000 mm focal length and a hyperbola at 3x: 3000 mm, focus 100 mm behind the primary."""

    # secondary: object distance p = 275 (primary focus behind it), image distance q = 825; 1/R2 = -(1/p - 1/q) / 2 ... in magnitude
    gap, p, q = 725.0, 275.0, 825.0
    r2 = -2.0 / (1.0 / p - 1.0 / q)
    k2 = -((q / p + 1.0) / (q / p - 1.0)) ** 2
    if suffix == ".seq":
        text = (f"RDM Y; WL 550; EPD 200; XAN 0; YAN 0.1; SO 0 INF; S -2000 {-gap} REFL; STO; CIR 101; CIR HOL 30; CON; K -1;"
                f" S {r2!r} {q!r} REFL; CIR 32; CON; K {k2!r}; SI 0 0")
    else:
        hole = "APN 1; AY1 A -30; AY2 A 30; AX1 A -30; AX2 A 30; ATP A 1; AAC A 1"
        text = (f'LEN NEW "c" 3000 3; EBR 100; ANG 0.1; TH 1e20; NXT; RFL; RD -2000; TH {-gap}; CC -1; AST; AP CHK 101; {hole};'
                f" NXT; RFL; RD {r2!r}; TH {q!r}; CC {k2!r}; AP CHK 32; NXT; WV 0.55; END 3")
    project, _ = opened(tmp_path, text, suffix)
    (image,) = run_optical_project(project, catalog=None).result.observations
    height = [a.uv_mm[1] for a in image.arrivals if a.uv_mm[1]]
    assert [abs(h) for h in height] == pytest.approx([3000.0 * math.tan(math.radians(0.1))], rel=2e-3)
    assert image.arrivals[0].lineage == ("M1/S1:reflect", "M2/S1:reflect")


# --------------------------------------------------------------------------------------------------- refusals


@pytest.mark.parametrize(("rows", "code", "row"), [
    ("S 0 -5 REFL; CIR 9; ADE 30\nBDE 10; BEN", E.UNSUPPORTED_FEATURE, 3),
    ("S 0 -5 REFL; CIR 9; ADE 30\nDAR; BEN", E.ROW_INVALID, 3),
    ("S 0 5; ADE 30\nBEN", E.UNSUPPORTED_FEATURE, 3),
    ("S 0 -5 REFL; ADE 30", E.FIELD_MISSING, 2),
    ("S 0 -5 REFL; CIR 9\nCIR HOL 9", E.VALUE_INVALID, 3),
    ("S 0 5; STO; CIR 9\nCIR HOL 3", E.UNSUPPORTED_FEATURE, 3),
    ("S 0.1 5\nCIR 3", E.UNSUPPORTED_FEATURE, 3),
    ("S 0 5\nXOD 3", E.UNSUPPORTED_FEATURE, 3),
])
def test_a_seq_row_that_is_not_read_names_its_line(rows, code, row):
    with pytest.raises(PrescriptionImportError) as err:
        read_seq(f"{SEQ_HEAD}\n{rows}\nSI 0 0")
    problem, = err.value.problems
    assert (problem.code, problem.location.row) == (code, row)


@pytest.mark.parametrize(("rows", "code", "column"), [
    ("RFL; AP 5; TLA 10; TLB 5; BEN", E.UNSUPPORTED_FEATURE, "BEN"),
    ("RFL; AP 5; TLA 10; BEN; RCO", E.ROW_INVALID, "BEN"),
    ("TLA 10; BEN", E.UNSUPPORTED_FEATURE, "BEN"),
    ("RFL; GLA BK7; AP 5", E.ROW_INVALID, "RFL"),
    ("TLA 10; DT 2", E.VALUE_INVALID, "DT"),
    ("TLA 10; RCO 3", E.SURFACE_ORDER_INVALID, "RCO"),
    ("GC 2; TLA 10", E.SURFACE_ORDER_INVALID, "GC"),
    ("RFL; AP 5; APN 1; AY1 A -3; AY2 A 3; AX1 A -3; AX2 A 3; ATP A 2; AAC A 1", E.UNSUPPORTED_FEATURE, "APN"),
    ("LMO NSS", E.UNSUPPORTED_FEATURE, "LMO"),
])
def test_a_len_row_that_is_not_read_names_its_record(rows, code, column):
    with pytest.raises(PrescriptionImportError) as err:
        read_len(f'LEN NEW "t" 0 3; EBR 1; TH 1e20; NXT; AP 5; TH 7; NXT; {rows}; NXT; END 3')
    problem, = err.value.problems
    assert (problem.code, problem.location.column) == (code, column)


def test_a_face_tilted_inside_one_element_is_refused_at_its_row(tmp_path):
    with pytest.raises(PrescriptionImportError) as err:
        opened(tmp_path, f"{SEQ_GLASS}{SEQ_HEAD}\nS 0 4 G; STO; CIR 10\nS 100 60; CIR 10\nADE 5\nSI 0 0", ".seq")
    assert [(p.code, p.location.row) for p in err.value.problems] == [(E.UNSUPPORTED_FEATURE, 4)]


def test_two_plane_tilt_is_a_wedge(tmp_path):
    project, _ = opened(tmp_path, f"{SEQ_GLASS}{SEQ_HEAD}\nS 0 4 G; STO; CIR 10\nS 0 60; CIR 10\nADE 5\nSI 0 0", ".seq")
    model = next(m["model"] for m in project.payload()["optical_models"] if m["model"]["model_kind"] == "SURFACE_SET")
    rear = next(s for s in model["surfaces"] if s["surface_id"] == "S2")
    np.testing.assert_allclose(np.array(rear["origin_mm"], float), [0, 0, 4], atol=1e-12)
    tilt = math.radians(5)
    np.testing.assert_allclose(np.array(rear["normal"], float), [0, math.sin(tilt), math.cos(tilt)], atol=1e-12)
