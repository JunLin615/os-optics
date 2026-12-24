"""Rectangular and decentred clear apertures: off-axis sections of mirrors, the light beside them and the rays aimed through them.

References. ``rows_trace`` is a sequential trace of the rows written here with numpy (conics with even terms, Newton steps on the
sag). Two published telescopes fix the signs and the sizes: the off-axis three-mirror telescope of the RayOptics example
``threemir.seq`` (BSD 3-Clause; here its stop is on the secondary, where the file puts it 0.06 mm behind the mirror), whose image row
is centred on the axial field, and the four-mirror telescope of US patent 8,011,793, first embodiment, from its ``.zmx`` file.
"""

from __future__ import annotations

import math
from decimal import Decimal

import numpy as np
import pytest

from os_optics.local import paraxial_analysis, run_optical_project
from os_optics.prescription import PrescriptionErrorCode as E
from os_optics.prescription import PrescriptionImportError, read_prescription_project
from os_optics.prescription.len_reader import read_len
from os_optics.prescription.placement import places
from os_optics.prescription.seq import read_seq
from os_optics.prescription.zmx import read_zmx
from test_zmx_coordinate_breaks import matrix_of


def opened(tmp_path, text, suffix):
    path = tmp_path / f"design{suffix}"
    path.write_text(text, encoding="utf-8")
    report: dict = {}
    return read_prescription_project(path, catalog=None, report=report), report


def codes(report):
    return {w["code"] for w in report["warnings"]}


def rows_trace(rx, start, direction):
    """Where one ray meets each mirror in its own frame, and the image."""

    at, image = places(rx)
    p, d, met = np.array(start, float), np.array(direction, float), []
    for surface, place in zip(rx.surfaces, at):
        if not surface.is_mirror:
            continue
        turn, origin = matrix_of(place.frame.quaternion), np.array(place.vertex_mm)
        q, u = turn.T @ (p - origin), turn.T @ d
        c, k = 1.0 / float(surface.radius_mm) if surface.radius_mm else 0.0, float(surface.conic or 0)
        even = [float(a) for a in surface.aspheric_mm]
        t = -q[2] / u[2]
        for _ in range(50):
            r = q + t * u
            square = r[0] ** 2 + r[1] ** 2
            root = math.sqrt(1.0 - (1.0 + k) * c * c * square)
            sag = c * square / (1.0 + root) + sum(a * square ** (i + 2) for i, a in enumerate(even))
            slope = c / root + sum((2 * i + 4) * a * square ** (i + 1) for i, a in enumerate(even))
            n = np.array([-slope * r[0], -slope * r[1], 1.0])
            t -= (r[2] - sag) / (n @ u)
        n /= np.linalg.norm(n)
        met.append((q + t * u)[:2])
        p, d = origin + turn @ (q + t * u), turn @ (u - 2.0 * (u @ n) * n)
    turn = matrix_of(image.frame.quaternion)
    q, u = turn.T @ (p - np.array(image.vertex_mm)), turn.T @ d
    return met, (q - q[2] / u[2] * u)[:2]


def followed(project, rx):
    """Each field's native arrival, checked against the separate trace; the arrivals and the points met on the mirrors."""

    mirrors = sum(s.is_mirror for s in rx.surfaces)
    lineage = tuple(f"M{i}/S1:reflect" for i in range(1, mirrors + 1))
    (image,) = run_optical_project(project, catalog=None).result.observations
    native, points = {a.beam.source_id: a for a in image.arrivals}, {}
    assert len(native) == len(image.arrivals)  # one crossing each: no earlier leg is recorded
    for source in [c for c in project.components if c.optical_role == "source"]:
        pose, name = source.nominal_pose, source.instance_id
        points[name], (x, y) = rows_trace(rx, pose.position_mm, matrix_of(pose.quaternion_wxyz)[:, 2])
        assert native[name].lineage == lineage
        # after an odd number of mirrors the observation faces the light: the image row's frame turned half about X
        assert native[name].uv_mm == pytest.approx((x, -y if mirrors % 2 else y), abs=1e-7)
    return native, points


# --------------------------------------------------------------------------------------------------- two published telescopes

THREE_MIRROR = """RDM Y; WL 500; REF 1; WTW 1
SO 0 1E11
S 0 300
S -1058.98937 -276.006853 REFL
CON; K -1.314566; DAR; YDE 48.695345; ADE 8.438645; REX 75.734236; REY 78.538674; ADY 99.602384
S 0 -0.981318
S -324.06500 319.160560 REFL
STO; CON; K 0.889123; DAR; YDE 17.561821; ADE 9.661580; REX 24.789115; REY 24.791683; ADY -6.213535
S -453.96516 -306.213110 REFL
ASP; K 0.226106; A 0.368950E-10; DAR; YDE 67.500535; ADE 9.514418; REX 66.581268; REY 65.453521; ADY -112.354230
SI 0 0
YDE -47.681342; ADE 8.716957
EPD 100
DIM MM
XAN 0 0 0 2 2
YAN 2 0 -2 -2 2
"""


def test_the_three_mirror_telescope_images_its_axial_field_on_the_stated_image_centre(tmp_path):
    rx = read_seq(THREE_MIRROR)
    project, report = opened(tmp_path, THREE_MIRROR, ".seq")
    native, points = followed(project, rx)
    # The beam enters 145 mm beside the axis: no paraxial launch finds it. It meets each section near its stated centre.
    assert project.components[1].nominal_pose.position_mm[1] == pytest.approx(144.9, abs=0.1)
    for met, surface in zip(points["SRC2"], [s for s in rx.surfaces if s.is_mirror]):
        assert abs(met[1] - float(surface.aperture_center_mm[1])) < 2.0 and met[0] == 0.0
    assert native["SRC2"].uv_mm == pytest.approx((0.0, 0.0), abs=1e-5)  # the file's own image row
    assert abs(native["SRC1"].uv_mm[1]) == pytest.approx(400.0 * math.tan(math.radians(2.0)), rel=0.03)  # (f/4, 100 mm)
    assert project.system_aperture is None and {"ENTRANCE_PUPIL_NOT_LOCATED", "IMAGE_APERTURE_BOUNDED"} <= codes(report)
    assert not codes(report) & {"SEQUENCE_NOT_FOLLOWED", "FIELD_NOT_AIMED"}


#: Curvature, conic, A4 ..., spacing and the rectangle's half widths and decentre along Y (mm).
FOUR_MIRROR = (
    ("-2.804293934873077400E-004", 8.11561, ("-2.70865E-11", "3.14594E-17", "4.06319E-24"), -400.0, (424.0, 192.0, -397.0)),
    ("-4.270744715380488900E-004", 4.2752, ("-5.45677E-10", "-3.47241E-16"), 400.0, (190.0, 95.0, -156.0)),
    ("1.077939324951277000E-003", 0.0, ("-1.943596136597E-10", "-8.22925E-16"), -399.3808, None),
    ("1.237842836046478600E-003", -0.225786, ("7.93987E-11", "1.41338E-16", "-5.15897E-23", "9.07704E-28"), 400.0, (225.435, 140.0, 140.0)),
)


def four_mirror() -> str:
    fields = [(x, y) for x in (0, -13, 13) for y in (16, 13, 19)]
    out = ["MODE SEQ", "UNIT MM", "FNUM 3.5 0", f"FTYP 0 0 {len(fields)} 1", "XFLN " + " ".join(str(f[0]) for f in fields),
           "YFLN " + " ".join(str(f[1]) for f in fields), "WAVM 1 0.55 1", "SURF 0", "DISZ INFINITY", "SURF 1", "TYPE STANDARD", "CURV 0.0",
           "DISZ 400", "DIAM 850 0"]
    for i, (curvature, conic, even, gap, section) in enumerate(FOUR_MIRROR, 2):
        out += [f"SURF {i}", "TYPE EVENASPH", f"CURV {curvature}", *(f"PARM {j} {a}" for j, a in enumerate(even, 2)), f"DISZ {gap}", "GLAS MIRROR",
                f"CONI {conic}"]
        out += ["DIAM 700 0", f"SQAP {section[0]} {section[1]} 0", f"OBDC 0 {section[2]}"] if section else ["STOP", "DIAM 58.50393517472 0"]
    return "\n".join([*out, "SURF 6", "TYPE COORDBRK", "PARM 2 140", "DISZ 379.9995994472", "DIAM 0 0", "SURF 7", "TYPE STANDARD", "CURV 0.0",
                      "DISZ 0", "DIAM 0 0"]) + "\n"


def test_the_four_mirror_telescope_of_a_patent_follows_all_its_fields(tmp_path):
    rx = read_zmx(four_mirror())
    project, report = opened(tmp_path, four_mirror(), ".zmx")
    native, points = followed(project, rx)
    assert len(native) == 9 and "SEQUENCE_NOT_FOLLOWED" not in codes(report)
    for met in points.values():
        np.testing.assert_allclose(met[2], 0.0, atol=1e-8)  # each chief ray meets the stop's centre, also at 13 by 19 deg
        for (x, y), (*_, section) in zip(met, FOUR_MIRROR):
            assert section is None or abs(x) < section[0] and abs(y - section[2]) < section[1]
    height = abs(native["SRC4"].uv_mm[0])  # 26 deg wide
    assert height == pytest.approx(500.0 * math.tan(math.radians(13.0)), rel=0.03)  # f = 500 mm
    assert project.system_aperture.kind == "IMAGE_F_NUMBER"
    for member in report["members"]:
        assert member["model_kind"] == ("SURFACE_SEQUENCE" if member["member_id"] == "M3" else "SURFACE_SET")
    first = paraxial_analysis(project, {"components": ["M1", "M2", "M3", "M4"], "wavelength_nm": 550.0}, catalog=None)
    assert abs(first["system"]["efl_mm"]) == pytest.approx(500.0, rel=1e-3)


# --------------------------------------------------------------------------------------------------- one section, three formats

#: A parabola of 100 mm focal length used 60 mm above its axis.
OFF_AXIS_PARABOLA = {
    ".seq": "RDM Y; DIM M; EPD 10; WL 550; XAN 0; YAN 0; SO 0 INF; S 0 50; S -200 -100 REFL; STO; CON; K -1; {0}; SI 0 0",
    ".len": 'LEN NEW "oap" 100 3; EBR 5; TH 1e20; NXT; TH 50; NXT; AST; RFL; RD -200; TH -100; CC -1; AP 100; {0}; NXT; WV 0.55; END 3',
    ".zmx": "MODE SEQ\nUNIT MM\nENPD 10\nFTYP 0 0 1 1\nXFLN 0\nYFLN 0\nWAVM 1 0.55 1\nSURF 0\nDISZ INFINITY\nSURF 1\nTYPE STANDARD\nCURV 0\nDISZ 50\n"
            "DIAM 80 0\nSURF 2\nSTOP\nTYPE STANDARD\nCURV -0.005\nCONI -1\nDISZ -100\nGLAS MIRROR\nDIAM 80 0\n{0}\nSURF 3\nTYPE STANDARD\n"
            "CURV 0\nDISZ 0\nDIAM 0 0\n",
}
_LEN_BOX = "APN 1; AY1 A {}; AY2 A {}; AX1 A {}; AX2 A {}; ATP A {}; AAC A 4"
RECTANGLE = {".seq": "REX 12; REY 8; ADX 5; ADY 60", ".len": _LEN_BOX.format(52, 68, -7, 17, 2), ".zmx": "SQAP 12 8 0\nOBDC 5 60"}
CIRCLE = {".seq": "CIR 9; ADX 5; ADY 60", ".len": _LEN_BOX.format(51, 69, -4, 14, 1), ".zmx": "CLAP 0 9 0\nOBDC 5 60"}
READ = {".seq": read_seq, ".len": read_len, ".zmx": read_zmx}


@pytest.mark.parametrize("suffix", [".seq", ".len", ".zmx"])
def test_an_off_axis_parabola_focuses_the_light_its_section_takes(tmp_path, suffix):
    for aperture, half, radius in ((RECTANGLE, (12, 8), None), (CIRCLE, None, 9)):
        text = OFF_AXIS_PARABOLA[suffix].format(aperture[suffix])
        surface = READ[suffix](text).surfaces[-1]
        assert surface.aperture_center_mm == (5, 60) and surface.clear_half_widths_mm == half
        assert radius is None or surface.clear_semi_diameter_mm == radius
        project, _ = opened(tmp_path, text, suffix)
        (face,) = next(m for m in project.optical_models if m.model_id == "prescription-M1").model.surfaces
        pose = next(c for c in project.components if c.instance_id == "M1").nominal_pose  # (the mirror may be turned half about Y)
        centre = pose.position_mm + matrix_of(pose.quaternion_wxyz) @ [float(v) for v in (*face.aperture_center_mm, 0)]
        np.testing.assert_allclose(centre, (5.0, 60.0, 50.0), atol=1e-12)
        (source,) = [c for c in project.components if c.optical_role == "source"]
        assert source.nominal_pose.position_mm[:2] == pytest.approx((5.0, 60.0), abs=1e-9)
        (image,) = run_optical_project(project, catalog=None).result.observations
        (arrival,) = [a for a in image.arrivals if a.lineage]
        assert arrival.uv_mm == pytest.approx((0.0, 0.0), abs=1e-9)  # the focus of the parent parabola


def test_light_beside_a_section_passes_it(tmp_path):
    """The rays 60 mm above the axis meet the section; the axial rays pass below it to a detector behind the parent's vertex."""

    text = OFF_AXIS_PARABOLA[".seq"].format(RECTANGLE[".seq"])
    project, _ = opened(tmp_path, text, ".seq")
    (source,) = [c for c in project.components if c.optical_role == "source"]
    beside = source.model_copy(update={"nominal_pose": source.nominal_pose.model_copy(update={"position_mm": (5.0, 45.0, source.nominal_pose.position_mm[2])})})
    behind = project.observations[0].model_copy(update={"pose": project.observations[0].pose.model_copy(update={"position_mm": (0.0, 0.0, 80.0)}), "aperture": None})
    moved = project.model_copy(update={"components": tuple(beside if c is source else c for c in project.components), "observations": (behind,)})
    (image,) = run_optical_project(moved, catalog=None).result.observations
    (arrival,) = image.arrivals
    assert arrival.lineage == () and abs(arrival.uv_mm[1]) == pytest.approx(45.0)


def test_a_decentred_stop_in_air_passes_the_light_at_its_opening(tmp_path):
    """A rectangular opening beside the axis, 40 mm ahead of a parabola's section on the same side."""

    text = ("RDM Y; DIM M; EPD 8; WL 550; XAN 0 0; YAN 0 2; SO 0 INF; S 0 40; STO; REX 6; REY 4; ADY 60;"
            " S -200 -100 REFL; CON; K -1; REX 15; REY 15; ADY 60; SI 0 0")
    project, report = opened(tmp_path, text, ".seq")
    stop = next(m for m in project.optical_models if m.model_id == "prescription-STOP").model
    assert [Decimal(v) for v in stop.opening_half_widths_mm] == [6, 4] and [Decimal(v) for v in stop.edge_half_widths_mm] == [Decimal("6.12"), Decimal("4.08")]
    assert next(c for c in project.components if c.instance_id == "STOP").nominal_pose.position_mm == pytest.approx((0.0, 60.0, 0.0))
    rx = read_seq(text)
    (image,) = run_optical_project(project, catalog=None).result.observations
    found = {a.beam.source_id: a for a in image.arrivals if a.lineage and a.lineage[-1] == "M1/S1:reflect"}
    for name, source in ((c.instance_id, c) for c in project.components if c.optical_role == "source"):
        pose = source.nominal_pose
        towards = matrix_of(pose.quaternion_wxyz)[:, 2]
        at_stop = np.array(pose.position_mm) - pose.position_mm[2] / towards[2] * towards
        np.testing.assert_allclose(at_stop, (0.0, 60.0, 0.0), atol=1e-9)
        _, (x, y) = rows_trace(rx, pose.position_mm, towards)
        assert found[name].uv_mm == pytest.approx((x, -y), abs=1e-8)
    assert "STOP_PLATE_SIZED" in codes(report)


def test_a_finite_object_point_is_aimed_at_the_section(tmp_path):
    """The object points stay where the file puts them; the probes turn towards the section's centre."""

    text = ("RDM Y; DIM M; EPD 10; WL 550; XOB 0 0; YOB 0 1; SO 0 100; S -200 -150 REFL; STO; CON; K -1; CIR 9; ADY 60; SI 0 0")
    project, _ = opened(tmp_path, text, ".seq")
    rx = read_seq(text)
    for source in [c for c in project.components if c.optical_role == "source"]:
        pose = source.nominal_pose
        (met,), _ = rows_trace(rx, pose.position_mm, matrix_of(pose.quaternion_wxyz)[:, 2])
        np.testing.assert_allclose(met, (0.0, 60.0), atol=1e-8)
    assert [c.nominal_pose.position_mm[1] for c in project.components if c.optical_role == "source"] == [0.0, 1.0]


# --------------------------------------------------------------------------------------------------- limits and refusals

_LENS = "PRV; PWL 500 600; 'G' 1.5 1.5; END; RDM Y; DIM M; EPD 5; WL 550; SO 0 INF; S 50 4 G; STO; {0}; S -50 40; CIR 9; SI 0 0"
_ONE = "RDM Y; DIM M; EPD 5; WL 550; SO 0 INF; S {0}; {1}; SI 0 0"


@pytest.mark.parametrize(("text", "code"), [
    (_LENS.format("REX 4; REY 5"), E.UNSUPPORTED_FEATURE),
    (_LENS.format("CIR 9; ADY 1"), E.UNSUPPORTED_FEATURE),
    (_ONE.format("-200 -50 REFL", "REX 4"), E.ROW_INVALID),
    (_ONE.format("-200 -50 REFL", "REX 4; REY 5; CIR 6"), E.ROW_INVALID),
    (_ONE.format("-200 -50 REFL", "REX 4; REY -5"), E.VALUE_INVALID),
    (_ONE.format("0 50", "ADY 3"), E.FIELD_MISSING),
    (_ONE.format("10 50", "REX 4; REY 5"), E.UNSUPPORTED_FEATURE),
])
def test_a_seq_aperture_that_is_not_read_is_refused(text, code):
    with pytest.raises(PrescriptionImportError) as error:
        read_seq(text)
    assert error.value.problems[0].code == code


@pytest.mark.parametrize(("special", "code"), [
    (_LEN_BOX.format(52, 68, -7, 16, 1), E.UNSUPPORTED_FEATURE),  # an ellipse
    (_LEN_BOX.format(52, 68, -7, 17, 2).replace("AAC A 4", "AAC A 2"), E.UNSUPPORTED_FEATURE),  # an obstruction
    (_LEN_BOX.format(68, 52, -7, 17, 2), E.VALUE_INVALID),
    (_LEN_BOX.format(52, 68, -7, 17, 2).replace("APN 1", "APN 2"), E.UNSUPPORTED_FEATURE),
])
def test_a_len_special_aperture_that_is_not_read_is_refused(special, code):
    with pytest.raises(PrescriptionImportError) as error:
        read_len(OFF_AXIS_PARABOLA[".len"].format(special))
    assert error.value.problems[0].code == code


def test_a_checked_len_aperture_may_not_cut_the_special_one():
    text = OFF_AXIS_PARABOLA[".len"].format(RECTANGLE[".len"])
    read_len(text.replace("AP 100", "AP CHK 100"))
    with pytest.raises(PrescriptionImportError, match="cuts the special aperture"):
        read_len(text.replace("AP 100", "AP CHK 65"))


def test_zmx_apertures_that_are_not_read(tmp_path):
    base = OFF_AXIS_PARABOLA[".zmx"]
    assert read_zmx(base.format("CLAP 0 9 0\nOBDC 0 0")).surfaces[-1].aperture_center_mm is None
    for records, words in (("SQOB 3 3 0", "obscuration"), ("OBDC 0 5", "does not state"), ("SQAP 4 5 0\nCLAP 0 9 0", "second aperture"),
                           ("SQAP 4 0 0", "positive half widths")):
        with pytest.raises(PrescriptionImportError, match=words):
            read_zmx(base.format(records))
    with pytest.raises(PrescriptionImportError, match="object or image"):
        read_zmx(base.format("CLAP 0 9 0") + "CLAP 0 3 0\nOBDC 0 1\n")
    lens = base.replace("GLAS MIRROR", "GLAS ___BLANK 1 0 1.5 60").replace("DISZ -100", "DISZ 3")
    rx = read_zmx(lens.format("SQAP 4 5 0"))
    assert not rx.surfaces[-1].is_section and "APERTURE_SHAPE_NOT_MODELLED" in {w.code for w in rx.warnings}
    with pytest.raises(PrescriptionImportError, match="lens face"):
        read_zmx(lens.format("CLAP 0 9 0\nOBDC 0 1"))
