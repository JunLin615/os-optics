"""Rectangular and decentred clear apertures on lens faces: the glass keeps its round body, and light passes only through the part
of each face the file states.

Reference. ``snell_trace`` is a sequential trace of the rows written here with numpy (a plane stop and two spheres, Snell's law
in vector form): it says where a ray meets each face, whether that point is inside the face's stated aperture, and where the
ray lands on the image plane. The native trace of the imported Project is compared with it ray by ray.
"""

from __future__ import annotations

import math
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from os_optics.local import load_public_catalog, trace_system_pupil
from os_optics.prescription import PrescriptionErrorCode as E
from os_optics.prescription import PrescriptionImportError, read_prescription_project
from os_optics.prescription.csv_table import read_csv_surface_table
from os_optics.prescription.len_reader import read_len
from os_optics.prescription.seq import read_seq
from os_optics.prescription.zmx import read_zmx

CATALOG = load_public_catalog((Path(__file__).parent / "fixtures" / "len" / "catalog.json").read_bytes())

# A singlet behind a round stop: its front face passes light through a circle of radius 3 mm centred 2 mm above the vertex,
# its back face through a rectangle of 5 by 2 mm half widths about the vertex. Index 1.5 relative to air.
SEQ = ("PRV; PWL 500 600; 'G' 1.5 1.5; END; RDM Y; DIM M; EPD 10; WL 550; XAN 0; YAN 0; SO 0 INF; S 0 10; STO; CIR 5;"
       " S 50 4 G; CIR 3; ADY 2; S -50 40; REX 5; REY 2; SI 0 0")
ZMX = "\n".join([
    "MODE SEQ", "UNIT MM", "ENPD 10", "FTYP 0 0 1 1", "XFLN 0", "YFLN 0", "WAVM 1 0.55 1", "SURF 0", "DISZ INFINITY",
    "SURF 1", "STOP", "TYPE STANDARD", "CURV 0", "DISZ 10", "DIAM 5 0", "CLAP 0 5 0",
    "SURF 2", "TYPE STANDARD", "CURV 0.02", "DISZ 4", "GLAS ___BLANK 1 0 1.5 60", "DIAM 5 0", "{front}",
    "SURF 3", "TYPE STANDARD", "CURV -0.02", "DISZ 40", "DIAM 6 0", "SQAP 5 2 0",
    "SURF 4", "TYPE STANDARD", "CURV 0", "DISZ 0", "DIAM 0 0", ""])
FRONT = "CLAP 0 3 0\nOBDC 0 2"
_LEN_BOX = "APN 1; AY1 A {}; AY2 A {}; AX1 A {}; AX2 A {}; ATP A {}; AAC A 4"
LEN = ('LEN NEW "lens" 100 4; EBR 5; TH 1e20; NXT; AST; AP CHK 5; TH 10; NXT; RD 50; TH 4; GLA SK4; AP {}; '
       + _LEN_BOX.format(-1, 5, -3, 3, 1) + "; NXT; RD -50; TH 40; AP 6; " + _LEN_BOX.format(-2, 2, -5, 5, 2) + "; NXT; WV 0.55; END 4")
CSV = """#! format = csv-surface-table/1
#! units = mm
#! wavelength_min_nm = 500
#! wavelength_max_nm = 600
[surfaces]
surface,radius,thickness,material,semi_diameter,mech_semi_diameter,stop,half_width_x,half_width_y,aperture_decenter_x,aperture_decenter_y
OBJ,inf,inf,,,,,,,,
STO,inf,10,,5,,yes,,,,
1,50,4,G,3,{mechanical},,,,,2
2,-50,40,,,,,5,2,,
IMA,,,,,,,,,,

[materials]
name,kind,index,index_reference,min_nm,max_nm
G,CONSTANT_INDEX,1.5,AIR,400,700
"""
TEXT = {".seq": SEQ, ".zmx": ZMX.format(front=FRONT), ".len": LEN.format(5), ".csv": CSV.format(mechanical="")}
READ = {".seq": read_seq, ".zmx": read_zmx, ".len": read_len, ".csv": read_csv_surface_table}
#: The front face's circle (centre, radius) and the back face's rectangle (half widths), mm.
CIRCLE, RADIUS, HALF = (0.0, 2.0), 3.0, (5.0, 2.0)
VERTICES, CURVATURES, IMAGE_Z, INDEX = (10.0, 14.0), (1 / 50, -1 / 50), 54.0, 1.5


def opened(tmp_path, text, suffix):
    path = tmp_path / f"lens{suffix}"
    path.write_text(text, encoding="utf-8")
    report: dict = {}
    return read_prescription_project(path, catalog=CATALOG if suffix == ".len" else None, report=report), report


def snell_trace(origin, direction, ratio=INDEX):
    """``(face index where the ray is stopped, None)`` or ``(None, (x, y) on the image plane)``; also the least distance of its
    points on the two faces from their aperture boundaries (mm). ``ratio``: the glass's index over that of the air."""

    p, d = np.array(origin, float), np.array(direction, float) / np.linalg.norm(direction)
    n_before, margins = 1.0, []
    for face, (z, c) in enumerate(zip(VERTICES, CURVATURES)):
        # the sphere x^2 + y^2 + (z - z0)^2 - 2 R (z - z0) = 0, its vertex at z0, the root nearest the vertex
        q = p - (0.0, 0.0, z)
        a, b, k = c * (d @ d), 2 * (c * (q @ d) - d[2]), c * (q @ q) - 2 * q[2]
        t = (-b - math.copysign(math.sqrt(b * b - 4 * a * k), b)) / (2 * a)
        t = k / (a * t) if abs(k / (a * t)) < abs(t) else t
        p = p + t * d
        x, y = p[0], p[1]
        if face == 0:
            margin = RADIUS - math.hypot(x - CIRCLE[0], y - CIRCLE[1])
        else:
            margin = min(HALF[0] - abs(x), HALF[1] - abs(y))
        margins.append(abs(margin))
        if margin < 0:
            return face, None, min(margins)
        normal = np.array([-c * x, -c * y, 1.0 - c * (p[2] - z)])
        normal /= np.linalg.norm(normal)
        n_after = ratio if face == 0 else 1.0
        mu, cosine = n_before / n_after, normal @ d
        d = mu * d + (math.sqrt(1.0 - mu * mu * (1.0 - cosine * cosine)) - mu * cosine) * normal
        n_before = n_after
    p = p + (IMAGE_Z - p[2]) / d[2] * d
    return None, (p[0], p[1]), min(margins)


@pytest.mark.parametrize("suffix", [".seq", ".zmx", ".len", ".csv"])
def test_each_format_reads_the_apertures_of_both_lens_faces(tmp_path, suffix):
    front, back = READ[suffix](TEXT[suffix]).surfaces[1:3]
    assert front.aperture_center_mm == (0, 2) and front.clear_semi_diameter_mm == 3 and front.clear_half_widths_mm is None
    assert back.clear_half_widths_mm == (5, 2) and back.aperture_center_mm is None
    assert front.clear_reach_mm == 5 and back.clear_reach_mm == Decimal("5.385165")  # (sqrt(29) rounded up to a micrometre)
    project, report = opened(tmp_path, TEXT[suffix], suffix)
    lens = next(m for m in project.optical_models if m.model_id == "prescription-L1").model
    s1, s2 = lens.surfaces
    assert (s1.clear_radius_mm, s1.aperture_center_mm, s1.clear_half_widths_mm) == ("3", ("0", "2"), None)
    assert (s2.clear_radius_mm, s2.aperture_center_mm, s2.clear_half_widths_mm) == (None, None, ("5", "2"))
    # The glass is one round body about the axis, out to the farthest corner of the rectangle (or the face the file gives).
    assert lens.edge_radius_mm == ("6" if suffix == ".len" else "5.385165")
    (member,) = [m for m in report["members"] if m["member_id"] == "L1"]
    assert member["model_kind"] == "SURFACE_SEQUENCE"


@pytest.mark.parametrize("suffix", [".seq", ".zmx"])
def test_the_native_trace_passes_the_light_the_apertures_pass_and_no_other(tmp_path, suffix):
    """A ``.seq`` private glass states its index relative to air, a ``.zmx`` model glass an absolute one."""

    project, report = opened(tmp_path, TEXT[suffix], suffix)
    # The declared pupil is a circle on the axis that the faces cut by design: stated, not refused.
    assert "APERTURE_NOT_SAMPLED" in {w["code"] for w in report["warnings"]}
    (source,) = [c for c in project.components if c.optical_role == "source"]
    steps = np.linspace(-0.98, 0.98, 25)
    pupil = [(u, v) for u in steps for v in steps if u * u + v * v <= 0.98 ** 2]
    traced = trace_system_pupil(project, source_id=source.instance_id, pupil_coordinates=pupil)
    outcomes = {"L1/S1": 0, "L1/S2": 0, "image": 0}
    air = next(c for ray in traced["rays"] for c in ray["observations"])["refractive_index"]
    for ray in traced["rays"]:
        stopped, landing, margin = snell_trace(ray["origin_mm"], ray["direction"], INDEX if suffix == ".seq" else INDEX / air)
        if margin < 1e-6:
            continue  # (on an aperture's boundary either outcome is right)
        (path,) = ray["paths"]
        if stopped is None:
            (crossing,) = ray["observations"]
            assert path["lineage"] == ["STOP/stop:aperture_stop", "L1/S1:refract", "L1/S2:refract", "observation/image:observe"]
            assert (crossing["u_mm"], crossing["v_mm"]) == pytest.approx(landing, abs=1e-9)
            outcomes["image"] += 1
        else:
            assert path["termination"] == "CLIPPED" and path["termination_surface_id"] == f"L1/S{stopped + 1}"
            assert not ray["observations"]
            outcomes[path["termination_surface_id"]] += 1
    assert min(outcomes.values()) > 20, outcomes  # each face stops light, and light passes both


def test_a_rectangle_about_the_vertex_keeps_the_light_on_the_axis_and_a_decentred_circle_does_not():
    assert read_seq(SEQ).leaves_axis
    centred = read_seq(SEQ.replace("CIR 3; ADY 2", "CIR 4"))
    assert centred.surfaces[2].is_section and not centred.leaves_axis


def test_a_lens_face_must_reach_the_edge_of_its_aperture(tmp_path):
    # the decentred circle reaches 5 mm from the vertex
    with pytest.raises(PrescriptionImportError) as error:
        opened(tmp_path, CSV.format(mechanical="4.5"), ".csv")
    assert error.value.problems[0].code == E.EDGE_INVALID and "does not reach the edge of the clear aperture" in error.value.problems[0].message
    with pytest.raises(PrescriptionImportError) as error:
        read_len(LEN.format(4.5))
    assert error.value.problems[0].code == E.EDGE_INVALID
    with pytest.raises(PrescriptionImportError) as error:
        read_seq(SEQ.replace("CIR 3; ADY 2", "CIR 3; ADY 2; CIR EDG 4.5"))
    assert error.value.problems[0].code == E.EDGE_INVALID
    project, _ = opened(tmp_path, CSV.format(mechanical="5.5"), ".csv")
    lens = next(m for m in project.optical_models if m.model_id == "prescription-L1").model
    assert lens.edge_radius_mm == "5.5"


def test_a_section_on_a_plane_in_air_that_is_no_stop_is_refused(tmp_path):
    text = CSV.format(mechanical="").replace("STO,inf,10,,5,,yes,,,,", "STO,inf,5,,5,,yes,,,,\nREF,inf,5,,2,,,,,,1")
    with pytest.raises(PrescriptionImportError) as error:
        opened(tmp_path, text, ".csv")
    assert error.value.problems[0].code == E.UNSUPPORTED_FEATURE and "neither" in error.value.problems[0].message


def test_the_halves_of_a_cemented_interface_state_one_aperture(tmp_path):
    """A file may write a cemented doublet as two elements with no air between them: the two rows are one face."""

    back = "SURF 3\nTYPE STANDARD\nCURV -0.02\nDISZ 40\nDIAM 6 0\nSQAP 5 2 0"
    split = ("SURF 3\nTYPE STANDARD\nCURV -0.02\nDISZ 0\nDIAM 6 0\nSQAP 5 2 0\nSURF 4\nTYPE STANDARD\nCURV -0.02\nDISZ 3\n"
             "GLAS ___BLANK 1 0 1.7 30\nDIAM 6 0\n{}\nSURF 5\nTYPE STANDARD\nCURV -0.01\nDISZ 37\nDIAM 6 0")
    text = TEXT[".zmx"].replace("SURF 4\nTYPE STANDARD\nCURV 0\nDISZ 0", "SURF 6\nTYPE STANDARD\nCURV 0\nDISZ 0")
    assert back in text
    project, report = opened(tmp_path, text.replace(back, split.format("SQAP 5 2 0")), ".zmx")
    lens = next(m for m in project.optical_models if m.model_id == "prescription-L1").model
    assert len(lens.surfaces) == 3 and lens.surfaces[1].clear_half_widths_mm == ("5", "2")
    with pytest.raises(PrescriptionImportError) as error:
        opened(tmp_path, text.replace(back, split.format("SQAP 5 3 0")), ".zmx")
    assert error.value.problems[0].code == E.UNSUPPORTED_FEATURE and "cemented" in error.value.problems[0].message


@pytest.mark.parametrize("suffix", [".len", ".csv"])
def test_ellipse_on_the_entrance_face_clips_corners(tmp_path, suffix):
    if suffix == ".len":
        text = LEN.format(6).replace(_LEN_BOX.format(-1, 5, -3, 3, 1), _LEN_BOX.format(-2, 2, -4, 4, 1))
    else:
        text = CSV.format(mechanical="").replace("aperture_decenter_y", "aperture_decenter_y,elliptical")
        text = text.replace("1,50,4,G,3,,,,,,2", "1,50,4,G,,,,4,2,,,yes")
    project, report = opened(tmp_path, text, suffix)
    face = next(m for m in project.optical_models if m.model_id == "prescription-L1").model.surfaces[0]
    assert face.clear_shape.kind == "ELLIPSE"
    assert face.clear_half_widths_mm == ("4", "2")
    if suffix == ".len":
        rays = trace_system_pupil(project, source_id="SRC1", pupil_coordinates=[(0.6, 0), (0.6, 0.32)])["rays"]
        assert rays[0]["observations"]
        assert rays[1]["paths"][0]["termination_surface_id"] == "L1/S1"
