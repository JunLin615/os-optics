"""Independent signed phase and first-order checks for the two text readers (issue #317)."""

import math
from pathlib import Path

import pytest

from os_optics.local import load_public_catalog, paraxial_analysis
from os_optics.prescription import PrescriptionImportError, read_prescription_project
from os_optics.prescription.len_reader import read_len
from os_optics.prescription.seq import read_seq

FIXTURES = Path(__file__).parent / "fixtures"
CODE_V = "DIF DOE; HOR 1.0; HWL 587.5618; HCT R; HCO C1 -0.001807322521767816"
OSLO = "DOE DFR 2; DOR 1; DWV 10.0; DF1 -0.000022143"
GERMANIUM = f"""LEN NEW "Quadratic back face"
TH 1e20; EBR 5; WV 10
NXT; GLA GERMA; RD 72.56052; TH 8; AP CHK 38
NXT; AIR; RD 97.0608; AP CHK 38; TH 73
{OSLO}
NXT; AIR; END 3"""


@pytest.mark.parametrize(("order", "bfl"), [(1, 12.94604), (-1, 14.76934)])
def test_hybrid_asphere_signed_power(tmp_path, order, bfl):
    # Restore just the 65-988 phase on the published control. Move the detector away from focus.
    control = (FIXTURES / "seq/asphere.seq").read_text()
    path = tmp_path / "hybrid.seq"
    commands = CODE_V.replace("HOR 1.0", f"HOR {order}.0")
    path.write_text(control.replace("  STO", f"  STO; {commands}").replace("12.94603127272", "11"))
    project = read_prescription_project(path)
    phase = project.optical_models[0].model.surfaces[0].diffractive
    assert phase.relief is None and not phase.ideal_efficiency
    assert phase.order == order
    assert float(phase.coefficients_rad[0]) / float(phase.normalization_radius_mm)**2 == pytest.approx(-19.326890)
    lens = next(c.instance_id for c in project.components if c.optical_role == "lens")
    system = paraxial_analysis(project, {"components": [lens], "wavelength_nm": 587.721865})["system"]
    # The E48 table interpolates near the printed relative index of 1.53116.
    assert system["bfl_mm"] == pytest.approx(bfl, abs=0.0001)


def test_numbered_seq_terms_target_the_named_face():
    # Princeton four-term polynomial on a test substrate, declared after the second face.
    rx = read_seq("""RDM; DIM M; WL 550; EPD 1
SO 0 INF
S 0 1 N-BK7; CIR 2; STO
S 0 10; CIR 2
DIF S1 DOE; HCT S1 R; HOR S1 1; HWL S1 550
HCO S1 C4 -2.9858246e-08; HCO S1 C2 -1.117787e-05
HCO S1 C1 -0.00043498578; HCO S1 C3 1.1238401e-06
SI 0 0; GO""")
    phase = rx.surfaces[0].diffractive
    assert rx.surfaces[1].diffractive is None and phase.location.surface == "1"
    path_terms = [-0.00043498578, -1.117787e-05, 1.1238401e-06, -2.9858246e-08]
    assert [float(a) for a in phase.coefficients_rad] == pytest.approx([math.tau * c / 0.00055 for c in path_terms])


@pytest.mark.parametrize(("order", "efl"), [(1, 76.643439), (-1, 77.12369)])
def test_germanium_zone_radius_and_equivalent_power(order, efl):
    front, back = read_len(GERMANIUM.replace("DOR 1", f"DOR {order}")).surfaces
    phase = back.diffractive
    a = float(phase.coefficients_rad[0]) / float(phase.normalization_radius_mm)**2
    assert a * 10**2 == pytest.approx(-1.391286)
    assert math.sqrt(math.tau / abs(a)) == pytest.approx(21.251117)
    # Propagate height and reduced angle at the printed 10 µm index, independent of detector position.
    n = 4.003227
    p1 = (n - 1) / float(front.radius_mm)
    p2 = (1 - n) / float(back.radius_mm) - phase.order * a * 0.01 / math.pi
    height = 1 - float(front.thickness_mm) * p1 / n
    assert 1 / (p1 + height * p2) == pytest.approx(efl, abs=1e-5)


def test_oslo_project_retains_phase_without_assuming_efficiency(tmp_path):
    path = tmp_path / "back.len"
    path.write_text(GERMANIUM.replace("GERMA", "SK4").replace("; WV 10", "; WV 0.58756")
                    .replace(OSLO, "DOE DFR 2; DOR 1; DWV 0.58756; DF1 -0.001041"))
    catalog = load_public_catalog((FIXTURES / "len/catalog.json").read_bytes())
    project = read_prescription_project(path, catalog=catalog)
    phase = project.optical_models[0].model.surfaces[-1].diffractive
    assert phase.relief is None and not phase.ideal_efficiency
    assert float(phase.coefficients_rad[0]) == pytest.approx(-math.tau * 0.001041 / 0.00058756)


@pytest.mark.parametrize("commands", [
    "HCT R", "DIF HOE", CODE_V.replace("HCT R", "HCT X"), CODE_V.replace("C1", "C2"),
    CODE_V.replace("1.0", "1.5"), CODE_V.replace("587.5618", "0"), CODE_V + "; HCO C1 1",
    CODE_V + "; HCC C1 100", CODE_V + "; HCO C5 1", CODE_V.replace("DIF DOE", "DIF S4 DOE"),
])
def test_seq_located_refusals(commands):
    with pytest.raises(PrescriptionImportError) as error:
        read_seq(f"SO 0 INF\nS 0 1 N-BK7; CIR 2\n{commands}\nS 0 10; CIR 2\nSI 0 0")
    assert error.value.problems[0].location.row == 3


@pytest.mark.parametrize("commands", [
    "DF1 1", "DOE USER", OSLO.replace("DFR 2", "DFR 1"), OSLO + "; DF2 1",
    OSLO.replace("DWV 10.0;", ""), OSLO.replace("10.0", "-1"), OSLO.replace("DOR 1", "DOR 101"), OSLO + "; DF1 0",
])
def test_len_located_refusals(commands):
    with pytest.raises(PrescriptionImportError) as error:
        read_len(GERMANIUM.replace(OSLO, commands))
    assert error.value.problems[0].location.row == 5


@pytest.mark.parametrize("medium", ["AIR", "REFL"])
def test_phase_requires_a_refracting_face(medium):
    with pytest.raises(PrescriptionImportError, match="refracting face"):
        read_seq(f"SO 0 INF\nS 0 1 {medium}; CIR 2\n{CODE_V}\nSI 0 0")
    with pytest.raises(PrescriptionImportError, match="refracting face"):
        read_len(GERMANIUM.replace("GLA GERMA", "AIR").replace("AIR; RD", f"{medium if medium == 'AIR' else 'RFL'}; RD"))


def test_refuse_unverified_lens_units():
    with pytest.raises(PrescriptionImportError, match="millimetre lens units"):
        read_seq(f"DIM I; SO 0 INF\nS 0 1 N-BK7; CIR 2\n{CODE_V}\nSI 0 0")
    with pytest.raises(PrescriptionImportError, match="millimetre lens units"):
        read_len(GERMANIUM.replace("TH 1e20", "UNI 10; TH 1e20"))
