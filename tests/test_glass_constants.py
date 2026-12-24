"""``n_d`` and ``V_d`` in material discovery: each law family against its formula, the conventions, and the range filters."""

from __future__ import annotations

import json
import math

import pytest

import material_catalog36 as M
from os_optics._vendor.shared_contracts.design_catalog import PublicMaterialV1
from os_optics.catalog_materials import material_summary
from os_optics.cli import main
from os_optics.optics.materials.physics import visible_constants

D, F, C = 0.5875618, 0.4861327, 0.6562725
BK7_B, BK7_C = ([float(v) for v in row] for row in M.BK7)


def constants(index):
    """``n_d`` and ``V_d`` of an index function of the wavelength in um."""

    return index(D), (index(D) - 1.0) / (index(F) - index(C))


def bk7(um):
    return math.sqrt(1.0 + sum(b * um * um / (um * um - c) for b, c in zip(BK7_B, BK7_C, strict=True)))


def reference(wavelength="AIR", index="RELATIVE_TO_AIR"):
    out = {"wavelength": wavelength, "index": index, "source_band_nm": ["365", "1014"], "stated_by": "SOURCE_TEXT"}
    return out | ({"reference_air": {"model": "EDLEN_1953_OPTICSTUDIO", "temperature_c": "20", "pressure_pa": "101325"}} if "AIR" in wavelength + index else {})


def material(dispersion, **more):
    return PublicMaterialV1.model_validate({
        "material_id": "GLASS", "display_name": "Glass", "dispersion": dispersion, "valid_band_nm": {"min_nm": "370", "max_nm": "1000", "status": "SPECIFIED"},
        "status": "SPECIFIED", "basis": "Test law.", "identity": M.identity("TESTMAKER", "GLASS", "Test 2026"), **more})


POWER = ([2.2718929, -0.010108077, 0.010592509, 0.00020816965, -7.6472538e-06, 4.9240991e-07], [0, 2, -2, -4, -6, -8])
HERZBERGER = [1.5, 0.004, 0.0001, -0.003, 0.0, 0.0]


def herzberger(um):
    big = 1.0 / (um * um - 0.028)
    a, b, c, d, e, f = HERZBERGER
    return a + b * big + c * big**2 + d * um**2 + e * um**4 + f * um**6


def warm(um):
    """Two terms whose strength and pole move with the temperature, at 293.15 K."""

    t = 293.15
    return math.sqrt(1.0 + (1.1 + 1e-5 * t) * um**2 / (um**2 - (0.09 + 1e-5 * t) ** 2) + 0.9 * um**2 / (um**2 - 81.0))


def text(values):
    return [f"{v:.13f}".rstrip("0").rstrip(".") for v in values]


FAMILIES = {
    "SELLMEIER": (M.sellmeier(M.BK7), bk7),
    "POWER_SERIES": ({"kind": "POWER_SERIES", "coefficients": text(POWER[0]), "exponents": POWER[1]},
                     lambda um: math.sqrt(sum(a * um**e for a, e in zip(*POWER, strict=True)))),
    "HERZBERGER": ({"kind": "HERZBERGER", "coefficients": text(HERZBERGER)}, herzberger),
    "TEMPERATURE_SELLMEIER": ({"kind": "TEMPERATURE_SELLMEIER", "s_coefficients": [["1.1", "0.00001"], ["0.9"]],
                               "pole_coefficients_um": [["0.09", "0.00001"], ["9"]], "temperature_k_range": ["100", "350"],
                               "reference_temperature_k": "293"}, warm),
}


@pytest.mark.parametrize("family", FAMILIES)
def test_each_law_gives_the_constants_of_its_formula(family):
    dispersion, index = FAMILIES[family]
    n_d, v_d = constants(index)
    found = visible_constants(material(dispersion, index_reference=reference()))
    assert (found.n_d, found.v_d) == (pytest.approx(n_d, rel=1e-12), pytest.approx(v_d, rel=1e-9))
    assert (found.index, found.reason) == ("RELATIVE_TO_AIR", None)


def test_a_table_gives_them_within_its_interpolation_error():
    nodes = [370.0 + 10.0 * k for k in range(64)]
    dispersion = {"kind": "TABULATED", "wavelength_nm": [f"{nm:g}" for nm in nodes], "refractive_index": [f"{bk7(nm / 1000):.10f}" for nm in nodes],
                  "max_interpolation_error": "0.000005"}
    glass = material(dispersion)
    n_d, v_d = constants(bk7)
    found = visible_constants(glass)
    assert found.n_d == pytest.approx(n_d, abs=5e-6)
    assert found.v_d == pytest.approx(v_d, rel=2 * 5e-6 / (bk7(F) - bk7(C)) + 1e-5)
    assert material_summary(glass)["dispersion"]["max_interpolation_error"] == "0.000005"
    measured = next(m for m in M.catalog().materials if m.material_id == "TESTIR")
    assert material_summary(measured)["dispersion"]["max_interpolation_error"] is None


def test_known_glasses_have_their_catalogue_values():
    """The Sellmeier coefficients of these two are the makers' own; the numbers are from the SCHOTT data sheets."""

    found = {m.material_id: material_summary(m) for m in M.catalog().materials}
    assert (round(found["N-BK7"]["n_d"], 5), round(found["N-BK7"]["v_d"], 2)) == (1.51680, 64.17)
    assert (round(found["F2"]["n_d"], 5), round(found["F2"]["v_d"], 2)) == (1.62004, 36.37)


def test_the_index_is_relative_to_air_whatever_the_source_states():
    """One glass written on vacuum wavelengths with absolute indices, and on air wavelengths relative to air."""

    n_air = 1.00027  # (visible air at 20 C and 1 atm, to 1e-5)
    absolute = visible_constants(material(M.sellmeier(M.BK7), index_reference=reference("VACUUM", "ABSOLUTE")))
    assert absolute.index == "RELATIVE_TO_AIR"
    assert absolute.n_d == pytest.approx(bk7(D * n_air) / n_air, abs=1.5e-5)
    assert absolute.n_d < bk7(D) - 3e-4
    unstated = material_summary(material(M.sellmeier(M.BK7)))
    assert unstated["n_d"] == pytest.approx(bk7(D), abs=1e-6) and "does not state" in unstated["n_d_note"]
    assert material_summary(material(M.sellmeier(M.BK7), index_reference=reference()))["n_d_note"] is None


def test_thermo_data_leave_the_law_at_its_own_temperature():
    thermo = {"kind": "SCHOTT_DN_DT", "d0": "0.00001", "d1": "0", "d2": "0", "e0": "0", "e1": "0", "lambda_tk_um": "0.17",
              "reference_temperature_c": "25", "valid_temperature_c": ["22", "80"], "basis": "Test TD line."}
    found = visible_constants(material(M.sellmeier(M.BK7), index_reference=reference(), thermo_optic=thermo))
    assert found.temperature_c == 25.0 and found.n_d == pytest.approx(bk7(D), rel=1e-12)


def test_a_band_that_misses_a_line_gives_neither_number():
    from_490 = material(M.sellmeier(M.BK7), valid_band_nm={"min_nm": "490", "max_nm": "1000", "status": "SPECIFIED"})
    row = material_summary(from_490)
    assert (row["n_d"], row["v_d"]) == (None, None)
    assert "MATERIAL_OUT_OF_RANGE" in row["n_d_note"] and "490" in row["n_d_note"]


@pytest.fixture
def catalog_file(tmp_path):
    path = tmp_path / "catalog36.json"
    path.write_text(json.dumps(M.catalog_document()), encoding="utf-8")
    return str(path)


@pytest.mark.parametrize("ranges, expected", [
    (("--nd", "1.6", "1.63"), ["CDGM_F2", "CDGM_F5", "F2", "SCHOTT_F5"]),
    (("--nd", "1.6", "1.63", "--vd", "37", "40"), ["CDGM_F5", "SCHOTT_F5"]),
    (("--nd", "1.62004", "1.62004"), ["F2"]),
    (("--vd", "90", "100"), ["OHARA_S-FPL53"]),
    (("--nd", "2", "3"), []),  # (TESTIR has an index near 2.5, but no visible band)
])
def test_the_filters_return_the_glasses_in_the_range(capsys, catalog_file, ranges, expected):
    assert main(["catalog", "--catalog", catalog_file, "materials", *ranges]) == 0
    document = json.loads(capsys.readouterr().out)
    assert [m["material_id"] for m in document["materials"]] == expected and document["total"] == len(expected)
    assert all(m["n_d"] is not None and m["v_d"] is not None for m in document["materials"])


def test_one_material_shows_them_and_bad_ranges_are_refused(capsys, catalog_file):
    assert main(["catalog", "--catalog", catalog_file, "material", "ID:F2"]) == 0
    assert json.loads(capsys.readouterr().out)["material"]["n_d"] == 1.62004
    for bad in (["--nd", "1.7", "1.6"], ["--vd", "x", "60"]):
        assert main(["catalog", "--catalog", catalog_file, "materials", *bad]) == 64


def test_the_json_api_takes_the_same_ranges():
    from os_optics.local import json_api

    json_api.install_catalog(json.dumps(M.catalog_document()).encode("utf-8"))
    found = json_api.catalog_find_materials({"nd": [1.6, 1.63], "vd": [37, 40]})
    assert found["ok"] is True and [m["material_id"] for m in found["materials"]] == ["CDGM_F5", "SCHOTT_F5"]
    assert found["filters"]["nd"] == [1.6, 1.63]
    assert json_api.catalog_find_materials({"nd": 1.6})["error"]["problems"][0]["code"] == "CATALOG_QUERY_INVALID"
