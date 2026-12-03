"""``catalog list`` and ``catalog_products(summary=True)`` on a catalog that holds spatial light modulators beside ordinary
products (os-optics#179: a ``MODULATOR`` model states no ``fidelity`` and no ``valid_band_nm``, and listing one failed with
an internal error).

The catalog is built here from the two SYNTHETIC test catalogs: every product of ``fixtures/catalog/test_optical_catalog.v2.json``
plus the LCOS phase modulator and the digital micromirror device of ``fixtures/catalog/test_modulators.v3_7.json`` (both
SIMULATION_ONLY), stated as schema 3.7. Expected rows and selections are worked out from the raw documents, independently of
the code under test: a modulator selects on its product's ``working_band_nm``, any other product on its models'
``valid_band_nm``."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pytest

from os_optics.cli import main
from os_optics.local import clear_installed_catalogs, install_catalog, json_api

from local_helpers import FIXTURE_CATALOG, PCX_F100, catalog_document

MODULATOR_CATALOG = Path(__file__).parent / "fixtures" / "catalog" / "test_modulators.v3_7.json"
SLM = "OS-OPT-TEST-SLM-1920X1200-8UM"  # LCOS_PHASE, working band 420-850 nm
DMD = "OS-OPT-TEST-DMD-1920X1080-7P56UM"  # DMD_BINARY_TILT, working band 400-700 nm
MODULATOR_FACTS = {
    SLM: {"mechanism": "LCOS_PHASE", "pixel_count": [1920, 1200], "pitch_mm": ["0.008", "0.008"],
          "working_band_nm": {"min_nm": "420", "max_nm": "850"}, "form": "LCOS_PHASE_MODULATOR"},
    DMD: {"mechanism": "DMD_BINARY_TILT", "pixel_count": [1920, 1080], "pitch_mm": ["0.00756", "0.00756"],
          "working_band_nm": {"min_nm": "400", "max_nm": "700"}, "form": "DIGITAL_MICROMIRROR_DEVICE"},
}
MODULATOR_KEYS = set(json_api.MODULATOR_SUMMARY_FIELDS)
assert MODULATOR_KEYS == {"mechanism", "pixel_count", "pitch_mm"}


def _document() -> dict:
    document = catalog_document()
    modulators = json.loads(MODULATOR_CATALOG.read_text(encoding="utf-8"))["products"]
    document["schema_version"] = "3.7"
    document["categories_offered"] = sorted({*document["categories_offered"], "MODULATOR"})
    document["products"] = sorted(document["products"] + modulators, key=lambda p: p["optical_sku"])
    return document


DOCUMENT = _document()
ORDINARY = sorted(p["optical_sku"] for p in DOCUMENT["products"] if p["category"] != "MODULATOR")


def _bands(product: dict) -> list[dict]:
    if product["category"] == "MODULATOR":
        return [product["specifications"]["working_band_nm"]]
    return [m["valid_band_nm"] for m in product["simulation_models"]]


def _valid_at(wavelength_nm: str) -> list[str]:
    at = Decimal(wavelength_nm)
    return sorted(p["optical_sku"] for p in DOCUMENT["products"]
                  if any(Decimal(b["min_nm"]) <= at <= Decimal(b["max_nm"]) for b in _bands(p)))


@pytest.fixture
def catalog_file(tmp_path):
    path = tmp_path / "mixed.json"
    path.write_text(json.dumps(DOCUMENT), encoding="utf-8")
    return path


@pytest.fixture
def installed():
    install_catalog(json.dumps(DOCUMENT).encode())
    yield
    clear_installed_catalogs()


def _list(catalog, capsys, *flags: str) -> dict:
    code = main(["catalog", "--catalog", str(catalog), "list", *flags])
    captured = capsys.readouterr()
    assert code == 0, captured.out + captured.err
    return json.loads(captured.out)


def _skus(reply: dict) -> list[str]:
    return [row["optical_sku"] for row in reply["products"]]


def test_the_mixed_catalog_holds_both_kinds_of_product():
    assert {SLM, DMD} < {p["optical_sku"] for p in DOCUMENT["products"]} and PCX_F100 in ORDINARY
    assert {p["commercial_readiness"] for p in DOCUMENT["products"] if p["category"] == "MODULATOR"} == {"SIMULATION_ONLY"}


def test_every_product_is_listed_and_a_modulator_row_states_its_model(catalog_file, capsys):
    reply = _list(catalog_file, capsys)
    assert _skus(reply) == sorted(p["optical_sku"] for p in DOCUMENT["products"]) and reply["total"] == len(DOCUMENT["products"])
    rows = {row["optical_sku"]: row for row in reply["products"]}
    for sku, facts in MODULATOR_FACTS.items():
        row = rows[sku]
        assert (row["category"], row["model_kind"], row["fidelity"]) == ("MODULATOR", "MODULATOR", "IDEAL_THIN_ELEMENT")
        assert row["commercial_readiness"] == "SIMULATION_ONLY" and "opensci_mounting" not in row
        assert {key: row[key] for key in facts} == facts


def test_an_ordinary_row_is_the_same_as_in_a_catalog_without_modulators(catalog_file, capsys):
    mixed = {row["optical_sku"]: row for row in _list(catalog_file, capsys)["products"]}
    alone = _list(FIXTURE_CATALOG, capsys)["products"]
    assert [row["optical_sku"] for row in alone] == ORDINARY
    for row in alone:
        assert mixed[row["optical_sku"]] == row and not MODULATOR_KEYS & set(row)


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        (("--category", "MODULATOR"), [DMD, SLM]),
        (("--form", "LCOS_PHASE_MODULATOR"), [SLM]),
        (("--form", "DIGITAL_MICROMIRROR_DEVICE"), [DMD]),
        (("--category", "MODULATOR", "--wavelength-nm", "532"), [DMD, SLM]),  # inside both working bands
        (("--category", "MODULATOR", "--wavelength-nm", "808"), [SLM]),  # beyond the DMD's 700 nm
        (("--category", "MODULATOR", "--wavelength-nm", "850"), [SLM]),  # the band is inclusive
        (("--category", "MODULATOR", "--wavelength-nm", "400"), [DMD]),  # below the LCOS's 420 nm
        (("--category", "MODULATOR", "--wavelength-nm", "1600"), []),  # outside both: an empty answer, not an error
        (("--category", "MODULATOR", "--readiness", "SIMULATION_ONLY"), [DMD, SLM]),
        (("--category", "MODULATOR", "--readiness", "ORDERABLE"), []),
        (("--category", "LENS",), sorted(p["optical_sku"] for p in DOCUMENT["products"] if p["category"] == "LENS")),
    ],
)
def test_the_filters_select_modulators(catalog_file, capsys, flags, expected):
    reply = _list(catalog_file, capsys, *flags)
    assert _skus(reply) == expected and reply["total"] == len(expected)


@pytest.mark.parametrize("wavelength_nm", ["400", "532", "808", "900", "1100", "1600"])
def test_the_wavelength_filter_reads_a_modulators_working_band(catalog_file, capsys, wavelength_nm):
    reply = _list(catalog_file, capsys, "--wavelength-nm", wavelength_nm)
    assert _skus(reply) == _valid_at(wavelength_nm)
    for row in reply["products"]:
        if row["category"] == "MODULATOR":  # the row's band is the one the filter read
            band = row["working_band_nm"]
            assert Decimal(band["min_nm"]) <= Decimal(wavelength_nm) <= Decimal(band["max_nm"])


@pytest.mark.parametrize(
    ("flags", "params"),
    [
        ((), {}),
        (("--category", "MODULATOR"), {"category": "MODULATOR"}),
        (("--wavelength-nm", "808"), {"wavelength_nm": 808}),
        (("--form", "DIGITAL_MICROMIRROR_DEVICE", "--wavelength-nm", "532"), {"form": "DIGITAL_MICROMIRROR_DEVICE", "wavelength_nm": "532"}),
    ],
)
def test_the_cli_and_the_json_api_answer_alike(catalog_file, capsys, installed, flags, params):
    reply = _list(catalog_file, capsys, *flags)
    api = json_api.catalog_products(summary=True, **params)
    assert api["ok"] is True and api["total"] == reply["total"] and api["products"] == reply["products"]
    full = json_api.catalog_products(**params)
    assert [p["optical_sku"] for p in full["products"]] == _skus(reply)


@pytest.mark.parametrize(("class_id", "sku"), [("modulator.lcos_phase", SLM), ("modulator.dmd_tilt", DMD)])
def test_a_native_modulators_catalog_equivalent_query_finds_the_product_of_its_kind(installed, class_id, sku):
    """``native describe``'s catalog equivalent of a native modulator lists the catalog product of the same mechanism, and its
    row carries every field the equivalent says to compare."""
    from os_optics.native_library import describe_native_class

    (equivalent,) = describe_native_class(class_id)["catalog_equivalents"]
    (form,) = equivalent["forms"]
    found = json_api.catalog_products(category=equivalent["category"], form=form, wavelength_nm=532, summary=True)
    assert found["ok"] and [row["optical_sku"] for row in found["products"]] == [sku]
    row = found["products"][0]
    assert {name: row[name] for name in equivalent["match"]} == {name: MODULATOR_FACTS[sku][name] for name in equivalent["match"]}
