from __future__ import annotations

import json

import pytest

from os_optics.budget_options import budget_option, coverage, discover, material_family, option_content_sha256


def test_customer_can_find_every_option_at_its_native_scope():
    rows = {}
    for material, band in (("Si", (3000, 5000)), ("Si", (8000, 12000)), ("Ge", (3000, 12000)),
                           ("Ge", (7000, 14000)), ("ZnSe", (2000, 13000))):
        result = discover(material, band)
        assert result["skip_available"]
        for row in result["options"]:
            assert row["source"]["url"] and row["conditions"] and row["use"]
            assert row["material"] == material
            rows[row["option_id"]] = row
    assert len(rows) == 14
    assert material_family("ID:SI_CHANDLER2005") == "Si"
    assert not discover("UNKNOWN_GE_COATING", (8000, 12000))["options"]


def test_discovery_keeps_native_averages_points_and_partial_bands_identifiable():
    avg = budget_option("znse-thorlabs-e4-average")
    assert coverage(avg, (2000, 13000)) == "manufacturer_average"
    assert coverage(avg, (3000, 5000)) == "none"
    ge = budget_option("ge-umicore-absorption-maxima")
    assert coverage(ge, (4000, 4000)) == "listed_points"
    assert coverage(ge, (4100, 4900)) == "none"
    assert coverage(budget_option("ge-kaji-attenuation"), (8000, 12000)) == "partial_band"
    for limits in ((4500, 3500), (0, 3000), (float("nan"), 4000)):
        with pytest.raises(ValueError):
            discover("Si", limits)


def test_source_pins_survive_key_reordering_and_a_caller_cannot_mutate_packaged_data():
    row = budget_option("si-kaji-attenuation")
    assert option_content_sha256(row) == option_content_sha256(dict(reversed(list(row.items()))))
    row["source"]["url"] = "changed"
    assert option_content_sha256(row) != option_content_sha256(budget_option(row["option_id"]))


def test_project_cli_lists_selects_and_skips_without_damaging_an_existing_file(tmp_path, capsys):
    from os_optics.cli import main
    from test_project_material_budgets import window

    path = tmp_path / "window.json"
    path.write_text(json.dumps(window()), encoding="utf-8")
    args = ["project", "budget-option", str(path), "--component", "W", "--material", "SILICON", "--band-nm", "3000", "5000"]
    assert main(args) == 0
    listing = json.loads(capsys.readouterr().out)
    assert listing["selection"] is None and {r["option_id"] for r in listing["options"]} == {
        "si-kaji-attenuation", "si-nesmelova-allowance"}
    incompatible, = listing["requires_change"]
    assert incompatible["option_id"] == "si-topsil-hitran-window" and "thickness" in incompatible["reason"]
    assert main([*args, "--select", "si-kaji-attenuation", "-o", str(path)]) == 0
    selected = json.loads(capsys.readouterr().out)["selection"]
    assert selected["source_sha256"] == option_content_sha256(budget_option(selected["option_id"]))
    prior = path.read_bytes()
    assert main([*args, "--select", "znse-thorlabs-e4-minimum", "-o", str(path)]) == 65
    assert path.read_bytes() == prior
    capsys.readouterr()
    assert main([*args, "--skip", "-o", str(path)]) == 0
    assert not json.loads(path.read_bytes())["material_budget_selections"][0].get("option_id")
