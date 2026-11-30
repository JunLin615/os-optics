"""A source's operator and measured quantity survive its conditional throughput calculation."""

from __future__ import annotations

import math
from decimal import Decimal

import pytest

from os_optics.budget_physics import evaluate_budget


def option(quantity, relation, value, **fields):
    return {"option_id": "test-row", "quantity": quantity, "unit": "1" if quantity == "external_transmittance" else "cm^-1",
            "relation": relation, "value": value, "spectral_scope": "continuous_band", "band_um": ["3", "5"], **fields}


def budget(row, **values):
    args = {"band_um": (Decimal("4"), Decimal("4")), "path_mm": 10, "incident_power_W": 0.001,
            "minimum_W": 0.000985, **values}
    return evaluate_budget(row, **args)


def test_skip_with_missing_loss_is_bounded_and_has_zero_change():
    r = budget(None)
    assert r["target"]["selected_assessment"] == r["target"]["baseline_assessment"] == "INDETERMINATE"
    assert r["baseline_power_W"] == r["selected_power_W"]
    assert (r["selected_power_W"]["minimum"], r["selected_power_W"]["maximum"]) == (0, 0.001)
    assert (r["delta_power_W"]["minimum"], r["delta_power_W"]["maximum"]) == (0, 0)
    assert not r["target"]["assessment_changed"]


def test_strict_attenuation_limit_gives_open_lower_throughput_bound():
    r = budget(option("attenuation", "<", "0.01"))
    floor = math.exp(-0.01)
    assert r["input_quantity"] == {"quantity": "attenuation", "value": "0.01", "relation": "<", "unit": "cm^-1"}
    assert r["transmission"] == {"kind": "LOWER_BOUND", "minimum": floor, "maximum": 1,
                                 "minimum_inclusive": False, "maximum_inclusive": True}
    assert r["selected_power_W"]["minimum"] == 0.001 * floor
    assert r["target"]["selected_assessment"] == "MET"
    assert r["delta_power_W"]["minimum"] == pytest.approx(0.001 * (floor-1))
    assert r["delta_power_W"]["maximum"] == 0.001
    assert r["budget_endpoint_change_W"] == {"minimum": 0.001 * floor, "maximum": 0}
    assert "absorption" not in str(r).lower()


def test_strict_and_inclusive_at_the_target_boundary_differ():
    threshold = 0.85 * 0.001
    strict = budget(option("external_transmittance", ">", "0.85"), minimum_W=None, maximum_W=threshold)
    inclusive = budget(option("external_transmittance", ">=", "0.85"), minimum_W=None, maximum_W=threshold)
    assert strict["target"]["selected_assessment"] == "UNMET"
    assert inclusive["target"]["selected_assessment"] == "INDETERMINATE"


def test_declared_allowance_is_an_estimate_and_changes_a_known_budget():
    row = option("attenuation", "=", "0.02")
    r = budget(row, baseline_power_W=(0.001, 0.001))
    selected = math.exp(-0.02) * 0.001
    assert r["target"] == {"minimum_W": 0.000985, "maximum_W": None, "baseline_assessment": "MET",
                           "selected_assessment": "ESTIMATED_UNMET", "assessment_changed": True}
    assert r["selected_power_W"]["kind"] == "ESTIMATE"
    assert r["delta_power_W"]["minimum"] == pytest.approx(selected - 0.001)
    assert r["delta_power_W"]["minimum"] == r["delta_power_W"]["maximum"]


def test_pointwise_maxima_do_not_connect_two_wavelengths():
    row = option("bulk_absorption", "<=", None, spectral_scope="listed_wavelengths",
                 points_um=[["3", "0.01"], ["5", "0.01"]])
    for wavelengths in [(3,5),(4,4)]:
        with pytest.raises(ValueError, match="listed wavelength"):
            budget(row, band_um=wavelengths)
    r = budget(row, band_um=(5,5))
    assert r["transmission"]["minimum_inclusive"] and r["input_quantity"]["value"] == "0.01"


def test_manufacturer_average_only_uses_the_declared_metric_and_band():
    row = option("external_transmittance", ">", "0.92", spectral_scope="band_average", band_um=["2","13"])
    for band, average in [((4,4),False),((3,5),True),((2,13),False)]:
        with pytest.raises(ValueError, match="complete stated band"):
            budget(row, band_um=band, manufacturer_average=average)
    for length in [3,5]:
        r = budget(row, path_mm=length, band_um=(2,13), manufacturer_average=True)
        assert r["selected_power_W"]["minimum"] == 0.92 * 0.001


def test_zero_reference_and_passive_power_upper_bound():
    row = option("bulk_absorption", ">", "0.01")
    r = budget(row, incident_power_W=0)
    assert r["selected_power_W"]["kind"] == "EXACT" and r["selected_power_W"]["maximum_inclusive"]
    assert budget(row)["transmission"]["kind"] == "UPPER_BOUND"
    outside = (Decimal("3"), Decimal("5.000001"))
    with pytest.raises(ValueError, match="outside"):
        budget(row, band_um=outside)
    with pytest.raises(ValueError, match="nonnegative"):
        budget(row, path_mm=-1)


def test_independent_spectral_lines_use_actual_weights_and_material_path_lengths():
    from os_optics.budget_physics import evaluate_budget_lines

    option_row = option("bulk_absorption", "<", None, spectral_scope="listed_wavelengths",
                        points_um=[["3", ".01"], ["5", ".04"]])
    r = evaluate_budget_lines(option_row, lines=[(Decimal("3"),10,.001), (Decimal("5"),20,.003)],
                              baseline_power_W=(0,.004), minimum_W=.003)
    expected = .001*math.exp(-.01)+.003*math.exp(-.08)
    assert r["selected_power_W"]["minimum"] == pytest.approx(expected)
    assert not r["selected_power_W"]["minimum_inclusive"]
    assert r["transmission"]["minimum"] == pytest.approx(expected/.004)
    assert r["target"]["selected_assessment"] == "MET"
    assert r["delta_power_W"]["minimum"] == pytest.approx(expected-.004)
    with pytest.raises(ValueError, match="listed wavelength"):
        evaluate_budget_lines(option_row, lines=[(Decimal("4"),10,.001)], baseline_power_W=None)


def test_unresolved_passive_light_widens_power_without_scaling_direct_transmission():
    from os_optics.budget_physics import evaluate_budget_lines
    row = option("attenuation", "=", ".02")
    args = {"lines": [(Decimal(4),10,.001)], "baseline_power_W": (0,.0011), "additional_upper_W": .0001}
    result = evaluate_budget_lines(row, **args, minimum_W=.001)
    direct = .001 * math.exp(-.02)
    assert result["additional_upper_W"] == .0001
    assert result["selected_power_W"]["kind"] == "ESTIMATED_INTERVAL"
    assert result["selected_power_W"]["minimum"] == direct
    assert result["selected_power_W"]["maximum"] == direct+.0001
    assert result["delta_power_W"]["maximum"] == direct+.0001
    assert result["transmission"]["kind"] == "ESTIMATE"
    assert result["transmission"]["maximum"] == math.exp(-.02)
    assert result["target"]["selected_assessment"] == "INDETERMINATE"
    assert evaluate_budget_lines(row, **args, maximum_W=.0009)["target"]["selected_assessment"] == "ESTIMATED_UNMET"
