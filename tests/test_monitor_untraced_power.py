"""Observation power diagnostics reconstructed from a run's stored evidence, without another trace."""

from __future__ import annotations

import math

import pytest

from os_optics import EngineConfiguration, NumericalConfig, ValidationRequest, builders as B, evaluate, validate
from os_optics.contracts import ConstantIndexMaterial, ProjectSnapshot, ValidationResult
from os_optics.results import results_from_engine

X = (1.0, 0.0, 0.0)
POWER = 1e-3
GLASS = ConstantIndexMaterial(material_id="glass", valid_wavelength_nm=(400.0, 800.0), refractive_index=1.5,
                              absorption_coefficient_per_mm=0.0)


def _request(*components, absorbing=True, paths=64, plane=None):
    if plane is None:
        plane = B.observation_plane("D", position=(100.0, 0.0, 0.0), normal=X, radius_mm=5.0, absorbing=absorbing)
    project = ProjectSnapshot(components=components, observations=(plane,), materials=(GLASS,))
    return ValidationRequest(project=project, configuration=EngineConfiguration(
        run_layout=False, run_control=False, numerical=NumericalConfig(max_paths=paths)))


def _read(result):
    """The same breakdown after serialization, without changing the stored record."""
    original = result.model_dump_json()
    reader = results_from_engine(ValidationResult.model_validate_json(original))
    row, = reader.monitors()
    detail = reader.monitor("D")
    assert row.get("untraced_power_parts") == detail.get("untraced_power_parts")
    assert "followed_light" not in row
    assert "untraced_power_parts" not in result.observations[0].model_dump()
    assert reader.result.model_dump_json() == original
    return detail


@pytest.mark.parametrize("absorbing", [True, False])
def test_unlaunched_line_and_full_lossless_trace(absorbing):
    source = B.laser("S", spectrum=((500.0, 1.0), (600.0, 3.0)), power_W=POWER)
    limited = _read(validate(_request(source, absorbing=absorbing, paths=1)))
    parts = limited["untraced_power_parts"]
    assert limited["quantity_state"] == "BOUNDED" and not limited["power_complete"]
    assert limited["total_power_W"] == pytest.approx(0.75 * POWER)
    assert parts["unknown_fate_W"] == pytest.approx(0.25 * POWER)
    assert parts["followed_crossings_W"] == 0
    assert limited["power_by_wavelength"][0]["power_W"] is None
    assert limited["power_by_wavelength"][0]["untraced_power_W"] == parts["unknown_fate_W"]
    if absorbing:
        assert limited["power_upper_bound_W"] == pytest.approx(POWER)
    else:
        assert limited["power_upper_bound_W"] is None

    full = _read(validate(_request(source, absorbing=absorbing)))
    assert full["quantity_state"] == "KNOWN" and full["power_complete"]
    assert full["total_power_W"] == pytest.approx(POWER)
    assert full["untraced_power_parts"]["unknown_fate_W"] == full["untraced_power_parts"]["followed_crossings_W"] == 0


def _window(*, trace=False, paths=64):
    source = B.laser("S", wavelength_nm=633.0, power_W=POWER)
    slab = B.window("W", thickness_mm=3.0, clear_radius_mm=10.0, material="glass", position=(20.0, 0.0, 0.0),
                    trace_fresnel_reflection=trace)
    return validate(_request(source, slab, paths=paths))


def test_probe_budget_unknown_remainder_is_counted_once_beside_a_followed_ghost():
    """At normal incidence, the first forward ghost brings T² R² P. At the third probe the
    remaining internal reflection still carries T R³ P. Both are included in the diagnostic."""
    r, t = 0.04, 0.96
    result = _window(paths=3)
    assert result.power_budget.conserved
    issue, = [i for i in result.issues if i.location == "untraced_light" and i.code == "MAX_PATHS"]
    limited = _read(result)
    parts = limited["untraced_power_parts"]
    assert parts["usage"] == "DIAGNOSTIC_ONLY"
    assert limited["total_power_W"] == pytest.approx(t**2 * POWER)
    assert parts["followed_crossings_W"] == pytest.approx(t**2 * r**2 * POWER)
    assert parts["followed_by_reach_W"]["ARRIVAL"] == parts["followed_crossings_W"]
    assert parts["unknown_fate_W"] == pytest.approx(t * r**3 * POWER)
    assert parts["unknown_fate_W"] == pytest.approx(issue.numerical_context["untraced_power_W"])
    assert limited["untraced_power_W"] == pytest.approx(t * r**2 * POWER)

    # When every reflection is traced as a beam, the detector receives the geometric series.
    exact = t**2 / (1.0 - r**2) * POWER
    explicit = _read(_window(trace=True))
    assert explicit["quantity_state"] == "KNOWN" and explicit["untraced_power_W"] == 0
    assert explicit["total_power_W"] == pytest.approx(exact, rel=1e-10, abs=0)
    full = _read(_window())
    assert full["untraced_power_parts"]["unknown_fate_W"] == 0
    assert full["untraced_power_parts"]["followed_crossings_W"] == pytest.approx(exact - t**2 * POWER, rel=1e-7, abs=0)
    assert explicit["total_power_W"] <= full["power_upper_bound_W"] < limited["power_upper_bound_W"]


def test_overlapping_partial_crossings_on_an_absorber_can_exceed_input():
    """Three legs of the same severely clipped beam each give a whole-beam bound at a side detector.
    The final crossing beside the active area gives another. Only the separate detector bound is capped."""
    source = B.laser("S", wavelength_nm=633.0, power_W=POWER, waist_radius_mm=0.5)
    stops = [B.aperture_stop(f"A{i}", position=(x, 0, 0), axis=X, radius_mm=0.4 if i == 0 else 5.0)
             for i, x in enumerate((10, 15, 20, 25))]
    side = B.observation_plane("D", position=(100, 15, 0), normal=X, radius_mm=5.0, absorbing=True)
    result = validate(_request(source, *stops, plane=side))
    assert result.power_budget.conserved
    row = _read(result)
    assert row["quantity_state"] == "BOUNDED" and row["total_power_W"] is None
    assert row["power_upper_bound_W"] == POWER < row["untraced_power_W"]
    parts = row["untraced_power_parts"]
    assert parts["unknown_fate_W"] == 0 and parts["followed_crossings_W"] == row["untraced_power_W"]
    partial = [f for f in row["followed_light"] if f["reach"] == "PARTIAL_CROSSING"]
    assert len(partial) == 3 and len({(f["path_id"], f["power_W"]) for f in partial}) == 1
    assert parts["followed_by_reach_W"]["PARTIAL_CROSSING"] == pytest.approx(3 * partial[0]["power_W"])
    assert parts["followed_by_reach_W"]["ACTIVE_AREA_TAIL"] == pytest.approx(partial[0]["power_W"])


def test_out_of_scope_power_has_no_supported_upper_bound():
    q = math.sqrt(0.5)
    source = B.laser("S", wavelength_nm=780.0, power_W=POWER, position=(-30, 0, 0))
    near = B.mirror("M", position=(0, 0, 0), normal=(-q, q, 0), reflectance=1.0, clear_radius_mm=5.0)
    far = B.mirror("N", position=(0, 2, 0), normal=(-q, -q, 0), reflectance=1.0, clear_radius_mm=5.0)
    plane = B.observation_plane("D", position=(0, 1, 0), normal=(0, 1, 0), radius_mm=50.0)
    row = _read(validate(_request(source, near, far, plane=plane)))
    assert row["quantity_state"] == "OUT_OF_MODEL_SCOPE" and row["power_upper_bound_W"] is None
    assert row["untraced_power_parts"]["usage"] == "DIAGNOSTIC_ONLY"


def test_missing_or_inconsistent_crossing_evidence_does_not_create_a_split():
    source = B.laser("S", wavelength_nm=633.0, power_W=POWER)
    readings = _read(evaluate(_request(source), capabilities="readings"))
    assert readings["quantity_state"] == "NOT_COMPUTED" and readings["untraced_power_W"] is None
    assert "untraced_power_parts" not in readings

    archived = _window().model_dump(mode="json")
    plane, = archived["observations"]
    total = plane["untraced_power_W"]
    plane["followed_light"][0]["power_W"] = 2 * total
    assert "untraced_power_parts" not in _read(ValidationResult.model_validate(archived))
    del plane["followed_light"]
    del plane["power_upper_bound_W"]
    archived["manifest"]["schema_version"] = "1.6.0"
    old = _read(ValidationResult.model_validate(archived))
    assert old["untraced_power_W"] == total and "power_upper_bound_W" not in old
    assert "untraced_power_parts" not in old

    # Earlier records predate both the diagnostic and the quantity state that depends on it.
    archived["manifest"]["schema_version"] = "1.3.0"
    for field in ("quantity_state", "power_complete", "untraced_power_W", "power_by_wavelength"):
        del plane[field]
    historical = results_from_engine(ValidationResult.model_validate(archived))
    row = historical.monitor("D")
    assert row["quantity_state"] is None and "untraced_power_parts" not in row
