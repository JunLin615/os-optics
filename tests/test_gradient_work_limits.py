"""Gradient-index work limits, per-leg costs and the result when a panel budget is insufficient."""

from __future__ import annotations

import numpy as np
import pytest

from os_optics import NumericalConfig, validate
from os_optics._vendor.shared_contracts.optical_design.scientific_result import ExecutionRecordV1
from os_optics.local import LocalRunError, lower_project, run_optical_project
from os_optics.optics.rays import gradient

from local_helpers import source
from test_gradient_index_axial_faces import G, N0, axial_material, radial_material, rod_project, sequence_rod
from test_gradient_index_combined import combined_material


def test_sampling_and_recording_caps_change_different_work(monkeypatch):
    """At g = 0.3/mm a 30 mm radial rod spans 1.43 periods, exceeding both requested caps."""
    costs = []
    points = gradient.Legs.points

    def measured(leg, count):
        positions, tangents = points(leg, count)
        costs.append((count, (positions.nbytes + tangents.nbytes) // len(leg.z_len)))
        return positions, tangents

    monkeypatch.setattr(gradient.Legs, "points", measured)
    doc = rod_project(sequence_rod("GRIN", "30"), radial_material(), out_at=32.0)
    for chords, pieces in ((64, 8), (128, 12)):
        doc["compute_budget"] = {"max_gradient_points": chords, "max_gradient_segments": pieces}
        result = run_optical_project(doc, catalog=None).result
        assert costs and set(costs) == {(chords, 48 * (chords + 1))}
        costs.clear()
        (path,) = result.paths
        inside = [piece for piece in path.segments if piece.medium_id == "project:GRIN@G1"]
        assert len(inside) == pieces
        # The on-axis ray is straight, at constant index n0 throughout the rod.
        assert sum(piece.length_mm for piece in inside) == pytest.approx(30.0, rel=1e-12)
        assert sum(piece.optical_path_length_mm for piece in inside) == pytest.approx(30.0 * N0, rel=1e-12)


def test_sampling_can_extend_beyond_the_default_without_changing_the_sampling_rate():
    zero = np.zeros(1)
    profile = gradient.Profile(N0, G)
    # 0.3 × 700 rad spans more than 33 periods, requesting more than 8193 chords.
    leg, _ = gradient.legs(profile, zero, zero, zero, np.array([[0.0, 0.0, 1.0]]), 0.0, 700.0,
                           NumericalConfig(max_gradient_points=8193))
    assert leg.rows(0).point_count() == 8193
    assert leg.between(0.0, 10.0).point_count() == 123  # ceil(3 / (2 pi) * 256)


def test_axial_and_combined_quadrature_cost_per_panel():
    # On axis in a linear profile, the first axial panel spans 0.465*n0/slope = 7.44 mm.
    zero = np.zeros(1)
    args = (zero, zero, zero, np.array([[0.0, 0.0, 1.0]]), 0.0, 10.0)
    cfg = NumericalConfig(max_axial_panels=2, max_combined_panels=4)
    axial, _ = gradient.legs(gradient.AxialProfile(N0, (0.1,)), *args, cfg)
    panels = list(axial.panels(zero, axial.z_len))
    assert [nodes.size for _, nodes, _, _ in panels] == [8, 8]
    assert axial.optical_path()[0] == pytest.approx(10 * N0 + 0.1 * 10**2 / 2, rel=1e-12)
    # At constant axial index, g*L = 3 rad. The phase of r² spans 6 rad, or four quarter-period panels.
    combined, _ = gradient.legs(gradient.CombinedProfile(N0, (0.0,), G), *args, cfg)
    assert [share.size for share, _, _ in combined._nodes()] == [8, 8, 8, 8]
    assert combined.lengths()[0] == pytest.approx(10.0, rel=1e-12)


@pytest.mark.parametrize("setting", ["max_axial_panels", "max_combined_panels"])
def test_insufficient_quadrature_never_stretches_a_panel_to_claim_a_result(setting):
    material = axial_material() if setting == "max_axial_panels" else combined_material()
    if setting == "max_axial_panels":
        material["axial_gradient"]["index_terms"] = ["0.1"]
    doc = rod_project(sequence_rod(material["material_id"], "10"), material, out_at=12.0)
    doc["compute_budget"] = {setting: 1}
    with pytest.raises(LocalRunError) as stopped:
        run_optical_project(doc, catalog=None)
    assert stopped.value.problems[0].location == setting
    result = validate(lower_project(doc, catalog=None).request)
    execution = ExecutionRecordV1.model_validate(result.outcome.execution.model_dump(mode="json"))
    assert (execution.outcome, execution.termination) == ("FAILED", "NUMERICAL_FAILURE")
    assert not result.paths
    (issue,) = result.issues
    assert issue.code == "NUMERICAL_FAILURE" and issue.location == setting
    ctx = issue.numerical_context
    assert (ctx["stage"], ctx["reason"]) == ("gradient_integral", "PANEL_BUDGET_EXHAUSTED")
    assert (ctx["setting"], ctx["limit"]) == (setting, 1)
    doc["compute_budget"] = {setting: 8}
    restored = run_optical_project(doc, catalog=None).result
    assert restored.outcome.execution.complete and restored.observations[0].arrivals


def test_an_independent_source_survives_combined_panel_exhaustion():
    doc = rod_project(sequence_rod("CGRIN", "10"), combined_material(), out_at=12.0)
    doc["components"].append(source("clear", position=(-20.0, 3.0, 0.0), waist_mm=0.1))
    doc["compute_budget"] = {"max_combined_panels": 1}
    result = run_optical_project(doc, catalog=None).result
    assert result.outcome.execution.outcome == "PARTIAL"
    assert result.power_budget.conserved
    (arrival,) = result.observations[0].arrivals
    assert arrival.beam.source_id == "clear"
    (issue,) = [issue for issue in result.issues if issue.code == "NUMERICAL_FAILURE"]
    assert issue.numerical_context["discarded_line"]
    assert issue.numerical_context["setting"] == "max_combined_panels"
    assert issue.numerical_context["wavelength_nm"] == 633.0
