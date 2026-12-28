"""The two panel settings cap work per axis while the physical checks continue to decide conversion."""

import math

import pytest

from os_optics.config import NumericalConfig
from os_optics.optics.gaussian import gauss_legendre_rule
from os_optics.optics.nonlinear import shg

from helpers import run
from test_second_harmonic import bbo_theta, bbo_type_i, conversion, laser, matched_period, ppln, scene

RULE = gauss_legendre_rule(shg.PANEL_NODES)


@pytest.mark.parametrize("walkoff", [False, True])
def test_only_the_applicable_budget_limits_the_reported_conversion(walkoff):
    length = 2.0
    if walkoff:
        material = bbo_type_i(bbo_theta() + 0.012, length, focusing="boyd_kleinman")
        source = laser(waist=0.05, polarization_deg=90)
        setting = "max_shg_panels_2d"
    else:
        # Tune the grating to delta_k L / 2 = 12.5 rad.
        k = 2 * math.pi / (matched_period() * 1e-3)
        material = ppln(length, 2 * math.pi * 1e3 / (k - 2 * 12.5 / length))
        source = laser(waist=1.0)
        setting = "max_shg_panels_1d"
    project = scene(material, length, source)
    limits = {"max_shg_panels_1d": 2, "max_shg_panels_2d": 2}
    low = run(project, numerical=NumericalConfig(**limits))
    failed = conversion(low)
    assert failed.status.value == "OUT_OF_MODEL_SCOPE" and failed.harmonic_power_W is None
    issue = next(i for i in low.issues if i.code.value == "NONLINEAR_CONVERSION_OUT_OF_SCOPE")
    facts = issue.numerical_context
    assert facts["setting"] == setting and facts["panel_limit"] == 2 and facts["nodes_per_axis"] == 16
    assert facts["quadrature_error"] == failed.quadrature_error > facts["nonlinear_focusing_rel_tol"]

    limits[setting] = 64
    cfg = NumericalConfig(**limits)
    resolved = conversion(run(project, numerical=cfg))
    assert resolved.status.value == "PASS" and resolved.harmonic_power_W > 0
    assert resolved.quadrature_error < cfg.nonlinear_quadrature_rel_tol
    if not walkoff:
        assert resolved.plane_wave_factor == pytest.approx((math.sin(12.5) / 12.5)**2)


def test_work_counts_and_rounding_of_the_blocked_walkoff_kernel(monkeypatch):
    args = (20.0, 40.0, (3.0, 4.0), (-12.0, -9.0), (0.02, 0.03), (0.001, 0.0), (0.0, 0.0), True)
    samples, pairs = [], []
    original_nodes, original_exp = shg._nodes, shg.exact_exp

    def count_nodes(length, panels, rule):
        z, weights = original_nodes(length, panels, rule)
        samples.append(z.size)
        return z, weights

    def count_pairs(values):
        pairs.append(values.size)
        return original_exp(values)

    monkeypatch.setattr(shg, "_nodes", count_nodes)
    monkeypatch.setattr(shg, "exact_exp", count_pairs)
    cfg = NumericalConfig(max_shg_panels_2d=64)
    blocked = shg.overlap_factor(*args, RULE, cfg.nonlinear_quadrature_rel_tol, cfg=cfg)
    assert samples == [32 * 8, 64 * 8]
    assert sum(pairs) == 256**2 + 512**2 and max(pairs) < 512**2
    # Sum a dense kernel in one block at each level, retaining identical comparison and final value.
    monkeypatch.setattr(shg, "_KERNEL_BLOCK_ENTRIES", 512**2)
    assert shg.overlap_factor(*args, RULE, cfg.nonlinear_quadrature_rel_tol, cfg=cfg) == blocked


def test_odd_panel_limit_leaves_room_for_distinct_comparisons():
    cfg = NumericalConfig(max_shg_panels_1d=3)
    args = (2.0, 12.5, (10.0, 10.0), (-1.0, -1.0), (0.1, 0.1), (0.0, 0.0), (0.0, 0.0), False)
    value = shg.overlap_factor(*args, RULE, cfg.nonlinear_quadrature_rel_tol, cfg=cfg)
    assert value.nodes == 3 * 8
    assert value.quadrature_error == abs(value.value - shg._overlap_on(*args, 2, RULE)) > 0
