"""Check the source cost fixtures without timing assertions."""

import math
import runpy
from pathlib import Path

import numpy as np

BENCH = runpy.run_path(str(Path(__file__).resolve().parents[1] / "benchmarks" / "bench_source_inputs.py"))


def test_density_cost_cases_cover_the_same_flat_band():
    for rows in (0, 17):
        lines = BENCH["spectrum"](8, rows)()
        assert len(lines) == 8
        assert math.isclose(math.fsum(weight for _, weight in lines), 100.)


def test_source_cost_cases_reach_the_requested_grid_and_screen_count():
    for kind, count in (("map", 1), ("field", 1), ("speckle", 3)):
        pattern = BENCH["pattern"](kind, 16, count)()
        assert pattern.kind == kind and pattern.out_of_scope is None
        assert pattern.realizations == count
        np.testing.assert_array_equal(pattern.weights, np.ones((16, 16)))
