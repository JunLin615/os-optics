"""Run the off-grid contrast benchmark and compare its scan with the two-ray analytical response."""

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks" / "bench_geometric_scene.py"


@pytest.fixture(scope="module")
def scan(tmp_path_factory):
    output = tmp_path_factory.mktemp("contrast") / "scan.json"
    subprocess.run([sys.executable, str(SCRIPT), "--json", str(output)], check=True, timeout=300)
    return json.loads(output.read_bytes())


def test_nyquist_bright_dark_pair_and_weight_ledger(scan):
    assert scan["shape"] == [64, 64] and scan["pixel_pitch_mm"] == 1.0
    assert scan["field_extent_deg"] == [64.0, 64.0] and scan["wavelength_nm"] == 550.0
    assert scan["copies_per_ray"] == [1, 512] and scan["phase_steps_per_pixel"] == 8
    for mode, pair, modulation in (("direct", [1.0, 0.0], 1.0), ("dense", [0.9375, 0.0625], 0.875)):
        row = scan["nyquist_9_16"][mode]
        np.testing.assert_allclose(row["pixels"], pair * 3, atol=1e-12, rtol=0)
        assert row["modulation"] == pytest.approx(modulation, abs=1e-12)
        assert [row[k] for k in ("launched", "transmitted", "inside", "outside")] == pytest.approx(
            [2048, 2048, 2016, 32], abs=1e-9
        )
    assert scan["max_direct_pixel_error"] < 1e-12
    assert scan["max_weight_residual"] < 1e-9


def test_nyquist_on_both_axes_and_grouped_direct_reference(scan):
    case = scan["checkerboard_9_16"]
    expected = (1 - 1 / 8) ** 2
    assert case["direct"]["modulation"] == pytest.approx(1, abs=1e-12)
    assert case["dense"]["modulation"] == pytest.approx(expected, abs=1e-12)
    np.testing.assert_allclose(case["direct"]["pixels"], [1, 0] * 3, atol=1e-12, rtol=0)
    np.testing.assert_allclose(case["dense"]["pixels"], [(1 + expected) / 2, (1 - expected) / 2] * 3, atol=1e-12, rtol=0)
    # With a share a displaced to each neighbor, the effective widths after cropping are 63-a
    # columns (mean over the two hits) and 64-2a rows. Half the checkerboard is lit.
    a = 1 / 32
    inside = (63 - a) * (64 - 2 * a) / 2
    for mode, captured in (("direct", 2016), ("dense", inside)):
        row = case[mode]
        assert [row[k] for k in ("launched", "transmitted", "inside", "outside")] == pytest.approx(
            [2048, 2048, captured, 2048 - captured], abs=1e-9
        )
    # A fully lit row group stays below the limit even with every ray copy. Both whole patterns exceed it.
    for name in ("nyquist_9_16", "checkerboard_9_16"):
        group = scan[name]["grouped"]
        assert group["rows_per_group"] == 8
        assert 8 * 64 * 1024 <= scan["direct_pair_limit"] < 2048 * 1024
        assert group["max_pixel_error"] < 1e-12
        assert group["max_weight_error"] < 1e-9


def test_phase_and_frequency_envelope(scan):
    phases = np.arange(32) / 32
    np.testing.assert_array_equal(scan["chief_phases_px"], phases)
    assert [r["cycles_per_pixel"] for r in scan["frequencies"]] == [i / 32 for i in range(17)]
    # The source sits on integer columns. Interpolation across a lattice interval puts t(1-t)/8
    # of each hit into *each* adjacent column. Evaluate that kernel on the sinusoid independently.
    t = (8 * phases) % 1
    for row in scan["frequencies"]:
        f = row["cycles_per_pixel"]
        direct = 0.0 if f == 0 else abs(math.cos(2 * math.pi * f))
        worst_fraction = math.sin(math.pi * f) ** 2 / 8
        expected = direct * (1 - 4 * t * (1 - t) * worst_fraction)
        np.testing.assert_allclose(row["direct"], np.full(32, direct), atol=1e-12, rtol=0)
        np.testing.assert_allclose(row["dense"], expected, atol=1e-12, rtol=0)
        assert row["min_dense"] == pytest.approx(expected.min(), abs=1e-12)
        assert row["max_dense"] == pytest.approx(direct, abs=1e-12)
        assert row["max_abs_error"] == pytest.approx(direct * worst_fraction, abs=1e-12)
        if f in (0, 0.25):
            assert row["max_relative_error"] is None
        else:
            assert row["max_relative_error"] == pytest.approx(worst_fraction, abs=1e-12)
