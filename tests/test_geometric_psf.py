"""Native retracing retains geometric image-plane support outside the saved detector area."""

from __future__ import annotations

import json

import numpy as np
import pytest

from os_optics.cli import main as cli_main
from os_optics.results import GeometricPSFError, deposit_geometric_psf, load_run, trace_geometric_psf_grid

from declared_helpers import declared_component, flint, sequence, surface, thin_lens_model, with_models
from local_helpers import plane, project, run, source


def _defocused_project(active_radius=0.1):
    camera = plane("image", (80.0, 0.0, 0.0), radius_mm=active_radius)
    camera["absorbing"] = True
    light = source(position=(-50.0, 0.0, 0.0))
    model = light["source_model"]
    model.pop("wavelength_nm")
    model.pop("power_w")
    model["spectral_lines"] = [
        {"wavelength_nm": 532.0, "power_w": 0.002},
        {"wavelength_nm": 780.0, "power_w": 0.001},
    ]
    lens = declared_component("L", "lens", "thin", (0.0, 0.0, 0.0))
    return with_models(project([light, lens], [camera]), [thin_lens_model("thin", "50", clear="2")])


def _grid(results, **overrides):
    return trace_geometric_psf_grid(
        results, "image", source_id="SRC",
        **({"field_x_deg": [0], "field_y_deg": [0], "wavelengths_nm": [780], "launch_grid": 32} | overrides),
    )


def test_narrow_saved_detector_does_not_change_direct_psf_support():
    small = load_run(run(_defocused_project()))
    large = load_run(run(_defocused_project(10.0)))
    (cell,) = _grid(small).cells
    (reference,) = _grid(large).cells
    np.testing.assert_array_equal(cell.uv_mm, reference.uv_mm)
    np.testing.assert_array_equal(cell.weights, reference.weights)
    assert cell.chief_uv_mm == (0.0, 0.0)
    # At z=80, a 50 mm thin lens scales the 2 mm launch-pupil radius by |1 - 80/50|.
    radius = np.linalg.norm(cell.uv_mm, axis=1)
    assert radius.max() == pytest.approx(1.2, abs=0.02)
    assert cell.arrived_weight == pytest.approx(1.0)
    narrow = deposit_geometric_psf(cell, detector_shape=(8, 8), pixel_pitch_mm=0.05)
    wide = deposit_geometric_psf(cell, detector_shape=(64, 64), pixel_pitch_mm=0.05)
    assert narrow.inside_weight == pytest.approx(narrow.pixels.sum())
    assert narrow.outside_weight > 0.90
    assert narrow.inside_weight + narrow.outside_weight == pytest.approx(cell.arrived_weight)
    assert wide.inside_weight == pytest.approx(cell.arrived_weight)
    assert wide.outside_weight == 0


def test_field_direction_sign_and_spectral_grid_order():
    results = load_run(run(_defocused_project()))
    grid = _grid(results, field_x_deg=[0, 1], field_y_deg=[-1, 0], wavelengths_nm=[780, 532])
    assert grid.wavelengths_nm == (780.0, 532.0)
    assert [(c.field_x_deg, c.field_y_deg, c.wavelength_nm) for c in grid.cells] == [
        (x, y, wavelength) for y in (-1, 0) for x in (0, 1) for wavelength in (780, 532)
    ]
    assert grid.cells[4].chief_uv_mm == (0.0, 0.0)
    assert grid.cells[0].chief_uv_mm[1] < 0
    assert grid.cells[6].chief_uv_mm[0] > 0
    assert grid.pupil_basis == "entrance_bound"
    for a, b in zip(grid.cells[::2], grid.cells[1::2]):
        np.testing.assert_array_equal(a.weights, b.weights)


def test_unbounded_entrance_requires_explicit_pupil():
    results = load_run(run(project([source(position=(-50.0, 0.0, 0.0))], [plane("image", (0.0, 0.0, 0.0))])))
    with pytest.raises(GeometricPSFError, match="no finite clear aperture"):
        _grid(results)
    grid = _grid(results, launch_radius_beam_radii=1.5, weighting="uniform")
    assert grid.pupil_basis == "explicit_launch"
    assert grid.cells[0].arrived_weight == pytest.approx(1.0)
    with pytest.raises(GeometricPSFError, match="configured lines"):
        _grid(results, wavelengths_nm=[500])


def test_unknown_bulk_loss_preserves_uniform_geometry_and_withholds_transmitted_weights():
    material = flint()
    material.pop("absorption_coefficient_per_mm")
    make_window = {"model_id": "window", "model": sequence(
        [surface(1, "0", clear="2"), surface(2, "2", clear="2")], [material["material_id"]])}
    window = declared_component("W", "window", "window")
    document = project([source(position=(-50, 0, 0)), window], [plane("image", (80, 0, 0))])
    results = load_run(run(with_models(document, [make_window], [material])))
    with pytest.raises(GeometricPSFError, match="undefined optical throughput"):
        _grid(results)
    (cell,) = _grid(results, weighting="uniform").cells
    assert cell.arrived_weight == pytest.approx(1)
    assert np.linalg.norm(cell.uv_mm, axis=1).max() == pytest.approx(2.0, abs=0.03)


def test_cli_exports_raw_and_raster_float64_with_a_closed_weight_ledger(tmp_path, capsys):
    run_dir, out = tmp_path / "run", tmp_path / "small.npz"
    run(_defocused_project(), output_dir=run_dir)
    before = {path.name: path.read_bytes() for path in run_dir.iterdir() if path.is_file()}
    assert cli_main([
        "results", "geometric-psf", str(run_dir), "--monitor", "image", "--source-id", "SRC",
        "--wavelength-nm", "532", "--shape", "32", "24", "--pixel-pitch-mm", "0.01", "--launch-grid", "16",
        "--weighting", "uniform", "--out", str(out),
    ]) == 0
    metadata = json.loads(capsys.readouterr().out)
    with np.load(out, allow_pickle=False) as archive:
        assert metadata == json.loads(str(archive["metadata_json"]))
        assert archive["pixels"].shape == (32, 24)
        assert all(archive[key].dtype == np.float64 for key in ("uv_mm", "weights", "pixels"))
        budget = metadata["energy"]
        assert archive["pixels"].sum() == pytest.approx(budget["inside_weight"])
        assert archive["weights"].sum() == pytest.approx(budget["inside_weight"] + budget["outside_weight"])
        assert budget["inside_weight"] + budget["outside_weight"] + budget["lost_weight"] == pytest.approx(budget["launched_weight"])
    assert metadata["run"]["input_hash"] == load_run(run_dir).identity()["input_hash"]
    assert before == {path.name: path.read_bytes() for path in run_dir.iterdir() if path.is_file()}


def test_geometric_psf_per_call_work_limits():
    results = load_run(run(_defocused_project()))
    with pytest.raises(GeometricPSFError):
        _grid(results, launch_grid=513)
    (cell,) = _grid(results, launch_grid=513, work_limits={"launch_grid": 513}).cells
    assert cell.arrived_weight == pytest.approx(1)
