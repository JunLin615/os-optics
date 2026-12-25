"""One upstream trace read at several image-plane positions, against runs whose plane was moved by hand and traced again."""

from __future__ import annotations

import importlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from os_optics import evaluate
from os_optics.cli import main as cli_main
from os_optics.contracts.request import ValidationRequest
from os_optics.local import EvaluationSession, json_api, run_optical_project, sensor_imaging
from os_optics.results import ImagingError, ResultsError, RunResults, load_run
from os_optics.results.imaging_trace import launch_grid, trace_fields

from local_helpers import AGAINST_X, ALONG_X, PCX_F100, catalog_document, element, plane, project
from local_helpers import source as light
from test_imaging import _hyperbolic, _lens_project
from test_paraxial_mirrors_compounds import _cassegrain
from through_focus_cases import COARSE, FACING, assert_same_analysis, evaluated, fresh, moved, normal_of, tilted_lens, turned

module = importlib.import_module("os_optics.results.through_focus")
OFFSETS = (-0.06, 0.0, 0.04)
EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "through_focus"


def through_focus(results, monitor, offsets, imaging, **options):
    report = results.through_focus_imaging(monitor, {"focus_offsets_mm": list(offsets), "imaging": imaging}, **options)
    assert [p["focus_offset_mm"] for p in report["positions"]] == list(offsets)
    return report


@pytest.fixture(scope="module")
def axial():
    return evaluated(tilted_lens(fields=(0.0,), lines=(587.56,)))


def paths(report):
    return [p["execution"]["path"] for p in report["positions"]]


SENSORS = {
    "along the light": {"sensor": FACING["along"]},
    "against the light": {"sensor": FACING["against"]},
    "turned about its normal and leaning": {"sensor": tuple(np.round(turned(0, 4.0), 12) @ np.array(
        [[np.cos(0.3), 0, 0, np.sin(0.3)], [0, np.cos(0.3), -np.sin(0.3), 0], [0, np.sin(0.3), np.cos(0.3), 0], [-np.sin(0.3), 0, 0, np.cos(0.3)]]))},
}


@pytest.mark.parametrize("sensor, spectrum", [*((sensor, "TRANSMITTED_FLUX") for sensor in SENSORS), ("against the light", "PER_LINE_DC")])
def test_every_quantity_equals_a_run_with_the_plane_moved(sensor, spectrum):
    """A tilted and decentred lens, on and off axis, in two colours. States, axes, curves, maps and convergence all agree."""

    document = tilted_lens(**SENSORS[sensor])
    imaging = {**COARSE, "polychromatic": True, "spectral_normalization": spectrum, "include_psf_map": True}
    report = through_focus(evaluated(document), "sensor", OFFSETS, imaging)
    assert paths(report) == ["SHARED", "NOMINAL", "SHARED"]
    assert report["plane"]["normal"] == pytest.approx(normal_of(document["observations"][0]["pose"]["quaternion_wxyz"]), abs=1e-12)
    for position in report["positions"][::2]:
        expected = fresh(document, "sensor", position["focus_offset_mm"], imaging)
        assert_same_analysis(position["analysis"], expected)
        known = [q["quantity_id"] for q in expected["quantities"] if q["state"] == "KNOWN"]
        assert any(q.endswith("strehl_ratio") for q in known) and any(q.endswith("opd_rms_waves") for q in known)
        assert any(q.endswith("poly.mtf_tangential") for q in known)
        assert position["plane_origin_mm"] == pytest.approx(
            moved(document, "sensor", position["focus_offset_mm"])["observations"][0]["pose"]["position_mm"], abs=1e-12)


@pytest.mark.parametrize("offset", (-3.0, -0.06, 0.04, 25.0))
def test_every_ray_equals_a_trace_to_the_moved_plane(offset):
    """Points, chief ray and optical path of every ray within 1e-9 mm. What does not depend on the plane is bit for bit the same."""

    document = tilted_lens(sensor=SENSORS["turned about its normal and leaning"]["sensor"])
    results, there = evaluated(document), evaluated(moved(document, "sensor", offset))
    traces = module._Traces(results, "sensor")
    clearance = module._Clearance(traces.scene, traces.library, traces.cfg, "sensor")
    assert clearance.scene(offset) == []
    sources = {"F0", "F1"}
    grid = launch_grid(32, 4.0)
    again = trace_fields(there.request, "sensor", sources, {}, grid, None)
    assert len(again) == 4
    for source in sources:
        nominal, evidence = traces.bundle(source, {}, 32, 4.0, None)
        assert clearance.rays(offset, nominal, evidence) == []
        for key, before in nominal.items():
            shifted, expected = module._displaced(before, offset, clearance.normal), again[key]
            assert np.array_equal(shifted.rim.lit, expected.rim.lit) and np.array_equal(shifted.rim.offset, expected.rim.offset)
            edge = expected.rim.rays.arrived
            assert np.abs(shifted.rim.rays.opl[edge] - expected.rim.rays.opl[edge]).max() < 1e-9
            lit = expected.arrived
            assert 0 < lit.sum() < lit.size and np.array_equal(shifted.arrived, lit)
            assert np.abs(shifted.points[lit] - expected.points[lit]).max() < 1e-9
            assert np.abs(shifted.opl[lit] - expected.opl[lit]).max() < 1e-9
            assert np.abs(shifted.chief_point - expected.chief_point).max() < 1e-9
            for name in ("directions", "irradiance"):
                assert np.array_equal(getattr(shifted, name)[lit], getattr(expected, name)[lit])
            assert np.array_equal(shifted.previous_point, expected.previous_point) and shifted.route_surfaces == expected.route_surfaces
            assert np.array_equal(shifted.chief_direction, expected.chief_direction) and shifted.medium_index == expected.medium_index


def test_a_folded_beam_keeps_its_crossing():
    """The image plane of a Cassegrain lies in the beam on its way to both mirrors: the third crossing is the image."""

    document = _cassegrain(waist_mm=5.0)
    results = load_run(run_optical_project(document))
    for crossing in (0, 2):
        imaging = {"crossing_index": crossing, "launch_grid": 32, "launch_radius_beam_radii": 1.2, "psf_samples": 32}
        report = through_focus(results, "image", (-2.0, 3.0), imaging)
        assert paths(report) == ["SHARED", "SHARED"]
        for position in report["positions"]:
            assert_same_analysis(position["analysis"], fresh(document, "image", position["focus_offset_mm"], imaging))
            assert position["analysis"]["arrays"]["SRC#0.rays"]["crossing_index"] == crossing


def test_positions_share_one_analysis_worth_of_traces(monkeypatch):
    imaging_trace = importlib.import_module("os_optics.results.imaging_trace")
    launched = []
    original = imaging_trace._ImagingTracer.run
    monkeypatch.setattr(imaging_trace._ImagingTracer, "run", lambda self: launched.append(
        sum(len(src.pupil_layout) * len(src.spectrum) for src in self.scene.sources)) or original(self))
    results = evaluated(tilted_lens())
    imaging = {**COARSE, "diffraction": False}
    results.imaging("sensor", imaging)
    alone, launched[:] = list(launched), []
    for count in (1, 9, 17):
        report = through_focus(results, "sensor", np.linspace(-0.04, 0.04, count).round(6).tolist(), imaging)
        assert set(paths(report)) == ({"SHARED"} if count == 1 else {"SHARED", "NOMINAL"})
        assert (len(launched), sum(launched)) == (report["traces"]["nominal"]["trace_calls"], report["traces"]["nominal"]["rays_launched"])
        # The ordinary analysis traces both lines again for each of them; here one trace serves both.
        assert len(launched) == len(alone) / 2 and sum(launched) == sum(alone) / 2
        assert report["traces"]["retraced"] == {"evaluations": 0, "trace_calls": 0, "rays_launched": 0, "bundles_read": 0}
        launched.clear()


def test_zero_offset_is_the_ordinary_analysis_and_offsets_do_not_affect_each_other():
    results = evaluated(tilted_lens(fields=(5.0,)))
    imaging = {**COARSE, "polychromatic": True}
    ordinary = results.imaging("sensor", imaging).model_dump(mode="json", by_alias=True)
    forward = through_focus(results, "sensor", (-0.06, 0.0, 0.04), imaging)
    assert forward["positions"][1]["analysis"] == ordinary
    backward = through_focus(results, "sensor", (0.04, 0.0, -0.06), imaging)
    assert backward["positions"][::-1] == forward["positions"]
    for position in forward["positions"]:
        assert through_focus(results, "sensor", (position["focus_offset_mm"],), imaging)["positions"] == [position]
    assert results.imaging("sensor", imaging).model_dump(mode="json", by_alias=True) == ordinary
    hashes = {p["analysis"]["identity"]["physical"]["settings_hash"] for p in forward["positions"]}
    assert len(hashes) == 3 and "focus_offset_mm" not in ordinary["settings"]


def test_a_changed_lens_gives_its_own_positions():
    """Nothing of one run answers for another."""

    first, second = tilted_lens(fields=(0.0,)), tilted_lens(fields=(0.0,))
    second["components"][1]["nominal_pose"]["position_mm"][2] += 0.02
    one, two = evaluated(first), evaluated(second)
    before = through_focus(one, "sensor", (0.03,), COARSE)
    other = through_focus(two, "sensor", (0.03,), COARSE)
    assert_same_analysis(other["positions"][0]["analysis"], fresh(second, "sensor", 0.03, COARSE))
    assert other["positions"][0]["analysis"]["quantities"] != before["positions"][0]["analysis"]["quantities"]
    assert through_focus(one, "sensor", (0.03,), COARSE) == before


def test_quantities_a_position_cannot_state_stay_unavailable():
    """Far out of focus the coarse grid no longer samples the phase, light that passes beside the lens has no exit pupil, and a source that
    is not one is not applicable. Each reads as in a run of its own."""

    document = tilted_lens(fields=(0.0, 40.0))
    imaging = {**COARSE, "fields": ["F0", "F1", "NOBODY"]}
    report = through_focus(evaluated(document), "sensor", (3.0,), imaging)
    analysis = report["positions"][0]["analysis"]
    assert_same_analysis(analysis, fresh(document, "sensor", 3.0, imaging))
    states = {q["quantity_id"]: (q["state"], q["reason"]) for q in analysis["quantities"]}
    assert states["NOBODY.field"] == ("NOT_APPLICABLE", "FIELD_NOT_A_BEAM_SOURCE")
    assert states["F0#0.strehl_ratio"] == ("OUT_OF_MODEL_SCOPE", "PUPIL_UNDERSAMPLED") and states["F0#0.opd_rms_waves"][0] == "KNOWN"
    assert states["F1#0.opd_rms_waves"] == ("OUT_OF_MODEL_SCOPE", "EXIT_PUPIL_UNDEFINED")


@pytest.mark.parametrize("request_, message", (
    (None, "request"), ({}, "focus_offsets_mm"), ({"focus_offsets_mm": []}, "focus_offsets_mm"),
    ({"focus_offsets_mm": [0.1, 0.1]}, "unique"), ({"focus_offsets_mm": [0.0, -0.0]}, "unique"), ({"focus_offsets_mm": [float("nan")]}, "finite"),
    ({"focus_offsets_mm": [float("inf")]}, "finite"), ({"focus_offsets_mm": [0.0, 1e160]}, "at most"), ({"focus_offsets_mm": [True]}, "focus_offsets_mm"), ({"focus_offsets_mm": ["0.1"]}, "focus_offsets_mm"),
    ({"focus_offsets_mm": [i / 100 for i in range(102)]}, "101"), ({"focus_offsets_mm": [0.0], "imaging": {"launch_grid": 257}}, "launch_grid"),
    ({"focus_offsets_mm": [0.0], "launch_grid": 32}, "launch_grid"),
))
def test_invalid_requests(axial, request_, message):
    with pytest.raises(ImagingError, match=message) as refused:
        axial.through_focus_imaging("sensor", request_)
    assert refused.value.code == "IMAGING_INVALID"


def test_every_interface_gives_the_same_report(tmp_path, capsys):
    document = _lens_project(_hyperbolic(8.0, 40.0, 587.5618), waist_mm=1.0)
    run_dir = tmp_path / "run"
    run_optical_project(document, output_dir=run_dir, catalog=catalog_document())
    asked = {"focus_offsets_mm": [-0.05, 0.05], "imaging": COARSE}
    expected = json.loads(json.dumps(load_run(run_dir).through_focus_imaging("image", asked)))
    assert paths(expected) == ["SHARED", "SHARED"] and expected["schema"] == "os-optics.through-focus-imaging"
    request = tmp_path / "request.json"
    request.write_text(json.dumps(asked), encoding="utf-8")
    argv = ["results", "through-focus-imaging", str(run_dir), "--monitor", "image", "--request", str(request)]
    assert cli_main(argv) == 0
    assert json.loads(capsys.readouterr().out) == expected
    files = {path.name: path.read_bytes() for path in run_dir.iterdir() if path.is_file()}
    reply = json_api.run_results(files, {"kind": "through_focus_imaging", "monitor": "image", "request": asked})
    assert reply["ok"] is True and json.loads(json.dumps(reply["result"])) == expected
    assert json_api.json_schema("through-focus-imaging-request")["schema"]["title"] == "ThroughFocusImagingRequestV1"
    assert json_api.capabilities()["field_analyses"]["through_focus_imaging"]["schema_kind"] == "through-focus-imaging-request"
    request.write_text(json.dumps({"focus_offsets_mm": []}), encoding="utf-8")
    assert cli_main(argv) == 1 and json.loads(capsys.readouterr().out)["error"]["code"] == "IMAGING_INVALID"
    request.write_text("{", encoding="utf-8")
    assert cli_main(argv) == 64
    refused = json_api.run_results(files, {"kind": "through_focus_imaging", "monitor": "nowhere", "request": asked})
    assert refused["ok"] is False and refused["error"]["code"] == "MONITOR_NOT_FOUND"
    assert expected["engine_build_id"] == expected["positions"][0]["analysis"]["identity"]["physical"]["engine_build_id"]


def test_a_run_of_another_catalog_shares_when_the_command_names_it(tmp_path, capsys):
    """The release is not in this device's store: the bodies of its elements come from the file, or no position is claimed."""

    release = {**catalog_document(), "catalog_version": "2026-01-01.77"}
    lens = element("L", "lens", PCX_F100, catalog_version=release["catalog_version"])
    document = project([light(wavelength_nm=780.0, waist_mm=2.0), lens], [plane("image", (100.0, 0.0, 0.0), ALONG_X)])
    run_dir, request, catalog = tmp_path / "run", tmp_path / "request.json", tmp_path / "catalog.json"
    run_optical_project(document, output_dir=run_dir, catalog=release)
    request.write_text(json.dumps({"focus_offsets_mm": [0.0, 0.05], "imaging": COARSE}), encoding="utf-8")
    catalog.write_text(json.dumps(release), encoding="utf-8")
    argv = ["results", "through-focus-imaging", str(run_dir), "--monitor", "image", "--request", str(request)]
    assert cli_main([*argv, "--catalog", str(catalog)]) == 0
    assert paths(json.loads(capsys.readouterr().out)) == ["NOMINAL", "SHARED"]
    assert cli_main(argv) == 2
    nominal, moved = json.loads(capsys.readouterr().out)["positions"]
    assert nominal["status"] == "AVAILABLE" and moved["status"] == "REFUSED"
    assert cli_main([*argv, "--catalog", str(tmp_path / "none.json")]) == 64


def test_a_request_invalid_everywhere_is_refused_where_every_position_is_traced_again(axial):
    lines = {"polychromatic": True, "wavelengths_nm": [500.0, 600.0], "spectral_weights": [1.0, 1.0]}
    for offsets in ([0.0], [-39.0]):
        with pytest.raises(ImagingError):
            axial.through_focus_imaging("sensor", {"focus_offsets_mm": offsets, "imaging": lines})


def test_the_example_summary_is_reproduced():
    specification = importlib.util.spec_from_file_location("through_focus_example", EXAMPLE / "evaluate.py")
    example = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(example)
    results = EvaluationSession().evaluate(example.read("project.json"), outputs=("readings",)).results()
    summary = json.loads(json.dumps(example.summary(results.through_focus_imaging("sensor", example.read("request.json")))))
    assert_same_analysis(summary, example.read("summary.json"), at="summary")
    assert all(curve["converged"] is True for p in summary["positions"] for row in p["fields"].values() for curve in row.values())


def test_the_mtf_agrees_with_sensor_imaging_whatever_the_map():
    """#273: the two analyses differed by 0.8 % on the example at +0.03 mm. A sum over pairs of rays needs no map and decides."""

    project_, asked = (json.loads((EXAMPLE / name).read_text(encoding="utf-8")) for name in ("project.json", "request.json"))
    f = [5.0, 25.0, 50.0]
    results = EvaluationSession().evaluate(project_, outputs=("readings",)).results()
    imaging = {**asked["imaging"], "fields": ["AXIS"], "launch_grid": 64, "convergence": False, "frequencies_cyc_per_mm": f}
    spectrum = [{"wavelength_nm": w, "weight": k} for w, k in zip(imaging["wavelengths_nm"], imaging["spectral_weights"], strict=True)]
    direct = sensor_imaging(project_, {"observation_id": "sensor", "spectrum": spectrum, "reference_wavelength_nm": 587.56, "pupil_samples": [65],
                                       "fields": [{"field_id": "axis", "angle_deg": 0, "azimuth_deg": 0}], "frequencies_cyc_per_mm": f,
                                       "sensor_shifts_mm": [0.03], "relative_illumination": False})
    pairs = direct["positions"][0]["fields"][0]["mtf"]
    for half in (15.0, 25.0):
        arrays = through_focus(results, "sensor", (0.03,), {**imaging, "psf_half_width_um": half})["positions"][0]["analysis"]["arrays"]
        for curve, axis in (("mtf_tangential", "meridional"), ("mtf_sagittal", "sagittal")):
            expected = [row[axis]["numerical"]["values"][0] for row in pairs]
            assert arrays["AXIS#poly." + curve] == pytest.approx(expected, abs=2.5e-3), (half, curve)


def test_a_run_without_its_request_is_refused(axial):
    results = axial
    request = ValidationRequest.model_validate(results.request)
    bare = RunResults(result=evaluate(request, capabilities=("readings",)))
    with pytest.raises(ResultsError) as refused:
        bare.through_focus_imaging("sensor", {"focus_offsets_mm": [0.0]})
    assert refused.value.code == "RUN_NOT_READABLE"
    # With its request, an Engine run needs neither a Project nor a catalog.
    report = through_focus(RunResults(result=evaluate(request, capabilities=("readings",)), request=results.request), "sensor", (0.02,), COARSE)
    assert report["positions"][0]["analysis"]["quantities"] == through_focus(results, "sensor", (0.02,), COARSE)["positions"][0]["analysis"]["quantities"]


def test_the_image_plane_against_x_is_displaced_along_its_own_normal():
    """The convention, stated once with numbers: the plane faces -x, so a positive offset lowers x."""

    document = _cassegrain(waist_mm=5.0)
    assert document["observations"][0]["pose"]["quaternion_wxyz"] == list(AGAINST_X)
    report = through_focus(evaluated(document), "image", (0.5,), {"launch_grid": 16, "launch_radius_beam_radii": 1.0, "diffraction": False})
    assert report["positions"][0]["plane_origin_mm"] == pytest.approx([199.5, 0.0, 0.0], abs=1e-12)
