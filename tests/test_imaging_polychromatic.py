"""Polychromatic diffraction. Check the complete curves, phase, sampling and the states of their inputs."""

from __future__ import annotations

import copy
import importlib
import json
import math

import numpy as np
import pytest

from os_optics import validate
from os_optics.cli import main as cli_main
from os_optics.cli_imaging import imaging_summary
from os_optics.contracts.request import ValidationRequest
from os_optics.errors.status import QuantityState
from os_optics.results import ImagingError, RunResults, load_run
from os_optics.results.imaging_trace import FieldRays, launch_grid

from local_helpers import run
from test_imaging import _hyperbolic, _lens_project

WAVES = (587.5618, 600.0)
POLY = "SRC#poly."
SETTINGS = {"polychromatic": True, "launch_grid": 32, "psf_half_width_um": 55, "psf_samples": 64}


def _two_line_singlet():
    doc = _lens_project(_hyperbolic(8.0, 40.0, WAVES[0]), waist_mm=1.0)
    source = doc["components"][0]["source_model"]
    source.pop("wavelength_nm")
    source.pop("power_w")
    source["spectral_lines"] = [{"wavelength_nm": w, "power_w": p} for w, p in zip(WAVES, (0.002, 0.001))]
    return doc


@pytest.fixture(scope="module")
def results():
    return load_run(run(_two_line_singlet()))


def test_text_summary_counts_frequencies_for_complex_transfer_curves(results):
    frequencies = [0, 10, 25, 50, 75, 100, 125, 150, 175, 200, 400]
    doc = results.imaging("image", {**SETTINGS, "frequencies_cyc_per_mm": frequencies})
    lines = {line.split()[0]: line for line in imaging_summary(doc).splitlines()}
    assert len(lines) == sum(q.values_ref is not None for q in doc.quantities)
    for direction in ("tangential", "sagittal"):
        key = POLY + "otf_" + direction
        samples = doc.arrays[key]
        assert samples[-1] is None
        assert "11 pts, 0.0-400.0 cyc/mm" in lines[key]
        for frequency in (50, 100):
            real, imag = samples[frequencies.index(frequency)]
            assert f"@{frequency}=({real:.6g},{imag:.6g})" in lines[key]


def test_real_singlet_keeps_line_results_and_archives_both_grids(results):
    frequencies = [0, 10, 25, 50, 75, 100, 125, 150, 175, 200, 400]
    settings = {**SETTINGS, "frequencies_cyc_per_mm": frequencies}
    doc = results.imaging("image", settings)
    line_only = results.imaging("image", {**settings, "polychromatic": False})
    assert doc.analysis_version == "1.3" and line_only.analysis_version == "1.2"
    assert "polychromatic" not in line_only.settings["request"] and "spectral_weights" not in line_only.settings["request"]
    assert line_only.quantities == doc.quantities[:len(line_only.quantities)]
    assert all(doc.arrays[key] == data for key, data in line_only.arrays.items())
    assert doc.identity.physical.settings_hash != line_only.identity.physical.settings_hash
    assert doc.arrays[POLY + "frequencies_cyc_per_mm"] == frequencies
    assert doc.arrays[POLY + "spectrum"] == {
        "lines": [{"line_id": "SRC#0", "wavelength_nm": WAVES[0], "weight": 2 / 3},
                  {"line_id": "SRC#1", "wavelength_nm": WAVES[1], "weight": 1 / 3}],
        "normalization": "PER_LINE_DC", "pixel_response": "NONE", "weight_basis": "SOURCE_POWER",
    }
    coarse, fine = doc.arrays[POLY + "sampling"]
    assert [coarse["launch_grid"], fine["launch_grid"]] == [32, 64]
    for direction in ("tangential", "sagittal"):
        for kind in ("mtf", "otf"):
            key = f"{kind}_{direction}"
            q = doc.quantity(POLY + key)
            assert q.state is QuantityState.KNOWN and q.scope.wavelength_nm is None and q.convergence.converged
            assert doc.arrays[q.values_ref] == fine[key]
            assert coarse[key][-1] is fine[key][-1] is None
            change = np.asarray(fine[key][:-1]) - np.asarray(coarse[key][:-1])
            expected = np.abs(change) if kind == "mtf" else np.linalg.norm(change, axis=1)
            actual = doc.arrays[POLY + "absolute_difference"][key]
            assert actual[:-1] == pytest.approx(expected) and actual[-1] is None
            assert q.convergence.difference == pytest.approx(expected.max())
        # A converged curve can still cross a particular threshold on refinement.
        mtf = "mtf_" + direction
        index = frequencies.index(50)
        assert coarse[mtf][index] < 0.6887 < fine[mtf][index]
        assert fine[mtf][0] == pytest.approx(1.0)
        assert np.linalg.norm(fine["otf_" + direction][:-1], axis=1) == pytest.approx(fine[mtf][:-1])


def _ideal_trace(monkeypatch, *, sine=0.0625, shift_mm=0.0, obstruction=0.0, missing=None, sparse=False,
                 sagittal_scale=1.0, tilt=0.0, unresolved_grids=()):
    """Exact direction-space pupil focused at a known image point per wavelength, with arbitrary pistons."""

    def trace(results, monitor, source, preferred, count, radius, crossing):
        grid = launch_grid(count, radius)
        x, y = grid.offsets.T / radius
        size = len(x)
        out = {}
        for i, wavelength in enumerate(WAVES):
            if i == missing:
                continue
            u, v = sine * x, sine * y * sagittal_scale + i * tilt
            directions = np.column_stack((np.sqrt(1.0 - u * u - v * v), u, v))
            centre = np.array([0.0, i * shift_mm, 0.0])
            keep = x * x + y * y >= obstruction**2
            if sparse and count == 32:
                keep = np.isin(np.arange(size), [0, size - 1])
            out[wavelength] = FieldRays(
                source_id=source, wavelength_nm=wavelength, path_id=f"{source}#{i}", crossing_index=0, crossings=1,
                grid=grid, arrived=keep, points=np.tile(centre, (size, 1)), directions=directions,
                opl=np.full(size, 42.0 + i * 0.37), opl_defined=True,
                chief_point=centre, chief_direction=np.array([1.0, 0.0, 0.0]), previous_point=centre - [40.0, 0.0, 0.0],
                medium_index=1.0, source_jones=np.array([1.0, 0.0], dtype=complex), path_power_W=0.001,
                irradiance=np.full(size, 1.0 if i == 0 else 0.25), unresolved_pupil=count in unresolved_grids and i == 1,
            )
        return out

    monkeypatch.setattr(importlib.import_module("os_optics.results.imaging"), "_trace", trace)


def _coated_analysis(results, **coating):
    base = copy.deepcopy(results.request)
    base["project"]["materials"][1]["absorption_coefficient_per_mm"] = 0.0
    back = base["project"]["components"][-1]["surfaces"][-1]
    back["interaction"]["coating"] = {"kind": "constant", **coating}
    request = ValidationRequest.model_validate(base)
    return RunResults(result=validate(request), request=request.model_dump(mode="json"))


def _assert_transfer_unavailable(doc, line, reason):
    prefix = f"SRC#{line}."
    for name in ("geometric_mtf_tangential", "geometric_mtf_sagittal", "mtf_tangential", "mtf_sagittal",
                 "diffraction_limited_mtf_tangential", "diffraction_limited_mtf_sagittal", "strehl_ratio",
                 "encircled_radius_50", "encircled_radius_80", "diffraction_limited_encircled_radius_80"):
        q = doc.quantity(prefix + name)
        assert q.state is QuantityState.OUT_OF_MODEL_SCOPE and q.reason == reason
        assert q.value is q.values_ref is q.convergence is None and q.quantity_id not in doc.arrays
    assert prefix + "psf" not in doc.arrays and prefix + "encircled_energy" not in doc.arrays
    for name in ("image_space_na", "geometric_spot_rms_radius", "opd_rms_waves", "opd_pv_waves"):
        assert doc.quantity(prefix + name).state is QuantityState.KNOWN


@pytest.mark.parametrize("limit_deg", [0.5, 4.0, 90.0])
def test_coating_coverage_is_checked_on_the_dense_pupil(results, limit_deg):
    analysis = _coated_analysis(results, max_aoi_deg=limit_deg)
    # The ordinary beam stays inside 4 degrees. The numerical pupil reaches 6.8 degrees.
    assert [issue.code.value for issue in analysis.result.issues] == (["COATING_OUT_OF_RANGE"] * 2 if limit_deg == 0.5 else [])
    doc = analysis.imaging("image", SETTINGS)
    if limit_deg == 90:
        q = doc.quantity(POLY + "mtf_tangential")
        assert q.state is QuantityState.KNOWN and q.convergence.converged
        return
    for kind in ("mtf", "otf"):
        for direction in ("tangential", "sagittal"):
            q = doc.quantity(POLY + kind + "_" + direction)
            assert q.state is QuantityState.OUT_OF_MODEL_SCOPE and q.reason == "COATING_OUT_OF_RANGE"
            assert q.values_ref is q.convergence is None and q.quantity_id not in doc.arrays
    for row in doc.arrays[POLY + "sampling"]:
        assert all(line["coating_surfaces"] == ["LENS/L1-S2"] for line in row["lines"])
    mono = analysis.imaging("image", {**SETTINGS, "polychromatic": False})
    for line in (0, 1):
        _assert_transfer_unavailable(mono, line, "COATING_OUT_OF_RANGE")
        assert mono.arrays[f"SRC#{line}.rays"]["transfer_issues"] == [
            {"launch_grid": count, "reason": "COATING_OUT_OF_RANGE", "coating_surfaces": ["LENS/L1-S2"]} for count in (32, 64)
        ]
    assert mono.quantities == doc.quantities[:len(mono.quantities)]
    assert all(doc.arrays[key] == data for key, data in mono.arrays.items())


@pytest.mark.parametrize(("reference", "limit_deg", "bands", "failed_lines"), [
    ("INCIDENT_MEDIUM", 4.0, [], [0, 1]),
    ("INCIDENT_MEDIUM", 7.0, [], []),
    ("AIR_EQUIVALENT", 7.0, [], [0, 1]),
    ("AIR_EQUIVALENT", 90.0, [(550, 590)], [1]),
])
def test_published_coating_ranges_apply_even_inside_a_table(results, reference, limit_deg, bands, failed_lines):
    # On the rear surface the incident index is glass. Its largest AOI is below
    # 7 degrees, but the corresponding air angle exceeds that limit.
    validity = {"record_id": "sample", "aoi_reference": reference, "min_deg": 0, "max_deg": limit_deg,
                "wavelength_bands_nm": bands}
    analysis = _coated_analysis(results, max_aoi_deg=90, declared_validity=validity)
    doc = analysis.imaging("image", {**SETTINGS, "convergence": False, "launch_grid": 64})
    q = doc.quantity(POLY + "mtf_tangential")
    assert q.reason == ("COATING_OUT_OF_RANGE" if failed_lines else None)
    assert (q.values_ref is None) == bool(failed_lines)
    samples = doc.arrays[POLY + "sampling"][0]["lines"]
    assert [i for i, line in enumerate(samples) if line.get("reason")] == failed_lines
    for line in (0, 1):
        if line in failed_lines:
            _assert_transfer_unavailable(doc, line, "COATING_OUT_OF_RANGE")
        else:
            assert doc.quantity(f"SRC#{line}.mtf_tangential").state is QuantityState.KNOWN


def test_an_unresolved_pupil_line_cannot_silently_drop_out(monkeypatch, results):
    _ideal_trace(monkeypatch, unresolved_grids=(32, 64))
    doc = results.imaging("image", {**SETTINGS, "launch_radius_beam_radii": 1})
    q = doc.quantity(POLY + "otf_sagittal")
    assert q.state is QuantityState.OUT_OF_MODEL_SCOPE and q.reason == "PUPIL_UNRESOLVED"
    assert q.values_ref is q.convergence is None
    assert doc.arrays[POLY + "sampling"][-1]["lines"][1]["reason"] == "PUPIL_UNRESOLVED"
    _assert_transfer_unavailable(doc, 1, "PUPIL_UNRESOLVED")
    assert doc.quantity("SRC#0.mtf_tangential").state is QuantityState.KNOWN


def test_an_unresolved_coarse_pupil_precludes_transfer_convergence(monkeypatch, results):
    _ideal_trace(monkeypatch, unresolved_grids=(32,))
    doc = results.imaging("image", {**SETTINGS, "launch_radius_beam_radii": 1})
    for prefix in ("SRC#1.", POLY):
        q = doc.quantity(prefix + "mtf_tangential")
        assert q.state is QuantityState.KNOWN and q.values_ref in doc.arrays
        assert q.convergence.converged is False and q.convergence.difference is None
    for name in ("geometric_mtf_sagittal", "strehl_ratio", "encircled_radius_80"):
        q = doc.quantity("SRC#1." + name)
        assert q.values_ref in doc.arrays or q.value is not None
        assert q.convergence.converged is False and q.convergence.difference is None
    assert doc.quantity("SRC#0.mtf_tangential").convergence.converged


def _overlap(a, b, distance):
    """Area of intersection of discs of radii a and b (analytic pupil autocorrelation)."""

    if distance >= a + b:
        return 0.0
    if distance <= abs(a - b):
        return math.pi * min(a, b) ** 2
    x = (distance**2 + a**2 - b**2) / (2 * distance)
    return a**2 * math.acos(x / a) + b**2 * math.acos((distance - x) / b) - distance * math.sqrt(a**2 - x**2)


@pytest.mark.parametrize(("sine", "obstruction"), [(0.0625, 0.0), (0.00625, 0.0), (0.0625, 0.35)])
def test_ideal_and_stopped_down_and_obscured_pupils_match_analytic_otf(monkeypatch, results, sine, obstruction):
    _ideal_trace(monkeypatch, sine=sine, obstruction=obstruction)
    doc = results.imaging("image", {"polychromatic": True, "launch_grid": 48, "launch_radius_beam_radii": 1,
                                    "convergence": False})
    f = np.asarray(doc.arrays[POLY + "frequencies_cyc_per_mm"])
    assert len(f) == 33
    expected = np.zeros_like(f)
    for weight, wave in zip((2 / 3, 1 / 3), WAVES):
        d = f * wave * 1e-6 / sine
        r = obstruction
        expected += weight * np.array([_overlap(1, 1, x) - 2 * _overlap(1, r, x) + _overlap(r, r, x)
                                       for x in d]) / (math.pi * (1 - r**2))
    for direction in ("tangential", "sagittal"):
        q = doc.quantity(POLY + "mtf_" + direction)
        assert q.state is QuantityState.KNOWN and q.convergence.method.value == "NONE"
        assert np.max(np.abs(doc.arrays[q.values_ref] - expected)) < 0.025
    assert len(doc.arrays[POLY + "sampling"]) == 1 and POLY + "absolute_difference" not in doc.arrays


@pytest.mark.parametrize("obstruction", [0.0, 0.35])
def test_the_transfer_does_not_depend_on_the_width_of_the_map(monkeypatch, results, obstruction):
    """#273: a map holds 97 to 99 % of the light. Dividing by that share raised every MTF by 1 to 3 %, and leaving the rest out lowered
    the frequencies below one over the map's width by as much."""

    _ideal_trace(monkeypatch, obstruction=obstruction)
    f = np.array([0.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0])
    expected = {}
    for i, wave in enumerate(WAVES):
        expected[f"SRC#{i}."] = np.array([_overlap(1, 1, x) - 2 * _overlap(1, obstruction, x) + _overlap(obstruction, obstruction, x)
                                          for x in f * wave * 1e-6 / 0.0625]) / (math.pi * (1 - obstruction**2))
    expected[POLY] = (2 * expected["SRC#0."] + expected["SRC#1."]) / 3
    for half in (45.0, 90.0, 180.0):
        doc = results.imaging("image", {"polychromatic": True, "launch_grid": 160, "launch_radius_beam_radii": 1, "convergence": False,
                                        "psf_half_width_um": half, "frequencies_cyc_per_mm": f.tolist()})
        shares = [line["window_light_share"] for line in doc.arrays[POLY + "sampling"][0]["lines"]]
        assert half > 45.0 or max(shares) < 0.985
        for prefix, curve in expected.items():
            for name in ("mtf_tangential", "mtf_sagittal"):
                values = np.array(doc.arrays[prefix + name])
                assert values[0] == pytest.approx(1.0, abs=1e-9)
                assert np.abs(values - curve).max() < 2.5e-3, (half, prefix, name, values - curve)


def test_lateral_colour_is_a_signed_phasor_before_spectral_weighting(monkeypatch, results):
    _ideal_trace(monkeypatch, shift_mm=0.010)
    settings = {**SETTINGS, "launch_radius_beam_radii": 1, "convergence": False, "wavelengths_nm": WAVES[::-1],
                "spectral_weights": [1, 1], "frequencies_cyc_per_mm": [0, 25, 50, 75, 100, 125, 150, 175, 200]}
    doc = results.imaging("image", settings)
    f = np.array(settings["frequencies_cyc_per_mm"])
    # A 10 µm shift gives -pi/2 at 25 cycles/mm and opposition at 50 cycles/mm.
    t = np.array([complex(*p) for p in doc.arrays[POLY + "otf_tangential"]])
    s = np.array([complex(*p) for p in doc.arrays[POLY + "otf_sagittal"]])
    lines = np.array([doc.arrays[f"SRC#{i}.mtf_tangential"] for i in (0, 1)])
    lines /= lines[:, :1]
    # The archived common-plane OTFs also reproduce the exact complex sum, including the window phase.
    first, second = doc.arrays[POLY + "sampling"][0]["lines"]
    assert second["offset_um"] == pytest.approx([10, 0])
    contribution = np.mean([np.array([complex(*p) for p in row["otf_tangential"]]) for row in (first, second)], axis=0)
    assert contribution == pytest.approx(t)
    assert np.max(np.abs(t - (lines[0] + np.exp(-2j * math.pi * f * 0.010) * lines[1]) / 2)) < 0.001
    assert t[1].imag < -0.4 and abs(t[2]) < 0.01 and abs(s[2]) > 0.65
    assert np.mean(lines[:, 2]) > 0.65
    weighted = results.imaging("image", {**settings, "spectral_weights": [3, 1], "reference": "CHIEF"})
    assert weighted.arrays[POLY + "spectrum"]["weight_basis"] == "REQUEST"
    assert [line["weight"] for line in weighted.arrays[POLY + "spectrum"]["lines"]] == [0.25, 0.75]
    assert weighted.arrays[POLY + "otf_tangential"][2][0] < -0.3


def test_a_tilted_line_uses_the_same_physical_axes_as_the_reference(monkeypatch, results):
    # Shift the second elliptical direction pupil along v. On the common plane this is a carrier,
    # leaving intensity nearly unchanged (a small change in the solid angles). On its own image
    # plane the second line's tangential direction now lies along the short axis of the ellipse.
    settings = {**SETTINGS, "launch_radius_beam_radii": 1, "convergence": False,
                "frequencies_cyc_per_mm": [0, 25, 50, 75, 100]}
    _ideal_trace(monkeypatch, sagittal_scale=0.5)
    aligned = results.imaging("image", settings)
    _ideal_trace(monkeypatch, sagittal_scale=0.5, tilt=0.01)
    tilted = results.imaging("image", settings)
    assert aligned.arrays["SRC#1.mtf_tangential"][2] - tilted.arrays["SRC#1.mtf_tangential"][2] > 0.2
    for direction in ("tangential", "sagittal"):
        key = POLY + "mtf_" + direction
        assert tilted.arrays[key] == pytest.approx(aligned.arrays[key], abs=0.001)


def test_incomplete_sampling_does_not_claim_convergence_or_renormalize(monkeypatch, results):
    _ideal_trace(monkeypatch, sparse=True)
    settings = {**SETTINGS, "launch_radius_beam_radii": 1}
    doc = results.imaging("image", settings)
    for prefix in ("SRC#0.", POLY):
        q = doc.quantity(prefix + "mtf_sagittal")
        assert q.state is QuantityState.KNOWN and q.convergence.converged is False and q.convergence.difference is None
    assert doc.arrays[POLY + "sampling"][0]["lines"][0]["reason"] == "PUPIL_UNDERSAMPLED"
    assert POLY + "absolute_difference" not in doc.arrays
    outside = results.imaging("image", {**settings, "frequencies_cyc_per_mm": [1000]})
    q = outside.quantity(POLY + "mtf_tangential")
    assert q.state is QuantityState.OUT_OF_MODEL_SCOPE and q.reason == "BEYOND_NYQUIST" and q.values_ref is None
    _ideal_trace(monkeypatch, missing=1)
    incomplete = results.imaging("image", {**settings, "convergence": False})
    q = incomplete.quantity(POLY + "mtf_sagittal")
    assert q.state is QuantityState.UNKNOWN and q.reason == "NO_ARRIVAL" and q.values_ref is None
    assert POLY + "mtf_sagittal" not in incomplete.arrays
    assert incomplete.arrays[POLY + "sampling"][0]["lines"][1]["reason"] == "NO_ARRIVAL"


def test_selecting_one_line_uses_its_own_phase_origin_and_power(monkeypatch, results):
    _ideal_trace(monkeypatch, shift_mm=0.010)
    doc = results.imaging("image", {**SETTINGS, "launch_radius_beam_radii": 1, "convergence": False,
                                    "wavelengths_nm": [WAVES[1]], "frequencies_cyc_per_mm": [25, 50]})
    assert doc.arrays[POLY + "rays"]["reference_line_id"] == "SRC#1"
    assert doc.arrays[POLY + "spectrum"]["lines"] == [{"line_id": "SRC#1", "wavelength_nm": WAVES[1], "weight": 1}]
    transfer = np.asarray(doc.arrays[POLY + "otf_tangential"])
    assert np.all(transfer[:, 0] > 0.6) and np.all(np.abs(transfer[:, 1]) < 0.001)
    assert "SRC#0.mtf_tangential" not in doc.arrays


def test_polychromatic_request_rejects_ambiguous_and_missing_weights(results):
    for invalid in ({"diffraction": False}, {"spectral_weights": [1]}, {"wavelengths_nm": [530]},
                    {"wavelengths_nm": WAVES, "spectral_weights": [1]}, {"wavelengths_nm": [600, 600]},
                    {"wavelengths_nm": WAVES, "spectral_weights": [1, 0]},
                    {"polychromatic": False, "wavelengths_nm": WAVES, "spectral_weights": [1, 2]}):
        with pytest.raises(ImagingError) as exc:
            results.imaging("image", {**SETTINGS, **invalid})
        assert exc.value.code == "IMAGING_INVALID"


def test_cli_preserves_both_unknown_pupil_and_out_of_band_evidence(tmp_path, capsys):
    project = _two_line_singlet()
    project["components"][0]["source_model"]["waist_radius_mm"] = 0.1
    member = next(m for m in project["optical_models"] if m["model_id"] == "lens-L1")
    member["model"]["valid_band_nm"] = {"min_nm": "550", "max_nm": "590", "status": "SPECIFIED"}
    directory = tmp_path / "run"
    run(project, output_dir=str(directory))
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"polychromatic": True, "convergence": False, "launch_grid": 48,
                                   "max_launch_radius_beam_radii": 2.0}), encoding="utf-8")
    assert cli_main(["results", "imaging", str(directory), "--monitor", "image", "--request", str(request)]) == 0
    data = json.loads(capsys.readouterr().out)
    q = next(q for q in data["quantities"] if q["quantity_id"] == POLY + "mtf_tangential")
    assert q["state"] == "OUT_OF_MODEL_SCOPE" and q["reason"] == "MODEL_WAVELENGTH_OUTSIDE_BAND"
    assert q["value_basis"]["assumed"][0]["input"] == "UNIFORM_PUPIL"
    assert q["value_basis"]["validity"][0]["observed"] == 600.0
    assert data["arrays"][q["values_ref"]][0] == pytest.approx(1)
