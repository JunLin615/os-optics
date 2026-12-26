"""The MTF without a point spread function map (``mtf_only``): the same curves as the full analysis, from pairs of pupil points alone."""

from __future__ import annotations

import importlib

import numpy as np
import pytest

from os_optics.errors.status import QuantityState
from os_optics.results import ImagingError, load_run

from local_helpers import run
from test_imaging import _hyperbolic, _lens_project
from test_imaging_throughput import _variant

imaging_module = importlib.import_module("os_optics.results.imaging")
WAVES = (587.5618, 600.0)
FREQUENCIES = [0.0, 10.0, 40.0, 80.0]
#: The full analysis' MTF and mtf_only's must agree to this: both read the same pupil pairs, so they are the same numbers.
AGREEMENT = 1e-12
MTF_NAMES = ("mtf_tangential", "mtf_sagittal", "diffraction_limited_mtf_tangential", "diffraction_limited_mtf_sagittal")
LEFT_OUT = ("strehl_ratio", "encircled_radius_50", "encircled_radius_80", "diffraction_limited_encircled_radius_80")


def _two_line_singlet(field_deg: tuple[float, ...] = ()) -> dict:
    doc = _lens_project(_hyperbolic(8.0, 40.0, WAVES[0]), waist_mm=1.0, field_deg=field_deg)
    for component in doc["components"]:
        source = component.get("source_model")
        if source is None or "wavelength_nm" not in source:
            continue
        source.pop("wavelength_nm")
        source.pop("power_w")
        source["spectral_lines"] = [{"wavelength_nm": w, "power_w": p} for w, p in zip(WAVES, (0.002, 0.001))]
    return doc


@pytest.fixture(scope="module")
def results():
    # (off axis the two lines' mean directions differ, so the second line is read again on the first line's frame)
    return load_run(run(_two_line_singlet(field_deg=(2.0,))))


@pytest.fixture(scope="module")
def lossless(results):
    # (the glass's bulk loss stated, so that the lines' transmitted flux is known)
    return _variant(results)


def _curve(doc, key):
    return np.array([np.nan if v is None else v for v in doc.arrays[key]], dtype=float)


def _mtf_keys(doc):
    return [q.quantity_id for q in doc.quantities
            if q.quantity_id.rsplit(".", 1)[-1] in MTF_NAMES or q.quantity_id.rsplit(".", 1)[-1] in ("mtf_tangential", "mtf_sagittal", "otf_tangential", "otf_sagittal")]


@pytest.mark.parametrize("normalization", ["PER_LINE_DC", "TRANSMITTED_FLUX"])
def test_the_mtf_without_a_map_is_the_full_analysis_mtf(results, lossless, normalization, monkeypatch):
    results = lossless if normalization == "TRANSMITTED_FLUX" else results
    request = {"polychromatic": True, "spectral_normalization": normalization, "launch_grid": 64, "frequencies_cyc_per_mm": FREQUENCIES}
    full = results.imaging("image", request)
    # no map is made at all: any call of the Debye sum on a grid fails the analysis
    monkeypatch.setattr(imaging_module._Level, "psf_map", lambda *a, **k: pytest.fail("mtf_only made a point spread function map"))
    monkeypatch.setattr(imaging_module._Level, "psf_at", lambda *a, **k: pytest.fail("mtf_only sampled the point spread function"))
    only = results.imaging("image", {**request, "mtf_only": True})
    keys = _mtf_keys(full)
    assert {k.split("#")[0] for k in keys} == {"SRC", "FIELD1"} and any("#poly." in k for k in keys)
    for key in keys:
        a, b = full.quantity(key), only.quantity(key)
        assert (a.state, a.reason) == (b.state, b.reason) and a.state is QuantityState.KNOWN, key
        assert a.convergence.difference == pytest.approx(b.convergence.difference, abs=AGREEMENT) and a.convergence.converged == b.convergence.converged
        x, y = _curve(full, a.values_ref), _curve(only, b.values_ref)
        assert np.isfinite(x).all() and np.abs(x - y).max() <= AGREEMENT, key
    for source in ("SRC", "FIELD1"):
        for index in (0, 1):
            prefix = f"{source}#{index}."
            assert only.arrays[prefix + "psf"]["transfer"] == "PUPIL_PAIRS" and "samples" not in only.arrays[prefix + "psf"]
            for name in LEFT_OUT:
                q = only.quantity(prefix + name)
                assert (q.state, q.reason) == (QuantityState.NOT_COMPUTED, "NOT_REQUESTED") and "mtf_only" in q.message
                assert full.quantity(prefix + name).state is QuantityState.KNOWN
            # the geometric and wavefront quantities are those of the full analysis
            for name in ("opd_rms_waves", "geometric_spot_rms_radius", "image_space_na"):
                assert only.quantity(prefix + name).value == full.quantity(prefix + name).value
        model = next(m for m in only.models if m.model_id == f"{source}#0.diffraction")
        assert "window_light_share" not in {c.parameter for c in model.validity} and any("mtf_only" in a for a in model.assumptions)
    for line in only.arrays["SRC#poly.sampling"][-1]["lines"]:
        assert line["transfer"] == "PUPIL_PAIRS" and "mtf_nyquist_cyc_per_mm" not in line
    assert only.settings["request"]["mtf_only"] is True and "mtf_only" not in full.settings["request"]


def test_without_a_map_no_map_pitch_limits_the_frequencies(results):
    request = {"fields": ["SRC"], "wavelengths_nm": [WAVES[0]], "launch_grid": 64, "convergence": False}
    full = results.imaging("image", request)
    prefix = "SRC#0."
    nyquist = full.arrays[prefix + "psf"]["mtf_nyquist_cyc_per_mm"]
    cutoff = full.arrays[prefix + "psf"]["cutoff_cyc_per_mm"]
    beyond = [0.5 * cutoff, 1.1 * max(nyquist, cutoff)]
    full = results.imaging("image", {**request, "frequencies_cyc_per_mm": beyond})
    only = results.imaging("image", {**request, "frequencies_cyc_per_mm": beyond, "mtf_only": True})
    for name in MTF_NAMES:
        x, y = _curve(full, prefix + name), _curve(only, prefix + name)
        # the full analysis leaves the frequency past its map's Nyquist rate null; the pupil pairs give it: past the cut-off, none
        assert np.isnan(x[1]) and y[1] == pytest.approx(0.0, abs=1e-9)
        assert abs(x[0] - y[0]) <= AGREEMENT


def test_without_a_map_its_window_against_the_rays_period_does_not_refuse_the_mtf(results):
    # On 32 rays per axis the default window (sixteen Airy radii) is wider than half the period of the rays' spacing: the full
    # analysis refuses the diffraction quantities for its map. The pupil pairs need no window: their MTF is that of 64 rays per axis.
    request = {"fields": ["SRC"], "wavelengths_nm": [WAVES[0]], "convergence": False, "frequencies_cyc_per_mm": FREQUENCIES}
    prefix = "SRC#0."
    coarse = results.imaging("image", {**request, "launch_grid": 32})
    assert (coarse.quantity(prefix + "mtf_tangential").state, coarse.quantity(prefix + "mtf_tangential").reason) == (
        QuantityState.OUT_OF_MODEL_SCOPE, "PUPIL_UNDERSAMPLED")
    model = next(m for m in coarse.models if m.model_id == prefix + "diffraction")
    assert {c.parameter: c.within for c in model.validity}["window_half_width_over_ray_period"] is False
    only = results.imaging("image", {**request, "launch_grid": 32, "mtf_only": True})
    finer = results.imaging("image", {**request, "launch_grid": 64})
    model = next(m for m in only.models if m.model_id == prefix + "diffraction")
    assert {c.parameter for c in model.validity} == {"neighbour_phase_step_rad", "image_space_na"} and all(c.within for c in model.validity)
    for name in MTF_NAMES:
        assert only.quantity(prefix + name).state is QuantityState.KNOWN
        assert np.abs(_curve(only, prefix + name) - _curve(finer, prefix + name)).max() < 2e-3, name


def test_a_pupil_without_a_smooth_map_still_reads_its_mtf_from_the_map(results, monkeypatch):
    request = {"fields": ["SRC"], "wavelengths_nm": [WAVES[0]], "launch_grid": 32, "frequencies_cyc_per_mm": FREQUENCIES}
    monkeypatch.setattr(imaging_module._Level, "pupil", lambda self: None)
    full = results.imaging("image", request)
    only = results.imaging("image", {**request, "mtf_only": True})
    prefix = "SRC#0."
    assert only.arrays[prefix + "psf"]["transfer"] == "POINT_IMAGE_MAP" and "peak_um" not in only.arrays[prefix + "psf"]
    assert only.arrays[prefix + "psf"]["window_light_share"] == full.arrays[prefix + "psf"]["window_light_share"]
    for name in MTF_NAMES:
        assert only.quantity(prefix + name).state is QuantityState.KNOWN
        assert np.abs(_curve(full, prefix + name) - _curve(only, prefix + name)).max() <= AGREEMENT
    assert only.quantity(prefix + "strehl_ratio").state is QuantityState.NOT_COMPUTED


@pytest.mark.parametrize("extra", [{"include_psf_map": True}, {"polychromatic": True, "polychromatic_psf": True}, {"diffraction": False}])
def test_mtf_only_refuses_what_needs_a_map(results, extra):
    with pytest.raises(ImagingError, match="mtf_only"):
        results.imaging("image", {"mtf_only": True, **extra})


def test_through_focus_reads_the_same_mtf_without_a_map(results):
    imaging = {"fields": ["SRC"], "wavelengths_nm": [WAVES[0]], "launch_grid": 32, "frequencies_cyc_per_mm": [10.0, 40.0]}
    reports = [results.through_focus_imaging("image", {"focus_offsets_mm": [-0.05, 0.05], "imaging": {**imaging, "mtf_only": only}})
               for only in (False, True)]
    for full, only in zip(*(report["positions"] for report in reports), strict=True):
        assert full["status"] == only["status"] == "AVAILABLE"
        for name in MTF_NAMES:
            a, b = (np.array(position["analysis"]["arrays"]["SRC#0." + name], dtype=float) for position in (full, only))
            assert np.abs(a - b).max() <= AGREEMENT
        assert {q["quantity_id"]: q["state"] for q in only["analysis"]["quantities"]}["SRC#0.strehl_ratio"] == "NOT_COMPUTED"
