"""The point spread function of a source's lines together (``polychromatic_psf``), against closed forms and against its own transfer function."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import optimize, special

from os_optics.cli_imaging import imaging_summary
from os_optics.contracts.imaging import ImagingRequestV1
from os_optics.errors.status import QuantityState
from os_optics.results import ImagingError, load_run
from os_optics.results.imaging_otf import map_transfer

from local_helpers import run
from test_imaging_polychromatic import POLY, WAVES, _ideal_trace, _two_line_singlet
from test_imaging_throughput import WAVES as THREE
from test_imaging_throughput import _dc, _pupils, _transmission, _variant
from test_imaging_throughput import _project as _three_line_singlet

SINE = 0.0625
F = [0.0, 5.0, 25.0, 50.0, 100.0]
STATED = {"polychromatic": True, "polychromatic_psf": True, "launch_grid": 128, "launch_radius_beam_radii": 1, "convergence": False,
          "frequencies_cyc_per_mm": F}


@pytest.fixture(scope="module")
def results():
    return load_run(run(_two_line_singlet()))


@pytest.fixture(scope="module")
def three():
    return load_run(run(_three_line_singlet()))


def _airy(wavelength_nm, x_um, y_um, sine=SINE):
    """The point spread function (1/um^2) of a uniformly filled round pupil, of unit integral over the plane."""

    k = 2.0 * math.pi * sine / (wavelength_nm * 1e-3)
    r = np.maximum(k * np.hypot(x_um, y_um), 1e-9)
    return k * k / (4.0 * math.pi) * (2.0 * special.j1(r) / r) ** 2


def _grid(doc):
    x = np.array(doc.arrays[POLY + "psf"]["axis_um"])
    return np.meshgrid(x, x)


def _transform(doc):
    """Both transfer functions of the archived map, with its light beyond the map."""

    record = doc.arrays[POLY + "psf"]
    image, x = np.array(record["map_per_um2"]), np.array(record["axis_um"])
    pitch = x[1] - x[0]
    return [map_transfer(image.sum(axis=k) * pitch * pitch, x / 1e3, record["half_width_um"] / 1e3, np.array(F)) for k in (0, 1)]


def _otf(doc):
    return [np.array([complex(*p) for p in doc.arrays[POLY + "otf_" + d]]) for d in ("tangential", "sagittal")]


def test_the_map_is_the_weighted_sum_of_the_lines_about_one_point(monkeypatch, results):
    """Two focused lines of weights 2 and 1, the second 10 um off along the tangential axis."""

    _ideal_trace(monkeypatch, shift_mm=0.010)
    doc = results.imaging("image", STATED)
    record = doc.arrays[POLY + "psf"]
    x, y = _grid(doc)
    expected = (2.0 * _airy(WAVES[0], x, y) + _airy(WAVES[1], x - 10.0, y)) / 3.0
    image = np.array(record["map_per_um2"])
    assert np.abs(image - expected).max() < 0.01 * expected.max()
    q = doc.quantity(POLY + "psf")
    assert q.state is QuantityState.KNOWN and q.values_ref == POLY + "psf" and q.scope.wavelength_nm is None
    assert record["peak_um"] == pytest.approx([0.0, 0.0], abs=0.1) and 0.97 < record["window_light_share"][0] < 1.0
    # The lines' own maps do not hold the displacement, and the common one reaches past the displaced line.
    own = doc.arrays[POLY + "sampling"][0]["lines"]
    assert own[1]["offset_um"] == pytest.approx([10.0, 0.0])
    assert record["half_width_um"] == pytest.approx(max(line["half_width_um"] for line in own) + 10.0)
    assert "psf_map" not in doc.settings["request"] and doc.analysis_version == "1.5"
    text = {line.split()[0]: line for line in imaging_summary(doc).splitlines()}
    assert f" {record['samples'] ** 2} pts" in text[POLY + "psf"]


@pytest.mark.parametrize("reference", ["CENTROID", "CHIEF"])
def test_its_fourier_transform_is_the_combined_transfer(monkeypatch, results, reference):
    _ideal_trace(monkeypatch, shift_mm=0.006, obstruction=0.35)
    doc = results.imaging("image", {**STATED, "reference": reference})
    assert min(abs(v) for v in _otf(doc)[0]) < 0.5
    for own, combined in zip(_transform(doc), _otf(doc), strict=True):
        assert np.abs(own - combined).max() < 1.5e-3


def test_transmitted_flux_weighs_the_image_as_it_weighs_the_transfer(monkeypatch, three):
    _pupils(monkeypatch, [{"transmission": 0.9}, {"transmission": 0.0}, {"transmission": 0.3, "shift_mm": (0.0, 0.007), "sine": 0.05}])
    doc = three.imaging("image", {**STATED, "spectral_normalization": "TRANSMITTED_FLUX", "spectral_weights": [1, 5, 2],
                                  "wavelengths_nm": list(THREE)})
    dc = np.array(_dc(doc))
    assert dc[1] == 0.0
    share = dc * [1, 5, 2] / (dc * [1, 5, 2]).sum()
    x, y = _grid(doc)
    expected = share[0] * _airy(THREE[0], x, y) + share[2] * _airy(THREE[2], x, y - 7.0, sine=0.05)
    assert np.abs(np.array(doc.arrays[POLY + "psf"]["map_per_um2"]) - expected).max() < 0.01 * expected.max()
    for own, combined in zip(_transform(doc), _otf(doc), strict=True):
        assert np.abs(own - combined).max() < 1.5e-3


def test_encircled_energy_of_the_combination(monkeypatch, results):
    _ideal_trace(monkeypatch)
    doc = results.imaging("image", STATED)

    def within(radius_um):
        v = [2.0 * math.pi * SINE * radius_um / (w * 1e-3) for w in WAVES]
        each = [1.0 - special.j0(x) ** 2 - special.j1(x) ** 2 for x in v]
        return (2.0 * each[0] + each[1]) / 3.0

    curve = doc.arrays[POLY + "encircled_energy"]
    assert np.abs(np.array(curve["fraction"]) - [within(r) for r in curve["radius_um"]]).max() < 5e-3
    for name, share in (("encircled_radius_50", 0.5), ("encircled_radius_80", 0.8)):
        q = doc.quantity(POLY + name)
        assert q.state is QuantityState.KNOWN and q.unit == "um"
        assert q.value == pytest.approx(optimize.brentq(lambda r: within(r) - share, 0.1, 40.0), rel=0.01)


def test_a_real_lens_states_convergence_and_leaves_the_other_results_alone(results):
    asked = {"polychromatic": True, "launch_grid": 48}
    plain, doc = results.imaging("image", asked), results.imaging("image", {**asked, "polychromatic_psf": True})
    added = {POLY + name for name in ("psf", "encircled_radius_50", "encircled_radius_80", "encircled_energy")}
    assert [q for q in doc.quantities if q.quantity_id not in added] == list(plain.quantities)
    assert {k: v for k, v in doc.arrays.items() if k not in added} == plain.arrays and added - doc.arrays.keys() == {
        POLY + "encircled_radius_50", POLY + "encircled_radius_80"}
    assert len(doc.arrays[POLY + "psf"]["window_light_share"]) == 2
    for name in ("psf", "encircled_radius_50", "encircled_radius_80"):
        q = doc.quantity(POLY + name)
        assert q.state is QuantityState.KNOWN and q.convergence.converged, (name, q.convergence)
    lines = [doc.quantity(f"SRC#{i}.encircled_radius_80").value for i in (0, 1)]
    assert min(lines) < doc.quantity(POLY + "encircled_radius_80").value < 1.05 * max(lines)


def test_absorption_that_differs_between_the_lines_keeps_map_and_transfer_together(three):
    lens = _variant(three, glass={"absorption_coefficient_per_mm": 0.0}, coating=_transmission((0.9, 0.2, 0.6)))
    doc = lens.imaging("image", {**STATED, "launch_grid": 96, "launch_radius_beam_radii": None, "spectral_normalization": "TRANSMITTED_FLUX"})
    assert doc.quantity(POLY + "psf").state is QuantityState.KNOWN
    for own, combined in zip(_transform(doc), _otf(doc), strict=True):
        assert np.abs(own - combined).max() < 1.5e-3


def test_what_cannot_be_stated_says_why(monkeypatch, results):
    names = ("psf", "encircled_radius_50", "encircled_radius_80")
    _ideal_trace(monkeypatch, missing=1)
    doc = results.imaging("image", STATED)
    for name in names:
        q = doc.quantity(POLY + name)
        assert (q.state, q.reason, q.values_ref, q.value) == (QuantityState.UNKNOWN, "NO_ARRIVAL", None, None)
    assert POLY + "psf" not in doc.arrays
    # The second line lies on the rim of a map stated too narrow for both. The map is still the image, its energy is not all there.
    _ideal_trace(monkeypatch, shift_mm=0.060)
    doc = results.imaging("image", {**STATED, "psf_half_width_um": 60.0})
    assert doc.quantity(POLY + "mtf_tangential").state is QuantityState.KNOWN
    assert doc.quantity(POLY + "psf").state is QuantityState.KNOWN and doc.arrays[POLY + "psf"]["window_light_share"][0] < 0.95
    assert doc.quantity(POLY + "encircled_radius_80").reason == "PSF_WINDOW_TOO_SMALL"
    # Lines far apart need a map wider than the ray spacing allows.
    _ideal_trace(monkeypatch, shift_mm=0.300)
    doc = results.imaging("image", {**STATED, "launch_grid": 48})
    assert doc.quantity(POLY + "mtf_tangential").state is QuantityState.KNOWN
    assert {doc.quantity(POLY + name).reason for name in names} == {"PUPIL_UNDERSAMPLED"}
    # No requested frequency is resolved. The image does not depend on them.
    _ideal_trace(monkeypatch)
    doc = results.imaging("image", {**STATED, "frequencies_cyc_per_mm": [1000]})
    assert doc.quantity(POLY + "mtf_tangential").reason == "BEYOND_NYQUIST" and doc.quantity(POLY + "psf").state is QuantityState.KNOWN


def test_the_request(results):
    with pytest.raises(ImagingError, match="polychromatic_psf needs polychromatic"):
        results.imaging("image", {"polychromatic_psf": True})
    assert not {"polychromatic_psf", "image_plane"} & ImagingRequestV1().model_dump(mode="json").keys()
    assert ImagingRequestV1(polychromatic=True, polychromatic_psf=True).model_dump(mode="json")["polychromatic_psf"] is True
