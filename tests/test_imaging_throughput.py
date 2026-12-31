"""Spectral transfer weighted by the light each line brings to the plane: sum(w D H) / sum(w D), modulus last.

The references are the hand-calculated three-line sum, the overlap of circular pupils, a weighted sum of point images that is
Fourier transformed here, and the thickness of an absorbing lens integrated over its aperture."""

from __future__ import annotations

import copy
import importlib
import json
import math

import numpy as np
import pytest
from scipy import integrate, optimize

from os_optics import validate
from os_optics.contracts.request import ValidationRequest
from os_optics.errors.status import QuantityState
from os_optics.results import ImagingError, RunResults, load_run
from os_optics.results.imaging_otf import combine_transfer
from os_optics.results.imaging_trace import FieldRays, launch_grid, trace_fields

from local_helpers import run
from test_imaging import _hyperbolic, _lens_project, _nbk7
from test_imaging_polychromatic import _overlap

POLY = "SRC#poly."
WAVES = (486.13, 587.5618, 656.27)
WEIGHTS = (0.25, 0.5, 0.25)
FLUX = {"polychromatic": True, "spectral_normalization": "TRANSMITTED_FLUX", "launch_grid": 32, "psf_samples": 64,
        "psf_half_width_um": 55, "launch_radius_beam_radii": 1}
AXES = ("tangential", "sagittal")


def _project(waves=WAVES, weights=WEIGHTS, thickness=3.0):
    text = _hyperbolic(8.0, 40.0, 587.5618).replace("flat front,inf,3,", f"flat front,inf,{thickness:g},")
    doc = _lens_project(text, waist_mm=1.0)
    source = doc["components"][0]["source_model"]
    source.pop("wavelength_nm")
    source.pop("power_w")
    source["spectral_lines"] = [{"wavelength_nm": w, "power_w": p * 1e-3} for w, p in zip(waves, weights, strict=True)]
    return doc


@pytest.fixture(scope="module")
def results():
    return load_run(run(_project()))


def _variant(results, *, glass=None, coating=None, source=None):
    """The run's own Engine request with another lens glass, rear coating or source."""

    base = copy.deepcopy(results.request)
    base["project"]["materials"][1].update(glass if glass is not None else {"absorption_coefficient_per_mm": 0.0})
    if coating is not None:
        base["project"]["components"][-1]["surfaces"][-1]["interaction"]["coating"] = coating
    base["project"]["components"][0]["source"].update(source or {})
    request = ValidationRequest.model_validate(base)
    return RunResults(result=validate(request), request=request.model_dump(mode="json"))


def _transmission(values):
    """A coating whose transmission is ``values`` at the three lines."""

    rows = [[v, v] for v in values]
    return {"kind": "tabulated", "wavelength_nm": WAVES, "aoi_deg": [0, 90], "transmittance_s": rows, "transmittance_p": rows,
            "reflectance_s": [[0, 0]] * 3, "reflectance_p": [[0, 0]] * 3}


def _pupils(monkeypatch, lines, dark_grids=(), unknown_grids=()):
    """Exact circular pupils at three wavelengths, focused at chosen points of one plane with chosen transmissions."""

    def trace(results, monitor, source, preferred, count, radius, crossing):
        grid = launch_grid(count, radius)
        x, y = grid.offsets.T / radius
        out = {}
        for i, (wavelength, line) in enumerate(zip(WAVES, lines, strict=True)):
            sine = line.get("sine", 0.0625)
            directions = np.column_stack((np.sqrt(1.0 - sine**2 * (x * x + y * y)), sine * x, sine * y))
            centre = np.array([0.0, *line.get("shift_mm", (0.0, 0.0))])
            transmission = line.get("transmission", 1.0)
            share = np.broadcast_to(transmission(x, y) if callable(transmission) else transmission, x.shape).astype(float)
            out[wavelength] = FieldRays(
                source_id=source, wavelength_nm=wavelength, path_id=f"{source}#{i}", crossing_index=0, crossings=1, grid=grid,
                arrived=np.ones(len(x), dtype=bool), points=np.tile(centre, (len(x), 1)), directions=directions,
                opl=np.full(len(x), 42.0 + 0.37 * i), opl_defined=True, chief_point=centre, chief_direction=np.array([1.0, 0.0, 0.0]),
                previous_point=centre - [40.0, 0.0, 0.0], medium_index=1.0, source_jones=np.array([1.0, 0.0], dtype=complex),
                path_power_W=123.0 * i, irradiance=share * (count not in dark_grids),
                launch_cell_mm2=(grid.step * line.get("radius_mm", 1.0)) ** 2,
                unknown_transmission=("BULK_LOSS_NOT_ESTABLISHED", "glass") if count in unknown_grids and i == 1 else None)
        return out

    monkeypatch.setattr(importlib.import_module("os_optics.results.imaging"), "_trace", trace)


def _complex(pairs):
    return np.array([complex(*p) for p in pairs])


def _dc(doc, level=-1):
    return [line["transmitted_dc_mm2"] for line in doc.arrays[POLY + "sampling"][level]["lines"]]


def _shares(doc, level=-1):
    return [line["effective_weight"] for line in doc.arrays[POLY + "sampling"][level]["lines"]]


def _assert_withheld(doc, reason, state):
    for kind in ("otf", "mtf"):
        for axis in AXES:
            q = doc.quantity(f"{POLY}{kind}_{axis}")
            assert (q.state, q.reason, q.values_ref) == (state, reason, None) and q.quantity_id not in doc.arrays


# ------------------------------------------------------------------------------------------------------ the sum itself


def test_the_sum_weighs_each_line_by_its_transmitted_flux_before_the_modulus():
    lines = np.array([0.6, -0.2, 0.6])
    assert combine_transfer(WEIGHTS, (1, 0.5, 1), lines) == pytest.approx(1 / 3, abs=1e-15)
    assert combine_transfer(WEIGHTS, (1, 1, 1), lines) == pytest.approx(0.2, abs=1e-15)
    curves = np.array([[[1, 0.5j], [1, 0.2]], [[1, -0.5j], [1, 0.4]], [[7, 9j], [3, 4]]])
    combined = combine_transfer((1, 2, 5), (2, 1, 0), curves)  # equal flux, and a dark line with any finite transfer
    assert combined == pytest.approx(np.array([[1, 0], [1, 0.3]]), abs=1e-15)


@pytest.mark.parametrize("scale", [1e-300, 1e-9, 7.0, 1e300])
def test_a_common_rescaling_of_either_factor_leaves_the_sum(scale):
    lines, dc = np.array([0.6, -0.2j, 0.6]), np.array([1, 0.5, 1])
    expected = combine_transfer(WEIGHTS, dc, lines)
    assert combine_transfer(scale * np.array(WEIGHTS), dc, lines) == pytest.approx(expected, rel=1e-12)
    assert combine_transfer(WEIGHTS, scale * dc, lines) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("weights, dc", [((1, 1), (0, 0)), ((0, 0), (1, 1)), ((1, 0), (0, 1))])
def test_no_flux_has_no_transfer(weights, dc):
    with pytest.raises(ValueError, match="no spectral line transmits flux"):
        combine_transfer(weights, dc, np.ones((2, 4)))


@pytest.mark.parametrize("weights, dc, lines", [
    ((1, -1), (1, 1), (1, 1)), ((1, 1), (1, math.nan), (1, 1)), ((1, math.inf), (1, 1), (1, 1)), ((1, 1), (1, 1), (1, math.nan)),
    ((1, 1), (1, 1, 1), (1, 1)), ((1, 1), (1, 1), (1, 1, 1)), ((), (), ()), (1, 1, 1)])
def test_inputs_without_a_physical_meaning_are_refused(weights, dc, lines):
    with pytest.raises(ValueError):
        combine_transfer(weights, dc, lines)


# ------------------------------------------------------------------------------------------------------ exact pupils


def _sine(wavelength_nm, frequency, transfer):
    """The pupil sine at which a uniform disc has this OTF."""

    shear = optimize.brentq(lambda d: _overlap(1, 1, d) / math.pi - transfer, 0.0, 2.0)
    return frequency * wavelength_nm * 1e-6 / shear


@pytest.mark.parametrize("axis", [0, 1])
def test_the_report_gives_one_third_for_the_three_line_example(monkeypatch, results, axis):
    f = 50.0
    shift = [0.0, 0.0]
    shift[axis] = 0.5 / f  # half a period: the green line's transfer 0.2 becomes -0.2
    lines = [{"sine": _sine(WAVES[0], f, 0.6)}, {"sine": _sine(WAVES[1], f, 0.2), "shift_mm": shift}, {"sine": _sine(WAVES[2], f, 0.6)}]
    settings = {**FLUX, "launch_grid": 48, "frequencies_cyc_per_mm": [0, f], "psf_half_width_um": 120, "psf_samples": 128}
    seen = {}
    for green in (0.5, 1.0):
        lines[1]["transmission"] = green
        _pupils(monkeypatch, lines)
        doc = results.imaging("image", settings)
        q = doc.quantity(f"{POLY}mtf_{AXES[axis]}")
        assert q.state is QuantityState.KNOWN and q.convergence.converged
        seen[green] = doc.arrays[q.values_ref]
        assert seen[green][0] == 1.0
        assert _dc(doc) == pytest.approx([math.pi, green * math.pi, math.pi], rel=2e-3)
        assert _shares(doc) == pytest.approx(np.multiply(WEIGHTS, (1, green, 1)) / np.dot(WEIGHTS, (1, green, 1)))
        own = results.imaging("image", {**settings, "spectral_normalization": "PER_LINE_DC"})
        assert own.arrays[q.values_ref][1] == pytest.approx(0.2, abs=0.01)
    assert seen[0.5][1] == pytest.approx(1 / 3, abs=0.01)
    assert seen[1.0][1] == pytest.approx(0.2, abs=0.01)


def test_equal_fluxes_half_a_period_apart_cancel_only_along_their_shift(monkeypatch, results):
    f = 50.0
    # Weights 1 : 2 with transmissions 1 : 1/2 carry the same flux. The third line is dark. A lone line in its place has contrast.
    _pupils(monkeypatch, [{}, {"shift_mm": (0.5 / f, 0.0), "transmission": 0.5}, {"transmission": 0.0}])
    doc = results.imaging("image", {**FLUX, "convergence": False, "frequencies_cyc_per_mm": [0, f]})
    line = doc.arrays[POLY + "sampling"][0]["lines"]
    assert abs(_complex(line[0]["otf_tangential"])[1] + _complex(line[1]["otf_tangential"])[1]) < 0.1
    first, second = (abs(_complex(row["otf_tangential"])[1]) for row in line[:2])
    assert doc.arrays[POLY + "mtf_tangential"][1] == pytest.approx(abs(first - second) / 2, abs=2e-3)
    assert doc.arrays[POLY + "mtf_sagittal"][1] > 0.5
    # the dark line has no curve of its own and takes no weight
    assert line[2]["transmitted_dc_mm2"] == 0.0 == line[2]["effective_weight"] and "otf_tangential" not in line[2]


def test_a_dark_line_leaves_the_others_and_all_dark_lines_leave_nothing(monkeypatch, results):
    settings = {**FLUX, "frequencies_cyc_per_mm": [0, 25, 50]}
    _pupils(monkeypatch, [{"transmission": 0.0}, {"transmission": 0.7}, {"transmission": 0.0}])
    doc = results.imaging("image", settings)
    q = doc.quantity(POLY + "mtf_sagittal")
    assert q.state is QuantityState.KNOWN and q.convergence.converged and _shares(doc) == [0.0, 1.0, 0.0]
    dark = doc.quantity("SRC#0.geometric_mtf_sagittal")
    assert dark.reason == "NO_LIGHT_ON_PUPIL" and dark.values_ref is None
    alone = results.imaging("image", {**settings, "wavelengths_nm": [WAVES[1]]})
    assert doc.arrays[q.values_ref] == pytest.approx(alone.arrays[q.values_ref], abs=1e-12)
    # the older sum has no value for a line without light and stays withheld
    _assert_withheld(results.imaging("image", {**settings, "spectral_normalization": "PER_LINE_DC"}),
                     "NO_LIGHT_ON_PUPIL", QuantityState.OUT_OF_MODEL_SCOPE)
    _pupils(monkeypatch, [{"transmission": 0.0}] * 3)
    empty = results.imaging("image", settings)
    _assert_withheld(empty, "NO_TRANSMITTED_FLUX", QuantityState.NOT_APPLICABLE)
    assert _dc(empty) == [0.0, 0.0, 0.0]


def test_a_coarse_grid_without_flux_data_gives_no_convergence_claim(monkeypatch, results):
    for case in ({"dark_grids": (32,)}, {"unknown_grids": (32,)}):
        _pupils(monkeypatch, [{}, {}, {}], **case)
        q = results.imaging("image", FLUX).quantity(POLY + "mtf_tangential")
        assert q.state is QuantityState.KNOWN and q.convergence.converged is False and q.convergence.difference is None
    _pupils(monkeypatch, [{}, {}, {}], unknown_grids=(64,))
    _assert_withheld(results.imaging("image", FLUX), "BULK_LOSS_NOT_ESTABLISHED", QuantityState.UNKNOWN)


def test_a_common_transmission_or_weight_factor_changes_no_curve(monkeypatch, results):
    settings = {**FLUX, "convergence": False, "wavelengths_nm": WAVES, "frequencies_cyc_per_mm": [0, 25, 50, 75]}

    def curves(scale_t, scale_w):
        _pupils(monkeypatch, [{"transmission": scale_t * t, "shift_mm": (s, -s)} for t, s in ((1, 0), (0.5, 0.004), (0.8, 0.007))])
        doc = results.imaging("image", {**settings, "spectral_weights": [scale_w * w for w in WEIGHTS]})
        return np.array([_complex(doc.arrays[POLY + "otf_" + axis]) for axis in AXES])

    reference = curves(1.0, 1.0)
    assert np.abs(reference.imag).max() > 0.05
    for scales in ((1e-6, 1.0), (1.0, 1e150)):
        assert np.abs(curves(*scales) - reference).max() < 1e-12


def test_a_line_launched_over_a_larger_area_brings_more_light(monkeypatch, results):
    # Offsets count beam radii. The same grid spans four times the area for a beam twice as wide.
    _pupils(monkeypatch, [{}, {"radius_mm": 2.0}, {}])
    doc = results.imaging("image", {**FLUX, "convergence": False})
    assert _dc(doc)[1] == pytest.approx(4 * _dc(doc)[0]) and _dc(doc)[0] == pytest.approx(math.pi, rel=0.02)
    assert _shares(doc) == pytest.approx([0.1, 0.8, 0.1])


def _point_image(wavelength_nm, sine, transmission, shift_mm, x):
    """Irradiance per unit incident irradiance about a perfect focus: the squared Fourier sum of the pupil field, on the points
    ``x`` by ``x`` of the shared plane. Its integral is the transmitted launch area (unit pupil radius)."""

    p = (np.arange(160) + 0.5) / 80 - 1
    px, py = np.meshgrid(p, p, indexing="ij")
    field = np.sqrt(np.where(px**2 + py**2 <= 1, transmission(px, py), 0.0)) * (p[1] - p[0]) ** 2 * sine / (wavelength_nm * 1e-6)
    k = 2 * math.pi * sine / (wavelength_nm * 1e-6)
    along = np.exp(1j * k * np.outer(x - shift_mm[0], p))
    across = np.exp(1j * k * np.outer(p, x - shift_mm[1]))
    return np.abs(along @ field @ across) ** 2


def test_the_curves_are_the_fourier_transform_of_the_summed_physical_image(monkeypatch, results):
    lines = [
        {"sine": 0.05, "shift_mm": (0.0, 0.0), "transmission": lambda x, y: 0.9 - 0.3 * x},
        {"sine": 0.06, "shift_mm": (0.005, -0.002), "transmission": lambda x, y: 0.25 + 0.2 * y},
        {"sine": 0.055, "shift_mm": (-0.004, 0.006), "transmission": lambda x, y: 0.3 + 0.6 * (x * x + y * y)},
    ]
    _pupils(monkeypatch, lines)
    f = np.array([0.0, 20.0, 40.0, 60.0, 80.0, 100.0])
    settings = {**FLUX, "launch_grid": 48, "psf_half_width_um": 100, "psf_samples": 128, "frequencies_cyc_per_mm": f.tolist()}
    doc = results.imaging("image", settings)
    weights_only = results.imaging("image", {**settings, "spectral_normalization": "PER_LINE_DC", "convergence": False})
    x = np.arange(-400, 401) * 5e-4  # +-0.2 mm
    image = sum(w * _point_image(wave, x=x, **line) for w, wave, line in zip(WEIGHTS, WAVES, lines, strict=True))
    flux = image.sum() * 2.5e-7
    assert np.dot(WEIGHTS, _dc(doc)) == pytest.approx(flux, rel=0.01)
    for axis, spread in zip(AXES, (image.sum(axis=1), image.sum(axis=0)), strict=True):
        expected = np.exp(-2j * math.pi * np.outer(f, x)) @ spread / spread.sum()
        # The frame starts at the first line's image, which lies at the reference origin.
        assert np.abs(_complex(doc.arrays[POLY + "otf_" + axis]) - expected).max() < 0.012, axis
        assert np.abs(np.array(doc.arrays[POLY + "mtf_" + axis]) - np.abs(expected)).max() < 0.012, axis
        assert np.abs(_complex(weights_only.arrays[POLY + "otf_" + axis]) - expected).max() > 0.03


# ------------------------------------------------------------------------------------------------------ traced lenses


def test_the_option_names_itself_and_leaves_the_default_document(results):
    lossless = _variant(results)
    settings = {k: v for k, v in FLUX.items() if k not in ("spectral_normalization", "launch_radius_beam_radii")}
    default = lossless.imaging("image", settings)
    stated = lossless.imaging("image", {**settings, "spectral_normalization": "PER_LINE_DC"})
    assert stated.model_dump(mode="json") == default.model_dump(mode="json")
    assert "TRANSMITTED" not in json.dumps(default.model_dump(mode="json")) and "transmitted" not in json.dumps(default.arrays)
    flux = lossless.imaging("image", {**settings, "spectral_normalization": "TRANSMITTED_FLUX"})
    assert (default.analysis_version, flux.analysis_version) == ("1.3", "1.4")
    assert default.identity.physical.settings_hash != flux.identity.physical.settings_hash
    spectrum = flux.arrays[POLY + "spectrum"]
    assert spectrum["normalization"] == "TRANSMITTED_FLUX" and "mm^2" in spectrum["transmitted_dc_reference"]
    # the individual lines are the same in both
    assert [q for q in flux.quantities if not q.quantity_id.startswith(POLY)] == [
        q for q in default.quantities if not q.quantity_id.startswith(POLY)]
    with pytest.raises(ImagingError, match="needs polychromatic true"):
        lossless.imaging("image", {"spectral_normalization": "TRANSMITTED_FLUX"})


def test_source_power_enters_once_through_the_weights(results):
    settings = {**FLUX, "launch_radius_beam_radii": None, "launch_grid": 48, "convergence": False}
    lossless = _variant(results).imaging("image", settings)
    brighter = _variant(results, source={"power_W": 5.0}).imaging("image", settings)
    assert _dc(brighter) == _dc(lossless) and _shares(brighter) == pytest.approx(_shares(lossless), rel=1e-12)
    assert _complex(brighter.arrays[POLY + "otf_tangential"]) == pytest.approx(_complex(lossless.arrays[POLY + "otf_tangential"]))
    # The rim bounds the pupil, so a beam 2.5 times as wide meets the same area of glass, to about half a cell at the rim of
    # a 48-ray grid.
    wider = _variant(results, source={"waist_radius_x_mm": 2.5, "waist_radius_y_mm": 2.5}).imaging("image", settings)
    assert _dc(wider) == pytest.approx(_dc(lossless), rel=0.015)
    # nearly equal transmissions leave the incident weights
    assert _shares(lossless) == pytest.approx(WEIGHTS, rel=2e-3)


def test_undeclared_or_uncovered_bulk_loss_is_never_taken_as_lossless(results):
    settings = {**FLUX, "launch_radius_beam_radii": None, "launch_grid": 48, "convergence": False}
    unstated = results.imaging("image", settings)
    _assert_withheld(unstated, "BULK_LOSS_NOT_ESTABLISHED", QuantityState.UNKNOWN)
    assert "N-BK7" in unstated.quantity(POLY + "mtf_tangential").message
    # data for the two shorter lines only
    loss = {"kind": "internal_transmittance", "wavelength_nm": [480, 600], "internal_transmittance": [0.9, 0.9], "thickness_mm": [10, 10]}
    partly = _variant(results, glass={"bulk_loss": loss})
    _assert_withheld(partly.imaging("image", settings), "BULK_LOSS_NOT_ESTABLISHED", QuantityState.UNKNOWN)
    assert partly.imaging("image", {**settings, "spectral_normalization": "PER_LINE_DC"}).quantity(POLY + "mtf_tangential").values_ref
    covered = partly.imaging("image", {**settings, "wavelengths_nm": WAVES[:2]})
    assert covered.quantity(POLY + "mtf_tangential").state is QuantityState.KNOWN


def test_a_coating_that_blocks_a_line_makes_it_dark(monkeypatch, results):
    settings = {**FLUX, "launch_radius_beam_radii": None, "launch_grid": 48, "fields": ["SRC"], "convergence": False}
    for blocked in (0, 2):
        filtered = _variant(results, coating=_transmission([0.0 if i == blocked else 0.8 for i in range(3)]))
        assert [p.termination for p in filtered.result.paths].count("ZERO_POWER") == 1
        doc = filtered.imaging("image", settings)
        assert doc.quantity(POLY + "mtf_tangential").state is QuantityState.KNOWN
        assert doc.quantity(f"SRC#{blocked}.field").reason == "NO_ARRIVAL"
        line = doc.arrays[POLY + "sampling"][0]["lines"][blocked]
        assert (line["transmitted_dc_mm2"], line["effective_weight"], line["extinguished_at"]) == (0.0, 0.0, "LENS/L1-S2")
        assert sum(_shares(doc)) == pytest.approx(1.0)
        weights_only = filtered.imaging("image", {**settings, "spectral_normalization": "PER_LINE_DC"})
        _assert_withheld(weights_only, "NO_ARRIVAL", QuantityState.UNKNOWN)
    # A finding on that lens whose light reaches no plane may concern the blocked line, whose darkness is then not established.
    monkeypatch.setattr(RunResults, "_scope_findings", lambda self: [{"instance_id": "LENS", "code": "MODEL_WAVELENGTH_OUTSIDE_BAND"}])
    _assert_withheld(filtered.imaging("image", settings), "NO_ARRIVAL", QuantityState.UNKNOWN)
    monkeypatch.undo()
    black = _variant(results, coating=_transmission([0.0, 0.0, 0.0])).imaging("image", settings)
    _assert_withheld(black, "NO_TRANSMITTED_FLUX", QuantityState.NOT_APPLICABLE)


def test_both_polarization_components_of_unpolarized_light_count_once(results):
    settings = {**FLUX, "launch_radius_beam_radii": None, "launch_grid": 48, "fields": ["SRC"], "convergence": False}
    coating = _transmission([0.8, 0.0, 0.4])
    polarized, unpolarized = (_variant(results, coating=coating, source=source).imaging("image", settings)
                              for source in ({}, {"degree_of_polarization": 0.0}))
    assert unpolarized.quantity(POLY + "mtf_tangential").state is QuantityState.KNOWN
    assert _dc(unpolarized) == pytest.approx(_dc(polarized), rel=1e-4) and _dc(unpolarized)[1] == 0.0
    assert _dc(unpolarized)[2] == pytest.approx(_dc(unpolarized)[0] / 2, rel=2e-3)


def test_the_launch_area_uses_each_line_s_own_beam_radius(results):
    # 0.02 mm waist 300 mm before the source plane: the beam there spreads with the wavelength.
    waist, distance = 0.02, 300.0
    source = {"waist_radius_x_mm": waist, "waist_radius_y_mm": 1.5 * waist, "waist_position_z_mm": -distance}
    wide = _variant(results, source=source)
    grid = launch_grid(24, 0.5)
    rays = trace_fields(wide.request, "image", {"SRC"}, {}, grid, None)
    cells = []
    for wave in WAVES:
        lam = wave * 1e-6
        radius = [w0 * math.hypot(1.0, distance * lam / (math.pi * w0**2)) for w0 in (waist, 1.5 * waist)]
        assert rays[("SRC", wave)].launch_cell_mm2 == pytest.approx(grid.step**2 * radius[0] * radius[1], rel=1e-9)
        cells.append(rays[("SRC", wave)].launch_cell_mm2)
    assert cells[2] / cells[0] == pytest.approx((WAVES[2] / WAVES[0]) ** 2, rel=0.01)
    field = rays[("SRC", WAVES[0])]
    assert field.transmitted_area_mm2 == pytest.approx(cells[0] * field.irradiance[field.arrived].sum())


def test_an_absorbing_lens_matches_its_own_thickness_ray_by_ray(results):
    """A plano-hyperbolic lens, 0.4 mm thick on axis and 0.24 mm at its rim, that absorbs each line differently.

    Straight rays cross L(r) = 0.4 + z(r) of glass. The pupil field is sqrt(T(r) exp(-alpha L(r))), its square integrated over the
    aperture is the DC, and the OTF is its normalized autocorrelation."""

    n, focal, a, thickness = _nbk7(587.5618), 40.0, 2.5, 0.4
    alpha = np.array([12.0, 1.0, 5.0])  # per mm
    glass = {"kind": "constant", "material_id": "project:N-BK7", "refractive_index": n, "valid_wavelength_nm": [300, 2500],
             "bulk_loss": {"kind": "internal_transmittance", "wavelength_nm": WAVES, "thickness_mm": [0.5] * 3,
                           "internal_transmittance": np.exp(-0.5 * alpha).tolist()}}
    thin = load_run(run(_project(thickness=thickness)))
    base = copy.deepcopy(thin.request)
    base["project"]["materials"][1] = glass
    request = ValidationRequest.model_validate(base)
    lens = RunResults(result=validate(request), request=request.model_dump(mode="json"))

    c, k = -1.0 / ((n - 1.0) * focal), -n * n

    def share(r, absorb):
        root = np.sqrt(1.0 - (1.0 + k) * c * c * r * r)
        length = thickness + c * r * r / (1.0 + root)
        cos_in = 1.0 / np.sqrt(1.0 + (c * r / root) ** 2)
        cos_out = np.sqrt(1.0 - n * n * (1.0 - cos_in**2))
        rs = (n * cos_in - cos_out) / (n * cos_in + cos_out)
        rp = (cos_in - n * cos_out) / (cos_in + n * cos_out)
        front = 4 * n / (n + 1) ** 2
        return front * (1.0 - 0.5 * (rs**2 + rp**2)) * np.exp(-absorb * length)

    dc = np.array([2 * math.pi * integrate.quad(lambda r, m=m: r * share(r, m), 0.0, a)[0] for m in alpha])
    f = np.array([0.0, 25.0, 50.0, 100.0])
    # (a wide map: the light beyond it is missing from the low frequencies)
    doc = lens.imaging("image", {**FLUX, "launch_radius_beam_radii": None, "launch_grid": 96, "psf_half_width_um": 150, "psf_samples": 256,
                                 "frequencies_cyc_per_mm": f.tolist()})
    assert _dc(doc) == pytest.approx(dc, rel=3e-3)
    expected_shares = np.multiply(WEIGHTS, dc) / np.dot(WEIGHTS, dc)
    assert _shares(doc) == pytest.approx(expected_shares, rel=1e-3)

    x = (np.arange(500) + 0.5) / 100 - 2.5
    px, py = np.meshgrid(x, x)

    def pupil(px, py, absorb):
        r = np.hypot(px, py)
        return np.where(r <= a, np.sqrt(share(np.minimum(r, a), absorb)), 0.0)

    def otf(wave, absorb):
        field = pupil(px, py, absorb)
        return np.array([(field * pupil(px - v * wave * 1e-6 * focal, py, absorb)).sum() for v in f]) / (field**2).sum()

    curves = np.array([otf(wave, m) for wave, m in zip(WAVES, alpha, strict=True)])
    even = np.array([otf(wave, 0.0) for wave in WAVES])
    for axis in AXES:
        q = doc.quantity(POLY + "mtf_" + axis)
        assert q.state is QuantityState.KNOWN and q.convergence.converged
        assert np.abs(np.array(doc.arrays[q.values_ref]) - expected_shares @ curves).max() < 0.006
        for line, curve in zip(doc.arrays[POLY + "sampling"][-1]["lines"], curves, strict=True):
            assert np.abs(_complex(line["otf_" + axis]) - curve).max() < 0.008
    # Leaving the loss out of the pupil field, or counting it twice, is well outside that tolerance.
    twice = np.array([otf(wave, 2 * m) for wave, m in zip(WAVES, alpha, strict=True)])
    assert min(np.abs(even[0] - curves[0]).max(), np.abs(twice[0] - curves[0]).max()) > 0.03
