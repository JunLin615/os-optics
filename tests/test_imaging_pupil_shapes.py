"""The MTF of pupils of any shape comes from pairs of points of the pupil (``results.imaging_otf.PupilField``), against exact overlaps."""

from __future__ import annotations

import importlib
import math

import numpy as np
import pytest

from os_optics.errors.status import QuantityState
from os_optics.results import load_run
from os_optics.results.imaging_trace import FieldRays, launch_grid

from local_helpers import run
from test_imaging import _hyperbolic, _lens_project

NM, SINE, GRID = 587.5618, 0.0625, 128
CURVES = ("mtf_tangential", "mtf_sagittal")
#: Half widths in units of the round pupil's radius, on the borders of the launch cells.
SQUARE, SLIT = (0.6875, 0.6875), (0.9375, 0.234375)
VANE = 0.03125
imaging_module = importlib.import_module("os_optics.results.imaging")


@pytest.fixture(scope="module")
def results():
    return load_run(run(_lens_project(_hyperbolic(8.0, 40.0, NM), waist_mm=1.0)))


def _pupil(monkeypatch, inside, waves=0.0, turn_deg=0.0, warp=0.0):
    """A pupil of a stated shape on the launch grid, uniform in direction cosines, with ``waves`` of defocus at the round pupil's rim.
    ``turn_deg`` turns the image's axes against the grid. ``warp`` bends its columns in direction."""

    curvature = waves * NM * 1e-6 / SINE**2
    cos, sin = math.cos(math.radians(turn_deg)), math.sin(math.radians(turn_deg))

    def rays(source, grid):
        radius = grid.radius
        x, y = grid.offsets.T / radius
        bent = x + warp * np.sin(9.0 * x + 0.3)
        u, v = SINE * (cos * bent - sin * y), SINE * (sin * bent + cos * y)
        directions = np.column_stack((np.sqrt(1.0 - u * u - v * v), u, v))
        points = np.column_stack((np.zeros(len(u)), -2.0 * curvature * u, -2.0 * curvature * v))
        path = curvature * (u * u + v * v) + (directions * points).sum(axis=1)
        return FieldRays(
            source_id=source, wavelength_nm=NM, path_id=f"{source}#0", crossing_index=0, crossings=1, grid=grid, arrived=inside(x, y),
            points=points, directions=directions, opl=42.0 + path, opl_defined=True, chief_point=np.zeros(3), chief_direction=np.array([1.0, 0.0, 0.0]),
            previous_point=np.array([-40.0, 0.0, 0.0]), medium_index=1.0, source_jones=np.array([1.0, 0.0], dtype=complex),
            path_power_W=0.001, irradiance=np.ones(len(u)), retrace=lambda points: rays(source, points))

    monkeypatch.setattr(imaging_module, "_trace", lambda results, monitor, source, preferred, count, radius, crossing: {
        NM: rays(source, launch_grid(count, radius))})


def _imaging(results, **options):
    return results.imaging("image", {"launch_grid": GRID, "launch_radius_beam_radii": 1, "convergence": False, **options})


def _worst(doc, exact, name="{}"):
    """The largest error of each curve at any frequency; ``exact``: a function per curve of the shift in pupil radii."""

    shift = np.array(doc.arrays["SRC#0.frequencies_cyc_per_mm"]) * NM * 1e-6 / SINE
    out = []
    for curve, function in zip(CURVES, exact, strict=True):
        q = doc.quantity("SRC#0." + name.format(curve))
        assert q.state is QuantityState.KNOWN
        out.append(float(np.abs(np.array(doc.arrays[q.values_ref]) - [function(s) for s in shift]).max()))
    return max(out)


def _box(half, waves=0.0):
    """The transfer of a pupil of width ``2 half`` with defocus: the overlap times the sinc of the tilt across it."""

    def exact(shift):
        overlap = max(0.0, 1.0 - shift / (2.0 * half))
        return overlap * abs(np.sinc(2.0 * waves * shift * overlap * 2.0 * half))

    return exact


def _disc(shift):
    v = min(1.0, shift / 2.0)
    return 2.0 / math.pi * (math.acos(v) - v * math.sqrt(1.0 - v * v))


@pytest.mark.parametrize("half", [SQUARE, SLIT], ids=["square", "slit"])
@pytest.mark.parametrize("waves", [0.0, 1.5])
def test_straight_edges(monkeypatch, results, half, waves):
    """#309: the light beyond the map follows the normals of the edges, so a rule that spreads it evenly in angle was 0.007 off for a
    square and 0.014 for a 4:1 slit."""

    _pupil(monkeypatch, lambda x, y: (np.abs(x) < half[0]) & (np.abs(y) < half[1]), waves)
    doc = _imaging(results)
    assert doc.arrays["SRC#0.psf"]["transfer"] == "PUPIL_PAIRS"
    assert _worst(doc, [_box(h, waves) for h in half]) < 1e-3
    assert _worst(doc, [_box(h) for h in half], "diffraction_limited_{}") < 1e-3


#: From a tenth of a launch cell to three cells of shift (the default list starts at several cells).
LOW = [2.0 / GRID * SINE / (NM * 1e-6) * cells for cells in (0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)]


@pytest.mark.parametrize("frequencies", [None, LOW], ids=["default", "low"])
@pytest.mark.parametrize("turn", [0.0, 22.5, 45.0, 110.0])
def test_a_round_pupil_at_any_angle_to_the_launch_grid(monkeypatch, results, turn, frequencies):
    _pupil(monkeypatch, lambda x, y: x * x + y * y <= 1.0, turn_deg=turn)
    assert _worst(_imaging(results, frequencies_cyc_per_mm=frequencies), (_disc, _disc)) < 1e-3


@pytest.mark.parametrize("frequencies", [None, LOW], ids=["default", "low"])
@pytest.mark.parametrize("half", [SQUARE, SLIT], ids=["square", "slit"])
def test_straight_edges_oblique_to_the_image_axes(monkeypatch, results, half, frequencies):
    turn = math.radians(30.0)

    def exact(along, across):
        return lambda shift: math.prod(max(0.0, 1.0 - shift * abs(part) / (2.0 * h)) for part, h in zip((along, across), half, strict=True))

    _pupil(monkeypatch, lambda x, y: (np.abs(x) < half[0]) & (np.abs(y) < half[1]), turn_deg=30.0)
    axes = exact(math.cos(turn), math.sin(turn)), exact(math.sin(turn), math.cos(turn))
    assert _worst(_imaging(results, frequencies_cyc_per_mm=frequencies), axes) < 1e-3


def test_vanes_across_a_round_pupil(monkeypatch, results):
    """Thin cross vanes hold a sixteenth of the diameter back. The overlap is integrated over strips here."""

    def inside(x, y):
        return (x * x + y * y <= 1.0) & (np.abs(x) > VANE) & (np.abs(y) > VANE)

    fine = (np.arange(1600) + 0.5) / 800.0 - 1.0
    x, y = np.meshgrid(fine, fine)
    area = inside(x, y).sum()

    def exact(shift):
        return (inside(x - shift / 2.0, y) & inside(x + shift / 2.0, y)).sum() / area

    _pupil(monkeypatch, inside)
    assert _worst(_imaging(results), (exact, exact)) < 2e-3


def test_the_transfer_does_not_read_the_map(monkeypatch, results):
    """The same curve from a map of 8 and of 30 Airy radii."""

    _pupil(monkeypatch, lambda x, y: (np.abs(x) < SLIT[0]) & (np.abs(y) < SLIT[1]))
    f = [0.0, 5.0, 25.0, 50.0, 100.0]
    narrow, wide = (_imaging(results, psf_half_width_um=half, frequencies_cyc_per_mm=f) for half in (60.0, 170.0))
    for curve in CURVES:
        assert narrow.arrays["SRC#0." + curve] == wide.arrays["SRC#0." + curve]
    assert narrow.arrays["SRC#0.psf"]["window_light_share"][0] < wide.arrays["SRC#0.psf"]["window_light_share"][0]


def test_too_few_rays_for_a_smooth_pupil_read_the_map(monkeypatch, results):
    _pupil(monkeypatch, lambda x, y: x * x + y * y <= 1.0)
    monkeypatch.setattr(imaging_module, "_aim", lambda *_: None)
    doc = _imaging(results)
    assert doc.arrays["SRC#0.psf"]["transfer"] == "POINT_IMAGE_MAP"
    assert _worst(doc, (_disc, _disc)) < 1.5e-3


def test_a_slit_two_rays_wide_is_not_read_as_dark(monkeypatch, results):
    """Two rows of rays fix no smooth map across them, although a fit meets every ray. Read through it, the MTF across the slit was
    zero at every frequency above zero, with a difference of 2e-16 between the grids."""

    rows = 2.0 / 48
    _pupil(monkeypatch, lambda x, y: (np.abs(x) < 0.9375) & (np.abs(y) < 1.5 * rows))
    f = [0.0, 0.8, 4.0, 8.0]
    doc = _imaging(results, launch_grid=48, frequencies_cyc_per_mm=f)
    assert doc.arrays["SRC#0.psf"]["transfer"] == "POINT_IMAGE_MAP"
    across = np.array(doc.arrays["SRC#0.mtf_sagittal"])
    assert np.abs(across - [_box(rows)(s * NM * 1e-6 / SINE) for s in f]).max() < 0.1


@pytest.mark.parametrize("warp", [0.0, 0.005])
def test_the_transfer_is_one_at_zero_frequency(monkeypatch, results, warp):
    """The fitted map from directions to rays misses the rays of a bent pupil by hundredths of a cell."""

    _pupil(monkeypatch, lambda x, y: x * x + y * y <= 1.0, turn_deg=20.0, warp=warp)
    doc = _imaging(results, frequencies_cyc_per_mm=[0.0, 1e-6])
    assert doc.arrays["SRC#0.psf"]["transfer"] == "PUPIL_PAIRS"
    for curve in CURVES:
        assert doc.arrays["SRC#0." + curve] == pytest.approx([1.0, 1.0], abs=1e-6)
        assert doc.arrays["SRC#0." + curve][0] == 1.0


@pytest.mark.parametrize("turn", [0.0, 10.0, 45.0])
@pytest.mark.parametrize("extra", [0.25, 0.45])
@pytest.mark.parametrize("half", [SQUARE, SLIT], ids=["square", "slit"])
def test_edges_between_the_launch_cells(monkeypatch, results, half, extra, turn):
    """#309: the pupil's edges lie ``extra`` cells past the borders of the launch cells, at an angle to the grid. A cell that counted
    whole or not at all was up to 0.028 off."""

    wide = [h + extra * 2.0 / GRID for h in half]
    cos, sin = math.cos(math.radians(turn)), math.sin(math.radians(turn))

    def exact(along, across):
        return lambda shift: math.prod(max(0.0, 1.0 - shift * abs(part) / (2.0 * h)) for part, h in zip((along, across), wide, strict=True))

    _pupil(monkeypatch, lambda x, y: (np.abs(cos * x + sin * y) < wide[0]) & (np.abs(cos * y - sin * x) < wide[1]))
    doc = _imaging(results)
    assert _worst(doc, (exact(cos, sin), exact(sin, cos))) < 7e-3
