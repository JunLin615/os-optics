"""A finite stop can have known ray transmissions and an unknown integrated Gaussian capture."""

from __future__ import annotations

import numpy as np
import pytest

from os_optics import ValidationRequest, validate
from os_optics.results import RunResults, load_run, trace_geometric_psf_grid
from os_optics.results.imaging_trace import launch_grid, trace_fields

from helpers import assert_power_not_computed
from local_helpers import run
from test_central_obstruction import LAM, _project as annular_project, _stop
from test_gaussian_ray_spread import WAVELENGTH, _capture_project
from test_neutral_density import GRADIENT, _document, nd_model


def test_aberrated_stop_keeps_the_transmitted_pupil_in_both_imaging_traces():
    project = _capture_project(stop=True)
    request = ValidationRequest(project=project)
    raw = request.model_dump(mode="json")
    raw["project"]["components"][-1]["surfaces"][0]["interaction"]["transmittance"] = 0.25
    filtered = ValidationRequest.model_validate(raw)
    results = RunResults(result=validate(filtered), request=raw)
    assert_power_not_computed(results.result, "P", state="BOUNDED")

    grid = launch_grid(32, 1.5)
    key = ("L", WAVELENGTH)
    # The lens alone supplies a nonuniform Fresnel reference for each launch position.
    clear = project.model_copy(update={"components": project.components[:-1]})
    reference = trace_fields(ValidationRequest(project=clear), "P", {"L"}, {}, grid, None)[key]
    rays = trace_fields(filtered, "P", {"L"}, {}, grid, None)[key]
    keep = rays.arrived
    assert reference.arrived.all() and 0 < keep.sum() < len(keep)
    expected = 0.25 * reference.irradiance[keep]
    assert expected.min() > 0 and np.ptp(expected) > 0
    assert rays.path_power_W is None and rays.unknown_transmission is None
    np.testing.assert_allclose(rays.irradiance[keep], expected, rtol=1e-12)
    assert rays.transmitted_area_mm2 == pytest.approx(rays.launch_cell_mm2 * expected.sum())

    (cell,) = trace_geometric_psf_grid(results, "P", source_id="L", field_x_deg=[0], field_y_deg=[0],
                                       launch_grid=32, launch_radius_beam_radii=1.5).cells
    np.testing.assert_allclose(cell.weights, expected / len(keep), rtol=1e-12)
    doc = results.imaging("P", {"launch_grid": 32, "launch_radius_beam_radii": 1.5, "convergence": False,
                                "diffraction": False, "frequencies_cyc_per_mm": [0, 1]})
    curve = doc.arrays["L#0.geometric_mtf_tangential"]
    assert curve[0] == pytest.approx(1) and 0 < curve[1] < 1


def test_a_second_stop_clips_an_annulus_without_dimming_the_surviving_rays():
    project = annular_project(0.5, extra=(_stop("outer", 20, 0.6),))
    grid = launch_grid(32, 1.0)
    rays = trace_fields(ValidationRequest(project=project), "OUT", {"SRC"}, {}, grid, None)["SRC", LAM]
    radius = np.linalg.norm(grid.offsets, axis=1)
    np.testing.assert_array_equal(rays.arrived, (radius > 0.5) & (radius < 0.6))
    np.testing.assert_allclose(rays.irradiance[rays.arrived], 1.0)
    assert rays.path_power_W is None and rays.unknown_transmission is None


def test_missing_filter_response_does_not_make_a_dark_or_uniform_pupil():
    results = load_run(run(_document(nd_model(GRADIENT), beam_yz=(15.0, 0.0))))
    doc = results.imaging("det", {"launch_grid": 32, "launch_radius_beam_radii": 1, "convergence": False})
    for name in ("geometric_mtf_tangential", "mtf_tangential", "strehl_ratio"):
        quantity = doc.quantity("SRC#0." + name)
        assert quantity.reason == "TRANSMITTED_POWER_UNKNOWN"
        assert quantity.value is None and quantity.values_ref is None
