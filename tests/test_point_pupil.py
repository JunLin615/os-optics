"""Explicit point pupils in a +X beam run. No paraxial extension is needed to trace their finite cones."""

import math

import pytest

from os_optics.results import load_run

from local_helpers import plane, project, run, source


@pytest.mark.parametrize(("waist", "reason"), [(.0005, "GAUSSIAN_HIGH_NA"), (.01, "GAUSSIAN_POINT_PUPIL")])
def test_point_pupil_cone_in_source_axes(waist, reason):
    beam = source(position=(0, 0, 0), waist_mm=waist)
    beam["source_model"]["point_pupil_sine"] = .4
    result = load_run(run(project([beam], [plane("near", (1, 0, 0)), plane("far", (10, 0, 0))])))
    assert result.numerical.gaussian_scope_divergence_rad == .3
    rows = result.rays("far")
    chief, *pupil = rows
    assert chief["chief"] and len(pupil) == 96
    for row in pupil:
        sine = .4 * math.sqrt((row["ring_index"] + 1) / 8)
        assert math.hypot(row["direction_y"], row["direction_z"]) == pytest.approx(sine)
        assert math.hypot(row["u_mm"], row["v_mm"]) == pytest.approx(10 * sine / math.sqrt(1 - sine**2))
        assert row["direction_y"] == pytest.approx(.4 * row["launch_offset_x"])
        assert row["direction_z"] == pytest.approx(.4 * row["launch_offset_y"])
    for monitor in ("near", "far"):
        gaussian = result._observation(monitor).arrivals[0].beam.gaussian
        assert not gaussian.valid and gaussian.reason == reason
    assert result.wavefront("far", chief["path_id"], reference="sphere", center=[0., 0., 0.])["status"] == "OK"
    analysis = result.imaging("far", {"launch_grid": 16, "diffraction": False, "convergence": False})
    assert analysis.arrays["SRC#0.rays"]["point_pupil_sine"] == .4
    assert analysis.quantity("SRC#0.geometric_spot_rms_radius").value > 0
