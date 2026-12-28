"""Faint light returned by nonparallel coated planes in one optical element."""

from __future__ import annotations

import math

import pytest

from os_optics import builders as B
from os_optics.contracts import EngineeringComponentSnapshot, Pose3D, ProjectSnapshot, Target
from os_optics.contracts.optics import CircularAperture, PlaneSurface, RefractInteraction

from helpers import run
from test_return_pairs import LAM, _coat, _constant
from test_solid_folds_unanalysed import GLASS, SECOND, _gains


def _face(sid, x, normal, positive, negative, reflectance):
    return PlaneSurface(surface_id=sid, origin_mm=(x, 0.0, 0.0), normal=normal, aperture=CircularAperture(radius_mm=12.0),
                        medium_positive=positive, medium_negative=negative, interaction=RefractInteraction(coating=_constant(reflectance)))


def _normal(tilt):
    angle = math.radians(tilt)
    return (math.cos(angle), math.sin(angle), 0.0)


def _wedge(tilt=-1.5, absorbing=False, direct=False, limit=3e-9):
    u, v, _ = _normal(82.0)

    def position(distance):
        return (-0.5 - distance * u, -7.0 - distance * v, 0.0)

    wedge = EngineeringComponentSnapshot(instance_id="W", pose=Pose3D(), surfaces=(
        _face("front", -0.5, (-1.0, 0.0, 0.0), "air", "GLASS", 0.0025),
        _face("back", 0.5, _normal(tilt), "air", "GLASS", 0.0025)))
    feed = B.laser("S", wavelength_nm=LAM, power_W=5e-10 if direct else 1.0, waist_radius_mm=0.035, position=position(50.0),
                   direction=(u, v, 0.0), waist_position_z_mm=50.0)
    attenuator = B.mirror("A", position=position(40.0), normal=(-u, -v, 0.0), clear_radius_mm=2.0, reflectance=0.0)
    coating = _constant(0.0).model_copy(update={"transmittance_s": 5e-10, "transmittance_p": 5e-10})
    components = (feed, wedge) if direct else (feed, _coat(attenuator, coating), wedge)
    obs = B.observation_plane("O", position=(-0.25, 0.0, 0.0), normal=(1.0, 0.0, 0.0), medium="GLASS", absorbing=absorbing)
    end = B.observation_plane("END", position=(0.0, 3.0, 0.0), normal=(0.0, 1.0, 0.0), medium="GLASS", absorbing=True)
    target = Target(target_id="limit", metric="power_W", observation_id="O", maximum=limit)
    return ProjectSnapshot(components=components, materials=(GLASS,), observations=(obs, end), targets=(target,))


def test_trapped_wedge_light_cannot_pass_a_transparent_plane_power_limit():
    """The same 0.5 nW launched directly crosses the plane nine times after entering the glass (#446)."""
    direct = run(_wedge(direct=True))
    obs = direct.observations[0]
    assert len(obs.arrivals) == 9
    assert obs.total_power_W == pytest.approx(9 * 5e-10 * 0.9975, abs=1e-18)
    assert direct.targets[0].status.value == "FAIL"
    for limit in (3e-9, 6e-9):
        result = run(_wedge(limit=limit))
        assert result.observations[0].power_upper_bound_W is None
        assert result.targets[0].status.value == "UNKNOWN"
        withheld = [i.numerical_context for i in result.issues if i.code.value == "EXPOSURE_BOUND_WITHHELD"]
        assert any(ctx["cause"] == "CLOSED_RETURN_NOT_BOUNDED" and ctx["closed_return_surfaces"] == ["W/front, W/back"]
                   for ctx in withheld)


@pytest.mark.parametrize("changes", [{"tilt": 0.0}, {"absorbing": True}])
def test_parallel_faces_and_a_plane_that_absorbs_each_watt_once_keep_the_power_decision(changes):
    result = run(_wedge(**changes))
    assert result.observations[0].power_upper_bound_W <= 3e-9
    assert result.targets[0].status.value == "PASS"


def _stack(tilt, end, middle):
    stack = EngineeringComponentSnapshot(instance_id="P", pose=Pose3D(), surfaces=(
        _face("front", -3.0, (-1.0, 0.0, 0.0), "air", "GLASS", end),
        _face("cement", 0.0, _normal(tilt), "SECOND", "GLASS", middle),
        _face("back", 3.0, (1.0, 0.0, 0.0), "air", "SECOND", end)))
    feed = B.laser("S", wavelength_nm=LAM, power_W=1.0, waist_radius_mm=0.5, position=(-40.0, 0.0, 0.0), direction=(1.0, 0.0, 0.0))
    return _gains(ProjectSnapshot(components=(feed, stack), materials=(GLASS, SECOND)))


def test_tilted_cement_plane_cannot_drop_closed_walks():
    """At 0.001 degrees the first 18 levels fit inside the apertures (#420). Each cement visit sends two
    branches back via the end faces, each with sqrt(0.4) times its amplitude. This is a sum of magnitudes."""
    reference = math.sqrt(0.2) * sum((2 * math.sqrt(0.4)) ** j for j in range(18))
    assert reference == pytest.approx(114.321653)
    parallel = _stack(0.0, 0.1, 0.1)
    assert parallel.closed_return_kinds == ("parallel_stack",)
    assert math.isfinite(parallel.crossing_field("P/cement"))
    for tilt in (0.001, 0.5):
        for end, middle in ((0.8, 0.5), (0.1, 0.1)):
            gains = _stack(tilt, end, middle)
            assert gains.closed_return_screen == "POTENTIAL_RETURN"
            assert gains.crossing_field("P/cement") == math.inf
            assert gains.crossings("P/cement") == math.inf
