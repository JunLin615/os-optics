"""Light a budget stopped is charged only to the planes it may reach (issue #56, ``validation/stopped_light.py``).

A path stopped at the per-path interaction limit, or by the trace budget, books its power as light of unknown fate. A plane
the reach of that beam cannot lead to keeps its known value; a plane it may reach does not. The references raise the limit so
that the same light is traced: a plane known under the low limit reads the same power with the light followed, and a plane
left undecided is one the followed light does reach."""

from __future__ import annotations

import math

import pytest

from os_optics import ValidationRequest, builders as B, validate
from os_optics.contracts import ProjectSnapshot, Target

Q = math.sqrt(0.5)
POWER_W = 1e-3


def _laser(waist=0.5):
    return B.laser("L", wavelength_nm=780.0, waist_radius_mm=waist, power_W=POWER_W, position=(-30.0, 0.0, 0.0), direction=(1.0, 0.0, 0.0))


def _plane(name, position, normal, radius=15.0, **more):
    return B.observation_plane(name, position=position, normal=normal, radius_mm=radius, **more)


def _halves():
    return B.ConstantCoating(reflectance_s=0.3, reflectance_p=0.3, transmittance_s=0.7, transmittance_p=0.7)


def _splitter_and_window(*extra):
    """A 30 / 70 splitter sends 0.3 mW up to a dump; the rest goes on through an uncoated window (its reflections traced) to a dump
    ahead. A window reflection that comes back is sent down by the splitter, and on to the source side; nothing goes sideways."""
    components = (_laser(), B.beam_splitter("S", position=(0.0, 0.0, 0.0), normal=(-Q, Q, 0.0), clear_radius_mm=10.0, coating=_halves()),
                  B.window("W", thickness_mm=5.0, clear_radius_mm=10.0, material="N-BK7", position=(30.0, 0.0, 0.0),
                           trace_fresnel_reflection=True), *extra)
    planes = (_plane("up", (0.0, 60.0, 0.0), (0.0, 1.0, 0.0), absorbing=True), _plane("down", (0.0, -60.0, 0.0), (0.0, 1.0, 0.0)),
              _plane("ahead", (80.0, 0.0, 0.0), (1.0, 0.0, 0.0), absorbing=True), _plane("side", (0.0, 0.0, 60.0), (0.0, 0.0, 1.0)),
              _plane("back", (-50.0, 0.0, 0.0), (1.0, 0.0, 0.0)))
    return components, planes


def _run(components, planes, targets=(), **numerical):
    request = ValidationRequest(project=ProjectSnapshot(components=components, observations=planes, targets=targets))
    cfg = request.configuration.numerical.model_copy(update=numerical)
    request = request.model_copy(update={"configuration": request.configuration.model_copy(update={"numerical": cfg})})
    return validate(ValidationRequest.model_validate_json(request.model_dump_json()))


def _planes(result):
    return {o.observation_id: o for o in result.observations}


def _states(result):
    return {o.observation_id: o.quantity_state.value for o in result.observations}


def test_a_plane_the_light_stopped_at_the_interaction_limit_cannot_reach_keeps_its_known_value():
    targets = (Target(target_id="up", metric="power_W", observation_id="up", unit="W", minimum=0.299e-3, maximum=0.301e-3),
               Target(target_id="side", metric="power_W", observation_id="side", unit="W", maximum=1e-15))
    components, planes = _splitter_and_window()
    stopped = _run(components, planes, targets, max_interactions_per_path=2)
    assert stopped.power_budget.lines[0].sinks["INTERACTION_LIMIT"] == pytest.approx(0.7e-3, rel=1e-9)
    assert _states(stopped) == {"up": "KNOWN", "side": "KNOWN_ZERO", "down": "UNKNOWN", "ahead": "UNKNOWN", "back": "UNKNOWN"}
    up = _planes(stopped)["up"]
    assert up.total_power_W == pytest.approx(0.3e-3, rel=1e-12) and up.power_complete
    assert {t.target_id: t.assessment.value for t in stopped.targets} == {"up": "MET", "side": "MET"}
    # (the light followed: the same values where it was known, and light on every plane left undecided)
    followed = _run(components, planes, targets, max_interactions_per_path=60)
    assert "INTERACTION_LIMIT" not in followed.power_budget.lines[0].sinks
    seen = _planes(followed)
    assert seen["up"].total_power_W == up.total_power_W and seen["side"].total_power_W == 0.0
    assert all(seen[name].total_power_W > 0.0 for name in ("down", "ahead", "back"))


def test_a_plane_light_the_trace_budget_stopped_cannot_reach_keeps_its_known_value():
    extra = (B.mirror("M", position=(0.0, 40.0, 0.0), normal=(Q, -Q, 0.0), reflectance=0.9, clear_radius_mm=8.0),)
    components, planes = _splitter_and_window(*extra)
    planes = (*planes, _plane("right", (40.0, 40.0, 0.0), (1.0, 0.0, 0.0)))
    stopped = _run(components, planes, max_trace_steps=8)
    assert stopped.power_budget.lines[0].sinks["PATH_LIMIT"] > 0.0
    states = _states(stopped)
    assert (states["up"], states["side"], states["right"]) == ("KNOWN_ZERO", "KNOWN_ZERO", "KNOWN")
    assert states["down"] == states["back"] == "UNKNOWN"
    followed = _planes(_run(components, planes, max_trace_steps=200000))
    assert _planes(stopped)["right"].total_power_W == followed["right"].total_power_W == pytest.approx(0.27e-3, rel=1e-12)
    assert followed["up"].total_power_W == followed["side"].total_power_W == 0.0


def test_light_stopped_before_an_edge_that_cuts_it_may_reach_any_plane_ahead():
    """A stop just before an iris that cuts the beam's envelope: the edge's diffraction is followed into every direction on
    either side of the iris, so the plane aside ahead is no known zero. Without the iris the stopped beam goes straight on past it."""
    def scene(*extra):
        window = B.window("W", thickness_mm=5.0, clear_radius_mm=10.0, material="N-BK7", position=(30.0, 0.0, 0.0))
        planes = (_plane("aside", (80.0, 30.0, 0.0), (1.0, 0.0, 0.0), radius=5.0), _plane("ahead", (90.0, 0.0, 0.0), (1.0, 0.0, 0.0), absorbing=True))
        return _states(_run((_laser(), window, *extra), planes, max_interactions_per_path=1))

    assert scene()["aside"] == "KNOWN_ZERO"
    iris = B.aperture_stop("I", position=(50.0, 0.0, 0.0), axis=(1.0, 0.0, 0.0), radius_mm=0.6)
    assert scene(iris)["aside"] != "KNOWN_ZERO"


def test_a_plane_turned_light_may_reach_is_still_no_known_zero_when_the_stopped_light_cannot_reach_it():
    """The control of issue #32: a mirror beside the beam going up turns part of it sideways. The light stopped at the window
    cannot reach the plane at the side, the turned light can: the plane is bounded, no known zero, and a maximum below the turned
    light is not met."""
    turning = B.mirror("T", position=(0.0, 10.0, 1.3), normal=(0.0, -Q, Q), reflectance=1.0, clear_radius_mm=1.0)
    components, planes = _splitter_and_window(turning)
    target = Target(target_id="dark", metric="power_W", observation_id="side", unit="W", maximum=1e-12)
    result = _run(components, planes, (target,), max_interactions_per_path=2)
    side = _planes(result)["side"]
    assert side.quantity_state.value == "BOUNDED" and side.power_upper_bound_W > 1e-12
    assert [light.kind for light in side.followed_light] == ["TURNED_LIGHT"]
    assert result.targets[0].assessment.value == "INDETERMINATE"
    # (the bound holds the turned light alone: the 0.7 mW stopped at the window does not count there)
    assert side.power_upper_bound_W < 1e-5


def test_light_stopped_before_a_crystal_that_generates_a_harmonic_may_reach_any_plane(monkeypatch):
    """A window before a BBO doubler (``test_nonlinear_crystal_project``): light stopped at the window enters the crystal, where
    part of it becomes the harmonic, which meets every later surface with its own wavelength's reflectances and transmittances.
    The reach at the fundamental does not bound those, so the stop may reach any plane; without the crystal the same stop has a
    reach of its own."""
    from os_optics.local import run_optical_project
    from os_optics.validation import turned_light
    from test_nonlinear_crystal_project import _design

    reaches: list = []
    original = turned_light.TurnedLight.beam_reach

    def recorded(self, *args, **kwargs):
        reaches.append(out := original(self, *args, **kwargs))
        return out

    monkeypatch.setattr(turned_light.TurnedLight, "beam_reach", recorded)
    base = run_optical_project(_design()).request
    window = B.window("W", thickness_mm=5.0, clear_radius_mm=10.0, material="N-BK7", position=(-50.0, 0.0, 0.0))
    aside = _plane("aside", (-50.0, 40.0, 0.0), (0.0, 1.0, 0.0), radius=5.0)

    def stops(components):
        reaches.clear()
        project = base.project.model_copy(update={"components": components, "observations": (*base.project.observations, aside)})
        cfg = base.configuration.numerical.model_copy(update={"max_interactions_per_path": 1})
        request = base.model_copy(update={"project": project, "configuration": base.configuration.model_copy(update={"numerical": cfg})})
        result = validate(request)
        assert result.outcome.execution.termination.value == "BUDGET_EXHAUSTED"
        return list(reaches)

    source, crystal = base.project.components
    assert stops((source, crystal, window)) == [None]
    (alone,) = stops((source, window))
    assert alone is not None and "out" in alone
