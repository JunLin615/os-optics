"""The probes' trace budget (``validation.untraced.probe_budget``, issue #202).

The probe pass follows the light the beam trace does not follow (ghost reflections of uncoated faces, coating
transmissions, clipped light) strongest first, ghosts of ghosts down to the negligible level of its line. With uncoated
optics that cascade grows by several branches per order and ends at the trace budget, whatever its size: a run that raised
``max_paths`` / ``max_trace_steps`` for its beam trace (the kit's aspheric-lens case: 8192 / 200000, spot-size targets)
used to pay for up to that many probes too, minutes for an upper bound a few per cent tighter that nothing it declares
reads.

The rule: the probes trace on the run's budget, exactly as before, where the Project declares a power rating or an
assessable target whose metric reads the untraced light's bound (``metrics.UNTRACED_BOUND_METRICS``: power and coherent
power, detector readings, two-beam irradiance and visibility, rating utilization); otherwise on their allowance, the run's
budget with each limit at most the Engine default. Light the allowance leaves unfollowed is booked as before (a
``MAX_PATHS`` notice at ``untraced_light`` stating the allowance, a ``BUDGET`` part with code ``MAX_PATHS`` in each plane's
``value_basis``), and the stop is recorded in ``outcome.execution.budgets.exhausted_by_phase["untraced_light"]`` under the
run limit the allowance is taken from. Where the probes stop at the allowance's cap, the advice says that a larger run
budget follows no more of that light and what does (declaring the power requirement, the ghost analysis). A run below
the default budget, or on the run's budget, keeps its record byte for byte (the snapshots of
``test_fixtures_cli_freeze.py``).

The mechanism tests lower the Engine default the allowance is held to (``PROBE_DEFAULT_*``) so a small window stack
exercises it in a fraction of a second; ``test_the_aspheric_lens_probe_pass_is_bounded_at_the_case_budget`` counts the
probe work of the kit case (one of its nine lines) at its own budget and the real defaults.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from os_optics import EngineConfiguration, NumericalConfig, ValidationRequest, builders as B, evaluate, validate
from os_optics._vendor.shared_contracts.optical_design.scientific_result import ResultOutcomeV1
from os_optics.contracts import ProjectSnapshot, Target
from os_optics.evaluation import EvaluationState
from os_optics.local import EvaluationSession
from os_optics.optics.rays.tracer import Tracer
from os_optics.validation import pipeline, untraced
from os_optics.validation.metrics import METRIC_REQUIRES, UNTRACED_BOUND_METRICS

from fixture_scenes import FIXTURES
from helpers import run
from test_coherent_exposure import _cw_rating

ASPHERIC = Path(__file__).resolve().parents[1] / "benchmarks" / "evaluation" / "aspheric_lens" / "project.json"
OLD_ACTION = "raise max_paths / max_trace_steps, or trace the reflections of the surfaces involved"
#: The lowered Engine default of the mechanism tests, and a raised run budget above it.
SMALL = (8, 40)
RAISED = NumericalConfig(max_paths=256, max_trace_steps=400)


@pytest.fixture
def passes(monkeypatch):
    """Per probe pass (``Tracer.trace_probes``): (its path limit, its step limit, paths admitted, steps taken)."""
    seen: list[tuple[int, int, int, int]] = []
    original = Tracer.trace_probes

    def counting(self, roots):
        out = original(self, roots)
        s = self.schedule
        seen.append((s.max_paths, s.max_trace_steps, s.paths, s.steps))
        return out

    monkeypatch.setattr(Tracer, "trace_probes", counting)
    return seen


@pytest.fixture
def small_default(monkeypatch):
    monkeypatch.setattr(untraced, "PROBE_DEFAULT_PATHS", SMALL[0])
    monkeypatch.setattr(untraced, "PROBE_DEFAULT_STEPS", SMALL[1])


def _run_budget_everywhere(monkeypatch):
    """Every probe pass on the run's budget, whatever the Project declares: the code path before the allowance (5d3b5fd)."""
    monkeypatch.setattr(untraced, "probe_budget", lambda cfg, run_budget=False: (cfg.max_paths, cfg.max_trace_steps))


def _stack(*, power_max_W: float | None = None, rated: bool = False) -> ProjectSnapshot:
    """Four uncoated 2 mm N-BK7 windows in series (eight faces facing each other: a ghost cascade far beyond any budget),
    an absorbing plane behind them and a spot-size target on it. ``power_max_W``: a power maximum on the plane too;
    ``rated``: a CW rating on the last window."""
    src = B.laser("SRC", wavelength_nm=532.0, power_W=1e-3, waist_radius_mm=0.8, position=(-50.0, 0.0, 0.0),
                  direction=(1.0, 0.0, 0.0))
    windows = [B.window(f"W{k}", thickness_mm=2.0, clear_radius_mm=12.7, material="N-BK7", position=(10.0 * k, 0.0, 0.0))
               for k in range(4)]
    if rated:
        windows[-1] = windows[-1].model_copy(update={"power_ratings": (_cw_rating(1000.0, 1.6, 532.0),)})
    targets = [Target(target_id="spot", observation_id="det", metric="spot_rms_mm", maximum=10.0)]
    if power_max_W is not None:
        targets.append(Target(target_id="power", observation_id="det", metric="power_W", maximum=power_max_W))
    det = B.observation_plane("det", position=(60.0, 0.0, 0.0), normal=(1.0, 0.0, 0.0), radius_mm=10.0, absorbing=True)
    return ProjectSnapshot(components=(src, *windows), observations=(det,), targets=tuple(targets))


def _request(project: ProjectSnapshot, cfg: NumericalConfig = RAISED) -> ValidationRequest:
    return ValidationRequest(project=project, configuration=EngineConfiguration(numerical=cfg))


def _probe_notice(result):
    """The full probe pass's ``MAX_PATHS`` notice (the first; a deeper pass for the exposures reports its own after it)."""
    return next(i for i in result.issues if i.code.value == "MAX_PATHS" and i.location == "untraced_light")


def _budget_part(observation):
    return [part for part in observation.value_basis["total_power_W"].omitted if part.part.value == "BUDGET"]


def _target(result, target_id: str):
    return next(t for t in result.targets if t.target_id == target_id)


def test_the_probe_budget_is_the_run_budget_or_the_allowance():
    defaults = NumericalConfig()
    assert (untraced.PROBE_DEFAULT_PATHS, untraced.PROBE_DEFAULT_STEPS) == (defaults.max_paths, defaults.max_trace_steps)
    assert untraced.probe_budget(defaults) == (defaults.max_paths, defaults.max_trace_steps)
    raised = NumericalConfig(max_paths=8192, max_trace_steps=200000)
    assert untraced.probe_budget(raised) == (defaults.max_paths, defaults.max_trace_steps)
    assert untraced.probe_budget(raised, run_budget=True) == (8192, 200000)
    assert untraced.probe_budget(NumericalConfig(max_paths=64, max_trace_steps=500)) == (64, 500)
    assert untraced.probe_budget(NumericalConfig(max_paths=8192, max_trace_steps=100)) == (defaults.max_paths, 100)


def test_the_metrics_that_keep_the_run_budget_are_those_that_read_the_untraced_bound():
    """A metric reads the plane bounds' or the exposures' untraced light (``METRIC_REQUIRES``) or it does not: the beam,
    alignment and other two-beam metrics read only whether such light may reach a plane where they select no traced beam."""
    assert UNTRACED_BOUND_METRICS == {
        "power_W", "coherent_power_W", "detector_bandwidth_Hz", "detector_snr", "lock_in_snr", "fringe_visibility",
        "fringe_visibility_peak", "peak_irradiance_W_per_mm2", "mean_irradiance_W_per_mm2", "estimated_exposure_time_s",
        "power_rating_utilization"}
    assert UNTRACED_BOUND_METRICS == {m for m, needs in METRIC_REQUIRES.items() if {"plane_bounds", "untraced_light"} & set(needs)}
    assert "spot_rms_mm" not in UNTRACED_BOUND_METRICS and "centroid_separation_mm" not in UNTRACED_BOUND_METRICS


def test_a_raised_run_budget_without_a_power_requirement_caps_the_probes(small_default, passes):
    """(a) No power target and no rating: the run at a raised budget follows exactly the untraced light of a run whose
    budget is the allowance (the same strongest-first order, stopped at the same count), so every plane and target is the
    same; the stop is recorded under the run limit the allowance is taken from, and the notice states the allowance."""
    first = _stack()
    reference_cfg = NumericalConfig(max_paths=SMALL[0], max_trace_steps=SMALL[1])
    raised = run(first, numerical=RAISED)
    raised_passes = list(passes)
    passes.clear()
    reference = run(first, numerical=reference_cfg)

    assert len(raised_passes) == len(passes) == 1
    ((p_limit, s_limit, paths, steps),) = raised_passes
    assert (p_limit, s_limit) == SMALL and (paths == SMALL[0] or steps == SMALL[1])  # (the cascade outlasts the budget)
    assert raised_passes == passes

    assert raised.observations == reference.observations
    assert raised.targets == reference.targets
    assert raised.power_budget == reference.power_budget

    # the record: the run's limits, and the probes' stop under the run limit their allowance is taken from
    budgets = raised.outcome.execution.budgets
    assert budgets.limits["max_paths"] == RAISED.max_paths and budgets.limits["max_trace_steps"] == RAISED.max_trace_steps
    assert "max_probe_paths" not in budgets.limits and "max_probe_steps" not in budgets.limits
    assert budgets.exhausted_by_phase == reference.outcome.execution.budgets.exhausted_by_phase
    assert set(budgets.exhausted_by_phase) == {"untraced_light"}
    stopped = budgets.exhausted_by_phase["untraced_light"]
    assert stopped and set(stopped) <= {"max_paths", "max_trace_steps"} and budgets.exhausted == stopped
    assert raised.outcome.execution.outcome.value == "COMPLETED"
    ResultOutcomeV1.model_validate(raised.outcome.model_dump(mode="json"))  # (the result contract's vocabulary)

    # the notice states the allowance and where to follow that light further
    notice, plain = _probe_notice(raised), _probe_notice(reference)
    ctx = notice.numerical_context
    assert ctx["max_probe_paths"] == SMALL[0] and ctx["max_probe_steps"] == SMALL[1]
    assert ctx["max_paths"] == RAISED.max_paths and ctx["max_trace_steps"] == RAISED.max_trace_steps
    assert set(ctx["budget"]) <= {"max_probe_paths", "max_probe_steps"} and ctx["budget"]
    assert {untraced.PROBE_BUDGET_OF[name] for name in ctx["budget"]} == set(stopped)
    assert (f"{SMALL[0]} paths and {SMALL[1]} steps, the probes' allowance without a power rating or a target that reads "
            f"their bound; the run's is {RAISED.max_paths} paths and {RAISED.max_trace_steps} steps") in notice.message
    action = untraced.probe_budget_capped_action()
    assert notice.suggested_action == action and "raise max_paths" not in action
    assert "os-optics results ghosts" in action and "power_W" in action and f"({SMALL[0]} paths and {SMALL[1]} steps)" in action
    # (at exactly the allowance the run's limits are the allowance's cap, reached: raising them follows no more either)
    assert plain.suggested_action == action
    assert ctx["untraced_branches"] == plain.numerical_context["untraced_branches"] > 0
    assert ctx["untraced_power_W"] == plain.numerical_context["untraced_power_W"] > 0.0
    assert notice.status.value == "NOT_APPLICABLE"

    # the plane says what the allowance left open
    (det,) = raised.observations
    (part,) = _budget_part(det)
    assert part.code == "MAX_PATHS" and part.upper == pytest.approx(ctx["untraced_power_W"], rel=1e-12)
    assert det.power_complete is False and det.power_upper_bound_W >= det.total_power_W + part.upper


def test_a_power_target_keeps_the_run_budget_for_the_probes(small_default, passes, monkeypatch):
    """(b) A power maximum on the plane: the probes trace on the run's budget, the result is the one of every probe pass on
    the run's budget (the code before the allowance) byte for byte, and the target the raised budget decides through its
    tighter bound is decided -- where the allowance would leave it INDETERMINATE."""
    capped = run(_stack(), numerical=RAISED)  # (no power target: the allowance)
    passes.clear()
    with_power = run(_stack(power_max_W=1.0), numerical=RAISED)
    assert passes and all((p_limit, s_limit) == (RAISED.max_paths, RAISED.max_trace_steps) for p_limit, s_limit, _, _ in passes)
    (loose,), (tight,) = capped.observations, with_power.observations
    assert tight.power_upper_bound_W < loose.power_upper_bound_W  # (the run's budget follows more of the cascade)

    limit = (tight.power_upper_bound_W + loose.power_upper_bound_W) / 2.0
    result = run(_stack(power_max_W=limit), numerical=RAISED)
    power = _target(result, "power")
    assert power.assessment.value == "MET", (power.status, power.issue_codes, power.message)
    assert result.observations == with_power.observations  # (a target's threshold changes nothing the run computes)
    notice = _probe_notice(result)
    assert notice.suggested_action == OLD_ACTION
    assert "max_probe_paths" not in notice.numerical_context and "max_probe_steps" not in notice.numerical_context
    assert f"clipped light, {RAISED.max_paths} paths and {RAISED.max_trace_steps} steps) was reached" in notice.message

    # the same Project with every probe pass on the run's budget, as before the allowance: the same bytes
    with monkeypatch.context() as patched:
        _run_budget_everywhere(patched)
        before = run(_stack(power_max_W=limit), numerical=RAISED)
    assert result.model_dump_json() == before.model_dump_json()
    # ... where the allowance would leave the same maximum undecided, naming the budget
    with monkeypatch.context() as patched:
        patched.setattr(pipeline, "_probes_run_budget", lambda ev: False)
        undecided = _target(run(_stack(power_max_W=limit), numerical=RAISED), "power")
    assert undecided.assessment.value == "INDETERMINATE" and "MAX_PATHS" in undecided.issue_codes


def test_a_power_rating_keeps_the_run_budget_for_the_probes(small_default, passes, monkeypatch):
    """(c) A power rating, with no power target: its exposures read the probes' light, so every probe pass (the full pass
    and the exposures' deeper passes) traces on the run's budget, byte for byte as before the allowance."""
    result = run(_stack(rated=True), numerical=RAISED)
    assert passes and all((p_limit, s_limit) == (RAISED.max_paths, RAISED.max_trace_steps) for p_limit, s_limit, _, _ in passes)
    notice = _probe_notice(result)
    assert notice.suggested_action == OLD_ACTION and "max_probe_steps" not in notice.numerical_context
    rated = [s for s in result.exposures.surfaces if s.element_id == "W3"]
    assert rated and all(not s.complete and "MAX_PATHS" in s.reason_codes for s in rated)
    _run_budget_everywhere(monkeypatch)
    assert result.model_dump_json() == run(_stack(rated=True), numerical=RAISED).model_dump_json()


def test_a_state_makes_the_probes_again_when_a_power_requirement_is_declared(small_default):
    """(d) One state over A (no power target: the allowance), B (A with a power maximum: the run's budget), A again, B
    again and B with another threshold: each evaluation equals a fresh one, the probes are made again whenever the budget
    they trace on changes, and a threshold alone reuses them."""
    a, b = _request(_stack()), _request(_stack(power_max_W=1.0e-6))
    b_moved = _request(_stack(power_max_W=1.0e-3))
    fresh = {id(request): validate(request) for request in (a, b, b_moved)}
    assert fresh[id(a)].observations != fresh[id(b)].observations  # (the two budgets bound the plane differently)
    state = EvaluationState()
    for request, probes_made in ((a, True), (b, True), (a, True), (b, True), (b_moved, False)):
        result = evaluate(request, state=state)
        expected = fresh[id(request)]
        assert result.manifest.result_hash == expected.manifest.result_hash
        assert result.model_dump(mode="json", exclude={"manifest"}) == expected.model_dump(mode="json", exclude={"manifest"})
        assert ("untraced_light" in state.last_executed) is probes_made, (state.last_executed, state.last_reused)
        assert "beam_trace" in state.last_reused or request is a and state.executions["beam_trace"] == 1
    assert state.invalidations == {"parameters": 3}
    assert state.executions["beam_trace"] == 1 and state.executions["untraced_light"] == 4


@pytest.mark.parametrize("budget", [SMALL, (4, 30)])
@pytest.mark.parametrize("dark", [False, True])
def test_a_state_keeps_the_probes_when_a_power_requirement_leaves_their_budget(small_default, budget, dark):
    """(d) at or below the Engine default: the run's budget and the allowance are the same budget, so declaring or removing
    the power maximum traces the same probes. One state over A (no power target), B (a power maximum), A, B: each
    evaluation equals a fresh one byte for byte, and the probes, the plane bounds and the exposures are made once. At the
    default (the allowance's cap, reached) A's notice and the action of A's dark plane (``dark``: only ghost light may
    reach it) point past the run budget and B's do not: advice given where the result is assembled, from what the Project
    declares now."""
    cfg = NumericalConfig(max_paths=budget[0], max_trace_steps=budget[1])
    a, b = ((_request(_dark_stack(), cfg), _request(_dark_stack(power=True), cfg)) if dark else
            (_request(_stack(), cfg), _request(_stack(power_max_W=1.0e-6), cfg)))
    fresh = {id(request): validate(request) for request in (a, b)}
    assert fresh[id(a)].observations == fresh[id(b)].observations  # (the same probes bound the plane)
    at_cap = budget == SMALL
    capped = untraced.probe_budget_capped_action()
    expected_action = {id(a): capped if at_cap else OLD_ACTION, id(b): OLD_ACTION}
    state = EvaluationState()
    for request in (a, b, a, b):
        result = evaluate(request, state=state)
        expected = fresh[id(request)]
        assert result.manifest.result_hash == expected.manifest.result_hash
        assert result.model_dump_json(exclude={"manifest"}) == expected.model_dump_json(exclude={"manifest"})
        assert _probe_notice(result).suggested_action == expected_action[id(request)]
        if dark:
            issue = next(i for i in result.issues if i.code.value == "OBSERVATION_NOT_REACHED")
            assert issue.suggested_action.startswith(capped) is (request is a and at_cap)
    assert state.invalidations == {}
    assert all(state.executions[c] == 1 for c in ("untraced_light", "plane_bounds", "surface_exposures"))
    assert state.last_executed == ("requirements",)


@pytest.mark.parametrize("budget, probes_made", [((512, 2048), False), ((64, 500), False), ((4096, 8192), True)])
def test_removing_the_targets_makes_the_probes_again_only_when_it_changes_their_budget(budget, probes_made):
    """The scenario of ``test_evaluation_reuse.py``: ``interference_405_500`` (an exposure-time and a visibility target,
    which read the untraced bound) and the same Project without targets, in one state, at the Engine's real default. At or
    below it the probes' budget is the run's either way: only the beam pairs and the requirements run again. Above it the
    targets kept the run's budget for the probes and their removal leaves the allowance: the probes, and what read them,
    are made again. Either way the result equals a fresh one byte for byte."""
    request = FIXTURES["interference_405_500"]()
    assert any(t.metric in UNTRACED_BOUND_METRICS for t in request.project.targets)
    numerical = request.configuration.numerical.model_copy(update={"max_paths": budget[0], "max_trace_steps": budget[1]})
    request = request.model_copy(update={"configuration": request.configuration.model_copy(update={"numerical": numerical})})
    untargeted = request.model_copy(update={"project": request.project.model_copy(update={"targets": ()})})
    state = EvaluationState()
    for current in (request, untargeted, request):
        result = evaluate(current, state=state)
        fresh = validate(current)
        assert result.manifest.result_hash == fresh.manifest.result_hash
        assert result.model_dump_json(exclude={"manifest"}) == fresh.model_dump_json(exclude={"manifest"})
    expected = (("untraced_light", "plane_bounds", "surface_exposures", "beam_pairs", "requirements") if probes_made else
                ("beam_pairs", "requirements"))
    assert state.last_executed == expected
    made = 3 if probes_made else 1
    assert all(state.executions[c] == made for c in ("untraced_light", "plane_bounds", "surface_exposures"))
    assert state.executions["beam_trace"] == 1 and state.executions["beam_pairs"] == 3
    # (each change of the pair selection drops the beam pairs; above the default each change of the probes' budget drops
    # the probes and what read them too)
    assert state.invalidations == {"parameters": 4 if probes_made else 2}


def test_a_limit_the_allowance_does_not_lower_keeps_its_name(small_default, passes):
    """Run budget 256 paths, 30 steps against the default 8 / 40: the allowance's path limit is its own, its step limit
    the run's."""
    result = run(_stack(), numerical=NumericalConfig(max_paths=256, max_trace_steps=30))
    assert passes and all((p_limit, s_limit) == (SMALL[0], 30) for p_limit, s_limit, _, _ in passes)
    notice = _probe_notice(result)
    ctx = notice.numerical_context
    assert (ctx["max_probe_paths"], ctx["max_probe_steps"]) == (SMALL[0], 30)
    assert ctx["budget"] and set(ctx["budget"]) <= {"max_probe_paths", "max_trace_steps"}
    # (recorded under the run's names either way; raising the run's own step limit, below the default, follows more)
    named = {untraced.PROBE_BUDGET_OF.get(n, n) for n in ctx["budget"]}
    assert result.outcome.execution.budgets.exhausted_by_phase == {
        "untraced_light": tuple(n for n in ("max_paths", "max_trace_steps") if n in named)}
    reached = "max_trace_steps" in ctx["budget"]
    assert notice.suggested_action == (OLD_ACTION if reached else untraced.probe_budget_capped_action())


def test_the_advice_says_what_a_larger_run_budget_does_for_the_probes(small_default):
    """``probe_budget_raisable``: only a run's own limit below the Engine default, reached by the probes, is worth raising."""
    below, at, above = (NumericalConfig(max_paths=4, max_trace_steps=30), NumericalConfig(max_paths=SMALL[0], max_trace_steps=SMALL[1]),
                        NumericalConfig(max_paths=256, max_trace_steps=400))
    assert untraced.probe_budget_raisable(below, ("max_paths",)) and untraced.probe_budget_raisable(below, ("max_trace_steps",))
    assert not untraced.probe_budget_raisable(at, ("max_paths", "max_trace_steps"))
    assert not untraced.probe_budget_raisable(above, ("max_probe_paths", "max_probe_steps"))
    mixed = NumericalConfig(max_paths=256, max_trace_steps=30)
    assert untraced.probe_budget_raisable(mixed, ("max_probe_paths", "max_trace_steps"))
    assert not untraced.probe_budget_raisable(mixed, ("max_probe_paths",))


def _dark_stack(*, power: bool = False) -> ProjectSnapshot:
    """Six uncoated windows and a plane behind the source, facing back: only ghost light (untraced reflections followed by
    the probes) can reach it; the probe cascade outlasts any budget. ``power``: a power maximum on that plane."""
    src = B.laser("SRC", wavelength_nm=532.0, power_W=1e-3, waist_radius_mm=0.8, position=(-50.0, 0.0, 0.0),
                  direction=(1.0, 0.0, 0.0))
    windows = [B.window(f"W{k}", thickness_mm=2.0, clear_radius_mm=12.7, material="N-BK7", position=(10.0 * k, 0.0, 0.0))
               for k in range(6)]
    back = B.observation_plane("back", position=(-60.0, 0.0, 0.0), normal=(-1.0, 0.0, 0.0), radius_mm=10.0, absorbing=False)
    targets = (Target(target_id="back_power", observation_id="back", metric="power_W", maximum=1.0),) if power else ()
    return ProjectSnapshot(components=(src, *windows), observations=(back,), targets=targets)


@pytest.mark.parametrize("budget", [(256, 400), SMALL, (4, 30)])
@pytest.mark.parametrize("power", [False, True])
def test_a_dark_plane_says_what_a_larger_run_budget_does_for_its_light(small_default, budget, power):
    """The ``OBSERVATION_NOT_REACHED`` action of a plane the probes' unfollowed light may reach offers a larger max_paths
    only where that follows more of it: a run limit below the allowance's cap, or a run whose probes trace on its own
    budget (here: a power target on the plane); at the cap it points to declaring the power requirement and to the ghost
    analysis."""
    cfg = NumericalConfig(max_paths=budget[0], max_trace_steps=budget[1])
    result = run(_dark_stack(power=power), numerical=cfg)
    (plane,) = result.observations
    assert plane.status.value == "UNKNOWN"
    issue = next(i for i in result.issues if i.code.value == "OBSERVATION_NOT_REACHED")
    assert "UNTRACED_LIGHT_BUDGET" in issue.numerical_context["untraced_light"]
    notice = _probe_notice(result)
    raisable = power or untraced.probe_budget_raisable(cfg, notice.numerical_context["budget"])
    assert raisable == (power or budget == (4, 30))
    if raisable:
        assert notice.suggested_action == OLD_ACTION
        assert untraced.probe_budget_capped_action() not in issue.suggested_action
        assert "a larger max_paths or max_interactions_per_path" in issue.suggested_action
    else:
        assert notice.suggested_action == untraced.probe_budget_capped_action()
        assert issue.suggested_action.startswith(untraced.probe_budget_capped_action())
        assert "max_paths or" not in issue.suggested_action and "os-optics results ghosts" in issue.suggested_action


@pytest.mark.parametrize("budget", [(4, 10), (64, 500)])
@pytest.mark.parametrize("rated", [False, True])
def test_a_run_below_the_default_budget_keeps_its_probe_record(budget, rated, passes):
    """Below the Engine default the probes trace on the run's own budget either way, as before: the same limits, names,
    notice and action (the snapshots of ``test_fixtures_cli_freeze.py`` hold such runs byte for byte)."""
    cfg = NumericalConfig(max_paths=budget[0], max_trace_steps=budget[1])
    result = run(_stack(rated=rated), numerical=cfg)
    assert passes and all((p_limit, s_limit) == budget and p <= budget[0] and s <= budget[1]
                          for p_limit, s_limit, p, s in passes)
    notice = _probe_notice(result)
    ctx = notice.numerical_context
    assert "max_probe_paths" not in ctx and "max_probe_steps" not in ctx
    assert set(ctx["budget"]) <= {"max_paths", "max_trace_steps"} and ctx["budget"]
    assert (ctx["max_paths"], ctx["max_trace_steps"]) == budget
    assert notice.suggested_action == OLD_ACTION
    assert notice.message.startswith("the trace budget for following untraced light (ghost reflections, coating "
                                     f"transmissions, clipped light, {budget[0]} paths and {budget[1]} steps) was reached")
    budgets = result.outcome.execution.budgets
    assert (budgets.limits["max_paths"], budgets.limits["max_trace_steps"]) == budget
    assert set(budgets.exhausted_by_phase["untraced_light"]) == set(ctx["budget"])


def _aspheric(*, default_budget: bool) -> dict:
    """The kit's aspheric-lens case (``benchmarks/evaluation/aspheric_lens``) with one of its nine lines (on axis, 587.6
    nm) and its spot-size target; ``default_budget``: without its raised trace budget."""
    doc = json.loads(ASPHERIC.read_text(encoding="utf-8"))
    doc["components"] = [c for c in doc["components"] if c.get("optical_role") != "source" or c["instance_id"] == "SRC0_1"]
    doc["targets"] = [t for t in doc["targets"] if t.get("source_id") == "SRC0_1"]
    if default_budget:
        doc["compute_budget"] = {k: v for k, v in doc["compute_budget"].items() if k not in ("max_paths", "max_trace_steps")}
    return doc


def test_the_aspheric_lens_probe_pass_is_bounded_at_the_case_budget(passes):
    """(e) Issue #202's case at its own budget (8192 paths, 200000 steps). It declares spot sizes only, and no power
    rating, so its probes trace on the allowance: one line, 2048 steps (all nine lines followed 8192 paths, 51895 steps,
    before), counted, not timed. The stop is recorded under max_trace_steps; the planes, targets and the results read from
    them equal the run at the default budget."""
    case = json.loads(ASPHERIC.read_text(encoding="utf-8"))
    assert {t["metric"] for t in case["targets"]} == {"spot_rms_mm"} and "spot_rms_mm" not in UNTRACED_BOUND_METRICS
    assert not any(c.get("power_ratings") for c in case["components"])
    doc = _aspheric(default_budget=False)
    assert doc["compute_budget"]["max_paths"] == 8192 and doc["compute_budget"]["max_trace_steps"] == 200000
    evaluation = EvaluationSession().evaluate(doc, outputs=("complete",))
    case_passes = list(passes)
    passes.clear()
    default = EvaluationSession().evaluate(_aspheric(default_budget=True), outputs=("complete",))

    defaults = NumericalConfig()
    ((p_limit, s_limit, paths, steps),) = case_passes
    assert (p_limit, s_limit) == (defaults.max_paths, defaults.max_trace_steps)
    assert paths <= defaults.max_paths and steps == defaults.max_trace_steps  # (the cascade outlasts the budget)
    assert case_passes == passes  # (the same probe work as at the default budget)

    result = evaluation.result
    budgets = result.outcome.execution.budgets
    # (the probes reached the allowance's step limit, recorded under the run limit it is taken from)
    assert budgets.exhausted_by_phase == {"untraced_light": ("max_trace_steps",)}
    assert default.result.outcome.execution.budgets.exhausted_by_phase == budgets.exhausted_by_phase
    assert budgets.limits["max_trace_steps"] == 200000 and budgets.exhausted == ("max_trace_steps",)
    assert result.outcome.execution.outcome.value == "COMPLETED"
    notice = _probe_notice(result)
    assert notice.numerical_context["budget"] == ["max_probe_steps"]
    assert notice.numerical_context["max_probe_steps"] == defaults.max_trace_steps
    assert notice.suggested_action == _probe_notice(default.result).suggested_action == untraced.probe_budget_capped_action()

    (plane,) = result.observations
    (part,) = _budget_part(plane)
    assert part.code == "MAX_PATHS" and part.upper > 0.0 and plane.power_complete is False

    assert result.observations == default.result.observations
    assert result.targets == default.result.targets
    mine, theirs = evaluation.results(), default.results()
    assert mine.monitor("image_plane") == theirs.monitor("image_plane")
    irradiance = mine.irradiance_map("image_plane")
    assert irradiance == theirs.irradiance_map("image_plane")
    assert irradiance["map_complete"] is False and irradiance["untraced_power_W"] > 0.0

    # the complete run's record holds the outcome in the result contract's vocabulary
    record = evaluation.run().local_validation
    assert record.simulation.outcome.execution.budgets.exhausted_by_phase == {"untraced_light": ("max_trace_steps",)}


def test_the_benchmark_fixture_is_the_kit_case():
    """``benchmarks/evaluation/aspheric_lens/project.json`` is os-optics-kit ``cases/aspheric-lens/project.json`` at
    f96b500, byte for byte, with its raised trace budget (the profile of issue #202)."""
    data = ASPHERIC.read_bytes()
    assert hashlib.sha256(data).hexdigest() == "3a21f17579691051de13eeb4ea3a1d46ac45bb89e40f5a41ee043be2d97c22c8"
    budget = json.loads(data)["compute_budget"]
    assert (budget["max_paths"], budget["max_trace_steps"]) == (8192, 200000)
