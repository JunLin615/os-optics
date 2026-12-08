"""The probes' own trace budget (``validation.untraced.probe_budget``, issue #202).

The probe pass follows the light the beam trace does not follow (ghost reflections of uncoated faces, coating
transmissions, clipped light) strongest first, ghosts of ghosts down to the negligible level of its line. With uncoated
optics that cascade grows by several branches per order and ends at the trace budget, whatever its size: a run that raised
``max_paths`` / ``max_trace_steps`` for its beam trace (the kit's aspheric-lens case: 8192 / 200000) used to pay for up to
that many probes too, minutes for an upper bound a few per cent tighter on that case (its targets are spot sizes; a power
target a raised budget used to decide may now stay undecided, with no budget that decides it). The probes now trace on the
run's budget, each limit at most the Engine's default; light the probe budget leaves unfollowed is booked as before (a
``MAX_PATHS`` notice at ``untraced_light``, a ``BUDGET`` part with code ``MAX_PATHS`` in each plane's ``value_basis``,
``MAX_PATHS`` on the targets and exposures it leaves undecided). ``outcome.execution.budgets`` lists the run's limits the
probes reached; a limit of their own below the run's (``max_probe_*``) is no run budget and is not listed there. Where the
probes stop at their cap (the default, at or below the run's limit) the advice no longer says to raise the run's budget; a
run below the default budget whose own limit stopped them keeps its record byte for byte (the snapshots of
``test_fixtures_cli_freeze.py``).

The mechanism tests lower the Engine default the probes are held to (``PROBE_DEFAULT_*``) so a small window stack exercises
it in a fraction of a second; ``test_the_aspheric_lens_probe_pass_is_bounded_at_the_case_budget`` counts the probe work of
the kit case (one of its nine lines) at its own budget and the real defaults.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from os_optics import NumericalConfig, builders as B
from os_optics._vendor.shared_contracts.optical_design.scientific_result import ResultOutcomeV1
from os_optics.contracts import ProjectSnapshot, Target
from os_optics.local import EvaluationSession
from os_optics.optics.rays.tracer import Tracer
from os_optics.validation import untraced

from helpers import run
from test_coherent_exposure import _cw_rating

ASPHERIC = Path(__file__).resolve().parents[1] / "benchmarks" / "evaluation" / "aspheric_lens" / "project.json"
OLD_ACTION = "raise max_paths / max_trace_steps, or trace the reflections of the surfaces involved"
#: The lowered Engine default of the mechanism tests, and a raised run budget above it.
SMALL = (8, 40)
RAISED = NumericalConfig(max_paths=4096, max_trace_steps=16384)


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


def _stack(*, power_max_W: float | None = None) -> ProjectSnapshot:
    """Four uncoated 2 mm N-BK7 windows in series (eight faces facing each other: a ghost cascade far beyond any budget),
    the last one rated (a CW rating and its utilization target), and an absorbing plane behind them."""
    src = B.laser("SRC", wavelength_nm=532.0, power_W=1e-3, waist_radius_mm=0.8, position=(-50.0, 0.0, 0.0),
                  direction=(1.0, 0.0, 0.0))
    windows = [B.window(f"W{k}", thickness_mm=2.0, clear_radius_mm=12.7, material="N-BK7", position=(10.0 * k, 0.0, 0.0))
               for k in range(4)]
    windows[-1] = windows[-1].model_copy(update={"power_ratings": (_cw_rating(1000.0, 1.6, 532.0),)})
    targets = [Target(target_id="rating", device_id="W3", metric="power_rating_utilization", maximum=1.0)]
    if power_max_W is not None:
        targets.append(Target(target_id="power", observation_id="det", metric="power_W", maximum=power_max_W))
    det = B.observation_plane("det", position=(60.0, 0.0, 0.0), normal=(1.0, 0.0, 0.0), radius_mm=10.0, absorbing=True)
    return ProjectSnapshot(components=(src, *windows), observations=(det,), targets=tuple(targets))


def _probe_notice(result):
    """The full probe pass's ``MAX_PATHS`` notice (the first; a deeper pass for the exposures reports its own after it)."""
    return next(i for i in result.issues if i.code.value == "MAX_PATHS" and i.location == "untraced_light")


def _budget_part(observation):
    return [part for part in observation.value_basis["total_power_W"].omitted if part.part.value == "BUDGET"]


def test_the_probe_budget_is_the_run_budget_at_most_the_engine_default():
    defaults = NumericalConfig()
    assert (untraced.PROBE_DEFAULT_PATHS, untraced.PROBE_DEFAULT_STEPS) == (defaults.max_paths, defaults.max_trace_steps)
    assert untraced.probe_budget(defaults) == (defaults.max_paths, defaults.max_trace_steps)
    assert untraced.probe_budget(NumericalConfig(max_paths=8192, max_trace_steps=200000)) == (defaults.max_paths,
                                                                                             defaults.max_trace_steps)
    assert untraced.probe_budget(NumericalConfig(max_paths=64, max_trace_steps=500)) == (64, 500)
    assert untraced.probe_budget(NumericalConfig(max_paths=8192, max_trace_steps=100)) == (defaults.max_paths, 100)


def test_a_raised_run_budget_leaves_the_probes_at_their_own(small_default, passes):
    """The run at a raised budget follows exactly the untraced light of a run whose budget is the probes' (the same
    strongest-first order, stopped at the same count), so every plane, target and exposure is the same; only the
    budget's record differs: the probes' own limits are named in the notice, not listed as the run's."""
    first = _stack()
    probe = NumericalConfig(max_paths=SMALL[0], max_trace_steps=SMALL[1])
    raised = run(first, numerical=RAISED)
    raised_passes = list(passes)
    passes.clear()
    reference = run(first, numerical=probe)

    # the full pass and the exposures' deeper pass, each held to the probes' budget at either run budget
    assert len(raised_passes) == len(passes) == 2
    assert all((p_limit, s_limit) == SMALL and p <= SMALL[0] and s <= SMALL[1] for p_limit, s_limit, p, s in raised_passes)
    assert [(p, s) for *_, p, s in raised_passes] == [(p, s) for *_, p, s in passes]
    assert all(p == SMALL[0] or s == SMALL[1] for *_, p, s in raised_passes)  # (the cascade outlasts the budget)

    assert raised.observations == reference.observations
    assert raised.exposures == reference.exposures
    assert raised.targets == reference.targets
    assert raised.power_budget == reference.power_budget

    # the record: the run's limits, none of them reached (the probes' own are no run budget), and a COMPLETED execution;
    # the run at the probes' budget reached its own limits, and lists them
    budgets = raised.outcome.execution.budgets
    assert budgets.limits["max_paths"] == RAISED.max_paths and budgets.limits["max_trace_steps"] == RAISED.max_trace_steps
    assert "max_probe_paths" not in budgets.limits and "max_probe_steps" not in budgets.limits
    assert budgets.exhausted == () and budgets.exhausted_by_phase == {}
    assert budgets.affected_path_ids == () and budgets.affected_source_ids == ()
    assert set(reference.outcome.execution.budgets.exhausted_by_phase) == {"untraced_light"}
    assert raised.outcome.execution.outcome.value == "COMPLETED"
    ResultOutcomeV1.model_validate(raised.outcome.model_dump(mode="json"))  # (the result contract's vocabulary)

    # the notice states the probes' own budget and where to follow that light further
    notice, plain = _probe_notice(raised), _probe_notice(reference)
    ctx = notice.numerical_context
    assert ctx["max_probe_paths"] == SMALL[0] and ctx["max_probe_steps"] == SMALL[1]
    assert ctx["max_paths"] == RAISED.max_paths and ctx["max_trace_steps"] == RAISED.max_trace_steps
    assert set(ctx["budget"]) <= {"max_probe_paths", "max_probe_steps"} and ctx["budget"]
    assert f"{SMALL[0]} paths and {SMALL[1]} steps, the probes' own budget" in notice.message
    assert "os-optics results ghosts" in notice.suggested_action and "raise max_paths" not in notice.suggested_action
    # (at exactly the probes' cap the run's limits are the probes', reached: raising them follows no more either)
    assert plain.suggested_action == notice.suggested_action == untraced.probe_budget_capped_action()
    assert f"({SMALL[0]} paths and {SMALL[1]} steps)" in notice.suggested_action
    assert ctx["untraced_branches"] == plain.numerical_context["untraced_branches"] > 0
    assert ctx["untraced_power_W"] == plain.numerical_context["untraced_power_W"] > 0.0
    assert notice.status.value == "NOT_APPLICABLE"


def test_light_the_probe_budget_leaves_unfollowed_keeps_its_value_basis(small_default):
    """The plane, a power target inside its bounds, and the rated surface's exposure each say what the probe budget left
    open, under the raised run budget."""
    probe_run = run(_stack(), numerical=RAISED)
    (det,) = probe_run.observations
    (part,) = _budget_part(det)
    assert part.code == "MAX_PATHS"
    assert part.upper == pytest.approx(_probe_notice(probe_run).numerical_context["untraced_power_W"], rel=1e-12)
    assert det.power_complete is False and det.power_upper_bound_W >= det.total_power_W + part.upper

    # a maximum between the plane's power and its upper bound is undecided, naming the budget
    limit = (det.total_power_W + det.power_upper_bound_W) / 2.0
    result = run(_stack(power_max_W=limit), numerical=RAISED)
    power = next(t for t in result.targets if t.target_id == "power")
    assert power.assessment.value == "INDETERMINATE" and "MAX_PATHS" in power.issue_codes, (power.status, power.issue_codes)
    assert result.observations == probe_run.observations  # (a target's threshold changes nothing the run computes)

    # the rated window's exposure is incomplete and names the budget
    rated = [s for s in result.exposures.surfaces if s.element_id == "W3"]
    assert rated and all(not s.complete and "MAX_PATHS" in s.reason_codes for s in rated)


def test_a_limit_the_probe_budget_does_not_lower_keeps_its_name(small_default, passes):
    """Run budget 4096 paths, 30 steps against the probes' 8 / 40: the probes' path limit is their own, their step limit
    the run's."""
    result = run(_stack(), numerical=NumericalConfig(max_paths=4096, max_trace_steps=30))
    assert passes and all((p_limit, s_limit) == (SMALL[0], 30) for p_limit, s_limit, _, _ in passes)
    notice = _probe_notice(result)
    ctx = notice.numerical_context
    assert (ctx["max_probe_paths"], ctx["max_probe_steps"]) == (SMALL[0], 30)
    assert ctx["budget"] and set(ctx["budget"]) <= {"max_probe_paths", "max_trace_steps"}
    # (the run's own step limit, below the default, is listed when the probes reached it, and raising it follows more;
    # the probes' own path limit is not)
    reached = "max_trace_steps" in ctx["budget"]
    assert result.outcome.execution.budgets.exhausted_by_phase == ({"untraced_light": ("max_trace_steps",)} if reached else {})
    assert notice.suggested_action == (OLD_ACTION if reached else untraced.probe_budget_capped_action())


def test_the_advice_says_what_a_larger_run_budget_does_for_the_probes(small_default):
    """``probe_budget_raisable``: only a run's own limit below the Engine default, reached by the probes, is worth raising."""
    below, at, above = (NumericalConfig(max_paths=4, max_trace_steps=30), NumericalConfig(max_paths=SMALL[0], max_trace_steps=SMALL[1]),
                        NumericalConfig(max_paths=4096, max_trace_steps=16384))
    assert untraced.probe_budget_raisable(below, ("max_paths",)) and untraced.probe_budget_raisable(below, ("max_trace_steps",))
    assert not untraced.probe_budget_raisable(at, ("max_paths", "max_trace_steps"))
    assert not untraced.probe_budget_raisable(above, ("max_probe_paths", "max_probe_steps"))
    mixed = NumericalConfig(max_paths=4096, max_trace_steps=30)
    assert untraced.probe_budget_raisable(mixed, ("max_probe_paths", "max_trace_steps"))
    assert not untraced.probe_budget_raisable(mixed, ("max_probe_paths",))


def _dark_stack() -> ProjectSnapshot:
    """Six uncoated windows and a plane behind the source, facing back: only ghost light (untraced reflections followed by
    the probes) can reach it; the probe cascade outlasts any budget."""
    src = B.laser("SRC", wavelength_nm=532.0, power_W=1e-3, waist_radius_mm=0.8, position=(-50.0, 0.0, 0.0),
                  direction=(1.0, 0.0, 0.0))
    windows = [B.window(f"W{k}", thickness_mm=2.0, clear_radius_mm=12.7, material="N-BK7", position=(10.0 * k, 0.0, 0.0))
               for k in range(6)]
    back = B.observation_plane("back", position=(-60.0, 0.0, 0.0), normal=(-1.0, 0.0, 0.0), radius_mm=10.0, absorbing=False)
    return ProjectSnapshot(components=(src, *windows), observations=(back,))


@pytest.mark.parametrize("budget", [(4096, 16384), SMALL, (4, 30)])
def test_a_dark_plane_says_what_a_larger_run_budget_does_for_its_light(small_default, budget):
    """The ``OBSERVATION_NOT_REACHED`` action of a plane the probes' unfollowed light may reach offers a larger max_paths
    only where that follows more of it (a run limit below the probes' cap); at the cap it points to the ghost analysis."""
    cfg = NumericalConfig(max_paths=budget[0], max_trace_steps=budget[1])
    result = run(_dark_stack(), numerical=cfg)
    (plane,) = result.observations
    assert plane.status.value == "UNKNOWN"
    issue = next(i for i in result.issues if i.code.value == "OBSERVATION_NOT_REACHED")
    assert "UNTRACED_LIGHT_BUDGET" in issue.numerical_context["untraced_light"]
    raisable = untraced.probe_budget_raisable(cfg, _probe_notice(result).numerical_context["budget"])
    assert raisable == (budget == (4, 30))
    if raisable:
        assert untraced.probe_budget_capped_action() not in issue.suggested_action
        assert "a larger max_paths or max_interactions_per_path" in issue.suggested_action
    else:
        assert issue.suggested_action.startswith(untraced.probe_budget_capped_action())
        assert "max_paths or" not in issue.suggested_action and "os-optics results ghosts" in issue.suggested_action


@pytest.mark.parametrize("budget", [(4, 10), (64, 500)])
def test_a_run_at_or_below_the_default_budget_keeps_its_probe_record(budget, passes):
    """At or below the Engine default the probes trace on the run's own budget, as before: the same limits, names, notice
    and action (the snapshots of ``test_fixtures_cli_freeze.py`` hold such runs byte for byte)."""
    cfg = NumericalConfig(max_paths=budget[0], max_trace_steps=budget[1])
    result = run(_stack(), numerical=cfg)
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
    nm) and a power maximum on the image plane; ``default_budget``: without its raised trace budget."""
    doc = json.loads(ASPHERIC.read_text(encoding="utf-8"))
    doc["components"] = [c for c in doc["components"] if c.get("optical_role") != "source" or c["instance_id"] == "SRC0_1"]
    doc["targets"] = [t for t in doc["targets"] if t.get("source_id") == "SRC0_1"]
    doc["targets"].append({"target_id": "image_power", "observation_id": "image_plane", "metric": "power_W", "unit": "W",
                           "parameters": [], "maximum": 6.5e-4})
    if default_budget:
        doc["compute_budget"] = {k: v for k, v in doc["compute_budget"].items() if k not in ("max_paths", "max_trace_steps")}
    return doc


def test_the_aspheric_lens_probe_pass_is_bounded_at_the_case_budget(passes):
    """Issue #202's case at its own budget (8192 paths, 200000 steps): its probes stop at the Engine default (one line:
    2048 steps, 263 probe paths; all nine lines followed 8192 paths, 51895 steps, before), counted, not timed. The planes,
    targets and the results read from them equal the run at the default budget."""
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
    # (the probes reached their own step limit, not the run's 200000: no run budget is listed)
    assert budgets.exhausted == () and budgets.exhausted_by_phase == {}
    assert default.result.outcome.execution.budgets.exhausted_by_phase == {"untraced_light": ("max_trace_steps",)}
    assert result.outcome.execution.outcome.value == "COMPLETED"
    notice = _probe_notice(result)
    assert notice.numerical_context["budget"] == ["max_probe_steps"]
    assert notice.numerical_context["max_probe_steps"] == defaults.max_trace_steps
    assert notice.suggested_action == _probe_notice(default.result).suggested_action == untraced.probe_budget_capped_action()

    (plane,) = result.observations
    (part,) = _budget_part(plane)
    assert part.code == "MAX_PATHS" and part.upper > 0.0 and plane.power_complete is False
    assert plane.total_power_W < 6.5e-4 < plane.power_upper_bound_W
    power = next(t for t in result.targets if t.target_id == "image_power")
    assert power.assessment.value == "INDETERMINATE" and "MAX_PATHS" in power.issue_codes

    assert result.observations == default.result.observations
    assert result.targets == default.result.targets
    mine, theirs = evaluation.results(), default.results()
    assert mine.monitor("image_plane") == theirs.monitor("image_plane")
    irradiance = mine.irradiance_map("image_plane")
    assert irradiance == theirs.irradiance_map("image_plane")
    assert irradiance["map_complete"] is False and irradiance["untraced_power_W"] > 0.0

    # the complete run's record holds the outcome in the result contract's vocabulary
    record = evaluation.run().local_validation
    assert record.simulation.outcome.execution.budgets.exhausted_by_phase == {}


def test_the_benchmark_fixture_is_the_kit_case():
    """``benchmarks/evaluation/aspheric_lens/project.json`` is os-optics-kit ``cases/aspheric-lens/project.json`` at
    f96b500, byte for byte, with its raised trace budget (the profile of issue #202)."""
    data = ASPHERIC.read_bytes()
    assert hashlib.sha256(data).hexdigest() == "3a21f17579691051de13eeb4ea3a1d46ac45bb89e40f5a41ee043be2d97c22c8"
    budget = json.loads(data)["compute_budget"]
    assert (budget["max_paths"], budget["max_trace_steps"]) == (8192, 200000)
