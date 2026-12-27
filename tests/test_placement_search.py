"""Search must spend a limited budget on distinct placements and preserve old results."""

from itertools import product
from math import prod
from random import Random

import pytest
from test_component_micro import inputs as inputs
from test_composition_support import package as package, request, sha
from test_iris_kernel import BOARD

from os_optics.assembly_plan.component_trials import TrialError
from os_optics.assembly_plan.composition import CompositionPlanner
from os_optics.assembly_plan.placement_search import PlacementSearch


def test_small_search_matches_exhaustive_enumeration():
    rng = Random(532)
    for sizes in ((), (1,), (3,), (2, 3, 4), (5, 2, 2, 3), (1, 3, 2, 1, 3, 3)):
        all_rows = set(product(*map(range, sizes)))
        options = [[dict(recipe=str(i // 2), id=i) for i in range(size)] for size in sizes]
        for _ in range(15):
            # Tree of deterministic local refusals, including both dead branches and rejected leaves.
            blocked = {row[:i] for row in sorted(all_rows) for i in range(1, len(row) + 1) if rng.random() < .035}
            expected = {r for r in all_rows if not any(r[:len(b)] == b for b in blocked)}
            tree = PlacementSearch(options)
            accepted, rejected = set(), set()
            for choices in tree:
                row = tuple(c["id"] for c in choices)
                for i in range(len(row)):
                    if row[:i + 1] in blocked:
                        assert row[:i + 1] not in rejected
                        rejected.add(row[:i + 1])
                        tree.reject(i)
                        break
                else:
                    assert row not in accepted
                    accepted.add(row)
            assert accepted == expected
            assert tree.skipped + len(accepted) + len(rejected) == prod(sizes)


def test_diversify_recipes_and_receivers_before_repeating_holes():
    stages = [dict(recipe="one", grid=[i, 1]) for i in range(4)] + [dict(recipe="two", grid=[1, 1])]
    loads = [dict(recipe="head", receiver={"kind": k}) for k in ("CAMERA", "CAMERA", "SCREEN")]
    seq = iter(PlacementSearch([stages, loads]))
    assert next(seq) == (stages[0], loads[0])
    assert next(seq) == (stages[4], loads[2])


@pytest.fixture
def bench(package, monkeypatch):
    mechanical, library = package
    planner = CompositionPlanner(mechanical, b"{}", library, trusted_sha256=sha(library))
    calls = []

    def place(state, choice):
        calls.append((state.group, choice["recipe"]))
        if choice["recipe"] == "obstructed":
            raise TrialError("PAYLOAD_COLLISION")
        state.results[state.group] = dict(choice=choice, scope="NOMINAL")

    monkeypatch.setattr(planner, "_place", place)
    groups = [dict(id="stage", choices=[dict(recipe="obstructed"), dict(recipe="alternative")])]
    for i, n in enumerate((2, 2, 2, 2, 2, 5)):
        groups.append(dict(id=f"holder{i}", choices=[dict(recipe="hole", grid=[j, 1]) for j in range(n)]))
    return planner, calls, dict(board_sku=BOARD, groups=groups, budget=2, order_budget=3)


def test_alternative_reached_with_two_attempts_instead_of_161(bench):
    planner, calls, req = bench
    solved = planner.solve(req)
    assert solved["groups"]["stage"]["choice"]["recipe"] == "alternative"
    assert [c for g, c in calls if g == "stage"] == ["obstructed", "alternative"]
    info = solved["search"]
    assert (info["allowed"], info["attempts"], info["skipped"], info["untested"]) == (320, 2, 159, 159)
    assert [(f["choice_index"], f["skipped"]) for f in info["failures"]] == [(0, 159)]
    assert not info["budget_exhausted"] and info["stop_reason"] == "OPTIMAL"
    assert planner.reopen(solved) == solved


def test_exhaustion_and_proven_infeasibility_are_distinct(bench):
    planner, _, req = bench
    with pytest.raises(TrialError, match="SEARCH_BUDGET_EXHAUSTED") as failure:
        planner.solve(dict(req, budget=1))
    stats = failure.value.details
    assert (stats["attempts"], stats["skipped"], stats["untested"]) == (1, 159, 160)
    assert stats["stop_reason"] == "ATTEMPT_LIMIT"
    req["groups"][0]["choices"][1] = dict(recipe="obstructed", grid=[2, 3])
    with pytest.raises(TrialError, match="NO_ALLOWED_LAYOUT") as failure:
        planner.solve(req)
    stats = failure.value.details
    assert (stats["attempts"], stats["skipped"], stats["untested"]) == (2, 318, 0)
    assert stats["stop_reason"] == "EXHAUSTIVE" and not stats["budget_exhausted"]


def test_versioned_replay_keeps_old_history_and_upgrades_new_edit(package):
    mechanical, library = package
    planner = CompositionPlanner(mechanical, b"{}", library, trusted_sha256=sha(library))
    original = planner._replay([request()], legacy_count=1)
    assert original["schema_version"] == "1.0" and "skipped" not in original["search"]
    assert planner.reopen(original) == original
    edited = planner.edit(original, request((7, 6)), expected_base=original["digest"])
    assert edited["schema_version"] == "1.1" and edited["legacy_revisions"] == 1
    assert edited["history"][0]["digest"] == original["digest"]
    assert planner.reopen(edited) == edited
    with pytest.raises(TrialError, match="STALE_OR_INCONSISTENT_COMPOSITION"):
        planner.reopen(dict(edited, legacy_revisions=0))
