"""A native micro mount case must reclose its support and occupancy on the chosen board."""

from copy import deepcopy
from hashlib import sha256
import json

import pytest
from test_component_micro import MOUNT, inputs as inputs
from test_iris_kernel import BOARD
from test_plan_cli import run
from test_plan_lens_seat import packed

from os_optics.assembly_plan.component_trials import LIBRARY, TrialError, encode
from os_optics.assembly_plan.composition import LIBRARY as INPUTS, CompositionPlanner, digest


def sha(raw):
    return sha256(raw).hexdigest()


@pytest.fixture
def package(inputs):
    data, case = inputs
    doc = json.loads(data)
    (mount,) = [p for p in doc["identities"] if p["opensci_sku"] == MOUNT]
    doc["identities"].remove(mount)
    base = packed(doc)
    pins = dict(mechanical_sha256=sha(base), optical_sha256=sha(b"{}"))
    entry = dict(kind="fixed_lens", sku=MOUNT, identity=mount, cases=[dict(case, optical_path_status="UNVERIFIED")])
    library = encode(dict(schema=LIBRARY, schema_version="1.0", entries=[entry], **pins))
    recipes = {"seated": dict(kind="fixed_lens", sku=MOUNT, case=case["id"], requires=["CHANGE_STUD", "CHANGE_RING"])}
    raw = encode(
        dict(
            schema=INPUTS,
            schema_version="1.0",
            bindings=pins,
            libraries={sha(library): library.decode()},
            recipes=recipes,
        )
    )
    return base, raw


def request(grid=(6, 5), **options):
    choice = dict(recipe="seated", approve=["CHANGE_STUD", "CHANGE_RING"], grid=list(grid)) | options
    return dict(board_sku=BOARD, groups=[dict(id="focus", choices=[choice], require_board=True)])


def test_micro_grid_replay_and_atomic_changes(package):
    mechanical, library = package
    planner = CompositionPlanner(mechanical, b"{}", library, trusted_sha256=sha(library))
    original = planner.solve(request())
    assert len(original["design_bom"]["parts"]) == 6
    assert original["occupied"] == [{"grid": [6, 5], "owner": "focus"}]
    assert {p["role"] for p in original["design_bom"]["removed"]} == {"SUPPLIED_RING", "ORIGINAL_STUD"}
    (post,) = [p for p in original["design_bom"]["parts"] if p["role"] == "POST"]
    assert post["bounds_mm"][-1][-1] == post["pose"]["position_mm"][2] + 75 + 3
    changed = planner.edit(original, request((7, 6)), expected_base=original["digest"])
    for before, after in zip(original["design_bom"]["parts"], changed["design_bom"]["parts"], strict=True):
        delta = [b - a for a, b in zip(before["pose"]["position_mm"], after["pose"]["position_mm"])]
        assert delta == pytest.approx([0, 0, 0] if before["role"] == "BREADBOARD" else [25, 25, 0])
    wrong = deepcopy(changed)
    wrong["groups"]["focus"]["seat"] = {}
    wrong["digest"] = digest({k: v for k, v in wrong.items() if k != "digest"})
    with pytest.raises(TrialError, match="STALE_OR_INCONSISTENT_COMPOSITION"):
        planner.reopen(wrong)
    for invalid, code in [
        (request(approve=[]), "APPROVAL_REQUIRED"),
        (request(stud={}), "UNSUPPORTED_CHOICE"),
        (dict(request(), occupied=[[6, 5]]), "BOARD_HOLE_OCCUPIED"),
        (request((False, 1)), "INVALID_BOARD_HOLE"),
    ]:
        with pytest.raises(TrialError) as exc:
            planner.edit(original, invalid, expected_base=original["digest"])
        assert exc.value.details["failures"][0]["reason"] == code
    assert planner.reopen(original) == original


def test_solver_cli_never_overwrites_a_snapshot(tmp_path, package):
    data, library = package

    def save(name, raw):
        p = tmp_path / name
        p.write_bytes(raw)
        return str(p)

    args = [
        "--catalog",
        save("optical", b"{}"),
        "--mechanical",
        save("mechanical", data),
        "--library",
        save("inputs", library),
        "--library-sha256",
        sha(library),
    ]

    def call(action, *items):
        return run("assembly", "plan", "compose", action, *items, *args, mechanical=())

    assert set(call("list")[1]["recipes"]) == {"seated"}
    path = str(tmp_path / "composition.json")
    command = ["--request", save("request", encode(request())), "--out", path]
    status, saved, err = call("solve", *command, "--html", str(tmp_path / "view.html"))
    assert status == 0, (saved, err)
    assert (tmp_path / "view.html").stat().st_size > 0
    assert call("reopen", path)[1] == saved
    assert call("solve", *command)[0] != 0
    assert call("edit", path, "--expected-base", "f" * 64, *command)[0] != 0
    assert call("reopen", path)[1] == saved


def test_retry_releases_a_greedy_hole_and_obeys_locks_and_budget(package, monkeypatch):
    # Isolate the ordering policy with two small providers. Use the real Layout.claim and replay.
    mechanical, library = package
    planner = CompositionPlanner(mechanical, b"{}", library, trusted_sha256=sha(library))

    def place(state, choice):
        grid = choice.get("grid")
        if grid is None:
            grid = [6, 5] if (6, 5) not in state.holes else [6, 6]
        state.claim(state.group, [grid])
        state.results[state.group] = dict(choice=choice, scope="NOMINAL", grid=grid)

    monkeypatch.setattr(planner, "_place", place)
    flexible = dict(id="first", choices=[dict(recipe="seated")])
    fixed = dict(id="second", choices=[dict(recipe="seated", grid=[6, 5])])
    base = dict(board_sku=BOARD, groups=[flexible, fixed])
    with pytest.raises(TrialError, match="FIXED_LAYOUT_REJECTED"):
        planner.solve(base)
    for patch in (dict(order_budget=1), dict(order_budget=2, budget=1)):
        with pytest.raises(TrialError, match="SEARCH_BUDGET_EXHAUSTED") as error:
            planner.solve(dict(base, **patch))
        assert error.value.details["attempts"] == 1
        assert error.value.details["stop_reason"] == ("ATTEMPT_LIMIT" if "budget" in patch else "ORDER_LIMIT")
        assert error.value.details["pending_orders"] == 1
        assert error.value.details["untested"] == 0
    with pytest.raises(TrialError, match="INVALID_ORDER_BUDGET"):
        planner.solve(dict(base, order_budget=True))
    allowed = dict(base, order_budget=2, budget=2)
    result = planner.solve(allowed)
    assert planner.reopen(result) == result and result["request"] == allowed
    assert result["search"]["attempts"] == 2
    assert result["search"]["allowed"] == 2 and result["search"]["skipped"] == 0
    assert [o["order"] for o in result["search"]["orders"]] == [["first", "second"], ["second", "first"]]
    assert result["groups"]["first"]["grid"] == [6, 6] and result["groups"]["second"]["grid"] == [6, 5]
    for first in (dict(flexible, locked=True), dict(fixed, id="first")):
        with pytest.raises(TrialError, match="FIXED_LAYOUT_REJECTED") as error:
            planner.solve(dict(allowed, groups=[first, fixed]))
        assert error.value.details["attempts"] == (1 if first.get("locked") else 2)


def test_retry_does_not_approve_or_remove_a_choice(package):
    mechanical, library = package
    planner = CompositionPlanner(mechanical, b"{}", library, trusted_sha256=sha(library))
    with pytest.raises(TrialError, match="FIXED_LAYOUT_REJECTED") as exc:
        planner.solve(dict(request(approve=[]), order_budget=3))
    assert exc.value.details["attempts"] == 1
    assert exc.value.details["failures"][0]["reason"] == "APPROVAL_REQUIRED"
