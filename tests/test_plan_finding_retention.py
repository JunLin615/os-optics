"""Known derive findings across plan edits (#112): a purchase-only edit keeps them, ``revert_to`` restores the target
revision's, and a change of placement, hardware or supply (or a new derivation) is what clears them.

The case: the synthetic focus Project (an OpenSci lens, ``opt-1``) derived with the mechanical fixture reduced to its
kinematic mirror mount, so no mount holds the lens: ``READY_WITH_WARNINGS`` with ``MOUNT_NOT_FOUND`` on ``opt-1``. Every
step runs through the CLI; ``show`` (a reopen) and ``check`` must agree with the edit's answer."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import derive_helpers as h
import pytest
from mechanical_fixture import fixture_document, fixture_path
from plan_helpers import BOARD_150, catalog

from os_optics.assembly_plan.mechanical import canonical_mechanical_bytes, seal_mechanical_document
from os_optics.cli import main

MIRROR_MOUNT_ONLY = "OS-MECH-TEST-MIRROR-MOUNT-KIN-D25"
LENS = "OS-OPT-TEST-LENS-PCX-F100"
FOUND = "MOUNT_NOT_FOUND"
FULL = fixture_path().as_posix()


def run(*argv: str) -> tuple[int, dict]:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(list(argv))
    return code, json.loads(out.getvalue())


@pytest.fixture(scope="module")
def inputs(tmp_path_factory) -> tuple[str, str]:
    """(the focus Project file, the mechanical fixture with only the mirror mount)."""

    root = tmp_path_factory.mktemp("retention")
    project = root / "focus.project.json"
    project.write_text(json.dumps(h.project("focus", catalog()).payload()), encoding="utf-8")
    document = fixture_document()
    document["identities"] = [i for i in document["identities"] if i["kind"] != "MOUNT" or i["opensci_sku"] == MIRROR_MOUNT_ONLY]
    mirror = root / "mirror-mount-only.json"
    mirror.write_bytes(canonical_mechanical_bytes(seal_mechanical_document(document)))
    return project.as_posix(), mirror.as_posix()


def mount_finding(summary: dict) -> list[tuple[str, list[str], str]]:
    return [(f["finding_id"], f["item_ids"], f["severity"]) for f in summary["findings"] if f["code"] == FOUND]


def derived(tmp_path: Path, inputs) -> tuple[str, dict]:
    project, mirror = inputs
    plan = (tmp_path / "plan").as_posix()
    code, out = run("assembly", "plan", "derive", project, "--out", plan, "--mechanical", mirror)
    assert code == 0 and out["status"] == "READY_WITH_WARNINGS", out
    assert [(ids, severity) for _, ids, severity in mount_finding(out)] == [(["opt-1"], "WARNING")]
    return plan, out


def edit(plan: str, mechanical: str, *ops: dict) -> tuple[int, dict]:
    return run("assembly", "plan", "edit", plan, *[a for op in ops for a in ("--op", json.dumps(op))], "--mechanical", mechanical)


def reopened(plan: str, mechanical: str, expected: dict) -> None:
    """``show`` and ``check`` of the head agree with ``expected`` (an edit or derive answer): status and finding ids."""

    for command in ("show", "check"):
        code, out = run("assembly", "plan", command, plan, "--mechanical", mechanical)
        assert code == 0 and out["revision"] == expected["revision"] and out["status"] == expected["status"], out
        assert sorted(f["finding_id"] for f in out["findings"]) == sorted(f["finding_id"] for f in expected["findings"])


def purchase_lines(plan: str, mechanical: str) -> list[tuple[str, int, str]]:
    code, out = run("assembly", "plan", "bom", plan, "--purchase", "--mechanical", mechanical)
    assert code == 0, out
    return [(line["opensci_sku"], line["quantity"], line["purpose"]) for line in out["bom"]["lines"]]


@pytest.mark.parametrize("op", [{"op": "set_purchase", "item_id": "opt-1", "selected": True, "spare_units": 1},
                                {"op": "pin", "item_id": "opt-1", "pinned": True}], ids=["set_purchase", "pin"])
def test_a_purchase_or_pin_edit_keeps_the_known_mount_finding(tmp_path, inputs, op):
    plan, first = derived(tmp_path, inputs)
    mirror = inputs[1]
    before = purchase_lines(plan, mirror)
    code, out = edit(plan, mirror, op)
    assert code == 0 and out["revision"] == 2 and out["status"] == "READY_WITH_WARNINGS", out
    assert mount_finding(out) == mount_finding(first) and out["findings_resolved"] == [] and out["findings_added"] == []
    assert out["ops"][0]["changed_items"] == ["opt-1"]
    reopened(plan, mirror, out)
    after = purchase_lines(plan, mirror)
    if op["op"] == "set_purchase":  # the requested BOM change still happens
        assert after == before + [(LENS, 1, "SPARE")]
    else:
        assert after == before


def test_revert_to_restores_the_target_revisions_derive_findings(tmp_path, inputs):
    plan, first = derived(tmp_path, inputs)
    mirror = inputs[1]
    board = first["board"]
    code, deselected = edit(plan, mirror, {"op": "set_purchase", "item_id": "brd-1", "selected": False})
    assert code == 0 and mount_finding(deselected) == mount_finding(first)
    assert board not in [sku for sku, _, _ in purchase_lines(plan, mirror)]
    code, reverted = edit(plan, mirror, {"op": "revert_to", "revision": 1})
    assert code == 0 and reverted["revision"] == 3 and reverted["status"] == first["status"], reverted
    assert sorted(f["finding_id"] for f in reverted["findings"]) == sorted(f["finding_id"] for f in first["findings"])
    reopened(plan, mirror, reverted)
    assert (board, 1, "PLAN") in purchase_lines(plan, mirror)
    code, history = run("assembly", "plan", "history", plan)
    assert [(line["kind"], line["base_revision"] if "base_revision" in line else None, line["result_revision"])
            for line in history["lines"]] == [("DERIVE", None, 1), ("EDIT", 1, 2), ("REVERT", 2, 3)]
    # a genuine later change: mounting the lens with hardware that holds it clears the finding, a revert restores it
    code, mounted = edit(plan, FULL, {"op": "set_mounting", "item_id": "opt-1", "mounting": "CHAIN"})
    assert code == 0 and mounted["revision"] == 4 and mount_finding(mounted) == []
    code, again = edit(plan, FULL, {"op": "revert_to", "revision": 3})
    assert code == 0 and again["revision"] == 5 and mount_finding(again) == mount_finding(first)


def test_each_op_reports_its_own_changes_after_a_revert_in_the_same_edit(tmp_path, inputs):
    """#161: an op that changes an item a revert_to earlier in the same edit already touched still names it in its own
    changed_items; the purchase BOM gains the spare line it adds."""
    plan, _ = derived(tmp_path, inputs)
    mirror = inputs[1]
    code, _ = edit(plan, mirror, {"op": "set_purchase", "item_id": "opt-1", "selected": True, "spare_units": 1})
    assert code == 0
    code, out = edit(plan, mirror, {"op": "revert_to", "revision": 1},
                     {"op": "set_purchase", "item_id": "opt-1", "selected": True, "spare_units": 2})
    assert code == 0 and out["revision"] == 3, out
    assert "opt-1" in out["ops"][0]["changed_items"] and out["ops"][1]["changed_items"] == ["opt-1"]
    assert (LENS, 2, "SPARE") in purchase_lines(plan, mirror)



def test_rebinding_a_catalog_that_holds_the_lens_drops_the_mount_finding(tmp_path, inputs):
    """#161: ``MOUNT_NOT_FOUND`` was computed against the mirror-only document; rebinding the full fixture (it has a lens
    mount) evaluates it again and drops it, and nothing reports the old binding any more. The lens stays an anchor that
    ``set_mounting CHAIN`` then mounts from the bound catalog."""

    plan, first = derived(tmp_path, inputs)
    (found, _, _), = mount_finding(first)
    code, out = edit(plan, FULL, {"op": "rebind_catalogs"})
    assert code == 0 and out["revision"] == 2 and mount_finding(out) == [], out
    assert found in out["findings_resolved"] and out["ops"][0]["changed_items"] == []
    assert "CATALOG_BINDING_CHANGED" not in {f["code"] for f in out["findings"]}
    reopened(plan, FULL, out)
    code, mounted = edit(plan, FULL, {"op": "set_mounting", "item_id": "opt-1", "mounting": "CHAIN"})
    assert code == 0 and mount_finding(mounted) == [] and not any(f["code"] == "CATALOG_BINDING_CHANGED" for f in mounted["findings"])


def test_rebinding_a_catalog_without_a_lens_mount_keeps_the_mount_finding(tmp_path, inputs):
    """The finding is evaluated again, not dropped: a catalog that still has no mount for the lens keeps it (same id),
    in the same edit after a revert_to too."""

    plan, first = derived(tmp_path, inputs)
    mirror = inputs[1]
    code, out = edit(plan, mirror, {"op": "rebind_catalogs"})
    assert code == 0 and mount_finding(out) == mount_finding(first) and out["findings_resolved"] == [], out
    code, rebound = edit(plan, FULL, {"op": "rebind_catalogs"})
    assert code == 0 and mount_finding(rebound) == []
    code, again = edit(plan, mirror, {"op": "revert_to", "revision": 1}, {"op": "rebind_catalogs"})
    assert code == 0 and mount_finding(again) == mount_finding(first), again
    reopened(plan, mirror, again)


@pytest.mark.parametrize("ops", [
    [{"op": "set_mounting", "item_id": "opt-1", "mounting": "CHAIN"}],
    [{"op": "set_purchase", "item_id": "opt-1", "selected": True, "spare_units": 1},
     {"op": "set_mounting", "item_id": "opt-1", "mounting": "CHAIN"}],
    [{"op": "revert_to", "revision": 1}, {"op": "set_mounting", "item_id": "opt-1", "mounting": "CHAIN"}],
], ids=["mount", "purchase-then-mount", "revert-then-mount"])
def test_fitting_hardware_that_holds_the_lens_clears_the_finding(tmp_path, inputs, ops):
    plan, _ = derived(tmp_path, inputs)
    code, out = edit(plan, FULL, *ops)
    assert code == 0 and mount_finding(out) == [] and "CATALOG_BINDING_CHANGED" in {f["code"] for f in out["findings"]}, out
    reopened(plan, FULL, out)


def test_mounting_then_reverting_in_one_edit_keeps_the_target_finding(tmp_path, inputs):
    plan, first = derived(tmp_path, inputs)
    code, out = edit(plan, FULL, {"op": "set_mounting", "item_id": "opt-1", "mounting": "CHAIN"}, {"op": "revert_to", "revision": 1})
    assert code == 0 and mount_finding(out) == mount_finding(first), out


def test_deriving_again_with_a_catalog_that_holds_the_lens_clears_the_finding(tmp_path, inputs):
    project, _ = inputs
    plan, first = derived(tmp_path, inputs)
    assert first["board"] == BOARD_150
    code, out = run("assembly", "plan", "derive", project, "--from", plan, "--out", plan, "--mechanical", FULL)
    assert code == 0 and out["revision"] == 2 and mount_finding(out) == [], out
    assert out["board"] == first["board"]
    reopened(plan, FULL, out)
    code, shown = run("assembly", "plan", "show", plan, "--items", "--mechanical", FULL)
    items = {i["item_id"]: i for i in shown["items"]}
    lens = items["opt-1"]
    assert code == 0 and lens["identity"] == LENS and lens["mounting"] == "CHAIN", lens
    assert items[lens["chain"][0]]["identity"] == "OS-MECH-TEST-LENS-MOUNT-XY-D25"


def test_revert_drops_a_plan_wide_finding_the_target_did_not_have(tmp_path, inputs):
    """``SEARCH_BUDGET_EXHAUSTED`` of a re-derive with a tiny time limit is not carried into a revert to revision 1."""

    project, _ = inputs
    plan = (tmp_path / "plan").as_posix()
    code, first = run("assembly", "plan", "derive", project, "--out", plan, "--mechanical", FULL)
    assert code == 0
    code, limited = run("assembly", "plan", "derive", project, "--from", plan, "--out", plan, "--time-limit", "0.000001",
                        "--mechanical", FULL)
    assert code == 2 and "SEARCH_BUDGET_EXHAUSTED" in {f["code"] for f in limited["findings"]}, limited
    code, reverted = edit(plan, FULL, {"op": "revert_to", "revision": 1})
    assert code == 0 and reverted["status"] == first["status"]
    assert sorted(f["finding_id"] for f in reverted["findings"]) == sorted(f["finding_id"] for f in first["findings"])
