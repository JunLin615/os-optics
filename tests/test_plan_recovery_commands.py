"""The recovery operation of ``os-optics assembly plan`` (os-optics #149, #146): the commands a drawing refusal or a plan of
a Project with configurations prints are argument lists (``next_argv``) that keep the plan's recorded settings and
carry the explicit ``--mechanical`` / ``--catalog`` inputs; a drawing recovery is one guarded edit of the drawn plan; a
historical revision gets read-only commands; and the printed texts run as printed in Git Bash, Windows PowerShell 5.1 and
PowerShell 7.

In-process tests run ``next_argv`` through ``main``; the shell test runs ``next_commands[shell]`` through
``shell_harness``. Only the documented placeholders (``RUN_DIR``, ``NEW_PLAN_DIR_<id>``, ``NEW_PLAN_DIR``,
``DRAWING_DIR``) are replaced; nothing is re-quoted, re-tokenized or appended.
"""

from __future__ import annotations

import io
import json
import shutil
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import derive_helpers as h
import pytest
import shell_harness
from mechanical_fixture import fixture_document
from plan_helpers import BOARD_150, MECHANICAL, catalog
from test_imported_project_plans import mirror_mount_only  # noqa: F401  (a fixture)

from os_optics import assembly_plan as ap
from os_optics._vendor.shared_contracts.optical_design import ProjectDocumentV2
from os_optics.cli import main
from os_optics.cli_plan_recovery import (CommandInputs, PreApplied, bound_run_record, next_payload, recovery_argvs,
                                         settings_argv)
from os_optics.client.shell_words import command_path
from os_optics.local import load_public_catalog
from os_optics.prescription import read_prescription_project

FIXTURES = Path(__file__).resolve().parent / "fixtures"
ZOOM = FIXTURES / "zmx" / "zoom" / "US20130335830_Example01P.zmx"
ZOOM_CATALOG = (FIXTURES / "zmx" / "zoom" / "catalog.json").as_posix()
PLAN = ["os-optics", "assembly", "plan"]
TABLE = "OS-CUSTOMER-OPTICAL-TABLE"
LENS = "OS-OPT-TEST-LENS-PCX-F100"
BREADBOARDS = {i["opensci_sku"] for i in fixture_document()["identities"] if i["kind"] == "BREADBOARD"}
TABLE_FLAGS = ["--customer-table", "600", "600", "--table-pitch-mm", "25", "--table-edge-offset-mm", "12.5", "--table-thread", "M6"]
SUPPLY = {"op": "set_supply", "item_id": "opt-1", "supply": "OPENSCI"}
CHAIN = {"op": "set_mounting", "item_id": "opt-1", "mounting": "CHAIN"}
REBIND = {"op": "rebind_catalogs"}
MOVE = {"op": "move_optic", "item_id": "opt-1", "delta_design_mm": [10.0, 0.0, 0.0]}


def run(*argv: str) -> tuple[int, dict | None]:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main([str(a) for a in argv])
    try:
        return code, json.loads(out.getvalue())
    except ValueError:
        return code, None


def mech(*paths: str) -> list[str]:
    return [word for path in (paths or MECHANICAL) for word in ("--mechanical", path)]


def inputs(catalog_file: str | None = None, *, mechanical=MECHANICAL) -> list[str]:
    """The inputs a printed command carries: each ``--mechanical`` file, then ``--catalog`` (absolute paths)."""

    out = [word for path in mechanical for word in ("--mechanical", command_path(path))]
    return out + (["--catalog", command_path(catalog_file)] if catalog_file else [])


def filled(argv: list[str], **places: str) -> list[str]:
    """``argv`` as ``main`` argv (without ``os-optics``), only placeholders replaced (also as a path's first part)."""

    assert argv[0] == "os-optics"
    out = []
    for word in argv[1:]:
        for name, value in places.items():
            if word == name or word.startswith(name + "/"):
                word = value + word[len(name):]
        out.append(word)
    return out


def follow(argv: list[str], tmp: Path, **places: str) -> tuple[int, dict | None]:
    """Run one printed command; ``view`` is checked by writing its page (it would open a browser)."""

    words = filled(argv, **places)
    if words[0] == "view":
        words += ["--write-html", str(tmp / "view.html")]
    return run(*words)


def shown(plan: str | Path, *extra: str) -> dict:
    code, doc = run(*PLAN[1:], "show", plan, "--json", *extra, *mech())
    assert code in (0, 1, 2) and doc is not None, doc
    return doc


def item(revision: dict, item_id: str) -> dict:
    return next(i for i in revision["items"] if i["item_id"] == item_id)


def board(revision: dict) -> dict:
    return next(i for i in revision["items"] if i["role"] == "BREADBOARD")


def purchase_skus(plan: str | Path, *extra: str) -> tuple[int, list[str]]:
    code, doc = run(*PLAN[1:], "bom", plan, "--purchase", *extra)
    if code != 0:
        return code, [doc["error"]["code"]] if doc and "error" in doc else []
    return code, sorted(line["opensci_sku"] for line in doc["bom"]["lines"])


def chain_skus(plan: str | Path, optic: str = "opt-1") -> set[str]:
    code, listed = run(*PLAN[1:], "show", plan, "--items", *mech())
    lens = next(i for i in listed["items"] if i["item_id"] == optic)
    revision = shown(plan)
    return {item(revision, part)["identity"]["opensci_sku"] for part in lens["chain"]}


def project_file(tmp: Path, name: str = "focus.json", payload: dict | None = None) -> str:
    path = tmp / name
    path.write_text(json.dumps(payload or h.project("focus", catalog()).payload()), encoding="utf-8")
    return str(path)


def derive_focus(tmp: Path, name: str, *options: str, mechanical: tuple[str, ...] = ()) -> str:
    plan = (tmp / name).as_posix()
    code, doc = run(*PLAN[1:], "derive", project_file(tmp, f"{name}.project.json"), "--out", plan, *options, *mech(*mechanical))
    assert code == 0, doc
    return plan


def is_command(argv: list[str], name: str) -> bool:
    return argv[:4] == [*PLAN, name] or (name == "view" and argv[:2] == ["os-optics", "view"])


# ------------------------------------------------------------------------------------------------ drawing recovery


def test_drawing_recovery_keeps_the_customer_table_and_settings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    plan = derive_focus(tmp_path, "table", "--customer-owned", "L1", *TABLE_FLAGS[:5], "--beam-height-mm", "80",
                        "--max-board-size-mm", "400", "300")
    code, ran = run(*PLAN[1:], "run-optics", plan, "--out", str(tmp_path / "run"), *mech())
    assert code == 0 and ran["optics_results"] == "CURRENT", ran
    before = shown(plan)
    assert board(before)["identity"]["opensci_sku"] == TABLE
    assert before["derive_options"]["customer_table"]["size_x_mm"] == 600.0 and before["derive_options"]["beam_height_mm"] == 80.0
    assert before["derive_options"]["max_board_size_mm"] == [400.0, 300.0] and before["derive_options"]["customer_owned"] == ["L1"]
    code, drawn = run(*PLAN[1:], "draw", plan, "--out", str(tmp_path / "refused"), *mech())
    assert code == 65 and drawn["error"]["code"] == "DRAWING_NOTHING_TO_DIMENSION"
    p = command_path(plan)
    assert drawn["error"]["details"]["next_argv"][0] == [*PLAN, "edit", p, *inputs(), "--expect-base", before["content_digest"], "--require-check",
                                     "--op", json.dumps(SUPPLY), "--op", json.dumps(CHAIN)]
    assert not any(is_command(argv, "derive") for argv in drawn["error"]["details"]["next_argv"])
    assert [argv[:4] for argv in drawn["error"]["details"]["next_argv"][1:]] == [
        [*PLAN, "draw"], [*PLAN, "preview"], ["os-optics", "view", p, "--mechanical"], [*PLAN, "bom"]]
    for argv in drawn["error"]["details"]["next_argv"]:
        code, doc = follow(argv, tmp_path, DRAWING_DIR=str(tmp_path / "drawing"))
        assert code == 0, (argv, doc)
    assert (tmp_path / "drawing" / "assembly_drawing.svg").is_file()
    after = shown(plan)
    assert after["status"]["state"] == "READY"
    assert after["revision"] == before["revision"] + 1 and after["origin"] == "EDIT"
    assert board(after)["item_id"] == board(before)["item_id"]
    assert board(after)["identity"] == board(before)["identity"] and board(after)["placement"] == board(before)["placement"]
    assert after["derive_options"] == before["derive_options"]  # the edit does not derive again
    lens, was = item(after, "opt-1"), item(before, "opt-1")
    assert (lens["supply"], lens["mounting"]) == ("OPENSCI", "CHAIN") and was["supply"] == "CUSTOMER_OWNED"
    assert lens["placement"]["pose_in_lab"] == was["placement"]["pose_in_lab"]
    assert after["bindings"]["optics_run"] == before["bindings"]["optics_run"] is not None
    assert after["status"]["optics_results"] == "CURRENT"
    code, skus = purchase_skus(plan)
    assert code == 0 and not BREADBOARDS & set(skus), skus
    assert LENS in skus and chain_skus(plan) <= set(skus) and len(chain_skus(plan)) == 3


def test_drawing_recovery_on_a_catalog_board_still_mounts_the_optic(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    plan = derive_focus(tmp_path, "catalog-board", "--customer-owned", "L1")
    before = shown(plan)
    assert board(before)["identity"]["opensci_sku"] == BOARD_150
    code, drawn = run(*PLAN[1:], "draw", plan, "--out", str(tmp_path / "refused"), *mech())
    assert code == 65 and drawn["error"]["code"] == "DRAWING_NOTHING_TO_DIMENSION"
    for argv in drawn["error"]["details"]["next_argv"]:
        code, doc = follow(argv, tmp_path, DRAWING_DIR=str(tmp_path / "drawing"))
        assert code == 0, (argv, doc)
    after = shown(plan)
    assert after["status"]["state"] == "READY"
    assert board(after)["identity"]["opensci_sku"] == BOARD_150 and board(after)["placement"] == board(before)["placement"]
    assert item(after, "opt-1")["mounting"] == "CHAIN"
    code, skus = purchase_skus(plan)
    assert code == 0 and BOARD_150 in skus and LENS in skus and chain_skus(plan) <= set(skus)


def test_drawing_fallback_keeps_the_focus_board_when_the_lens_becomes_mounted(tmp_path):
    plan = derive_focus(tmp_path, "focus-board", "--customer-owned", "L1")
    # The moved anchor cannot be mounted in place. Draw offers to derive the bound Project separately.
    move = {**MOVE, "delta_design_mm": [100, 0, 0]}
    code, moved = run(*PLAN[1:], "edit", plan, "--op", json.dumps(move), *mech())
    assert code == 0 and moved["status"] == "READY_WITH_WARNINGS"
    original = shown(plan)
    code, refused = run(*PLAN[1:], "draw", plan, "--out", str(tmp_path / "refused"), *mech())
    assert code == 65 and refused["error"]["code"] == "DRAWING_NOTHING_TO_DIMENSION"
    derive, draw = refused["error"]["details"]["next_argv"][:2]
    assert is_command(derive, "derive") and is_command(draw, "draw")
    new_plan = (tmp_path / "mounted").as_posix()
    code, derived = follow(derive, tmp_path, NEW_PLAN_DIR=new_plan)
    assert code == 0 and derived["board"] == board(original)["identity"]["opensci_sku"] == BOARD_150
    mounted = shown(new_plan)
    assert item(mounted, "opt-1")["mounting"] == "CHAIN"
    assert mounted["bindings"]["project"] == original["bindings"]["project"]
    assert follow(draw, tmp_path, NEW_PLAN_DIR=new_plan, DRAWING_DIR=str(tmp_path / "drawing"))[0] == 0
    assert shown(plan) == original


@pytest.mark.parametrize("height", [25, 400])
def test_unreachable_mount_height_keeps_the_board_and_reports_the_failed_chain(tmp_path, height):
    plan = derive_focus(tmp_path, "limit", "--customer-owned", "L1", "--beam-height-mm", str(height))
    before = shown(plan)
    code, refused = run(*PLAN[1:], "draw", plan, "--out", str(tmp_path / "refused"), *mech())
    assert code == 65 and refused["error"]["code"] == "DRAWING_NOTHING_TO_DIMENSION"
    derive = refused["error"]["details"]["next_argv"][0]
    assert is_command(derive, "derive")
    separate = (tmp_path / "unreachable").as_posix()
    code, candidate = follow(derive, tmp_path, NEW_PLAN_DIR=separate)
    assert code == 1 and candidate["status"] == "HAS_ERRORS"
    assert "HEIGHT_NOT_REACHABLE" in {f["code"] for f in candidate["findings"]}
    assert candidate["board"] == board(before)["identity"]["opensci_sku"] == BOARD_150
    assert shown(separate)["frame"]["translation_mm"] == before["frame"]["translation_mm"] == [75, 75, height]
    assert shown(plan) == before


def test_drawing_a_historical_revision_offers_read_only_commands(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    plan = derive_focus(tmp_path, "history", "--customer-owned", "L1", *TABLE_FLAGS[:3])
    code, moved = run(*PLAN[1:], "edit", plan, "--op", json.dumps(MOVE), *mech())
    assert code == 0 and moved["revision"] == 2, moved
    r2 = shown(plan)
    code, drawn = run(*PLAN[1:], "draw", plan, "--revision", "1", "--out", str(tmp_path / "refused"), *mech())
    assert code == 65 and drawn["error"]["code"] == "DRAWING_NOTHING_TO_DIMENSION"
    commands = drawn["error"]["details"]["next_argv"]
    assert not any(is_command(argv, "edit") or is_command(argv, "derive") for argv in commands)
    read_only = [argv for argv in commands if not is_command(argv, "draw")]
    assert [argv[:4] if argv[1] != "view" else argv[:2] for argv in read_only] == [
        [*PLAN, "preview"], ["os-optics", "view"], [*PLAN, "bom"]]
    assert all(argv[argv.index("--revision") + 1] == "1" for argv in read_only)
    assert commands[-1] == [*PLAN, "draw", command_path(plan), "--out", "DRAWING_DIR", *inputs()]  # the head
    assert "Revision 1 is not the head (2)" in drawn["error"]["details"]["next_note"]
    for argv in commands:
        code, doc = follow(argv, tmp_path, DRAWING_DIR=str(tmp_path / "drawing"))
        assert code == (65 if is_command(argv, "draw") else 0), (argv, doc)  # the head draw refuses r2 as well
    assert shown(plan)["content_digest"] == r2["content_digest"]
    # the head's own recovery keeps the head's change
    code, drawn = run(*PLAN[1:], "draw", plan, "--out", str(tmp_path / "refused"), *mech())
    assert code == 65 and drawn["error"]["details"]["next_argv"][0][:4] == [*PLAN, "edit"]
    for argv in drawn["error"]["details"]["next_argv"][:2]:
        code, doc = follow(argv, tmp_path, DRAWING_DIR=str(tmp_path / "head-drawing"))
        assert code in (0, 2), (argv, doc)
    r3 = shown(plan)
    assert r3["revision"] == 3 and r3["bindings"]["project"] == r2["bindings"]["project"]
    assert item(r3, "opt-1")["placement"]["pose_in_lab"] == item(r2, "opt-1")["placement"]["pose_in_lab"]
    assert item(r3, "opt-1")["mounting"] == "CHAIN"


def test_a_head_recovery_followed_after_the_head_moved_keeps_the_newer_head(tmp_path, monkeypatch, mirror_mount_only):
    monkeypatch.chdir(tmp_path)
    plan = derive_focus(tmp_path, "moved", "--customer-owned", "L1", *TABLE_FLAGS[:3])
    code, drawn = run(*PLAN[1:], "draw", plan, "--out", str(tmp_path / "refused"), *mech())
    assert code == 65
    kept = drawn["error"]["details"]["next_argv"]
    code, _ = run(*PLAN[1:], "edit", plan, "--op", json.dumps(MOVE), *mech())
    assert code == 0
    r2 = shown(plan)
    exits, replies = [], []
    for argv in kept:
        code, doc = follow(argv, tmp_path, DRAWING_DIR=str(tmp_path / "drawing"))
        exits.append(code)
        replies.append(doc)
    assert exits == [65, 65, 0, 0, 0], exits
    assert replies[0]["error"]["code"] == "BASE_CHANGED"
    assert replies[1]["error"]["code"] == "DRAWING_NOTHING_TO_DIMENSION"
    assert shown(plan)["content_digest"] == r2["content_digest"]  # the move survives
    # the draw printed r2's own recovery: follow it
    again = replies[1]["error"]["details"]["next_argv"]
    assert again[0][again[0].index("--expect-base") + 1] == r2["content_digest"]
    for argv in again[:2]:
        code, doc = follow(argv, tmp_path, DRAWING_DIR=str(tmp_path / "drawing-r2"))
        assert code in (0, 2), (argv, doc)
    r3 = shown(plan)
    assert r3["bindings"]["project"] == r2["bindings"]["project"]
    assert item(r3, "opt-1")["placement"]["pose_in_lab"] == item(r2, "opt-1")["placement"]["pose_in_lab"]
    assert board(r3)["identity"]["opensci_sku"] == TABLE
    # an OpenSci-supplied anchor (the mechanical document it was derived with holds no mount for the lens): its entry
    # has no ops; the guarded edit binds the drawing's mechanical document, whose mount it uses (#161), and mounts it
    anchor = derive_focus(tmp_path, "anchor", mechanical=(mirror_mount_only,))
    fresh = (tmp_path / "anchor-copy").as_posix()
    shutil.copytree(anchor, fresh)
    for target in (anchor, fresh):
        code, drawn = run(*PLAN[1:], "draw", target, "--out", str(tmp_path / "refused"), *mech())
        assert code == 65 and drawn["error"]["details"]["mountable"] == [{"item_id": "opt-1", "ops": []}]
        edit = drawn["error"]["details"]["next_argv"][0]
        assert edit == [*PLAN, "edit", command_path(target), *inputs(), "--expect-base", shown(target)["content_digest"],
                        "--require-check", "--op", json.dumps(REBIND), "--op", json.dumps(CHAIN)]
        if target == anchor:  # replayed after a move: refused, the move survives
            code, _ = run(*PLAN[1:], "edit", target, "--op", json.dumps(MOVE), *mech())
            moved = shown(target)
            code, doc = follow(edit, tmp_path)
            assert code == 65 and doc["error"]["code"] == "BASE_CHANGED"
            assert shown(target)["content_digest"] == moved["content_digest"]
            continue
        before = shown(target)
        assert "MOUNT_NOT_FOUND" in {f["code"] for f in before["findings"]}
        for argv in drawn["error"]["details"]["next_argv"][:2]:
            code, doc = follow(argv, tmp_path, DRAWING_DIR=str(tmp_path / "anchor-drawing"))
            assert code in (0, 2), (argv, doc)
        after = shown(target)
        codes = {f["code"] for f in after["findings"]}
        assert item(after, "opt-1")["mounting"] == "CHAIN" and "MOUNT_NOT_FOUND" not in codes
        assert "CATALOG_BINDING_CHANGED" not in codes and before["bindings"]["mechanical"] != after["bindings"]["mechanical"]
        assert board(after)["identity"] == board(before)["identity"]


def test_drawing_fallback_derives_into_a_separate_plan(tmp_path, monkeypatch):
    """Simulate a failed guarded edit on the two-optic fixture, then run its separate derive against the real plan."""

    monkeypatch.chdir(tmp_path)
    payload = h.with_hwp(h.project("focus", catalog()))
    plan = (tmp_path / "two optics").as_posix()
    code, doc = run(*PLAN[1:], "derive", project_file(tmp_path, "hwp.json", payload), "--out", plan, "--customer-owned", "L1",
                    "--customer-owned", "HWP", *TABLE_FLAGS[:3], *mech())
    assert code == 0 and doc["board"] == TABLE, doc
    unbound = ap.open_plan(plan, mechanical=MECHANICAL).head
    code, ran = run(*PLAN[1:], "run-optics", plan, "--out", str(tmp_path / "run"), *mech())
    assert code == 0 and ran["optics_results"] == "CURRENT"
    opened = ap.open_plan(plan, mechanical=MECHANICAL)
    head = opened.head
    assert {i.design_instance_id: i.item_id for i in head.items if i.role.value == "OPTIC"} == {"L1": "opt-1", "HWP": "opt-2"}
    mountable = [{"item_id": "opt-1", "ops": [SUPPLY]}]
    record = bound_run_record(opened, head)
    assert record == Path(plan) / "runs" / f"{head.bindings.optics_run.local_validation_hash.digest}.json" and record.is_file()
    given = CommandInputs(mechanical=tuple(MECHANICAL))
    p = command_path(plan)
    stored = command_path(Path(plan) / "projects" / f"{head.bindings.project.project_hash.digest}.json")
    refused = recovery_argvs(plan, head=head, project=None, inputs=given, mountable=mountable,
                             pre_applied=PreApplied(False, "PLAN_OP_INVALID", "ITEM_UNKNOWN"), run_record=record)
    derive = [*PLAN, "derive", stored, "--out", "NEW_PLAN_DIR", *TABLE_FLAGS, "--customer-owned=HWP", "--run",
              command_path(record), *inputs()]
    assert refused.argvs == [derive, [*PLAN, "draw", "NEW_PLAN_DIR", "--out", "DRAWING_DIR", *inputs()],
                             [*PLAN, "preview", p, "--out", "preview.zip", *inputs()], ["os-optics", "view", p, *inputs()],
                             [*PLAN, "bom", p, "--design", *inputs()]]
    assert not any(is_command(argv, "edit") for argv in refused.argvs)
    assert "PLAN_OP_INVALID, ITEM_UNKNOWN" in refused.note and f"{p} is not changed" in refused.note
    assert "NEW_PLAN_DIR" in refused.note and "run-optics" not in refused.note
    anchored = recovery_argvs(plan, head=head, project=None, inputs=given, mountable=mountable, pre_applied=PreApplied(False),
                              run_record=None)
    assert anchored.argvs[0] == [*PLAN, "derive", stored, "--out", "NEW_PLAN_DIR", *TABLE_FLAGS, "--customer-owned=HWP",
                                 *inputs()]
    assert "anchor" in anchored.note and "run-optics NEW_PLAN_DIR" in anchored.note
    assert next_payload(anchored.argvs, anchored.note)["next_note"] == anchored.note
    # the unbound plan's head has no run: none is printed either
    assert unbound.bindings.optics_run is None and bound_run_record(opened, unbound) is None
    head_digest = shown(plan)["content_digest"]
    new_plan = (tmp_path / "separate plan").as_posix()
    code, doc = run(*filled(derive, NEW_PLAN_DIR=new_plan))
    assert code == 0, doc
    separate = shown(new_plan)
    assert board(separate)["identity"]["opensci_sku"] == TABLE and separate["status"]["optics_results"] == "CURRENT"
    assert (item(separate, "opt-1")["supply"], item(separate, "opt-1")["mounting"]) == ("OPENSCI", "CHAIN")
    assert item(separate, "opt-2")["supply"] == "CUSTOMER_OWNED"
    assert shown(plan)["content_digest"] == head_digest


# ------------------------------------------------------------------------------------------------ configurations


@pytest.fixture(scope="module")
def zoom_table(tmp_path_factory):
    """The zoom Project on a 600 x 600 table, with ``--catalog`` and ``--mechanical``; RUN (the printed ``project run``)."""

    tmp = tmp_path_factory.mktemp("zoom-table")
    project = read_prescription_project(ZOOM, catalog=load_public_catalog(ZOOM_CATALOG))
    path = tmp / "zoom.project.json"
    path.write_text(json.dumps(project.payload()), encoding="utf-8")
    plan = (tmp / "zoom table").as_posix()
    code, derived = run(*PLAN[1:], "derive", str(path), "--out", plan, *TABLE_FLAGS[:3], "--catalog", ZOOM_CATALOG, *mech())
    assert code == 0 and derived["board"] == TABLE, derived
    run_dir = (tmp / "RUN").as_posix()
    code, ran = run(*filled(derived["next_argv"][0], RUN_DIR=run_dir))
    assert code == 0, ran
    return SimpleNamespace(tmp=tmp, project=project, project_file=str(path), plan=plan, derived=derived, run=run_dir)


def test_configuration_recovery_keeps_the_customer_table(zoom_table, tmp_path):
    z = zoom_table
    code, refused = run(*PLAN[1:], "run-optics", z.plan, "--out", str(tmp_path / "R"), "--catalog", ZOOM_CATALOG, *mech())
    assert code == 65 and refused["error"]["code"] == "CONFIGURATION_NOT_SELECTED"
    details = refused["error"]["details"]
    assert z.derived["next_argv"][:4] == details["next_argv"]  # one operation, two callers
    assert details["next_argv"][0] == ["os-optics", "project", "run", details["next_argv"][0][3], "--out-dir", "RUN_DIR",
                                       "--catalog", command_path(ZOOM_CATALOG)]
    assert details["next_argv"][1] == [*PLAN, "derive", "RUN_DIR/configurations/config-1/project.json", "--run",
                                       "RUN_DIR/configurations/config-1", "--from", command_path(z.plan), "--out",
                                       "NEW_PLAN_DIR_config-1", *TABLE_FLAGS, *inputs(ZOOM_CATALOG)]
    assert [argv for argv in z.derived["next_argv"] if argv[:2] == ["os-optics", "view"]] == [
        ["os-optics", "view", command_path(z.plan), *inputs(ZOOM_CATALOG)]]  # (#160: view reads the same catalog file)
    assert "catalog import" not in z.derived.get("next_note", "")
    c1 = (tmp_path / "c1").as_posix()
    code, planned = run(*filled(details["next_argv"][1], RUN_DIR=z.run, **{"NEW_PLAN_DIR_config-1": c1}))
    assert code == 0 and planned["optics_results"] == "CURRENT" and planned["board"] == TABLE, planned
    assert shown(c1, "--catalog", ZOOM_CATALOG)["derive_options"]["customer_table"] == \
        shown(z.plan, "--catalog", ZOOM_CATALOG)["derive_options"]["customer_table"]
    code, checked = run(*PLAN[1:], "check", c1, "--run", f"{z.run}/configurations/config-2", "--catalog", ZOOM_CATALOG, *mech())
    assert code == 0 and checked["optics_results"] == "STALE"
    code, skus = purchase_skus(c1, "--catalog", ZOOM_CATALOG)
    assert (code, skus) == (65, ["PURCHASE_BOM_EMPTY"])


def test_run_optics_refuses_a_configuration_plan_without_mechanical_documents(zoom_table, tmp_path, monkeypatch):
    """``CONFIGURATION_NOT_SELECTED`` does not wait for mechanical documents (they only word a note)."""

    monkeypatch.delenv("OS_OPTICS_MECHANICAL_CATALOG", raising=False)
    code, refused = run(*PLAN[1:], "run-optics", zoom_table.plan, "--out", str(tmp_path / "R"), "--catalog", ZOOM_CATALOG)
    assert code == 65 and refused["error"]["code"] == "CONFIGURATION_NOT_SELECTED", refused
    assert refused["error"]["details"]["next_argv"][1][:4] == [*PLAN, "derive"]
    assert not (tmp_path / "R").exists()


def test_a_run_directory_with_spaces_goes_into_the_argument_lists(zoom_table, tmp_path):
    """The documented route for a directory whose path has spaces: replace the placeholder inside the arguments of
    ``next_argv`` and run the lists without a shell (a printed text takes a name without spaces or quotes)."""

    z = zoom_table
    run_dir = (tmp_path / "it's a run dir").as_posix()
    c1 = (tmp_path / "plan config 1").as_posix()
    commands = z.derived["next_argv"]
    code, ran = run(*filled(commands[0], RUN_DIR=run_dir))
    assert code == 0, ran
    code, planned = run(*filled(commands[1], RUN_DIR=run_dir, **{"NEW_PLAN_DIR_config-1": c1}))
    assert code == 0 and planned["optics_results"] == "CURRENT" and planned["board"] == TABLE, planned
    assert shown(c1, "--catalog", ZOOM_CATALOG)["derive_options"] == shown(z.plan, "--catalog", ZOOM_CATALOG)["derive_options"]


def _two_configuration_focus() -> dict:
    """The focus Project with two configurations that place L1 10 mm before and after its base place."""

    payload = h.project("focus", catalog()).payload()
    lens = next(c for c in payload["components"] if c["instance_id"] == "L1")
    x, y, z = lens["nominal_pose"]["position_mm"]
    payload["configurations"] = [
        {"configuration_id": cid, "label": cid, "component_poses": [
            {"instance_id": "L1", "nominal_pose": {**lens["nominal_pose"], "position_mm": [x + dx, y, z]}}]}
        for cid, dx in (("near", -10.0), ("far", 10.0))]
    return ProjectDocumentV2.model_validate(payload).payload()


def test_configuration_recovery_honours_a_later_supply_edit(tmp_path):
    payload = _two_configuration_focus()
    supplies = {}
    for edited in (True, False):
        plan = (tmp_path / f"plan-{edited}").as_posix()
        code, doc = run(*PLAN[1:], "derive", project_file(tmp_path, f"two-{edited}.json", payload), "--out", plan,
                        "--customer-owned", "L1", *TABLE_FLAGS[:3], *mech())
        assert code == 0, doc
        if edited:
            code, doc = run(*PLAN[1:], "edit", plan, "--op", json.dumps(SUPPLY), *mech())
            assert code == 0, doc
        code, refused = run(*PLAN[1:], "run-optics", plan, "--out", str(tmp_path / "R"), *mech())
        assert code == 65 and refused["error"]["code"] == "CONFIGURATION_NOT_SELECTED"
        commands = refused["error"]["details"]["next_argv"]
        assert len(commands) == 3
        owned = [word for argv in commands[1:] for word in argv if word.startswith("--customer-owned")]
        assert owned == ([] if edited else ["--customer-owned=L1", "--customer-owned=L1"])
        run_dir, new_plan = (tmp_path / f"run-{edited}").as_posix(), (tmp_path / f"near-{edited}").as_posix()
        code, ran = run(*filled(commands[0], RUN_DIR=run_dir))
        assert code in (0, 1) and ran["execution"]["complete"], ran  # 1: a moved lens fails the focus target
        code, planned = run(*filled(commands[1], RUN_DIR=run_dir, **{"NEW_PLAN_DIR_near": new_plan}))
        assert code in (0, 1, 2) and planned["board"] == TABLE, planned
        supplies[edited] = item(shown(new_plan), "opt-1")["supply"]
    assert supplies == {True: "OPENSCI", False: "CUSTOMER_OWNED"}


class _Parsed(BaseException):
    """Raised once the CLI has parsed its arguments (nothing runs)."""


def _parsed(words: list[str]):
    """The namespace the real CLI parser gives ``main`` argv ``words`` (parse only: nothing runs); a usage error (64)
    fails the test."""

    from os_optics import cli_commerce

    captured = {}
    real = cli_commerce.ArgumentParser.parse_args

    def stop(self, args=None, namespace=None):
        captured["ns"] = real(self, args, namespace)
        raise _Parsed

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cli_commerce.ArgumentParser, "parse_args", stop)
        try:
            main(list(words))
        except _Parsed:
            return captured["ns"]
        except SystemExit as exc:
            raise AssertionError(f"{words} did not parse (exit {exc.code})") from None
    raise AssertionError(f"{words} did not parse")


def _capture_derive(argv: list[str]):
    return _parsed(["assembly", "plan", "derive", "p.json", "--out", "o", *argv])


def test_an_unexpressible_recorded_setting_is_named_not_printed(zoom_table):
    """Exercise a malformed recorded thread by bypassing the table contract in memory."""

    z = zoom_table
    plan = ap.open_plan(z.plan, catalog=ZOOM_CATALOG, mechanical=MECHANICAL)
    head = plan.head
    options = head.derive_options
    odd = head.model_copy(update={"derive_options": options.model_copy(update={
        "customer_table": options.customer_table.model_copy(update={"thread": "1_4-20"})})})
    recovery = recovery_argvs(z.plan, head=odd, project=plan.project(head), configurations=True,
                              inputs=CommandInputs(catalog=ZOOM_CATALOG, mechanical=tuple(MECHANICAL)))
    assert [argv[:3] for argv in recovery.argvs] == [["os-optics", "project", "run"]]  # no config derive
    for needle in ("'1_4-20'", "--table-thread", "1/4-20", "derive_plan"):
        assert needle in recovery.note, needle
    payload = next_payload(recovery.argvs, recovery.note)
    assert payload["next_argv"] == recovery.argvs and payload["next_note"] == recovery.note
    # the printed project run parses (it would not exit 64)
    assert _parsed(filled(recovery.argvs[0], RUN_DIR="r")).catalog == command_path(ZOOM_CATALOG)
    # numbers and keys the parser reads back unchanged
    budget = {"max_chain_placements": 1, "max_geometry_checks": 1, "time_limit_s": 120.0}
    cases = [({"beam_height_mm": -1e-05, "budget": budget}, [], ["--beam-height-mm=-0.00001"]),
             ({"max_board_size_mm": [1e20, 300.0], "budget": budget}, [], ["--max-board-size-mm", "100000000000000000000", "300"]),
             ({"budget": budget}, ["-k"], ["--customer-owned=-k"]),
             ({"budget": {**budget, "time_limit_s": 0.5}}, [], ["--time-limit", "0.5"]),
             ({"budget": {"max_chain_placements": 1, "max_geometry_checks": 1}}, [], ["--time-limit", "0"]),
             ({"customer_table": {"size_x_mm": 600.0, "size_y_mm": 450.0, "pitch_mm": 25.4, "edge_offset_mm": 12.7,
                                  "thread": "1/4-20", "thickness_mm": 31.75}, "budget": budget}, [],
              ["--customer-table", "600", "450", "--table-pitch-mm", "25.4", "--table-edge-offset-mm", "12.7",
               "--table-thread", "1/4-20", "--table-thickness-mm", "31.75"]),
             ({"customer_table": {"size_x_mm": 600.0, "size_y_mm": 300.5, "pitch_mm": 25.4, "edge_offset_mm": 12.7,
                                  "thread": "-x"}, "budget": budget}, [],
              ["--customer-table", "600", "300.5", "--table-pitch-mm", "25.4", "--table-edge-offset-mm", "12.7",
               "--table-thread=-x"])]
    for options_payload, owned, expected in cases:
        settings = settings_argv(options_payload, customer_owned=owned)
        assert settings.argv == expected and not settings.unexpressible
        ns = _capture_derive(settings.argv)
        if "beam_height_mm" in options_payload:
            assert ns.beam_height_mm == options_payload["beam_height_mm"]
        if "max_board_size_mm" in options_payload:
            assert ns.max_board_size_mm == options_payload["max_board_size_mm"]
        if owned:
            assert ns.customer_owned == owned
        if "customer_table" in options_payload:
            table = options_payload["customer_table"]
            assert ns.customer_table == [table["size_x_mm"], table["size_y_mm"]] and ns.table_pitch_mm == table["pitch_mm"]
            assert ns.table_edge_offset_mm == table["edge_offset_mm"] and ns.table_thread == table["thread"]
            assert ns.table_thickness_mm == table.get("thickness_mm")
    assert settings_argv({"beam_height_mm": float("inf"), "budget": budget}, customer_owned=[]).unexpressible
    searched = settings_argv({"budget": {**budget, "max_chain_placements": 7}}, customer_owned=[],
                             policy_budget={"max_chain_placements": 9, "max_geometry_checks": 1})
    assert searched.argv == [] and searched.search_only == ["max_chain_placements 7 (the policy's: 9)"]


def test_run_directory_refusals_carry_the_derive_settings_and_inputs(zoom_table, tmp_path):
    z = zoom_table
    digest = shown(z.plan, "--catalog", ZOOM_CATALOG)["content_digest"]
    code, refused = run(*PLAN[1:], "derive", z.project_file, "--run", z.run, "--from", z.plan, *TABLE_FLAGS[:3],
                        "--customer-owned", "L1", "--plan-id", "zoom-plan", "--catalog", ZOOM_CATALOG, *mech())
    assert code == 65 and refused["error"]["code"] == "RUN_HAS_CONFIGURATIONS"
    commands = refused["error"]["details"]["next_argv"]
    directory = command_path(Path(z.run) / "configurations" / "config-1")
    # (#160: the refused command's --plan-id goes with each derive, and check's --tolerance with each check)
    assert commands[0] == [*PLAN, "derive", f"{directory}/project.json", "--run", directory, "--from", command_path(z.plan),
                           "--out", "NEW_PLAN_DIR_config-1", *TABLE_FLAGS, "--customer-owned=L1", "--plan-id", "zoom-plan",
                           *inputs(ZOOM_CATALOG)]
    assert len(commands) == 3 and len(refused["error"]["details"]["next"]) == 3
    c1 = (tmp_path / "from run dir").as_posix()
    code, planned = run(*filled(commands[0], **{"NEW_PLAN_DIR_config-1": c1}))
    assert code == 0 and planned["optics_results"] == "CURRENT" and planned["board"] == TABLE, planned
    assert shown(z.plan, "--catalog", ZOOM_CATALOG)["content_digest"] == digest
    code, refused = run(*PLAN[1:], "check", z.plan, "--run", z.run, "--revision", "1", "--tolerance", "max_total_triangles=250000",
                        "--catalog", ZOOM_CATALOG, *mech())
    assert code == 65 and refused["error"]["code"] == "RUN_HAS_CONFIGURATIONS"
    commands = refused["error"]["details"]["next_argv"]
    assert commands[1] == [*PLAN, "check", command_path(z.plan), "--run", command_path(Path(z.run) / "configurations" / "config-2"),
                           "--revision", "1", "--tolerance", "max_total_triangles=250000", *inputs(ZOOM_CATALOG)]
    code, checked = run(*filled(commands[1]))
    assert code == 0 and checked["optics_results"] == "STALE"


# ------------------------------------------------------------------------------------------------ real shells


def _shell_json(done) -> dict | None:
    try:
        return json.loads(done.stdout)
    except ValueError:
        return None


def _substituted(text: str, **places: str) -> str:
    """A printed text with only placeholders replaced (each placeholder by a plain relative name)."""

    for name, value in sorted(places.items(), key=lambda pair: -len(pair[0])):
        text = text.replace(name, value)
    return text


@pytest.mark.parametrize("runner", shell_harness.RUNNERS)
def test_printed_recovery_runs_verbatim_in_shells(runner, tmp_path):
    shell_harness.require(runner)
    from os_optics.client.shell_words import command_line

    shell = shell_harness.printed_shell(runner)  # (both PowerShells read the powershell text)

    root = tmp_path / "it's a dir"
    root.mkdir()
    shutil.copy(MECHANICAL[0], root / "mech cat.json")
    shutil.copy(ZOOM_CATALOG, root / "zoom cat.json")
    zoom = read_prescription_project(ZOOM, catalog=load_public_catalog(ZOOM_CATALOG))
    (root / "zoom.project.json").write_text(json.dumps(zoom.payload()), encoding="utf-8")
    (root / "focus.project.json").write_text(json.dumps(h.project("focus", catalog()).payload()), encoding="utf-8")
    given = ["--catalog", "zoom cat.json", "--mechanical", "mech cat.json"]

    def sh(text: str) -> tuple[int, dict | None, str]:
        done = shell_harness.run_text(runner, text, cwd=root)
        return done.returncode, _shell_json(done), done.stderr

    def typed(*argv: str) -> str:  # a command the test types (not a printed one)
        return command_line(["os-optics", *argv], shell)

    def texts(payload: dict) -> list[str]:
        return payload["next_commands"][shell]

    def reopen(name: str, *extra: str) -> dict:
        return shown(root / name, *extra, "--catalog", str(root / "zoom cat.json"))

    code, derived, err = sh(typed("assembly", "plan", "derive", "zoom.project.json", "--out", "zoom plan", *TABLE_FLAGS[:3],
                                  "--table-thread", "1/4-20", "--table-pitch-mm", "25.4", "--table-thickness-mm", "31.75", *given))
    assert code == 0 and derived["board"] == TABLE, err
    # the derive summary: the project run of every configuration, then the config-1 derive
    places = {"RUN_DIR": "run1", "NEW_PLAN_DIR_config-1": "c1", "NEW_PLAN_DIR_config-2": "c2", "NEW_PLAN_DIR_config-3": "c3",
              "DRAWING_DIR": "drawing"}
    for text in texts(derived)[:2]:
        code, doc, err = sh(_substituted(text, **places))
        assert code == 0, (text, err)
    c1 = reopen("c1")
    assert c1["status"]["optics_results"] == "CURRENT" and board(c1)["identity"]["opensci_sku"] == TABLE
    table = c1["derive_options"]["customer_table"]
    assert table["thread"] == "1/4-20" and table["pitch_mm"] == 25.4 and table["thickness_mm"] == 31.75
    code, checked = run(*PLAN[1:], "check", root / "c1", "--run", root / "run1/configurations/config-2", "--catalog",
                        root / "zoom cat.json", *mech())
    assert code == 0 and checked["optics_results"] == "STALE"
    # the run-optics refusal (CONFIGURATION_NOT_SELECTED): its config-2 derive
    code, refused, err = sh(typed("assembly", "plan", "run-optics", "zoom plan", "--out", "R", *given))
    assert code == 65 and refused["error"]["code"] == "CONFIGURATION_NOT_SELECTED", err
    code, doc, err = sh(_substituted(texts(refused["error"]["details"])[2], **places))
    assert code == 0 and doc["optics_results"] == "CURRENT" and doc["board"] == TABLE, err
    # the derive refusal of a whole run directory (RUN_HAS_CONFIGURATIONS): its config-3 derive
    code, refused, err = sh(typed("assembly", "plan", "derive", "zoom.project.json", "--run", "run1", "--out", "D",
                                  *TABLE_FLAGS[:3], *given))
    assert code == 65 and refused["error"]["code"] == "RUN_HAS_CONFIGURATIONS", err
    code, doc, err = sh(_substituted(texts(refused["error"]["details"])[2], **places))
    assert code == 0 and doc["optics_results"] == "CURRENT" and doc["board"] == TABLE, err
    # the check refusal of a whole run directory: one line
    code, refused, err = sh(typed("assembly", "plan", "check", "zoom plan", "--run", "run1", *given))
    assert code == 65 and refused["error"]["code"] == "RUN_HAS_CONFIGURATIONS", err
    code, doc, err = sh(texts(refused["error"]["details"])[0])
    assert code == 0, err
    # the drawing recovery: the guarded edit with its two JSON ops, then the draw
    code, derived, err = sh(typed("assembly", "plan", "derive", "focus.project.json", "--out", "p 4", "--customer-owned", "L1",
                                  *TABLE_FLAGS[:3], "--mechanical", "mech cat.json"))
    assert code == 0 and derived["board"] == TABLE, err
    before = shown(root / "p 4")
    code, drawn, err = sh(typed("assembly", "plan", "draw", "p 4", "--out", "refused", "--mechanical", "mech cat.json"))
    assert code == 65 and drawn["error"]["code"] == "DRAWING_NOTHING_TO_DIMENSION", err
    edit, draw = texts(drawn["error"]["details"])[:2]
    code, doc, err = sh(edit)
    assert code == 0 and doc["revision"] == 2 and doc["status"] == "READY" and doc["findings"] == [], (edit, doc, err)
    code, doc, err = sh(_substituted(draw, **places))
    assert code == 0 and doc["drawing_status"] == "DETAILED_ASSEMBLY_DRAWING" and doc["delivery_ready"], (draw, doc, err)
    assert (root / "drawing" / "assembly_drawing.svg").is_file()
    after = shown(root / "p 4")
    assert board(after)["identity"]["opensci_sku"] == TABLE and after["derive_options"] == before["derive_options"]
    assert item(after, "opt-1")["placement"]["pose_in_lab"] == item(before, "opt-1")["placement"]["pose_in_lab"]
    code, skus = purchase_skus(root / "p 4")
    assert code == 0 and not BREADBOARDS & set(skus) and LENS in skus


def test_a_command_a_note_names_reads_back_in_both_shells():
    """#160: a note that names a command in prose writes it as a text both shells read back unchanged -- a path with a
    space or an apostrophe included -- with the inputs of the printing command."""
    import shlex

    from os_optics.cli_plan_recovery import CommandInputs, named_command

    catalog = "/tmp/a catalog/it's.json"
    argv = ["os-optics", "assembly", "plan", "run-optics", "NEW_PLAN_DIR", "--out", "RUN_DIR",
            *CommandInputs(catalog=catalog, mechanical=("/tmp/my parts.json",)).argv()]
    assert shlex.split(named_command(argv)) == argv
