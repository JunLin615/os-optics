"""``os-optics order quote BOM.json [--confirm REVIEW.json]``: purchase BOM v2 with OpenSci's line review, the review
file and its confirmation, the version-1 bridge, the local checks, and ``order create`` of a quote whose changes are not
confirmed -- against the stand-in Commercial API (``commerce_stub``, BOM-only facts of DESIGN_P section 1)."""

from __future__ import annotations

import json
import ntpath
import os
import stat
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

from commerce_stub import AGENT_SCOPES, StubServer, StubState, credential_for
from os_optics.assembly_plan.schemas import BomReviewV1
from os_optics.cli import main
from os_optics.cli_commerce import TOKEN_FILE_WITHHELD, _selection_argv
from os_optics.client import RECOVERY_HINTS, OpenSciClient, Recovery, canonical_json_bytes, idempotency_key_for
from os_optics.client.bom_review import (_windows_reserved_name, bom_request_digest, confirmation_problems,
                                        purchase_bom_body)
from os_optics.client.errors import CONFIRM_BOM_HINT
from os_optics.client.shell_words import command_path, printed_command
from test_commerce_cli import token_file
from test_commerce_client import AGENT, RESOLUTION_ID, new_state

OPTIC = "OS-OPT-TEST"
MOUNT = "OS-MECH-KM-1"
POST = "OS-MECH-TR-40"
SCHEMA = "opensci.commercial.part_list_submission"


@pytest.fixture()
def stub():
    with StubServer(new_state()) as server:
        yield server


@pytest.fixture()
def env(stub, tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    for name in ("OPENSCI_TOKEN", "OPENSCI_TOKEN_FILE", "OPENSCI_ACCOUNT_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("OPENSCI_API_URL", stub.url)
    monkeypatch.setenv("OPENSCI_TOKEN_FILE", str(token_file(tmp_path / "agent-token", AGENT)))
    return home


def cli(capsys, *argv: str) -> tuple[int, dict]:
    code = main(list(argv))
    out = capsys.readouterr().out
    return code, json.loads(out) if out.strip() else {}


def write_bom(path: Path, lines: list[dict[str, Any]], **extra: Any) -> Path:
    path.write_text(json.dumps({"schema": SCHEMA, "schema_version": "2", "lines": lines, **extra}, indent=1), encoding="utf-8")
    return path


def posts(stub) -> list[dict[str, Any]]:
    return [r for r in stub.state.requests if r["method"] == "POST" and r["path"] == "/api/v1/part-list-submissions"]


TWO_LINES = [{"opensci_sku": OPTIC, "quantity": 2}, {"opensci_sku": MOUNT, "quantity": 2}]


def test_collecting_offline_quote_tests_does_not_fetch_the_public_catalog_for_other_files(request, monkeypatch):
    """The Windows job selects these tests by file. Pytest creates sibling nodes before filtering by path."""
    import conftest

    calls = []

    def unavailable():
        calls.append("requested")
        raise RuntimeError("offline")

    monkeypatch.setattr(conftest, "_real_store", unavailable)
    parent = request.node.parent.parent
    path = Path(__file__).resolve()
    assert conftest.pytest_pycollect_makemodule(path, parent) is None
    sibling = conftest.pytest_pycollect_makemodule(path.with_name("test_benchmark_designs.py"), parent)
    assert calls == []
    missing = list(sibling.collect())
    assert calls == ["requested"]
    assert missing and all(item.reason == "offline" for item in missing)


def test_a_two_line_bom_with_part_numbers_and_quantities_is_orderable(env, capsys, stub, tmp_path):
    bom = write_bom(tmp_path / "bom.json", TWO_LINES)
    code, quote = cli(capsys, "order", "quote", str(bom))
    assert code == 0 and quote["status"] == "ORDERABLE" and quote["replayed"] is False and quote["lines"] == 2
    assert quote["next_command"] == f"os-optics order create {quote['resolution_id']}"
    assert [line["status"] for line in quote["bom_review"]["lines"]] == ["OK", "OK"]
    sent = posts(stub)[0]
    body = json.loads(sent["body"])
    assert body == {"schema": SCHEMA, "schema_version": "2", "lines": TWO_LINES}
    assert sent["headers"]["Idempotency-Key"] == idempotency_key_for("part-list-submit", canonical_json_bytes(body))
    code, again = cli(capsys, "order", "quote", str(bom), "--json")  # the same BOM: the same request, a replay
    assert code == 0 and again["replayed"] is True and again["resolution_id"] == quote["resolution_id"]
    assert again["response"]["resolution"]["bom_review"]["status"] == "ORDERABLE"
    assert {r["headers"]["Idempotency-Key"] for r in posts(stub)} == {sent["headers"]["Idempotency-Key"]}
    assert not (tmp_path / "bom.review.json").exists()
    code, placed = cli(capsys, "order", "create", quote["resolution_id"])
    assert code == 0 and placed["order"]["integrity"]["commercial_resolution_id"] == quote["resolution_id"]


def test_changed_lines_are_reviewed_confirmed_and_only_then_ordered(env, capsys, stub, tmp_path):
    """A plan-exported subset: optic, mount, a spare post, and a part number OpenSci does not supply."""

    lines = [{"line_id": "L1", "opensci_sku": OPTIC, "quantity": 1, "purpose": "PLAN"},
             {"line_id": "L2", "opensci_sku": MOUNT, "quantity": 1, "purpose": "PLAN"},
             {"line_id": "L3", "opensci_sku": "OS-MECH-NOT-SUPPLIED", "quantity": 1, "purpose": "PLAN"},
             {"line_id": "L4", "opensci_sku": POST, "quantity": 1, "purpose": "SPARE"}]
    bom = write_bom(tmp_path / "plan-bom.json", lines)
    code, quote = cli(capsys, "order", "quote", str(bom))
    review_path = tmp_path / "plan-bom.review.json"
    assert code == 1 and quote["status"] == "CHANGES_REQUIRED" and quote["review"] == str(review_path)
    assert [(l["line_id"], l["status"]) for l in quote["changed_lines"]] == [("L3", "NOT_ORDERABLE")]
    next_argv = ["os-optics", "order", "quote", command_path(bom), "--schema-version", "2", "--confirm",
                 command_path(review_path)]
    assert quote["next_argv"] == next_argv and quote["round"] == 1  # (no --json: the first call had none)
    assert (quote["next_command"], quote["next_shells"], quote["next_commands"]) == tuple(printed_command(next_argv))
    code, again = cli(capsys, "order", "quote", str(bom), "--json")  # the same request: a replay, the same review
    assert code == 1 and again["replayed"] is True and again["next_argv"] == [*next_argv, "--json"]
    assert again["response"]["resolution_id"] == quote["resolution_id"]
    review = json.loads(review_path.read_text(encoding="utf-8"))
    assert review["schema"] == "os-optics.bom_review" and review["resolution_id"] == quote["resolution_id"]
    assert review["round"] == 1 and review["bom_request_sha256"] == bom_request_digest(json.loads(bom.read_text("utf-8")))
    assert review["submitted"]["lines"] == lines and review["bom_review"] == quote["bom_review"]
    proposed = review["proposed_confirmation"]
    assert [l["line_id"] for l in proposed["lines"]] == ["L1", "L2", "L4"] and proposed["lines"][2]["purpose"] == "SPARE"
    assert proposed["confirmed_changes"] == {"resolution_id": quote["resolution_id"],
                                             "decisions": [{"line_id": "L3", "decision": "REMOVED"}]}
    # the quote with unconfirmed changes cannot be ordered
    code, refused = cli(capsys, "order", "create", quote["resolution_id"])
    assert code == 67 and refused["error"]["code"] == "BOM_CHANGES_UNCONFIRMED"
    assert refused["error"]["recovery"] == "CONFIRM_BOM_CHANGES" and "--confirm REVIEW.json" in refused["error"]["hint"]
    # the confirmation: its body is the proposed confirmation, as written
    code, confirmed = cli(capsys, "order", "quote", str(bom), "--confirm", str(review_path))
    assert code == 0 and confirmed["status"] == "ORDERABLE" and confirmed["confirmed"] is True
    assert confirmed["resolution_id"] != quote["resolution_id"]
    assert json.loads(posts(stub)[-1]["body"]) == proposed
    assert confirmed["bom_review"]["confirmed_changes"]["reviewed_resolution_id"] == quote["resolution_id"]
    code, placed = cli(capsys, "order", "create", confirmed["resolution_id"])
    assert code == 0 and placed["order"]["integrity"]["commercial_resolution_id"] == confirmed["resolution_id"]


def test_an_edited_confirmation_is_checked_by_the_service_rule_before_sending(env, capsys, stub, tmp_path):
    stub.state.max_line_quantity = 5
    lines = [{"line_id": "L1", "opensci_sku": OPTIC, "quantity": 9}, {"line_id": "L2", "opensci_sku": MOUNT, "quantity": 1},
             {"line_id": "L3", "opensci_sku": POST, "quantity": 1}]
    stub.state.bom_unavailable = {POST}
    bom = write_bom(tmp_path / "bom.json", lines)
    assert cli(capsys, "order", "quote", str(bom))[0] == 1
    review_path = tmp_path / "bom.review.json"
    review = json.loads(review_path.read_text(encoding="utf-8"))
    assert {l["line_id"]: l["status"] for l in review["bom_review"]["lines"]} == {
        "L1": "ABOVE_LIMIT", "L2": "OK", "L3": "TEMPORARILY_UNAVAILABLE"}
    sent = len(posts(stub))

    def edited(name: str, decisions: list[dict], lines_: list[dict]) -> Path:
        document = json.loads(json.dumps(review))
        document["proposed_confirmation"]["confirmed_changes"]["decisions"] = decisions
        document["proposed_confirmation"]["lines"] = lines_
        path = tmp_path / name
        path.write_text(json.dumps(document), encoding="utf-8")
        return path

    keep = {"line_id": "L2", "opensci_sku": MOUNT, "quantity": 1, "purpose": "PLAN"}
    fewer = {"line_id": "L1", "opensci_sku": OPTIC, "quantity": 5, "purpose": "PLAN"}
    cases = {
        "DOES_NOT_RESOLVE": ([{"line_id": "L1", "decision": "QUANTITY_CHANGED", "quantity": 5},
                              {"line_id": "L3", "decision": "QUANTITY_CHANGED", "quantity": 1}],
                             [fewer, keep, {"line_id": "L3", "opensci_sku": POST, "quantity": 1, "purpose": "PLAN"}]),
        "MISSING_DECISION": ([{"line_id": "L1", "decision": "REMOVED"}], [keep]),
        "NOT_FLAGGED": ([{"line_id": "L1", "decision": "REMOVED"}, {"line_id": "L2", "decision": "REMOVED"},
                         {"line_id": "L3", "decision": "REMOVED"}], [keep]),
        "LINES_DIFFER": ([{"line_id": "L1", "decision": "REMOVED"}, {"line_id": "L3", "decision": "REMOVED"}],
                         [keep, fewer]),
    }
    for reason, (decisions, lines_) in cases.items():
        code, refused = cli(capsys, "order", "quote", str(bom), "--confirm", str(edited(f"{reason}.json", decisions, lines_)))
        assert code == 65 and refused["error"]["code"] == "CONFIRMATION_INCONSISTENT", reason
        assert reason in [p["reason"] for p in refused["error"]["details"]["problems"]], reason
    assert len(posts(stub)) == sent  # nothing was sent
    # a quantity change resolves an ABOVE_LIMIT line; a substitute replaces the unavailable post
    good = edited("good.json", [{"line_id": "L1", "decision": "QUANTITY_CHANGED", "quantity": 5},
                                {"line_id": "L3", "decision": "SUBSTITUTED", "opensci_sku": "OS-MECH-PH-40", "quantity": 1}],
                  [fewer, keep, {"line_id": "L3", "opensci_sku": "OS-MECH-PH-40", "quantity": 1, "purpose": "PLAN"}])
    code, confirmed = cli(capsys, "order", "quote", str(bom), "--confirm", str(good))
    assert code == 0 and confirmed["status"] == "ORDERABLE"


def test_a_bom_with_no_suppliable_line_writes_its_review_and_cannot_be_confirmed(env, capsys, stub, tmp_path):
    bom = write_bom(tmp_path / "bom.json", [{"opensci_sku": "OS-OPT-UNKNOWN", "quantity": 1}])
    out = tmp_path / "reviews" / "r.json"
    out.parent.mkdir()
    code, refused = cli(capsys, "order", "quote", str(bom), "--review-out", str(out))
    assert code == 67 and refused["error"]["code"] == "BOM_NOT_ORDERABLE" and refused["review"] == str(out)
    assert "No line of this BOM can be supplied now" in refused["error"]["hint"]
    review = json.loads(out.read_text(encoding="utf-8"))
    assert review["resolution_id"] is None and "proposed_confirmation" not in review
    assert BomReviewV1.model_validate(review).round == 1
    assert review["bom_review"]["lines"][0]["status"] == "NOT_ORDERABLE"
    sent = len(posts(stub))
    code, impossible = cli(capsys, "order", "quote", str(bom), "--confirm", str(out))
    assert code == 65 and impossible["error"]["code"] == "CONFIRMATION_NOT_POSSIBLE" and len(posts(stub)) == sent


def test_service_refusals_of_a_confirmation_carry_their_hint(env, capsys, stub, tmp_path):
    bom = write_bom(tmp_path / "bom.json", [{"line_id": "L1", "opensci_sku": OPTIC, "quantity": 1},
                                            {"line_id": "L2", "opensci_sku": "OS-MECH-NOPE", "quantity": 1}])
    assert cli(capsys, "order", "quote", str(bom))[0] == 1
    review_path = tmp_path / "bom.review.json"
    review = json.loads(review_path.read_text(encoding="utf-8"))
    # the reviewed quote was purged by retention (or belongs to another organization): 404
    stub.state.bom_reviews.clear()
    code, gone = cli(capsys, "order", "quote", str(bom), "--confirm", str(review_path))
    assert code == 67 and gone["error"]["code"] == "RESOLUTION_NOT_FOUND"
    requote = printed_command(["os-optics", "order", "quote", command_path(bom)])[0]
    assert f"quote the BOM again ({requote})" in gone["error"]["hint"]
    # the service's own check refuses (here: the named quote needs no changes, a review file edited by hand)
    code, fresh = cli(capsys, "order", "quote", str(write_bom(tmp_path / "ok.json", [{"opensci_sku": OPTIC, "quantity": 3}])))
    assert code == 0
    review["resolution_id"] = fresh["resolution_id"]
    review["proposed_confirmation"]["confirmed_changes"]["resolution_id"] = fresh["resolution_id"]
    forged = tmp_path / "forged.json"
    forged.write_text(json.dumps(review), encoding="utf-8")
    code, invalid = cli(capsys, "order", "quote", str(bom), "--confirm", str(forged))
    assert code == 67 and invalid["error"]["code"] == "BOM_CONFIRMATION_INVALID"
    assert "run --confirm again with the review file as 'order quote' wrote it" in invalid["error"]["hint"]


def test_the_version_1_bridge_and_the_local_checks(env, capsys, stub, tmp_path):
    bom = write_bom(tmp_path / "bom.json", TWO_LINES)
    code, quote = cli(capsys, "order", "quote", str(bom), "--schema-version", "1")
    assert code == 0 and quote["schema_version"] == "1"
    assert json.loads(posts(stub)[-1]["body"]) == {
        "schema": SCHEMA, "schema_version": "1", "mechanical_supply": "NONE",
        "lines": [{"line_id": "L1", "opensci_sku": OPTIC, "quantity": 2}, {"line_id": "L2", "opensci_sku": MOUNT, "quantity": 2}]}
    sent = len(posts(stub))
    spare = write_bom(tmp_path / "spare.json", [{"opensci_sku": OPTIC, "quantity": 1, "purpose": "SPARE"}])
    for path, extra in ((spare, ("--schema-version", "1")),
                        (write_bom(tmp_path / "m.json", TWO_LINES, mounting={"L1": {}}), ()),
                        (write_bom(tmp_path / "d.json", TWO_LINES, mechanical_supply="DERIVED"), ()),
                        (write_bom(tmp_path / "q.json", [{"opensci_sku": OPTIC, "quantity": 0}]), ()),
                        (write_bom(tmp_path / "x.json", [{"opensci_sku": OPTIC, "quantity": 1, "price": 1}]), ()),
                        (write_bom(tmp_path / "ids.json", [{"line_id": "L1", "opensci_sku": OPTIC, "quantity": 1},
                                                          {"opensci_sku": MOUNT, "quantity": 1}]), ())):
        code, refused = cli(capsys, "order", "quote", str(path), *extra)
        assert code == 65 and refused["error"]["code"] == "PART_LIST_INVALID", path.name
    assert len(posts(stub)) == sent
    assert main(["order", "quote", str(bom), "--confirm", str(bom), "--schema-version", "1"]) == 64


# ---- the released 0.14 client (DESIGN_E 3.4 XR, DESIGN_P I11) ------------------------------------------------------------

PART_LIST_FIELDS_0_14 = ("schema", "schema_version", "lines", "mechanical_supply", "mounting", "optics_source", "platform",
                         "assembly")


def part_list_document_0_14(document: Mapping[str, Any], *, mechanical_supply: str | None = None) -> dict[str, Any]:
    """A verbatim copy of the body rule of os-optics 0.14 ``client/api.py`` ``part_list_document`` (its refusals left
    as assertions)."""

    assert isinstance(document, Mapping) and isinstance(document.get("lines"), list)
    assert not sorted(set(document) - set(PART_LIST_FIELDS_0_14))
    body: dict[str, Any] = {"schema": document.get("schema", SCHEMA), "schema_version": document.get("schema_version", "1"),
                            "lines": list(document["lines"]),
                            "mechanical_supply": mechanical_supply or document.get("mechanical_supply") or "NONE"}
    if document.get("mounting") is not None and mechanical_supply != "NONE":
        body["mounting"] = document["mounting"]
    body.update({name: document[name] for name in ("optics_source", "platform", "assembly") if name in document})
    return body


def test_a_purchase_bom_file_sent_by_the_released_0_14_client_is_a_valid_v2_body(stub, tmp_path):
    bom = {"schema": SCHEMA, "schema_version": "2",
           "lines": [{"line_id": "L1", "opensci_sku": OPTIC, "quantity": 1, "purpose": "PLAN"},
                     {"line_id": "L2", "opensci_sku": POST, "quantity": 1, "purpose": "SPARE"}]}
    released = part_list_document_0_14(bom)
    assert released == {**purchase_bom_body(bom), "mechanical_supply": "NONE"}
    assert purchase_bom_body(released) == released  # the same body passes this client's check unchanged
    client = OpenSciClient(stub.url, AGENT, retries=0, environ={})
    answer = client._post("/part-list-submissions", released,
                          key=idempotency_key_for("part-list-submit", canonical_json_bytes(released))).json()
    assert answer["resolution"]["bom_review"]["status"] == "ORDERABLE"
    # (0.14's key covers the injected mechanical_supply, so it differs from this client's; the BOM is the same)
    assert idempotency_key_for("part-list-submit", canonical_json_bytes(released)) != \
        idempotency_key_for("part-list-submit", canonical_json_bytes(purchase_bom_body(bom)))


def test_confirmation_problems_follow_the_service_rule():
    review = {"lines": [{"line_id": "L1", "opensci_sku": OPTIC, "quantity": 1, "purpose": "PLAN", "status": "OK"},
                        {"line_id": "L2", "opensci_sku": MOUNT, "quantity": 9, "purpose": "PLAN", "status": "ABOVE_LIMIT"}]}

    def body(lines, decisions):
        return {"lines": lines, "confirmed_changes": {"resolution_id": "r", "decisions": decisions}}

    l1 = {"line_id": "L1", "opensci_sku": OPTIC, "quantity": 1, "purpose": "PLAN"}
    assert confirmation_problems(review, body([l1], [{"line_id": "L2", "decision": "REMOVED"}])) == []
    assert confirmation_problems(review, body([l1, {"line_id": "L2", "opensci_sku": MOUNT, "quantity": 5}],
                                              [{"line_id": "L2", "decision": "QUANTITY_CHANGED", "quantity": 5}])) == []
    reasons = [p["reason"] for p in confirmation_problems(review, body([{"opensci_sku": OPTIC, "quantity": 1}],
                                                                        [{"line_id": "L9", "decision": "REMOVED"}]))]
    assert reasons == ["LINE_IDS_REQUIRED", "MISSING_DECISION", "UNKNOWN_LINE"]


# ---- the confirmation belongs to its BOM (DESIGN_R R1, R2) -------------------------------------------------------------

THREE = [{"line_id": "L1", "opensci_sku": OPTIC, "quantity": 1}, {"line_id": "L2", "opensci_sku": MOUNT, "quantity": 1},
         {"line_id": "L3", "opensci_sku": POST, "quantity": 1}]


def quoted_with_changes(capsys, stub, path: Path, lines: list[dict[str, Any]] = THREE) -> tuple[Path, Path]:
    """Quote a BOM whose post is temporarily unavailable: exit 1 and its round-1 review file."""

    stub.state.bom_unavailable = {POST}
    bom = write_bom(path, lines)
    code, quote = cli(capsys, "order", "quote", str(bom))
    assert code == 1 and quote["status"] == "CHANGES_REQUIRED"
    return bom, Path(quote["review"])


def edit_review(path: Path, target: Path, edit: Any) -> Path:
    document = json.loads(path.read_text(encoding="utf-8"))
    edit(document)
    target.write_text(json.dumps(document), encoding="utf-8")
    return target


def test_confirm_missing_bom_sends_nothing(env, capsys, stub, tmp_path):
    _, review = quoted_with_changes(capsys, stub, tmp_path / "a.json")
    stub.state.requests.clear()
    code, refused = cli(capsys, "order", "quote", str(tmp_path / "b.json"), "--confirm", str(review))
    assert code == 64 and refused["error"]["code"] == "INPUT_FILE_UNREADABLE"
    assert refused["error"]["details"]["argument"] == "BOM.json" and refused["error"]["details"]["reason"] == "NOT_FOUND"
    with pytest.raises(SystemExit) as usage:  # the review alone is not a command: the BOM is required
        main(["order", "quote", "--confirm", str(review)])
    assert usage.value.code == 64
    code, refused = cli(capsys, "order", "quote", str(tmp_path), "--confirm", str(review))
    assert code == 64 and refused["error"]["details"]["reason"] == "NOT_A_FILE"
    (tmp_path / "bad.json").write_bytes(b"\xff\xfe not text")
    code, refused = cli(capsys, "order", "quote", str(tmp_path / "bad.json"), "--confirm", str(review))
    assert code == 64 and refused["error"]["details"]["reason"] == "NOT_UTF8"
    code, refused = cli(capsys, "order", "quote", str(tmp_path / "a.json"), "--confirm", str(tmp_path / "missing.json"))
    assert code == 64 and refused["error"]["details"] == {"argument": "--confirm", "path": str(tmp_path / "missing.json"),
                                                          "reason": "NOT_FOUND"}
    assert stub.state.requests == []


def test_confirm_with_review_of_another_bom_sends_nothing(env, capsys, stub, tmp_path):
    a, review = quoted_with_changes(capsys, stub, tmp_path / "a.json")
    b = write_bom(tmp_path / "b.json", [{**line, "quantity": 2} for line in THREE])
    stub.state.requests.clear()
    code, refused = cli(capsys, "order", "quote", str(b), "--confirm", str(review))
    assert code == 65 and refused["error"]["code"] == "CONFIRMATION_BOM_MISMATCH"
    assert refused["error"]["details"] == {
        "bom_request_sha256": bom_request_digest(json.loads(b.read_text("utf-8"))),
        "review_bom_request_sha256": bom_request_digest(json.loads(a.read_text("utf-8")))}
    assert "written for another BOM" in refused["error"]["hint"] and str(b) in refused["error"]["hint"]
    assert stub.state.requests == []


def test_confirm_mismatch_without_token_is_refused_before_handoff(env, capsys, stub, tmp_path, monkeypatch):
    _, review = quoted_with_changes(capsys, stub, tmp_path / "a.json")
    b = write_bom(tmp_path / "b.json", TWO_LINES)
    stub.state.requests.clear()
    monkeypatch.delenv("OPENSCI_TOKEN_FILE")
    code = main(["order", "quote", str(b), "--confirm", str(review)])
    captured = capsys.readouterr()
    assert code == 65 and json.loads(captured.out)["error"]["code"] == "CONFIRMATION_BOM_MISMATCH"
    assert "No OpenSci Account token" not in captured.err and "handoff" not in captured.out
    assert stub.state.requests == []


def test_review_without_binding_is_refused(env, capsys, stub, tmp_path):
    bom, review = quoted_with_changes(capsys, stub, tmp_path / "bom.json")
    stub.state.requests.clear()

    def unbound(document):  # a review file as os-optics 0.15.0 before this repair wrote it
        del document["bom_request_sha256"], document["round"]

    def resubmitted(document):  # round 1: the recorded submission is not the BOM it names
        document["submitted"]["lines"][0]["quantity"] = 7

    code, refused = cli(capsys, "order", "quote", str(bom), "--confirm", str(edit_review(review, tmp_path / "old.json", unbound)))
    assert code == 65 and refused["error"]["code"] == "CONFIRMATION_NOT_POSSIBLE"
    assert "quote the BOM again" in refused["error"]["message"]
    code, refused = cli(capsys, "order", "quote", str(bom), "--confirm",
                        str(edit_review(review, tmp_path / "edited.json", resubmitted)))
    assert code == 65 and refused["error"]["code"] == "CONFIRMATION_BOM_MISMATCH"
    assert refused["error"]["details"]["reason"] == "REVIEW_INCONSISTENT"
    code, refused = cli(capsys, "order", "quote", str(bom), "--confirm", str(bom))  # not a review file
    assert code == 65 and refused["error"]["code"] == "CONFIRMATION_NOT_POSSIBLE"
    assert stub.state.requests == []


@pytest.mark.parametrize(("path", "status", "expected"), [
    ("review.json", 65, "CONFIRMATION_NOT_POSSIBLE"),
    ("", 64, "INPUT_FILE_UNREADABLE"),
])
def test_invalid_confirm_never_starts_a_new_quote(env, capsys, stub, tmp_path, path, status, expected):
    bom = write_bom(tmp_path / "bom.json", TWO_LINES)
    if path:
        (tmp_path / path).write_text("null", encoding="utf-8")
    code, refused = cli(capsys, "order", "quote", str(bom), "--confirm", str(tmp_path / path) if path else "")
    assert code == status and refused["error"]["code"] == expected
    assert stub.state.requests == []
    assert not (tmp_path / "bom.review.json").exists()


def test_confirm_valid_pair_sends_proposed_confirmation(env, capsys, stub, tmp_path):
    bom, review = quoted_with_changes(capsys, stub, tmp_path / "bom.json")
    proposed = json.loads(review.read_text(encoding="utf-8"))["proposed_confirmation"]
    stub.state.requests.clear()
    code, confirmed = cli(capsys, "order", "quote", str(bom), "--confirm", str(review))
    assert code == 0 and confirmed["status"] == "ORDERABLE" and confirmed["confirmed"] is True
    assert len(stub.state.requests) == 1 and len(posts(stub)) == 1
    assert json.loads(posts(stub)[0]["body"]) == proposed
    assert posts(stub)[0]["headers"]["Idempotency-Key"] == idempotency_key_for("part-list-submit",
                                                                                canonical_json_bytes(proposed))
    # the binding is the purchase request, not the file name: a copy of the same BOM confirms as well
    copy = tmp_path / "copy of bom.json"
    copy.write_bytes(bom.read_bytes())
    code, again = cli(capsys, "order", "quote", str(copy), "--confirm", str(review))
    assert code == 0 and again["replayed"] is True and again["resolution_id"] == confirmed["resolution_id"]


def test_confirm_accepts_edited_decisions(env, capsys, stub, tmp_path):
    stub.state.max_line_quantity = 5
    lines = [{"line_id": "L1", "opensci_sku": OPTIC, "quantity": 9}, {"line_id": "L2", "opensci_sku": MOUNT, "quantity": 1}]
    bom = write_bom(tmp_path / "bom.json", lines)
    assert cli(capsys, "order", "quote", str(bom))[0] == 1
    review = tmp_path / "bom.review.json"
    assert json.loads(review.read_text("utf-8"))["proposed_confirmation"]["confirmed_changes"]["decisions"] == [
        {"line_id": "L1", "decision": "REMOVED"}]

    def at_limit(document):
        proposed = document["proposed_confirmation"]
        proposed["confirmed_changes"]["decisions"] = [{"line_id": "L1", "decision": "QUANTITY_CHANGED", "quantity": 5}]
        proposed["lines"].insert(0, {"line_id": "L1", "opensci_sku": OPTIC, "quantity": 5, "purpose": "PLAN"})

    edited = edit_review(review, review, at_limit)  # edited in place, as a person or an Agent does
    stub.state.requests.clear()
    code, confirmed = cli(capsys, "order", "quote", str(bom), "--confirm", str(edited))
    assert code == 0 and confirmed["status"] == "ORDERABLE" and len(posts(stub)) == 1
    body = json.loads(posts(stub)[0]["body"])
    assert body == json.loads(edited.read_text("utf-8"))["proposed_confirmation"]
    assert [(l["line_id"], l["quantity"]) for l in body["lines"]] == [("L1", 5), ("L2", 1)]


def test_confirm_inconsistent_edit_sends_nothing(env, capsys, stub, tmp_path):
    stub.state.max_line_quantity = 5
    bom = write_bom(tmp_path / "bom.json", [{"line_id": "L1", "opensci_sku": OPTIC, "quantity": 9},
                                            {"line_id": "L2", "opensci_sku": MOUNT, "quantity": 1}])
    assert cli(capsys, "order", "quote", str(bom))[0] == 1

    def decision_only(document):  # the decision is changed, its line is not restored
        document["proposed_confirmation"]["confirmed_changes"]["decisions"] = [
            {"line_id": "L1", "decision": "QUANTITY_CHANGED", "quantity": 5}]

    edited = edit_review(tmp_path / "bom.review.json", tmp_path / "edited.json", decision_only)
    stub.state.requests.clear()
    code, refused = cli(capsys, "order", "quote", str(bom), "--confirm", str(edited))
    assert code == 65 and refused["error"]["code"] == "CONFIRMATION_INCONSISTENT"
    assert stub.state.requests == []


def test_bom_without_line_ids_binds_by_assigned_ids():
    plain = {"schema": SCHEMA, "schema_version": "2", "lines": [{"opensci_sku": OPTIC, "quantity": 2},
                                                                {"opensci_sku": MOUNT, "quantity": 1, "purpose": "SPARE"}]}
    stated = {"schema": SCHEMA, "schema_version": "2",
              "lines": [{"line_id": "L1", "opensci_sku": OPTIC, "quantity": 2, "purpose": "PLAN"},
                        {"line_id": "L2", "opensci_sku": MOUNT, "quantity": 1, "purpose": "SPARE"}]}
    assert bom_request_digest(plain) == bom_request_digest(stated)
    assert bom_request_digest({**stated, "mechanical_supply": "NONE",
                               "confirmed_changes": {"resolution_id": "r", "decisions": []}}) == bom_request_digest(plain)
    assert bom_request_digest({**plain, "lines": plain["lines"][::-1]}) != bom_request_digest(plain)
    assert bom_request_digest({**plain, "lines": [{"opensci_sku": OPTIC, "quantity": 3}, plain["lines"][1]]}) != \
        bom_request_digest(plain)
    plan_only = {**plain, "lines": plain["lines"][:1]}  # the version-1 body of a BOM states the same request
    assert bom_request_digest(purchase_bom_body(plan_only, schema_version="1")) == bom_request_digest(plan_only)


def test_second_confirmation_round_end_to_end(env, capsys, stub, tmp_path):
    bom, first = quoted_with_changes(capsys, stub, tmp_path / "bom.json")  # round 1 flags L3 (the post)
    bom_bytes, first_bytes = bom.read_bytes(), first.read_bytes()
    round1 = json.loads(first_bytes)
    assert round1["round"] == 1 and round1["submitted"] == purchase_bom_body(json.loads(bom_bytes))
    stub.state.bom_unavailable = {MOUNT}  # supply changes again before the confirmation
    code, quote = cli(capsys, "order", "quote", str(bom), "--confirm", str(first))
    second = tmp_path / "bom.review-2.json"
    assert code == 1 and quote["status"] == "CHANGES_REQUIRED" and quote["review"] == str(second) and quote["round"] == 2
    assert [(l["line_id"], l["status"]) for l in quote["changed_lines"]] == [("L2", "TEMPORARILY_UNAVAILABLE")]
    assert quote["next_argv"][-2:] == ["--confirm", command_path(second)]
    round2 = json.loads(second.read_text("utf-8"))
    c1 = round1["proposed_confirmation"]
    assert round2["round"] == 2 and round2["bom_request_sha256"] == round1["bom_request_sha256"]
    assert round1["earlier_decisions"] == round2["earlier_decisions"] == []
    assert round2["submitted"] == c1 and round2["resolution_id"] == quote["resolution_id"]
    assert round2["bom_review"]["confirmed_changes"]["reviewed_resolution_id"] == round1["resolution_id"]
    for document in (round1, round2):  # both files are os-optics.bom_review 1.0 documents (os-optics schema bom-review)
        BomReviewV1.model_validate(document)
    assert round2["proposed_confirmation"]["confirmed_changes"] == {
        "resolution_id": round2["resolution_id"], "decisions": [{"line_id": "L2", "decision": "REMOVED"}]}
    code, confirmed = cli(capsys, "order", "quote", str(bom), "--confirm", str(second))
    assert code == 0 and confirmed["status"] == "ORDERABLE"
    last = json.loads(posts(stub)[-1]["body"])
    assert last == round2["proposed_confirmation"] and last["confirmed_changes"]["resolution_id"] == round2["resolution_id"]
    assert bom.read_bytes() == bom_bytes and first.read_bytes() == first_bytes
    assert len(posts(stub)) == 3
    code, placed = cli(capsys, "order", "create", confirmed["resolution_id"])
    assert code == 0 and placed["order"]["integrity"]["commercial_resolution_id"] == confirmed["resolution_id"]


def test_round2_review_with_other_bom_is_refused(env, capsys, stub, tmp_path):
    bom, first = quoted_with_changes(capsys, stub, tmp_path / "bom.json")
    stub.state.bom_unavailable = {MOUNT}
    assert cli(capsys, "order", "quote", str(bom), "--confirm", str(first))[0] == 1
    other = write_bom(tmp_path / "other.json", [{**line, "quantity": 3} for line in THREE])
    sent = len(stub.state.requests)
    code, refused = cli(capsys, "order", "quote", str(other), "--confirm", str(tmp_path / "bom.review-2.json"))
    assert code == 65 and refused["error"]["code"] == "CONFIRMATION_BOM_MISMATCH"
    assert len(stub.state.requests) == sent


# ---- the review file is never written over an input (DESIGN_R R4) ------------------------------------------------------

def _spelling(kind: str, tmp_path: Path) -> str:
    bom = tmp_path / "bom.json"
    (tmp_path / "sub").mkdir(exist_ok=True)
    if kind == "relative":
        return "bom.json"
    if kind == "absolute":
        return str(bom)
    if kind == "dot":
        return "./bom.json"
    if kind == "dotdot":
        return "sub/../bom.json"
    if kind == "case":
        if not Path("BOM.JSON").exists():
            pytest.skip("a case-sensitive file system: BOM.JSON is another file")
        return "BOM.JSON"
    if kind == "hardlink":
        os.link(bom, tmp_path / "hard.json")
        return "hard.json"
    if kind == "symlink":
        try:
            os.symlink(bom, tmp_path / "soft.json")
        except (OSError, NotImplementedError):
            if os.environ.get("CI") and sys.platform.startswith("linux"):
                raise
            pytest.skip("symbolic links cannot be created here")
        return "soft.json"
    assert kind == "directory"
    return "sub"


@pytest.mark.parametrize("kind", ["relative", "absolute", "dot", "dotdot", "case", "hardlink", "symlink", "directory"])
def test_review_out_naming_the_bom_is_refused_before_sending(env, capsys, stub, tmp_path, monkeypatch, kind):
    monkeypatch.chdir(tmp_path)
    stub.state.bom_unavailable = {POST}  # the service would answer CHANGES_REQUIRED
    bom = write_bom(tmp_path / "bom.json", THREE)
    original = bom.read_bytes()
    out = _spelling(kind, tmp_path)
    code, refused = cli(capsys, "order", "quote", "bom.json", "--review-out", out)
    assert code == 64 and refused["error"]["code"] == "REVIEW_OUT_COLLISION"
    assert refused["error"]["details"]["reason"] == ("IS_DIRECTORY" if kind == "directory" else "SAME_AS_BOM")
    assert bom.read_bytes() == original and stub.state.requests == []


def test_review_out_naming_the_confirm_file_is_refused_before_sending(env, capsys, stub, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    bom, first = quoted_with_changes(capsys, stub, tmp_path / "bom.json")
    bom_bytes, first_bytes = bom.read_bytes(), first.read_bytes()
    stub.state.bom_unavailable = {MOUNT}  # the confirmation would be answered with a round-2 review
    stub.state.requests.clear()
    for out in (str(first), "./bom.review.json", "sub/../bom.review.json"):
        (tmp_path / "sub").mkdir(exist_ok=True)
        code, refused = cli(capsys, "order", "quote", "bom.json", "--confirm", "bom.review.json", "--review-out", out)
        assert code == 64 and refused["error"]["code"] == "REVIEW_OUT_COLLISION", out
        assert refused["error"]["details"]["reason"] == "SAME_AS_REVIEW", out
    code, refused = cli(capsys, "order", "quote", "bom.json", "--confirm", "bom.review.json", "--review-out", str(bom))
    assert code == 64 and refused["error"]["details"]["reason"] == "SAME_AS_BOM"
    assert bom.read_bytes() == bom_bytes and first.read_bytes() == first_bytes and stub.state.requests == []


def test_distinct_review_out_is_written(env, capsys, stub, tmp_path):
    stub.state.bom_unavailable = {POST}
    bom = write_bom(tmp_path / "bom.json", THREE)
    original = bom.read_bytes()
    out = tmp_path / "reviews of bom" / "the review.json"
    out.parent.mkdir()
    code, quote = cli(capsys, "order", "quote", str(bom), "--review-out", str(out))
    assert code == 1 and quote["review"] == str(out) and json.loads(out.read_text("utf-8"))["round"] == 1
    assert bom.read_bytes() == original and not (tmp_path / "bom.review.json").exists()


def test_a_confirmation_answered_with_no_suppliable_line_writes_a_later_round_that_cannot_be_confirmed(env, capsys, stub,
                                                                                                        tmp_path):
    bom, first = quoted_with_changes(capsys, stub, tmp_path / "bom.json")
    stub.state.bom_unavailable = {OPTIC, MOUNT, POST}
    code, refused = cli(capsys, "order", "quote", str(bom), "--confirm", str(first))
    second = tmp_path / "bom.review-2.json"
    assert code == 67 and refused["error"]["code"] == "BOM_NOT_ORDERABLE" and refused["review"] == str(second)
    written = BomReviewV1.model_validate(json.loads(second.read_text("utf-8")))
    assert written.round == 2 and written.resolution_id is None and written.proposed_confirmation is None
    assert written.bom_request_sha256 == json.loads(first.read_text("utf-8"))["bom_request_sha256"]
    sent = len(stub.state.requests)
    code, impossible = cli(capsys, "order", "quote", str(bom), "--confirm", str(second))
    assert code == 65 and impossible["error"]["code"] == "CONFIRMATION_NOT_POSSIBLE" and len(stub.state.requests) == sent


# ---- the review output is checked before sending: its temporary name and whether it can be created (#120) -----------

def _no_partial_left(folder: Path) -> bool:
    return not [path for path in folder.rglob(".*.partial")]


@pytest.mark.parametrize("kind", ["bom-by-name", "bom-hardlink", "confirm-by-name", "confirm-default-name"])
def test_review_out_whose_temporary_name_is_an_input_is_refused_before_sending(env, capsys, stub, tmp_path, monkeypatch,
                                                                               kind):
    """The writer deletes and creates ``.<name>.partial`` beside the review file: an input under that name (or a link
    to an input there) is refused before anything is sent, and stays as it was."""

    monkeypatch.chdir(tmp_path)
    if kind.startswith("bom"):
        stub.state.bom_unavailable = {POST}  # the service would answer CHANGES_REQUIRED
        bom = write_bom(tmp_path / ("bom.json" if kind == "bom-hardlink" else ".out.json.partial"), THREE)
        if kind == "bom-hardlink":
            os.link(bom, tmp_path / ".out.json.partial")
        protected, argv = bom, ["order", "quote", bom.name, "--review-out", "out.json"]
        reason = "SAME_AS_BOM"
    else:
        bom, first = quoted_with_changes(capsys, stub, tmp_path / "bom.json")
        stub.state.bom_unavailable = {MOUNT}  # the confirmation would be answered with a round-2 review
        protected = tmp_path / (".r2.json.partial" if kind == "confirm-by-name" else ".bom.review-2.json.partial")
        protected.write_bytes(first.read_bytes())
        argv = ["order", "quote", "bom.json", "--confirm", protected.name]
        argv += ["--review-out", "r2.json"] if kind == "confirm-by-name" else []  # (else the default bom.review-2.json)
        reason = "SAME_AS_REVIEW"
    original = protected.read_bytes()
    stub.state.requests.clear()
    code, refused = cli(capsys, *argv)
    assert code == 64 and refused["error"]["code"] == "REVIEW_OUT_COLLISION"
    details = refused["error"]["details"]
    staged = ".out.json.partial" if kind.startswith("bom") else protected.name
    assert details["reason"] == reason and Path(details["staged_path"]).name == staged
    assert stub.state.requests == [] and protected.read_bytes() == original
    if kind == "bom-hardlink":
        assert (tmp_path / ".out.json.partial").read_bytes() == original


def test_quote_help_explains_the_default_review_location_and_replay(capsys):
    with pytest.raises(SystemExit) as help_exit:
        main(["order", "quote", "--help"])
    assert help_exit.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    for name in ("BOM.review.json", "ORDERABLE", "--review-out", "REVIEW_OUT_UNWRITABLE", "REVIEW_NOT_WRITTEN",
                 "resolution_id", "earlier_decisions", "CONFIRMATION_NOT_POSSIBLE"):
        assert name in help_text


def test_orderable_bom_needs_a_writable_review_location_before_sending(env, capsys, stub, tmp_path):
    bom = write_bom(tmp_path / "bom.json", TWO_LINES)
    original = bom.read_bytes()
    # Block the default write probe on every platform, including as root.
    (tmp_path / ".bom.review.json.partial").mkdir()
    code, refused = cli(capsys, "order", "quote", str(bom))
    assert code == 64 and refused["error"]["code"] == "REVIEW_OUT_UNWRITABLE"
    assert refused["error"]["details"]["review_out"] == str(tmp_path / "bom.review.json")
    assert stub.state.requests == [] and bom.read_bytes() == original
    alternate = tmp_path / "alternate.json"
    code, quote = cli(capsys, "order", "quote", str(bom), "--review-out", str(alternate))
    assert code == 0 and quote["status"] == "ORDERABLE" and len(posts(stub)) == 1
    assert not alternate.exists()


def _unwritable(kind: str, tmp_path: Path) -> str:
    if kind == "missing-directory":
        return str(tmp_path / "missing_dir" / "r.json")
    if kind == "file-as-directory":
        return str(tmp_path / "bom.json" / "r.json")
    if kind == "name-too-long":
        return str(tmp_path / ("x" * 300 + ".json"))
    assert kind == "windows-reserved-character"
    if os.name != "nt":
        pytest.skip("only Windows refuses ? in a file name")
    return str(tmp_path / "what?.json")


@pytest.mark.parametrize("kind", ["missing-directory", "file-as-directory", "name-too-long", "windows-reserved-character"])
def test_review_out_that_cannot_be_created_is_refused_before_sending(env, capsys, stub, tmp_path, kind):
    stub.state.bom_unavailable = {POST}  # the service would answer CHANGES_REQUIRED
    bom = write_bom(tmp_path / "bom.json", THREE)
    original = bom.read_bytes()
    out = _unwritable(kind, tmp_path)
    code, refused = cli(capsys, "order", "quote", str(bom), "--review-out", out)
    assert code == 64 and refused["error"]["code"] == "REVIEW_OUT_UNWRITABLE", refused
    assert refused["error"]["details"]["reason"] == {"missing-directory": "PARENT_MISSING",
                                                     "file-as-directory": "PARENT_NOT_A_DIRECTORY"}.get(kind, "NOT_CREATABLE")
    assert "nothing was sent" in refused["error"]["message"]
    assert stub.state.requests == [] and bom.read_bytes() == original
    assert not (tmp_path / "missing_dir").exists() and _no_partial_left(tmp_path)
    # the same with --confirm: nothing is sent either
    _, first = quoted_with_changes(capsys, stub, bom, THREE)
    stub.state.requests.clear()
    code, refused = cli(capsys, "order", "quote", str(bom), "--confirm", str(first), "--review-out", out)
    assert code == 64 and refused["error"]["code"] == "REVIEW_OUT_UNWRITABLE" and stub.state.requests == []


#: --review-out names that pass the probe of the temporary name but whose write would fail after the quote was sent:
#: kind -> (why it is Windows only, or None; details.reason; details.error, or None).
WRITE_WOULD_FAIL = {
    "device-nul": ("only Windows reserves device names", "NOT_CREATABLE", "RESERVED_NAME"),
    "device-con": ("only Windows reserves device names", "NOT_CREATABLE", "RESERVED_NAME"),
    "device-nul-with-extension": ("only Windows reserves device names", "NOT_CREATABLE", "RESERVED_NAME"),
    "device-aux-with-two-extensions": ("only Windows reserves device names", "NOT_CREATABLE", "RESERVED_NAME"),
    "device-com-superscript-one": ("only Windows reserves device names", "NOT_CREATABLE", "RESERVED_NAME"),
    "device-namespace": ("only Windows has the device namespace \\\\.\\", "NOT_CREATABLE", "DEVICE_NAMESPACE"),
    "stream-on-the-bom": ("only Windows (NTFS) has alternate data streams", "NOT_CREATABLE", "ALTERNATE_DATA_STREAM"),
    "stream-on-another-name": ("only Windows (NTFS) has alternate data streams", "NOT_CREATABLE",
                               "ALTERNATE_DATA_STREAM"),
    "read-only-review-file": ("only Windows refuses to replace a read-only file", "READ_ONLY", None),
    "leftover-that-cannot-be-removed": (None, "NOT_CREATABLE", "PermissionError"),
}


def _files(folder: Path) -> dict[str, bytes | None]:
    """Every name under ``folder`` with its bytes (None for a directory)."""

    return {path.relative_to(folder).as_posix(): None if path.is_dir() else path.read_bytes()
            for path in folder.rglob("*")}


def _write_would_fail(kind: str, tmp_path: Path, restore: list[Callable[[], None]]) -> str:
    """The --review-out of ``kind`` (relative to ``tmp_path``, the current directory); ``restore`` gets what undoes the
    permissions it changed."""

    windows_only = WRITE_WOULD_FAIL[kind][0]
    if windows_only and os.name != "nt":
        pytest.skip(windows_only)
    names = {"device-nul": "NUL", "device-con": "CON", "device-nul-with-extension": "nul.json",
             "device-aux-with-two-extensions": "aux.review.json", "device-com-superscript-one": "com\xb9.json",
             "stream-on-the-bom": "bom.json:rev", "stream-on-another-name": "other.json:rev"}
    if kind in names:
        return names[kind] if kind.startswith("stream") else str(tmp_path / names[kind])
    if kind == "device-namespace":
        return "\\\\.\\NUL"
    if kind == "read-only-review-file":
        review = tmp_path / "r.json"
        review.write_text("an earlier review the person keeps", encoding="utf-8")
        os.chmod(review, stat.S_IREAD)
        restore.append(lambda: os.chmod(review, stat.S_IREAD | stat.S_IWRITE))
        return str(review)
    assert kind == "leftover-that-cannot-be-removed"
    if os.name == "nt":  # a read-only leftover: Windows does not delete it
        leftover = tmp_path / ".r.json.partial"
        leftover.write_text("left by an attempt that was stopped", encoding="utf-8")
        os.chmod(leftover, stat.S_IREAD)
        restore.append(lambda: os.chmod(leftover, stat.S_IREAD | stat.S_IWRITE))
        return str(tmp_path / "r.json")
    if os.geteuid() == 0:
        pytest.skip("root removes files from a read-only directory: permissions do not apply")
    locked = tmp_path / "locked"
    locked.mkdir()
    (locked / ".r.json.partial").write_text("left by an attempt that was stopped", encoding="utf-8")
    locked.chmod(0o555)  # the leftover cannot be removed, nor a new name created
    restore.append(lambda: locked.chmod(0o755))
    return str(locked / "r.json")


@pytest.mark.parametrize("kind", list(WRITE_WOULD_FAIL))
def test_review_out_whose_write_would_fail_is_refused_before_sending(env, capsys, stub, tmp_path, monkeypatch, kind):
    """A final name the probe of the temporary name accepts, but the write after the quote would fail on (Windows
    device and stream names, a read-only review file, a leftover temporary file that cannot be removed), is refused
    before anything is sent, and the probe leaves no file behind."""

    monkeypatch.chdir(tmp_path)
    restore: list[Callable[[], None]] = []
    try:
        stub.state.bom_unavailable = {POST}  # the service would answer CHANGES_REQUIRED
        bom = write_bom(tmp_path / "bom.json", THREE)
        out = _write_would_fail(kind, tmp_path, restore)
        _, reason, error = WRITE_WOULD_FAIL[kind]
        before = _files(tmp_path)
        code, refused = cli(capsys, "order", "quote", str(bom), "--review-out", out)
        assert code == 64 and refused["error"]["code"] == "REVIEW_OUT_UNWRITABLE", refused
        details = refused["error"]["details"]
        assert details["reason"] == reason and details.get("error") == error, details
        if kind.startswith("leftover"):
            assert Path(details["staged_path"]).name == ".r.json.partial"
        assert stub.state.requests == [] and _files(tmp_path) == before
        assert not (tmp_path / ".bom.json").exists() and not (tmp_path / ".other.json").exists()
        # the same with --confirm: nothing is sent either
        _, first = quoted_with_changes(capsys, stub, bom, THREE)
        stub.state.requests.clear()
        before = _files(tmp_path)
        code, refused = cli(capsys, "order", "quote", str(bom), "--confirm", str(first), "--review-out", out)
        assert code == 64 and refused["error"]["code"] == "REVIEW_OUT_UNWRITABLE", refused
        assert refused["error"]["details"]["reason"] == reason
        assert stub.state.requests == [] and _files(tmp_path) == before
    finally:
        for undo in restore:
            undo()


@pytest.mark.skipif(not hasattr(ntpath, "isreserved"), reason="ntpath.isreserved is new in Python 3.13")
def test_the_reserved_names_refused_before_python_3_13_are_those_of_ntpath_isreserved():
    names = ["NUL", "nul.json", "CON", "con", "aux.review.json", "PRN.txt", "Com1", "lpt9.txt", "COM\xb9", "lpt\xb3.x",
             "CONIN$", "conout$.json", "nul .json", "COM0", "COM10", "LPT", "NULL", "nul_x.json", " con", "r.json.",
             "r.json ", ".", "..", "what?.json", "a<b", "a|b", "a*b", 'a"b', "tab\there", "bom.json:rev", "bom.json",
             "bom.review.json", ".bom.review.json.partial"]
    assert {name: _windows_reserved_name(name) for name in names} == {name: ntpath.isreserved(name) for name in names}


def test_the_probe_leaves_nothing_behind_and_a_leftover_temporary_file_is_replaced(env, capsys, stub, tmp_path, monkeypatch):
    stub.state.bom_unavailable = {POST}
    bom = write_bom(tmp_path / "bom.json", THREE)
    monkeypatch.delenv("OPENSCI_TOKEN_FILE")  # refused after the probe (no token): nothing sent, nothing left
    assert cli(capsys, "order", "quote", str(bom))[0] == 77
    assert stub.state.requests == [] and _no_partial_left(tmp_path) and not (tmp_path / "bom.review.json").exists()
    monkeypatch.setenv("OPENSCI_TOKEN_FILE", str(token_file(tmp_path / "agent-token", AGENT)))
    (tmp_path / ".bom.review.json.partial").write_text("left by an attempt that was stopped", encoding="utf-8")
    code, quote = cli(capsys, "order", "quote", str(bom))
    assert code == 1 and json.loads((tmp_path / "bom.review.json").read_text("utf-8"))["round"] == 1
    assert _no_partial_left(tmp_path)


def test_a_review_file_that_cannot_be_written_after_sending_still_names_the_quote(env, capsys, stub, tmp_path, monkeypatch):
    """The fallback: a write failure after the request was sent prints the answer (the resolution_id of the stored
    quote) under exit 73, never exit 64 ("nothing sent"); the same command with another --review-out replays it."""

    from os_optics import output_files

    stub.state.bom_unavailable = {POST}
    bom = write_bom(tmp_path / "bom.json", THREE)
    original = bom.read_bytes()

    def failing(directory, files):
        raise PermissionError(13, "Permission denied")

    with monkeypatch.context() as patched:
        patched.setattr(output_files, "replace_files", failing)
        code, answer = cli(capsys, "order", "quote", str(bom))
    assert code == 73 and answer["status"] == "CHANGES_REQUIRED" and answer["resolution_id"]
    assert answer["review"] is None and answer["review_error"]["code"] == "REVIEW_NOT_WRITTEN"
    assert answer["review_error"]["error"] == "PermissionError" and "next_command" not in answer
    assert [(l["line_id"], l["status"]) for l in answer["changed_lines"]] == [("L3", "TEMPORARILY_UNAVAILABLE")]
    assert len(posts(stub)) == 1 and bom.read_bytes() == original
    out = tmp_path / "elsewhere.review.json"
    code, again = cli(capsys, "order", "quote", str(bom), "--review-out", str(out))
    assert code == 1 and again["replayed"] is True and again["resolution_id"] == answer["resolution_id"]
    assert json.loads(out.read_text("utf-8"))["resolution_id"] == answer["resolution_id"]
    # no line suppliable: the refusal is printed with review_error, under exit 73 as well
    stub.state.bom_unavailable = {OPTIC, MOUNT, POST}
    other = write_bom(tmp_path / "other.json", [{**line, "quantity": 2} for line in THREE])
    with monkeypatch.context() as patched:
        patched.setattr(output_files, "replace_files", failing)
        code, refused = cli(capsys, "order", "quote", str(other))
    assert code == 73 and refused["error"]["code"] == "BOM_NOT_ORDERABLE" and refused["review"] is None
    assert refused["review_error"]["code"] == "REVIEW_NOT_WRITTEN"


# ---- a later review's submitted body is bound to the BOM as well (#122) ----------------------------------------------

FOUR = [*THREE, {"line_id": "L4", "opensci_sku": "OS-MECH-PH-40", "quantity": 1}]


def test_third_confirmation_round_with_edited_decisions_end_to_end(env, capsys, stub, tmp_path):
    """The first confirmation removes L3, the second substitutes L2, the third removes L4: each later review records the decisions before
    its submitted one, the binding replays them on the BOM, and the last confirmation is ordered."""

    bom, first = quoted_with_changes(capsys, stub, tmp_path / "bom.json", FOUR)
    stub.state.bom_unavailable = {MOUNT}
    assert cli(capsys, "order", "quote", str(bom), "--confirm", str(first))[0] == 1
    second = tmp_path / "bom.review-2.json"

    def substitute(document):
        proposed = document["proposed_confirmation"]
        proposed["confirmed_changes"]["decisions"] = [{"line_id": "L2", "decision": "SUBSTITUTED",
                                                       "opensci_sku": "OS-OPT-MIRROR", "quantity": 2}]
        proposed["lines"].insert(1, {"line_id": "L2", "opensci_sku": "OS-OPT-MIRROR", "quantity": 2, "purpose": "PLAN"})

    edit_review(second, second, substitute)
    stub.state.bom_unavailable = {"OS-MECH-PH-40"}
    code, quote = cli(capsys, "order", "quote", str(bom), "--confirm", str(second))
    third = tmp_path / "bom.review-3.json"
    assert code == 1 and quote["round"] == 3 and quote["review"] == str(third)
    round1, round2 = json.loads(first.read_text("utf-8")), json.loads(second.read_text("utf-8"))
    round3 = BomReviewV1.model_validate(json.loads(third.read_text("utf-8")))
    assert round3.earlier_decisions == [round1["proposed_confirmation"]["confirmed_changes"]["decisions"]]
    assert round3.submitted == round2["proposed_confirmation"]
    assert [(l["line_id"], l["opensci_sku"]) for l in round3.submitted["lines"]] == [
        ("L1", OPTIC), ("L2", "OS-OPT-MIRROR"), ("L4", "OS-MECH-PH-40")]
    # A quantity attached to a previous removal would leave the same lines, but it is not a valid decision.
    count = len(stub.state.requests)
    invalid = edit_review(third, tmp_path / "invalid-history.json",
                          lambda d: d["earlier_decisions"][0][0].update(quantity=3))
    code, refused = cli(capsys, "order", "quote", str(bom), "--confirm", str(invalid))
    assert code == 65 and refused["error"]["code"] == "CONFIRMATION_BOM_MISMATCH"
    assert refused["error"]["details"]["reason"] == "REVIEW_INCONSISTENT"
    assert len(stub.state.requests) == count
    stub.state.bom_unavailable = set()
    code, confirmed = cli(capsys, "order", "quote", str(bom), "--confirm", str(third))
    assert code == 0 and confirmed["status"] == "ORDERABLE"
    assert json.loads(posts(stub)[-1]["body"]) == round3.proposed_confirmation
    code, placed = cli(capsys, "order", "create", confirmed["resolution_id"])
    assert code == 0


def test_later_review_whose_submitted_lines_come_from_another_bom_is_refused(env, capsys, stub, tmp_path):
    a = write_bom(tmp_path / "a.json", THREE)
    b, b_first = quoted_with_changes(capsys, stub, tmp_path / "b.json", [{**line, "quantity": 2} for line in THREE])
    stub.state.bom_unavailable = {MOUNT}
    assert cli(capsys, "order", "quote", str(b), "--confirm", str(b_first))[0] == 1
    b_second = tmp_path / "b.review-2.json"
    a_digest = bom_request_digest(json.loads(a.read_text("utf-8")))

    def copied_digest(document):  # B's round-2 review with A's digest copied over
        document["bom_request_sha256"] = a_digest

    def a_shaped(document):  # A's digest and a submitted body changed to A's quantities, decisions kept
        document["bom_request_sha256"] = a_digest
        for line in document["submitted"]["lines"]:
            line["quantity"] = 1

    def unrecorded_change(document):  # A-shaped, but a line left out that no decision removes
        a_shaped(document)
        document["submitted"]["lines"] = document["submitted"]["lines"][:1]

    def unknown_decision(document):  # A-shaped, with a decision for a line A does not have
        a_shaped(document)
        document["submitted"]["confirmed_changes"]["decisions"].append({"line_id": "L9", "decision": "REMOVED"})

    a_bytes, sent = a.read_bytes(), len(stub.state.requests)
    for name, edit in (("copied", copied_digest), ("unrecorded", unrecorded_change), ("unknown", unknown_decision)):
        forged = edit_review(b_second, tmp_path / f"{name}.json", edit)
        code, refused = cli(capsys, "order", "quote", str(a), "--confirm", str(forged))
        assert code == 65 and refused["error"]["code"] == "CONFIRMATION_BOM_MISMATCH", name
        assert refused["error"]["details"]["reason"] == "REVIEW_INCONSISTENT" and refused["error"]["details"]["round"] == 2
    assert len(stub.state.requests) == sent and a.read_bytes() == a_bytes


def test_a_confirmation_that_is_not_the_named_bom_is_never_sent(env, capsys, stub, tmp_path):
    """The body that is sent is the named BOM changed only by recorded decisions, in every round: B's round-2 review made
    A-shaped (A's digest, submitted quantities of A) still carries B's service review and B's proposal, so confirming it
    for A would send B's quantities; it is refused with nothing sent. Only a file whose recorded review, submitted body
    and proposal are all A's passes, and then the body is A's lines with the recorded decisions applied."""

    from os_optics.client.bom_review import check_confirmation_binding, check_review_binding, confirmation_body

    a = write_bom(tmp_path / "a.json", THREE)
    b, b_first = quoted_with_changes(capsys, stub, tmp_path / "b.json", [{**line, "quantity": 2} for line in THREE])
    stub.state.bom_unavailable = {MOUNT}
    assert cli(capsys, "order", "quote", str(b), "--confirm", str(b_first))[0] == 1
    b_second = tmp_path / "b.review-2.json"
    a_digest = bom_request_digest(json.loads(a.read_text("utf-8")))

    def a_shaped(document):
        document["bom_request_sha256"] = a_digest
        for line in document["submitted"]["lines"]:
            line["quantity"] = 1

    def a_shaped_review_too(document):  # the recorded service review made A's as well; the proposal is still B's
        a_shaped(document)
        for line in document["bom_review"]["lines"]:
            line["quantity"] = 1

    stub.state.bom_unavailable = set()
    inputs = {path: path.read_bytes() for path in (a, b, b_first, b_second)}
    before = len(stub.state.requests)
    for edit, code_expected in ((a_shaped, 65), (a_shaped_review_too, 65)):
        forged = edit_review(b_second, tmp_path / f"{edit.__name__}.json", edit)
        forged_bytes = forged.read_bytes()
        code, refused = cli(capsys, "order", "quote", str(a), "--confirm", str(forged))
        assert len(stub.state.requests) == before, edit.__name__
        assert forged.read_bytes() == forged_bytes
        if edit is a_shaped:
            assert code == 65 and refused["error"]["code"] == "CONFIRMATION_BOM_MISMATCH", refused
            assert refused["error"]["details"]["reason"] == "REVIEW_INCONSISTENT"
        else:  # the proposal (B's quantities) no longer follows from the recorded review: the service's own rule
            assert code == 65 and refused["error"]["code"] == "CONFIRMATION_INCONSISTENT", refused
    assert {path: path.read_bytes() for path in inputs} == inputs

    def all_of_a(document):
        a_shaped_review_too(document)
        for line in document["proposed_confirmation"]["lines"]:
            line["quantity"] = 1

    document = json.loads(edit_review(b_second, tmp_path / "all-of-a.json", all_of_a).read_text("utf-8"))
    bom_a = json.loads(a.read_text("utf-8"))
    check_review_binding(bom_a, document)
    body = confirmation_body(document)
    check_confirmation_binding(bom_a, document, body)
    assert [(l["line_id"], l["quantity"]) for l in body["lines"]] == [("L1", 1)]


def test_a_first_review_whose_recorded_review_was_edited_is_refused_before_sending(env, capsys, stub, tmp_path):
    """The first review: an OK line's quantity changed in the recorded service review and in the proposal alike is a change no
    decision records; it is refused with nothing sent (it used to be sent and refused by the service)."""

    bom, first = quoted_with_changes(capsys, stub, tmp_path / "bom.json")

    def quantity_50(document):
        for part in ("bom_review", "proposed_confirmation"):
            for line in document[part]["lines"]:
                if line["line_id"] == "L1":
                    line["quantity"] = 50

    def reordered(document):
        document["bom_review"]["lines"].reverse()

    def dropped(document):
        document["bom_review"]["lines"] = document["bom_review"]["lines"][1:]

    inputs = {path: path.read_bytes() for path in (bom, first)}
    before = len(stub.state.requests)
    for edit in (quantity_50, reordered, dropped):
        forged = edit_review(first, tmp_path / f"{edit.__name__}.json", edit)
        code, refused = cli(capsys, "order", "quote", str(bom), "--confirm", str(forged))
        assert code == 65 and refused["error"]["code"] == "CONFIRMATION_BOM_MISMATCH", (edit.__name__, refused)
        assert refused["error"]["details"]["reason"] == "REVIEW_INCONSISTENT" and refused["error"]["details"]["round"] == 1
    assert len(stub.state.requests) == before
    assert {path: path.read_bytes() for path in inputs} == inputs
    code, confirmed = cli(capsys, "order", "quote", str(bom), "--confirm", str(first))
    assert code == 0 and confirmed["status"] == "ORDERABLE" and len(posts(stub)) == 2


def test_first_review_checks_the_submitted_confirmation_and_has_no_prior_rounds(env, capsys, stub, tmp_path):
    from os_optics.local import json_api

    bom, first = quoted_with_changes(capsys, stub, tmp_path / "original.json")
    original = json.loads(bom.read_bytes())
    review = json.loads(first.read_bytes())
    removed = {"decision": "REMOVED", "line_id": "L9"}
    changes = {"resolution_id": "00000000-0000-4000-8000-000000000116", "decisions": [removed]}
    # A plain quote of a confirmed BOM can itself start a first review when availability changes again.
    confirmed = {**original, "confirmed_changes": changes}
    assert json_api.check_bom_review(confirmed, {**review, "submitted": confirmed})["ok"]
    assert json_api.check_bom_review(original, review)["ok"]
    stub.state.requests.clear()
    for patch in ({"earlier_decisions": [[removed]]}, {"earlier_decisions": None},
                  {"submitted": {**original, "confirmed_changes": {**changes, "resolution_id": "not-a-uuid"}}},
                  {"submitted": {**original, "confirmed_changes": {**changes, "decisions": [{**removed, "quantity": 3}]}}}):
        document = {**review, **patch}
        edited = tmp_path / "invalid-first.json"
        edited.write_text(json.dumps(document), encoding="utf-8")
        before = {p: p.read_bytes() for p in (bom, first, edited)}
        code, reply = cli(capsys, "order", "quote", str(bom), "--confirm", str(edited))
        assert code == 65 and reply["error"]["code"] == "CONFIRMATION_BOM_MISMATCH"
        assert reply["error"]["details"]["reason"] == "REVIEW_INCONSISTENT"
        assert json_api.check_bom_review(original, document)["error"]["code"] == "CONFIRMATION_BOM_MISMATCH"
        assert not stub.state.requests and all(p.read_bytes() == raw for p, raw in before.items())


def test_check_confirmation_binding_replays_every_recorded_decision():
    """The body checked last is the BOM with the decisions of every round applied, its own included."""

    from os_optics.client import LocalInputError
    from os_optics.client.bom_review import bom_request_digest as digest, check_confirmation_binding

    bom = {"schema": SCHEMA, "schema_version": "2", "lines": THREE}
    review = {"schema": "os-optics.bom_review", "round": 2, "bom_request_sha256": digest(bom), "resolution_id": "r2",
              "earlier_decisions": [],
              "submitted": {"lines": [{"line_id": "L1", "opensci_sku": OPTIC, "quantity": 1},
                                      {"line_id": "L2", "opensci_sku": MOUNT, "quantity": 1}],
                            "confirmed_changes": {"resolution_id": "r1",
                                                  "decisions": [{"line_id": "L3", "decision": "REMOVED"}]}}}
    good = {"lines": [{"line_id": "L1", "opensci_sku": OPTIC, "quantity": 1, "purpose": "PLAN"}],
            "confirmed_changes": {"resolution_id": "r2", "decisions": [{"line_id": "L2", "decision": "REMOVED"}]}}
    check_confirmation_binding(bom, review, good)
    for bad in ({**good, "lines": [{"line_id": "L1", "opensci_sku": OPTIC, "quantity": 2}]},
                {**good, "lines": [*good["lines"], {"line_id": "L3", "opensci_sku": POST, "quantity": 1}]},
                {**good, "confirmed_changes": {"resolution_id": "r2", "decisions": []}},
                {**good, "lines": [{"opensci_sku": OPTIC, "quantity": 1}]}):
        with pytest.raises(LocalInputError) as refused:
            check_confirmation_binding(bom, review, bad)
        assert refused.value.code == "CONFIRMATION_BOM_MISMATCH" and refused.value.details["reason"] == "REVIEW_INCONSISTENT"


@pytest.mark.parametrize("round_number", [1, 2, 3, 4])
def test_review_without_earlier_decisions_needs_a_new_quote_from_round_three(env, capsys, stub, tmp_path, round_number):
    lines = [*FOUR, {"line_id": "L5", "opensci_sku": "OS-OPT-MIRROR", "quantity": 1}]
    bom, review = quoted_with_changes(capsys, stub, tmp_path / "my bom.json", lines)
    for sku in (MOUNT, "OS-MECH-PH-40", "OS-OPT-MIRROR")[:round_number - 1]:
        stub.state.bom_unavailable = {sku}
        code, quote = cli(capsys, "order", "quote", str(bom), "--confirm", str(review))
        assert code == 1
        review = Path(quote["review"])
    old = edit_review(review, tmp_path / "old.json", lambda doc: doc.pop("earlier_decisions"))
    inputs = {path: path.read_bytes() for path in (bom, old)}
    stub.state.requests.clear()
    stub.state.bom_unavailable = set()
    selection = ["--api-url", stub.url, "--token-file", command_path(tmp_path / "agent-token")]
    code, result = cli(capsys, "order", "quote", str(bom), "--confirm", str(old), *selection)
    assert {path: path.read_bytes() for path in inputs} == inputs
    if round_number < 3:
        assert code == 0 and result["status"] == "ORDERABLE" and len(posts(stub)) == 1
        return
    error = result["error"]
    assert code == 65 and error["code"] == "CONFIRMATION_NOT_POSSIBLE"
    assert error["details"]["fields"] == ["earlier_decisions"] and error["details"]["round"] == round_number
    assert "quote the BOM again" in error["message"] and "edited" not in error["message"]
    requote = printed_command(["os-optics", "order", "quote", command_path(bom), *selection])[0]
    assert requote in error["hint"] and "another BOM" not in error["hint"]
    assert stub.state.requests == []


def test_later_review_with_tampered_earlier_decisions_is_refused(env, capsys, stub, tmp_path):
    bom, first = quoted_with_changes(capsys, stub, tmp_path / "bom.json", FOUR)
    stub.state.bom_unavailable = {MOUNT}
    assert cli(capsys, "order", "quote", str(bom), "--confirm", str(first))[0] == 1
    stub.state.bom_unavailable = {"OS-MECH-PH-40"}
    assert cli(capsys, "order", "quote", str(bom), "--confirm", str(tmp_path / "bom.review-2.json"))[0] == 1
    third = tmp_path / "bom.review-3.json"
    sent = len(stub.state.requests)

    def forgotten(document):  # the removal of L3 in the first confirmation is no longer recorded
        document["earlier_decisions"] = [[]]

    def truncated(document):
        document["earlier_decisions"] = []

    def malformed(document):
        document["earlier_decisions"] = None

    def unknown_line(document):
        document["earlier_decisions"] = [[{"line_id": "L9", "decision": "REMOVED"}]]

    for edit in (forgotten, truncated, malformed, unknown_line):
        code, refused = cli(capsys, "order", "quote", str(bom), "--confirm",
                            str(edit_review(third, tmp_path / f"{edit.__name__}.json", edit)))
        assert code == 65 and refused["error"]["code"] == "CONFIRMATION_BOM_MISMATCH", edit.__name__
        assert refused["error"]["details"]["reason"] == "REVIEW_INCONSISTENT"
        assert "another BOM" not in refused["error"]["hint"]
    assert len(stub.state.requests) == sent


# ---- the order command keeps the service the quote was sent to (DESIGN_F F5) ------------------------------------------


def order_posts(server) -> list[dict[str, Any]]:
    return [r for r in server.state.requests if r["method"] == "POST" and r["path"] == "/api/v1/orders"]


def test_the_order_command_of_a_quote_from_a_chosen_service_orders_there(env, capsys, stub, tmp_path):
    """``stub`` is the default service (OPENSCI_API_URL); the quote names another one with --api-url. The printed
    ``order create`` command repeats it: run as printed, it orders the quote at the chosen service and sends nothing to
    the default one -- also after a confirmation, whose command keeps --api-url as well."""

    with StubServer(new_state()) as chosen:
        url = f"{chosen.url}/api/v1/"
        bom = write_bom(tmp_path / "bom.json", TWO_LINES)
        code, quote = cli(capsys, "order", "quote", str(bom), "--api-url", url)
        rid = quote["resolution_id"]
        assert code == 0 and quote["status"] == "ORDERABLE"
        assert quote["next_argv"] == ["os-optics", "order", "create", rid, "--api-url", url]
        assert (quote["next_command"], quote["next_shells"], quote["next_commands"]) == \
            tuple(printed_command(quote["next_argv"]))
        code, placed = cli(capsys, *quote["next_argv"][1:])
        assert code == 0 and placed["order"]["integrity"]["commercial_resolution_id"] == rid
        assert [json.loads(r["body"])["resolution_id"] for r in order_posts(chosen)] == [rid]
        # a quote with a changed line: the confirmation command, then the order command, keep the chosen service
        chosen.state.bom_unavailable = {POST}
        changed = write_bom(tmp_path / "changed.json", [*TWO_LINES, {"opensci_sku": POST, "quantity": 1}])
        code, review = cli(capsys, "order", "quote", str(changed), "--api-url", url)
        assert code == 1 and review["next_argv"][-2:] == ["--api-url", url]
        chosen.state.bom_unavailable = set()
        code, confirmed = cli(capsys, *review["next_argv"][1:])
        assert code == 0 and confirmed["status"] == "ORDERABLE" and confirmed["confirmed"] is True
        assert confirmed["next_argv"] == ["os-optics", "order", "create", confirmed["resolution_id"], "--api-url", url]
        code, placed = cli(capsys, *confirmed["next_argv"][1:])
        assert code == 0 and placed["order"]["integrity"]["commercial_resolution_id"] == confirmed["resolution_id"]
        assert [json.loads(r["body"])["resolution_id"] for r in order_posts(chosen)] == [rid, confirmed["resolution_id"]]
        assert stub.state.requests == []  # the default service got nothing
        # without --api-url the command is the plain one, and it orders at the default service
        code, plain = cli(capsys, "order", "quote", str(bom))
        assert code == 0 and plain["next_argv"] == ["os-optics", "order", "create", plain["resolution_id"]]
        assert plain["next_command"] == "os-optics order create " + plain["resolution_id"]
        sent_to_chosen = len(chosen.state.requests)
        code, placed = cli(capsys, *plain["next_argv"][1:])
        assert code == 0 and [json.loads(r["body"])["resolution_id"] for r in order_posts(stub)] == [plain["resolution_id"]]
        assert len(chosen.state.requests) == sent_to_chosen


def test_too_many_rounds_tells_to_quote_the_confirmed_lines_as_a_new_bom(env, capsys, stub, tmp_path):
    """The service refuses a confirmation of a quote that already records its most rounds (``TOO_MANY_ROUNDS``): the
    hint says to quote the confirmed lines as a new BOM, with the same --api-url (quoting the first BOM unchanged sends
    its first request again, which replays its first quote), and that new quote starts a new chain."""

    stub.state.max_confirmation_rounds = 1
    bom = write_bom(tmp_path / "bom.json", THREE)
    stub.state.bom_unavailable = {POST}
    code, first = cli(capsys, "order", "quote", str(bom), "--api-url", stub.url)
    assert code == 1
    stub.state.bom_unavailable = {MOUNT}  # supply changes again: the confirmation is answered with a new review
    code, second = cli(capsys, *first["next_argv"][1:])
    assert code == 1 and second["round"] == 2
    sent = len(posts(stub))
    code, refused = cli(capsys, *second["next_argv"][1:])
    assert code == 67 and refused["error"]["code"] == "BOM_CONFIRMATION_INVALID" and len(posts(stub)) == sent + 1
    assert refused["error"]["details"]["problems"] == [{"reason": "TOO_MANY_ROUNDS", "confirmed_rounds": 1,
                                                        "max_rounds": 1}]
    review = second["review"]
    assert second["next_argv"][-4:-2] == ["--confirm", command_path(review)]  # (the command ran with this spelling)
    hint = refused["error"]["hint"]
    assert hint.startswith("This quote already records the most confirmation rounds one quote can carry")
    review_named = printed_command([command_path(review)])[0]
    assert (f"save the lines of the proposed_confirmation in {review_named} as a new BOM, without "
            "confirmed_changes") in hint
    assert printed_command(["os-optics", "order", "quote", "NEW_BOM.json", "--api-url", stub.url])[0] in hint
    code, replayed = cli(capsys, "order", "quote", str(bom), "--api-url", stub.url)  # the first BOM unchanged
    assert code == 1 and replayed["replayed"] is True and replayed["resolution_id"] == first["resolution_id"]
    proposed = json.loads(Path(review).read_text("utf-8"))["proposed_confirmation"]
    new_bom = write_bom(tmp_path / "new bom.json", proposed["lines"])
    stub.state.bom_unavailable = set()
    code, again = cli(capsys, "order", "quote", str(new_bom), "--api-url", stub.url)
    assert code == 0 and again["status"] == "ORDERABLE" and again["confirmed"] is False
    assert stub.state.bom_rounds[again["resolution_id"]] == 0


def test_too_many_rounds_hint_quotes_the_review_and_bom_paths(env, capsys, stub, tmp_path):
    """The ``TOO_MANY_ROUNDS`` hint names the review and BOM files in the quoted form every other printed command uses,
    so a path with a space can be copied into sh and PowerShell: both sentences of the hint hold the quoted form
    ``next_command`` would print, never the raw path."""

    stub.state.max_confirmation_rounds = 1
    folder = tmp_path / "my boms"  # (a space: the raw spelling would split at it)
    folder.mkdir()
    bom = write_bom(folder / "bom.json", THREE)
    stub.state.bom_unavailable = {POST}
    code, first = cli(capsys, "order", "quote", str(bom), "--api-url", stub.url)
    assert code == 1
    stub.state.bom_unavailable = {MOUNT}
    code, second = cli(capsys, *first["next_argv"][1:])
    assert code == 1 and second["round"] == 2
    code, refused = cli(capsys, *second["next_argv"][1:])
    assert code == 67 and refused["error"]["code"] == "BOM_CONFIRMATION_INVALID"
    review = second["review"]
    hint = refused["error"]["hint"]
    review_named = printed_command([command_path(review)])[0]
    bom_named = printed_command([command_path(bom)])[0]
    assert review_named != command_path(review) and bom_named != command_path(bom)  # (both are quoted here)
    assert (f"save the lines of the proposed_confirmation in {review_named} as a new BOM, without confirmed_changes"
            in hint)
    assert f"Quoting {bom_named} unchanged can replay its first quote." in hint
    # the raw spelling is never named on its own (a shell would split it at the space)
    assert f"in {command_path(review)} as a new BOM" not in hint
    assert f"Quoting {command_path(bom)} unchanged" not in hint
    assert printed_command(["os-optics", "order", "quote", "NEW_BOM.json", "--api-url", stub.url])[0] in hint


# ---- an ABOVE_LIMIT replacement stays within the reviewed limit (DESIGN_F F4) -----------------------------------------


def test_a_replacement_quantity_above_the_reviewed_limit_does_not_resolve():
    review = {"lines": [{"line_id": "L1", "opensci_sku": OPTIC, "quantity": 1, "purpose": "PLAN", "status": "OK"},
                        {"line_id": "L2", "opensci_sku": MOUNT, "quantity": 150, "purpose": "PLAN", "status": "ABOVE_LIMIT",
                         "limit": 100}]}
    l1 = {"line_id": "L1", "opensci_sku": OPTIC, "quantity": 1, "purpose": "PLAN"}

    def body(decision):
        kept = {"line_id": "L2", "opensci_sku": decision.get("opensci_sku", MOUNT), "quantity": decision["quantity"],
                "purpose": "PLAN"}
        return {"lines": [l1, kept], "confirmed_changes": {"resolution_id": "r", "decisions": [decision]}}

    above = [{"line_id": "L2", "reason": "DOES_NOT_RESOLVE", "limit": 100}]
    for kind, extra in (("QUANTITY_CHANGED", {}), ("SUBSTITUTED", {"opensci_sku": POST})):
        assert confirmation_problems(review, body({"line_id": "L2", "decision": kind, "quantity": 149, **extra})) == above
        assert confirmation_problems(review, body({"line_id": "L2", "decision": kind, "quantity": 100, **extra})) == []
    for limit in (None, True, 0, "100"):  # no whole limit on the line (an edited file): the service decides
        edited = {"lines": [review["lines"][0], {**review["lines"][1], "limit": limit}]}
        assert confirmation_problems(edited, body({"line_id": "L2", "decision": "QUANTITY_CHANGED", "quantity": 149})) == []
    unsuppliable = {"lines": [review["lines"][0], {**review["lines"][1], "status": "NOT_ORDERABLE", "limit": None}]}
    assert confirmation_problems(unsuppliable, body({"line_id": "L2", "decision": "QUANTITY_CHANGED", "quantity": 5})) == [
        {"line_id": "L2", "reason": "DOES_NOT_RESOLVE"}]


def test_an_above_limit_confirmation_above_the_limit_is_refused_before_sending(env, capsys, stub, tmp_path):
    bom = write_bom(tmp_path / "bom.json", [{"line_id": "L1", "opensci_sku": OPTIC, "quantity": 150},
                                            {"line_id": "L2", "opensci_sku": MOUNT, "quantity": 1}])
    assert cli(capsys, "order", "quote", str(bom))[0] == 1
    review = tmp_path / "bom.review.json"
    line = json.loads(review.read_text("utf-8"))["bom_review"]["lines"][0]
    assert (line["status"], line["limit"]) == ("ABOVE_LIMIT", 100)

    def to(quantity):
        def edit(document):
            proposed = document["proposed_confirmation"]
            proposed["confirmed_changes"]["decisions"] = [{"line_id": "L1", "decision": "QUANTITY_CHANGED",
                                                           "quantity": quantity}]
            proposed["lines"].insert(0, {"line_id": "L1", "opensci_sku": OPTIC, "quantity": quantity, "purpose": "PLAN"})
        return edit

    edited = edit_review(review, tmp_path / "149.json", to(149))
    before = bom.read_bytes(), edited.read_bytes()
    stub.state.requests.clear()
    code, refused = cli(capsys, "order", "quote", str(bom), "--confirm", str(edited))
    assert code == 65 and refused["error"]["code"] == "CONFIRMATION_INCONSISTENT"
    assert refused["error"]["details"]["problems"] == [{"line_id": "L1", "reason": "DOES_NOT_RESOLVE", "limit": 100}]
    assert stub.state.requests == [] and (bom.read_bytes(), edited.read_bytes()) == before
    assert not (tmp_path / "bom.review-2.json").exists()
    # the service's own rule refuses the same body (the stub mirrors it)
    from os_optics.client import OpenSciApiError

    body = json.loads(edited.read_text("utf-8"))["proposed_confirmation"]
    with pytest.raises(OpenSciApiError) as service:
        OpenSciClient(stub.url, AGENT, retries=0, environ={}).quote_bom(body)
    assert service.value.code == "BOM_CONFIRMATION_INVALID"
    assert service.value.details["problems"] == [{"line_id": "L1", "reason": "DOES_NOT_RESOLVE", "limit": 100}]
    code, confirmed = cli(capsys, "order", "quote", str(bom), "--confirm", str(edit_review(review, tmp_path / "100.json",
                                                                                           to(100))))
    assert code == 0 and confirmed["status"] == "ORDERABLE"


# ---- the shape of the decisions is checked before any lookup (DESIGN_F F6) --------------------------------------------


def _decisions(document: dict[str, Any]) -> list[Any]:
    return document["proposed_confirmation"]["confirmed_changes"]["decisions"]


def test_a_plain_confirmation_keeps_the_surviving_line_ids_and_can_send_a_removal(env, capsys, stub, tmp_path):
    _, review = quoted_with_changes(capsys, stub, tmp_path / "original.json")
    proposal = json.loads(review.read_bytes())["proposed_confirmation"]
    path = tmp_path / "confirmed.json"
    path.write_text(json.dumps(proposal), encoding="utf-8")
    before = path.read_bytes()
    stub.state.requests.clear()
    code, answer = cli(capsys, "order", "quote", str(path))
    assert code == 0 and answer["status"] == "ORDERABLE"
    assert len(posts(stub)) == 1 and json.loads(posts(stub)[0]["body"]) == proposal
    assert path.read_bytes() == before


def test_plain_confirmation_checks_the_uuid_and_line_rule_before_any_request(env, capsys, stub, tmp_path):
    _, review = quoted_with_changes(capsys, stub, tmp_path / "original.json")
    original = review.read_bytes()
    stub.state.requests.clear()
    removed = {"decision": "REMOVED", "line_id": "L3"}
    for field, update in [
        ("decision", {"resolution_id": "not-a-uuid", "decisions": [{"line_id": "L9", "decision": "BOGUS"}]}),
        ("resolution_id", {"resolution_id": "not-a-uuid"}),
        ("resolution_id", {"resolution_id": ["x"]}),
        ("resolution_id", {"resolution_id": None}),
        ("line_id", {"decisions": [{**removed, "line_id": "L1"}]}),
        ("line_id", {"decisions": [removed, removed]}),
        ("line_id", {"decisions": [{"line_id": "L9", "decision": "QUANTITY_CHANGED", "quantity": 2}]}),
        ("line_id", {"decisions": [{"line_id": "L9", "decision": "SUBSTITUTED", "quantity": 2, "opensci_sku": OPTIC}]}),
        ("line_id", None),
    ]:
        proposal = json.loads(original)["proposed_confirmation"]
        if update is None:
            for line in proposal["lines"]:
                del line["line_id"]
        else:
            proposal["confirmed_changes"].update(update)
        path = tmp_path / "plain.json"
        path.write_text(json.dumps(proposal), encoding="utf-8")
        before = path.read_bytes()
        code, reply = cli(capsys, "order", "quote", str(path))
        assert code == 65 and reply["error"]["code"] == "PART_LIST_INVALID", update
        details = reply["error"]["details"]
        assert details["fields"] == [field]
        if update and "decisions" in update:
            assert details["decision"] == len(update["decisions"])
        assert stub.state.requests == [] and path.read_bytes() == before and review.read_bytes() == original


@pytest.mark.parametrize(("change", "fields"), [
    ({"quantity": 3}, ["quantity"]),
    ({"opensci_sku": OPTIC}, ["opensci_sku"]),
    ({"decision": "QUANTITY_CHANGED"}, ["quantity"]),
    ({"decision": "QUANTITY_CHANGED", "quantity": 2, "opensci_sku": OPTIC}, ["opensci_sku"]),
    ({"decision": "SUBSTITUTED", "quantity": 2}, ["opensci_sku"]),
    ({"decision": "SUBSTITUTED", "opensci_sku": OPTIC}, ["quantity"]),
    ({"decision": "SUBSTITUTED"}, ["opensci_sku", "quantity"]),
    ({"decision": "other"}, ["decision"]),
])
def test_decision_fields_match_the_kind_on_either_quote_path(env, capsys, stub, tmp_path, change, fields):
    from commerce_stub import _confirmation_problems

    bom, review = quoted_with_changes(capsys, stub, tmp_path / "original.json")
    edited = edit_review(review, tmp_path / "edit.json", lambda d: _decisions(d)[0].update(change))
    doc = json.loads(edited.read_bytes())
    proposal = doc["proposed_confirmation"]
    plain = tmp_path / "plain.json"
    plain.write_text(json.dumps(proposal), encoding="utf-8")
    before = {path: path.read_bytes() for path in (bom, review, edited, plain)}
    stub.state.requests.clear()
    for args in ([str(plain)], [str(bom), "--confirm", str(edited)]):
        code, reply = cli(capsys, "order", "quote", *args)
        assert code == 65 and reply["error"]["code"] == "PART_LIST_INVALID"
        details = reply["error"]["details"]
        assert details["decision"] == 1 and details["fields"] == fields
        assert not stub.state.requests and all(path.read_bytes() == raw for path, raw in before.items())
    assert _confirmation_problems(doc["bom_review"], proposal)


def test_stub_refuses_invalid_confirmations_even_without_the_client_checks():
    from commerce_stub import Refusal, _part_list_v2

    state = new_state()
    state.bom_reviews[RESOLUTION_ID] = {"status": "CHANGES_REQUIRED", "lines": [
        {**line, "purpose": "PLAN", "status": "NOT_ORDERABLE" if line["line_id"] == "L3" else "OK"} for line in THREE]}
    removed = {"line_id": "L3", "decision": "REMOVED"}
    for rid, decisions in [(RESOLUTION_ID, [{**removed, "quantity": 3}]), (RESOLUTION_ID, [removed, removed]),
                           (RESOLUTION_ID, [None]), ("not-a-uuid", [removed]), ([], [removed])]:
        body = {"schema": SCHEMA, "schema_version": "2", "lines": THREE[:2],
                "confirmed_changes": {"resolution_id": rid, "decisions": decisions}}
        with pytest.raises(Refusal) as refused:
            _part_list_v2(state, {"Idempotency-Key": "rejected"}, json.dumps(body).encode(), body)
        assert refused.value.status == 422 and state.part_list_submissions == 0


MALFORMED = {
    "array-line-id": (lambda d: _decisions(d)[0].update(line_id=["L3"]), {"decision": 1, "fields": ["line_id"]}),
    "empty-line-id": (lambda d: _decisions(d)[0].update(line_id=""), {"decision": 1, "fields": ["line_id"]}),
    "not-an-object": (lambda d: _decisions(d).__setitem__(0, "L3"), {"decision": 1, "fields": []}),
    "decision-not-text": (lambda d: _decisions(d)[0].update(decision=["REMOVED"]),
                          {"decision": 1, "fields": ["decision"], "line_id": "L3"}),
    "bool-quantity": (lambda d: _decisions(d)[0].update(decision="QUANTITY_CHANGED", quantity=True),
                      {"decision": 1, "fields": ["quantity"], "line_id": "L3"}),
    "unknown-field": (lambda d: _decisions(d)[0].update(note="x"), {"decision": 1, "fields": ["note"]}),
    "second-decision": (lambda d: _decisions(d).append({"line_id": 7, "decision": "REMOVED"}),
                        {"decision": 2, "fields": ["line_id"]}),
    "decisions-not-a-list": (lambda d: d["proposed_confirmation"]["confirmed_changes"].update(decisions={"L3": "REMOVED"}),
                             {"fields": ["decisions"]}),
    "changes-unknown-field": (lambda d: d["proposed_confirmation"]["confirmed_changes"].update(extra=1),
                              {"fields": ["extra"]}),
}


@pytest.mark.parametrize("kind", list(MALFORMED))
def test_a_malformed_decision_is_refused_before_anything_is_looked_up(env, capsys, stub, tmp_path, monkeypatch, kind):
    """The reproduced case: an array ``line_id`` used to end in a traceback (exit 70). Every wrong type is a structured
    ``PART_LIST_INVALID`` (exit 65) naming the decision and the field; nothing is sent, no token is looked up, and the
    BOM, the review file and an existing --review-out are left as they were."""

    edit, details = MALFORMED[kind]
    bom, review = quoted_with_changes(capsys, stub, tmp_path / "bom.json")
    edited = edit_review(review, tmp_path / "edited.json", edit)
    out = tmp_path / "out.json"
    out.write_text("an earlier file\n", encoding="utf-8")
    before = {path: path.read_bytes() for path in (bom, review, edited, out)}
    stub.state.requests.clear()
    for extra in ([], ["--review-out", str(out)]):
        code = main(["order", "quote", str(bom), "--confirm", str(edited), *extra])
        captured = capsys.readouterr()
        refused = json.loads(captured.out)
        assert code == 65 and refused["error"]["code"] == "PART_LIST_INVALID", captured.err
        assert refused["error"]["recovery"] == "FIX_REQUEST" and refused["error"]["details"] == details
        assert "Traceback" not in captured.err
        monkeypatch.delenv("OPENSCI_TOKEN_FILE", raising=False)  # the second run has no token: refused first, no handoff
    assert stub.state.requests == []
    assert {path: path.read_bytes() for path in before} == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["agent-token", "bom.json", "bom.review.json", "edited.json",
                                                          "home", "out.json"]


def test_a_decision_whose_line_id_is_a_text_confirms(env, capsys, stub, tmp_path):
    bom, review = quoted_with_changes(capsys, stub, tmp_path / "bom.json")
    assert _decisions(json.loads(review.read_text("utf-8"))) == [{"line_id": "L3", "decision": "REMOVED"}]
    stub.state.bom_unavailable = set()
    code, confirmed = cli(capsys, "order", "quote", str(bom), "--confirm", str(review))
    assert code == 0 and confirmed["status"] == "ORDERABLE" and confirmed["confirmed"] is True and len(posts(stub)) == 2


def test_a_hand_written_bom_with_malformed_confirmed_changes_is_refused(env, capsys, stub, tmp_path):
    from os_optics.client import LocalInputError

    bom = write_bom(tmp_path / "bom.json", THREE[:2], confirmed_changes={
        "resolution_id": "r", "decisions": [{"line_id": ["L3"], "decision": "REMOVED"}]})
    before = bom.read_bytes()
    code, refused = cli(capsys, "order", "quote", str(bom))
    assert code == 65 and refused["error"]["code"] == "PART_LIST_INVALID"
    assert refused["error"]["details"] == {"decision": 1, "fields": ["line_id"]}
    assert refused["error"]["message"] == "confirmed_changes decision 1: line_id is a non-empty text"
    assert stub.state.requests == [] and bom.read_bytes() == before
    with pytest.raises(LocalInputError) as local:
        purchase_bom_body({**json.loads(before), "confirmed_changes": "r"})
    assert local.value.code == "PART_LIST_INVALID" and local.value.details == {"fields": ["confirmed_changes"]}


def test_confirmation_problems_never_raises_on_json_of_another_shape():
    review = {"lines": [{"line_id": "L1", "opensci_sku": OPTIC, "quantity": 1, "status": "OK"},
                        {"line_id": "L2", "opensci_sku": MOUNT, "quantity": 1, "status": "NOT_ORDERABLE"}]}
    lines = [{"line_id": "L1", "opensci_sku": OPTIC, "quantity": 1}]
    for decisions in ([{"line_id": ["L2"], "decision": "REMOVED"}], ["L2"], [None], [{"line_id": {"a": 1}}]):
        problems = confirmation_problems(review, {"lines": lines, "confirmed_changes": {"decisions": decisions}})
        assert {"line_id": None, "reason": "UNKNOWN_LINE"} in problems
        assert {"line_id": "L2", "reason": "MISSING_DECISION"} in problems
    odd_review = {"lines": [{"line_id": ["L2"], "status": "NOT_ORDERABLE"}, "x"]}
    assert confirmation_problems(odd_review, {"lines": "x", "confirmed_changes": []}) == [
        {"line_id": None, "reason": "MISSING_DECISION"}]
    assert confirmation_problems([], None) == []


# ---- the service and the token file stay together in the continuations (os-optics #132, #130) -------------------------

DEFAULT_LABEL, CHOSEN_LABEL = "default-env", "chosen"
#: The label each recording double logs per request instead of the token it carried.
LABELS = {credential_for(DEFAULT_LABEL): DEFAULT_LABEL, credential_for(CHOSEN_LABEL): CHOSEN_LABEL}
ADDRESS_2 = "00000000-0000-4000-8000-0000000add02"
#: A value that has the form of an Account token (not a real one), given where a token file belongs.
TOKEN_SHAPED_VALUE = "oat_" + "0123456789abcdef" * 2 + "_" + "fedcba9876543210" * 4
#: Text that must never appear in any output: the two fake tokens and both halves of the token-shaped value.
SECRETS = (*LABELS, "0123456789abcdef" * 2, "fedcba9876543210" * 4)


class TwoServices:
    """DEFAULT (``OPENSCI_API_URL``; accepts only the token labelled ``default-env``) and CHOSEN (named with --api-url;
    accepts only ``chosen``), the ``chosen`` token file and the ``default-env`` one, in a folder whose path has a space
    and an apostrophe."""

    def __init__(self, default: StubServer, chosen: StubServer, folder: Path) -> None:
        self.default, self.chosen, self.folder = default, chosen, folder
        self.url = f"{chosen.url}/api/v1/"
        self.chosen_file = token_file(folder / "chosen token.txt", credential_for(CHOSEN_LABEL))
        self.default_file = token_file(folder / "default-env token.txt", credential_for(DEFAULT_LABEL))
        #: the selectors as given, and as the next commands repeat them
        self.chosen_argv = ["--api-url", self.url, "--token-file", str(self.chosen_file)]
        self.selection = ["--api-url", self.url, "--token-file", command_path(self.chosen_file)]


def labelled_state(*labels: str) -> StubState:
    state = StubState(resolution_id=RESOLUTION_ID)
    for label in labels:
        state.add_token(label, AGENT_SCOPES)
    return state


@pytest.fixture()
def two_services(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    for name in ("OPENSCI_TOKEN", "OPENSCI_TOKEN_FILE", "OPENSCI_ACCOUNT_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    folder = tmp_path / "it's a dir with spaces"
    folder.mkdir()
    with StubServer(labelled_state(DEFAULT_LABEL)) as default, StubServer(labelled_state(CHOSEN_LABEL)) as chosen:
        monkeypatch.setenv("OPENSCI_API_URL", default.url)
        yield TwoServices(default, chosen, folder)


def use_default_source(services: TwoServices, source: str, monkeypatch) -> None:
    """The environment's default credential (``default-env``): ``OPENSCI_TOKEN_FILE``, ``OPENSCI_TOKEN`` or
    ``~/.opensci/token``."""

    if source == "token_file_env":
        monkeypatch.setenv("OPENSCI_TOKEN_FILE", str(services.default_file))
    elif source == "token_env":
        monkeypatch.setenv("OPENSCI_TOKEN", credential_for(DEFAULT_LABEL))
    else:
        home = Path(os.environ["HOME"])
        (home / ".opensci").mkdir()
        token_file(home / ".opensci" / "token", credential_for(DEFAULT_LABEL))


def token_labels(server: StubServer) -> list[tuple[str, str, str]]:
    """``(method, path, label)`` of every request ``server`` received: the label of the token it carried (``NONE``
    without one, ``OTHER`` for a token neither double issued)."""

    seen = []
    for request in server.state.requests:
        value = next((v for k, v in request["headers"].items() if k.lower() == "authorization"), "")
        seen.append((request["method"], request["path"],
                     LABELS.get(value.removeprefix("Bearer "), "NONE" if not value else "OTHER")))
    return seen


def run_cli(capsys, *argv: str) -> tuple[int, dict]:
    """``os-optics ARGV`` in process; no token text appears in what it prints."""

    code = main(list(argv))
    captured = capsys.readouterr()
    for secret in SECRETS:
        assert secret not in captured.out and secret not in captured.err
    return code, json.loads(captured.out) if captured.out.strip() else {}


def order_body(server: StubServer) -> dict[str, Any]:
    return json.loads(order_posts(server)[-1]["body"])


@pytest.mark.parametrize("default_source", ["token_file_env", "token_env", "home_token"])
def test_quote_continuations_keep_the_chosen_service_and_token_file(two_services, capsys, tmp_path, monkeypatch,
                                                                    default_source):
    """#132: a quote given --api-url and --token-file prints its order command, and its confirmation command, with both:
    run as printed they go to the chosen service with the chosen token, whatever default credential the environment
    names; the default service receives nothing."""

    services = two_services
    use_default_source(services, default_source, monkeypatch)
    bom = write_bom(services.folder / "the bom.json", TWO_LINES)
    code, quote = run_cli(capsys, "order", "quote", str(bom), *services.chosen_argv)
    rid = quote["resolution_id"]
    assert code == 0 and quote["status"] == "ORDERABLE"
    assert quote["next_argv"] == ["os-optics", "order", "create", rid, *services.selection]
    assert (quote["next_command"], quote["next_shells"], quote["next_commands"]) == tuple(printed_command(quote["next_argv"]))
    code, placed = run_cli(capsys, *quote["next_argv"][1:])
    assert code == 0 and placed["order"]["integrity"]["commercial_resolution_id"] == rid
    assert token_labels(services.chosen) == [("POST", "/api/v1/part-list-submissions", CHOSEN_LABEL),
                                             ("POST", "/api/v1/orders", CHOSEN_LABEL)]
    # the confirmation branch: the review's command and the confirmed quote's order command keep both
    services.chosen.state.bom_unavailable = {POST}
    changed = write_bom(services.folder / "the changed bom.json", [*TWO_LINES, {"opensci_sku": POST, "quantity": 1}])
    code, review = run_cli(capsys, "order", "quote", str(changed), *services.chosen_argv)
    assert code == 1 and review["status"] == "CHANGES_REQUIRED"
    assert review["next_argv"] == ["os-optics", "order", "quote", command_path(changed), "--schema-version", "2",
                                   "--confirm", command_path(review["review"]), *services.selection]
    services.chosen.state.bom_unavailable = set()
    code, confirmed = run_cli(capsys, *review["next_argv"][1:])
    assert code == 0 and confirmed["status"] == "ORDERABLE" and confirmed["confirmed"] is True
    assert confirmed["next_argv"] == ["os-optics", "order", "create", confirmed["resolution_id"], *services.selection]
    code, placed = run_cli(capsys, *confirmed["next_argv"][1:])
    assert code == 0 and placed["order"]["integrity"]["commercial_resolution_id"] == confirmed["resolution_id"]
    assert [json.loads(r["body"])["resolution_id"] for r in order_posts(services.chosen)] == [rid, confirmed["resolution_id"]]
    assert {label for _, _, label in token_labels(services.chosen)} == {CHOSEN_LABEL}
    assert services.default.state.requests == []


def test_a_single_selector_is_repeated_alone(two_services, capsys, tmp_path, monkeypatch):
    """Only --api-url: the order command names the service and no token file; it orders with the token the quote used
    (the environment's). Only --token-file: it names the token file and no service; it orders at OPENSCI_API_URL with
    that token. ``--token-file ~/FILE`` is printed as the absolute path it was read from."""

    services = two_services
    use_default_source(services, "token_file_env", monkeypatch)
    services.chosen.state.add_token(DEFAULT_LABEL, AGENT_SCOPES)  # (one person's two Accounts: each double knows both)
    services.default.state.add_token(CHOSEN_LABEL, AGENT_SCOPES)
    bom = write_bom(tmp_path / "bom.json", TWO_LINES)
    code, quote = run_cli(capsys, "order", "quote", str(bom), "--api-url", services.url)
    assert code == 0 and quote["next_argv"] == ["os-optics", "order", "create", quote["resolution_id"], "--api-url",
                                                services.url]
    assert run_cli(capsys, *quote["next_argv"][1:])[0] == 0
    assert token_labels(services.chosen) == [("POST", "/api/v1/part-list-submissions", DEFAULT_LABEL),
                                             ("POST", "/api/v1/orders", DEFAULT_LABEL)]
    assert services.default.state.requests == []
    services.chosen.state.requests.clear()
    code, quote = run_cli(capsys, "order", "quote", str(bom), "--token-file", str(services.chosen_file))
    assert code == 0 and quote["next_argv"] == ["os-optics", "order", "create", quote["resolution_id"], "--token-file",
                                                command_path(services.chosen_file)]
    assert run_cli(capsys, *quote["next_argv"][1:])[0] == 0
    assert token_labels(services.default) == [("POST", "/api/v1/part-list-submissions", CHOSEN_LABEL),
                                              ("POST", "/api/v1/orders", CHOSEN_LABEL)]
    assert services.chosen.state.requests == []
    # ~ is expanded as the token file is read, so the printed path is the file that was read
    home = Path("~").expanduser()
    assert home == Path(os.environ["HOME" if os.name != "nt" else "USERPROFILE"])
    token_file(home / "chosen", credential_for(CHOSEN_LABEL))
    code, quote = run_cli(capsys, "order", "quote", str(bom), "--api-url", services.url, "--token-file", "~/chosen")
    assert code == 0 and quote["next_argv"][-2:] == ["--token-file", command_path(home / "chosen")]
    assert "~" not in quote["next_command"]
    assert token_labels(services.chosen) == [("POST", "/api/v1/part-list-submissions", CHOSEN_LABEL)]


def hint_texts(argv: list[str]) -> list[str]:
    """The texts a hint names ``argv`` with: one per distinct shell text of this device."""

    return sorted(set(printed_command(argv)[2].values()))


@pytest.mark.parametrize("code_name", ["DESIGN_ALREADY_ORDERED", "BOM_CHANGES_UNCONFIRMED"])
def test_order_refusal_hints_keep_the_chosen_service_and_token_file(two_services, capsys, tmp_path, monkeypatch, code_name):
    """#130: the two refusals of an ``order create`` given --api-url and --token-file name the next command with both
    (and the same --address); followed, it goes to the chosen service with the chosen token. An additional Order stays
    the person's decision ("only if"); the confirmation names BOM.json and REVIEW.json, the files ``order create``
    cannot know, and only those placeholders are replaced."""

    services = two_services
    use_default_source(services, "token_file_env", monkeypatch)
    chosen = services.chosen
    chosen.state.addresses.append({**chosen.state.addresses[0], "address_id": ADDRESS_2, "label": "Lab 2",
                                   "is_default": False})
    if code_name == "DESIGN_ALREADY_ORDERED":
        bom = write_bom(services.folder / "the bom.json", TWO_LINES)
        code, quote = run_cli(capsys, "order", "quote", str(bom), *services.chosen_argv)
        rid = quote["resolution_id"]
        assert code == 0 and run_cli(capsys, *quote["next_argv"][1:])[0] == 0
        earlier = [order["order_id"] for order in chosen.state.orders.values()]
        chosen.state.already_ordered.add(rid)
        code, refused = run_cli(capsys, "order", "create", rid, "--address", ADDRESS_2, *services.chosen_argv)
        error = refused["error"]
        assert code == 67 and error["code"] == code_name and error["recovery"] == "CONFIRM_ADDITIONAL_ORDER"
        assert [order["order_id"] for order in error["details"]["orders"]] == earlier
        expected = ["os-optics", "order", "create", rid, "--address", ADDRESS_2, "--additional-order", *services.selection]
        assert error["details"]["next_argv"] == expected
        assert "only if they want to buy it again, run the same command with --additional-order: " in error["hint"]
        assert all(text in error["hint"] for text in hint_texts(expected)), error["hint"]
        code, placed = run_cli(capsys, *error["details"]["next_argv"][1:])
        assert code == 0 and placed["order"]["integrity"]["commercial_resolution_id"] == rid
        assert placed["order"]["order_id"] not in earlier and len(chosen.state.orders) == len(earlier) + 1
        assert order_body(chosen) == {"resolution_id": rid, "shipping_address_id": ADDRESS_2, "additional_order": True}
    else:
        chosen.state.bom_unavailable = {POST}
        changed = write_bom(services.folder / "the changed bom.json", [*TWO_LINES, {"opensci_sku": POST, "quantity": 1}])
        code, review = run_cli(capsys, "order", "quote", str(changed), *services.chosen_argv)
        assert code == 1
        code, refused = run_cli(capsys, "order", "create", review["resolution_id"], *services.chosen_argv)
        error = refused["error"]
        assert code == 67 and error["code"] == code_name and error["recovery"] == "CONFIRM_BOM_CHANGES"
        expected = ["os-optics", "order", "quote", "BOM.json", "--confirm", "REVIEW.json", *services.selection]
        assert "(BOM.json and REVIEW.json stand for those files)" in error["hint"]
        assert all(text in error["hint"] for text in hint_texts(expected)), error["hint"]
        chosen.state.bom_unavailable = set()
        filled = [{"BOM.json": str(changed), "REVIEW.json": review["review"]}.get(word, word) for word in expected]
        code, confirmed = run_cli(capsys, *filled[1:])
        assert code == 0 and confirmed["status"] == "ORDERABLE" and confirmed["confirmed"] is True
        assert confirmed["next_argv"] == ["os-optics", "order", "create", confirmed["resolution_id"], *services.selection]
        code, placed = run_cli(capsys, *confirmed["next_argv"][1:])
        assert code == 0 and placed["order"]["integrity"]["commercial_resolution_id"] == confirmed["resolution_id"]
    assert not any(secret in error["hint"] for secret in SECRETS)
    assert {label for _, _, label in token_labels(chosen)} == {CHOSEN_LABEL}
    assert services.default.state.requests == []


@pytest.mark.parametrize("explicit", [False, True])
def test_chosen_address_survives_the_refusal_and_confirmation(two_services, capsys, monkeypatch, explicit):
    services = two_services
    use_default_source(services, "token_file_env", monkeypatch)
    server, other = (services.chosen, services.default) if explicit else (services.default, services.chosen)
    args, selection = (services.chosen_argv, services.selection) if explicit else ([], [])
    server.state.addresses.append({**server.state.addresses[0], "address_id": ADDRESS_2, "is_default": False,
                                   "recipient_name": "Lab 2"})
    server.state.bom_unavailable = {POST}
    bom = write_bom(services.folder / "input.json", [*TWO_LINES, {"opensci_sku": POST, "quantity": 1}])
    code, review = run_cli(capsys, "order", "quote", str(bom), *args)
    assert code == 1
    address = ["--address", ADDRESS_2]
    if explicit:
        # Even a request to repeat the old order cannot authorize another purchase of the revised BOM.
        server.state.already_ordered.add(review["resolution_id"])
    repeat = ["--additional-order"] if explicit else []
    code, refused = run_cli(capsys, "order", "create", review["resolution_id"], *address, *repeat, *args)
    error = refused["error"]
    assert code == 67 and error["code"] == "BOM_CHANGES_UNCONFIRMED"
    details = error["details"]
    assert details["resolution_id"] == review["resolution_id"] and details["line_ids"]
    expected = ["os-optics", "order", "quote", "BOM.json", "--confirm", "REVIEW.json", *address, *selection]
    assert details["next_argv"] == expected and all(t in error["hint"] for t in hint_texts(expected))
    assert (details["next_command"], details["next_shells"], details["next_commands"]) == tuple(printed_command(expected))
    server.state.bom_unavailable = {MOUNT}
    files = {"BOM.json": str(bom), "REVIEW.json": review["review"]}
    code, second = run_cli(capsys, *(files.get(a, a) for a in details["next_argv"][1:]))
    assert code == 1 and second["round"] == 2
    assert second["next_argv"] == ["os-optics", "order", "quote", command_path(bom), "--schema-version", "2",
                                   "--confirm", command_path(second["review"]), *address, *selection]
    server.state.bom_unavailable = set()
    code, confirmed = run_cli(capsys, *second["next_argv"][1:])
    assert code == 0 and confirmed["confirmed"] is True
    rid = confirmed["resolution_id"]
    assert confirmed["next_argv"] == ["os-optics", "order", "create", rid, *address, *selection]
    code, placed = run_cli(capsys, *confirmed["next_argv"][1:])
    assert code == 0 and order_body(server) == {"resolution_id": rid, "shipping_address_id": ADDRESS_2}
    assert placed["order"]["shipping_address"]["recipient_name"] == "Lab 2"
    feedback = placed["feedback"]
    argv = ["os-optics", "feedback", "submit", "--category", "PROBLEM", "--summary", "TEXT", "--details-file", "FILE",
            "--order-id", placed["order"]["order_id"], *selection]
    assert feedback["argv"] == argv and ADDRESS_2 not in json.dumps(feedback)
    assert (feedback["command"], feedback["shells"], feedback["commands"]) == tuple(printed_command(argv))
    for path in (bom, Path(review["review"]), Path(second["review"])):
        assert ADDRESS_2 not in path.read_text(encoding="utf-8")
    assert all(ADDRESS_2 not in str(r["body"]) for r in server.state.requests if r["path"].endswith("/part-list-submissions"))
    assert {label for _, _, label in token_labels(server)} == {CHOSEN_LABEL if explicit else DEFAULT_LABEL}
    assert len(posts(server)) == 3 and len(order_posts(server)) == 2
    assert not any(r["path"].endswith("/feedback") for r in server.state.requests) and not other.state.requests


def test_missing_address_hint_keeps_both_selectors(two_services, capsys, monkeypatch):
    services = two_services
    use_default_source(services, "token_env", monkeypatch)
    services.chosen.state.addresses.clear()
    bom = write_bom(services.folder / "input.json", TWO_LINES)
    code, quote = run_cli(capsys, "order", "quote", str(bom), *services.chosen_argv)
    assert code == 0
    code, refused = run_cli(capsys, *quote["next_argv"][1:])
    assert code == 67 and refused["error"]["recovery"] == "ADD_SHIPPING_ADDRESS"
    argv = ["os-optics", "account", "address", "add", *services.selection]
    assert all(t in refused["error"]["hint"] for t in hint_texts(argv))
    assert not services.chosen.state.orders and not services.default.state.requests


def test_without_selectors_refusal_hints_and_next_commands_are_unchanged(two_services, capsys, tmp_path, monkeypatch):
    """Without --api-url and --token-file nothing changes: the plain next commands, the two usual hints, and every
    request at the default service with the environment's token."""

    services = two_services
    use_default_source(services, "token_file_env", monkeypatch)
    default = services.default
    bom = write_bom(tmp_path / "bom.json", TWO_LINES)
    code, quote = run_cli(capsys, "order", "quote", str(bom))
    rid = quote["resolution_id"]
    assert code == 0 and quote["next_argv"] == ["os-optics", "order", "create", rid]
    assert quote["next_command"] == f"os-optics order create {rid}"
    assert run_cli(capsys, *quote["next_argv"][1:])[0] == 0
    default.state.already_ordered.add(rid)
    code, refused = run_cli(capsys, "order", "create", rid)
    assert code == 67 and refused["error"]["code"] == "DESIGN_ALREADY_ORDERED"
    assert refused["error"]["hint"] == RECOVERY_HINTS[Recovery.CONFIRM_ADDITIONAL_ORDER]
    default.state.bom_unavailable = {POST}
    changed = write_bom(tmp_path / "changed.json", [*TWO_LINES, {"opensci_sku": POST, "quantity": 1}])
    code, review = run_cli(capsys, "order", "quote", str(changed))
    assert code == 1 and review["next_argv"] == ["os-optics", "order", "quote", command_path(changed), "--schema-version",
                                                 "2", "--confirm", command_path(review["review"])]
    code, refused = run_cli(capsys, "order", "create", review["resolution_id"])
    assert code == 67 and refused["error"]["code"] == "BOM_CHANGES_UNCONFIRMED"
    assert refused["error"]["hint"] == CONFIRM_BOM_HINT
    assert {label for _, _, label in token_labels(default)} == {DEFAULT_LABEL}
    assert services.chosen.state.requests == []


@pytest.mark.parametrize("given", ["bare", "in_a_folder"])
@pytest.mark.parametrize("case", ["mismatch", "phase_c", "unit"])
def test_a_token_given_as_the_token_file_is_never_echoed(two_services, capsys, tmp_path, monkeypatch, case, given):
    """A value that has the form of a token, given as --token-file, is never printed back: the re-quote hint of a review
    of another BOM (refused before the token is read) names the command without it and says what is missing; a quote
    refuses the value before anything is sent (TOKEN_FILE_UNREADABLE), so no next command is printed."""

    services = two_services
    value = TOKEN_SHAPED_VALUE if given == "bare" else f"sub/{TOKEN_SHAPED_VALUE}"
    if case == "unit":
        selection = _selection_argv(services.url, value)
        assert selection.argv == ["--api-url", services.url] and selection.token_file_withheld is True
        assert _selection_argv(None, value) == ([], True)
        assert _selection_argv(services.url, str(services.chosen_file)) == (services.selection, False)
        assert _selection_argv(None, "") == ([], False) and _selection_argv(None, None) == ([], False)
        assert not any(secret in word for secret in SECRETS for word in selection.argv)
        return
    use_default_source(services, "token_file_env", monkeypatch)
    bom = write_bom(tmp_path / "b.json", TWO_LINES)
    if case == "mismatch":
        services.chosen.state.bom_unavailable = {POST}
        other = write_bom(tmp_path / "a.json", [*TWO_LINES, {"opensci_sku": POST, "quantity": 1}])
        assert run_cli(capsys, "order", "quote", str(other), *services.chosen_argv)[0] == 1
        services.chosen.state.requests.clear()
        code, refused = run_cli(capsys, "order", "quote", str(bom), "--confirm", str(tmp_path / "a.review.json"),
                                "--api-url", services.url, "--token-file", value)
        error = refused["error"]
        assert code == 65 and error["code"] == "CONFIRMATION_BOM_MISMATCH"
        requote = printed_command(["os-optics", "order", "quote", command_path(bom), "--api-url", services.url])[0]
        assert f"({requote})" in error["hint"] and error["hint"].endswith(" " + TOKEN_FILE_WITHHELD)
    else:
        code, refused = run_cli(capsys, "order", "quote", str(bom), "--api-url", services.url, "--token-file", value)
        error = refused["error"]
        assert code == 77 and error["code"] == "TOKEN_FILE_UNREADABLE"
        assert not {"next_argv", "next_command", "next_commands", "resolution_id"} & set(refused)
    assert not any(secret in json.dumps(refused) for secret in SECRETS)
    assert services.chosen.state.requests == [] and services.default.state.requests == []
