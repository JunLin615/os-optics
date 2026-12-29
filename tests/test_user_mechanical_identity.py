"""USER mechanical documents keep the identity a plan binds (#115): the JSON API does not silently rebind a USER document
passed as an object, ``os-optics catalog mechanical seal`` fills in ``content_digest``, and a rederive keeps the plan's
OpenSci release when the caller names only USER documents."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import socket

import derive_helpers as h
import pytest
from mechanical_fixture import OPENSCI_FIXTURE, OPENSCI_VERSION, USER_FIXTURE, fixture_document, fixture_path

from os_optics import assembly_plan as ap
from os_optics._vendor.shared_contracts.common.osc1 import canonicalize_osc1_bytes
from os_optics.assembly_plan.mechanical import load_mechanical_document, seal_mechanical_document
from os_optics.catalog.mechanical import ENV_MECHANICAL_CATALOG
from os_optics.cli import main as cli_main
from os_optics.local import json_api

OTHER_VERSION = "m2.0123456789ab"


@pytest.fixture(autouse=True)
def offline(empty_catalog_store, monkeypatch):
    monkeypatch.delenv(ENV_MECHANICAL_CATALOG, raising=False)

    def refuse(*args, **kwargs):
        raise AssertionError("a test opened a network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    return empty_catalog_store


def _pretty_user(tmp_path, name="user.json"):
    """The USER fixture as a hand-written (indented) sealed file: valid, but not its canonical bytes."""

    path = tmp_path / name
    path.write_text(json.dumps(seal_mechanical_document(fixture_document(USER_FIXTURE)), indent=2), encoding="utf-8")
    return path


def _cli(*argv: str) -> tuple[int, dict]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = cli_main(list(argv))
    return code, json.loads(out.getvalue())


# ------------------------------------------------------------------------------------------------ JSON API


def test_a_user_object_is_refused_where_the_plan_binds_its_file_bytes_and_its_text_matches(tmp_path):
    """Scenario 1: a plan derived from an indented USER file, then checked / edited with the same document as an object."""

    cat = h.optical_catalog()
    project = h.project("focus", cat)
    user = _pretty_user(tmp_path)
    user.write_bytes(user.read_text(encoding="utf-8").replace("\n", "\r\n").encode())
    opensci = fixture_path(OPENSCI_FIXTURE)
    plan = ap.derive_plan(project, out_dir=tmp_path / "plan", mechanical=[str(opensci), str(user)], catalog=cat)
    head = plan.revision.payload()
    bound = {b["publisher"]: b["sha256"] for b in head["bindings"]["mechanical"]}
    assert bound["USER"] == hashlib.sha256(user.read_bytes()).hexdigest()
    project_doc = plan.project.payload()
    as_object = [json.loads(opensci.read_bytes()), json.loads(user.read_bytes())]

    checked = json_api.check_assembly_plan(head, project_doc, as_object, catalog=cat)
    assert not checked["ok"] and checked["error"]["code"] == "MECHANICAL_CATALOG_INVALID", checked
    details = checked["error"]["details"]
    assert details["reason"] == json_api.USER_DOCUMENT_BYTES_REQUIRED and details["bound_sha256"] == [bound["USER"]]
    assert details["mechanical_version"] == "test-user-hardware.1" and details["object_sha256"] != bound["USER"]
    op = [{"op": "pin", "item_id": "mnt-1", "pinned": True}]
    edited = json_api.apply_assembly_plan_ops(head, project_doc, op, as_object, catalog=cat)
    assert not edited["ok"] and edited["error"]["details"]["reason"] == json_api.USER_DOCUMENT_BYTES_REQUIRED
    for refused in (json_api.assembly_plan_preview(head, project_doc, as_object, catalog=cat),
                    json_api.assembly_plan_drawing(head, project_doc, as_object, catalog=cat)):
        assert not refused["ok"] and refused["error"]["code"] == "MECHANICAL_CATALOG_INVALID", refused
        assert refused["error"]["details"]["reason"] == json_api.USER_DOCUMENT_BYTES_REQUIRED

    # the same document as its text (or bytes) keeps the bound identity: no binding change, no rebinding
    as_text = [p.read_bytes().decode("utf-8") for p in (opensci, user)]
    checked = json_api.check_assembly_plan(head, project_doc, as_text, catalog=cat)
    assert checked["ok"] and "CATALOG_BINDING_CHANGED" not in {f["code"] for f in checked["findings"]}, checked
    normalized = [as_text[0], user.read_text(encoding="utf-8")]
    changed = json_api.check_assembly_plan(head, project_doc, normalized, catalog=cat)
    assert changed["ok"] and "CATALOG_BINDING_CHANGED" in {f["code"] for f in changed["findings"]}
    edited = json_api.apply_assembly_plan_ops(head, project_doc, op, [opensci.read_bytes(), user.read_bytes()], catalog=cat)
    assert edited["ok"] and edited["plan"]["bindings"]["mechanical"] == head["bindings"]["mechanical"]


def test_a_user_object_still_matches_a_plan_that_binds_its_canonical_bytes():
    """A plan derived from objects (or from a sealed file) binds the canonical bytes, so objects keep working."""

    cat = h.optical_catalog()
    project = h.project("focus", cat).payload()
    mechanical = [json.loads(fixture_path(OPENSCI_FIXTURE).read_bytes()), json.loads(fixture_path(USER_FIXTURE).read_bytes())]
    derived = json_api.derive_assembly_plan(project, mechanical, catalog=cat)
    assert derived["ok"]
    checked = json_api.check_assembly_plan(derived["plan"], derived["project"], mechanical, catalog=cat)
    assert checked["ok"] and checked["findings"] == derived["findings"]


# ------------------------------------------------------------------------------------------------ seal


def test_seal_fills_in_the_content_digest_and_writes_the_canonical_bytes(tmp_path):
    document = fixture_document(USER_FIXTURE)
    document["content_digest"] = "0" * 64  # hand-written: a stale digest
    source = tmp_path / "mine.json"
    source.write_text(json.dumps(document, indent=2), encoding="utf-8")
    code, refused = _cli("catalog", "mechanical", "list", "--mechanical", str(source))
    assert code == 65 and refused["error"]["code"] == "MECHANICAL_CATALOG_DIGEST_MISMATCH"

    code, report = _cli("catalog", "mechanical", "seal", str(source))
    assert code == 0 and report["status"] == "SEALED" and report["written"] is False and not report["input_valid"]
    assert report["next_step"]["command"] == f"os-optics catalog mechanical seal {source} --out {source}"
    assert json.loads(source.read_text(encoding="utf-8"))["content_digest"] == "0" * 64  # nothing written

    out = tmp_path / "sealed.json"
    code, report = _cli("catalog", "mechanical", "seal", str(source), "--out", str(out))
    sealed = out.read_bytes()
    assert code == 0 and report["written"] is True and report["sha256"] == hashlib.sha256(sealed).hexdigest()
    assert sealed == canonicalize_osc1_bytes(seal_mechanical_document(document))
    assert report["content_digest"] == load_mechanical_document(sealed).document.content_digest
    code, listed = _cli("catalog", "mechanical", "list", "--mechanical", str(out))
    assert code == 0 and listed["documents"][0]["publisher"] == "USER"
    # the sealed file and a host's object of it have one identity
    assert hashlib.sha256(canonicalize_osc1_bytes(json.loads(sealed))).hexdigest() == report["sha256"]

    code, again = _cli("catalog", "mechanical", "seal", str(out), "--out", str(out))
    assert code == 0 and again["input_valid"] and again["input_canonical"] and again["written"] is False
    assert out.read_bytes() == sealed


def test_seal_refuses_an_opensci_release_an_invalid_document_and_an_unreadable_file(tmp_path):
    code, refused = _cli("catalog", "mechanical", "seal", str(fixture_path(OPENSCI_FIXTURE)))
    assert code == 65 and refused["error"]["details"]["publisher"] == "OPENSCI"
    broken = fixture_document(USER_FIXTURE)
    broken["identities"][0]["kind"] = "NOT_A_KIND"
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(broken), encoding="utf-8")
    out = tmp_path / "out.json"
    code, refused = _cli("catalog", "mechanical", "seal", str(bad), "--out", str(out))
    assert code == 65 and refused["error"]["code"] == "MECHANICAL_CATALOG_INVALID" and not out.exists()
    (tmp_path / "text.json").write_text("not json", encoding="utf-8")
    code, refused = _cli("catalog", "mechanical", "seal", str(tmp_path / "text.json"))
    assert code == 65 and "UTF-8 JSON" in refused["error"]["message"]
    with contextlib.redirect_stderr(io.StringIO()):
        assert cli_main(["catalog", "mechanical", "seal", str(tmp_path / "missing.json")]) == 64


# ------------------------------------------------------------------------------------------------ rederive


def _store_releases(root, releases: dict[str, bytes], active: str) -> None:
    directory = root / "mechanical" / "releases"
    directory.mkdir(parents=True)
    stored = {}
    for version, data in releases.items():
        (directory / f"{version}.json").write_bytes(data)
        loaded = load_mechanical_document(data)
        stored[version] = {"sha256": loaded.sha256, "size_bytes": loaded.size_bytes, "publisher": "OPENSCI",
                           "source": "import", "stored_at": "2026-12-01T00:00:00Z"}
    state = {"schema": "opensci.engine.mechanical_store", "version": "1", "active": active, "stored": stored,
             "last_check": None}
    (root / "mechanical" / "state.json").write_text(json.dumps(state), encoding="utf-8")


def test_a_rederive_with_only_user_documents_keeps_the_bound_opensci_release(tmp_path, empty_catalog_store):
    """Scenario 2: releases A (bound by the plan) and B (active) are stored; a rederive names only a USER document."""

    release_a = fixture_path(OPENSCI_FIXTURE).read_bytes()
    document_b = fixture_document(OPENSCI_FIXTURE)
    document_b["mechanical_version"] = OTHER_VERSION
    _store_releases(empty_catalog_store, {OPENSCI_VERSION: release_a,
                                          OTHER_VERSION: canonicalize_osc1_bytes(seal_mechanical_document(document_b))},
                    OTHER_VERSION)
    cat = h.optical_catalog()
    project = h.project("focus", cat)
    user = str(fixture_path(USER_FIXTURE))
    root = tmp_path / "plan"
    first = ap.derive_plan(project, out_dir=root, mechanical=[str(fixture_path(OPENSCI_FIXTURE)), user], catalog=cat)

    def opensci_version(revision):
        return next(b.mechanical_version for b in revision.bindings.mechanical if b.publisher.value == "OPENSCI")

    assert opensci_version(first.revision) == OPENSCI_VERSION
    again = ap.derive_plan(first.project, from_plan=root, mechanical=[user], catalog=cat)
    assert again.revision.revision == 2 and opensci_version(again.revision) == OPENSCI_VERSION
    assert again.revision.bindings.mechanical == first.revision.bindings.mechanical
    # an OPENSCI document the caller names replaces the bound one; the plan's USER copy is kept
    named = ap.derive_plan(first.project, from_plan=root, catalog=cat,
                           mechanical=[str(empty_catalog_store / "mechanical" / "releases" / f"{OTHER_VERSION}.json")])
    assert opensci_version(named.revision) == OTHER_VERSION
    assert [b.publisher.value for b in named.revision.bindings.mechanical] == ["OPENSCI", "USER"]
