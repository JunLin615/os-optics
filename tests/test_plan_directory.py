"""The plan directory: write protocol, reopen and verification, the journal, the lock and the reader rules."""

from __future__ import annotations

import json

import derive_helpers as h
import pytest
from plan_helpers import MECHANICAL, USER_MECHANICAL, catalog, derive

from os_optics import assembly_plan as ap
from os_optics.assembly_plan.contract import AssemblyPlanErrorCode
from os_optics.assembly_plan.directory import PlanDirectory, revision_bytes


def test_derive_writes_a_complete_directory_that_reopens(tmp_path):
    plan = derive(tmp_path)
    root = tmp_path / "plan"
    assert sorted(p.name for p in root.iterdir()) == ["history.jsonl", "plan.json", "projects", "revisions"]
    head = plan.head
    assert head.revision == 1 and head.origin.value == "DERIVE" and head.parent_digest is None
    assert (root / "revisions" / "r0001.json").read_bytes() == (root / "plan.json").read_bytes() == revision_bytes(head)
    assert (root / "projects" / f"{head.bindings.project.project_hash.digest}.json").is_file()
    assert plan.verify() == [] and not (root / "plan.lock").exists()
    assert ap.open_plan(root).head == head  # reopened from the files alone


def test_the_journal_has_no_clock_and_names_the_head(tmp_path):
    plan = derive(tmp_path)
    plan.edit([{"op": "pin", "item_id": "mnt-1", "pinned": True}], op_id="pin-1")
    lines = [json.loads(line) for line in (tmp_path / "plan" / "history.jsonl").read_text().splitlines()]
    assert [line["seq"] for line in lines] == [1, 2] and [line["kind"] for line in lines] == ["DERIVE", "EDIT"]
    assert all("at" not in line and "engine_build_id" in line for line in lines)
    assert lines[1]["op_id"] == "pin-1" and lines[1]["base_revision"] == 1 and lines[1]["result_revision"] == 2
    assert lines[0]["op_id"].startswith("auto-") and lines[1]["result_digest"] == plan.head.content_digest
    assert plan.history(op_id="pin-1")[0].result_revision == 2 and len(plan.history(limit=1)) == 1


def test_derive_refuses_a_directory_that_is_not_empty(tmp_path):
    (tmp_path / "plan").mkdir()
    (tmp_path / "plan" / "notes.txt").write_text("mine")
    with pytest.raises(ap.AssemblyPlanError) as caught:
        derive(tmp_path)
    assert caught.value.code is AssemblyPlanErrorCode.PLAN_DIR_NOT_EMPTY
    assert sorted(p.name for p in (tmp_path / "plan").iterdir()) == ["notes.txt"]


def test_rederive_from_a_plan_keeps_ids_and_writes_the_next_revision(tmp_path):
    plan = derive(tmp_path)
    plan.edit([{"op": "set_purchase", "item_id": "pst-1", "selected": True, "spare_units": 2}])
    again = ap.derive_plan(plan.project(), from_plan=tmp_path / "plan", mechanical=MECHANICAL, catalog=catalog())
    revision = again.revision
    assert revision.revision == 3 and revision.origin.value == "REDERIVE" and revision.parent_digest == plan.revision(2).content_digest
    assert {i.item_id for i in revision.items} == {i.item_id for i in plan.revision(1).items}
    assert revision.item("pst-1").purchase.spare_units == 2  # the purchase choice is kept
    assert ap.open_plan(tmp_path / "plan").verify() == []


def _write_meanwhile(monkeypatch, write):
    """Run ``write`` (another command) once while ``derive_plan`` computes, i.e. between its first look and its lock."""

    import os_optics.assembly_plan.derive as derive_module

    real = derive_module.derive_plan_content
    pending = [write]

    def racing(*args, **kwargs):
        outcome = real(*args, **kwargs)
        if pending:
            pending.pop()()
        return outcome

    monkeypatch.setattr(derive_module, "derive_plan_content", racing)


def test_a_rederive_refuses_when_the_plan_moved_while_it_was_computed(tmp_path, monkeypatch):
    plan = derive(tmp_path)
    root = tmp_path / "plan"
    _write_meanwhile(monkeypatch, lambda: ap.open_plan(root, catalog=catalog(), mechanical=MECHANICAL).edit(
        [{"op": "pin", "item_id": "mnt-1", "pinned": True}], op_id="concurrent-edit"))
    with pytest.raises(ap.AssemblyPlanError) as caught:
        ap.derive_plan(plan.project(), from_plan=root, mechanical=MECHANICAL, catalog=catalog())
    reopened = ap.open_plan(root, catalog=catalog(), mechanical=MECHANICAL)
    assert caught.value.code is AssemblyPlanErrorCode.BASE_CHANGED
    assert caught.value.details["head"] == reopened.head.content_digest and caught.value.details["revision"] == 2
    assert reopened.verify() == [] and not (root / "plan.lock").exists()
    assert [(line.seq, line.op_id, line.kind.value) for line in reopened.history()][1:] == [(2, "concurrent-edit", "EDIT")]
    assert reopened.head.origin.value == "EDIT"  # the edit written meanwhile is kept


def test_a_derive_refuses_a_plan_written_into_its_directory_while_it_was_computed(tmp_path, monkeypatch):
    cat = catalog()
    project = h.project("focus", cat)
    root = tmp_path / "plan"
    written = []
    _write_meanwhile(monkeypatch, lambda: written.append(ap.derive_plan(project, out_dir=root, mechanical=MECHANICAL,
                                                                         catalog=cat, plan_id="ap-first-plan")))
    with pytest.raises(ap.AssemblyPlanError) as caught:
        ap.derive_plan(project, out_dir=root, mechanical=MECHANICAL, catalog=cat, plan_id="ap-second-plan")
    assert caught.value.code is AssemblyPlanErrorCode.PLAN_DIR_NOT_EMPTY
    reopened = ap.open_plan(root, catalog=cat, mechanical=MECHANICAL)
    assert reopened.verify() == [] and len(reopened.history()) == 1 and not (root / "plan.lock").exists()
    assert reopened.head.plan_id == "ap-first-plan" and reopened.head.content_digest == written[0].revision.content_digest


@pytest.mark.parametrize("damage", ["revision", "project", "history"])
def test_an_inconsistent_directory_is_refused_with_its_problems(tmp_path, damage):
    plan = derive(tmp_path)
    plan.edit([{"op": "pin", "item_id": "mnt-1", "pinned": True}])
    root = tmp_path / "plan"
    if damage == "revision":
        document = json.loads((root / "revisions" / "r0001.json").read_bytes())
        document["frame"]["yaw_deg"] = 1.0
        (root / "revisions" / "r0001.json").write_text(json.dumps(document))
    elif damage == "project":
        next((root / "projects").iterdir()).unlink()
    else:
        (root / "history.jsonl").write_text((root / "history.jsonl").read_text() + "{not json\n")
    with pytest.raises(ap.AssemblyPlanError) as caught:
        ap.open_plan(root)
    assert caught.value.code is AssemblyPlanErrorCode.PLAN_DIR_INCONSISTENT and caught.value.problems
    previous = (root / "revisions" / "r0001.json").read_bytes()
    (root / "plan.json").write_bytes(previous)
    with pytest.raises(ap.AssemblyPlanError) as caught:
        ap.open_plan(root)
    assert caught.value.code is AssemblyPlanErrorCode.PLAN_DIR_INCONSISTENT
    assert (root / "plan.json").read_bytes() == previous


@pytest.mark.parametrize("missing", [True, False])
def test_verified_open_repairs_only_the_head_copy_under_the_lock(tmp_path, monkeypatch, missing):
    from os_optics.assembly_plan import directory

    plan = derive(tmp_path)
    plan.edit([{"op": "pin", "item_id": "mnt-1", "pinned": True}])
    root = plan.path
    copy = root / "plan.json"
    if missing:
        copy.unlink()
    else:
        copy.write_bytes((root / "revisions" / "r0001.json").read_bytes())
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file() and p != copy}
    unchecked = ap.open_plan(root, verify=False)
    assert unchecked.verify() == ["plan.json is not the head revision 2"]
    assert copy.exists() is not missing
    with plan.directory.locked(), pytest.raises(ap.AssemblyPlanError) as caught:
        ap.open_plan(root)
    assert caught.value.code is AssemblyPlanErrorCode.PLAN_DIR_LOCKED
    assert plan.verify()
    replace = directory._replace

    def require_lock(path, data):
        assert path == copy and (root / "plan.lock").is_file()
        replace(path, data)

    monkeypatch.setattr(directory, "_replace", require_lock)
    opened = ap.open_plan(root)
    assert opened.recovered_revision == 2 and opened.verify() == []
    assert copy.read_bytes() == (root / "revisions" / "r0002.json").read_bytes()
    assert ap.open_plan(root).recovered_revision is None
    assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file() and p != copy}


@pytest.mark.parametrize("reader", [ap.check_plan, ap.plan_preview, ap.plan_drawing, ap.design_bom, ap.purchase_bom])
def test_path_readers_report_only_the_repair_they_perform(tmp_path, reader):
    plan = derive(tmp_path)
    copy = plan.path / "plan.json"
    copy.unlink()
    reports = []
    options = {} if reader in (ap.design_bom, ap.purchase_bom) else {"mechanical": MECHANICAL}
    reader(plan.path, on_recovery=reports.append, **options)
    assert reports == [1] and copy.read_bytes() == revision_bytes(plan.head)
    reader(plan.path, on_recovery=reports.append, **options)
    assert reports == [1]


def test_a_recovery_never_overwrites_a_newer_writer_or_an_unsafe_staging_path(tmp_path, monkeypatch):
    from os_optics.assembly_plan.directory import PlanLock

    plan = derive(tmp_path)
    copy = plan.path / "plan.json"
    copy.write_bytes(b"{}")
    staging = plan.path / ".plan.json.partial"
    staging.mkdir()
    with pytest.raises(ap.AssemblyPlanError) as caught:
        ap.open_plan(plan.path)
    assert caught.value.code is AssemblyPlanErrorCode.PLAN_DIR_INCONSISTENT
    assert copy.read_bytes() == b"{}" and staging.is_dir()
    staging.rmdir()
    unrelated = tmp_path / "unrelated"
    unrelated.write_bytes(b"kept")
    staging.hardlink_to(unrelated)
    with pytest.raises(ap.AssemblyPlanError) as caught:
        ap.open_plan(plan.path)
    assert caught.value.code is AssemblyPlanErrorCode.PLAN_DIR_INCONSISTENT
    assert staging.samefile(unrelated) and unrelated.read_bytes() == b"kept" and copy.read_bytes() == b"{}"
    staging.unlink()
    enter = PlanLock.__enter__

    def another_writer(lock):
        monkeypatch.setattr(PlanLock, "__enter__", enter)
        plan.edit([{"op": "pin", "item_id": "mnt-1", "pinned": True}])
        return enter(lock)

    monkeypatch.setattr(PlanLock, "__enter__", another_writer)
    opened = ap.open_plan(plan.path)
    assert opened.head.revision == 2 and opened.recovered_revision is None
    assert copy.read_bytes() == revision_bytes(opened.head)


def test_repair_checks_the_journal_parent_and_copies_verified_bytes(tmp_path):
    plan = derive(tmp_path)
    plan.edit([{"op": "pin", "item_id": "mnt-1", "pinned": True}])
    journal = plan.path / "history.jsonl"
    history = journal.read_bytes()
    first, last = map(json.loads, history.splitlines())
    last["base_digest"] = "a" * 64
    journal.write_text(json.dumps(first) + "\n" + json.dumps(last) + "\n")
    copy = plan.path / "plan.json"
    copy.unlink()
    with pytest.raises(ap.AssemblyPlanError) as caught:
        ap.open_plan(plan.path)
    assert caught.value.code is AssemblyPlanErrorCode.PLAN_DIR_INCONSISTENT
    assert not copy.exists()
    journal.write_bytes(history)
    head = plan.directory.revision_file(2)
    head.write_bytes(head.read_bytes() + b"\n")
    assert ap.open_plan(plan.path).verify() == []
    assert copy.read_bytes() == head.read_bytes()


@pytest.mark.parametrize("failure", ["ok", "status"])
def test_recovery_rejects_a_journal_result_that_disagrees_with_the_write(tmp_path, failure):
    plan = derive(tmp_path)
    copy = plan.path / "plan.json"
    journal = plan.path / "history.jsonl"
    entry = json.loads(journal.read_bytes())
    if failure == "ok":
        entry["result"]["ok"] = False
    else:
        entry["result"]["status"]["purchase"]["selected_lines"] += 1
    journal.write_bytes(json.dumps(entry).encode() + b"\n")
    copy.unlink()
    with pytest.raises(ap.AssemblyPlanError) as caught:
        ap.open_plan(plan.path)
    assert caught.value.code is AssemblyPlanErrorCode.PLAN_DIR_INCONSISTENT
    assert any("inconsistent result" in problem for problem in caught.value.problems)
    assert not copy.exists()


def test_recovery_needs_a_contiguous_journal_of_actual_writes(tmp_path):
    plan = derive(tmp_path)
    for pinned in (True, False):
        plan.edit([{"op": "pin", "item_id": "mnt-1", "pinned": pinned}])
    root = plan.path
    journal = root / "history.jsonl"
    first, second, third = map(json.loads, journal.read_bytes().splitlines())
    copy = root / "plan.json"
    previous = (root / "revisions" / "r0002.json").read_bytes()
    copy.write_bytes(previous)

    def write(*lines):
        journal.write_bytes(b"".join(json.dumps(dict(line, seq=i)).encode() + b"\n" for i, line in enumerate(lines, 1)))

    for entries in ((second, third), (first, third), (second, first, third), (first, second, second, third),
                    (first, dict(second, kind=first["kind"]), third)):
        write(*entries)
        with pytest.raises(ap.AssemblyPlanError) as caught:
            ap.open_plan(root)
        assert caught.value.code is AssemblyPlanErrorCode.PLAN_DIR_INCONSISTENT
        assert copy.read_bytes() == previous
    # A replay reports an existing revision and advances only the line number.
    write(first, second, dict(second, result=dict(second["result"], replayed=True)), third)
    assert ap.open_plan(root).recovered_revision == 3
    assert copy.read_bytes() == (root / "revisions" / "r0003.json").read_bytes()


@pytest.mark.parametrize("failure", ["write_bytes", "replace"])
def test_failed_head_replace_releases_the_lock_and_its_staging_file(tmp_path, monkeypatch, failure):
    plan = derive(tmp_path)
    copy = plan.path / "plan.json"
    copy.write_bytes(b"{}")
    temporary = plan.path / ".plan.json.partial"
    original = getattr(type(copy), failure)

    def refuse(path, value):
        if path == temporary:
            assert (plan.path / "plan.lock").exists()
            if failure == "write_bytes":
                original(path, value[:10])
                raise OSError("interrupted write")
            assert value == copy
            raise PermissionError("read-only destination")
        return original(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(type(copy), failure, refuse)
        with pytest.raises(ap.AssemblyPlanError) as caught:
            ap.open_plan(plan.path)
    assert "revisions/r0001.json" in caught.value.details["recovery"]
    assert copy.read_bytes() == b"{}" and not (plan.path / "plan.lock").exists()
    assert not temporary.exists()
    assert ap.open_plan(plan.path).recovered_revision == 1


def test_recovery_rechecks_the_journal_after_taking_the_lock(tmp_path, monkeypatch):
    from os_optics.assembly_plan.directory import PlanLock

    plan = derive(tmp_path)
    copy = plan.path / "plan.json"
    copy.unlink()
    enter = PlanLock.__enter__

    def break_history(lock):
        directory = enter(lock)
        (directory.path / "history.jsonl").write_bytes(b"{")
        return directory

    monkeypatch.setattr(PlanLock, "__enter__", break_history)
    with pytest.raises(ap.AssemblyPlanError) as caught:
        ap.open_plan(plan.path)
    assert caught.value.code is AssemblyPlanErrorCode.PLAN_DIR_INCONSISTENT
    assert not copy.exists() and not (plan.path / "plan.lock").exists()


def test_an_interrupted_write_leaves_a_revision_file_that_is_ignored_and_overwritten(tmp_path):
    plan = derive(tmp_path)
    root = tmp_path / "plan"
    (root / "revisions" / "r0002.json").write_bytes(b"{partial")
    assert plan.verify() == [] and PlanDirectory.at(root).stray_revisions() == [2]
    result = plan.edit([{"op": "pin", "item_id": "mnt-1", "pinned": True}])
    assert result.revision.revision == 2 and plan.verify() == []


def test_a_held_lock_refuses_a_second_writer_and_writes_nothing(tmp_path):
    plan = derive(tmp_path)
    (tmp_path / "plan" / "plan.lock").write_bytes(b"")
    with pytest.raises(ap.AssemblyPlanError) as caught:
        plan.edit([{"op": "pin", "item_id": "mnt-1", "pinned": True}])
    assert caught.value.code is AssemblyPlanErrorCode.PLAN_DIR_LOCKED and "plan.lock" in caught.value.details["recovery"]
    assert plan.head.revision == 1


def test_user_documents_are_copied_so_the_plan_reopens_with_its_own_copies(tmp_path):
    plan = derive(tmp_path, mechanical=USER_MECHANICAL)
    head = plan.head
    users = [b for b in head.bindings.mechanical if b.publisher.value == "USER"]
    assert len(users) == 1
    assert (tmp_path / "plan" / "mechanical" / f"{users[0].sha256}.json").is_file()
    reopened = ap.open_plan(tmp_path / "plan", catalog=catalog(), mechanical=MECHANICAL)  # the OPENSCI file only
    sources = reopened.sources(head, MECHANICAL)
    assert [d.publisher for d in sources.documents] == ["OPENSCI", "USER"]
    assert reopened.check().status.state is not None


def test_a_plan_without_its_mechanical_catalog_names_the_recovery(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENSCI_CATALOG_DIR", str(tmp_path / "empty-store"))
    monkeypatch.delenv("OS_OPTICS_MECHANICAL_CATALOG", raising=False)
    derive(tmp_path)
    plan = ap.open_plan(tmp_path / "plan", catalog=catalog())
    with pytest.raises(ap.AssemblyPlanError) as caught:
        plan.check()
    assert caught.value.code is AssemblyPlanErrorCode.MECHANICAL_CATALOG_NOT_AVAILABLE
    assert "catalog sync" in caught.value.message
