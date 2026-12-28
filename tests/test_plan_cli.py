"""``os-optics assembly plan ...``: the exit-code table, the summaries and the refusals (in process)."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stderr, redirect_stdout

import derive_helpers as h
import pytest
from plan_helpers import BOARD_150, MECHANICAL, ROTATION_MOUNT, USER_MECHANICAL, catalog

from os_optics.cli import main
from os_optics.client.shell_words import command_path


def run(*argv: str, mechanical=MECHANICAL) -> tuple[int, dict | None, str]:
    extra = [arg for path in mechanical for arg in ("--mechanical", path)] if mechanical else []
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main([*argv, *extra])
    text = out.getvalue()
    try:
        doc = json.loads(text) if text.strip() else None
    except ValueError:
        doc = None
    return code, doc, err.getvalue()


@pytest.fixture
def project_file(tmp_path):
    path = tmp_path / "project.json"
    path.write_text(json.dumps(h.with_hwp(h.project("focus", catalog()))))
    return path


def test_derive_show_check_history_and_bom(tmp_path, project_file):
    plan = tmp_path / "plan"
    code, doc, _ = run("assembly", "plan", "derive", str(project_file), "--out", str(plan))
    assert code == 0 and doc["revision"] == 1 and doc["status"] == "READY_WITH_WARNINGS" and doc["next"]
    assert doc["drawable"] is True and "drawing_refusal" not in doc
    assert sum(command[:4] == ["os-optics", "assembly", "plan", "draw"] for command in doc["next_argv"]) == 1
    assert {f["code"] for f in doc["findings"]} >= {"DOF_NOT_DELIVERED"}
    code, doc, _ = run("assembly", "plan", "show", str(plan), "--items")
    assert code == 0 and {i["item_id"] for i in doc["items"]} >= {"opt-1", "opt-2", "mnt-1", "mnt-2", "brd-1"}
    lens = next(i for i in doc["items"] if i["item_id"] == "opt-1")
    assert lens["chain"] == ["mnt-1", "pst-1", "hld-1"] and lens["ranges"]
    code, doc, _ = run("assembly", "plan", "check", str(plan), "--out", str(tmp_path / "check.json"))
    assert code == 0 and json.loads((tmp_path / "check.json").read_text())["plan"]["revision"] == 1
    assert doc["drawable"] is json.loads((tmp_path / "check.json").read_text())["drawable"] is True
    code, doc, _ = run("assembly", "plan", "history", str(plan), mechanical=None)
    assert code == 0 and [line["kind"] for line in doc["lines"]] == ["DERIVE"]
    code, doc, _ = run("assembly", "plan", "bom", str(plan), "--purchase", "--out", str(tmp_path / "bom.json"),
                       "--report", str(tmp_path / "report.json"), mechanical=None)
    assert code == 0 and doc["next_command"].startswith("os-optics order quote")
    assert json.loads((tmp_path / "bom.json").read_text())["schema_version"] == "2"
    code, doc, _ = run("assembly", "plan", "bom", str(plan), "--design", mechanical=None)
    assert code == 0 and doc["schema"] == "os-optics.design_bom"


def test_edit_exit_codes_follow_the_plan_state(tmp_path, project_file):
    plan = tmp_path / "plan"
    run("assembly", "plan", "derive", str(project_file), "--out", str(plan))
    op = json.dumps({"op": "set_hardware", "item_id": "mnt-2", "opensci_sku": ROTATION_MOUNT})
    code, doc, _ = run("assembly", "plan", "edit", str(plan), "--op", op, "--op-id", "rotate")
    assert code == 1 and doc["status"] == "HAS_ERRORS" and doc["revision"] == 2 and doc["op_id"] == "rotate"
    assert any(f["code"] == "PART_INTERFERENCE" for f in doc["findings"])
    code, doc, _ = run("assembly", "plan", "edit", str(plan), "--op", op, "--op-id", "rotate")
    assert code == 1 and doc["replayed"] is True and doc["revision"] == 2
    code, doc, _ = run("assembly", "plan", "edit", str(plan), "--op", json.dumps({"op": "pin", "item_id": "nope-1", "pinned": True}))
    assert code == 65 and doc["error"]["code"] == "PLAN_OP_INVALID" and doc["error"]["details"]["op_code"] == "ITEM_UNKNOWN"
    code, doc, _ = run("assembly", "plan", "edit", str(plan), "--op", json.dumps({"op": "pin", "item_id": "mnt-1", "pinned": True}),
                       "--expect-base", "0" * 64)
    assert code == 65 and doc["error"]["code"] == "BASE_CHANGED"
    code, _, err = run("assembly", "plan", "edit", str(plan))
    assert code == 64 and "--ops" in err


def test_draw_refuses_a_failed_layout_unless_diagnostic(tmp_path, project_file):
    plan = tmp_path / "plan"
    run("assembly", "plan", "derive", str(project_file), "--out", str(plan))
    code, doc, _ = run("assembly", "plan", "draw", str(plan), "--out", str(tmp_path / "ok"))
    assert code == 0 and doc["delivery_ready"] is True and doc["schema_version"] == "4.3"
    run("assembly", "plan", "edit", str(plan), "--op", json.dumps({"op": "set_hardware", "item_id": "mnt-2", "opensci_sku": ROTATION_MOUNT}))
    code, doc, _ = run("assembly", "plan", "draw", str(plan), "--out", str(tmp_path / "refused"))
    assert code == 65 and doc["error"]["code"] == "DRAWING_REFUSED_VALIDATION_FAILED"
    _, current, _ = run("assembly", "plan", "check", str(plan), "--json")
    assert current["drawable"] is False and current["drawing_refusal"] == doc["error"]["code"]
    assert current["diagnostic_available"] is True
    _, original, _ = run("assembly", "plan", "check", str(plan), "--revision", "1")
    assert original["drawable"] is True
    code, doc, _ = run("assembly", "plan", "draw", str(plan), "--out", str(tmp_path / "diag"), "--diagnostic")
    assert code == 2 and doc["delivery_ready"] is False


def test_refusals_and_inconsistent_directories(tmp_path, project_file):
    plan = tmp_path / "plan"
    run("assembly", "plan", "derive", str(project_file), "--out", str(plan))
    code, doc, _ = run("assembly", "plan", "derive", str(project_file), "--out", str(plan))
    assert code == 65 and doc["error"]["code"] == "PLAN_DIR_NOT_EMPTY"
    code, doc, _ = run("assembly", "plan", "derive", str(project_file), "--out", str(tmp_path / "other"),
                       mechanical=[str(tmp_path / "missing.json")])
    assert code == 64 and doc["error"]["details"]["mechanical_code"] == "MECHANICAL_FILE_UNREADABLE"
    (plan / "revisions" / "r0001.json").write_text("{}")
    code, doc, _ = run("assembly", "plan", "show", str(plan))
    assert code == 66 and doc["error"]["code"] == "PLAN_DIR_INCONSISTENT"
    code, _, _ = run("assembly", "plan", "show", str(tmp_path / "nowhere"))
    assert code == 66


def test_show_recovers_a_write_interrupted_after_the_journal(tmp_path, project_file, monkeypatch):
    from os_optics.assembly_plan import directory

    plan = tmp_path / "plan"
    run("assembly", "plan", "derive", str(project_file), "--out", str(plan))
    copy = plan / "plan.json"
    old = copy.read_bytes()
    replace = directory._replace

    def interrupt(path, data):
        if path == copy:
            raise PermissionError("head copy unavailable")
        replace(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(directory, "_replace", interrupt)
        op = json.dumps({"op": "pin", "item_id": "mnt-1", "pinned": True})
        assert run("assembly", "plan", "edit", str(plan), "--op", op)[0] != 0
        code, doc, _ = run("assembly", "plan", "show", str(plan))
        assert code == 66 and doc["error"]["code"] == "PLAN_DIR_INCONSISTENT"
        assert "revisions/r0002.json" in doc["error"]["details"]["recovery"]
        assert copy.read_bytes() == old and not (plan / "plan.lock").exists()
    code, doc, err = run("assembly", "plan", "show", str(plan), "--json")
    assert code == 0 and doc["revision"] == 2 and "restored plan.json" in err
    assert copy.read_bytes() == (plan / "revisions" / "r0002.json").read_bytes()
    assert "restored" not in run("assembly", "plan", "show", str(plan))[2]


def test_view_opens_a_real_plan_and_reports_a_missing_copy(tmp_path, project_file):
    plan = tmp_path / "plan"
    assert run("assembly", "plan", "derive", str(project_file), "--out", str(plan))[0] == 0
    for name in ("healthy", "missing"):
        if name == "missing":
            (plan / "plan.json").unlink()
        html = tmp_path / f"{name}.html"
        code, doc, err = run("view", str(plan), "--write-html", str(html))
        assert code == 0 and html.is_file(), (doc, err)
        assert ("restored plan.json" in err) == (name == "missing")
        assert (plan / "plan.json").read_bytes() == (plan / "revisions" / "r0001.json").read_bytes()


def test_rederive_reports_repair_even_when_the_output_is_refused(tmp_path, project_file):
    source = tmp_path / "source"
    run("assembly", "plan", "derive", str(project_file), "--out", str(source))
    out = tmp_path / "out"
    for expected in (0, 65):
        (source / "plan.json").unlink()
        code, _, err = run("assembly", "plan", "derive", str(project_file), "--from", str(source), "--out", str(out))
        assert code == expected
        assert "restored plan.json" in err and "revision 1" in err
        assert (source / "plan.json").read_bytes() == (source / "revisions" / "r0001.json").read_bytes()


def test_user_hardware_appears_in_preview_and_drawing(tmp_path, project_file):
    plan = tmp_path / "plan"
    run("assembly", "plan", "derive", str(project_file), "--out", str(plan), mechanical=USER_MECHANICAL)
    op = json.dumps({"op": "set_hardware", "item_id": "pst-1", "opensci_sku": "USER-MECH-TEST-POST-D12P7-L60"})
    code, doc, _ = run("assembly", "plan", "edit", str(plan), "--op", op, mechanical=USER_MECHANICAL)
    assert code == 0 and all(f["code"] != "LAYOUT_NOT_EVALUATED" for f in doc["findings"])
    _, checked, _ = run("assembly", "plan", "check", str(plan), mechanical=USER_MECHANICAL)
    assert checked["drawable"]
    code, doc, _ = run("assembly", "plan", "preview", str(plan), "--out", str(tmp_path / "p.zip"), mechanical=USER_MECHANICAL)
    assert code == 0 and (tmp_path / "p.zip").exists()
    directory = tmp_path / "draw"
    code, doc, _ = run("assembly", "plan", "draw", str(plan), "--out", str(directory), mechanical=USER_MECHANICAL)
    assert code == 0 and doc["delivery_ready"]
    rows = json.loads((directory / "drawing_result.json").read_text())["parts_legend"]["rows"]
    assert any(r["opensci_sku"] == "USER-MECH-TEST-POST-D12P7-L60" and r["supply"] == "CUSTOMER_OWNED" for r in rows)


def test_plan_fixation_finding_on_diagnostic_sheet(tmp_path, project_file):
    plan, directory = tmp_path / "plan", tmp_path / "draw"
    run("assembly", "plan", "derive", str(project_file), "--out", str(plan))
    op = json.dumps({"op": "set_fixation", "item_id": "hld-1", "hole": [0, 0], "base_yaw_deg": 0})
    run("assembly", "plan", "edit", str(plan), "--op", op)
    _, checked, _ = run("assembly", "plan", "check", str(plan))
    assert checked["drawing_refusal"] == "PLAN_HAS_FINDINGS" and checked["diagnostic_available"]
    code, doc, _ = run("assembly", "plan", "draw", str(plan), "--out", str(directory), "--diagnostic")
    assert code == 2 and not doc["delivery_ready"]
    findings = json.loads((directory / "drawing_result.json").read_text())["validation"]["plan_findings"]
    assert any("hld-1" in row["item_ids"] and row["code"] == "FIXATION_HOLE_INVALID" for row in findings)
    assert "FIXATION_HOLE_INVALID" in (directory / "assembly_drawing.svg").read_text()
    assert json.loads((directory / "assembly-detail.json").read_text())["plan_findings"] == findings


@pytest.mark.parametrize("kind", ["assembly-plan", "assembly-plan-ops", "design-bom", "purchase-bom", "bom-review",
                                  "public-mechanical-catalog"])
def test_schema_kinds(kind):
    code, doc, _ = run("schema", kind, mechanical=None)
    assert code == 0 and doc["type"] == "object"


def test_assembly_draw_of_a_plan_package_takes_its_design_bom(tmp_path, project_file):
    plan = tmp_path / "plan"
    run("assembly", "plan", "derive", str(project_file), "--out", str(plan))
    run("assembly", "plan", "draw", str(plan), "--out", str(tmp_path / "first"))
    run("assembly", "plan", "bom", str(plan), "--design", "--out", str(tmp_path / "design.json"), mechanical=None)
    package, detail = str(tmp_path / "first" / "preview.zip"), str(tmp_path / "first" / "assembly-detail.json")
    code, doc, _ = run("assembly", "draw", package, "--detail", detail, "--out", str(tmp_path / "again"), mechanical=None)
    assert code == 65 and doc["status"] == "ERROR"  # a local plan's package needs its design BOM
    code, doc, _ = run("assembly", "draw", package, "--detail", detail, "--out", str(tmp_path / "again"),
                       "--design-bom", str(tmp_path / "design.json"), mechanical=None)
    assert code == 0 and doc["delivery_ready"] is True
    assert (tmp_path / "again" / "assembly_drawing.svg").read_bytes() == (tmp_path / "first" / "assembly_drawing.svg").read_bytes()


def test_a_thread_the_designations_cannot_carry_is_a_usage_error_not_a_crash(tmp_path, project_file):
    code, doc, err = run("assembly", "plan", "derive", str(project_file), "--out", str(tmp_path / "plan"), "--customer-table", "600",
                         "300", "--table-thread", "1_4-20")
    assert code == 64 and "--table-thread" in err
    assert doc["error"]["code"] == "PROJECT_REJECTED" and doc["error"]["details"]["location"] == "customer_table.thread"
    assert not (tmp_path / "plan").exists()
    run("assembly", "plan", "derive", str(project_file), "--out", str(tmp_path / "plan"))
    table = {"size_x_mm": 600.0, "size_y_mm": 300.0, "pitch_mm": 25.4, "edge_offset_mm": 12.7, "thread": "1_4-20"}
    code, doc, _ = run("assembly", "plan", "edit", str(tmp_path / "plan"), "--op",
                       json.dumps({"op": "set_board", "customer_table": table}))
    assert code == 65 and doc["error"]["code"] == "PLAN_OP_INVALID" and doc["error"]["details"]["op_code"] == "OP_MALFORMED"


def test_imperial_table_derive_and_board_edit_keep_the_input_and_serialize_the_mate(tmp_path, project_file):
    plan = str(tmp_path / "plan")
    code, revision, _ = run("assembly", "plan", "derive", str(project_file), "--out", plan, "--customer-table", "600", "450",
                            "--table-pitch-mm", "25.4", "--table-thread", "1/4-20", "--table-thickness-mm", "31.75", "--json")
    assert code == 1  # a plan is written, the fixture's M6 holder is incompatible
    table = revision["derive_options"]["customer_table"]
    assert table["thread"] == "1/4-20" and table["thickness_mm"] == 31.75
    assert any(link["interface"]["designation"] == "1-4-20-GRID25.4" for link in revision["links"])
    op = {"op": "set_board", "customer_table": {**table, "thickness_mm": 18.25}}
    code, _, _ = run("assembly", "plan", "edit", plan, "--op", json.dumps(op))
    assert code == 1
    _, edited, _ = run("assembly", "plan", "show", plan, "--json")
    assert edited["derive_options"]["customer_table"] == op["customer_table"]
    assert any(link["interface"]["designation"] == "1-4-20-GRID25.4" for link in edited["links"])


def test_table_thickness_requires_a_table_and_a_positive_length(tmp_path, project_file):
    plan = tmp_path / "plan"
    derive = ("assembly", "plan", "derive", str(project_file), "--out", str(plan))
    code, _, err = run(*derive, "--table-thickness-mm", "31.75")
    assert code == 64 and "--customer-table" in err
    for thickness in ("0", "31999.95165", "1e308"):
        code, doc, _ = run(*derive, "--customer-table", "600", "450", "--table-thickness-mm", thickness)
        assert code == 65 and doc["error"]["details"]["location"] == "customer_table.thickness_mm"
        assert not plan.exists()


# ------------------------------------------------------------------------------------------------ nothing to dimension

LEN_DIR = h.ROOT / "fixtures" / "len"


def _command(argv: list[str], **places: str) -> list[str]:
    """A printed ``next_argv`` command as argv for ``main`` (without ``os-optics``); ``places``: placeholder -> value."""

    assert argv[0] == "os-optics"
    return [places.get(arg, arg) for arg in argv[1:]]


def _inputs(mechanical=MECHANICAL, catalog_file: str | None = None) -> list[str]:
    out = [word for path in mechanical for word in ("--mechanical", command_path(path))]
    return out + (["--catalog", command_path(catalog_file)] if catalog_file else [])


def _board_rectangle(revision: dict, mechanical: str) -> tuple[float, float, float, float]:
    board = next(i for i in revision["items"] if i["role"] == "BREADBOARD")
    document = json.loads(open(mechanical, encoding="utf-8").read())
    size = next(i for i in document["identities"] if i.get("opensci_sku") == board["identity"]["opensci_sku"])
    x, y, _ = board["placement"]["pose_in_lab"]["position_mm"]
    return x, y, x + size["size_x_mm"], y + size["size_y_mm"]


def test_draw_of_an_in_bounds_customer_owned_plan_says_there_is_nothing_to_dimension(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # preview.zip: an output name written in the current directory
    project = tmp_path / "focus.json"
    project.write_text(json.dumps(h.project("focus", catalog()).payload()))
    plan = (tmp_path / "plan").as_posix()
    code, doc, _ = run("assembly", "plan", "derive", str(project), "--out", plan, "--customer-owned", "L1")
    assert code == 0 and doc["status"] == "READY" and doc["board"] == BOARD_150, doc
    assert not any(f["code"].startswith("PLACEMENT_") for f in doc["findings"]), doc
    assert doc["drawable"] is False and doc["remedy"] == "SET_SUPPLY_OPENSCI"
    assert not any(cmd[:4] == ["os-optics", "assembly", "plan", "draw"] for cmd in doc["next_argv"])
    assert not any("DRAWING_DIR" in line for lines in [doc["next"], *doc["next_commands"].values()] for line in lines)
    code, revision, _ = run("assembly", "plan", "show", plan, "--json")
    assert code == 0
    x0, y0, x1, y1 = _board_rectangle(revision, MECHANICAL[0])
    placed = {i["design_instance_id"]: i["placement"]["pose_in_lab"]["position_mm"]
              for i in revision["items"] if i.get("design_instance_id") is not None}
    assert set(placed) == {"SRC", "L1"}
    x, y, z = placed["L1"]
    assert x == (x0 + x1) / 2 and y == (y0 + y1) / 2 and z > 0
    assert placed["SRC"] == [x - 200, y, z] and placed["SRC"][0] < x0
    code, doc, _ = run("assembly", "plan", "check", plan)
    assert code == 0 and doc["status"] == "READY" and doc["findings"] == []  # no ERROR / UNKNOWN / WARNING
    assert doc["drawable"] is False and doc["drawing_refusal"] == "DRAWING_NOTHING_TO_DIMENSION"
    assert doc["drawing_reason"] == "NO_MOUNTED_PART" and doc["remedy"] == "SET_SUPPLY_OPENSCI"
    code, doc, _ = run("assembly", "plan", "preview", plan, "--out", str(tmp_path / "preview.zip"))
    assert code == 0 and doc["parts"] == 1
    for extra in ((), ("--diagnostic",)):
        code, doc, _ = run("assembly", "plan", "draw", plan, "--out", str(tmp_path / "drawing"), *extra)
        assert code == 65 and doc["status"] == "ERROR"
        assert doc["error"]["code"] == "DRAWING_NOTHING_TO_DIMENSION" and doc["error"]["code"] != "PLAN_HAS_FINDINGS"
        assert doc["error"]["details"]["mountable"] == [
            {"item_id": "opt-1", "ops": [{"op": "set_supply", "item_id": "opt-1", "supply": "OPENSCI"}]}]
        assert not (tmp_path / "drawing").exists()
    p, inputs = command_path(plan), _inputs()
    ops = [{"op": "set_supply", "item_id": "opt-1", "supply": "OPENSCI"},
           {"op": "set_mounting", "item_id": "opt-1", "mounting": "CHAIN"}]
    assert not any(k.startswith("next") for k in doc)
    details = doc["error"]["details"]
    assert details["next_argv"] == [
        ["os-optics", "assembly", "plan", "edit", p, *inputs, "--expect-base", revision["content_digest"], "--require-check",
         *[word for op in ops for word in ("--op", json.dumps(op))]],
        ["os-optics", "assembly", "plan", "draw", p, "--out", "DRAWING_DIR", *inputs],
        ["os-optics", "assembly", "plan", "preview", p, "--out", "preview.zip", *inputs],
        ["os-optics", "view", p, *inputs],
        ["os-optics", "assembly", "plan", "bom", p, "--design", *inputs]]
    assert len(details["next"]) == 5 and "next_note" not in details
    places = {"DRAWING_DIR": str(tmp_path / "remedy-drawing")}
    edit, draw, preview, view, bom = (_command(argv, **places) for argv in details["next_argv"])
    code, doc, _ = run(*edit, mechanical=None)
    assert code == 0 and doc["revision"] == 2 and doc["status"] == "READY" and doc["findings"] == [], doc
    code, items, _ = run("assembly", "plan", "show", plan, "--items")
    lens = next(i for i in items["items"] if i["item_id"] == "opt-1")
    assert lens["mounting"] == "CHAIN" and lens["supply"] == "OPENSCI" and len(lens["chain"]) == 3
    assert items["board"] == BOARD_150  # the edit keeps the board the derive chose
    code, checked, _ = run("assembly", "plan", "check", plan)
    assert code == 0 and checked["recorded_status"] == checked["status"] == "READY" and checked["findings"] == []
    code, doc, _ = run(*draw, mechanical=None)
    assert code == 0 and doc["drawing_status"] == "DETAILED_ASSEMBLY_DRAWING" and doc["delivery_ready"], doc
    assert (tmp_path / "remedy-drawing" / "assembly_drawing.svg").is_file()
    code, doc, _ = run(*preview, mechanical=None)
    assert code == 0 and doc["parts"] > 1 and (tmp_path / "preview.zip").is_file()
    code, doc, _ = run(*bom, mechanical=None)
    assert code == 0 and doc["schema"] == "os-optics.design_bom"
    # the viewer opens a browser: its command is checked by writing its page instead
    code, _, err = run(*view, "--write-html", str(tmp_path / "view.html"), mechanical=None)
    assert code == 0, err


def test_draw_of_an_imported_prescription_plan_says_there_is_nothing_to_dimension(tmp_path, monkeypatch):
    from os_optics.local import load_public_catalog
    from os_optics.prescription import read_prescription_project

    catalog_file = str(LEN_DIR / "catalog.json")
    optical = load_public_catalog((LEN_DIR / "catalog.json").read_bytes())
    imported = read_prescription_project(LEN_DIR / "kingslake.len", catalog=optical)
    project = tmp_path / "kingslake.json"
    project.write_text(json.dumps(imported.payload()), encoding="utf-8")
    plan = (tmp_path / "plan").as_posix()
    code, doc, _ = run("assembly", "plan", "derive", str(project), "--out", plan, "--catalog", catalog_file)
    assert doc["drawable"] is False and doc["remedy"] == "REPLACE_WITH_CATALOG_OPTIC"
    assert not any(cmd[:4] == ["os-optics", "assembly", "plan", "draw"] for cmd in doc["next_argv"])
    assert code == 0 and doc["status"] == "READY" and doc["findings"] == [], doc
    code, doc, _ = run("assembly", "plan", "check", plan, "--catalog", catalog_file)
    assert doc["drawable"] is False and doc["remedy"] == "REPLACE_WITH_CATALOG_OPTIC"
    assert code == 0 and doc["status"] == "READY" and doc["findings"] == []
    code, doc, _ = run("assembly", "plan", "draw", plan, "--out", str(tmp_path / "drawing"), "--catalog", catalog_file)
    assert code == 65 and doc["error"]["code"] == "DRAWING_NOTHING_TO_DIMENSION", doc
    details = doc["error"]["details"]
    assert details["reason"] == "NO_MOUNTED_PART" and details["anchor_items_total"] == 7 and len(details["anchor_items"]) == 7
    assert all(a["supply"] == "CUSTOMER_OWNED" and a["supply_reason"] in ("CUSTOMER_LIGHT_SOURCE", "NOT_IN_CATALOG")
               for a in details["anchor_items"])
    assert details["mountable"] == []
    p, inputs = command_path(plan), _inputs(catalog_file=catalog_file)
    # no edit or derive: nothing OpenSci can mount; view reads the same --catalog file (#160)
    assert details["next_argv"] == [["os-optics", "assembly", "plan", "preview", p, "--out", "preview.zip", *inputs],
                                ["os-optics", "view", p, *inputs],
                                ["os-optics", "assembly", "plan", "bom", p, "--design", *inputs]]
    assert "next_note" not in details
    monkeypatch.chdir(tmp_path)
    for argv in details["next_argv"]:
        # (the viewer opens a browser: its command is checked by writing its page instead)
        extra = ["--write-html", str(tmp_path / "view.html")] if argv[1] == "view" else []
        code, out, err = run(*_command(argv), *extra, mechanical=None)
        assert code == 0, (argv, out, err)
    assert (tmp_path / "preview.zip").is_file() and (tmp_path / "view.html").is_file()


def test_derive_from_keeps_the_recorded_settings_unless_a_flag_changes_them(tmp_path, project_file):
    """#163: ``derive --from PLAN`` keeps the base revision's customer table, beam height, board-size limit, time limit and
    customer-owned optics; a flag changes one of them, and ``--no-inherit`` derives with only the flags given."""
    from os_optics import assembly_plan as ap

    base = tmp_path / "base"
    code, _, _ = run("assembly", "plan", "derive", str(project_file), "--out", str(base), "--customer-table", "600", "450",
                     "--table-pitch-mm", "25.4", "--table-edge-offset-mm", "12.7", "--table-thread", "1/4-20",
                     "--beam-height-mm", "90", "--time-limit", "30", "--customer-owned", "L1")
    assert code in (0, 1)
    recorded = ap.open_plan(base).head.derive_options

    def options(name: str, *flags: str) -> tuple[object, str]:
        out = tmp_path / name
        code, _, err = run("assembly", "plan", "derive", str(project_file), "--from", str(base), "--out", str(out), *flags)
        assert code in (0, 1), err
        return ap.open_plan(out).head.derive_options, err

    kept, err = options("kept")
    assert kept == recorded
    assert "kept the settings of" in err and "customer table" in err and "beam height" in err and "customer-owned" in err
    changed, _ = options("changed", "--beam-height-mm", "120", "--table-pitch-mm", "25")
    assert changed.beam_height_mm == 120.0 and changed.customer_table.pitch_mm == 25.0
    assert changed.customer_table.thread == recorded.customer_table.thread and changed.customer_owned == recorded.customer_owned
    assert changed.budget.time_limit_s == 30.0
    fresh, err = options("fresh", "--no-inherit")
    assert fresh.customer_table is None and fresh.beam_height_mm is None and fresh.customer_owned == ()
    assert fresh.budget.time_limit_s == 120.0 and "kept the settings" not in err
