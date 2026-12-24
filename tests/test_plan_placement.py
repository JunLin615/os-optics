"""Placement of design items against the board (os-optics #136): ``PLACEMENT_BELOW_BOARD`` (ERROR),
``PLACEMENT_OUTSIDE_BOARD`` and ``PLACEMENT_ABOVE_HEIGHT_RANGE`` (WARNING), the levers their messages name, and the
anchor-only board sized for the non-source origins. Imported prescriptions (Keck, kingslake) go through
``read_prescription_project``; plans through ``derive_plan`` / ``open_plan`` / ``check_plan``, the CLI and the JSON API."""

from __future__ import annotations

import io
import json
import math
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import derive_helpers as h
import pytest
from mechanical_fixture import fixture_path
from plan_helpers import BOARD_150, BOARD_300, MECHANICAL

from os_optics import assembly_plan as ap
from os_optics.assembly_plan.contract import FindingCheckV1, FindingSourceV1, PlanFindingCodeV1
from os_optics.assembly_plan.findings import FINDING_RULES, finding_problems, make_finding
from os_optics.cli import main
from os_optics.local import json_api, load_public_catalog, update_project
from os_optics.local.project_ops import PROJECT_OPS
from os_optics.prescription import read_prescription_project

FIXTURES = Path(__file__).resolve().parent / "fixtures"
KECK = (FIXTURES / "zmx" / "Keck_f13.zmx", FIXTURES / "zmx" / "microscope-glasses.json")
KINGSLAKE = (FIXTURES / "len" / "kingslake.len", FIXTURES / "len" / "catalog.json")
BELOW, OUTSIDE, ABOVE = "PLACEMENT_BELOW_BOARD", "PLACEMENT_OUTSIDE_BOARD", "PLACEMENT_ABOVE_HEIGHT_RANGE"
PLACEMENT = {BELOW, OUTSIDE, ABOVE}
#: The fields of a revision that are not its decisions (or that name the call).
_NOT_DECISIONS = ("plan_id", "derive_options", "content_digest", "findings", "status", "checked_with")


# ------------------------------------------------------------------------------------------------ helpers


def run(*argv: str, mechanical=MECHANICAL) -> tuple[int, dict | None, str]:
    extra = [arg for path in mechanical for arg in ("--mechanical", path)] if mechanical else []
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main([*argv, *extra])
    try:
        doc = json.loads(out.getvalue()) if out.getvalue().strip() else None
    except ValueError:
        doc = None
    return code, doc, err.getvalue()


def imported(path: Path, catalog: Path):
    return read_prescription_project(path, catalog=load_public_catalog(catalog))


@pytest.fixture(scope="module")
def projects(tmp_path_factory):
    """The Keck and kingslake imports saved as native Project files."""

    root = tmp_path_factory.mktemp("imported")
    out = {}
    for name, (source, catalog) in (("keck", KECK), ("kingslake", KINGSLAKE)):
        path = root / f"{name}.project.json"
        path.write_text(json.dumps(imported(source, catalog).payload()), encoding="utf-8")
        out[name] = path
    return out


def derive(project, out: Path, catalog: Path | None = None, *, plan_id: str | None = None, **options) -> ap.PlanResult:
    cat = load_public_catalog(catalog) if catalog is not None else h.optical_catalog()
    return ap.derive_plan(project, out_dir=out, mechanical=MECHANICAL, catalog=cat, options=options or None, plan_id=plan_id)


def placement(findings, code: str | None = None) -> list:
    """The placement findings (of one code) of a finding list (models or summary dicts)."""

    def code_of(f):
        return f["code"] if isinstance(f, dict) else f.code.value

    return [f for f in findings if code_of(f) in PLACEMENT and (code is None or code_of(f) == code)]


def by_item(findings) -> dict[str, object]:
    """``{design item id: finding}`` of placement findings naming (item, brd-1)."""

    out = {}
    for f in findings:
        items = f["item_ids"] if isinstance(f, dict) else f.item_ids
        assert "brd-1" in items and len(items) == 2
        out[next(i for i in items if i != "brd-1")] = f
    return out


def ids(findings) -> set[str]:
    return {f["finding_id"] if isinstance(f, dict) else f.finding_id for f in findings}


def board_sku(revision) -> str:
    return next(i for i in revision.items if i.item_id == revision.board_item_id).identity.opensci_sku


def stored_project(plan: Path) -> Path:
    (path,) = sorted((plan / "projects").glob("*.json"))
    return path


def write_ops(path: Path, ops: list) -> Path:
    path.write_text(json.dumps(ops), encoding="utf-8")
    return path


def item_ids(plan: Path, catalog) -> list[str]:
    head = ap.open_plan(plan, catalog=catalog, mechanical=MECHANICAL).head
    assert head.revision == 2
    return sorted(i.item_id for i in head.items)


def document(project) -> dict:
    return project.payload() if hasattr(project, "payload") else project


def on_board(revision, item) -> bool:
    board = next(i for i in revision.items if i.item_id == revision.board_item_id)
    size = board.identity.opensci_sku.rsplit("-", 2)[1].split("X")
    x, y, _ = (float(v) for v in item.placement.pose_in_lab.position_mm)
    return 0.0 <= x <= float(size[0]) and 0.0 <= y <= float(size[1])


# ------------------------------------------------------------------------------------------------ Keck: the imported case


def test_keck_import_derive_reports_below_and_above_but_centres_the_mirrors(tmp_path):
    result = derive(imported(*KECK), tmp_path / "plan", KECK[1])
    revision = result.revision
    assert revision.status.state.value == "HAS_ERRORS"
    below, outside, above = (by_item(placement(revision.findings, code)) for code in (BELOW, OUTSIDE, ABOVE))
    assert set(below) == {"cmp-1", "cmp-2"} and not outside and set(above) == {"cmp-3", "cmp-4"}
    assert all(on_board(revision, h.item(revision, instance=name)) for name in ("M1", "M2"))
    for f in below.values():
        assert f.severity.value == "ERROR" and f.check is FindingCheckV1.PLAN_LAYOUT and f.source is FindingSourceV1.CHECK
        assert f.details["below_by_mm"] == pytest.approx(5355.0) and f.details["changes"] == ["PROJECT_POSE"]
    assert above["cmp-3"].details["above_by_mm"] == pytest.approx(17225.0)
    assert above["cmp-4"].details["above_by_mm"] == pytest.approx(1830.015)
    for f in above.values():
        assert f.severity.value == "WARNING" and f.details["limit_mm"] == 400 and f.details["changes"] == ["PROJECT_POSE"]
    for f in placement(revision.findings):
        d = f.details
        assert d["board_item_id"] == "brd-1" and d["board_size_mm"] == [150, 150] and d["board_top_z_mm"] == 0
        assert d["beam_height_mm"] == 125 and d["frame_yaw_deg"] == 0 and len(d["optical_axis_lab"]) == 3
        assert len(f.message) <= 400 and "--max-board-size-mm" not in f.message
    assert board_sku(revision) == BOARD_150 and revision.frame.translation_mm == pytest.approx([75.0, 75.0, 125.0])
    reopened = ap.open_plan(tmp_path / "plan", catalog=load_public_catalog(KECK[1]), mechanical=MECHANICAL)
    assert reopened.head.content_digest == revision.content_digest  # the editable candidate is written


def test_keck_derive_reopen_and_check_agree(tmp_path):
    result = derive(imported(*KECK), tmp_path / "plan", KECK[1])

    def signature(findings):
        return sorted((f.finding_id, f.code.value, f.severity.value) for f in findings)

    plan = ap.open_plan(tmp_path / "plan", catalog=load_public_catalog(KECK[1]), mechanical=MECHANICAL)
    first, second = ap.check_plan(plan), ap.check_plan(plan)
    assert signature(result.revision.findings) == signature(plan.head.findings) == signature(first.findings) == signature(second.findings)
    assert result.revision.status.state == plan.head.status.state == first.status.state == second.status.state
    assert len(placement(first.findings)) == 4


# ------------------------------------------------------------------------------------------------ in-bounds and ordinary plans


def test_kingslake_import_in_bounds_has_no_placement_finding(tmp_path, projects):
    project = json.loads(projects["kingslake"].read_text(encoding="utf-8"))
    default = derive(project, tmp_path / "plan", KINGSLAKE[1], plan_id="ap-kingslake").revision
    assert default.status.state.value == "READY" and not placement(default.findings)
    assert default.status.counts.model_dump() == {"error": 0, "unknown": 0, "warning": 0, "info": 7}
    assert board_sku(default) == BOARD_150 and default.frame.translation_mm[2] == 125
    # the board choice of before (only the smallest board allowed) gives the same decisions
    limited = derive(project, tmp_path / "limited", KINGSLAKE[1], plan_id="ap-kingslake", max_board_size_mm=(150, 150)).revision
    a, b = default.payload(), limited.payload()
    assert {k: v for k, v in a.items() if k not in _NOT_DECISIONS} == {k: v for k, v in b.items() if k not in _NOT_DECISIONS}


def test_reference_plan_light_source_beside_board_has_no_placement_finding(tmp_path):
    revision = derive(h.project("focus"), tmp_path / "plan").revision
    source = next(i for i in revision.items if i.supply_reason is not None and i.supply_reason.value == "CUSTOMER_LIGHT_SOURCE")
    assert not on_board(revision, source)  # the source stands beside the board: exempt
    assert not placement(revision.findings)
    assert revision.status.state.value == "READY"
    assert all(f.severity.value == "INFO" for f in revision.findings)


# ------------------------------------------------------------------------------------------------ the levers


def test_lowered_design_is_below_board_and_beam_height_or_project_fix_clears_it(tmp_path, projects):
    cat = KINGSLAKE[1]
    base = load_public_catalog(cat)
    kingslake = json.loads(projects["kingslake"].read_text(encoding="utf-8"))
    names = [c["instance_id"] for c in kingslake["components"]]
    lowered = update_project(kingslake, [{"op": "transform", "selector": {"ids": names}, "translation_mm": [0, 0, -300]}]).project
    lowered_file = tmp_path / "lowered.project.json"
    lowered_file.write_text(json.dumps(document(lowered)), encoding="utf-8")
    plans = {}
    for name in ("beam", "pose"):
        plans[name] = tmp_path / f"plan-{name}"
        code, doc, _ = run("assembly", "plan", "derive", str(lowered_file), "--out", str(plans[name]), "--catalog", str(cat))
        assert code == 1 and doc["status"] == "HAS_ERRORS" and (plans[name] / "plan.json").exists()
    head = ap.open_plan(plans["beam"], catalog=base, mechanical=MECHANICAL).head
    below = by_item(placement(head.findings, BELOW))
    assert set(below) == {f"cmp-{n}" for n in range(1, 8)}  # every design item, the light sources too
    assert all(f.details["changes"] == ["BEAM_HEIGHT", "PROJECT_POSE"] for f in below.values())  # 125 + 180.2 <= 400
    items = sorted(i.item_id for i in head.items)
    # BEAM_HEIGHT: derive again with a higher --beam-height-mm
    code, doc, _ = run("assembly", "plan", "derive", str(lowered_file), "--from", str(plans["beam"]), "--beam-height-mm", "400",
                       "--catalog", str(cat))
    assert code == 0 and doc["status"] == "READY" and doc["revision"] == 2
    assert not placement(doc["findings"]) and item_ids(plans["beam"], base) == items
    # PROJECT_POSE: move the design back with `os-optics project update` (op transform), then derive again with --from
    ops = write_ops(tmp_path / "up.json", [{"op": "transform", "selector": {"ids": names}, "translation_mm": [0, 0, 300]}])
    lifted_file = tmp_path / "lifted.project.json"
    code, _, _ = run("project", "update", str(lowered_file), "--ops", str(ops), "--out", str(lifted_file), mechanical=None)
    assert code == 0
    code, doc, _ = run("assembly", "plan", "derive", str(lifted_file), "--from", str(plans["pose"]), "--catalog", str(cat))
    assert code == 0 and doc["status"] == "READY" and doc["revision"] == 2
    assert not placement(doc["findings"]) and item_ids(plans["pose"], base) == items


def test_raised_design_is_above_the_height_range_and_a_lower_beam_height_clears_it(tmp_path, projects):
    cat = KINGSLAKE[1]
    kingslake = json.loads(projects["kingslake"].read_text(encoding="utf-8"))
    names = [c["instance_id"] for c in kingslake["components"]]
    raised = update_project(kingslake, [{"op": "transform", "selector": {"ids": names}, "translation_mm": [0, 0, 300]}]).project
    raised_file = tmp_path / "raised.project.json"
    raised_file.write_text(json.dumps(document(raised)), encoding="utf-8")
    plan = tmp_path / "plan"
    code, doc, _ = run("assembly", "plan", "derive", str(raised_file), "--out", str(plan), "--catalog", str(cat))
    assert code == 0 and doc["status"] == "READY_WITH_WARNINGS"
    head = ap.open_plan(plan, catalog=load_public_catalog(cat), mechanical=MECHANICAL).head
    above = by_item(placement(head.findings, ABOVE))
    assert set(above) == {f"cmp-{n}" for n in range(1, 8)} and not placement(head.findings, BELOW)
    assert all(f.details["changes"] == ["BEAM_HEIGHT", "PROJECT_POSE"] and f.details["limit_mm"] == 400 for f in above.values())
    code, doc, _ = run("assembly", "plan", "derive", str(raised_file), "--from", str(plan), "--beam-height-mm", "80", "--catalog", str(cat))
    assert code == 0 and doc["status"] == "READY" and not placement(doc["findings"])
    assert not ids(above.values()) & ids(doc["findings"])


def test_customer_owned_items_off_board_are_a_warning(tmp_path, projects):
    cat = KINGSLAKE[1]
    kingslake = json.loads(projects["kingslake"].read_text(encoding="utf-8"))
    l4 = next(c for c in kingslake["components"] if c["instance_id"] == "L4")["nominal_pose"]["position_mm"]
    moved = update_project(kingslake, [{"op": "set_component_pose", "instance_id": "L4",
                                        "position_mm": [l4[0] + 1000.0, l4[1], l4[2]]}]).project
    moved_file = tmp_path / "moved.project.json"
    moved_file.write_text(json.dumps(document(moved)), encoding="utf-8")
    plan = tmp_path / "plan"
    code, doc, _ = run("assembly", "plan", "derive", str(moved_file), "--out", str(plan), "--catalog", str(cat))
    assert code == 0 and doc["status"] == "READY_WITH_WARNINGS"
    head = ap.open_plan(plan, catalog=load_public_catalog(cat), mechanical=MECHANICAL).head
    assert board_sku(head) == BOARD_150  # no allowed board holds the optics' 1000 mm span
    l4_item = next(i.item_id for i in head.items if i.design_instance_id == "L4")
    outside = by_item(placement(head.findings, OUTSIDE))
    assert l4_item in outside and outside[l4_item].severity.value == "WARNING"
    assert not placement(head.findings, BELOW)
    assert not {"cmp-1", "cmp-2"} & set(outside)  # the light sources are exempt
    # PROJECT_POSE: move it back (set_component_pose) and derive again with --from
    ops = write_ops(tmp_path / "back.json", [{"op": "set_component_pose", "instance_id": "L4", "position_mm": l4}])
    back_file = tmp_path / "back.project.json"
    code, _, _ = run("project", "update", str(moved_file), "--ops", str(ops), "--out", str(back_file), mechanical=None)
    assert code == 0
    code, doc, _ = run("assembly", "plan", "derive", str(back_file), "--from", str(plan), "--catalog", str(cat))
    assert code == 0 and doc["status"] == "READY" and not placement(doc["findings"])
    assert not ids(outside.values()) & ids(doc["findings"])


@pytest.mark.parametrize("code", [PlanFindingCodeV1.PLACEMENT_BELOW_BOARD, PlanFindingCodeV1.PLACEMENT_OUTSIDE_BOARD,
                                  PlanFindingCodeV1.PLACEMENT_ABOVE_HEIGHT_RANGE])
def test_placement_rules_follow_the_finding_rules(code):
    finding = make_finding(code, ("cmp-1", "brd-1"), check=FindingCheckV1.PLAN_LAYOUT, source=FindingSourceV1.CHECK,
                           details={"position_mm": [0.0, 0.0, -1.0]})
    assert finding_problems(finding) == [] and finding.item_ids == ("brd-1", "cmp-1")
    expected = "ERROR" if code is PlanFindingCodeV1.PLACEMENT_BELOW_BOARD else "WARNING"
    assert finding.severity.value == expected and len(FINDING_RULES[code].message) <= 400
    assert "--max-board-size-mm" not in FINDING_RULES[code].message
    with pytest.raises(ValueError):
        make_finding(code, ("cmp-1",), check=FindingCheckV1.PLAN_LAYOUT, source=FindingSourceV1.CHECK)
    with pytest.raises(ValueError):
        make_finding(code, ("cmp-1", "brd-1"), check=FindingCheckV1.PLAN_INTERFACES, source=FindingSourceV1.CHECK)


def test_recentring_an_anchor_only_plan_keeps_its_lens_centred(tmp_path):
    path = tmp_path / "anchor"
    revision = derive(h.project("focus"), path, customer_owned=("L1",)).revision
    plan = ap.open_plan(path, catalog=h.optical_catalog(), mechanical=MECHANICAL)
    for sku, x in [(BOARD_150, 75), (BOARD_300, 150)]:
        op = {"op": "set_board", "opensci_sku": sku, "recentre": True}
        changed = plan.edit([op]).revision
        assert changed.plan_id == revision.plan_id and not placement(changed.findings)
        assert h.item(changed, instance="L1").placement.pose_in_lab.position_mm == pytest.approx([x, 75, 125])
        assert h.item(changed, instance="SRC").placement.pose_in_lab.position_mm == pytest.approx([x - 200, 75, 125])


@pytest.mark.parametrize(("owned", "gap", "source_x"), [(("L1",), 90, -120), (("HWP",), 100, -20)])
def test_recentring_without_resolved_hardware_includes_the_chain_optic(tmp_path, owned, gap, source_x):
    path = tmp_path / "unresolved"
    project = h.with_hwp(h.project("focus"), gap_mm=gap)
    project = update_project(project, [{"op": "set_component_pose", "instance_id": "SRC", "position_mm": [source_x, 0, 0]}]).project
    first = derive(project, path, customer_owned=owned, beam_height_mm=25).revision
    assert board_sku(first) == BOARD_150 and any(f.code.value == "HEIGHT_NOT_REACHABLE" for f in first.findings)
    plan = ap.open_plan(path, catalog=h.optical_catalog(), mechanical=MECHANICAL)
    for board, centre in [(BOARD_150, 75), (BOARD_300, 150)]:
        changed = plan.edit([{"op": "set_board", "opensci_sku": board, "recentre": True}]).revision
        assert not placement(changed.findings, OUTSIDE)
        assert h.item(changed, instance="HWP").placement.pose_in_lab.position_mm[0] == pytest.approx(centre - gap / 2)
        assert h.item(changed, instance="L1").placement.pose_in_lab.position_mm[0] == pytest.approx(centre + gap / 2)


def test_outside_levers_clear_the_finding(tmp_path, projects):
    focus = tmp_path / "focus.project.json"
    focus.write_text(json.dumps(h.project("focus").payload()), encoding="utf-8")
    fcat = str(h.OPTICAL_FIXTURE)
    # BOARD: a board that holds it (edit, op set_board with recentre)
    plan = tmp_path / "focus-plan"
    code, doc, _ = run("assembly", "plan", "derive", str(focus), "--out", str(plan), "--catalog", fcat, "--customer-owned", "L1",
                       "--max-board-size-mm", "150", "150")
    assert code == 0 and doc["status"] == "READY"
    move = {"op": "move_optic", "item_id": "opt-1", "delta_design_mm": [100.0, 0.0, 0.0]}
    code, doc, _ = run("assembly", "plan", "edit", str(plan), "--op", json.dumps(move), "--catalog", fcat)
    assert code == 0 and doc["status"] == "READY_WITH_WARNINGS"
    head = ap.open_plan(plan, catalog=h.optical_catalog(), mechanical=MECHANICAL).head
    (finding,) = placement(head.findings)
    assert (finding.code.value, finding.item_ids, finding.severity.value) == (OUTSIDE, ("brd-1", "opt-1"), "WARNING")
    assert finding.details["outside_by_mm"] == pytest.approx(25.0) and finding.details["outside_axes"] == ["x"]
    # (#143: a catalog board beyond the derive's --max-board-size-mm still holds it, and the edit may choose it)
    assert finding.details["changes"] == ["BOARD", "CUSTOMER_TABLE", "PROJECT_POSE"]
    op = json.dumps({"op": "set_board", "opensci_sku": BOARD_300, "recentre": True})
    code, doc, _ = run("assembly", "plan", "edit", str(plan), "--op", op, "--catalog", fcat)
    assert code == 0 and finding.finding_id not in ids(doc["findings"]) and not placement(doc["findings"])
    # CUSTOMER_TABLE: spread the mirrors beyond any catalog board, then derive with --from and --customer-table X Y.
    original = json.loads(projects["keck"].read_text(encoding="utf-8"))
    spread = update_project(original, [{"op": "transform", "selector": {"ids": ["M2"]}, "translation_mm": [3240, 0, 0]}]).project
    spread_file = tmp_path / "spread.project.json"
    spread_file.write_text(json.dumps(document(spread)), encoding="utf-8")
    keck = tmp_path / "keck-plan"
    code, doc, _ = run("assembly", "plan", "derive", str(spread_file), "--out", str(keck), "--catalog", str(KECK[1]))
    assert code == 1
    head = ap.open_plan(keck, catalog=load_public_catalog(KECK[1]), mechanical=MECHANICAL).head
    outside = by_item(placement(head.findings, OUTSIDE))
    assert set(outside) == {"cmp-3", "cmp-4"}
    for f in outside.values():
        assert f.severity.value == "WARNING" and f.details["outside_by_mm"] == pytest.approx(1545.0)
        # (#143: no catalog board holds the mirrors' 3.2 m span; a customer table of the stated size does)
        assert f.details["outside_axes"] == ["x"] and f.details["changes"] == ["CUSTOMER_TABLE", "PROJECT_POSE"]
        assert 3240.0 < f.details["customer_table_min_size_mm"][0] <= 3400.0
    below = ids(placement(doc["findings"], BELOW))
    code, doc, _ = run("assembly", "plan", "derive", str(stored_project(keck)), "--from", str(keck), "--customer-table", "3400", "400",
                       "--catalog", str(KECK[1]))
    assert code == 1 and doc["status"] == "HAS_ERRORS" and doc["revision"] == 2
    assert not placement(doc["findings"], OUTSIDE) and ids(placement(doc["findings"], BELOW)) == below
    # PROJECT_POSE: the Project ops the messages name
    code, text = _help("project", "update")
    assert code == 0 and "--ops" in text
    assert {"transform", "set_component_pose"} <= set(PROJECT_OPS)


def _help(*argv: str) -> tuple[int, str]:
    out = io.StringIO()
    with redirect_stdout(out), redirect_stderr(io.StringIO()):
        try:
            code = main([*argv, "--help"])
        except SystemExit as stopped:
            code = stopped.code
    return code or 0, out.getvalue()


# ------------------------------------------------------------------------------------------------ CLI and JSON API


def test_cli_keck_derive_check_show_draw(tmp_path, projects):
    cat = str(KECK[1])
    plan = tmp_path / "plan"
    code, doc, _ = run("assembly", "plan", "derive", str(projects["keck"]), "--out", str(plan), "--catalog", cat)
    assert code == 1 and doc["status"] == "HAS_ERRORS"
    derived = placement(doc["findings"])
    assert sorted(f["code"] for f in derived) == sorted([BELOW] * 2 + [ABOVE] * 2)
    code, checked, _ = run("assembly", "plan", "check", str(plan), "--catalog", cat)
    assert code == 1 and checked["status"] == checked["recorded_status"] == "HAS_ERRORS"
    assert ids(placement(checked["findings"])) == ids(derived)
    code, shown, _ = run("assembly", "plan", "show", str(plan), "--json", mechanical=None)
    assert ids(placement(shown["findings"])) == ids(derived)
    code, drawn, _ = run("assembly", "plan", "draw", str(plan), "--out", str(tmp_path / "drawing"), "--catalog", cat)
    assert code == 65 and drawn["error"]["code"] == "PLAN_HAS_FINDINGS" and drawn["error"]["code"] != "DRAWING_NOTHING_TO_DIMENSION"
    assert {f["finding_id"] for f in drawn["error"]["details"]["findings"]} == ids(placement(doc["findings"], BELOW))
    # (#152: the purchase BOM is an aid, not a gate -- it is written, and its report states the plan's status and errors
    # for the caller to weigh; the BOM file itself is the order request body and is unchanged)
    code, bom, err = run("assembly", "plan", "bom", str(plan), "--purchase", "--out", str(tmp_path / "bom.json"), "--catalog", cat,
                         mechanical=None)
    assert code == 0 and bom["report"]["plan_status"] == "HAS_ERRORS"
    below = ids(placement(doc["findings"], BELOW))
    assert {f["finding_id"] for f in bom["report"]["findings"] if f["severity"] == "ERROR"} == below
    assert any("ERROR finding" in w and BELOW in w for w in bom["report"]["warnings"]) and "warning: the plan revision has 2 ERROR" in err
    assert list(json.loads((tmp_path / "bom.json").read_text(encoding="utf-8"))) == ["schema", "schema_version", "lines"]


def test_cli_kingslake_derive_check_ready(tmp_path, projects):
    cat = str(KINGSLAKE[1])
    plan = tmp_path / "plan"
    code, doc, _ = run("assembly", "plan", "derive", str(projects["kingslake"]), "--out", str(plan), "--catalog", cat)
    assert code == 0 and doc["status"] == "READY" and not placement(doc["findings"])
    code, checked, _ = run("assembly", "plan", "check", str(plan), "--catalog", cat)
    assert code == 0 and checked["status"] == checked["recorded_status"] == "READY" and not placement(checked["findings"])


def test_json_api_derive_keck_reports_placement_codes(projects):
    cat = load_public_catalog(KECK[1])
    project = json.loads(projects["keck"].read_text(encoding="utf-8"))
    mechanical = [json.loads(fixture_path().read_bytes())]
    derived = json_api.derive_assembly_plan(project, mechanical, catalog=cat)
    assert derived["ok"] and derived["status"]["state"] == "HAS_ERRORS"
    found = placement(derived["findings"])
    assert sorted((f["code"], tuple(f["item_ids"])) for f in found) == sorted(
        [(BELOW, ("brd-1", "cmp-1")), (BELOW, ("brd-1", "cmp-2")),
         (ABOVE, ("brd-1", "cmp-3")), (ABOVE, ("brd-1", "cmp-4"))])
    checked = json_api.check_assembly_plan(derived["plan"], derived["project"], mechanical, catalog=cat)
    assert checked["ok"] and checked["status"] == derived["status"] and checked["findings"] == derived["findings"]


# ------------------------------------------------------------------------------------------------ the anchor-only board


@pytest.mark.parametrize("height", [5, 24.999999, 400.000001, 900])
def test_anchor_only_refuses_a_beam_height_outside_the_policy(tmp_path, height):
    focus, plan = tmp_path / "focus.json", tmp_path / "plan"
    focus.write_text(json.dumps(h.project("focus").payload()), encoding="utf-8")
    code, doc, _ = run("assembly", "plan", "derive", str(focus), "--out", str(plan), "--catalog", str(h.OPTICAL_FIXTURE),
                       "--customer-owned", "L1", "--beam-height-mm", str(height))
    assert code == 65 and doc["error"]["code"] == "PROJECT_REJECTED"
    assert f"--beam-height-mm {float(height)} " in doc["error"]["message"]
    assert "25.0 to 400.0 mm" in doc["error"]["message"]
    assert doc["error"]["details"] == {"reason": "OUTSIDE_SUPPORTED_RANGE", "requested_beam_height_mm": height,
                                       "supported_beam_height_mm": [25, 400]}
    assert not plan.exists()


@pytest.mark.parametrize("height", [25, 400])
def test_anchor_only_accepts_both_beam_height_limits(tmp_path, height):
    revision = derive(h.project("focus"), tmp_path / "plan", customer_owned=("L1",), beam_height_mm=height).revision
    assert revision.frame.translation_mm[2] == height


def test_anchor_only_board_centres_the_optics_without_the_sources(tmp_path, projects):
    focus = h.project("focus")
    held = derive(focus, tmp_path / "held", customer_owned=("L1",)).revision
    assert board_sku(held) == BOARD_150 and held.status.state.value == "READY" and not placement(held.findings)
    assert h.item(held, instance="L1").placement.pose_in_lab.position_mm == pytest.approx([75, 75, 125])
    assert h.item(held, instance="SRC").placement.pose_in_lab.position_mm == pytest.approx([-125, 75, 125])
    kingslake = derive(json.loads(projects["kingslake"].read_text(encoding="utf-8")), tmp_path / "kingslake", KINGSLAKE[1]).revision
    assert board_sku(kingslake) == BOARD_150 and kingslake.frame.translation_mm == pytest.approx([75.0, 75.0, 125.0])
    assert math.isclose(kingslake.frame.yaw_deg, 0.0)


def test_anchor_only_board_holds_the_non_source_span_when_allowed(tmp_path):
    optics = h.with_hwp(h.project("focus"), gap_mm=180.0)
    optics = update_project(optics, [{"op": "set_component_pose", "instance_id": "SRC", "position_mm": [-600, 400, 0]}]).project
    owned = ("HWP", "L1")
    held = derive(optics, tmp_path / "held", customer_owned=owned).revision
    assert board_sku(held) == BOARD_300 and held.frame.translation_mm == pytest.approx([240, 75, 125])
    assert not placement(held.findings)
    limited = derive(optics, tmp_path / "limited", customer_owned=owned, max_board_size_mm=(150, 150)).revision
    assert board_sku(limited) == BOARD_150 and limited.frame.translation_mm == pytest.approx([165, 75, 125])
    assert set(by_item(placement(limited.findings, OUTSIDE))) == {"opt-1", "opt-2"}


def test_source_only_board_keeps_the_span_and_centre_of_all_sources(tmp_path):
    project = h.project("focus").payload()
    source = project["components"][0]
    other = {**source, "instance_id": "SRC2", "nominal_pose": {**source["nominal_pose"], "position_mm": [0, 40, 0]}}
    project["components"] = [source, other]
    held = derive(project, tmp_path / "sources").revision
    assert board_sku(held) == BOARD_300 and held.frame.translation_mm == pytest.approx([250, 55, 125])
    assert not placement(held.findings)
    plan = ap.open_plan(tmp_path / "sources", catalog=h.optical_catalog(), mechanical=MECHANICAL)
    centred = plan.edit([{"op": "set_board", "opensci_sku": BOARD_300, "recentre": True}]).revision
    assert centred.frame.translation_mm == held.frame.translation_mm and not placement(centred.findings)
