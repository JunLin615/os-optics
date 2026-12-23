"""Customer tables through derive, board changes, history, the JSON API and exported meshes."""

from __future__ import annotations

import io
import json
import struct
from zipfile import ZipFile

import derive_helpers as h
import pytest
from mechanical_fixture import fixture_document
from plan_helpers import BOARD_300, MECHANICAL, catalog, derive, finding

from os_optics import assembly_plan as ap
from os_optics._vendor.shared_contracts.assembly_preview import parse_glb
from os_optics.assembly_plan.contract import CustomerTableV1, EditRequestV1, osc1_digest
from os_optics.assembly_plan.interfaces import board_view
from os_optics.assembly_plan.mechanical import canonical_mechanical_bytes, seal_mechanical_document
from os_optics.cli_plan_recovery import settings_argv
from os_optics.local import json_api

TABLE = {"size_x_mm": 600.0, "size_y_mm": 450.0, "pitch_mm": 25.4, "edge_offset_mm": 12.7, "thread": "1/4-20"}


def _slab_height(glb: bytes) -> float:
    # Read the mesh at the board's corner. The decorative grid markers extend above the mounting face.
    document, binary = parse_glb(glb)
    primitive = document["meshes"][0]["primitives"][0]
    positions = document["accessors"][primitive["attributes"]["POSITION"]]
    view = document["bufferViews"][positions["bufferView"]]
    start = view.get("byteOffset", 0)
    vertices = struct.iter_unpack("<3f", binary[start:start + view["byteLength"]])
    zs = [z for x, y, z in vertices if x == y == 0]
    return (max(zs) - min(zs)) * 1000  # GLB in metres


def _check_table(plan, number, table):
    revision = plan.revision(number)
    saved = revision.derive_options.customer_table
    assert saved.model_dump(mode="json") == table
    thickness = table.get("thickness_mm", 12.7)
    board = board_view(revision, plan.context(revision))
    assert board.thread == table["thread"] and board.thickness_mm == saved.thickness_mm == thickness
    assert revision.item(revision.board_item_id).placement.pose_in_lab.position_mm[2] == -thickness
    (mate,) = [link for link in revision.links if link.kind.value == "HOLDER_ON_BOARD"]
    assert mate.interface.thread == table["thread"] and mate.interface.designation == "1-4-20-GRID25.4"
    assert mate.b_in_a.position_mm[2] == 0.0
    package = ap.plan_preview(plan, revision=number)
    part = package.scene.part(revision.board_item_id)
    assert part.pose_in_world.position_mm[2] == -thickness
    assert part.datums[0].datum_key == "board_top" and part.datums[0].pose_in_part.position_mm[2] == thickness
    slab = package.scene.breadboard
    assert slab.hole_grid.thread_designation == "1-4-20" and slab.hole_grid.pitch_mm == (25.4, 25.4)
    assert slab.top_z_mm == 0 and slab.thickness_mm == thickness
    assert _slab_height(package.files[part.geometry.asset_path]) == pytest.approx(board.thickness_mm)
    assert not finding(revision, "HEIGHT_CLOSURE_MISMATCH")


@pytest.mark.parametrize("thickness", [0.01, 31_999.95])
def test_table_mesh_stays_above_its_base_and_within_glb_precision(tmp_path, thickness):
    plan = derive(tmp_path, customer_table={**TABLE, "thickness_mm": thickness})
    package = ap.plan_preview(plan)
    part = package.scene.part(plan.head.board_item_id)
    glb = package.files[part.geometry.asset_path]
    assert _slab_height(glb) == pytest.approx(thickness, rel=0, abs=0.001)
    doc, _ = parse_glb(glb)
    positions = [doc["accessors"][p["attributes"]["POSITION"]] for p in doc["meshes"][0]["primitives"]]
    assert min(a["min"][2] for a in positions) == 0
    assert max(a["max"][2] for a in positions) * 1000 == pytest.approx(thickness + 0.05, rel=0, abs=0.001)


def test_customer_table_default_and_custom_thickness_survive_board_changes_and_history(tmp_path):
    plan = derive(tmp_path, customer_table=TABLE)
    _check_table(plan, 1, TABLE)
    # Changing spelling cannot make an M6 fastener fit the imperial grid.
    (mismatch,) = finding(plan.head, "INTERFACE_MISMATCH")
    assert mismatch.details == {"rule": "BOARD_THREAD", "expected": "1/4-20", "found": "M6"}
    custom = {**TABLE, "thread": "1-4-20", "thickness_mm": 31.75}
    op = {"op": "set_board", "customer_table": custom, "recentre": True}
    edited = plan.edit([op], op_id="custom-table").revision
    assert plan.edit([op], op_id="custom-table").revision.content_digest == edited.content_digest
    _check_table(plan, 2, custom)
    stock = plan.edit([{"op": "set_board", "opensci_sku": BOARD_300, "recentre": True}]).revision
    assert stock.derive_options.customer_table is None
    assert stock.item(stock.board_item_id).identity.opensci_sku == BOARD_300
    assert ap.plan_preview(plan).scene.breadboard.hole_grid.thread_designation == "M6x1.0"
    plan.edit([{"op": "revert_to", "revision": 2}])
    _check_table(plan, 4, custom)
    plan.edit([{"op": "set_board", "customer_table": TABLE}])
    reopened = ap.open_plan(plan.path, catalog=catalog(), mechanical=MECHANICAL)
    assert reopened.verify() == [] and len(reopened.history()) == 5
    _check_table(reopened, 5, TABLE)
    _check_table(reopened, 2, custom)


def test_table_without_a_thickness_preserves_previous_revision_and_edit_digests(tmp_path):
    table = {**TABLE, "thread": "M6"}
    plan = derive(tmp_path, customer_table=table)
    original = json.loads((plan.path / "revisions/r0001.json").read_bytes())
    assert original["derive_options"]["customer_table"] == table
    assert plan.head.derive_options.customer_table.thickness_mm == 12.7
    op = {"op": "set_board", "customer_table": table, "recentre": False}
    request = EditRequestV1.model_validate({"ops": [op]})
    assert request.request_digest() == osc1_digest({"ops": [op]})
    assert CustomerTableV1(**table, thickness_mm=12.7).model_dump()["thickness_mm"] == 12.7
    edited = plan.edit([op], op_id="legacy-table").revision
    reopened = ap.open_plan(plan.path, catalog=catalog(), mechanical=MECHANICAL)
    assert reopened.revision(1).content_digest == original["content_digest"]
    assert reopened.edit([op], op_id="legacy-table").revision.content_digest == edited.content_digest
    assert len(reopened.history()) == 2 and reopened.verify() == []


@pytest.mark.parametrize("dimension", ["pitch_mm", "thickness_mm"])
def test_customer_table_rejects_unrounded_lengths_in_stored_history(tmp_path, dimension):
    plan = derive(tmp_path, customer_table={**TABLE, "thickness_mm": 44.45})
    plan.edit([{"op": "set_board", "opensci_sku": BOARD_300}])
    first = plan.path / "revisions/r0001.json"
    payload = json.loads(first.read_bytes())
    payload["derive_options"]["customer_table"][dimension] += 0.0000001
    first.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ap.AssemblyPlanError) as bad:
        ap.open_plan(plan.path, catalog=catalog(), mechanical=MECHANICAL)
    assert bad.value.code.value == "PLAN_DIR_INCONSISTENT"
    assert any("numbers are not normalized" in problem for problem in bad.value.problems)


def test_sub_micrometre_rounding_keeps_the_table_top_at_zero_on_derive_and_edit(tmp_path):
    # Snapping these inputs first to nine decimals and then to six would move the top in opposite directions.
    plan = derive(tmp_path, customer_table={**TABLE, "thickness_mm": 31.7500005001})
    _check_table(plan, 1, {**TABLE, "thickness_mm": 31.750001})
    plan.edit([{"op": "set_board", "customer_table": {**TABLE, "thickness_mm": 38.1000004999}}])
    _check_table(plan, 2, {**TABLE, "thickness_mm": 38.1})


@pytest.mark.parametrize("length", [32, 40])
def test_legacy_anchor_only_grids_reopen_and_replay_but_cannot_create_an_oversize_mate(tmp_path, monkeypatch, length):
    table = {**TABLE, "thread": "X" * length}
    op = {"op": "set_board", "customer_table": {**table, "size_x_mm": 625.0}}
    # Reproduce the older writer, which checked only the grid when the plan had no holder-to-board link.
    with monkeypatch.context() as old:
        old.setattr(CustomerTableV1, "mate_problem", lambda self: None)
        plan = derive(tmp_path, customer_owned=["L1"], customer_table=table)
        recorded = plan.edit([op], op_id="legacy-board").revision
    opened = ap.open_plan(plan.path, catalog=catalog(), mechanical=MECHANICAL)
    assert opened.verify() == []
    for number in (1, 2):
        assert opened.check(number).status.state.value == "READY"
        assert ap.plan_preview(opened, revision=number).scene.breadboard.hole_grid.thread_designation == table["thread"]
    assert opened.edit([op], op_id="legacy-board").revision.content_digest == recorded.content_digest
    assert settings_argv(recorded.payload()["derive_options"], customer_owned=["L1"]).unexpressible
    with pytest.raises(ap.AssemblyPlanError) as invalid:
        derive(tmp_path, name="new", customer_owned=["L1"], customer_table=table)
    assert invalid.value.details["location"] == "customer_table.thread"
    chain = [{"op": "set_supply", "item_id": "opt-1", "supply": "OPENSCI"},
             {"op": "set_mounting", "item_id": "opt-1", "mounting": "CHAIN"}]
    for ops in ([op], chain):
        with pytest.raises(ap.AssemblyPlanError) as refused:
            opened.edit(ops)
        assert refused.value.code.value == "PLAN_OP_INVALID" and refused.value.details["location"] == "customer_table.thread"
    assert opened.head.content_digest == recorded.content_digest and len(opened.history()) == 2


def test_rederive_with_a_changed_customer_table_keeps_previous_settings_in_history(tmp_path):
    plan = derive(tmp_path)
    original = plan.head
    table = {**TABLE, "thickness_mm": 15.9}
    with pytest.raises(ap.AssemblyPlanError):
        plan.edit([{"op": "set_board", "customer_table": table}], require_check=True)
    assert plan.head.content_digest == original.content_digest  # M6 holder would add an interface mismatch
    plan.edit([{"op": "set_board", "customer_table": table}], op_id="install-table")
    with pytest.raises(ap.AssemblyPlanError) as conflict:
        plan.edit([{"op": "set_board", "customer_table": TABLE}], op_id="install-table")
    assert conflict.value.code.value == "OP_ID_REUSED"
    result = ap.derive_plan(plan.project(), from_plan=plan.path, mechanical=MECHANICAL, catalog=plan.catalog,
                            options={"customer_table": TABLE})
    assert result.revision.origin.value == "REDERIVE" and result.revision.revision == 3
    _check_table(plan, 2, table)
    _check_table(plan, 3, TABLE)


def _imperial_inputs():
    cat = catalog()
    doc = fixture_document()
    for identity in doc["identities"]:
        if identity["kind"] == "POST_HOLDER":
            identity["base"]["thread"] = "1/4-20"
    return cat, h.project("focus", cat).payload(), [json.loads(canonical_mechanical_bytes(seal_mechanical_document(doc)))]


def test_matching_imperial_hardware_projects_and_draws_after_a_board_edit():
    cat, project, mechanical = _imperial_inputs()
    derived = json_api.derive_assembly_plan(project, mechanical, {"customer_table": TABLE}, catalog=cat)
    assert derived["ok"] and derived["status"]["state"] == "READY"
    table = {**TABLE, "thread": "1-4-20", "thickness_mm": 38.1}
    op = {"op": "set_board", "customer_table": table}
    edited = json_api.apply_assembly_plan_ops(derived["plan"], project, [op], mechanical, catalog=cat)
    assert edited["ok"] and edited["plan"]["derive_options"]["customer_table"] == table
    checked = json_api.check_assembly_plan(edited["plan"], project, mechanical, catalog=cat)
    assert checked["ok"] and checked["status"]["state"] == "READY"
    preview = json_api.assembly_plan_preview(edited["plan"], project, mechanical, catalog=cat)
    assert preview["ok"]
    scene = json.loads(preview["files"]["scene.json"])
    assert scene["breadboard"]["hole_grid"]["thread_designation"] == "1-4-20"
    assert any(m["interface_designation"] == "1-4-20-GRID25.4" for m in scene["mates"])
    drawing = json_api.assembly_plan_drawing(edited["plan"], project, mechanical, catalog=cat)
    assert drawing["ok"] and drawing["status"]["delivery_ready"]
    with ZipFile(io.BytesIO(drawing["files"]["preview.zip"])) as package:
        assert json.loads(package.read("scene.json"))["breadboard"] == scene["breadboard"]
        assert _slab_height(package.read("geometry/brd-1.glb")) == pytest.approx(38.1)


def test_invalid_table_options_are_refused_before_a_plan_is_written_or_edited(tmp_path):
    plan = derive(tmp_path)
    start = plan.head
    project = plan.project()
    for change in ({"thread": ""}, {"thread": "M6!"}, {"thread": "1 4-20"}, {"thread": "A" * 32},
                   {"thread": "A" * 31, "pitch_mm": 12.0004999},  # recorded pitch 12.0005 formats as 12.001
                   {"thread": 42}, {"thickness_mm": 0}, {"thickness_mm": -1}, {"thickness_mm": 1e-8},
                   {"thickness_mm": 31_999.95165}, {"thickness_mm": 1e308}):
        table = {**TABLE, **change}
        with pytest.raises(ap.AssemblyPlanError) as bad:
            ap.derive_plan(project, out_dir=tmp_path / "bad", mechanical=MECHANICAL, catalog=plan.catalog,
                           options={"customer_table": table})
        assert bad.value.code.value == "PROJECT_REJECTED" and bad.value.details["location"].startswith("customer_table")
        assert not (tmp_path / "bad").exists()
        with pytest.raises(ap.AssemblyPlanError) as refused:
            plan.edit([{"op": "set_board", "customer_table": table}])
        assert refused.value.code.value == "PLAN_OP_INVALID" and refused.value.details["op_code"] == "OP_MALFORMED"
    assert plan.head.content_digest == start.content_digest and len(plan.history()) == 1
    # The JSON API with a fully specified budget goes through the same validation.
    cat, payload, mechanical = _imperial_inputs()
    table = {**TABLE, "thread": "A" * 32}  # within the thread limit, over 40 with -GRID25.4
    options = {"customer_table": table, "budget": start.derive_options.budget.model_dump()}
    failed = json_api.derive_assembly_plan(payload, mechanical, options, catalog=cat)
    assert not failed["ok"] and failed["error"]["details"]["location"] == "customer_table.thread"
    options["customer_table"] = {**TABLE, "thread": "A" * 31}
    valid = json_api.derive_assembly_plan(payload, mechanical, options, catalog=cat)
    assert valid["ok"]
    refused = json_api.apply_assembly_plan_ops(valid["plan"], payload, [{"op": "set_board", "customer_table": table}],
                                               mechanical, catalog=cat)
    assert not refused["ok"] and refused["error"]["code"] == "PLAN_OP_INVALID"
