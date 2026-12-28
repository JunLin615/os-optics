"""The JSON API methods of local assembly plans (category ``assembly``, stateless)."""

from __future__ import annotations

import json

import derive_helpers as h
import pytest
from mechanical_fixture import fixture_document, fixture_path, solid_xy_document

from os_optics.assembly_plan.mechanical import canonical_mechanical_bytes, seal_mechanical_document
from os_optics.local import json_api

METHODS = ("derive_assembly_plan", "check_assembly_plan", "apply_assembly_plan_ops", "assembly_plan_preview", "assembly_plan_drawing",
           "assembly_plan_bom", "mechanical_catalog")


def _inputs():
    cat = h.optical_catalog()
    return cat, h.project("focus", cat).payload(), [json.loads(fixture_path().read_bytes())]


def test_the_plan_methods_are_registered_assembly_methods():
    described = json_api.capabilities()["json_api_methods"]
    for name in METHODS:
        assert described[name]["category"] == "assembly", name
    assert described["derive_assembly_plan"]["parameters"] == ["project", "mechanical", "options", "run", "configuration_id"]
    assert described["apply_assembly_plan_ops"]["required"] == ["plan", "project", "ops", "mechanical"]


def test_check_bom_review_replays_the_original_request_and_returns_only_the_checked_body():
    from copy import deepcopy

    from os_optics.local.bom_review import review_document

    method = "check_bom_review"
    descriptor = json_api.capabilities()["json_api_methods"][method]
    assert descriptor["category"] == "assembly" and descriptor["required"] == ["bom", "review"]
    lines = [{"line_id": "L1", "opensci_sku": "OS-OPT-TEST", "quantity": 6},
             {"line_id": "L2", "opensci_sku": "OS-MECH-KM-1", "quantity": 1}]
    bom = {"lines": lines}
    answer = {"status": "CHANGES_REQUIRED", "lines": [{**lines[0], "status": "ABOVE_LIMIT", "limit": 2},
                                                       {**lines[1], "status": "OK"}]}
    review = review_document(bom, answer, "00000000-0000-4000-8000-000000000116")
    proposal = review["proposed_confirmation"]
    proposal["lines"].insert(0, {**lines[0], "quantity": 2})
    decision = proposal["confirmed_changes"]["decisions"][0]
    decision.update(decision="QUANTITY_CHANGED", quantity=2)

    def check(document):
        params = {"bom": document, "review": review}
        saved = deepcopy(params)
        direct = json_api.check_bom_review(**params)
        reply, files = json_api.call_method(method, params)
        assert reply == direct and files is None and params == saved
        return reply

    assert check(bom) == {"ok": True, "confirmation": proposal}
    assert check({"lines": lines[1:]})["error"]["code"] == "CONFIRMATION_BOM_MISMATCH"
    decision["quantity"] = 3
    assert check(bom)["error"]["details"]["problems"] == [{"reason": "DOES_NOT_RESOLVE", "line_id": "L1", "limit": 2}]
    decision.update(quantity=2, opensci_sku="OS-OPT-OTHER")
    bad = check(bom)
    assert not bad["ok"] and bad["error"]["code"] == "PART_LIST_INVALID" and "confirmation" not in bad
    assert bad["error"]["details"]["decision"] == 1 and bad["error"]["details"]["fields"] == ["opensci_sku"]
    assert check([])["error"]["code"] == "PART_LIST_INVALID"
    assert json_api.check_bom_review(bom, None)["error"]["code"] == "CONFIRMATION_NOT_POSSIBLE"


def test_derive_check_edit_bom_preview_and_drawing():
    cat, project, mechanical = _inputs()
    derived = json_api.derive_assembly_plan(project, mechanical, catalog=cat)
    assert derived["ok"] and derived["plan"]["revision"] == 1 and derived["status"]["state"] == "READY"
    assert derived["layout_validation"]["status"] == "PASS"
    assert all(f["severity"] == "INFO" for f in derived["findings"])
    plan = derived["plan"]
    lens = next(i for i in plan["items"] if i.get("design_instance_id") == "L1")
    assert (lens["supply"], lens["mounting"]) == ("OPENSCI", "CHAIN")
    checked = json_api.check_assembly_plan(plan, derived["project"], mechanical, catalog=cat)
    assert checked["ok"] and checked["status"] == derived["status"] and checked["findings"] == derived["findings"]
    assert checked["drawable"] is derived["drawable"] is True and "drawable" not in plan
    edited = json_api.apply_assembly_plan_ops(plan, project, [{"op": "set_purchase", "item_id": "pst-1", "selected": True,
                                                               "spare_units": 1}], mechanical, catalog=cat)
    assert edited["ok"] and edited["plan"]["revision"] == 2 and edited["plan"]["parent_digest"] == plan["content_digest"]
    assert edited["op_results"][0]["changed_items"] == ["pst-1"] and edited["project_changed"] is False
    bom = json_api.assembly_plan_bom(edited["plan"], {"purchase": True})
    assert bom["ok"] and bom["bom"]["lines"][-1]["purpose"] == "SPARE" and bom["report"]["units"] == 6
    design = json_api.assembly_plan_bom(plan)
    assert design["ok"] and design["bom"]["schema"] == "os-optics.design_bom" and design["report"] is None
    preview = json_api.assembly_plan_preview(plan, project, mechanical, catalog=cat)
    assert preview["ok"] and preview["manifest"]["schema_version"] == "3.1" and "manifest.json" in preview["files"]
    drawing = json_api.assembly_plan_drawing(plan, project, mechanical, {"locale": "zh-CN"}, catalog=cat)
    assert drawing["ok"] and drawing["status"]["delivery_ready"] and "assembly_drawing.svg" in drawing["files"]
    assert drawing["status"]["drawing_status"] == "DETAILED_ASSEMBLY_DRAWING" and drawing["status"]["validation_status"] == "PASS"


def test_a_solid_xy_mount_still_obstructs_the_focus_beam():
    """Close the bore with the original 8 mm plate. The warning must identify the mount and the blocked length."""

    cat, project, _ = _inputs()
    blocked = [solid_xy_document()]
    derived = json_api.derive_assembly_plan(project, blocked, catalog=cat)
    assert derived["ok"] and derived["status"]["state"] == "READY_WITH_WARNINGS"
    (warning,) = [f for f in derived["findings"] if f["severity"] != "INFO"]
    assert (warning["code"], warning["severity"], warning["item_ids"]) == ("BEAM_AXIS_OBSTRUCTED", "WARNING", ["mnt-1"])
    assert warning["details"]["metrics"] == [{"name": "AXIS_LENGTH_IN_PART_MM", "value": 8.0}]
    checked = json_api.check_assembly_plan(derived["plan"], derived["project"], blocked, catalog=cat)
    assert checked["ok"] and checked["findings"] == derived["findings"]


def test_the_plan_methods_refuse_bad_inputs():
    cat, project, mechanical = _inputs()
    assert json_api.derive_assembly_plan(project, [], catalog=cat)["error"]["code"] == "MECHANICAL_CATALOG_NOT_AVAILABLE"
    assert json_api.assembly_plan_bom({"schema": "nope"})["error"]["code"] == "INPUT_INVALID"
    plan = json_api.derive_assembly_plan(project, mechanical, catalog=cat)["plan"]
    refused = json_api.apply_assembly_plan_ops(plan, project, [{"op": "pin", "item_id": "nope-1", "pinned": True}], mechanical, catalog=cat)
    assert refused["ok"] is False and refused["error"]["code"] == "PLAN_OP_INVALID"
    assert json_api.assembly_plan_drawing(plan, project, mechanical, {"colour": "red"}, catalog=cat)["error"]["code"] == "INPUT_INVALID"


def test_mechanical_catalog_lists_identities():
    _, _, mechanical = _inputs()
    reply = json_api.mechanical_catalog(mechanical, {"kind": "BREADBOARD"})
    assert reply["ok"] and reply["documents"][0]["publisher"] == "OPENSCI"
    assert reply["identities"] and all(i["kind"] == "BREADBOARD" for i in reply["identities"])


def test_call_method_returns_the_package_files_apart():
    cat, project, mechanical = _inputs()
    plan = json_api.derive_assembly_plan(project, mechanical, catalog=cat)["plan"]
    json_api.install_catalog(json.dumps(cat.payload() if hasattr(cat, "payload") else cat.model_dump(mode="json", by_alias=True)).encode())
    reply, files = json_api.call_method("assembly_plan_preview", {"plan": plan, "project": project, "mechanical": mechanical})
    assert reply["ok"] and "files" not in reply and files and "manifest.json" in files


def test_drawability_reuses_the_checked_projection_without_rendering_files(monkeypatch):
    from os_optics.assembly_drawing import generate
    from os_optics.assembly_plan import drawing, projection

    cat, project, mechanical = _inputs()
    projected = []
    project_plan = projection.project_plan

    def record(revision, context):
        projected.append(revision.content_digest)
        return project_plan(revision, context)

    def unexpected(*args, **kwargs):
        raise AssertionError("Checking drawability must use the existing projection without rendering")

    monkeypatch.setattr(projection, "project_plan", record)
    monkeypatch.setattr(drawing, "project_plan", unexpected)
    monkeypatch.setattr(drawing, "generate_assembly_drawing", unexpected)
    monkeypatch.setattr(generate, "render_svg", unexpected)
    monkeypatch.setattr(generate, "render_pdf", unexpected)
    for owned in ([], ["L1"]):
        projected.clear()
        derived = json_api.derive_assembly_plan(project, mechanical, {"customer_owned": owned}, catalog=cat)
        assert derived["ok"] and derived["drawable"] == (not owned)
        plan = derived["plan"]
        assert projected == [plan["content_digest"]]
        checked = json_api.check_assembly_plan(plan, project, mechanical, catalog=cat)
        assert checked["ok"] and checked["drawable"] == derived["drawable"]
        assert projected == [plan["content_digest"]] * 2


@pytest.mark.parametrize(("width", "height", "pitch", "edge", "gap"), [
    # (the widest table a plan accepts, MAX_TABLE_SIZE_MM; a wider one is refused, test_imported_project_plans.py)
    (300, 300, 50, 12.5, None), (32000, 300, 100, 50, None),
    (2000, 150, 25, 12.5, 1225), (2000, 150, 25, 12.5, 1250)])
def test_table_drawability_agrees_with_the_drawing_geometry_and_sheet_limits(width, height, pitch, edge, gap):
    cat, project, mechanical = _inputs()
    if gap is not None:
        # One pitch changes the scale enough to lose the wave plate's balloon anchor even though the views fit.
        project = h.with_hwp(h.project("focus", cat), gap_mm=gap)
    table = {"size_x_mm": width, "size_y_mm": height, "pitch_mm": pitch, "edge_offset_mm": edge, "thread": "M6"}
    derived = json_api.derive_assembly_plan(project, mechanical, {"customer_table": table}, catalog=cat)
    assert derived["ok"] and derived["status"]["state"] == "READY"
    checked = json_api.check_assembly_plan(derived["plan"], project, mechanical, catalog=cat)
    drawn = json_api.assembly_plan_drawing(derived["plan"], project, mechanical, catalog=cat)
    assert checked["ok"] and derived["drawable"] is checked["drawable"] is drawn["ok"]
    if not drawn["ok"]:
        assert derived["drawing_refusal"] == checked["drawing_refusal"] == drawn["error"]["code"]
        assert "diagnostic_available" not in checked


def test_a_drawing_with_nothing_to_dimension_is_refused_with_its_own_code():
    cat, project, mechanical = _inputs()
    derived = json_api.derive_assembly_plan(project, mechanical, {"customer_owned": ["L1"]}, catalog=cat)
    assert derived["ok"] and derived["status"]["state"] == "READY"
    drawing = json_api.assembly_plan_drawing(derived["plan"], derived["project"], mechanical, catalog=cat)
    assert drawing["ok"] is False and drawing["error"]["code"] == "DRAWING_NOTHING_TO_DIMENSION"
    details = drawing["error"]["details"]
    assert details["code"] == "DETAIL_NOTHING_TO_DIMENSION" and details["reason"] == "NO_MOUNTED_PART"
    assert details["remedy"] == "SET_SUPPLY_OPENSCI"
    checked = json_api.check_assembly_plan(derived["plan"], derived["project"], mechanical, catalog=cat)
    for reply in (derived, checked):
        assert reply["drawable"] is False and reply["drawing_refusal"] == drawing["error"]["code"]
        assert reply["drawing_reason"] == details["reason"] and reply["remedy"] == details["remedy"]
    assert details["mountable"][0] == {"item_id": "opt-1", "ops": [{"op": "set_supply", "item_id": "opt-1", "supply": "OPENSCI"}]}
    assert "next" not in drawing["error"] and "findings" not in details
    assert details["next_argv"][0][:5] == ["os-optics", "assembly", "plan", "edit", "PLAN"]
    assert derived["plan"]["content_digest"] in details["next_argv"][0]
    assert details["next_argv"][1][3] == "draw" and details["next_commands"]["posix"]
    assert "PLAN" in details["next_note"]
    # the ops are plan ops as they stand: apply_assembly_plan_ops takes them unchanged
    edited = json_api.apply_assembly_plan_ops(derived["plan"], derived["project"], details["mountable"][0]["ops"], mechanical,
                                              catalog=cat)
    assert edited["ok"] and edited["plan"]["revision"] == 2


def test_drawing_never_offers_to_mount_an_optic_the_catalog_supplies_unmounted():
    cat = h.optical_catalog(**{"OS-OPT-TEST-LENS-PCX-F100": {"opensci_mounting": "NOT_AVAILABLE"}})
    project = h.project("focus", cat).payload()
    mechanical = [json.loads(fixture_path().read_bytes())]

    def optic(reply):
        assert reply["ok"]
        return next(item for item in reply["plan"]["items"] if item["item_id"] == "opt-1")

    fresh = json_api.derive_assembly_plan(project, mechanical, catalog=cat)
    assert optic(fresh)["mounting"] == "ANCHOR" and optic(fresh)["supply_reason"] == "OPENSCI_SUPPLIED_UNMOUNTED"
    owned = json_api.derive_assembly_plan(project, mechanical, {"customer_owned": ["L1"]}, catalog=cat)
    assert optic(owned)["supply_reason"] == "CUSTOMER_OWNED"
    ops = [{"op": "set_supply", "item_id": "opt-1", "supply": "OPENSCI"},
           {"op": "set_mounting", "item_id": "opt-1", "mounting": "CHAIN"}]
    mounted = json_api.apply_assembly_plan_ops(owned["plan"], project, ops, mechanical, catalog=cat)
    assert optic(mounted)["mounting"] == "CHAIN"
    unmount = [{"op": "set_mounting", "item_id": "opt-1", "mounting": "ANCHOR"}]
    edited = json_api.apply_assembly_plan_ops(mounted["plan"], project, unmount, mechanical, catalog=cat)
    assert optic(edited)["supply"] == "OPENSCI" and optic(edited)["mounting"] == "ANCHOR"
    assert optic(edited).get("supply_reason") is None
    for reply in (edited, owned, fresh):
        assert reply["drawable"] is False and reply["remedy"] is None
        drawing = json_api.assembly_plan_drawing(reply["plan"], reply["project"], mechanical, catalog=cat)
        assert not drawing["ok"] and drawing["error"]["code"] == "DRAWING_NOTHING_TO_DIMENSION"
        assert drawing["error"]["details"]["remedy"] is None
        assert drawing["error"]["details"]["mountable"] == []


def test_a_purchase_edit_through_the_json_api_keeps_the_known_mount_finding():
    """The pure edit (no plan directory) keeps the derivation's ``MOUNT_NOT_FOUND`` through a purchase-only op (#112)."""

    cat, project, _ = _inputs()
    document = fixture_document()
    document["identities"] = [i for i in document["identities"]
                              if i["kind"] != "MOUNT" or i["opensci_sku"] == "OS-MECH-TEST-MIRROR-MOUNT-KIN-D25"]
    mechanical = [json.loads(canonical_mechanical_bytes(seal_mechanical_document(document)))]
    derived = json_api.derive_assembly_plan(project, mechanical, catalog=cat)
    known = [(f["finding_id"], f["item_ids"], f["source"]) for f in derived["findings"] if f["code"] == "MOUNT_NOT_FOUND"]
    assert derived["ok"] and derived["status"]["state"] == "READY_WITH_WARNINGS"
    assert [k[1:] for k in known] == [(["opt-1"], "DERIVE")]
    edited = json_api.apply_assembly_plan_ops(derived["plan"], derived["project"], [{"op": "set_purchase", "item_id": "opt-1",
                                                                                     "selected": True, "spare_units": 1}],
                                              mechanical, catalog=cat)
    assert edited["ok"] and edited["status"]["state"] == "READY_WITH_WARNINGS", edited
    assert [(f["finding_id"], f["item_ids"], f["source"]) for f in edited["findings"] if f["code"] == "MOUNT_NOT_FOUND"] == known
    assert edited["op_results"][0]["changed_items"] == ["opt-1"]
    assert next(i["purchase"] for i in edited["plan"]["items"] if i["item_id"] == "opt-1")["spare_units"] == 1
