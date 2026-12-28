"""A separate fork has its own identity, pose, slot and included screw."""
from copy import deepcopy

import pytest

import mechanical_fixture as fixture
from os_optics.assembly_plan.mechanical.model import VisualPrimitiveV1, canonical_visual
import plan_helpers as h
from os_optics import assembly_plan as ap
from os_optics.assembly_plan.mechanical import (
    MechanicalCatalogError,
    canonical_mechanical_bytes,
    load_mechanical_catalog,
    seal_mechanical_document,
)


def catalog():
    def shapes(*primitives):
        return [v.payload() for v in canonical_visual(VisualPrimitiveV1.model_validate(p) for p in primitives)]

    doc = fixture.opensci_document()
    doc["schema_version"] = "1.1"
    for item in doc["identities"]:
        if item["kind"] == "POST":
            item.update(bottom_relief_mm=0.5, top_relief_mm=2.)
        if item["kind"] == "POST_HOLDER":
            item["contact_coverage_mm"] = item.pop("insertion_min_mm")
            item["through_depth_mm"] = item.pop("insertion_max_mm")
            item["base"] = dict(kind="STEPPED_ROUND", diameter_mm=32., thickness_mm=5.)
            item["basis"] = {"contact_coverage_mm": "PREVIEW_ASSUMPTION", "through_depth_mm": "PREVIEW_ASSUMPTION"}
            item["visual"] = shapes(fixture._cyl((0, 0, 0), "z", 5, 16, inner=6.35),
                                    fixture._cyl((0, 0, 5), "z", item["height_mm"] - 5, 12.5, inner=6.35))
    fork = dict(kind="FORK_CLAMP", opensci_sku="OS-MECH-TEST-FORK", display_name="Test clamp",
                display_name_zh_cn="测试压板", color_rgb=[0.3, 0.3, 0.3], profile=dict(kind="SINGLE", conservative_parameters=[]),
                basis={"envelope": "PREVIEW_ASSUMPTION"}, compatible_tube_diameter_mm=25., opening_diameter_mm=26.,
                shoulder_diameter_mm=33., shoulder_height_mm=5., slot_start_mm=21., slot_end_mm=37., slot_width_mm=6.6,
                thread="M6", included=True, body=dict(min_mm=[0, -16, 0], max_mm=[42, 16, 6]),
                visual=shapes(fixture._box((17, -16, 0), (42, -3.3, 6)), fixture._box((17, 3.3, 0), (42, 16, 6)),
                              fixture._box((0, -16, 5), (17, -13, 6)), fixture._box((0, 13, 5), (17, 16, 6))))
    doc["identities"].append(fork)
    doc["identities"].sort(key=lambda i: i["opensci_sku"])
    return doc


def derive(path, document):
    mechanical = path / "mechanical.json"
    mechanical.write_bytes(canonical_mechanical_bytes(seal_mechanical_document(document)))
    return h.derive(path, mechanical=[str(mechanical)])


def test_separate_fork_owns_the_hole_and_bom_line(tmp_path):
    plan = derive(tmp_path, catalog())
    assert not h.codes(plan.head, "ERROR")
    parts = h.hardware(plan.head, "opt-1")
    fork, tube = parts["FORK_CLAMP"], parts["POST_HOLDER"]
    assert fork.placement.fixation and tube.placement.fixation is None
    assert fork.item_id in plan.head.status.evidence.preview_assumption_items
    assert parts["POST"].placement.settings[0].basis.value == "PREVIEW_ASSUMPTION"
    assert ap.check_plan(plan).status == plan.head.status
    package = ap.plan_preview(plan)
    assert len(package.scene.parts) == len(package.scene.mates) == 6
    assert tube.placement.support.parent_item_id == fork.placement.support.parent_item_id == plan.head.board_item_id
    line, = [l for l in ap.design_bom(plan)["lines"] if l["role"] == "FORK_CLAMP"]
    assert line["included_fasteners"] == [{"item_id": fork.item_id, "thread": "M6x1.0", "quantity": 1}]
    purchase, _ = ap.purchase_bom(plan)
    assert sum(r["quantity"] for r in purchase["lines"]) == 6
    old = list(fork.placement.fixation.board_holes[0])
    bad = plan.edit([{"op": "set_fixation", "item_id": fork.item_id, "hole": [0, 0]}]).revision
    slot, = [r for r in bad.item("opt-1").placement.ranges
             if r.kind.value == "SLOT_TRAVEL" and r.provided_by == fork.item_id]
    error, = h.finding(bad, "FIXATION_HOLE_INVALID")
    assert error.details["reason"] == "BEYOND_SLOT_TRAVEL" and error.item_ids == (fork.item_id,)
    assert error.details["range_id"] == slot.range_id and error.details["hole"] == [0, 0]
    assert "RANGE_EXCEEDED" not in h.codes(bad, "ERROR")
    assert bad.item(tube.item_id).placement.pose_in_lab == tube.placement.pose_in_lab
    restored = plan.edit([{"op": "set_fixation", "item_id": fork.item_id, "hole": old}]).revision
    assert not h.codes(restored, "ERROR")
    again = plan.edit([{"op": "rederive_chain", "item_id": "opt-1", "keep": [fork.item_id]}]).revision
    assert again.item(fork.item_id).placement.fixation and not h.codes(again, "ERROR")


def test_separate_fork_rejects_inconsistent_thread_or_recorded_offset(tmp_path):
    from os_optics.assembly_plan.interfaces import plan_findings

    plan = derive(tmp_path, catalog())
    fork = h.hardware(plan.head, "opt-1")["FORK_CLAMP"]
    fix = fork.placement.fixation
    for change in ({"thread": "M4"}, {"slot_offset_mm": fix.slot_offset_mm + 1}):
        placement = fork.placement.model_copy(update={"fixation": fix.model_copy(update=change)})
        items = tuple(i.model_copy(update={"placement": placement}) if i.item_id == fork.item_id else i
                      for i in plan.head.items)
        findings = plan_findings(plan.head.model_copy(update={"items": items}), plan.context())
        assert any(f.code.value == "FIXATION_HOLE_INVALID" and f.item_ids == (fork.item_id,) for f in findings)
        assert not any(f.code.value == "RANGE_EXCEEDED" for f in findings)


@pytest.mark.parametrize("issue", ["no_fork", "no_relief", "wrong_shoulder", "wrong_thread"])
def test_no_feasible_pair_has_no_fixation(tmp_path, issue):
    doc = catalog()
    fork = next(i for i in doc["identities"] if i["kind"] == "FORK_CLAMP")
    if issue == "no_fork":
        doc["identities"].remove(fork)
    elif issue == "no_relief":
        for post in doc["identities"]:
            post.pop("top_relief_mm", None)
    elif issue == "wrong_thread":
        fork.update(thread="M5")
    else:
        fork.update(shoulder_height_mm=4.)
    plan = derive(tmp_path, doc)
    assert not any(i.placement and i.placement.fixation for i in plan.head.items)
    assert not any(i.role.value == "FORK_CLAMP" for i in plan.head.items)
    assert plan.head.findings


def test_strict_schema_and_slot():
    doc = catalog()
    for key, bad in (("included", False), ("slot_width_mm", 6.), ("slot_end_mm", 43.)):
        trial = deepcopy(doc)
        next(i for i in trial["identities"] if i["kind"] == "FORK_CLAMP")[key] = bad
        with pytest.raises(MechanicalCatalogError):
            load_mechanical_catalog(canonical_mechanical_bytes(seal_mechanical_document(trial)))
    doc["schema_version"] = "1.0"
    with pytest.raises(MechanicalCatalogError):
        load_mechanical_catalog(canonical_mechanical_bytes(seal_mechanical_document(doc)))
