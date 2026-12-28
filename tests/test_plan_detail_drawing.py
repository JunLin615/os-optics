"""The detail (3.2) and the drawing (4.3) of a local assembly plan revision (``os_optics.assembly_plan.detail`` /
``drawing``): the fixed dimension rule table over the plan's package, the provenance cross-check, the delivery /
diagnostic / refusal matrix, the design BOM legend with supply rows, the "Assembly drawing of your design" wording in
English and Simplified Chinese, the written files and byte determinism. Every drawing generated here also passes the
build-time output text gate and the output verifier (tests/conftest.py). Synthetic data only."""

from __future__ import annotations

import copy
from dataclasses import replace

import pytest

import plan_projection_fixture as fx
from drawing_helpers import metadata, svg_tree
from os_optics._vendor.shared_contracts.assembly_detail import detail_file_bytes, load_assembly_detail
from os_optics.assembly_drawing import AssemblyDrawingError, generate_assembly_drawing, verify_assembly_drawing
from os_optics.assembly_drawing.errors import DrawingErrorCode
from os_optics.assembly_drawing.generate import drawing_output_files, unrelated_output_entries
from os_optics.assembly_plan import findings as f
from os_optics.assembly_plan.contract import (AssemblyPlanError, AssemblyPlanErrorCode, FindingBasisV1, FindingCheckV1,
                                              FindingSourceV1, PlanFindingCodeV1)
from os_optics.assembly_plan.detail import (ANCHOR_ITEMS_LIMIT, NOTHING_TO_DIMENSION_MESSAGE, assembly_detail_dimensions,
                                           project_plan_detail, setting_bases_of)
from os_optics.assembly_plan.drawing import (EXIT_DIAGNOSTIC, EXIT_DRAWING, PREVIEW_ARCHIVE_NAME, blocking_findings,
                                            drawability, plan_drawing)
from os_optics.assembly_plan.projection import project_plan


@pytest.fixture(scope="module")
def reference():
    rev = fx.revision()
    ctx = fx.context(rev)
    return rev, ctx, project_plan(rev, ctx).package


def _intruding() -> tuple:
    data = fx.with_declared_envelope(fx.content())
    fx.item(data, "env-1")["placement"]["pose_in_lab"]["position_mm"] = [fx.LENS_AT[0] + fx.LENS_HALF_THICKNESS,
                                                                         fx.LENS_AT[1] + 15.0, 0.0]
    rev = fx.revision(data)
    return rev, fx.context(rev)


# ------------------------------------------------------------------------------------------------ detail


def test_the_rule_table_dimensions_the_chain(reference):
    _, _, package = reference
    kinds = [(d.kind.value, d.subject_part_ref, d.axis.value) for d in assembly_detail_dimensions(package.scene)]
    assert kinds == [("FIXATION_HOLE_POSITION", "hld-1", "WORLD_X"), ("FIXATION_HOLE_POSITION", "hld-1", "WORLD_Y"),
                     ("FIXATION_OFFSET", "hld-1", "WORLD_X"), ("INSERTION_DEPTH", "pst-1", "WORLD_Z"),
                     ("OPTICAL_AXIS_HEIGHT", "opt-1", "WORLD_Z"), ("OPTIC_BOARD_POSITION", "opt-1", "WORLD_X"),
                     ("OPTIC_BOARD_POSITION", "opt-1", "WORLD_Y"), ("EXTERNAL_SOURCE_STANDOFF", "opt-1", "WORLD_X")]


def test_the_detail_verifies_and_measures_the_plan(reference):
    rev, ctx, package = reference
    detail = project_plan_detail(package, rev, ctx)
    verified = load_assembly_detail(detail_file_bytes(detail), package)
    values = {d.kind.value + ":" + d.axis.value: verified.measured[d.dim_ref].value_mm for d in detail.dimensions}
    assert values["OPTICAL_AXIS_HEIGHT:WORLD_Z"] == pytest.approx(fx.LENS_AT[2])
    assert values["INSERTION_DEPTH:WORLD_Z"] == pytest.approx(20.0)  # post bottom -> bore top
    assert values["FIXATION_OFFSET:WORLD_X"] == pytest.approx(fx.SLOT_OFFSET)
    assert detail.customer_supplied_models == ()
    assert setting_bases_of(rev)[("pst-1", "INSERTION_DEPTH")] == "RESOLVED"


def test_a_package_of_another_revision_or_basis_is_refused(reference):
    rev, ctx, package = reference
    data = fx.content()
    fx.item(data, "pst-1")["placement"]["settings"][0]["basis"] = "PREVIEW_ASSUMPTION"
    other = fx.revision(data)
    with pytest.raises(AssemblyPlanError) as caught:
        project_plan_detail(package, other, ctx)  # the package is of another plan digest
    assert caught.value.code is AssemblyPlanErrorCode.PLAN_DIR_INCONSISTENT
    forged = other.model_copy(update={"content_digest": rev.content_digest})  # same digest, other setting basis
    with pytest.raises(AssemblyPlanError) as caught:
        project_plan_detail(package, forged, ctx)
    assert caught.value.details["code"] == "DETAIL_PROVENANCE_MISMATCH"


def _anchor_content() -> dict:
    """The reference revision with its lens customer-owned and placed as an anchor: the scene holds only the board."""

    data = fx.content()
    lens = fx.item(data, "opt-1")
    lens.update({"mounting": "ANCHOR", "supply": "CUSTOMER_OWNED", "supply_reason": "CUSTOMER_OWNED",
                 "purchase": {"selected": False, "quantity": 0, "spare_units": 0},
                 "envelope": {"shape": "CYLINDER", "basis": "CATALOG_DESIGN_GEOMETRY", "diameter_mm": 25.4, "z_min_mm": -2.0,
                              "z_max_mm": 2.0}})
    lens["placement"] = {"pose_in_lab": lens["placement"]["pose_in_lab"], "assembly_order": 1}
    data["items"] = [i for i in data["items"] if i["item_id"] not in ("mnt-1", "pst-1", "hld-1")]
    data["links"] = []
    return data


def _anchor_only() -> tuple:
    rev = fx.revision(_anchor_content())
    return rev, fx.context(rev)


def test_a_customer_owned_anchor_optic_names_its_catalog_model():
    rev, ctx = _anchor_only()
    package = project_plan(rev, ctx).package
    anchor = next(a for a in package.scene.beam_reference.design_anchors if a.instance_id == "L1")
    assert anchor.customer_supply.reason.value == "CUSTOMER_OWNED" and anchor.customer_supply.opensci_sku == fx.LENS_SKU
    assert anchor.customer_supply.reserved_envelope.basis == "CATALOG_DESIGN_GEOMETRY"
    # a board alone has nothing to dimension: a refusal of its own, not a findings refusal
    with pytest.raises(AssemblyPlanError) as caught:
        project_plan_detail(package, rev, ctx)
    error = caught.value
    assert error.code is AssemblyPlanErrorCode.DRAWING_NOTHING_TO_DIMENSION
    details = error.details
    assert details["code"] == "DETAIL_NOTHING_TO_DIMENSION" and details["reason"] == "NO_MOUNTED_PART"
    assert details["remedy"] == "SET_SUPPLY_OPENSCI"
    assert details["scene_parts"] == ["brd-1"] and details["board_item_id"] == "brd-1"
    lens = next(a for a in details["anchor_items"] if a["item_id"] == "opt-1")
    assert lens == {"item_id": "opt-1", "role": "OPTIC", "design_instance_id": "L1", "supply": "CUSTOMER_OWNED",
                    "supply_reason": "CUSTOMER_OWNED"}
    assert details["anchor_items_total"] == len(details["anchor_items"]) == len(rev.items) - 1
    assert [a["item_id"] for a in details["anchor_items"]] == sorted(a["item_id"] for a in details["anchor_items"])
    assert details["mountable"] == [{"item_id": "opt-1", "ops": [{"op": "set_supply", "item_id": "opt-1", "supply": "OPENSCI"}]}]
    assert "findings" not in details and error.as_dict()["code"] == "DRAWING_NOTHING_TO_DIMENSION"


def test_a_scene_with_a_holder_but_no_dimensionable_feature(reference):
    from os_optics.assembly import validate_assembly_layout

    rev, ctx, package = reference
    # Synthetic scene: a board and a holder without a fixation hole or a post.
    parts = (package.scene.part("brd-1"), package.scene.part("hld-1"))
    scene = package.scene.model_copy(update={"parts": parts, "fixations": (), "settings": ()})
    assert assembly_detail_dimensions(scene) == ()
    with pytest.raises(AssemblyPlanError) as caught:
        project_plan_detail(replace(package, scene=scene), rev, ctx)
    error = caught.value
    assert error.code is AssemblyPlanErrorCode.DRAWING_NOTHING_TO_DIMENSION
    assert error.details["reason"] == "NO_DIMENSIONABLE_FEATURE"
    assert error.details["scene_parts"] == ["brd-1", "hld-1"]
    assert error.message != NOTHING_TO_DIMENSION_MESSAGE
    assert error.details["remedy"] is None
    projection = replace(project_plan(rev, ctx), package=replace(package, scene=scene))
    assert drawability(rev, ctx, projection, validate_assembly_layout(package)) == {
        "drawable": False, "drawing_refusal": error.code.value, "drawing_reason": "NO_DIMENSIONABLE_FEATURE", "remedy": None}


@pytest.mark.parametrize("hole", [(4097, 0), (0, 4097)])
def test_drawability_refuses_a_hole_outside_the_detail_contract(reference, hole):
    from os_optics.assembly import validate_assembly_layout

    rev, ctx, package = reference
    # A preview can address more board holes than a detail point can represent.
    fixation = package.scene.fixations[0].model_copy(update={"board_holes": (hole,)})
    scene = package.scene.model_copy(update={"fixations": (fixation,)})
    projection = replace(project_plan(rev, ctx), package=replace(package, scene=scene))
    with pytest.raises(AssemblyDrawingError) as caught:
        project_plan_detail(projection.package, rev, ctx)
    assert caught.value.code is DrawingErrorCode.DETAIL_DIMENSION_INVALID
    assert drawability(rev, ctx, projection, validate_assembly_layout(package)) == {
        "drawable": False, "drawing_refusal": "DETAIL_DIMENSION_INVALID"}


def test_only_the_anchor_list_is_truncated():
    data = fx.with_declared_envelope(_anchor_content())
    envelope = fx.item(data, "env-1")
    data["items"].extend({**envelope, "item_id": f"env-{i}"} for i in range(2, 65))
    data["items"].sort(key=lambda item: item["item_id"])
    data["id_counters"]["env"] = 64
    rev = fx.revision(data)
    ctx = fx.context(rev)
    with pytest.raises(AssemblyPlanError) as caught:
        project_plan_detail(project_plan(rev, ctx).package, rev, ctx)
    assert caught.value.code is AssemblyPlanErrorCode.DRAWING_NOTHING_TO_DIMENSION
    details = caught.value.details
    ids = sorted(item.item_id for item in rev.items if item.is_anchor)
    assert details["anchor_items_total"] == len(ids) == 66
    assert ANCHOR_ITEMS_LIMIT == 64
    assert [item["item_id"] for item in details["anchor_items"]] == ids[:ANCHOR_ITEMS_LIMIT]
    # The mountable optic sorts after the 64 listed anchors.
    assert ids[-1] == "opt-1"
    assert [item["item_id"] for item in details["mountable"]] == ["opt-1"]
    assert details["remedy"] == "SET_SUPPLY_OPENSCI"


def test_an_anchor_optic_the_derivation_could_not_mount_is_not_mountable():
    """A context without the kernel's catalog (the plain-values context) falls back to the revision's derivation: an
    optic with a ``MOUNT_NOT_FOUND`` finding is not offered for mounting; another optic of the same plan still is."""

    rev, ctx = _anchor_only()
    package = project_plan(rev, ctx).package
    for item_ids, expected in ((("opt-1",), []), (("cmp-1",), ["opt-1"])):
        finding = f.make_finding(PlanFindingCodeV1.MOUNT_NOT_FOUND, item_ids=item_ids, check=FindingCheckV1.DERIVE,
                                 source=FindingSourceV1.DERIVE, details={"near_misses": []})
        demoted = rev.model_copy(update={"findings": (finding,)})
        with pytest.raises(AssemblyPlanError) as caught:
            project_plan_detail(package, demoted, ctx)
        assert caught.value.code is AssemblyPlanErrorCode.DRAWING_NOTHING_TO_DIMENSION
        assert [entry["item_id"] for entry in caught.value.details["mountable"]] == expected


# ------------------------------------------------------------------------------------------------ drawing


def test_the_detailed_drawing_of_your_design(reference, tmp_path, capsys):
    import json

    from os_optics.cli import main

    rev, ctx, _ = reference
    outcome = plan_drawing(rev, tmp_path / "out", context=ctx)
    assert outcome.exit_code == EXIT_DRAWING and outcome.drawing.delivery_ready
    assert sorted(p.name for p in outcome.written) == sorted(outcome.files())
    assert {p.name for p in (tmp_path / "out").iterdir()} == {"assembly-detail.json", "assembly_drawing.pdf", "assembly_drawing.svg",
                                                             "drawing_manifest.json", "drawing_result.json", PREVIEW_ARCHIVE_NAME}
    # the package and the detail lie beside the drawing files
    assert verify_assembly_drawing(drawing_output_files(tmp_path / "out", known_only=True)) == ()
    assert unrelated_output_entries(tmp_path / "out") == ["assembly-detail.json", PREVIEW_ARCHIVE_NAME]
    assert main(["assembly", "verify-drawing", str(tmp_path / "out")]) == 0
    assert json.loads(capsys.readouterr().out)["warnings"] == []
    (tmp_path / "out" / "extra.txt").write_text("extra")
    assert main(["assembly", "verify-drawing", str(tmp_path / "out")]) == 0
    assert json.loads(capsys.readouterr().out)["warnings"] == ["extra.txt: not a drawing file, ignored"]
    svg = outcome.drawing.files["assembly_drawing.svg"]
    root = svg_tree(svg)
    meta = metadata(root)
    assert meta["schema_version"] == "4.3" and meta["plan_id"] == rev.plan_id and meta["commercial_resolution_id"] is None
    assert b"Assembly drawing of your design" in svg and b"Customer Purchase BOM" not in svg
    assert b'data-source="DESIGN_BOM"' in svg and b'data-supply="OPENSCI"' in svg
    assert b"generated on your device from your assembly plan" in svg
    assert outcome.summary()["schema_version"] == "4.3"


def test_the_chinese_sheet(reference):
    rev, ctx, _ = reference
    outcome = plan_drawing(rev, None, context=ctx, locale="zh-CN")
    svg = outcome.drawing.files["assembly_drawing.svg"].decode("utf-8")
    assert "您的设计的装配图" in svg and "设计物料清单" in svg and "客户采购清单" not in svg


def test_the_drawing_is_deterministic(reference):
    rev, ctx, _ = reference
    first = plan_drawing(rev, None, context=ctx)
    second = plan_drawing(fx.revision(), None, context=fx.context(fx.revision()))
    assert first.files() == second.files()


def test_a_failed_layout_check_is_refused_or_drawn_as_a_diagnostic_sheet(monkeypatch):
    from os_optics.assembly_drawing.sheet import LayoutError, SheetBuilder

    rev, ctx = _intruding()
    with pytest.raises(AssemblyDrawingError) as caught:
        plan_drawing(rev, None, context=ctx)
    assert caught.value.code is DrawingErrorCode.DRAWING_REFUSED_VALIDATION_FAILED
    outcome = plan_drawing(rev, None, context=ctx, diagnostic=True)
    assert outcome.exit_code == EXIT_DIAGNOSTIC and outcome.drawing.result.drawing_status.value == "DIAGNOSTIC_VALIDATION_FAILED"
    assert drawability(rev, ctx, project_plan(rev, ctx), outcome.validation) == {
        "drawable": False, "drawing_refusal": caught.value.code.value, "diagnostic_available": True}
    assert outcome.drawing.result.schema_version == "4.3"

    def no_sheet(self):
        raise LayoutError("no supported sheet")

    monkeypatch.setattr(SheetBuilder, "_balloon_all_parts", no_sheet)
    assert drawability(rev, ctx, project_plan(rev, ctx), outcome.validation) == {
        "drawable": False, "drawing_refusal": caught.value.code.value}
    with pytest.raises(AssemblyDrawingError) as diagnostic:
        plan_drawing(rev, None, context=ctx, diagnostic=True)
    assert diagnostic.value.code is DrawingErrorCode.LAYOUT_DOES_NOT_FIT


def test_plan_findings_outside_the_layout_check_require_diagnostic(reference):
    rev, ctx, _ = reference
    error = f.make_finding(PlanFindingCodeV1.HEIGHT_NOT_REACHABLE, item_ids=("opt-1", "pst-1"), check=FindingCheckV1.PLAN_INTERFACES,
                           basis=FindingBasisV1.FACT, source=FindingSourceV1.CHECK, details={"reachable_axis_height_mm": 100.0})
    assert blocking_findings([error]) == [error]
    with pytest.raises(AssemblyPlanError) as caught:
        plan_drawing(rev, None, context=ctx, findings=[error])
    assert caught.value.code is AssemblyPlanErrorCode.PLAN_HAS_FINDINGS
    outcome = plan_drawing(rev, None, context=ctx, diagnostic=True, findings=[error])
    assert outcome.exit_code == 2
    assert outcome.drawing.result.validation.plan_findings[0].item_ids == ("opt-1", "pst-1")
    with pytest.raises(AssemblyDrawingError, match="blocking plan findings"):
        generate_assembly_drawing(outcome.package, detail_file_bytes(outcome.detail), design_bom=ctx.design_bom)


def test_unknown_plan_check_does_not_turn_a_passed_layout_into_a_detailed_drawing(reference):
    rev, ctx, _ = reference
    unknown = f.make_finding(PlanFindingCodeV1.LAYOUT_NOT_EVALUATED, item_ids=("pst-1",), check=FindingCheckV1.PLAN_LAYOUT,
                             source=FindingSourceV1.CHECK, details={"reason": "COLLISION_GEOMETRY_UNVERIFIED"})
    outcome = plan_drawing(rev, context=ctx, diagnostic=True, findings=[unknown])
    assert outcome.exit_code == 2
    assert outcome.validation.status.value == "PASS"
    assert outcome.drawing.result.drawing_status.value == "DIAGNOSTIC_VALIDATION_INCOMPLETE"


def test_nothing_to_dimension_is_refused_with_its_own_code_in_both_modes(tmp_path):
    rev, ctx = _anchor_only()
    for diagnostic in (False, True):
        out = tmp_path / f"out-{diagnostic}"
        with pytest.raises(AssemblyPlanError) as caught:
            plan_drawing(rev, out, context=ctx, diagnostic=diagnostic)
        assert caught.value.code is AssemblyPlanErrorCode.DRAWING_NOTHING_TO_DIMENSION
        assert caught.value.code is not AssemblyPlanErrorCode.PLAN_HAS_FINDINGS
        assert caught.value.details["reason"] == "NO_MOUNTED_PART" and not out.exists()  # nothing written


def test_blocking_findings_come_before_nothing_to_dimension():
    rev, ctx = _anchor_only()
    error = f.make_finding(PlanFindingCodeV1.HEIGHT_NOT_REACHABLE, item_ids=("opt-1", "brd-1"), check=FindingCheckV1.PLAN_INTERFACES,
                           basis=FindingBasisV1.FACT, source=FindingSourceV1.CHECK, details={"reachable_axis_height_mm": 100.0})
    with pytest.raises(AssemblyPlanError) as caught:
        plan_drawing(rev, None, context=ctx, findings=[error])
    assert caught.value.code is AssemblyPlanErrorCode.PLAN_HAS_FINDINGS
    with pytest.raises(AssemblyPlanError) as caught:
        plan_drawing(rev, None, context=ctx, diagnostic=True, findings=[error])
    assert caught.value.code is AssemblyPlanErrorCode.DRAWING_NOTHING_TO_DIMENSION


def test_a_local_package_is_drawn_only_with_its_own_design_bom(reference):
    rev, ctx, package = reference
    detail = detail_file_bytes(project_plan_detail(package, rev, ctx))
    for bom in (None, {**ctx.design_bom, "bom_digest": "0" * 64}):
        with pytest.raises(AssemblyDrawingError) as caught:
            generate_assembly_drawing(package, detail, design_bom=bom)
        assert caught.value.code is DrawingErrorCode.MISSING_REQUIRED_FACT
    bom = copy.deepcopy(ctx.design_bom)
    drawing = generate_assembly_drawing(package, detail, design_bom=bom)
    assert drawing.result.parts_legend.source == "DESIGN_BOM"


def test_user_hardware_is_listed_on_drawing():
    rev = fx.revision(fx.with_user_post(fx.content()))
    # This synthetic swap leaves the shorter post separated from its mount.
    outcome = plan_drawing(rev, None, context=fx.context(rev, user=True), diagnostic=True)
    assert outcome.exit_code == 2 and any(i.code.value == "SUPPORT_GEOMETRY_SEPARATED" for i in outcome.validation.issues)
    assert any(row.opensci_sku.startswith("USER-MECH-") for row in outcome.drawing.result.parts_legend.rows)
