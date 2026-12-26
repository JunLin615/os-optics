"""Output boundaries for the general plan's observation-bound translation stage."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from test_mechanical_translation_stage import VARIANTS, catalog_bytes, stage_row

from os_optics.assembly_plan.bom import design_bom, purchase_bom
from os_optics.assembly_plan.contract import (
    AssemblyPlanError, ItemIdentityKindV1, ItemRoleV1, PlacementV1, PlanStatusV1, ProjectBindingV1, StagePlacementV1,
    StageRequestV1, SupplyV1,
)
from os_optics.assembly_plan.kernel.catalog import KernelCatalog
from os_optics.assembly_plan.kernel.translation_stage import place_translation_stage
from os_optics.assembly_plan.mechanical import MechanicalSources
from os_optics.assembly_plan.projection import project_plan_package
from os_optics.viewer.model import view_document
from os_optics.viewer.translation_stage import plan_translation_stage_scene


def _item(item_id, role, sku, *, selected):
    return SimpleNamespace(
        item_id=item_id, role=role, quantity=1, supply=SupplyV1.OPENSCI, supply_reason=None,
        identity=SimpleNamespace(kind=ItemIdentityKindV1.OS_MECH, opensci_sku=sku, display_name=sku,
                                 display_name_zh_cn=None),
        purchase=SimpleNamespace(selected=selected, quantity=int(selected), spare_units=0),
    )


@pytest.fixture
def plan_inputs():
    mechanical = MechanicalSources.of(catalog_bytes(stage_row(VARIANTS[1])))
    stage = _item("stg-1", ItemRoleV1.TRANSLATION_STAGE, "OS-MECH-STAGE-XY-T25", selected=False)
    board = _item("brd-1", ItemRoleV1.BREADBOARD, "OS-MECH-TEST-BREADBOARD-300X300-M6G25", selected=True)
    project = SimpleNamespace(content_hash=lambda: "a" * 64, observations=(SimpleNamespace(observation_id="P"),))
    binding = ProjectBindingV1.model_validate_json(json.dumps({
        "project_hash": {"profile": "osc1", "subject": "project", "digest": project.content_hash()},
        "design_intent": "LAB_ASSEMBLY",
    }))
    revision = SimpleNamespace(
        items=(board, stage), board_item_id=board.item_id, plan_id="plan", revision=1, content_digest="revision",
        bindings=SimpleNamespace(project=binding),
        derive_options=SimpleNamespace(translation_stage=StageRequestV1(
            observation_id="P", board_sku=board.identity.opensci_sku, payload="VIRTUAL_PLATE_50X50X8",
            required_normal="+Z", local_axes=("X", "Y"),
        )),
    )
    return revision, SimpleNamespace(project=project, mechanical=mechanical), stage, board


def test_stage_is_design_hardware_and_refuses_purchase_and_legacy_projection(plan_inputs):
    revision, _, stage, board = plan_inputs
    design = design_bom(revision)
    assert "configuration_id" not in design["plan"]
    lines = design["lines"]
    assert [(line["role"], line["item_ids"], line["opensci_sku"]) for line in lines] == [
        ("BREADBOARD", ["brd-1"], board.identity.opensci_sku),
        ("TRANSLATION_STAGE", ["stg-1"], stage.identity.opensci_sku),
    ]
    for version in ("1", "2"):
        with pytest.raises(AssemblyPlanError) as exc:
            purchase_bom(revision, schema_version=version)
        assert exc.value.details == {"reason": "TRANSLATION_STAGE_NOT_PURCHASABLE", "item_ids": ["stg-1"]}
    with pytest.raises(AssemblyPlanError) as exc:
        project_plan_package(revision, None)
    assert exc.value.details == {"reason": "TRANSLATION_STAGE_NOT_PROJECTABLE", "item_ids": ["stg-1"]}


def test_native_stage_plan_view_renders_saved_motion(plan_inputs):
    revision, context, stage, board = plan_inputs
    catalog = KernelCatalog.from_sources(context.mechanical)
    context.design_bom = design_bom(revision)
    revision.status = PlanStatusV1.model_validate({
        "state": "INCOMPLETE",
        "counts": {"error": 0, "unknown": 1, "warning": 0, "info": 0},
        "optics_results": "NOT_RUN",
        "evidence": {"preview_assumption_items": [stage.item_id]},
        "purchase": {"selected_lines": 1, "excluded_items": 1, "unresolved_items": 0},
    })

    def view(position):
        placement = place_translation_stage(
            catalog, stage_sku=stage.identity.opensci_sku, board_sku=board.identity.opensci_sku,
            holes=[[6, 4], [6, 6], [8, 4], [8, 6]], payload="VIRTUAL_PLATE_50X50X8",
            positions_mm={"upper": position}, reference_from_min_mm={"upper": 12.5}, yaw_deg=0,
        )

        directions = {"lower": [1., 0., 0.], "upper": [0., 1., 0.]}
        stage.stage = StagePlacementV1.model_validate_json(json.dumps({
            **placement, "directions_mm": directions, "local_directions": directions,
        }))
        stage.placement = PlacementV1.model_validate({
            "pose_in_lab": {"position_mm": stage.stage.base_mm, "quaternion_wxyz": (1., 0., 0., 0.)},
            "assembly_order": 2,
        })
        scene = plan_translation_stage_scene(revision, context)
        return scene, {part.part_id: part.meshes[0].positions for part in scene.parts}

    initial, before = view(0.)
    moved, after = view(3.)
    for fixed in ("brd-1", "stg-1", "stg-1.slide.lower"):
        np.testing.assert_array_equal(after[fixed], before[fixed])
    for carried in ("stg-1.slide.upper", "stg-1.payload"):
        delta = np.array([0., 3., 0.])
        np.testing.assert_allclose(after[carried] - before[carried], np.broadcast_to(delta, after[carried].shape))
    assert moved.markers[0].marker_id == "P"
    assert moved.markers[0].facts["part_id"] == "stg-1.payload"
    np.testing.assert_allclose(moved.markers[0].position - initial.markers[0].position, [0., 3., 0.])
    document = view_document(moved)
    assert document["identity"]["observation_id"] == "P"
    assert document["identity"]["plan_state"] == "INCOMPLETE"
    assert document["identity"]["view_scope"] == "stage_component"
    assert document["identity"]["plan_digest"] == revision.content_digest
    stage_line, = (line for line in context.design_bom["lines"] if stage.item_id in line["item_ids"])
    facts_by_id = {part["id"]: part["facts"] for part in document["parts"]}
    for part_id in ("stg-1", "stg-1.slide.lower", "stg-1.slide.upper"):
        assert facts_by_id[part_id]["item_id"] == stage.item_id
        assert facts_by_id[part_id]["design_bom_line"] == stage_line["line_id"]
        assert facts_by_id[part_id]["supply"] == stage_line["supply"]
    assert "design_bom_line" not in facts_by_id["stg-1.payload"]
