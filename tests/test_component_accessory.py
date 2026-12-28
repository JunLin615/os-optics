"""Nominal component dispatch, physical refusal controls and binding to the reviewed accessories."""

import json

import pytest

import derive_helpers as h
from os_optics.assembly_plan.component_accessory import solve
from os_optics.assembly_plan.iris_plan import IrisPlanner
from os_optics.assembly_plan.laser_clamp_plan import LaserClampPlanner
from os_optics.assembly_plan.mechanical import canonical_mechanical_bytes, seal_mechanical_document
from os_optics.assembly_plan.tube_plan import TubePlanner
from test_mechanical_laser_clamp import row as laser_row  # noqa: F401
from test_mechanical_lens_tube import trial_doc  # noqa: F401
from test_mechanical_tube_clamp import trial as tube_trial  # noqa: F401
from test_plan_iris import inputs, trial  # noqa: F401


def _extend(raw, *items):
    doc = json.loads(raw)
    doc["identities"].extend(items)
    doc["identities"].sort(key=lambda item: item["opensci_sku"])
    return canonical_mechanical_bytes(seal_mechanical_document(doc))


def _case(plan, project=None):
    return dict(request=plan["request"], project=project,
                project_component_id=plan["project"]["instance"] if project else None,
                required_accessories=plan["design_bom"]["accessories"])


def test_iris_requires_the_bound_stop_and_short_stud(inputs):  # noqa: F811
    raw, project, fields = inputs
    planner = IrisPlanner(raw, json.dumps(project).encode(), "IR")
    sku = planner.catalog.irises[0].identity
    case = _case(planner.derive(dict(fields, iris_sku=sku)), project)
    entry = dict(kind="iris", sku=sku)
    req = case["request"]
    result = solve(raw, b"", entry, case, req)
    assert planner.reopen(result) == result
    assert result["placement"]["opening_diameter_mm"] == 8
    assert result["placement"]["core_clearance_mm"] == pytest.approx(0.3225)
    assert result["purchase_bom"] == []
    with pytest.raises(ValueError, match="STUD_AXIAL_INTERFERENCE"):
        solve(raw, b"", entry, case, dict(req, stud_mode="REFERENCE", stud_length_mm=None, stud_projection_mm=None))
    with pytest.raises(ValueError, match="REQUIREMENTS_MISMATCH"):
        solve(raw, b"", entry, case, dict(req, stud_projection_mm=1.5))
    with pytest.raises(ValueError, match="PROJECT_BINDING_REQUIRED"):
        solve(raw, b"", entry, dict(case, project=None), req)
    with pytest.raises(ValueError, match="SKU_MISMATCH"):
        solve(raw, b"", dict(entry, sku=fields["post_sku"]), case, req)


def test_laser_requires_two_spacers_and_clearance(inputs, laser_row):  # noqa: F811
    raw, project, fields = inputs
    raw = _extend(raw, laser_row)
    source = h.project().payload()["components"][0]
    position = source["nominal_pose"]["position_mm"] = [283, 137.5, 87]
    project["components"].append(source)
    planner = LaserClampPlanner(raw, json.dumps(project).encode(), source["instance_id"])
    entry = dict(kind="laser_clamp", sku=laser_row["opensci_sku"])
    req = dict(clamp_sku=entry["sku"], board_sku=fields["board_sku"], spacer_height_mm=25, spacer_diameter_mm=16,
               sections=[dict(start_mm=0, end_mm=160, diameter_mm=40, grippable=True)])
    case = _case(planner.plan(req), project)
    result = solve(raw, b"", entry, case, req)
    assert planner.reopen(result) == result
    assert result["design_bom"]["accessories"][0]["quantity"] == 2
    assert result["placement"]["board_clearance_mm"] == pytest.approx(5.3404)
    assert result["purchase_bom"] == []
    with pytest.raises(ValueError, match="LASER_CLEARANCE_REQUIRED"):
        solve(raw, b"", entry, case, dict(req, sections=[dict(req["sections"][0], diameter_mm=60)]))
    position[2] -= 25
    with pytest.raises(ValueError, match="BOARD_INTERFERENCE"):
        solve(raw, b"", entry, case, dict(req, spacer_height_mm=0))


def test_tube_and_clamp_share_the_same_two_ring_plan(inputs, tube_trial, trial_doc):  # noqa: F811
    raw, _, fields = inputs
    clamp = tube_trial[2]
    clamp.update(clamp_inner_diameter_mm=30.5, centre_height_mm=25.4)
    tube = next(item for item in trial_doc["identities"] if item["kind"] == "LENS_TUBE")
    raw = _extend(raw, clamp, tube)
    optical = h.OPTICAL_FIXTURE.read_bytes()
    planner = TubePlanner(raw, optical)
    fields = {key: value for key, value in fields.items() if key.endswith("_sku")}
    req = planner.request(dict(fields, optical_sku=h.project().components[1].product.optical_sku,
                               tube_sku=tube["opensci_sku"], clamp_sku=clamp["opensci_sku"],
                               origin_mm=[101.49960159204453, 112.5, 117.6], center_mm=12.7, a_mm=3))
    case = _case(planner.derive(req))
    req = case["request"]
    entry = dict(kind="tube_clamp", sku=req["clamp_sku"])
    result = solve(raw, optical, entry, case, req)
    assert solve(raw, optical, dict(kind="lens_tube", sku=req["tube_sku"]), case, req) == planner.reopen(result)
    assert result["placement"]["fit"]["assumed_added_ring_count"] == 1
    assert result["design_bom"]["accessories"][-1]["basis"] == "SECOND_RING_ADDED_FOR_TRIAL"
    assert result["purchase_bom"] == []
    with pytest.raises(ValueError, match="REQUIREMENTS_MISMATCH"):
        solve(raw, optical, entry, dict(case, required_accessories=case["required_accessories"][:-1]), req)
    with pytest.raises(ValueError, match="SKU_MISMATCH"):
        solve(raw, optical, entry, dict(case, request=dict(req, tube_sku="OTHER")), req)
    for patch, refusal in [({"remove_stud": False}, "STUD_NOT_REMOVED"),
                           ({"head_height_mm": 8}, "SCREW_INTERFERENCE"),
                           ({"end_keepouts_mm": [10, 10]}, "NO_CLAMP_INTERVAL")]:
        with pytest.raises(ValueError, match=refusal):
            solve(raw, optical, entry, case, req | patch)
