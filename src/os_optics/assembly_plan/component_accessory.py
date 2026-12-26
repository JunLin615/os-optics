"""Run reviewed accessory cases through the native nominal assembly planners."""

import json

from .iris_plan import IrisPlanner
from .laser_clamp_plan import LaserClampPlanner
from .tube_plan import TubePlanner

_TARGET = {
    "iris": "iris_sku",
    "laser_clamp": "clamp_sku",
    "lens_tube": "tube_sku",
    "tube_clamp": "clamp_sku",
}


def _project_plan(mechanical: bytes, kind: str, case: dict, request: dict) -> dict:
    project, instance = case.get("project"), case.get("project_component_id")
    if not isinstance(project, dict) or not isinstance(instance, str) or not instance:
        raise ValueError("COMPONENT_PROJECT_BINDING_REQUIRED")
    raw = json.dumps(project, allow_nan=False).encode()
    if kind == "iris":
        return IrisPlanner(mechanical, raw, instance).derive(request)

    plan = LaserClampPlanner(mechanical, raw, instance).plan(request)
    # The general planner can report these as warnings. A reviewed case needs positive clearance.
    pose = plan["placement"]
    if pose["opening_clearance_mm"] <= 0 or pose["insertion_clearance_mm"] <= 0:
        raise ValueError("COMPONENT_LASER_CLEARANCE_REQUIRED")
    return plan


def _tube_plan(mechanical: bytes, optical: bytes, case: dict, request: dict) -> dict:
    if case.get("project") is not None or case.get("project_component_id") is not None or not optical:
        raise ValueError("COMPONENT_TUBE_CATALOG_BINDING_REQUIRED")
    planner = TubePlanner(mechanical, optical)
    plan = planner.derive(planner.request(request))
    pose = plan["placement"]
    fit = pose["fit"]
    if (fit["mode"] != "DUAL_RING" or fit["contact_status"] != "TWO_SIDED"
            or fit["required_ring_count"] != 2 or pose["head_clearance_mm"] <= 0):
        raise ValueError("COMPONENT_TUBE_FIT_REQUIRED")
    return plan


def solve(mechanical: bytes, optical: bytes, entry: dict, case: dict, request: dict) -> dict:
    """Keep the native plan and digest intact, including all unresolved supply and fit assumptions."""
    kind, sku = entry.get("kind"), entry.get("sku")
    key = _TARGET.get(kind)
    if key is None or not sku or request.get(key) != sku:
        raise ValueError("COMPONENT_ACCESSORY_SKU_MISMATCH")
    if kind in ("iris", "laser_clamp"):
        plan = _project_plan(mechanical, kind, case, request)
    else:
        plan = _tube_plan(mechanical, optical, case, request)

    if plan["scope"] != "NOMINAL_ONLY" or plan["purchase_bom"] != []:
        raise ValueError("COMPONENT_NOMINAL_ONLY")
    # A clamp and each of its compatible tubes can be selected independently.
    # Check the whole pairing and its supports, even when the selected SKU is unchanged.
    pose = plan["placement"]
    if pose[key] != sku or any(
        not value or pose.get(field) != value
        for field, value in case["request"].items() if field.endswith("_sku")
    ):
        raise ValueError("COMPONENT_ACCESSORY_SKU_MISMATCH")
    if plan["design_bom"]["accessories"] != case.get("required_accessories"):
        raise ValueError("COMPONENT_ACCESSORY_REQUIREMENTS_MISMATCH")
    return plan
