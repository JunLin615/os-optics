"""Run reviewed accessory cases through the native nominal assembly planners."""

from functools import partial
import json

from .component_project import catalog_optic
from .component_trials import TrialError
from .iris_plan import IrisPlanner
from .laser_clamp_plan import LaserClampPlanner
from .translation_stage_plan import _digest
from .tube_plan import TubePlanner

_TARGET = {
    "iris": "iris_sku",
    "laser_clamp": "clamp_sku",
    "lens_tube": "tube_sku",
    "tube_clamp": "clamp_sku",
}
_TUBE_FRAME = ("origin_mm", "axis", "translation_mm", "rotation_deg", "post_xy_mm")


def bind_project(entry, case, project, instance, optical):
    """Give the native solver the actual board-frame optic. Keep reviewed hardware and local contact data."""
    request = dict(case["request"], hole=None)
    if entry["kind"] == "iris":
        if instance is None:
            instance = case["project_component_id"]
        if not isinstance(instance, str) or not instance.strip():
            raise TrialError("PROJECT_INSTANCE_REQUIRED")
        pin = dict(project_sha256=_digest(project), instance=instance)
        condition = "PROJECT_CIRCULAR_STOP"
    elif entry["kind"] in ("lens_tube", "tube_clamp"):
        _, product, pin = catalog_optic(project, instance, optical, lens=True)
        # TubePlanner derives origin and axis from the prescription, including the reviewed flip.
        # Never apply the example's board transform twice or constrain the new post to its old XY.
        for field in _TUBE_FRAME:
            request.pop(field, None)
        request["optical_sku"] = product.optical_sku
        condition = "PROJECT_CATALOG_LENS"
    else:
        raise TrialError("COMPONENT_HAS_NO_PROJECT_TARGET")
    return dict(
        case,
        project=project,
        project_component_id=instance,
        request=request,
        conditions=[condition, "NOMINAL_CONTACT"],
    ), pin


def prepare(mechanical: bytes, optical: bytes, entry: dict, case: dict):
    """Bind one immutable catalog and target for all hole attempts. Recompute the fit on every call."""
    kind = entry.get("kind")
    project, instance = case.get("project"), case.get("project_component_id")
    if kind in ("lens_tube", "tube_clamp"):
        if not optical or (project is None) != (instance is None):
            raise ValueError("COMPONENT_TUBE_CATALOG_BINDING_REQUIRED")
        if project is not None:
            if not isinstance(project, dict) or any(k in case["request"] for k in _TUBE_FRAME):
                raise ValueError("COMPONENT_TUBE_CATALOG_BINDING_REQUIRED")
            catalog_optic(project, instance, optical, lens=True)
        raw = json.dumps(project, allow_nan=False).encode() if project is not None else None
        planner = TubePlanner(mechanical, optical, project=raw, instance=instance)
    elif kind in ("iris", "laser_clamp"):
        if not isinstance(project, dict) or not isinstance(instance, str) or not instance:
            raise ValueError("COMPONENT_PROJECT_BINDING_REQUIRED")
        raw = json.dumps(project, allow_nan=False).encode()
        planner = (IrisPlanner if kind == "iris" else LaserClampPlanner)(mechanical, raw, instance)
    else:
        raise ValueError("COMPONENT_ACCESSORY_SKU_MISMATCH")
    return partial(_derive, planner, entry, case)


def _laser_plan(planner, request):
    plan = planner.plan(request)
    # The general planner can report these as warnings. A reviewed case needs positive clearance.
    pose = plan["placement"]
    if pose["opening_clearance_mm"] <= 0 or pose["insertion_clearance_mm"] <= 0:
        raise ValueError("COMPONENT_LASER_CLEARANCE_REQUIRED")
    return plan


def _tube_plan(planner, request):
    if planner.component is not None and any(k in request for k in _TUBE_FRAME):
        raise ValueError("PROJECT_PRESCRIPTION_MISMATCH")
    plan = planner.derive(planner.request(request))
    pose = plan["placement"]
    fit = pose["fit"]
    if (fit["mode"] != "DUAL_RING" or fit["contact_status"] != "TWO_SIDED"
            or fit["required_ring_count"] != 2 or pose["head_clearance_mm"] <= 0
            or not fit["trial_clear_aperture_mm"] or "OPTICAL_PATH_BLOCKED" in fit["signals"]):
        raise ValueError("COMPONENT_TUBE_FIT_REQUIRED")
    return plan


def _derive(planner, entry, case, request):
    """Keep the native plan and digest intact, including all unresolved supply and fit assumptions."""
    kind, sku = entry.get("kind"), entry.get("sku")
    key = _TARGET.get(kind)
    if key is None or not sku or request.get(key) != sku:
        raise ValueError("COMPONENT_ACCESSORY_SKU_MISMATCH")
    if kind == "iris":
        plan = planner.derive(request)
    elif kind == "laser_clamp":
        plan = _laser_plan(planner, request)
    else:
        plan = _tube_plan(planner, request)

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


def solve(mechanical: bytes, optical: bytes, entry: dict, case: dict, request: dict) -> dict:
    return prepare(mechanical, optical, entry, case)(request)
