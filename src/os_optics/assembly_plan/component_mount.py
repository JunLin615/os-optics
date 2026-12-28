"""Solve a reviewed virtual mount case from an in-memory component library."""

import json

from .clear_edge import ClearEdgePlanner
from .gimbal import GimbalPlanner
from .rectangular_filter import RectangularFilterPlanner
from .self_centering import SelfCenteringPlanner
from .three_point import ThreePointPlanner
from .translation_stage_plan import _digest, _encode

_PLANNERS = {
    "gimbal": GimbalPlanner,
    "clear_edge": ClearEdgePlanner,
    "three_point": ThreePointPlanner,
    "self_centering": SelfCenteringPlanner,
    "rectangular_filter": RectangularFilterPlanner,
}


def solve(mechanical: bytes, optical: bytes, entry: dict, case: dict, request: dict) -> dict:
    """Recompute the selected pose. The caller authenticates the library and selects the exact request.

    These trials bind a free observation, so no optical product from the supplied catalog is selected.
    A blocked case can still be reproduced for mechanical diagnosis. It is never a usable beam path.
    """
    sku = entry.get("sku")
    if not sku or sku != request.get("sku") or sku != case["request"].get("sku"):
        raise ValueError("MOUNT_CASE_SKU_MISMATCH")
    kind = entry.get("kind")
    if kind not in _PLANNERS:
        raise ValueError("UNKNOWN_COMPONENT_MOUNT")
    project = case.get("project")
    if not isinstance(project, dict) or _digest(project) != case.get("project_sha256"):
        raise ValueError("MOUNT_PROJECT_DIGEST_MISMATCH")
    path = case.get("optical_path_status")
    if path not in ("UNVERIFIED", "BLOCKED"):
        raise ValueError("INVALID_MOUNT_OPTICAL_PATH_STATUS")

    evidence = {}
    if kind in ("self_centering", "rectangular_filter"):
        if not isinstance(entry.get("evidence"), dict) or not entry.get("evidence_sha256"):
            raise ValueError("MOUNT_FIT_EVIDENCE_REQUIRED")
        if request.get("case_id") != case["id"]:
            raise ValueError("MOUNT_FIT_CASE_MISMATCH")
        # Preserve the evidence file's sorted JSON encoding. The native planners verify
        # both this independent pin and the mechanical digest inside the document.
        evidence = dict(evidence=json.dumps(entry["evidence"], sort_keys=True, allow_nan=False).encode(),
                        trusted_evidence_sha256=entry["evidence_sha256"])
    planner = _PLANNERS[kind](mechanical, _encode(project), **evidence)
    plan = planner.plan(**request)
    if plan["status"] != "INCOMPLETE" or plan["purchase_bom"] != []:
        raise ValueError("MOUNT_PREVIEW_ONLY")
    geometry = plan.get("geometry_status", "REFERENCE_ONLY")
    if geometry != case.get("geometry_status"):
        raise ValueError("MOUNT_GEOMETRY_STATUS_MISMATCH")
    # Count the assembly once. Neither individual moving bodies nor virtual optics are separate products.
    bom = {
        "parts": [dict(role="MOUNT", sku=sku, quantity=1)],
        "accessories": [dict(purpose=plan["binding_kind"], instance_id=plan["instance_id"],
                             quantity=1, basis="PREVIEW_ASSUMPTION")],
    }
    # Retain the native result's fingerprint. The outer component trial reopens the extended result.
    plan["native_digest"] = plan.pop("digest")
    plan.update(design_bom=bom, geometry_status=geometry, optical_path_status=path)
    return {**plan, "digest": _digest(plan)}
