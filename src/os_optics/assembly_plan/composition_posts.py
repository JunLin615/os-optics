"""Check a different post against the original mount and hardware without rewriting the reference evidence."""

from . import component_micro, post_joint
from .collision import EPS_MM
from .component_trials import TrialError
from .kernel.catalog import view_of
from .mechanical.model import MountIdentityV1


def _check_end(planner, spec, sku, reference):
    mount = planner.identities[spec["sku"]]
    if "compatible_post_skus" in mount and sku not in mount["compatible_post_skus"]:
        raise TrialError("INCOMPATIBLE_POST")
    post = planner.catalog.member(sku)
    old = planner.catalog.member(reference)
    if (post.diameter_mm != old.diameter_mm or post.top_relief_mm is None
            or post.top_relief_mm != old.top_relief_mm or post.bottom_relief_mm is None):
        raise TrialError("POST_END_MISMATCH")
    if post.top_thread != old.top_thread:
        raise TrialError("STUD_THREAD_MISMATCH")
    if post.collision is None or post.collision.mode != "solid":
        raise TrialError("POST_STUD_GEOMETRY_REQUIRED")
    return post


def reselect_micro(planner, spec, request, sku):
    """Reuse the component's stud checks, including the hidden half of the replacement."""
    post = _check_end(planner, spec, sku, request["post_sku"])
    mount = view_of(MountIdentityV1.model_validate(planner.identities[spec["sku"]]))
    _, case = planner.component(spec["sku"])._select(spec["sku"], spec["case"])
    facts = component_micro._Evidence.model_validate(case["evidence"])
    req = component_micro._Request.model_validate(dict(request, post_sku=sku))
    if req.stud.post_insert_mm > post.length_mm:
        raise TrialError("INVALID_STUD_INSERTION")
    try:
        changed = component_micro._converted_post(post, mount, req, facts)
    except ValueError as exc:
        raise TrialError(str(exc)) from exc
    return changed.collision.model_dump(mode="json"), post.upper_thread_marked_depth_mm - req.stud.post_insert_mm


def reselect_joint(planner, spec, joint, sku):
    """Transfer only the nominal end interface. The CAD witness remains pinned to the reference post."""
    post = _check_end(planner, spec, sku, spec["support"]["post_sku"])
    facts = post_joint._Evidence.model_validate(spec["joint"]["evidence"])
    lower, upper = joint["post_insert_mm"], joint["projection_mm"]
    if facts.replacement:
        if not post.top_stud_removable:
            raise TrialError("REMOVE_ORIGINAL_STUD_REQUIRED")
        if post.upper_tapped_thread != facts.replacement.thread:
            raise TrialError("STUD_THREAD_MISMATCH")
    if lower <= 0 or lower > post.length_mm:
        raise TrialError("INVALID_STUD_INSERTION")
    if post.upper_thread_marked_depth_mm is None:
        raise TrialError("POST_DEPTH_UNKNOWN")
    margins = dict(joint["margins_mm"])
    for key in ("upper_thread_marked_depth_mm", "upper_effective_thread_depth_mm"):
        margins.pop(key, None)
        if (depth := getattr(post, key)) is not None:
            margins[key] = depth - lower
    if min(margins.values()) < 0:
        raise TrialError("STUD_INSERTION_OVERRUN")
    try:
        profile = post_joint._post_collision(planner.identities[sku], facts, lower, upper)
    except ValueError as exc:
        raise TrialError(str(exc)) from exc
    if facts.mode == "STOCK":
        # A longer or wider stock stud cannot inherit the reference stud's gauge clearance.
        current = post.collision.bodies[1]
        old = planner.catalog.member(spec["support"]["post_sku"])
        before = old.collision.bodies[1]
        if post.upper_tapped_thread != old.upper_tapped_thread:
            raise TrialError("STUD_THREAD_MISMATCH")
        if (abs(current.radius_mm - before.radius_mm) > EPS_MM
                or abs(current.height_mm - before.height_mm) > EPS_MM
                or abs((current.center_mm[2] - post.length_mm) - (before.center_mm[2] - old.length_mm)) > EPS_MM):
            raise TrialError("UNREVIEWED_STUD_PROJECTION")
    warnings = [warning for warning in joint["warnings"] if warning != "AT_AXIAL_LIMIT"]
    if min(margins.values()) == 0:
        warnings.append("AT_AXIAL_LIMIT")
    warnings.append("POST_END_EQUIVALENCE_ASSUMED")
    result = dict(joint, margins_mm=margins, warnings=warnings, post_collision=profile)
    result["reference_measurement_sha256"] = result.pop("measurement_sha256")
    return result
