"""Hypothetical short stud on an aligned or quarantined seat. Never edit the measured joint."""

from math import isfinite
from re import fullmatch

from .component_trials import TrialError
from .composition_layout import read_pose
from .composition_mounts import _local, _mount, _post_base
from .composition_reference import ACTION, SCOPE
from .composition_support import adjusted_post
from .post_joint import solve_joint


def _attachment(args, parameters):
    """Check the selected split inside the pilot screen and the post's published depth."""
    original = solve_joint(**args)
    source = original["connection"]
    if source not in {"ALIGN_ONLY", "VIRTUAL_ONLY"}:
        raise TrialError("UNSUPPORTED_REFERENCE_JOINT")
    post, facts = args["post"], args["evidence"]
    virtual = source == "VIRTUAL_ONLY"

    def value(key, basis):
        item = parameters[key]
        if item["basis"] != basis or (basis == "DERIVED" and item.get("uses_assumptions") is not True):
            raise TrialError("INVALID_JOINT_BASIS", parameter=key)
        return item["value"]

    def positive(key, basis):
        number = value(key, basis)
        if type(number) not in (int, float) or not isfinite(number) or number <= 0:
            raise TrialError("INVALID_STUD_INSERTION")
        return number

    origin = value("seat_origin_mm", "ASSUMED" if virtual else "INFERRED")
    if origin != original["position_mm"] or any(type(x) not in (int, float) for x in origin):
        raise TrialError("POST_FACE_MISMATCH")
    thread = value("mount_thread", "ASSUMED")
    if (
        not isinstance(thread, str)
        or fullmatch(r"M[1-9][0-9]*", thread) is None
        or thread != post.get("upper_tapped_thread")
        or value("stud_end", "ASSUMED") != "FLAT"
    ):
        raise TrialError("REFERENCE_STUD_MISMATCH")
    diameter = positive("pilot_diameter_mm", "MEASURED")
    depth = positive("screened_depth_mm", "MEASURED")
    if depth != facts["gauge_depth_mm"] or diameter >= int(thread[1:]):
        raise TrialError("UNREVIEWED_PILOT_SCREEN")
    length = positive("stud_length_mm", "SELECTED")
    upper = positive("mount_insert_mm", "ASSUMED")
    lower = positive("post_insert_mm", "DERIVED")
    if lower != length - upper or upper > depth or lower > post["length_mm"]:
        raise TrialError("INVALID_STUD_INSERTION")
    if post.get("upper_thread_marked_depth_mm") is None:
        raise TrialError("POST_DEPTH_UNKNOWN")
    for key in ("upper_thread_marked_depth_mm", "upper_effective_thread_depth_mm"):
        if post.get(key) is not None and lower > post[key]:
            raise TrialError("STUD_INSERTION_OVERRUN")
    if virtual and (upper != original["projection_mm"] or lower != original["post_insert_mm"]):
        raise TrialError("QUARANTINED_JOINT_CHANGED")
    profile = original["post_collision"] if virtual else adjusted_post(post, upper, thread)
    stud = dict(
        purpose="REPLACEMENT_STUD",
        thread=thread,
        quantity=1,
        length_mm=length,
        mount_insert_mm=upper,
        post_insert_mm=lower,
        basis="ASSUMED",
    )
    # The unfastened alignment describes the original trial, before this explicit alternative.
    warnings = [code for code in original["warnings"] if code != "UNFASTENED_ALIGNMENT"]
    joint = dict(
        frame=original["frame"],
        position_mm=origin,
        quaternion_wxyz=original["quaternion_wxyz"],
        source_connection=source,
        source_warnings=original["warnings"],
        connection=SCOPE,
        measurement_sha256=original["measurement_sha256"],
        physical_fit="UNVERIFIED",
        projection_mm=upper,
        post_insert_mm=lower,
        warnings=list(dict.fromkeys([*warnings, "ASSUMED_STUD_CONNECTION", "THREAD_ENGAGEMENT_UNVERIFIED"])),
    )
    return profile, stud, original["removed"], joint


def place(planner, state, spec, choice):
    args = spec["joint"]
    if (
        args["identity"] != planner.identities[spec["sku"]]
        or args["post"] != planner.identities[spec["support"]["post_sku"]]
    ):
        raise TrialError("JOINT_IDENTITY_MISMATCH")
    profile, stud, removed, joint = _attachment(args, spec["reference"]["parameters"])
    needed = {ACTION, "TRIAL_OPTIC", "REMOVE_ORIGINAL_STUD", "REPLACEMENT_STUD"}
    if joint["source_connection"] == "VIRTUAL_ONLY":
        needed.add("ACCEPT_MODEL_CONFLICT")
    if missing := sorted(needed - set(choice.get("approve", []))):
        raise TrialError("APPROVAL_REQUIRED", actions=missing)
    local = _local(planner, spec)
    rod, top = _post_base(planner, state, spec, choice, profile)
    state.hardware([stud], removed)
    details = _mount(state, spec, local, rod, top.compose(read_pose(joint)))
    return dict(joint=joint, **details)
