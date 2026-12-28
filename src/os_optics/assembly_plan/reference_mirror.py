"""Optional tapped-pilot study on the bottom face of a clear-edge mount."""

from math import hypot, isfinite, pi

from .component_trials import TrialError
from .composition import digest
from .composition_layout import coordinates
from .composition_mounts import _local, _mount, _post_base
from .composition_support import adjusted_post
from .mechanical.model import FACT_AGREEMENT_MM
from .mount_receiver import solve_receiver


def _joint(post, original, parameters):
    """Check a flush reducer stud against the axial pilot span, never infer an actual thread."""
    if original["geometry_status"] != "LOCAL_ONLY" or original["installation_face"] != "Z_LOW":
        raise TrialError("UNREVIEWED_MIRROR_FACE")

    def value(key, basis):
        entry = parameters[key]
        if entry["basis"] != basis or (basis == "DERIVED" and entry.get("uses_assumptions") is not True):
            raise TrialError("INVALID_MIRROR_BASIS", parameter=key)
        return entry["value"]

    def number(key, basis):
        n = value(key, basis)
        if type(n) not in (int, float) or not isfinite(n) or n <= 0:
            raise TrialError("INVALID_MIRROR_DIMENSION", parameter=key)
        return n

    checks = original["checks"]
    bore = number("pilot_diameter_mm", "MEASURED")
    lo, hi = checks["bore_interval_mm"]
    thread = value("mount_thread", "ASSUMED")
    pitch = number("mount_pitch_mm", "ASSUMED")
    entry = number("entry_diameter_mm", "MEASURED")
    if (
        bore != checks["bore_diameter_mm"]
        or not isinstance(thread, str)
        or not thread.startswith("M")
        or not thread[1:].isdecimal()
        or thread[1] == "0"
        or abs(int(thread[1:]) - pitch - bore) > FACT_AGREEMENT_MM
        or not int(thread[1:]) < entry < post["diameter_mm"]
        or value("post_thread", "DOCUMENTED") != post["upper_tapped_thread"]
    ):
        raise TrialError("REFERENCE_STUD_MISMATCH")
    lower = number("post_insert_mm", "ASSUMED")
    upper = number("mount_insert_mm", "ASSUMED")
    length = number("stud_length_mm", "DERIVED")
    effective = post.get("upper_effective_thread_depth_mm")
    if (
        not lo < upper < hi
        or abs(length - lower - upper) > FACT_AGREEMENT_MM
        or post.get("upper_thread_marked_depth_mm") is None
        or lower > post["upper_thread_marked_depth_mm"]
        or lower > post["length_mm"]
        or (effective is not None and lower > effective)
    ):
        raise TrialError("STUD_INSERTION_OVERRUN")
    if abs(upper - lo - number("pilot_overlap_mm", "DERIVED")) > FACT_AGREEMENT_MM:
        raise TrialError("PILOT_INTERVAL_MISMATCH")
    # Project the one below-face body onto the post plane, including its offset in both axes.
    x, y, _, u, v, _ = checks["protrusion_bounds_mm"]
    gap = hypot(max(x, -u, 0), max(y, -v, 0)) - post["diameter_mm"] / 2
    if (
        gap <= 0
        or gap > number("adjuster_gap_mm", "MEASURED") + FACT_AGREEMENT_MM
        or number("bearing_area_mm2", "MEASURED") > pi * (post["diameter_mm"] ** 2 - entry**2) / 4
    ):
        raise TrialError("MIRROR_POST_CLEARANCE")
    stud = dict(
        purpose="REPLACEMENT_STUD", quantity=1, basis="ASSUMED", mount_thread=thread, mount_pitch_mm=pitch,
        post_thread=post["upper_tapped_thread"], post_insert_mm=lower, mount_insert_mm=upper, length_mm=length,
    )
    return stud, dict(
        source="LOCAL_ONLY", connection="ASSUMED_REFERENCE", physical_fit="UNVERIFIED",
        pilot_margin_mm=hi - upper, post_radial_margin_mm=gap, below_plane_mm=checks["below_plane_mm"],
    )


def place(planner, state, spec, choice):
    needed = {"REFERENCE_ASSEMBLY", "REMOVE_ORIGINAL_STUD", "REPLACEMENT_STUD", "ASSUMED_TAPPED_MOUNT", "TRIAL_OPTIC"}
    if missing := sorted(needed - set(choice.get("approve", []))):
        raise TrialError("APPROVAL_REQUIRED", actions=missing)
    args = spec["receiver"]
    cfg = spec["support"]
    post = planner.identities[cfg["post_sku"]]
    if (args["identity"] != planner.identities[spec["sku"]] or spec["post_digest"] != digest(post)
            or args["request"]["case_id"] != spec["case"]):
        raise TrialError("MIRROR_REFERENCE_MISMATCH")
    original = solve_receiver(**args)
    stud, joint = _joint(post, original, spec["reference"]["parameters"])
    local = _local(planner, spec)
    if local["result"]["installation_face"] != original["installation_face"]:
        raise TrialError("UNREVIEWED_MIRROR_FACE")
    profile = adjusted_post(post, stud["mount_insert_mm"], stud["mount_thread"])
    rod, top = _post_base(planner, state, spec, choice, profile)
    highest = max(planner.identities[cfg[key]]["collision"]["bounds_mm"][5] for key in ("holder_sku", "fork_sku"))
    joint["support_gap_mm"] = top.position[2] - joint["below_plane_mm"] - highest
    if joint["support_gap_mm"] <= 0:
        raise TrialError("MIRROR_SUPPORT_CLEARANCE")
    state.hardware([stud], [dict(purpose="ORIGINAL_STUD", quantity=1)])
    details = _mount(state, spec, local, rod, top)
    details["unverified"].extend(["MOUNT_THREAD", "THREAD_ENGAGEMENT", "ADJUSTER_TRAVEL"])
    return dict(joint=joint, mount_datum=coordinates(top), **details)
