"""Nominal upright post joints. Only a pinned configuration may supply the measurements."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, StrictFloat

from .._vendor.shared_contracts.base import StrictContractModel
from .._vendor.shared_contracts.common.hashes import Sha256Digest, osc1_digest
from .collision import EPS_MM, Box, CollisionGeometry, Cylinder
from .mechanical.model import Positive


class _Replacement(StrictContractModel):
    model: str = Field(min_length=1)
    thread: str = Field(pattern=r"^M[1-9][0-9]*$")
    length_mm: Positive
    mount_insert_mm: Positive


class _Evidence(StrictContractModel):
    """One pre-screened centered seat and one hardware choice, never an inferred tap."""

    identity_sha256: Sha256Digest
    post_sha256: Sha256Digest
    measurement_sha256: Sha256Digest
    mode: Literal["STOCK", "REPLACE", "ALIGN_ONLY"]
    basis: Literal["CAD", "DRAWING"]
    stock_projection_mm: Positive
    stock_insert_mm: Positive
    # The bound is valid only for the selected post, end profile and mount pose.
    mount_limit_mm: Positive | None
    replacement: _Replacement | None = None
    # CAD witnesses at the mating plane and on a slightly retracted post body.
    face_offsets_mm: tuple[StrictFloat, StrictFloat, StrictFloat, StrictFloat] | None
    body_gap_mm: StrictFloat | None
    gauge_gap_mm: StrictFloat | None
    gauge_depth_mm: Positive | None
    conditions: tuple[str, ...] = Field(min_length=1)


def _post_collision(post: dict, facts: _Evidence, lower: float, upper: float) -> dict:
    geometry = CollisionGeometry.model_validate(post["collision"])
    if geometry.mode != "solid" or len(geometry.bodies) != 2:
        raise ValueError("POST_STUD_GEOMETRY_REQUIRED")
    body, original = geometry.bodies
    z = post["length_mm"]
    if (
        not isinstance(body, Box)
        or abs(body.max_mm[2] - z) > EPS_MM
        or not isinstance(original, Cylinder)
        or original.center_mm[:2] != (0.0, 0.0)
        or original.extent()[1][2] < z + facts.stock_projection_mm - EPS_MM
        or original.extent()[0][2] > z - facts.stock_insert_mm + EPS_MM
    ):
        raise ValueError("POST_STUD_GEOMETRY_REQUIRED")
    if facts.mode == "STOCK":
        return geometry.model_dump(mode="json")
    # Replace both parts of the original stud, including the part hidden inside the post.
    bodies = [body]
    if stud := facts.replacement:
        radius = int(stud.thread[1:]) / 2
        bodies.extend(
            (
                Cylinder(
                    id="inside", kind="cylinder", radius_mm=radius, center_mm=(0.0, 0.0, z - lower / 2), height_mm=lower
                ),
                Cylinder(
                    id="stud", kind="cylinder", radius_mm=radius, center_mm=(0.0, 0.0, z + upper / 2), height_mm=upper
                ),
            )
        )
    return CollisionGeometry(
        quality="derived",
        mode="solid",
        bounds_mm=(*geometry.bounds_mm[:5], z + upper),
        bodies=tuple(bodies),
    ).model_dump(mode="json")


def _validate_seat(facts: _Evidence) -> None:
    if facts.basis == "DRAWING":
        if facts.mode != "STOCK" or any(
            v is not None for v in (facts.face_offsets_mm, facts.body_gap_mm, facts.gauge_gap_mm, facts.gauge_depth_mm)
        ):
            raise ValueError("INVALID_DRAWING_JOINT")
        return
    if facts.face_offsets_mm is None or any(abs(d) > EPS_MM for d in facts.face_offsets_mm):
        raise ValueError("POST_FACE_MISMATCH")
    if facts.body_gap_mm is None or facts.body_gap_mm <= 0:
        raise ValueError("POST_BODY_OBSTRUCTED")
    if facts.gauge_depth_mm is None or facts.gauge_gap_mm is None or facts.gauge_gap_mm <= 0:
        raise ValueError("MOUNT_PILOT_OBSTRUCTED")


def solve_joint(identity: dict, post: dict, request: dict, evidence: dict) -> dict:
    """Place a mount in the post-top frame. The caller pins the evidence and authorizes the request.

    Both local bearing faces have centered axes. An open pilot can only be aligned with
    the stud removed. Gauge margins screen axial obstacles and never establish a thread.
    """
    facts = _Evidence.model_validate(evidence)
    if (
        identity.get("kind") != "MOUNT"
        or post.get("kind") != "POST"
        or osc1_digest(identity) != facts.identity_sha256
        or osc1_digest(post) != facts.post_sha256
    ):
        raise ValueError("POST_JOINT_IDENTITY_MISMATCH")
    if "compatible_post_skus" in identity and post["opensci_sku"] not in identity["compatible_post_skus"]:
        raise ValueError("INCOMPATIBLE_POST")
    stud = facts.replacement
    if (facts.mode == "REPLACE") != (stud is not None):
        raise ValueError("INVALID_STUD_CONFIGURATION")
    expected = {"mode": facts.mode}
    if stud:
        expected["model"] = stud.model
    if request != expected:
        raise ValueError("POST_JOINT_REQUEST_CONFLICT")
    _validate_seat(facts)
    tap = identity.get("self_centering", {}).get("bottom_tap", {})
    thread = (
        identity.get("post_thread") or tap.get("thread") or identity.get("rotation_reference", {}).get("post_thread")
    )
    warnings = ["LOCK_AND_LOAD_UNVERIFIED", "FULL_BODY_INTERFERENCE_UNVERIFIED"]
    if facts.basis == "DRAWING":
        warnings.append("DRAWING_DATUM_ONLY")
    accessories, removed = [], []
    if facts.mode != "STOCK":
        if post.get("top_stud_removable") is not True:
            raise ValueError("REMOVE_ORIGINAL_STUD_REQUIRED")
        removed.append(dict(purpose="ORIGINAL_STUD", model=post["top_thread"], quantity=1))
    conflict = identity.get("cube_seat", {}).get("model_version_conflict") is True
    if conflict:
        warnings.append("MODEL_VERSION_CONFLICT")
    if facts.mode == "ALIGN_ONLY":
        if thread is not None or facts.mount_limit_mm is not None:
            raise ValueError("INVALID_ALIGNMENT_ONLY")
        lower = upper = 0.0
        margins = {}
        warnings.extend(("MOUNT_THREAD_UNKNOWN", "UNFASTENED_ALIGNMENT"))
        connection = "ALIGN_ONLY"
    else:
        if not thread or thread != (stud.thread if stud else post["top_thread"]):
            raise ValueError("STUD_THREAD_MISMATCH")
        if stud:
            if stud.thread != post.get("upper_tapped_thread"):
                raise ValueError("STUD_THREAD_MISMATCH")
            upper, lower = stud.mount_insert_mm, stud.length_mm - stud.mount_insert_mm
            accessories.append(
                dict(
                    purpose="REPLACEMENT_STUD",
                    model=stud.model,
                    quantity=1,
                    thread=stud.thread,
                    length_mm=stud.length_mm,
                    post_insert_mm=lower,
                    mount_insert_mm=upper,
                )
            )
            warnings.append("ASSUMED_STUD_END_PROFILE")
        else:
            upper, lower = facts.stock_projection_mm, facts.stock_insert_mm
        if lower <= 0 or lower > post["length_mm"] or facts.mount_limit_mm is None:
            raise ValueError("INVALID_STUD_INSERTION")
        margins = {"mount_mm": facts.mount_limit_mm - upper}
        for key in ("upper_thread_marked_depth_mm", "upper_effective_thread_depth_mm"):
            if post.get(key) is not None:
                margins[key] = post[key] - lower
        if stud and "upper_thread_marked_depth_mm" not in margins:
            raise ValueError("POST_DEPTH_UNKNOWN")
        for key in ("nominal_depth_mm", "effective_depth_mm"):
            if tap.get(key) is not None:
                margins[key] = tap[key] - upper
        if min(margins.values()) < 0:
            raise ValueError("STUD_INSERTION_OVERRUN")
        if facts.basis == "CAD" and facts.gauge_depth_mm != upper:
            raise ValueError("UNREVIEWED_STUD_PROJECTION")
        if min(margins.values()) == 0:
            warnings.append("AT_AXIAL_LIMIT")
        warnings.append("THREAD_ENGAGEMENT_UNVERIFIED")
        connection = "VIRTUAL_ONLY" if conflict else "NOMINAL"
    return dict(
        frame="POST_TOP",
        position_mm=[0, 0, 0],
        quaternion_wxyz=[1, 0, 0, 0],
        mode=facts.mode,
        connection=connection,
        projection_mm=upper,
        post_insert_mm=lower,
        post_collision=_post_collision(post, facts, lower, upper),
        margins_mm=margins,
        conditions=list(facts.conditions),
        warnings=warnings,
        accessories=accessories,
        removed=removed,
        measurement_sha256=facts.measurement_sha256,
        physical_fit="UNVERIFIED",
    )
