"""Synthetic post ends and centered seats. No vendor catalog or CAD required."""

from copy import deepcopy
import json

import pytest

from os_optics._vendor.shared_contracts.common.hashes import osc1_digest
from os_optics.assembly_plan.post_joint import solve_joint


def _joint(mode="REPLACE"):
    post = dict(
        kind="POST",
        opensci_sku="P",
        top_thread="M5",
        top_stud_removable=True,
        upper_tapped_thread="M5",
        upper_thread_marked_depth_mm=8,
        length_mm=60,
        collision=dict(
            quality="derived",
            mode="solid",
            bounds_mm=[-8, -8, 0, 8, 8, 67],
            bodies=[
                dict(id="shaft", kind="box", min_mm=[-8, -8, 0], max_mm=[8, 8, 60]),
                dict(id="stock", kind="cylinder", center_mm=[0, 0, 61], height_mm=12, radius_mm=2.5),
            ],
        ),
    )
    mount = dict(kind="MOUNT", opensci_sku="M", post_thread="M5")
    if mode == "ALIGN_ONLY":
        del mount["post_thread"]
    req = {"mode": mode}
    facts = dict(
        mode=mode,
        basis="CAD",
        measurement_sha256="a" * 64,
        post_sha256=osc1_digest(post),
        identity_sha256=osc1_digest(mount),
        stock_projection_mm=7,
        stock_insert_mm=5,
        mount_limit_mm=None if mode == "ALIGN_ONLY" else 8,
        face_offsets_mm=[0] * 4,
        body_gap_mm=0.001,
        gauge_gap_mm=0.01,
        gauge_depth_mm=7,
        conditions=["fixed pose"],
    )
    if mode == "REPLACE":
        req["model"] = "short"
        facts["replacement"] = dict(model="short", thread="M5", length_mm=9, mount_insert_mm=4)
        facts["gauge_depth_mm"] = 4
    return dict(identity=mount, post=post, request=req, evidence=facts)


def _update(case, target, **fields):
    case[target].update(fields)
    case["evidence"][target + "_sha256"] = osc1_digest(case[target])


def test_post_joint_replaces_both_ends_without_changing_height_or_mutating_catalog():
    case = _joint()
    original = deepcopy(case)
    out = solve_joint(**case)
    assert out["connection"] == "NOMINAL"
    assert out["frame"] == "POST_TOP" and out["position_mm"] == [0, 0, 0]
    assert out["quaternion_wxyz"] == [1, 0, 0, 0]
    assert (out["projection_mm"], out["post_insert_mm"]) == (4, 5)
    assert out["margins_mm"] == {"mount_mm": 4, "upper_thread_marked_depth_mm": 3}
    body, inside, stud = out["post_collision"]["bodies"]
    assert body == original["post"]["collision"]["bodies"][0]
    assert inside["center_mm"] == [0, 0, 57.5] and inside["height_mm"] == 5
    assert stud["center_mm"] == [0, 0, 62] and stud["height_mm"] == 4
    assert out["post_collision"]["bounds_mm"][-1] == 64
    assert out["removed"] == [{"purpose": "ORIGINAL_STUD", "model": "M5", "quantity": 1}]
    assert out["accessories"][0]["model"] == "short"
    assert out["physical_fit"] == "UNVERIFIED" and "THREAD_ENGAGEMENT_UNVERIFIED" in out["warnings"]
    assert case == original and out == solve_joint(**json.loads(json.dumps(case)))


@pytest.mark.parametrize("kind", ["rotation", "jaws", "fixed"])
def test_post_joint_stock_keeps_stud_and_recognises_declared_interfaces(kind):
    case = _joint("STOCK")
    if kind == "rotation":
        del case["identity"]["post_thread"]
        _update(case, "identity", rotation_reference={"post_thread": "M5"})
    if kind == "jaws":
        del case["identity"]["post_thread"]
        _update(case, "identity", self_centering={"bottom_tap": {"thread": "M5", "nominal_depth_mm": 7}})
    out = solve_joint(**case)
    assert out["post_collision"] == case["post"]["collision"]
    assert not out["removed"] and not out["accessories"]
    assert out["projection_mm"] == 7
    assert ("AT_AXIAL_LIMIT" in out["warnings"]) == (kind == "jaws")


def test_post_joint_alignment_removes_stud_without_inventing_a_thread_or_fastening():
    case = _joint("ALIGN_ONLY")
    out = solve_joint(**case)
    assert out["connection"] == "ALIGN_ONLY" and out["projection_mm"] == 0
    assert len(out["removed"]) == 1 and not out["accessories"]
    assert len(out["post_collision"]["bodies"]) == 1
    assert out["post_collision"]["bounds_mm"][-1] == 60
    assert "MOUNT_THREAD_UNKNOWN" in out["warnings"]
    _update(case, "identity", post_thread="M5")
    with pytest.raises(ValueError, match="INVALID_ALIGNMENT_ONLY"):
        solve_joint(**case)


def test_post_joint_model_conflict_remains_virtual():
    case = _joint()
    _update(case, "identity", cube_seat={"model_version_conflict": True})
    out = solve_joint(**case)
    assert out["connection"] == "VIRTUAL_ONLY" and "MODEL_VERSION_CONFLICT" in out["warnings"]


def test_post_joint_drawing_is_never_a_cad_clearance():
    case = _joint("STOCK")
    case["evidence"]["basis"] = "DRAWING"
    with pytest.raises(ValueError, match="INVALID_DRAWING_JOINT"):
        solve_joint(**case)
    case["evidence"].update(face_offsets_mm=None, body_gap_mm=None, gauge_depth_mm=None, gauge_gap_mm=None)
    assert "DRAWING_DATUM_ONLY" in solve_joint(**case)["warnings"]


@pytest.mark.parametrize(
    "request_data",
    [
        {"mode": "STOCK"},
        {"mode": "REPLACE", "model": "unreviewed"},
        {"mode": "REPLACE", "model": "short", "mount_insert_mm": 3},
    ],
)
def test_post_joint_request_may_not_change_hardware_or_dimensions(request_data):
    case = _joint()
    with pytest.raises(ValueError, match="POST_JOINT_REQUEST_CONFLICT"):
        solve_joint(**dict(case, request=request_data))


@pytest.mark.parametrize("target", ["identity", "post"])
def test_post_joint_requires_matching_identity_bytes(target):
    case = _joint()
    case[target]["opensci_sku"] = "other"
    with pytest.raises(ValueError, match="POST_JOINT_IDENTITY_MISMATCH"):
        solve_joint(**case)


@pytest.mark.parametrize(
    "target,fields,reason",
    [
        ("post", {"top_stud_removable": False}, "REMOVE_ORIGINAL_STUD_REQUIRED"),
        ("post", {"upper_effective_thread_depth_mm": 4}, "STUD_INSERTION_OVERRUN"),
        ("post", {"upper_thread_marked_depth_mm": None}, "POST_DEPTH_UNKNOWN"),
        ("post", {"upper_tapped_thread": "M3"}, "STUD_THREAD_MISMATCH"),
        ("identity", {"post_thread": "M4"}, "STUD_THREAD_MISMATCH"),
        ("identity", {"compatible_post_skus": ["other"]}, "INCOMPATIBLE_POST"),
    ],
)
def test_post_joint_rechecks_restrictions_even_with_a_fresh_binding(target, fields, reason):
    case = _joint()
    _update(case, target, **fields)
    with pytest.raises(ValueError, match=reason):
        solve_joint(**case)


@pytest.mark.parametrize(
    "fields,reason",
    [
        (dict(mount_limit_mm=3.9), "STUD_INSERTION_OVERRUN"),
        (dict(body_gap_mm=0), "POST_BODY_OBSTRUCTED"),
        (dict(gauge_gap_mm=0), "MOUNT_PILOT_OBSTRUCTED"),
        (dict(gauge_depth_mm=3), "UNREVIEWED_STUD_PROJECTION"),
        (dict(face_offsets_mm=[0, 0, 0, 0.1]), "POST_FACE_MISMATCH"),
        (dict(stock_projection_mm=8), "POST_STUD_GEOMETRY_REQUIRED"),
        (dict(replacement=None), "INVALID_STUD_CONFIGURATION"),
    ],
)
def test_post_joint_rejects_unsupported_evidence(fields, reason):
    case = _joint()
    case["evidence"].update(fields)
    with pytest.raises(ValueError, match=reason):
        solve_joint(**case)


@pytest.mark.parametrize("bad", [True, False, None, -1, 0, float("inf"), float("nan")])
def test_post_joint_rejects_non_lengths(bad):
    case = _joint()
    case["evidence"]["replacement"]["mount_insert_mm"] = bad
    with pytest.raises(ValueError):
        solve_joint(**case)
