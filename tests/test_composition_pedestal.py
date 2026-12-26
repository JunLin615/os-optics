"""The reference base is a fifth-hole connection to the post, not another breadboard screw."""

import json

import pytest

from os_optics.assembly_plan.component_trials import TrialError, encode
from os_optics.assembly_plan.composition import LIBRARY, CompositionPlanner, digest
from test_component_trials import _sha
from test_plan_embedded_collision import document, packed
from test_translation_stage_kernel import BOARD

POST = "OS-MECH-TEST-POST-D12P7-L50"
APPROVALS = ["REFERENCE_BASE", "ASSUMED_SCREWS"]


@pytest.fixture
def data():
    doc = document()
    post = next(row for row in doc["identities"] if row["opensci_sku"] == POST)
    post["collision"]["bounds_mm"] = [-6.35, -6.35, 0, 6.35, 6.35, 54]
    post["collision"]["bodies"].append(dict(id="b1", kind="cylinder", radius_mm=2, height_mm=4, center_mm=[0, 0, 52]))
    mechanical = packed(doc)
    rows = {row["opensci_sku"]: row for row in json.loads(mechanical)["identities"]}
    ref = dict(
        boards={BOARD: dict(grid=[5, 5], identity_sha256=digest(rows[BOARD]))},
        post_identity_sha256=digest(rows[POST]), post_lower_thread="M6", post_nominal_depth_mm=8,
        base=dict(kind="FOUR_HOLE", sha256="1"*64, clearance_for="M6", pitch_mm=25,
                  diameter_mm=62, height_mm=9.5, bore_mm=6.5, counterbore_mm=11, seat_mm=3.5),
        screw=dict(thread="M6", diameter_mm=6, length_mm=9.5, head_mm=[9.5, 5]),
        support_top_mm=59.5, stud_top_mm=63.5, stud_protrusion_mm=4,
        excluded_variant=dict(kind="FOOT_AND_FORK", status="rejected", gap_mm=2),
    )
    return mechanical, ref


def _planner(data, *, pin=None):
    mechanical, ref = data
    spec = dict(kind="pedestal", sku=POST, requires=APPROVALS, reference=ref, reference_sha256=pin or digest(ref))
    inputs = dict(schema=LIBRARY, schema_version="1.0", recipes={"upright": spec},
                  bindings=dict(mechanical_sha256=_sha(mechanical), optical_sha256=_sha(b"{}")))
    return CompositionPlanner(mechanical, b"{}", encode(inputs), trusted_sha256=digest(inputs))


def _request(*, approve=APPROVALS, **choice):
    option = dict(recipe="upright", approve=approve, **choice)
    return dict(board_sku=BOARD, groups=[dict(id="upright", choices=[option])])


def _reject(planner, request, reason):
    with pytest.raises(TrialError, match="FIXED_LAYOUT_REJECTED") as exc:
        planner.solve(request)
    failure, = exc.value.details["failures"]
    assert failure["reason"] == reason


def test_reference_support_uses_four_holes_and_keeps_a_separate_unregistered_base(data):
    planner = _planner(data)
    result = planner.solve(_request())
    assert planner.reopen(result) == result
    group = result["groups"]["upright"]
    assert group["scope"] == "REFERENCE_ONLY"
    assert "THREAD_ENGAGEMENT" in group["unverified"]
    p = group["placement"]
    assert p["excluded_variant"]["status"] == "rejected"
    assert p["grid"] == [5, 5]
    assert p["base_mm"] == [137.5, 137.5, 0] and p["post_mm"] == [137.5, 137.5, 9.5]
    assert (p["support_top_mm"], p["stud_top_mm"]) == (59.5, 63.5)
    assert p["holes"] == [[6, 5], [5, 6], [4, 5], [5, 4]]
    assert [r["grid"] for r in result["occupied"]] == sorted(p["holes"])
    assert [j["grid"] for j in result["attachments"] if j["relation"] == "BOARD_HOLE"] == p["holes"]
    screws = p["nominal_fasteners"]
    assert screws["center"]["axis"] == [0, 0, 1] and screws["outer"]["axis"] == [0, 0, -1]
    assert screws["center"]["tip_z_mm"] == 15.5 and screws["outer"]["tip_z_mm"] == -6
    assert (screws["nominal_post_margin_mm"], screws["board_margin_mm"]) == (2, 6.7)
    board, base, post = result["design_bom"]["parts"]
    assert base["sku"] is None and not base["registered"] and base["parent"] == board["id"]
    assert post["sku"] == POST and post["parent"] == base["id"] and post["collision"] == "solid"
    assert [(a["quantity"], a["basis"]) for a in result["design_bom"]["accessories"]] == [(1, "ASSUMED"), (4, "ASSUMED")]
    assert result["purchase_bom"] == []


def test_repositioning_moves_both_parts_and_all_drilling_constraints(data):
    planner = _planner(data)
    before = planner.solve(_request())
    result = planner.edit(before, _request(grid=[1, 1]), expected_base=before["digest"])
    p = result["groups"]["upright"]["placement"]
    assert p["base_mm"][:2] == p["post_mm"][:2] == [37.5, 37.5]
    assert p["nominal_fasteners"]["outer"]["under_heads_mm"][0] == [62.5, 37.5, 3.5]
    assert [r["grid"] for r in result["occupied"]] == [[0, 1], [1, 0], [1, 2], [2, 1]]
    for hole in p["holes"]:
        _reject(planner, dict(_request(grid=p["grid"]), occupied=[hole]), "BOARD_HOLE_OCCUPIED")
    _reject(planner, _request(grid=[0, 1]), "INVALID_BOARD_HOLE")
    _reject(planner, _request(grid=[True, 1]), "INVALID_BOARD_HOLE")


def test_keepouts_cover_the_base_and_the_full_post_envelope_at_the_stud(data):
    planner = _planner(data)
    for box in ([110, 109, 0, 112, 111, 1], [142, 137, 60, 143, 138, 61]):
        _reject(planner, dict(_request(), obstacles_mm=[box]), "INTER_GROUP_COLLISION")
    assert planner.solve(dict(_request(), obstacles_mm=[[142, 137, 63.5, 143, 138, 64]]))


def test_distinct_holes_can_still_put_two_round_bases_in_collision(data):
    planner = _planner(data)
    request = _request()
    second = _request(grid=[7, 6])["groups"][0]
    request["groups"].append(dict(second, id="second"))
    _reject(planner, request, "INTER_GROUP_COLLISION")
    # The two square envelopes still overlap at this separation, but the cylinders clear.
    second["choices"][0]["grid"] = [7, 7]
    result = planner.solve(request)
    assert len(result["occupied"]) == 8 and not result["screening"]["risks"]


def test_reference_and_assumed_screws_require_separate_approval(data):
    planner = _planner(data)
    for action in APPROVALS:
        _reject(planner, _request(approve=[action]), "APPROVAL_REQUIRED")
    _reject(planner, _request(base="FOOT_AND_FORK"), "UNSUPPORTED_CHOICE")
    _reject(planner, _request(screw_length_mm=10), "UNSUPPORTED_CHOICE")
    _reject(_planner(data, pin="0"*64), _request(), "PEDESTAL_REFERENCE_MISMATCH")


@pytest.mark.parametrize(("field", "changes", "reason"), [
    ("base", dict(kind="FOOT_AND_FORK"), "PEDESTAL_VARIANT_REJECTED"),
    ("base", dict(pitch_mm=20), "PEDESTAL_PITCH_MISMATCH"),
    ("base", dict(diameter_mm=80), "BOARD_EDGE"),
    ("screw", dict(head_mm=[11, 5]), "PEDESTAL_HEAD_INTERFERENCE"),
    ("screw", dict(length_mm=12), "PEDESTAL_NOMINAL_INSERTION"),
    ("screw", dict(thread="M4"), "PEDESTAL_THREAD_MISMATCH"),
    (None, dict(stud_top_mm=70), "PEDESTAL_HEIGHT_MISMATCH"),
    (None, dict(post_identity_sha256="0"*64), "PEDESTAL_POST_MISMATCH"),
    (None, dict(boards={}), "PEDESTAL_BOARD_MISMATCH"),
])
def test_rebound_reference_still_requires_nominal_fit_and_matching_parts(data, field, changes, reason):
    _, ref = data
    (ref[field] if field else ref).update(changes)
    _reject(_planner(data), _request(grid=[1, 1]), reason)
