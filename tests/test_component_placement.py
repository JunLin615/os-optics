"""Opt-in placements keep the reviewed geometry, request locks and distinct local frames."""

from hashlib import sha256

import pytest
from test_component_interface import _case, _library, _load
from test_plan_cli import run
from test_plan_embedded_collision import document
from test_plan_lens_seat import add_mount
from test_plan_self_centering import row  # noqa: F401

from os_optics.assembly_plan import component_interface as interface
from os_optics.assembly_plan.component_trials import TrialError, encode
from os_optics.assembly_plan.kernel.geometry import rotate


def _place(kind, part, req, facts, stages=None):
    entry = dict(kind=kind, sku="part", identity=dict(part, opensci_sku="part"))
    return interface.solve(entry, _case(req, facts), stages or {}, place=True)["placement"]


def test_jaw_placement_keeps_the_diameter_and_arm_limit_without_reusing_a_contact_claim(row):  # noqa: F811
    base, _, doc = _library()
    lo, hi = row["envelope"]["min_mm"], row["envelope"]["max_mm"]
    body = dict(kind="box", id="b0", min_mm=lo, max_mm=hi)
    row["collision"] = dict(mode="screen", quality="reviewed", bounds_mm=lo + hi, bodies=[body])
    sku = row["opensci_sku"]
    request = dict(diameter_mm=15, thickness_mm=4)
    arms = {j["body_key"]: dict(stem_axial_mm=[5, 9], angle_deg=-3) for j in row["self_centering"]["jaws"]}
    evidence = dict(arms=arms, diameter_mm=15, shoulder_x_mm=9, contact_thicknesses_mm=[2, 4])
    doc["entries"] = [dict(kind="jaw_contact", sku=sku, identity=row, cases=[_case(request, evidence)])]
    trials = _load(base, doc)
    exact = trials.solve(sku, "test")
    verified = trials.solve(sku, "test", place=True)
    assert "JAW_CONTACT_UNVERIFIED" not in verified["result"]["placement"]["warnings"]
    thin = dict(request, thickness_mm=3.98)
    snap = trials.solve(sku, "test", request=thin, place=True, thickness_mm=3.98)
    assert trials.reopen(snap) == snap
    assert snap["scope"] == snap["result"]["scope"] == "LOCAL_PLACEMENT"
    assert snap["case"]["request"] == thin
    assert snap["case"]["reference"]["request"] == request
    assert snap["case"]["conditions"] != exact["case"]["conditions"]
    result = snap["result"]
    assert result["fit"]["remaining_mm"] == 0.02
    assert result["placement"]["bodies"][0]["position_mm"] == [7.01, 0, 18]
    assert "JAW_CONTACT_UNVERIFIED" in result["placement"]["warnings"]
    assert result["collision_status"] == "NOT_RUN" and result["physical_fit"] == "UNVERIFIED"
    assert result["purchase_bom"] == snap["purchase_bom"] == []
    for lock in [request, dict(thin, diameter_mm=16), dict(thin, stud="short"), dict(thin, thickness_mm=True)]:
        with pytest.raises(TrialError, match="REQUEST_CONFLICT"):
            trials.solve(sku, "test", request=lock, place=True, thickness_mm=3.98)
    with pytest.raises(ValueError, match="ARM_INTERFERENCE"):
        trials.solve(sku, "test", place=True, thickness_mm=4.01)
    result["placement"]["warnings"].clear()
    with pytest.raises(TrialError, match="STALE_COMPONENT_TRIAL"):
        trials.reopen(snap)
    assert trials.solve(sku, "test") == trials.reopen(exact)
    # An invalid source case cannot use the more permissive runtime mode to get listed.
    doc["entries"][0]["cases"][0]["request"] = thin
    with pytest.raises(ValueError, match="UNREVIEWED_CONTACT"):
        _load(base, doc)


@pytest.mark.parametrize("thickness", [0, -1, False, "5", float("inf"), float("nan")])
def test_invalid_thickness(thickness):
    base, sku, doc = _library()
    with pytest.raises(ValueError, match="EXPECTED_POSITIVE_LENGTH"):
        _load(base, doc).solve(sku, "test", place=True, thickness_mm=thickness)


def test_pair_limits_and_snapshot_integrity():
    base, sku, doc = _library()
    trials = _load(base, doc)
    assert trials.inspect(sku)["local_placement"] == dict(scope="LOCAL_PLACEMENT", thickness_override=True)
    with pytest.raises(TrialError, match="LOCAL_PLACEMENT_REQUIRED"):
        trials.solve(sku, "test", thickness_mm=4)
    with pytest.raises(TrialError, match="HAS_NO_PROJECT_TARGET"):
        trials.solve(sku, "test", place=True, project={})
    with pytest.raises(ValueError, match="AXIAL_OVERRUN"):
        trials.solve(sku, "test", place=True, thickness_mm=7.00000000001)
    snap = trials.solve(sku, "test", place=True, thickness_mm=7)
    assert trials.reopen(snap) == snap
    placement = snap["result"]["placement"]
    assert placement["frame"] == "SPAN_MIDPOINT"
    assert [p["position_mm"][0] for p in placement["bodies"]] == [0, -5, 5]
    placement["bodies"][2]["position_mm"][0] += 1
    with pytest.raises(TrialError, match="STALE_COMPONENT_TRIAL"):
        trials.reopen(snap)


def test_pair_relative_to_a_measured_origin_only():
    part = dict(kind="MOUNT", mount_kind="ROTATION", rotation_reference=dict(optic_diameter_mm=24), centre_height_mm=23)
    req = dict(diameter_mm=24, thickness_mm=4, ring="replacement_pair", ring_count=2)
    facts = dict(ring_mm=2, opening_mm=22, span_mm=9)
    a = _place("opposed_rings", part, req, facts)
    assert a["frame"] == "SPAN_MIDPOINT" and "MOUNT_DATUM_UNVERIFIED" in a["warnings"]
    with pytest.raises(ValueError, match="SPAN_DATUM_MISMATCH"):
        _place("opposed_rings", part, req, dict(facts, span_ends_x_mm=[-2, 8]))
    b = _place("opposed_rings", part, req, dict(facts, span_ends_x_mm=[-2, 7]))
    assert b["frame"] == "MOUNT" and b["bodies"][0]["position_mm"] == [2.5, 0, 23]
    assert [item["position_mm"][0] for item in b["bodies"][1:]] == [-0.5, 5.5]


@pytest.mark.parametrize("kind", ["cube_relief", "slot_head", "reference_disc", "stage_pattern"])
def test_fixed_interfaces_do_not_accept_thickness_changes(kind):
    with pytest.raises(ValueError, match="FIXED_INTERFACE_GEOMETRY"):
        interface.with_thickness(kind, _case({}, {}), 1)


def test_flat_trial_keeps_ring_side_washer():
    part = add_mount(document(), flat_only=False)
    req = dict(diameter_mm=30, thickness_mm=5, ring="supplied", washer_mm=1)
    bodies = _place("flat_seat", part, req, dict(ring="supplied"))["bodies"]
    disk, ring, washer = bodies
    assert [b["role"] for b in bodies] == ["FLAT_DISC", "RING", "WASHER"]
    assert disk["position_mm"][0] - 2.5 == washer["position_mm"][0] + 0.5
    assert ring["position_mm"][0] + ring["thickness_mm"] / 2 == washer["position_mm"][0] - 0.5


@pytest.mark.parametrize("axis,normal,end", [("+Z", [0, 0, 1], [1, 2, 11]), ("+Y", [0, 1, 0], [1, 10, 3])])
def test_stage_frame_and_bores(axis, normal, end):
    part = dict(
        kind="DETECTOR_ADAPTER",
        mounting_pitch_mm=[20, 24],
        stage_clearance_diameter_mm=6.6,
        overall_size_mm=[60, 60, 8],
    )
    holes = [[u, v] for u in [-10, 10] for v in [-12, 12]]
    stage = dict(
        kind="TRANSLATION_STAGE",
        output_thread="M6",
        output_origin_mm=[1, 2, 3],
        output_normal=axis,
        output_taps_uv_mm=holes,
    )
    result = _place("stage_pattern", part, dict(stage_sku="s"), {}, {"s": stage})
    assert result["host_sku"] == "s" and result["frame"] == "STAGE"
    (plate,) = result["bodies"]
    assert rotate(plate["quaternion_wxyz"], (0, 0, 1)) == pytest.approx(normal)
    assert plate["outer_face_mm"] == end
    assert plate["holes_mm"][0] == ([-9, -10, 3] if axis == "+Z" else [-9, 2, 15])
    stage["output_taps"] = [dict(uv_mm=uv, thread="M6" if uv != holes[-1] else "M4") for uv in holes]
    with pytest.raises(ValueError, match="THREAD_MISMATCH"):
        _place("stage_pattern", part, dict(stage_sku="s"), {}, {"s": stage})


def test_placement_cli(tmp_path):
    base, sku, doc = _library()
    path, mechanical, optical, out = (tmp_path / name for name in ["library", "base", "optical", "snapshot"])
    path.write_bytes(encode(doc))
    mechanical.write_bytes(base)
    optical.write_bytes(b"{}")

    def command(*args):
        return run(
            "assembly",
            "plan",
            "component",
            *args,
            "--catalog",
            str(optical),
            "--library",
            str(path),
            "--library-sha256",
            sha256(encode(doc)).hexdigest(),
            mechanical=[str(mechanical)],
        )

    args = ("solve", sku, "--case", "test", "--place", "--thickness-mm")
    assert command(*args, "7.01", "--out", str(out))[0] == 65 and not out.exists()
    code, saved, _ = command(*args, "6", "--out", str(out))
    assert code == 0 and saved["case"]["request"]["thickness_mm"] == 6
    assert command("reopen", str(out))[1] == saved


def test_slot_keeps_measured_mount_offset_separate_from_the_screw_on_the_stage():
    part = dict(kind="MOUNT", gimbal=dict(slot_fastener="M4", slot_width_mm=4.5))
    req = dict(
        stage_sku="s", hole_uv_mm=[3, 7], slot_offset_x_mm=-1, head_height_mm=2, head_diameter_mm=8, underhead_mm=5
    )
    stage = dict(
        kind="TRANSLATION_STAGE",
        output_normal="+Z",
        output_origin_mm=[0, 0, 40],
        output_taps=[dict(uv_mm=[3, 7], thread="M4")],
    )
    evidence = dict(
        tested_request=req,
        wall_mm=2,
        interior_hits=0,
        bore_span_mm=5,
        head_gap_mm=0.1,
        base_contact_mm2=40,
        translation_mm=[4, 7, 40],
    )
    result = _place("slot_head", part, req, evidence, {"s": stage})
    mount, screw = result["bodies"]
    assert "EMPTY_MOUNT_ONLY" in result["warnings"]
    assert mount["position_mm"] == [4, 7, 40] and screw["position_mm"] == [3, 7, 42]
    with pytest.raises(ValueError, match="UNREVIEWED_SLOT_POSE"):
        _place("slot_head", part, dict(req, slot_offset_x_mm=0), evidence, {"s": stage})


def test_cube_placement_preserves_test_geometry_and_excludes_the_sharp_corner():
    part = dict(
        kind="MOUNT",
        mount_kind="CUBE_PLATFORM",
        holds=dict(size_mm=10),
        cube_seat=dict(model_version_conflict=False, groove_width_mm=10, intrusion_mm=0.45, support_height_mm=3),
    )
    req = dict(edge_mm=10, edge="BOTTOM_NEGATIVE_Y", bottom_bevel_mm=2)
    facts = dict(boss_height_mm=1.5, boss_tip_y_mm=-4.55, tested_bevel_mm=2, interior_hits=0, floor_contact_mm2=50)
    (body,) = _place("cube_relief", part, req, facts)["bodies"]
    assert body["position_mm"] == [0, 0, 8] and body["role"] == "VIRTUAL_CUBE"
    assert body["edge"] == req["edge"] and body["bottom_bevel_mm"] == 2
    with pytest.raises(ValueError, match="BOSS_INTERFERENCE"):
        _place("cube_relief", part, dict(req, bottom_bevel_mm=1.9), facts)


def test_conflicting_cube_requires_a_pinned_virtual_reference_and_keeps_the_conflict():
    from test_plan_cube_seat import add_mount as cube

    base, _, doc = _library()
    part = cube(document(), 10, 3, 10, 0.45, True)
    sku = part["opensci_sku"]
    part["collision"] = dict(mode="unverified", quality="quarantined", bounds_mm=[-10, -10, 0, 10, 10, 3], bodies=[])
    req = dict(edge_mm=10, edge="BOTTOM_NEGATIVE_Y", bottom_bevel_mm=2)
    facts = dict(boss_height_mm=1.5, boss_tip_y_mm=-4.55, tested_bevel_mm=2, interior_hits=0, floor_contact_mm2=50)
    doc["entries"] = [dict(kind="cube_relief", sku=sku, identity=part, cases=[_case(req, facts)])]
    ref = dict(sku=sku, source_sha256="a" * 64, scope="VIRTUAL_ONLY", tested_request=req.copy())
    with pytest.raises(ValueError, match="CUBE_SEAT_CONFLICT"):
        _load(base, doc)
    for wrong in (dict(sku="other"), dict(source_sha256="x" * 64), dict(scope="STATIC"), dict(tested_request={})):
        facts["selected_reference"] = dict(ref, **wrong)
        with pytest.raises(ValueError, match="CUBE_SEAT_CONFLICT"):
            _load(base, doc)
    facts["selected_reference"] = ref
    part["collision"]["quality"] = "preview"
    with pytest.raises(ValueError, match="CUBE_SEAT_CONFLICT"):
        _load(base, doc)
    part["collision"]["quality"] = "quarantined"
    trials = _load(base, doc)
    assert trials.candidates()["candidates"][0]["collision"] == "unverified"
    snap = trials.solve(sku, "test", place=True)
    assert trials.reopen(snap) == snap
    result = snap["result"]
    assert result["fit"]["model_version_conflict"] is True
    assert result["fit"]["reference_sha256"] == ref["source_sha256"]
    assert "MODEL_VERSION_CONFLICT" in result["placement"]["warnings"]
    assert result["collision_status"] == "NOT_RUN" and result["physical_fit"] == "UNVERIFIED"
    assert result["purchase_bom"] == []
    with pytest.raises(TrialError, match="REQUEST_CONFLICT"):
        trials.solve(sku, "test", request=dict(req, selected_reference=ref), place=True)
    for width in (None, 9.99):
        part["cube_seat"]["groove_width_mm"] = width
        with pytest.raises(ValueError, match="CUBE_SEAT_CONFLICT"):
            _load(base, doc)
    part["cube_seat"]["groove_width_mm"] = 10
    facts["interior_hits"] = 1
    with pytest.raises(ValueError, match="UNREVIEWED_BEVEL"):
        _load(base, doc)


def test_reference_disc_uses_the_measured_planes():
    part = dict(kind="MOUNT", mount_kind="ROTATION", rotation_reference=dict(optic_diameter_mm=24), centre_height_mm=23)
    request = dict(diameter_mm=24, thickness_mm=4)
    (body,) = _place("reference_disc", part, request, dict(contact_x_mm=[-3, 1]))["bodies"]
    assert body["position_mm"] == [-1, 0, 23] and body["diameter_mm"] == 24
