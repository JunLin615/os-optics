"""Local mechanical fits never provide a support chain or change collision eligibility."""

from copy import deepcopy
from hashlib import sha256

import pytest
from test_mechanical_thread_adapter import row
from test_plan_embedded_collision import document, packed
from test_plan_lens_seat import add_mount

from os_optics.assembly_plan.component_interface import SCOPE, solve
from os_optics.assembly_plan.component_trials import ComponentTrials, LIBRARY, TrialError, encode


def _case(request, evidence):
    return dict(
        id="test",
        request=request,
        evidence=evidence,
        conditions=["local"],
        exclusions=["locking"],
        geometry_status=SCOPE,
        optical_path_status="UNVERIFIED",
    )


def _run(kind, part, request, evidence, stages=None):
    return solve(dict(kind=kind, identity=part, sku="test"), _case(request, evidence), stages or {})["fit"]


def _library():
    base = packed(document())
    adapter = row(30, thickness=13, count=2)
    adapter["collision"] = dict(mode="unverified", quality="preview", bounds_mm=[-7, -26, -26, 7, 26, 26], bodies=[])
    sku = adapter["opensci_sku"]
    request = dict(diameter_mm=30, thickness_mm=5, ring_count=2, ring="drawing_pair")
    case = _case(request, dict(opening_mm=27, ring_mm=3))
    entry = dict(sku=sku, kind="opposed_rings", identity=adapter, cases=[case])
    doc = dict(
        schema=LIBRARY,
        schema_version="1.0",
        entries=[entry],
        mechanical_sha256=sha256(base).hexdigest(),
        optical_sha256=sha256(b"{}").hexdigest(),
    )
    return base, sku, doc


def _load(base, doc):
    raw = encode(doc)
    return ComponentTrials(base, b"{}", raw, trusted_sha256=sha256(raw).hexdigest())


def test_interface_library_cannot_mix_with_a_component_preview():
    base, _, doc = _library()
    part = add_mount(document())
    lo, hi = part["envelope"]["min_mm"], part["envelope"]["max_mm"]
    body = dict(kind="box", id="b0", min_mm=lo, max_mm=hi)
    part["collision"] = dict(mode="solid", quality="derived", bounds_mm=lo + hi, bodies=[body])
    case = dict(id="example", optical_path_status="UNVERIFIED", request={"diameter_mm": 30})
    doc["entries"].append(dict(sku=part["opensci_sku"], kind="fixed_lens", identity=part, cases=[case]))
    with pytest.raises(TrialError, match="MIXED_TRIAL_SCOPES"):
        _load(base, doc)


def test_local_eligibility_does_not_promote_an_unscreened_adapter():
    base, sku, doc = _library()
    t = _load(base, doc)
    assert t.candidates()["scope"] == t.inspect(sku)["scope"] == SCOPE
    assert t.candidates()["candidates"][0]["collision"] == "unverified"
    assert sku.encode() not in base
    snap = t.solve(sku, "test")
    assert snap["scope"] == SCOPE and snap["status"] == "INCOMPLETE"
    assert snap["result"]["fit"]["recess_each_mm"] == 1
    assert snap["result"]["fit"]["ring_centres_mm"] == [-4, 4]
    assert snap["purchase_bom"] == snap["result"]["purchase_bom"] == []
    assert snap["result"]["collision_status"] == "NOT_RUN"
    assert t.reopen(snap) == snap
    with pytest.raises(TrialError, match="HAS_NO_PROJECT_TARGET"):
        t.solve(sku, "test", project={})
    with pytest.raises(TrialError, match="REQUEST_CONFLICT"):
        t.solve(sku, "test", request=dict(snap["case"]["request"], ring_count=1))
    snap["scope"] = "COMPONENT_PREVIEW_ONLY"
    with pytest.raises(TrialError, match="STALE_COMPONENT_TRIAL"):
        t.reopen(snap)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("ring_count", 1, "PAIR_SIZE"),
        ("diameter_mm", 31, "PAIR_SIZE"),
        ("thickness_mm", 7.01, "AXIAL_OVERRUN"),
        ("thickness_mm", True, "POSITIVE_LENGTH"),
        ("post_sku", "test", "UNSUPPORTED_INTERFACE_INPUT"),
    ],
)
def test_bad_fit_not_listed_even_if_library_has_a_matching_pin(field, value, error):
    base, _, doc = _library()
    doc["entries"][0]["cases"][0]["request"][field] = value
    with pytest.raises(ValueError, match=error):
        _load(base, doc)


@pytest.mark.parametrize(
    ("field", "bad"),
    [("geometry_status", "CONTACT_VERIFIED"), ("project", {}), ("conditions", []), ("exclusions", "missing")],
)
def test_no_implicit_scope_or_project(field, bad):
    base, _, doc = _library()
    doc["entries"][0]["cases"][0][field] = bad
    with pytest.raises(ValueError, match="INTERFACE_SCOPE_REQUIRED"):
        _load(base, doc)


def test_flat_contact_uses_ring_and_shim():
    part = add_mount(document(), flat_only=False)
    req = dict(diameter_mm=30, thickness_mm=6, ring="supplied", washer_mm=1)
    evidence = dict(ring="supplied")
    fit = _run("flat_seat", part, req, evidence)
    assert fit["remaining_mm"] == 0
    with pytest.raises(ValueError, match="TOO_THICK"):
        _run("flat_seat", part, dict(req, thickness_mm=6.01), evidence)
    with pytest.raises(ValueError, match="WRONG_RETAINER"):
        _run("flat_seat", part, dict(req, ring="replacement"), evidence)


def test_original_planes_and_alternate_pair_have_distinct_datums():
    part = dict(kind="MOUNT", mount_kind="ROTATION", rotation_reference=dict(optic_diameter_mm=24), centre_height_mm=23)
    disk = dict(diameter_mm=24, thickness_mm=4)
    pose = dict(contact_x_mm=[-1, 3])
    assert _run("reference_disc", part, disk, pose)["centre_mm"] == [1, 0, 23]
    with pytest.raises(ValueError, match="CONTACT_PLANES"):
        _run("reference_disc", part, dict(disk, thickness_mm=3), pose)
    pair = dict(ring_mm=2, opening_mm=22, span_mm=9)
    with pytest.raises(ValueError, match="REPLACEMENT_PAIR"):
        _run("opposed_rings", part, dict(disk, ring="supplied", ring_count=1), pair)
    assert _run("opposed_rings", part, dict(disk, ring="replacement_pair", ring_count=2), pair)["recess_each_mm"] == 0.5


def test_jaws_require_a_reviewed_contact_on_every_arm():
    jaw = dict(
        diameter_min_mm=5, diameter_max_mm=35, optic_axis_origin_mm=[0, 0, 25], jaws=[dict(body_key=k) for k in "abc"]
    )
    part = dict(kind="MOUNT", mount_kind="SELF_CENTERING", self_centering=jaw)
    arms = {k: dict(stem_axial_mm=[3, 8], angle_deg=-5) for k in "abc"}
    e = dict(diameter_mm=15, arms=arms, shoulder_x_mm=8, contact_thicknesses_mm=[2, 5])
    req = dict(diameter_mm=15, thickness_mm=5)
    assert _run("jaw_contact", part, req, e)["centre_mm"] == [5.5, 0, 25]
    probe = dict(scope="FULL_MOUNT_FIXED_JAWS", diameter_mm=15, thickness_mm=2, shoulder_x_mm=8,
                 jaw_angles_deg=dict.fromkeys(arms, -5), clear_hits=0, blocked_hits=3,
                 clear_diameter_mm=13.9, blocked_diameter_mm=14.1)
    reviewed = dict(e, axial_gauge=probe)
    two = dict(req, thickness_mm=2)
    assert _run("jaw_contact", part, two, reviewed)["verified_bore_mm"] == 13.9
    assert "verified_bore_mm" not in _run("jaw_contact", part, req, reviewed)
    assert "verified_bore_mm" not in _run("jaw_contact", part, two, e)
    for change in (dict(blocked_hits=0), dict(clear_hits=1), dict(clear_diameter_mm=14.2),
                   dict(jaw_angles_deg=dict.fromkeys(arms, -4)), dict(diameter_mm=14), dict(shoulder_x_mm=7),
                   dict(scope="BODY_ONLY"), dict(thickness_mm=4)):
        with pytest.raises(ValueError, match="INVALID_JAW_GAUGE"):
            _run("jaw_contact", part, two, dict(e, axial_gauge=dict(probe, **change)))
    for change, reason in [
        (dict(thickness_mm=5.01), "ARM_INTERFERENCE"),
        (dict(thickness_mm=4), "UNREVIEWED_CONTACT"),
        (dict(diameter_mm=16), "UNREVIEWED_CLAMP"),
    ]:
        with pytest.raises(ValueError, match=reason):
            _run("jaw_contact", part, dict(req, **change), e)
    del arms["a"]
    with pytest.raises(ValueError, match="MISSING_JAW"):
        _run("jaw_contact", part, req, e)


def test_plate_checks_all_four_holes_and_returns_only_the_stage_side():
    part = dict(kind="DETECTOR_ADAPTER", mounting_pitch_mm=[20, 24], stage_clearance_diameter_mm=6.6)
    stage = dict(
        kind="TRANSLATION_STAGE",
        output_thread="M6",
        output_taps_uv_mm=[[10, 12], [10, -12], [-10, 12], [-10, -12]],
        output_origin_mm=[0, 2, 4],
        output_normal="+Y",
    )
    req = dict(stage_sku="s")
    fit = _run("stage_pattern", part, req, {}, {"s": stage})
    assert fit["normal"] == "+Y" and fit["detector_attachment"] == "UNVERIFIED"
    stage["output_taps_uv_mm"].pop()
    with pytest.raises(ValueError, match="HOLE_MISMATCH"):
        _run("stage_pattern", part, req, {}, {"s": stage})


def test_bottom_bevel_only_at_the_measured_edge():
    part = dict(
        kind="MOUNT",
        mount_kind="CUBE_PLATFORM",
        holds=dict(size_mm=10),
        cube_seat=dict(model_version_conflict=False, groove_width_mm=10, intrusion_mm=0.45, support_height_mm=3),
    )
    req = dict(edge_mm=10, edge="BOTTOM_NEGATIVE_Y", bottom_bevel_mm=2)
    facts = dict(boss_height_mm=1.5, boss_tip_y_mm=-4.55, tested_bevel_mm=2, interior_hits=0, floor_contact_mm2=50)
    assert _run("cube_relief", part, req, facts)["boss_margin_y_mm"] == 0.05
    for offset in (1.95, 1.9):
        with pytest.raises(ValueError, match="INTERFERENCE"):
            _run("cube_relief", part, dict(req, bottom_bevel_mm=offset), facts)
    with pytest.raises(ValueError, match="ORIENTATION"):
        _run("cube_relief", part, dict(req, edge="VERTICAL"), facts)


def test_slot_fastener_is_bound_to_the_selected_hole_and_pose():
    part = dict(kind="MOUNT", gimbal=dict(slot_fastener="M4", slot_width_mm=4.3))
    req = dict(
        stage_sku="s", hole_uv_mm=[3, 7], slot_offset_x_mm=1, head_height_mm=2, head_diameter_mm=8, underhead_mm=5
    )
    facts = dict(
        tested_request=deepcopy(req),
        wall_mm=2,
        interior_hits=0,
        bore_span_mm=5,
        head_gap_mm=0.1,
        base_contact_mm2=40,
        translation_mm=[1, 2, 3],
    )
    stage = dict(output_normal="+Z", output_taps=[dict(uv_mm=[3, 7], thread="M4")])
    assert _run("slot_head", part, req, facts, {"s": stage})["insertion_mm"] == 3
    with pytest.raises(ValueError, match="UNREVIEWED_SLOT"):
        _run("slot_head", part, dict(req, slot_offset_x_mm=0), facts, {"s": stage})
    stage["output_taps"][0]["thread"] = "M6"
    with pytest.raises(ValueError, match="THREAD_MISMATCH"):
        _run("slot_head", part, req, facts, {"s": stage})
