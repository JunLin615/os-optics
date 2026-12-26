"""Exercise component selection against the synthetic native mount fixtures."""

from hashlib import sha256
import json
from math import sqrt

import pytest

from os_optics.assembly_plan.component_mount import solve
from os_optics.assembly_plan.gimbal import GimbalPlanner
from os_optics.assembly_plan.translation_stage_plan import _digest, _encode
from test_mechanical_translation_stage import catalog_bytes
from test_plan_clear_edge import row as edge  # noqa: F401
from test_plan_gimbal import GIMBAL, mechanical  # noqa: F401
from test_plan_rectangular_filter import mount, request as filter_request, trial  # noqa: F401
from test_plan_self_centering import OBS, _request, row, setup  # noqa: F401
from test_plan_three_point import row as three  # noqa: F401


def _case(project, request, geometry="REFERENCE_ONLY", path="UNVERIFIED"):
    return dict(id=request.get("case_id", "example"), request=request, project=project,
                project_sha256=_digest(project), geometry_status=geometry, optical_path_status=path)


def _observation(x, height):
    pose = dict(position_mm=[x, 0, height], quaternion_wxyz=[sqrt(0.5), 0, sqrt(0.5), 0])
    return dict(schema="opensci.project", project_schema_version="2.0",
                observations=[dict(observation_id=OBS, pose=pose)])


def _pinned(kind, evidence):
    pin = sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest()
    return dict(kind=kind, sku=evidence["cases"][0]["sku"], evidence=evidence, evidence_sha256=pin)


def test_gimbal_recomputes_the_moving_observation_and_counts_one_mount(mechanical):  # noqa: F811
    project = _observation(14, 20)
    req = dict(sku=GIMBAL, instance_id=OBS, trial_seat_mm=[14, 0, 20], trial_seat_source="synthetic",
               virtual_reference=True, preview_assumption=True, pitch_deg=2, yaw_deg=-3)
    entry = dict(kind="gimbal", sku=GIMBAL)
    case = _case(project, req)
    plan = solve(mechanical, b"", entry, case, req)
    native = GimbalPlanner(mechanical, _encode(project)).plan(**req)
    assert plan["native_digest"] == native["digest"]
    assert plan["body_poses"] == native["body_poses"]
    assert plan["project_hash"] == native["project_hash"] != plan["reference_project_hash"]
    assert plan["status"] == "INCOMPLETE" and plan["purchase_bom"] == []
    assert plan["design_bom"]["parts"] == [dict(role="MOUNT", sku=GIMBAL, quantity=1)]
    assert plan["design_bom"]["accessories"][0]["purpose"] == "VIRTUAL_REFERENCE_PLANE"
    assert plan["digest"] == _digest({k: v for k, v in plan.items() if k != "digest"})
    with pytest.raises(ValueError, match="SKU_MISMATCH"):
        solve(mechanical, b"", dict(entry, sku="other"), case, req)
    with pytest.raises(ValueError, match="PROJECT_DIGEST_MISMATCH"):
        solve(mechanical, b"", entry, dict(case, project=_observation(15, 20)), req)


def test_clear_edge_preserves_known_obstruction_and_never_claims_fit(edge):  # noqa: F811
    raw = catalog_bytes(edge)
    entry = dict(kind="clear_edge", sku=edge["opensci_sku"])
    req = dict(sku=entry["sku"], instance_id=OBS, trial_seat_mm=[8, 0, 18], trial_seat_source="synthetic",
               virtual_reference=True, preview_assumption=True, installation_face="Z_LOW")
    case = _case(_observation(8, 18), req, path="BLOCKED")
    plan = solve(raw, b"", entry, case, req)
    assert plan["optical_path_status"] == "BLOCKED"
    assert plan["geometry_status"] == "REFERENCE_ONLY"
    assert plan["opening_direction_lab"] == [0, 1, 0]
    with pytest.raises(ValueError, match="OPTICAL_PATH_STATUS"):
        solve(raw, b"", entry, dict(case, optical_path_status="CLEAR"), req)
    with pytest.raises(ValueError, match="GEOMETRY_STATUS_MISMATCH"):
        solve(raw, b"", entry, dict(case, geometry_status="CONTACT_VERIFIED"), req)


def test_three_point_keeps_the_native_motion_domain(three):  # noqa: F811
    raw = catalog_bytes(three)
    entry = dict(kind="three_point", sku=three["opensci_sku"])
    req = dict(sku=entry["sku"], instance_id=OBS, trial_thickness_mm=2, tip_deg=0.1,
               virtual_reference=True, preview_assumption=True)
    case = _case(_observation(9, 18), req)
    plan = solve(raw, b"", entry, case, req)
    assert plan["body_poses"]["base"] != plan["body_poses"]["carrier"]
    assert "CONTACT_AND_PRELOAD" in plan["unverified"]
    with pytest.raises(ValueError, match="THREE_POINT"):
        solve(raw, b"", entry, case, dict(req, tip_deg=30))


def test_discrete_jaw_cases_do_not_promote_a_reference_or_accept_stale_evidence(setup):  # noqa: F811
    raw, project, evidence = setup
    entry = _pinned("self_centering", evidence)
    for record in evidence["cases"][:2]:
        req = dict(_request(record), instance_id=OBS)
        case = _case(project, req, record["status"])
        plan = solve(raw, b"", entry, case, req)
        assert plan["geometry_status"] == record["status"]
        assert plan["evidence_digest"] == entry["evidence_sha256"]
    stale = dict(evidence, mechanical_digest="f" * 64)
    with pytest.raises(ValueError, match="EVIDENCE_DIGEST_MISMATCH"):
        solve(raw, b"", dict(entry, evidence=stale), case, req)
    with pytest.raises(ValueError, match="EVIDENCE_MECHANICAL_MISMATCH"):
        solve(raw, b"", _pinned("self_centering", stale), case, req)
    with pytest.raises(ValueError, match="FIT_CASE_MISMATCH"):
        solve(raw, b"", entry, case, dict(req, case_id="reference"))


def test_rectangular_filter_needs_exact_dimensions_and_pinned_evidence(trial):  # noqa: F811
    raw, project, evidence = trial
    entry = _pinned("rectangular_filter", evidence)
    req = filter_request(evidence["cases"][0])
    case = _case(project, req, "CONTACT_VERIFIED")
    result = solve(raw, b"", entry, case, req)
    assert result["geometry_status"] == "CONTACT_VERIFIED"
    assert result["optical_path_status"] == "UNVERIFIED"
    assert "FULL_APERTURE" in result["unverified"]
    with pytest.raises(ValueError, match="EVIDENCE_REQUIRED"):
        solve(raw, b"", dict(entry, evidence_sha256=None), case, req)
    with pytest.raises(ValueError, match="OUTSIDE_EVIDENCE_DOMAIN"):
        solve(raw, b"", entry, case, dict(req, width_mm=req["width_mm"] + 1))
