"""Local stack occupancy and observation geometry do not imply hardware compatibility."""

from hashlib import sha256
from math import hypot

import pytest
from test_component_interface import _case, _library, _load
from test_mechanical_observation_screen import row as screen
from test_mechanical_thread_adapter import row as adapter
from test_plan_cli import run

from os_optics.assembly_plan.component_trials import TrialError, encode


def _entry(kind, part, req, facts, accessories=()):
    base, _, doc = _library()
    sku = part["opensci_sku"]
    part["collision"] = dict(mode="unverified", quality="preview", bounds_mm=[-10, -50, -50, 10, 50, 50], bodies=[])
    case = dict(_case(req, facts), required_accessories=list(accessories))
    doc["entries"] = [dict(sku=sku, kind=kind, identity=part, cases=[case])]
    return base, sku, doc


def _stack():
    req = dict(diameter_mm=20, thickness_mm=3, host_sku="test-host", host_thread="SM2",
               ring_model="test-ring", ring_thread="M20.5×0.5", ring_count=2)
    ring = dict(purpose="ASSUMED_RING", model="test-ring", thread="M20.5×0.5", quantity=2, thickness_mm=1.5)
    facts = dict(host_sku="test-host", host_thread="SM2", opening_mm=17, land_diameters_mm=[18, 19])
    return _entry("ring_stack", adapter(), req, facts, [ring])


def _screen():
    req = dict(endpoint_mm=[100, 10, 20], spot_yz_mm=[0, 0], beam_mm=4, direction="+X")
    facts = dict(front_shadow_yz_bounds_mm={"fixture": [[-5, -37], [5, -30]], "handle": [[8, -34], [12, -26]]})
    return _entry("screen_spot", screen(), req, facts)


def test_stack_uses_the_disc_frame_without_claiming_a_body_span():
    base, sku, doc = _stack()
    trials = _load(base, doc)
    assert trials.inspect(sku)["identity"].get("body_thickness_mm") is None
    assert trials.solve(sku, "test")["result"]["fit"]["required_span_mm"] == 6
    snap = trials.solve(sku, "test", place=True, thickness_mm=5)
    assert trials.reopen(snap) == snap
    result = snap["result"]
    fit, placement = result["fit"], result["placement"]
    assert fit["required_span_mm"] == 8 and fit["radial_land_mm"] == 0.5
    assert not {"span_mm", "recess_each_mm", "flush_limit_mm"} & fit.keys()
    assert fit["interface_status"] == "NOMINAL_ONLY" and placement["frame"] == "DISC_CENTER"
    disc, left, right = placement["bodies"]
    assert disc["thickness_mm"] == 5
    assert [b["position_mm"][0] for b in (disc, left, right)] == [0, -3.25, 3.25]
    assert left["quaternion_wxyz"] == [0, 0, 1, 0] and right["quaternion_wxyz"] == [1, 0, 0, 0]
    assert "ADAPTER_SEATING_UNVERIFIED" in placement["warnings"]
    assert result["design_bom"]["accessories"][0]["quantity"] == 2 and not result["purchase_bom"]
    with pytest.raises(TrialError, match="REQUEST_CONFLICT"):
        trials.solve(sku, "test", place=True, thickness_mm=5, request=snap["case"]["reference"]["request"])
    with pytest.raises(ValueError, match="SCREEN_REQUIRED"):
        trials.solve(sku, "test", place=True, beam_mm=1)


@pytest.mark.parametrize("update", [
    dict(host_sku="wrong"), dict(host_thread="SM1"), dict(ring_thread="other"), dict(ring_model="unknown"),
    dict(ring_count=1), dict(diameter_mm=21), dict(body_thickness_mm=11),
])
def test_stack_refuses_conflicting_requests_on_library_load(update):
    base, _, doc = _stack()
    doc["entries"][0]["cases"][0]["request"].update(update)
    with pytest.raises(ValueError, match="STACK"):
        _load(base, doc)


def test_stack_requires_two_explicit_rings_and_a_land():
    base, _, doc = _stack()
    case = doc["entries"][0]["cases"][0]
    case["evidence"]["land_diameters_mm"] = [20, 21]
    with pytest.raises(ValueError, match="NO_RADIAL_OVERLAP"):
        _load(base, doc)
    case["required_accessories"].clear()
    with pytest.raises(ValueError, match="STACK"):
        _load(base, doc)


def test_screen_places_the_front_face_at_the_requested_spot_without_a_post():
    base, sku, doc = _screen()
    trials = _load(base, doc)
    original = trials.solve(sku, "test", place=True)
    endpoint = [60, 10, 5]
    snap = trials.solve(sku, "test", place=True, endpoint_mm=endpoint, spot_yz_mm=[2, -3], beam_mm=8)
    assert trials.reopen(snap) == snap
    assert trials.reopen(original) == original
    result = snap["result"]
    fit = result["fit"]
    assert fit["front_center_mm"] == [60, 8, 8] and fit["edge_margin_mm"] == 30.5
    assert fit["shadow_margin_mm"] == pytest.approx(hypot(6, 23) - 4)
    (panel,) = result["placement"]["bodies"]
    assert panel["position_mm"] == [61.5, 8, 8]
    assert "SUPPORT_NOT_PLACED" in result["placement"]["warnings"]
    assert len(result["design_bom"]["parts"]) == 1 and not result["purchase_bom"]
    assert result["physical_fit"] == "UNVERIFIED" and result["collision_status"] == "NOT_RUN"
    with pytest.raises(TrialError, match="REQUEST_CONFLICT"):
        trials.solve(sku, "test", place=True, endpoint_mm=endpoint, request=original["case"]["request"])
    with pytest.raises(TrialError, match="LOCAL_PLACEMENT_REQUIRED"):
        trials.solve(sku, "test", beam_mm=1)
    snap["result"]["fit"]["edge_margin_mm"] = 40
    with pytest.raises(TrialError, match="STALE"):
        trials.reopen(snap)


@pytest.mark.parametrize(("options", "error"), [
    (dict(spot_yz_mm=[36, 0]), "SPOT_OUTSIDE_SCREEN"),
    (dict(beam_mm=60), "FRONT_SHADOW_RISK"),
    (dict(spot_yz_mm=[10, -25], beam_mm=3), "FRONT_SHADOW_RISK"),
    (dict(spot_yz_mm=[True, 0]), "SCREEN_VECTOR"),
    (dict(spot_yz_mm=[0]), "SCREEN_VECTOR"),
    (dict(endpoint_mm=[1, 2, float("inf")]), "SCREEN_VECTOR"),
    (dict(beam_mm=0), "EXPECTED_POSITIVE_LENGTH"),
    (dict(beam_mm=float("nan")), "EXPECTED_POSITIVE_LENGTH"),
])
def test_whole_spot_and_input_validation(options, error):
    base, sku, doc = _screen()
    with pytest.raises(ValueError, match=error):
        _load(base, doc).solve(sku, "test", place=True, **options)


def test_screen_rejects_unknown_orientation_or_missing_shadows():
    base, _, doc = _screen()
    case = doc["entries"][0]["cases"][0]
    case["request"]["direction"] = "-X"
    with pytest.raises(ValueError, match="SCREEN"):
        _load(base, doc)
    case["request"]["direction"] = "+X"
    case["evidence"]["front_shadow_yz_bounds_mm"] = {}
    with pytest.raises(ValueError, match="SCREEN_SHADOW"):
        _load(base, doc)


def test_screen_cli_locks_the_full_footprint(tmp_path):
    base, sku, doc = _screen()
    cfg, mechanical, optical, out = (tmp_path / n for n in ["lib", "mech", "catalog", "snapshot"])
    cfg.write_bytes(encode(doc))
    mechanical.write_bytes(base)
    optical.write_bytes(b"{}")

    def command(*args):
        return run("assembly", "plan", "component", *args, "--catalog", str(optical), "--library", str(cfg),
                   "--library-sha256", sha256(encode(doc)).hexdigest(), mechanical=[str(mechanical)])

    args = ("solve", sku, "--case", "test", "--place", "--beam-mm", "4", "--endpoint-mm", "10", "0", "8")
    assert command(*args, "--spot-yz-mm", "36", "0", "--out", str(out))[0] == 65 and not out.exists()
    code, snap, _ = command(*args, "--spot-yz-mm", "35.5", "0", "--out", str(out))
    assert code == 0 and snap["result"]["fit"]["edge_margin_mm"] == 0
    assert command("reopen", str(out))[1] == snap
