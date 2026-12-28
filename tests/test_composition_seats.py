"""Catalog-bound trial fits, conditional clearances and rejection controls."""

import json
from types import SimpleNamespace

import pytest

from os_optics.assembly_plan import project_seat as seats
from os_optics.assembly_plan.component_trials import TrialError, encode
from os_optics.assembly_plan.composition import CompositionPlanner
from os_optics.assembly_plan.composition_layout import Layout
from os_optics.assembly_plan.kernel.geometry import Pose
from os_optics.assembly_plan.kernel.lens_seat import LensProfile, LensSurface
from os_optics.assembly_plan.part_settings import assess, read_settings
from os_optics.viewer.display_fittings import fit_mirror_rings
from test_component_micro import inputs as inputs
from test_composition_support import MOUNT, package as package, request, sha


@pytest.mark.parametrize("row", [
    {}, {"entry_diameter_mm": 1}, {"basis": "CAD_DERIVED"}, {"basis": "OTHER", "envelope_mm": 0},
    *[{"basis": "DATASHEET", "thickness_mm": x} for x in (-1, None, False, "0", float("inf"), float("nan"))],
    {"basis": "CAD_DERIVED", "unknown": 1}, {"basis": "CAD_DERIVED", "neutral_bounds_mm": [0] * 6},
    {"basis": "PREVIEW_ASSUMPTION", "neutral_bounds_mm": [-1, -2, 0, 1, 2, 8]},
])
def test_reject_invalid_settings(row):
    with pytest.raises(TrialError, match="INVALID_"):
        read_settings({"part_settings": {"a": row}}, {"a": {}})


def test_catalog_replay_and_legacy(package):
    mechanical, data = package
    original = CompositionPlanner(mechanical, b"{}", data, trusted_sha256=sha(data))
    strict = original.solve(request())
    assert "part_settings" not in strict["screening"]
    row = dict(basis="PREVIEW_ASSUMPTION", entry_diameter_mm=.025)
    for sku in ("missing", MOUNT):
        raw = encode(dict(json.loads(data), part_settings={sku: row}))
        if sku == "missing":
            with pytest.raises(TrialError, match="INVALID_PART_SETTINGS"):
                CompositionPlanner(mechanical, b"{}", raw, trusted_sha256=sha(raw))
            continue
        planner = CompositionPlanner(mechanical, b"{}", raw, trusted_sha256=sha(raw))
        assert planner.candidates(MOUNT)["part_settings"] == {sku: row}
        snap = planner.solve(request())
        assert snap["screening"]["part_settings"] == {sku: row}
        assert planner.reopen(snap) == snap and not snap["purchase_bom"]
        with pytest.raises(TrialError, match="STALE_OR_INCONSISTENT"):
            original.reopen(snap)
        with pytest.raises(TrialError, match="INVALID_COMPOSITION_REQUEST"):
            planner.solve(dict(request(), part_settings={sku: row}))


def _pair(rows, mode="screen", distance=9.9375, moving=False):
    profile = dict(mode=mode, quality="derived", bounds_mm=[-5, -5, 0, 5, 5, 10],
                   bodies=[dict(id="body", kind="box", min_mm=[-5, -5, 0], max_mm=[5, 5, 10])])
    part = dict(kind="MOUNT", mount_kind="ROTATION", centre_height_mm=5, collision=profile)
    board = SimpleNamespace(identity="base", size_x_mm=200, size_y_mm=200, thickness_mm=10)
    ids = dict(a=part, b=part)
    settings = read_settings({"part_settings": rows}, ids)
    state = Layout(SimpleNamespace(native=None, identities=ids, part_settings=settings), board, {})
    for key, x in (("a", 20), ("b", 20 + distance)):
        state.group = key
        poses = [Pose((x + 1, 80, 5))] if moving and key == "a" else []
        state.add(key, key, "MOUNT", Pose((x, 80, 5)), "board", moving_frames=poses)
    return state.export()["screening"]


def test_actual_overlap_uses_only_contributing_approximate_shapes():
    row = dict(basis="PREVIEW_ASSUMPTION", envelope_mm=.03125)
    assert _pair({"a": row})["risks"][0]["code"] == "ENVELOPE_OVERLAP"
    both = dict(a=row, b=row)
    test = _pair(both)
    assert not test["risks"] and test["refinements"] == [
        dict(code="CONDITIONAL_ENVELOPE_CONTACT", items=["b", "a"], depth_mm=.0625,
             allowances_mm=[.03125, .03125], limit_mm=.0625)]
    assert _pair(both, distance=9.9374)["risks"]
    with pytest.raises(TrialError, match="INTER_GROUP_COLLISION"):
        _pair(both, "solid")


def test_only_static_cad_can_prove_separation_of_two_housings():
    rows = {"a": dict(basis="CAD_DERIVED", neutral_bounds_mm=[-4, -5, 0, 4, 5, 10])}
    assert _pair(rows, "solid")["refinements"][0]["code"] == "SEPARATED_BY_STATIC_CAD_BOUNDS"
    with pytest.raises(TrialError, match="INTER_GROUP_COLLISION"):
        _pair(rows, "solid", 8.9)
    assert _pair(rows, "solid", moving=True)["risks"]
    with pytest.raises(TrialError, match="INVALID_NEUTRAL_BOUNDS"):
        _pair({"a": dict(rows["a"], neutral_bounds_mm=[-4, -5, 0, 6, 5, 10])}, "solid")


def _lens():
    return seats._Lens(kind="curved_lens", ring_outer_mm=16.5, entrance_diameter_mm=17, ring_throat_mm=13,
                       thread_options_mm=[16, 16.5], pitch_mm=.5, optical_skus=["OS-OPT-A"], conditions=["CAD"],
                       limits=["RIM"])


def test_thread_choice_does_not_borrow_a_more_favorable_version():
    assert assess(20 - 20.1, {"entry_diameter_mm": .1}, "entry_diameter_mm")["status"] == "CONDITIONAL"
    assert assess(-1e-13, {}, "entry_diameter_mm")["status"] == "EXCEEDS_LIMIT"
    seat = _lens()
    settings = dict(basis="PREVIEW_ASSUMPTION", entry_diameter_mm=.05)
    a, b = seats.thread_entry(seat, 16, settings)
    assert not a["selected"] and a["status"] == "EXCEEDS_LIMIT"
    assert b["selected"] and b["status"] == "CONDITIONAL" and b["gap_mm"] == pytest.approx(-.041266, abs=1e-6)
    with pytest.raises(TrialError, match="THREAD_ENTRY_OUT_OF_RANGE"):
        seats.thread_entry(seat, 16, dict(settings, entry_diameter_mm=.04))
    with pytest.raises(TrialError, match="THREAD_ENTRY_OUT_OF_RANGE"):
        seats.thread_entry(seat.model_copy(update={"ring_outer_mm": 16}), 16, settings)


def test_curved_contact_keeps_flat_recipe_and_hard_rim_checks(monkeypatch):
    seat = _lens()
    part = SimpleNamespace(size_mm=16, transmissive=True, shape=SimpleNamespace(value="ROUND"), category="LENS")
    mount = dict(holds=dict(size_mm=16), lens_seat=dict(flat_only=True, unshimmed_only=True, trial_diameter_mm=15.9,
                 shoulder_bore_mm=13, shoulder_x_mm=4, span_mm=8, ring_bore_mm=14, ring_thickness_mm=2))
    profile = LensProfile(16, LensSurface(0, 40), LensSurface(6, -45), 14)
    monkeypatch.setattr(seats, "lens_profile_of", lambda _: profile)
    fit, ring, removed = seats._lens_fit(mount, seat, part, None, dict(entry_diameter_mm=.05))
    assert fit["required_mm"] < 6 and fit["shoulder_contact_radius_mm"] == 6.5
    assert fit["ring_contact_radius_mm"] == 7 and fit["clear_aperture_mm"] == 13
    assert mount["lens_seat"]["flat_only"] and ring[0]["purpose"] == "REPLACEMENT_RING" and removed
    mount["lens_seat"]["ring_bore_mm"] = 16
    with pytest.raises(TrialError, match="LENS_SEAT_NO_RADIAL_OVERLAP"):
        seats._lens_fit(mount, seat, part, None, dict(thickness_mm=1, entry_diameter_mm=1))


def test_mirror_trial_checks_both_arms_and_true_back_clearance():
    seat = seats._Mirror(kind="front_mirror", face_x_mm=0, rear_limit_x_mm=-10, front_limit_x_mm=8,
                         entrance_diameter_mm=24, bevel_mm=.5, ring_clear_mm=18, ring_inner_mm=19,
                         ring_thickness_mm=2, ring_outer_mm=23, pilot_depth_mm=6,
                         optical_skus=["OS-OPT-X"], conditions=["PAIR"], limits=["UNVERIFIED"])
    origin = Pose((0., 0., 0.))
    hit = (0., 0., 25.)
    beams = [("p", (30., -30., 25.), hit, ("S", "M")), ("p", hit, (30., 30., 25.), ("M", "E"))]
    passages = seats.mirror_passages(beams, "M", origin, 25, seat)
    assert [x["side"] for x in passages.values()] == ["IN", "OUT"]
    assert passages[0]["front_margin_mm"] == pytest.approx(4.)
    with pytest.raises(TrialError, match="MIRROR_PATH_INCOMPLETE"):
        seats.mirror_passages(beams[:1], "M", origin, 25, seat)
    with pytest.raises(TrialError, match="MIRROR_RIM_OBSTRUCTED"):
        seats.mirror_passages(beams, "M", Pose((5., 0., 0.)), 25, seat.model_copy(update={"face_x_mm": -5}))
    mirror = SimpleNamespace(category="MIRROR", curved=False, axial_max_mm=0, axial_min_mm=-4, thickness_mm=4)
    host = dict(centre_height_mm=25, holds=dict(thickness_max_mm=3.95), mechanisms=[])
    with pytest.raises(TrialError, match="OPTIC_TOO_THICK"):
        seats._mirror_fit(host, seat, mirror, {})
    fit, rings, _ = seats._mirror_fit(host, seat, mirror, dict(thickness_mm=.06))
    assert fit["axial"]["status"] == "CONDITIONAL" and fit["rear_contact_x_mm"] == -4
    meshes, info = fit_mirror_rings((), host, {r["purpose"]: r for r in rings})
    assert min(m.positions[:, 0].min() for m in meshes) == -6 and info["display_retainers"] == "assumed_opposed_rings"
    mirror.axial_min_mm = -9
    with pytest.raises(TrialError, match="OPTIC_TOO_THICK"):
        seats._mirror_fit(host, seat, mirror, dict(thickness_mm=10))
