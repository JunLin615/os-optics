"""A customer sleeve centres a bare plate, but never changes the native mount or authorizes a purchase."""

import json

import pytest

import derive_helpers as h
import mechanical_fixture
from os_optics import assembly_plan as ap
from os_optics.assembly_plan.component_trials import TrialError, encode
from os_optics.assembly_plan.composition import CompositionPlanner, LIBRARY
from os_optics.local import load_public_catalog
from test_component_micro import MOUNT, inputs as inputs
from test_plan_collision import box
from test_plan_lens_seat import packed
from test_project_fit import _plate, _project, _sha

NAME = "centering-sleeve:" + MOUNT


def _planner(tmp_path, inputs, *, opening=23., thickness=2., stop=4.25, supplied="OPTIC", height=120., axis="Rz"):
    doc = json.loads(inputs[0])
    slot = next(i for i, row in enumerate(doc["identities"]) if row["kind"] == "MOUNT")
    mount = next(m for m in mechanical_fixture.mounts() if m["mount_kind"] == "ROTATION")
    lo, hi = mount["envelope"]["min_mm"], mount["envelope"]["max_mm"]
    mount.update(opensci_sku=MOUNT, collision=dict(quality="derived", mode="solid", bounds_mm=lo + hi,
                                                  bodies=[box("b0", lo, hi)]))
    if stop is not None:
        mount["seat_stop_x_mm"] = stop
        mount["basis"]["seat_stop_x_mm"] = "PREVIEW_ASSUMPTION"
    mount["holds"].update(clear_aperture_mm=opening, size_tolerance_mm=0., thickness_max_mm=9.)
    doc["identities"][slot] = mount
    raw = packed(doc)
    products = json.loads(_plate(25, thickness))
    products["schema_version"] = "3.1"
    for product in products["products"]:
        product.update(opensci_mounting="NOT_AVAILABLE", delivered_form="OPTIC")
    plate = next(p for p in products["products"] if p["optical_sku"] == h.HWP)
    plate["delivered_form"] = supplied
    plate["specifications"]["clear_aperture_diameter_mm"]["value"] = "22.5"
    plate["simulation_models"][0]["clear_radius_mm"] = "11.25"
    optical = encode(products)
    path = tmp_path / "plan"
    project = _project()
    project["components"][-1]["retained_dofs"] = [dict(axis=axis, frame="COMPONENT_LOCAL", control="MANUAL")]
    ap.derive_plan(project, mechanical=[raw], catalog=load_public_catalog(optical), out_dir=path,
                   options={"beam_height_mm": height})
    lib = encode(dict(schema=LIBRARY, schema_version="1.0",
                      bindings=dict(mechanical_sha256=_sha(raw), optical_sha256=_sha(optical)),
                      recipes={"other": dict(kind="local", sku=MOUNT)}))
    return CompositionPlanner(raw, optical, lib, trusted_sha256=_sha(lib), plan=path)


def test_locked_hole_does_not_lock_first_support(tmp_path, inputs, monkeypatch):
    from os_optics.assembly_plan import centering_sleeve

    planner = _planner(tmp_path, inputs)
    result = planner.candidates(instance="HWP", geometry_only=True, sku=MOUNT)
    row = result["recipes"][NAME]
    choice = dict(row["choice"], approve=row["requires"], grid=row["holes"][0])
    choice.pop("support")
    request = dict(board_sku=result["board_sku"], base_digest=planner.pins["base_digest"],
                   groups=[dict(id="polarizer", choices=[choice], require_board=True)])
    supports = centering_sleeve._supports
    support = centering_sleeve.support
    calls = []

    def obstruct_first(planner, draft, parts, grid, *args, **kwargs):
        calls.append(grid)
        if len(calls) == 1:
            draft.claim("first", [grid])
            raise TrialError("INTER_GROUP_COLLISION")
        return support(planner, draft, parts, grid, *args, **kwargs)

    monkeypatch.setattr(centering_sleeve, "_supports", lambda *a: supports(*a)[:1] * 2)
    monkeypatch.setattr(centering_sleeve, "support", obstruct_first)
    solved = planner.solve(request)
    assert calls == [choice["grid"], choice["grid"]]
    assert solved["groups"]["polarizer"]["grid"] == choice["grid"]


def test_sleeve_preserves_native_target_and_requires_explicit_approval(tmp_path, inputs):
    planner = _planner(tmp_path, inputs)
    assert NAME not in planner.candidates(instance="HWP")["recipes"]
    assert NAME not in planner.candidates(instance="HWP", geometry_only=True, sku="some-other-mount")["recipes"]
    result = planner.candidates(instance="HWP", geometry_only=True, sku=MOUNT)
    assert NAME in result["recipes"], result["rejected"]
    row = result["recipes"][NAME]
    assert row["requires"] == ["GEOMETRY_ONLY", "ASSUMED_CENTERING_SLEEVE"]
    choice = dict(row["choice"], approve=["GEOMETRY_ONLY"])
    request = dict(board_sku=result["board_sku"], base_digest=planner.pins["base_digest"],
                   groups=[dict(id="polarizer", choices=[choice], require_board=True)])
    with pytest.raises(TrialError) as error:
        planner.solve(request)
    assert error.value.details["failures"][0]["reason"] == "APPROVAL_REQUIRED"
    choice["approve"] = row["requires"]
    snapshot = planner.solve(request)
    assert snapshot["physical_fit"] == "UNVERIFIED" and not snapshot["purchase_bom"]
    assert planner.reopen(snapshot) == snapshot
    group = snapshot["groups"]["polarizer"]
    assert group["scope"] == "GEOMETRY_ONLY"
    assert group["fit"]["radial_seat_overlap_mm"] == 1.
    assert group["fit"]["radial_clearance_mm"] == .25
    assert group["fit"]["rotation_range_deg"] == [-180., 180.]
    assert group["fit"]["seat_stop_basis"] == "PREVIEW_ASSUMPTION"
    assert group["fit"]["axis"] == pytest.approx([1., 0., 0.])
    assert group["fit"]["sleeve"]["wall_mm"] == pytest.approx(.2)
    assert "ROTATION_COUPLING_AND_LOCK" in group["unverified"]
    rows = {p["id"]: p for p in snapshot["design_bom"]["parts"]}
    assert rows[group["target"]]["parent"] == "polarizer.sleeve"
    native = planner.native[0].item(group["target"])
    assert rows[group["target"]]["pose"] == json.loads(native.placement.pose_in_lab.model_dump_json())
    assert group["fit"]["axis_point_mm"] == rows[group["target"]]["pose"]["position_mm"]
    shim = rows["polarizer.sleeve"]
    assert shim["source"] == "CUSTOMER_SUPPLIED" and shim["sku"] is None
    assert shim["parent"] == "polarizer.mount" and rows[shim["parent"]]["sku"] == MOUNT
    assert planner.catalog.member(MOUNT).holds.size_mm == 25.4
    sleeve, = [p for p in planner.scene(snapshot).parts if p.part_id == "polarizer.sleeve"]
    assert sleeve.meshes and sleeve.facts["display_source"] == "PREVIEW_ASSUMPTION"
    choice["grid"] = group["grid"]
    with pytest.raises(TrialError) as blocked:
        planner.solve(dict(request, occupied=[choice["grid"]]))
    assert blocked.value.details["failures"][0]["reason"] == "BOARD_HOLE_OCCUPIED"
    choice["support"]["post_sku"] = MOUNT
    with pytest.raises(TrialError) as invalid:
        planner.solve(request)
    assert invalid.value.details["failures"][0]["reason"] == "NO_COMPATIBLE_SUPPORT"


@pytest.mark.parametrize("settings,reason", [
    (dict(opening=22.), "CLEAR_APERTURE_CLIPPED"),
    (dict(opening=25.), "NO_RADIAL_SEAT_OVERLAP"),
    (dict(thickness=9.1), "ROTATION_THICKNESS_MISMATCH"),
    (dict(stop=None), "SEAT_STOP_REQUIRED"),
    (dict(stop=19.), "SLEEVE_OUTSIDE_MOUNT"),
    (dict(supplied="HOUSED"), "OPTIC_MOUNTING_UNAVAILABLE"),
    (dict(height=180.), "NO_COMPATIBLE_SUPPORT"),
    (dict(axis="Rx"), "ROTATION_CONTROL_MISMATCH"),
])
def test_sleeve_cannot_override_mount_limits(tmp_path, inputs, settings, reason):
    planner = _planner(tmp_path, inputs, **settings)
    result = planner.candidates(instance="HWP", geometry_only=True)
    assert NAME not in result["recipes"] and result["rejected"][NAME]["reason"] == reason
