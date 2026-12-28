"""Seated lens trials on invented hardware, isolated from ordinary post selection."""

import json

import pytest

from derive_helpers import OPTICAL_FIXTURE, optical_catalog
from local_helpers import PCX_F100, catalog_document
from os_optics.assembly_plan.component_micro import solve
from os_optics.assembly_plan.kernel import KernelCatalog, Pose
from os_optics.assembly_plan.mechanical import MechanicalSources
from test_iris_kernel import BOARD, FORK, HOLDER, POST
from test_plan_collision import box, cylinder
from test_plan_fork_clamp import catalog
from test_plan_lens_seat import MOUNT, add_mount, packed


@pytest.fixture
def inputs():
    doc = catalog()
    doc.update(schema_version="1.3", mechanical_version="m3.0123456789ab")
    mount = add_mount(doc, size=25.4, trial=25.4, shoulder_bore=24., ring_bore=22., thread="M3")
    doc["identities"] = [i for i in doc["identities"] if i["opensci_sku"] in (BOARD, HOLDER, FORK, POST, MOUNT)]
    for row in doc["identities"]:
        if row["kind"] == "POST":
            row.update(top_stud_removable=True, upper_tapped_thread="M4", upper_thread_marked_depth_mm=7.)
            bodies = [box("b0", [-7, -7, 0], [7, 7, 75]),
                      dict(cylinder(2., 12.), id="b1", center_mm=[0., 0., 77.])]
        elif row["kind"] == "POST_HOLDER":
            bodies = [dict(cylinder(16., 50.), id="b0")]
        elif row["kind"] == "BREADBOARD":
            bodies = [box("b0", [0, 0, 0], [300, 300, row["thickness_mm"]])]
        else:
            bounds = mount["envelope"] if row["kind"] == "MOUNT" else row["body"]
            bodies = [box("b0", bounds["min_mm"], bounds["max_mm"])]
        row["collision"] = dict(quality="derived", mode="solid", bounds_mm=[-500] * 3 + [500] * 3, bodies=bodies)
    evidence = dict(mount_marked_mm=5., mount_straight_mm=4.5, barrel_mm=27., shoulder_land_mm=[24., 28.],
                    supplied=dict(outer_mm=28., thickness_mm=2., throat_mm=22., land_mm=[23., 26.], bevel_deg=45.),
                    replacement=dict(outer_mm=26.8, thickness_mm=2., throat_mm=21., pitch_mm=1.,
                                     land_mm=[23.4, 26.], bevel_deg=45.))
    request = dict(post_sku=POST, holder_sku=HOLDER, clamp_sku=FORK, beam_height_mm=120.,
                   remove_original_stud=True, stud=dict(post_thread="M4", mount_thread="M3", length_mm=8.,
                                                        post_insert_mm=5., mount_insert_mm=3.),
                   ring=dict(source="replacement", outer_mm=26.8, thickness_mm=2., throat_mm=21., pitch_mm=1.),
                   optic=dict(source="synthetic_flat", diameter_mm=25.4, thickness_mm=7.))
    return packed(doc), dict(id="example", request=request, evidence=evidence)


def run(inputs, optical=b""):
    raw, case = inputs
    return solve(raw, optical, dict(sku=MOUNT, kind="fixed_lens", cases=[case]), case, case["request"])


def test_explicit_changes_recompute_contact_and_placement(inputs):
    result = run(inputs)
    assert result == json.loads(json.dumps(result, allow_nan=False))
    assert result["status"] == "INCOMPLETE" and result["purchase_bom"] == []
    assert result["physical_fit"] == "UNVERIFIED" and result["optical_clearance"] == "NOT_RUN"
    assert result["stud_fit"] == dict(post_mark_margin_mm=2., mount_mark_margin_mm=2., mount_straight_margin_mm=1.5)
    assert result["seat"]["remaining_mm"] == 0 and result["seat"]["ring_outer_x_mm"] == -5.
    assert result["seat"]["ring_contact_radius_mm"] == 11.7 and result["seat"]["clear_aperture_mm"] == 21.
    mount = result["poses"]["OPTIC_MOUNT"]
    lens = result["poses"]["OPTIC"]
    assert lens["position_mm"][2] == 120 and result["insertion_depth_mm"] == 30.
    pose = Pose(tuple(mount["position_mm"]), tuple(mount["quaternion_wxyz"]))
    assert pose.apply((-3., 0., 25.)) == pytest.approx(lens["position_mm"])
    bom = result["design_bom"]
    assert {p["role"] for p in bom["removed"]} == {"ORIGINAL_STUD", "SUPPLIED_RING"}
    assert {p["purpose"] for p in bom["accessories"]} >= {"REPLACEMENT_STUD", "REPLACEMENT_RING"}
    assert {p.get("sku") for p in bom["parts"]} == {MOUNT, POST, FORK, HOLDER, BOARD, None}
    catalog = KernelCatalog.from_sources(MechanicalSources.of(inputs[0]))
    assert not catalog.member(MOUNT).accepts_post(catalog.member(POST))


@pytest.mark.parametrize("field,change,reason", [
    ("remove_original_stud", False, "REMOVE_ORIGINAL_STUD_REQUIRED"),
    ("stud", None, "stud"),
    ("stud", dict(mount_thread="M4"), "STUD_THREAD_MISMATCH"),
    ("stud", dict(length_mm=10., mount_insert_mm=5.), "INVALID_STUD_INSERTION"),
    ("stud", dict(length_mm=11., post_insert_mm=8.), "INVALID_STUD_INSERTION"),
    ("ring", None, "ring"),
    ("ring", dict(pitch_mm=0.75), "REPLACEMENT_RING_MISMATCH"),
    ("optic", dict(thickness_mm=7.01), "OPTIC_TOO_THICK"),
    ("optic", dict(diameter_mm=25.), "SIZE_MISMATCH"),
])
def test_physical_refusals_even_if_the_case_itself_changes(inputs, field, change, reason):
    req = inputs[1]["request"]
    if isinstance(change, dict):
        req[field].update(change)
    else:
        req[field] = change
    with pytest.raises(ValueError, match=reason):
        run(inputs)


def test_supplied_ring_and_catalog_eligibility(inputs):
    _, case = inputs
    case["request"]["ring"] = dict(source="supplied")
    with pytest.raises(ValueError, match="RING_OR_SHOULDER_MISMATCH"):
        run(inputs)
    case["evidence"]["supplied"]["outer_mm"] = 26.5
    case["request"]["optic"] = dict(source="catalog", sku=PCX_F100)
    solution = run(inputs, OPTICAL_FIXTURE.read_bytes())
    assert solution["seat"]["required_mm"] < 3.6
    assert [p["role"] for p in solution["design_bom"]["removed"]] == ["ORIGINAL_STUD"]
    restricted = optical_catalog(**{PCX_F100: {"opensci_mounting": "NOT_AVAILABLE"}}).model_dump_json().encode()
    with pytest.raises(ValueError, match="OPTIC_SOURCE_MISMATCH"):
        run(inputs, restricted)
    case["request"]["optic"]["source"] = "geometry_only"
    assert run(inputs, restricted)["design_bom"]["parts"][-1]["source"] == "geometry_only"


def test_bevel_interference_between_clear_endpoints(inputs):
    # The front sphere's minimum gap is at 16 / sqrt(2), inside the 10.5 to 11.7 mm bevel.
    doc = catalog_document()
    product = next(p for p in doc["products"] if p["optical_sku"] == PCX_F100)
    product["design_geometry"]["z_max_mm"] = product["specifications"]["thickness_mm"]["value"] = "7.5"
    front, rear = product["simulation_models"][0]["surfaces"]
    front["radius_mm"], rear["vertex_z_mm"] = "16", "7.5"
    inputs[1]["request"]["optic"] = dict(source="catalog", sku=PCX_F100)
    with pytest.raises(ValueError, match="BEVEL_INTERFERENCE"):
        run(inputs, json.dumps(doc).encode())
