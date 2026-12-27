"""Native iris chain placement, independent of the compiler and private catalogs."""

from dataclasses import replace

import pytest

from os_optics.assembly_plan.kernel.catalog import KernelCatalog
from os_optics.assembly_plan.kernel.iris import IrisPlacement, IrisRequest, place_iris_chain
from os_optics.assembly_plan.mechanical import MechanicalSources, canonical_mechanical_bytes, seal_mechanical_document
from test_mechanical_iris import LARGE, SMALL, trial  # noqa: F401
from test_plan_fork_clamp import catalog as stepped_document

BOARD = "OS-MECH-TEST-BREADBOARD-300X300-M6G25"
FORK = "OS-MECH-TEST-FORK"
POST = "OS-MECH-TEST-POST-D12P7-L75"
HOLDER = "OS-MECH-TEST-HOLDER-D12P7-H50"


@pytest.fixture
def kit(trial):  # noqa: F811
    doc = stepped_document()
    doc["schema_version"] = "1.2"
    doc["identities"] += [row for row in trial[0]["identities"] if row["kind"] == "IRIS_DIAPHRAGM"]
    doc["identities"].sort(key=lambda row: row["opensci_sku"])
    raw = canonical_mechanical_bytes(seal_mechanical_document(doc))
    cat = KernelCatalog.from_sources(MechanicalSources.of(raw))
    fork = cat.member(FORK)
    fork = replace(fork, fork=fork.fork.model_copy(update={"slot_start_mm": 25., "slot_end_mm": 55.}))
    post = cat.member(POST)
    post = replace(post, top_stud_removable=True, upper_tapped_thread="M4", upper_thread_marked_depth_mm=6.)
    holder = replace(cat.member(HOLDER), height_mm=45., insertion_min_mm=18.01602540378444, insertion_max_mm=45.)
    return replace(cat, posts=(post,), holders=(holder,), clamps=(fork,))


def request(**updates):
    fields = dict(board_sku=BOARD, fork_sku=FORK, opening_diameter_mm=8,
                  hole=(5, 4), stud_mode="REPLACEMENT", stud_length_mm=6, stud_projection_mm=2)
    return IrisRequest(**(fields | updates))


def test_iris_hole_selection_near_a_board_edge(kit):
    args = dict(origin_mm=(262.5, 112.5, 105))
    assert place_iris_chain(request(hole=(9, 4), **args), kit).hole == (9, 4)
    with pytest.raises(ValueError, match="NO_REACHABLE_FREE_HOLE"):
        place_iris_chain(request(hole=(11, 4), **args), kit)


@pytest.mark.parametrize(("diameter", "sku"), [(1, SMALL), (1.5, SMALL), (8, SMALL), (12, SMALL), (13, LARGE), (25, LARGE)])
def test_aperture_selection_and_pose(kit, diameter, sku):
    result = place_iris_chain(request(opening_diameter_mm=diameter), kit)
    assert (result.iris_sku, result.post_sku, result.holder_sku) == (sku, POST, HOLDER)
    assert result.optic_mm == (100, 100, 105)
    assert result.axis == (1, 0, 0)
    assert result.post_top_mm == pytest.approx((100, 100, 92.2 if sku == SMALL else 82.4))
    assert result.insertion_mm == pytest.approx(27.8 if sku == SMALL else 37.6)
    assert result.insertion_range_mm == pytest.approx((18.51602540378444, 45))
    assert result.hole == (5, 4)
    assert result.hole_xy_mm == (137.5, 112.5)
    assert result.yaw_deg == pytest.approx(18.434948823)
    assert result.opening_diameter_mm == diameter
    assert (result.stud_length_mm, result.stud_projection_mm, result.post_engagement_mm) == (6, 2, 4)
    assert result.core_clearance_mm == pytest.approx(0.3225 if sku == SMALL else 2.08975)
    assert result.contact_uncertainties == ()
    assert IrisPlacement.model_validate_json(result.model_dump_json()) == result


@pytest.mark.parametrize(("updates", "reason"), [
    ({"opening_diameter_mm": 0.9}, "APERTURE_OUT_OF_RANGE"),
    ({"opening_diameter_mm": 25.1}, "APERTURE_OUT_OF_RANGE"),
    ({"iris_sku": SMALL, "opening_diameter_mm": 13}, "APERTURE_OUT_OF_RANGE"),
    ({"axis": (1, 0, 0.1)}, "HORIZONTAL_UNIT_AXIS_REQUIRED"),
    ({"axis": (0.9, 0, 0)}, "HORIZONTAL_UNIT_AXIS_REQUIRED"),
    ({"origin_mm": (100, 100, 115), "iris_sku": SMALL, "stud_mode": "REFERENCE"}, "HEIGHT_OUT_OF_RANGE"),
    ({"stud_mode": "REFERENCE", "stud_length_mm": None, "stud_projection_mm": None}, "STUD_AXIAL_INTERFERENCE"),
    ({"stud_mode": "REFERENCE"}, "INVALID_STUD"),
    ({"stud_length_mm": None}, "INVALID_STUD"),
    ({"stud_length_mm": 0}, "INVALID_STUD"),
    ({"stud_projection_mm": -1}, "INVALID_STUD"),
    ({"stud_projection_mm": 6}, "INVALID_STUD"),
    ({"iris_sku": SMALL, "stud_projection_mm": 2.3225}, "STUD_AXIAL_INTERFERENCE"),
    ({"iris_sku": LARGE, "stud_projection_mm": 4.08975}, "STUD_AXIAL_INTERFERENCE"),
    ({"stud_length_mm": 10, "occupied": ((5, 4),)}, "POST_STUD_DEPTH_EXCEEDED"),
    ({"occupied": ((5, 4),)}, "NO_REACHABLE_FREE_HOLE"),
    ({"hole": (-1, 4)}, "NO_REACHABLE_FREE_HOLE"),
])
def test_refusals(kit, updates, reason):
    with pytest.raises(ValueError, match=reason):
        place_iris_chain(request(**updates), kit)


@pytest.mark.parametrize("updates", [
    {"opening_diameter_mm": "8"}, {"axis": (True, 0, 0)}, {"hole": (5., 4)}, {"extra": 1},
])
def test_request_rejects_coercion_and_extra_fields(updates):
    with pytest.raises(ValueError):
        request(**updates)


def test_auto_support_and_free_hole(kit):
    post = kit.posts[0]
    best = replace(post, identity=POST + "-LONGER", length_mm=79.)
    kit = replace(kit, posts=(post, best))
    first = place_iris_chain(request(hole=None), kit)
    assert first.post_sku == best.identity
    second = place_iris_chain(request(hole=None, occupied=(first.hole,)), kit)
    assert second.post_sku == best.identity
    assert second.hole != first.hole


def test_screw_head_must_bridge_the_slot(kit):
    fork = kit.member(FORK)
    small = fork.fork.model_copy(update={"screw_head_diameter_mm": 5., "screw_head_height_mm": 3.,
                                         "screw_seat_height_mm": 4.5})
    bad = replace(kit, clamps=(replace(fork, fork=small),), _index={})
    with pytest.raises(ValueError, match="NO_REACHABLE_FREE_HOLE"):
        place_iris_chain(request(), bad)
