"""Opt-in single-part laser clamp catalogs."""

import json
from dataclasses import replace
from itertools import combinations

import pytest

from mechanical_fixture import OPENSCI_FIXTURE, fixture_document
from os_optics.assembly_plan.kernel.catalog import KLaserClamp, KernelCatalog
from os_optics.assembly_plan.mechanical import (
    LaserClampIdentityV1,
    MechanicalCatalogError,
    MechanicalSources,
    canonical_mechanical_bytes,
    load_mechanical_catalog,
    load_mechanical_document,
    seal_mechanical_document,
)
from os_optics.cli import main

SKU = "OS-MECH-LASER-CLAMP-D25-60-S117-H62"
SUPPLIER = {
    "clamp_diameter_range_mm": [25, 60],
    "base_tilt_range_deg": [-3, 3],
    "contact_points_per_ring": 3,
    "screw_tip_material": "NYLON",
    "adjuster_thread": "M6x0.25",
    "support_thread": "M6",
    "ring_fastener_thread": "M4",
}
CAD = {
    "ring_centres_x_mm": [-58.5, 58.5],
    "ring_axis_height_mm": 62,
    "ring_width_mm": 13,
    "ring_bore_diameter_mm": 60,
    "tip_plane_radius_mm": 7.504951923,
    "base_length_mm": 130,
    "base_width_mm": 55,
    "base_thickness_mm": 10,
    "base_stack_height_mm": 27,
    "end_plate_thickness_mm": 1.5,
    "support_hole_x_mm": [-40.5, 34.5],
    "support_pilot_diameter_mm": 5,
    "centre_hole_x_mm": -3,
    "lower_centre_bore_mm": 6.6,
    "upper_centre_bore_mm": 12,
    "ring_station_x_mm": [-58.5, -25, 25, 58.5],
    "ring_hole_offset_y_mm": 11,
    "lower_passage_diameter_mm": 8,
    "lower_entry_diameter_mm": 9,
    "upper_recess_diameter_mm": 8,
    "upper_recess_depth_mm": 4.6,
    "upper_passage_diameter_mm": 4.5,
    "foot_pilot_diameter_mm": 3.3,
    "knob_x_mm": 55,
    "knob_radius_mm": 6,
    "knob_drop_mm": 19.6596,
    "pose_min_mm": [-69.0333, -50.7623, -19.6596],
    "pose_max_mm": [65, 50.7622, 117.44],
}
BASIS = dict.fromkeys(SUPPLIER, "DATASHEET") | dict.fromkeys(CAD, "CAD_DERIVED")


@pytest.fixture
def row():
    return dict(
        kind="LASER_CLAMP", opensci_sku=SKU,
        display_name="Dual-ring laser clamp, 25-60 mm", display_name_zh_cn="双环激光头夹，夹持直径 25–60 毫米",
        profile={"kind": "SINGLE", "conservative_parameters": []},
        visual=[], color_rgb=[0.2, 0.2, 0.2], basis=BASIS.copy(), **SUPPLIER, **CAD,
    )


def _bytes(doc):
    return canonical_mechanical_bytes(seal_mechanical_document(doc))


@pytest.fixture
def trial(row):
    doc = fixture_document(OPENSCI_FIXTURE)
    doc["schema_version"] = "1.2"
    doc["identities"] = sorted([*doc["identities"], row], key=lambda identity: identity["opensci_sku"])
    return doc


def test_round_trip_and_kernel_filtering(trial):
    data = _bytes(trial)
    catalog = load_mechanical_catalog(data)
    assert canonical_mechanical_bytes(catalog) == data
    clamp = catalog.identity(SKU)
    assert isinstance(clamp, LaserClampIdentityV1)
    assert clamp.ring_count == 2
    assert clamp.ring_centres_x_mm == (-58.5, 58.5)
    assert clamp.ring_spacing_mm == 117
    assert len(clamp.contact_directions_yz) == clamp.contact_points_per_ring
    assert clamp.contact_directions_yz[0] == (0.0, 1.0)
    for y, z in clamp.contact_directions_yz:
        assert y * y + z * z == pytest.approx(1)
    for (y1, z1), (y2, z2) in combinations(clamp.contact_directions_yz, 2):
        assert y1 * y2 + z1 * z2 == pytest.approx(-0.5)
    assert not {"ring_count", "ring_spacing_mm", "contact_directions_yz"} & clamp.payload().keys()

    kernel = KernelCatalog.from_sources(MechanicalSources.of(data))
    view = kernel.member(SKU)
    assert isinstance(view, KLaserClamp)
    assert view.laser_clamp == clamp
    assert view.role == "LASER_CLAMP"
    assert view.visual == ()
    assert dict(view.basis) == BASIS
    assert kernel.laser_clamps == (view,)
    assert kernel.restricted_to({SKU}).laser_clamps == (view,)
    restricted = kernel.restricted_to(set())
    assert restricted.laser_clamps == ()
    assert restricted.member(SKU) is None
    with pytest.raises(ValueError, match="duplicate identity"):
        replace(kernel, laser_clamps=(view, view))


@pytest.mark.parametrize("version", ["1.0", "1.1"])
def test_older_schema_rejects_laser_clamp(trial, version):
    trial["schema_version"] = version
    with pytest.raises(MechanicalCatalogError) as error:
        load_mechanical_catalog(_bytes(trial))
    assert "LASER_CLAMP requires mechanical schema 1.2" in str(error.value.problems)


@pytest.mark.parametrize("source", ["STORE", "PLAN"])
def test_implicit_sources_reject_laser_clamp(trial, source):
    with pytest.raises(MechanicalCatalogError, match="LASER_CLAMP requires an explicit local"):
        load_mechanical_document(_bytes(trial), source=source)
    legacy = _bytes(fixture_document(OPENSCI_FIXTURE))
    assert load_mechanical_document(legacy, source=source).document.identity(SKU) is None


@pytest.mark.parametrize("source", ["DIRECT", "FILE", "ENVIRONMENT"])
def test_explicit_sources_accept_laser_clamp(trial, source):
    assert load_mechanical_document(_bytes(trial), source=source).document.identity(SKU)


@pytest.mark.parametrize("field", [*SUPPLIER, *CAD, "visual", "basis"])
def test_all_facts_are_required(row, field):
    del row[field]
    with pytest.raises(ValueError, match=field):
        LaserClampIdentityV1.model_validate(row)


@pytest.mark.parametrize(("field", "value"), [
    ("clamp_diameter_range_mm", [True, 60]),
    ("clamp_diameter_range_mm", [25, "60"]),
    ("clamp_diameter_range_mm", [60, 25]),
    ("clamp_diameter_range_mm", [25, 61]),
    ("base_tilt_range_deg", [1, 3]),
    ("base_tilt_range_deg", [3, -3]),
    ("contact_points_per_ring", 3.0),
    ("contact_points_per_ring", 4),
    ("support_thread", "M4"),
    ("ring_fastener_thread", "M6"),
    ("screw_tip_material", "STEEL"),
    ("ring_centres_x_mm", [-58.5, 58.5, 61]),
    ("ring_centres_x_mm", [-58.5, 57.5]),
    ("ring_centres_x_mm", [58.5, -58.5]),
    ("ring_width_mm", 14),
    ("ring_bore_diameter_mm", float("inf")),
    ("tip_plane_radius_mm", 30),
    ("base_stack_height_mm", 210),
    ("base_stack_height_mm", 20),
    ("support_hole_x_mm", [-64, 34.5]),
    ("support_hole_x_mm", [float("nan"), 34.5]),
    ("ring_station_x_mm", [-58.5, -25, -25, 58.5]),
    ("ring_station_x_mm", [-58.5, -25, 25, 58]),
    ("ring_hole_offset_y_mm", 25),
    ("lower_entry_diameter_mm", 7),
    ("upper_recess_depth_mm", 10),
    ("upper_passage_diameter_mm", 8),
    ("knob_x_mm", 65),
    ("knob_x_mm", -55),
    ("pose_min_mm", [-65, -50.7623, -19.6596]),
    ("pose_min_mm", [-69.0333, -50.7623, -19]),
    ("pose_max_mm", [65, 25, 117.44]),
    ("visual", [{"kind": "BOX", "finish": "BODY", "min_mm": [0, 0, 0], "max_mm": [1, 1, 1]}]),
    ("basis", BASIS | {"base_tilt_range_deg": "CAD_DERIVED"}),
    ("basis", BASIS | {"ring_centres_x_mm": "DATASHEET"}),
    ("basis", BASIS | {"pose_min_mm": {"asset_sha256": "0" * 64}}),
    ("archive_sha256", "0" * 64),
    ("offer_sku_id", "123456789"),
    ("evidence", []),
    ("axis_height_range_mm", [62, 62]),
    ("ring_spacing_options_mm", [117]),
    ("screw_travel_mm", [0, 15]),
])
def test_reject_invalid_geometry_or_non_public_fields(row, field, value):
    with pytest.raises(ValueError):
        LaserClampIdentityV1.model_validate(row | {field: value})


def test_cli_list_and_show(trial, tmp_path, capsys):
    path = tmp_path / "mechanical.json"
    path.write_bytes(_bytes(trial))
    local = ["--mechanical", str(path)]
    assert main(["catalog", "mechanical", "list", "--kind", "LASER_CLAMP", *local]) == 0
    rows = json.loads(capsys.readouterr().out)["identities"]
    assert [entry["opensci_sku"] for entry in rows] == [SKU]
    assert rows[0]["facts"]["clamp_diameter_range_mm"] == [25, 60]
    assert rows[0]["facts"]["ring_centres_x_mm"] == [-58.5, 58.5]

    assert main(["catalog", "mechanical", "show", SKU, *local]) == 0
    shown = json.loads(capsys.readouterr().out)["identity"]
    assert shown["visual"] == []
    assert shown["basis"] == BASIS
    assert {field: shown[field] for field in (*SUPPLIER, *CAD)} == SUPPLIER | CAD
