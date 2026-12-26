"""Opt-in single-part iris catalogs."""

import json
from dataclasses import replace

import pytest

from mechanical_fixture import OPENSCI_FIXTURE, fixture_document
from os_optics.assembly_plan.kernel.catalog import KIris, KernelCatalog
from os_optics.assembly_plan.mechanical import (
    IrisDiaphragmIdentityV1,
    MechanicalCatalogError,
    MechanicalSources,
    canonical_mechanical_bytes,
    load_mechanical_catalog,
    load_mechanical_document,
    seal_mechanical_document,
)
from os_optics.cli import main

SMALL = "OS-MECH-IRIS-D1-12-H12P8"
LARGE = "OS-MECH-IRIS-D1P5-25-H22P6"
SUPPLIER_FIELDS = ("aperture_range_mm", "bottom_thread", "adjustment_method")
CAD_FIELDS = ("centre_height_mm", "body_diameter_mm", "body_thickness_mm", "axis_offset_mm", "core_radius_mm")
BASIS = dict.fromkeys(SUPPLIER_FIELDS, "DATASHEET") | dict.fromkeys(CAD_FIELDS, "CAD_DERIVED")


def _bytes(doc):
    return canonical_mechanical_bytes(seal_mechanical_document(doc))


@pytest.fixture
def trial():
    doc = fixture_document(OPENSCI_FIXTURE)
    doc["schema_version"] = "1.2"
    small = dict(
        kind="IRIS_DIAPHRAGM", opensci_sku=SMALL,
        display_name="Manual iris 1-12 mm", display_name_zh_cn="可变光阑，孔径 1-12 毫米",
        description_zh_cn="手动拨杆调节，底部带 M4-6H 安装螺纹。",
        profile=dict(kind="SINGLE", conservative_parameters=[]),
        visual=[], color_rgb=[0.2, 0.2, 0.2], basis=BASIS.copy(),
        aperture_range_mm=[1, 12], centre_height_mm=12.8, body_diameter_mm=24.4,
        body_thickness_mm=6, axis_offset_mm=1, core_radius_mm=10.4775,
        bottom_thread="M4-6H", adjustment_method="MANUAL_LEVER",
    )
    large = dict(
        small, opensci_sku=LARGE, display_name="Manual iris 1.5-25 mm",
        display_name_zh_cn="可变光阑，孔径 1.5-25 毫米", aperture_range_mm=[1.5, 25],
        centre_height_mm=22.6, body_diameter_mm=44, body_thickness_mm=8, core_radius_mm=18.51025,
    )
    doc["identities"] = sorted([*doc["identities"], large, small], key=lambda row: row["opensci_sku"])
    return doc, small


def test_iris_round_trip_and_kernel_filtering(trial):
    doc, _ = trial
    data = _bytes(doc)
    catalog = load_mechanical_catalog(data)
    kernel = KernelCatalog.from_sources(MechanicalSources.of(data))
    assert canonical_mechanical_bytes(catalog) == data
    assert tuple(view.identity for view in kernel.irises) == (SMALL, LARGE)
    for sku, contact in ((SMALL, 2.3225), (LARGE, 4.08975)):
        iris = catalog.identity(sku)
        view = kernel.member(sku)
        assert isinstance(iris, IrisDiaphragmIdentityV1)
        assert isinstance(view, KIris) and view.iris == iris
        assert view.role == "IRIS_DIAPHRAGM"
        assert view.visual == iris.visual == ()
        assert iris.first_contact_mm == pytest.approx(contact)
        assert "first_contact_mm" not in iris.payload()
        assert dict(view.basis) == BASIS
    restricted = kernel.restricted_to({LARGE})
    assert restricted.irises == (kernel.member(LARGE),)
    assert restricted.member(SMALL) is None
    assert restricted.member(LARGE) == kernel.member(LARGE)
    with pytest.raises(ValueError, match="duplicate identity"):
        replace(kernel, irises=kernel.irises * 2)


@pytest.mark.parametrize("version", ["1.0", "1.1"])
def test_older_schema_rejects_iris(trial, version):
    doc, _ = trial
    doc["schema_version"] = version
    with pytest.raises(MechanicalCatalogError) as error:
        load_mechanical_catalog(_bytes(doc))
    assert "IRIS_DIAPHRAGM requires mechanical schema 1.2" in str(error.value.problems)


@pytest.mark.parametrize("source", ["STORE", "PLAN"])
def test_implicit_sources_reject_iris(trial, source):
    doc, _ = trial
    with pytest.raises(MechanicalCatalogError, match="explicit local"):
        load_mechanical_document(_bytes(doc), source=source)
    assert load_mechanical_document(_bytes(fixture_document(OPENSCI_FIXTURE)), source=source)


@pytest.mark.parametrize("source", ["DIRECT", "FILE", "ENVIRONMENT"])
def test_explicit_sources_accept_iris(trial, source):
    doc, _ = trial
    assert load_mechanical_document(_bytes(doc), source=source).document.identity(SMALL)


@pytest.mark.parametrize(("field", "value"), [
    ("aperture_range_mm", [True, 12]),
    ("aperture_range_mm", [1, "12"]),
    ("aperture_range_mm", [1, float("inf")]),
    ("aperture_range_mm", [float("nan"), 12]),
    ("aperture_range_mm", "12"),
    ("aperture_range_mm", [1]),
    ("aperture_range_mm", [1, 12, 13]),
    ("aperture_range_mm", [0, 12]),
    ("aperture_range_mm", [12, 12]),
    ("aperture_range_mm", [12, 1]),
    ("aperture_range_mm", [1, 20.955]),
    ("centre_height_mm", 10.4775),
    ("centre_height_mm", 13.2),
    ("centre_height_mm", 15),
    ("body_diameter_mm", 22.955),
    ("body_thickness_mm", 0),
    ("axis_offset_mm", -1),
    ("core_radius_mm", True),
    ("display_name", "Manual iris 1–12 mm"),
    ("bottom_thread", "M4"),
    ("adjustment_method", "AUTOMATIC"),
    ("visual", [dict(kind="BOX", finish="BODY", min_mm=[0, 0, 0], max_mm=[1, 1, 1])]),
    ("basis", {}),
    ("basis", BASIS | {"bottom_thread": "CAD_DERIVED"}),
    ("basis", BASIS | {"axis_offset_mm": "DATASHEET"}),
    ("basis", BASIS | {"body_diameter_mm": {"asset_sha256": "0" * 64}}),
    ("archive_sha256", "0" * 64),
    ("unit_price_basis", "PLACEHOLDER"),
    ("supplier_part_number", "SAMPLE-IRIS"),
    ("evidence", []),
    ("first_contact_mm", 2.3225),
])
def test_iris_rejects_invalid_or_private_facts(trial, field, value):
    _, iris = trial
    iris[field] = value
    with pytest.raises(ValueError):
        IrisDiaphragmIdentityV1.model_validate(iris)


@pytest.mark.parametrize("field", [*SUPPLIER_FIELDS, *CAD_FIELDS, "visual", "basis"])
def test_iris_requires_all_facts(trial, field):
    _, iris = trial
    del iris[field]
    with pytest.raises(ValueError):
        IrisDiaphragmIdentityV1.model_validate(iris)


def test_cli_lists_and_shows_explicit_local_irises(trial, tmp_path, capsys):
    doc, _ = trial
    path = tmp_path / "local.json"
    path.write_bytes(_bytes(doc))
    local = ["--mechanical", str(path)]

    assert main(["catalog", "mechanical", "list", "--kind", "IRIS_DIAPHRAGM", *local]) == 0
    rows = json.loads(capsys.readouterr().out)["identities"]
    assert [row["opensci_sku"] for row in rows] == [SMALL, LARGE]
    assert rows[0]["facts"]["aperture_range_mm"] == [1, 12]
    assert main(["catalog", "mechanical", "show", SMALL, *local]) == 0
    shown = json.loads(capsys.readouterr().out)["identity"]
    assert shown["display_name_zh_cn"] == "可变光阑，孔径 1-12 毫米"
    assert shown["description_zh_cn"] == "手动拨杆调节，底部带 M4-6H 安装螺纹。"
    assert main(["catalog", "mechanical", "show", LARGE, *local]) == 0
    shown = json.loads(capsys.readouterr().out)["identity"]
    assert shown["visual"] == []
    assert shown["core_radius_mm"] == 18.51025
