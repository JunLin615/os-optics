"""Observation screens are native catalog members with explicit lookup."""

import json

import pytest

from os_optics.assembly_plan.kernel.catalog import KObservationScreen, KernelCatalog
from os_optics.assembly_plan.mechanical import (
    MechanicalCatalogError,
    MechanicalSources,
    ObservationScreenIdentityV1,
    canonical_mechanical_bytes,
    load_mechanical_catalog,
)
from os_optics.cli import main
from test_mechanical_thread_adapter import document

SKU = "OS-MECH-OBSERVATION-SCREEN-75X75"


def row(**post_facts):
    facts = {
        "screen_size_mm": [75, 75],
        "screen_thickness_mm": 3,
        "screen_material": "POLYSTYRENE",
        "clamp_included": True,
        "post_included": True,
        "post_holder_included": False,
        **post_facts,
    }
    return dict(
        kind="OBSERVATION_SCREEN", opensci_sku=SKU, display_name="Observation screen",
        display_name_zh_cn="观察屏", profile={"kind": "SINGLE", "conservative_parameters": []},
        visual=[], color_rgb=[0.8, 0.8, 0.8],
        basis={key: "DATASHEET" for key, value in facts.items() if value is not None}, **facts,
    )


def test_native_roundtrip_and_candidate_isolation():
    data = document("1.2", row())
    catalog = load_mechanical_catalog(data)
    assert canonical_mechanical_bytes(catalog) == data
    identity = catalog.identity(SKU)
    assert isinstance(identity, ObservationScreenIdentityV1)
    assert identity.included_post_diameter_mm is identity.included_post_length_mm is None
    kernel = KernelCatalog.from_sources(MechanicalSources.of(data))
    baseline = KernelCatalog.from_sources(MechanicalSources.of(document("1.2")))
    assert kernel.restricted_to(baseline._index) == baseline
    view = kernel.member(SKU)
    assert isinstance(view, KObservationScreen)
    assert view.observation_screen == identity
    assert kernel.restricted_to({SKU}).observation_screens == (view,)
    assert (kernel.mounts, kernel.posts, kernel.clamps, kernel.holders) == (
        baseline.mounts, baseline.posts, baseline.clamps, baseline.holders,
    )


@pytest.mark.parametrize("version", ["1.0", "1.1"])
def test_legacy_schema_rejected(version):
    with pytest.raises(MechanicalCatalogError) as error:
        load_mechanical_catalog(document(version, row()))
    assert "OBSERVATION_SCREEN requires mechanical schema 1.2" in str(error.value.problems)


@pytest.mark.parametrize("field", ["included_post_diameter_mm", "included_post_length_mm"])
def test_post_facts_independently_optional(field):
    assert getattr(ObservationScreenIdentityV1.model_validate(row(**{field: None})), field) is None
    raw = row(**{field: 12})
    raw["basis"][field] = "REVIEWED_REFERENCE"
    assert ObservationScreenIdentityV1.model_validate(raw).payload() == raw
    raw["basis"].pop(field)
    with pytest.raises(ValueError, match="basis"):
        ObservationScreenIdentityV1.model_validate(raw)


@pytest.mark.parametrize(("field", "value"), [
    ("screen_size_mm", [0, 75]), ("screen_size_mm", [75, -1]), ("screen_size_mm", [75]),
    ("screen_size_mm", [float("inf"), 75]), ("screen_thickness_mm", 0),
    ("screen_thickness_mm", float("inf")), ("screen_material", "GLASS"),
    ("clamp_included", False), ("clamp_included", 1),
    ("post_included", False), ("post_included", "true"),
    ("post_holder_included", True), ("post_holder_included", 0),
    ("included_post_diameter_mm", 0), ("included_post_length_mm", -1),
    ("visual", [{}]), ("visual", None),
    ("basis", {}), ("basis", {**row()["basis"], "included_post_length_mm": "DATASHEET"}),
    ("basis", {**row()["basis"], "screen_size_mm": "CAD_DERIVED"}),
])
def test_invalid_facts(field, value):
    raw = row()
    raw[field] = value
    with pytest.raises(ValueError, match=field):
        ObservationScreenIdentityV1.model_validate(raw)


def test_cli_list_show_and_mount_filter(tmp_path, capsys):
    path = tmp_path / "catalog.json"
    path.write_bytes(document("1.2", row()))
    source = ["--mechanical", str(path)]
    prefix = ["catalog", "mechanical"]
    assert main([*prefix, "list", *source, "--kind", "OBSERVATION_SCREEN"]) == 0
    listed, = json.loads(capsys.readouterr().out)["identities"]
    assert listed["opensci_sku"] == SKU
    assert listed["facts"]["screen_size_mm"] == [75, 75]
    assert listed["facts"]["post_holder_included"] is False
    assert main([*prefix, "show", SKU, *source]) == 0
    assert json.loads(capsys.readouterr().out)["identity"] == row()
    assert main([*prefix, "list", *source, "--holds-size", "75"]) == 0
    assert SKU not in {item["opensci_sku"] for item in json.loads(capsys.readouterr().out)["identities"]}
