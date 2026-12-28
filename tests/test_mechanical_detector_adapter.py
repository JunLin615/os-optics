"""Native detector adapter identities support explicit lookup and enforce reviewed dimensions."""

import json

import pytest

from os_optics.assembly_plan.kernel.catalog import KDetectorAdapter, KernelCatalog
from os_optics.assembly_plan.mechanical import (
    DetectorAdapterIdentityV1,
    MechanicalCatalogError,
    MechanicalSources,
    canonical_mechanical_bytes,
    load_mechanical_catalog,
)
from os_optics.cli import main
from test_mechanical_thread_adapter import document

SKU = "OS-MECH-DETECTOR-ADAPTER-65X65-T8"
FACTS = {
    "overall_size_mm": [65, 65, 8],
    "mounting_pitch_mm": [25, 25],
    "stage_clearance_diameter_mm": 6.6,
    "stage_counterbore_diameter_mm": 11,
    "stage_counterbore_depth_mm": 6.8,
}


def row():
    return dict(
        kind="DETECTOR_ADAPTER", opensci_sku=SKU, display_name="Detector adapter",
        display_name_zh_cn="探测器转接板", profile={"kind": "SINGLE", "conservative_parameters": []},
        visual=[], color_rgb=[0.8, 0.8, 0.8],
        basis=dict.fromkeys(FACTS, "REVIEWED_REFERENCE"), **FACTS,
    )


def test_roundtrip_and_candidate_isolation():
    data = document("1.2", row())
    catalog = load_mechanical_catalog(data)
    assert canonical_mechanical_bytes(catalog) == data
    identity = catalog.identity(SKU)
    assert isinstance(identity, DetectorAdapterIdentityV1)
    assert identity.payload() == row()
    kernel = KernelCatalog.from_sources(MechanicalSources.of(data))
    baseline = KernelCatalog.from_sources(MechanicalSources.of(document("1.2")))
    view = kernel.member(SKU)
    assert isinstance(view, KDetectorAdapter)
    assert view.role == "DETECTOR_ADAPTER"
    assert view.detector_adapter == identity
    assert kernel.detector_adapters == kernel.restricted_to({SKU}).detector_adapters == (view,)
    assert kernel.restricted_to(baseline._index) == baseline
    assert (kernel.mounts, kernel.posts, kernel.clamps, kernel.holders, kernel.translation_stages) == (
        baseline.mounts, baseline.posts, baseline.clamps, baseline.holders, baseline.translation_stages,
    )


@pytest.mark.parametrize("version", ["1.0", "1.1"])
def test_legacy_catalogs_read_without_adapter_and_reject_adapter(version):
    data = document(version)
    assert canonical_mechanical_bytes(load_mechanical_catalog(data)) == data
    with pytest.raises(MechanicalCatalogError) as error:
        load_mechanical_catalog(document(version, row()))
    assert "DETECTOR_ADAPTER requires mechanical schema 1.2" in str(error.value.problems)


@pytest.mark.parametrize("field", FACTS)
def test_required_dimensions_and_exact_basis(field):
    raw = row()
    del raw[field]
    with pytest.raises(ValueError, match=field):
        DetectorAdapterIdentityV1.model_validate(raw)
    raw = row()
    del raw["basis"][field]
    with pytest.raises(ValueError, match="basis"):
        DetectorAdapterIdentityV1.model_validate(raw)


@pytest.mark.parametrize("field", FACTS)
def test_datasheet_basis_is_accepted_per_parameter(field):
    raw = row()
    raw["basis"][field] = "DATASHEET"
    data = document("1.2", raw)
    catalog = load_mechanical_catalog(data)
    assert catalog.identity(SKU).payload() == raw
    assert canonical_mechanical_bytes(catalog) == data


@pytest.mark.parametrize(("field", "value"), [
    ("overall_size_mm", [65, 65]), ("overall_size_mm", [65, 65, 0]),
    ("overall_size_mm", [36, 65, 8]), ("overall_size_mm", [65, 36, 8]),
    ("mounting_pitch_mm", [11, 25]), ("mounting_pitch_mm", [25, 11]),
    ("mounting_pitch_mm", [True, 25]), ("mounting_pitch_mm", ["25", 25]),
    ("stage_clearance_diameter_mm", 11), ("stage_clearance_diameter_mm", -1),
    ("stage_counterbore_diameter_mm", 6.6), ("stage_counterbore_diameter_mm", float("inf")),
    ("stage_counterbore_depth_mm", 8), ("stage_counterbore_depth_mm", float("nan")),
    ("stage_counterbore_depth_mm", None),
    ("visual", None), ("visual", [{}]),
    ("basis", {**row()["basis"], "overall_size_mm": "CAD_DERIVED"}),
    ("basis", {**row()["basis"], "probe_thread": "REVIEWED_REFERENCE"}),
    ("probe_thread", "M5"), ("compatible", True),
])
def test_invalid_facts(field, value):
    raw = row()
    raw[field] = value
    with pytest.raises(ValueError, match=field):
        DetectorAdapterIdentityV1.model_validate(raw)


def test_cli_list_show_and_mount_filter(tmp_path, capsys):
    path = tmp_path / "catalog.json"
    path.write_bytes(document("1.2", row()))
    source = ["--mechanical", str(path)]
    prefix = ["catalog", "mechanical"]
    assert main([*prefix, "list", *source, "--kind", "DETECTOR_ADAPTER"]) == 0
    listed, = json.loads(capsys.readouterr().out)["identities"]
    assert listed["opensci_sku"] == SKU
    assert listed["facts"] == FACTS
    assert main([*prefix, "show", SKU, *source]) == 0
    assert json.loads(capsys.readouterr().out)["identity"] == row()
    assert main([*prefix, "list", *source, "--holds-size", "65"]) == 0
    assert SKU not in {item["opensci_sku"] for item in json.loads(capsys.readouterr().out)["identities"]}
