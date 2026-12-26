"""Native thread adapters are readable but do not enter assembly candidate pools."""

import pytest

from mechanical_fixture import OPENSCI_FIXTURE, fixture_document
from os_optics.assembly_plan.kernel.catalog import KThreadAdapter, KernelCatalog
from os_optics.assembly_plan.mechanical import (
    MechanicalCatalogError,
    MechanicalSources,
    ThreadAdapterIdentityV1,
    canonical_mechanical_bytes,
    load_mechanical_catalog,
    seal_mechanical_document,
)


def row(diameter=20, thickness=None, pitch=None, count=None):
    fields = dict(
        optic_diameter_mm=diameter, internal_thread=f"M{diameter}.5×0.5", external_thread="SM2",
        body_thickness_mm=thickness, spanner_hole_pitch_mm=pitch, retaining_ring_count=count,
    )
    fields = {key: value for key, value in fields.items() if value is not None}
    basis = "REVIEWED_REFERENCE" if diameter == 20 else "DATASHEET"
    return dict(
        kind="THREAD_ADAPTER", opensci_sku=f"OS-MECH-THREAD-ADAPTER-SM2-M{diameter}P5",
        display_name="Thread adapter", display_name_zh_cn="公制转接环",
        profile={"kind": "SINGLE", "conservative_parameters": []},
        visual=[], color_rgb=[0.2, 0.2, 0.2], basis=dict.fromkeys(fields, basis), **fields,
    )


def document(version, *rows):
    doc = fixture_document(OPENSCI_FIXTURE)
    doc["schema_version"] = version
    doc["identities"] = sorted([*doc["identities"], *rows], key=lambda member: member["opensci_sku"])
    return canonical_mechanical_bytes(seal_mechanical_document(doc))


def test_roundtrip_and_kernel_selection():
    rows = [row(), row(30, 11, 42, 2), row(40, 14, 45, 2)]
    data = document("1.2", *rows)
    catalog = load_mechanical_catalog(data)
    assert canonical_mechanical_bytes(catalog) == data
    kernel = KernelCatalog.from_sources(MechanicalSources.of(data))
    baseline = KernelCatalog.from_sources(MechanicalSources.of(document("1.2")))
    assert kernel.restricted_to(baseline._index) == baseline
    for raw in rows:
        sku = raw["opensci_sku"]
        identity = catalog.identity(sku)
        assert isinstance(identity, ThreadAdapterIdentityV1)
        assert identity.payload() == raw
        view = kernel.member(sku)
        assert isinstance(view, KThreadAdapter)
        assert view.thread_adapter == identity
        assert kernel.restricted_to({sku}).thread_adapters == (view,)


@pytest.mark.parametrize("version", ["1.0", "1.1"])
def test_legacy_schema_rejects_adapter(version):
    with pytest.raises(MechanicalCatalogError) as error:
        load_mechanical_catalog(document(version, row()))
    assert "THREAD_ADAPTER requires mechanical schema 1.2" in str(error.value.problems)


@pytest.mark.parametrize("optional", [
    {"thickness": 14}, {"pitch": 45}, {"count": 2}, {},
])
def test_optional_facts_are_independent(optional):
    raw = row(30, **optional)
    if optional == {"thickness": 14}:
        raw["basis"]["body_thickness_mm"] = "REVIEWED_REFERENCE"
    assert ThreadAdapterIdentityV1.model_validate(raw).payload() == raw


@pytest.mark.parametrize(("name", "value"), [
    ("optic_diameter_mm", 40), ("internal_thread", "SM2"), ("external_thread", "M30.5×0.5"),
    ("spanner_hole_pitch_mm", 30.5), ("spanner_hole_pitch_mm", 51.689),
    ("body_thickness_mm", 0), ("body_thickness_mm", float("inf")),
    ("retaining_ring_count", 3), ("retaining_ring_count", 2.0),
    ("basis", {}), ("visual", None),
])
def test_rejects_invalid_fields(name, value):
    raw = row(30, 11, 42, 2)
    raw[name] = value
    with pytest.raises(ValueError, match=name):
        ThreadAdapterIdentityV1.model_validate(raw)


@pytest.mark.parametrize("extra", [
    {"body_thickness_mm": "DATASHEET"}, {"optic_diameter_mm": "CAD_DERIVED"},
])
def test_rejects_basis_for_null_or_unaccepted_basis(extra):
    raw = row()
    raw["basis"].update(extra)
    with pytest.raises(ValueError, match="basis"):
        ThreadAdapterIdentityV1.model_validate(raw)
