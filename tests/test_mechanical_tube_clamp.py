"""Local mechanical 1.2 clamp and post catalog contracts."""

import json

import pytest

from mechanical_fixture import OPENSCI_FIXTURE, fixture_document
from os_optics.assembly_plan.kernel.catalog import KTubeClamp, KernelCatalog
from os_optics.assembly_plan.mechanical import (
    MechanicalCatalogError,
    MechanicalSources,
    TubeClampIdentityV1,
    canonical_mechanical_bytes,
    load_mechanical_catalog,
    load_mechanical_document,
    seal_mechanical_document,
)
from os_optics.cli import main

CLAMP = "OS-MECH-TEST-TUBE-CLAMP"
POST = "OS-MECH-TEST-POST-D12P7-L25"
CAD = {
    "mounting_lower_cylinder_span_cad_mm": 3,
    "mounting_clearance_diameter_cad_mm": 5.5,
    "mounting_counterbore_diameter_cad_mm": 9,
}


def _bytes(doc):
    return canonical_mechanical_bytes(seal_mechanical_document(doc))


@pytest.fixture
def trial():
    doc = fixture_document(OPENSCI_FIXTURE)
    doc["schema_version"] = "1.2"
    post = next(row for row in doc["identities"] if row["opensci_sku"] == POST)
    post.update(top_stud_removable=True, upper_tapped_thread="M4", upper_thread_marked_depth_mm=7)
    post["basis"]["upper_thread_marked_depth_mm"] = "DATASHEET"
    clamp = dict(
        kind="TUBE_CLAMP", opensci_sku=CLAMP, display_name="Test tube clamp", display_name_zh_cn="测试套筒安装夹",
        visual=[dict(kind="BOX", finish="BODY", min_mm=[-5, -20, 0], max_mm=[5, 20, 45])],
        profile=dict(kind="SINGLE", conservative_parameters=[]), color_rgb=[0.2, 0.2, 0.2],
        clamp_inner_diameter_mm=28, centre_height_mm=22, body_thickness_mm=10,
        overall_width_mm=40, overall_height_mm=45, outer_diameter_mm=39,
        basis=dict.fromkeys(CAD, "CAD_DERIVED"), **CAD,
        mounting_holes=[dict(kind="counterbore", spec="M4"), dict(kind="tapped", spec="M6-6H")],
    )
    doc["identities"].append(clamp)
    doc["identities"].sort(key=lambda row: row["opensci_sku"])
    return doc, post, clamp


@pytest.mark.parametrize("reverse_holes", [False, True])
def test_clamp_round_trips_and_participates_in_kernel_index(trial, reverse_holes):
    doc, _, clamp = trial
    if reverse_holes:
        clamp["mounting_holes"].reverse()
    data = _bytes(doc)
    catalog = load_mechanical_catalog(data)
    identity = catalog.identity(CLAMP)
    assert isinstance(identity, TubeClampIdentityV1)
    assert {hole.kind: hole.spec for hole in identity.mounting_holes} == {"counterbore": "M4", "tapped": "M6-6H"}
    assert canonical_mechanical_bytes(catalog) == data

    kernel = KernelCatalog.from_sources(MechanicalSources.of(data))
    view = kernel.member(CLAMP)
    assert isinstance(view, KTubeClamp) and view.clamp == identity
    assert view.basis_of("mounting_clearance_diameter_cad_mm") == "CAD_DERIVED"
    assert kernel.restricted_to({CLAMP}).tube_clamps == (view,)
    assert kernel.restricted_to({POST}).member(CLAMP) is None
    post = kernel.member(POST)
    assert post.top_stud_removable is True and post.upper_tapped_thread == "M4"
    assert post.upper_thread_marked_depth_mm == 7 and post.upper_effective_thread_depth_mm is None
    old_post = next(p for p in kernel.posts if p.identity != POST)
    assert old_post.top_stud_removable is None and old_post.upper_tapped_thread is None


@pytest.mark.parametrize("version", ["1.0", "1.1"])
def test_clamp_and_post_extensions_require_1_2(trial, version):
    doc, _, clamp = trial
    doc["schema_version"] = version
    with pytest.raises(MechanicalCatalogError) as error:
        load_mechanical_catalog(_bytes(doc))
    assert "TUBE_CLAMP requires mechanical schema 1.2" in str(error.value.problems)
    doc["identities"].remove(clamp)
    with pytest.raises(MechanicalCatalogError) as error:
        load_mechanical_catalog(_bytes(doc))
    assert "post upper mounting fields require mechanical schema 1.2" in str(error.value.problems)


def test_clamp_is_local_and_dimensions_are_optional(trial):
    doc, _, clamp = trial
    for field in (*CAD, "body_thickness_mm", "mounting_holes"):
        del clamp[field]
        clamp["basis"].pop(field, None)
    data = _bytes(doc)
    identity = load_mechanical_catalog(data).identity(CLAMP)
    assert identity.body_thickness_mm is None and identity.mounting_holes is None
    assert canonical_mechanical_bytes(load_mechanical_catalog(data)) == data
    with pytest.raises(MechanicalCatalogError, match="explicit local"):
        load_mechanical_document(data, source="STORE")


@pytest.mark.parametrize(("field", "value", "problem"), [
    ("clamp_inner_diameter_mm", 50, "bore must fit"),
    ("mounting_holes", [{"kind": "counterbore", "spec": "M6-6H"}], "invalid tube clamp mounting hole"),
    ("mounting_clearance_diameter_cad_mm", 10, "clearance diameter must be smaller"),
    ("basis", {}, "requires CAD_DERIVED basis"),
])
def test_invalid_clamp_geometry_is_rejected(trial, field, value, problem):
    doc, _, clamp = trial
    clamp[field] = value
    with pytest.raises(MechanicalCatalogError) as error:
        load_mechanical_catalog(_bytes(doc))
    assert problem in str(error.value.problems)


def test_cli_filters_clamps_and_shows_geometry(trial, tmp_path, capsys):
    doc, _, clamp = trial
    path = tmp_path / "local.json"
    path.write_bytes(_bytes(doc))
    local = ["--mechanical", str(path)]

    assert main(["catalog", "mechanical", "list", "--kind", "TUBE_CLAMP", *local]) == 0
    row, = json.loads(capsys.readouterr().out)["identities"]
    assert row["opensci_sku"] == CLAMP
    assert row["facts"]["mounting_holes"] == clamp["mounting_holes"]
    assert main(["catalog", "mechanical", "show", CLAMP, *local]) == 0
    identity = json.loads(capsys.readouterr().out)["identity"]
    assert {key: identity[key] for key in CAD} == CAD
