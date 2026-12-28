"""Catalog lookup, validation and ordinary assembly isolation for rotation references."""

from dataclasses import replace
import json

import pytest

from derive_helpers import optical_catalog, options, project
from kernel_fixture import catalog as round_catalog, reference_request
from os_optics import assembly_plan as ap
from os_optics.assembly_plan.derive import derive_plan_content
from os_optics.assembly_plan.kernel import AssemblyResolutionRefusal, ChainPins, resolve_assembly
from os_optics.assembly_plan.kernel.catalog import (
    KRotationReference,
    KernelCatalog,
    ROTATION_REFERENCE_SUPPORT_UNSUPPORTED,
)
from os_optics.assembly_plan.mechanical import (
    MechanicalCatalogError,
    MechanicalSources,
    canonical_mechanical_bytes,
    load_mechanical_catalog,
)
from os_optics.assembly_plan.mechanical.model import MountIdentityV1, RotationReferenceV1
from os_optics.cli import main
from plan_helpers import hardware, item_of
from test_mechanical_thread_adapter import document

SKU = "OS-MECH-ROT-REF-D20-H25"
HARDWARE = dict(post_thread="M4", rotation_range_deg=360, optic_port_thread="SM1.5")
FINE = dict(fine_rotation_range_deg=[-7, 7], vernier_resolution_arcmin=5)


def row():
    envelope = dict(min_mm=[-6, -20, 0], max_mm=[6, 20, 50.5])
    return dict(
        opensci_sku=SKU, kind="MOUNT", mount_kind="ROTATION",
        display_name="Rotation mount reference", display_name_zh_cn="波片旋转座参考",
        centre_height_mm=25, envelope=envelope, post_fastening=[], mechanisms=[],
        profile=dict(kind="SINGLE", conservative_parameters=[]),
        visual=[dict(kind="BOX", finish="BODY", **envelope)], color_rgb=[0.2, 0.2, 0.2],
        basis=dict.fromkeys(("centre_height_mm", "envelope", "rotation_reference"), "REVIEWED_REFERENCE"),
        rotation_reference=dict(adjustment="MANUAL_UNVERIFIED", optic_diameter_mm=20,
                                scale_division_deg=2, clear_aperture_mm=18),
    )


def rotation_rows():
    rows = [row() for _ in range(4)]
    for raw, sku, height, reference in zip(rows, (
        SKU, "OS-MECH-ROT-REF-D30-H25", "OS-MECH-ROT-REF-D38P1-H30", "OS-MECH-ROT-REF-D38P1-H47P85",
    ), (25, 25, 30, 47.85), (
        rows[0]["rotation_reference"],
        dict(adjustment="MANUAL_UNVERIFIED", optic_diameter_mm=30, scale_division_deg=2, clear_aperture_mm=27),
        dict(adjustment="INDEPENDENT_DIAL", optic_diameter_mm=38.1, scale_division_deg=2,
             clear_aperture_mm=36, **HARDWARE),
        dict(adjustment="COARSE_FINE", optic_diameter_mm=38.1, scale_division_deg=1, **HARDWARE, **FINE),
    ), strict=True):
        raw.update(opensci_sku=sku, centre_height_mm=height, rotation_reference=reference)
    return rows


def test_round_trip_and_candidate_isolation():
    rows = rotation_rows()
    data = document("1.2", *rows)
    catalog = load_mechanical_catalog(data)
    assert canonical_mechanical_bytes(catalog) == data
    kernel = KernelCatalog.from_sources(MechanicalSources.of(data))
    baseline = KernelCatalog.from_sources(MechanicalSources.of(document("1.2")))
    assert kernel.mounts == baseline.mounts
    for raw in rows:
        sku = raw["opensci_sku"]
        view = kernel.member(sku)
        assert isinstance(view, KRotationReference)
        assert view.role == "OPTIC_MOUNT"
        assert catalog.identity(sku).rotation_reference == view.rotation_reference
        assert catalog.identity(sku).payload()["rotation_reference"] == raw["rotation_reference"]
        assert kernel.restricted_to({sku}).rotation_references == (view,)


@pytest.mark.parametrize("version", ["1.0", "1.1"])
def test_legacy(version):
    data = document(version)
    assert canonical_mechanical_bytes(load_mechanical_catalog(data)) == data
    with pytest.raises(MechanicalCatalogError) as refusal:
        load_mechanical_catalog(document(version, row()))
    assert "rotation_reference requires mechanical schema 1.2" in str(refusal.value.problems)


@pytest.mark.parametrize("fields", [
    dict(clear_aperture_mm=None), dict(clear_aperture_mm=21), dict(optic_diameter_mm=True),
    dict(optic_diameter_mm="20"), dict(optic_diameter_mm=float("inf")), dict(scale_division_deg=0),
    dict(scale_division_deg=361), dict(post_thread="M4"), dict(adjustment="INDEPENDENT_DIAL"),
    dict(adjustment="INDEPENDENT_DIAL", **HARDWARE, **FINE),
    dict(adjustment="COARSE_FINE", **HARDWARE), dict(adjustment="COARSE_FINE", **FINE),
    dict(adjustment="COARSE_FINE", **(HARDWARE | dict(rotation_range_deg=361)), **FINE),
    dict(adjustment="COARSE_FINE", **HARDWARE, **(FINE | dict(fine_rotation_range_deg=[0, 7]))),
    dict(adjustment="COARSE_FINE", **HARDWARE, **(FINE | dict(fine_rotation_range_deg=[-7, 180]))),
    dict(adjustment="COARSE_FINE", **HARDWARE, **(FINE | dict(fine_rotation_range_deg=[-7, "7"]))),
])
def test_invalid_profile(fields):
    with pytest.raises(ValueError):
        RotationReferenceV1.model_validate(row()["rotation_reference"] | fields)


@pytest.mark.parametrize("fields", [
    dict(rotation_reference=None), dict(mount_kind="FIXED"), dict(centre_height_mm=55),
    dict(basis={"rotation_reference": "REVIEWED_REFERENCE"}), dict(post_thread="M4"), dict(holds=None),
    dict(visual=[row()["visual"][0] | dict(finish="METAL")]),
    dict(visual=[row()["visual"][0] | dict(max_mm=[6, 21, 50.5])]),
    dict(profile=dict(kind="CONSERVATIVE", conservative_parameters=["envelope"])),
])
def test_invalid_mount(fields):
    with pytest.raises(ValueError):
        MountIdentityV1.model_validate(row() | fields)


def test_ordinary_rotation_still_requires_holds():
    raw = row()
    del raw["rotation_reference"]
    del raw["basis"]["rotation_reference"]
    with pytest.raises(ValueError, match="ordinary mount requires holds"):
        MountIdentityV1.model_validate(raw)


def test_cli_list_show_and_holds_filter(tmp_path, capsys):
    path = tmp_path / "catalog.json"
    path.write_bytes(document("1.2", row()))
    source = ["--mechanical", str(path)]
    prefix = ["catalog", "mechanical"]
    assert main([*prefix, "list", *source, "--kind", "MOUNT"]) == 0
    listed = next(item for item in json.loads(capsys.readouterr().out)["identities"] if item["opensci_sku"] == SKU)
    assert listed["facts"]["rotation_reference"] == row()["rotation_reference"]
    assert "post_thread" not in listed["facts"]
    assert main([*prefix, "show", SKU, *source]) == 0
    assert json.loads(capsys.readouterr().out)["identity"]["rotation_reference"] == row()["rotation_reference"]
    assert main([*prefix, "list", *source, "--holds-size", "20"]) == 0
    assert SKU not in {item["opensci_sku"] for item in json.loads(capsys.readouterr().out)["identities"]}
    assert main([*prefix, "list", *source, "--optic-diameter", "20", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["diameter_screen"]["matches"][SKU] == "REFERENCE_DIAMETER"
    assert result["diameter_screen"]["scope"] == "SIZE_ONLY"


def test_pinned_and_unpinned_resolution():
    source = KernelCatalog.from_sources(MechanicalSources.of(document("1.2", row())))
    baseline = round_catalog()
    catalog = replace(baseline, rotation_references=source.rotation_references)
    request = reference_request()
    assert resolve_assembly(request, catalog) == resolve_assembly(request, baseline)
    optic, = request.optics
    pinned = replace(request, optics=(replace(optic, pins=ChainPins(mount=SKU)),))
    with pytest.raises(AssemblyResolutionRefusal) as refusal:
        resolve_assembly(pinned, catalog)
    assert refusal.value.details["reason"] == ROTATION_REFERENCE_SUPPORT_UNSUPPORTED


def test_strict_swap_preserves_plan(tmp_path):
    path = tmp_path / "catalog.json"
    path.write_bytes(document("1.2", row()))
    out = tmp_path / "plan"
    catalog = optical_catalog()
    args = dict(catalog=catalog, mechanical=[str(path)])
    ap.derive_plan(project("folded", catalog), out_dir=out, **args)
    plan = ap.open_plan(out, **args)
    before = {file.relative_to(out): file.read_bytes() for file in out.rglob("*") if file.is_file()}
    mirror = item_of(plan.head, "OS-OPT-TEST-MIR-FLAT")
    current = hardware(plan.head, mirror.item_id)["MOUNT"]
    with pytest.raises(ap.AssemblyPlanError) as refusal:
        plan.edit([dict(op="set_hardware", item_id=current.item_id, opensci_sku=SKU)])
    assert refusal.value.details["reason"] == ROTATION_REFERENCE_SUPPORT_UNSUPPORTED
    assert {file.relative_to(out): file.read_bytes() for file in out.rglob("*") if file.is_file()} == before


@pytest.mark.parametrize("rotation", rotation_rows(), ids=lambda row: row["opensci_sku"])
def test_rederive_with_pinned_rotation_reference(tmp_path, rotation):
    data = document("1.2", rotation)
    path = tmp_path / "catalog.json"
    path.write_bytes(data)
    out = tmp_path / "plan"
    catalog = optical_catalog()
    design = project("folded", catalog)
    args = dict(catalog=catalog, mechanical=[str(path)])
    ap.derive_plan(design, out_dir=out, **args)
    revision = ap.open_plan(out, **args).head
    mirror = item_of(revision, "OS-OPT-TEST-MIR-FLAT")
    mount = hardware(revision, mirror.item_id)["MOUNT"]
    sku = rotation["opensci_sku"]
    # Simulate an earlier plan that recorded this explicit mount pin.
    pinned = mount.model_copy(update={
        "pinned": True,
        "identity": mount.identity.model_copy(update={"opensci_sku": sku}),
    })
    previous = revision.model_copy(update={
        "items": tuple(pinned if item.item_id == mount.item_id else item for item in revision.items),
    })
    outcome = derive_plan_content(design, catalog, MechanicalSources.of(data), options(), from_revision=previous,
                                  revision=2, parent_digest=previous.content_digest)
    anchor = next(item for item in outcome.content["items"] if item["item_id"] == mirror.item_id)
    assert anchor["mounting"] == "ANCHOR"
    finding = next(f for f in outcome.derive_findings if f.code.value == "MOUNT_NOT_FOUND")
    assert finding.details["near_misses"] == [{"opensci_sku": sku, "reason": ROTATION_REFERENCE_SUPPORT_UNSUPPORTED}]
