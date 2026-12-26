"""Thread compatibility alone cannot override a mount's catalog-specific post list."""

from copy import deepcopy
from dataclasses import replace

import pytest

import derive_helpers as h
from plan_helpers import derive, finding
from test_plan_embedded_collision import document, packed

from os_optics import assembly_plan as ap
from os_optics.cli_catalog import _key_facts
from os_optics.assembly_plan.contract import AssemblyPlanErrorCode
from os_optics.assembly_plan.interfaces import resolved_chains
from os_optics.assembly_plan.kernel import (AssemblyResolutionRefusal, AssemblyResolutionRequestV2, ChainPins,
                                             KernelCatalog, mount_incompatibility, resolve_assembly, resolve_optic_chain,
                                             stack_pairs)
from os_optics.assembly_plan.kernel.resolve import _mount_geometry_sig
from os_optics.assembly_plan.mechanical import (MechanicalCatalogError, MechanicalSources, canonical_mechanical_bytes,
                                               load_mechanical_catalog, mechanical_catalog_json_schema)
from os_optics.assembly_plan.request import chain_optic
from os_optics.local import load_project

OLD = "OS-MECH-TEST-POST-D12P7-L75"
NEW = OLD + "-B"
ROTATION = h.ROTATION_MOUNT
WARNING = "ROTATION_SEAT_PREVIEW_ASSUMPTION"


def restricted():
    doc = document()
    rows = {r["opensci_sku"]: r for r in doc["identities"]}
    rows[NEW] = dict(deepcopy(rows[OLD]), opensci_sku=NEW)
    rows[ROTATION].update(compatible_post_skus=[NEW], seat_stop_x_mm=3.)
    rows[ROTATION]["basis"]["seat_stop_x_mm"] = "PREVIEW_ASSUMPTION"
    doc["identities"] = [rows[k] for k in sorted(rows)]
    return doc, rows


def test_compatible_post_skus_are_optional_and_digest_bound():
    doc, rows = restricted()
    rows[ROTATION]["compatible_post_skus"] = [OLD, NEW]
    raw = packed(doc)
    loaded = load_mechanical_catalog(raw)
    assert canonical_mechanical_bytes(loaded) == raw
    assert loaded.identity(ROTATION).compatible_post_skus == (OLD, NEW)
    assert _key_facts(loaded.identity(ROTATION))["compatible_post_skus"] == [OLD, NEW]
    for other in loaded.of_kind("MOUNT"):
        if other.opensci_sku != ROTATION:
            assert "compatible_post_skus" not in other.model_dump(mode="json")
            assert "compatible_post_skus" not in _key_facts(other)
    schema = mechanical_catalog_json_schema()
    field = schema["$defs"]["MountIdentityV1"]["properties"]["compatible_post_skus"]
    assert field["type"] == "array" and field["minItems"] == 1 and field["uniqueItems"]


@pytest.mark.parametrize("value", [None, [], [NEW, NEW], [NEW, OLD], [ROTATION], ["OS-MECH-MISSING"],
                                    ["USER-MECH-POST-75"], ["OS-MECH-TEST-POST-D6-L50"]])
def test_post_list_rejects_ambiguous_or_incompatible_references(value):
    doc, rows = restricted()
    rows[ROTATION]["compatible_post_skus"] = value
    with pytest.raises(MechanicalCatalogError) as exc:
        load_mechanical_catalog(packed(doc))
    assert "compatible_post_skus" in str(exc.value.problems)


@pytest.mark.parametrize("kind", ["mount", "post", "unverified", "1.0", "1.1", "1.2"])
def test_post_lists_require_a_single_mount_and_same_release_solid_single_posts(kind):
    doc, rows = restricted()
    if kind in ("mount", "post"):
        rows[ROTATION if kind == "mount" else NEW]["profile"] = dict(
            kind="CONSERVATIVE", conservative_parameters=["post_thread" if kind == "mount" else "top_thread"])
    elif kind == "unverified":
        rows[NEW]["collision"].update(mode="unverified", quality="quarantined", bodies=[])
    else:
        doc["schema_version"] = kind
        for row in doc["identities"]:
            del row["collision"]
    with pytest.raises(MechanicalCatalogError) as exc:
        load_mechanical_catalog(packed(doc))
    assert "compatible_post_skus" in str(exc.value.problems)


def test_candidate_enumeration_pins_and_layout_cache_respect_the_post_list():
    source = KernelCatalog.from_sources(MechanicalSources.of(packed(restricted()[0])))
    mount = source.member(ROTATION)
    project = load_project(h.with_hwp(h.project("focus"), gap_mm=55.))
    wp, = [c for c in project.components if c.instance_id == "HWP"]
    req = chain_optic(wp, h.optical_catalog().get(h.HWP), ChainPins(mount=ROTATION))
    assert {p.identity for p, _ in stack_pairs(mount, source)} == {NEW}
    assert resolve_optic_chain(req, source).post.identity == NEW
    foreign = replace(source.member(NEW), identity="USER-MECH-POST-75")
    assert mount_incompatibility(req, mount, (source.member(OLD), foreign)) == "NO_POST_FOR_INTERFACE"
    assert not stack_pairs(mount, source, ChainPins(post=OLD))
    assert _mount_geometry_sig(mount) != _mount_geometry_sig(replace(mount, compatible_post_skus=(OLD,)))
    for old in (OLD, foreign.identity):
        wrong = replace(req, pins=ChainPins(mount=ROTATION, post=old))
        assert mount_incompatibility(wrong, mount, source.posts) == "POST_NOT_COMPATIBLE"
        with pytest.raises(AssemblyResolutionRefusal):
            resolve_optic_chain(wrong, source)
        with pytest.raises(AssemblyResolutionRefusal):
            resolve_assembly(AssemblyResolutionRequestV2(optics=(wrong,)), source)


def test_manual_post_swap_cannot_pass_checks_or_override_a_nominal_seat(tmp_path):
    path = tmp_path / "catalog.json"
    path.write_bytes(packed(restricted()[0]))
    project = h.with_hwp(h.project("focus"), gap_mm=55.)
    plan = derive(tmp_path, project=project, mechanical=[str(path)])
    wp, = [c for c in resolved_chains(plan.head, plan.context()) if c.optic.design_instance_id == "HWP"]
    assert (wp.mount_view.identity, wp.post_view.identity) == (ROTATION, NEW)
    assert finding(plan.head, WARNING) and not finding(plan.head, "INTERFACE_MISMATCH")
    swap = dict(op="set_hardware", item_id=wp.post.item_id, opensci_sku=OLD)
    with pytest.raises(ap.AssemblyPlanError) as exc:
        plan.edit([swap], require_check=True)
    assert exc.value.code == AssemblyPlanErrorCode.PLAN_CHECK_REFUSED and plan.head.revision == 1
    invalid = plan.edit([swap]).revision
    for revision in (invalid, plan.check().revision(invalid)):
        error, = finding(revision, "INTERFACE_MISMATCH")
        assert error.details["rule"] == "POST_NOT_COMPATIBLE" and error.severity.value == "ERROR"
        assert error.interface.value == "MOUNT_ON_POST" and revision.status.state.value == "HAS_ERRORS"
