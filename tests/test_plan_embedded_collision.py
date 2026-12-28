"""The synchronized mechanical release supplies the ordinary solver's collision bodies, including on replay."""

import json
from pathlib import Path
from types import SimpleNamespace

import derive_helpers as h
import pytest
from catalog_store_helpers import FIXTURE_CATALOG, seed_store
from plan_helpers import MECHANICAL, USER_MECHANICAL, catalog
from test_mechanical_translation_stage import VARIANTS, stage_row
from test_plan_cli import run
from test_plan_collision import SOURCE, box, encode, example, sha
from test_plan_configuration_selection import run as zoom_cli, zoom  # noqa: F401
from test_plan_cube_seat import add_mount

from os_optics import assembly_plan as ap
from os_optics import cli_plan_recovery as recovery
from os_optics.assembly_plan.check import check_content
from os_optics.assembly_plan.context import plan_context
from os_optics.assembly_plan.derive import derive_plan_content
from os_optics.assembly_plan.kernel import KernelCatalog
from os_optics.assembly_plan.mechanical import (MechanicalCatalogError, MechanicalSources, canonical_mechanical_bytes,
                                               load_mechanical_catalog, seal_mechanical_document)
from os_optics.assembly_plan.workflow import default_options
from os_optics.catalog.service import import_mechanical
from os_optics.cli_assembly_plan import _drawing_next
from os_optics.local import json_api


def document():
    doc = json.loads(SOURCE)
    doc.update(schema_version="1.3", mechanical_version="m3.0123456789ab")
    profiles = example()["profiles"]
    for item in doc["identities"]:
        row = profiles[item["opensci_sku"]]
        item["collision"] = {k: row[k] for k in ("quality", "mode", "bounds_mm", "bodies")}
        for index, body in enumerate(item["collision"]["bodies"]):
            body["id"] = f"b{index}"
    return doc


def packed(doc):
    return canonical_mechanical_bytes(seal_mechanical_document(doc))


def test_configuration_selection_and_rederive_keep_embedded_collision_binding(zoom, tmp_path):  # noqa: F811
    mechanical = tmp_path / "embedded.json"
    mechanical.write_bytes(packed(document()))
    directory = tmp_path / "selected"
    pin = sha(mechanical.read_bytes())

    def invoke(*args):
        code, result = zoom_cli("assembly", "plan", *args, "--mechanical", str(mechanical), mechanical=False)
        assert code == 0, result
        summary = result["plan"] if args[0] == "check" else result
        assert summary["configuration_id"] == "config-1"
        assert summary["collision_sha256"] == pin
        return result

    invoke("derive", zoom.project_file, "--configuration", "config-1", "--run", str(zoom.run), "--out", str(directory))
    invoke("check", str(directory), "--json")
    configured = zoom.run / "configurations" / "config-1" / "project.json"
    invoke("derive", str(configured), "--from", str(directory))
    invoke("check", str(directory), "--json")
    assert not (directory / "collision").exists()


def test_import_then_plan_reopen_edit_and_rederive_without_files(empty_catalog_store, tmp_path, monkeypatch):
    seed_store(empty_catalog_store, FIXTURE_CATALOG, active=FIXTURE_CATALOG)
    raw = packed(document())
    pin = sha(raw)
    assert import_mechanical(raw)["sha256"] == pin
    assert canonical_mechanical_bytes(load_mechanical_catalog(raw)) == raw
    project = tmp_path / "project.json"
    project.write_text(json.dumps(h.project("focus", catalog()).payload()))
    path = tmp_path / "recorded plan"
    args = ["assembly", "plan", "derive", str(project)]
    code, summary, err = run(*args, "--out", str(path), mechanical=None)
    assert code == 0 and summary["collision_sha256"] == pin, err
    plan = ap.open_plan(path)
    assert plan.head.external_collision_sha256 is None
    holder = next(i for i in plan.head.items if i.role.value == "POST_HOLDER")
    assert len(plan.context().kcatalog.member(holder.identity.opensci_sku).collision.bodies) == 2
    plan.edit([dict(op="pin", item_id=holder.item_id, pinned=True)], require_check=True)
    # Activating a different (nominal) release can't change an existing plan.
    import_mechanical(SOURCE)
    assert run("assembly", "plan", "check", str(path), mechanical=None)[1]["collision_sha256"] == pin
    code, result, err = run(*args, "--from", str(path), mechanical=None)
    assert code == 0 and result["collision_sha256"] == pin, err
    assert plan.head.item(holder.item_id).pinned
    assert not (path / "collision").exists()
    assert plan.verify() == []
    # If a guarded edit cannot mount the optics, the separate plan must also recover the exact old release.
    monkeypatch.setattr(recovery, "pre_apply", lambda *a, **kw: recovery.PreApplied(False))
    payload = _drawing_next(plan, SimpleNamespace(revision=None, mechanical=None, catalog=None),
                            {"mountable": [{"item_id": "opt-1", "ops": []}]})
    commands = payload["next_argv"]
    assert commands and all("--collision" not in cmd and "--collision-sha256" not in cmd for cmd in commands)
    assert "--mechanical" in commands[0]
    argv = [str(tmp_path / "fresh plan") if arg == "NEW_PLAN_DIR" else arg for arg in commands[0][1:]]
    code, result, err = run(*argv, mechanical=None)
    assert code == 0 and result["collision_sha256"] == pin, err


def test_bound_geometry_cannot_be_overridden_downgraded_or_swapped(tmp_path):
    raw = packed(document())
    project = h.project("focus", catalog())
    path = tmp_path / "plan"
    first = ap.derive_plan(project, mechanical=[raw], out_dir=path, catalog=catalog()).revision
    sidecar = encode(dict(example(), mechanical_sha256=sha(raw)))
    for options in (dict(collision=sidecar, collision_sha256=sha(sidecar)), dict(collision=sidecar),
                    dict(collision_sha256=sha(raw)), dict(options={"collision_sha256": sha(sidecar)})):
        with pytest.raises(ap.AssemblyPlanError, match="collision"):
            ap.derive_plan(project, mechanical=[raw], catalog=catalog(), **options)
    with pytest.raises(ap.AssemblyPlanError, match="downgrade"):
        ap.derive_plan(project, from_plan=path, mechanical=MECHANICAL, catalog=catalog())
    doc = document()
    holder = next(i for i in first.items if i.role.value == "POST_HOLDER")
    changed = next(i for i in doc["identities"] if i["opensci_sku"] == holder.identity.opensci_sku)
    changed["collision"]["mode"] = "screen"
    with pytest.raises(MechanicalCatalogError, match="content_digest"):
        load_mechanical_catalog(canonical_mechanical_bytes(dict(doc, content_digest=json.loads(raw)["content_digest"])))
    with pytest.raises(ap.AssemblyPlanError, match="collision"):
        ap.open_plan(path, mechanical=[packed(doc)], catalog=catalog()).check()
    plan = ap.open_plan(path, mechanical=[raw], catalog=catalog())
    plan.edit([dict(op="pin", item_id=holder.item_id, pinned=True)])
    with pytest.raises(ap.AssemblyPlanError, match="same mechanical version"):
        ap.derive_plan(project, from_plan=path, mechanical=[packed(doc)], catalog=catalog())
    doc["mechanical_version"] = "m4.123456789abc"
    with pytest.raises(ap.AssemblyPlanError, match="unverified pinned"):
        ap.derive_plan(project, from_plan=path, mechanical=[packed(doc)], catalog=catalog())
    assert plan.head.revision == 2 and plan.head.derive_options.collision_sha256 == sha(raw)


def test_rederive_only_changes_release_on_explicit_request(tmp_path, monkeypatch):
    path = tmp_path / "plan"
    project = h.project("focus", catalog())
    original = packed(document())
    ap.derive_plan(project, mechanical=[original], out_dir=path, catalog=catalog())
    replacement = tmp_path / "different release.json"
    replacement.write_bytes(packed(dict(document(), mechanical_version="m4.123456789abc")))
    monkeypatch.setenv("OS_OPTICS_MECHANICAL_CATALOG", str(replacement))
    with pytest.raises(ap.AssemblyPlanError, match="explicit mechanical catalog"):
        ap.derive_plan(project, from_plan=path, catalog=catalog())
    updated = ap.derive_plan(project, from_plan=path, mechanical=[replacement], catalog=catalog()).revision
    assert updated.revision == 2 and updated.derive_options.collision_sha256 == sha(replacement.read_bytes())
    assert updated.external_collision_sha256 is None


def test_rederive_with_user_file_keeps_the_bound_shapes_until_an_explicit_release(tmp_path, empty_catalog_store):
    path = tmp_path / "plan"
    project = h.project("focus", catalog())
    first = packed(document())
    import_mechanical(first)
    ap.derive_plan(project, out_dir=path, catalog=catalog())
    replacement = tmp_path / "new-release.json"
    second = packed(dict(document(), mechanical_version="m4.123456789abc"))
    replacement.write_bytes(second)
    import_mechanical(second)

    kept = ap.derive_plan(project, from_plan=path, mechanical=[USER_MECHANICAL[1]], catalog=catalog()).revision
    assert kept.derive_options.collision_sha256 == sha(first)
    assert [b.publisher.value for b in kept.bindings.mechanical] == ["OPENSCI", "USER"]
    updated = ap.derive_plan(project, from_plan=path, mechanical=[replacement], catalog=catalog()).revision
    assert updated.derive_options.collision_sha256 == sha(second)
    assert updated.bindings.mechanical[1] == kept.bindings.mechanical[1]
    assert ap.open_plan(path, catalog=catalog()).verify() == []


def test_user_parts_cannot_be_promoted_by_an_embedded_release():
    user = Path(USER_MECHANICAL[1]).read_bytes()
    sources = MechanicalSources.of(packed(document()), user)
    kernel = KernelCatalog.from_sources(sources)
    assert all(kernel.member(i.opensci_sku) is None for i in sources.users[0].document.identities)
    with pytest.raises(MechanicalCatalogError):
        load_mechanical_catalog(packed(dict(json.loads(user), schema_version="1.3")))


def test_revert_restores_target_geometry_and_user_copies_before_further_ops(empty_catalog_store, tmp_path):
    first = packed(document())
    second = packed(dict(document(), mechanical_version="m4.123456789abc"))
    import_mechanical(first)
    path = tmp_path / "plan"
    project = h.project("focus", catalog())
    original = ap.derive_plan(project, mechanical=[first, Path(USER_MECHANICAL[1]).read_bytes()],
                              out_dir=path, catalog=catalog()).revision
    import_mechanical(second)
    ap.derive_plan(project, from_plan=path, mechanical=[second], catalog=catalog())
    plan = ap.open_plan(path, catalog=catalog())
    assert plan.head.derive_options.collision_sha256 == sha(second) and not plan.context().mechanical.users
    revert = {"op": "revert_to", "revision": 1}
    with pytest.raises(ap.AssemblyPlanError, match="collision"):
        plan.edit([revert], mechanical=[second])
    assert plan.head.revision == 2
    target = plan.edit([revert], require_check=True).revision
    assert target.derive_options.collision_sha256 == sha(first)
    assert target.bindings.mechanical == original.bindings.mechanical and plan.context().mechanical.users
    assert plan.check().revision(target).status.state.value == "READY"
    # Follow a second revert with a geometry-dependent operation in the same edit.
    multiple = [{"op": "revert_to", "revision": 2}, revert, {"op": "rebind_catalogs"}]
    final = plan.edit(multiple, require_check=True).revision
    assert final.bindings.mechanical == original.bindings.mechanical
    assert plan.context().mechanical.collision.sha256 == sha(first)
    assert plan.verify() == [] and not (path / "collision").exists()


def test_in_memory_derivation_binds_before_building_the_plan_and_rejects_stale_inputs():
    design = h.project("focus", catalog())
    raw = packed(document())
    sources = MechanicalSources.of(raw)
    options = default_options(sources)
    direct = derive_plan_content(design, catalog(), sources, options)
    assert direct.content["derive_options"]["collision_sha256"] == sha(raw)
    assert options.collision_sha256 is None
    checked = check_content(direct.content, plan_context(design, catalog(), sources)).revision(direct.content)
    assert checked.status.state.value == "READY"
    assert checked.plan_id == ap.derive_plan(design, mechanical=[raw], catalog=catalog()).revision.plan_id
    legacy = MechanicalSources.of(SOURCE)
    with pytest.raises(ap.AssemblyPlanError, match="kernel catalog"):
        derive_plan_content(design, catalog(), sources, options, kcatalog=KernelCatalog.from_sources(legacy))
    with pytest.raises(ap.AssemblyPlanError, match="derive options"):
        derive_plan_content(design, catalog(), sources, default_options(sources, collision_sha256="b" * 64))
    with pytest.raises(ap.AssemblyPlanError, match="downgrade"):
        derive_plan_content(design, catalog(), legacy, options, from_revision=checked)


def test_json_api_uses_the_embedded_shapes_and_preserves_incomplete_results():
    project = h.project("focus", catalog()).payload()
    doc = document()
    for item in doc["identities"]:
        if item["kind"] == "MOUNT":
            item["collision"]["bodies"].append(box("b1", [-490, -490, 0], [490, 490, 10]))
    raw = packed(doc)
    result = json_api.derive_assembly_plan(project, [json.loads(raw)], catalog=catalog())
    assert result["plan"]["derive_options"]["collision_sha256"] == sha(raw)
    assert result["status"]["state"] == "HAS_ERRORS"
    for item in doc["identities"]:
        if item["kind"] == "MOUNT":
            item["collision"].update(mode="unverified", quality="quarantined", bodies=[])
    result = json_api.derive_assembly_plan(project, [packed(doc)], catalog=catalog())
    assert result["status"]["state"] == "INCOMPLETE"
    assert any(row["code"] == "LAYOUT_NOT_EVALUATED" for row in result["findings"])


def test_swap_distinguishes_unverified_geometry_from_a_thread_mismatch(tmp_path):
    from plan_helpers import ROTATION_MOUNT

    doc = document()
    mount = next(item for item in doc["identities"] if item["opensci_sku"] == ROTATION_MOUNT)
    mount["collision"].update(mode="unverified", quality="quarantined", bodies=[])
    data = packed(doc)
    plan = tmp_path / "base"
    ap.derive_plan(h.project("focus", catalog()), out_dir=plan, catalog=catalog(), mechanical=[data])
    with pytest.raises(ap.AssemblyPlanError) as error:
        ap.open_plan(plan, catalog=catalog(), mechanical=[data]).edit([
            dict(op="set_hardware", item_id="mnt-1", opensci_sku=ROTATION_MOUNT)
        ])
    assert error.value.details["reason"] == "COLLISION_PROFILE_NOT_SOLID"
    assert error.value.details["collision_mode"] == "unverified"


def test_json_api_preview_requires_the_exact_embedded_release():
    project = h.project("focus", catalog()).payload()
    raw = packed(document())
    plan = json_api.derive_assembly_plan(project, [raw], catalog=catalog())["plan"]
    assert json_api.assembly_plan_preview(plan, project, [raw], catalog=catalog())["ok"]
    for other in (SOURCE, packed(dict(document(), mechanical_version="m4.123456789abc"))):
        assert not json_api.assembly_plan_preview(plan, project, [other], catalog=catalog())["ok"]


def test_screened_stage_can_be_distributed_but_never_selected(empty_catalog_store):
    doc = document()
    stage = stage_row(VARIANTS[0])
    stage["collision"] = dict(doc["identities"][0]["collision"], mode="screen")
    doc["identities"].append(stage)
    doc["identities"].sort(key=lambda item: item["opensci_sku"])
    raw = packed(doc)
    import_mechanical(raw)
    sources = MechanicalSources.of(raw)
    assert sources.identity(stage["opensci_sku"]).collision.mode == "screen"
    assert KernelCatalog.from_sources(sources).member(stage["opensci_sku"]) is None
    pairs = [(i, "OPENSCI") for i in sources.opensci.document.identities]
    assert KernelCatalog.from_identities(pairs, sources.policy).member(stage["opensci_sku"]) is None
    stage["collision"]["mode"] = "solid"
    with pytest.raises(MechanicalCatalogError):
        import_mechanical(packed(doc))


def test_conflicting_cube_cannot_assert_geometry():
    doc = document()
    cube = add_mount(doc, 12.7, 6.35, 12.72, 0., True)
    cube["collision"] = doc["identities"][0]["collision"].copy()
    with pytest.raises(MechanicalCatalogError):
        load_mechanical_catalog(packed(doc))
    cube["collision"].update(mode="unverified", quality="quarantined", bodies=[])
    load_mechanical_catalog(packed(doc))


@pytest.mark.parametrize("change", ["missing", "null", "role", "source_sha256", "body_id", "out_of_bounds", "empty", "no_board"])
def test_malformed_embedded_geometry_never_falls_back(change):
    doc = document()
    row = next(i for i in doc["identities"] if i["kind"] == "POST")
    geometry = row["collision"]
    if change == "missing":
        del row["collision"]
    elif change == "null":
        row["collision"] = None
    elif change in ("source_sha256", "role"):
        geometry[change] = "f" * 64 if change == "source_sha256" else row["kind"]
    elif change == "body_id":
        geometry["bodies"][0]["id"] = "private-name"
    elif change == "out_of_bounds":
        geometry["bodies"][0]["center_mm"][0] = 600
    elif change == "empty":
        geometry["bodies"] = []
    else:
        for item in doc["identities"]:
            if item["kind"] == "BREADBOARD":
                item["collision"]["mode"] = "screen"
    with pytest.raises(MechanicalCatalogError):
        load_mechanical_catalog(packed(doc))


@pytest.mark.parametrize("version", ["1.0", "1.1", "1.2"])
def test_an_older_schema_cannot_carry_an_embedded_record_even_if_null(version):
    doc = document()
    doc.update(schema_version=version)
    with pytest.raises(MechanicalCatalogError):
        load_mechanical_catalog(packed(doc))
    legacy = json.loads(SOURCE)
    legacy.update(schema_version=version)
    legacy["identities"][0]["collision"] = None
    with pytest.raises(MechanicalCatalogError):
        load_mechanical_catalog(packed(legacy))


def test_edge_clearance_uses_thinnest_board_with_the_same_mounting_surface():
    from os_optics.assembly_plan.interfaces import LabBody
    from os_optics.assembly_plan.kernel.assemble import board_pose

    doc = document()
    board = next(row for row in doc["identities"] if row["kind"] == "BREADBOARD")
    thickness = board["thickness_mm"]
    minimum = thickness / 2
    axes = ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))
    x = board["size_x_mm"] + 5

    def beside(depth):
        return LabBody(((x, 5., -depth), (x, 5., 0.)), axes, 1.)

    def selected():
        cat = KernelCatalog.from_sources(MechanicalSources.of(packed(doc)))
        return cat.member(board["opensci_sku"])

    fixed = selected()
    assert not beside(minimum + 1.).below_board(fixed)
    board["profile"] = {"kind": "CONSERVATIVE", "conservative_parameters": ["thickness_mm"]}
    board["collision"]["min_thickness_mm"] = minimum
    common = selected()
    assert board_pose(common) == board_pose(fixed)
    assert common.thickness_mm == thickness and common.underside_clearance_mm == minimum
    assert beside(minimum + 1.).below_board(common)
    assert not beside(minimum).below_board(common)


@pytest.mark.parametrize("bad", [None, -3, 0, True, "2", 500])
def test_inconsistent_board_clearance_is_rejected(bad):
    doc = document()
    board = next(row for row in doc["identities"] if row["kind"] == "BREADBOARD")
    board["profile"] = {"kind": "CONSERVATIVE", "conservative_parameters": ["thickness_mm"]}
    board["collision"]["min_thickness_mm"] = bad
    with pytest.raises(MechanicalCatalogError):
        MechanicalSources.of(packed(doc))


def test_board_limit_is_required_only_when_thickness_varies():
    doc = document()
    board = next(row for row in doc["identities"] if row["kind"] == "BREADBOARD")
    board["collision"]["min_thickness_mm"] = board["thickness_mm"] / 2
    with pytest.raises(MechanicalCatalogError):
        MechanicalSources.of(packed(doc))
    del board["collision"]["min_thickness_mm"]
    board["profile"] = {"kind": "CONSERVATIVE", "conservative_parameters": ["thickness_mm"]}
    with pytest.raises(MechanicalCatalogError):
        MechanicalSources.of(packed(doc))
