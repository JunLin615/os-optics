"""A catalog-only client can discover, build and replay placements without a local review file."""

import json

import pytest

from test_assembly_catalog_sync import publication as publication
from test_component_micro import inputs as inputs
from test_composition_support import MOUNT, package as package, request, sha
from test_iris_kernel import BOARD, FORK, HOLDER, POST
from test_mechanical_store_sync import _cli
from test_plan_lens_seat import packed
from test_reference_screen import _package

from os_optics.assembly_plan.component_trials import TrialError, encode
from os_optics.assembly_plan.composition import LIBRARY, CompositionPlanner
from os_optics.catalog import remote
from os_optics.catalog.mechanical import resolve_sources


def ok(*args):
    code, result = _cli(*map(str, args))
    assert code == 0, result
    return result


def test_fresh_sync_to_discovery_and_both_offline_workflows(publication, tmp_path, monkeypatch):
    for key in ("OS_OPTICS_COMPONENT_LIBRARY", "OS_OPTICS_COMPONENT_SHA256", "OS_OPTICS_MECHANICAL_CATALOG"):
        monkeypatch.delenv(key, raising=False)
    publication.install()
    monkeypatch.setattr(remote, "_get", lambda *args: pytest.fail("offline command used the service"))
    listing = ("catalog", "mechanical", "list")
    details = ok("catalog", "mechanical", "show", MOUNT)
    assert details["assembly"]["recipes"] == ["seated"]
    assert details["assembly"]["preview_only"] is True
    assert details["assembly"]["catalog"] == "ASSEMBLY"
    mounts = ok(*listing, "--kind", "MOUNT", "--holds-size", "25.4")
    row, = mounts["identities"]
    assert row["opensci_sku"] == MOUNT and row["assembly"]["component"]
    assert not ok(*listing, "--holds-size", "2")["identities"]
    full = ok(*listing, "--json")
    assert full["total"] == len(json.loads(publication.mechanical)["identities"]) + 1
    assert details["identity"] in full["identities"]
    assert resolve_sources().identity(MOUNT) is None
    component = ("assembly", "plan", "component")
    entry, = ok(*component, "list")["candidates"]
    assert entry["sku"] == MOUNT and entry["scope"] == "COMPONENT_PREVIEW_ONLY"
    case = entry["case_ids"][0]
    assert ok(*component, "show", MOUNT, "--case", case)["identity"] == details["identity"]
    trial = tmp_path / "case.json"
    assert ok(*component, "solve", MOUNT, "--case", case, "--out", trial) == ok(*component, "reopen", trial)
    compose = ("assembly", "plan", "compose")
    recipe = ok(*compose, "list", "--sku", MOUNT)["recipes"]["seated"]
    req = tmp_path / "request.json"
    snap = tmp_path / "board.json"
    req.write_bytes(encode(request()))
    result = ok(*compose, "solve", "--request", req, "--out", snap)
    assert result["bindings"]["library_sha256"] == publication.entry["sha256"]
    assert result == ok(*compose, "reopen", snap)
    assert result["groups"]["focus"]["sku"] == recipe["sku"] and not result["purchase_bom"]
    for params in (("--library", str(req)), ("--library-sha256", sha(publication.data))):
        assert _cli(*compose, "list", *params)[0] == 65
    manual = tmp_path / "mechanical.json"
    manual.write_bytes(publication.mechanical)
    assert "assembly_catalog" not in ok(*listing, "--mechanical", manual)
    assert _cli("catalog", "mechanical", "show", MOUNT, "--mechanical", str(manual))[0] == 1


def test_local_inventory_is_not_a_fallback_after_withdrawal(publication):
    publication.install()
    publication.manifest.pop("assembly_catalog")
    assert publication.install()["outcome"] == "NOT_OFFERED"
    assert _cli("catalog", "mechanical", "show", MOUNT)[0] == 1
    for command in ("component", "compose"):
        code, result = _cli("assembly", "plan", command, "list")
        assert code == 65 and result["error"]["code"] == "ASSEMBLY_CATALOG_NOT_AVAILABLE"


def test_empty_base_mount_uses_only_the_published_thread_and_geometry(inputs):
    data, _ = inputs
    base = json.loads(data)
    mount = next(r for r in base["identities"] if r["opensci_sku"] == MOUNT)
    spec = dict(kind="empty", sku=MOUNT, support=dict(post_sku=POST, holder_sku=HOLDER, fork_sku=FORK,
                insertion_mm=30, slot_offset_mm=25), requires=["EMPTY_MOUNT"], grid=[6, 5], adapter=None,
                centre_height_mm=mount["centre_height_mm"], reference_sha256=sha(b"empty trial"))

    def planner(**override):
        mechanical = packed(base)
        body = encode(dict(schema=LIBRARY, schema_version="1.0", recipes={"unloaded": dict(spec, **override)},
                           bindings=dict(mechanical_sha256=sha(mechanical), optical_sha256=sha(b"{}"))))
        return CompositionPlanner(mechanical, b"{}", body, trusted_sha256=sha(body))

    with pytest.raises(TrialError, match="INCOMPATIBLE_EMPTY_MOUNT"):
        planner()  # M3 mount on an M4 stud.
    mount["post_thread"] = "M4"
    with pytest.raises(TrialError, match="INCOMPATIBLE_EMPTY_MOUNT"):
        planner(requires=[])
    with pytest.raises(TrialError, match="COMPONENT_IDENTITY_CONFLICT"):
        planner(identity=mount)
    choice = dict(recipe="unloaded", approve=[])
    req = dict(board_sku=BOARD, groups=[dict(id="slot", choices=[choice], require_board=True)])
    engine = planner()
    with pytest.raises(TrialError, match="FIXED_LAYOUT_REJECTED"):
        engine.solve(req)
    choice["approve"].append("EMPTY_MOUNT")
    result = engine.solve(req)
    assert result["groups"]["slot"]["scope"] == "EMPTY_ONLY"
    assert not result["purchase_bom"] and engine.reopen(result) == result
    assert not any(p["role"] == "OPTIC" for p in result["design_bom"]["parts"])


def test_displayed_screen_input_must_match_the_bound_trial(inputs):
    with pytest.raises(TrialError, match="INCONSISTENT_SCREEN_INPUT"):
        _package(inputs, lambda spec: spec.update(parameters={"beam_mm": 9000}))
