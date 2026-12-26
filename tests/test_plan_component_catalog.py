"""Component planners use the synchronized catalog without widening ordinary chain selection."""

from pathlib import Path

import pytest
from plan_helpers import USER_MECHANICAL
from test_mechanical_translation_stage import VARIANTS, stage_row
from test_plan_embedded_collision import document, packed

from os_optics.assembly_plan.kernel import KernelCatalog
from os_optics.assembly_plan.mechanical import MechanicalSources
from os_optics.assembly_plan.translation_stage_plan import TranslationStagePlanner


def stage_document():
    doc = document()
    stage = stage_row(VARIANTS[1])
    stage["collision"] = {
        "mode": "screen", "quality": "reviewed", "bounds_mm": [-50, -50, 0, 50, 50, 60],
        "bodies": [{"id": "b0", "kind": "box", "min_mm": [-50, -50, 0], "max_mm": [50, 50, 60]}],
    }
    doc["identities"].append(stage)
    doc["identities"].sort(key=lambda i: i["opensci_sku"])
    return doc, stage


def test_nominal_component_uses_original_digest_and_never_becomes_an_ordinary_candidate():
    doc, stage = stage_document()
    post = next(i for i in doc["identities"] if i["kind"] == "POST")
    post["collision"]["mode"] = "screen"
    raw = packed(doc)
    sources = MechanicalSources.of(raw)
    sku = stage["opensci_sku"]
    assert KernelCatalog.from_sources(sources).member(sku) is None
    planner = TranslationStagePlanner(raw)
    assert planner.catalog.member(post["opensci_sku"]) is None
    assert planner.catalog.member(sku).collision.mode == "screen"
    assert not planner.catalog.matches_collision(sources.collision)
    request = dict(stage_sku=sku, board_sku="OS-MECH-TEST-BREADBOARD-300X300-M6G25",
                   holes=[[6, 4], [6, 6], [8, 4], [8, 6]], payload="VIRTUAL_PLATE_50X50X8",
                   positions_mm={"upper": 3.}, reference_from_min_mm={"upper": 12.5})
    plan = planner.plan(request)
    assert plan["scope"] == "PREVIEW_ONLY" and plan["purchase_bom"] == []
    assert plan["mechanical_digest"] == sources.opensci.document.content_digest
    assert planner.reopen(plan, request) == plan
    stage["collision"]["bounds_mm"][3] += 1
    with pytest.raises(ValueError, match="STALE"):
        TranslationStagePlanner(packed(doc)).reopen(plan, request)


def test_component_preview_still_excludes_unverified_parts():
    doc, stage = stage_document()
    stage["collision"].update(mode="unverified", quality="quarantined", bodies=[])
    planner = TranslationStagePlanner(packed(doc))
    assert planner.catalog.member(stage["opensci_sku"]) is None


def _selection():
    return {"board_sku": "OS-MECH-TEST-BREADBOARD-300X300-M6G25", "required_normal": "+Z",
            "payload": "VIRTUAL_PLATE_50X50X8", "local_axes": ["X", "Y"], "quaternion_wxyz": [1, 0, 0, 0]}


def test_selection_retries_on_stage_body_conflict_and_preserves_pins():
    raw = packed(stage_document()[0])
    planner = TranslationStagePlanner(raw)
    fields = _selection()
    first = planner.plan({"select": fields})["placement"]
    x, y, _ = first["base_mm"]
    # The virtual plate is above this obstruction. Only the stage footprint intersects it.
    fields["obstacles"] = [{"min_mm": [x - 1, y - 1, 1], "max_mm": [x + 1, y + 1, 2]}]
    other = planner.plan({"select": fields})
    assert other["placement"]["base_mm"] != first["base_mm"]
    assert "STAGE_ENVELOPE_SCREEN" in other["placement"]["warnings"]
    assert planner.reopen(other, {"select": fields}) == other
    with pytest.raises(ValueError, match="STAGE_ENVELOPE_OBSTACLE"):
        planner.plan({"select": dict(fields, holes=first["holes"])})
    with pytest.raises(ValueError, match="STAGE_ENVELOPE_BOARD_EDGE"):
        planner.plan({"select": dict(_selection(), holes=[[0, 0], [0, 2], [2, 0], [2, 2]])})
    with pytest.raises(ValueError):
        planner.plan({"select": None})


def test_motion_screens_the_stage_below_the_payload_even_after_rotation():
    planner = TranslationStagePlanner(packed(stage_document()[0]))
    placed = planner.plan({"select": dict(_selection(), yaw_deg=90)})["placement"]
    x, y, _ = placed["base_mm"]
    request = {key: placed[key] for key in ("board_sku", "stage_sku", "holes", "yaw_deg")}
    request.update(payload="VIRTUAL_PLATE_50X50X8",
                   obstacles=[{"min_mm": [x - 1, y + 51, 2], "max_mm": [x + 1, y + 52, 3]}])
    planner.plan(request)
    request.update(positions_mm={"lower": 4}, reference_from_min_mm={"lower": 12.5})
    with pytest.raises(ValueError, match="STAGE_ENVELOPE_OBSTACLE"):
        planner.plan(request)


def test_cli_reads_synchronized_catalog_without_a_sidecar(empty_catalog_store, tmp_path, capsys, monkeypatch):
    import json

    from os_optics.catalog.service import import_mechanical
    from os_optics.cli import main

    raw = packed(stage_document()[0])
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"select": _selection()}))
    path = tmp_path / "preview.json"
    cmd = ["assembly", "plan", "translation-stage", "--request", str(request)]
    assert main(cmd) != 0
    capsys.readouterr()
    import_mechanical(raw)
    assert main([*cmd, "--out", str(path)]) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["mechanical_digest"] == MechanicalSources.of(raw).opensci.document.content_digest
    assert main([*cmd, "--reopen", str(path)]) == 0
    assert json.loads(capsys.readouterr().out) == first
    assert main([*cmd, "--mechanical", str(tmp_path / "missing")]) != 0
    capsys.readouterr()
    monkeypatch.setenv("OS_OPTICS_MECHANICAL_CATALOG", str(Path(USER_MECHANICAL[1]).resolve()))
    assert main(cmd) != 0
    assert "one catalog" in capsys.readouterr().out
