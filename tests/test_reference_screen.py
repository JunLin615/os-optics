"""A substitute fixture must remain optional, traceable and separate from the original spot."""

from copy import deepcopy
from hashlib import sha256
import json
from math import hypot

import pytest
from test_component_micro import inputs as inputs
from test_component_stack_screen import _screen
from test_iris_kernel import BOARD, FORK, HOLDER, POST

from os_optics.assembly_plan.component_trials import TrialError, encode
from os_optics.assembly_plan.composition import CompositionPlanner, LIBRARY, digest

ACTIONS = ["REFERENCE_ASSEMBLY", "SUBSTITUTE_POST", "REFERENCE_CLAMP", "STANDALONE_SPOT"]


def _package(inputs, edit=None):
    raw, _ = inputs
    _, sku, lib = _screen()
    pins = dict(mechanical_sha256=sha256(raw).hexdigest(), optical_sha256=sha256(b"{}").hexdigest())
    lib.update(pins)
    support = dict(post_sku=POST, fork_sku=FORK, holder_sku=HOLDER, slot_offset_mm=25, insertion_mm=30)
    holder = next(p for p in json.loads(raw)["identities"] if p["opensci_sku"] == HOLDER)
    fields = dict(
        panel_offset_mm=([0, 0, 45], "ASSUMED"),
        clamp_bounds_mm=([-7, -8, 0, 7, 8, 15], "ASSUMED"),
        replacement_post_mm=([12.7, 75], "DOCUMENTED"),
        post_insertion_mm=(30, "SELECTED"),
        direction=("+X", "SELECTED"),
        socket_depth_mm=(6, "ASSUMED"),
        stud_projection_mm=(5, "MEASURED"),
        clamp_thread=("M4", "ASSUMED"),
        panel_height_mm=(holder["height_mm"] + 75 - 30 + 45, "DERIVED"),
    )
    parameters = {k: dict(value=v, basis=b, source="synthetic fixture") for k, (v, b) in fields.items()}
    parameters["panel_height_mm"]["uses_assumptions"] = True
    reference = dict(parameters=parameters, warnings=["Drilled clamp assumed"])
    original = dict(sku=sku, case="test", missing=["CLAMP_INTERFACE"], kind="local", requires=[])
    mounted = dict(original, kind="reference_screen", requires=list(ACTIONS), grid=[6, 5],
                   support=support, reference=reference)
    if edit:
        edit(mounted)
    body = encode(lib)
    library = encode(dict(schema=LIBRARY, schema_version="1.0", bindings=pins,
                          libraries={sha256(body).hexdigest(): body.decode()},
                          recipes=dict(local=original, mounted=mounted)))
    return CompositionPlanner(raw, b"{}", library, trusted_sha256=sha256(library).hexdigest())


def _request(**overrides):
    choice = dict(recipe="mounted", approve=list(ACTIONS)) | overrides
    return dict(board_sku=BOARD, groups=[dict(id="panel", choices=[choice], require_board=True)])


def _reject(planner, req, code):
    with pytest.raises(TrialError, match="FIXED_LAYOUT_REJECTED") as err:
        planner.solve(req)
    assert err.value.details["failures"][0]["reason"] == code


def test_independent_screen_uses_the_selected_hole_and_keeps_provenance(inputs):
    planner = _package(inputs)
    summary = planner.candidates()["recipes"]["mounted"]
    assert summary["scope"] == "ASSUMED_REFERENCE"
    summary["reference"]["parameters"].clear()
    result = planner.solve(_request())
    assert planner.reopen(result) == result
    group = result["groups"]["panel"]
    ref = group["reference"]
    assert group["scope"] == "ASSUMED_REFERENCE" and group["missing"] == ["CLAMP_INTERFACE"]
    assert ref["parameters"]["clamp_thread"]["basis"] == "ASSUMED"
    assert ref["parameters"]["panel_height_mm"]["uses_assumptions"] is True
    x, y, z = group["panel_centre_mm"]
    assert z == ref["parameters"]["panel_height_mm"]["value"]
    assert group["endpoint_mm"] == [x - 1.5, y, z]
    assert group["socket_margin_mm"] == 1
    # The nearest handle corner is 8 mm sideways and 26 mm below the beam centre.
    assert group["shadow_margin_mm"] == pytest.approx(hypot(8, 26) - 2)
    assert not result["purchase_bom"] and result["physical_fit"] == "UNVERIFIED"
    parts = result["design_bom"]["parts"]
    assert len(parts) == 6 and all(r["placement_basis"] == "ASSUMED_REFERENCE" for r in parts[1:])
    assert "placement_basis" not in parts[0]
    assert {p["role"] for p in result["design_bom"]["removed"]} == {"INCLUDED_POST", "INCLUDED_CLAMP"}
    scene = planner.scene(result)
    assert len(scene.parts) == 6 and any(note["text"] == "Drilled clamp assumed" for note in scene.notes)
    assert planner.solve(_request(target_endpoint_mm=group["endpoint_mm"]))["design_bom"] == result["design_bom"]
    moved = planner.edit(result, _request(grid=[7, 6]), expected_base=result["digest"])
    assert moved["groups"]["panel"]["panel_centre_mm"] == [x + 25, y + 25, z]
    original = _request(recipe="local", approve=[])
    _reject(planner, original, "MISSING_CONNECTION_INPUT")
    original["groups"][0]["require_board"] = False
    local = planner.solve(original)["groups"]["panel"]
    assert local["scope"] == "LOCAL_ONLY"
    assert local["local"]["result"]["fit"]["front_center_mm"] == [100, 10, 20]
    altered = deepcopy(result)
    altered["groups"]["panel"]["reference"]["parameters"]["socket_depth_mm"]["basis"] = "MEASURED"
    altered["digest"] = digest({k: v for k, v in altered.items() if k != "digest"})
    with pytest.raises(TrialError, match="STALE_OR_INCONSISTENT"):
        planner.reopen(altered)


def test_conflicts_and_missing_consent_are_rejected(inputs):
    planner = _package(inputs)
    for token in ACTIONS:
        _reject(planner, _request(approve=[s for s in ACTIONS if s != token]), "APPROVAL_REQUIRED")
    _reject(planner, _request(reference={}), "UNSUPPORTED_CHOICE")
    _reject(planner, _request(target_endpoint_mm=[100, 10, 20]), "SCREEN_ENDPOINT_MISMATCH")
    _reject(planner, dict(_request(), occupied=[[6, 5]]), "BOARD_HOLE_OCCUPIED")
    _reject(planner, _request(grid=[6, 0]), "BOARD_EDGE")
    _reject(planner, dict(_request(), obstacles_mm=[[0, 0, 0, 300, 300, 250]]), "INTER_GROUP_COLLISION")


@pytest.mark.parametrize("field,update,code", [
    ("clamp_thread", {"basis": "DOCUMENTED"}, "INVALID_SCREEN_BASIS"),
    ("socket_depth_mm", {"value": 5}, "INVALID_SCREEN_SEAT"),
    ("socket_depth_mm", {"value": 8}, "INVALID_SCREEN_SEAT"),
    ("panel_offset_mm", {"value": [0, 2, 45]}, "INVALID_SCREEN_SEAT"),
    ("panel_height_mm", {"value": 10}, "SCREEN_DATUM_MISMATCH"),
    ("clamp_thread", {"value": "M6"}, "SCREEN_SUPPORT_MISMATCH"),
    ("post_insertion_mm", {"value": 35}, "SCREEN_SUPPORT_MISMATCH"),
    ("direction", {"value": "-X"}, "UNSUPPORTED_SCREEN_FACE"),
])
def test_fixture_cannot_override_the_interface(inputs, field, update, code):
    planner = _package(inputs, lambda s: s["reference"]["parameters"][field].update(update))
    _reject(planner, _request(), code)


@pytest.mark.parametrize("edit", [
    lambda s: s["requires"].remove("REFERENCE_ASSEMBLY"),
    lambda s: s["missing"].clear(),
    lambda s: s["reference"]["warnings"].clear(),
    lambda s: s["reference"]["parameters"]["clamp_thread"].pop("source"),
    lambda s: s["reference"]["parameters"]["clamp_thread"].update(basis="CERTIFIED"),
    lambda s: s["reference"]["parameters"]["clamp_thread"].update(basis="MEASURED", uses_assumptions=True),
])
def test_reject_unlabelled_inputs_before_listing(inputs, edit):
    with pytest.raises(TrialError, match="INVALID_REFERENCE"):
        _package(inputs, edit)
