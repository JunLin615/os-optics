"""Integration of a Project source, the laser clamp kernel, and saved plans."""

from copy import deepcopy
from hashlib import sha256
import json

import pytest

from os_optics.assembly_plan.laser_clamp_plan import LaserClampPlanner
from os_optics.cli import main
from os_optics.local import LocalRunError
from test_mechanical_laser_clamp import SKU, _bytes, row, trial  # noqa: F401

BOARD = "OS-MECH-TEST-BREADBOARD-300X300-M6G25"


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


@pytest.fixture
def inputs(trial):  # noqa: F811
    source = dict(
        instance_id="SRC",
        optical_role="source",
        custom_part=dict(custom_part_key="test-laser", description="Customer laser"),
        nominal_pose=dict(position_mm=[283, 137.5, 87], quaternion_wxyz=[0.5] * 4),
        source_model=dict(
            model_kind="GAUSSIAN_BEAM", wavelength_nm=780., power_w=.001, waist_radius_mm=.1,
            waist_position_mm=12., m2=1., polarization=dict(kind="LINEAR", angle_deg=0.),
        ),
    )
    project = dict(
        schema="opensci.project", project_schema_version="2.0",
        components=[source, dict(source, instance_id="OTHER")],
        observations=[], targets=[], environment={"pressure_pa": "0"},
    )
    request = dict(clamp_sku=SKU, board_sku=BOARD, holes=[[6, 5], [9, 5]], sections=[
        dict(start_mm=0, end_mm=10, diameter_mm=40, grippable=False),
        dict(start_mm=10, end_mm=150, diameter_mm=40, grippable=True),
        dict(start_mm=150, end_mm=160, diameter_mm=40, grippable=False),
    ])
    return _bytes(trial), project, request


def test_project_bound_placement_and_bom(inputs):
    mechanical, project, request = inputs
    planner = LaserClampPlanner(mechanical, encode(project), "SRC")
    snapshot = planner.plan(request)
    placement = snapshot["placement"]
    assert snapshot["request"] == request
    assert placement["origin_mm"] == [283, 137.5, 87]
    assert placement["axis"] == [1, 0, 0]
    assert placement["depth_mm"] == pytest.approx(80)
    assert placement["base_origin_mm"] == pytest.approx([203, 137.5, 25])
    assert placement["holes"] == [[6, 5], [9, 5]]
    assert [centre[0] for centre in placement["ring_centres_mm"]] == pytest.approx([144.5, 261.5])
    assert placement["board_clearance_mm"] == pytest.approx(5.3404)
    parts = snapshot["design_bom"]["parts"]
    assert [row["instance_id"] for row in parts if row["role"] == "CUSTOMER_LIGHT_SOURCE"] == ["SRC"]
    assert sum(row["quantity"] for row in parts if row.get("sku") == SKU) == 1
    assert snapshot["purchase_bom"] == []
    assert planner.reopen(json.loads(encode(snapshot))) == snapshot
    other = planner.plan(request | {"holes": None, "emission_depth_mm": 2})
    assert other["placement"]["depth_mm"] == pytest.approx(82)
    assert other["placement"]["holes"] == placement["holes"]


def test_reopen_rechecks_content_and_bindings(inputs, trial):  # noqa: F811
    mechanical, project, request = inputs
    planner = LaserClampPlanner(mechanical, encode(project), "SRC")
    snapshot = planner.plan(request)
    for key in ("placement", "request", "design_bom", "purchase_bom", "digest"):
        changed = deepcopy(snapshot)
        changed[key] = None
        with pytest.raises(ValueError, match="STALE_OR_INCONSISTENT"):
            planner.reopen(changed)
    changed = deepcopy(snapshot)
    changed["placement"]["depth_mm"] = 81
    del changed["digest"]
    changed["digest"] = sha256(encode(changed)).hexdigest()
    with pytest.raises(ValueError, match="STALE_OR_INCONSISTENT"):
        planner.reopen(changed)
    with pytest.raises(ValueError, match="STALE_OR_INCONSISTENT"):
        LaserClampPlanner(mechanical, encode(project), "OTHER").reopen(snapshot)
    moved = deepcopy(project)
    moved["components"][0]["nominal_pose"]["position_mm"][0] += 1
    with pytest.raises(ValueError, match="STALE_OR_INCONSISTENT"):
        LaserClampPlanner(mechanical, encode(moved), "SRC").reopen(snapshot)
    next(row for row in trial["identities"] if row["opensci_sku"] == SKU)["display_name"] += " trial"
    with pytest.raises(ValueError, match="STALE_OR_INCONSISTENT"):
        LaserClampPlanner(_bytes(trial), encode(project), "SRC").reopen(snapshot)


def test_request_cannot_create_or_move_source(inputs):
    mechanical, project, request = inputs
    planner = LaserClampPlanner(mechanical, encode(project), "SRC")
    for key in ("origin_mm", "axis", "instance", "source"):
        with pytest.raises(ValueError, match="MECHANICAL_CHOICES_ONLY"):
            planner.plan(request | {key: None})
    for sections in (None, []):
        with pytest.raises(ValueError, match="HOUSING_REQUIRED"):
            planner.plan(request | {"sections": sections})
    with pytest.raises(ValueError, match="PROJECT_SOURCE_INSTANCE_REQUIRED"):
        LaserClampPlanner(mechanical, encode(project), "missing")
    project["components"].append(deepcopy(project["components"][0]))
    with pytest.raises(LocalRunError):
        LaserClampPlanner(mechanical, encode(project), "SRC")


def test_cli_round_trip_and_refusals(inputs, tmp_path, capsys):
    mechanical, project, request = inputs
    catalog, source, choices, saved = [tmp_path / name for name in ("mechanical", "project", "choices", "saved")]
    catalog.write_bytes(mechanical)
    source.write_bytes(encode(project))
    choices.write_bytes(encode(request))
    base = ["assembly", "plan", "laser-clamp", "--mechanical", str(catalog), "--project", str(source),
            "--instance", "SRC"]
    plan_args = [*base, "--request", str(choices)]
    assert main([*plan_args, "--out", str(saved)]) == 0
    assert json.loads(capsys.readouterr().out) == json.loads(saved.read_bytes())
    assert main([*base, "--reopen", str(saved)]) == 0
    capsys.readouterr()
    assert main([*plan_args, "--out", str(source)]) != 0
    assert source.read_bytes() == encode(project)
    choices.write_bytes(b'{"sections": [], "sections": []}')
    assert main(plan_args) != 0
    assert json.loads(capsys.readouterr().out)["error"] == "DUPLICATE_JSON_KEY"
    del request["sections"]
    choices.write_bytes(encode(request))
    assert main(plan_args) != 0
    assert json.loads(capsys.readouterr().out)["error"] == "HOUSING_REQUIRED"

    request["sections"] = [dict(start_mm=0, end_mm=160, diameter_mm=40, grippable=True)]
    choices.write_bytes(encode(request | {"occupied": [[6, 5]]}))
    refused = tmp_path / "refused"
    assert main([*plan_args, "--out", str(refused)]) != 0
    assert json.loads(capsys.readouterr().out)["error"] == "NO_FREE_HOLE_PAIR"
    assert not refused.exists()


def test_scene_and_cli_preview_use_verified_placement(inputs, tmp_path):
    mechanical, project, request = inputs
    planner = LaserClampPlanner(mechanical, encode(project), "SRC")
    snapshot = planner.plan(request)
    full_ids = {part.part_id for part in planner.scene(snapshot).parts}
    section_ids = {part.part_id for part in planner.scene(snapshot, section=True).parts}
    assert {"source", "board", "spacer.1", "spacer.2", "ring.1", "ring.2"} <= section_ids
    assert sum(".screw." in part for part in full_ids) == 6
    assert sum(".screw." in part for part in section_ids) == 4

    catalog, source, choices, saved, full, section = [
        tmp_path / name for name in ("mechanical", "project", "choices", "saved", "full.html", "section.html")
    ]
    catalog.write_bytes(mechanical)
    source.write_bytes(encode(project))
    choices.write_bytes(encode(request))
    base = ["assembly", "plan", "laser-clamp", "--mechanical", str(catalog), "--project", str(source),
            "--instance", "SRC"]
    plan_args = [*base, "--request", str(choices)]
    assert main([*plan_args, "--section"]) != 0
    assert main([*plan_args, "--out", str(full), "--html", str(full)]) != 0
    assert not full.exists()
    assert main([*plan_args, "--out", str(saved), "--html", str(full)]) == 0
    assert main([*base, "--reopen", str(saved), "--html", str(section), "--section"]) == 0
    assert b"AXIAL_SECTION" not in full.read_bytes()
    assert b"AXIAL_SECTION" in section.read_bytes()

    snapshot["placement"]["depth_mm"] = 81
    with pytest.raises(ValueError, match="STALE_OR_INCONSISTENT"):
        planner.scene(snapshot)
    saved.write_bytes(encode(snapshot))
    stale = tmp_path / "stale.html"
    assert main([*base, "--reopen", str(saved), "--html", str(stale)]) != 0
    assert not stale.exists()
