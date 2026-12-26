"""Project identity, non-destructive edits, geometry binding and CLI lifecycle."""
from copy import deepcopy
import json

import pytest

from os_optics.assembly_plan.iris_plan import IrisPlanner
from os_optics.assembly_plan.mechanical import canonical_mechanical_bytes, seal_mechanical_document
from os_optics.cli import main
from test_iris_kernel import BOARD, FORK, HOLDER, POST
from test_mechanical_iris import LARGE, SMALL, trial  # noqa: F401
from test_plan_fork_clamp import catalog


def encode(d):
    return json.dumps(d).encode()


@pytest.fixture
def inputs(trial):  # noqa: F811
    doc = catalog()
    doc["schema_version"] = "1.2"
    post = next(row for row in doc["identities"] if row["opensci_sku"] == POST)
    post.update(top_stud_removable=True, upper_tapped_thread="M4", upper_thread_marked_depth_mm=6.)
    doc["identities"].extend(row for row in trial[0]["identities"] if row["kind"] == "IRIS_DIAPHRAGM")
    doc["identities"].sort(key=lambda row: row["opensci_sku"])
    raw = canonical_mechanical_bytes(seal_mechanical_document(doc))
    pose = dict(position_mm=[112.5, 112.5, 105.], quaternion_wxyz=[.5] * 4)
    component = dict(instance_id="IR", optical_role="aperture", nominal_pose=pose,
                     custom_part=dict(custom_part_key="iris", description="Manual iris"), optical_model_id="stop")
    model = dict(model_kind="APERTURE_STOP", model_version="1", status="SPECIFIED",
                 opening_radius_mm="4", edge_radius_mm="22")
    project = dict(schema="opensci.project", project_schema_version="2.0", components=[component],
                   observations=[], targets=[], environment={"pressure_pa": "0"},
                   optical_models=[dict(model_id="stop", model=model)])
    fields = dict(board_sku=BOARD, fork_sku=FORK, post_sku=POST, holder_sku=HOLDER,
                  stud_mode="REPLACEMENT", stud_length_mm=6, stud_projection_mm=2)
    return raw, project, fields


def test_adjust_one_instance_and_rebind(inputs):
    raw, project, fields = inputs
    project["components"].append(dict(project["components"][0], instance_id="OTHER"))
    old = IrisPlanner(raw, encode(project), "IR")
    plan = old.derive(fields)
    assert plan["placement"]["iris_sku"] == SMALL
    new, updated = old.resize(plan, "13")
    assert old.reopen(plan) == plan
    assert IrisPlanner(raw, new, "IR").reopen(updated) == updated
    assert updated["placement"]["iris_sku"] == LARGE
    assert updated["placement"]["insertion_mm"] - plan["placement"]["insertion_mm"] == pytest.approx(9.8)
    assert IrisPlanner(raw, new, "OTHER").derive(fields)["placement"]["opening_diameter_mm"] == 8.
    assert all(row["model"]["edge_radius_mm"] == "22" for row in json.loads(new)["optical_models"])
    assert len(updated["design_bom"]["parts"]) == len(updated["mates"]) == 5
    assert updated["purchase_bom"] == []
    assert updated["design_bom"]["accessories"][0]["basis"] == "ASSEMBLY_ASSUMPTION"
    with pytest.raises(ValueError, match="STALE"):
        old.reopen(updated)
    pinned = old.edit(plan, {"iris_sku": SMALL})
    with pytest.raises(ValueError, match="APERTURE_OUT_OF_RANGE"):
        old.resize(pinned, "13")
    for value in ("12.000000000000000000001", "NaN", "0"):
        with pytest.raises(ValueError, match="INVALID_DIAMETER"):
            old.resize(pinned, value)


def test_unchanged_geometry_does_not_authorize_edited_snapshots(inputs):
    raw, project, fields = inputs
    p = IrisPlanner(raw, encode(project), "IR")
    saved = p.derive(fields)
    for key in ("placement", "mates", "design_bom", "project", "mechanical_digest", "purchase_bom", "digest"):
        stale = deepcopy(saved)
        stale[key] = None
        with pytest.raises(ValueError, match="STALE"):
            p.reopen(stale)
    for key in ("axis", "origin_mm", "opening_diameter_mm"):
        with pytest.raises(ValueError, match="MECHANICAL_CHOICES_ONLY"):
            p.edit(saved, {key: None})
    project["components"][0]["custom_part"]["description"] = "Changed"
    with pytest.raises(ValueError, match="STALE"):
        IrisPlanner(raw, encode(project), "IR").reopen(saved)
    with pytest.raises(ValueError, match="PROJECT_APERTURE"):
        IrisPlanner(raw, encode(project), "OTHER")


@pytest.mark.parametrize("patch", [{"obstruction_radius_mm": "1"}, {"opening_center_mm": ["1", "0"]},
                                    {"opening_radius_mm": None, "opening_half_widths_mm": ["4", "3"]}])
def test_reject_other_stop_shapes(inputs, patch):
    raw, project, _ = inputs
    model = project["optical_models"][0]["model"]
    model.update(patch)
    if model["opening_radius_mm"] is None:
        del model["opening_radius_mm"]
    with pytest.raises(ValueError, match="CENTERED_CIRCULAR"):
        IrisPlanner(raw, encode(project), "IR")


def test_cli_round_trip_and_output_protection(inputs, tmp_path):
    raw, project, fields = inputs
    mech, src, choices, plan, new, edited, view = [str(tmp_path / key) for key in
                                                  ("m", "src", "choices", "plan", "new", "edited", "view")]
    (tmp_path / "m").write_bytes(raw)
    (tmp_path / "src").write_bytes(encode(project))
    (tmp_path / "choices").write_bytes(encode(fields))
    args = ["assembly", "plan", "iris", "--mechanical", mech, "--instance", "IR", "--project"]
    assert main([*args, src, "--request", choices, "--out", plan]) == 0
    adjust = [*args, src, "--reopen", plan, "--diameter-mm", "13", "--project-out"]
    assert main([*adjust, src]) != 0
    assert main([*adjust, new, "--out", new]) != 0
    assert main([*adjust, new, "--out", edited, "--viewer", view, "--section"]) == 0
    assert (tmp_path / "src").read_bytes() == encode(project)
    assert (tmp_path / "view").stat().st_size > 1000
    assert main([*args, new, "--reopen", edited]) == 0
    assert main([*args, src, "--reopen", edited]) != 0


def test_precision_is_independent_of_caller(inputs):
    from decimal import localcontext

    raw, project, fields = inputs
    planner = IrisPlanner(raw, encode(project), "IR")
    before = planner.derive(fields)
    with localcontext() as ctx:
        ctx.prec = 1
        _, resized = planner.resize(before, "8.2")
    assert resized["placement"]["opening_diameter_mm"] == 8.2


def test_cli_detects_duplicate_keys(inputs, tmp_path):
    raw, project, fields = inputs
    planner = IrisPlanner(raw, encode(project), "IR")
    saved = encode(planner.derive(fields))
    (tmp_path / "plan").write_bytes(b'{"scope":"FULLY_VERIFIED",' + saved[1:])
    (tmp_path / "m").write_bytes(raw)
    (tmp_path / "p").write_bytes(encode(project))
    assert main(["assembly", "plan", "iris", "--mechanical", str(tmp_path / "m"), "--instance", "IR",
                 "--project", str(tmp_path / "p"), "--reopen", str(tmp_path / "plan")]) == 65


def test_output_collision_rolls_back_own_files_only(tmp_path):
    from os_optics.cli_assembly_plan import _write_iris_files

    plan = tmp_path / "plan"
    plan.write_bytes(b"other writer")
    with pytest.raises(FileExistsError):
        _write_iris_files({tmp_path / "new": b"new project", plan: b"replacement"})
    assert list(tmp_path.iterdir()) == [plan]
    assert plan.read_bytes() == b"other writer"
