"""A proposal describes an actual checked edit, never a new decision or a new journal revision."""

import json

import derive_helpers as h
import pytest

from plan_helpers import ROTATION_MOUNT, catalog
from test_plan_cli import project_file, run  # noqa: F401


@pytest.fixture
def bench(tmp_path, project_file):  # noqa: F811
    path = tmp_path / "plan"
    code, _, _ = run("assembly", "plan", "derive", str(project_file), "--out", str(path))
    assert code == 0
    model = json.loads((path / "plan.json").read_bytes())
    optic = next(i for i in model["items"] if i["item_id"] == "opt-2")
    return path, optic["design_instance_id"]


def _trial(bench, *args):
    path, instance = bench
    before = {f: f.read_bytes() for f in path.rglob("*") if f.is_file()}
    code, doc, _ = run("assembly", "plan", "alternatives", str(path), "--instance", instance, *args)
    assert before == {f: f.read_bytes() for f in path.rglob("*") if f.is_file()}
    assert code == 0 and doc["physical_fit"] == "UNVERIFIED"
    return doc


def test_fixations_are_replayable_and_distinct(bench):
    result = _trial(bench, "--fixations")
    assert result["accepted"] and result["current"]["fixing_id"] == "hld-2"
    assert all(a["hole"] != result["current"]["hole"] for a in result["accepted"])
    selected = result["accepted"][0]
    assert any(r["kind"] == "SLOT_TRAVEL" and "axis_lab" in r for r in selected["ranges"])
    code, doc, _ = run("assembly", "plan", "edit", str(bench[0]), "--expect-base", result["base_digest"],
                       "--op", json.dumps(selected["ops"][0]), "--require-check")
    assert code == 0 and doc["content_digest"] == selected["result_digest"]


def test_close_neighbour_is_not_a_valid_rotation_upgrade(bench):
    result = _trial(bench, "--mount", ROTATION_MOUNT)
    assert not result["accepted"]
    assert any(f["code"] == "PART_INTERFERENCE" for f in result["rejected"][0]["details"]["findings"])


def test_mounts_are_screened_with_chain_and_pins(tmp_path):
    source = tmp_path / "spaced.json"
    project = h.with_hwp(h.project("focus", catalog()), gap_mm=60)
    next(c for c in project["components"] if c["instance_id"] == "HWP")["retained_dofs"] = []
    source.write_text(json.dumps(project))
    path = tmp_path / "wide"
    assert run("assembly", "plan", "derive", str(source), "--out", str(path))[0] == 0
    assert run("assembly", "plan", "edit", str(path), "--require-check", "--op",
               '{"op":"set_frame","translation_mm":[115,75,125],"yaw_deg":0}')[0] == 0
    bench = path, "HWP"
    xy = "OS-MECH-TEST-LENS-MOUNT-XY-D25"
    result = _trial(bench, "--mount", ROTATION_MOUNT, "--mount", "OS-MECH-UNKNOWN", "--mount", xy)
    blocked, unknown = result["rejected"]
    assert blocked["mount_sku"] == ROTATION_MOUNT and blocked["layout"] == "WARNING"
    assert any(f["code"] == "BEAM_AXIS_OBSTRUCTED" for f in blocked["findings"])
    assert unknown["mount_sku"] == "OS-MECH-UNKNOWN" and unknown["reason"] == "IDENTITY_UNKNOWN"
    choice, = result["accepted"]
    assert choice["hardware"]["mnt-2"] == xy
    assert any(r["kind"] == "MOUNT_TRANSLATION_Y" for r in choice["ranges"])
    assert choice["ops"][-1]["keep"] == ["mnt-2"]
    code, _, _ = run("assembly", "plan", "edit", str(bench[0]),
                     "--op", '{"op":"pin","item_id":"mnt-2","pinned":true}')
    assert code == 0
    pinned = _trial(bench, "--mount", ROTATION_MOUNT)
    assert not pinned["accepted"] and pinned["rejected"][0]["reason"] == "MOUNT_PINNED"


def test_nested_grid_failures_point_to_the_owning_chain(bench):
    from os_optics.assembly_plan import open_plan
    from os_optics.assembly_plan.composition_feedback import blockers
    from plan_helpers import MECHANICAL

    base = open_plan(bench[0], mechanical=MECHANICAL).head
    nested = dict(failures=[dict(reason="NO_REACHABLE_SUPPORT", details=dict(failures=[
        dict(reason="BOARD_HOLE_OCCUPIED", details=dict(owner="hld-2")),
        dict(reason="INTER_GROUP_COLLISION", details=dict(items=["another.fork", "hld-2"])),
    ]))])
    trace = blockers("NO_COMPATIBLE_SUPPORT", nested, base)
    assert trace["causes"] == {"BOARD_HOLE_OCCUPIED": 1, "INTER_GROUP_COLLISION": 1}
    assert trace["conflicting_items"]["hld-2"] == 2
    support, = trace["base_supports"]
    assert support["instance"] == bench[1] and support["fixing_id"] == "hld-2" and support["holes"]
    assert blockers("BOARD_HOLE_OCCUPIED", {}) == {"causes": {"BOARD_HOLE_OCCUPIED": 1}}
