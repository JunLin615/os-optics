"""Offline collision binding, native placement and replay on invented hardware."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import derive_helpers as h
import pytest
from plan_helpers import MECHANICAL, catalog
from test_plan_cli import run

from os_optics import assembly_plan as ap
from os_optics.assembly_plan.collision import load_collision
from os_optics.assembly_plan.contract import AssemblyPlanError
from os_optics.assembly_plan.mechanical import MechanicalSources

SOURCE = Path(MECHANICAL[0]).read_bytes()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def box(name, lo, hi):
    return dict(id=name, kind="box", min_mm=lo, max_mm=hi)


def cylinder(radius, height):
    return dict(id="tube", kind="cylinder", center_mm=[0, 0, height / 2], radius_mm=radius, height_mm=height)


def example():
    profiles = {}
    for m in json.loads(SOURCE)["identities"]:
        role = m["kind"]
        if role == "MOUNT":
            bodies = [box("frame", m["envelope"]["min_mm"], m["envelope"]["max_mm"])]
        elif role == "POST":
            bodies = [cylinder(m["diameter_mm"] / 2, m["length_mm"])]
        elif role == "POST_HOLDER":
            arm = m["base"]["body"]
            bodies = [cylinder(m["tube_diameter_mm"] / 2, m["height_mm"]), box("arm", arm["min_mm"], arm["max_mm"])]
        else:
            assert role == "BREADBOARD"
            bodies = [box("table", [0, 0, 0], [m["size_x_mm"], m["size_y_mm"], m["thickness_mm"]])]
        profiles[m["opensci_sku"]] = dict(role=role, mode="solid", source_sha256="a" * 64, quality="derived",
                                          bodies=bodies, bounds_mm=[-500] * 3 + [500] * 3)
    return dict(schema="assembly.collision/1", mechanical_sha256=sha(SOURCE), source_digest="b" * 64, profiles=profiles)


def encode(document):
    return json.dumps(document, sort_keys=True).encode()


def derive(tmp_path, data):
    cat = catalog()
    return ap.derive_plan(h.project("focus", cat), out_dir=tmp_path / "plan", mechanical=MECHANICAL, catalog=cat,
                          collision=data, collision_sha256=sha(data))


def test_replay_edit_and_inherit(tmp_path):
    raw = encode(example())
    result = derive(tmp_path, raw)
    plan = ap.open_plan(result.plan_dir, catalog=catalog(), mechanical=MECHANICAL)
    assert plan.head.derive_options.collision_sha256 == sha(raw)
    assert plan.check().status == result.revision.status
    assert plan.head.status.state.value.startswith("READY")
    holder = next(i for i in plan.head.items if i.role.value == "POST_HOLDER")
    assert holder.item_id in plan.head.status.evidence.preview_assumption_items
    assert len(plan.context().kcatalog.member(holder.identity.opensci_sku).collision.bodies) == 2
    plan.edit([dict(op="pin", item_id=holder.item_id, pinned=True)], require_check=True)
    again = ap.derive_plan(plan.project(), from_plan=plan.path, catalog=catalog(), mechanical=MECHANICAL)
    assert again.revision.item(holder.item_id).pinned
    assert again.revision.derive_options.collision_sha256 == sha(raw)
    doc = example()
    doc["profiles"][holder.identity.opensci_sku].update(mode="screen")
    changed = encode(doc)
    with pytest.raises(AssemblyPlanError, match="unverified pinned"):
        ap.derive_plan(plan.project(), from_plan=plan.path, catalog=catalog(), mechanical=MECHANICAL,
                       collision=changed, collision_sha256=sha(changed))
    assert plan.head == again.revision
    file = plan.path / "collision" / f"{sha(raw)}.json"
    assert file.read_bytes() == raw
    file.write_bytes(raw + b" ")
    with pytest.raises(AssemblyPlanError) as exc:
        ap.open_plan(plan.path)
    assert exc.value.code.value == "PLAN_DIR_INCONSISTENT"
    file.unlink()
    with pytest.raises(AssemblyPlanError):
        plan.check()


def test_geometry_changes_selection_and_screened_models_are_excluded(tmp_path):
    result = derive(tmp_path / "reference", encode(example()))
    selected = next(i.identity.opensci_sku for i in result.revision.items if i.role.value == "POST_HOLDER")
    doc = example()
    doc["profiles"][selected].update(mode="unverified", quality="preview", bodies=[])
    alternate = derive(tmp_path / "alternate", encode(doc))
    assert selected not in {i.identity.opensci_sku for i in alternate.revision.items}
    context = ap.open_plan(alternate.plan_dir, catalog=catalog(), mechanical=MECHANICAL).context()
    assert context.kcatalog.member(selected) is None
    for row in doc["profiles"].values():
        if row["role"] == "MOUNT":
            row["bodies"].append(box("overhang", [-490, -490, 0], [490, 490, 10]))
    blocked = derive(tmp_path / "blocked", encode(doc))
    assert blocked.revision.status.state.value == "HAS_ERRORS"


@pytest.mark.parametrize("change", ["pin", "schema", "binding", "missing", "extra", "role", "mode", "duplicate",
                                     "shape", "preview", "radius", "bounds", "nan", "type", "keys", "oversize"])
def test_invalid_evidence_is_never_downgraded(change):
    doc = example()
    rows = doc["profiles"]
    row = next(r for r in rows.values() if r["role"] == "POST")
    body = row["bodies"][0]
    if change == "schema":
        doc["schema"] = "assembly.collision/2"
    elif change == "binding":
        doc["mechanical_sha256"] = "0" * 64
    elif change == "missing":
        rows.popitem()
    elif change == "extra":
        rows["extra"] = row
    elif change == "role":
        row["role"] = "MOUNT"
    elif change == "mode":
        row["mode"] = "unverified"
    elif change == "duplicate":
        row["bodies"].append(body)
    elif change == "shape":
        body["kind"] = "cone"
    elif change == "preview":
        row["quality"] = "preview"
    elif change == "radius":
        body["radius_mm"] = -3
    elif change == "bounds":
        body["center_mm"][0] = 600
    elif change == "nan":
        body["height_mm"] = float("nan")
    elif change == "type":
        body["height_mm"] = True
    elif change == "oversize":
        row["bodies"] = [dict(body, id=f"b{i}") for i in range(65)]
    data = encode(doc)
    if change == "keys":
        data = b'{"schema":"assembly.collision/1",' + data[1:]
    with pytest.raises(AssemblyPlanError) as exc:
        load_collision(data, "0" * 64 if change == "pin" else sha(data), MechanicalSources.of(SOURCE))
    assert exc.value.code.value == "MECHANICAL_CATALOG_INVALID"


def test_cli_requires_both_arguments_and_keeps_legacy_output(tmp_path):
    project = tmp_path / "project.json"
    project.write_text(json.dumps(h.project("focus", catalog()).payload()))
    raw = encode(example())
    file = tmp_path / "collision.json"
    file.write_bytes(raw)
    path = tmp_path / "plan"
    args = ["assembly", "plan", "derive", str(project), "--out", str(path)]
    for extra in (["--collision", str(file)], ["--collision-sha256", sha(raw)],
                  ["--collision", str(file), "--collision-sha256", "a" * 64]):
        assert run(*args, *extra)[0] == 65
        assert not path.exists()
    code, bound, err = run(*args, "--collision", str(file), "--collision-sha256", sha(raw))
    assert code == 0 and bound["collision_sha256"] == sha(raw), err
    file.unlink()
    assert run("assembly", "plan", "check", str(path))[1]["collision_sha256"] == sha(raw)
    assert run("assembly", "plan", "derive", str(project), "--from", str(path))[1]["collision_sha256"] == sha(raw)
    code, nominal, err = run(*args[:-1], str(tmp_path / "old"), "--json")
    assert code == 0 and "collision_sha256" not in nominal["derive_options"], err
    assert bound["plan_id"] != nominal["plan_id"]


def test_no_verified_mount_is_incomplete_even_after_anchor_fallback(tmp_path):
    doc = example()
    for row in doc["profiles"].values():
        if row["role"] == "MOUNT":
            row.update(mode="unverified", quality="preview", bodies=[])
    result = derive(tmp_path, encode(doc))
    assert result.revision.status.state.value == "INCOMPLETE"
    assert any(f.code.value == "LAYOUT_NOT_EVALUATED" and f.details["reason"] == "COLLISION_GEOMETRY_UNVERIFIED"
               for f in result.revision.findings)
    assert ap.open_plan(result.plan_dir, catalog=catalog(), mechanical=MECHANICAL).check().status == result.revision.status


def test_derive_recovery_commands_preserve_evidence(tmp_path):
    from types import SimpleNamespace

    from os_optics.cli_plan_recovery import CommandInputs, recovery_argvs, run_directory_argvs

    raw = encode(example())
    result = derive(tmp_path, raw)
    pin = sha(raw)
    commands = recovery_argvs(result.plan_dir, head=result.revision, project=None, inputs=CommandInputs(),
                              mountable=[{"item_id": "opt-1", "ops": []}]).argvs
    first = commands[0]
    pos = first.index("--collision")
    assert Path(first[pos + 1]) == result.plan_dir / "collision" / f"{pin}.json"
    assert first[pos + 2:pos + 4] == ["--collision-sha256", pin]
    assert all("--collision" not in cmd for cmd in commands[1:])
    refusal = SimpleNamespace(details={"run_configurations": ["config-a"]})
    retry, = run_directory_argvs(refusal, "runs", "derive", inputs=CommandInputs(),
                                 collision="new file.json", collision_sha256=pin).argvs
    assert retry[-4:] == ["--collision", Path("new file.json").absolute().as_posix(), "--collision-sha256", pin]
