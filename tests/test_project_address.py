"""Addressing any Project value by stable id (``os_optics.local.project_address``): ``read_value``, the operation
``set_value``, ``json_api.read_project_value`` and ``os-optics project get``.

The model kinds are taken from the Project contract (``ProjectSimulationModelV1``): every kind of the union is read and
written through the same grammar, with an example Project per kind from the native component library (every class of
``test_native_library.ALL_CLASSES``) and the hand-written designs of the kinds no native class builds.
"""

from __future__ import annotations

import copy
import json
import typing
from decimal import Decimal, InvalidOperation

import pytest
from pydantic import BaseModel

from os_optics._vendor.shared_contracts.optical_design import ProjectDocumentV2, ProjectSimulationModelV1
from os_optics.local import (AddressError, AddressErrorCode, example_project_of_kind, json_api, load_project, read_value, resolve_value,
                             update_project)
from os_optics.local.errors import LocalRunError
from os_optics.local.project_address import INDEX_ADDRESSED_LISTS, LIST_ID_KEYS, list_id_key, parse_address, set_value
from os_optics.local.project_ops import OP_ERROR_CODES, PROJECT_OPS, ProjectOpError, ProjectUpdateError, apply_project_ops

from test_facet_solid_project import _corner_cube_design
from test_native_library import ALL_CLASSES, empty_project
from test_nonlinear_crystal_project import _design as _nonlinear_design

MODEL_KINDS = frozenset(typing.get_args(member.model_fields["model_kind"].annotation)[0]
                        for member in typing.get_args(typing.get_args(ProjectSimulationModelV1)[0]))
#: Project models no native class builds, by kind: a design of the Project-path tests.
HAND_WRITTEN = {"FACET_SOLID": _corner_cube_design, "NONLINEAR_CRYSTAL": _nonlinear_design}


_NATIVE: dict[str, dict] = {}


def _native_project(class_id: str) -> dict:
    """The Project of ``empty_project()`` with native class ``class_id`` built into it as component ``X``."""

    if class_id not in _NATIVE:
        reply = json_api.build_native_model(class_id, ALL_CLASSES[class_id], {"into": empty_project(), "instance_id": "X",
                                                                              "position_mm": [0, 0, 0]})
        assert reply["ok"], reply
        _NATIVE[class_id] = reply["project"]
    return _NATIVE[class_id]


def _examples() -> dict[str, dict]:
    """One Project per model kind of the union: the first native class whose Project declares it, else a hand-written
    design."""

    examples: dict[str, dict] = {}
    for class_id in sorted(ALL_CLASSES):
        project = _native_project(class_id)
        for model in project.get("optical_models") or []:
            examples.setdefault(model["model"]["model_kind"], project)
    for kind, build in HAND_WRITTEN.items():
        examples.setdefault(kind, build())
    return examples


@pytest.fixture(scope="module")
def examples() -> dict[str, dict]:
    return _examples()


def _leaves(node, prefix: tuple[str, ...], name: str | None = None):
    """Every ``(address segments, value)`` of a JSON value, list items named as the grammar names them."""

    if isinstance(node, dict):
        for key, value in node.items():
            yield from _leaves(value, (*prefix, key), key)
    elif isinstance(node, list) and node:
        key = list_id_key(name, node)
        for position, item in enumerate(node):
            yield from _leaves(item, (*prefix, item[key] if key else str(position)), None)
    else:
        yield prefix, node


def _changed(value):
    """Another value of the same type (``None``: no generic change)."""

    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value + 1
    if isinstance(value, float):
        return value * 1.01 + 0.01
    if isinstance(value, str):
        try:
            number = Decimal(value)
        except InvalidOperation:
            return None
        return str(number * Decimal("1.01") + Decimal("0.001")) if number.is_finite() else None
    return None


def _same(a, b) -> bool:
    try:
        return a == b or Decimal(str(a)) == Decimal(str(b))
    except InvalidOperation:
        return False


def _valid(document: dict) -> ProjectDocumentV2 | None:
    try:
        return load_project(document)
    except LocalRunError:
        return None


# ------------------------------------------------------------------------------------------------ grammar


@pytest.mark.parametrize("address", ["", "/", "a//b", "a/", 3, None, "x" * 5000])
def test_an_address_that_is_not_a_path_is_refused(address):
    with pytest.raises(AddressError) as raised:
        parse_address(address)
    assert raised.value.code is AddressErrorCode.ADDRESS_INVALID


def test_a_leading_slash_is_the_same_address():
    project = example_project_of_kind("beam_expander")
    assert read_value(project, "/components/L1/nominal_pose") == read_value(project, "components/L1/nominal_pose")
    assert parse_address("/a/b") == ("a", "b")


def test_every_id_keyed_list_of_the_contract_is_named_and_each_named_list_carries_its_id():
    """A list of objects whose items carry one of the addressing id fields is addressed by it (``LIST_ID_KEYS``) or
    declared index-addressed; every list ``LIST_ID_KEYS`` names holds that field. Walked from the Project contract, so a
    model kind added to the union is checked here too."""

    ids = set(LIST_ID_KEYS.values())
    seen: set[type] = set()
    lists: dict[str, set[str]] = {}

    def models(annotation) -> list[type]:
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            return [annotation]
        return [m for arg in typing.get_args(annotation) for m in models(arg)]

    def sequence(annotation) -> bool:
        if typing.get_origin(annotation) in (tuple, list):
            return True
        return any(sequence(arg) for arg in typing.get_args(annotation))

    def walk(model: type) -> None:
        if model in seen:
            return
        seen.add(model)
        for name, info in model.model_fields.items():
            items = models(info.annotation)
            if items and sequence(info.annotation):
                fields = set.intersection(*(set(item.model_fields) for item in items))
                lists.setdefault(name, set()).update(fields)
                lists[name] &= fields
            for item in items:
                walk(item)

    walk(ProjectDocumentV2)
    for name, fields in sorted(lists.items()):
        if name in LIST_ID_KEYS:
            assert LIST_ID_KEYS[name] in fields, (name, fields)
        elif fields & ids:
            assert name in INDEX_ADDRESSED_LISTS, f"list {name!r} carries {sorted(fields & ids)}: name it in LIST_ID_KEYS or INDEX_ADDRESSED_LISTS"
    assert {"components", "surfaces", "members", "configurations", "component_poses"} <= set(lists) & set(LIST_ID_KEYS)


# ------------------------------------------------------------------------------------------------ every model kind


def test_every_model_kind_of_the_union_has_an_example(examples):
    assert set(examples) == MODEL_KINDS, f"no example Project for {sorted(MODEL_KINDS - set(examples))}: add a native class or HAND_WRITTEN"


@pytest.mark.parametrize("kind", sorted(MODEL_KINDS))
def test_every_value_of_every_model_kind_reads_and_sets_by_stable_id(kind, examples):
    project = load_project(examples[kind])
    document = project.payload()
    entry = next(m for m in document["optical_models"] if m["model"]["model_kind"] == kind)
    model_id = entry["model_id"]
    users = [c["instance_id"] for c in document["components"] if c.get("optical_model_id") == model_id]
    leaves = list(_leaves(entry["model"], ("optical_models", model_id, "model"), "model"))
    assert leaves
    accepted = refused = 0
    for segments, value in leaves:
        address = "/".join(segments)
        assert read_value(document, address) == value, address
        resolved = resolve_value(document, address)
        assert (resolved.source, resolved.writable, resolved.write_address) == ("PROJECT", True, address)
        # the same value set again changes nothing (bytes and hash)
        assert apply_project_ops(document, [{"op": "set_value", "address": address, "value": value}]) == document
        for user in users:  # the component's view of its declared model: the same value, read-only
            through = "/".join(("components", user, "model", *segments[3:]))
            seen = resolve_value(document, through)
            assert (seen.value, seen.source, seen.write_address, seen.optical_model_id) == (value, "DECLARED_MODEL", address, model_id)
            with pytest.raises(ProjectOpError) as raised:
                apply_project_ops(document, [{"op": "set_value", "address": through, "value": value}])
            assert raised.value.code == "ADDRESS_READ_ONLY" and raised.value.problems[0]["candidates"] == [address]
        new = _changed(value)
        if new is None:
            continue
        edited = apply_project_ops(document, [{"op": "set_value", "address": address, "value": new}])
        checked = _valid(edited)
        if checked is None:
            refused += 1
            continue
        accepted += 1
        assert _same(read_value(checked, address), new), address
        assert checked.content_hash() != project.content_hash()
    assert accepted, f"no value of the {kind} model could be changed"
    # through update_project: validated as a whole, atomic
    segments, value = next((s, v) for s, v in leaves if _changed(v) is not None)
    address = "/".join(segments)
    update = update_project(document, [{"op": "set_value", "address": address, "value": value}])
    assert not update.changed and update.project_hash == project.content_hash()
    with pytest.raises(ProjectUpdateError) as rejected:
        update_project(document, [{"op": "set_value", "address": address, "value": {"not": "a model value"}}])
    assert rejected.value.code == "PROJECT_REJECTED"


def test_lists_with_ids_are_addressed_by_id_never_by_position(examples):
    sequence = load_project(examples["SURFACE_SEQUENCE"]).payload()
    model = next(m for m in sequence["optical_models"] if m["model"]["model_kind"] == "SURFACE_SEQUENCE")
    second = model["model"]["surfaces"][1]
    address = f"optical_models/{model['model_id']}/model/surfaces/{second['surface_id']}"
    assert read_value(sequence, address) == second
    with pytest.raises(AddressError) as raised:
        read_value(sequence, f"optical_models/{model['model_id']}/model/surfaces/1")
    assert raised.value.code is AddressErrorCode.ADDRESS_NOT_FOUND
    assert raised.value.candidates == [s["surface_id"] for s in model["model"]["surfaces"]]
    compound = load_project(examples["COMPOUND"]).payload()
    unit = next(m for m in compound["optical_models"] if m["model"]["model_kind"] == "COMPOUND")
    member = unit["model"]["members"][-1]
    assert read_value(compound, f"optical_models/{unit['model_id']}/model/members/{member['member_id']}/model_id") == member["model_id"]
    # an inserted surface leaves every address of the others as it was
    before = read_value(sequence, address)
    surfaces = model["model"]["surfaces"]
    shuffled = apply_project_ops(sequence, [{"op": "set_value", "address": f"optical_models/{model['model_id']}/model/surfaces",
                                             "value": [surfaces[-1], *surfaces[:-1]]}])
    assert read_value(shuffled, address) == before


# ------------------------------------------------------------------------------------------------ Project items


def test_components_observations_and_targets_round_trip_through_update_project():
    project = example_project_of_kind("beam_expander")
    document = project.payload()
    target = document["targets"][0]
    bound = "maximum" if "maximum" in target else "minimum" if "minimum" in target else "target_value"
    ops = [{"op": "set_value", "address": "components/L2/nominal_pose/position_mm/0", "value": 61.5},
           {"op": "set_value", "address": "observations/output/pose/position_mm", "value": [300.0, 0.0, 0.0]},
           {"op": "set_value", "address": f"targets/{target['target_id']}/{bound}", "value": 7.25}]
    update = update_project(project, ops, expected_project_hash=project.content_hash())
    assert update.changed and update.check_ok, update.check_problems
    edited = update.project
    assert read_value(edited, "components/L2/nominal_pose/position_mm/0") == 61.5
    assert read_value(edited, "observations/output/pose/position_mm") == [300.0, 0.0, 0.0]
    assert _same(read_value(edited, f"targets/{target['target_id']}/{bound}"), 7.25)
    assert {(a["kind"], a["id"]) for a in update.affected} == {("COMPONENT", "L2"), ("OBSERVATION", "output"), ("TARGET", target["target_id"])}
    # applied again: nothing changes (absolute)
    again = update_project(edited, ops)
    assert not again.changed and again.project_hash == update.project_hash


def test_a_field_is_added_and_removed_and_a_list_item_is_never_removed():
    document = example_project_of_kind("beam_expander").payload()
    added = apply_project_ops(document, [{"op": "set_value", "address": "components/L1/retained_dofs",
                                          "value": [{"axis": "Tz", "control": "MANUAL"}]}])
    assert read_value(added, "components/L1/retained_dofs/Tz/control") == "MANUAL"
    removed = apply_project_ops(document, [{"op": "set_value", "address": "targets/expanded_waist/source_id", "value": None}])
    assert "source_id" not in removed["targets"][0]
    with pytest.raises(ProjectOpError) as raised:
        apply_project_ops(document, [{"op": "set_value", "address": "components/L1", "value": None}])
    assert raised.value.code == "ADDRESS_INVALID"
    with pytest.raises(ProjectOpError) as raised:
        apply_project_ops(document, [{"op": "set_value", "address": "components/L1/nominal_pose/position_mm/1", "value": None}])
    assert raised.value.code == "ADDRESS_INVALID"


def test_configurations_round_trip():
    from pathlib import Path

    document = json.loads((Path(__file__).resolve().parent / "fixtures" / "configurations" / "zoom_35_70_105.json").read_text(encoding="utf-8"))
    project = load_project(document)
    document = project.payload()
    configuration = document["configurations"][1]
    pose = configuration["component_poses"][0]
    address = f"configurations/{configuration['configuration_id']}/component_poses/{pose['instance_id']}/nominal_pose/position_mm/0"
    assert read_value(document, address) == pose["nominal_pose"]["position_mm"][0]
    update = update_project(document, [{"op": "set_value", "address": address, "value": pose["nominal_pose"]["position_mm"][0] + 1.0}])
    assert update.changed
    assert read_value(update.project, address) == pose["nominal_pose"]["position_mm"][0] + 1.0
    assert update.project["configurations"][0] == document["configurations"][0]
    label = f"configurations/{configuration['configuration_id']}/label"
    assert read_value(update_project(document, [{"op": "set_value", "address": label, "value": "renamed"}]).project, label) == "renamed"


# ------------------------------------------------------------------------------------------------ refusals


def test_unknown_ids_and_segments_are_refused_naming_the_candidates():
    project = example_project_of_kind("beam_expander")
    document = project.payload()
    cases = {
        "components/L9/nominal_pose": ("ADDRESS_NOT_FOUND", ["SRC", "L1", "L2"]),
        "observations/nowhere": ("ADDRESS_NOT_FOUND", [o["observation_id"] for o in document["observations"]]),
        "targets/none/maximum": ("ADDRESS_NOT_FOUND", [t["target_id"] for t in document["targets"]]),
        "components/L1/nominal_pos": ("ADDRESS_NOT_FOUND", sorted([*document["components"][1], "model"])),
        "components/L1/nominal_pose/position_mm/3": ("ADDRESS_NOT_FOUND", ["0..2"]),
        "components/L1/nominal_pose/position_mm/01": ("ADDRESS_NOT_FOUND", ["0..2"]),
        "components/L1/nominal_pose/position_mm/0/x": ("ADDRESS_NOT_FOUND", []),
        "configurations/wide": ("ADDRESS_NOT_FOUND", sorted(document)),
        "components/SRC/model/x": ("ADDRESS_NOT_FOUND", sorted(document["components"][0])),
    }
    for address, (code, candidates) in cases.items():
        with pytest.raises(AddressError) as raised:
            read_value(project, address)
        assert (raised.value.code.value, raised.value.candidates) == (code, candidates), address
        for candidate in candidates[:3]:
            assert candidate in raised.value.message
        reply = json_api.read_project_value(document, address)
        assert reply["ok"] is False and reply["error"]["code"] == code and reply["error"]["candidates"] == candidates
        with pytest.raises(ProjectUpdateError) as refused:
            update_project(document, [{"op": "set_value", "address": address, "value": 1}])
        error = refused.value.as_dict()
        if address == "components/L1/nominal_pos":
            # a write adds an absent field to an object: the contract then refuses the edited document as a whole
            assert error["code"] == "PROJECT_REJECTED" and error["problems"][0]["code"] == "PROJECT_INVALID"
        elif address == "components/SRC/model/x":
            assert error["op_code"] == "ADDRESS_READ_ONLY"
        else:
            assert (error["code"], error["op_code"], error["op_index"]) == ("PROJECT_OP_INVALID", code, 0)
            assert error["problems"][0]["candidates"] == candidates


def test_a_set_value_without_a_json_value_is_a_bad_argument():
    document = example_project_of_kind("beam_expander").payload()
    for op in ({"op": "set_value", "address": "components/L1/nominal_pose"}, {"op": "set_value", "address": "x", "value": float("nan")},
               {"op": "set_value", "address": "x", "value": {1, 2}}):
        with pytest.raises(ProjectOpError) as raised:
            apply_project_ops(document, [op])
        assert raised.value.code == "BAD_ARGUMENT"
    with pytest.raises(ProjectOpError) as raised:
        apply_project_ops(document, [{"op": "set_value", "value": 1}])
    assert raised.value.code == "ADDRESS_INVALID"


def test_the_operation_is_listed_with_its_codes():
    assert "set_value" in PROJECT_OPS and set(PROJECT_OPS["set_value"]["fields"]) == {"address", "value"}
    assert {code.value for code in AddressErrorCode} <= set(OP_ERROR_CODES)
    caps = json_api.capabilities()["project_ops"]
    assert "set_value" in caps["ops"] and caps["read"] == "read_project_value(document, address, model_kind=None)"


def test_set_value_never_changes_its_input():
    document = example_project_of_kind("beam_expander").payload()
    before = copy.deepcopy(document)
    out = set_value(document, "components/L1/nominal_pose/position_mm/0", 1.5)
    assert document == before and out["components"][1]["nominal_pose"]["position_mm"][0] == 1.5


# ------------------------------------------------------------------------------------------------ catalog components


def test_a_catalog_components_model_reads_like_its_declared_copy_and_is_read_only():
    project = example_project_of_kind("beam_expander")
    document = project.payload()
    sku = document["components"][1]["product"]["optical_sku"]
    resolved = resolve_value(project, "components/L1/model")
    assert (resolved.source, resolved.writable, resolved.write_address, resolved.optical_sku) == ("CATALOG_MODEL", False, None, sku)
    assert resolved.catalog_version == project.components[1].product.catalog_version
    copied = json_api.catalog_model(sku, model_id="L1-copy")
    assert copied["ok"], copied
    assert resolved.value == copied["optical_model"]["model"]
    surface = resolved.value["surfaces"][0]["surface_id"]
    address = f"components/L1/model/surfaces/{surface}/radius_mm"
    for op_doc in (document, project):
        with pytest.raises(ProjectUpdateError) as refused:
            update_project(op_doc, [{"op": "set_value", "address": address, "value": "30"}])
        error = refused.value.as_dict()
        assert error["op_code"] == "ADDRESS_READ_ONLY" and "model-from-catalog" in error["message"] and sku in error["message"]
    # copied into the Project, the component's address reads the same value, now from the declared model, and edits there
    ops = [{"op": "add_optical_model", "optical_model": copied["optical_model"], "model_materials": copied["model_materials"],
            "model_coatings": copied["model_coatings"]},
           {"op": "set_component_model", "instance_id": "L1", "optical_model_id": "L1-copy"}]
    declared = update_project(document, ops).project
    now = resolve_value(declared, address)
    assert (now.value, now.source, now.write_address) == (read_value(project, address), "DECLARED_MODEL",
                                                          f"optical_models/L1-copy/model/surfaces/{surface}/radius_mm")
    edited = update_project(declared, [{"op": "set_value", "address": now.write_address, "value": "30"}]).project
    assert read_value(edited, address) == "30"


def test_the_catalog_model_of_a_component_needs_the_catalog_it_pins(empty_catalog_store):
    from catalog_store_helpers import FIXTURE_CATALOG

    document = example_project_of_kind("beam_expander", catalog=FIXTURE_CATALOG).payload()
    reply = json_api.read_project_value(document, "components/L1/model/surfaces")
    assert reply["ok"] is False and reply["error"]["code"] == "LOCAL_RUN_ERROR"
    assert reply["error"]["problems"][0]["code"] == "CATALOG_NOT_AVAILABLE"
    # with the release given, and everything else of the Project without one
    given = json_api.read_project_value(document, "components/L1/model/surfaces", catalog=FIXTURE_CATALOG)
    assert given["ok"] and given["source"] == "CATALOG_MODEL"
    assert json_api.read_project_value(document, "components/L1/product")["ok"]


# ------------------------------------------------------------------------------------------------ JSON API and CLI


def test_the_json_api_reads_with_the_hash_and_through_call_method():
    project = example_project_of_kind("beam_expander")
    reply = json_api.read_project_value(project.payload(), "components/L2/nominal_pose/position_mm")
    assert reply == {"ok": True, "address": "components/L2/nominal_pose/position_mm", "value": project.payload()["components"][2]["nominal_pose"]["position_mm"],
                     "source": "PROJECT", "writable": True, "write_address": "components/L2/nominal_pose/position_mm",
                     "project_hash": project.content_hash()}
    called, files = json_api.call_method("read_project_value", {"document": project.payload(), "address": "/components/L2/optical_role"})
    assert called["ok"] and called["value"] == "lens" and called["address"] == "components/L2/optical_role" and files is None
    # a document that is not a valid Project is read as given (no hash)
    broken = {**project.payload(), "components": [{"instance_id": "X", "unknown": 1}]}
    assert json_api.read_project_value(broken, "components/X/unknown") == {
        "ok": True, "address": "components/X/unknown", "value": 1, "source": "PROJECT", "writable": True,
        "write_address": "components/X/unknown", "project_hash": None}
    assert json_api.read_project_value([], "a")["error"]["code"] == "LOCAL_RUN_ERROR"


def test_project_get_prints_the_value_and_refuses_with_the_candidates(tmp_path, capsys):
    from os_optics.cli import main

    project = example_project_of_kind("beam_expander")
    path = tmp_path / "project.json"
    path.write_text(json.dumps(project.payload()), encoding="utf-8")
    assert main(["project", "get", str(path), "components/L1/nominal_pose/position_mm/0"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["status"] == "OK" and printed["value"] == project.payload()["components"][1]["nominal_pose"]["position_mm"][0]
    assert printed["project_hash"] == project.content_hash()
    assert main(["project", "get", str(path), "components/L7"]) == 65
    printed = json.loads(capsys.readouterr().out)
    assert printed["status"] == "ERROR" and printed["error"]["code"] == "ADDRESS_NOT_FOUND" and printed["error"]["candidates"] == ["SRC", "L1", "L2"]
    assert main(["project", "get", str(tmp_path / "absent.json"), "components"]) == 64
    capsys.readouterr()
    ops = tmp_path / "ops.json"
    ops.write_text(json.dumps([{"op": "set_value", "address": "components/L2/nominal_pose/position_mm/0", "value": 70.0}]), encoding="utf-8")
    assert main(["project", "update", str(path), "--ops", str(ops), "-o", str(path)]) == 0
    capsys.readouterr()
    assert main(["project", "get", str(path), "components/L2/nominal_pose/position_mm/0"]) == 0
    assert json.loads(capsys.readouterr().out)["value"] == 70.0
