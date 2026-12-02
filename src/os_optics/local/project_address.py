"""Address any value of a Project by stable id: ``read_value`` and the Project operation ``set_value``.

An address is a ``/``-separated path into the Project document (a leading ``/`` is allowed). An object segment is a
field name; a list segment is the stable id of the item, never its position, for every list whose items carry an id
(``LIST_ID_KEYS``: the list's field name and the id field its items carry). Only a list whose items have no id (a
pose's ``position_mm``, a table's rows, a polynomial's terms) is addressed by a zero-based integer index::

    components/L1/nominal_pose/position_mm/0
    components/SLM/modulator_pattern
    optical_models/objective/model/surfaces/S2/radius_mm
    optical_models/telescope/model/members/L2/pose/position_mm/2
    observations/focal_plane/aperture
    targets/spot/maximum
    configurations/tele/component_poses/L2/nominal_pose/position_mm/2

The grammar knows no model kind: every model kind, and every field a kind adds, is addressed the same way (a
modulator's ``pixel_count/0``, ``pitch_mm/1``, ``phase_responses/0/stroke_rad``, ``on_tilt_deg``).

``components/<instance_id>/model/...`` addresses the optical model a component is simulated with: the declared model
it names (``optical_model_id``) or, for a catalog component, the simulation model its product publishes in the catalog
release the Project pins (``model_kind`` selects one when a product publishes several, as in a run). It is read-only:
a declared model is edited at ``optical_models/<model_id>/model/...`` (the reply's ``write_address``), and a catalog
model is copied into the Project first (``os-optics project model-from-catalog``, ``add_optical_model``,
``set_component_model``).

``set_value`` ``{address, value}`` (``project_ops``) replaces the value at an existing address with any JSON value,
adds an absent field to an object, and removes an object field with ``null``. A list item is replaced, never added or
removed (the ``add_*`` / ``remove_*`` operations do that). ``update_project`` validates the edited Project as a whole and
applies its operations atomically. Reads take the Project's normalized document (as ``project.payload()`` writes it)
when it is a valid Project, else the JSON object as given.

Refusals (``AddressError``, code ``AddressErrorCode``): ``ADDRESS_INVALID`` (not a path, an empty segment, ``null``
for a list item), ``ADDRESS_NOT_FOUND`` (a segment that names nothing; ``candidates`` lists what the container holds:
its field names, its item ids or its index range) and ``ADDRESS_READ_ONLY`` (a write through
``components/<id>/model``; the message names where to write instead). Pure Python on JSON values, usable from CPython
or a local Pyodide host.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class AddressErrorCode(StrEnum):
    """Why an address was refused (module docstring)."""

    ADDRESS_INVALID = "ADDRESS_INVALID"
    ADDRESS_NOT_FOUND = "ADDRESS_NOT_FOUND"
    ADDRESS_READ_ONLY = "ADDRESS_READ_ONLY"


#: The lists addressed by the id their items carry: list field name -> id field. Any other list is addressed by index.
LIST_ID_KEYS: dict[str, str] = {
    "components": "instance_id",
    "observations": "observation_id",
    "targets": "target_id",
    "optical_models": "model_id",
    "model_materials": "material_id",
    "model_coatings": "coating_id",
    "materials": "material_id",
    "material_budget_selections": "instance_id",
    "configurations": "configuration_id",
    "component_poses": "instance_id",
    "observation_poses": "observation_id",
    "source_models": "instance_id",
    "surfaces": "surface_id",
    "members": "member_id",
    "ports": "port_id",
    "retained_dofs": "axis",
    "selected_parameters": "semantic_key",
    "parameters": "key",
    "optic_axes": "material_id",
}
#: Lists whose items name other items (a joint's cement material, a facet group's coating) but carry no id of their own:
#: addressed by index.
INDEX_ADDRESSED_LISTS = frozenset({"joints", "facet_groups"})
#: The segment after ``components/<instance_id>`` that addresses the component's optical model (read-only).
MODEL_SEGMENT = "model"
#: The longest address read (characters).
MAX_ADDRESS_LENGTH = 4096
#: The most candidates a refusal's message names (``candidates`` lists them all), and the longest value it quotes.
MESSAGE_CANDIDATES = 40
MESSAGE_VALUE_CHARS = 80

PROJECT = "PROJECT"
DECLARED_MODEL = "DECLARED_MODEL"
CATALOG_MODEL = "CATALOG_MODEL"


class AddressError(ValueError):
    """An address that cannot be read or written: ``code`` (``AddressErrorCode``), ``message``, ``address`` and
    ``candidates`` (what the container at the failing segment holds; empty when nothing applies)."""

    def __init__(self, code: AddressErrorCode, message: str, address: Any, candidates: list[str] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.address = address
        self.candidates = list(candidates or [])

    def as_problem(self) -> dict[str, Any]:
        return {"code": self.code.value, "message": self.message, "address": self.address if isinstance(self.address, str) else None,
                "candidates": list(self.candidates)}

    def as_dict(self) -> dict[str, Any]:
        problem = self.as_problem()
        return {**problem, "problems": [problem]}


def _named(candidates: list[str]) -> str:
    if not candidates:
        return "it holds nothing"
    shown = ", ".join(candidates[:MESSAGE_CANDIDATES]) + (f", ... ({len(candidates)} in all)" if len(candidates) > MESSAGE_CANDIDATES else "")
    return f"candidates: {shown}"


def parse_address(address: Any) -> tuple[str, ...]:
    """The segments of ``address`` (module docstring); ``AddressError`` ``ADDRESS_INVALID`` when it is not a path."""

    if not isinstance(address, str) or not address.strip("/"):
        raise AddressError(AddressErrorCode.ADDRESS_INVALID, "an address is a non-empty '/'-separated path such as "
                           "'components/L1/nominal_pose/position_mm/0'", address)
    if len(address) > MAX_ADDRESS_LENGTH:
        raise AddressError(AddressErrorCode.ADDRESS_INVALID, f"an address has at most {MAX_ADDRESS_LENGTH} characters", address)
    segments = tuple((address[1:] if address.startswith("/") else address).split("/"))
    if any(not s for s in segments):
        raise AddressError(AddressErrorCode.ADDRESS_INVALID, f"address {address!r} has an empty segment", address)
    return segments


def format_address(segments: tuple[str, ...] | list[str]) -> str:
    return "/".join(segments)


def list_id_key(name: str | None, items: list[Any]) -> str | None:
    """The id field that addresses the items of the list held under field ``name`` (``None``: by index)."""

    key = LIST_ID_KEYS.get(name) if isinstance(name, str) else None
    if key is not None and all(isinstance(item, dict) and isinstance(item.get(key), str) for item in items):
        return key
    return None


def _item_ids(items: list[Any], key: str) -> list[str]:
    return [item[key] for item in items]


def _step(node: Any, name: str | None, segment: str, address: str, at: int) -> Any:
    """The key (field name or list position) ``segment`` names in ``node``, the value held under field ``name``."""

    where = format_address(parse_address(address)[:at]) or "the Project"
    if isinstance(node, dict):
        if segment in node:
            return segment
        fields = sorted(node)
        if at == 2 and where.startswith("components/") and ("optical_model_id" in node or "product" in node):
            fields = sorted([*fields, MODEL_SEGMENT])  # (a component's model is addressed through it)
        raise AddressError(AddressErrorCode.ADDRESS_NOT_FOUND, f"{where} has no field {segment!r}; {_named(fields)}", address, fields)
    if isinstance(node, list):
        key = list_id_key(name, node)
        if key is not None:
            for position, item in enumerate(node):
                if item[key] == segment:
                    return position
            ids = _item_ids(node, key)
            raise AddressError(AddressErrorCode.ADDRESS_NOT_FOUND, f"{where} has no item with {key} {segment!r}; {_named(ids)}", address, ids)
        if segment.isdigit() and (segment == "0" or not segment.startswith("0")) and int(segment) < len(node):
            return int(segment)
        span = [] if not node else [f"0..{len(node) - 1}"]
        raise AddressError(AddressErrorCode.ADDRESS_NOT_FOUND, f"{where} is a list of {len(node)} item(s) without ids, addressed by "
                           f"index; {segment!r} is none of them ({_named(span)})", address, span)
    raise AddressError(AddressErrorCode.ADDRESS_NOT_FOUND, f"{where} is a value ({json.dumps(node)[:MESSAGE_VALUE_CHARS]}), not an object or a list: "
                       f"it has no {segment!r}", address, [])


def _is_model_address(segments: tuple[str, ...]) -> bool:
    return len(segments) >= 3 and segments[0] == "components" and segments[2] == MODEL_SEGMENT


def _walk(node: Any, segments: tuple[str, ...], address: str, start: int = 0, name: str | None = None) -> tuple[Any, str | None]:
    """``(value, field name)``: the value ``segments[start:]`` address in ``node`` (held under field ``name``) and the
    field name it is held under (``None``: a list item)."""

    for at in range(start, len(segments)):
        key = _step(node, name, segments[at], address, at)
        name = segments[at] if isinstance(node, dict) else None
        node = node[key]
    return node, name


# ------------------------------------------------------------------------------------------------ read


@dataclass(frozen=True)
class AddressedValue:
    """A value read at an address: ``value`` (JSON), where it comes from (``source``: ``PROJECT``, ``DECLARED_MODEL`` --
    a component's declared model read through ``components/<id>/model`` -- or ``CATALOG_MODEL``), whether ``set_value``
    may write it at this address (``writable``) and the address that edits it (``write_address``: the same address, the
    declared model's ``optical_models/<model_id>/model/...``, or ``None`` for a catalog model), with the model's identity
    when the address goes through a component's model."""

    address: str
    value: Any
    source: str
    writable: bool
    write_address: str | None
    optical_model_id: str | None = None
    optical_sku: str | None = None
    catalog_version: str | None = None
    model_kind: str | None = None

    def as_dict(self) -> dict[str, Any]:
        out = {"address": self.address, "value": self.value, "source": self.source, "writable": self.writable,
               "write_address": self.write_address}
        for name in ("optical_model_id", "optical_sku", "catalog_version", "model_kind"):
            if getattr(self, name) is not None:
                out[name] = getattr(self, name)
        return out


def project_document(document: Any) -> tuple[dict[str, Any], Any]:
    """``(document, project)``: the normalized payload and the ``ProjectDocumentV2`` of a valid Project, else the JSON
    object as given and ``None``. ``LocalRunError`` ``PROJECT_INVALID`` when it is not a JSON object."""

    from .._vendor.shared_contracts.optical_design import ProjectDocumentV2
    from .catalog import _document, load_project
    from .errors import LocalRunError, LocalRunErrorCode, fail

    if isinstance(document, ProjectDocumentV2):
        return document.payload(), document
    raw = _document(document, "project", LocalRunErrorCode.PROJECT_INVALID)
    if not isinstance(raw, dict):
        raise fail(LocalRunErrorCode.PROJECT_INVALID, "a Project is a JSON object")
    try:
        project = load_project(raw)
    except LocalRunError:
        return raw, None
    return project.payload(), project


def _component_model(document: dict[str, Any], project: Any, component: dict[str, Any], segments: tuple[str, ...], address: str, *,
                     catalog: Any, model_kind: str | None) -> tuple[Any, dict[str, Any]]:
    """The model document a component is simulated with and what identifies it (module docstring)."""

    from .catalog import load_project, load_public_catalog, pinned_catalog_version
    from .compile import select_model
    from .errors import LocalRunErrorCode, fail

    instance_id = segments[1]
    model_id = component.get("optical_model_id")
    if isinstance(model_id, str):
        models = document.get("optical_models") if isinstance(document.get("optical_models"), list) else []
        declared = next((m for m in models if isinstance(m, dict) and m.get("model_id") == model_id), None)
        if declared is None or "model" not in declared:
            raise AddressError(AddressErrorCode.ADDRESS_NOT_FOUND, f"component {instance_id!r} names optical model {model_id!r}, which "
                               "optical_models does not declare", address, [m.get("model_id") for m in models if isinstance(m, dict)])
        write = format_address(("optical_models", model_id, MODEL_SEGMENT, *segments[3:]))
        return declared["model"], {"source": DECLARED_MODEL, "write_address": write, "optical_model_id": model_id}
    product = component.get("product")
    if isinstance(product, dict) and isinstance(product.get("optical_sku"), str):
        project = project if project is not None else load_project(document)  # (a catalog binding needs a valid Project)
        release = load_public_catalog(catalog, catalog_version=pinned_catalog_version(project) if catalog is None else None)
        where = f"component {instance_id}"
        pinned = product.get("catalog_version")
        if pinned is not None and pinned != release.catalog_version:
            raise fail(LocalRunErrorCode.CATALOG_VERSION_MISMATCH,
                       f"designed against public catalog {pinned}, but the runtime catalog is {release.catalog_version}", where)
        published = release.get(product["optical_sku"])
        if published is None:
            raise fail(LocalRunErrorCode.OPTICAL_SKU_NOT_PUBLISHED,
                       f"{product['optical_sku']} is not published in public catalog {release.catalog_version}", where)
        model = select_model(published, model_kind, where)
        return (model.model_dump(mode="json", by_alias=True, exclude_none=True),
                {"source": CATALOG_MODEL, "write_address": None, "optical_sku": published.optical_sku,
                 "catalog_version": release.catalog_version})
    raise AddressError(AddressErrorCode.ADDRESS_NOT_FOUND, f"component {instance_id!r} has no optical model (neither optical_model_id "
                       f"nor product); its fields: {', '.join(sorted(component))}", address, sorted(component))


def resolve_value(document: Any, address: Any, *, catalog: Any = None, model_kind: str | None = None) -> AddressedValue:
    """The value at ``address`` in the Project ``document`` (a dict, JSON text or bytes, a file path or a
    ``ProjectDocumentV2``) and where it comes from (``AddressedValue``). ``catalog`` / ``model_kind``: the catalog release
    and the simulation model kind a catalog component's model is read from (as in a run; default the release the Project
    pins). Raises ``AddressError`` for the address, ``LocalRunError`` for the document or the catalog."""

    segments = parse_address(address)
    text = format_address(segments)
    document, project = project_document(document)
    if not _is_model_address(segments):
        return AddressedValue(text, copy.deepcopy(_walk(document, segments, text)[0]), PROJECT, True, text)
    component = _walk(document, segments[:2], text)[0]
    if not isinstance(component, dict):
        _step(component, None, MODEL_SEGMENT, text, 2)  # (refused: not an object)
    model, origin = _component_model(document, project, component, segments, text, catalog=catalog, model_kind=model_kind)
    value = _walk(model, segments, text, start=3, name=MODEL_SEGMENT)[0]
    kind = model.get("model_kind") if isinstance(model, dict) else None
    return AddressedValue(text, copy.deepcopy(value), origin["source"], False, origin["write_address"],
                          optical_model_id=origin.get("optical_model_id"), optical_sku=origin.get("optical_sku"),
                          catalog_version=origin.get("catalog_version"), model_kind=kind)


def read_value(document: Any, address: Any, *, catalog: Any = None, model_kind: str | None = None) -> Any:
    """The JSON value at ``address`` in the Project ``document`` (``resolve_value``; module docstring)."""

    return resolve_value(document, address, catalog=catalog, model_kind=model_kind).value


# ------------------------------------------------------------------------------------------------ write


def set_value(document: Mapping[str, Any], address: Any, value: Any) -> dict[str, Any]:
    """A copy of the Project JSON ``document`` with ``value`` at ``address`` (module docstring); the input is never
    changed and the result is not validated (``update_project`` validates it). Raises ``AddressError``."""

    segments = parse_address(address)
    text = format_address(segments)
    if _is_model_address(segments):
        component = _walk(document, segments[:2], text)[0]
        model_id = component.get("optical_model_id") if isinstance(component, dict) else None
        if isinstance(model_id, str):
            write = format_address(("optical_models", model_id, MODEL_SEGMENT, *segments[3:]))
            hint = f"it is declared model {model_id!r}, which the Project holds: set {write!r}"
            candidates = [write]
        else:
            sku = (component.get("product") or {}).get("optical_sku") if isinstance(component, dict) else None
            hint = (f"it is the catalog model of {sku!r}, which the Project does not hold: copy it into the Project first "
                    f"(os-optics project model-from-catalog {sku} / json_api.catalog_model, then the operations add_optical_model "
                    "and set_component_model) and set optical_models/<model_id>/model/..." if sku else
                    "the component has no optical model")
            candidates = []
        raise AddressError(AddressErrorCode.ADDRESS_READ_ONLY, f"{text} reads the model component {segments[1]!r} is simulated with "
                           f"and cannot be written; {hint}", text, candidates)
    out = copy.deepcopy(dict(document))
    parent, name = _walk(out, segments[:-1], text)
    last = segments[-1]
    if isinstance(parent, dict):
        if value is None:
            parent.pop(last, None)
        else:
            parent[last] = copy.deepcopy(value)
        return out
    if isinstance(parent, list) and value is None:
        _step(parent, name, last, text, len(segments) - 1)  # (an absent item is reported as such first)
        raise AddressError(AddressErrorCode.ADDRESS_INVALID, f"{text} is a list item: null removes an object's field, never a list "
                           "item (remove an item with its remove_* operation, or set the whole list)", text)
    parent[_step(parent, name, last, text, len(segments) - 1)] = copy.deepcopy(value)
    return out


def json_value_problem(value: Any) -> str | None:
    """Why ``value`` is not a JSON value (``None``: it is one)."""

    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        return f"value is not a JSON value: {exc}"
    return None


__all__ = ["AddressError", "AddressErrorCode", "AddressedValue", "CATALOG_MODEL", "DECLARED_MODEL", "INDEX_ADDRESSED_LISTS", "LIST_ID_KEYS",
           "MODEL_SEGMENT", "PROJECT", "format_address", "list_id_key", "parse_address", "project_document", "read_value", "resolve_value",
           "set_value"]
