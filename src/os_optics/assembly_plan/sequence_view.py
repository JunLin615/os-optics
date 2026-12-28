"""Bind a checked sequence to the matching, read-only assembly viewer document."""

from __future__ import annotations

from importlib import resources
from math import isfinite
from typing import Any

from .. import viewer
from .sequence_solver import name_list
from ..viewer.page import asset_bytes, standalone_html


def _require(valid: bool, reason: str) -> None:
    if not valid:
        raise ValueError(reason)


def _vector(value: Any) -> bool:
    return isinstance(value, (list, tuple)) and len(value) == 3 and all(
        type(x) in (int, float) and isfinite(x) for x in value
    )


def _controls(document: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
    identity = document["identity"]
    digest = plan["plan_digest"]
    _require(isinstance(digest, str) and bool(digest) and digest == identity["plan_digest"]
             and document["frame"] == "ASSEMBLY_WORLD" and document["length_unit"] == "mm"
             and ("plan_id" not in plan or plan["plan_id"] == identity.get("plan_id"))
             and ("revision" not in plan or plan["revision"] == identity.get("plan_revision")),
             "Sequence does not match the assembly revision")
    selected = plan["selected"]
    _require(plan["physical_fit"] == "UNVERIFIED" and not plan.get("purchase_authorized")
             and selected and not plan.get("failed"), "Expected an unverified, non-purchasable preview")
    ids = {p["id"] for p in document["parts"] if p["meshes"]}
    _require(ids and len(ids) == len(document["parts"]), "Incomplete or duplicate viewer meshes")
    _require(plan["scenes"].keys() == plan["results"].keys(), "Missing route results")
    scenes, results = {}, {}
    for side, scene in plan["scenes"].items():
        _require(isinstance(side, str) and side and scene["unit"] == "mm" and ids == scene["boxes"].keys(),
                 "Unbound assembly scene")
        layers = []
        for step in scene["steps"]:
            start = step["start_offset_mm"]
            _require(_vector(start) and any(start) and name_list(step["members"]) and step["members"]
                     and isinstance(step["name"], str)
                     and isinstance(step.get("label", ""), str), "Invalid sequence step")
            layers.append(dict(name=step["name"], label=step.get("label") or step["name"],
                               members=step["members"], start_offset_mm=start))
        members = [part for layer in layers for part in layer["members"]]
        names = {layer["name"] for layer in layers}
        _require(set(members) == ids and len(members) == len(ids) and len(names) == len(layers),
                 "Incomplete or duplicate sequence members")
        scenes[side] = layers
        options = {}
        for mode in ("preferred", "candidate"):
            result = plan["results"][side].get(mode)
            if result is None:
                continue
            order = result["order"]
            _require(name_list(order) and len(order) == len(names) and set(order) == names, "Invalid sequence order")
            conflicts = []
            for hit in result["conflicts"]:
                point = hit.get("point_mm")
                _require(hit["moving"] in ids and hit["other"] in ids and (point is None or _vector(point)),
                         "Unbound path conflict")
                conflicts.append(dict(moving=hit["moving"], other=hit["other"], point_mm=point))
            options[mode] = dict(order=order, conflicts=conflicts)
        _require(bool(options), "No available sequence for direction")
        results[side] = options
    side, mode = selected["side"], selected["mode"]
    route = results[side][mode]
    _require(not route["conflicts"] and route["order"] == [s["name"] for s in plan["steps"]],
             "Selected sequence is stale or blocked")
    source = {step["name"]: step for step in scenes[side]}
    installed = []
    for index, step in enumerate(plan["steps"]):
        original = source[step["name"]]
        _require(all(original[key] == step[key] for key in ("members", "start_offset_mm")), "Step geometry changed")
        if step.get("installed"):
            _require(index == len(installed), "Non-prefix installation")
            installed.append(step["name"])
    states = list(plan["measurement_status"].values())
    _require(set(states) <= {"MISSING", "MEETS_CONDITION"}, "Invalid measurement status")
    return dict(selected=dict(side=side, mode=mode), scenes=scenes, results=results, installed=installed,
                missing=states.count("MISSING"), plan_digest=digest,
                anchors=len(plan.get("unmodelled_sources", ())))


def render(document: dict[str, Any], plan: dict[str, Any]) -> bytes:
    """Create an offline page. Let standalone_html escape every dynamic value as JSON."""
    try:
        controls = _controls(document, plan)
    except (KeyError, IndexError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("Cannot bind sequence to assembly document") from exc
    page = standalone_html(dict(document, sequence=controls)).decode()
    assets = resources.files(viewer).joinpath("assets")
    css = assets.joinpath("sequence_view.css").read_text(encoding="utf-8")
    js = assets.joinpath("sequence_view.js").read_text(encoding="utf-8")
    license_text = asset_bytes("THREE_LICENSE.txt").decode()
    _require(page.count("</head>") == page.count("</body>") == 1, "Unexpected viewer template")
    page = page.replace("</head>", f"<style>{css}</style></head>")
    return page.replace("</body>", f"<!-- {license_text} -->\n<script>{js}</script></body>").encode()
