"""Explicit receiver bodies on an adapter. The axis settings locate the face, never the optical target."""

from math import dist, hypot

from .component_trials import TrialError
from .composition_layout import envelope, read_pose
from .composition_receivers import endpoint, register
from .kernel.geometry import (
    PREVIEW_DIRECTION_TOL, PREVIEW_POSITION_TOL_MM, Pose, q_conj, rotate, sub,
)
from .kernel.translation_stage import _number

# Receiver local +X points into the housing, Y along adapter U and Z along -V.
_INTO_PLATE = (0.5, 0.5, 0.5, -0.5)


def _dimensions(value, n, *, signed=False):
    if not isinstance(value, list) or len(value) != n or not all(_number(v) and (signed or v > 0) for v in value):
        raise TrialError("INVALID_RECEIVER_DIMENSIONS")
    return value


def _body(state, data, approvals):
    if not isinstance(data, dict) or data.get("kind") not in ("CAMERA", "POWER_SENSOR", "BEAM_PROFILER", "SCREEN"):
        raise TrialError("INVALID_RECEIVER")
    base = {"kind", "offset_uv_mm", "spacer_mm"}
    if "sku" in data:
        if data.keys() - base - {"sku"} or not isinstance(data["sku"], str):
            raise TrialError("CATALOG_RECEIVER_DIMENSIONS_LOCKED")
        panel = state.identities.get(data["sku"])
        if data["kind"] != "SCREEN" or not panel or panel["kind"] != "OBSERVATION_SCREEN":
            raise TrialError("CATALOG_SCREEN_REQUIRED")
        if "REPLACE_SCREEN_SUPPORT" not in approvals:
            raise TrialError("APPROVAL_REQUIRED", actions=["REPLACE_SCREEN_SUPPORT"])
        state.hardware(removed=[dict(role="INCLUDED_" + p.upper(), quantity=1)
                                for p in ("post", "clamp", "post_holder") if panel.get(p + "_included")])
        size = [*panel["screen_size_mm"], panel["screen_thickness_mm"]]
        return size, size[:2], None
    if (data.keys() - base - {"size_mm", "active_size_mm", "active_diameter_mm"}
            or ("active_size_mm" in data) == ("active_diameter_mm" in data)):
        raise TrialError("INVALID_RECEIVER_AREA")
    size = _dimensions(data.get("size_mm"), 3)
    diameter = data.get("active_diameter_mm")
    active = _dimensions([diameter, diameter] if "active_diameter_mm" in data else data["active_size_mm"], 2)
    if active[0] > size[0] or active[1] > size[1]:
        raise TrialError("ACTIVE_AREA_OUTSIDE_RECEIVER")
    return size, active, diameter


def _spacer(state, frame, parent, plate, size, u, v, gap):
    if not _number(gap) or gap < 0:
        raise TrialError("INVALID_RECEIVER_SPACER")
    if not gap:
        if abs(u) >= (size[0] + plate[0]) / 2 or abs(v) >= (size[1] + plate[1]) / 2:
            raise TrialError("RECEIVER_BRACKET_REQUIRED")
        return parent
    # One conservative bridge covering both contact pads. No tap pattern or load rating is inferred.
    w = min(plate[0], size[0]) + abs(u)
    h = min(plate[1], size[1]) + abs(v)
    pose = frame.compose(Pose((u / 2, v / 2, gap / 2)))
    bounds = [-w / 2, -h / 2, -gap / 2, w / 2, h / 2, gap / 2]
    return state.add(state.group + ".bracket", None, "RECEIVER_BRACKET", pose, parent,
                     profile=envelope(bounds), placement_basis="PREVIEW_ASSUMPTION")


def _check_stage(state, item):
    """Layout delegates the fits inside this group to us. Retain stage envelope warnings."""
    stage = state.group + ".stage"
    for box in state.rows[item]["bounds_mm"]:
        if box[2] < -PREVIEW_POSITION_TOL_MM:
            raise TrialError("RECEIVER_BELOW_BOARD", item=item)
        for other in state.rows[stage]["bounds_mm"]:
            depth = min(min(box[i + 3], other[i + 3]) - max(box[i], other[i]) for i in range(3))
            if depth > PREVIEW_POSITION_TOL_MM:
                state.risks.append(dict(code="ENVELOPE_OVERLAP", items=[item, stage], depth_mm=depth))


def place(state, choice, adapter, parent):
    if "ASSUMED_RECEIVER" not in choice.get("approve", []):
        raise TrialError("APPROVAL_REQUIRED", actions=["ASSUMED_RECEIVER"])
    target = endpoint(state, state.receiver_targets[state.group])
    data = choice["receiver"]
    size, active, diameter = _body(state, data, choice["approve"])
    width, height, depth = size
    u, v = _dimensions(data.get("offset_uv_mm", [0, 0]), 2, signed=True)
    gap = data.get("spacer_mm", 0)
    frame = Pose(tuple(adapter["outer_face_mm"]), read_pose(adapter).rotation)
    inverse = q_conj(frame.rotation)
    direction = rotate(inverse, target["axis"])
    if dist(direction, (0, 0, -1)) > PREVIEW_DIRECTION_TOL:
        raise TrialError("RECEIVER_ORIENTATION_MISMATCH", incident_uvn=direction)
    support = _spacer(state, frame, parent, adapter["overall_size_mm"], size, u, v, gap)
    if support != parent:
        _check_stage(state, support)
    x, y, n = rotate(inverse, sub(target["point_mm"], frame.position))
    if abs(n - depth - gap) > PREVIEW_POSITION_TOL_MM:
        raise TrialError("RECEIVER_FACE_MISMATCH", target_uvn_mm=[x, y, n], axial_error_mm=n - depth - gap)
    clear = (diameter / 2 - hypot(x - u, y - v) if diameter is not None else
             min(active[0] / 2 - abs(x - u), active[1] / 2 - abs(y - v)))
    margin = clear - target["diameter_mm"] / 2
    if margin < -PREVIEW_POSITION_TOL_MM:
        raise TrialError("RECEIVER_AREA_TOO_SMALL", target_uvn_mm=[x, y, n], margin_mm=margin)
    pose = frame.compose(Pose((u, v, gap + depth / 2), _INTO_PLATE))
    profile = envelope([-depth / 2, -width / 2, -height / 2, depth / 2, width / 2, height / 2])
    item = state.add(state.group + ".receiver", data.get("sku"),
                     "OBSERVATION_SCREEN" if "sku" in data else "CUSTOMER_RECEIVER", pose, support,
                     profile=profile, placement_basis="PREVIEW_ASSUMPTION", terminal_segments=target["segments"])
    _check_stage(state, item)
    return register(state, target, item, kind=data["kind"], front_mm=frame.apply((u, v, gap + depth)),
                    margin_mm=margin, size=size, active=active, diameter=diameter)
