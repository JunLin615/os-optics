"""Bind physical receiver previews to the actual free absorbing observations on one board."""

from copy import deepcopy
from math import dist, hypot

from .component_trials import TrialError
from .composition_layout import Layout, read_pose
from .kernel.geometry import (
    PREVIEW_DIRECTION_TOL, PREVIEW_POSITION_TOL_MM, Pose, dot, q_conj, rotate, sub,
)


def screen_actions(spec):
    """The standalone reference spot never grants authority to intercept a Project beam."""
    required = [a for a in spec["requires"] if a != "STANDALONE_SPOT"]
    return list(dict.fromkeys([*required, "REFERENCE_ASSEMBLY", "SUBSTITUTE_POST", "REFERENCE_CLAMP", "PROJECT_SCREEN"]))


def _terminal_segments(state, key, frame, aperture):
    """Exempt only an incoming terminal contact within the aperture, never a through-beam."""
    last = {beam: i for i, (beam, *_) in enumerate(state.beams)}
    valid = []
    offset = aperture.get("center_offset_mm", (0, 0))
    for i, (beam, start, end, ends) in enumerate(state.beams):
        if not ends or ends[-1] != key or last[beam] != i:
            continue
        inverse = q_conj(frame.rotation)
        x, y, z = rotate(inverse, sub(end, frame.position))
        x, y = x - offset[0], y - offset[1]
        tol = PREVIEW_POSITION_TOL_MM
        if aperture["shape"] == "circle":
            inside = (aperture.get("obstruction_radius_mm", 0) - tol <= hypot(x, y) <= aperture["radius_mm"] + tol)
        else:
            inside = abs(x) <= aperture["half_width_mm"] + tol and abs(y) <= aperture["half_height_mm"] + tol
        if inside and abs(z) <= tol and rotate(inverse, sub(end, start))[2] > tol:
            valid.append(i)
    return valid


def _plane(state, observation):
    if not state.project:
        raise TrialError("BASE_PLAN_REQUIRED")
    plane = next((o for o in state.project["observations"] if o["observation_id"] == observation), None)
    if not plane:
        raise TrialError("UNKNOWN_OBSERVATION", observation=observation)
    if not plane.get("absorbing"):
        raise TrialError("ABSORBING_OBSERVATION_REQUIRED", observation=observation)
    if plane.get("device_instance_id") is not None:
        raise TrialError("OBSERVATION_ALREADY_ATTACHED", observation=observation)
    if observation in state.targets:
        raise TrialError("AMBIGUOUS_OBSERVATION_ID", observation=observation)
    if not plane.get("aperture"):
        raise TrialError("FINITE_OBSERVATION_REQUIRED", observation=observation)
    return plane


def observation_frame(state, observation):
    """The active centre can differ from the plane origin."""
    plane = _plane(state, observation)
    frame = read_pose(plane["pose"])
    centre = frame.apply((*plane["aperture"].get("center_offset_mm", (0, 0)), 0))
    return Pose(centre, frame.rotation)


def endpoint(state, observation):
    """Enclose a rectangle by its circumscribed circle for conservative coverage."""
    plane = _plane(state, observation)
    if any(g.get("receiver", {}).get("observation") == observation for g in state.results.values()):
        raise TrialError("RECEIVER_ALREADY_PLACED", observation=observation)
    ap = plane["aperture"]
    frame = read_pose(plane["pose"])
    radius = ap["radius_mm"] if ap["shape"] == "circle" else hypot(ap["half_width_mm"], ap["half_height_mm"])
    centre = observation_frame(state, observation).position
    segments = _terminal_segments(state, observation, frame, ap)
    axis = rotate(frame.rotation, (0, 0, 1))
    if not segments:
        raise TrialError("NO_FRONT_TERMINAL_HIT", observation=observation, point_mm=centre, axis=axis)
    return dict(observation=observation, point_mm=list(centre), axis=list(axis), diameter_mm=2 * radius,
                aperture=ap, segments=segments, basis="RUN_CHIEF_AXIS_ONLY" if state.traced else "NOMINAL_AXIS_ONLY")


def register(state, target, part, *, kind, front_mm, margin_mm, size=None, active=None, diameter=None):
    """Read the actual mounted pose back, including its signed front, before describing any coverage."""
    row = state.rows[part]
    if size is None:
        panel = state.identities[row["sku"]]
        size = [*panel["screen_size_mm"], panel["screen_thickness_mm"]]
        active = size[:2]
    pose = read_pose(row["pose"])
    normal = rotate(pose.rotation, (1, 0, 0))
    built = pose.apply((-size[2] / 2, 0, 0))
    error = dot(normal, sub(target["point_mm"], built))
    if (dist(built, front_mm) > PREVIEW_POSITION_TOL_MM or abs(error) > PREVIEW_POSITION_TOL_MM
            or dist(normal, target["axis"]) > PREVIEW_DIRECTION_TOL):
        raise TrialError("RECEIVER_FACE_MISMATCH", axial_error_mm=error)
    if margin_mm < -PREVIEW_POSITION_TOL_MM:
        raise TrialError("RECEIVER_AREA_TOO_SMALL", margin_mm=margin_mm)
    if min(b[2] for b in row["bounds_mm"]) < -PREVIEW_POSITION_TOL_MM:
        raise TrialError("RECEIVER_BELOW_BOARD", item=part)
    result = dict(observation=target["observation"], item=part, kind=kind, size_mm=size, active_size_mm=active,
                  active_diameter_mm=diameter, front_mm=list(built), target_mm=target["point_mm"],
                  axis=target["axis"], axial_error_mm=error, coverage_diameter_mm=target["diameter_mm"],
                  margin_mm=margin_mm, basis=target["basis"], physical_fit="UNVERIFIED")
    row["receiver"] = result
    return result


def report(state):
    """A board holding only an adapter has no optical receiver, regardless of distance."""
    receivers = {}
    for plane in state.project["observations"]:
        if not plane.get("absorbing"):
            continue
        name = plane["observation_id"]
        device = plane.get("device_instance_id")
        adapters = [group for group, key in state.receiver_targets.items() if key == name]
        status = "DEVICE_BOUND" if device else "ADAPTER_ONLY" if adapters else "UNASSIGNED"
        receivers[name] = dict(status=status, device_instance_id=device, adapter_groups=adapters)
    for group, result in state.results.items():
        if receiver := result.get("receiver"):
            receivers[receiver["observation"]].update(
                status="RECEIVER_PREVIEW", group=group, item=receiver["item"], kind=receiver["kind"],
            )
    return receivers


def candidates(planner, observation, sku):
    """Probe centred post supports on the current board. An adapter still needs the user's receiver."""
    from .composition_feedback import blockers
    from .kernel.translation_stage import STAGE_YAWS_DEG, _NORMALS, _rotate

    if not planner.native:
        raise TrialError("BASE_PLAN_REQUIRED")
    revision = planner.native[0]
    board = planner.catalog.member(revision.item(revision.board_item_id).identity.opensci_sku)
    target = endpoint(Layout(planner, board, {"check_receivers": True}), observation)
    matches, rejected, adapters = {}, {}, {}
    for name, spec in planner.recipes.items():
        adapter = spec.get("adapter") or {}
        if sku is not None and sku not in (spec["sku"], adapter.get("opensci_sku")):
            continue
        if spec["kind"] == "stage" and adapter:
            outward = _NORMALS[planner.identities[spec["sku"]]["output_normal"]]
            incoming = tuple(-v for v in outward)
            facing = [angle for angle in STAGE_YAWS_DEG
                      if dist(_rotate(incoming, angle), target["axis"]) <= PREVIEW_DIRECTION_TOL]
            adapters[name] = dict(sku=spec["sku"], adapter_sku=adapter["opensci_sku"],
                                  requires=list(spec.get("requires", [])), scope="ADAPTER_ONLY",
                                  stage=deepcopy(spec["stage"]), facing_yaw_deg=facing)
        if spec["kind"] != "reference_screen":
            continue
        choice = dict(recipe=name, observation=observation)
        required = screen_actions(spec)
        for extras in ([], ["RESELECT_SUPPORT"], ["RESELECT_POST"], ["RESELECT_SUPPORT", "RESELECT_POST"]):
            probe = Layout(planner, board, {"check_receivers": True})
            probe.group = "candidate"
            try:
                planner._place(probe, dict(choice, approve=required + extras))
            except ValueError as error:
                reason, details = str(error), getattr(error, "details", {})
                rejected[name] = dict(sku=spec["sku"], choice=choice, requires=required, reason=reason,
                                      details=details, diagnosis=blockers(reason, details, revision))
                if reason not in ("INCOMPATIBLE_SUPPORT", "NO_COMPATIBLE_HOLDER", "NO_COMPATIBLE_SUPPORT",
                                  "NO_REACHABLE_SUPPORT"):
                    break
                continue
            rejected.pop(name, None)
            placement = probe.results[probe.group]
            matches[name] = dict(sku=spec["sku"], choice=choice, requires=required + extras, risks=probe.risks,
                                 scope=placement["scope"], placement=placement)
            break
    return dict(bindings=dict(planner.pins), board_sku=board.identity, scope="CANDIDATE_SCREENING_ONLY",
                observation=observation, target=target, recipes=matches, rejected=rejected, adapters=adapters)
