"""Real stage payloads use the shared board ledger and a separate namespace for output taps."""

from math import dist

from .component_trials import TrialError
from .composition_layout import envelope, read_pose, yaw, outer
from .kernel.geometry import Pose, q_conj, rotate, sub
from .kernel.translation_stage import StageObstacle
from .stage_payload import solve_stage


def detector_offsets(state, targets):
    """Measured from each outer adapter face to the named observation, in board axes."""
    if not targets:
        return {}
    offsets = {}
    for group, key in sorted(targets.items()):
        adapter = state.results[group].get("adapter")
        face = adapter.get("outer_face_mm") if isinstance(adapter, dict) else None
        if face is None:
            raise TrialError("DETECTOR_ADAPTER_REQUIRED", group=group)
        if key not in state.observation_points:
            raise TrialError("UNKNOWN_OBSERVATION", group=group, observation=key)
        point = state.observation_points[key]
        details = {}
        if state.check_receivers:
            from .composition_receivers import observation_frame

            frame = observation_frame(state, key)
            point = list(frame.position)
            local = q_conj(read_pose(adapter).rotation)
            details.update(target_uvn_mm=list(rotate(local, sub(point, face))),
                           incident_uvn=list(rotate(local, rotate(frame.rotation, (0, 0, 1)))))
        offsets[group] = dict(observation=key, target_mm=point, outer_face_mm=face,
                              offset_mm=list(sub(point, face)), distance_mm=dist(point, face),
                              detector_attachment="UNVERIFIED", **details)
    return offsets


def stage(planner, state, spec, choice):
    key = state.group
    options = spec["stage"].copy()
    adapter = spec.get("adapter")
    if "receiver" in choice and not adapter:
        raise TrialError("DETECTOR_ADAPTER_REQUIRED", group=key)
    if options["stage_sku"] != (
        spec["sku"] if spec["kind"] == "stage" else spec["receiver"]["receiver"]["opensci_sku"]
    ):
        raise TrialError("STAGE_IDENTITY_CHANGED")
    if adapter is not None and (
        adapter["opensci_sku"] != options["payload"] or planner.identities.get(options["payload"], adapter) != adapter
    ):
        raise TrialError("ADAPTER_IDENTITY_CHANGED")
    slots = ("holes", "yaw_deg", "occupied_output_uv_mm", "positions_mm", "order", "start_positions_mm")
    options.update({k: choice[k] for k in slots if k in choice})
    options.update(
        board_sku=state.board.identity,
        occupied=[list(h) for h in state.holes],
        obstacles=[dict(min_mm=list(b.bounds[:3]), max_mm=list(b.bounds[3:])) for _, _, b in state.boxes],
    )
    if type(choice.get("auto_holes", False)) is not bool:
        raise TrialError("INVALID_HOLE_SELECTION")
    if choice.get("auto_holes") or "target_anchor_mm" in choice:
        if (choice.get("auto_holes") and "holes" in choice) or choice.keys() & {
            "order",
            "positions_mm",
            "start_positions_mm",
        }:
            raise TrialError("CONFLICTING_STAGE_CONSTRAINTS")
        selection = spec.get("selection")
        if not selection or options.get("yaw_deg", 0) != selection["yaw_deg"]:
            raise TrialError("UNREVIEWED_SELECTION_FRAME")
        options.pop("reference_from_min_mm", None)
        options.update(selection)
        if choice.get("auto_holes"):
            options.pop("holes", None)
        if "target_anchor_mm" in choice:
            options["target_anchor_mm"] = choice["target_anchor_mm"]
        options = {"select": options}
    try:
        result = solve_stage(planner.mechanical, options, adapter=adapter)
    except StageObstacle as exc:
        if state.legacy:
            raise
        owner, _, box = state.boxes[exc.index]
        raise TrialError(str(exc), obstacle=box.owner, obstacle_group=owner) from exc
    p = result["placement"]
    sku = p["stage_sku"]
    state.claim(key, p["holes"])
    frame = Pose(tuple(p["base_mm"]), yaw(p["yaw_deg"]))
    # Cover all moving layers at the selected pose. Offsets have already been rotated into board coordinates.
    bounds = planner.identities[sku]["collision"]["bounds_mm"]
    offsets = list(p["body_offsets_mm"].values())
    fixed = outer(bounds, frame)
    union = []
    for i, val in enumerate(fixed):
        extreme = min if i < 3 else max
        union.append(val + extreme([0.0] + [v[i % 3] for v in offsets]))
    stage_id = state.add(
        key + ".stage",
        sku,
        "TRANSLATION_STAGE",
        frame,
        state.board_id,
        profile=envelope(bounds),
        axis_offsets_mm=p["body_offsets_mm"],
    )
    if union != fixed:
        from .kernel.geometry import YawBox

        state._check("screen", YawBox(stage_id, tuple(union[:3]), tuple(union[3:]), Pose((0.0, 0.0, 0.0))))
        state.rows[stage_id]["bounds_mm"] = [union]
    data = dict(placement=p, output_taps=result["output_taps"], unverified=result["unverified"], scope="NOMINAL")
    if adapter:
        a = result["adapter"]
        name = state.add(
            key + ".adapter",
            a["sku"],
            "DETECTOR_ADAPTER",
            read_pose(a),
            stage_id,
            profile=adapter["collision"],
            tap_keys=a["tap_keys"],
        )
        state.joints.extend(
            dict(child=name, parent=stage_id, relation="OUTPUT_HOLE", interface=tap, group=key) for tap in a["tap_keys"]
        )
        data.update(adapter=a, missing=["DETECTOR_IDENTITY", "DETECTOR_INTERFACE", "SENSOR_CENTRE_MM"])
        if "receiver" in choice:
            from .stage_receiver import place

            data["receiver"] = place(state, choice, a, name)
            data["missing"] = ["DETECTOR_INTERFACE", "LOAD_AND_LOCKING", "SWEPT_VOLUME"]
            data["scope"] = "GEOMETRY_ONLY"
    state.hardware(result["design_bom"]["accessories"])
    return data
