"""Connect independently solved component groups to a shared board."""

from .component_accessory import solve as solve_accessory
from .component_trials import TrialError
from .composition_layout import envelope
from .kernel.geometry import Pose, yaw_quaternion


def fields(choice, *options):
    if extra := choice.keys() - {"recipe", "approve", *options}:
        raise TrialError("UNSUPPORTED_CHOICE", fields=sorted(extra))


def _clamp(planner, state, spec, choice):
    fields(choice, "holes", "instance")
    engine = planner.trials[spec["sku"]]
    entry, case = engine._select(spec["sku"], spec["case"])
    request, project = engine.inputs(spec["sku"], spec["case"])
    instance = choice.get("instance", case["project_component_id"])
    if not isinstance(instance, str) or not instance:
        raise TrialError("UNKNOWN_SOURCE")
    if state.project:
        if "TEST_HOUSING" not in choice.get("approve", []):
            raise TrialError("APPROVAL_REQUIRED", actions=["TEST_HOUSING"])
        project = state.project
        source = state.targets.get(instance)
        if not source or state.rows[source]["parent"] is not None:
            raise TrialError("UNAVAILABLE_SOURCE", instance=instance)
    elif instance != case["project_component_id"]:
        raise TrialError("UNKNOWN_SOURCE")
    else:
        source = None
    request.update(board_sku=state.board.identity, occupied=list(state.holes), holes=choice.get("holes"))
    if request["spacer_height_mm"] <= 0 or "SUPPORT_SPACER" not in choice.get("approve", []):
        raise TrialError("SUPPORT_SPACERS_REQUIRED")
    reviewed = dict(case, request=request, project=project, project_component_id=instance)
    solution = solve_accessory(engine._mechanical, planner.optical, entry, reviewed, request)
    key = state.group
    p = solution["placement"]
    state.claim(key, p["holes"])
    r, h = p["spacer_diameter_mm"] / 2, p["spacer_height_mm"]
    spacers = [
        state.add(
            f"{key}.spacer.{j}",
            None,
            "SUPPORT_SPACER",
            Pose((*state.grid(hole), 0.0)),
            state.board_id,
            profile=envelope([-r, -r, 0, r, r, h]),
            height_mm=h,
            diameter_mm=2 * r,
            grid=hole,
        )
        for j, hole in enumerate(p["holes"], 1)
    ]
    rotation = yaw_quaternion(p["axis"][:2])
    name = state.add(key + ".clamp", spec["sku"], "LASER_CLAMP", Pose(tuple(p["base_origin_mm"]), rotation), spacers[0])
    state.joints.append(dict(child=name, parent=spacers[1], relation="SECOND_SUPPORT", group=key))
    if source:
        row = state.rows[source]
        if row["pose"]["position_mm"] != p["origin_mm"]:
            raise TrialError("SOURCE_POSE_CHANGED")
        row.update(parent=name, housing=p["sections"])
        state.joints.append(dict(child=source, parent=name, relation="CLAMPED_SOURCE", group=key))
    else:
        component = next(c for c in project["components"] if c["instance_id"] == instance)
        from .composition_layout import read_pose

        source = state.add(
            key + ".source",
            None,
            "CUSTOMER_LIGHT_SOURCE",
            read_pose(component["nominal_pose"]),
            name,
            housing=p["sections"],
        )
    state.housing(source, Pose(tuple(p["origin_mm"]), rotation), p)
    # Spacers are positioned parts already. Only include still unplaced hardware here.
    state.hardware([a for a in solution["design_bom"]["accessories"] if a["purpose"] != "SUPPORT_SPACER"])
    return dict(scope="NOMINAL", source=source, placement=p, unverified=solution["unverified"])


def stage_fields(choice, *extra):
    fields(
        choice,
        *extra,
        "holes",
        "yaw_deg",
        "occupied_output_uv_mm",
        "positions_mm",
        "order",
        "start_positions_mm",
        "auto_holes",
        "target_anchor_mm",
    )


def place(planner, state, spec, choice):
    if spec["kind"] == "centering_sleeve":
        from .centering_sleeve import place as sleeve

        fields(choice, "instance", "grid", "support")
        return sleeve(planner, state, spec, choice)
    if spec["kind"].startswith("reference_"):
        from .composition_reference import place as reference

        return reference(planner, state, spec, choice)
    if spec["kind"] == "laser_clamp":
        return _clamp(planner, state, spec, choice)
    if spec["kind"] == "stage":
        from .composition_stage import stage

        stage_fields(choice, "receiver")
        return stage(planner, state, spec, choice)
    if spec["kind"] in ("fixed_lens", "iris", "lens_tube", "tube_clamp"):
        from .composition_support import micro, accessory

        fields(choice, "grid", "instance")
        return (micro if spec["kind"] == "fixed_lens" else accessory)(planner, state, spec, choice)
    if spec["kind"] in ("post", "empty", "pedestal"):
        from .composition_mounts import on_post, empty_mount
        from .composition_pedestal import pedestal

        if spec["kind"] == "post" and "instance" in choice:
            from .project_fit import place as place_fit

            fields(choice, "grid", "instance")
            return place_fit(planner, state, spec, choice)
        fields(choice, "grid")
        return {"post": on_post, "empty": empty_mount, "pedestal": pedestal}[spec["kind"]](planner, state, spec, choice)
    if spec["kind"] == "receiver":
        from .composition_mounts import on_receiver

        if spec.get("stage"):
            stage_fields(choice)
        else:
            fields(choice)
        return on_receiver(planner, state, spec, choice)
    if spec["kind"] == "local":
        from .composition_mounts import local_only

        fields(choice)
        return local_only(planner, state, spec)
    raise TrialError("UNSUPPORTED_COMPOSITION_KIND")
