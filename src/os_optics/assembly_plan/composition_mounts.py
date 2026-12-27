"""Bridge a checked seat or a local trial to a specific supported frame."""

from .component_interface import SCOPE
from .component_trials import TrialError
from .composition_layout import coordinates, envelope, read_pose
from .composition_stage import stage
from .composition_support import adjusted_post, support
from .kernel.geometry import Pose, add
from .mount_receiver import solve_receiver
from .post_joint import solve_joint


def _local(planner, spec):
    sku = spec["sku"]
    engine = planner.trials[sku]
    return engine.solve(sku, spec["case"], place=engine._scope == SCOPE)


def _unattached(state, spec, snapshot, **details):
    # Keep non-board datums and their hardware out of the board-space parts list.
    state.unattached.append(dict(group=state.group, **snapshot["result"]["design_bom"]))
    return dict(scope="LOCAL_ONLY", missing=spec["missing"], local=snapshot, **details)


def _body_profile(item):
    if "edge_mm" in item:
        r = item["edge_mm"] / 2
        return envelope([-r, -r, -r, r, r, r])
    if "diameter_mm" in item:
        y = z = item["diameter_mm"] / 2
    elif "width_mm" in item:
        y, z = item["width_mm"] / 2, item["height_mm"] / 2
    else:
        return None
    x = item["thickness_mm"] / 2
    return envelope([-x, -y, -z, x, y, z])


def _mount(state, spec, snapshot, parent, frame, *, target=None):
    result = snapshot["result"]
    details = dict(local_digest=snapshot["digest"], unverified=result.get("unverified", []))
    placement = result.get("placement")
    bodies = []
    if placement:
        if placement["frame"] != "MOUNT" or placement["host_sku"] != spec["sku"]:
            raise TrialError("MOUNT_DATUM_REQUIRED")
        base = frame
        bodies = placement["bodies"]
        details.update(fit=result["fit"], unverified=placement["warnings"])
    else:
        poses = {k: coordinates(frame.compose(read_pose(v))) for k, v in result["body_poses"].items()}
        base = read_pose(poses["base"])
        instance = result["instance_id"]
        obs = next(o for o in result["project"]["observations"] if o["observation_id"] == instance)
        plane = frame.compose(read_pose(obs["pose"]))
        details.update(body_poses=poses, reference_plane=coordinates(plane))
        if "optic_centre_mm" in result:
            bodies = [
                dict(
                    role="TRIAL_OPTIC",
                    position_mm=result["optic_centre_mm"],
                    quaternion_wxyz=[1, 0, 0, 0],
                    **{k: result[k] for k in ("diameter_mm", "width_mm", "height_mm", "thickness_mm") if k in result},
                )
            ]
        else:
            details["unverified"] = [*details["unverified"], "VIRTUAL_PLANE_ONLY"]
    # A moving carrier can tilt out of the fixed base's box. Use their union for cross-group screening.
    frames = [read_pose(p) for p in details.get("body_poses", {}).values()]
    aperture = result.get("fit", {}).get("clear_aperture_mm")
    bore = (target, aperture / 2) if target and aperture else None
    gauge = result.get("fit", {}).get("verified_bore_mm")
    opening = (target, {"verified_bore_mm": gauge}) if target and gauge else None
    name = state.add(state.group + ".mount", spec["sku"], "MOUNT", base, parent,
                     moving_frames=frames, bore=bore, opening=opening)
    world = [dict(b, **coordinates(frame.compose(read_pose(b)))) for b in bodies]
    if target is not None:
        state.bind(target, name)
        world = [b for b in world if b["role"] != "FLAT_DISC"]
    for i, b in enumerate(world):
        if b["role"] in ("FLAT_DISC", "VIRTUAL_CUBE", "TRIAL_OPTIC"):
            state.add(
                f"{state.group}.trial.{i}",
                None,
                b["role"],
                read_pose(b),
                name,
                profile=_body_profile(b),
                basis="TRIAL_ONLY",
            )
    details["trial_bodies"] = world
    state.hardware(result["design_bom"].get("accessories", []), result["design_bom"].get("removed", []))
    return details


def _post_base(planner, state, spec, choice, profile):
    # The selected axis is one pitch to the left of the slot screw, as in the reviewed stack.
    cfg = spec["support"]
    grid = choice.get("grid", spec["grid"])
    x, y = state.grid(grid)
    axis = (x - cfg["slot_offset_mm"], y)
    rod, top = support(planner, state, cfg, grid, axis, cfg["insertion_mm"], profile=profile)
    state.hardware([dict(purpose="BOARD_FASTENING_SCREW", thread=state.board.thread, quantity=1)])
    return rod, top


def post_joint(planner, spec):
    args = spec["joint"]
    if (
        args["identity"] != planner.identities[spec["sku"]]
        or args["post"] != planner.identities[spec["support"]["post_sku"]]
    ):
        raise TrialError("JOINT_IDENTITY_MISMATCH")
    return solve_joint(**args)


def finish_post(state, spec, joint, local, rod, top, *, target=None):
    state.hardware(joint["accessories"], joint["removed"])
    if "REPLACEMENT_RING" in spec.get("requires", []) or "REPLACEMENT_PAIR" in spec.get("requires", []):
        state.hardware(removed=[dict(role="SUPPLIED_RING", quantity=1)])
    details = _mount(state, spec, local, rod, top.compose(read_pose(joint)), target=target)
    # A datum alignment or diagnostic trial is never a confirmed mechanical connection.
    return dict(scope=joint["connection"], joint=joint, missing=spec["missing"], **details)


def on_post(planner, state, spec, choice):
    joint = post_joint(planner, spec)
    rod, top = _post_base(planner, state, spec, choice, joint.pop("post_collision"))
    return finish_post(state, spec, joint, _local(planner, spec), rod, top)


def empty_mount(planner, state, spec, choice):
    identity = planner.identities[spec["sku"]]
    stock = planner.identities[spec["support"]["post_sku"]]
    adapter = spec["adapter"]
    if identity["opensci_sku"] != spec["sku"] or identity["centre_height_mm"] != spec["centre_height_mm"]:
        raise TrialError("MOUNT_IDENTITY_MISMATCH")
    profile = stock["collision"]
    if adapter:
        if adapter["post_mm"] > stock["upper_thread_marked_depth_mm"]:
            raise TrialError("STUD_INSERTION_OVERRUN")
        profile = adjusted_post(stock, adapter["mount_mm"], identity["post_thread"])
        state.hardware(
            [dict(purpose="REPLACEMENT_STUD", quantity=1, **adapter)], [dict(purpose="ORIGINAL_STUD", quantity=1)]
        )
    elif stock["top_thread"] != identity["post_thread"]:
        raise TrialError("STUD_THREAD_MISMATCH")
    rod, top = _post_base(planner, state, spec, choice, profile)
    state.add(state.group + ".mount", spec["sku"], "EMPTY_MOUNT", top, rod, profile=identity["collision"])
    return dict(
        scope="EMPTY_ONLY",
        reference_sha256=spec["reference_sha256"],
        centre_mm=list(top.apply((0.0, 0.0, spec["centre_height_mm"]))),
        adapter=adapter,
    )


def on_receiver(planner, state, spec, choice, *, empty=False):
    args = spec["receiver"]
    receiver = args["receiver"]["opensci_sku"]
    if planner.identities[spec["sku"]] != args["identity"] or planner.identities[receiver] != args["receiver"]:
        raise TrialError("RECEIVER_IDENTITY_MISMATCH")
    snapshot = _local(planner, spec)
    if args["request"]["case_id"] != spec["case"]:
        raise TrialError("RECEIVER_CASE_MISMATCH")
    link = solve_receiver(**args)
    if link["pose"] is None:
        return _unattached(state, spec, snapshot, link=link)
    data = dict(link=link, scope="CONDITIONAL")
    if link["frame"] == "BOARD_TOP":
        if state.board.identity != receiver:
            raise TrialError("RECEIVER_BOARD_REQUIRED", sku=receiver)
        state.claim(state.group, [link["grid"]])
        parent = state.board_id
        transform = Pose((0.0, 0.0, 0.0))
    else:
        table = stage(planner, state, spec, choice)
        p = table["placement"]
        parent = state.group + ".stage"
        if p["stage_sku"] != receiver or table.get("adapter"):
            raise TrialError("UNAVAILABLE_STAGE")
        (tap,) = [t for t in table["output_taps"] if t["uv_mm"] == link["hole_uv_mm"]]
        if tap["uv_mm"] in choice.get("occupied_output_uv_mm", []):
            raise TrialError("OUTPUT_HOLE_OCCUPIED", tap=tap["key"])
        state.rows[parent]["used_taps"] = [tap["key"]]
        delta = p["body_offsets_mm"][p["axis_keys"][-1]]
        base = read_pose(state.rows[parent]["pose"])
        transform = Pose(add(base.position, tuple(delta)), base.rotation)
        data.update(stage=table, output_tap=tap)
    mount = transform.compose(read_pose(link["pose"]))
    screw = transform.compose(read_pose(link["screw_pose"]))
    state.hardware([dict(a, pose=coordinates(screw)) for a in link["accessories"]])
    data.update(screw_pose=coordinates(screw), mount_datum=coordinates(mount))
    if empty or snapshot["kind"] == "slot_head":
        state.add(state.group + ".mount", spec["sku"], "MOUNT" if empty else "EMPTY_MOUNT", mount, parent)
        data.update(scope="EMPTY_ONLY", local_digest=snapshot["digest"])
    else:
        data.update(_mount(state, spec, snapshot, parent, mount))
    return data


def local_only(planner, state, spec):
    return _unattached(state, spec, _local(planner, spec))
