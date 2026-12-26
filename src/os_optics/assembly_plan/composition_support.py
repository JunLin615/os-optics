"""Place a reviewed post, stepped holder and fork on one shared grid, then attach the selected load."""

from copy import deepcopy
from math import dist

from .component_accessory import solve as solve_accessory
from .component_trials import TrialError
from .composition_layout import coordinates, envelope, read_pose
from .kernel import OPTIC_CHAIN_ROTATION
from .kernel.geometry import PREVIEW_POSITION_TOL_MM, Pose, q_mul, yaw_quaternion


def adjusted_post(identity, projection, thread=None):
    """Rebuild the exposed column after removing a removable stud. Never reuse its old projection."""
    profile = deepcopy(identity["collision"])
    body, stud = profile["bodies"]
    length = identity["length_mm"]
    if (
        not identity.get("top_stud_removable")
        or body["kind"] != "box"
        or stud["kind"] != "cylinder"
        or body["max_mm"][2] != length
        or stud["center_mm"][:2] != [0, 0]
    ):
        raise TrialError("POST_STUD_GEOMETRY_REQUIRED")
    profile.update(quality="derived", bodies=[body], bounds_mm=profile["bounds_mm"][:5] + [length + projection])
    if projection:
        profile["bodies"].append(
            dict(
                id="replacement",
                kind="cylinder",
                radius_mm=int(thread[1:]) / 2,
                height_mm=projection,
                center_mm=[0, 0, length + projection / 2],
            )
        )
    return profile


def support(planner, state, parts, hole, position, depth, *, profile=None):
    """Use the paired holder interval including post relief, then verify slot and hole in board coordinates."""
    xy = state.grid(hole)
    post, holder, clamp = [planner.catalog.member(parts[k]) for k in ("post_sku", "holder_sku", "fork_sku")]
    pair = holder.paired(post, clamp)
    if (
        not pair
        or pair.clamp != clamp
        or post.diameter_mm != holder.post_diameter_mm
        or pair.base.thread != state.board.thread
        or not pair.insertion_min_mm <= depth <= pair.insertion_max_mm
    ):
        raise TrialError("INCOMPATIBLE_SUPPORT")
    gap = dist(xy, position)
    if not pair.base.slot_start_mm - PREVIEW_POSITION_TOL_MM <= gap <= pair.base.slot_end_mm + PREVIEW_POSITION_TOL_MM:
        raise TrialError("SLOT_OUT_OF_REACH", offset_mm=gap)
    angle = yaw_quaternion(tuple((a - b) / gap for a, b in zip(xy, position)))
    base = Pose((*position, 0.0))
    bottom = holder.height_mm - depth
    if bottom < 0:
        raise TrialError("POST_BELOW_BOARD")
    key = state.group
    state.claim(key, [hole])
    fork = state.add(key + ".fork", clamp.identity, "FORK_CLAMP", Pose(base.position, angle), state.board_id, grid=hole)
    sleeve = state.add(key + ".holder", holder.identity, "POST_HOLDER", base, state.board_id)
    state.joints.append(dict(group=key, parent=fork, child=sleeve, relation="CLAMP_SHOULDER", slot_mm=gap))
    rod = state.add(
        key + ".post",
        post.identity,
        "POST",
        Pose((*position, bottom)),
        sleeve,
        profile=profile,
        insertion_mm=depth,
        insertion_range_mm=[pair.insertion_min_mm, pair.insertion_max_mm],
    )
    return rod, Pose((*position, bottom + post.length_mm))


def _optic(planner, sku, source):
    if source.get("source") == "synthetic_flat":
        radius = source["diameter_mm"] / 2
        return envelope([-radius, -radius, 0, radius, radius, source["thickness_mm"]])
    from ..local import load_public_catalog
    from .optics import mechanics_of

    product = load_public_catalog(planner.optical).get(sku)
    optic = mechanics_of(product)
    radius = optic.size_mm / 2
    return envelope([-radius, -radius, optic.axial_min_mm, radius, radius, optic.axial_max_mm])


def micro(planner, state, spec, choice):
    engine = planner.trials[spec["sku"]]
    original = engine.solve(spec["sku"], spec["case"])
    req = original["case"]["request"]
    result = original["result"]
    bom = result["design_bom"]
    poses = result["poses"]
    datum = next(p["sku"] for p in bom["parts"] if p["role"] == "BREADBOARD")
    board = planner.catalog.member(datum)
    from .kernel.resolve import _hole_xy

    old = _hole_xy(board, *result["board_hole"])
    hole = choice.get("grid", result["board_hole"])
    grid = state.grid(hole)
    shift = Pose((grid[0] - old[0], grid[1] - old[1], 0.0))
    stem = shift.compose(read_pose(poses["POST"])).position
    stud = req["stud"]
    profile = adjusted_post(planner.identities[req["post_sku"]], stud["mount_insert_mm"], stud["mount_thread"])
    rod, top = support(
        planner,
        state,
        dict(req, fork_sku=req["clamp_sku"]),
        hole,
        stem[:2],
        result["insertion_depth_mm"],
        profile=profile,
    )
    mount = shift.compose(read_pose(poses["OPTIC_MOUNT"]))
    if dist(mount.position, top.position) > PREVIEW_POSITION_TOL_MM:
        raise TrialError("POST_TOP_MISMATCH")
    name = state.add(state.group + ".mount", spec["sku"], "OPTIC_MOUNT", mount, rod)
    optic = shift.compose(read_pose(poses["OPTIC"]))
    identity = req["optic"].get("sku")
    state.add(
        state.group + ".optic",
        identity if req["optic"]["source"] == "catalog" else None,
        "OPTIC",
        optic,
        name,
        profile=_optic(planner, identity, req["optic"]),
        basis=req["optic"],
    )
    state.hardware(bom["accessories"], bom["removed"])
    return dict(
        scope="NOMINAL",
        seat=result["seat"],
        stud_fit=result["stud_fit"],
        grid=hole,
        insertion_mm=result["insertion_depth_mm"],
        beam_height_mm=optic.position[2],
        optical_pose=coordinates(optic),
        local_digest=original["digest"],
        unverified=result["limits"],
    )


def accessory(planner, state, spec, choice):
    engine = planner.trials[spec["sku"]]
    entry, case = engine._select(spec["sku"], spec["case"])
    request, project = engine.inputs(spec["sku"], spec["case"])
    iris = entry["kind"] == "iris"
    if project and state.project:
        # The native plan is immutable. Never create a second copy of an existing optical instance.
        raise TrialError("SEPARATE_STOP_REQUIRES_BOARD_ONLY_PLAN")
    if "grid" in choice:
        request["hole"] = choice["grid"]
    request.update(board_sku=state.board.identity, occupied=[list(h) for h in state.holes])
    plan = solve_accessory(engine._mechanical, planner.optical, entry, dict(case, request=request), request)
    p = plan["placement"]
    post = planner.identities[p["post_sku"]]
    profile = adjusted_post(post, p.get("stud_projection_mm", 0), post["upper_tapped_thread"])
    rod, top = support(planner, state, p, p["hole"], p["post_top_mm"][:2], p["insertion_mm"], profile=profile)
    if dist(top.position, p["post_top_mm"]) > PREVIEW_POSITION_TOL_MM:
        raise TrialError("POST_TOP_MISMATCH")
    q = yaw_quaternion(p["axis"][:2])
    axis = Pose(top.position, q)
    key = state.group
    if iris:
        state.add(key + ".iris", p["iris_sku"], "IRIS_DIAPHRAGM", axis, rod, opening_mm=p["opening_diameter_mm"])
    else:
        clamp = state.add(key + ".clamp", p["clamp_sku"], "TUBE_CLAMP", axis, rod)
        tube = state.add(key + ".tube", p["tube_sku"], "LENS_TUBE", Pose(tuple(p["tube_start_mm"]), q), clamp)
        if p["flipped"]:
            q = q_mul(q, (0.0, 0.0, 0.0, 1.0))  # Reverse the local optical axis about +Z.
        state.add(
            key + ".optic",
            p["optical_sku"],
            "OPTIC",
            Pose(tuple(p["optic_mm"]), q_mul(q, OPTIC_CHAIN_ROTATION)),
            tube,
            profile=_optic(planner, p["optical_sku"], {}),
        )
    state.hardware(
        plan["design_bom"]["accessories"], [dict(role="ORIGINAL_STUD", quantity=1, thread=post["top_thread"])]
    )
    return dict(scope="NOMINAL", placement=p, mates=plan["mates"], unverified=plan["unverified"])
