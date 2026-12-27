"""Place a reviewed post, stepped holder and fork on one shared grid, then attach the selected load."""

from copy import deepcopy
from math import dist

from .component_accessory import bind_project, prepare as prepare_accessory
from .component_trials import TrialError
from .composition_layout import coordinates, envelope, read_pose
from .kernel import OPTIC_CHAIN_ROTATION
from .kernel.geometry import PREVIEW_DIRECTION_TOL, PREVIEW_POSITION_TOL_MM, Pose, q_mul, rotate, yaw_quaternion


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


def support_pair(post, holder, clamp, board, depth):
    """Apply the same mated insertion interval to both selection and placement."""
    pair = holder.paired(post, clamp)
    if (
        not pair
        or pair.clamp != clamp
        or post.diameter_mm != holder.post_diameter_mm
        or pair.base.thread != board.thread
        or not pair.insertion_min_mm <= depth <= pair.insertion_max_mm
    ):
        return None
    return pair


def support(planner, state, parts, hole, position, depth, *, profile=None, post_rotation=(1.0, 0.0, 0.0, 0.0)):
    """Use the paired holder interval including post relief, then verify slot and hole in board coordinates."""
    xy = state.grid(hole)
    post, holder, clamp = [planner.catalog.member(parts[k]) for k in ("post_sku", "holder_sku", "fork_sku")]
    pair = support_pair(post, holder, clamp, state.board, depth)
    if pair is None:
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
        Pose((*position, bottom), post_rotation),
        sleeve,
        profile=profile,
        insertion_mm=depth,
        insertion_range_mm=[pair.insertion_min_mm, pair.insertion_max_mm],
    )
    return rod, Pose((*position, bottom + post.length_mm), post_rotation)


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
    if "instance" in choice:
        from .composition_target import align, land
        from .project_fit import with_holder

        item = state.target(choice["instance"])
        original = engine.solve(
            spec["sku"], spec["case"], project=state.project, instance=choice["instance"],
            geometry_only="GEOMETRY_ONLY" in choice.get("approve", []),
        )
        req = original["case"]["request"]
        if state.rows[item]["sku"] != req["optic"]["sku"]:
            raise TrialError("OPTIC_IDENTITY_CHANGED")
        poses = original["result"]["poses"]
        shift = align(read_pose(poses["OPTIC"]), read_pose(state.rows[item]["pose"]))
        position = shift.compose(read_pose(poses["OPTIC_MOUNT"])).position

        def fit(current, parts, depth):
            conversion = None
            if parts["post_sku"] != req["post_sku"]:
                from .composition_posts import reselect_micro

                conversion = reselect_micro(planner, spec, req, parts["post_sku"])
            return land(
                planner, current, choice, parts, position[:2],
                lambda draft, grid: _micro_at(planner, draft, spec, original, shift, grid, item, parts, depth, conversion),
            )

        return with_holder(planner, state, choice, dict(req, fork_sku=req["clamp_sku"]), position[2], fit)
    original = engine.solve(spec["sku"], spec["case"])
    result = original["result"]
    bom = result["design_bom"]
    datum = next(p["sku"] for p in bom["parts"] if p["role"] == "BREADBOARD")
    board = planner.catalog.member(datum)
    from .kernel.resolve import _hole_xy

    old = _hole_xy(board, *result["board_hole"])
    hole = choice.get("grid", result["board_hole"])
    grid = state.grid(hole)
    shift = Pose((grid[0] - old[0], grid[1] - old[1], 0.0))
    return _micro_at(planner, state, spec, original, shift, hole)


def _micro_at(planner, state, spec, original, shift, hole, item=None, parts=None, depth=None, conversion=None):
    req = original["case"]["request"]
    result = original["result"]
    bom = result["design_bom"]
    poses = result["poses"]
    if depth is None:
        depth = result["insertion_depth_mm"]
    stem = shift.compose(read_pose(poses["POST"])).position
    stud = req["stud"]
    stud_fit = result["stud_fit"]
    if conversion is None:
        profile = adjusted_post(planner.identities[req["post_sku"]], stud["mount_insert_mm"], stud["mount_thread"])
    else:
        profile, margin = conversion
        stud_fit = dict(stud_fit, post_mark_margin_mm=margin)
    rod, top = support(
        planner,
        state,
        parts or dict(req, fork_sku=req["clamp_sku"]),
        hole,
        stem[:2],
        depth,
        profile=profile,
        post_rotation=shift.rotation,
    )
    mount = shift.compose(read_pose(poses["OPTIC_MOUNT"]))
    if dist(mount.position, top.position) > PREVIEW_POSITION_TOL_MM:
        raise TrialError("POST_TOP_MISMATCH")
    bore = (item, result["seat"]["clear_aperture_mm"] / 2) if item else None
    name = state.add(state.group + ".mount", spec["sku"], "OPTIC_MOUNT", mount, rod, bore=bore)
    if item:
        state.bind(item, name)
        optic = read_pose(state.rows[item]["pose"])
    else:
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
        scope="GEOMETRY_ONLY" if original.get("geometry_only") else "NOMINAL",
        seat=result["seat"],
        stud_fit=stud_fit,
        grid=hole,
        insertion_mm=depth,
        **(dict(target=item, optical_sku=req["optic"]["sku"], external_project=original["external_project"],
                ring=req["ring"], stud=stud) if item else {}),
        beam_height_mm=optic.position[2],
        optical_pose=coordinates(optic),
        local_digest=original["digest"],
        unverified=result["limits"],
    )


def accessory(planner, state, spec, choice):
    engine = planner.trials[spec["sku"]]
    entry, case = engine._select(spec["sku"], spec["case"])
    iris = entry["kind"] == "iris"
    target = pin = None
    if "instance" in choice:
        if not state.project:
            raise TrialError("PROJECT_REQUIRED")
        target = state.target(choice["instance"], role="COMPONENT" if iris else "OPTIC")
        case, pin = bind_project(entry, case, state.project, choice["instance"], planner.optical)
    elif case.get("project") and state.project:
        raise TrialError("SEPARATE_STOP_REQUIRES_BOARD_ONLY_PLAN")
    request = deepcopy(case["request"])
    if target and "RESELECT_SUPPORT" in choice.get("approve", []):
        # Only these two parts can be reselected. The fork, screws and every load interface stay pinned.
        request.pop("post_sku", None)
        request.pop("holder_sku", None)
    if "grid" in choice:
        if target:
            state.grid(choice["grid"])
        request["hole"] = choice["grid"]
    request.update(board_sku=state.board.identity, occupied=[list(h) for h in state.holes])
    solve = prepare_accessory(engine._mechanical, planner.optical, entry, dict(case, request=request))
    plan = solve(request)
    if target and "grid" not in choice:
        from .composition_target import land

        # The native planner knows the post centre and local fork fit. Only the shared layout can
        # check each reachable orientation against existing parts, reserved volumes and beam axes.
        p = plan["placement"]

        def place(draft, grid):
            try:
                selected = plan if grid == p["hole"] else solve(dict(request, hole=grid))
            except ValueError as exc:
                raise TrialError(str(exc)) from exc
            return _accessory_at(planner, draft, selected, target)

        result = land(planner, state, choice, p, p["post_top_mm"][:2], place)
    else:
        result = _accessory_at(planner, state, plan, target)
    if target:
        result["external_project"] = pin
    return result


def _accessory_at(planner, state, plan, target):
    p = plan["placement"]
    iris = "iris_sku" in p
    if target:
        row = state.rows[target]
        pose = read_pose(row["pose"])
        direction = rotate(pose.rotation, (0.0, 0.0, -1.0 if p.get("flipped") else 1.0))
        if (dist(pose.position, p["optic_mm"]) > PREVIEW_POSITION_TOL_MM
                or dist(direction, p["axis"]) > PREVIEW_DIRECTION_TOL
                or (not iris and row["sku"] != p["optical_sku"])):
            raise TrialError("PROJECT_PRESCRIPTION_MISMATCH")
    post = planner.identities[p["post_sku"]]
    profile = adjusted_post(post, p.get("stud_projection_mm", 0), post["upper_tapped_thread"])
    rod, top = support(planner, state, p, p["hole"], p["post_top_mm"][:2], p["insertion_mm"], profile=profile)
    if dist(top.position, p["post_top_mm"]) > PREVIEW_POSITION_TOL_MM:
        raise TrialError("POST_TOP_MISMATCH")
    q = yaw_quaternion(p["axis"][:2])
    axis = Pose(top.position, q)
    key = state.group
    if iris:
        parent = state.add(key + ".iris", p["iris_sku"], "IRIS_DIAPHRAGM", axis, rod,
                           opening_mm=p["opening_diameter_mm"], opening=(target, p))
    else:
        clamp = state.add(key + ".clamp", p["clamp_sku"], "TUBE_CLAMP", axis, rod, opening=(target, p))
        parent = state.add(key + ".tube", p["tube_sku"], "LENS_TUBE", Pose(tuple(p["tube_start_mm"]), q), clamp,
                           opening=(target, p))
    if target:
        state.bind(target, parent)
    elif not iris:
        if p["flipped"]:
            q = q_mul(q, (0.0, 0.0, 0.0, 1.0))  # Reverse the local optical axis about +Z.
        state.add(
            key + ".optic",
            p["optical_sku"],
            "OPTIC",
            Pose(tuple(p["optic_mm"]), q_mul(q, OPTIC_CHAIN_ROTATION)),
            parent,
            profile=_optic(planner, p["optical_sku"], {}),
        )
    state.hardware(
        plan["design_bom"]["accessories"], [dict(role="ORIGINAL_STUD", quantity=1, thread=post["top_thread"])]
    )
    result = dict(scope="NOMINAL", placement=p, mates=plan["mates"], unverified=plan["unverified"])
    if target:
        result.update(target=target, assumptions=plan["assumptions"])
    return result
