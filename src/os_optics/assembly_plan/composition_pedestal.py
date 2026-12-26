"""An unregistered four-hole reference base and a catalog post on a shared breadboard."""

from .component_trials import TrialError
from .composition import digest
from .composition_layout import outer
from .kernel.geometry import Pose

_CROSS = ((1, 0), (0, 1), (-1, 0), (0, -1))
_APPROVALS = {"REFERENCE_BASE", "ASSUMED_SCREWS"}


def _fasteners(ref, board, post, xy, centres):
    base, screw = ref["base"], ref["screw"]
    thread = screw["thread"]
    if thread != board.thread or thread != ref["post_lower_thread"] or thread != base["clearance_for"]:
        raise TrialError("PEDESTAL_THREAD_MISMATCH")
    length = screw["length_mm"]
    head, height = screw["head_mm"]
    bore, recess = base["bore_mm"], base["counterbore_mm"]
    seat = base["seat_mm"]
    thickness = base["height_mm"]
    depth = round(length - seat, 6)
    radial = board.pitch_mm - (post["diameter_mm"] + head) / 2
    if not (0 < screw["diameter_mm"] < bore < head < recess
            and 0 < height < thickness - seat and 0 < seat and radial > 0
            and 2 * board.pitch_mm + recess <= base["diameter_mm"]
            and 2 ** 0.5 * board.pitch_mm > head):
        raise TrialError("PEDESTAL_HEAD_INTERFERENCE")
    if not 0 < depth < min(board.underside_clearance_mm, ref["post_nominal_depth_mm"]):
        raise TrialError("PEDESTAL_NOMINAL_INSERTION")
    return dict(
        thread=thread, count=1 + len(centres), length_mm=length, head_diameter_height_mm=[head, height],
        insertion_mm=depth, nominal_post_margin_mm=round(ref["post_nominal_depth_mm"] - depth, 6),
        board_margin_mm=round(board.underside_clearance_mm - depth, 6),
        head_recess_mm=round(thickness - seat - height, 6), head_to_post_margin_mm=round(radial, 6),
        head_radial_margin_mm=round((recess - head) / 2, 6),
        shank_radial_margin_mm=round((bore - screw["diameter_mm"]) / 2, 6),
        center=dict(axis=[0, 0, 1], under_head_mm=[*xy, thickness - seat], tip_z_mm=round(thickness + depth, 6)),
        outer=dict(axis=[0, 0, -1], under_heads_mm=[[*p, seat] for p in centres], tip_z_mm=-depth),
    )


def pedestal(planner, state, spec, choice):
    """Use only the reviewed pairing. The centre screw enters the post, never the board."""
    missing = sorted(_APPROVALS - set(choice.get("approve", [])))
    if missing:
        raise TrialError("APPROVAL_REQUIRED", actions=missing)
    ref = spec.get("reference")
    if not isinstance(ref, dict) or digest(ref) != spec.get("reference_sha256"):
        raise TrialError("PEDESTAL_REFERENCE_MISMATCH")
    base = ref["base"]
    if base["kind"] != "FOUR_HOLE" or ref["excluded_variant"]["status"] != "rejected":
        raise TrialError("PEDESTAL_VARIANT_REJECTED")
    board = state.board
    plate = ref["boards"].get(board.identity)
    if not plate or digest(planner.identities[board.identity]) != plate["identity_sha256"]:
        raise TrialError("PEDESTAL_BOARD_MISMATCH")
    sku = spec["sku"]
    post = planner.identities.get(sku)
    if not post or post["kind"] != "POST" or digest(post) != ref["post_identity_sha256"]:
        raise TrialError("PEDESTAL_POST_MISMATCH")
    grid = choice.get("grid", plate["grid"])
    xy = state.grid(grid)
    holes = [[grid[0] + i, grid[1] + j] for i, j in _CROSS]
    centres = [state.grid(ij) for ij in holes]
    if base["pitch_mm"] != board.pitch_mm:
        raise TrialError("PEDESTAL_PITCH_MISMATCH")
    x, y = xy
    radius, z = base["diameter_mm"] / 2, base["height_mm"]
    if min(x, y, board.size_x_mm - x, board.size_y_mm - y) <= radius:
        raise TrialError("BOARD_EDGE")
    screws = _fasteners(ref, board, post, xy, centres)
    top = z + post["length_mm"]
    stud = round(top + ref["stud_protrusion_mm"], 6)
    if (top, stud) != (ref["support_top_mm"], ref["stud_top_mm"]):
        raise TrialError("PEDESTAL_HEIGHT_MISMATCH")
    key = state.group
    foot, frame = Pose((x, y, 0)), Pose((x, y, z))
    # Derive the simple round exterior only. The screw passages are checked above.
    profile = dict(mode="solid", quality="derived", bounds_mm=[-radius, -radius, 0, radius, radius, z],
                   bodies=[dict(id="b0", kind="cylinder", center_mm=[0, 0, z / 2], radius_mm=radius, height_mm=z)])
    # Explicit keepouts retain the full reference envelopes, including the narrower tip.
    for role, shape, pose in ((".base", profile, foot), (".post", post["collision"], frame)):
        bounds = outer(shape["bounds_mm"], pose)
        for _, mode, obstacle in state.boxes:
            if mode == "reserved" and all(bounds[k] < obstacle.bounds[k + 3] and obstacle.bounds[k] < bounds[k + 3]
                                          for k in range(3)):
                raise TrialError("INTER_GROUP_COLLISION", items=[key + role, obstacle.owner])
    state.claim(key, holes)
    support = state.add(key + ".base", None, "REFERENCE_BASE", foot, state.board_id, profile=profile,
                        reference_sha256=base["sha256"], registered=False, diameter_mm=2 * radius, height_mm=z)
    state.joints.extend(dict(child=support, parent=state.board_id, relation="BOARD_HOLE", grid=ij, group=key)
                        for ij in holes)
    state.add(key + ".post", sku, "POST", frame, support)
    state.hardware([dict(purpose=purpose, quantity=n, thread=screws["thread"], length_mm=screws["length_mm"],
                         basis="ASSUMED", supply_status="UNKNOWN")
                    for purpose, n in (("CENTRE_POST_SCREW", 1), ("BASE_BOARD_SCREW", len(holes)))])
    return dict(scope="REFERENCE_ONLY", reference_sha256=spec["reference_sha256"],
                placement=dict(board_sku=board.identity, grid=grid, holes=holes, base_mm=[x, y, 0],
                               post_mm=[x, y, z], support_top_mm=top, stud_top_mm=stud,
                               nominal_fasteners=screws, excluded_variant=ref["excluded_variant"]),
                unverified=["ACTUAL_SCREWS", "THREAD_ENGAGEMENT", "TOOL_ACCESS", "LOAD", "FULL_INTERFERENCE"])
