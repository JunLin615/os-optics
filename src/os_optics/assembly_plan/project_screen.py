"""Place a reviewed upright panel at a fixed Project terminal, solving down from its front face."""

from math import dist, hypot

from .collision import Box, Cylinder, EPS_MM
from .component_trials import TrialError
from .composition_posts import _check_end
from .composition_receivers import endpoint, register
from .composition_support import support
from .composition_target import land
from .kernel.geometry import AXIS_NORM_TOL, PREVIEW_POSITION_TOL_MM, Pose, yaw_quaternion
from .project_fit import with_holder
from .reference_screen import _fixture, _vector, mount_panel


def _stud(post, projection):
    """Compare stock stud envelopes in the post shoulder frame, independent of rod length."""
    profile = post.collision
    if profile is None or profile.mode != "solid" or len(profile.bodies) != 2:
        raise TrialError("POST_STUD_GEOMETRY_REQUIRED")
    body, tip = profile.bodies
    if (not isinstance(body, Box) or abs(body.max_mm[2] - post.length_mm) > EPS_MM
            or not isinstance(tip, Cylinder) or tip.center_mm[:2] != (0, 0)
            or tip.extent()[0][2] >= post.length_mm or tip.extent()[0][2] < -EPS_MM
            or tip.extent()[1][2] < post.length_mm + projection - EPS_MM):
        raise TrialError("POST_STUD_GEOMETRY_REQUIRED")
    return tip.radius_mm, tip.extent()[1][2] - post.length_mm


def place(planner, state, spec, choice):
    target = endpoint(state, choice["observation"])
    if abs(target["axis"][2]) > AXIS_NORM_TOL:
        raise TrialError("HORIZONTAL_OPTICAL_AXIS_REQUIRED")
    sku, cfg = spec["sku"], spec["support"]
    panel = planner.identities[sku]
    post, holder = (planner.identities[cfg[k]] for k in ("post_sku", "holder_sku"))
    box, rise, stud, socket = _fixture(spec, post, holder, panel)
    u, v = _vector(choice.get("spot_yz_mm", [0, 0]), 2)

    # Reuse the reviewed front projections with the requested active area. The original spot,
    # its example diameter and the standalone fixture's board position do not constrain this pose.
    local = planner.component(sku).solve(
        sku, spec["case"], place=True, endpoint_mm=[0, 0, 0], spot_yz_mm=[u, v], beam_mm=target["diameter_mm"],
    )
    fit = local["result"]["fit"]
    radial = hypot(max(box[1] - u, u - box[4], 0), max(box[2] - rise - v, v + rise - box[5], 0))
    shadow = min(fit["shadow_margin_mm"], radial - target["diameter_mm"] / 2)
    if shadow <= 0:
        raise TrialError("FRONT_SHADOW_RISK")
    incoming = Pose(tuple(target["point_mm"]), yaw_quaternion(target["axis"][:2]))
    centre = incoming.apply(fit["centre_mm"])
    half = panel["screen_thickness_mm"] / 2

    def fit_support(current, parts, depth):
        chosen = parts["post_sku"]
        if chosen != cfg["post_sku"]:
            old = planner.catalog.member(cfg["post_sku"])
            new = _check_end(planner, spec, chosen, old.identity)
            if new.upper_tapped_thread != old.upper_tapped_thread or any(
                abs(a - b) > EPS_MM for a, b in zip(_stud(old, stud), _stud(new, stud), strict=True)
            ):
                raise TrialError("UNREVIEWED_STUD_PROJECTION")

        def place_at(draft, grid):
            rod, top = support(planner, draft, parts, grid, centre[:2], depth, post_rotation=incoming.rotation)
            panel_id, frame = mount_panel(
                draft, panel, rod, top, box, rise, post["top_thread"], socket, terminal_segments=target["segments"],
            )
            if dist(frame.apply((-half, u, v)), target["point_mm"]) > PREVIEW_POSITION_TOL_MM:
                raise TrialError("SCREEN_ENDPOINT_MISMATCH")
            front = frame.apply((-half, 0, 0))
            receiver = register(
                draft, target, panel_id, kind="SCREEN", front_mm=list(front), margin_mm=min(fit["edge_margin_mm"], shadow),
            )
            draft.hardware([dict(purpose="BOARD_FASTENING_SCREW", thread=draft.board.thread, quantity=1)])
            return dict(
                receiver=receiver, panel_centre_mm=list(frame.position), endpoint_mm=target["point_mm"],
                grid=grid, insertion_mm=depth, spot_yz_mm=[u, v], coverage_diameter_mm=target["diameter_mm"],
                edge_margin_mm=fit["edge_margin_mm"], shadow_margin_mm=shadow, socket_margin_mm=socket - stud,
                unverified=["INCLUDED_SUPPORT", "CLAMP_SOCKET", "THREAD_ENGAGEMENT", "FULL_BEAM", "LOAD"],
            )

        return land(planner, current, choice, parts, centre[:2], place_at)

    return with_holder(planner, state, choice, cfg, centre[2] - rise, fit_support)
