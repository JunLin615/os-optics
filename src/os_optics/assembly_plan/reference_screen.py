"""Independent upright screen study on a substituted post with an assumed drilled clamp."""

from math import dist

from .component_trials import TrialError
from .composition_layout import envelope
from .composition_mounts import _post_base
from .kernel.geometry import Pose, PREVIEW_POSITION_TOL_MM


def _vector(values, size):
    if not isinstance(values, list) or len(values) != size or any(type(v) not in (int, float) for v in values):
        raise TrialError("INVALID_SCREEN_DIMENSIONS")
    return values


def _fixture(spec, post, holder, panel):
    params = spec["reference"]["parameters"]

    def read(key, basis):
        fact = params[key]
        if fact["basis"] != basis or (basis == "DERIVED" and fact.get("uses_assumptions") is not True):
            raise TrialError("INVALID_SCREEN_BASIS", parameter=key)
        return fact["value"]

    width, height = panel["screen_size_mm"]
    if panel["kind"] != "OBSERVATION_SCREEN" or read("direction", "SELECTED") != "+X":
        raise TrialError("UNSUPPORTED_SCREEN_FACE")
    if (
        read("replacement_post_mm", "DOCUMENTED") != [post["diameter_mm"], post["length_mm"]]
        or read("clamp_thread", "ASSUMED") != post["top_thread"]
        or read("post_insertion_mm", "SELECTED") != spec["support"]["insertion_mm"]
    ):
        raise TrialError("SCREEN_SUPPORT_MISMATCH")
    x, y, rise = _vector(read("panel_offset_mm", "ASSUMED"), 3)
    box = _vector(read("clamp_bounds_mm", "ASSUMED"), 6)
    socket, stud, centre = (
        read("socket_depth_mm", "ASSUMED"),
        read("stud_projection_mm", "MEASURED"),
        read("panel_height_mm", "DERIVED"),
    )
    if any(type(v) not in (float, int) for v in (socket, stud, centre)):
        raise TrialError("INVALID_SCREEN_DIMENSIONS")
    gap = rise - height / 2
    if not (0 < stud < socket < gap and x == y == 0 and box[2] == 0 and gap < box[5] < rise
            and box[0] < -panel["screen_thickness_mm"] / 2 < panel["screen_thickness_mm"] / 2 < box[3]
            and -width / 2 <= box[1] < 0 < box[4] <= width / 2):
        raise TrialError("INVALID_SCREEN_SEAT")
    thread = post["top_thread"]
    if (not thread.startswith("M") or not thread[1:].isdigit()
            or int(thread[1:]) / 2 >= min(-box[0], -box[1], box[3], box[4])):
        raise TrialError("INVALID_SCREEN_SOCKET")
    if centre != holder["height_mm"] + post["length_mm"] - spec["support"]["insertion_mm"] + rise:
        raise TrialError("SCREEN_DATUM_MISMATCH")
    return box, rise, stud, socket


def mount_panel(state, panel, rod, top, box, rise, thread, socket, *, terminal_segments=()):
    """Attach the substitute clamp and panel in the post-top frame. Local +X points into the screen."""
    clamp = state.add(state.group + ".fixture", None, "REFERENCE_CLAMP", top, rod,
                      profile=envelope(box), thread=thread, socket_depth_mm=socket)
    w, h = (n / 2 for n in panel["screen_size_mm"])
    half = panel["screen_thickness_mm"] / 2
    frame = Pose(top.apply((0, 0, rise)), top.rotation)
    name = state.add(state.group + ".panel", panel["opensci_sku"], "OBSERVATION_SCREEN", frame, clamp,
                     profile=envelope([-half, -w, -h, half, w, h]), terminal_segments=terminal_segments)
    # The included hardware stays out of the placement. The selected post retains its original stud.
    state.hardware(removed=[dict(role=role, quantity=1) for role in ("INCLUDED_POST", "INCLUDED_CLAMP")])
    return name, frame


def place(planner, state, spec, choice):
    # Derive the endpoint from the selected grid. Never move an existing optical endpoint to make it fit.
    needed = {"SUBSTITUTE_POST", "REFERENCE_CLAMP", "STANDALONE_SPOT"}
    if missing := sorted(needed - set(choice.get("approve", []))):
        raise TrialError("APPROVAL_REQUIRED", actions=missing)
    if state.project:
        raise TrialError("SEPARATE_SCREEN_REQUIRES_BOARD_ONLY_PLAN")
    sku, cfg = spec["sku"], spec["support"]
    post, holder = (planner.identities[cfg[k]] for k in ("post_sku", "holder_sku"))
    panel = planner.identities[sku]
    box, rise, stud, socket = _fixture(spec, post, holder, panel)
    rod, top = _post_base(planner, state, spec, choice, post["collision"])
    centre = top.apply((0, 0, rise))
    engine = planner.trials[sku]
    req, _ = engine.inputs(sku, spec["case"])
    u, v = req["spot_yz_mm"]
    half = panel["screen_thickness_mm"] / 2
    endpoint = [centre[0] - half, centre[1] + u, centre[2] + v]
    if "target_endpoint_mm" in choice:
        target = _vector(choice["target_endpoint_mm"], 3)
        if dist(endpoint, target) > PREVIEW_POSITION_TOL_MM:
            raise TrialError("SCREEN_ENDPOINT_MISMATCH", calculated_mm=endpoint)
    local = engine.solve(sku, spec["case"], place=True, endpoint_mm=endpoint)
    fit = local["result"]["fit"]
    if dist(fit["centre_mm"], centre) > PREVIEW_POSITION_TOL_MM:
        raise TrialError("SCREEN_DATUM_MISMATCH")
    mount_panel(state, panel, rod, top, box, rise, post["top_thread"], socket)
    return dict(
        panel_centre_mm=list(centre), endpoint_mm=endpoint, reference_spot_digest=local["digest"],
        edge_margin_mm=fit["edge_margin_mm"], shadow_margin_mm=fit["shadow_margin_mm"],
        socket_margin_mm=socket - stud, direction=req["direction"], beam_mm=req["beam_mm"],
        unverified=["INCLUDED_SUPPORT", "CLAMP_SOCKET", "THREAD_ENGAGEMENT", "OPTICAL_PATH", "LOAD"],
    )
