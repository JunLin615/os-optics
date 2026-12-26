"""Place a reviewed two-ring stack in an empty carrier at an assumed axial setting."""

from math import isfinite

from .component_trials import TrialError
from .composition_layout import coordinates, envelope, read_pose
from .composition_mounts import _body_profile, _local, on_receiver
from .kernel.geometry import Pose

_ACTIONS = {"REMOVE_HOST_RETAINER", "ASSUMED_INSERTION", "ASSUMED_FASTENER", "STAGE", "RING_PAIR", "TRIAL_OPTIC"}


def _section(parameters, identity, result):
    """Use an entry datum along carrier +X. Keep both runouts clear of the change in bore."""
    p = {key: row["value"] for key, row in parameters.items()}
    if not all(type(x) in (int, float) and isfinite(x) for x in p.values()):
        raise TrialError("INVALID_RING_DIMENSION")
    entry, end = p["entry_x_mm"], p["transition_x_mm"]
    width, span = p["body_thickness_mm"], p["internal_span_mm"]
    margin, depth = p["end_reserve_mm"], p["insertion_mm"]
    if identity.get("body_thickness_mm", width) != width:
        raise TrialError("RING_DIMENSION_CONFLICT")
    if "body_thickness_mm" not in identity and parameters["body_thickness_mm"]["basis"] != "ASSUMED":
        raise TrialError("ASSUMED_BODY_REQUIRED")
    if any(parameters[k]["basis"] != "ASSUMED" for k in ("internal_span_mm", "end_reserve_mm")):
        raise TrialError("ASSUMED_SEAT_REQUIRED")
    for key in ("insertion_mm", "host_thread_span_mm", "external_thread_span_mm"):
        fact = parameters[key]
        if fact["basis"] != "DERIVED" or fact.get("uses_assumptions") is not True:
            raise TrialError("ASSUMED_THREAD_RANGE_REQUIRED", parameter=key)
    if not identity["optic_diameter_mm"] < p["major_mm"] < p["bore_mm"]:
        raise TrialError("ADAPTER_BORE_CONFLICT")
    front = entry + depth
    rear = front - width
    if not (margin > 0 and entry <= rear < front < end and depth == end - entry - margin):
        raise TrialError("ADAPTER_AXIAL_OVERRUN")
    if not (
        0 < p["external_thread_span_mm"] == width - 2 * margin
        and 0 < p["host_thread_span_mm"] == end - entry - 2 * margin
    ):
        raise TrialError("REFERENCE_THREAD_CONFLICT")
    fit = result["fit"]
    disc, left, right = result["placement"]["bodies"]
    if (
        [b["role"] for b in (disc, left, right)] != ["FLAT_DISC", "RING", "RING"]
        or not left["thickness_mm"] == right["thickness_mm"] == p["ring_mm"]
        or fit.get("span_mm", span) != span
        or not 0 < span <= width
    ):
        raise TrialError("ADAPTER_STACK_MISMATCH")
    for b in (disc, left, right):
        x, y, z = b["position_mm"]
        if y or z or abs(x) + b["thickness_mm"] / 2 > span / 2:
            raise TrialError("ADAPTER_STACK_OVERRUN")
    return dict(
        body_interval_mm=[rear, front],
        centre_x_mm=(rear + front) / 2,
        assumed_overlap_mm=[rear + margin, front - margin],
        recess_each_mm=(span - disc["thickness_mm"]) / 2 - p["ring_mm"],
        radial_envelope_margin_mm=(p["bore_mm"] - p["major_mm"]) / 2,
    )


def place(planner, state, spec, choice):
    if missing := _ACTIONS - set(choice.get("approve", [])):
        raise TrialError("APPROVAL_REQUIRED", actions=sorted(missing))
    host = planner.recipes[spec["host_recipe"]]
    sku = host["sku"]
    carrier = planner.identities[sku]["gimbal"]
    request, _ = planner.trials[sku].inputs(sku, host["case"])
    if (
        host["kind"] != "receiver"
        or host.get("stage") != spec["stage"]
        or request.get("pitch_deg", 0)
        or request.get("yaw_deg", 0)
        or carrier["retainer_count"] != 1
        or carrier.get("flat_back_interference")
    ):
        raise TrialError("FIXED_EMPTY_CARRIER_REQUIRED")
    snapshot = _local(planner, spec)
    result = snapshot["result"]
    stack = result["placement"]
    identity = planner.identities[spec["sku"]]
    if (
        stack["frame"] not in ("SPAN_MIDPOINT", "DISC_CENTER")
        or stack["host_sku"] != spec["sku"]
        or result["fit"].get("host_sku", sku) != sku
        or identity["external_thread"] != carrier["retainer_thread"]
    ):
        raise TrialError("ADAPTER_HOST_CONFLICT")
    parameters = spec["reference"]["parameters"]
    fit = _section(parameters, identity, result)
    hardware = result["design_bom"]["accessories"]
    if (
        len(hardware) != 1
        or hardware[0]["quantity"] != 2
        or hardware[0]["thickness_mm"] != parameters["ring_mm"]["value"]
    ):
        raise TrialError("RING_PAIR_REQUIRED")
    # Reuse the validated fixture connection without the former optical plane or retainer.
    data = on_receiver(planner, state, host, choice, empty=True)
    if data.pop("scope") != "EMPTY_ONLY" or "stage" not in data:
        raise TrialError("STAGE_SEAT_REQUIRED")
    data["host_digest"] = data.pop("local_digest")
    _, y, z = carrier["pivot_mm"]
    centre = read_pose(data["mount_datum"]).compose(Pose((fit["centre_x_mm"], y, z)))
    half = parameters["body_thickness_mm"]["value"] / 2
    r = parameters["major_mm"]["value"] / 2
    adapter = state.add(
        state.group + ".adapter",
        spec["sku"],
        "THREAD_ADAPTER",
        centre,
        state.group + ".mount",
        profile=envelope([-half, -r, -r, half, r, r]),
        basis="ASSUMED_SEATING",
    )
    world = [dict(b, **coordinates(centre.compose(read_pose(b)))) for b in stack["bodies"]]
    disc, left, right = world
    state.add(
        state.group + ".disc",
        None,
        disc["role"],
        read_pose(disc),
        adapter,
        profile=_body_profile(disc),
        basis="TRIAL_ONLY",
    )
    state.hardware(
        [dict(hardware[0], parent=adapter, poses=[coordinates(read_pose(r)) for r in (left, right)])],
        removed=[dict(role="SUPPLIED_RING", quantity=1, host_sku=sku)],
    )
    data.update(
        local_digest=snapshot["digest"],
        host_sku=sku,
        adapter_pose=coordinates(centre),
        trial_bodies=world,
        local_fit=result["fit"],
        reference_fit=fit,
        optical_path_status="UNVERIFIED",
        unverified=sorted(
            set(stack["warnings"] + data["link"]["warnings"])
            | {"ADAPTER_SEATING_UNVERIFIED", "THREAD_ENGAGEMENT_UNVERIFIED", "CLEAR_APERTURE_UNVERIFIED"}
        ),
    )
    return data
