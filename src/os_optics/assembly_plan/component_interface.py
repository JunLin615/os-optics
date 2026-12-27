"""Recompute one reviewed mechanical interface. No inferred support chain or purchase eligibility."""

import re
from math import hypot, isfinite

KINDS = (
    "flat_seat", "reference_disc", "opposed_rings", "jaw_contact", "stage_pattern", "cube_relief", "slot_head",
    "ring_stack", "screen_spot",
)
SCOPE = "INTERFACE_ONLY"
PLACED = "LOCAL_PLACEMENT"
VARIABLE_THICKNESS = ("flat_seat", "opposed_rings", "jaw_contact", "ring_stack")
PROJECT_KINDS = (*VARIABLE_THICKNESS, "reference_disc")
_CONTACT_TOLERANCE_MM = 1e-6
_RECESS_DIGITS = 9
#: The catalog rounds cube intrusion to the nearest micrometre. Allow half a step.
_INTRUSION_TOLERANCE_MM = 0.0005


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _length(value):
    _require(type(value) in (float, int) and isfinite(value) and value > 0, "EXPECTED_POSITIVE_LENGTH")
    return value


def with_thickness(kind, case, thickness_mm):
    """Change only an explicit trial dimension. Never reuse the original contact claim at another thickness."""
    _require(kind in VARIABLE_THICKNESS, "FIXED_INTERFACE_GEOMETRY")
    request = case["request"]
    if _length(thickness_mm) == request["thickness_mm"]:
        return case
    if kind == "ring_stack":
        return dict(case, request=dict(request, thickness_mm=thickness_mm))
    return dict(
        case,
        request=dict(request, thickness_mm=thickness_mm),
        conditions=["Nominal flat disc at the requested thickness. Keep the reference hardware and orientation."],
    )


def _flat(part, req, evidence):
    from .kernel.lens_seat import flat_lens_fit
    from .mechanical.model import LensSeatV1

    _require(part["kind"] == "MOUNT" and part["mount_kind"] == "FIXED", "FIXED_MOUNT_REQUIRED")
    seat = LensSeatV1.model_validate(part["lens_seat"])
    _require(req["ring"] == evidence["ring"] and req["ring"] in ("supplied", "replacement"), "WRONG_RETAINER")
    _require(type(req["washer_mm"]) in (int, float), "INVALID_WASHER")
    error, pose = flat_lens_fit(seat, req["diameter_mm"], req["thickness_mm"], washer_mm=req["washer_mm"])
    if error:
        raise ValueError(error)
    _require(pose["remaining_mm"] >= 0, "OPTIC_TOO_THICK")
    pose["clear_aperture_mm"] = min(pose["clear_aperture_mm"], part["holds"]["clear_aperture_mm"])
    pose["centre_mm"] = [pose["shoulder_x_mm"] - req["thickness_mm"] / 2, 0, part["centre_height_mm"]]
    return pose


def _reference(part, req, evidence):
    _require(part["kind"] == "MOUNT" and part["mount_kind"] == "ROTATION", "ROTATION_MOUNT_REQUIRED")
    ref = part["rotation_reference"]
    left, right = evidence["contact_x_mm"]
    _require(req["diameter_mm"] == ref["optic_diameter_mm"], "SIZE_MISMATCH")
    _require(abs(right - left - req["thickness_mm"]) <= _CONTACT_TOLERANCE_MM, "CONTACT_PLANES_MISMATCH")
    return dict(
        contact_x_mm=[left, right],
        centre_mm=[(left + right) / 2, 0, part["centre_height_mm"]],
        radial_margin_mm=evidence.get("radial_margin_mm"),
    )


def _rings(part, req, evidence):
    if part["kind"] == "THREAD_ADAPTER":
        diameter, span = part["optic_diameter_mm"], part["body_thickness_mm"]
        _require(part["retaining_ring_count"] == 2 and req["ring"] == "drawing_pair", "PAIR_REQUIRED")
    else:
        _require(part["kind"] == "MOUNT" and part["mount_kind"] == "ROTATION", "ROTATION_MOUNT_REQUIRED")
        diameter = part["rotation_reference"]["optic_diameter_mm"]
        span = _length(evidence["span_mm"])
        _require(req["ring"] == "replacement_pair", "REPLACEMENT_PAIR_REQUIRED")
    _require(req["ring_count"] == 2 and req["diameter_mm"] == diameter, "PAIR_SIZE_MISMATCH")
    _require(_length(evidence["opening_mm"]) < diameter, "NO_RADIAL_OVERLAP")
    t, h = req["thickness_mm"], _length(evidence["ring_mm"])
    _require(t <= span - 2 * h, "AXIAL_OVERRUN")
    margin = round((span - 2 * h - t) / 2, _RECESS_DIGITS)
    centre = (t + h) / 2
    return dict(
        axis_origin="SPAN_MIDPOINT",
        span_mm=span,
        ring_mm=h,
        disc_faces_mm=[-t / 2, t / 2],
        ring_centres_mm=[-centre, centre],
        recess_each_mm=margin,
        flush_limit_mm=span - 2 * h,
    )


def _stack(part, req, evidence, accessories):
    """An assumed pair describes required space, independently of any available adapter span."""
    _require(
        part["kind"] == "THREAD_ADAPTER"
        and set(req) == {"diameter_mm", "thickness_mm", "host_sku", "host_thread", "ring_model",
                         "ring_thread", "ring_count"}
        and req["host_sku"] == evidence["host_sku"]
        and req["host_thread"] == evidence["host_thread"] == part["external_thread"]
        and _length(req["diameter_mm"]) == part["optic_diameter_mm"]
        and len(accessories) == 1,
        "STACK_INTERFACE_MISMATCH",
    )
    ring = accessories[0]
    _require(
        ring["purpose"] == "ASSUMED_RING" and req["ring_model"] == ring["model"]
        and req["ring_thread"] == ring["thread"] == part["internal_thread"]
        and req["ring_count"] == ring["quantity"] == 2,
        "STACK_RING_MISMATCH",
    )
    t, h = _length(req["thickness_mm"]), _length(ring["thickness_mm"])
    opening = _length(evidence["opening_mm"])
    inner, outer = map(_length, evidence["land_diameters_mm"])
    land = (min(req["diameter_mm"], outer) - inner) / 2
    _require(opening <= inner and land > 0, "NO_RADIAL_OVERLAP")
    needed = _length(t + 2 * h)
    if part.get("body_thickness_mm") is not None:
        _require(needed <= part["body_thickness_mm"], "AXIAL_OVERRUN")
    centre = (t + h) / 2
    return dict(
        interface_status="NOMINAL_ONLY", host_sku=req["host_sku"], host_thread=req["host_thread"],
        ring_thread=req["ring_thread"], required_span_mm=needed, ring_mm=h,
        disc_faces_mm=[-t / 2, t / 2], ring_centres_mm=[-centre, centre],
        radial_land_mm=land, ring_opening_mm=opening,
    )


def _vector(value, size):
    _require(
        isinstance(value, (list, tuple)) and len(value) == size
        and all(type(x) in (int, float) and isfinite(x) for x in value),
        "INVALID_SCREEN_VECTOR",
    )
    return value


def _screen_spot(part, req, evidence):
    """A circular footprint incident along +X. Test the whole spot against the front projections."""
    _require(
        part["kind"] == "OBSERVATION_SCREEN"
        and set(req) == {"endpoint_mm", "spot_yz_mm", "beam_mm", "direction"}
        and req["direction"] == "+X", "SCREEN_REQUIRED",
    )
    x, y, z = _vector(req["endpoint_mm"], 3)
    u, v = _vector(req["spot_yz_mm"], 2)
    radius = _length(req["beam_mm"]) / 2
    width, height = part["screen_size_mm"]
    edge = min(width / 2 - abs(u), height / 2 - abs(v)) - radius
    _require(edge >= 0, "SPOT_OUTSIDE_SCREEN")
    boxes = evidence["front_shadow_yz_bounds_mm"]
    _require(isinstance(boxes, dict) and boxes, "SCREEN_SHADOW_REQUIRED")
    margins = {}
    for key, (low, high) in boxes.items():
        y0, z0 = _vector(low, 2)
        y1, z1 = _vector(high, 2)
        _require(y0 <= y1 and z0 <= z1, "INVALID_SCREEN_SHADOW")
        margins[key] = hypot(max(y0 - u, u - y1, 0), max(z0 - v, v - z1, 0)) - radius
    closest = min(margins, key=margins.get)
    _require(margins[closest] > 0, "FRONT_SHADOW_RISK")
    front = [x, y - u, z - v]
    centre = [x + part["screen_thickness_mm"] / 2, *front[1:]]
    return dict(
        front_center_mm=_vector(front, 3), centre_mm=_vector(centre, 3),
        edge_margin_mm=edge, shadow_margin_mm=margins[closest], nearest_shadow=closest,
        shadow_basis="REVIEWED_FRONT_BOUNDS", support_status="NOT_PLACED",
    )


def _jaw(part, req, evidence, *, place):
    _require(part["kind"] == "MOUNT" and part["mount_kind"] == "SELF_CENTERING", "JAW_MOUNT_REQUIRED")
    jaw = part["self_centering"]
    d, t = req["diameter_mm"], req["thickness_mm"]
    _require(
        jaw["diameter_min_mm"] <= d <= jaw["diameter_max_mm"] and d == evidence["diameter_mm"],
        "UNREVIEWED_CLAMP_DIAMETER",
    )
    arms = evidence["arms"]
    _require(len(arms) == 3 and set(arms) == {j["body_key"] for j in jaw["jaws"]}, "MISSING_JAW")
    shoulder = evidence["shoulder_x_mm"]
    _require(all(abs(a["stem_axial_mm"][1] - shoulder) <= _CONTACT_TOLERANCE_MM for a in arms.values()),
             "JAW_SHOULDER_MISMATCH")
    limit = round(shoulder - max(v["stem_axial_mm"][0] for v in arms.values()), 6)
    _require(t <= limit, "ARM_INTERFERENCE")
    _require(place or t in evidence["contact_thicknesses_mm"], "UNREVIEWED_CONTACT")
    angles = {k: v["angle_deg"] for k, v in arms.items()}
    aperture = {}
    # A cylindrical gauge on the loaded jaw setting is valid only at that setting. Never
    # promote the body bore or transfer the result to other disc thicknesses.
    if "axial_gauge" in evidence:
        probe = evidence["axial_gauge"]
        _require(isinstance(probe, dict) and probe.get("jaw_angles_deg") == angles
                 and probe.get("shoulder_x_mm") == shoulder and probe.get("diameter_mm") == d
                 and probe.get("thickness_mm") in evidence["contact_thicknesses_mm"]
                 and probe.get("scope") == "FULL_MOUNT_FIXED_JAWS"
                 and probe.get("clear_hits") == 0 and type(probe.get("clear_hits")) is int
                 and type(probe.get("blocked_hits")) is int and probe["blocked_hits"] > 0,
                 "INVALID_JAW_GAUGE")
        clear = _length(probe.get("clear_diameter_mm"))
        _require(clear < _length(probe.get("blocked_diameter_mm")) <= d, "INVALID_JAW_GAUGE")
        if t == probe["thickness_mm"]:
            aperture = dict(verified_bore_mm=clear)
    return dict(
        centre_mm=[shoulder - t / 2, *jaw["optic_axis_origin_mm"][1:]],
        shoulder_x_mm=shoulder,
        local_limit_mm=limit,
        remaining_mm=round(limit - t, 6),
        jaw_angles_deg=angles,
        **aperture,
    )


def _pattern(part, req, stages):
    from .kernel.translation_stage import stage_m6_indices, stage_taps

    _require(part["kind"] == "DETECTOR_ADAPTER", "DETECTOR_ADAPTER_REQUIRED")
    stage = stages.get(req["stage_sku"])
    _require(stage is not None and stage["kind"] == "TRANSLATION_STAGE", "UNKNOWN_STAGE")
    _require(part["stage_clearance_diameter_mm"] >= 6, "STAGE_THREAD_MISMATCH")
    x, y = part["mounting_pitch_mm"]
    holes = [[i * x / 2, j * y / 2] for i in (-1, 1) for j in (-1, 1)]
    taps = stage_taps(stage.get("output_taps"), stage.get("output_taps_uv_mm"), stage.get("output_thread"))
    stage_m6_indices(taps, holes)
    return dict(
        stage_sku=req["stage_sku"],
        hole_uv_mm=holes,
        origin_mm=stage["output_origin_mm"],
        normal=stage["output_normal"],
        radial_clearance_mm=(part["stage_clearance_diameter_mm"] - 6) / 2,
        detector_attachment="UNVERIFIED",
    )


def _cube_reference(part, req, evidence):
    """Only pinned case evidence can select one virtual study of a quarantined model."""
    if not part["cube_seat"]["model_version_conflict"]:
        return {}
    ref = evidence.get("selected_reference")
    profile = part.get("collision", {})
    _require(
        isinstance(ref, dict)
        and profile.get("mode") == "unverified"
        and profile.get("quality") == "quarantined"
        and ref.get("scope") == "VIRTUAL_ONLY"
        and ref.get("sku") == part["opensci_sku"]
        and ref.get("tested_request") == req
        and isinstance(ref.get("source_sha256"), str)
        and re.fullmatch("[a-f0-9]{64}", ref["source_sha256"]),
        "CUBE_SEAT_CONFLICT",
    )
    return dict(model_version_conflict=True, reference_sha256=ref["source_sha256"])


def _cube(part, req, evidence):
    _require(part["kind"] == "MOUNT" and part["mount_kind"] == "CUBE_PLATFORM", "CUBE_PLATFORM_REQUIRED")
    side = _length(req["edge_mm"])
    bevel = _length(req["bottom_bevel_mm"])
    _require(
        req["edge"] == "BOTTOM_NEGATIVE_Y" and side == part["holds"]["size_mm"] and bevel < side,
        "CUBE_ORIENTATION_OR_SIZE",
    )
    seat = part["cube_seat"]
    reference = _cube_reference(part, req, evidence)
    _require(seat.get("groove_width_mm") is not None and seat["groove_width_mm"] >= side, "CUBE_SEAT_CONFLICT")
    # In a centred YZ section a 45 degree bottom chamfer loses one mm of relief per
    # mm of height. Vertical edge chamfers do not relieve a boss at mid-face.
    height = _length(evidence["boss_height_mm"])
    intrusion = _length(evidence["boss_tip_y_mm"] + side / 2)
    _require(abs(intrusion - seat["intrusion_mm"]) <= _INTRUSION_TOLERANCE_MM, "BOSS_DATUM_MISMATCH")
    margin = round(max(0, bevel - height) - intrusion, 6)
    _require(margin > 0, "BOSS_INTERFERENCE")
    _require(bevel == evidence["tested_bevel_mm"] and evidence["interior_hits"] == 0, "UNREVIEWED_BEVEL")
    return dict(
        centred_threshold_mm=round(height + intrusion, 6),
        boss_margin_y_mm=margin,
        centre_height_mm=seat["support_height_mm"] + side / 2,
        shape="VIRTUAL_CUBE",
        floor_contact_mm2=_length(evidence["floor_contact_mm2"]),
        **reference,
    )


def _slot(part, req, evidence, stages):
    _require(part["kind"] == "MOUNT" and part["gimbal"]["slot_fastener"] == "M4", "M4_SLOT_REQUIRED")
    stage = stages.get(req["stage_sku"])
    _require(
        stage
        and stage["output_normal"] == "+Z"
        and any(
            tap["uv_mm"] == req["hole_uv_mm"] and tap["thread"] in ("M4", "M4-6H")
            for tap in stage.get("output_taps", [])
        ),
        "STAGE_THREAD_MISMATCH",
    )
    _require(req == evidence["tested_request"] and evidence["interior_hits"] == 0, "UNREVIEWED_SLOT_POSE")
    _length(req["head_diameter_mm"])
    _length(req["head_height_mm"])
    width = part["gimbal"]["slot_width_mm"]
    insertion = _length(req["underhead_mm"]) - _length(evidence["wall_mm"])
    _require(width > 4 and 0 < insertion <= _length(evidence["bore_span_mm"]), "INVALID_SLOT_CLEARANCE")
    return dict(
        shank_margin_mm=round((width - 4) / 2, 6),
        insertion_mm=round(insertion, 6),
        head_gap_mm=_length(evidence["head_gap_mm"]),
        base_contact_mm2=_length(evidence["base_contact_mm2"]),
        mount_translation_mm=evidence["translation_mm"],
        optic_seating="NOT_CHECKED",
    )


def solve(entry, case, stages, *, place=False, optic=None):
    """Recompute the selected, digest-bound interface without inferring neighboring hardware."""
    kind, part, req = entry["kind"], entry["identity"], case["request"]
    evidence = case["evidence"]
    _require(
        case.get("geometry_status") == SCOPE
        and case.get("optical_path_status") == "UNVERIFIED"
        and case.get("project") is None
        and isinstance(evidence, dict)
        and all(isinstance(case.get(k), list) and case[k] for k in ("conditions", "exclusions")),
        "INTERFACE_SCOPE_REQUIRED",
    )
    parts = [dict(role=part["kind"], sku=entry["sku"], quantity=1)]
    if kind == "ring_stack":
        fit = _stack(part, req, evidence, case.get("required_accessories", []))
    elif kind == "screen_spot":
        fit = _screen_spot(part, req, evidence)
    elif kind == "slot_head":
        _require(
            set(req)
            == {"stage_sku", "hole_uv_mm", "slot_offset_x_mm", "underhead_mm", "head_diameter_mm", "head_height_mm"},
            "SLOT_ONLY",
        )
        fit = _slot(part, req, evidence, stages)
        parts.append(dict(role="TRANSLATION_STAGE", sku=req["stage_sku"], quantity=1))
    elif kind == "cube_relief":
        _require(set(req) == {"edge_mm", "edge", "bottom_bevel_mm"}, "CUBE_ONLY")
        fit = _cube(part, req, evidence)
    elif kind == "stage_pattern":
        _require(set(req) == {"stage_sku"}, "STAGE_ONLY")
        fit = _pattern(part, req, stages)
        parts.append(dict(role="TRANSLATION_STAGE", sku=req["stage_sku"], quantity=1))
    else:
        _length(req["diameter_mm"])
        _length(req["thickness_mm"])
        extra = {"flat_seat": {"ring", "washer_mm"}, "opposed_rings": {"ring", "ring_count"}}
        _require(set(req) == {"diameter_mm", "thickness_mm"} | extra.get(kind, set()), "UNSUPPORTED_INTERFACE_INPUT")
        if kind == "jaw_contact":
            fit = _jaw(part, req, evidence, place=place)
        else:
            compute = {"flat_seat": _flat, "reference_disc": _reference, "opposed_rings": _rings}[kind]
            fit = compute(part, req, evidence)
    if optic is not None:
        _require(
            kind in PROJECT_KINDS
            and optic["diameter_mm"] == req["diameter_mm"]
            and optic["thickness_mm"] == req["thickness_mm"],
            "PROJECT_OPTIC_MISMATCH",
        )
        source = "geometry_only" if optic.get("geometry_only") else "catalog"
        parts.append(dict(role="OPTIC", sku=optic["optical_sku"], instance=optic["instance"], quantity=1, source=source))
    result = dict(
        scope=SCOPE,
        status="INCOMPLETE",
        geometry_status=SCOPE,
        optical_path_status="UNVERIFIED",
        collision_status="NOT_RUN",
        fit=fit,
        physical_fit="UNVERIFIED",
        design_bom=dict(parts=parts, accessories=case.get("required_accessories", [])),
        purchase_bom=[],
    )
    if place:
        from .component_placement import place_interface

        result.update(
            scope=PLACED, geometry_status="CONDITIONAL",
            placement=place_interface(entry, case, fit, stages),
        )
        if optic is not None:
            disc = result["placement"]["bodies"][0]
            disc.update(sku=optic["optical_sku"], instance=optic["instance"])
    return result
