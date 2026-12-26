"""Conditional local poses from an already checked interface, independent of any system Project."""

from math import isfinite, sqrt

from .kernel.geometry import IDENTITY, PREVIEW_POSITION_TOL_MM, Pose, snap_vec


def _body(role, position, rotation=IDENTITY, **details):
    if len(position) != 3 or not all(type(n) in (int, float) and isfinite(n) for n in position):
        raise ValueError("INVALID_PLACEMENT_DATUM")
    return dict(role=role, position_mm=list(position), quaternion_wxyz=list(rotation), **details)


def _pattern(part, fit):
    # U is +X. For an upright stage, V = N x U points down, and the outward normal is +Y.
    rotation = {"+Z": IDENTITY, "+Y": (sqrt(0.5), -sqrt(0.5), 0, 0)}.get(fit["normal"])
    if rotation is None:
        raise ValueError("UNSUPPORTED_OUTPUT_NORMAL")
    pose = Pose(tuple(fit["origin_mm"]), rotation)

    def project(u, v, height):
        return list(snap_vec(pose.apply((u, v, height))))

    return _body(
        "DETECTOR_ADAPTER",
        pose.position,
        pose.rotation,
        sku=part["opensci_sku"],
        holes_mm=[project(u, v, 0) for u, v in fit["hole_uv_mm"]],
        outer_face_mm=project(0, 0, part["overall_size_mm"][2]),
    )


def _slot(part, req, fit, stage):
    if stage["kind"] != "TRANSLATION_STAGE":
        raise ValueError("UNKNOWN_STAGE")
    x, y, z = stage["output_origin_mm"]
    u, v = req["hole_uv_mm"]
    return [
        _body("EMPTY_MOUNT", fit["mount_translation_mm"], sku=part["opensci_sku"]),
        _body(
            "SCREW_UNDER_HEAD",
            [x + u, y + v, z + req["underhead_mm"] - fit["insertion_mm"]],
            thread="M4",
            axis="-Z",
            length_mm=req["underhead_mm"],
            head_diameter_mm=req["head_diameter_mm"],
            head_height_mm=req["head_height_mm"],
        ),
    ]


def _pair_origin(part, evidence, fit, warnings):
    if part["kind"] == "THREAD_ADAPTER":
        return "SPAN_MIDPOINT", [0, 0, 0]
    # Span length alone does not locate a replacement pair in a rotation mount's frame.
    if "span_ends_x_mm" not in evidence:
        warnings.append("MOUNT_DATUM_UNVERIFIED")
        return "SPAN_MIDPOINT", [0, 0, 0]
    left, right = evidence["span_ends_x_mm"]
    if (
        not all(type(x) in (int, float) and isfinite(x) for x in (left, right))
        or abs(right - left - fit["span_mm"]) > PREVIEW_POSITION_TOL_MM
    ):
        raise ValueError("SPAN_DATUM_MISMATCH")
    return "MOUNT", [(left + right) / 2, 0, part["centre_height_mm"]]


def _discs(kind, part, req, evidence, fit, warnings):
    frame, rings = "MOUNT", []
    if kind == "ring_stack":
        frame, centre = "DISC_CENTER", [0, 0, 0]
        left, right = fit["ring_centres_mm"]
        # Both working faces touch the disc. The two tool slots face away from it.
        info = dict(model=req["ring_model"], thickness_mm=fit["ring_mm"])
        rings = [_body("RING", [left, 0, 0], (0, 0, 1, 0), **info), _body("RING", [right, 0, 0], **info)]
        warnings.extend(["ASSUMED_RING_PAIR", "ADAPTER_SEATING_UNVERIFIED", "THREAD_ENGAGEMENT_UNVERIFIED"])
    elif kind == "opposed_rings":
        frame, centre = _pair_origin(part, evidence, fit, warnings)
        for offset in fit["ring_centres_mm"]:
            rings.append(_body("RING", [centre[0] + offset, *centre[1:]], thickness_mm=fit["ring_mm"]))
        warnings.append("RING_TRAVEL_UNVERIFIED")
    else:
        centre = fit["centre_mm"]
        if kind == "flat_seat":
            x = fit["ring_face_x_mm"]
            h = part["lens_seat"]["ring_thickness_mm"]
            rings.append(_body("RING", [x - h / 2, *centre[1:]], thickness_mm=h))
            if washer := req["washer_mm"]:
                rings.append(_body("WASHER", [x + washer / 2, *centre[1:]], thickness_mm=washer))
            warnings.append("RING_TRAVEL_UNVERIFIED")
        elif kind == "jaw_contact" and req["thickness_mm"] not in evidence["contact_thicknesses_mm"]:
            warnings.append("JAW_CONTACT_UNVERIFIED")
    disc = _body("FLAT_DISC", centre, diameter_mm=req["diameter_mm"], thickness_mm=req["thickness_mm"])
    return frame, [disc, *rings]


def place_interface(entry, case, fit, stages):
    """Describe moving bodies relative to the named host. Discs and rings have axial direction +X."""
    part, kind, req = entry["identity"], entry["kind"], case["request"]
    warnings = ["FULL_BODY_INTERFERENCE_UNVERIFIED", "LOCK_AND_LOAD_UNVERIFIED"]
    if kind in ("stage_pattern", "slot_head"):
        frame, host = "STAGE", req["stage_sku"]
        if kind == "stage_pattern":
            bodies = [_pattern(part, fit)]
            warnings.append("DETECTOR_ATTACHMENT_UNVERIFIED")
        else:
            bodies = _slot(part, req, fit, stages[host])
            warnings.append("EMPTY_MOUNT_ONLY")
    elif kind == "screen_spot":
        frame, host = "ENDPOINT_FRAME", entry["sku"]
        bodies = [_body("SCREEN_PANEL", fit["centre_mm"], size_mm=part["screen_size_mm"],
                        thickness_mm=part["screen_thickness_mm"])]
        warnings.extend(["FRONT_SHADOW_BOUNDS_ONLY", "SUPPORT_NOT_PLACED"])
    elif kind == "cube_relief":
        frame, host = "MOUNT", entry["sku"]
        bodies = [_body("VIRTUAL_CUBE", [0, 0, fit["centre_height_mm"]], **req)]
        warnings.append("VIRTUAL_TEST_BLOCK_ONLY")
        if fit.get("model_version_conflict"):
            warnings.append("MODEL_VERSION_CONFLICT")
    else:
        host = entry["sku"]
        frame, bodies = _discs(kind, part, req, case["evidence"], fit, warnings)
    return dict(frame=frame, host_sku=host, bodies=bodies, warnings=warnings)
