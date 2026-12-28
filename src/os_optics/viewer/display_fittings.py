"""Place movable display-only hardware in the verified part frame; never mutate shared assets."""

from dataclasses import replace

import numpy as np

from ..assembly_plan import glb
from .assembly import _metric_thread_diameter
from .display_geometry import BOUNDS_TOLERANCE_MM as TOL
from .model import quat_matrix
from .tube_clamp import _place, _primitives

# Chamfered and slotted rims need not sample both diametral extremes.
_RIM_TOL = .05
_REPLACEMENT_RING_RGB = (.19, .2, .22)


def _fallback(reason):
    return (), {"display_fallback": reason}


def _move(mesh, delta):
    return replace(mesh, positions=mesh.positions + delta)


def _annulus(x, length, centre, inner, outer):
    return glb.Primitive("CYLINDER", "METAL", axis="x", base_mm=(x, 0., centre), length_mm=length,
                         inner_radius_mm=inner, radius_mm=outer)


def _ring(mesh, centre, bore, diameter, thickness=None):
    x, y, z = mesh.positions.T
    r = np.hypot(y, z - centre)
    return (abs(y.max() + y.min()) <= _RIM_TOL and abs(z.max() + z.min() - 2 * centre) <= _RIM_TOL
            and abs(r.min() - bore / 2) <= TOL and r.max() >= diameter / 2 - TOL
            and (thickness is None or abs(np.ptp(x) - thickness) <= TOL))


def fit_ring(meshes, identity, fit, replacement=None):
    """Translate only the unique retainer bearing on the solved front face."""
    centre = identity["centre_height_mm"]
    if "plate_front_x_mm" in fit:
        face = fit["plate_front_x_mm"]
        diameter = identity["holds"]["size_mm"]
        aperture = identity["holds"].get("clear_aperture_mm")
        if not aperture or replacement is not None:
            return _fallback("retainer dimensions are unavailable for this plate")

        def matches(m):
            # Rear stop and carrier can have a similar bore, but do not sit ahead of the seat.
            radius = np.hypot(m.positions[:, 1], m.positions[:, 2] - centre)
            bore = 2 * radius.min()
            return (aperture - TOL <= bore < diameter
                    and m.positions[:, 0].max() < fit["seat_stop_x_mm"] - TOL
                    and _ring(m, centre, bore, diameter))
    elif "ring_face_x_mm" in fit:
        face = fit["ring_face_x_mm"]
        seat = identity["lens_seat"]
        thickness = face - fit["ring_outer_x_mm"]
        if replacement is not None and (not replacement.get("throat_mm")
                                        or abs(replacement.get("thickness_mm", 0) - thickness) > TOL):
            return _fallback("display ring is not the selected ring")

        def matches(m):
            bores = [seat["ring_bore_mm"]]
            if replacement:
                bores.append(replacement["throat_mm"])
            return any(_ring(m, centre, bore, seat["trial_diameter_mm"], seat["ring_thickness_mm"]) for bore in bores)
    else:
        return _fallback("seat contact is unresolved")
    matches_at = [i for i, m in enumerate(meshes) if matches(m)]
    if len(matches_at) != 1 or len(meshes) < 2:
        return _fallback("cannot isolate the retaining ring at the selected seat")
    index, = matches_at
    ring = meshes[index]
    shift = float(face - ring.positions[:, 0].max())
    changes = {"display_ring_shift_mm": shift, "motion_basis": "preview_estimate"}
    if replacement is not None:
        outer = replacement.get("outer_mm", seat["trial_diameter_mm"]) / 2
        inner = replacement["throat_mm"] / 2
        if not 0 < inner < outer:
            return _fallback("invalid replacement ring aperture")
        ring, = _primitives((_annulus(face - thickness, thickness, centre, inner, outer),), ring.rgb)
        changes["display_ring"] = "replacement_preview_estimate"
    else:
        if "ring_outer_x_mm" in fit and abs(np.ptp(ring.positions[:, 0]) - thickness) > TOL:
            return _fallback("retainer thickness does not match solved span")
        ring = _move(ring, [shift, 0., 0.])
    return meshes[:index] + (ring,) + meshes[index + 1:], changes


def fit_mirror_rings(meshes, identity, selected):
    """Neutral shell only. Both estimated retainers are drawn at their computed contact planes."""
    rings = []
    for key in ("FRONT_RETAINER", "BACK_RETAINER"):
        if key not in selected:
            return _fallback("incomplete mirror retainers")
        row = selected[key]
        rings.append(_annulus(row["start_x_mm"], row["thickness_mm"], identity["centre_height_mm"],
                              row["throat_mm"] / 2, row["outer_mm"] / 2))
    return meshes + _primitives(rings, _REPLACEMENT_RING_RGB), {"display_retainers": "assumed_opposed_rings"}


def fit_stud(meshes, identity, stud):
    """Remove the original tip, optionally fitting the explicit post and mount ends of the new stud."""
    top = identity["length_mm"]
    radius = _metric_thread_diameter(identity["top_thread"]) / 2
    fixed = tuple(m for m in meshes if m.positions[:, 2].max() <= top + TOL)
    tips = [m for m in meshes if m.positions[:, 2].max() > top + TOL]
    if (len(tips) != 1 or not fixed or radius <= 0 or tips[0].positions[:, 2].min() > top + TOL
            or abs(np.linalg.norm(tips[0].positions[:, :2], axis=1).max() - radius) > TOL):
        return _fallback("cannot isolate the replaced stud")
    if stud is None:
        return fixed, {"display_stud": "removed"}
    post, _, mount = stud.get("spec", "").partition("/")
    post = stud.get("post_thread", stud.get("thread", post))
    mount = stud.get("mount_thread", mount.partition("-")[0] or post)
    other = _metric_thread_diameter(mount) / 2
    length = stud.get("length_mm", 0)
    lower = stud.get("post_insert_mm", stud.get("post_mm", length - stud.get("projection_mm", 0)))
    upper = stud.get("mount_insert_mm", stud.get("mount_mm", length - lower))
    if (_metric_thread_diameter(post) != 2 * radius or min(lower, upper, other) <= 0
            or (length and abs(length - lower - upper) > TOL)
            or (other != radius and "mount_insert_mm" not in stud and "mount_mm" not in stud)):
        return _fallback("replacement stud dimensions are incomplete")
    shank = (glb.Primitive("CYLINDER", "METAL", base_mm=(0, 0, top - lower), axis="z", length_mm=lower, radius_mm=radius),
             glb.Primitive("CYLINDER", "METAL", base_mm=(0, 0, top), axis="z", length_mm=upper, radius_mm=other))
    return fixed + _primitives(shank, tips[0].rgb), {"display_stud": "preview_estimate"}


def fit_tube(meshes, identity, fit):
    """Match each threaded tube retainer by bore, width and original station."""
    intervals = fit["ring_intervals_mm"]
    starts = sorted(identity["ring_starts_mm"])
    selected = []
    width = identity["ring_thickness_mm"]
    bore = identity["ring_opening_mm"]
    for start in starts:
        candidates = [m for m in meshes if abs(m.positions[:, 0].min() - start) <= TOL
                      and _ring(m, 0., bore, bore, width)]
        if len(candidates) != 1:
            return _fallback("cannot isolate tube retainers")
        selected.extend(candidates)
    added = fit["assumed_added_ring_count"]
    if (not selected or len(selected) == len(meshes) or len(intervals) != len(selected) + added
            or added not in (0, 1) or (added and len(selected) != 1)):
        return _fallback("tube retainer count does not match solved layout")
    placed = tuple(m for m in meshes if all(m is not ring for ring in selected))
    shifts = []
    for i, (a, b) in enumerate(intervals):
        if abs(b - a - width) > TOL:
            return _fallback("tube ring thickness differs from solved span")
        ring = selected[i if i < len(selected) else 0]
        shifts.append(float(a - ring.positions[:, 0].min()))
        if i < len(selected):
            placed += (_move(ring, [shifts[-1], 0., 0.]),)
        else:
            # The additional retainer has to face the other end of the barrel.
            placed += (_place(ring, (a + ring.positions[:, 0].max(), 0., 0.), np.diag([-1., -1., 1.])),)
    return placed, {"display_ring_shifts_mm": shifts, "display_added_rings": added, "motion_basis": "preview_estimate"}


def fit_pair(meshes, identity, fit, evidence):
    """The two replacement rings use the reviewed span midpoint, not the base origin."""
    centre = identity["centre_height_mm"]
    left, right = evidence["span_ends_x_mm"]
    inner = evidence["opening_mm"] / 2
    diameter = identity["rotation_reference"]["optic_diameter_mm"]
    outer = diameter / 2
    # Only add the estimated pair to an empty sleeve. A solid with an integrated
    # supplied ring cannot safely be reused for the assembled view.
    if (not 0 < inner < outer or abs(right - left - fit["span_mm"]) > TOL
            or any(np.hypot(m.positions[:, 1], m.positions[:, 2] - centre).min() < outer - TOL for m in meshes)):
        return _fallback("cannot establish an empty sleeve for the replacement pair")
    width = fit["ring_mm"]
    stations = [(left + right) / 2 + offset for offset in fit["ring_centres_mm"]]
    rings = tuple(_annulus(x - width / 2, width, centre, inner, outer) for x in stations)
    return meshes + _primitives(rings, _REPLACEMENT_RING_RGB), {
        "display_ring_centres_mm": stations, "display_ring": "replacement_pair_preview_estimate",
    }


def fit_iris(meshes, identity, opening):
    """Replace the reference blades, if present, with the nominal aperture used by the iris viewer."""
    from .iris import _STOP_HALF_THICKNESS_MM as half, _STOP_METALLIC, _STOP_RGB, _disk
    from .tube_clamp import _extrude

    z = identity["centre_height_mm"]
    maximum = identity["aperture_range_mm"][1] / 2
    fixed = []
    for mesh in meshes:
        x, y, height = mesh.positions.T
        r = np.hypot(y, height - z)
        if r.min() >= maximum - TOL:
            fixed.append(mesh)
        elif r.max() > identity["core_radius_mm"] + TOL or x.min() > 0 or x.max() < 0:
            return _fallback("cannot isolate the iris blades")
    if not fixed or len(meshes) - len(fixed) > 1:
        return _fallback("ambiguous aperture")
    stop = _disk(identity["core_radius_mm"]).difference(_disk(opening / 2, clear=True))
    blade = _place(_extrude(stop, -half, half, _STOP_RGB), (0., 0., z), np.roll(np.eye(3), 1, axis=0))
    blade = replace(blade, material="DARK", metallic=_STOP_METALLIC)
    return (*fixed, blade), {"display_opening_mm": opening, "motion_basis": "preview_estimate"}


def fit_laser(meshes, pose, identity, placement):
    """Slide coaxial tips, screws and knobs along solved contact directions, leaving bushings fixed."""
    rotation = quat_matrix(pose["quaternion_wxyz"])
    radial = identity["ring_bore_diameter_mm"] / 2
    knob = identity["knob_radius_mm"]
    tip = identity["tip_plane_radius_mm"]
    count = identity["contact_points_per_ring"]
    moves = {}
    for i, world in enumerate(placement["ring_centres_mm"]):
        centre = (np.array(world) - pose["position_mm"]) @ rotation
        for point in placement["contacts_mm"][count * i:count * (i + 1)]:
            ray = (np.array(point) - world) @ rotation
            axis = ray / np.linalg.norm(ray)
            shift = placement["tip_retraction_mm"][i]
            if abs(np.linalg.norm(ray) - shift - tip) > TOL:
                return _fallback("inconsistent clamp contact")
            found = 0
            for j, mesh in enumerate(meshes):
                offset = mesh.positions - centre
                if np.abs(offset[:, 0]).max() > knob + TOL:
                    continue
                distance = offset @ axis
                if distance.min() < tip - TOL or np.linalg.norm(offset - distance[:, None] * axis, axis=1).max() > knob + TOL:
                    continue
                # Fixed threaded inserts stay on the wall. A moving body either projects well
                # into the bore or sits wholly beyond the wall in the head assembly.
                if distance.min() >= radial - knob and distance.min() <= radial + 2 * knob:
                    continue
                if j in moves:
                    return _fallback("ambiguous clamp hardware")
                moves[j] = axis * shift
                found += abs(distance.min() - tip) <= TOL
            if found != 1:
                return _fallback("cannot isolate a clamp tip")
    placed = tuple(_move(m, moves[j]) if j in moves else m for j, m in enumerate(meshes))
    return placed, {"display_tip_retraction_mm": placement["tip_retraction_mm"], "motion_basis": "preview_estimate"}
