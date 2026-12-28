"""Explicit geometry trials of a catalog optic in a reviewed, stationary post mount.

The ordinary recipe and its original specimen remain unchanged. Only the pinned seat may
introduce a different contact model. Customer assumptions are required for each unresolved fit.
"""

from decimal import Decimal
from math import dist, hypot
from typing import Literal

from pydantic import Field, ValidationError

from .._vendor.shared_contracts.base import StrictContractModel
from .component_project import catalog_optic
from .component_trials import TrialError
from .composition_layout import read_pose
from .composition_mounts import post_joint
from .composition_posts import _check_end, reselect_joint
from .composition_support import support
from .composition_target import align, land
from .kernel import OPTIC_CHAIN_ROTATION, OpticMechanicsV1
from .kernel.geometry import PREVIEW_POSITION_TOL_MM as EPS, Pose, q_conj, rotate, sub
from .kernel.lens_seat import lens_profile_of, lens_seat_details
from .mechanical.model import Finite, LensSeatV1, Positive
from .optics import mechanics_of
from .part_settings import assess
from .project_fit import with_holder

_MINOR_DIAMETER_REDUCTION_PER_PITCH = 1.08253175473


class _Seat(StrictContractModel):
    optical_skus: tuple[str, ...] = Field(min_length=1)
    entrance_diameter_mm: Positive
    conditions: tuple[str, ...] = Field(min_length=1)
    limits: tuple[str, ...] = Field(min_length=1)


class _Lens(_Seat):
    kind: Literal["curved_lens"]
    ring_outer_mm: Positive
    ring_throat_mm: Positive
    thread_options_mm: tuple[Positive, ...] = Field(min_length=1)
    pitch_mm: Positive


class _Mirror(_Seat):
    kind: Literal["front_mirror"]
    face_x_mm: Finite
    rear_limit_x_mm: Finite
    front_limit_x_mm: Finite
    bevel_mm: Positive
    ring_clear_mm: Positive
    ring_inner_mm: Positive
    ring_thickness_mm: Positive
    ring_outer_mm: Positive
    pilot_depth_mm: Positive


def validate(spec, mount):
    data = spec["project_seat"]
    try:
        seat = (_Mirror if spec["kind"] == "empty" else _Lens).model_validate(data)
        diameter = mount["holds"]["size_mm"]
        good = (mount["kind"] == "MOUNT" and mount["holds"]["shape"] == "ROUND"
                and mount["collision"]["mode"] == "solid" and seat.entrance_diameter_mm > diameter
                and diameter < seat.ring_outer_mm <= seat.entrance_diameter_mm
                and all(s.startswith("OS-OPT-") for s in seat.optical_skus))
        if isinstance(seat, _Mirror):
            good = (good and mount["mount_kind"] == "KINEMATIC" and not mount["holds"]["transmissive"]
                    and spec["adapter"] is None and seat.ring_clear_mm <= seat.ring_inner_mm < diameter
                    and seat.rear_limit_x_mm < seat.face_x_mm
                    and seat.face_x_mm + seat.ring_thickness_mm <= seat.front_limit_x_mm
                    and seat.front_limit_x_mm + seat.bevel_mm <= mount["collision"]["bounds_mm"][3])
        else:
            good = (good and spec["kind"] == "post" and mount["holds"]["transmissive"]
                    and mount["lens_seat"]["flat_only"] and spec["joint"]["identity"] == mount
                    and seat.ring_throat_mm <= mount["lens_seat"]["ring_bore_mm"]
                    and "REPLACEMENT_RING" in spec["requires"] and seat.ring_outer_mm in seat.thread_options_mm)
    except (KeyError, ValidationError, TypeError):
        good = False
    if not good:
        raise TrialError("INVALID_PROJECT_SEAT")
    return seat


def actions(spec):
    if spec["project_seat"]["kind"] == "front_mirror":
        return ["GEOMETRY_ONLY", "ASSUME_REAR_SUPPORT", "ASSUME_RING_PAIR"]
    return ["GEOMETRY_ONLY", "ASSUME_THREAD_ENTRY", "ASSUME_LENS_RIM",
            *(a for a in spec["requires"] if a != "TRIAL_OPTIC")]


def thread_entry(seat, diameter_mm, settings):
    """Compute basic internal minor diameters, never substitute the most favorable thread version."""
    options = []
    for major in seat.thread_options_mm:
        minor = major - _MINOR_DIAMETER_REDUCTION_PER_PITCH * seat.pitch_mm
        decision = assess(minor - diameter_mm, settings, "entry_diameter_mm")
        options.append(dict(major_mm=major, basic_minor_mm=minor, selected=major == seat.ring_outer_mm, **decision))
    if not any(x["selected"] and x["status"] != "EXCEEDS_LIMIT" for x in options):
        raise TrialError("THREAD_ENTRY_OUT_OF_RANGE", options=options)
    return options


def _lens_fit(mount, seat, part, product, settings):
    # Only the new catalog pairing permits curved contact. Preserve every original physical
    # dimension of the host, including its distinct shoulder and ring bores.
    profile = lens_profile_of(product)
    if profile is None or (profile.front.radius_mm is None and profile.rear.radius_mm is None):
        raise TrialError("CURVED_LENS_PROFILE_REQUIRED")
    if max(mount["lens_seat"][k] for k in ("ring_bore_mm", "shoulder_bore_mm")) >= part.size_mm:
        raise TrialError("LENS_SEAT_NO_RADIAL_OVERLAP")
    nominal = LensSeatV1.model_validate(dict(mount["lens_seat"], flat_only=False,
                                            trial_diameter_mm=mount["holds"]["size_mm"]))
    error, fit = lens_seat_details(nominal, part, profile)
    if error and error != "OPTIC_TOO_THICK":
        raise TrialError(error)
    axial = assess(fit["remaining_mm"], settings, "thickness_mm")
    if axial["status"] == "EXCEEDS_LIMIT" or fit["ring_face_x_mm"] <= fit["entrance_x_mm"]:
        raise TrialError("OPTIC_TOO_THICK", axial=axial)
    options = thread_entry(seat, part.size_mm, settings)
    fit.update(edge_thickness_mm=profile.rear.z_at(part.size_mm / 2) - profile.front.z_at(part.size_mm / 2),
               thread_entries=options, axial=axial,
               entrance="ASSUMED_SMOOTH_BORE_ONLY", rim="SPHERICAL_CONTINUATION_ASSUMED")
    fit["clear_aperture_mm"] = min(fit["clear_aperture_mm"], seat.ring_throat_mm)
    ring = dict(purpose="REPLACEMENT_RING", quantity=1, outer_mm=seat.ring_outer_mm,
                thickness_mm=nominal.ring_thickness_mm, throat_mm=seat.ring_throat_mm, pitch_mm=seat.pitch_mm)
    return fit, [ring], [dict(purpose="SUPPLIED_RING", quantity=1)]


def _mirror_fit(mount, seat, part, settings):
    if part.category != "MIRROR" or part.curved or part.axial_max_mm != 0 or part.axial_min_mm >= 0:
        raise TrialError("FRONT_SURFACE_MIRROR_REQUIRED")
    rear = seat.face_x_mm + part.axial_min_mm
    gap = rear - seat.ring_thickness_mm - seat.rear_limit_x_mm
    axial = assess(mount["holds"]["thickness_max_mm"] - part.thickness_mm, settings, "thickness_mm")
    if gap <= EPS or axial["status"] == "EXCEEDS_LIMIT":
        raise TrialError("OPTIC_TOO_THICK", axial=axial, rear_gap_mm=gap)
    fit = dict(origin_x_mm=seat.face_x_mm, rear_contact_x_mm=rear, rear_limit_margin_mm=gap,
               ring_clear_mm=seat.ring_clear_mm, support="ASSUMED_OPPOSED_RINGS", axial=axial,
               adjustment="NEUTRAL_ONLY", mechanisms=mount["mechanisms"])
    hardware = [dict(purpose=name, quantity=1, outer_mm=seat.ring_outer_mm, throat_mm=seat.ring_inner_mm,
                     thickness_mm=seat.ring_thickness_mm, start_x_mm=start, basis="ASSUMED", included=included)
                for name, start, included in (("FRONT_RETAINER", seat.face_x_mm, True),
                                              ("BACK_RETAINER", rear - seat.ring_thickness_mm, False))]
    return fit, hardware, []


def mirror_passages(beams, instance, frame, height, seat):
    """Bound each incident and reflected segment at both ends of every coaxial bore section."""
    stations = [(seat.face_x_mm, seat.ring_clear_mm / 2),
                (seat.face_x_mm + seat.ring_thickness_mm, seat.ring_clear_mm / 2),
                (seat.front_limit_x_mm, seat.entrance_diameter_mm / 2),
                (seat.front_limit_x_mm + seat.bevel_mm, seat.entrance_diameter_mm / 2 + seat.bevel_mm)]
    passages = {}
    for i, (key, start, end, ends) in enumerate(beams):
        if len(ends) != 2 or instance not in ends:
            continue
        incoming = ends[1] == instance
        hit, far = (end, start) if incoming else (start, end)
        j = i + 1 if incoming else i - 1
        if (not 0 <= j < len(beams) or beams[j][0] != key or beams[j][1 if incoming else 2] != hit
                or not beams[j][3] or beams[j][3][0 if incoming else 1] != instance):
            raise TrialError("MIRROR_PATH_INCOMPLETE")
        x, y, z = rotate(q_conj(frame.rotation), sub(hit, frame.position))
        dx, dy, dz = rotate(q_conj(frame.rotation), sub(far, hit))
        if abs(x - seat.face_x_mm) > EPS or x + dx <= stations[-1][0]:
            raise TrialError("MIRROR_FRONT_PATH_REQUIRED")
        margins = [r - hypot(y + dy * (plane - x) / dx, z - height + dz * (plane - x) / dx)
                   for plane, r in stations]
        if min(margins) <= EPS:
            raise TrialError("MIRROR_RIM_OBSTRUCTED", margin_mm=min(margins), beam=key)
        passages[i] = dict(beam=key, segment=i, side="IN" if incoming else "OUT",
                           ring_margin_mm=min(margins[:2]), front_margin_mm=min(margins[2:]))
    if not passages:
        raise TrialError("MIRROR_PATH_INCOMPLETE")
    return passages


def place(planner, state, spec, choice):
    from .composition_parts import fields

    fields(choice, "grid", "instance", "project_seat")
    instance = choice.get("instance")
    sku = spec["sku"]
    mount = planner.identities[sku]
    seat = validate(spec, mount)
    item = state.target(instance)
    component, product, pin = catalog_optic(state.project, instance, planner.optical, geometry_only=True)
    part = mechanics_of(product)
    mirror = isinstance(seat, _Mirror)
    if (product.optical_sku not in seat.optical_skus or state.rows[item]["sku"] != product.optical_sku
            or component.optical_role.value != ("mirror" if mirror else "lens")):
        raise TrialError("UNREVIEWED_OPTICAL_PAIR")
    if (not isinstance(part, OpticMechanicsV1) or part.shape.value != "ROUND"
            or Decimal(str(product.design_geometry.diameter_mm)) != Decimal(str(mount["holds"]["size_mm"]))):
        raise TrialError("SIZE_MISMATCH")
    settings = planner.part_settings.get(sku, {})
    fit, accessories, removed = (_mirror_fit(mount, seat, part, settings) if mirror
                                 else _lens_fit(mount, seat, part, product, settings))
    fit.update(diameter_mm=part.size_mm, thickness_mm=part.thickness_mm,
               radial_entry_mm=(seat.entrance_diameter_mm - part.size_mm) / 2)
    height = mount["centre_height_mm"]
    target = read_pose(state.rows[item]["pose"])
    frame = align(Pose((fit["origin_x_mm"], 0., height), OPTIC_CHAIN_ROTATION), target)
    if mirror:
        passages = mirror_passages(state.beams, instance, frame, height, seat)
        fit.update(passages=list(passages.values()), basis="RUN_CHIEF_AXIS_ONLY" if state.traced else "NOMINAL_AXIS_ONLY")
    reference = spec["support"]["post_sku"]
    joint = None if mirror else post_joint(planner, spec)

    def install(layout, parts, depth):
        rod_sku = parts["post_sku"]
        if mirror:
            rod = _check_end(planner, spec, rod_sku, reference)
            stud = rod.collision.bodies[1]
            projection = stud.extent()[1][2] - rod.length_mm
            if (rod.top_thread != mount["post_thread"] or projection <= 0 or projection > seat.pilot_depth_mm
                    or rod.upper_thread_marked_depth_mm is None
                    or rod.length_mm - stud.extent()[0][2] > rod.upper_thread_marked_depth_mm):
                raise TrialError("UNREVIEWED_STUD_PROJECTION")
            connection = dict(mode="STOCK", post_thread=rod.top_thread, projection_bound_mm=projection,
                              pilot_depth_mm=seat.pilot_depth_mm, connection="NOMINAL")
            collision = None
        else:
            connection = dict(joint) if rod_sku == reference else reselect_joint(planner, spec, joint, rod_sku)
            if connection["connection"] != "NOMINAL" or read_pose(connection) != Pose((0., 0., 0.)):
                raise TrialError("NOMINAL_POST_JOINT_REQUIRED")
            collision = connection.pop("post_collision")
            if "conditions" in connection:
                connection["reference_conditions"] = connection.pop("conditions")

        def on_grid(draft, grid):
            post, top = support(planner, draft, parts, grid, frame.position[:2], depth,
                                profile=collision, post_rotation=frame.rotation)
            if dist(top.position, frame.position) > EPS:
                raise TrialError("POST_TOP_MISMATCH")
            name = draft.add(draft.group + ".mount", sku, "MOUNT", frame, post,
                             bore=None if mirror else (item, fit["clear_aperture_mm"] / 2),
                             mirror_passages=passages if mirror else None)
            draft.bind(item, name)
            draft.hardware([*connection.get("accessories", []), *accessories,
                            dict(purpose="BOARD_FASTENING_SCREW", thread=draft.board.thread, quantity=1)],
                           [*connection.get("removed", []), *removed])
            return dict(scope="GEOMETRY_ONLY", geometry_only=True, external_project=pin, target=item,
                        fit=fit, grid=grid, joint=connection, insertion_mm=depth,
                        unverified=list(seat.limits), conditions=list(seat.conditions))

        return land(planner, layout, choice, parts, frame.position[:2], on_grid)

    return with_holder(planner, state, choice, spec["support"], frame.position[2], install)
