"""Opt-in preview of a customer-supplied radial sleeve for an undersized bare plate."""

from copy import deepcopy
from itertools import product

from .component_project import catalog_optic
from .component_trials import TrialError
from .composition_layout import envelope, read_pose
from .composition_support import support, support_pair
from .composition_target import align, land
from .kernel import OPTIC_CHAIN_ROTATION, Pose, rotation_seat
from .kernel.beam import PLATE_CATEGORIES
from .kernel.catalog import KMount
from .kernel.geometry import PREVIEW_POSITION_TOL_MM as TOL, rotate
from .request import chain_optic

PREFIX = "centering-sleeve:"
_WALL_DECIMALS = 12  # Drop decimal representation noise in the nominal drawing dimension.
_REQUIRED = ("GEOMETRY_ONLY", "ASSUMED_CENTERING_SLEEVE")
_LIMITS = ("SLEEVE_FIT_AND_MANUFACTURE", "SEAT_STOP_AND_RETAINER_CONTACT", "THREAD_ENGAGEMENT",
           "ROTATION_COUPLING_AND_LOCK", "FULL_BEAM_CLEARANCE", "ADJUSTMENT_SWEEP")


def specification(planner, name):
    """Derive from the pinned mount. Never fabricate an orderable sleeve SKU or change a mount limit."""
    sku = name.removeprefix(PREFIX)
    mount = planner.catalog.member(sku)
    if not name.startswith(PREFIX) or not isinstance(mount, KMount) or mount.mount_kind != "ROTATION":
        raise TrialError("ROTATION_MOUNT_REQUIRED", sku=sku)
    return dict(kind="centering_sleeve", sku=sku, requires=list(_REQUIRED), limits=list(_LIMITS),
                conditions=["CUSTOMER_SUPPLIED_SLEEVE", "NOMINAL_ZERO_CLEARANCE", "AXIAL_CAPTURE_ASSUMED"])


def _fit(mount, request, product):
    holds, optic = mount.holds, request.mechanics
    if not rotation_seat.eligible(request) or optic.category not in PLATE_CATEGORIES:
        raise TrialError("BARE_PARALLEL_PLATE_REQUIRED")
    if holds.shape != optic.shape or not holds.transmissive or not holds.clear_aperture_mm:
        raise TrialError("ROTATION_BORE_REQUIRED")
    if mount.seat_stop_x_mm is None:
        raise TrialError("SEAT_STOP_REQUIRED")
    if not mount.collision or mount.collision.mode != "solid" or "PLAIN_STUD" not in mount.fastening_options:
        raise TrialError("ROTATION_SUPPORT_UNVERIFIED")
    rotation = next((m for m in mount.mechanisms if m.kind == "AXIAL_ROTATION"), None)
    if not rotation or any(d.axis != "Rz" or d.control != rotation.control for d in request.retained_dofs):
        raise TrialError("ROTATION_CONTROL_MISMATCH")
    if holds.size_mm - optic.size_mm <= holds.size_tolerance_mm + TOL:
        raise TrialError("UNDERSIZED_PLATE_REQUIRED", mount_mm=holds.size_mm, optic_mm=optic.size_mm)
    if (holds.thickness_max_mm is None or optic.thickness_mm > holds.thickness_max_mm
            or optic.thickness_mm < (holds.thickness_min_mm or 0)):
        raise TrialError("ROTATION_THICKNESS_MISMATCH", thickness_mm=optic.thickness_mm,
                         minimum_mm=holds.thickness_min_mm, maximum_mm=holds.thickness_max_mm)
    seat = rotation_seat.details(mount, optic)
    if seat["plate_front_x_mm"] < mount.envelope.min_mm[0] - TOL or seat["seat_stop_x_mm"] > mount.envelope.max_mm[0] + TOL:
        raise TrialError("SLEEVE_OUTSIDE_MOUNT", **seat)
    # The sleeve only centres the rim. The optic itself must still span the stop, and the bore
    # must expose its published usable area. Nominal radial overlap does not prove contact.
    aperture = product.specifications.clear_aperture_diameter_mm
    if not aperture or float(aperture.value) <= 0:
        raise TrialError("OPTIC_CLEAR_APERTURE_REQUIRED")
    clear = float(aperture.value)
    bore = holds.clear_aperture_mm
    if bore < clear:
        raise TrialError("CLEAR_APERTURE_CLIPPED", required_mm=clear, opening_mm=bore)
    if optic.size_mm - bore <= TOL:
        raise TrialError("NO_RADIAL_SEAT_OVERLAP", diameter_mm=optic.size_mm, opening_mm=bore)
    sleeve = dict(inner_diameter_mm=optic.size_mm, outer_diameter_mm=holds.size_mm, length_mm=optic.thickness_mm,
                  wall_mm=round((holds.size_mm - optic.size_mm) / 2, _WALL_DECIMALS), basis="PREVIEW_ASSUMPTION")
    return dict(sleeve=sleeve, clear_aperture_mm=clear, mount_opening_mm=bore,
                radial_seat_overlap_mm=(optic.size_mm - bore) / 2, radial_clearance_mm=(bore - clear) / 2,
                rotation_range_deg=[-rotation.travel, rotation.travel], control=rotation.control,
                seat_stop_basis=mount.basis_of("seat_stop_x_mm"),
                rotation_range_basis=mount.basis_of("mechanism.AXIAL_ROTATION.travel"),
                adjustment=rotation.adjustment, **seat)


def _supports(planner, state, mount, height, choice):
    """Allow the agent to pin a specific support. Rank free supports by insertion margin."""
    catalog = planner.catalog
    options = []
    for post, holder, fork in product(catalog.posts, catalog.holders, catalog.clamps):
        parts = dict(post_sku=post.identity, holder_sku=holder.identity, fork_sku=fork.identity)
        if "support" in choice and parts != choice["support"]:
            continue
        if not mount.accepts_post(post):
            continue
        depth = post.length_mm + holder.height_mm - height
        pair = support_pair(post, holder, fork, state.board, depth)
        if pair:
            margin = min(depth - pair.insertion_min_mm, pair.insertion_max_mm - depth)
            options.append((margin, parts, depth))
    return sorted(options, key=lambda o: -o[0])


def place(planner, state, spec, choice):
    if spec != specification(planner, choice["recipe"]) or not set(_REQUIRED) <= set(choice.get("approve", [])):
        raise TrialError("INVALID_SLEEVE_CHOICE")
    instance = choice.get("instance")
    item = state.target(instance)
    component, optic, pin = catalog_optic(state.project, instance, planner.optical, geometry_only=True)
    if state.rows[item]["sku"] != pin["optical_sku"]:
        raise TrialError("PROJECT_OPTIC_MISMATCH", instance=instance)
    mount = planner.catalog.member(spec["sku"])
    fit = _fit(mount, chain_optic(component, optic), optic)
    local = Pose((fit["origin_x_mm"], 0, mount.centre_height_mm), OPTIC_CHAIN_ROTATION)
    target = read_pose(state.rows[item]["pose"])
    frame = align(local, target)
    fit["axis"] = list(rotate(frame.rotation, (1, 0, 0)))
    fit["axis_point_mm"] = list(target.position)
    position = frame.position[:2]
    bore = (item, fit["clear_aperture_mm"] / 2)
    failures = []
    for _, parts, depth in _supports(planner, state, mount, frame.position[2], choice):
        def install(draft, grid, parts=parts, depth=depth):
            rod, top = support(planner, draft, parts, grid, position, depth, post_rotation=frame.rotation)
            seat = draft.add(draft.group + ".mount", mount.identity, "OPTIC_MOUNT", top, rod, bore=bore)
            sleeve = fit["sleeve"]
            r, length = sleeve["outer_diameter_mm"] / 2, sleeve["length_mm"]
            start = top.compose(Pose((fit["plate_front_x_mm"], 0, mount.centre_height_mm)))
            shim = draft.add(draft.group + ".sleeve", None, "CENTERING_SLEEVE", start, seat, bore=bore,
                             profile=envelope([0, -r, -r, length, r, r]), sleeve=sleeve,
                             placement_basis="PREVIEW_ASSUMPTION", source="CUSTOMER_SUPPLIED")
            draft.bind(item, shim)
            draft.hardware([dict(purpose="BOARD_FASTENING_SCREW", thread=draft.board.thread, quantity=1)])
            return dict(scope="GEOMETRY_ONLY", geometry_only=True, target=item, external_project=pin,
                        support=parts, grid=grid, insertion_mm=depth, fit=fit, unverified=list(_LIMITS))

        try:
            # With a locked hole, land places directly on the given ledger. A failed
            # support must leave no reservations behind for a different one.
            if "grid" in choice and "support" not in choice:
                trial = deepcopy(state, {id(x): x for x in (state.identities, state.board, state.project)})
                result = install(trial, choice["grid"])
                state.__dict__.update(trial.__dict__)
                return result
            return land(planner, state, choice, parts, position, install)
        except TrialError as exc:
            if "support" in choice:
                raise
            failures.append(dict(reason=exc.code, details=exc.details, support=parts))
    raise TrialError("NO_COMPATIBLE_SUPPORT", top_z_mm=frame.position[2], failures=failures)


def suggest(planner, base, item, sku, matches, rejected):
    """Only the optional geometry query can propose a custom sleeve for an existing Project plate."""
    revision, context, _ = planner.native
    optic = context.optic_mechanics(revision.item(item))
    if not optic or optic.category not in PLATE_CATEGORIES:
        return
    for mount in planner.catalog.mounts:
        if mount.mount_kind != "ROTATION" or (sku is not None and sku != mount.identity):
            continue
        if mount.holds.size_mm - optic.size_mm <= mount.holds.size_tolerance_mm + TOL:
            continue
        name = PREFIX + mount.identity
        if name in planner.recipes:
            continue
        choice = dict(recipe=name, instance=base.rows[item]["project_instance"])
        probe = deepcopy(base, {id(x): x for x in (base.identities, base.board, base.project)})
        probe.group = "candidate"
        try:
            planner._place(probe, dict(choice, approve=list(_REQUIRED)))
        except ValueError as exc:
            rejected[name] = dict(sku=mount.identity, reason=str(exc), details=getattr(exc, "details", {}))
            continue
        group = probe.results[probe.group]
        matches[name] = dict(
            sku=mount.identity, kind="centering_sleeve", scope=group["scope"], requires=list(_REQUIRED),
            choice=dict(choice, support=group["support"]), holes=[group["grid"]], risks=probe.risks,
            fit=group["fit"], conditions=group["conditions"], insertion_mm=group["insertion_mm"],
            unverified=group["unverified"],
        )
