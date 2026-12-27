"""Bind a reviewed flat-disc interface to one catalog optic at its nominal Project pose."""

from copy import deepcopy
from decimal import Decimal
from itertools import product

from . import component_interface
from .component_project import catalog_optic
from .kernel.rotation_seat import eligible
from .request import chain_optic

KINDS = component_interface.PROJECT_KINDS


def bind_project(entry, case, project, instance, optical, *, geometry_only=False):
    """Only thickness may vary, and only for an interface with an independent fit calculation."""
    from .component_trials import TrialError

    kind = entry["kind"]
    if kind not in KINDS or instance is None:
        raise TrialError("COMPONENT_HAS_NO_PROJECT_TARGET")
    component, product, pin = catalog_optic(project, instance, optical, geometry_only=geometry_only)
    if not eligible(chain_optic(component, product)):
        raise TrialError("BARE_PARALLEL_PLATE_REQUIRED", sku=product.optical_sku)
    # Compare unrounded catalog dimensions before any placement or contact calculation.
    geometry = product.design_geometry
    diameter = Decimal(geometry.diameter_mm)
    thickness = Decimal(geometry.z_max_mm) - Decimal(geometry.z_min_mm)
    request = case["request"]
    if diameter != Decimal(str(request["diameter_mm"])):
        raise TrialError("SIZE_MISMATCH", required=request["diameter_mm"], actual=float(diameter))
    if kind == "reference_disc":
        if thickness != Decimal(str(request["thickness_mm"])):
            raise TrialError("CONTACT_PLANES_MISMATCH")
    else:
        case = component_interface.with_thickness(kind, case, float(thickness))
    if geometry_only:
        case = dict(case, conditions=[*case["conditions"], "GEOMETRY_ONLY"])
    pin.update(
        diameter_mm=float(diameter), thickness_mm=float(thickness),
        centre_offset_mm=float((Decimal(geometry.z_min_mm) + Decimal(geometry.z_max_mm)) / 2),
    )
    return case, pin


def with_holder(planner, state, choice, parts, top_z_mm, place):
    """Keep the fork. Substituting the holder and substituting the post need separate approvals."""
    from .component_trials import TrialError
    from .composition_support import support_pair

    catalog = planner.catalog
    original = catalog.member(parts["post_sku"])
    reference = catalog.member(parts["holder_sku"])
    fork = catalog.member(parts["fork_sku"])
    change_holder = "RESELECT_SUPPORT" in choice.get("approve", [])
    change_post = "RESELECT_POST" in choice.get("approve", [])
    reselect = change_holder or change_post
    holders = [reference]
    if change_holder:
        holders.extend(sorted(
            (h for h in catalog.holders if h.identity != reference.identity),
            key=lambda h: (abs(h.height_mm - reference.height_mm), h.identity),
        ))
    posts = [original]
    if change_post:
        posts.extend(sorted(
            (p for p in catalog.posts if p.identity != original.identity and p.diameter_mm == original.diameter_mm),
            key=lambda p: (abs(p.length_mm - original.length_mm), p.identity),
        ))
    failures = []
    for post, holder in product(posts, holders):
        depth = holder.height_mm + post.length_mm - top_z_mm
        pair = support_pair(post, holder, fork, state.board, depth)
        if pair is None:
            if not reselect:
                raise TrialError("INCOMPATIBLE_SUPPORT", holder=holder.identity, insertion_mm=depth)
            continue
        actual = dict(parts, holder_sku=holder.identity, post_sku=post.identity)
        if "insertion_mm" in actual:
            actual["insertion_mm"] = depth
        draft = deepcopy(state, {id(x): x for x in (state.identities, state.board, state.project)}) if reselect else state
        try:
            result = place(draft, actual, depth)
        except TrialError as error:
            if not reselect:
                raise
            failure = dict(holder=holder.identity, reason=error.code, details=error.details)
            if change_post:
                failure.update(post=post.identity)
            failures.append(failure)
            continue
        if reselect:
            state.__dict__.update(draft.__dict__)
        if change_post:
            result.update(post_sku=post.identity, reference_post_sku=original.identity,
                          post_reselected=post.identity != original.identity)
            if post.identity != original.identity:
                result["post_fit"] = dict(
                    length_mm=post.length_mm, diameter_mm=post.diameter_mm, top_z_mm=top_z_mm,
                    top_relief_mm=post.top_relief_mm, bottom_relief_mm=post.bottom_relief_mm,
                    insertion_range_mm=[pair.insertion_min_mm, pair.insertion_max_mm],
                    upper_thread_marked_depth_mm=post.upper_thread_marked_depth_mm,
                    upper_effective_thread_depth_mm=post.upper_effective_thread_depth_mm,
                    assumptions=["POST_END_EQUIVALENCE_ASSUMED"], physical_fit="UNVERIFIED",
                )
        return dict(result, holder_sku=holder.identity, reference_holder_sku=reference.identity,
                    holder_reselected=holder.identity != reference.identity)
    if change_post:
        raise TrialError("NO_COMPATIBLE_SUPPORT", top_z_mm=top_z_mm, failures=failures)
    raise TrialError("NO_COMPATIBLE_HOLDER", top_z_mm=top_z_mm, failures=failures)


def place(planner, state, spec, choice):
    """Fit the support under an existing plate without moving it or adding a second optic."""
    from .component_trials import TrialError
    from .composition_layout import read_pose
    from .composition_mounts import finish_post, post_joint
    from .composition_posts import reselect_joint
    from .composition_support import support
    from .composition_target import align, land
    from .kernel import OPTIC_CHAIN_ROTATION, Pose

    sku, instance = spec["sku"], choice["instance"]
    engine = planner.component(sku)
    if engine.inspect(sku)["kind"] not in KINDS:
        raise TrialError("COMPONENT_HAS_NO_PROJECT_TARGET")
    item = state.target(instance)
    snapshot = engine.solve(
        sku, spec["case"], project=state.project, instance=instance, place=True,
        geometry_only="GEOMETRY_ONLY" in choice.get("approve", []),
    )
    pin = snapshot["external_project"]
    if state.rows[item]["sku"] != pin["optical_sku"]:
        raise TrialError("PROJECT_OPTIC_MISMATCH", instance=instance)
    placement = snapshot["result"]["placement"]
    if placement["frame"] != "MOUNT" or placement["host_sku"] != sku:
        raise TrialError("MOUNT_DATUM_REQUIRED")
    if "JAW_CONTACT_UNVERIFIED" in placement["warnings"]:
        raise TrialError("UNREVIEWED_CONTACT")
    joint = post_joint(planner, spec)
    if joint["connection"] != "NOMINAL":
        raise TrialError("MISSING_CONNECTION_INPUT", scope=joint["connection"], missing=spec["missing"])

    # The trial disc's origin is its centre. The Project's optical origin may sit on either face.
    x, y, z = placement["bodies"][0]["position_mm"]
    optic = Pose((x - pin["centre_offset_mm"], y, z), OPTIC_CHAIN_ROTATION)
    transform = align(read_pose(joint).compose(optic), read_pose(state.rows[item]["pose"]))
    position = transform.position[:2]

    def install(layout, parts, depth):
        selected = dict(joint)
        if parts["post_sku"] != spec["support"]["post_sku"]:
            selected = reselect_joint(planner, spec, joint, parts["post_sku"])
        profile = selected.pop("post_collision")

        def seat(draft, grid):
            rod, top = support(
                planner, draft, parts, grid, position, depth, profile=profile, post_rotation=transform.rotation,
            )
            draft.hardware([dict(purpose="BOARD_FASTENING_SCREW", thread=draft.board.thread, quantity=1)])
            details = finish_post(draft, spec, selected, snapshot, rod, top, target=item)
            if pin.get("geometry_only"):
                details.update(scope="GEOMETRY_ONLY", geometry_only=True, opensci_mounting=pin["opensci_mounting"])
            return dict(details, grid=grid, insertion_mm=depth, target=item, external_project=pin,
                        effective_case=snapshot["case"])

        return land(planner, layout, choice, parts, position, seat)

    return with_holder(planner, state, choice, spec["support"], transform.position[2], install)
