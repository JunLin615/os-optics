"""Bind a reviewed flat-disc interface to one catalog optic at its nominal Project pose."""

from copy import deepcopy
from decimal import Decimal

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
    """Keep the reviewed post and fork. Only an approved substitution may change the holder."""
    from .component_trials import TrialError
    from .composition_support import support_pair

    catalog = planner.catalog
    post = catalog.member(parts["post_sku"])
    reference = catalog.member(parts["holder_sku"])
    fork = catalog.member(parts["fork_sku"])
    reselect = "RESELECT_SUPPORT" in choice.get("approve", [])
    holders = [reference]
    if reselect:
        holders.extend(sorted(
            (h for h in catalog.holders if h.identity != reference.identity),
            key=lambda h: (abs(h.height_mm - reference.height_mm), h.identity),
        ))
    failures = []
    for holder in holders:
        depth = holder.height_mm + post.length_mm - top_z_mm
        if support_pair(post, holder, fork, state.board, depth) is None:
            if not reselect:
                raise TrialError("INCOMPATIBLE_SUPPORT", holder=holder.identity, insertion_mm=depth)
            continue
        actual = dict(parts, holder_sku=holder.identity)
        if "insertion_mm" in actual:
            actual["insertion_mm"] = depth
        draft = deepcopy(state, {id(x): x for x in (state.identities, state.board, state.project)}) if reselect else state
        try:
            result = place(draft, actual, depth)
        except TrialError as error:
            if not reselect:
                raise
            failures.append(dict(holder=holder.identity, reason=error.code, details=error.details))
            continue
        if reselect:
            state.__dict__.update(draft.__dict__)
        return dict(result, holder_sku=holder.identity, reference_holder_sku=reference.identity,
                    holder_reselected=holder.identity != reference.identity)
    raise TrialError("NO_COMPATIBLE_HOLDER", top_z_mm=top_z_mm, failures=failures)


def place(planner, state, spec, choice):
    """Fit the support under an existing plate without moving it or adding a second optic."""
    from .component_trials import TrialError
    from .composition_layout import read_pose
    from .composition_mounts import finish_post, post_joint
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
    profile = joint.pop("post_collision")

    def install(layout, parts, depth):
        def seat(draft, grid):
            rod, top = support(
                planner, draft, parts, grid, position, depth, profile=profile, post_rotation=transform.rotation,
            )
            draft.hardware([dict(purpose="BOARD_FASTENING_SCREW", thread=draft.board.thread, quantity=1)])
            details = finish_post(draft, spec, joint, snapshot, rod, top, target=item)
            if pin.get("geometry_only"):
                details.update(scope="GEOMETRY_ONLY", geometry_only=True, opensci_mounting=pin["opensci_mounting"])
            return dict(details, grid=grid, insertion_mm=depth, target=item, external_project=pin,
                        effective_case=snapshot["case"])

        return land(planner, layout, choice, parts, position, seat)

    return with_holder(planner, state, choice, spec["support"], transform.position[2], install)
