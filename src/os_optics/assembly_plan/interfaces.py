"""Plan-level checks (DESIGN 1.3.6, 2.1): what a revision's own decisions say about fit, height, fixation, reserved space,
supply and agreement with its Project, recomputed on every write and every ``plan check`` (findings of source CHECK).

* PLAN_INTERFACES, per resolved chain (optic -> mount -> post -> holder -> board, with the bound catalogs' facts):
  the seat (``INTERFACE_MISMATCH`` rules SHAPE, SIZE, THICKNESS_RANGE, THICKNESS_RANGE_UNKNOWN, TRANSMISSIVE,
  MOUNT_SEAT_STOP_VARIES), the post
  stud (THREAD; several fastenings allowed: ``FASTENING_VARIES``), the post in the holder (POST_DIAMETER; the insertion
  depth within the holder's interval and the post length: ``INSERTION_OUT_OF_RANGE``; the recorded depth closing the
  optic's height: ``HEIGHT_CLOSURE_MISMATCH``), the fork screw in the board (BOARD_THREAD); the mount's bore against the
  Project's nominal beam at its incidence on the optic, by the rule derive selects mounts by (``BEAM_CLIPPED_AT_INCIDENCE``
  when it clips the beam footprint, ``OBLIQUE_CLEARANCE_UNVERIFIED`` when only an assumed clear aperture lets it pass);
  the DOF results
  (``DOF_NOT_DELIVERED``, ``DOF_MANUAL_FALLBACK``); identities the bound catalogs do not hold
  (``IDENTITY_NOT_IN_CATALOG``), optics without mechanics (``MISSING_MECHANICAL_DATA``) and catalogs other than the bound
  ones (``CATALOG_BINDING_CHANGED``).
* PLAN_LAYOUT: every holder's fixing hole on the board grid, on its fork slot's centreline within the slot, and not
  shared (``FIXATION_HOLE_INVALID``; a resolved holder without one: ``NO_FIXING_HOLE``; a hole on the slot's centreline
  that the slot does not reach after a recorded ``KEEP_HOLE`` move: ``RANGE_EXCEEDED`` of the optic's slot-travel range
  when the optic declares one); every declared envelope kept
  clear of every chain body (``RESERVED_SPACE_INTRUSION``, the envelope with the intruding hardware item); every design
  item the layout check does not hold (an anchor, a component, an optic without a complete chain) against the board: its
  declared body, else its origin, below the board top (``PLACEMENT_BELOW_BOARD``), its origin outside the board
  rectangle, a light source excepted (``PLACEMENT_OUTSIDE_BOARD``), or above the mechanical policy's highest beam height
  (``PLACEMENT_ABOVE_HEIGHT_RANGE``), each with the changes that can clear it (``details.changes``); the same items whose
  optical axis is vertical in the lab (``OPTICAL_AXIS_VERTICAL``, INFO, the whole plan, with the numbers of the
  ``PROJECT_POSE`` recipe that lays the design horizontal at the beam height, and what that turn leaves behind).
* PLAN_SUPPLY: an optic OpenSci supplies unmounted (``OPENSCI_SUPPLIED_UNMOUNTED``), an item nobody supplies
  (``UNRESOLVED_SUPPLY``).
* PLAN_OPTICS: each optic and component placed where its Project puts it through the plan frame, and the same design
  instances in both (``PLAN_PROJECT_MISMATCH``); a component whose declared optical model does not say where the beam
  leaves it, which the plan places as a position-only anchor (``DECLARED_OPTIC_BEAM_PATH_UNDEFINED``); a Project that declares configurations is planned on its base geometry
  (``CONFIGURATION_NOT_SELECTED``, whole plan, with the configurations whose component poses the base equals).

Pure: reads the revision and its ``PlanContext`` only.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from .._vendor.shared_contracts.assembly_preview.validation import AssemblyIssueCodeV1
from .contract import (CUSTOMER_TABLE_SKU, MAX_TABLE_SIZE_MM, AssemblyPlanContentV1, ChainLinkKindV1, FindingBasisV1, FindingCheckV1,
                       FindingSourceV1, FindingV1, ItemIdentityKindV1, ItemRoleV1, MountingV1, PlanFindingCodeV1, PlanItemV1, RangeKindV1,
                       SettingKindV1, SupplyReasonV1, SupplyV1)
from .declared import component_geometry, declared_optic
from .designations import same_board_thread
from .findings import make_finding
from .kernel import Incidence, KBoard, KHolder, KMount, KPost, oblique_clearance, oblique_status, rotation_seat, table_board
from .chain import slot_offset
from .kernel.assemble import ChainPoses, chain_bodies, collision_bodies, fixation_thread
from .kernel.geometry import (IDENTITY, Pose, Vec3, YawBox, cross, dot, is_yaw_only, norm, overlap_depth, plan_bounds, q_mul, rotate, scale,
                              segment_box_hit, snap_vec, sub, unit)
from .kernel.cube_seat import cube_contact_datums, cube_seat_details
from .kernel.catalog import KClamp
from .kernel.models import BeamPathV2
from .kernel.lens_seat import lens_seat_details, lens_profile_of
from .kernel.resolve import (PLACEMENT_TOLERANCE_MM, SIZE_TOL, _incidences, _largest_clear_incidence, board_overhang,
                             oblique_basis)
from .request import chain_optic
from .mechanical.model import MountKindV1, OpticShapeV1

#: A position (mm) and a unit-quaternion dot product this close agree: the plan's number rule rounds positions to 1e-6 mm
#: and the frame's yaw to 1e-6 deg, which moves a point 300 mm from the frame origin by up to 2.6e-6 mm.
POSITION_TOLERANCE_MM = 1e-5
ROTATION_DOT_TOLERANCE = 1e-9
#: A recorded insertion depth closes the optic's height when it is this close to the depth the poses give (mm).
CLOSURE_TOLERANCE_MM = 2e-6
#: Declared-envelope clearance: a penetration deeper than this is an intrusion (mm).
INTRUSION_TOLERANCE_MM = 1e-6
#: Decimals of the incidence, offset and clearance an oblique-clearance finding states (deg / mm).
OBLIQUE_DECIMALS = 3
#: The turn (deg) the ``PROJECT_POSE`` recipe of ``OPTICAL_AXIS_VERTICAL`` states (``project_pose_turn``): a quarter turn,
#: which lays a design whose optical axis is vertical in the lab horizontal.
PROJECT_POSE_TURN_DEG = 90.0

_I = PlanFindingCodeV1


def _finding(code: Any, items: Iterable[str], check: FindingCheckV1, *, interface: ChainLinkKindV1 | None = None,
             details: dict[str, Any] | None = None, missing: Iterable[str] = ()) -> FindingV1:
    return make_finding(code, items, check=check, source=FindingSourceV1.CHECK, interface=interface, details=details,
                        missing_data=missing)


def board_view(content: AssemblyPlanContentV1, context: Any) -> KBoard | None:
    """The kernel view of the revision's board: its catalog identity, or the customer table of the derive options."""

    board = content.item(content.board_item_id)
    if board is None:
        return None
    if board.identity.kind is ItemIdentityKindV1.CUSTOMER_TABLE:
        table = content.derive_options.customer_table
        if table is None:
            return None
        return table_board(CUSTOMER_TABLE_SKU, size_x_mm=table.size_x_mm, size_y_mm=table.size_y_mm, pitch_mm=table.pitch_mm,
                           edge_offset_mm=table.edge_offset_mm, thread=table.thread, thickness_mm=table.thickness_mm)
    view = context.kcatalog.member(board.identity.opensci_sku)
    return view if isinstance(view, KBoard) else None


def chain_items(content: AssemblyPlanContentV1, optic_id: str) -> dict[ItemRoleV1, PlanItemV1]:
    """``{role: item}`` of the hardware an optic's chain links name (mount, post, holder)."""

    carried_by = {link.a_item_id: link.b_item_id for link in content.links if link.kind is not ChainLinkKindV1.HOLDER_ON_BOARD}
    out: dict[ItemRoleV1, PlanItemV1] = {}
    current = optic_id
    for role in (ItemRoleV1.MOUNT, ItemRoleV1.POST, ItemRoleV1.POST_HOLDER, ItemRoleV1.FORK_CLAMP):
        nxt = carried_by.get(current)
        item = None if nxt is None else content.item(nxt)
        if item is None or item.role is not role:
            break
        out[role] = item
        current = item.item_id
    return out


def pose_of(item: PlanItemV1) -> Pose | None:
    if item.placement is None:
        return None
    p = item.placement.pose_in_lab
    return Pose(tuple(float(v) for v in p.position_mm), tuple(float(v) for v in p.quaternion_wxyz))  # type: ignore[arg-type]


def _setting(item: PlanItemV1, kind: SettingKindV1) -> Any:
    if item.placement is None:
        return None
    return next((s.value for s in item.placement.settings if s.kind is kind), None)


class ResolvedChain:
    """One optic's chain with the kernel views of its hardware (``views`` None when an identity is not in the catalogs)."""

    def __init__(self, optic: PlanItemV1, hardware: dict[ItemRoleV1, PlanItemV1], context: Any) -> None:
        self.optic = optic
        self.mount = hardware.get(ItemRoleV1.MOUNT)
        self.post = hardware.get(ItemRoleV1.POST)
        self.holder = hardware.get(ItemRoleV1.POST_HOLDER)
        self.resolved = all(h is not None and h.placement is not None for h in (self.mount, self.post, self.holder))
        views = [None if h is None else context.kcatalog.member(h.identity.opensci_sku or "") for h in (self.mount, self.post, self.holder)]
        self.mount_view, self.post_view, self.holder_view = views
        self.clamp = hardware.get(ItemRoleV1.FORK_CLAMP)
        self.bad_clamp = False
        if self.resolved and isinstance(self.post_view, KPost) and isinstance(self.holder_view, KHolder):
            fork = context.kcatalog.member(self.clamp.identity.opensci_sku or "") if self.clamp else None
            paired = self.holder_view.paired(self.post_view, fork if isinstance(fork, KClamp) else None)
            self.bad_clamp = paired is None or (self.clamp is not None and not isinstance(fork, KClamp))
            self.holder_view = paired
        self.complete = (self.resolved and not self.bad_clamp and isinstance(self.mount_view, KMount) and isinstance(self.post_view, KPost)
                         and isinstance(self.holder_view, KHolder))

    def poses(self) -> ChainPoses | None:
        if not self.complete:
            return None
        mount, post, holder = pose_of(self.mount), pose_of(self.post), pose_of(self.clamp or self.holder)  # type: ignore[arg-type]
        optic = pose_of(self.optic)
        assert mount is not None and post is not None and holder is not None and optic is not None
        depth = self.holder_view.height_mm + self.post_view.length_mm - mount.position[2]  # type: ignore[union-attr]
        return ChainPoses(optic=optic, mount=mount, post=post, holder=holder, insertion_depth_mm=depth)

    def insertion_depth(self) -> float | None:
        poses = self.poses()
        return None if poses is None else poses.insertion_depth_mm


def resolved_chains(content: AssemblyPlanContentV1, context: Any) -> list[ResolvedChain]:
    return [ResolvedChain(item, chain_items(content, item.item_id), context) for item in content.items
            if item.role is ItemRoleV1.OPTIC and item.mounting is MountingV1.CHAIN]


# ------------------------------------------------------------------------------------------------ interfaces


def _lens_seat_findings(chain: ResolvedChain, context: Any, mechanics: Any, items: tuple[str, str]) -> list[FindingV1]:
    mount = chain.mount_view
    poses = chain.poses()
    assert mount.lens_seat is not None and poses is not None
    optic_axis = rotate(poses.optic.rotation, (0., 0., 1.))
    mount_axis = rotate(poses.mount.rotation, (1., 0., 0.))
    alignment = dot(optic_axis, mount_axis)
    product = context.product(chain.optic.identity.opensci_sku)
    reason, details = lens_seat_details(mount.lens_seat, mechanics, lens_profile_of(product), flipped=alignment < 0)
    if abs(alignment) < 1 - ROTATION_DOT_TOLERANCE:
        reason = "LENS_SEAT_ORIENTATION"
    if reason is None:
        expected = poses.mount.compose(Pose((details["origin_x_mm"], 0., mount.centre_height_mm))).position
        if math.dist(expected, poses.optic.position) > POSITION_TOLERANCE_MM:
            reason = "LENS_SEAT_CONTACT"
    if reason is not None:
        return [_finding(_I.INTERFACE_MISMATCH, items, FindingCheckV1.PLAN_INTERFACES,
                         interface=ChainLinkKindV1.OPTIC_IN_MOUNT, details={"rule": reason, **details})]
    component = context.component(chain.optic.design_instance_id)
    if component is not None and product is not None:
        req = chain_optic(component, product)
        paths = [BeamPathV2(p.path_key, p.points_design_mm, p.through) for p in context.beam_axes if p.through]
        incidence = _incidences((req,), paths).get(req.instance_id)
        if incidence is not None and oblique_clearance(req, mount, incidence, context.kcatalog.policy, flipped=alignment < 0) < 0:
            return [_finding(_I.BEAM_CLIPPED_AT_INCIDENCE, items, FindingCheckV1.PLAN_INTERFACES,
                             interface=ChainLinkKindV1.OPTIC_IN_MOUNT, details=details)]
    return [make_finding(_I.LENS_SEAT_PREVIEW_ASSUMPTION, items, check=FindingCheckV1.PLAN_INTERFACES,
                         source=FindingSourceV1.CHECK, basis=FindingBasisV1.PREVIEW_ASSUMPTION, details=details)]


def _seat_findings(chain: ResolvedChain, context: Any) -> list[FindingV1]:
    optic, mount = chain.optic, chain.mount_view
    assert isinstance(mount, KMount) and chain.mount is not None
    mechanics = context.optic_mechanics(optic)
    items = (optic.item_id, chain.mount.item_id)
    if mechanics is None:
        return [_finding(_I.MISSING_MECHANICAL_DATA, (optic.item_id,), FindingCheckV1.PLAN_INTERFACES,
                         missing=(f"{optic.identity.opensci_sku}:mechanics",))]
    if mount.lens_seat is not None:
        return _lens_seat_findings(chain, context, mechanics, items)
    holds = mount.holds
    mismatch: list[tuple[str, Any, Any]] = []
    if holds.shape is not mechanics.shape:
        mismatch.append(("SHAPE", holds.shape.value, mechanics.shape.value))
    elif abs(holds.size_mm - mechanics.size_mm) > holds.size_tolerance_mm + SIZE_TOL:
        mismatch.append(("SIZE", holds.size_mm, mechanics.size_mm))
    else:
        if holds.thickness_min_mm is None and holds.thickness_max_mm is None and mechanics.shape is not OpticShapeV1.CUBE:
            mismatch.append(("THICKNESS_RANGE_UNKNOWN", None, mechanics.thickness_mm))
        elif ((holds.thickness_min_mm is not None and mechanics.thickness_mm < holds.thickness_min_mm - SIZE_TOL)
              or (holds.thickness_max_mm is not None and mechanics.thickness_mm > holds.thickness_max_mm + SIZE_TOL)):
            mismatch.append(("THICKNESS_RANGE", [holds.thickness_min_mm, holds.thickness_max_mm], mechanics.thickness_mm))
        if mechanics.transmissive and not holds.transmissive:
            mismatch.append(("TRANSMISSIVE", "a mount that leaves a clear aperture", "a mount without one"))
        if mount.seat_stop_varies:
            mismatch.append(("MOUNT_SEAT_STOP_VARIES", "a common seat stop", "seat_stop_x_mm varies by member"))
    if not mismatch and mount.cube_seat is not None:
        component = context.component(optic.design_instance_id)
        product = context.product(optic.identity.opensci_sku)
        ports = chain_optic(component, product).ports if component is not None and product is not None else ()
        poses = chain.poses()
        assert poses is not None
        reason, details = cube_seat_details(mount, mechanics, poses.optic.rotation, ports)
        if reason is None:
            optic_seat, mount_seat = cube_contact_datums(mount, mechanics.size_mm)
            if not _same_pose(poses.optic.compose(optic_seat), poses.mount.compose(mount_seat)):
                reason = "CUBE_SEAT_CONTACT"
        if reason is not None:
            return [_finding(_I.INTERFACE_MISMATCH, items, FindingCheckV1.PLAN_INTERFACES,
                             interface=ChainLinkKindV1.OPTIC_IN_MOUNT, details={"rule": reason, **details})]
        return [make_finding(_I.CUBE_SEAT_PREVIEW_ASSUMPTION, items, check=FindingCheckV1.PLAN_INTERFACES,
                             source=FindingSourceV1.CHECK, basis=FindingBasisV1.PREVIEW_ASSUMPTION, details=details)]
    # Manual replacements bypass ranking. Reuse the current Project's nominal paths and the kernel's footprint.
    if not mismatch and mount.mount_kind is MountKindV1.ROTATION:
        findings = []
        component = context.component(optic.design_instance_id)
        req = chain_optic(component, context.product(optic.identity.opensci_sku)) if component is not None else None
        if rotation_seat.assumed_stop(mount):
            poses = chain.poses()
            assert poses is not None and mount.seat_stop_x_mm is not None
            details = rotation_seat.details(mount, mechanics)
            optic_axis = unit(rotate(poses.optic.rotation, (0., 0., 1.)))
            mount_axis = unit(rotate(poses.mount.rotation, (1., 0., 0.)))
            rear = poses.optic.compose(Pose((0., 0., mechanics.axial_max_mm)))
            stop = poses.mount.compose(Pose((mount.seat_stop_x_mm, 0., mount.centre_height_mm)))
            reason = None
            if req is None or not rotation_seat.eligible(req):
                reason = rotation_seat.PLATE_REQUIRED
            elif dot(optic_axis, mount_axis) < 1 - ROTATION_DOT_TOLERANCE:
                reason = "ROTATION_SEAT_ORIENTATION"
            elif math.dist(rear.position, stop.position) > POSITION_TOLERANCE_MM:
                reason = "ROTATION_SEAT_CONTACT"
            if reason:
                return [_finding(_I.INTERFACE_MISMATCH, items, FindingCheckV1.PLAN_INTERFACES,
                                 interface=ChainLinkKindV1.OPTIC_IN_MOUNT, details={"rule": reason, **details})]
            findings.append(make_finding(_I.ROTATION_SEAT_PREVIEW_ASSUMPTION, items,
                                         check=FindingCheckV1.PLAN_INTERFACES, source=FindingSourceV1.CHECK,
                                         basis=FindingBasisV1.PREVIEW_ASSUMPTION, details=details))
        if req is not None:
            paths = [BeamPathV2(p.path_key, p.points_design_mm, p.through) for p in context.beam_axes if p.through]
            incidence = _incidences((req,), paths).get(req.instance_id)
            # A traced path may omit an optic (e.g. a plate behind the source).
            # There is then no incident beam to clip. A missing trace stays unknown.
            if paths and incidence is None:
                return findings
            status = "UNVERIFIED" if incidence is None else oblique_status(req, mount, incidence, context.kcatalog.policy)
            if status != "CLEAR":
                code = _I.BEAM_CLIPPED_AT_INCIDENCE if status == "CLIPPED" else _I.OBLIQUE_CLEARANCE_UNVERIFIED
                findings.append(_finding(code, items, FindingCheckV1.PLAN_INTERFACES, interface=ChainLinkKindV1.OPTIC_IN_MOUNT,
                                         details={"assumed_mount_facts": list(oblique_basis(req, mount, incidence)),
                                                  "beam_path_known": incidence is not None}))
        return findings
    return [_finding(_I.INTERFACE_MISMATCH, items, FindingCheckV1.PLAN_INTERFACES, interface=ChainLinkKindV1.OPTIC_IN_MOUNT,
                     details={"rule": rule, "expected": expected, "found": found}) for rule, expected, found in mismatch]


def _chain_findings(chain: ResolvedChain, board: KBoard | None, board_id: str, context: Any) -> list[FindingV1]:
    out = _seat_findings(chain, context)
    mount, post, holder = chain.mount_view, chain.post_view, chain.holder_view
    assert isinstance(mount, KMount) and isinstance(post, KPost) and isinstance(holder, KHolder)
    m, p, h = chain.mount, chain.post, chain.holder
    assert m is not None and p is not None and h is not None
    if post.top_thread != mount.post_thread:
        out.append(_finding(_I.INTERFACE_MISMATCH, (m.item_id, p.item_id), FindingCheckV1.PLAN_INTERFACES,
                            interface=ChainLinkKindV1.MOUNT_ON_POST,
                            details={"rule": "THREAD", "expected": mount.post_thread, "found": post.top_thread}))
    elif not mount.accepts_post(post):
        out.append(_finding(_I.INTERFACE_MISMATCH, (m.item_id, p.item_id), FindingCheckV1.PLAN_INTERFACES,
                            interface=ChainLinkKindV1.MOUNT_ON_POST,
                            details={"rule": "POST_NOT_COMPATIBLE", "mount": mount.identity, "found": post.identity}))
    if len(mount.fastening_options) > 1:
        out.append(_finding(_I.FASTENING_VARIES, (m.item_id, p.item_id), FindingCheckV1.PLAN_INTERFACES,
                            details={"fastening_options": list(mount.fastening_options)}))
    if abs(post.diameter_mm - holder.post_diameter_mm) > SIZE_TOL:
        out.append(_finding(_I.INTERFACE_MISMATCH, (p.item_id, h.item_id), FindingCheckV1.PLAN_INTERFACES,
                            interface=ChainLinkKindV1.POST_IN_HOLDER,
                            details={"rule": "POST_DIAMETER", "expected": holder.post_diameter_mm, "found": post.diameter_mm}))
    depth = chain.insertion_depth()
    assert depth is not None
    low, high = holder.insertion_min_mm, min(holder.insertion_max_mm, post.length_mm)
    if depth < low - SIZE_TOL or depth > high + SIZE_TOL:
        out.append(_finding(_I.INSERTION_OUT_OF_RANGE, (p.item_id, h.item_id), FindingCheckV1.PLAN_INTERFACES,
                            details={"insertion_depth_mm": depth, "allowed_mm": [low, high]}))
    recorded = _setting(p, SettingKindV1.INSERTION_DEPTH)
    try:
        recorded_mm = None if recorded is None else float(recorded)
    except (TypeError, ValueError):
        recorded_mm = None
    if recorded_mm is not None and abs(recorded_mm - depth) > CLOSURE_TOLERANCE_MM:
        out.append(_finding(_I.HEIGHT_CLOSURE_MISMATCH, (chain.optic.item_id, p.item_id), FindingCheckV1.PLAN_INTERFACES,
                            details={"recorded_insertion_depth_mm": recorded_mm, "closing_insertion_depth_mm": depth}))
    if board is not None and not same_board_thread(holder.base.thread, board.thread):
        out.append(_finding(_I.INTERFACE_MISMATCH, (h.item_id, board_id), FindingCheckV1.PLAN_INTERFACES,
                            interface=ChainLinkKindV1.HOLDER_ON_BOARD,
                            details={"rule": "BOARD_THREAD", "expected": board.thread, "found": holder.base.thread}))
    return out


class _BeamVisit:
    """A nominal beam path of the context as the kernel's incidence rule reads it (its design-frame points and visits)."""

    def __init__(self, axis: Any) -> None:
        self.points_design = axis.points_design_mm
        self.through = axis.through


def chain_incidences(chains: Iterable[ResolvedChain], context: Any) -> dict[str, tuple[Any, Incidence]]:
    """Optic item id -> (its kernel request, how the Project's nominal beam meets it) for every complete chain whose optic
    the beam visits: the incidence derive selects mounts by (``kernel.resolve._incidences`` over the context's beam axes)."""

    requests: dict[str, tuple[str, Any]] = {}
    for chain in chains:
        if not chain.complete:
            continue
        component = context.component(chain.optic.design_instance_id)
        product = context.product(chain.optic.identity.opensci_sku)
        if component is None or product is None:
            continue
        try:
            requests[component.instance_id] = (chain.optic.item_id, chain_optic(component, product))
        except ValueError:
            continue
    if not requests or not context.beam_axes:
        return {}
    worst = _incidences([r for _, r in requests.values()], [_BeamVisit(a) for a in context.beam_axes])
    return {item_id: (request, worst[instance]) for instance, (item_id, request) in requests.items() if instance in worst}


def _oblique_findings(chains: list[ResolvedChain], context: Any) -> list[FindingV1]:
    """The mount's bore against the beam at the incidence the Project gives (the rule derive selects mounts by,
    ``kernel.resolve.oblique_status``): ``BEAM_CLIPPED_AT_INCIDENCE`` when it clips the beam footprint,
    ``OBLIQUE_CLEARANCE_UNVERIFIED`` when a transmitted beam relies on an assumed aperture or only the
    lenient check passes on an unrecorded opening. A cube is not judged, as in the kernel."""

    out: list[FindingV1] = []
    policy = context.kcatalog.policy
    incidences = chain_incidences(chains, context)
    for chain in chains:
        if chain.optic.item_id not in incidences:
            continue
        request, incidence = incidences[chain.optic.item_id]
        mount = chain.mount_view
        assert isinstance(mount, KMount) and chain.mount is not None
        # The seat checks above already use the actual lens orientation or
        # rotation stop and handle missing beam traces for those mounts.
        if (request.mechanics.shape is OpticShapeV1.CUBE or mount.lens_seat is not None
                or mount.mount_kind is MountKindV1.ROTATION):
            continue
        status = oblique_status(request, mount, incidence, policy)
        if status == "CLEAR":
            continue
        items = (chain.optic.item_id, chain.mount.item_id)
        details: dict[str, Any] = {"incidence_deg": round(incidence.degrees, OBLIQUE_DECIMALS),
                                   "offset_mm": round(incidence.offset_mm, OBLIQUE_DECIMALS),
                                   "assumed_mount_facts": list(oblique_basis(request, mount, incidence))}
        if status == "CLIPPED":
            clearance = oblique_clearance(request, mount, incidence, policy)
            if math.isfinite(clearance):
                details["clearance_mm"] = round(clearance, OBLIQUE_DECIMALS)
            details["max_incidence_deg"] = _largest_clear_incidence(request, mount, incidence, policy)
            out.append(_finding(_I.BEAM_CLIPPED_AT_INCIDENCE, items, FindingCheckV1.PLAN_INTERFACES, details=details))
        else:
            out.append(_finding(_I.OBLIQUE_CLEARANCE_UNVERIFIED, items, FindingCheckV1.PLAN_INTERFACES, details=details))
    return out


def _dof_findings(optic: PlanItemV1) -> list[FindingV1]:
    out = []
    for dof in () if optic.placement is None else optic.placement.dofs:
        if dof.status.value == "NOT_DELIVERED":
            items = [optic.item_id] + ([dof.blocking_item_id] if dof.blocking_item_id is not None else [])
            out.append(_finding(_I.DOF_NOT_DELIVERED, items, FindingCheckV1.PLAN_INTERFACES,
                                details={"axis": dof.axis.value, "reason": dof.not_delivered_reason.value}))  # type: ignore[union-attr]
        elif dof.status.value == "DELIVERED_AS_MANUAL_FALLBACK":
            out.append(_finding(_I.DOF_MANUAL_FALLBACK, (optic.item_id,), FindingCheckV1.PLAN_INTERFACES,
                                details={"axis": dof.axis.value}))
    return out


# ------------------------------------------------------------------------------------------------ layout


def _slot_travel(optic: PlanItemV1, holder_id: str) -> Any:
    """The slot-travel range ``holder_id`` gives ``optic`` (its declared ``SLOT_TRAVEL`` range), or None."""

    ranges = () if optic.placement is None else optic.placement.ranges
    return next((r for r in ranges if r.kind is RangeKindV1.SLOT_TRAVEL and r.provided_by == holder_id), None)


def _fixation_findings(chains: list[ResolvedChain], board: KBoard | None, board_id: str) -> list[FindingV1]:
    out: list[FindingV1] = []
    if board is None:
        return out
    nx, ny = board.hole_count
    users: dict[tuple[int, int], list[str]] = {}
    for chain in chains:
        if not chain.complete:
            continue
        holder = chain.clamp or chain.holder
        assert holder is not None and holder.placement is not None and isinstance(chain.holder_view, KHolder)
        if chain.clamp:
            recorded = next(s.value for s in holder.placement.settings if s.kind is SettingKindV1.FIXATION_THREAD)
            if recorded != fixation_thread(chain.holder_view):
                out.append(_finding(_I.INTERFACE_MISMATCH, (holder.item_id, board_id), FindingCheckV1.PLAN_INTERFACES,
                                    interface=ChainLinkKindV1.CLAMP_ON_BOARD, details={"rule": "FASTENER_THREAD"}))
        fixation = holder.placement.fixation
        if fixation is None:
            out.append(_finding(_I.NO_FIXING_HOLE, (holder.item_id,), FindingCheckV1.PLAN_LAYOUT))
            continue
        pose = pose_of(holder)
        assert pose is not None
        if chain.clamp:
            tube = pose_of(chain.holder)
            if (tube is None or math.dist(pose.position, tube.position) > POSITION_TOLERANCE_MM
                    or abs(pose.position[2]) > POSITION_TOLERANCE_MM
                    or max(abs(q) for q in (*pose.rotation[1:3], *tube.rotation[1:3])) > ROTATION_DOT_TOLERANCE):
                out.append(_finding(_I.INTERFACE_MISMATCH, (chain.holder.item_id, holder.item_id), FindingCheckV1.PLAN_INTERFACES,
                                    interface=ChainLinkKindV1.HOLDER_IN_CLAMP, details={"rule": "FORK_NOT_SEATED"}))
        for hole in fixation.board_holes:
            users.setdefault(tuple(hole), []).append(holder.item_id)  # type: ignore[arg-type]
            if not (0 <= hole[0] < nx and 0 <= hole[1] < ny):
                out.append(_finding(_I.FIXATION_HOLE_INVALID, (holder.item_id,), FindingCheckV1.PLAN_LAYOUT,
                                    details={"hole": list(hole), "reason": "OFF_BOARD_GRID"}))
                continue
            along, across = slot_offset(board, tuple(hole), (pose.position[0], pose.position[1]), pose.rotation)  # type: ignore[arg-type]
            base = chain.holder_view.base
            on_axis = abs(across) <= POSITION_TOLERANCE_MM
            in_reach = base.slot_start_mm - POSITION_TOLERANCE_MM <= along <= base.slot_end_mm + POSITION_TOLERANCE_MM
            slot = _slot_travel(chain.optic, holder.item_id) if on_axis and not in_reach else None
            if slot is not None and not fixation.kept_on_move:
                out.append(_finding(_I.FIXATION_HOLE_INVALID, (holder.item_id,), FindingCheckV1.PLAN_LAYOUT,
                                    details={"hole": list(hole), "reason": "BEYOND_SLOT_TRAVEL", "range_id": slot.range_id,
                                             "slot_mm": [base.slot_start_mm, base.slot_end_mm], "along_mm": along,
                                             "across_mm": across}))
                continue
            if slot is not None:
                out.append(_finding(_I.RANGE_EXCEEDED, (chain.optic.item_id,), FindingCheckV1.PLAN_LAYOUT,
                                    details={"range_id": slot.range_id, "hole": list(hole),
                                             "slot_mm": [base.slot_start_mm, base.slot_end_mm], "along_mm": along}))
            if (not on_axis or (not in_reach and slot is None) or fixation.thread != fixation_thread(chain.holder_view)
                    or abs(fixation.slot_offset_mm - along) > POSITION_TOLERANCE_MM):
                out.append(_finding(_I.FIXATION_HOLE_INVALID, (holder.item_id,), FindingCheckV1.PLAN_LAYOUT,
                                    details={"hole": list(hole), "reason": "NOT_ON_SLOT",
                                             "slot_mm": [base.slot_start_mm, base.slot_end_mm], "along_mm": along,
                                             "across_mm": across}))
    for hole, holders in sorted(users.items()):
        if len(holders) > 1:
            out.append(_finding(_I.FIXATION_HOLE_INVALID, sorted(holders)[:2], FindingCheckV1.PLAN_LAYOUT,
                                details={"hole": list(hole), "reason": "SHARED"}))
    return out


def envelope_box(item: PlanItemV1) -> YawBox | None:
    """The lab bounding box of a reserved envelope (and the column below it down to the board top, lab z = 0)."""

    envelope, pose = item.envelope, pose_of(item)
    if envelope is None or pose is None:
        return None
    if envelope.shape == "BOX":
        lo, hi = envelope.min_mm, envelope.max_mm
    else:
        r = envelope.diameter_mm / 2.0  # type: ignore[operator]
        lo, hi = (-r, -r, envelope.z_min_mm), (r, r, envelope.z_max_mm)
    corners = [pose.apply((x, y, z)) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]  # type: ignore[index]
    low = tuple(min(c[k] for c in corners) for k in range(3))
    high = tuple(max(c[k] for c in corners) for k in range(3))
    if envelope.reserve_column:
        low = (low[0], low[1], min(low[2], 0.0))
    return YawBox(f"env:{item.item_id}", low, high, Pose((0.0, 0.0, 0.0), IDENTITY))  # type: ignore[arg-type]


def _intrusion_findings(content: AssemblyPlanContentV1, chains: list[ResolvedChain]) -> list[FindingV1]:
    envelopes = [(i, envelope_box(i)) for i in content.items if i.role is ItemRoleV1.DECLARED_ENVELOPE]
    out: list[FindingV1] = []
    for chain in chains:
        poses = chain.poses()
        if poses is None:
            continue
        bodies = chain_bodies(chain.mount_view, chain.post_view, chain.holder_view, poses)  # type: ignore[arg-type]
        owners = {"MOUNT": chain.mount, "POST": chain.post, "POST_HOLDER": chain.holder}
        for item, box in envelopes:
            if box is None:
                continue
            for role, boxes in sorted(bodies.items()):
                depth = max(overlap_depth(box, b) for b in boxes)
                if depth > INTRUSION_TOLERANCE_MM:
                    out.append(_finding(AssemblyIssueCodeV1.RESERVED_SPACE_INTRUSION, (item.item_id, owners[role].item_id), FindingCheckV1.PLAN_LAYOUT,  # type: ignore[union-attr]
                                        details={"penetration_mm": depth}))
    return out


#: A direction component or length below this is rounding noise.
_DIRECTION_EPS = 1e-12
#: The hole pitch and edge offset (mm) of a ``--customer-table`` that states neither (``cli_assembly_plan``).
DEFAULT_TABLE_GRID_MM = (25.0, 12.5)
Vec2 = tuple[float, float]
_LAB_AXES: tuple[Vec3, Vec3, Vec3] = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


@dataclass(frozen=True)
class LabBody:
    """The declared body of a design item in the lab: the convex hull of ``points``, or with ``radius_mm`` the cylinder
    whose end faces are centred on the two ``points``. ``axes`` are the item's own X, Y and Z."""

    points: tuple[Vec3, ...]
    axes: tuple[Vec3, Vec3, Vec3]
    radius_mm: float = 0.0

    def lowest(self, direction: Vec3) -> float:
        """The least coordinate of the body along a unit ``direction``."""

        reach = self.radius_mm * math.sqrt(max(0.0, 1.0 - dot(self.axes[2], direction) ** 2)) if self.radius_mm else 0.0
        return min(dot(p, direction) for p in self.points) - reach

    def z_range(self) -> tuple[float, float]:
        return self.lowest((0.0, 0.0, 1.0)), -self.lowest((0.0, 0.0, -1.0))

    def enters_board(self, board: KBoard) -> bool:
        """Whether the body reaches into the board or the space under it (the board rectangle below lab z = 0). False
        when some direction separates them: exact for a box and for a cylinder along the board edge, otherwise a body
        close to an edge can count as entering."""

        centre = scale((sum(p[0] for p in self.points), sum(p[1] for p in self.points), sum(p[2] for p in self.points)),
                       1.0 / len(self.points))
        nearest = (min(max(centre[0], 0.0), board.size_x_mm), min(max(centre[1], 0.0), board.size_y_mm), min(centre[2], 0.0))
        away = sub(centre, nearest)
        directions = [*_LAB_AXES, *self.axes, *(cross(lab, own) for lab in _LAB_AXES for own in self.axes),
                      away, sub(away, scale(self.axes[2], dot(away, self.axes[2])))]
        for direction in directions:
            length = norm(direction)
            if length < _DIRECTION_EPS:
                continue
            for sign in (1.0, -1.0):
                d = scale(direction, sign / length)
                if d[2] < -_DIRECTION_EPS:
                    continue  # the space under the board has no lower end
                if self.lowest(d) >= max(d[0], 0.0) * board.size_x_mm + max(d[1], 0.0) * board.size_y_mm - PLACEMENT_TOLERANCE_MM:
                    return False
        return True

    def below_board(self, board: KBoard) -> bool:
        """Below the board top inside the board rectangle; beside the board, below its underside (what carries it)."""

        return self.enters_board(board) or self.z_range()[0] < -board.underside_clearance_mm - PLACEMENT_TOLERANCE_MM


def declared_body(item: PlanItemV1, context: Any) -> LabBody | None:
    """The body of a design item that reserves an envelope, in the lab. Derive records a cylinder about local Z, wider
    than an angular part, so the corners come from the product or declared model it was read from."""

    envelope, pose = item.envelope, pose_of(item)
    if envelope is None or pose is None:
        return None
    axes = tuple(rotate(pose.rotation, axis) for axis in _LAB_AXES)
    if envelope.shape == "BOX":
        xs, ys, zs = zip(envelope.min_mm, envelope.max_mm, strict=True)  # type: ignore[arg-type]
        return LabBody(tuple(pose.apply((x, y, z)) for x in xs for y in ys for z in zs), axes)  # type: ignore[arg-type]
    component = context.component(item.design_instance_id)
    geometry = None if component is None else component_geometry(context.project, context.catalog, component)
    if geometry is not None and geometry.corners_mm:
        return LabBody(tuple(pose.apply(p) for p in geometry.corners_mm), axes)  # type: ignore[arg-type]
    ends = tuple(pose.apply((0.0, 0.0, z)) for z in (envelope.z_min_mm, envelope.z_max_mm))  # type: ignore[arg-type]
    return LabBody(ends, axes, envelope.diameter_mm / 2.0)  # type: ignore[arg-type,operator]


def _chain_boxes(chains: Iterable[ResolvedChain]) -> list[YawBox]:
    boxes: list[YawBox] = []
    for chain in chains:
        poses = chain.poses()
        if poses is not None:
            bodies = chain_bodies(chain.mount_view, chain.post_view, chain.holder_view, poses)  # type: ignore[arg-type]
            boxes += [box for group in bodies.values() for box in group]
    return boxes


def recentre_footprint(content: AssemblyPlanContentV1, chains: Iterable[ResolvedChain]) -> tuple[Vec2, Vec2]:
    """The XY extent ``((x0, y0), (x1, y1))`` a ``set_board`` with ``recentre`` centres on the board: the hardware of the
    chains and every anchor's origin. Without hardware, as in derive, a chain still has an optic at its design origin,
    and the light sources count only when there is nothing else."""

    boxes = _chain_boxes(chains)
    items = [i for i in content.items if i.placement is not None and (i.is_anchor or (not boxes and i.role is ItemRoleV1.OPTIC))]
    if not boxes:
        items = [i for i in items if i.supply_reason is not SupplyReasonV1.CUSTOMER_LIGHT_SOURCE] or items
    origins = [pose_of(i).position for i in items]  # type: ignore[union-attr]
    return plan_bounds(boxes, origins=origins if boxes or origins else ((0.0, 0.0, 0.0),))


def _board_changes(content: AssemblyPlanContentV1, chains: list[ResolvedChain], context: Any) -> tuple[list[str], list[float]]:
    """What can bring the design items back onto a board, and the size (mm) of a customer table that holds them: the
    chains' hardware and every origin but the light sources', with the edge margin. BOARD: a catalog board (of any size:
    an edit may choose one beyond the derive's size limit) holds them after ``set_board`` with ``recentre``.
    CUSTOMER_TABLE: the table's sides are ones derive accepts, with room for two holes on the recorded table's grid or the
    default one. Derive lays hardware out together with the reserved envelopes, its holders on the holes, so a plan with
    hardware counts those and one hole pitch to shift the layout by."""

    boxes = _chain_boxes(chains)
    hardware = {chain.optic.item_id for chain in chains if chain.complete}
    origins = [pose_of(i).position for i in content.items  # type: ignore[union-attr]
               if i.design_instance_id is not None and i.placement is not None and i.item_id not in hardware
               and i.supply_reason is not SupplyReasonV1.CUSTOMER_LIGHT_SOURCE]
    low, high = plan_bounds(boxes, origins=origins)
    centred = recentre_footprint(content, chains)
    margin = context.kcatalog.policy.board_edge_margin_mm
    recorded = content.derive_options.customer_table
    pitch, edge = DEFAULT_TABLE_GRID_MM if recorded is None else (recorded.pitch_mm, recorded.edge_offset_mm)
    reserved = [box for box in map(envelope_box, content.items if boxes else ()) if box is not None]
    laid_low, laid_high = plan_bounds([*boxes, *reserved], origins=origins)
    table = [max(laid_high[k] - laid_low[k] + 2.0 * margin + (pitch if boxes else 0.0), 2.0 * edge + pitch) for k in (0, 1)]
    # recentring puts the middle of its own footprint on the board's, so the farther side of the items decides
    middle = [(centred[0][k] + centred[1][k]) / 2.0 for k in (0, 1)]
    needed = [2.0 * (max(high[k] - middle[k], middle[k] - low[k]) + margin) for k in (0, 1)]
    changes = ["PROJECT_POSE"]
    if any(needed[0] <= b.size_x_mm + SIZE_TOL and needed[1] <= b.size_y_mm + SIZE_TOL for b in context.kcatalog.boards):
        changes.append("BOARD")
    if max(table) <= MAX_TABLE_SIZE_MM:
        changes.append("CUSTOMER_TABLE")
    return sorted(changes), table


def _placement_findings(content: AssemblyPlanContentV1, board: KBoard | None, chains: list[ResolvedChain],
                        context: Any) -> list[FindingV1]:
    """PLAN_LAYOUT placement of the design items the layout check does not hold: every item with a design instance and a
    placement, except an optic on a complete chain. Below the board: the declared body (``LabBody.below_board``), or the
    origin of an item without one below lab z = 0. Outside the board (lab x 0..size_x, y 0..size_y) and above the policy's
    highest beam height: the origin, where the item stands and the beam passes; a customer light source may stand beside
    the board. ``changes`` names what can clear each: BEAM_HEIGHT only when a beam height within the policy range alone
    can without causing the opposite finding, BOARD and CUSTOMER_TABLE only when one can hold the items."""

    if board is None:
        return []
    policy = context.kcatalog.policy
    tol = PLACEMENT_TOLERANCE_MM
    board_id = content.board_item_id
    complete = {chain.optic.item_id for chain in chains if chain.complete}
    beam = float(content.frame.translation_mm[2])
    on_a_board: tuple[list[str], list[float]] | None = None
    out: list[FindingV1] = []
    for item in content.items:
        if item.design_instance_id is None or item.placement is None or item.item_id in complete:
            continue
        pose = pose_of(item)
        assert pose is not None
        x, y, z = pose.position
        body = declared_body(item, context)
        low = z if body is None else body.z_range()[0]
        common = {"position_mm": list(pose.position), "optical_axis_lab": list(snap_vec(rotate(pose.rotation, (0.0, 0.0, 1.0)))),
                  "board_item_id": board_id, "board_size_mm": [board.size_x_mm, board.size_y_mm], "board_top_z_mm": 0.0,
                  "beam_height_mm": beam, "frame_yaw_deg": content.frame.yaw_deg,
                  **({} if body is None else {"body_z_mm": list(body.z_range())})}
        items = (item.item_id, board_id)
        if z < -tol if body is None else body.below_board(board):
            lifted = max(beam, z) - low
            changes = ["PROJECT_POSE"] + (["BEAM_HEIGHT"] if lifted <= policy.max_beam_height_mm + tol else [])
            out.append(_finding(_I.PLACEMENT_BELOW_BOARD, items, FindingCheckV1.PLAN_LAYOUT,
                                details={**common, "below_by_mm": -low, "judged_by": "ORIGIN" if body is None else "BODY",
                                         "changes": sorted(changes)}))
        dx, dy = board_overhang(board, x, y)
        axes = [axis for axis, d in (("x", dx), ("y", dy)) if d > tol]
        if axes and item.supply_reason is not SupplyReasonV1.CUSTOMER_LIGHT_SOURCE:
            on_a_board = on_a_board or _board_changes(content, chains, context)
            out.append(_finding(_I.PLACEMENT_OUTSIDE_BOARD, items, FindingCheckV1.PLAN_LAYOUT,
                                details={**common, "outside_by_mm": math.hypot(dx, dy), "outside_axes": axes,
                                         "changes": on_a_board[0], "customer_table_min_size_mm": on_a_board[1]}))
        if z > policy.max_beam_height_mm + tol:
            above = z - policy.max_beam_height_mm
            lowers = beam - above >= policy.min_beam_height_mm - tol and low - above >= -tol
            changes = ["PROJECT_POSE"] + (["BEAM_HEIGHT"] if lowers else [])
            out.append(_finding(_I.PLACEMENT_ABOVE_HEIGHT_RANGE, items, FindingCheckV1.PLAN_LAYOUT,
                                details={**common, "above_by_mm": above, "limit_mm": policy.max_beam_height_mm,
                                         "changes": sorted(changes)}))
    return out


#: The vertical items an OPTICAL_AXIS_VERTICAL finding lists (``items_total`` counts them all); the list stays within the
#: finding details' size limit.
VERTICAL_ITEM_LIST_MAX = 16
#: The system aperture addresses and the configurations each list of an OPTICAL_AXIS_VERTICAL finding's ``left_behind``
#: names (its totals count them all).
LEFT_BEHIND_LIST_MAX = 8


def project_pose_turn(project: Any) -> dict[str, Any]:
    """The ``PROJECT_POSE`` recipe that lays a design built along design Z horizontal at the beam height, as the
    ``OPTICAL_AXIS_VERTICAL`` finding states it: a quarter turn (``turn_angle_deg`` 90) about the horizontal design axis
    ``turn_axis`` (X or Y) the component origins are spread along most, X on a tie, so that spread stays horizontal, with
    the mean of the component origins as ``turn_pivot_mm``; then a move by ``translation_mm`` ``(0, 0, -H)``, ``H`` the
    pivot's height, which puts the mean height of the origins at design z = 0, where the plan puts the beam height. Both
    apply to every component and every observation plane not attached to a component (an attached one follows it).

    A ``transform`` moves those poses and nothing else, so the recipe also names what it leaves behind (``left_behind``,
    each list the first ``LEFT_BEHIND_LIST_MAX``, with its total): ``system_aperture_addresses``, the Project addresses of
    every declared system aperture (``system_aperture``, ``configurations/<id>/system_aperture``), whose entrance pupil
    the contract keeps perpendicular to design Z, so no turn can carry it: the turned Project removes each (``set_value``
    ``null``), and the pupil analyses, the cold stop, prescription export and the thermal sweep stay with the upright
    Project (``project check`` warns ``SYSTEM_APERTURE_AXIS_MISMATCH`` while one is left); and ``configuration_ids``, the
    configurations that state component or observation poses of their own, which keep them (turn those by the same rigid
    motion too, or plan the upright Project)."""

    origins = [tuple(float(v) for v in c.nominal_pose.position_mm) for c in project.components]
    spread = [max(p[k] for p in origins) - min(p[k] for p in origins) for k in (0, 1)]
    turn_axis = [0.0, 1.0, 0.0] if spread[1] > spread[0] + PLACEMENT_TOLERANCE_MM else [1.0, 0.0, 0.0]
    pivot = [sum(p[k] for p in origins) / len(origins) for k in range(3)]
    configurations = tuple(getattr(project, "configurations", None) or ())
    apertures = (["system_aperture"] if getattr(project, "system_aperture", None) is not None else []) + [
        f"configurations/{c.configuration_id}/system_aperture" for c in configurations if c.system_aperture is not None]
    posed = [c.configuration_id for c in configurations if c.component_poses or c.observation_poses]
    left = {"system_aperture_addresses": apertures[:LEFT_BEHIND_LIST_MAX], "system_apertures_total": len(apertures),
            "configuration_ids": posed[:LEFT_BEHIND_LIST_MAX], "configurations_total": len(posed)}
    return {"turn_axis": turn_axis, "turn_angle_deg": PROJECT_POSE_TURN_DEG, "turn_pivot_mm": pivot, "translation_mm": [0.0, 0.0, -pivot[2]],
            "left_behind": left}


def _vertical_axis_findings(content: AssemblyPlanContentV1, chains: list[ResolvedChain], context: Any) -> list[FindingV1]:
    """OPTICAL_AXIS_VERTICAL (INFO, the whole plan): the design items the layout check does not hold (as for the placement
    findings) whose optical axis (local +Z) is vertical in the lab within the policy's horizontal tolerance, as for a
    prescription imported along +Z, with the ``PROJECT_POSE`` recipe that lays the design horizontal (``project_pose_turn``)."""

    tolerance = context.kcatalog.policy.horizontal_tolerance
    complete = {chain.optic.item_id for chain in chains if chain.complete}
    vertical = []
    for item in content.items:
        if item.design_instance_id is None or item.placement is None or item.item_id in complete:
            continue
        pose = pose_of(item)
        assert pose is not None
        axis = rotate(pose.rotation, (0.0, 0.0, 1.0))
        if abs(axis[2]) >= 1.0 - tolerance:
            vertical.append({"item_id": item.item_id, "optical_axis_lab": list(snap_vec(axis))})
    if not vertical or not context.project.components:
        return []
    vertical.sort(key=lambda entry: entry["item_id"])
    details = {"items": vertical[:VERTICAL_ITEM_LIST_MAX], "items_total": len(vertical), **project_pose_turn(context.project),
               "beam_height_mm": float(content.frame.translation_mm[2]), "changes": ["PROJECT_POSE"]}
    return [_finding(_I.OPTICAL_AXIS_VERTICAL, (), FindingCheckV1.PLAN_LAYOUT, details=details)]


# ------------------------------------------------------------------------------------------------ supply / catalogs / optics


def _supply_findings(content: AssemblyPlanContentV1) -> list[FindingV1]:
    out = []
    for item in content.items:
        if item.supply_reason is SupplyReasonV1.OPENSCI_SUPPLIED_UNMOUNTED:
            out.append(_finding(_I.OPENSCI_SUPPLIED_UNMOUNTED, (item.item_id,), FindingCheckV1.PLAN_SUPPLY))
        if item.supply is SupplyV1.UNRESOLVED:
            out.append(_finding(_I.UNRESOLVED_SUPPLY, (item.item_id,), FindingCheckV1.PLAN_SUPPLY,
                                details={"reason": None if item.supply_reason is None else item.supply_reason.value}))
    return out


def _catalog_findings(content: AssemblyPlanContentV1, context: Any) -> list[FindingV1]:
    out = []
    for item in content.items:
        kind, sku = item.identity.kind, item.identity.opensci_sku
        known = True
        if kind in (ItemIdentityKindV1.OS_MECH, ItemIdentityKindV1.USER_MECH):
            known = context.mechanical.identity(sku) is not None
        elif kind is ItemIdentityKindV1.OS_OPT:
            known = context.product(sku) is not None
        if not known:
            out.append(_finding(_I.IDENTITY_NOT_IN_CATALOG, (item.item_id,), FindingCheckV1.PLAN_INTERFACES,
                                details={"opensci_sku": sku}))
    for catalog, (bound, supplied) in catalog_binding_changes(content, context).items():
        out.append(_finding(_I.CATALOG_BINDING_CHANGED, (), FindingCheckV1.PLAN_INTERFACES,
                            details={"catalog": catalog, "bound": bound, "supplied": supplied}))
    return out


def catalog_binding_changes(content: AssemblyPlanContentV1, context: Any) -> dict[str, tuple[Any, Any]]:
    """``{catalog: (bound, supplied)}`` of each catalog the context supplies that is not the one ``content`` is bound to
    (``mechanical``: the documents' SHA-256 values; ``optical``: the catalog version), in that order; empty when the
    plan is bound to the catalogs supplied now (a ``rebind_catalogs`` op would change nothing)."""

    out: dict[str, tuple[Any, Any]] = {}
    bound = [b.model_dump(mode="json") for b in content.bindings.mechanical]
    supplied = [r.model_dump(mode="json") for r in context.mechanical.binding()]
    if bound != supplied:
        out["mechanical"] = ([b["sha256"] for b in bound], [s["sha256"] for s in supplied])
    version = getattr(context.catalog, "catalog_version", None)
    if version is not None and version != content.bindings.optical_catalog.catalog_version:
        out["optical"] = (content.bindings.optical_catalog.catalog_version, version)
    return out


def frame_pose(content: AssemblyPlanContentV1) -> Pose:
    yaw = math.radians(content.frame.yaw_deg)
    half = yaw / 2.0
    return Pose(tuple(content.frame.translation_mm), (math.cos(half), 0.0, 0.0, math.sin(half)))  # type: ignore[arg-type]


def lab_pose_of_component(content: AssemblyPlanContentV1, component: Any) -> Pose:
    """Where the plan frame puts a Project component in the lab."""

    nominal = component.nominal_pose
    frame = frame_pose(content)
    position = frame.apply(tuple(float(v) for v in nominal.position_mm))  # type: ignore[arg-type]
    return Pose(position, q_mul(frame.rotation, tuple(float(v) for v in nominal.quaternion_wxyz)))  # type: ignore[arg-type]


def _same_pose(a: Pose, b: Pose) -> bool:
    if max(abs(x - y) for x, y in zip(a.position, b.position, strict=True)) > POSITION_TOLERANCE_MM:
        return False
    norm = math.sqrt(sum(c * c for c in a.rotation)) * math.sqrt(sum(c * c for c in b.rotation))
    return abs(abs(sum(x * y for x, y in zip(a.rotation, b.rotation, strict=True))) / norm - 1.0) <= ROTATION_DOT_TOLERANCE


#: The configurations a CONFIGURATION_NOT_SELECTED finding or refusal lists (``configurations_total`` counts them all).
CONFIGURATION_LIST_MAX = 32


def configuration_details(project: Any) -> dict[str, Any]:
    """The configurations a Project declares, as the ``CONFIGURATION_NOT_SELECTED`` finding and refusal state them:
    ``configurations`` (Project order, the first ``CONFIGURATION_LIST_MAX``), ``configurations_total`` and
    ``geometry_matches``, those of the listed configurations whose component poses (position and rotation) equal the
    base Project's. Observation planes, targets and apertures are not compared: a plan mounts components only."""

    declared = tuple(project.configurations or ())
    base = {c.instance_id: _nominal(c.nominal_pose) for c in project.components}
    listed = declared[:CONFIGURATION_LIST_MAX]
    matches = [c.configuration_id for c in listed
               if all(o.instance_id in base and _same_pose(_nominal(o.nominal_pose), base[o.instance_id]) for o in c.component_poses)]
    return {"configurations": [c.configuration_id for c in listed], "configurations_total": len(declared),
            "geometry_matches": matches}


def _nominal(pose: Any) -> Pose:
    return Pose(tuple(float(v) for v in pose.position_mm), tuple(float(v) for v in pose.quaternion_wxyz))  # type: ignore[arg-type]


def _declared_exit_finding(item: PlanItemV1, project: Any, component: Any) -> FindingV1 | None:
    """DECLARED_OPTIC_BEAM_PATH_UNDEFINED of a design item whose Project component uses a declared optical model that
    does not say where the beam leaves it (``declared.declared_optic``: ``FRAME_REQUIRED`` / ``PORTS_REQUIRED``)."""

    optic = declared_optic(project, component)
    if optic is None or optic.beam_path_undefined is None:
        return None
    return _finding(_I.DECLARED_OPTIC_BEAM_PATH_UNDEFINED, (item.item_id,), FindingCheckV1.PLAN_OPTICS,
                    details={"instance_id": component.instance_id, "reason": optic.beam_path_undefined,
                             "fields": [optic.missing_field]})


def project_findings(content: AssemblyPlanContentV1, project: Any) -> list[FindingV1]:
    """PLAN_PROJECT_MISMATCH: pose or instance disagreement between the plan's design items and their Project.
    DECLARED_OPTIC_BEAM_PATH_UNDEFINED: a design item's declared optical model does not say where the beam leaves it.
    CONFIGURATION_NOT_SELECTED (the whole plan): the Project declares configurations, and the plan mounts its base
    geometry (``configuration_details``)."""

    out = []
    components = {c.instance_id: c for c in project.components}
    seen = set()
    for item in content.items:
        instance = item.design_instance_id
        if instance is None:
            continue
        seen.add(instance)
        component = components.get(instance)
        pose = pose_of(item)
        if component is None:
            out.append(_finding(_I.PLAN_PROJECT_MISMATCH, (item.item_id,), FindingCheckV1.PLAN_OPTICS,
                                details={"instance_id": instance, "reason": "NOT_IN_PROJECT"}))
        elif pose is not None and not _same_pose(pose, lab_pose_of_component(content, component)):
            expected = lab_pose_of_component(content, component)
            out.append(_finding(_I.PLAN_PROJECT_MISMATCH, (item.item_id,), FindingCheckV1.PLAN_OPTICS,
                                details={"instance_id": instance, "reason": "POSE_DIFFERS",
                                         "plan_position_mm": list(pose.position), "project_position_mm": list(expected.position)}))
        if component is not None:
            undefined = _declared_exit_finding(item, project, component)
            if undefined is not None:
                out.append(undefined)
    for instance in sorted(set(components) - seen):
        out.append(_finding(_I.PLAN_PROJECT_MISMATCH, (), FindingCheckV1.PLAN_OPTICS,
                            details={"instance_id": instance, "reason": "NOT_IN_PLAN"}))
    if project.configurations:
        out.append(_finding(_I.CONFIGURATION_NOT_SELECTED, (), FindingCheckV1.PLAN_OPTICS, details=configuration_details(project)))
    return out


def _collision_findings(content: AssemblyPlanContentV1, board: KBoard | None, chains: list[ResolvedChain],
                        context: Any) -> list[FindingV1]:
    """Check the actual item poses, also after edits and a partial search fallback.

    Only direct mechanical mates share volume. Their closure, thread, depth and fixation
    checks still apply. In particular a fork is not allowed through a neighbouring tube.
    """
    out: list[FindingV1] = []
    policy = context.kcatalog.policy
    pin = content.derive_options.collision_sha256
    frame = frame_pose(content)
    segments = [(frame.apply(p), frame.apply(q), axis.through[i:i + 2] if axis.through else ())
                for axis in context.beam_axes
                for i, (p, q) in enumerate(zip(axis.points_design_mm, axis.points_design_mm[1:]))]
    mates = {frozenset((link.a_item_id, link.b_item_id)) for link in content.links
             if link.kind in (ChainLinkKindV1.MOUNT_ON_POST, ChainLinkKindV1.POST_IN_HOLDER, ChainLinkKindV1.HOLDER_IN_CLAMP)}
    chain_of = {item.item_id: chain.optic.design_instance_id for chain in chains
                for item in (chain.mount, chain.post, chain.holder, chain.clamp) if item is not None}
    previous: dict[str, list[YawBox]] = {}
    half = policy.inter_chain_clearance_mm / 2

    def report(code: PlanFindingCodeV1, *ids: str, **details: Any) -> None:
        out.append(make_finding(code, ids, check=FindingCheckV1.PLAN_LAYOUT, source=FindingSourceV1.CHECK,
                                basis=FindingBasisV1.CONSERVATIVE_PROFILE,
                                details={"collision_sha256": pin, **details}))

    for item in content.items:
        if (item.role is ItemRoleV1.OPTIC and item.mounting is MountingV1.ANCHOR
                and item.supply is SupplyV1.OPENSCI and item.supply_reason is None):
            # The requested support was demoted to a bare anchor. Never call its clearance verified.
            report(_I.LAYOUT_NOT_EVALUATED, item.item_id, reason="COLLISION_GEOMETRY_UNVERIFIED")
        if item.identity.kind not in (ItemIdentityKindV1.OS_MECH, ItemIdentityKindV1.USER_MECH):
            continue
        key = item.item_id
        part = context.kcatalog.member(item.identity.opensci_sku)
        pose = pose_of(item)
        if part is None or not part.collision or pose is None or not is_yaw_only(pose.rotation):
            report(_I.LAYOUT_NOT_EVALUATED, key, reason="COLLISION_GEOMETRY_UNVERIFIED")
            continue
        if item.role is ItemRoleV1.BREADBOARD:
            continue  # boundary and hole lattice checked analytically
        bodies = collision_bodies(part, key, pose)
        if board is not None:
            edge = policy.board_edge_margin_mm - POSITION_TOLERANCE_MM
            if any(b.bounds[0] < edge or b.bounds[1] < edge or b.bounds[3] > board.size_x_mm - edge
                   or b.bounds[4] > board.size_y_mm - edge for b in bodies):
                report(_I.BOARD_TOO_SMALL, key, reason="COLLISION_BODY_OVERHANG")
        for start, end, endpoints in segments:
            if chain_of.get(key) not in endpoints and any(
                    (segment_box_hit(start, end, b, margin=policy.beam_clearance_mm) or 0) > POSITION_TOLERANCE_MM
                    for b in bodies):
                report(_I.BEAM_CLEARANCE, key, reason="COLLISION_BODY_IN_BEAM")
                break
        for other, group in previous.items():
            same = key in chain_of and chain_of[key] == chain_of.get(other)
            if same and frozenset((key, other)) in mates:
                continue
            margin = 0.0 if same else half
            depth = max(overlap_depth(a.inflated(margin), b.inflated(margin)) for a in bodies for b in group)
            if depth > POSITION_TOLERANCE_MM:
                report(_I.SUPPORTS_COLLIDE, key, other, clearance_mm=2 * margin, overlap_mm=depth)
        previous[key] = bodies
    return out


def plan_findings(content: AssemblyPlanContentV1, context: Any) -> list[FindingV1]:
    """Every plan-level finding of a revision's decisions (module docstring)."""

    board = board_view(content, context)
    chains = resolved_chains(content, context)
    out = _supply_findings(content) + _catalog_findings(content, context) + project_findings(content, context.project)
    for chain in chains:
        if chain.bad_clamp:
            out.append(_finding(_I.INTERFACE_MISMATCH, (chain.holder.item_id, (chain.clamp or chain.post).item_id),
                                FindingCheckV1.PLAN_INTERFACES, interface=ChainLinkKindV1.HOLDER_IN_CLAMP,
                                details={"rule": "INCOMPATIBLE_FORK_OR_CONTACT"}))
        if chain.complete:
            out += _chain_findings(chain, board, content.board_item_id, context)
        out += _dof_findings(chain.optic)
    out += _oblique_findings(chains, context)
    if content.derive_options.collision_sha256:
        out += _collision_findings(content, board, chains, context)
    out += _fixation_findings(chains, board, content.board_item_id)
    out += _intrusion_findings(content, chains)
    out += _placement_findings(content, board, chains, context)
    out += _vertical_axis_findings(content, chains, context)
    unique: dict[str, FindingV1] = {}
    for finding in out:
        unique.setdefault(finding.finding_id, finding)
    return list(unique.values())


__all__ = ["ResolvedChain", "board_view", "chain_items", "envelope_box", "frame_pose", "lab_pose_of_component", "plan_findings",
           "pose_of", "project_findings", "project_pose_turn", "recentre_footprint", "resolved_chains"]
