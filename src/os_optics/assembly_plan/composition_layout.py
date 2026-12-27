"""One board, immutable native supports and the resource ledger for a single layout attempt."""

from itertools import pairwise, product
from math import cos, hypot, radians, sin

from ._preview_pose import pose
from .collision import CollisionGeometry
from .component_trials import TrialError
from .composition_openings import opening_checks
from .kernel.assemble import board_pose, placed_bodies, round_footprint
from .kernel.geometry import Pose, YawBox, is_yaw_only, overlap_depth, q_conj, rotate, segment_box_hit, sub
from .kernel.resolve import _hole_xy
from .part_settings import neutral_box, separated, within
from .run_axes import matched_axes

_CONTACT_MM = 1e-6
_ZERO = Pose((0.0, 0.0, 0.0))


def read_pose(row):
    return Pose(tuple(row["position_mm"]), tuple(row["quaternion_wxyz"]))


def coordinates(p):
    return pose(p.position, p.rotation)


def yaw(degrees):
    angle = radians(degrees) / 2
    return cos(angle), 0.0, 0.0, sin(angle)


def outer(bounds, frame):
    """Enclose a tilted part using all eight corners, including its local datum offset."""
    vertices = [frame.apply(corner) for corner in product(*zip(bounds[:3], bounds[3:], strict=True))]
    return [f(values) for f in (min, max) for values in zip(*vertices, strict=True)]


def _geometry(owner, profile, frame, foot=None):
    if not profile or profile["mode"] == "unverified":
        return "unverified", []
    if profile["mode"] == "solid" and is_yaw_only(frame.rotation):
        model = CollisionGeometry.model_validate(profile)
        return "solid", placed_bodies(model, owner, frame, foot)
    bounds = outer(profile["bounds_mm"], frame)
    return "screen", [YawBox(owner, tuple(bounds[:3]), tuple(bounds[3:]), _ZERO)]


def envelope(bounds):
    return {"mode": "screen", "bounds_mm": bounds}


def _through_bore(frame, radius, box, start, end):
    """Only waive a box hit when the axis stays inside the clear circular bore throughout its axial slab."""
    inv = q_conj(frame.rotation)
    a, b = (rotate(inv, sub(p, frame.position)) for p in (start, end))
    z = [rotate(inv, sub(p, frame.position))[2] for p in product(*zip(box.bounds[:3], box.bounds[3:]))]
    if abs(a[2] - b[2]) < _CONTACT_MM:
        return False
    # The norm of a line segment is convex. Its maximum is attained at an endpoint.
    for edge in (min(z), max(z)):
        t = min(1.0, max(0.0, (edge - a[2]) / (b[2] - a[2])))
        if hypot(*(a[i] + t * (b[i] - a[i]) for i in (0, 1))) >= radius - _CONTACT_MM:
            return False
    return True


class Layout:
    def __init__(self, planner, board, request, *, legacy=False):
        self.legacy = legacy
        catalog = getattr(planner, "catalog", None)
        self.feet = {} if legacy or catalog is None else {
            holder.identity: foot for holder in catalog.holders if (foot := round_footprint(holder))
        }
        self.board = board
        self.identities = planner.identities
        self.settings = getattr(planner, "part_settings", {})
        self.neutral = {}
        self.screen_allowances = {}
        self.refinements = []
        self.rows = {}
        self.holes = {}
        self.targets = {}
        self.anchors = set()
        self.joints = []
        self.extras = []
        self.unattached = []
        self.removed = []
        self.boxes = []
        self.risks = []
        self.openings = [] if request.get("check_openings") else None
        self.traced = {}
        self.beams = []
        self.project = None
        self.observation_points = {}
        self.receiver_targets = request.get("stage_targets", {})
        self.check_receivers = request.get("check_receivers", False) or any(
            "observation" in c or "receiver" in c for g in request.get("groups", []) for c in g["choices"]
        )
        self.results = {}
        self.board_id = "board"
        self.group = None
        if planner.native:
            self._import(*planner.native)
        else:
            self.add("board", board.identity, "BREADBOARD", board_pose(board), None)
        self.claim("reserved", request.get("occupied", []))
        for index, box in enumerate(request.get("obstacles_mm", [])):
            obstacle = YawBox(f"keepout-{index}", tuple(box[:3]), tuple(box[3:]), _ZERO)
            for _, mode, bound in self.boxes:
                if mode != "reserved" and overlap_depth(bound, obstacle) > _CONTACT_MM:
                    raise TrialError("BASE_IN_KEEPOUT", item=bound.owner, obstacle=obstacle.owner)
            self.boxes.append((None, "reserved", obstacle))

    def _import(self, revision, context, _findings):
        self.board_id = revision.board_item_id
        if revision.item(self.board_id).identity.opensci_sku != self.board.identity:
            raise TrialError("BOARD_LOCKED")
        transform = Pose(revision.frame.translation_mm, yaw(revision.frame.yaw_deg))
        self.project = context.project.payload()
        for component in self.project["components"]:
            component["nominal_pose"] = coordinates(transform.compose(read_pose(component["nominal_pose"])))
        for obs, plane in zip(self.project["observations"], context.project.observations, strict=True):
            point = context.project.observation_design_pose(plane).position_mm
            self.observation_points[plane.observation_id] = list(transform.apply(point))
            if plane.device_instance_id is None:
                obs["pose"] = coordinates(transform.compose(read_pose(obs["pose"])))
        matched = matched_axes(revision, context) if self.openings is not None or self.check_receivers else {}
        for path in context.beam_axes:
            axis = matched.get(path.path_key, path)
            if path.path_key in matched:
                self.traced[path.path_key] = dict(path_id=axis.path_id, wavelength_nm=axis.wavelength_nm)
            self.beams.extend(
                (path.path_key, transform.apply(a), transform.apply(b), axis.through[i:i + 2] if axis.through else ())
                for i, (a, b) in enumerate(pairwise(axis.points_design_mm))
            )
        for item in revision.items:
            placement = item.placement
            if not placement:
                raise TrialError("UNPLACED_BASE_ITEM", item=item.item_id)
            parent = placement.support.parent_item_id if placement.support else None
            profile = None
            if item.role.value == "OPTIC" and (product_row := context.catalog.get(item.identity.opensci_sku)):
                from .optics import mechanics_of
                from .kernel.catalog import OpticMechanicsV1

                optic = mechanics_of(product_row)
                if isinstance(optic, OpticMechanicsV1):
                    r = optic.size_mm / 2
                    profile = envelope([-r, -r, optic.axial_min_mm, r, r, optic.axial_max_mm])
            self.add(
                item.item_id,
                item.identity.opensci_sku,
                item.role.value,
                read_pose(placement.pose_in_lab.model_dump()),
                parent,
                quantity=item.quantity,
                profile=profile,
                project_instance=item.design_instance_id,
            )
            if item.design_instance_id:
                self.targets[item.design_instance_id] = item.item_id
                if item.role.value == "COMPONENT" or (item.mounting and item.mounting.value == "ANCHOR"):
                    self.anchors.add(item.item_id)
            if placement.fixation:
                self.claim(item.item_id, placement.fixation.board_holes)
        self.joints.extend(link.model_dump(mode="json", exclude_none=True) for link in revision.links)

    def grid(self, ij):
        if (
            not isinstance(ij, (list, tuple))
            or len(ij) != 2
            or any(type(n) is not int or not 0 <= n < count for n, count in zip(ij, self.board.hole_count))
        ):
            raise TrialError("INVALID_BOARD_HOLE", hole=ij)
        return _hole_xy(self.board, *ij)

    def claim(self, owner, holes):
        for ij in holes:
            self.grid(ij)
            key = tuple(ij)
            if key in self.holes:
                raise TrialError("BOARD_HOLE_OCCUPIED", hole=ij, owner=self.holes[key], attempted=owner)
            self.holes[key] = owner

    def target(self, instance, role="OPTIC"):
        """Reserve an existing anchor for this group, retaining its world pose and quantity."""
        item = self.targets.get(instance) if isinstance(instance, str) else None
        if not item or self.project is None or self.rows[item]["role"] != role:
            raise TrialError("PROJECT_TARGET_REQUIRED", instance=instance, role=role)
        if item not in self.anchors or self.rows[item]["parent"] is not None:
            raise TrialError("PROJECT_TARGET_UNAVAILABLE", instance=instance)
        self.anchors.remove(item)
        own = [(mode, b) for _, mode, b in self.boxes if b.owner == item]
        self.boxes = [entry for entry in self.boxes if entry[2].owner != item]
        for mode, box in own:
            self._check(mode, box, target=instance)
        return item

    def bind(self, item, parent):
        row = self.rows[item]
        if not self.group or self.rows[parent]["group"] != self.group or row["parent"] is not None:
            raise TrialError("INVALID_COMPOSITION_PARENT", item=item, parent=parent)
        row["parent"] = parent
        self.joints.append(dict(child=item, parent=parent, relation=row["role"], group=self.group))

    def _check(self, mode, box, *, target=None, bore=None, checks=None, mirror_passages=None, terminal_segments=()):
        if self.group is not None:
            lo, hi = box.bounds[:3], box.bounds[3:]
            if min(lo[0], lo[1], self.board.size_x_mm - hi[0], self.board.size_y_mm - hi[1]) < -_CONTACT_MM:
                raise TrialError("BOARD_EDGE", item=box.owner, bounds_mm=box.bounds)
            for index, (key, start, end, ends) in enumerate(self.beams):
                if segment_box_hit(start, end, box) is not None:
                    if target is not None and target in ends:
                        continue
                    if mirror_passages and index in mirror_passages:
                        continue  # Both legs verified at the ring, mouth and bevel of this housing.
                    if index in terminal_segments:
                        continue  # Only the incident leg ending on this receiver's verified front face.
                    if bore is not None:
                        row = self.rows[bore[0]]
                        if row["project_instance"] in ends and _through_bore(read_pose(row["pose"]), bore[1], box, start, end):
                            continue
                    if mode == "solid":
                        raise TrialError("BEAM_AXIS_OBSTRUCTED", item=box.owner, beam=key)
                    if checks and index in checks:
                        check = checks[index]
                        self.openings.append(dict(item=box.owner, beam=key, **check))
                        if check["risk"]:
                            self.risks.append(dict(code=check["risk"], item=box.owner, beam=key, segment=index))
                        continue
                    self.risks.append(dict(code="BEAM_ENVELOPE_OVERLAP", item=box.owner, beam=key))
            for group, other_mode, other in self.boxes:
                if group == self.group:
                    continue  # Internal fits are checked by the selected specialized planner.
                depth = overlap_depth(box, other)
                if depth > _CONTACT_MM:
                    pair = dict(items=[box.owner, other.owner], depth_mm=depth)
                    if other_mode == "reserved":
                        raise TrialError("INTER_GROUP_COLLISION", **pair)
                    if separated(box, other, self.neutral):
                        self.refinements.append(dict(code="SEPARATED_BY_STATIC_CAD_BOUNDS", **pair))
                        continue
                    if mode == other_mode == "solid":
                        raise TrialError("INTER_GROUP_COLLISION", **pair)
                    limits = [self.screen_allowances.get(item, 0) for item in pair["items"]]
                    if sum(limits) > 0:
                        pair.update(allowances_mm=limits, limit_mm=sum(limits))
                        if within(depth, sum(limits)):
                            self.refinements.append(dict(code="CONDITIONAL_ENVELOPE_CONTACT", **pair))
                            continue
                    self.risks.append(dict(code="ENVELOPE_OVERLAP", **pair))
        self.boxes.append((self.group, mode, box))

    def add(
        self, name, sku, role, frame, parent, *, profile=None, moving_frames=(), quantity=1, bore=None, opening=None,
        mirror_passages=None, terminal_segments=(), **extra
    ):
        if name in self.rows or (self.group and parent not in self.rows):
            raise TrialError("INVALID_COMPOSITION_PARENT", item=name, parent=parent)
        foot = None
        if profile is None:
            profile = self.identities.get(sku, {}).get("collision")
            if role == "POST_HOLDER" and not moving_frames:
                foot = self.feet.get(sku)
        mode, bodies = _geometry(name, profile, frame, foot)
        settings = self.settings.get(sku)
        if settings and mode == "solid":
            refined = neutral_box(self.identities[sku], settings, name, frame, profile, moving_frames)
            if refined:
                self.neutral[name] = refined
        if settings and mode == "screen" and not moving_frames:
            self.screen_allowances[name] = settings.get("envelope_mm", 0)
        if mode != "unverified" and any(p != frame for p in moving_frames):
            boxes = [outer(profile["bounds_mm"], p) for p in (frame, *moving_frames)]
            lo = tuple(map(min, zip(*(b[:3] for b in boxes))))
            hi = tuple(map(max, zip(*(b[3:] for b in boxes))))
            mode, bodies = "screen", [YawBox(name, lo, hi, _ZERO)]
        checks = None
        if (self.openings is not None and opening and opening[0] and mode == "screen" and not moving_frames
                and role in ("IRIS_DIAPHRAGM", "LENS_TUBE", "TUBE_CLAMP", "MOUNT")):
            target, placement = opening
            instance = self.rows[target]["project_instance"]
            part = self.identities[sku]
            if instance and part["kind"] == role and profile == part["collision"]:
                checks = opening_checks(self.beams, instance, part, placement, frame, traced=bool(self.traced))
        if role != "BREADBOARD":
            for i, body in enumerate(bodies):
                self._check(mode, body, bore=bore, checks=checks, mirror_passages=mirror_passages if i == 0 else None,
                            terminal_segments=terminal_segments if i == 0 else ())
        self.rows[name] = dict(
            id=name,
            sku=sku,
            role=role,
            group=self.group,
            parent=parent,
            quantity=quantity,
            pose=coordinates(frame),
            collision=mode,
            bounds_mm=[list(b.bounds) for b in bodies],
            **extra,
        )
        if self.group:
            self.joints.append(dict(child=name, parent=parent, relation=role, group=self.group))
        return name

    def housing(self, name, frame, placement):
        row = self.rows[name]
        r = max(s["diameter_mm"] for s in placement["sections"]) / 2
        off = placement["emission_depth_mm"]
        length = placement["sections"][-1]["end_mm"]
        mode, bodies = _geometry(name, envelope([off - length, -r, -r, off, r, r]), frame)
        for body in bodies:
            self._check(mode, body)
        row.update(collision=mode, bounds_mm=[list(b.bounds) for b in bodies])

    def hardware(self, accessories=(), removed=()):
        for dest, items in ((self.extras, accessories), (self.removed, removed)):
            dest.extend(dict(item, group=self.group) for item in items)

    def export(self):
        parts = list(self.rows.values())
        return dict(
            board=self.board_id,
            occupied=[dict(grid=list(hole), owner=key) for hole, key in sorted(self.holes.items())],
            attachments=self.joints,
            groups=self.results,
            design_bom=dict(parts=parts, accessories=self.extras, removed=self.removed, local_only=self.unattached),
            purchase_bom=[],
            screening=dict(
                scope="STATIC_CROSS_GROUP",
                risks=self.risks,
                beam_segments=len(self.beams),
                unverified=[row["id"] for row in parts if row["collision"] == "unverified"],
                limits=["INTERNAL_FITS_AS_REPORTED", "NO_SWEPT_VOLUME", "NO_OPTICAL_REVALIDATION"],
                **({"openings": self.openings} if self.openings is not None else {}),
                **({"chief_axes": self.traced} if self.traced else {}),
                **({"part_settings": {row["sku"]: self.settings[row["sku"]] for row in parts
                                      if row["sku"] in self.settings}, "refinements": self.refinements}
                   if self.settings else {}),
            ),
        )
