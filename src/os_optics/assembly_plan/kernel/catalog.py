"""The kernel's read-only view of the public mechanical catalog (``opensci.public_mechanical_catalog`` 1.0).

A ``KernelCatalog`` holds one frozen view per catalog identity (``KPost``, ``KHolder``, ``KMount``, ``KBoard``): exactly
the engineering parameters the kernel's rules read, the per-parameter basis, the neutral visual primitives and the
identity itself (``OS-MECH-*`` or a customer's ``USER-MECH-*``), which is also the kernel's last tie-break. One identity is
one profile: a published identity realized by several equivalent parts carries the conservative profile of them all
(``IdentityProfileV1``), so a fit judged on the identity holds for each of them.

Mechanical part frames (``frames = opensci.mechanical_part_frames.v1``) are yaw-only frames with +z up:

* POST: origin at the bottom face centre; the top stud face is at z = length;
* POST_HOLDER: origin at the bottom face centre on the post axis; the bore opens at z = height; an integrated fork
  extends along +x;
* MOUNT: origin at the post-interface point (the bottom tapped hole, on the post axis); +x is the optical axis of the
  held optic (for a reflector, the outward face normal); the optic's seat centre is at ``(seat_x, 0, centre_height)``;
* BREADBOARD: origin at a board corner on the board's bottom face; the top is at z = thickness, holes lie on the
  top at ``(edge + i * pitch, edge + j * pitch)``.

``OpticMechanicsV1`` is the kernel's view of one OpenSci optical product (``assembly_plan.optics`` derives it from the
public optical catalog).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Literal

from ..collision import CollisionCatalog, CollisionGeometry
from ..mechanical.model import (
    DEFAULT_MAX_GEOMETRY_CHECKS,
    FACT_BASES,
    BoxV1,
    CubeSeatV1,
    LensSeatV1,
    GimbalV1,
    ThreePointV1,
    SelfCenteringV1,
    RectangularFilterV1,
    RotationReferenceV1,
    ClearEdgeV1,
    LensTubeIdentityV1,
    BreadboardIdentityV1,
    ForkBaseV1,
    ForkClampIdentityV1,
    RoundBaseV1,
    MechanicalIdentityBaseV1,
    MechanicalSources,
    MechanismKindV1,
    MountHoldsV1,
    MountIdentityV1,
    MountKindV1,
    MountMechanismV1,
    OpticShapeV1,
    PostFasteningV1,
    PostHolderIdentityV1,
    PostIdentityV1,
    PublicBasisV1,
    PublicResolverPolicyV1,
    IrisDiaphragmIdentityV1,
    LaserClampIdentityV1,
    DetectorAdapterIdentityV1,
    ObservationScreenIdentityV1,
    ThreadAdapterIdentityV1,
    TranslationStageIdentityV1,
    TubeClampIdentityV1,
    VisualPrimitiveV1,
)

#: The kernel's policy is the public derivation policy of the mechanical catalog.
ResolverPolicyV1 = PublicResolverPolicyV1
#: The default colour of a board view built from a customer table (a neutral dark grey).
CUSTOMER_TABLE_COLOR = (0.25, 0.26, 0.28)
#: The kernel's role of each catalog kind (the part roles of a realization).
ROLE_POST = "POST"
ROLE_HOLDER = "POST_HOLDER"
ROLE_MOUNT = "OPTIC_MOUNT"
ROLE_BOARD = "BREADBOARD"

OpticCategory = Literal["LENS", "MIRROR", "BEAMSPLITTER_CUBE", "BEAMSPLITTER_PLATE", "FILTER", "WAVEPLATE", "POLARIZER", "WINDOW"]


@dataclass(frozen=True, kw_only=True)
class KMember:
    """What every catalog identity view carries. ``basis`` maps a parameter to its ``PublicBasisV1`` value; a parameter
    without an entry is not recorded (``basis_of`` is None, which the kernel's fact rule treats as no assumption)."""

    identity: str
    collision: CollisionGeometry | None = None
    publisher: str = "OPENSCI"
    display_name: str = ""
    display_name_zh_cn: str | None = None
    profile: str = "SINGLE"
    conservative_parameters: tuple[str, ...] = ()
    basis: tuple[tuple[str, str], ...] = ()
    visual: tuple[VisualPrimitiveV1, ...] = ()
    color_rgb: tuple[float, float, float] = CUSTOMER_TABLE_COLOR

    def basis_of(self, parameter: str) -> PublicBasisV1 | None:
        value = dict(self.basis).get(parameter)
        return None if value is None else PublicBasisV1(value)

    @property
    def bases(self) -> frozenset[PublicBasisV1]:
        """Every basis any parameter of the identity rests on."""
        return frozenset(PublicBasisV1(value) for _, value in self.basis)

    @property
    def conservative(self) -> bool:
        return self.profile == "CONSERVATIVE"


@dataclass(frozen=True, kw_only=True)
class KPost(KMember):
    role: Literal["POST"] = ROLE_POST
    diameter_mm: float
    bottom_relief_mm: float | None = None
    top_relief_mm: float | None = None
    length_mm: float
    top_thread: str  # the stud that enters the mount's post interface
    top_stud_removable: bool | None = None
    upper_tapped_thread: str | None = None
    upper_thread_marked_depth_mm: float | None = None
    upper_effective_thread_depth_mm: float | None = None


@dataclass(frozen=True, kw_only=True)
class KClamp(KMember):
    role: Literal["FORK_CLAMP"] = "FORK_CLAMP"
    fork: ForkClampIdentityV1


@dataclass(frozen=True, kw_only=True)
class KHolder(KMember):
    role: Literal["POST_HOLDER"] = ROLE_HOLDER
    post_diameter_mm: float
    height_mm: float
    tube_diameter_mm: float
    #: How deep a post may be inserted (mm below the bore opening).
    insertion_min_mm: float
    insertion_max_mm: float
    base: ForkBaseV1 | RoundBaseV1 | ForkClampIdentityV1
    clamp: KClamp | None = None
    round_base: RoundBaseV1 | None = None
    knob_solid_mm: BoxV1 | None = None
    tool_space_mm: BoxV1 | None = None

    def paired(self, post: KPost, clamp: KClamp | None) -> KHolder | None:
        """Resolve the slot owner and the post-dependent contact interval before ranking."""
        if not isinstance(self.base, RoundBaseV1):
            return self if self.clamp == clamp else None
        if clamp is None or post.bottom_relief_mm is None or post.top_relief_mm is None:
            return None
        fork = clamp.fork
        low = self.insertion_min_mm + post.bottom_relief_mm
        high = min(self.insertion_max_mm, post.length_mm - post.top_relief_mm)
        if (fork.compatible_tube_diameter_mm != self.tube_diameter_mm or self.base.thickness_mm != fork.shoulder_height_mm
                or not fork.opening_diameter_mm < self.base.diameter_mm < fork.shoulder_diameter_mm
                or fork.slot_start_mm < (self.base.diameter_mm + float(fork.thread[1:])) / 2 or low > high):
            return None
        basis = dict(self.basis)
        # Both limits depend on a post end and a nominal contact model, even if a diameter is documented.
        basis.update({"insertion_min_mm": "PREVIEW_ASSUMPTION", "insertion_max_mm": "PREVIEW_ASSUMPTION",
                      "base.slot": fork.basis.get("slot.end_centers_mm", "PREVIEW_ASSUMPTION")})
        return replace(self, base=fork, round_base=self.base, clamp=clamp, insertion_min_mm=low, insertion_max_mm=high,
                       basis=tuple(sorted(basis.items())))


@dataclass(frozen=True, kw_only=True)
class KMount(KMember):
    """``post_fastening`` is the one way the mount is fixed to its post when it is not the plain stud joint (None: the
    plain stud); ``fastening_options`` lists every way the identity allows (several for a conservative profile)."""

    role: Literal["OPTIC_MOUNT"] = ROLE_MOUNT
    mount_kind: MountKindV1
    holds: MountHoldsV1
    post_thread: str  # the bottom tapped hole the post stud enters
    compatible_post_skus: tuple[str, ...] | None = None
    post_fastening: str | None = None
    fastening_options: tuple[str, ...] = (PostFasteningV1.PLAIN_STUD.value,)
    centre_height_mm: float
    #: Position along +x of the stop the optic's rear face rests against (None: the optic is centred on the post axis).
    seat_stop_x_mm: float | None = None
    cube_seat: CubeSeatV1 | None = None
    lens_seat: LensSeatV1 | None = None
    envelope: BoxV1  # in the mount frame
    mechanisms: tuple[MountMechanismV1, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "mount_kind", MountKindV1(self.mount_kind))  # (the kernel compares kinds by identity)

    def accepts_post(self, post: KPost) -> bool:
        return post.top_thread == self.post_thread and (
            self.compatible_post_skus is None or post.identity in self.compatible_post_skus)

    @property
    def seat_stop_varies(self) -> bool:
        """A range can be intersected, but differing stops provide no common axial placement."""
        return (self.lens_seat is None and self.cube_seat is None
                and "seat_stop_x_mm" in self.conservative_parameters)


@dataclass(frozen=True, kw_only=True)
class KGimbal(KMember):
    """Slotted reflective mount, served by a component preview and excluded from threaded post chains."""

    role: Literal["OPTIC_MOUNT"] = ROLE_MOUNT
    holds: MountHoldsV1
    gimbal: GimbalV1
    centre_height_mm: float
    envelope: BoxV1


@dataclass(frozen=True, kw_only=True)
class KClearEdge(KMember):
    """Open-sided mirror mount, excluded from threaded post chains."""

    role: Literal["OPTIC_MOUNT"] = ROLE_MOUNT
    holds: MountHoldsV1
    clear_edge: ClearEdgeV1
    centre_height_mm: float
    envelope: BoxV1


@dataclass(frozen=True, kw_only=True)
class KThreePoint(KMember):
    """Preview-only three-adjuster mount with two unverified support interfaces."""

    role: Literal["OPTIC_MOUNT"] = ROLE_MOUNT
    holds: MountHoldsV1
    three_point: ThreePointV1
    centre_height_mm: float
    envelope: BoxV1


@dataclass(frozen=True, kw_only=True)
class KSelfCentering(KMember):
    """Preview geometry kept outside the automatic support candidate pool."""

    role: Literal["OPTIC_MOUNT"] = ROLE_MOUNT
    self_centering: SelfCenteringV1
    centre_height_mm: float
    envelope: BoxV1


@dataclass(frozen=True, kw_only=True)
class KRectangularFilter(KMember):
    """Static preview kept outside the automatic support candidate pool."""

    role: Literal["OPTIC_MOUNT"] = ROLE_MOUNT
    rectangular_filter: RectangularFilterV1
    envelope: BoxV1


RECTANGULAR_FILTER_SUPPORT_UNSUPPORTED = "RECTANGULAR_FILTER_SUPPORT_CHAIN_UNSUPPORTED"
SELF_CENTERING_SUPPORT_UNSUPPORTED = "SELF_CENTERING_SUPPORT_CHAIN_UNSUPPORTED"
THREE_POINT_SUPPORT_UNSUPPORTED = "THREE_POINT_SUPPORT_CHAIN_UNSUPPORTED"
CLEAR_EDGE_SUPPORT_UNSUPPORTED = "CLEAR_EDGE_SUPPORT_CHAIN_UNSUPPORTED"


ROTATION_REFERENCE_SUPPORT_UNSUPPORTED = "ROTATION_REFERENCE_SUPPORT_CHAIN_UNSUPPORTED"


@dataclass(frozen=True, kw_only=True)
class KRotationReference(KMember):
    """A catalog lookup view with no selectable support interfaces."""

    role: Literal["OPTIC_MOUNT"] = ROLE_MOUNT
    rotation_reference: RotationReferenceV1
    centre_height_mm: float
    envelope: BoxV1


@dataclass(frozen=True, kw_only=True)
class KBoard(KMember):
    role: Literal["BREADBOARD"] = ROLE_BOARD
    size_x_mm: float
    size_y_mm: float
    thickness_mm: float
    pitch_mm: float
    edge_offset_mm: float  # outermost hole centre to the board edge
    thread: str

    @property
    def underside_clearance_mm(self) -> float:
        """Distance from the common top face to the highest possible supporting surface."""
        if self.collision is not None and self.collision.min_thickness_mm is not None:
            return self.collision.min_thickness_mm
        return self.thickness_mm

    @property
    def hole_count(self) -> tuple[int, int]:
        def count(size: float) -> int:
            return int(round((size - 2 * self.edge_offset_mm) / self.pitch_mm)) + 1

        return count(self.size_x_mm), count(self.size_y_mm)


@dataclass(frozen=True, kw_only=True)
class OpticMechanicsV1:
    """The mechanical facts of one OpenSci optical product (``optical_sku``).

    ``axial_min_mm``/``axial_max_mm``: the optic's extent along its local +Z (optical axis / face normal) in its own
    design frame, e.g. [0, 6.79] for a lens whose frame origin is its first vertex, [-6, 0] for a mirror whose frame
    origin is its reflecting face."""

    optical_sku: str
    category: OpticCategory
    shape: OpticShapeV1
    size_mm: float
    thickness_mm: float
    axial_min_mm: float
    axial_max_mm: float
    transmissive: bool
    visual: tuple[VisualPrimitiveV1, ...]
    color_rgb: tuple[float, float, float]
    #: a mirror with a curved surface (concave, off-axis parabolic): optical power, so it is kept in a linked group
    curved: bool = False
    #: A catalog-supported bare parallel plate. A bounding cylinder alone cannot establish this.
    bare_parallel_plate: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", OpticShapeV1(self.shape))  # (the kernel compares shapes by identity)
        if not self.axial_max_mm > self.axial_min_mm:
            raise ValueError("axial extent must be positive")
        if not (self.size_mm > 0 and self.thickness_mm > 0):
            raise ValueError("an optic has a positive size and thickness")
        if not self.visual:
            raise ValueError("an optic has at least one visual primitive")

    @property
    def identity(self) -> str:
        return self.optical_sku


@dataclass(frozen=True, kw_only=True)
class KLensTube(KMember):
    """Local lens stack only. A tube has no post datum of its own."""

    role: Literal["LENS_TUBE"] = "LENS_TUBE"
    tube: LensTubeIdentityV1


@dataclass(frozen=True, kw_only=True)
class KTubeClamp(KMember):
    role: Literal["TUBE_CLAMP"] = "TUBE_CLAMP"
    clamp: TubeClampIdentityV1


@dataclass(frozen=True, kw_only=True)
class KIris(KMember):
    role: Literal["IRIS_DIAPHRAGM"] = "IRIS_DIAPHRAGM"
    iris: IrisDiaphragmIdentityV1


@dataclass(frozen=True, kw_only=True)
class KLaserClamp(KMember):
    role: Literal["LASER_CLAMP"] = "LASER_CLAMP"
    laser_clamp: LaserClampIdentityV1


@dataclass(frozen=True, kw_only=True)
class KTranslationStage(KMember):
    role: Literal["TRANSLATION_STAGE"] = "TRANSLATION_STAGE"
    translation_stage: TranslationStageIdentityV1


@dataclass(frozen=True, kw_only=True)
class KThreadAdapter(KMember):
    """Indexed for lookup and excluded from automatic assembly selection."""

    role: Literal["THREAD_ADAPTER"] = "THREAD_ADAPTER"
    thread_adapter: ThreadAdapterIdentityV1


@dataclass(frozen=True, kw_only=True)
class KObservationScreen(KMember):
    """A catalog member for explicit lookup."""

    role: Literal["OBSERVATION_SCREEN"] = "OBSERVATION_SCREEN"
    observation_screen: ObservationScreenIdentityV1


@dataclass(frozen=True, kw_only=True)
class KDetectorAdapter(KMember):
    """Detector adapter plate available for explicit lookup."""

    role: Literal["DETECTOR_ADAPTER"] = "DETECTOR_ADAPTER"
    detector_adapter: DetectorAdapterIdentityV1


KMechanical = KRotationReference | KDetectorAdapter | KObservationScreen | KThreadAdapter | KRectangularFilter | KSelfCentering | KThreePoint | KClearEdge | KGimbal | KPost | KHolder | KMount | KBoard | KClamp | KLensTube | KTubeClamp | KIris | KLaserClamp | KTranslationStage


def _common(identity: MechanicalIdentityBaseV1, publisher: str) -> dict[str, object]:
    return {"identity": identity.opensci_sku, "collision": identity.collision, "publisher": publisher, "display_name": identity.display_name,
            "display_name_zh_cn": identity.display_name_zh_cn, "profile": identity.profile.kind,
            "conservative_parameters": tuple(identity.profile.conservative_parameters),
            "basis": tuple(sorted(identity.basis.items())), "visual": tuple(identity.visual),
            "color_rgb": tuple(float(c) for c in identity.color_rgb)}


def _fastening(options: Iterable[str]) -> tuple[str | None, tuple[str, ...]]:
    values = tuple(sorted({str(o) for o in options}))
    other = [v for v in values if v != PostFasteningV1.PLAIN_STUD.value]
    return (other[0] if other else None), values


def view_of(identity: MechanicalIdentityBaseV1, publisher: str = "OPENSCI") -> KMechanical:
    """The kernel view of one catalog identity."""

    common = _common(identity, publisher)
    if isinstance(identity, LensTubeIdentityV1):
        return KLensTube(**common, tube=identity)
    if isinstance(identity, IrisDiaphragmIdentityV1):
        return KIris(**common, iris=identity)
    if isinstance(identity, DetectorAdapterIdentityV1):
        return KDetectorAdapter(**common, detector_adapter=identity)
    if isinstance(identity, ObservationScreenIdentityV1):
        return KObservationScreen(**common, observation_screen=identity)
    if isinstance(identity, ThreadAdapterIdentityV1):
        return KThreadAdapter(**common, thread_adapter=identity)
    if isinstance(identity, LaserClampIdentityV1):
        return KLaserClamp(**common, laser_clamp=identity)
    if isinstance(identity, TranslationStageIdentityV1):
        return KTranslationStage(**common, translation_stage=identity)
    if isinstance(identity, TubeClampIdentityV1):
        return KTubeClamp(**common, clamp=identity)
    if isinstance(identity, ForkClampIdentityV1):
        return KClamp(**common, fork=identity)
    if isinstance(identity, PostIdentityV1):
        return KPost(**common, diameter_mm=identity.diameter_mm, length_mm=identity.length_mm, top_thread=identity.top_thread,
                     bottom_relief_mm=identity.bottom_relief_mm, top_relief_mm=identity.top_relief_mm,
                     top_stud_removable=identity.top_stud_removable, upper_tapped_thread=identity.upper_tapped_thread,
                     upper_thread_marked_depth_mm=identity.upper_thread_marked_depth_mm,
                     upper_effective_thread_depth_mm=identity.upper_effective_thread_depth_mm)
    if isinstance(identity, PostHolderIdentityV1):
        return KHolder(**common, post_diameter_mm=identity.post_diameter_mm, height_mm=identity.height_mm,
                       tube_diameter_mm=identity.tube_diameter_mm, insertion_min_mm=identity.insertion_min_mm or identity.contact_coverage_mm,
                       insertion_max_mm=identity.insertion_max_mm or identity.through_depth_mm, base=identity.base,
                       knob_solid_mm=identity.knob_solid_mm, tool_space_mm=identity.tool_space_mm)
    if isinstance(identity, MountIdentityV1):
        if identity.rectangular_filter is not None:
            return KRectangularFilter(**common, rectangular_filter=identity.rectangular_filter, envelope=identity.envelope)
        assert identity.centre_height_mm is not None
        if identity.rotation_reference is not None:
            return KRotationReference(**common, rotation_reference=identity.rotation_reference,
                                      centre_height_mm=identity.centre_height_mm, envelope=identity.envelope)
        if identity.self_centering is not None:
            return KSelfCentering(**common, self_centering=identity.self_centering,
                                  centre_height_mm=identity.centre_height_mm, envelope=identity.envelope)
        assert identity.holds is not None  # Validated conventional mount.
        if identity.three_point is not None:
            return KThreePoint(**common, holds=identity.holds, three_point=identity.three_point,
                               centre_height_mm=identity.centre_height_mm, envelope=identity.envelope)
        if identity.clear_edge is not None:
            return KClearEdge(**common, holds=identity.holds, clear_edge=identity.clear_edge,
                              centre_height_mm=identity.centre_height_mm, envelope=identity.envelope)
        if identity.gimbal is not None:
            return KGimbal(**common, holds=identity.holds, gimbal=identity.gimbal,
                           centre_height_mm=identity.centre_height_mm, envelope=identity.envelope)
        assert identity.post_thread is not None  # Validated ordinary mount.
        fastening, options = _fastening(o.value for o in identity.post_fastening)
        return KMount(**common, mount_kind=identity.mount_kind, holds=identity.holds, post_thread=identity.post_thread,
                      compatible_post_skus=identity.compatible_post_skus,
                      post_fastening=fastening, fastening_options=options, centre_height_mm=identity.centre_height_mm,
                      seat_stop_x_mm=identity.seat_stop_x_mm, cube_seat=identity.cube_seat, lens_seat=identity.lens_seat, envelope=identity.envelope, mechanisms=tuple(identity.mechanisms))
    if isinstance(identity, BreadboardIdentityV1):
        return KBoard(**common, size_x_mm=identity.size_x_mm, size_y_mm=identity.size_y_mm, thickness_mm=identity.thickness_mm,
                      pitch_mm=identity.pitch_mm, edge_offset_mm=identity.edge_offset_mm, thread=identity.thread)
    raise TypeError(f"not a mechanical identity: {type(identity).__name__}")


def table_board(identity: str, *, size_x_mm: float, size_y_mm: float, pitch_mm: float, edge_offset_mm: float, thread: str,
                thickness_mm: float, display_name: str = "Customer optical table") -> KBoard:
    """A board view of a customer's own optical table (no catalog identity; ``identity`` names it in the plan)."""

    box = VisualPrimitiveV1(kind="BOX", finish="DARK", min_mm=(0.0, 0.0, 0.0), max_mm=(size_x_mm, size_y_mm, thickness_mm))
    return KBoard(identity=identity, publisher="CUSTOMER", display_name=display_name, visual=(box,), size_x_mm=size_x_mm,
                  size_y_mm=size_y_mm, thickness_mm=thickness_mm, pitch_mm=pitch_mm, edge_offset_mm=edge_offset_mm,
                  thread=thread)


_SUPPORTS = (KBoard, KMount, KHolder, KClamp, KPost)
_COMPONENTS = (KGimbal, KClearEdge, KThreePoint, KSelfCentering, KRectangularFilter, KRotationReference,
               KLensTube, KTubeClamp, KIris, KLaserClamp, KTranslationStage, KThreadAdapter,
               KObservationScreen, KDetectorAdapter)


def _screened_component(member: KMechanical) -> bool:
    return (isinstance(member, _COMPONENTS) and member.collision is not None
            and member.collision.mode == "screen")


@dataclass(frozen=True)
class KernelCatalog:
    """The hardware one derivation may select from, and its policy. Every tuple is sorted by identity."""

    policy: PublicResolverPolicyV1
    posts: tuple[KPost, ...]
    holders: tuple[KHolder, ...]
    mounts: tuple[KMount, ...]
    boards: tuple[KBoard, ...]
    clamps: tuple[KClamp, ...] = ()
    lens_tubes: tuple[KLensTube, ...] = ()
    tube_clamps: tuple[KTubeClamp, ...] = ()
    irises: tuple[KIris, ...] = ()
    laser_clamps: tuple[KLaserClamp, ...] = ()
    translation_stages: tuple[KTranslationStage, ...] = ()
    gimbals: tuple[KGimbal, ...] = ()
    clear_edges: tuple[KClearEdge, ...] = ()
    three_points: tuple[KThreePoint, ...] = ()
    self_centering_mounts: tuple[KSelfCentering, ...] = ()
    rectangular_filters: tuple[KRectangularFilter, ...] = ()
    rotation_references: tuple[KRotationReference, ...] = ()
    thread_adapters: tuple[KThreadAdapter, ...] = ()
    observation_screens: tuple[KObservationScreen, ...] = ()
    detector_adapters: tuple[KDetectorAdapter, ...] = ()
    _component_planning: bool = field(default=False, repr=False, kw_only=True)
    _index: dict[str, KMechanical] = field(default_factory=dict, compare=False, repr=False, hash=False)

    def __post_init__(self) -> None:
        for name in ("posts", "holders", "mounts", "boards", "clamps", "lens_tubes", "tube_clamps", "irises",
                     "laser_clamps", "translation_stages", "gimbals", "clear_edges", "three_points", "self_centering_mounts",
                     "rectangular_filters", "rotation_references", "thread_adapters", "observation_screens", "detector_adapters"):
            items = tuple(sorted(getattr(self, name), key=lambda m: m.identity))
            object.__setattr__(self, name, items)
        members = [*self.posts, *self.holders, *self.mounts, *self.boards, *self.clamps, *self.lens_tubes, *self.tube_clamps, *self.irises,
                   *self.laser_clamps, *self.translation_stages, *self.gimbals, *self.clear_edges, *self.three_points,
                   *self.self_centering_mounts, *self.rectangular_filters, *self.rotation_references, *self.thread_adapters, *self.observation_screens,
                   *self.detector_adapters]
        index: dict[str, KMechanical] = {}
        for member in members:
            if (member.collision is not None and member.collision.mode != "solid"
                    and not (self._component_planning and _screened_component(member))):
                raise ValueError(f"unverified collision geometry for {member.identity}")
            if member.identity in index:
                raise ValueError(f"duplicate identity {member.identity} in the kernel catalog")
            index[member.identity] = member
        if not self.boards:
            raise ValueError("a kernel catalog needs at least one board")
        object.__setattr__(self, "_index", index)

    @classmethod
    def from_identities(cls, identities: Iterable[tuple[MechanicalIdentityBaseV1, str]], policy: PublicResolverPolicyV1,
                        *, boards: Iterable[KBoard] | None = None, collision: CollisionCatalog | None = None,
                        _component_planning: bool = False) -> KernelCatalog:
        """The catalog of ``(identity, publisher)`` pairs; ``boards`` replaces the catalog's boards (a customer table)."""

        # Generic inventory has no mechanical interface to match.
        views = [view_of(identity, publisher) for identity, publisher in identities
                 if identity.kind not in ("ADAPTER", "OTHER")]
        embedded = any(v.collision is not None for v in views)
        if embedded:
            if collision is not None and any(v.collision != collision.profiles.get(v.identity) for v in views):
                raise ValueError("cannot override embedded collision geometry")
        elif collision is not None:
            views = [replace(v, collision=collision.profiles.get(v.identity)) for v in views]
        if embedded or collision is not None:
            # Filter before ranking, including single-chain fallback and edits.
            views = [v for v in views if (v.collision is not None and v.collision.mode == "solid"
                     and isinstance(v, _SUPPORTS)) or (_component_planning and embedded and _screened_component(v))]
        own_boards = tuple(v for v in views if isinstance(v, KBoard))
        return cls(policy=policy, _component_planning=_component_planning,
                   posts=tuple(v for v in views if isinstance(v, KPost)),
                   clamps=tuple(v for v in views if isinstance(v, KClamp)),
                   lens_tubes=tuple(v for v in views if isinstance(v, KLensTube)),
                   tube_clamps=tuple(v for v in views if isinstance(v, KTubeClamp)),
                   irises=tuple(v for v in views if isinstance(v, KIris)),
                   detector_adapters=tuple(v for v in views if isinstance(v, KDetectorAdapter)),
                   observation_screens=tuple(v for v in views if isinstance(v, KObservationScreen)),
                   thread_adapters=tuple(v for v in views if isinstance(v, KThreadAdapter)),
                   laser_clamps=tuple(v for v in views if isinstance(v, KLaserClamp)),
                   translation_stages=tuple(v for v in views if isinstance(v, KTranslationStage)),
                   holders=tuple(v for v in views if isinstance(v, KHolder)),
                   gimbals=tuple(v for v in views if isinstance(v, KGimbal)),
                   clear_edges=tuple(v for v in views if isinstance(v, KClearEdge)),
                   three_points=tuple(v for v in views if isinstance(v, KThreePoint)),
                   self_centering_mounts=tuple(v for v in views if isinstance(v, KSelfCentering)),
                   rotation_references=tuple(v for v in views if isinstance(v, KRotationReference)),
                   rectangular_filters=tuple(v for v in views if isinstance(v, KRectangularFilter)),
                   mounts=tuple(v for v in views if isinstance(v, KMount)),
                   boards=tuple(boards) if boards is not None else own_boards)

    @classmethod
    def from_sources(cls, sources: MechanicalSources, *, boards: Iterable[KBoard] | None = None) -> KernelCatalog:
        """The catalog of every identity of ``sources`` (the OPENSCI document and the USER documents), under the
        OPENSCI policy (else the policy defaults)."""

        pairs = []
        for loaded in sources.documents:
            for identity in loaded.document.identities:
                pairs.append((identity, loaded.document.publisher))
        return cls.from_identities(pairs, sources.policy, boards=boards, collision=sources.collision)

    @classmethod
    def for_component_planning(cls, sources: MechanicalSources) -> KernelCatalog:
        """Keep screened components in their dedicated nominal planners only.

        Keep the original 1.3 document, geometry and digest. A reference component
        cannot serve as an ordinary support, even when passed back as a prebuilt catalog.
        """
        if not sources.embedded_collision:
            return cls.from_sources(sources)
        pairs = ((i, loaded.document.publisher) for loaded in sources.documents
                 for i in loaded.document.identities)
        return cls.from_identities(pairs, sources.policy, collision=sources.collision, _component_planning=True)

    def member(self, identity: str) -> KMechanical | None:
        return self._index.get(identity)

    def matches_collision(self, collision: CollisionCatalog | None) -> bool:
        """A prebuilt catalog may restrict candidates, but must use the selected geometry for every member."""

        if self._component_planning:
            return False
        if collision is None:
            return all(member.collision is None for member in self._index.values())
        return all(member.collision is not None and member.collision == collision.profiles.get(identity)
                   for identity, member in self._index.items())

    def with_boards(self, boards: Iterable[KBoard]) -> KernelCatalog:
        """This catalog with only ``boards`` to stand on."""
        return replace(self, boards=tuple(boards), _index={})

    def with_policy(self, policy: PublicResolverPolicyV1) -> KernelCatalog:
        return replace(self, policy=policy, _index={})

    def restricted_to(self, identities: Mapping[str, object] | Iterable[str]) -> KernelCatalog:
        """This catalog with only the members named in ``identities`` (boards kept when none is named)."""

        keep = set(identities)
        boards = tuple(b for b in self.boards if b.identity in keep) or self.boards
        return replace(self, posts=tuple(p for p in self.posts if p.identity in keep),
                       lens_tubes=tuple(t for t in self.lens_tubes if t.identity in keep),
                       tube_clamps=tuple(c for c in self.tube_clamps if c.identity in keep),
                       irises=tuple(i for i in self.irises if i.identity in keep),
                       detector_adapters=tuple(a for a in self.detector_adapters if a.identity in keep),
                       observation_screens=tuple(s for s in self.observation_screens if s.identity in keep),
                       thread_adapters=tuple(a for a in self.thread_adapters if a.identity in keep),
                       laser_clamps=tuple(c for c in self.laser_clamps if c.identity in keep),
                       translation_stages=tuple(s for s in self.translation_stages if s.identity in keep),
                       clamps=tuple(c for c in self.clamps if c.identity in keep),
                       holders=tuple(h for h in self.holders if h.identity in keep),
                       gimbals=tuple(m for m in self.gimbals if m.identity in keep),
                       clear_edges=tuple(m for m in self.clear_edges if m.identity in keep),
                       three_points=tuple(m for m in self.three_points if m.identity in keep),
                       self_centering_mounts=tuple(m for m in self.self_centering_mounts if m.identity in keep),
                       rotation_references=tuple(m for m in self.rotation_references if m.identity in keep),
                       rectangular_filters=tuple(m for m in self.rectangular_filters if m.identity in keep),
                       mounts=tuple(m for m in self.mounts if m.identity in keep), boards=boards, _index={})


__all__ = [
    "CUSTOMER_TABLE_COLOR", "DEFAULT_MAX_GEOMETRY_CHECKS", "FACT_BASES", "BoxV1", "ForkBaseV1", "KBoard", "KHolder", "KMechanical",
    "KMember", "KMount", "KPost", "KernelCatalog", "MechanismKindV1", "MountHoldsV1", "MountKindV1", "MountMechanismV1",
    "OpticCategory", "OpticMechanicsV1", "OpticShapeV1", "PublicBasisV1", "ResolverPolicyV1", "VisualPrimitiveV1", "table_board",
    "KRotationReference", "KDetectorAdapter", "KObservationScreen", "KIris", "KLaserClamp", "KThreadAdapter", "KLensTube", "KTubeClamp", "KTranslationStage", "view_of",
]
