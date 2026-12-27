"""Explicit stud and ring replacements for one fixed, seated lens in a local component plan."""

from __future__ import annotations

from dataclasses import replace
from math import sqrt
from typing import Literal

from pydantic import StrictBool

from .._vendor.shared_contracts.base import StrictContractModel
from ..local.catalog import load_public_catalog
from .collision import CollisionGeometry, Cylinder
from .kernel import (
    OPTIC_CHAIN_ROTATION, AssemblyRealizationV2, AssemblyResolutionRefusal, AssemblyResolutionRequestV2,
    ChainPins, KernelCatalog, KMount, KPost, OpticMechanicsV1, OpticRequest, mount_incompatibility, resolve_assembly,
)
from .kernel.lens_seat import TOLERANCE_MM, WARNING_CODE, LensProfile, LensSurface, lens_profile_of, lens_seat_details
from .mechanical import MechanicalSources
from .mechanical.model import Positive, VisualPrimitiveV1
from .optics import TRANSMISSIVE_COLOR, mechanics_of, mounted_by_opensci
from .request import chain_optic, public_ports

#: The slope used by _bevel_gap is valid only for this bevel.
_RING_BEVEL_DEG = 45


class _Stud(StrictContractModel):
    post_thread: str
    mount_thread: str
    length_mm: Positive
    post_insert_mm: Positive
    mount_insert_mm: Positive


class _Supplied(StrictContractModel):
    source: Literal["supplied"]


class _Replacement(StrictContractModel):
    source: Literal["replacement"]
    outer_mm: Positive
    thickness_mm: Positive
    throat_mm: Positive
    pitch_mm: Positive


class _Flat(StrictContractModel):
    source: Literal["synthetic_flat"]
    diameter_mm: Positive
    thickness_mm: Positive


class _Lens(StrictContractModel):
    source: Literal["catalog", "geometry_only"]
    sku: str


class _Request(StrictContractModel):
    post_sku: str
    holder_sku: str
    clamp_sku: str
    beam_height_mm: Positive
    remove_original_stud: StrictBool
    stud: _Stud
    ring: _Supplied | _Replacement
    optic: _Flat | _Lens


class _RingGeometry(StrictContractModel):
    outer_mm: Positive
    thickness_mm: Positive
    throat_mm: Positive
    land_mm: tuple[Positive, Positive]
    bevel_deg: Positive
    pitch_mm: Positive | None = None


class _Evidence(StrictContractModel):
    mount_marked_mm: Positive
    mount_straight_mm: Positive
    barrel_mm: Positive
    shoulder_land_mm: tuple[Positive, Positive]
    supplied: _RingGeometry
    replacement: _RingGeometry | None = None


def _converted_post(post: KPost, mount: KMount, req: _Request, facts: _Evidence) -> KPost:
    stud = req.stud
    lower, upper = stud.post_insert_mm, stud.mount_insert_mm
    if not req.remove_original_stud or not post.top_stud_removable:
        raise ValueError("REMOVE_ORIGINAL_STUD_REQUIRED")
    if (stud.post_thread != post.upper_tapped_thread or stud.mount_thread != mount.post_thread
            or any(not t.startswith("M") or not t[1:].isdigit() for t in (stud.post_thread, stud.mount_thread))):
        raise ValueError("STUD_THREAD_MISMATCH")
    if (abs(lower + upper - stud.length_mm) > TOLERANCE_MM or post.upper_thread_marked_depth_mm is None
            or lower > post.upper_thread_marked_depth_mm
            or (post.upper_effective_thread_depth_mm is not None and lower > post.upper_effective_thread_depth_mm)
            or upper > min(facts.mount_marked_mm, facts.mount_straight_mm)):
        raise ValueError("INVALID_STUD_INSERTION")

    # Preserve the body only. Leaving the stock projection in the adjusted profile changes the collision result.
    geometry = post.collision
    if geometry is None or len(geometry.bodies) != 2:
        raise ValueError("POST_STUD_GEOMETRY_REQUIRED")
    body, original = geometry.bodies
    z = post.length_mm
    if (body.kind != "box" or abs(body.max_mm[2] - z) > TOLERANCE_MM or original.kind != "cylinder"
            or original.center_mm[:2] != (0., 0.) or original.extent()[1][2] <= z):
        raise ValueError("POST_STUD_GEOMETRY_REQUIRED")
    inside = Cylinder(id="inside", kind="cylinder", radius_mm=int(stud.post_thread[1:]) / 2,
                      center_mm=(0., 0., z - lower / 2), height_mm=lower)
    outside = Cylinder(id="stud", kind="cylinder", radius_mm=int(stud.mount_thread[1:]) / 2,
                       center_mm=(0., 0., z + upper / 2), height_mm=upper)
    collision = CollisionGeometry(quality="derived", mode="solid", bounds_mm=(*geometry.bounds_mm[:5], z + upper),
                                  bodies=(body, inside, outside))
    basis = {**dict(post.basis), "top_thread": "PREVIEW_ASSUMPTION"}
    return replace(post, identity="LOCAL-CONVERTED-POST", publisher="LOCAL_TRIAL", top_thread=stud.mount_thread,
                   collision=collision, visual=(), basis=tuple(sorted(basis.items())))


def _working_seat(mount: KMount, req: _Request, facts: _Evidence) -> tuple[KMount, _RingGeometry]:
    seat = mount.lens_seat
    if (seat is None or mount.holds.clear_aperture_mm is None or mount.mount_kind != "FIXED"
            or facts.shoulder_land_mm[0] != seat.shoulder_bore_mm or facts.supplied.throat_mm != seat.ring_bore_mm):
        raise ValueError("FIXED_LENS_SEAT_REQUIRED")
    selected = req.ring
    ring = facts.supplied
    if isinstance(selected, _Replacement):
        ring = facts.replacement
        if ring is None or any(getattr(ring, k) != v for k, v in selected.model_dump(exclude={"source"}).items()):
            raise ValueError("REPLACEMENT_RING_MISMATCH")
    inner, outer = ring.land_mm
    if (ring.thickness_mm != seat.ring_thickness_mm or ring.bevel_deg != _RING_BEVEL_DEG
            or not 0 < ring.throat_mm < inner < seat.trial_diameter_mm <= outer <= ring.outer_mm <= facts.barrel_mm
            or facts.shoulder_land_mm[1] < seat.trial_diameter_mm):
        raise ValueError("RING_OR_SHOULDER_MISMATCH")
    # Contact starts on the working land. The smaller throat still limits the optical opening.
    seat = seat.model_copy(update={"ring_bore_mm": inner})
    holds = mount.holds.model_copy(update={"clear_aperture_mm": min(mount.holds.clear_aperture_mm, ring.throat_mm)})
    return replace(mount, lens_seat=seat, holds=holds), ring


def _bevel_gap(front: LensSurface, face: float, ring: _RingGeometry) -> float:
    """Minimum axial gap to a 45-degree inner bevel, including the stationary point on a convex face."""
    bore, land = ring.throat_mm / 2, ring.land_mm[0] / 2
    probes = [bore, land]
    if front.radius_mm is not None and bore < (stationary := front.radius_mm / sqrt(2.)) < land:
        probes.append(stationary)
    return min(front.z_at(r) - face + land - r for r in probes)


def bind_project(case, project, instance, optical, *, geometry_only=False):
    """Substitute only the Project lens. The trial still owns the ring, stud and support configuration."""
    from .component_project import catalog_optic
    from .component_trials import TrialError

    component, product, pin = catalog_optic(project, instance, optical, lens=True, geometry_only=geometry_only)
    optic = chain_optic(component, product)
    if optic.mechanics.category != "LENS":
        raise TrialError("LENS_REQUIRED")
    source = "geometry_only" if geometry_only else "catalog"
    request = dict(case["request"], optic=dict(source=source, sku=product.optical_sku))
    # The reference conditions may describe a synthetic test disc. Keep them with the reference, not the new lens.
    conditions = ["PROJECT_CATALOG_LENS", "NOMINAL_CONTACT"]
    if geometry_only:
        conditions.append("GEOMETRY_ONLY")
    return dict(case, request=request, conditions=conditions, project_lens=optic, project_pin=pin), pin


def _optic(choice: _Lens | _Flat, optical: bytes, pins: ChainPins) -> OpticRequest:
    if isinstance(choice, _Flat):
        d, t = choice.diameter_mm, choice.thickness_mm
        shape = VisualPrimitiveV1(kind="CYLINDER", axis="z", radius_mm=d / 2, length_mm=t,
                                  base_mm=(0., 0., 0.), finish="GLASS")
        mechanics = OpticMechanicsV1(optical_sku="SYNTHETIC-FLAT", category="LENS", shape="ROUND", size_mm=d,
                                     thickness_mm=t, axial_min_mm=0., axial_max_mm=t, transmissive=True,
                                     color_rgb=TRANSMISSIVE_COLOR, visual=(shape,))
        profile, ports = LensProfile.flat(d, t), ()
    else:
        if not optical:
            raise ValueError("OPTICAL_CATALOG_REQUIRED")
        product = load_public_catalog(optical).get(choice.sku)
        if (product is None or product.delivery_form == "HOUSED"
                or (choice.source == "catalog" and not mounted_by_opensci(product))):
            raise ValueError("OPTIC_SOURCE_MISMATCH")
        mechanics = mechanics_of(product)
        if not isinstance(mechanics, OpticMechanicsV1) or mechanics.category != "LENS":
            raise ValueError("LENS_REQUIRED")
        profile, ports = lens_profile_of(product), public_ports(product)
    return OpticRequest("optic", mechanics.optical_sku, "lens", (0., 0., 0.), OPTIC_CHAIN_ROTATION, (), mechanics,
                        ports=ports, pins=pins, lens_profile=profile)


def _bom(assembly: AssemblyRealizationV2, post: KPost, req: _Request) -> dict:
    # No internal configured identity or synthetic product can become a SKU.
    parts = [dict(role=p.role, sku=post.identity if p.role == "POST" else p.identity, quantity=1)
             for p in assembly.parts if p.role != "OPTIC"]
    parts.append(dict(role="OPTIC", quantity=1, **req.optic.model_dump()))
    accessories = [dict(purpose="REPLACEMENT_STUD", quantity=1, **req.stud.model_dump()),
                   dict(purpose="BOARD_FASTENING_SCREW", quantity=1, thread=assembly.board.board.thread)]
    removed = [dict(role="ORIGINAL_STUD", thread=post.top_thread, quantity=1)]
    if isinstance(req.ring, _Replacement):
        accessories.append(dict(purpose="REPLACEMENT_RING", quantity=1, **req.ring.model_dump()))
        removed.append(dict(role="SUPPLIED_RING", quantity=1))
    return dict(parts=parts, accessories=accessories, removed=removed)


def solve(mechanical: bytes, optical: bytes, entry: dict, case: dict, request: dict) -> dict:
    """Solve with pinned hardware in a private catalog view. Never modify ordinary candidate eligibility."""
    from .component_trials import TrialError

    req = _Request.model_validate(request)
    facts = _Evidence.model_validate(case.get("evidence"))
    if entry.get("kind") != "fixed_lens" or request != case.get("request"):
        raise ValueError("UNREVIEWED_COMPONENT_REQUEST")
    catalog = KernelCatalog.from_sources(MechanicalSources.of(mechanical))
    mount, post = catalog.member(entry["sku"]), catalog.member(req.post_sku)
    if not isinstance(mount, KMount) or not isinstance(post, KPost):
        raise ValueError("FIXED_MOUNT_AND_POST_REQUIRED")
    changed = _converted_post(post, mount, req, facts)
    measured, ring = _working_seat(mount, req, facts)
    measured = replace(measured, compatible_post_skus=(changed.identity,))
    local = replace(catalog, mounts=(measured,), posts=(changed,))
    pins = ChainPins(mount.identity, changed.identity, req.holder_sku, req.clamp_sku)
    project_lens = case.get("project_lens")
    if project_lens is None:
        optic = _optic(req.optic, optical, pins)
    else:
        source = "geometry_only" if case["project_pin"].get("geometry_only") else "catalog"
        if (not isinstance(project_lens, OpticRequest) or req.optic.source != source
                or req.optic.sku != project_lens.optical_sku):
            raise ValueError("PROJECT_CATALOG_LENS_REQUIRED")
        # Keep orientation and retained DOFs. A component trial has no original board transform.
        optic = replace(project_lens, position_design=(0., 0., 0.), pins=pins)
    if reason := mount_incompatibility(optic, measured, local.posts):
        if project_lens is not None:
            if reason == "SIZE_MISMATCH":
                raise TrialError(reason, required=measured.lens_seat.trial_diameter_mm, actual=optic.mechanics.size_mm)
            if reason == "OPTIC_TOO_THICK":
                contact, details = lens_seat_details(measured.lens_seat, optic.mechanics, optic.lens_profile)
                if contact == reason:
                    raise TrialError(reason, **{k: details[k] for k in ("required_mm", "limit_mm", "remaining_mm")})
            raise TrialError(reason)
        raise ValueError(reason)
    try:
        assembly = resolve_assembly(AssemblyResolutionRequestV2((optic,), beam_height_mm=req.beam_height_mm), local)
    except AssemblyResolutionRefusal as exc:
        raise ValueError(exc.code) from exc
    chain, = assembly.chains
    if ChainPins(chain.mount, chain.post, chain.holder, chain.clamp) != pins:
        raise ValueError("SUPPORT_SELECTION_CHANGED")
    check, = [c for c in assembly.checks if c.kind == WARNING_CODE]
    seat = dict(check.context)
    if seat["flipped"] or seat["remaining_mm"] < -TOLERANCE_MM:
        raise ValueError("UNSUPPORTED_LENS_CONTACT")
    gap = _bevel_gap(optic.lens_profile.front, seat["front_contact_z_mm"], ring)
    if gap < -TOLERANCE_MM:
        if project_lens is not None:
            raise TrialError("BEVEL_INTERFERENCE", bevel_gap_mm=gap)
        raise ValueError("BEVEL_INTERFERENCE")
    aperture = seat["clear_aperture_mm"]
    seat.update(kernel_land_limit_mm=aperture, clear_aperture_mm=min(aperture, measured.holds.clear_aperture_mm),
                bevel_gap_mm=gap)
    poses = {p.role: dict(position_mm=list(p.pose.position), quaternion_wxyz=list(p.pose.rotation))
             for p in assembly.parts}
    stud_fit = dict(post_mark_margin_mm=post.upper_thread_marked_depth_mm - req.stud.post_insert_mm,
                    mount_mark_margin_mm=facts.mount_marked_mm - req.stud.mount_insert_mm,
                    mount_straight_margin_mm=facts.mount_straight_mm - req.stud.mount_insert_mm)
    return dict(status="INCOMPLETE", geometry_status="NOMINAL_ONLY", optical_path_status="UNVERIFIED",
                physical_fit="UNVERIFIED", optical_clearance="NOT_RUN", seat=seat, stud_fit=stud_fit,
                beam_height_mm=chain.beam_height_mm, insertion_depth_mm=chain.insertion_depth_mm,
                board_hole=list(chain.hole), frame="LOCAL_TRIAL" if project_lens is not None else "ASSEMBLY_WORLD", poses=poses,
                assumptions=["NOMINAL_COAXIAL_CONTACT", "REPLACEMENT_STUD", req.optic.source.upper()],
                limits=["ENTRANCE_AND_LOCKING", "EFFECTIVE_THREAD_DEPTH", "FULL_BODY_INTERFERENCE",
                        "OPTICAL_CLEARANCE"],
                design_bom=_bom(assembly, post, req), purchase_bom=[])
