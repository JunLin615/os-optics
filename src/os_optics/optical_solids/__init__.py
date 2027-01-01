"""Optical-solid validity: are the optical bodies of a design physically possible solids? Checked on the compiled
elements before any ray is traced, for every design intent, independently of catalog identity and of rays.

Per element (``checks.element_issues``):

* ``SAG_DOMAIN_INSIDE_OUTLINE`` (error): a surface's profile (a steep sphere or conic) is not defined everywhere inside
  the outline it is traced and drawn over (a profile is never extended or flattened beyond its domain);
* ``SURFACES_INTERSECT`` (error): two consecutive surfaces of an element cross somewhere over its whole outline -- in the
  clear aperture or between it and the edge (a negative edge thickness), through glass or through an air gap of the
  model; ``KNIFE_EDGE`` (warning): the glass between them thins to zero; the centre, minimum (and where) and edge
  thickness of every gap are reported as facts. Each surface is checked over its own mechanical edge (held flat beyond
  it) and each gap over its own outline (``SurfaceSequenceModelV1.gap_outline_mm``). Over the clear aperture of either
  surface (its exact shape, holes left out) the own profiles of the two surfaces bounding glass are compared too, none
  held flat: where they cross there, ``SURFACES_INTERSECT`` names the clear aperture, the thickness between the profiles
  and the surface whose flat hold keeps the drawn body positive (fact ``clear_aperture_min_thickness_mm``);
* ``EDGE_THICKNESS_IMPLAUSIBLE``: a glass gap thicker at its edge than 1.5 times its clear diameter (a warning, for any
  model: beyond every published product); for a declared model between its review ratio (0.35 by default) and that, an
  INFO finding (``checks.EdgeThicknessBand``; the ratio and the element are named);
  ``EDGE_FAR_BEYOND_CLEAR_APERTURE`` (warning): a surface's glass reaching beyond 3 times its clear radius (and by more
  than 2 mm) -- both the sign of an outline that is not the element's mechanical edge (``checks.EDGE_*`` limits);
* ``MEDIUM_BOUNDARY_INCONSISTENT`` (error): the media on both sides of the compiled surfaces do not chain (a sequence's
  ``-Z`` / ``+Z`` media against its model, a surface set's front / back against its solid).

Per pair of placed bodies (``checks.pair_issues``): ``OPTICAL_BODIES_OVERLAP`` (error) when two optical solids share
volume deeper than ``TOLERANCE_MM`` (1e-6 mm), ``OPTICAL_BODIES_TOUCH`` when they meet: an error where light would cross
from one body into the other (traced surfaces of both inside their clear apertures, checked at the contact and, on one
axis, at the axial surface points -- the tracer cannot pass two surfaces at one point), info anywhere else. Exact for two
solids of revolution on one axis (lens trains: the largest axial overlap of their spans over the common radii).
For two boxes a conservative projection can prove separation, or containment of a member in a box envelope.
Other unresolved pairs are searched on sampled boundary points of both bodies (points well outside the other
body's box skipped) and refined on the deepest ones. The bodies are optical solids only
(``bodies``): the glass between surfaces, a surface set's solid, the physical design body of a thin coated element (behind
a mirror's coated face), an aperture stop's stated plate minus its opening, a facet solid's closed facets themselves (a
``FACET_SOLID``, convex or not: a lens may sit inside a ring mount, tube or cell of facets) -- never mounts, posts or boards
of the lab layout (lab mechanics stay in ``layout`` / ``assembly``, for a lab assembly only). Tessellated facets
(``TESSELLATED_FROM_CAD``) lie within their stated ``max_chord_deviation_mm`` of the part's true surface, so the parts' true
shared depth lies within the chord deviations of both bodies' tessellated facets (summed: the allowance) of the facets'
measured one. Measured deeper than the tolerance plus the allowance, the parts overlap (``OPTICAL_BODIES_OVERLAP``, the
allowance in ``limit_mm``); a measured depth, contact or gap within the allowance of the tolerance is not determined
(``OPTICAL_BODIES_CONTACT_UNDETERMINED``, ``reason`` ``WITHIN_CHORD_DEVIATION``, the measured depth in ``value_mm``, negative
for a gap, and the allowance in ``limit_mm``): a WARNING while the parts may overlap, an INFO when they cannot but may touch
or be clear. Neither refuses the run, and neither is a contact or a clearance: the facets cannot tell them apart. Exact
bodies (``FACETED_EXACT`` facets included) keep the tolerance alone.

Per compound unit: ``MEMBER_OUTSIDE_ENVELOPE`` (error, ``checks.envelope_issues``) when a member reaches outside the
unit's declared envelope; ``OPTICAL_BODIES_OVERLAP`` (error, ``checks.intrusion_issues``, ``other_region``
``UNIT_ENVELOPE``) when another component's body lies inside it: the envelope is the unit's whole boundary (a telescope's
tube), only its members occupy it; touching it is allowed. A tessellated body whose measured depth in the envelope lies
within its chord deviation of the tolerance may or may not intrude, and a tessellated member whose measured distance
outside it lies so may or may not reach outside: ``OPTICAL_BODIES_CONTACT_UNDETERMINED`` (WARNING, ``value_mm`` the
measured depth in the envelope or distance outside it, ``limit_mm`` the deviation).

Entry point (the lowering calls it for every compiled element before building the Engine request)::

    from os_optics.optical_solids import PlacedElement, UnitEnvelope, inspect_optical_solids

    report = inspect_optical_solids(
        [PlacedElement(element, component.nominal_pose.position_mm, component.nominal_pose.quaternion_wxyz,
                       member_id=None, design_geometry=None) for element, component in ...],
        units=[UnitEnvelope(instance_id, envelope_geometry, unit_position_mm, unit_quaternion_wxyz)],  # compound units
    )
    problems.extend(report.local_run_problems())   # the ERROR findings as LocalRunProblem (stable codes, locations)

``element`` is a compiled element (``.instance_id``, ``.model``, ``.surfaces``, ``.solid``); a compound member is the
compiled member placed at its design-frame pose with its ``member_id``, ``instance_id`` its unit's component.
``inspect_lowered(lowered, project)`` does this for a ``LoweredProject``.

A body and its own findings are a function of the element alone, never of its pose: ``inspect_optical_solids(...,
memo=...)`` takes them from a memo the caller keeps across checks, by ``body_key`` (an exact digest of everything
``body_of`` and ``element_issues`` read), and still checks every pair and envelope; the report is the one made without
it (a session's ``CompiledElementCache`` is such a memo).
"""

from __future__ import annotations

import copy
import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from pydantic import BaseModel

from ..contracts.request import ValidationRequest
from ..optical_view.solids import Solid
from ..run_control import checkpoint
from .bodies import OpticalBody, body_of, design_solid, material_name
from .rim import RadialRim, RimSelections, RimSpec, rim_section, with_rims
from .checks import (
    DEFAULT_EDGE_BAND,
    TOLERANCE_MM,
    EdgeThicknessBand,
    PlacedBody,
    contact,
    element_issues,
    envelope_issues,
    intrusion_issues,
    pair_issues,
)
from .report import ERROR, ERROR_CODES, INFO, UNDETERMINED_CONTACT, WARNING, WITHIN_CHORD_DEVIATION, OpticalSolidsReport, SolidIssue

Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]


@dataclass(frozen=True)
class PlacedElement:
    """A compiled element at its design-frame pose. ``member_id``: a member of the compound unit ``instance_id`` (the
    element's own ``instance_id`` unless ``instance_id`` is given); ``design_geometry``: the physical body of an element
    whose model has no solid (a ``DesignGeometryV1``), when known."""

    element: Any
    position_mm: Vec3
    quaternion_wxyz: Quat
    member_id: str | None = None
    design_geometry: Any = None
    instance_id: str | None = None
    #: Optional inspection geometry only, keyed by surface id. Never passed to a trace or the Project cache.
    rims: Mapping[str, RimSpec] | None = None


@dataclass(frozen=True)
class UnitEnvelope:
    """A compound unit's declared envelope (``DesignGeometryV1`` in the unit frame) and the unit's design-frame pose."""

    instance_id: str
    envelope: Any
    position_mm: Vec3
    quaternion_wxyz: Quat


#: The body of one placed element with its own checks: ``(body, element_issues findings, gap facts)``.
InspectedBody = tuple[OpticalBody, tuple[SolidIssue, ...], list[dict[str, Any]]]
#: A memo of inspected bodies a caller keeps across checks: ``memo(key, make)`` is the value held under ``key`` (a
#: ``body_key``), else ``make()``'s, which it may hold (``local.compiled_cache.CompiledElementCache.inspected``).
BodyMemo = Callable[[str, Callable[[], InspectedBody]], InspectedBody]


def body_key(item: PlacedElement, edge_band: EdgeThicknessBand = DEFAULT_EDGE_BAND) -> str | None:
    """The digest of everything ``body_of`` and ``element_issues`` read for ``item``: the element's ``model``,
    ``instance_id``, ``surfaces``, ``solid`` and whether its identity is a catalog product's, the item's member id, instance
    id and design geometry, and ``edge_band`` -- written exactly (``repr``: every field of each contract model and solid,
    floats as their shortest round-trip text, ``-0.0`` kept), never the pose. Equal keys read equal inputs, so they give
    equal bodies and findings. ``None`` (the body is not memoized) when a part is not a contract model or a ``Solid``."""

    if item.rims is not None:
        return None
    element = item.element
    model, solid, design = getattr(element, "model", None), getattr(element, "solid", None), item.design_geometry
    surfaces = tuple(getattr(element, "surfaces", ()) or ())
    if (not isinstance(model, BaseModel) or not all(isinstance(s, BaseModel) for s in surfaces)
            or not (solid is None or type(solid) is Solid) or not (design is None or isinstance(design, BaseModel))
            or type(edge_band) is not EdgeThicknessBand):
        return None
    catalog = bool(getattr(getattr(element, "identity", None), "is_catalog", False))
    text = repr((model, item.instance_id or element.instance_id, item.member_id, surfaces, solid, catalog, design, edge_band))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _inspected(item: PlacedElement, edge_band: EdgeThicknessBand) -> InspectedBody:
    body = body_of(item.element, member_id=item.member_id, design_geometry=item.design_geometry, instance_id=item.instance_id)
    if item.rims is not None:
        body = with_rims(body, item.rims)
    found, gaps = element_issues(body, edge_band)
    return body, tuple(found), gaps


def inspect_optical_solids(placed: Sequence[PlacedElement], *, units: Sequence[UnitEnvelope] = (),
                           edge_band: EdgeThicknessBand = DEFAULT_EDGE_BAND, memo: BodyMemo | None = None) -> OpticalSolidsReport:
    """Every element check, every pair of placed bodies (members of one unit included) and every unit envelope.
    ``edge_band``: when an edge thickness is reported as implausible. ``memo``: inspected bodies kept across checks
    (``BodyMemo``): a body and its own findings are taken from it by ``body_key`` (the pairs and envelopes, which depend on
    the poses, are always checked); the report is the one made without it."""

    issues: list[SolidIssue] = []
    elements: list[dict[str, Any]] = []
    bodies: list[PlacedBody] = []
    for item in placed:
        key = None if memo is None else body_key(item, edge_band)
        if key is None or memo is None:
            body, found, gaps = _inspected(item, edge_band)
        else:
            body, found, gaps = memo(key, lambda item=item: _inspected(item, edge_band))  # type: ignore[misc]
            gaps = copy.deepcopy(gaps)  # (the report's own: a held body's facts never leave the memo)
        issues += found
        entry: dict[str, Any] = {"instance_id": body.instance_id, "model_kind": body.model_kind}
        if body.member_id is not None:
            entry["member_id"] = body.member_id
        if gaps:
            entry["gaps"] = gaps
        elements.append(entry)
        bodies.append(PlacedBody(body, tuple(float(v) for v in item.position_mm), tuple(float(v) for v in item.quaternion_wxyz)))  # type: ignore[arg-type]
        checkpoint()  # (a monitored run: one body checked; os_optics.run_control)
    pairs = 0
    for i in range(len(bodies)):
        for j in range(i + 1, len(bodies)):
            if bodies[i].body.pieces and bodies[j].body.pieces:
                pairs += 1
                issues += pair_issues(bodies[i], bodies[j])
                checkpoint()  # (one pair of bodies checked)
    for unit in units:
        members = [b for b in bodies if b.body.instance_id == unit.instance_id and b.body.member_id is not None]
        issues += envelope_issues(unit.instance_id, unit.envelope, tuple(float(v) for v in unit.position_mm),  # type: ignore[arg-type]
                                  tuple(float(v) for v in unit.quaternion_wxyz), members)  # type: ignore[arg-type]
        others = [b for b in bodies if b.body.instance_id != unit.instance_id and b.body.pieces]
        issues += intrusion_issues(unit.instance_id, unit.envelope, tuple(float(v) for v in unit.position_mm),  # type: ignore[arg-type]
                                   tuple(float(v) for v in unit.quaternion_wxyz), others)  # type: ignore[arg-type]
        checkpoint()  # (one unit's envelope checked)
    return OpticalSolidsReport(tuple(issues), tuple(elements), pairs)


def _design_geometry(element: Any) -> Any:
    """The physical body of a compiled element: its identity's design geometry (a catalog product's, a declared model's
    stated or derived body; ``None`` for a thin element)."""

    identity = getattr(element, "identity", None)
    return getattr(identity, "design_geometry", None) if identity is not None else getattr(element, "design_geometry", None)


def _compose(position, q, local_position, local_q) -> tuple[Vec3, Quat]:
    w1, x1, y1, z1 = (float(v) for v in q)
    n = math.sqrt(w1 * w1 + x1 * x1 + y1 * y1 + z1 * z1)
    w1, x1, y1, z1 = w1 / n, x1 / n, y1 / n, z1 / n
    m = ((1 - 2 * (y1 * y1 + z1 * z1), 2 * (x1 * y1 - w1 * z1), 2 * (x1 * z1 + w1 * y1)),
         (2 * (x1 * y1 + w1 * z1), 1 - 2 * (x1 * x1 + z1 * z1), 2 * (y1 * z1 - w1 * x1)),
         (2 * (x1 * z1 - w1 * y1), 2 * (y1 * z1 + w1 * x1), 1 - 2 * (x1 * x1 + y1 * y1)))
    lp = [float(v) for v in local_position]
    p = tuple(sum(m[i][j] * lp[j] for j in range(3)) + float(position[i]) for i in range(3))
    w2, x2, y2, z2 = (float(v) for v in local_q)
    out = (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
           w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)
    return p, out  # type: ignore[return-value]


def placed_elements(elements: Sequence[Any], poses: dict[str, Any]) -> tuple[list[PlacedElement], list[UnitEnvelope]]:
    """Every optical body of compiled elements at its design-frame pose -- a compound unit's members at the unit's pose
    composed with their member pose -- and every unit's envelope. ``poses``: instance id -> a pose (``position_mm``,
    ``quaternion_wxyz``)."""

    placed: list[PlacedElement] = []
    units: list[UnitEnvelope] = []
    for element in elements:
        pose = poses[element.instance_id]
        position, q = tuple(pose.position_mm), tuple(pose.quaternion_wxyz)
        if getattr(element, "is_compound", False):
            for member in element.members:
                mp, mq = _compose(position, q, member.member_pose.position_mm, member.member_pose.quaternion_wxyz)
                placed.append(PlacedElement(member, mp, mq, member_id=member.member_id, design_geometry=_design_geometry(member),
                                            instance_id=element.instance_id))
            envelope = _design_geometry(element)
            if envelope is not None:
                units.append(UnitEnvelope(element.instance_id, envelope, position, q))  # type: ignore[arg-type]
        else:
            placed.append(PlacedElement(element, position, q, design_geometry=_design_geometry(element)))  # type: ignore[arg-type]
    return placed, units


def inspect_elements(elements: Sequence[Any], poses: dict[str, Any], *, edge_band: EdgeThicknessBand = DEFAULT_EDGE_BAND,
                     memo: BodyMemo | None = None, rims: RimSelections | None = None) -> OpticalSolidsReport:
    """``inspect_optical_solids`` of compiled elements (catalog products, declared models, compound units) at ``poses``
    (``memo``: as there)."""

    placed, units = placed_elements(elements, poses)
    if rims is not None:
        pending = dict(rims)
        if not pending:
            raise ValueError("name at least one component and surface for rim inspection")
        for index, item in enumerate(placed):
            key = (item.instance_id or item.element.instance_id, item.member_id)
            if key in pending:
                selected = pending.pop(key)
                if not isinstance(selected, Mapping) or not selected:
                    raise ValueError(f"{key!r}: name at least one surface and RimSpec")
                placed[index] = replace(item, rims=selected)
        if pending:
            raise ValueError(f"unknown rim component or member {next(iter(pending))!r}")
    return inspect_optical_solids(placed, units=units, edge_band=edge_band, memo=memo)


def distance_from_medium(elements: Sequence[Any], poses: dict[str, Any], medium: str, point_mm: Vec3) -> tuple[float, str] | None:
    """How far the design-frame point lies outside the nearest body of ``medium`` (an Engine or model material id) among the
    elements, with that element's label: 0 or less inside one or on its boundary. ``None``: an element of the medium states no
    body, so the distance is not known."""

    name = material_name(medium)
    found: tuple[float, str] | None = None
    for item in placed_elements(elements, poses)[0]:
        if name not in {material_name(m) for s in item.element.surfaces for m in (s.medium_positive, s.medium_negative)}:
            continue
        body = body_of(item.element, member_id=item.member_id, design_geometry=item.design_geometry, instance_id=item.instance_id)
        pieces = [piece for piece in body.pieces if getattr(piece, "medium", None) is not None and material_name(piece.medium) == name]
        if not pieces:
            return None
        local = PlacedBody(body, tuple(float(v) for v in item.position_mm), tuple(float(v) for v in item.quaternion_wxyz)).to_local(point_mm)  # type: ignore[arg-type]
        distance = -max(piece.depth(local) for piece in pieces) - body.allowance_mm
        if found is None or distance < found[0]:
            found = (distance, body.label)
    return found


def inspect_lowered(lowered: Any, project: Any, *, edge_band: EdgeThicknessBand | None = None,
                    rims: RimSelections | None = None) -> OpticalSolidsReport:
    """``inspect_optical_solids`` of a ``LoweredProject``'s compiled elements at their Project components' nominal poses
    (the report the lowering computed, when it did and no other ``edge_band`` is asked for)."""

    if getattr(lowered, "flat_rims", None) is not None and project.content_hash() != lowered.request.project.revision_id:
        raise ValueError("the Project differs from the source of this flat-rim request")
    if getattr(lowered, "solids", None) is not None and edge_band is None and rims is None:
        return lowered.solids
    return inspect_elements(lowered.elements, {c.instance_id: c.nominal_pose for c in project.components},
                            edge_band=edge_band or DEFAULT_EDGE_BAND, rims=getattr(lowered, "flat_rims", None) if rims is None else rims)


def flat_rim_request(project: Any, rims: RimSelections, *, catalog: Any = None,
                     configuration_id: str | None = None) -> ValidationRequest:
    """A standalone ValidationRequest for explicitly chosen flat platforms at the original outer radius.

    Run with ``os_optics.validate``. The configured Project hash and the selected surfaces travel in the request.
    The default Project check, run and stored results are unchanged.
    """

    from ..local.configurations import configured_project
    from ..local.lowering import lower_project

    if rims is None:
        raise ValueError("explicit platform selections are required")
    return lower_project(configured_project(project, configuration_id), catalog, flat_rims=rims).request


__all__ = [
    "DEFAULT_EDGE_BAND",
    "ERROR",
    "ERROR_CODES",
    "EdgeThicknessBand",
    "INFO",
    "TOLERANCE_MM",
    "UNDETERMINED_CONTACT",
    "WARNING",
    "WITHIN_CHORD_DEVIATION",
    "BodyMemo",
    "InspectedBody",
    "OpticalBody",
    "OpticalSolidsReport",
    "PlacedBody",
    "PlacedElement",
    "RadialRim",
    "RimSelections",
    "RimSpec",
    "SolidIssue",
    "UnitEnvelope",
    "body_key",
    "body_of",
    "contact",
    "design_solid",
    "distance_from_medium",
    "element_issues",
    "envelope_issues",
    "flat_rim_request",
    "inspect_elements",
    "inspect_lowered",
    "inspect_optical_solids",
    "intrusion_issues",
    "pair_issues",
    "placed_elements",
    "rim_section",
    "with_rims",
]
