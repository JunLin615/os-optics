"""Prescription IR -> the Project's native optical models: one ``COMPOUND`` unit of physical elements.

Grouping (in surface order; ``spaces.enclosed`` has closed an object or image space that is not air into a body):

* an **element** is a run of surfaces from one with air before it to the next one with air after it: a singlet (two
  surfaces), a cemented doublet or triplet (glass meets glass at the inner surfaces), or windows enclosing a vacuum
  gap; it becomes a ``SURFACE_SEQUENCE`` model (surfaces ``S1`` .. in order, ``media`` the intervening glasses and any
  vacuum gaps, vertex positions relative to the first vertex, every surface traced ``TRANSMITTED``). Vacuum between
  separate compound members cannot be represented by the native model, whose inter-member space is Project air;
* a mirror in air becomes a one-face sequence that traces the reflected branch. Its local +Z axis faces the incident
  light. An explicit circular aperture or stop on an air plane becomes an opaque plate with the prescribed opening;
* a coated plane in air becomes a single transmitting face without any glass;
* any other surface with air on both sides (a dummy or reference surface) has no optical effect and is not a member: its
  spacing simply continues to the next surface (reported);
* a stop on a refracting surface is that surface's clear aperture (reported).

Coordinate breaks (``placement.py``): each member stands in the frame its rows have reached, decentred and tilted as the file
states it. A break between two faces of one element is refused (its faces would need their own poses). The checks between
neighbours below (facing bodies, the room for a stop's plate) compare members of one frame.

Outline rule: each window or uninterrupted run of glass has its own outline: the largest of its surfaces' mechanical
semi-diameters, using the clear semi-diameter where the mechanical one is missing. An explicit profile end takes
precedence. Where all the profiles end inside the stated body, the native outline ends at the largest profile and the
residual flat land is reported per surface. A surface with just a mechanical semi-diameter is edged there. A
surface without one reaches its window's outline, except where its profile ends sooner
or leaves no glass there: it is edged at its own clear semi-diameter when that makes the element a valid solid (reported
per surface in ``members[].derived_edges``). The sequence's ``edge_radius_mm`` is the largest window outline. Each
smaller surface edge is stated on its surface. Beyond its edge a surface is held flat at its rim height out to the outline
of its glass (``SurfaceSequenceModelV1.held_sag_at``). An aperture stop's plate radius is its row's mechanical semi-diameter; without one it is the
largest outline radius of the unit, reduced where a neighbouring element's surface would reach the plate's plane (a
plate never overlaps an element), and never smaller than the opening.

The unit origin is the first surface vertex. Signed spacings accumulate along the fixed Z axis. Mirrors reverse the
propagation direction. Member poses preserve the world-space sag and orient reflecting surfaces toward the incident
light. The cylinder envelope covers each member's body, rounded outward to 1e-6 mm. Its input and output ports point
along the initial and final propagation directions.

Checks (each refusal names the rows / surfaces): the native surface model's own checks (profile domain over the clear
aperture, consecutive surfaces not meeting inside their common clear aperture -- the contract's messages), every surface's
profile reaching its edge, positive glass thickness out to the outline (each surface held flat beyond its edge),
consecutive elements not overlapping out to the smaller of their facing glass outlines, no aperture-stop plate crossing an
element, every element inside the ranges the prescription declares (``EdgeLimits``). Values stay exact decimals; only member
positions are floats in the contract's pose (the nearest binary64 of the exact decimal).

Every element's edge thickness (per glass, at that glass's outline) and every surface's mechanical over clear
semi-diameter are reported. An implausible element is imported with the warning the optical-solid check gives it
(``EDGE_THICKNESS_IMPLAUSIBLE`` above 1.5 clear diameters, ``EDGE_FAR_BEYOND_CLEAR_APERTURE``): an element named, with its
ratio. An edge thickness between the review ratio (0.35 by default, ``edge_review_ratio``) and 1.5 is a fact
(``above_review_ratio`` on its row), not a warning.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal, localcontext

from pydantic import ValidationError

from .._vendor.shared_contracts.common.decimal_string import decimal_to_string
from .._vendor.shared_contracts.design_catalog import (
    AIR,
    VACUUM,
    BoxGeometryV1,
    CylinderGeometryV1,
    FramePortV1,
    PosedSurfaceV1,
    PrescriptionSurfaceV1,
    SurfaceSequenceModelV1,
    SurfaceSetModelV1,
)
from .._vendor.shared_contracts.design_catalog.enums import FactStatus, ModelFidelity, SimulationApproximation
from .._vendor.shared_contracts.design_catalog.optical_catalog import DECIMAL_CONTEXT, MAX_SURFACES
from .._vendor.shared_contracts.optical_design.optical_model import (
    MAX_COMPOUND_MEMBERS,
    ApertureStopModelV1,
    CompoundMemberV1,
    CompoundModelV1,
    ProjectOpticalModelV1,
)
from .._vendor.shared_contracts.common.geometry import PoseV1
from ..optical_solids.bodies import body_of
from ..optical_solids.checks import (
    EDGE_MARGIN_MIN_MM, EDGE_THICKNESS_RATIO_LIMIT, EDGE_THICKNESS_REFERENCE, EDGE_THICKNESS_REVIEW_RATIO,
    EDGE_TO_CLEAR_RATIO_LIMIT, edge_ratio_above, edge_ratio_text, element_issues,
)
from ..optical_solids.report import ERROR
from .errors import ImportWarning, PrescriptionErrorCode as E, ProblemList, SourceLocation
from .glass import ResolvedMaterials
from .ir import IrDiffractive, IrSagShape, IrSurface, Prescription
from .placement import EXACT, Frame, Place, places
from .profile_bounds import ENVELOPE_QUANTUM, radial_quadratic, radial_sag_range
from .spaces import SPACE_ENDS, enclosed

LENS_MEMBER_PREFIX = "L"
#: The rim an import sizes around a stop opening whose row states no plate.
_STOP_RIM_FRACTION = Decimal("0.02")
STOP_MEMBER = "STOP"
#: Radial samples (0 .. outline) of the outline, overlap and plate-clearance checks.
RADIAL_SAMPLES = 64
#: A derived aperture-stop plate radius is rounded down to this step (mm).
PLATE_QUANTUM = Decimal("0.001")
#: Reported edge facts (mm, and ratios) are rounded to this step.
FACT_QUANTUM = Decimal("0.0001")
BASE_APPROXIMATIONS = (SimulationApproximation.NOMINAL_PRESCRIPTION, SimulationApproximation.IDEAL_SURFACE_FIGURE,
                       SimulationApproximation.GHOST_REFLECTIONS_NOT_TRACED, SimulationApproximation.EDGE_AS_OPAQUE_RIM)
#: A section of a mirror: its reflecting face alone is traced, and light beside its clear aperture passes.
SECTION_APPROXIMATIONS = (SimulationApproximation.NOMINAL_PRESCRIPTION, SimulationApproximation.IDEAL_SURFACE_FIGURE,
                          SimulationApproximation.GHOST_REFLECTIONS_NOT_TRACED, SimulationApproximation.SUBSTRATE_NOT_MODELLED)
#: Points along each side of a section where its sag is sampled for the body drawn around it.
_SECTION_SAMPLES = 16
NAME_MAX = 200
AXIS = ("0", "0", "1")
#: ``derived_edges[].basis``: the surface states no mechanical semi-diameter and is edged at its clear semi-diameter.
EDGE_BASIS_CLEAR_SEMI_DIAMETER = "CLEAR_SEMI_DIAMETER"


@dataclass
class _Group:
    """A member in the making: a lens element (``surfaces`` with their media) or an aperture stop (one surface)."""

    kind: str  # "LENS" | "STOP" | "MIRROR" | "SHEET"
    surfaces: list[IrSurface]
    z: list[Decimal]
    media: list[str] = field(default_factory=list)
    member_id: str = ""
    axis_sign: int = 1  # orientation of the member's local +Z axis in the prescription frame
    edge: Decimal = Decimal(0)
    edge_basis: str = ""
    model: object | None = None
    profiles: list[PrescriptionSurfaceV1] = field(default_factory=list)
    edge_thickness: list[dict] = field(default_factory=list)
    mechanical_to_clear: list[dict] = field(default_factory=list)
    profiled_edges: list[dict] = field(default_factory=list)
    #: (0-based) surfaces without a mechanical semi-diameter that are edged at their own clear semi-diameter
    derived_edges: set[int] = field(default_factory=set)
    #: the frame ``z`` is measured in (the unit frame unless coordinate breaks precede the member)
    frame: Frame = field(default_factory=Frame)
    #: enclosing box for a mirror section or wedged body
    box: BoxGeometryV1 | None = None
    wedge_rear: Place | None = None
    return_label: str | None = None

    @property
    def is_section(self) -> bool:
        """A mirror or an aperture in air that uses a section of its surface (a lens face's section stays in its round body)."""

        return self.kind in {"STOP", "MIRROR"} and self.surfaces[0].is_section

    @property
    def pose(self) -> PoseV1:
        """The member's pose in the unit: its first vertex (an aperture: the centre of its opening), its local +Z along or against
        its frame's."""

        centre = self.surfaces[0].aperture_center_mm if self.kind == "STOP" else None
        x, y = (float(centre[0]), float(centre[1])) if centre else (0.0, 0.0)
        return PoseV1(position_mm=self.frame.point(x, y, self.z[0]),
                      quaternion_wxyz=self.frame.turned((1.0, 0.0, 0.0, 0.0) if self.axis_sign == 1 else (0.0, 0.0, 1.0, 0.0)))

    @property
    def rows(self) -> list[int]:
        return [s.location.row for s in self.surfaces if s.location.row is not None]

    @property
    def labels(self) -> str:
        labels = [s.label for s in self.surfaces]
        return labels[0] if len(labels) == 1 else f"{labels[0]}-{labels[-1]}"


@dataclass(frozen=True)
class _Element:
    """An element model alone, as the optical-solid check reads one (``optical_solids.bodies.body_of``)."""

    instance_id: str
    model: object


@dataclass(frozen=True)
class LoweredUnit:
    """The native models of one imported prescription and what the import report says about them."""

    models: tuple[ProjectOpticalModelV1, ...]
    compound_id: str
    members: tuple[dict, ...]
    assumptions: tuple[str, ...]
    warnings: tuple[ImportWarning, ...]
    image_plane_z_mm: Decimal | None  # ``None`` as well where coordinate breaks decide the image's pose (``image``)
    counts: dict[str, int]
    image: Place | None = None


def _s(value: Decimal) -> str:
    return decimal_to_string(value)


def _float(value: float) -> str:
    return _s(Decimal(repr(value)) if value else Decimal(0))


def _fact(value: Decimal) -> str:
    """A reported edge fact, rounded to ``FACT_QUANTUM``."""

    return decimal_to_string(value.quantize(FACT_QUANTUM))


#: The directions the coaxial checks sample a surface along: local X and Y for a surface whose sag depends on the radius
#: or one axis (``False``: X, ``True``: Y), and both ways along the axes and diagonals when one has a two-variable shape.
AXIS_DIRECTIONS = (False, True)
SHAPE_DIRECTIONS = ((Decimal(1), Decimal(0)), (Decimal(-1), Decimal(0)), (Decimal(0), Decimal(1)), (Decimal(0), Decimal(-1)),
                    (Decimal("0.7071067811865475"), Decimal("0.7071067811865475")), (Decimal("-0.7071067811865475"), Decimal("0.7071067811865475")),
                    (Decimal("0.7071067811865475"), Decimal("-0.7071067811865475")), (Decimal("-0.7071067811865475"), Decimal("-0.7071067811865475")))


def _point(rho: Decimal, along) -> tuple[Decimal, Decimal]:
    """The point at radius ``rho`` along a direction of ``AXIS_DIRECTIONS`` / ``SHAPE_DIRECTIONS``."""

    if along is False:
        return rho, Decimal(0)
    if along is True:
        return Decimal(0), rho
    return rho * along[0], rho * along[1]


def _directions(*groups: _Group) -> tuple:
    return SHAPE_DIRECTIONS if any(s.sag is not None for group in groups for s in group.surfaces) else AXIS_DIRECTIONS


def _same_profile(a: IrSurface, b: IrSurface) -> bool:
    """Two faces state the same profile: same vertex curvature, conic, aspheric terms and two-variable sag, and neither
    carries a diffractive phase (each face's own)."""

    return (a.radius_mm == b.radius_mm and a.conic == b.conic and a.aspheric_mm == b.aspheric_mm
            and a.odd_aspheric_mm == b.odd_aspheric_mm
            and a.linear_sag == b.linear_sag and a.sag == b.sag and a.diffractive is None and b.diffractive is None)


def _sag(profile: PrescriptionSurfaceV1, rho: Decimal, along) -> Decimal | None:
    """Sag at radius ``rho`` along a direction; ``None`` outside the profile's domain."""

    try:
        return profile.sag_at(*_point(rho, along))
    except ValueError:
        return None


def _samples(limit: Decimal) -> list[Decimal]:
    with localcontext(DECIMAL_CONTEXT):
        return [limit * i / RADIAL_SAMPLES for i in range(RADIAL_SAMPLES + 1)]


def _held(group: _Group, index: int, rho: Decimal, along) -> Decimal | None:
    """Sag of the element's surface ``index`` at radius ``rho`` along a direction, held flat beyond its own edge
    (``SurfaceSequenceModelV1.held_sag_at``); ``None`` outside the profile's domain."""

    try:
        return group.axis_sign * group.model.held_sag_at(index, *_point(rho, along))  # type: ignore[union-attr]
    except ValueError:
        return None


def _contact_radius(group: _Group, index: int, position: tuple[float, ...]) -> Decimal | None:
    """Recheck a knife-edge candidate with decimal sags. The solids report rounds positions and values to six
    decimal places in mm, so a reported zero alone cannot distinguish a contact from a thin positive gap."""

    with localcontext(DECIMAL_CONTEXT):
        x, y = (Decimal(str(value)) for value in position[:2])
        radius = (x * x + y * y).sqrt()
        direction = (x / radius, y / radius) if radius else AXIS_DIRECTIONS[0]
        reach = group.model.gap_outline_mm(index)[0]  # type: ignore[union-attr]
        step = max(reach / RADIAL_SAMPLES, Decimal("0.000001"))
        low, high = max(Decimal(0), radius - step), min(reach, radius + step)
        marks = {low, high}
        for face in (index, index + 1):
            edge = group.model.surface_edge_mm(face)[0]  # type: ignore[union-attr]
            if low < edge < high:
                marks.add(edge)

        def thickness(rho: Decimal) -> Decimal:
            return (group.z[index + 1] - group.z[index]
                    + _held(group, index + 1, rho, direction) - _held(group, index, rho, direction))  # type: ignore[operator]

        # A held profile changes slope at its own edge. Search the smooth intervals separately.
        points = sorted(marks)
        for rho in points:
            if thickness(rho) <= 0:
                return rho
        for a, b in zip(points, points[1:]):
            for _ in range(3 * DECIMAL_CONTEXT.prec):
                delta = (b - a) / 3
                left, right = a + delta, b - delta
                first, second = thickness(left), thickness(right)
                if min(first, second) <= 0:
                    return left if first <= second else right
                if first < second:
                    b = right
                else:
                    a = left
    return None


def _sag_document(shape: IrSagShape | None) -> dict | None:
    """An IR sag shape as the native contract's document."""

    if shape is None:
        return None
    if shape.kind == "ZERNIKE":
        return {"kind": "ZERNIKE", "indexing": shape.indexing, "normalization": shape.normalization,
                "normalization_radius_mm": _s(shape.normalization_radius_mm),
                "terms": [{"index": index, "value_mm": _s(value)} for index, value in shape.terms]}
    if shape.kind == "XY_POLYNOMIAL":
        return {"kind": "XY_POLYNOMIAL", "normalization_radius_mm": _s(shape.normalization_radius_mm),
                "terms": [{"x_power": i, "y_power": j, "value_mm": _s(value)} for i, j, value in shape.terms]}
    optional = (("radius_x_mm", shape.radius_x_mm), ("radius_y_mm", shape.radius_y_mm), ("conic_x", shape.conic_x), ("conic_y", shape.conic_y)) \
        if shape.kind == "BICONIC" else (("radius_y_mm", shape.radius_y_mm), ("conic", shape.conic), ("radius_of_rotation_mm", shape.radius_of_rotation_mm))
    document: dict = {"kind": shape.kind, **{key: _s(value) for key, value in optional if value is not None}}
    if shape.y_terms:
        document["y_terms"] = [_s(a) for a in shape.y_terms]
    return document


def _diffractive_document(phase: IrDiffractive | None) -> dict | None:
    """An IR diffractive phase as the native contract's document."""

    if phase is None:
        return None
    document: dict = {"normalization_radius_mm": _s(phase.normalization_radius_mm), "coefficients_rad": [_s(a) for a in phase.coefficients_rad],
                      "order": phase.order}
    if phase.states_relief:
        relief = {"depth_um": phase.depth_um, "design_wavelength_nm": phase.design_wavelength_nm}
        document["relief"] = {**{key: _s(value) for key, value in relief.items() if value is not None},
                              **({"levels": phase.levels} if phase.levels is not None else {})}
    return document


def _profile(surface: IrSurface, surface_id: str, vertex_z: Decimal, coating_id: str | None, edge: Decimal | None) -> PrescriptionSurfaceV1:
    return PrescriptionSurfaceV1(
        surface_id=surface_id, vertex_z_mm=_s(vertex_z), radius_mm=_s(surface.radius_mm) if surface.radius_mm is not None else None,
        conic=_s(surface.conic) if surface.conic is not None else None,
        odd_aspheric_coefficients=tuple(_s(a) for a in surface.odd_aspheric_mm) or None,
        aspheric_coefficients=tuple(_s(a) for a in surface.aspheric_mm) or None, cylinder_axis=surface.cylinder_axis,
        linear_sag_coefficient=_s(surface.linear_sag) if surface.linear_sag is not None else None, sag=_sag_document(surface.sag),
        diffractive=_diffractive_document(surface.diffractive), **_clear_aperture(surface), edge_radius_mm=_s(edge) if edge is not None else None,
        holes=({"center_mm": ("0", "0"), "radius_mm": _s(surface.hole_radius_mm)},) if surface.hole_radius_mm else None,
        coating_id=coating_id, traced="REFLECTED" if surface.is_mirror else "TRANSMITTED", status=FactStatus.SPECIFIED,
    )


def _clear_aperture(surface: IrSurface) -> dict:
    """A surface's clear aperture as the contract states it: a circle or a rectangle, about the vertex or beside it."""

    found: dict = ({"clear_half_widths_mm": tuple(_s(w) for w in surface.clear_half_widths_mm)} if surface.clear_half_widths_mm
                   else {"clear_radius_mm": _s(surface.clear_semi_diameter_mm)})
    if surface.elliptical:
        found["clear_shape"] = {"kind": "ELLIPSE"}
    if surface.aperture_center_mm is not None and any(surface.aperture_center_mm):
        found["aperture_center_mm"] = tuple(_s(c) for c in surface.aperture_center_mm)
    return found


def _contract_message(exc: ValidationError) -> str:
    return "; ".join(str(error.get("msg", "")).removeprefix("Value error, ") for error in exc.errors(include_url=False))


class _Lowering:
    def __init__(self, prescription: Prescription, resolved: ResolvedMaterials, model_id: str, problems: ProblemList,
                 edge_review_ratio: float = EDGE_THICKNESS_REVIEW_RATIO) -> None:
        self.edge_review_ratio = edge_review_ratio
        self.rx = enclosed(prescription, problems)
        self.resolved = resolved
        self.model_id = model_id
        self.problems = problems
        self.assumptions: list[str] = []
        self.warnings: list[ImportWarning] = []
        self.dummies = 0

    # --- positions and grouping

    def cemented(self) -> None:
        """Read a zero air space between two faces of the same profile as one cemented interface.

        A file may split a cemented pair into two elements written one behind the other: the first element's rear face,
        then a second surface repeating its radius at the same vertex that carries the second glass. The zero-length air
        space is not a gap -- the two surfaces are the same interface -- and reading them as two bodies leaves the two
        glasses touching, which no trace can resolve. The second surface's medium and spacing move onto the first.
        """

        surfaces = list(self.rx.surfaces)
        merged: list[IrSurface] = []
        notes: list[str] = []
        index = 0
        while index < len(surfaces):
            surface = surfaces[index]
            while (index + 1 < len(surfaces) and surface.material is None and not surface.is_mirror
                   and not surfaces[index + 1].breaks_before
                   and surface.thickness_mm == 0 and _same_profile(surface, surfaces[index + 1])
                   and surfaces[index + 1].material is not None and not surfaces[index + 1].is_mirror):
                # A stop in free space is a plate, even if the next interface is at its vertex.
                if surface.is_stop and (not merged or self.medium(merged[-1]) in (AIR, VACUUM)):
                    break
                following = surfaces[index + 1]
                if (surface.profile_semi_diameter_mm is not None or following.profile_semi_diameter_mm is not None) and (
                        surface.profile_semi_diameter_mm != following.profile_semi_diameter_mm
                        or surface.mechanical_semi_diameter_mm != following.mechanical_semi_diameter_mm):
                    self.problems.add(E.UNSUPPORTED_FEATURE, "the two halves of a cemented interface specify different "
                                      "profile ends or mechanical outlines", following.profile_location or following.location)
                    return
                if (surface.is_section or following.is_section) and (
                        (surface.clear_semi_diameter_mm, surface.clear_half_widths_mm, surface.aperture_center_mm, surface.elliptical)
                        != (following.clear_semi_diameter_mm, following.clear_half_widths_mm, following.aperture_center_mm, following.elliptical)):
                    self.problems.add(E.UNSUPPORTED_FEATURE, "the two halves of a cemented interface state different "
                                      "clear apertures; give both the same one", following.location)
                    return
                notes.append(f"surface {following.label} repeats {surface.label}'s profile at the same vertex with the spacing that "
                             "follows it: the file splits one cemented interface in two, and it is read as one")
                # Keep the marked row's label and location. The original prescription uses that label
                # to place the floating pupil on the merged native face, including on a return pass.
                surface = replace(following if following.is_stop else surface,
                                  thickness_mm=following.thickness_mm, material=following.material,
                                  coating=surface.coating or following.coating,
                                  mechanical_semi_diameter_mm=(surface.mechanical_semi_diameter_mm
                                                               or following.mechanical_semi_diameter_mm),
                                  clear_semi_diameter_mm=min(surface.clear_semi_diameter_mm, following.clear_semi_diameter_mm))
                index += 1
            merged.append(surface)
            index += 1
        if len(merged) != len(surfaces):
            self.rx = replace(self.rx, surfaces=tuple(merged))
            self.assumptions.extend(notes)

    def medium(self, surface: IrSurface) -> str:
        return AIR if surface.material is None else self.resolved.material_ids[surface.material.key]

    def groups(self, at: list[Place]) -> list[_Group]:
        surfaces = self.rx.surfaces
        groups: list[_Group] = []
        before = AIR
        current: _Group | None = None
        direction = 1
        previous_optical_z = None
        frame = at[0].frame
        # The return row of a silvered plate is a second encounter with the same face.
        skip = None
        for index, (surface, place) in enumerate(zip(surfaces, at)):
            position = place.z_mm
            if index == skip:
                frame, previous_optical_z = place.frame, position
                continue
            if current is not None and (place.frame is not frame or surface.is_mirror):
                from .wedge import same_plane

                if (len(current.surfaces) == 1 and before not in (AIR, VACUUM) and surface.material is None
                        and direction > 0 and all(s.is_plane and not s.is_section and not s.hole_radius_mm
                        and not s.diffractive and not s.profile_semi_diameter_mm for s in (*current.surfaces, surface))):
                    if surface.is_mirror:
                        if index + 1 == len(at):
                            gap = surface.thickness_mm
                            if (self.rx.image is None or self.rx.has_breaks or gap is None
                                    or not current.z[0] < position + gap < position):
                                self.problems.add(E.UNSUPPORTED_FEATURE, "an immersed mirror needs a finite image inside its "
                                                  "axial medium or an explicit return through the entrance", surface.location)
                                return []
                        elif same_plane(current.surfaces[0], surfaces[index + 1], at[index - 1], at[index + 1]):
                            skip = index + 1
                            current.return_label = surfaces[skip].label
                        else:
                            self.problems.add(E.UNSUPPORTED_FEATURE, "a back-silvered plate must return through its entrance "
                                              "window. Repeat that plane after the mirror with the same opening and coating", surface.location)
                            return []
                        current.kind = "MIRROR"
                        direction = -direction
                    current.surfaces.append(surface)
                    current.wedge_rear = place
                    current.media.append(before)
                    before, current = AIR, None
                    frame, previous_optical_z = place.frame, position
                    continue
            if place.frame is not frame:
                if current is not None:
                    self.problems.add(E.UNSUPPORTED_FEATURE, f"coordinate break {place.frame.source.label} decentres or tilts surface "  # type: ignore[union-attr]
                                      f"{surface.label} against the face before it inside one element; an imported element has its "
                                      "faces on one axis except for two-plane wedges. Give this shape as a native model", place.frame.source.location)  # type: ignore[union-attr]
                    return []
                frame, previous_optical_z = place.frame, None
            if surface.is_mirror or before not in (AIR, VACUUM) or surface.material is not None:
                # Reference planes and the open centre of a stop may have reversed vertex order.
                # Actual interfaces must be encountered in the direction set by the last reflection.
                if previous_optical_z is not None and direction * (position - previous_optical_z) < 0:
                    self.problems.add(E.SURFACE_ORDER_INVALID, f"surface {surface.label} reverses the propagation order of the optical "
                                      "interfaces. Check the signed spacings and reflection records.", surface.location)
                    return []
                previous_optical_z = position
            if surface.elliptical and (surface.is_mirror or before in (AIR, VACUUM) and self.medium(surface) in (AIR, VACUUM)):
                self.problems.add(E.UNSUPPORTED_FEATURE, "elliptical openings are supported on lens faces", surface.location)
                continue
            if surface.is_section and not surface.is_mirror and before == VACUUM and self.medium(surface) == VACUUM:
                self.problems.add(E.UNSUPPORTED_FEATURE, "a rectangular or decentred clear aperture is not read on a plane inside an "
                                  "evacuated space; give it on a window face or on an aperture in air", surface.location)
                continue
            if surface.diffractive is not None:
                if surface.is_mirror or before in (AIR, VACUUM) and self.medium(surface) in (AIR, VACUUM):
                    self.problems.add(E.UNSUPPORTED_FEATURE, "a diffractive phase is imported on a glass surface that transmits. For a "
                                      "phase in air, give its substrate as glass between two surfaces", surface.diffractive.location)
                    continue
                if not surface.diffractive.states_relief:
                    self.warnings.append(ImportWarning(
                        "DIFFRACTIVE_RELIEF_NOT_STATED", f"surface {surface.label} states a diffractive phase and not the depth of its "
                        "relief, so the share of the light in its order is not known: rays, focal lengths and wavefronts are computed "
                        "and the transmitted power is only bounded. State relief (depth_um or design_wavelength_nm) or "
                        "ideal_efficiency on the imported surface's diffractive phase", surface.diffractive.location))
            if surface.is_mirror:
                if before != AIR or surface.material is not None:
                    self.problems.add(E.UNSUPPORTED_FEATURE, "an immersed or back-silvered mirror needs its substrate and return path",
                                      surface.location)
                    continue
                # A native mirror reflects on its local +Z side. A half turn about Y reverses both
                # its local z and its sag so the world profile remains the one in the source.
                mirror = surface
                if direction == 1:
                    if surface.sag is not None:
                        self.problems.add(E.UNSUPPORTED_FEATURE, "a flipped mirror with a two-variable sag is not supported", surface.location)
                        continue
                    mirror = replace(surface, radius_mm=-surface.radius_mm if surface.radius_mm else None,
                                     odd_aspheric_mm=tuple(-a for a in surface.odd_aspheric_mm),
                                     aspheric_mm=tuple(-a for a in surface.aspheric_mm),
                                     linear_sag=-surface.linear_sag if surface.linear_sag else None)
                direction = -direction
                groups.append(_Group("MIRROR", [mirror], [position], axis_sign=direction, frame=frame))
                continue
            after = self.medium(surface)
            if before != after and before in (AIR, VACUUM) and after in (AIR, VACUUM):
                self.problems.add(E.UNSUPPORTED_FEATURE, f"surface {surface.label} changes a gap from {before} to {after} "
                                  "without a modelled boundary (a bare plane cannot separate air and vacuum); give a "
                                  "physical window or a modelled interface", surface.location.at("material"))
                before = after
                continue
            if before == after and before in (AIR, VACUUM):
                if surface.profile_semi_diameter_mm is not None:
                    self.problems.add(E.UNSUPPORTED_FEATURE, "a stop or reference plane cannot carry a separate profile end",
                                      surface.profile_location or surface.location)
                elif surface.coating is not None:
                    if before == AIR:
                        groups.append(self.sheet(surface, position, frame))
                    else:
                        self.problems.add(E.UNSUPPORTED_FEATURE, "a freestanding coating needs Project air on both sides",
                                          surface.location.at("coating"))
                elif surface.is_stop or surface.has_clear_aperture:
                    if before == VACUUM and current is not None:
                        self.problems.add(E.UNSUPPORTED_FEATURE, f"aperture stop {surface.label} inside an evacuated gap cannot be a "
                                          "separate member: the inter-member medium is Project air; place the stop outside the "
                                          "vacuum cell", surface.location.at("stop"))
                    elif before == AIR and not surface.is_plane:
                        groups.append(self.sheet(surface, position, frame))
                    else:
                        groups.append(_Group("STOP", [surface], [position], axis_sign=direction, frame=frame))
                elif surface.is_section:
                    self.problems.add(E.UNSUPPORTED_FEATURE, "a rectangular or decentred clear aperture is read on a mirror, a lens face "
                                      "or an aperture stop in air; this plane in air is neither", surface.location)
                else:
                    self.dummies += 1
                    self.warnings.append(ImportWarning(
                        "DUMMY_SURFACE", f"surface {surface.label} has {before.lower()} on both sides and no optical effect; it is not a member "
                        "(the spacing continues to the next surface)", surface.location))
            elif before in (AIR, VACUUM):
                if before == VACUUM and current is not None:
                    # The native sequence, unlike a compound unit, declares the medium of this physical gap.
                    # Keep the enclosing windows together, including any harmless dummy vacuum planes between them.
                    current.surfaces.append(surface)
                    current.z.append(position)
                    current.media.append(VACUUM)
                else:
                    current = _Group("LENS", [surface], [position], frame=frame)
                    groups.append(current)
            elif current is not None:
                current.surfaces.append(surface)
                current.z.append(position)
                current.media.append(before)
            if after == AIR:
                if current is not None and direction < 0:
                    # A transmitting member stores faces and media in physical +Z order, even on a return pass.
                    current.surfaces.reverse()
                    current.z.reverse()
                    current.media.reverse()
                current = None  # another lens now starts in Project air, never across an inter-member vacuum gap
            if surface.is_stop and not (before == after and before in (AIR, VACUUM)) and surface.is_section:
                self.assumptions.append(f"The aperture stop is surface {surface.label}'s clear aperture (a "
                                        f"{'rectangle' if surface.clear_half_widths_mm else 'circle'} reaching {_s(surface.clear_reach_mm)} mm "
                                        "from its vertex): a stop on a refracting surface is that surface's edge.")
            elif surface.is_stop and not (before == after and before in (AIR, VACUUM)):
                self.assumptions.append(f"The aperture stop is surface {surface.label}'s clear aperture (radius "
                                        f"{_s(surface.clear_semi_diameter_mm)} mm): a stop on a refracting surface is that surface's edge.")
            before = after
        if before == VACUUM:
            self.problems.add(E.UNSUPPORTED_FEATURE, "the image space after the last surface is VACUUM, but the native "
                              "sequence ends in Project air; close the evacuated space with a physical window",
                              surfaces[-1].location.at("material"))
        lenses = [g for g in groups if g.kind == "LENS"]
        stops = [g for g in groups if g.kind == "STOP"]
        for number, group in enumerate(lenses, start=1):
            group.member_id = f"{LENS_MEMBER_PREFIX}{number}"
        for number, group in enumerate((g for g in groups if g.kind == "MIRROR"), start=1):
            group.member_id = f"M{number}"
        for number, group in enumerate((g for g in groups if g.kind == "SHEET"), start=1):
            group.member_id = f"F{number}"
        for number, group in enumerate(stops, start=1):
            group.member_id = STOP_MEMBER if len(stops) == 1 else f"{STOP_MEMBER}{number}"
        if len(groups) > MAX_COMPOUND_MEMBERS:
            self.problems.add(E.UNSUPPORTED_FEATURE, f"the prescription has {len(groups)} elements and stops; one unit holds at most "
                              f"{MAX_COMPOUND_MEMBERS} (split it into several imports)")
        if not groups and not self.problems:
            self.problems.add(E.SURFACE_ORDER_INVALID, "the prescription has no element (no glass) and no aperture stop")
        return groups

    # --- lens elements

    def sheet(self, surface: IrSurface, position: Decimal, frame: Frame) -> _Group:
        """A zero-thickness transmitting face in air. Keep the coating on the opening itself."""
        reach = surface.clear_reach_mm
        basis = ""
        if ((surface.is_stop or surface.has_clear_aperture)
                and surface.mechanical_semi_diameter_mm in (None, reach)):
            outer = (reach * (1 + _STOP_RIM_FRACTION)).quantize(PLATE_QUANTUM, rounding=ROUND_CEILING)
            self.warnings.append(ImportWarning(
                "STOP_PLATE_SIZED", f"surface {surface.label}: no wider plate is specified. The import sizes an opaque "
                f"rim to {_s(outer)} mm. Give a mechanical semi-diameter to set the outline.", surface.location))
            surface = replace(surface, mechanical_semi_diameter_mm=outer)
            basis = "derived: a rim sized around the stated opening"
        self.assumptions.append(f"Surface {surface.label} is a transmitting face in air with no substrate. "
                                "Only the transmitted branch is traced.")
        return _Group("SHEET", [surface], [position], frame=frame, edge_basis=basis)

    def section(self, group: _Group) -> None:
        """A mirror whose clear aperture is a rectangle or lies off its vertex: the reflecting face alone, so that light passes
        beside it as it does beside a cut section (a round body about the vertex would stand in the way)."""

        surface = group.surfaces[0]
        wide_x, wide_y = surface.clear_half_widths_mm or (surface.clear_semi_diameter_mm,) * 2
        x, y = surface.aperture_center_mm or (Decimal(0), Decimal(0))
        if surface.hole_radius_mm:
            self.problems.add(E.UNSUPPORTED_FEATURE, "a hole in a rectangular or decentred mirror is not read", surface.location)
            return
        x = -x if group.axis_sign < 0 else x  # (the member is turned half about Y)
        try:
            profile = _profile(surface, "S1", Decimal(0), surface.coating.coating_id if surface.coating is not None else None, None)
            face = PosedSurfaceV1.model_validate({
                **profile.model_dump(mode="json", exclude={"vertex_z_mm", "edge_radius_mm", "clear_radius_mm"}, exclude_none=True),
                "origin_mm": ("0", "0", "0"), "normal": ("0", "0", "1"), "u_axis": ("1", "0", "0"), "medium_front": AIR, "medium_back": AIR,
                **({"clear_half_widths_mm": (_s(wide_x), _s(wide_y))} if surface.clear_half_widths_mm else {"clear_radius_mm": _s(wide_x)}),
                **({"aperture_center_mm": (_s(x), _s(y))} if x or y else {})})
            steps = [Decimal(2 * i - _SECTION_SAMPLES) / _SECTION_SAMPLES for i in range(_SECTION_SAMPLES + 1)]
            inside = [(u, v) for u in steps for v in steps if surface.clear_half_widths_mm or u * u + v * v <= 1]
            heights = [face.sag_at(x + u * wide_x, y + v * wide_y) for u, v in inside]
        except ValidationError as exc:
            self.problems.add(E.SURFACE_INVALID, _contract_message(exc), surface.location)
            return
        low = min(heights).quantize(ENVELOPE_QUANTUM, rounding=ROUND_FLOOR) - ENVELOPE_QUANTUM
        high = max(heights).quantize(ENVELOPE_QUANTUM, rounding=ROUND_CEILING) + ENVELOPE_QUANTUM
        group.box = BoxGeometryV1(center_mm=(_s(x), _s(y), _s((low + high) / 2)), half_extents_mm=(_s(wide_x), _s(wide_y), _s((high - low) / 2)),
                                  status=FactStatus.NOMINAL)
        group.edge = (((abs(x) + wide_x) ** 2 + (abs(y) + wide_y) ** 2).sqrt()).quantize(ENVELOPE_QUANTUM, rounding=ROUND_CEILING)
        group.edge_basis = "the farthest corner of its clear aperture's bounding rectangle from the vertex"
        group.model = SurfaceSetModelV1(
            fidelity=ModelFidelity.SURFACE_PRESCRIPTION, surfaces=(face,), valid_band_nm=self.resolved.band,
            approximations=tuple(sorted(SECTION_APPROXIMATIONS)), status=FactStatus.SPECIFIED)

    def element(self, group: _Group) -> None:
        if group.wedge_rear is not None:
            from .wedge import make_body

            approximations = set(BASE_APPROXIMATIONS)
            if group.media[0] in self.resolved.from_catalog:
                approximations.add(SimulationApproximation.CATALOG_MATERIAL_DISPERSION)
            coatings = [s.coating.coating_id for s in group.surfaces if s.coating]
            if any(c.phase is None for c in self.resolved.coatings if c.coating_id in coatings):
                approximations.add(SimulationApproximation.COATING_PHASE_NOT_MODELLED)
            if any(c.is_typical for c in self.resolved.coatings if c.coating_id in coatings):
                approximations.add(SimulationApproximation.TYPICAL_SPECTRAL_CURVE)
            try:
                make_body(group, group.wedge_rear, self.resolved.band, approximations)
            except ValueError as exc:
                self.problems.add(E.MODEL_INVALID, f"wedge {group.member_id}: {exc}", group.surfaces[-1].location)
            return
        if group.is_section:
            self.section(group)
            return
        where = group.surfaces[0].location
        if len(group.surfaces) > MAX_SURFACES:
            self.problems.add(E.UNSUPPORTED_FEATURE, f"element {group.member_id} (surfaces {group.labels}) has {len(group.surfaces)} "
                              f"surfaces; one element holds at most {MAX_SURFACES}", where)
            return
        edges = []
        edges_valid = True
        for surface in group.surfaces:
            mechanical = surface.mechanical_semi_diameter_mm
            # (a clear aperture beside the vertex or a rectangle lies in the round body: the body reaches its farthest point)
            reach = surface.clear_reach_mm
            if mechanical is not None and mechanical < reach:
                if surface.is_section:
                    self.problems.add(E.EDGE_INVALID, f"mech_semi_diameter {_s(mechanical)} mm does not reach the edge of the clear "
                                      f"aperture, {_s(reach)} mm from the vertex", surface.location.at("mech_semi_diameter"))
                else:
                    self.problems.add(E.EDGE_INVALID, f"mech_semi_diameter {_s(mechanical)} mm is smaller than the clear semi-diameter "
                                      f"{_s(surface.clear_semi_diameter_mm)} mm", surface.location.at("mech_semi_diameter"))
                edges_valid = False
            profile = surface.profile_semi_diameter_mm
            if profile is not None and (profile < reach or mechanical is not None and profile > mechanical):
                self.problems.add(E.EDGE_INVALID, "the profile end must cover the clear aperture and lie inside the mechanical "
                                  "outline", surface.profile_location or surface.location)
                edges_valid = False
            edges.append(profile if profile is not None else mechanical or reach)
        if not edges_valid:
            return
        group.edge = max(edges)
        if group.edge_basis:
            pass  # derived sheet rim
        elif any(s.profile_semi_diameter_mm is not None for s in group.surfaces):
            group.edge_basis = "the largest surface profile edge"
        elif VACUUM in group.media:
            group.edge_basis = "the largest window outline, based on each window's mechanical or clear semi-diameters"
        else:
            group.edge_basis = ("the largest mechanical semi-diameter of its surfaces" if any(
                s.mechanical_semi_diameter_mm is not None for s in group.surfaces) else "its largest clear semi-diameter (no mechanical data)")
        # A vacuum gap keeps its surrounding windows in one native sequence, but separates their mechanical outlines.
        window_ends = [index + 1 for index, medium in enumerate(group.media) if medium == VACUUM]
        default_edges = []
        first_surface = 0
        for end in (*window_ends, len(edges)):
            window_edge = max(edges[first_surface:end])
            default_edges.extend([window_edge] * (end - first_surface))
            first_surface = end
        first = group.z[0]
        refusal: tuple[str, SourceLocation] | None = None  # (the finding of the element as the table states it)
        while True:
            profiles: list[PrescriptionSurfaceV1] = []
            for index, surface in enumerate(group.surfaces):
                coating = surface.coating.coating_id if surface.coating is not None else None
                edge = surface.profile_semi_diameter_mm or surface.mechanical_semi_diameter_mm or default_edges[index]
                if index in group.derived_edges:
                    edge = surface.clear_reach_mm
                own_edge = edge if edge < group.edge else None
                try:
                    profiles.append(_profile(surface, f"S{index + 1}", EXACT.subtract(group.z[index], first), coating, own_edge))
                except ValidationError as exc:
                    self.problems.add(E.SURFACE_INVALID, _contract_message(exc), surface.location)
            if self.problems:
                return
            if group.kind == "SHEET":
                profiles[0] = profiles[0].model_copy(update={"substrate_free": True})
            group.profiles = profiles
            approximations = set(BASE_APPROXIMATIONS)
            if any(m in self.resolved.from_catalog for m in group.media):
                approximations.add(SimulationApproximation.CATALOG_MATERIAL_DISPERSION)
            coatings = [p.coating_id for p in profiles if p.coating_id is not None]
            if coatings:
                if any(c.phase is None for c in self.resolved.coatings if c.coating_id in coatings):  # a coating without stated phases
                    approximations.add(SimulationApproximation.COATING_PHASE_NOT_MODELLED)
                if any(c.is_typical for c in self.resolved.coatings if c.coating_id in coatings):
                    approximations.add(SimulationApproximation.TYPICAL_SPECTRAL_CURVE)
            try:
                group.model = SurfaceSequenceModelV1(
                    fidelity=ModelFidelity.SURFACE_PRESCRIPTION, surfaces=tuple(profiles), media=tuple(group.media),
                    edge_radius_mm=_s(group.edge), valid_band_nm=self.resolved.band, approximations=tuple(sorted(approximations)),
                    status=FactStatus.SPECIFIED,
                )
            except ValidationError as exc:
                message = _contract_message(exc)
                for index, surface in enumerate(group.surfaces, start=1):
                    message = message.replace(f"S{index} ", f"{surface.label} ").replace(f"S{index}:", f"{surface.label}:")
                code = E.SURFACES_INTERSECT if "intersect" in message else E.MODEL_INVALID
                self.problems.add(code, f"element {group.member_id} (surfaces {group.labels}): {message}", where)
                return
            refused = self.outline(group)
            if refused is None:
                break
            message, location, involved = refused
            if refusal is None:
                refusal = (message, location)
            # A surface with a smaller clear semi-diameter can fall back from its window's outline to its clear edge.
            # Keep the original finding if no such edge makes the geometry valid.
            derivable = {i for i in involved if i not in group.derived_edges
                         and group.surfaces[i].profile_semi_diameter_mm is None
                         and (group.surfaces[i].mechanical_semi_diameter_mm is None or group.surfaces[i].automatic_mechanical_edge)
                         and group.surfaces[i].clear_reach_mm < default_edges[i]}
            if not derivable:
                self.problems.add(E.EDGE_INVALID, *refusal)
                return
            group.derived_edges |= derivable
        # Interior minima can fall between outline samples even when both faces have the same clear
        # radius and the file states no mechanical outline. Check the actual solid after edge inference.
        if len(group.profiles) > 1 or any(s.profile_semi_diameter_mm is not None for s in group.surfaces):
            solid, gaps = element_issues(body_of(_Element(group.member_id, group.model)))
            for issue in solid:
                if issue.severity == ERROR and refusal is not None:
                    self.problems.add(E.EDGE_INVALID, *refusal)
                    return
                if issue.severity != ERROR and not (issue.code == "KNIFE_EDGE" and issue.local_position_mm):
                    continue
                index = next((i for i, p in enumerate(group.profiles) if p.surface_id == issue.surface_id), 0)
                location = group.surfaces[index].location
                if issue.code in {"SURFACES_INTERSECT", "KNIFE_EDGE"}:
                    # The run path also rejects extrapolated profiles crossing in the opposite clear aperture.
                    # Separate that finding from the thickness of a solid with its actual constant-sag lands.
                    gap = next(g for g in gaps if g["from_surface"] == issue.surface_id)
                    minimum = gap["min_thickness_mm"]
                    if issue.reason == "FINITE_BODY_INTERSECTION":
                        self.problems.add(E.SURFACES_INTERSECT, issue.message, location)
                        return
                    if minimum >= 0:
                        point = tuple(gap["min_at_mm"])
                        sections = gap.get("profile_comparison", {}).get("sections", ())
                        if sections:
                            section = min(sections, key=lambda s: s["min_thickness_mm"])
                            point = (section["min_at_radius_mm"], 0)
                        radius = _contact_radius(group, index, point) if minimum == 0 else None
                        if radius is None:
                            if issue.code == "SURFACES_INTERSECT":
                                self.warnings.append(ImportWarning(
                                    "PROFILE_EXTRAPOLATION",
                                    f"element {group.member_id}: the extended profiles cross in a clear aperture. "
                                    "The held profiles leave positive thickness. The default run rejects this crossing. "
                                    "Verify the flat land and choose an explicit rim model before tracing.", location))
                            continue
                        message = (f"the glass between surfaces {group.surfaces[index].label} and {group.surfaces[index + 1].label} "
                                   f"has no thickness at radius {radius.normalize():f} mm")
                        self.problems.add(E.EDGE_INVALID, message, location)
                    else:
                        self.problems.add(E.SURFACES_INTERSECT,
                                          f"element {group.member_id} (surfaces {group.labels}) has minimum thickness "
                                          f"{minimum:g} mm at {gap['min_at_mm']} mm", location)
                else:
                    self.problems.add(E.EDGE_INVALID, f"element {group.member_id} (surfaces {group.labels}): {issue.message}", location)
                return
        if group.derived_edges:
            labels = ", ".join(group.surfaces[i].label for i in sorted(group.derived_edges))
            group.edge_basis += (f"; surface{'s' if len(group.derived_edges) > 1 else ''} {labels} edged at "
                                 f"{'their' if len(group.derived_edges) > 1 else 'its'} clear semi-diameter")
        self.edge_facts(group)

    def edge_facts(self, group: _Group) -> None:
        """The element's edge thickness per glass and each surface's mechanical over clear semi-diameter: reported, warned
        about past the optical-solid check's limits, refused outside the ranges the prescription declares."""

        limits = self.rx.edge_limits
        model = group.model
        with localcontext(DECIMAL_CONTEXT):
            for index, medium in enumerate(group.media):
                if medium in (AIR, VACUUM):
                    continue  # edge thickness and its declared limits describe glass, not free space
                a, b = group.surfaces[index], group.surfaces[index + 1]
                if a.label in SPACE_ENDS or b.label in SPACE_ENDS:
                    continue  # (an object or image space: no glass that is edged)
                reach = model.gap_outline_mm(index)[0]  # type: ignore[union-attr]
                thickness = min(group.z[index + 1] + _held(group, index + 1, reach, along_y) - group.z[index] - _held(group, index, reach, along_y)  # type: ignore[operator]
                                for along_y in _directions(group))
                diameter = 2 * min(a.clear_semi_diameter_mm, b.clear_semi_diameter_mm)
                ratio = thickness / diameter
                fact = {"surfaces": [a.label, b.label], "medium": medium, "edge_thickness_mm": _fact(thickness),
                        "clear_diameter_mm": _s(diameter), "ratio_to_clear_diameter": _fact(ratio)}
                beyond_catalog = edge_ratio_above(float(ratio), EDGE_THICKNESS_RATIO_LIMIT)
                if not beyond_catalog and edge_ratio_above(float(ratio), self.edge_review_ratio):
                    fact["above_review_ratio"] = True  # a fact for review (stated only when it holds)
                group.edge_thickness.append(fact)
                what = f"element {group.member_id} (surfaces {group.labels}): the {medium} between surfaces {a.label} and {b.label}"
                if beyond_catalog:
                    self.warnings.append(ImportWarning(
                        "EDGE_THICKNESS_IMPLAUSIBLE", f"{what} is {_fact(thickness)} mm thick at its edge, "
                        f"{edge_ratio_text(float(ratio), EDGE_THICKNESS_RATIO_LIMIT)} of its clear diameter "
                        f"{_s(diameter)} mm (above {EDGE_THICKNESS_RATIO_LIMIT:.0%}). {EDGE_THICKNESS_REFERENCE} "
                        "Check the thicknesses and semi-diameters.", a.location))
                if limits is not None and limits.thickness_min_mm is not None and thickness < limits.thickness_min_mm:
                    self.problems.add(E.EDGE_INVALID, f"{what} is {_fact(thickness)} mm thick at its edge, below the declared "
                                      f"edge_thickness_min_mm {_s(limits.thickness_min_mm)}", a.location)
                if limits is not None and limits.thickness_max_mm is not None and thickness > limits.thickness_max_mm:
                    self.problems.add(E.EDGE_INVALID, f"{what} is {_fact(thickness)} mm thick at its edge, above the declared "
                                      f"edge_thickness_max_mm {_s(limits.thickness_max_mm)}", a.location)
            immersed = any(s.label in SPACE_ENDS for s in group.surfaces)  # (its outline is as wide as the space needs)
            for index, surface in enumerate(group.surfaces):
                if surface.label in SPACE_ENDS:
                    continue
                clear = surface.clear_semi_diameter_mm
                edge = model.surface_edge_mm(index)[0]  # type: ignore[union-attr]
                mechanical = surface.mechanical_semi_diameter_mm
                radius = mechanical if mechanical is not None else edge
                ratio = radius / clear
                group.mechanical_to_clear.append({"surface": surface.label, "clear_semi_diameter_mm": _s(clear),
                                                  "edge_radius_mm": _s(radius), "ratio": _fact(ratio)})
                what = (f"element {group.member_id}, surface {surface.label}: edged to {_s(radius)} mm with a clear "
                        f"semi-diameter of {_s(clear)} mm, a ratio of {_fact(ratio)}")
                if limits is not None and limits.ratio_min is not None and ratio < limits.ratio_min:
                    self.problems.add(E.EDGE_INVALID, f"{what}, below the declared mech_to_clear_ratio_min {_s(limits.ratio_min)}", surface.location)
                if limits is not None and limits.ratio_max is not None and ratio > limits.ratio_max:
                    self.problems.add(E.EDGE_INVALID, f"{what}, above the declared mech_to_clear_ratio_max {_s(limits.ratio_max)}", surface.location)
                reach = model.glass_outline_mm(index)[0]  # type: ignore[union-attr]
                if surface.profile_semi_diameter_mm is not None or surface.mechanical_location is not None:
                    where = surface.mechanical_location or surface.profile_location or surface.location
                    group.profiled_edges.append({
                        "surface": surface.label, "surface_id": group.profiles[index].surface_id,
                        "clear_semi_diameter_mm": _s(clear), "profile_semi_diameter_mm": _s(edge),
                        "mechanical_semi_diameter_mm": _s(mechanical) if mechanical is not None else None,
                        "model_outline_radius_mm": _s(reach), "location": where.as_dict(),
                    })
                    if mechanical is not None and mechanical != reach:
                        self.warnings.append(ImportWarning(
                            "MECHANICAL_RIM_NOT_MODELLED",
                            f"surface {surface.label} states a mechanical radius of {_s(mechanical)} mm. The native glass "
                            f"outline is {_s(reach)} mm, the largest bounding profile edge. The clear aperture and profile "
                            "are preserved but the outer flat land differs. Check mechanical clearance separately.", where))
                far = surface.clear_reach_mm  # (a section: its farthest point from the vertex)
                if not immersed and float(reach / far) > EDGE_TO_CLEAR_RATIO_LIMIT and float(reach - far) > EDGE_MARGIN_MIN_MM:
                    span = (f"the farthest point of its clear aperture, {_s(far)} mm from the vertex" if surface.is_section
                            else f"its clear semi-diameter {_s(clear)} mm")
                    self.warnings.append(ImportWarning(
                        "EDGE_FAR_BEYOND_CLEAR_APERTURE", f"element {group.member_id}, surface {surface.label}: its glass reaches {_s(reach)} mm "
                        f"from the axis, {reach / far:.2f} times {span} (above {EDGE_TO_CLEAR_RATIO_LIMIT:g} "
                        "times); give the surface its own mech_semi_diameter", surface.location))

    def outline(self, group: _Group) -> tuple[str, SourceLocation, tuple[int, ...]] | None:
        """Check profile reach, positive glass thickness over each glass outline and clearance where vacuum windows face
        one another. Return the first finding with its location and the (0-based) surfaces it concerns."""

        model = group.model
        directions = _directions(group)
        with localcontext(DECIMAL_CONTEXT):
            for index, (surface, profile) in enumerate(zip(group.surfaces, group.profiles)):
                edge = model.surface_edge_mm(index)[0]  # type: ignore[union-attr]
                if any(_sag(profile, edge, along) is None for along in directions):
                    if surface.profile_semi_diameter_mm is not None:
                        reach = f"its profile edge {_s(edge)} mm"
                    elif surface.mechanical_semi_diameter_mm is not None:
                        reach = f"its mechanical semi-diameter {_s(edge)} mm"
                    elif index in group.derived_edges:
                        reach = f"its clear semi-diameter {_s(edge)} mm"
                    elif VACUUM in group.media:
                        reach = f"its window's outline radius {_s(edge)} mm"
                    else:
                        reach = f"element {group.member_id}'s outline radius {_s(edge)} mm ({group.edge_basis})"
                    return (f"the surface's profile (radius {_s(surface.radius_mm) if surface.radius_mm is not None else 'inf'} "
                            f"mm) does not reach {reach}; give smaller semi-diameters", surface.location, (index,))
            for index, ((a, za), (b, zb)) in enumerate(zip(zip(group.surfaces, group.z), zip(group.surfaces[1:], group.z[1:]))):
                reach = model.gap_outline_mm(index)[0]  # type: ignore[union-attr]
                for rho in _samples(reach):
                    for along in directions:
                        gap = zb + _held(group, index + 1, rho, along) - za - _held(group, index, rho, along)  # type: ignore[operator]
                        if gap <= 0:
                            if group.media[index] == VACUUM:
                                message = (f"the windows facing across the vacuum gap between surfaces {a.label} and {b.label} "
                                           f"overlap at radius {rho.normalize():f} mm (their outlines overlap to {_s(reach)} mm); "
                                           "increase the vacuum spacing or reduce the mech_semi_diameter")
                            else:
                                message = (f"the glass between surfaces {a.label} and {b.label} has no thickness at "
                                           f"radius {rho.normalize():f} mm (the glass outline radius is {_s(reach)} mm, "
                                           f"{group.edge_basis}); check the radii and thickness, or give a smaller mech_semi_diameter")
                            return message, b.location, (index, index + 1)
        return None

    # --- between members

    def facing(self, front: _Group, back: _Group) -> None:
        """Consecutive lens elements across an air space: no contact inside the common clear aperture (the contract's
        check) and no overlap of the bodies out to the smaller outline."""

        a, b = front.surfaces[-1], back.surfaces[0]
        pa, pb = front.profiles[-1], back.profiles[0]
        za, zb = front.z[-1], back.z[0]
        last = len(front.surfaces) - 1
        try:
            SurfaceSequenceModelV1(
                fidelity=ModelFidelity.SURFACE_PRESCRIPTION,
                surfaces=(pa.model_copy(update={"surface_id": "S1", "vertex_z_mm": "0", "coating_id": None,
                                                "substrate_free": None, "edge_radius_mm": None}),
                          pb.model_copy(update={"surface_id": "S2", "vertex_z_mm": _s(EXACT.subtract(zb, za)), "coating_id": None,
                                                "substrate_free": None, "edge_radius_mm": None})),
                media=(AIR,), edge_radius_mm=_s(max(a.clear_reach_mm, b.clear_reach_mm)),
                valid_band_nm=self.resolved.band, approximations=BASE_APPROXIMATIONS,
                status=FactStatus.SPECIFIED,
            )
        except ValidationError as exc:
            message = _contract_message(exc).replace("S1 ", f"{a.label} ").replace("S2 ", f"{b.label} ")
            if "intersect" in message:  # the pair is only a contact probe (e.g. two elements may have different cylinder axes)
                self.warnings.append(ImportWarning(
                    "ELEMENTS_INTERSECT", f"elements {front.member_id} and {back.member_id}: {message} (read out to the larger of "
                    "their clear semi-diameters, so the outline, not the light path, crosses); each element keeps its own solid",
                    b.location))
                return
        reach_a = front.model.glass_outline_mm(last)[0]  # type: ignore[union-attr]
        reach_b = back.model.glass_outline_mm(0)[0]  # type: ignore[union-attr]
        with localcontext(DECIMAL_CONTEXT):
            for rho in _samples(min(reach_a, reach_b)):
                for along_y in _directions(front, back):
                    gap = zb + _held(back, 0, rho, along_y) - za - _held(front, last, rho, along_y)  # type: ignore[operator]
                    if gap <= 0:
                        self.warnings.append(ImportWarning(
                            "ELEMENTS_OVERLAP", f"elements {front.member_id} (surface {a.label}) and {back.member_id} "
                            f"(surface {b.label}) overlap at radius {rho.normalize():f} mm (their outlines there are "
                            f"{_s(reach_a)} and {_s(reach_b)} mm): the two glass bodies meet outside their clear apertures. "
                            "The layout is imported as the file states it; increase the air space or reduce the "
                            "mech_semi_diameter before cutting", b.location))
                        return

    def clearance(self, stop: _Group, neighbour: _Group, after: bool, reach: Decimal) -> Decimal | None:
        """The largest sampled radius (up to ``reach``) at which ``neighbour`` stays clear of the stop's plane; ``None``
        when it does at every radius."""

        surface_index = 0 if after else len(neighbour.surfaces) - 1
        z = neighbour.z[surface_index]
        plane = stop.z[0]
        limit = min(reach, neighbour.model.glass_outline_mm(surface_index)[0])  # type: ignore[union-attr]
        opening = stop.surfaces[0].clear_semi_diameter_mm
        if limit < opening:
            return None
        # Glass may protrude through the hole. Only the annulus from the opening to the plate's
        # edge has material which can overlap the neighbouring optic. Include the inner rim itself.
        previous = Decimal(0)
        with localcontext(DECIMAL_CONTEXT):
            for rho in (opening + offset for offset in _samples(limit - opening)):
                for along_y in _directions(neighbour):
                    sag = _held(neighbour, surface_index, rho, along_y)
                    surface_z = z + sag  # type: ignore[operator]
                    if (after and surface_z <= plane) or (not after and surface_z >= plane):
                        return previous
                previous = rho
        return None

    def stop(self, group: _Group, groups: list[_Group], index: int, unit_edge: Decimal) -> None:
        surface = group.surfaces[0]
        opening = surface.clear_semi_diameter_mm
        mechanical = surface.mechanical_semi_diameter_mm
        if surface.automatic_mechanical_edge and mechanical == opening:
            # A computed outline equal to the opening describes no plate material. Derive the
            # mounting extent from the surrounding assembly as for a stop without a stated edge.
            mechanical = None
        if mechanical is not None and mechanical < opening:
            self.problems.add(E.EDGE_INVALID, f"mech_semi_diameter {_s(mechanical)} mm is smaller than the stop opening {_s(opening)} mm",
                              surface.location.at("mech_semi_diameter"))
            return
        if not surface.is_plane:
            self.problems.add(E.UNSUPPORTED_FEATURE, "an aperture stop with air on both sides is a plane; leave its radius blank",
                              surface.location.at("radius"))
            return
        if surface.is_section or mechanical is None and any(g.is_section for g in groups):
            self.section_stop(group)  # (beside sections of mirrors an invented wide plate would stand in another leg)
            return
        reach = mechanical if mechanical is not None else max(unit_edge, opening)
        edge = reach
        beside = lambda k: 0 <= k < len(groups) and groups[k].kind != "STOP" and groups[k].box is None \
            and groups[k].frame is group.frame  # noqa: E731
        neighbours = [(groups[index - 1], group.axis_sign < 0)] if beside(index - 1) else []
        neighbours += [(groups[index + 1], group.axis_sign > 0)] if beside(index + 1) else []
        for neighbour, after in neighbours:
            clear = self.clearance(group, neighbour, after, reach)
            if clear is None:
                continue
            if clear < opening:
                # The neighbour reaches inside the opening: no plate of any size clears it while still being a plate
                # (its rim would have to be inside the element). A plate the file states is a fact the import keeps and
                # reports; one the import would have to invent is not, so that stays a refusal.
                where = "inside the stop opening"
                if mechanical is None:
                    self.problems.add(E.BODIES_INTERSECT, f"element {neighbour.member_id} reaches the plane of aperture stop "
                                      f"{surface.label} {where}; move the stop or give a smaller mech_semi_diameter", surface.location)
                    return
                self.warnings.append(ImportWarning(
                    "STOP_CLEARANCE", f"element {neighbour.member_id} reaches the plane of aperture stop {surface.label} {where}: the "
                    "plate the file states overlaps the element. The layout is imported as written; move the stop or give a "
                    "smaller mech_semi_diameter", surface.location))
                continue
            if mechanical is not None and clear < reach:
                self.warnings.append(ImportWarning(
                    "STOP_CLEARANCE", f"element {neighbour.member_id} reaches into the plate radius {_s(reach)} mm of aperture stop "
                    f"{surface.label}: the plate the file states overlaps the element. The layout is imported as written; move the "
                    "stop or give a smaller mech_semi_diameter", surface.location))
                continue
            edge = min(edge, max(opening, clear.quantize(PLATE_QUANTUM, rounding=ROUND_FLOOR)))
        group.edge = edge
        if mechanical is not None:
            group.edge_basis = "its mechanical semi-diameter"
        else:
            group.edge_basis = "derived: the unit's largest outline radius, reduced to clear the neighbouring elements"
            self.assumptions.append(f"Aperture stop {surface.label}: plate radius {_s(edge)} mm ({group.edge_basis}); give "
                                    "mech_semi_diameter on the stop row to set it.")
        if edge == opening:
            # The file states no plate: the stop row's semi-diameter is its opening. A rim is not optical data, so the
            # import sizes one and says so -- a stop with a rim of its own opening blocks no light at all.
            sized = (opening * (1 + _STOP_RIM_FRACTION)).quantize(PLATE_QUANTUM, rounding=ROUND_CEILING)
            self.warnings.append(ImportWarning(
                "STOP_PLATE_SIZED", f"aperture stop {surface.label}: the file states no plate around its {_s(opening)} mm opening; "
                f"the import sizes one at {_s(sized)} mm ({_STOP_RIM_FRACTION:.0%} rim). Give a mech_semi_diameter on the stop row "
                "to set the opaque rim", surface.location))
            edge = sized
            group.edge_basis = "derived: a rim sized around the stated opening (the file gives no plate)"
        try:
            group.model = ApertureStopModelV1(opening_radius_mm=_s(opening), edge_radius_mm=_s(edge), status=FactStatus.SPECIFIED)
        except ValidationError as exc:
            self.problems.add(E.MODEL_INVALID, f"aperture stop {surface.label}: {_contract_message(exc)}", surface.location)

    def section_stop(self, group: _Group) -> None:
        """An aperture among sections of mirrors, rectangular or beside its vertex: a plate about the opening's own centre with a rim
        like that of any stop whose plate the file does not state. A wide plate would stand in the way of the other legs."""

        surface = group.surfaces[0]
        half = surface.clear_half_widths_mm or (surface.clear_semi_diameter_mm,) * 2
        outer = tuple((w * (1 + _STOP_RIM_FRACTION)).quantize(PLATE_QUANTUM, rounding=ROUND_CEILING) for w in half)
        x, y = surface.aperture_center_mm or (Decimal(0), Decimal(0))
        group.edge = (((abs(x) + outer[0]) ** 2 + (abs(y) + outer[1]) ** 2).sqrt()).quantize(ENVELOPE_QUANTUM, rounding=ROUND_CEILING)
        group.edge_basis = "the farthest corner of its plate's bounding rectangle from the vertex"
        self.warnings.append(ImportWarning(
            "STOP_PLATE_SIZED", f"aperture {surface.label}: the import sizes a plate around its opening with a "
            f"{_STOP_RIM_FRACTION:.0%} rim; light beyond the plate passes by", surface.location))
        if surface.clear_half_widths_mm:
            group.model = ApertureStopModelV1(opening_half_widths_mm=(_s(half[0]), _s(half[1])), edge_half_widths_mm=(_s(outer[0]), _s(outer[1])),
                                              status=FactStatus.SPECIFIED)
        else:
            group.model = ApertureStopModelV1(opening_radius_mm=_s(half[0]), edge_radius_mm=_s(outer[0]), status=FactStatus.SPECIFIED)

    # --- the unit

    def check_folded_path(self, groups: list[_Group], image_vertex_z: Decimal) -> None:
        """A native scene encounters each body wherever the ray travels, including an unlisted return pass."""
        mirrors = [g for g in groups if g.kind == "MIRROR"]
        if not mirrors:
            return
        if len(mirrors) > 2:
            self.problems.add(E.UNSUPPORTED_FEATURE, "three or more reflections require explicit multi-pass encounter mapping",
                              mirrors[2].surfaces[0].location)
            return
        infinity = Decimal("Infinity")
        obj = self.rx.object
        start = -obj.distance_mm if obj and obj.distance_mm is not None else -infinity
        final_gap = self.rx.surfaces[-1].thickness_mm
        end = image_vertex_z + final_gap if final_gap is not None else (-infinity if len(mirrors) % 2 else infinity)
        primary = mirrors[0]
        if len(mirrors) == 2 and end >= primary.z[0] and not primary.surfaces[0].hole_radius_mm:
            self.problems.add(E.UNSUPPORTED_FEATURE, "the outgoing leg reaches the solid primary mirror. A coaxial beam "
                              "returning through the primary requires a declared central opening.", primary.surfaces[0].location)
            return
        vertices = [start, *(g.z[0] if g.wedge_rear is None else g.wedge_rear.z_mm for g in mirrors), end]
        leg = 0
        for group in groups:
            if group.kind == "MIRROR":
                leg += 1
                continue
            lo, hi = min(group.z), max(group.z)
            for i, (a, b) in enumerate(zip(vertices, vertices[1:])):
                if i != leg and lo <= max(a, b) and hi >= min(a, b):
                    self.problems.add(E.UNSUPPORTED_FEATURE, f"surface {group.surfaces[0].label} also lies on propagation leg {i + 1}. "
                                      "This folded prescription needs an explicit multi-pass encounter model.", group.surfaces[0].location)
                    return

    def z_range(self, group: _Group) -> list[Decimal]:
        """Heights along its frame's Z axis that bound a member's body."""

        if group.kind == "STOP":
            return [group.z[0]]
        if group.box is not None:
            middle, half = Decimal(group.box.center_mm[2]), Decimal(group.box.half_extents_mm[2])
            return [group.z[0] + group.axis_sign * (middle + side * half) for side in (-1, 1)]
        heights: list[Decimal] = []
        for index, z in enumerate(group.z):
            profile = group.profiles[index]
            if profile.sag is None or radial_quadratic(profile.sag) is not None:
                # The continuation out to the body's outline is flat at the individual rim.
                edge = group.model.surface_edge_mm(index)[0]  # type: ignore[union-attr]
                heights.extend(z + group.axis_sign * h for h in radial_sag_range(profile, edge))
                continue
            # Two-variable freeforms still use the directional search.
            for rho in _samples(group.edge):
                for along_y in _directions(group):
                    heights.append(z + _held(group, index, rho, along_y))  # type: ignore[operator]
        return heights

    def envelope(self, groups: list[_Group]) -> CylinderGeometryV1:
        radius = max(g.edge for g in groups)
        z_values: list[Decimal] = []
        with localcontext(DECIMAL_CONTEXT):
            for group in groups:
                heights = self.z_range(group)
                if group.frame.is_unit:
                    z_values.extend(heights)
                    continue
                # A tilted or decentred member: the cylinder about the unit's axis that holds the member's own.
                edge, axis = float(group.edge), group.frame.axis
                lean = math.hypot(axis[0], axis[1])
                for height in (min(heights), max(heights)):
                    x, y, z = group.frame.point(0.0, 0.0, height)
                    radius = max(radius, Decimal(math.hypot(x, y) + edge).quantize(ENVELOPE_QUANTUM, rounding=ROUND_CEILING))
                    z_values += [Decimal(z - edge * lean), Decimal(z + edge * lean)]
            low = min(z_values).quantize(ENVELOPE_QUANTUM, rounding=ROUND_FLOOR)
            high = max(z_values).quantize(ENVELOPE_QUANTUM, rounding=ROUND_CEILING)
            if high == low:
                # A lone planar mirror or aperture has zero axial extent. Its display envelope needs a finite span.
                low -= ENVELOPE_QUANTUM
                high += ENVELOPE_QUANTUM
        return CylinderGeometryV1(diameter_mm=_s(radius * 2), z_min_mm=_s(low), z_max_mm=_s(high), status=FactStatus.DERIVED)

    def display_name(self, text: str, suffix: str = "") -> str:
        """``text`` + ``suffix`` within the contract's length; ``text`` is shortened so ``suffix`` is always kept."""

        room = NAME_MAX - len(suffix)
        return (text if len(text) <= room else text[: room - 3] + "...") + suffix

    def lower(self) -> LoweredUnit | None:
        if self.problems:
            return None
        self.cemented()
        at, image = places(self.rx)
        groups = self.groups(at)
        obj = self.rx.object
        if groups and obj and obj.distance_mm is not None and obj.distance_mm > 0 and self.rx.source_format in {".seq", ".len", ".zmx"}:
            if groups[0].frame.is_unit and groups[0].z[0] < -obj.distance_mm:
                self.problems.add(E.SURFACE_ORDER_INVALID, "the first physical optic lies behind the stated real object. "
                                  "Check the signed spacings of the intervening reference planes.", groups[0].surfaces[0].location)
        if not self.rx.leaves_axis:  # (off the axis the light passes beside earlier elements; ``project.py`` follows it instead)
            self.check_folded_path(groups, at[-1].z_mm)
        lone = next((g for g in groups if g.kind in {"MIRROR", "SHEET"}), None)
        if lone is not None and self.resolved.band is None:
            self.problems.add(E.FIELD_MISSING, "no glass and no coating gives this design a wavelength band: state one (in a CSV table "
                              "wavelength_min_nm and wavelength_max_nm, or the wavelength_band_nm option)", lone.surfaces[0].location)
        if self.problems:
            return None
        for group in groups:
            if group.kind != "STOP":
                self.element(group)
        if self.problems:
            return None
        lenses = [g for g in groups if g.kind != "STOP"]
        for frame in {id(g.frame): g.frame for g in lenses}.values():
            run = sorted((g for g in lenses if g.frame is frame), key=lambda g: g.z[0])
            for front, back in zip(run, run[1:]):
                if front.box is None and back.box is None:  # axial profile checks apply to surface sequences
                    self.facing(front, back)
        if self.problems:
            return None
        unit_edge = max((g.edge for g in lenses), default=Decimal(0))
        for index, group in enumerate(groups):
            if group.kind == "STOP":
                self.stop(group, groups, index, unit_edge)
        if self.problems:
            return None
        title = self.rx.name or "Imported prescription"
        models: list[ProjectOpticalModelV1] = []
        members: list[CompoundMemberV1] = []
        report: list[dict] = []
        for group in groups:
            model_id = f"{self.model_id}-{group.member_id}"
            rows = group.rows
            row_text = ""
            if rows:
                row_text = f"row {rows[0]}, " if len(rows) == 1 else f"rows {rows[0]}-{rows[-1]}, "
            what = "aperture stop" if group.kind == "STOP" else "mirror" if group.kind == "MIRROR" else ("vacuum cell" if VACUUM in group.media else
                                                                 "cemented element" if len(group.surfaces) > 2 else "element")
            if group.kind == "SHEET":
                what = "transmitting sheet"
            try:
                models.append(ProjectOpticalModelV1(
                    model_id=model_id, display_name=self.display_name(f"{title}: {what} {group.member_id}, surface{'s' if len(group.surfaces) > 1 else ''} "
                                                                      f"{group.labels} ({row_text}{self.rx.source_format})"),
                    model=group.model, design_geometry=group.box))
            except ValidationError as exc:
                self.problems.add(E.MODEL_INVALID, f"{what} {group.member_id} (surfaces {group.labels}): {_contract_message(exc)}",
                                  group.surfaces[0].location)
                continue
            members.append(CompoundMemberV1(member_id=group.member_id, model_id=model_id,
                                            pose=group.pose))
            entry = {"member_id": group.member_id, "model_id": model_id, "model_kind": "APERTURE_STOP" if group.kind == "STOP" else "SURFACE_SET" if group.box is not None else "SURFACE_SEQUENCE",
                     "surfaces": [s.label for s in group.surfaces], "rows": rows, "z_mm": _s(group.z[0]),
                     "edge_radius_mm": _s(group.edge), "edge_basis": group.edge_basis}
            if group.wedge_rear is not None:
                entry["media"] = list(group.media)
                if group.return_label:
                    entry["return_surface"] = group.return_label
            if not group.frame.is_unit:  # (``z_mm`` is then measured in the frame of the coordinate break named here)
                entry["frame"] = {"coordinate_break": group.frame.source.label, "vertex_mm": list(group.pose.position_mm),  # type: ignore[union-attr]
                                  "axis": list(group.frame.axis)}
            if group.is_section:
                own = group.surfaces[0]
                entry["clear_aperture"] = {  # in the source surface's own X and Y
                    "center_mm": [_s(c) for c in own.aperture_center_mm or (Decimal(0), Decimal(0))],
                    **({"half_widths_mm": [_s(w) for w in own.clear_half_widths_mm]} if own.clear_half_widths_mm
                       else {"radius_mm": _s(own.clear_semi_diameter_mm)})}
            if group.profiled_edges:
                entry["profiled_edges"] = group.profiled_edges
            if group.kind == "SHEET":
                entry["substrate"] = False
            if group.kind == "LENS":
                entry["media"] = list(group.media)
                if any(p.has_own_edge for p in group.profiles):  # surface edges differ from the sequence outline
                    entry["surface_edge_radii_mm"] = [_s(group.model.surface_edge_mm(i)[0]) for i in range(len(group.profiles))]  # type: ignore[union-attr]
                if group.derived_edges:  # surfaces without mechanical data edged at their clear semi-diameter
                    entry["derived_edges"] = [{"surface": group.surfaces[i].label, "edge_radius_mm": _s(group.surfaces[i].clear_reach_mm),
                                               "basis": EDGE_BASIS_CLEAR_SEMI_DIAMETER} for i in sorted(group.derived_edges)]
                entry["edge_thickness"] = group.edge_thickness
                entry["mechanical_to_clear"] = group.mechanical_to_clear
            report.append(entry)
        if self.problems:
            return None
        envelope = self.envelope(groups)
        reflected_output = sum(surface.is_mirror for surface in self.rx.surfaces) % 2 == 1
        output_axis = ("0", "0", "-1") if reflected_output else AXIS
        output_point = ("0", "0", envelope.z_min_mm if reflected_output else envelope.z_max_mm)
        if self.rx.has_breaks:
            # The last vertex and the axis of the frame the rows end in, along the light.
            end = image.frame if image is not None else at[-1].frame
            sign = -1.0 if reflected_output else 1.0
            output_point = tuple(_float(c) for c in at[-1].vertex_mm)  # type: ignore[assignment]
            output_axis = tuple(_float(sign * c) for c in end.axis)  # type: ignore[assignment]
        ports = (
            FramePortV1(port_id="IN", role="INPUT", point_mm=("0", "0", envelope.z_min_mm), direction=AXIS, status=FactStatus.DERIVED),
            FramePortV1(port_id="OUT", role="OUTPUT", point_mm=output_point, direction=output_axis, status=FactStatus.DERIVED),
        )
        try:
            compound = ProjectOpticalModelV1(
                model_id=self.model_id,
                display_name=self.display_name(title, f" ({self.rx.source_format}, source SHA-256 {self.rx.source_sha256})"),
                model=CompoundModelV1(members=tuple(members), envelope=envelope, ports=ports))
        except ValidationError as exc:
            self.problems.add(E.MODEL_INVALID, f"the imported unit: {_contract_message(exc)}")
            return None
        image_z = None
        last = next(s for s in reversed(self.rx.surfaces) if s.label not in SPACE_ENDS)
        stated = EXACT.subtract(image.z_mm, at[self.rx.surfaces.index(last)].z_mm) if image is not None else Decimal(0)
        if self.rx.image is not None and image is not None and not self.rx.has_breaks:
            image_z = image.z_mm
            if stated != 0 and (stated < 0) != reflected_output:
                self.warnings.append(ImportWarning(
                    "IMAGE_BEFORE_LAST_SURFACE", f"the final spacing {_s(stated)} mm places a virtual image at z = "
                    f"{_s(image_z)} mm along the backward extension of the outgoing ray",
                    last.location.at("thickness")))
        counts = {"surfaces": sum(s.label not in SPACE_ENDS for s in self.rx.surfaces), "elements": len(lenses),
                  "cemented_elements": sum(1 for g in lenses if any(a not in (AIR, VACUUM) and b not in (AIR, VACUUM)
                                                                for a, b in zip(g.media, g.media[1:]))),
                  "aperture_stops": sum(1 for g in groups if g.kind == "STOP"), "dummy_surfaces": self.dummies, "members": len(groups)}
        mirror_count = sum(g.kind == "MIRROR" for g in lenses)
        if mirror_count:
            counts["mirrors"] = mirror_count
        return LoweredUnit(models=(compound, *models), compound_id=self.model_id, members=tuple(report),
                           assumptions=tuple(self.assumptions), warnings=tuple(self.warnings), image_plane_z_mm=image_z, counts=counts,
                           image=image if self.rx.image is not None else None)


def lower_prescription(prescription: Prescription, resolved: ResolvedMaterials, model_id: str, problems: ProblemList,
                       edge_review_ratio: float = EDGE_THICKNESS_REVIEW_RATIO) -> LoweredUnit | None:
    """The COMPOUND unit and its member models (module docstring); problems are added to ``problems`` (``None`` then).
    ``edge_review_ratio``: an element's edge thickness over its clear diameter above which its fact row says
    ``above_review_ratio``."""

    return _Lowering(prescription, resolved, model_id, problems, edge_review_ratio).lower()


__all__ = ["LoweredUnit", "lower_prescription"]
