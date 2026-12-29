"""Reverse lowering: a Project as one ordered sequential surface table (``opensci.surface_table`` version 1).

``extract_surface_table(project, *, configuration_id=None)`` reads a Project's optics, field sources, system aperture,
spectrum, image plane and environment back into the format-neutral ``SurfaceTable`` that every prescription writer
takes. It returns the table (``None`` when a feature cannot be placed in one sequence) and the report entries
(``export_report``): each Project feature the table cannot hold is a ``REFUSED`` entry naming its component, surface or
field; nothing is skipped silently.

The JSON table also supports placed and reflecting surfaces (see placed.py).

Coaxial subset (version 1): one configuration (``configuration_id`` selects one of a Project's configurations); every
optic a component with a declared ``SURFACE_SEQUENCE`` model (transmitting surfaces, glass or Project air between
elements) or ``APERTURE_STOP`` model, on the Project's Z axis (position ``x = y = 0``, identity rotation); spherical,
conic and even aspheric profiles (the ``r^2`` term written as a rotationally symmetric XY polynomial is read back as
that term), each with an optional rotationally symmetric diffractive phase; circular clear apertures and edges.

Sequential order is proved, never assumed from a sort:

* elements (``SURFACE_SEQUENCE``) are ordered by their first vertex, and each must end on the axis no later than the
  next one begins (else ``ORDER_UNPROVEN`` naming both);
* an aperture plate is placed by where its plate meets the light, not by its vertex: at its opening radius it lies
  after every element whose rear surface (held flat beyond its edge) it follows and before every element whose front
  surface it precedes. A plate that crosses an element there, or whose before/after sets are not a split of the
  ordered elements, is ``ORDER_UNPROVEN``. This keeps a stop a sequential file places with a negative spacing (inside the
  sag of the next element) in its place.

Values are exact decimals. A component position is the shortest decimal of its binary64 pose (the decimal an import
wrote); thicknesses are exact differences of vertex positions. Field angles are recovered from the source rotation and
written as the shortest decimal whose import rebuilds that rotation exactly (else ``FIELD_ANGLE_ROUNDED``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from decimal import Context, Decimal, ROUND_HALF_EVEN, localcontext
from itertools import groupby
from typing import Any

from pydantic import ValidationError

from .._vendor.shared_contracts.common.decimal_string import decimal_to_string
from .._vendor.shared_contracts.design_catalog import AIR, VACUUM
from .._vendor.shared_contracts.design_catalog.enums import SimulationApproximation
from .._vendor.shared_contracts.design_catalog.material_physics import STANDARD_PRESSURE_PA, STANDARD_TEMPERATURE_C
from .._vendor.shared_contracts.optical_design import ProjectDocumentV2
from ..composition.rotation import normalize_quaternion
from ..project_document import parse_project_document
from ..units import NM_TO_MM
from .export_report import DEGRADED, EXACT, REFUSED, ExportCode as C, ExportEntry
from .ir import air_to_vacuum_nm
from .profile_bounds import radial_quadratic, radial_sag_range

SCHEMA = "opensci.surface_table"
SCHEMA_VERSION = 1
#: The standard air lines of the catalogue n_d / V_d (nm in air at 20 C and 101325 Pa).
D_LINE_AIR_NM = Decimal("587.5618")
F_LINE_AIR_NM = Decimal("486.1327")
C_LINE_AIR_NM = Decimal("656.2725")
#: Reported n_d and V_d are rounded to this step.
ND_QUANTUM = Decimal("1E-10")
VD_QUANTUM = Decimal("1E-8")
#: A located stop's entrance pupil agrees with the Project's within this tolerance (mm, relative and absolute).
PUPIL_MATCH_TOLERANCE = 1e-9
#: Normalized entrance-pupil rim points traced through the optics, and the radial steps that locate where clipping starts.
PUPIL_RIM = ((0.0, 1.0), (1.0, 0.0), (0.0, -1.0), (-1.0, 0.0))
PUPIL_STEPS = 100
#: A field probe agrees with the aim the file implies (the chief ray through the entrance pupil centre) within this
#: tolerance: slopes (finite object) and launch positions in mm (object at infinity), relative and absolute.
AIM_TOLERANCE = 1e-9
#: The most significant digits tried for a recovered field angle (binary64 holds 17).
MAX_ANGLE_DIGITS = 17
#: Small binary64 neighbourhood for the inverse rotation. Only an exact forward reconstruction is accepted.
ANGLE_NEIGHBOURS = 4
_EXACT = Context(prec=200, rounding=ROUND_HALF_EVEN)

# Fields of the native models the table states; any other field that is set is refused by name.
_SURFACE_FIELDS = {"surface_id", "vertex_z_mm", "radius_mm", "conic", "aspheric_coefficients", "odd_aspheric_coefficients", "clear_radius_mm", "edge_radius_mm",
                   "coating_id", "traced", "status", "sag", "diffractive"}
_SEQUENCE_FIELDS = {"model_kind", "model_version", "fidelity", "surfaces", "media", "edge_radius_mm", "valid_band_nm",
                    "approximations", "status"}
_STOP_FIELDS = {"model_kind", "model_version", "opening_radius_mm", "edge_radius_mm", "plane_z_mm", "status"}
#: Material data a glass table does not hold beside the index (written by name, the target's catalogue may hold them).
_MATERIAL_LOSS_FIELDS = ("absorption_coefficient_per_mm", "scattering_coefficient_per_mm", "anisotropy_g", "bulk_loss", "thermo_optic")
_MATERIAL_FIELDS_REFUSED = {"gradient": C.GRIN_UNSUPPORTED, "axial_gradient": C.GRIN_UNSUPPORTED,
                            "birefringence": C.MATERIAL_UNREPRESENTABLE}


def _d(value: Any) -> Decimal:
    """The exact decimal of a contract value: a decimal string as written, a binary64 as its shortest decimal."""

    if isinstance(value, Decimal):
        return value
    if isinstance(value, float):
        return Decimal(repr(value)) + 0  # (+0: -0.0 is 0)
    return Decimal(str(value))


def _s(value: Decimal | None) -> str | None:
    return None if value is None else decimal_to_string(value)


@dataclass(frozen=True)
class TableMaterial:
    """A medium the table uses: the Project material, its catalog provenance and its catalogue n_d / V_d (relative to
    air at 20 C and 101325 Pa on the d, F and C air lines; ``None`` where the material's band does not hold them)."""

    material_id: str
    display_name: str
    dispersion_kind: str
    catalog_material_id: str | None = None
    catalog_version: str | None = None
    source_edition: str | None = None
    nd: Decimal | None = None
    vd: Decimal | None = None
    #: the Project material's data beyond its index (bulk absorption, scattering, spectral loss, thermo-optic data)
    loss_fields: tuple[str, ...] = ()
    #: the Project material as declared (``ProjectModelMaterialV1`` payload): the table states it in full
    definition: dict[str, Any] = field(default_factory=dict)
    #: the index was computed at the F and C lines and is the same at both (no ``V_d``); ``False`` where the band does not
    #: hold them
    dispersionless: bool = False
    #: Named AGF constants at the TD reference temperature. The table's design values stay at 20 C.
    agf_constants: tuple[Decimal, Decimal] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {"material_id": self.material_id, "display_name": self.display_name, "dispersion_kind": self.dispersion_kind,
                "catalog": None if self.catalog_material_id is None else {
                    "material_id": self.catalog_material_id, "catalog_version": self.catalog_version,
                    "source_edition": self.source_edition},
                "nd": _s(self.nd), "vd": _s(self.vd), "loss_fields": list(self.loss_fields), "definition": self.definition}


@dataclass(frozen=True)
class TablePhase:
    """A surface's diffractive phase (``DiffractivePhaseV1``) as the table states it: the radians multiplying ``(r / R)^2``,
    ``(r / R)^4`` ... without trailing zeros, the traced order, and what the Project says of the light in that order.

    ``relief_*`` is the relief (its blaze wavelength or its depth, and its steps); ``relief_blaze_order`` is set only where the
    relief is blazed for something else than the traced order, which no text format states."""

    normalization_radius_mm: Decimal
    coefficients_rad: tuple[Decimal, ...]
    order: int
    relief_design_nm: Decimal | None = None
    relief_depth_um: Decimal | None = None
    relief_levels: int | None = None
    relief_blaze_order: int | None = None
    ideal_efficiency: bool = False

    @property
    def states_relief(self) -> bool:
        return self.relief_design_nm is not None or self.relief_depth_um is not None

    @property
    def efficiency_text(self) -> str | None:
        """What the Project says of the light in the traced order, in words (``None``: nothing)."""

        if self.ideal_efficiency:
            return "ideal_efficiency (all transmitted light in the order)"
        if not self.states_relief:
            return None
        depth = f"{_s(self.relief_depth_um)} um deep" if self.relief_depth_um is not None else f"blazed for {_s(self.relief_design_nm)} nm"
        order = "" if self.relief_blaze_order is None else f" in order {self.relief_blaze_order}"
        return f"a relief {depth}{order}{'' if self.relief_levels is None else f' of {self.relief_levels} levels'}"

    def as_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"normalization_radius_mm": _s(self.normalization_radius_mm),
                                "coefficients_rad": [_s(a) for a in self.coefficients_rad], "order": self.order}
        if self.states_relief:
            relief = {"depth_um": _s(self.relief_depth_um), "design_wavelength_nm": _s(self.relief_design_nm),
                      "blaze_order": self.relief_blaze_order, "levels": self.relief_levels}
            data["relief"] = {key: value for key, value in relief.items() if value is not None}
        if self.ideal_efficiency:
            data["ideal_efficiency"] = True
        return data


def _phase(phase) -> TablePhase | None:
    """The table's form of a surface's ``DiffractivePhaseV1``."""

    if phase is None:
        return None
    terms = [Decimal(a) for a in phase.coefficients_rad]
    while len(terms) > 1 and not terms[-1]:
        terms.pop()
    relief = phase.relief
    if relief is None:
        return TablePhase(Decimal(phase.normalization_radius_mm), tuple(terms), phase.order, ideal_efficiency=bool(phase.ideal_efficiency))
    # A relief is blazed for the traced order unless it says otherwise (order 0: for order 1). Of a stated depth only the sign counts.
    blaze, usual = relief.blaze_order, phase.order or 1
    if blaze is not None and (blaze == usual or relief.depth_um is not None and (blaze > 0) == (usual > 0)):
        blaze = None
    return TablePhase(Decimal(phase.normalization_radius_mm), tuple(terms), phase.order,
                      None if relief.design_wavelength_nm is None else Decimal(relief.design_wavelength_nm),
                      None if relief.depth_um is None else Decimal(relief.depth_um), relief.levels, blaze)


@dataclass(frozen=True)
class TableSurface:
    """One surface in sequence: its element (component instance id) and the element's surface id (``stop`` for an aperture
    plate), the profile, the signed thickness to the next surface (to the image after the last; ``None``: infinity), the
    medium after it (``None``: Project air), the clear and mechanical semi-diameters, the stop flag and the coating.
    Where the curved profile ends before the outline of the glass, ``profile_semi_diameter_mm`` gives that radius."""

    element: str
    element_surface: str
    kind: str  # "REFRACTIVE" | "REFLECTIVE" | "APERTURE"
    z_mm: Decimal
    clear_semi_diameter_mm: Decimal
    mechanical_semi_diameter_mm: Decimal
    radius_mm: Decimal | None = None
    conic: Decimal | None = None
    r2: Decimal | None = None
    aspheric_mm: tuple[Decimal, ...] = ()
    odd_aspheric_mm: tuple[Decimal, ...] = ()
    thickness_mm: Decimal | None = None
    material: str | None = None
    stop: bool = False
    coating_id: str | None = None
    profile_semi_diameter_mm: Decimal | None = None
    #: The glass interval after this surface lacks a blocking side wall.
    open_side_wall: bool = False
    diffractive: TablePhase | None = None
    pose: dict[str, Any] | None = None
    holes: tuple[dict[str, Any], ...] = ()

    @property
    def profile_radius_mm(self) -> Decimal:
        return self.mechanical_semi_diameter_mm if self.profile_semi_diameter_mm is None else self.profile_semi_diameter_mm

    @property
    def where(self) -> str:
        return f"{self.element}/{self.element_surface}"

    def as_dict(self) -> dict[str, Any]:
        return {**({"pose": self.pose} if self.pose else {}), **({"holes": list(self.holes)} if self.holes else {}),
                "element": self.element, "element_surface": self.element_surface, "kind": self.kind, "z_mm": _s(self.z_mm),
                "radius_mm": _s(self.radius_mm), "conic": _s(self.conic), "r2_coefficient": _s(self.r2),
                **({"odd_aspheric_mm": [_s(a) for a in self.odd_aspheric_mm]} if self.odd_aspheric_mm else {}),
                "aspheric_mm": [_s(a) for a in self.aspheric_mm], "thickness_mm": _s(self.thickness_mm),
                "material": self.material, "clear_semi_diameter_mm": _s(self.clear_semi_diameter_mm),
                "profile_semi_diameter_mm": _s(self.profile_radius_mm),
                **({"open_side_wall": True} if self.open_side_wall else {}),
                **({"diffractive": self.diffractive.as_dict()} if self.diffractive is not None else {}),
                "mechanical_semi_diameter_mm": _s(self.mechanical_semi_diameter_mm), "stop": self.stop, "coating_id": self.coating_id}


@dataclass(frozen=True)
class SurfaceTable:
    """A whole coaxial system in sequence (module docstring). Lengths in mm, wavelengths in nm.

    ``origin_z_mm``: the Project-frame z of the first surface's vertex. ``wavelengths_vacuum_nm`` with ``wavelength_weights``
    (relative) and ``primary_wavelength_index``; ``fields``: ``(x, y)`` angles in degrees (``field_type`` ``angle``, an
    object at infinity) or object heights in mm (``height``, a finite object). ``aperture``: the system aperture's kind,
    value and object conjugate. ``object_distance_mm``: object to first vertex (``None``: at infinity or not stated).
    ``image_semi_diameter_mm`` and ``image_observation`` describe the image plane, which lies the last surface's
    thickness after it."""

    surfaces: tuple[TableSurface, ...]
    materials: tuple[TableMaterial, ...]
    origin_z_mm: Decimal
    temperature_c: Decimal
    pressure_pa: Decimal
    air_model: str
    wavelengths_vacuum_nm: tuple[Decimal, ...] = ()
    wavelength_weights: tuple[Decimal, ...] = ()
    primary_wavelength_index: int | None = None
    field_type: str | None = None
    fields: tuple[tuple[Decimal, Decimal], ...] = ()
    field_sources: tuple[str, ...] = ()
    aperture_kind: str | None = None
    aperture_value: Decimal | None = None
    object_at_infinity: bool | None = None
    object_distance_mm: Decimal | None = None
    image_observation: str | None = None
    image_semi_diameter_mm: Decimal | None = None
    configuration_id: str | None = None
    project_hash: str | None = None
    name: str | None = None
    image_pose: dict[str, Any] | None = None
    image_aperture: dict[str, Any] | None = None
    source_poses: tuple[dict[str, Any], ...] = ()
    field_weights: tuple[str, ...] = ()  # exact, canonical decimals in field_sources order

    @property
    def stop_index(self) -> int | None:
        return next((i for i, s in enumerate(self.surfaces) if s.stop), None)

    @property
    def materials_by_id(self) -> dict[str, TableMaterial]:
        return {m.material_id: m for m in self.materials}

    def optics(self) -> dict[str, Any]:
        """The optical content (``as_dict`` without element ids and provenance): what a read-back must reproduce."""

        data = self.as_dict()
        data.pop("provenance")
        data.pop("origin_z_mm")  # (the frame: a file starts at its first surface; the thicknesses carry the geometry)
        for surface in data["surfaces"]:
            surface.pop("element")
            surface.pop("element_surface")
            surface.pop("z_mm")
        for material in data["materials"]:
            material.pop("display_name")
            material.pop("definition")  # (the read-back compares the indices it gives, and the loss fields it holds)
        data["fields"].pop("sources")
        data["image"].pop("observation_id")
        return data

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA, "version": SCHEMA_VERSION, "units": "mm",
            "environment": {"temperature_c": _s(self.temperature_c), "pressure_pa": _s(self.pressure_pa), "air_model": self.air_model},
            "wavelengths": {"vacuum_nm": [_s(w) for w in self.wavelengths_vacuum_nm], "weights": [_s(w) for w in self.wavelength_weights],
                            "primary_index": self.primary_wavelength_index},
            "fields": {"type": self.field_type, "points": [[_s(x), _s(y)] for x, y in self.fields],
                       "weights": list(self.field_weights) if self.field_weights else None,
                       "sources": list(self.field_sources), **({"poses": list(self.source_poses)} if self.source_poses else {})},
            "aperture": {"kind": self.aperture_kind, "value": _s(self.aperture_value), "stop_surface_index": self.stop_index},
            "object": {"at_infinity": self.object_at_infinity, "distance_mm": _s(self.object_distance_mm)},
            "origin_z_mm": _s(self.origin_z_mm),
            "surfaces": [s.as_dict() for s in self.surfaces],
            "image": {**({"pose": self.image_pose, "aperture": self.image_aperture} if self.image_pose else {}),
                      "observation_id": self.image_observation, "semi_diameter_mm": _s(self.image_semi_diameter_mm),
                      "distance_mm": _s(self.surfaces[-1].thickness_mm) if self.image_observation is not None else None},
            "materials": [m.as_dict() for m in self.materials],
            "provenance": {"project_hash": self.project_hash, "configuration_id": self.configuration_id, "name": self.name},
        }


@dataclass
class _Element:
    instance_id: str
    model: Any
    z: Decimal  # pose z
    kind: str  # "SEQUENCE" | "STOP"
    order_z: Decimal = Decimal(0)
    surfaces: list[TableSurface] = field(default_factory=list)
    media: list[str | None] = field(default_factory=list)  # medium after each surface inside the element


def _coaxial(pose) -> bool:
    """On the axis and unrotated: ``q`` and ``-q`` are the same rotation, so ``w = -1`` is the identity too."""

    x, y, _ = pose.position_mm
    w, qx, qy, qz = (float(q) for q in pose.quaternion_wxyz)
    return x == 0 and y == 0 and (qx, qy, qz) == (0.0, 0.0, 0.0) and abs(w) == 1.0


def _direction(quaternion) -> tuple[float, float, float]:
    """Local +Z of a pose rotated by ``quaternion`` (w, x, y, z): a source's emission direction."""

    w, x, y, z = (float(q) for q in quaternion)
    return 2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)


def _phase_power(phase: TablePhase | None, wavelength_nm: float) -> float:
    """The paraxial power ``-m lambda A_1 / (pi R^2)`` of a diffractive phase (1/mm; 0 without one)."""

    if phase is None:
        return 0.0
    return -phase.order * (wavelength_nm * NM_TO_MM / math.pi) * float(phase.coefficients_rad[0]) / float(phase.normalization_radius_mm) ** 2


def _field_names(model, allowed: set[str]) -> list[str]:
    return sorted(name for name in type(model).model_fields if name not in allowed and getattr(model, name) is not None)


def _extent(element: "_Element", front: bool) -> Decimal:
    """Bound the outer face up to its own rim, including extrema between sampled radii."""
    if element.kind == "STOP":
        return element.order_z
    index = 0 if front else len(element.model.surfaces) - 1
    edge = element.model.surface_edge_mm(index)[0]
    low, high = radial_sag_range(element.model.surfaces[index], edge)
    return element.surfaces[index].z_mm + (low if front else high)


class _Extraction:
    def __init__(self, project: ProjectDocumentV2, configuration_id: str | None, entries: list[ExportEntry], placed: bool) -> None:
        self.placed = placed
        self.spatial = False
        self.project = project
        self.configuration_id = configuration_id
        self.unwritten: set[str] = set()  # components without optics, which the file leaves out
        self.entries = entries
        self.models = {m.model_id: m for m in project.optical_models or ()}
        self.materials = {m.material_id: m for m in project.model_materials or ()}

    def add(self, code: C, status: str, detail: str, where: str | None = None, field_name: str | None = None) -> None:
        self.entries.append(ExportEntry(code, status, detail, where, field_name))

    def refuse(self, code: C, detail: str, where: str | None = None, field_name: str | None = None) -> None:
        self.add(code, REFUSED, detail, where, field_name)

    # --- components

    def components(self) -> tuple[list[_Element], list[Any]]:
        from ..local.compile import in_air

        elements: list[_Element] = []
        sources = []
        for component in self.project.components:
            cid = component.instance_id
            if component.source_model is not None:
                if not in_air(component.medium):
                    self.refuse(C.SOURCE_UNSUPPORTED, f"the source starts inside an element, in {component.medium!r}: the file's object space is "
                                "written as air", cid, "medium")
                sources.append(component)
                continue
            if component.modulator_pattern is not None:
                self.refuse(C.MODEL_KIND_UNSUPPORTED, "a spatial light modulator pattern has no sequential surface form", cid,
                            "modulator_pattern")
                continue
            if component.optical_model_id is None:
                if component.product is not None:
                    self.refuse(C.PRODUCT_UNSUPPORTED, f"catalog product {component.product.sku if hasattr(component.product, 'sku') else ''} "
                                "is not exported; declare its optical model in the Project (a SURFACE_SEQUENCE) to export it", cid,
                                "product")
                else:
                    self.add(C.COMPONENT_NOT_OPTICAL, DEGRADED, "the component has no optical model or product: it is not part of "
                             "the prescription and is not written", cid)
                    self.unwritten.add(cid)
                continue
            model = self.models.get(component.optical_model_id)
            if model is None:
                self.refuse(C.PROJECT_INVALID, f"optical model {component.optical_model_id!r} is not declared", cid, "optical_model_id")
                continue
            if not _coaxial(component.nominal_pose) and self.placed:
                self.spatial = True
            elif not _coaxial(component.nominal_pose):
                self.refuse(C.NON_COAXIAL_POSE, "the component is not on the Project's Z axis with its identity rotation "
                            f"(position {list(component.nominal_pose.position_mm)}, rotation "
                            f"{list(component.nominal_pose.quaternion_wxyz)}); a coaxial sequential file cannot place it", cid,
                            "nominal_pose")
                continue
            kind = model.model.model_kind
            z = _d(component.nominal_pose.position_mm[2])
            if kind == "SURFACE_SEQUENCE":
                element = self.sequence(cid, model.model, z)
            elif kind == "APERTURE_STOP":
                element = self.stop(cid, model.model, z)
            elif kind == "COMPOUND":
                self.refuse(C.COMPOUND_UNSUPPORTED, "a COMPOUND unit is not unrolled into a sequence; place its members as "
                            "components (as opening a prescription file does)", cid, "optical_model_id")
                continue
            else:
                self.refuse(C.MODEL_KIND_UNSUPPORTED, f"a {kind} model has no surface form in a sequential table", cid, "optical_model_id")
                continue
            if element is not None:
                elements.append(element)
        return elements, sources

    def sequence(self, cid: str, model, z: Decimal) -> _Element | None:
        refused = False
        for name in _field_names(model, _SEQUENCE_FIELDS):
            self.refuse(C.SURFACE_TYPE_UNREPRESENTABLE, f"the element states {name}, which the table does not hold", cid, name)
            refused = True
        element = _Element(cid, model, z, "SEQUENCE")
        opaque = SimulationApproximation.EDGE_AS_OPAQUE_RIM in model.approximations
        for index, surface in enumerate(model.surfaces):
            where = f"{cid}/{surface.surface_id}"
            for name in _field_names(surface, _SURFACE_FIELDS | ({"holes"} if self.placed else set())):
                self.refuse(C.SURFACE_TYPE_UNREPRESENTABLE, f"the surface states {name}, which a sequential table of rotationally "
                            "symmetric surfaces does not hold", where, name)
                refused = True
            r2 = None
            if surface.sag is not None:
                r2 = radial_quadratic(surface.sag)
                if r2 is None:
                    self.refuse(C.SURFACE_TYPE_UNREPRESENTABLE, f"the {getattr(getattr(surface.sag, 'form', surface.sag), 'kind', 'two-variable')} "
                                "sag is not exported (only an r^2 term written as a rotationally symmetric XY polynomial is)", where, "sag")
                    refused = True
            mirror = surface.traced == "REFLECTED"
            if self.placed and (mirror or surface.holes):
                self.spatial = True
            if surface.traced != "TRANSMITTED" and not (mirror and self.placed and len(model.surfaces) == 1):
                self.refuse(C.REFLECTION_UNSUPPORTED, f"the surface is traced {surface.traced}: folded and reflecting paths are "
                            "not exported in this version", where, "traced")
                refused = True
            if surface.coating_id is not None:
                self.add(C.COATING_NOT_EXPORTED, DEGRADED, f"coating {surface.coating_id!r} is not written: the surface is bare "
                         "(Fresnel) in the file", where, "coating_id")
            medium = model.media[index] if index < len(model.media) else None
            if medium == VACUUM:
                self.refuse(C.VACUUM_GAP_UNSUPPORTED, "an evacuated gap inside an element has no medium in the sequential file",
                            where, "media")
                refused = True
            if refused:
                continue  # (its shape may have no circular form to read: the other faces still state their own refusals)
            edge = model.surface_edge_mm(index)[0]
            outline = model.glass_outline_mm(index)[0]
            # As in local.compile._profile_edge, unequal edges always have a wall. Record only the
            # exceptional open glass intervals so ordinary prescriptions keep their existing identity.
            open_wall = (not opaque and medium not in (None, AIR, VACUUM)
                         and edge == model.surface_edge_mm(index + 1)[0])
            if open_wall:
                self.add(C.EDGE_AS_OPAQUE_RIM, DEGRADED, "the glass after this face has no side wall. Reopening a "
                         "sequential text file adds an opaque wall that can intercept rays inside the glass.",
                         where, "open_side_wall")
            element.surfaces.append(TableSurface(
                element=cid, element_surface=surface.surface_id, kind="REFLECTIVE" if mirror else "REFRACTIVE",
                holes=tuple(h.model_dump(mode="json") for h in surface.holes or ()),
                z_mm=_EXACT.add(z, Decimal(surface.vertex_z_mm)),
                clear_semi_diameter_mm=Decimal(surface.clear_radius_mm), mechanical_semi_diameter_mm=outline,
                profile_semi_diameter_mm=edge if edge != outline else None, open_side_wall=open_wall,
                radius_mm=None if surface.radius_mm is None else Decimal(surface.radius_mm),
                conic=None if surface.conic is None else Decimal(surface.conic), r2=r2,
                odd_aspheric_mm=tuple(Decimal(a) for a in surface.odd_aspheric_coefficients or ()),
                aspheric_mm=tuple(Decimal(a) for a in surface.aspheric_coefficients or ()),
                material=None if medium in (None, AIR) else medium, coating_id=surface.coating_id,
                diffractive=_phase(surface.diffractive)))
            element.media.append(None if medium in (None, AIR) else medium)
        if refused:
            return None
        element.order_z = element.surfaces[0].z_mm
        return element

    def stop(self, cid: str, model, z: Decimal) -> _Element | None:
        names = _field_names(model, _STOP_FIELDS)
        for name in names:
            self.refuse(C.APERTURE_UNREPRESENTABLE, f"the aperture states {name}: only a circular opening in a round plate is "
                        "exported", cid, name)
        if names:
            return None
        plane = _EXACT.add(z, Decimal(model.plane_z_mm or 0))
        element = _Element(cid, model, z, "STOP", order_z=plane)
        element.surfaces.append(TableSurface(element=cid, element_surface="stop", kind="APERTURE", z_mm=plane,
                                             clear_semi_diameter_mm=Decimal(model.opening_radius_mm),
                                             mechanical_semi_diameter_mm=Decimal(model.edge_radius_mm)))
        element.media.append(None)
        return element

    # --- order

    def order(self, elements: list[_Element]) -> list[_Element] | None:
        lenses = sorted((e for e in elements if e.kind == "SEQUENCE"), key=lambda e: e.order_z)
        ok = True
        for front, back in zip(lenses, lenses[1:]):
            if front.surfaces[-1].z_mm > back.surfaces[0].z_mm or front.order_z == back.order_z:
                self.refuse(C.ORDER_UNPROVEN, f"elements {front.instance_id} and {back.instance_id} overlap on the axis (the rear vertex "
                            f"of {front.instance_id} at z = {_s(front.surfaces[-1].z_mm)} mm lies after the front vertex of "
                            f"{back.instance_id} at z = {_s(back.surfaces[0].z_mm)} mm); their sequential order is not defined",
                            f"{front.instance_id}, {back.instance_id}", "nominal_pose")
                ok = False
        slots: dict[int, list[_Element]] = {}
        for stop in (e for e in elements if e.kind == "STOP"):
            rho = stop.surfaces[0].clear_semi_diameter_mm
            plane = stop.order_z
            after = []
            for lens in lenses:
                last = len(lens.model.surfaces) - 1
                try:
                    front = lens.surfaces[0].z_mm + lens.model.held_sag_at(0, rho)
                    back = lens.surfaces[-1].z_mm + lens.model.held_sag_at(last, rho)
                except ValueError:
                    front = back = None
                if back is not None and plane >= back:
                    after.append(True)
                elif front is not None and plane <= front:
                    after.append(False)
                else:
                    self.refuse(C.ORDER_UNPROVEN, f"the plate of aperture {stop.instance_id} (plane z = {_s(plane)} mm, opening radius "
                                f"{_s(rho)} mm) crosses element {lens.instance_id} at its opening radius; its place in the sequence "
                                "is not defined", stop.instance_id, "nominal_pose")
                    ok = False
                    break
            else:
                position = sum(after)
                if after != [True] * position + [False] * (len(after) - position):
                    self.refuse(C.ORDER_UNPROVEN, f"aperture {stop.instance_id} follows elements that do not precede the ones it comes "
                                "before; its place in the sequence is not defined", stop.instance_id, "nominal_pose")
                    ok = False
                    continue
                slots.setdefault(position, []).append(stop)
        if not ok:
            return None
        ordered: list[_Element] = []
        for index in range(len(lenses) + 1):
            ordered.extend(sorted(slots.get(index, []), key=lambda e: e.order_z))
            if index < len(lenses):
                ordered.append(lenses[index])
        return ordered

    # --- materials

    def table_materials(self, ids: list[str]) -> tuple[TableMaterial, ...] | None:
        from ..native_library.materials import design_index, dispersion_index
        from .agf import AGF_EDITION_PREFIX

        result = []
        ok = True
        for material_id in ids:
            material = self.materials.get(material_id)
            if material is None:
                self.refuse(C.PROJECT_INVALID, f"material {material_id!r} is not declared in model_materials", material_id)
                ok = False
                continue
            for name, code in _MATERIAL_FIELDS_REFUSED.items():
                if getattr(material, name, None) is not None:
                    self.refuse(code, f"the material states {name}; a sequential glass table holds a homogeneous isotropic index",
                                material_id, name)
                    ok = False
            nd = vd = None
            dispersionless = False
            try:
                lines = [design_index(material, material.dispersion, air_to_vacuum_nm(line, STANDARD_TEMPERATURE_C, STANDARD_PRESSURE_PA))
                         for line in (D_LINE_AIR_NM, F_LINE_AIR_NM, C_LINE_AIR_NM)]
                nd = lines[0].quantize(ND_QUANTUM)
                if lines[1] != lines[2]:
                    with localcontext(_EXACT):
                        vd = ((lines[0] - 1) / (lines[1] - lines[2])).quantize(VD_QUANTUM)
                else:
                    dispersionless = True
            except (ValueError, ArithmeticError):
                try:
                    nd = design_index(material, material.dispersion,
                                      air_to_vacuum_nm(D_LINE_AIR_NM, STANDARD_TEMPERATURE_C, STANDARD_PRESSURE_PA)).quantize(ND_QUANTUM)
                except (ValueError, ArithmeticError):
                    nd = None
            copied = material.copied_from
            agf_constants = None
            if (copied and (copied.source_edition or "").startswith(AGF_EDITION_PREFIX) and vd is not None
                    and material.thermo_optic and Decimal(material.thermo_optic.reference_temperature_c) != STANDARD_TEMPERATURE_C):
                # Saved GLAS values for named AGF records are compared with the uncorrected CD law.
                with localcontext(_EXACT):
                    d, f, c = (dispersion_index(material.dispersion, line) for line in (D_LINE_AIR_NM, F_LINE_AIR_NM, C_LINE_AIR_NM))
                    if f != c:
                        agf_constants = d.quantize(ND_QUANTUM), ((d - 1) / (f - c)).quantize(VD_QUANTUM)
            losses = tuple(name for name in _MATERIAL_LOSS_FIELDS if getattr(material, name, None) not in (None, 0, "0"))
            result.append(TableMaterial(material_id=material_id, display_name=material.display_name, dispersion_kind=material.dispersion.kind,
                                        loss_fields=losses, definition=material.model_dump(mode="json", exclude_none=True),
                                        catalog_material_id=copied.material_id if copied else None,
                                        catalog_version=copied.catalog_version if copied else None,
                                        source_edition=copied.source_edition if copied else None, nd=nd, vd=vd,
                                        dispersionless=dispersionless, agf_constants=agf_constants))
        return tuple(result) if ok else None

    # --- stop

    def locate_stop(self, surfaces: list[TableSurface], aperture, primary_nm: float | None) -> int | None:
        if aperture is None:
            stops = [i for i, s in enumerate(surfaces) if s.kind == "APERTURE"]
            if len(stops) == 1:
                return stops[0]
            return None
        if aperture.kind == "FLOAT_BY_STOP":
            if aperture.stop_surface_id is None:
                self.refuse(C.STOP_UNDETERMINED, "the floating aperture names no stop surface", "system_aperture", "stop_surface_id")
                return None
            for i, s in enumerate(surfaces):
                if s.where == aperture.stop_surface_id:
                    self.add(C.STOP_LOCATED, EXACT, f"the stop is {s.where}, which the system aperture names", s.where, "stop_surface_id")
                    return i
            self.refuse(C.STOP_UNDETERMINED, f"the stop surface {aperture.stop_surface_id!r} is not a surface of the sequence",
                        "system_aperture", "stop_surface_id")
            return None
        target = aperture.entrance_pupil_z_mm
        if target is None or primary_nm is None:
            self.refuse(C.STOP_UNDETERMINED, "the system aperture states no entrance pupil position to locate the stop by",
                        "system_aperture", "entrance_pupil_z_mm")
            return None
        try:
            pupils = self.pupils(surfaces, primary_nm)
        except ValueError as exc:
            self.refuse(C.STOP_UNDETERMINED, f"the entrance pupil of each surface cannot be computed: {exc}", "system_aperture")
            return None
        matches = [i for i, pupil in enumerate(pupils) if pupil is not None and math.isclose(
            pupil[0], float(target), rel_tol=PUPIL_MATCH_TOLERANCE, abs_tol=PUPIL_MATCH_TOLERANCE)]
        apertures = [i for i in matches if surfaces[i].kind == "APERTURE"]
        if apertures:
            matches = apertures
        if len(matches) != 1:
            self.refuse(C.STOP_UNDETERMINED, f"the system aperture places the entrance pupil at z = {target} mm, and "
                        f"{'no surface' if not matches else 'several surfaces'} of the sequence image{'s' if len(matches) == 1 else ''} "
                        "there; a sequential file needs one stop surface", "system_aperture", "entrance_pupil_z_mm")
            return None
        i = matches[0]
        self.pupil_fill(primary_nm)
        self.add(C.STOP_LOCATED, EXACT, f"the stop is {surfaces[i].where}: its paraxial image through the surfaces before it is "
                 f"the Project's entrance pupil (z = {target} mm, within {PUPIL_MATCH_TOLERANCE:g} mm)", surfaces[i].where,
                 "entrance_pupil_z_mm")
        return i

    def pupil_fill(self, primary_nm: float | None) -> None:
        """The declared entrance pupil must pass the optics: natively a stop or clear aperture narrower than the beam clips it,
        while the file's system aperture (ENPD, FNUM, OBNA) fills the declared pupil and its semi-diameters do not clip.
        Decided by the native trace at the primary wavelength (``trace_system_pupil``) from an on-axis field where there is
        one: a paraxial image of the stop's opening misjudges a stop behind strongly aberrated optics."""

        from ..local.system_aperture import trace_system_pupil

        sources = [c for c in self.project.components if c.source_model is not None and c.source_model.model_kind == "GAUSSIAN_BEAM"]
        if not sources:
            return  # no field: the fields are refused or undetermined on their own
        probe = next((c for c in sources if _coaxial(c.nominal_pose)), sources[0]).instance_id
        optics = self.project.model_copy(update={"components": [c for c in self.project.components if c.instance_id not in self.unwritten]})

        def samples(coordinates) -> list[tuple[str | None, frozenset[str]]]:
            traced = trace_system_pupil(optics, source_id=probe, pupil_coordinates=coordinates, wavelength_nm=primary_nm, catalog=None)
            result = []
            for ray in traced["rays"]:
                if ray["wavelength_nm"] != traced["primary_wavelength_nm"]:
                    continue
                stopped = next((path.get("termination_surface_id") or "?" for path in ray["paths"]
                                if path["termination"] == "CLIPPED"), None)
                # Compare faces without imposing an order. A stop can lie inside a neighbouring face's sag.
                seen = frozenset(seg["end_surface_id"] for path in ray["paths"] for seg in path["segments"]
                                 if seg["end_surface_id"] is not None)
                result.append((stopped, seen))
            return result

        try:
            probes = samples(((0.0, 0.0), *PUPIL_RIM))
            if not probes:
                return  # no project primary among the traced lines
            centre, *rim = probes
            # A rim ray can pass outside an entire lens while rays at smaller radii meet its wall. Check
            # radial samples on a clipped meridian or one missing faces visited by the centre ray.
            direction = next((i for i, (at, _) in enumerate(rim) if at), None)
            if direction is None:
                direction = next((i for i, (_, seen) in enumerate(rim) if centre[0] or centre[1] - seen), None)
            if direction is None:
                return
            dx, dy = PUPIL_RIM[direction]
            inner = samples([(dx * (k / PUPIL_STEPS), dy * (k / PUPIL_STEPS)) for k in range(1, PUPIL_STEPS)])
            steps = [centre[0], *(at for at, _ in inner), rim[direction][0]]
        except ValueError as exc:
            self.refuse(C.APERTURE_UNDEFINED, f"the declared entrance pupil cannot be traced through the optics: {exc}", "system_aperture")
            return
        wavelength = "the primary wavelength" if primary_nm is None else f"{primary_nm:g} nm"
        for surface, group in groupby(enumerate(steps), key=lambda row: row[1]):
            if surface is None:
                continue
            indices = [index for index, _ in group]
            first, last = indices[0] / PUPIL_STEPS, indices[-1] / PUPIL_STEPS
            if first == last:
                extent = f"the ray at {first:.0%} of the pupil radius ends"
            elif last == 1.0:
                extent = f"the sampled rays from {first:.0%} of the pupil radius outward end"
            else:
                extent = f"the sampled rays from {first:.0%} to {last:.0%} of the pupil radius end"
            self.add(C.PUPIL_CLIPPED, DEGRADED,
                     f"The native optics clip the entrance pupil. Traced from {probe} at {wavelength} in "
                     f"{1 / PUPIL_STEPS:.0%} radial steps along ({dx:g}, {dy:g}), {extent} at {surface}. "
                     "The file's target fills the declared pupil because its semi-diameters do not clip.",
                     surface, "clear_radius_mm")

    def float_order(self, ordered: list[_Element], stop_element: str) -> None:
        """A floating aperture is projected through the optics before the stop in the Project's component order (the
        engine's ``stop_pupil``), not in z order: the two must agree up to the stop, or the file (whose order is z) states
        another entrance pupil than the Project traces."""

        powered = [e.instance_id for e in ordered if e.kind == "SEQUENCE" or e.instance_id == stop_element]
        proven = powered[:powered.index(stop_element) + 1]
        listed = [c.instance_id for c in self.project.components if c.instance_id in set(powered)][:len(proven)]
        if listed != proven:
            self.refuse(C.STOP_UNDETERMINED, f"the floating aperture is projected through the components in their listed order "
                        f"({', '.join(listed)}), which is not their order along the axis up to the stop ({', '.join(proven)}): the "
                        "Project's entrance pupil is not the one a sequential file states; list the components in axial order",
                        "system_aperture", "stop_surface_id")

    def pupils(self, surfaces: list[TableSurface], primary_nm: float) -> list[tuple[float, float] | None]:
        """The paraxial entrance pupil (z in the Project frame, magnification of a radius) of each surface taken as the stop,
        at the primary wavelength: the stop plane imaged back through the surfaces before it with the trace's own indices
        (``illumination._stop_transfer``); ``None`` when it lies at infinity."""

        from ..config import DEFAULT_NUMERICAL_CONFIG
        from ..local.compile import PROJECT_MATERIAL_PREFIX, engine_material, environment_air, surrounding_index
        from ..optics.materials.index import build_evaluator

        environment = self.project.effective_environment
        n_air = surrounding_index(environment_air(self.project.environment), primary_nm)
        cache: dict[str, float] = {}

        def index(material_id: str | None) -> float:
            if material_id is None:
                return n_air
            if material_id not in cache:
                model = engine_material(self.materials[material_id], PROJECT_MATERIAL_PREFIX, temperature_c=float(environment.temperature_c))
                value, issue = build_evaluator(model, DEFAULT_NUMERICAL_CONFIG, float(environment.temperature_c)).index(primary_nm)
                if value is None:
                    raise ValueError(issue.message if issue else f"no index of {material_id} at {primary_nm} nm")
                cache[material_id] = value
            return cache[material_id]

        indices = [n_air] + [index(s.material) for s in surfaces]
        result: list[float | None] = []
        for stop in range(len(surfaces)):
            a, b = 1.0, 0.0
            for i in reversed(range(stop)):
                s = surfaces[i]
                b += a * float(surfaces[i + 1].z_mm - s.z_mm)
                if indices[i] != indices[i + 1] or s.diffractive is not None:
                    curvature = (1.0 / float(s.radius_mm) if s.radius_mm else 0.0) + (2 * float(s.r2) if s.r2 else 0.0)
                    b /= indices[i + 1]
                    a -= b * ((indices[i + 1] - indices[i]) * curvature + _phase_power(s.diffractive, primary_nm))
                    b *= indices[i]
            result.append((float(surfaces[0].z_mm) + b / a, 1.0 / abs(a)) if a else None)
        return result

    # --- sources: fields and spectrum

    def spectrum(self, sources, aperture) -> tuple[tuple[Decimal, ...], tuple[Decimal, ...], int | None]:
        emissions = []
        for source in sources:
            model = source.source_model
            if model.model_kind != "GAUSSIAN_BEAM":
                continue
            lines = model.spectral_lines or ()
            if lines:
                emissions.append(tuple((line.wavelength_nm, line.power_w) for line in lines))
            elif model.wavelength_nm is not None:
                emissions.append(((model.wavelength_nm, model.power_w),))
        primary = aperture.primary_wavelength_nm if aperture is not None else None
        if not emissions:
            if primary is None:
                self.add(C.WAVELENGTHS_UNDETERMINED, DEGRADED, "the Project has no field source and no system aperture: it states "
                         "no wavelength", "components", "source_model")
                return (), (), None
            self.add(C.WAVELENGTHS_UNDETERMINED, DEGRADED, "the Project has no field source; its only wavelength is the system "
                     "aperture's primary wavelength", "system_aperture", "primary_wavelength_nm")
            return (_d(primary),), (Decimal(1),), 0
        if any(e != emissions[0] for e in emissions):
            self.add(C.WAVELENGTHS_UNDETERMINED, DEGRADED, "the field sources emit different spectra; the table states the spectrum "
                     f"of {sources[0].instance_id}", sources[0].instance_id, "source_model")
        lines = emissions[0]
        top = max(float(p) for _, p in lines)
        waves = [_d(w) for w, _ in lines]
        weights = [_d(float(p) / top) for _, p in lines]
        if primary is None:
            index = max(range(len(lines)), key=lambda i: float(lines[i][1]))
        elif _d(primary) in waves:
            index = waves.index(_d(primary))
        else:
            # The primary is a line of zero weight: an import keeps it only in the aperture.
            waves.append(_d(primary))
            weights.append(Decimal(0))
            index = len(waves) - 1
        return tuple(waves), tuple(weights), index

    def aim_pupil(self, surfaces: list[TableSurface], stop: int | None, primary_nm: float | None) -> float | None:
        """The z of the stop's paraxial entrance pupil at the primary wavelength, which the file's field points are aimed at
        (``None`` at infinity or without a stop or primary wavelength, where the fields are refused or undetermined)."""

        if stop is None or primary_nm is None:
            return None
        try:
            pupil = self.pupils(surfaces, primary_nm)[stop]
        except ValueError as exc:
            self.refuse(C.STOP_UNDETERMINED, f"the entrance pupil of the stop cannot be computed: {exc}", "system_aperture")
            return None
        return None if pupil is None else pupil[0]

    def aim(self, source, expected: tuple[float, float], stated: tuple[float, float], what: str) -> None:
        """A probe's direction (finite object) or launch point (object at infinity) is not written: the file's reader aims
        each field's chief ray at the entrance pupil centre. A probe aimed otherwise samples another ray natively."""

        if self.spatial:  # the placed table also carries the probes themselves
            return
        if all(math.isclose(e, a, rel_tol=AIM_TOLERANCE, abs_tol=AIM_TOLERANCE) for e, a in zip(expected, stated)):
            return
        self.add(C.FIELD_AIM_NOT_EXPORTED, DEGRADED, f"the field source's {what} is ({stated[0]!r}, {stated[1]!r}), while the "
                 f"file states only its field point and the target aims its chief ray at the entrance pupil centre "
                 f"({expected[0]!r}, {expected[1]!r}): natively the probe samples another ray of that field", source.instance_id,
                 "nominal_pose")

    def field_weights(self, sources, field_ids: tuple[str, ...]) -> tuple[str, ...]:
        """Merit weights follow the field probes through edits. Never infer them from power or prose."""
        from .illumination import FIELD_MERIT_WEIGHT

        reported = {s.instance_id: p for s in sources for p in s.selected_parameters if p.semantic_key == FIELD_MERIT_WEIGHT}
        if not reported:
            return ()
        weights = []
        for cid in field_ids:
            parameter = reported.get(cid)
            if (parameter is None or parameter.value_kind != "DECIMAL" or parameter.unit_code is not None
                    or Decimal(parameter.value) < 0):
                self.refuse(C.FIELD_WEIGHTS_INVALID, "each field needs a nonnegative unitless DECIMAL merit weight when any is given",
                            cid, FIELD_MERIT_WEIGHT)
            else:
                weights.append(parameter.value)
        return tuple(weights)

    def fields(self, sources, aperture, first_z: Decimal, front_z: Decimal,
               pupil_z: float | None = None) -> tuple[str | None, tuple, tuple[str, ...], bool | None, Decimal | None]:
        """(field type, points, source ids, object at infinity, object distance). ``front_z``: the least z of the first
        element; every field source must start before it, since the file's object space precedes the first surface.
        ``pupil_z``: the entrance pupil the file aims each field's chief ray at (``None`` at infinity)."""

        from .illumination import _slope

        probes = [s for s in sources if s.source_model.model_kind == "GAUSSIAN_BEAM"]
        for source in sources:
            if source.source_model.model_kind != "GAUSSIAN_BEAM":
                self.refuse(C.SOURCE_UNSUPPORTED, f"a {source.source_model.model_kind} source has no field form in a sequential "
                            "file (fields are written from Gaussian field probes)", source.instance_id, "source_model")
        if aperture is None or not probes:
            self.add(C.FIELDS_UNDETERMINED, DEGRADED, "the Project states no system aperture or no field source: the object "
                     "conjugate and the fields are not known", "system_aperture")
            return None, (), (), None, None
        ids = tuple(s.instance_id for s in probes)
        inside = [s.instance_id for s in probes if _d(s.nominal_pose.position_mm[2]) > front_z]
        if inside:
            self.refuse(C.ORDER_UNPROVEN, f"the field source{'s' if len(inside) > 1 else ''} {', '.join(inside)} start{'' if len(inside) > 1 else 's'} "
                        f"after the front of the first element (z = {float(front_z):.12g} mm): the file's object space lies before its first "
                        "surface, so the light would skip optics it meets natively", ", ".join(inside), "nominal_pose")
            return None, (), ids, None, None
        backward = [s.instance_id for s in probes if _direction(s.nominal_pose.quaternion_wxyz)[2] <= 0]
        if backward:
            self.refuse(C.FIELDS_UNDETERMINED, f"the field source{'s' if len(backward) > 1 else ''} {', '.join(backward)} "
                        f"do{'' if len(backward) > 1 else 'es'} not point toward +Z: the file's fields propagate toward its first "
                        "surface", ", ".join(backward), "nominal_pose")
            return None, (), ids, None, None
        if aperture.object_conjugate == "FINITE":
            planes = {_d(s.nominal_pose.position_mm[2]) for s in probes}
            if len(planes) != 1:
                self.refuse(C.FIELDS_UNDETERMINED, "the finite-object field sources do not share one object plane: "
                            f"z = {', '.join(sorted(map(str, planes)))} mm", ", ".join(ids), "nominal_pose")
                return None, (), ids, None, None
            plane = planes.pop()
            points = tuple((_d(s.nominal_pose.position_mm[0]), _d(s.nominal_pose.position_mm[1])) for s in probes)
            for source in probes:
                dx, dy, dz = _direction(source.nominal_pose.quaternion_wxyz)
                x, y, z = (float(v) for v in source.nominal_pose.position_mm)
                reach = None if pupil_z is None else pupil_z - z
                expected = (0.0, 0.0) if not reach else (-x / reach, -y / reach)
                self.aim(source, expected, (dx / dz, dy / dz), "direction (slopes dx/dz, dy/dz)")
            return "height", points, ids, False, _EXACT.subtract(first_z, plane)
        points = []
        for source in probes:
            direction = _direction(source.nominal_pose.quaternion_wxyz)
            if pupil_z is not None:
                x, y, z = (float(v) for v in source.nominal_pose.position_mm)
                slopes = (direction[0] / direction[2], direction[1] / direction[2])
                self.aim(source, ((z - pupil_z) * slopes[0], (z - pupil_z) * slopes[1]), (x, y), "launch point (x, y) in mm")
            angles = [math.degrees(math.atan(direction[k] / direction[2])) for k in (0, 1)]
            written = self.field_angles(angles, source.nominal_pose.quaternion_wxyz, _slope)
            if written is None:
                written = (_d(angles[0]), _d(angles[1]))
                self.add(C.FIELD_ANGLE_ROUNDED, DEGRADED, f"the field angle ({angles[0]!r}, {angles[1]!r}) deg is written at binary64 "
                         "precision: no shorter decimal rebuilds the source's rotation exactly", source.instance_id, "nominal_pose")
            points.append(written)
        return "angle", tuple(points), ids, True, None

    @staticmethod
    def field_angles(angles: list[float], quaternion, slope) -> tuple[Decimal, Decimal] | None:
        """The shortest decimals of the two field angles whose import (``illumination``) rebuilds ``quaternion`` exactly."""

        target = tuple(float(q) for q in quaternion)

        def rebuilds(pair: tuple[Decimal, Decimal]) -> bool:
            try:
                dx, dy = (slope(c, None) for c in pair)
            except ValueError:
                return False  # a coarse trial can round a valid field to grazing incidence
            length = math.hypot(dx, dy, 1.0)
            return normalize_quaternion((1.0 + 1.0 / length, -dy / length, dx / length, 0.0)) == target

        for digits in range(1, MAX_ANGLE_DIGITS + 1):
            candidate = tuple(Decimal(f"{a:.{digits}g}") for a in angles)
            if rebuilds(candidate):
                return candidate[0] + 0, candidate[1] + 0

        # Inverting the normalized quaternion and taking atan can land a few floats from the original input.
        # Printing ever more digits of that one result misses nearby exact preimages of the forward calculation.
        def nearby(angle: float) -> list[Decimal]:
            values = [_d(angle)]
            if angle:
                lower = upper = angle
                for _ in range(ANGLE_NEIGHBOURS):
                    lower = math.nextafter(lower, -math.inf)
                    upper = math.nextafter(upper, math.inf)
                    values.extend((_d(lower), _d(upper)))
            return values

        xs, ys = map(nearby, angles)
        trials = [(x, y) for x in xs for y in ys]
        trials.sort(key=lambda pair: sum(len(a.as_tuple().digits) for a in pair))
        return next((pair for pair in trials if rebuilds(pair)), None)

    # --- image

    def image(self, last_z: Decimal, back_z: Decimal) -> tuple[str | None, Decimal | None, Decimal | None]:
        """(observation id, distance from the last vertex, semi-diameter). ``back_z``: the greatest z of the last element;
        the image plane must lie after it, since the file's image surface follows its last surface."""

        observations = list(self.project.observations or ())
        if not observations:
            self.add(C.IMAGE_NOT_STATED, DEGRADED, "the Project has no observation plane: the table states no image plane",
                     "observations")
            return None, None, None
        if len(observations) > 1:
            self.refuse(C.OBSERVATION_AMBIGUOUS, f"the Project has {len(observations)} observation planes "
                        f"({', '.join(o.observation_id for o in observations)}); a sequential file has one image surface",
                        "observations")
            return None, None, None
        observation = observations[0]
        oid = observation.observation_id
        pose = self.project.observation_design_pose(observation)  # an attached plane is placed in its component's frame
        if not _coaxial(pose):
            self.refuse(C.NON_COAXIAL_POSE, "the observation plane is not on the Project's Z axis facing +Z"
                        + (f" (placed through component {observation.device_instance_id})" if observation.device_instance_id else ""),
                        oid, "pose")
            return None, None, None
        plane = _d(pose.position_mm[2])
        if plane < back_z:
            self.refuse(C.ORDER_UNPROVEN, f"the observation plane (z = {_s(plane)} mm) lies before the back of the last element "
                        f"(z = {float(back_z):.12g} mm): the file's image surface follows its last surface, so the optics after the plane "
                        "would be traced before it", oid, "pose")
            return None, None, None
        semi = None
        aperture = observation.aperture
        if aperture is not None:
            if getattr(aperture, "shape", None) == "circle" and not any(getattr(aperture, "center_offset_mm", None) or ()) \
                    and not getattr(aperture, "obstruction_radius_mm", None):
                semi = _d(aperture.radius_mm)
            else:
                self.add(C.IMAGE_DETAIL_NOT_EXPORTED, DEGRADED, "the observation aperture is not a centred circle: the image surface "
                         "is written without an aperture", oid, "aperture")
        extras = [name for name in ("device_instance_id", "acceptance_half_angle_deg", "detection") if getattr(observation, name, None) is not None]
        if observation.medium != "air":
            self.add(C.IMAGE_DETAIL_NOT_EXPORTED, DEGRADED, "the image plane reopens in air instead of the declared "
                     f"observation medium {observation.medium}", oid, "medium")
        if observation.absorbing:
            extras.append("absorbing")
        if extras:
            self.add(C.IMAGE_DETAIL_NOT_EXPORTED, DEGRADED, f"the observation states {', '.join(extras)}, which an image surface does "
                     "not hold", oid, extras[0])
        return oid, _EXACT.subtract(plane, last_z), semi

    # --- whole table

    def run(self) -> SurfaceTable | None:
        project = self.project
        if project.targets:
            self.add(C.TARGETS_NOT_EXPORTED, DEGRADED, f"{len(project.targets)} target(s) are evaluation criteria, not prescription "
                     "data; they are not written", "targets")
        elements, sources = self.components()
        if any(e.status == REFUSED for e in self.entries):
            return None
        if not any(e.kind == "SEQUENCE" for e in elements):
            self.refuse(C.NO_OPTICS, "the Project has no element with a SURFACE_SEQUENCE model on the axis to export", "components")
            return None
        if self.placed and (self.spatial or any(not _coaxial(project.observation_design_pose(o)) for o in project.observations or ())):
            from .placed import placed_table

            return placed_table(self, elements, sources)
        ordered = self.order(elements)
        if ordered is None:
            return None
        surfaces: list[TableSurface] = []
        mediums: list[str | None] = []
        for element in ordered:
            surfaces.extend(element.surfaces)
            mediums.extend(element.media)
        ids = list(dict.fromkeys(m for m in mediums if m is not None))
        materials = self.table_materials(ids)
        if materials is None:
            return None
        aperture = project.system_aperture
        if aperture is None:
            self.add(C.APERTURE_UNDEFINED, DEGRADED, "the Project declares no system aperture", "system_aperture")
        waves, weights, primary_index = self.spectrum(sources, aperture)
        primary = float(waves[primary_index]) if primary_index is not None else None
        stop = self.locate_stop(surfaces, aperture, primary)
        if stop is not None and aperture is not None and aperture.kind == "FLOAT_BY_STOP":
            self.float_order(ordered, surfaces[stop].element)
        if any(e.status == REFUSED for e in self.entries):
            return None
        try:
            front_z, back_z = _extent(ordered[0], True), _extent(ordered[-1], False)
        except ValueError as exc:
            self.refuse(C.ORDER_UNPROVEN, f"the extent of the end elements along the axis is not defined: {exc}", "components")
            return None
        pupil_z = self.aim_pupil(surfaces, stop, primary)
        if any(e.status == REFUSED for e in self.entries):
            return None
        field_type, points, field_ids, at_infinity, object_distance = self.fields(sources, aperture, surfaces[0].z_mm, front_z, pupil_z)
        if any(e.status == REFUSED for e in self.entries):
            return None
        image_id, image_distance, image_semi = self.image(surfaces[-1].z_mm, back_z)
        if any(e.status == REFUSED for e in self.entries):
            return None
        table_surfaces = []
        for i, surface in enumerate(surfaces):
            thickness = (_EXACT.subtract(surfaces[i + 1].z_mm, surface.z_mm) if i + 1 < len(surfaces) else image_distance)
            material = mediums[i]
            table_surfaces.append(TableSurface(**{**surface.__dict__, "thickness_mm": thickness, "material": material, "stop": i == stop}))
        if surfaces[0].z_mm != 0:
            self.add(C.FRAME_ORIGIN, DEGRADED, f"the first surface's vertex is at z = {_s(surfaces[0].z_mm)} mm in the Project frame "
                     "(origin_z_mm); a sequential file starts at its first surface, so a Project reopened from it has every position "
                     f"shifted by {_s(-surfaces[0].z_mm)} mm (the optics are unchanged)", surfaces[0].where, "nominal_pose")
        environment = project.effective_environment
        if aperture is not None:
            aperture_value = None if aperture.value is None else _d(aperture.value)
        else:
            aperture_value = None
        return SurfaceTable(
            surfaces=tuple(table_surfaces), materials=materials, origin_z_mm=surfaces[0].z_mm,
            temperature_c=Decimal(environment.temperature_c), pressure_pa=Decimal(environment.pressure_pa), air_model=environment.air_model,
            wavelengths_vacuum_nm=waves, wavelength_weights=weights, primary_wavelength_index=primary_index,
            field_type=field_type, fields=points, field_sources=field_ids, field_weights=self.field_weights(sources, field_ids),
            aperture_kind=aperture.kind if aperture is not None else None, aperture_value=aperture_value,
            object_at_infinity=at_infinity, object_distance_mm=object_distance, image_observation=image_id,
            image_semi_diameter_mm=image_semi, configuration_id=self.configuration_id, project_hash=project.content_hash())


def load(project: Any) -> ProjectDocumentV2:
    """A Project document as the contract model (``pydantic.ValidationError`` when it is not a valid v2 Project)."""

    return project if isinstance(project, ProjectDocumentV2) else parse_project_document(project)


def extract_surface_table(project: Any, *, configuration_id: str | None = None, placed: bool = True) -> tuple[SurfaceTable | None, list[ExportEntry]]:
    """The sequential surface table of a Project (placed=False for coaxial writers) and the report entries. ``project``: a
    ``ProjectDocumentV2`` or its document. ``configuration_id`` selects one of the Project's configurations, which a
    Project that declares any requires (``CONFIGURATION_REQUIRED``)."""

    entries: list[ExportEntry] = []
    try:
        document = load(project)
    except (ValidationError, TypeError, ValueError) as exc:
        entries.append(ExportEntry(C.PROJECT_INVALID, REFUSED, f"the Project is not a valid Project document: {exc}"))
        return None, entries
    if configuration_id is not None:
        try:
            document = document.configured(configuration_id)
        except KeyError:
            known = ", ".join(c.configuration_id for c in document.configurations or ()) or "none"
            entries.append(ExportEntry(C.CONFIGURATION_UNKNOWN, REFUSED, f"the Project has no configuration {configuration_id!r} "
                                       f"(configurations: {known})", "configurations", "configuration_id"))
            return None, entries
        entries.append(ExportEntry(C.CONFIGURATION_SELECTED, EXACT, f"configuration {configuration_id!r} is exported; the file "
                                   "holds that one state", configuration_id, "configurations"))
    elif document.configurations:
        known = ", ".join(c.configuration_id for c in document.configurations)
        entries.append(ExportEntry(C.CONFIGURATION_REQUIRED, REFUSED, f"the Project declares configurations ({known}); select the one "
                                   "to export or request all_configurations for ZMX", "configurations",
                                   "configuration_id"))
        return None, entries
    table = _Extraction(document, configuration_id, entries, placed).run()
    return (None if any(e.status == REFUSED for e in entries) else table), entries


__all__ = ["SCHEMA", "SCHEMA_VERSION", "SurfaceTable", "TableMaterial", "TablePhase", "TableSurface", "extract_surface_table"]
