"""One design at other temperatures: the expanded Project, and a sweep of its first-order numbers and requirements.

``project_at_temperature(project, temperature_c, expansion)`` returns the Project a design becomes when all of it is brought from
the Project's own temperature ``T0`` (``environment.temperature_c``, 20 C unless stated) to ``temperature_c``. It is an ordinary
Project: save it, inspect it, run it. ``thermal_sweep(project, request)`` does so for a list of temperatures and computes at each
one what the request asks for. Every temperature keeps its own numbers, problems and requirements. No verdict joins them.

What changes with ``dT = temperature_c - T0``. Every length of a body of coefficient ``a`` is multiplied by ``s = 1 + a dT``.

* Index. The Project's environment takes the new temperature at the same pressure: materials with thermo-optic data or a
  temperature law, and the air around the elements, are evaluated there by the ordinary compilation.
* Element. A body of one material scales uniformly about its frame origin: vertex positions, radii, clear apertures, edges, Zernike, XY,
  biconic and toroidal lengths, facets, a grating's period, the
  depth and normalization radius of a diffractive relief. Conic constants and angles stay. The coefficient of ``r^p`` in
  an even asphere scales by ``s^(1 - p)``. A gradient-index profile stretches with its rod.
* Cemented element of several materials. Each glass keeps its own thickness coefficient. The surface two glasses share takes the
  mean of their coefficients (``cemented_surfaces`` lists them); bending from the mismatch and stress are not modelled. Mechanical
  edges scale by the largest factor of the element, so they still hold the clear apertures. The outer body is derived anew.
* Mount. The mount holds every component at its frame origin, the point its pose places: the S1 vertex of a lens, the reflecting
  vertex of a mirror. The vectors between these points, and to the observation planes, scale with the mount's coefficient, or with
  that of a ``span``. Glass grows from that point, so an air gap changes by the mount's growth less the glass's. The same holds
  inside an element with air gaps and for the members of a ``COMPOUND`` unit, whose cell is taken as part of the mount.
  Orientations stay.
* Mirror, stop and any element without a stated body material: their coefficient is ``component_cte_per_K``.

What the request states no coefficient for keeps its size, and a material without thermo-optic data keeps its index.
``held_constant`` names each of them. Also constant: coatings, stated retardances and rotations, declared focal lengths, sources,
detector pixels, modulators, nonlinear crystals (which state their own temperature), absorption, an entrance pupil's stated
diameter and the pressure.

A catalog product whose glass expands is no longer that product: its component uses a declared copy of its model
(``declared_copies``). At ``dT = 0`` the Project is returned unchanged.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Context, Decimal, localcontext
from typing import Any

from pydantic import ValidationError

from .._vendor.shared_contracts.common.decimal_string import decimal_to_string
from .._vendor.shared_contracts.design_catalog import JoinedBodiesModelV1
from .._vendor.shared_contracts.optical_design import ProjectDocumentV2
from ..catalog_copy import material_conflict
from ..contracts.thermal import ThermalExpansionV1, ThermalFirstOrderV1, ThermalSweepRequestV1
from ..optics.materials.physics import material_point
from .catalog import load_project
from .compile import environment_air, select_model, surrounding_index
from .configurations import configured_project
from .declared import MODEL_ID_MAX_LENGTH, declared_copy, default_model_id
from .errors import LocalRunError
from .evaluate import EvaluationSession
from .paraxial import ParaxialError, _add, _dot, _local_z
from .patterns import project_directory
from .run import project_catalog

THERMAL_SWEEP_INVALID = "THERMAL_SWEEP_INVALID"
REQUEST_INVALID = "THERMAL_REQUEST_INVALID"
ID_UNKNOWN = "THERMAL_ID_UNKNOWN"
#: One rigid body of materials that expand differently: state the component's own coefficient.
MIXED_BODY = "THERMAL_MIXED_BODY"
#: A catalog part's material or coating clashes with one the Project declares under the same id.
COPY_CONFLICT = "THERMAL_COPY_CONFLICT"
#: The expanded design is not a valid Project (an air gap that closes, for example): a problem of that temperature alone.
GEOMETRY_INVALID = "THERMAL_GEOMETRY_INVALID"
DETECTOR_UNREACHED = "THERMAL_DETECTOR_UNREACHED"

RESERVED = ("AIR", "VACUUM")
#: Model keys in mm that are not lengths of the body: declared optical data, rating conditions and validity limits.
NOT_BODY_LENGTHS = frozenset({"focal_length_mm", "beam_diameter_mm", "max_beam_radius_mm"})
#: Lengths of the body stated in other units: a grating's period, the depth of a diffractive relief.
OTHER_BODY_LENGTHS = frozenset({"period_nm", "depth_um"})
#: Model kinds that keep their stated dimensions.
RIGID_KINDS = {"MODULATOR": "its pixels and drive are stated data", "NONLINEAR_CRYSTAL": "it states its own temperature and poling expansion"}
#: No solid expands linearly by a tenth: a larger strain is a coefficient in other units (7.1 for 7.1e-6).
STRAIN_LIMIT = Decimal("0.1")
#: Lengths are exact products: a scaled body stays similar to the original to the last digit.
EXACT = Context(prec=60)
ROUNDED = Context(prec=28)
#: The axis counts as parallel to the detector plane below this cosine.
GRAZING_COSINE = 1e-9
#: ``|C s + D|`` below which the image of a finite object lies at infinity.
IMAGE_AT_INFINITY = 1e-15


class ThermalError(ValueError):
    """A sweep that cannot be made as asked: ``problems`` (each ``{"code", "message", "location"}``)."""

    def __init__(self, problems: Sequence[Mapping[str, Any]]) -> None:
        super().__init__("; ".join(p["message"] for p in problems))
        self.problems = tuple(dict(p) for p in problems)

    def as_dict(self) -> dict[str, Any]:
        return {"code": THERMAL_SWEEP_INVALID, "problems": list(self.problems)}


def _refuse(code: str, message: str, location: str | None = None) -> ThermalError:
    return ThermalError([{"code": code, "message": message, "location": location}])


@dataclass(frozen=True)
class ThermalProject:
    """``project`` at ``temperature_c``, and what the expansion assumed (module docstring)."""

    temperature_c: float
    reference_temperature_c: float
    project: ProjectDocumentV2
    held_constant: tuple[dict[str, Any], ...] = ()
    cemented_surfaces: tuple[dict[str, Any], ...] = ()
    declared_copies: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class ThermalState:
    """One temperature of a sweep. ``evaluation`` is the ordinary ``Evaluation`` of ``project``; ``problems`` say what this temperature
    could not answer (``stage``: ``EXPANSION``, ``FIRST_ORDER`` or ``EVALUATION``)."""

    temperature_c: float
    project: ProjectDocumentV2 | None
    first_order: dict[str, Any] | None = None
    evaluation: Any = None
    problems: tuple[dict[str, Any], ...] = ()

    @property
    def answered(self) -> bool:
        return not self.problems

    def as_dict(self, *, include_project: bool = False) -> dict[str, Any]:
        return {"temperature_c": self.temperature_c, "project_hash": None if self.project is None else self.project.content_hash(),
                "first_order": self.first_order, "problems": [dict(p) for p in self.problems],
                **({"project": self.project.payload()} if include_project and self.project is not None else {})}


@dataclass(frozen=True)
class ThermalSweep:
    """The answer of ``thermal_sweep``: ``states`` in the order asked, ``reference`` the first-order numbers at the Project's own
    temperature, against which the shifts are taken."""

    reference_temperature_c: float
    reference: dict[str, Any] | None
    expansion: ThermalExpansionV1
    held_constant: tuple[dict[str, Any], ...]
    cemented_surfaces: tuple[dict[str, Any], ...]
    declared_copies: tuple[dict[str, Any], ...]
    states: tuple[ThermalState, ...]
    include_projects: bool = False
    configuration_id: str | None = None
    #: The light the first-order numbers belong to, at the Project's own temperature (``paraxial_analysis``' ``light_direction``).
    light_direction: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        """The JSON reply. The evaluations are objects of ``states``; the JSON API adds their replies."""

        return {**({} if self.configuration_id is None else {"configuration_id": self.configuration_id}),
                "reference": {"temperature_c": self.reference_temperature_c, "first_order": self.reference},
                "light_direction": self.light_direction,
                "expansion": self.expansion.model_dump(mode="json"), "held_constant": [dict(r) for r in self.held_constant],
                "cemented_surfaces": [dict(r) for r in self.cemented_surfaces], "declared_copies": [dict(r) for r in self.declared_copies],
                "conventions": dict(CONVENTIONS),
                "temperatures": [s.as_dict(include_project=self.include_projects) for s in self.states]}


CONVENTIONS = {
    "expansion": "each length of a body times 1 + CTE (T - T_reference), T_reference the Project's own temperature",
    "mount_points": "the mount holds each component at its frame origin (its pose): the S1 vertex of a lens, the reflecting vertex of a mirror. "
                    "Vectors between these points and to the observation planes expand with the mount or their span",
    "cemented_surfaces": "a surface two glasses share expands with the mean of their coefficients; stress and bending are not modelled",
    "index": "materials with thermo-optic data and the surrounding air are evaluated at the temperature, at the Project's pressure",
    "efl_mm": "relative to the surrounding air at that temperature, as paraxial_analysis states it",
    "image_distance_mm": "from the last exit vertex along the light to the paraxial image of the object (at infinity: the rear focal point, bfl_mm)",
    "light_direction": "the direction of the light at the first listed component, which every first-order number follows; rule ASSUMED: no source "
                       "of the Project decides it (notes), so it is taken from the order of the components: name source_id in first_order to fix "
                       "it. A temperature whose light differs states its own light_direction",
    "detector_distance_mm": "from the last exit vertex along the axis to the detector's plane, which moves with its mount point",
    "defocus_mm": "image_distance_mm - detector_distance_mm: positive when the image lies beyond the detector",
    "shifts": "each *_shift_mm is the value at this temperature less the value at the reference temperature",
}


# ------------------------------------------------------------------------------------------------ expansion of one model


def _times(value: Any, scale: Decimal) -> Any:
    """Every number of ``value`` (decimal strings, or floats of a pose) times ``scale``."""

    if isinstance(value, (list, tuple)):
        return [_times(v, scale) for v in value]
    if isinstance(value, str):
        return decimal_to_string(Decimal(value) * scale)
    return value if value is None else float(Decimal(str(value)) * scale)


def _powers(values: Sequence[str], scale: Decimal, exponents: Callable[[int], int]) -> list[str]:
    with localcontext(ROUNDED):
        return [decimal_to_string(Decimal(v) * scale ** exponents(k)) for k, v in enumerate(values)]


def _scaled(node: Any, scale: Decimal) -> Any:
    """A model document whose body is ``scale`` times as large: every ``*_mm`` length, a grating's ``period_nm`` and
    a relief's ``depth_um`` times ``scale``, every ``*_per_mm`` divided by it, polynomial coefficients by their power. An unchanged body keeps its document to the letter."""

    if scale == 1:
        return node
    if isinstance(node, list):
        return [_scaled(v, scale) for v in node]
    if not isinstance(node, dict):
        return node
    out = {}
    for key, value in node.items():
        if key in NOT_BODY_LENGTHS:
            out[key] = value
        elif key == "odd_aspheric_coefficients":
            out[key] = _powers(value, scale, lambda k: -2 - 2 * k)
        elif key == "aspheric_coefficients":  # (on r^4, r^6, ...)
            out[key] = _powers(value, scale, lambda k: -3 - 2 * k)
        elif key == "y_terms":  # (a toroid's section: on y^2, y^4, ...)
            out[key] = _powers(value, scale, lambda k: -1 - 2 * k)
        elif key.endswith("_per_mm"):
            with localcontext(ROUNDED):
                out[key] = _times(value, 1 / scale)
        elif key.endswith("_mm") or key in OTHER_BODY_LENGTHS:
            out[key] = _times(value, scale)
        else:
            out[key] = _scaled(value, scale)
    return out


def _media(physics: Mapping[str, Any]) -> list[str]:
    """The materials a model's body is made of."""

    named = [*physics.get("media", ()), *(physics.get(k) for k in ("medium", "medium_positive_z", "medium_negative_z")),
             *(s.get(k) for s in physics.get("surfaces", ()) for k in ("medium_front", "medium_back"))]
    return list(dict.fromkeys(m for m in named if m is not None and m not in RESERVED))


@dataclass
class _Expander:
    """The expansion of one Project document by ``dT`` (module docstring)."""

    document: dict[str, Any]
    expansion: ThermalExpansionV1
    delta: Decimal
    catalog: Any
    held: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)
    cemented: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)
    copies: list[dict[str, Any]] = field(default_factory=list)
    gradients: dict[str, Decimal] = field(default_factory=dict)
    #: ``(model id, the component's own coefficient)`` -> the id its expanded model has in the new Project
    variants: dict[tuple[str, str | None], str] = field(default_factory=dict)
    #: catalog SKU -> the id of its declared copy
    copied: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.models = {m["model_id"]: m for m in self.document.get("optical_models", ())}
        self.materials = {m["material_id"]: m for m in self.document.get("model_materials", ())}
        self.new_models: dict[str, dict[str, Any]] = {}
        self.mount = self.scale(self.expansion.mount_cte_per_K, "expansion.mount_cte_per_K")

    def scale(self, cte: float | None, where: str) -> Decimal:
        if cte is None:
            return Decimal(1)
        strain = Decimal(str(cte)) * self.delta
        if abs(strain) >= STRAIN_LIMIT:
            raise _refuse(REQUEST_INVALID, f"{where} is {cte:g} per K, a length change of {float(strain):.3g} over {float(self.delta):g} K: "
                          "coefficients are per kelvin (7.1e-6, not 7.1)", where)
        return 1 + strain

    def hold(self, kind: str, name: str, owner: str | None, reason: str) -> None:
        row = self.held.setdefault((kind, name), {"kind": kind, "id": name, "components": [], "reason": reason})
        if owner is not None and owner not in row["components"]:
            row["components"].append(owner)

    def material(self, material_id: str, owner: str) -> Decimal:
        cte = self.expansion.material_cte_per_K.get(material_id)
        if cte is None:
            self.hold("MATERIAL_EXPANSION", material_id, owner, "the request states no expansion coefficient for it: its elements keep their size")
        return self.scale(cte, f"expansion.material_cte_per_K.{material_id}")

    def index(self, material: Any, owner: str) -> None:
        """Name a material whose index does not follow the temperature."""

        read = material.get if isinstance(material, Mapping) else lambda key: getattr(material, key, None)
        law = read("dispersion")
        kind = law["kind"] if isinstance(law, Mapping) else law.kind
        if read("thermo_optic") is None and kind != "TEMPERATURE_SELLMEIER":
            self.hold("MATERIAL_INDEX", read("material_id"), owner, "it states no thermo-optic data: its absolute index stays that of its source")

    # -------------------------------------------------------------------------------------------- models

    def physics(self, physics: dict[str, Any], owner: str, override: float | None) -> dict[str, Any]:
        """The model document at the new temperature. ``owner``: its component (with the member of a unit)."""

        kind = physics["model_kind"]
        if kind in RIGID_KINDS:
            self.hold("COMPONENT_DIMENSIONS", owner, owner, f"a {kind} model keeps its stated dimensions: {RIGID_KINDS[kind]}")
            return physics
        if kind in ("IDEAL_THIN_LENS", "TABULATED_THIN_LENS"):
            self.hold("DECLARED_FOCAL_LENGTH", owner, owner, "a thin lens states its focal length as data, with no temperature law")
        for surface in physics.get("surfaces", ()):
            if "design_wavelength_nm" in ((surface.get("diffractive") or {}).get("relief") or {}):
                self.hold("DIFFRACTIVE_RELIEF", f"{owner}/{surface['surface_id']}", owner, "its relief is stated by its design wavelength, for which it "
                          "stays blazed at every temperature: state its depth_um to let the depth expand")
        media = _media(physics)
        if override is not None:
            scale = self.scale(override, f"expansion.component_cte_per_K.{owner}")
            for material_id in media:
                self.gradient(material_id, scale)
            return _scaled(physics, scale)
        if kind == "SURFACE_SEQUENCE":
            return self.sequence(physics, owner)
        if not media:
            self.hold("COMPONENT_DIMENSIONS", owner, owner, f"its {kind} model names no body material: state its coefficient in component_cte_per_K")
            return physics
        scales = {m: self.material(m, owner) for m in media}
        if len(set(scales.values())) > 1:
            raise self.mixed(owner, scales)
        scale = next(iter(scales.values()))
        for material_id in media:
            self.gradient(material_id, scale)
        return _scaled(physics, scale)

    def mixed(self, owner: str, names: Any) -> ThermalError:
        return _refuse(MIXED_BODY, f"{owner} joins {', '.join(sorted(names))}, which expand differently, in one rigid body whose faces must keep meeting. "
                       "State one coefficient for the whole element in component_cte_per_K", f"component {owner}")

    def gradient(self, material_id: str, scale: Decimal) -> None:
        """A gradient-index medium stretches with its rod. The profile belongs to the material, so its rods share one factor."""

        material = self.materials.get(material_id)
        if material is None or not (material.get("gradient") or material.get("axial_gradient")):
            return
        if self.gradients.setdefault(material_id, scale) != scale:
            raise _refuse(MIXED_BODY, f"the gradient-index material {material_id} is used by elements that expand differently: its profile stretches with "
                          "the rod, so declare one material per element", f"model_materials {material_id}")

    def sequence(self, physics: dict[str, Any], owner: str) -> dict[str, Any]:
        surfaces, media = physics["surfaces"], physics.get("media", [])
        sides = [[m for m in media[max(0, k - 1):k + 1] if m not in RESERVED] for k in range(len(surfaces))]
        scales = {m: self.material(m, owner) for m in dict.fromkeys(m for s in sides for m in s)}
        for material_id, scale in scales.items():
            self.gradient(material_id, scale)
        of_surface = []
        for surface, glasses in zip(surfaces, sides, strict=True):
            if not glasses:
                name = owner if len(surfaces) == 1 else f"{owner}/{surface['surface_id']}"
                self.hold("COMPONENT_DIMENSIONS", name, owner, "no body material is stated behind this surface: state the component's coefficient in component_cte_per_K")
            of_surface.append(sum((scales[g] for g in glasses), Decimal(0)) / len(glasses) if glasses else Decimal(1))
            if len(set(glasses)) == 2:
                ctes = [self.expansion.material_cte_per_K.get(g) or 0.0 for g in glasses]
                self.cemented[(owner, surface["surface_id"])] = {"component": owner, "surface_id": surface["surface_id"], "materials": glasses,
                                                                 "cte_per_K": sum(ctes) / 2}
        if media and any(m in RESERVED for m in media):
            self.mounted(owner)
        # each glass body is held at its first vertex, its glasses follow one another from there
        old = [Decimal(s["vertex_z_mm"]) for s in surfaces]
        new: list[Decimal] = []
        for k, z in enumerate(old):
            glass = media[k - 1] if k else None
            new.append(z * self.mount if glass is None or glass in RESERVED else new[-1] + (z - old[k - 1]) * scales[glass])
        # the frame origin stays the mount point of the whole element, also where it lies inside a glass
        shift = next((new[k] - old[k] * scales[g] for k, g in enumerate(media) if g not in RESERVED and old[k] <= 0 <= old[k + 1]), Decimal(0))
        if len(set(of_surface) | set(scales.values()) | ({self.mount} if any(m in RESERVED for m in media) else set())) == 1:
            return _scaled(physics, of_surface[0])  # (one factor throughout: a similar body)
        largest = max(of_surface)
        out = {k: v for k, v in physics.items() if k not in ("surfaces", "edge_radius_mm", "edge_half_widths_mm")}
        out["surfaces"] = []
        for surface, scale, z in zip(surfaces, of_surface, new, strict=True):
            edges = {k: _times(surface[k], largest) for k in ("edge_radius_mm", "edge_half_widths_mm") if k in surface}
            out["surfaces"].append({**_scaled(surface, scale), "vertex_z_mm": decimal_to_string(z - shift), **edges})
        out.update({k: _times(physics[k], largest) for k in ("edge_radius_mm", "edge_half_widths_mm") if k in physics})
        return out

    def mounted(self, owner: str) -> None:
        if self.expansion.mount_cte_per_K is None:
            self.hold("MOUNT", "mount", owner, "the request states no mount_cte_per_K: distances between mount points that no span covers stay")

    def unit(self, model: dict[str, Any], owner: str, override: float | None) -> dict[str, Any]:
        """A COMPOUND unit: its members expand as elements of their own, held in the unit frame by the mount."""

        physics = model["model"]
        cell = self.mount if override is None else self.scale(override, f"expansion.component_cte_per_K.{owner}")
        members, scales = [], [cell]
        for member in physics["members"]:
            inner = self.models[member["model_id"]]
            who = f"{owner}/{member['member_id']}"
            media = _media(inner["model"])
            if override is not None:
                scales.append(cell)
            elif media and inner["model"]["model_kind"] not in RIGID_KINDS:
                scales += [self.material(material_id, who) for material_id in media]
            else:
                scales.append(Decimal(1))
            members.append({**_scaled(member, cell), "model_id": self.variant(member["model_id"], who, override)})
        if override is None and len(members) > 1:
            self.mounted(owner)
        joints = physics.get("joints")
        if joints:
            glass = set(scales[1:])
            if len(glass) > 1:
                raise self.mixed(owner, {m for member in physics["members"] for m in _media(self.models[member["model_id"]]["model"])})
            cell = next(iter(glass))  # (joined faces stay in contact: the unit is one body of one coefficient)
            members = [{**_scaled(old, cell), "model_id": new["model_id"]} for old, new in zip(physics["members"], members, strict=True)]
            scales = [cell]
        out = {**physics, **_scaled({k: v for k, v in physics.items() if k in ("envelope", "ports")}, max(scales)), "members": members}
        if min(scales) != max(scales):
            out["envelope"] = _padded(out["envelope"], max(scales) - min(scales))
        return {**model, "model": out, **({"frame": _scaled(model["frame"], cell)} if "frame" in model else {})}

    def variant(self, model_id: str, owner: str, override: float | None) -> str:
        """The id of ``model_id`` expanded with ``override``. The first variant keeps the id; a component with its own coefficient that shares
        a model with others gets one of its own."""

        key = (model_id, None if override is None else repr(override))
        model = self.models[model_id]
        if model["model"]["model_kind"] == "COMPOUND":
            expanded = self.unit(model, owner, override)
        else:
            expanded = {**model, "model": self.physics(model["model"], owner, override)}
            if expanded["model"] is not model["model"]:
                expanded.update(self.outside(model, expanded["model"], override))
        if key not in self.variants:
            name = model_id if model_id not in self.new_models else self.free(model_id)
            self.variants[key] = name
            expanded["model"] = {k: v for k, v in expanded["model"].items() if k != "paraxial"}  # (stated for the reference temperature)
            self.new_models[name] = {**expanded, "model_id": name}
        return self.variants[key]

    def outside(self, model: dict[str, Any], physics: dict[str, Any], override: float | None) -> dict[str, Any]:
        """The frame's ports and the outer body of a declared model. An element of one coefficient scales as a whole; the body of a mixed
        one is left out, and the runtime derives it from the surfaces."""

        scales = {self.scale(override, "")} if override is not None else {
            self.scale(self.expansion.material_cte_per_K.get(m), "") for m in _media(model["model"])} | (
            {self.mount} if any(m in RESERVED for m in model["model"].get("media", ())) else set())
        if len(scales) > 1:
            return {"design_geometry": None}
        scale = next(iter(scales), Decimal(1))
        return {k: _scaled(model[k], scale) for k in ("frame", "design_geometry") if k in model}

    def free(self, model_id: str) -> str:
        taken = {*self.models, *self.new_models}
        return next(name for k in range(2, len(taken) + 3) if (name := f"{model_id[:MODEL_ID_MAX_LENGTH - 5]}-{k}") not in taken)

    # -------------------------------------------------------------------------------------------- components

    def component(self, component: dict[str, Any]) -> None:
        owner = component["instance_id"]
        override = self.expansion.component_cte_per_K.get(owner)
        if "optical_model_id" in component:
            model = self.models[component["optical_model_id"]]
            inner = [self.models[m["model_id"]] for m in model["model"].get("members", ())]
            for material_id in dict.fromkeys(m for part in (model, *inner) for m in _media(part["model"])):
                self.index(self.materials[material_id], owner)
            component["optical_model_id"] = self.variant(component["optical_model_id"], owner, override)
        elif "product" in component:
            self.product(component, owner, override)
        elif override is not None:
            raise _refuse(REQUEST_INVALID, f"component_cte_per_K names {owner!r}, a {component['optical_role']} without an optical model: "
                          "it only moves with its mount point", f"expansion.component_cte_per_K.{owner}")

    def product(self, component: dict[str, Any], owner: str, override: float | None) -> None:
        """A catalog product: kept where nothing of it expands, else replaced by a declared copy of its model."""

        sku = component["product"]["optical_sku"]
        product = self.catalog.get(sku)
        if product is None:  # (the lowering refuses it with its own code)
            return
        published = select_model(product, None)
        for material_id in published.material_ids() if hasattr(published, "material_ids") else ():
            if (material := self.catalog.material(material_id)) is not None:
                self.index(material, owner)
        if isinstance(published, JoinedBodiesModelV1):
            self.hold("COMPONENT_DIMENSIONS", owner, owner, f"{sku} is a product of joined bodies, which has no declared copy to expand")
            return
        model, materials, coatings = declared_copy(product, self.catalog)
        payload = model.model_dump(mode="json", by_alias=True, exclude_none=True)
        ratings = product.specifications.power_ratings
        if ratings:
            payload["power_ratings"] = [r.model_dump(mode="json", by_alias=True, exclude_none=True) for r in ratings]
        if self.physics(payload["model"], owner, override) == payload["model"]:
            return
        if sku not in self.copied:
            name = default_model_id(sku)
            self.copied[sku] = name = name if name not in self.models else self.free(name)
            self.models[name] = {**payload, "model_id": name}
            for kind, items in (("model_materials", materials), ("model_coatings", coatings)):
                self.add(kind, [i.model_dump(mode="json", by_alias=True, exclude_none=True) for i in items], owner)
        component["optical_model_id"] = self.variant(self.copied[sku], owner, override)
        component.pop("product")
        component["custom_part"] = {"custom_part_key": sku, "description": f"{sku} at another temperature than its catalog model states"}
        self.copies.append({"instance_id": owner, "optical_sku": sku, "optical_model_id": component["optical_model_id"]})

    def add(self, kind: str, items: list[dict[str, Any]], owner: str) -> None:
        """Add the materials or coatings of a catalog copy to the Project, or share the ones it already declares."""

        id_key = "material_id" if kind == "model_materials" else "coating_id"
        present = {item[id_key]: item for item in self.document.get(kind, ())}
        for item in items:
            known = present.get(item[id_key])
            if known is None:
                self.document.setdefault(kind, []).append(item)
                if kind == "model_materials":
                    self.materials[item[id_key]] = item
                continue
            conflict = material_conflict(known, item) if kind == "model_materials" else (None if known == item else "another coating of the same id")
            if conflict:
                raise _refuse(COPY_CONFLICT, f"{owner} needs a declared copy of its catalog model, whose {id_key} {item[id_key]} the Project already "
                              f"declares differently ({conflict}): rename the Project's", f"{kind} {item[id_key]}")

    # -------------------------------------------------------------------------------------------- positions

    def moved(self, points: dict[tuple[str, str], Sequence[float]]) -> dict[tuple[str, str], list[float]]:
        """The mount points at the new temperature: scaled about the design origin by the mount, but the end of a span, which keeps the
        span's own coefficient from its start."""

        def key(name: str, k: int) -> tuple[str, str]:
            found = next((p for p in (("component", name), ("observation", name)) if p in points), None)
            if found is None:
                raise _refuse(ID_UNKNOWN, f"spans names {name!r}, which is no component and no observation plane in the design frame", f"expansion.spans[{k}]")
            return found

        spans = {}
        for k, span in enumerate(self.expansion.spans):
            start, end = key(span.from_id, k), key(span.to_id, k)
            if end in spans:
                raise _refuse(REQUEST_INVALID, f"two spans end at {span.to_id!r}: a mount point is held from one side", f"expansion.spans[{k}]")
            spans[end] = (start, self.scale(span.cte_per_K, f"expansion.spans[{k}].cte_per_K"))
        done: dict[tuple[str, str], list[Decimal]] = {}

        def place(point: tuple[str, str], chain: tuple[tuple[str, str], ...]) -> list[Decimal]:
            if point in done:
                return done[point]
            if point in chain:
                raise _refuse(REQUEST_INVALID, f"the spans through {point[1]!r} form a loop", "expansion.spans")
            here = [Decimal(str(v)) for v in points[point]]
            if point in spans:
                start, scale = spans[point]
                origin = place(start, (*chain, point))
                done[point] = [o + (h - Decimal(str(s))) * scale for o, h, s in zip(origin, here, points[start], strict=True)]
            else:
                done[point] = [h * self.mount for h in here]
            return done[point]

        placed = {point: [float(v) for v in place(point, ())] for point in points}
        if sum(point not in spans for point in points) > 1:
            for point in points:
                if point not in spans:
                    self.mounted(point[1])
        return placed

    def positions(self) -> None:
        document = self.document
        nominal = {("component", c["instance_id"]): c["nominal_pose"]["position_mm"] for c in document["components"]}
        free = [o for o in document.get("observations", ()) if "device_instance_id" not in o]
        attached = {o["observation_id"] for o in document.get("observations", ())} - {o["observation_id"] for o in free}
        nominal.update({("observation", o["observation_id"]): o["pose"]["position_mm"] for o in free})
        moved = self.moved(nominal)
        for o in document.get("observations", ()):
            if o["observation_id"] in attached and any(o["pose"]["position_mm"]):
                self.mounted(o["observation_id"])
        for configuration in document.get("configurations", ()):
            poses = {("component", o["instance_id"]): o["nominal_pose"] for o in configuration.get("component_poses", ())}
            planes = configuration.get("observation_poses", ())
            poses.update({("observation", o["observation_id"]): o["pose"] for o in planes if o["observation_id"] not in attached})
            state = self.moved({**nominal, **{k: p["position_mm"] for k, p in poses.items()}})
            for point, pose in poses.items():
                pose["position_mm"] = state[point]
            for o in planes:
                if o["observation_id"] in attached:
                    o["pose"]["position_mm"] = _times(o["pose"]["position_mm"], self.mount)
            self.follow(configuration, {k: v for k, v in state.items() if k not in poses and v != moved[k]})
            self.aperture(configuration)
        for component in document["components"]:
            component["nominal_pose"]["position_mm"] = moved[("component", component["instance_id"])]
        for o in document.get("observations", ()):
            o["pose"]["position_mm"] = (_times(o["pose"]["position_mm"], self.mount) if o["observation_id"] in attached
                                        else moved[("observation", o["observation_id"])])
        self.aperture(document)

    def follow(self, configuration: dict[str, Any], shifted: dict[tuple[str, str], list[float]]) -> None:
        """Parts a configuration does not pose but that hang on a span from one it moves."""

        components = {c["instance_id"]: c["nominal_pose"] for c in self.document["components"]}
        planes = {o["observation_id"]: o["pose"] for o in self.document.get("observations", ())}
        for (kind, name), position in shifted.items():
            pose = {**(components if kind == "component" else planes)[name], "position_mm": position}
            row = {"instance_id": name, "nominal_pose": pose} if kind == "component" else {"observation_id": name, "pose": pose}
            configuration.setdefault("component_poses" if kind == "component" else "observation_poses", []).append(row)

    def aperture(self, owner: dict[str, Any]) -> None:
        aperture = owner.get("system_aperture")
        if aperture is None:
            return
        if "stop_surface_id" in aperture:  # (the stop's own surface is the aperture: an earlier snapshot of its image is stale)
            aperture.pop("entrance_pupil_z_mm", None)
            aperture.pop("entrance_pupil_radius_mm", None)
        elif "entrance_pupil_z_mm" in aperture:
            aperture["entrance_pupil_z_mm"] = _times(aperture["entrance_pupil_z_mm"], self.mount)
            self.hold("SYSTEM_APERTURE", aperture["kind"], None, "the stated aperture value is a requirement of the design; its pupil plane moves with the mount")

    # -------------------------------------------------------------------------------------------- the whole document

    def expand(self, temperature: Decimal, environment: dict[str, Any]) -> dict[str, Any]:
        for component in self.document["components"]:
            self.component(component)
        self.positions()
        if self.new_models:
            declared = [m["model_id"] for m in self.document.get("optical_models", ())]
            unused = {m: self.models[m] for m in declared if m not in self.new_models}
            order = [*declared, *(m for m in self.new_models if m not in declared)]
            self.document["optical_models"] = [{k: v for k, v in (self.new_models.get(m) or unused[m]).items() if v is not None} for m in order]
        for material in self.document.get("model_materials", ()):
            scale = self.gradients.get(material["material_id"])
            if scale is not None and "gradient" in material:
                material["gradient"] = _scaled(material["gradient"], scale)
            if scale is not None and "axial_gradient" in material:  # (a_k on z^k)
                profile = material["axial_gradient"]
                profile["index_terms"] = _powers(profile["index_terms"], scale, lambda k: -1 - k)
        self.document["environment"] = {**environment, "temperature_c": decimal_to_string(temperature)}
        return self.document


def _padded(envelope: dict[str, Any], strain: Decimal) -> dict[str, Any]:
    """A unit's envelope with room for members that grow differently: larger by ``strain`` of its size on every side."""

    if envelope["kind"] == "CYLINDER":
        low, high = Decimal(envelope["z_min_mm"]), Decimal(envelope["z_max_mm"])
        pad = strain * max(high - low, Decimal(envelope["diameter_mm"]))
        return {**envelope, "diameter_mm": decimal_to_string(Decimal(envelope["diameter_mm"]) + 2 * pad),
                "z_min_mm": decimal_to_string(low - pad), "z_max_mm": decimal_to_string(high + pad)}
    if envelope["kind"] == "BOX":
        half = [Decimal(v) for v in envelope["half_extents_mm"]]
        return {**envelope, "half_extents_mm": [decimal_to_string(h + 2 * strain * max(half)) for h in half]}
    vertices = [[Decimal(c) for c in v] for v in envelope["vertices_mm"]]
    centre = [sum(c) / len(vertices) for c in zip(*vertices, strict=True)]
    with localcontext(ROUNDED):
        return {**envelope, "vertices_mm": [[decimal_to_string(m + (c - m) * (1 + 2 * strain)) for c, m in zip(v, centre, strict=True)] for v in vertices]}


def _published_media(catalog: Any, sku: str) -> tuple[str, ...]:
    """The materials of a catalog product's model (none for a product the catalog does not hold: the lowering refuses it)."""

    product = catalog.get(sku)
    model = None if product is None else select_model(product, None)
    return model.material_ids() if hasattr(model, "material_ids") else ()


def _check_ids(document: ProjectDocumentV2, expansion: ThermalExpansionV1, catalog: Any) -> None:
    components = {c.instance_id for c in document.components}
    materials = {m.material_id for m in document.model_materials or ()}
    for component in document.components:
        if component.product is not None:
            materials |= set(_published_media(catalog, component.product.optical_sku))
    problems = [{"code": ID_UNKNOWN, "message": f"the Project has no {what} {name!r}{hint}", "location": f"expansion.{where}.{name}"}
                for where, what, known, stated, hint in (
                    ("component_cte_per_K", "component", components, expansion.component_cte_per_K, ""),
                    ("material_cte_per_K", "material", materials, expansion.material_cte_per_K, f"; its materials are {', '.join(sorted(materials)) or 'none'}"))
                for name in stated if name not in known]
    if problems:
        raise ThermalError(problems)


def _contract_message(exc: ValidationError) -> str:
    return "; ".join(f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()[:3])


def project_at_temperature(project: Any, temperature_c: float | str, expansion: Any = None, *, catalog: Any = None) -> ThermalProject:
    """``project`` brought from its own temperature to ``temperature_c`` (module docstring). ``expansion``: a ``ThermalExpansionV1`` or its
    JSON. ``project`` and ``catalog`` as ``lower_project`` takes them; every configuration of a Project that declares some is expanded.
    At the Project's own temperature ``project`` is returned unchanged.

    Raises ``ThermalError`` for expansion data that does not fit the Project and ``LocalRunError`` for a document that is no Project."""

    document = load_project(project)
    try:
        data = expansion if isinstance(expansion, ThermalExpansionV1) else ThermalExpansionV1.model_validate(expansion or {})
        temperature = Decimal(str(temperature_c))
    except ValidationError as exc:
        raise _refuse(REQUEST_INVALID, _contract_message(exc), "expansion") from None
    except ArithmeticError:
        raise _refuse(REQUEST_INVALID, f"temperature_c is a number, not {temperature_c!r}", "temperature_c") from None
    if not temperature.is_finite() or temperature <= Decimal("-273.15"):
        raise _refuse(REQUEST_INVALID, "temperature_c is a finite temperature above absolute zero", "temperature_c")
    environment = document.effective_environment
    reference = Decimal(environment.temperature_c)
    release = project_catalog(document, catalog)
    _check_ids(document, data, release)
    with localcontext(EXACT):
        expander = _Expander(copy.deepcopy(document.payload()), data, temperature - reference, release)
        payload = expander.expand(temperature, environment.model_dump(mode="json"))
    result = document
    if temperature != reference:
        try:
            result = ProjectDocumentV2.model_validate(payload)
        except ValidationError as exc:
            raise _refuse(GEOMETRY_INVALID, f"at {float(temperature):g} C the expanded design is not a valid Project: {_contract_message(exc)}") from None
    return ThermalProject(float(temperature), float(reference), result, tuple(expander.held.values()), tuple(expander.cemented.values()),
                          tuple(expander.copies))


# ------------------------------------------------------------------------------------------------ the sweep


def _plane_of(document: ProjectDocumentV2, name: str, where: str) -> tuple[Any, Any]:
    """``(origin, normal)`` in the design frame of the component ``name``, else of the observation plane ``name``."""

    components = {c.instance_id: c.nominal_pose for c in document.components}
    pose = components.get(name)
    if pose is None:
        plane = next((o for o in document.observations if o.observation_id == name), None)
        if plane is None:
            raise _refuse(ID_UNKNOWN, f"the Project has no component or observation plane {name!r}", where)
        pose = plane.pose if plane.device_instance_id is None else components[plane.device_instance_id].compose(plane.pose)
    return tuple(float(v) for v in pose.position_mm), _local_z(pose.quaternion_wxyz)


def _first_order(session: EvaluationSession, document: ProjectDocumentV2, asked: ThermalFirstOrderV1) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(the first-order numbers, the light they belong to)``."""

    request = asked.model_dump(mode="json", exclude={"detector_id", "object_id"}, exclude_none=True)
    reply = session.paraxial_analysis(document, request)
    system, path = reply["system"], reply["axis_path"]
    row: dict[str, Any] = {"wavelength_nm": asked.wavelength_nm, "refractive_indices": _indices(session, document, asked),
                           **{k: system[k] for k in ("efl_mm", "bfl_mm", "ffd_mm")}}
    image = system["bfl_mm"]
    if asked.object_id is not None:
        point, _normal = _plane_of(document, asked.object_id, "first_order.object_id")
        distance = _dot(_add(tuple(system["input_plane_mm"]), point, -1.0), tuple(path[0]["direction"]))
        (a, b), (c, d) = system["abcd"]
        slope = c * distance + d
        image = None if abs(slope) < IMAGE_AT_INFINITY else -(a * distance + b) / slope
        row["object_distance_mm"] = distance
    row["image_distance_mm"] = image
    if asked.detector_id is not None:
        point, normal = _plane_of(document, asked.detector_id, "first_order.detector_id")
        out = tuple(path[-1]["direction"])
        if abs(_dot(out, normal)) < GRAZING_COSINE:
            raise _refuse(DETECTOR_UNREACHED, f"the axis behind the last listed component runs along the plane of {asked.detector_id!r}: list every mirror on the way",
                          "first_order.detector_id")
        row["detector_distance_mm"] = _dot(_add(point, tuple(system["output_plane_mm"]), -1.0), normal) / _dot(out, normal)
        row["defocus_mm"] = None if image is None else image - row["detector_distance_mm"]
    return row, reply["light_direction"]


def _indices(session: EvaluationSession, document: ProjectDocumentV2, asked: ThermalFirstOrderV1) -> dict[str, float | None]:
    """The absolute index of the air and of the listed components' materials at this temperature (``None``: not available there)."""

    temperature = float(document.effective_environment.temperature_c)
    declared = {m.material_id: m for m in document.model_materials or ()}
    models = {m.model_id: m for m in document.optical_models or ()}
    catalog = session.catalog
    found: dict[str, Any] = {}
    for component in document.components:
        if component.instance_id not in asked.components:
            continue
        if component.optical_model_id is not None:
            model = models[component.optical_model_id]
            parts = [model, *(models[m.model_id] for m in getattr(model.model, "members", ()))]
            found.update({m: declared[m] for part in parts for m in part.material_ids()})
        elif component.product is not None:
            found.update({m: catalog.material(m) for m in _published_media(catalog, component.product.optical_sku)})
    return {"AIR": surrounding_index(environment_air(document.effective_environment), asked.wavelength_nm),
            **{name: material_point(found[name], asked.wavelength_nm, temperature_c=temperature).n_abs for name in sorted(found)}}


def _with_shifts(row: dict[str, Any], reference: Mapping[str, Any]) -> dict[str, Any]:
    shifts = {}
    for key, name in (("efl_mm", "efl_shift_mm"), ("bfl_mm", "bfl_shift_mm"), ("defocus_mm", "focus_shift_mm")):
        if key in row:
            shifts[name] = None if row[key] is None or reference[key] is None else row[key] - reference[key]
    return {**row, **shifts}


def _problems(stage: str, problems: Any) -> tuple[dict[str, Any], ...]:
    """Problem rows of a ``LocalRunError`` (records), a ``ParaxialError`` or a ``ThermalError`` (dictionaries)."""

    rows = [p if isinstance(p, Mapping) else {"code": p.code.value, "message": p.message, "location": p.location} for p in problems]
    return tuple({"stage": stage, "code": r["code"], "message": r["message"], "location": r.get("location")} for r in rows)


def thermal_sweep(project: Any, request: Any, *, catalog: Any = None, pattern_files: Any = None, pattern_dir: Any = None) -> ThermalSweep:
    """The design at every temperature of ``request`` (a ``ThermalSweepRequestV1`` or its JSON; module docstring).

    Each ``ThermalState`` holds the Project of its temperature (``project``), with ``first_order`` its first-order numbers and their
    shifts from the Project's own temperature, and with ``evaluate`` its ordinary ``Evaluation`` (``evaluation``: its own status,
    requirements and issues). A temperature that cannot be computed, for instance outside a material's stated range, says why in
    ``problems`` and leaves the others standing. ``pattern_files`` / ``pattern_dir`` (default: the directory of a Project given as a file
    path): where the evaluations read the Project's ``FILE`` modulator patterns (``local/patterns.py``).

    Raises ``ThermalError`` for a request that does not fit the Project (also when the first-order numbers do not exist at the Project's
    own temperature, which the shifts need), ``LocalRunError`` for a document that is no Project and ``EvaluationPlanError`` for outputs
    that cannot be planned."""

    try:
        asked = request if isinstance(request, ThermalSweepRequestV1) else ThermalSweepRequestV1.model_validate(request)
    except ValidationError as exc:
        raise _refuse(REQUEST_INVALID, _contract_message(exc), "request") from None
    if len(set(asked.temperatures_c)) != len(asked.temperatures_c):
        raise _refuse(REQUEST_INVALID, "temperatures_c lists a temperature twice", "temperatures_c")
    document = configured_project(project, asked.configuration_id)
    if document.configurations:
        raise _refuse(REQUEST_INVALID, "the Project declares configurations: name the one to sweep in configuration_id "
                      f"({', '.join(c.configuration_id for c in document.configurations)})", "configuration_id")
    catalog = project_catalog(document, catalog)  # (loaded once for every temperature)
    session = EvaluationSession(catalog=catalog, pattern_files=pattern_files,
                                pattern_dir=pattern_dir if pattern_dir is not None else project_directory(project))
    home = project_at_temperature(document, document.effective_environment.temperature_c, asked.expansion, catalog=catalog)
    reference = light = None
    if asked.first_order is not None:
        try:
            reference, light = _first_order(session, document, asked.first_order)
        except ParaxialError as exc:
            raise ThermalError(exc.problems) from None
    states = [_state(session, document, temperature, asked, reference, light, catalog) for temperature in asked.temperatures_c]
    # what the expansion assumed is the same at every temperature but the reference, where no catalog part needs a copy
    record = next((made for _state_row, made in states if made is not None and made.temperature_c != home.temperature_c), home)
    return ThermalSweep(home.temperature_c, reference, asked.expansion, record.held_constant, record.cemented_surfaces, record.declared_copies,
                        tuple(row for row, _made in states), asked.include_projects, asked.configuration_id, light)


def _state(session: EvaluationSession, document: ProjectDocumentV2, temperature: float, asked: ThermalSweepRequestV1,
           reference: Mapping[str, Any] | None, light: Mapping[str, Any] | None, catalog: Any) -> tuple[ThermalState, ThermalProject | None]:
    try:
        made = project_at_temperature(document, temperature, asked.expansion, catalog=catalog)
    except ThermalError as exc:
        if exc.problems[0]["code"] != GEOMETRY_INVALID:
            raise
        return ThermalState(temperature, None, problems=_problems("EXPANSION", exc.problems)), None
    first_order, evaluation, problems = None, None, ()
    if asked.first_order is not None and reference is not None:
        try:
            row, own_light = _first_order(session, made.project, asked.first_order)
            first_order = {**_with_shifts(row, reference), **({} if own_light == light else {"light_direction": own_light})}
        except (ParaxialError, ThermalError, LocalRunError) as exc:
            problems += _problems("FIRST_ORDER", exc.problems)
    if asked.evaluate is not None:
        try:
            evaluation = session.evaluate(made.project, asked.evaluate.outputs, asked.evaluate.exclude, asked.evaluate.targets)
        except LocalRunError as exc:
            problems += _problems("EVALUATION", exc.problems)
    return ThermalState(temperature, made.project, first_order, evaluation, problems), made


__all__ = ["CONVENTIONS", "ThermalError", "ThermalProject", "ThermalState", "ThermalSweep", "project_at_temperature", "thermal_sweep"]
