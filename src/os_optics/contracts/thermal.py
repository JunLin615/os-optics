"""A thermal sweep request (``thermal-sweep-request``): one design at stated temperatures.

The caller states every expansion coefficient. The Engine holds no table of them: what the request leaves out is held constant and
named in the reply (``os_optics.local.thermal``).
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field

from .base import StrictModel

THERMAL_SWEEP_VERSION: Literal["1.0"] = "1.0"

#: A linear expansion coefficient per kelvin (7.1e-6 for a crown glass, not 7.1).
Cte = Annotated[float, Field(description="Mean linear thermal expansion coefficient over the sweep, in 1/K (7.1e-6, not 7.1).")]


class ThermalSpanV1(StrictModel):
    """A spacer of its own material between two mount points: the vector from ``from_id`` to ``to_id`` expands by ``cte_per_K`` instead of
    the mount's coefficient. Each id is a component's ``instance_id``, else an observation plane's ``observation_id``."""

    from_id: str = Field(min_length=1)
    to_id: str = Field(min_length=1)
    cte_per_K: Cte


class ThermalExpansionV1(StrictModel):
    """The expansion data of a design. Everything is linear in the difference from the Project's own temperature."""

    material_cte_per_K: dict[str, Cte] = Field(default_factory=dict, description="Per optical material id: elements of it expand by it.")
    component_cte_per_K: dict[str, Cte] = Field(
        default_factory=dict, description="Per component instance id: the whole element scales by this one coefficient, whatever its materials state. "
                                          "It gives a mirror its substrate's coefficient, and a stop its plate's.")
    mount_cte_per_K: Cte | None = Field(None, description="What holds the parts apart (one barrel, bench or cell): the distances between mount points.")
    spans: tuple[ThermalSpanV1, ...] = Field((), description="Distances with a coefficient of their own, instead of the mount's.")


class ThermalFirstOrderV1(StrictModel):
    """The first-order numbers of each temperature: ``components`` to ``coaxial_tolerance`` as ``paraxial_analysis`` takes them."""

    components: tuple[str, ...] = Field(min_length=1, description="Instance ids in the order light meets them.")
    wavelength_nm: float = Field(gt=0, description="Vacuum wavelength in nm.")
    axis: Literal["X", "Y"] | None = Field(None, description="The section of a system with cylindrical surfaces.")
    source_id: str | None = Field(None, description="The source that decides the light's direction and the section axes.")
    coaxial_tolerance: dict[str, float] | None = Field(None, description="lateral_mm and tilt_rad, as paraxial_analysis takes them.")
    detector_id: str | None = Field(None, description="The component or observation plane that receives the image. It moves with its mount point.")
    object_id: str | None = Field(None, description="The component whose origin is the axial object point. Omitted: the object is at infinity.")


class ThermalEvaluationV1(StrictModel):
    """An ordinary evaluation at each temperature (``evaluate_project``)."""

    outputs: tuple[str, ...] = Field(("requirements",), min_length=1, description="Capability ids and presets. requirements assesses the declared targets.")
    exclude: tuple[str, ...] = ()
    targets: tuple[str, ...] | None = Field(None, description="The declared targets to assess. Omitted: every one the outputs assess.")


class ThermalSweepRequestV1(StrictModel):
    """Which temperatures, with which expansion data, and what to compute at each of them (module docstring)."""

    schema_version: Literal["1.0"] = THERMAL_SWEEP_VERSION
    temperatures_c: tuple[Annotated[float, Field(gt=-273.15)], ...] = Field(min_length=1, description="Temperatures of the whole design in C.")
    expansion: ThermalExpansionV1 = Field(default_factory=ThermalExpansionV1)
    first_order: ThermalFirstOrderV1 | None = None
    evaluate: ThermalEvaluationV1 | None = None
    configuration_id: str | None = Field(None, description="The configuration to sweep, of a Project that declares configurations.")
    include_projects: bool = Field(False, description="Put the Project of each temperature into the JSON reply.")


__all__ = ["THERMAL_SWEEP_VERSION", "ThermalEvaluationV1", "ThermalExpansionV1", "ThermalFirstOrderV1", "ThermalSpanV1", "ThermalSweepRequestV1"]
