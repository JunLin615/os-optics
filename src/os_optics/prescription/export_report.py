"""The entries of a prescription export report, shared by the SurfaceTable extraction and every writer.

Each entry says what happened to one feature of the Project on its way into the target artifact:

* ``EXACT``: the artifact states the feature as the Project does (the entry says how, where a convention converts it);
* ``DEGRADED``: the artifact states a valid approximation; ``detail`` names the affected field and the consequence;
* ``REFUSED``: the target cannot state the feature without changing the optical meaning, so the artifact is withheld.

``{"code", "status", "where", "field", "detail"}``: ``code`` is a stable ``ExportCode``; ``where`` names the component,
surface (``component/surface``), material, source or observation; ``field`` the Project field concerned. A report's
status is its worst entry; an artifact with a ``REFUSED`` entry is never written.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

EXACT = "EXACT"
DEGRADED = "DEGRADED"
REFUSED = "REFUSED"
STATUSES = (EXACT, DEGRADED, REFUSED)
_RANK = {EXACT: 0, DEGRADED: 1, REFUSED: 2}

#: The error code of the JSON API envelope of an export that could not start (invalid options).
PRESCRIPTION_EXPORT_INVALID = "PRESCRIPTION_EXPORT_INVALID"


class ExportCode(StrEnum):
    """Stable codes of export report entries (``docs/engine/PRESCRIPTION_EXPORT.md`` describes each)."""

    # Input and selection
    OPTIONS_INVALID = "OPTIONS_INVALID"
    FORMAT_UNSUPPORTED = "FORMAT_UNSUPPORTED"
    PROJECT_INVALID = "PROJECT_INVALID"
    CONFIGURATION_REQUIRED = "CONFIGURATION_REQUIRED"
    CONFIGURATION_UNKNOWN = "CONFIGURATION_UNKNOWN"
    CONFIGURATION_SELECTED = "CONFIGURATION_SELECTED"
    # Components and order
    NO_OPTICS = "NO_OPTICS"
    NON_COAXIAL_POSE = "NON_COAXIAL_POSE"
    ORDER_UNPROVEN = "ORDER_UNPROVEN"
    MODEL_KIND_UNSUPPORTED = "MODEL_KIND_UNSUPPORTED"
    COMPOUND_UNSUPPORTED = "COMPOUND_UNSUPPORTED"
    REFLECTION_UNSUPPORTED = "REFLECTION_UNSUPPORTED"
    PRODUCT_UNSUPPORTED = "PRODUCT_UNSUPPORTED"
    COMPONENT_NOT_OPTICAL = "COMPONENT_NOT_OPTICAL"
    FRAME_ORIGIN = "FRAME_ORIGIN"
    SPACING_UNREPRESENTABLE = "SPACING_UNREPRESENTABLE"
    # Surfaces and apertures
    SURFACE_TYPE_UNREPRESENTABLE = "SURFACE_TYPE_UNREPRESENTABLE"
    APERTURE_UNREPRESENTABLE = "APERTURE_UNREPRESENTABLE"
    EDGE_AS_OPAQUE_RIM = "EDGE_AS_OPAQUE_RIM"
    COATING_NOT_EXPORTED = "COATING_NOT_EXPORTED"
    DIFFRACTIVE_RELIEF_NOT_EXPORTED = "DIFFRACTIVE_RELIEF_NOT_EXPORTED"
    # Materials
    VACUUM_GAP_UNSUPPORTED = "VACUUM_GAP_UNSUPPORTED"
    GRIN_UNSUPPORTED = "GRIN_UNSUPPORTED"
    MATERIAL_UNREPRESENTABLE = "MATERIAL_UNREPRESENTABLE"
    GLASS_CATALOG_NAME = "GLASS_CATALOG_NAME"
    MATERIAL_DETAIL_NOT_EXPORTED = "MATERIAL_DETAIL_NOT_EXPORTED"
    MODEL_GLASS = "MODEL_GLASS"
    MODEL_GLASS_CONSTANT = "MODEL_GLASS_CONSTANT"
    PRIVATE_GLASS = "PRIVATE_GLASS"
    MATERIAL_DEFINED_IN_FILE = "MATERIAL_DEFINED_IN_FILE"
    COATING_CATALOG_NAME = "COATING_CATALOG_NAME"
    COATING_DEFINED_IN_FILE = "COATING_DEFINED_IN_FILE"
    # System data
    APERTURE_UNDEFINED = "APERTURE_UNDEFINED"
    STOP_UNDETERMINED = "STOP_UNDETERMINED"
    PUPIL_CLIPPED = "PUPIL_CLIPPED"
    STOP_LOCATED = "STOP_LOCATED"
    SOURCE_UNSUPPORTED = "SOURCE_UNSUPPORTED"
    FIELDS_UNDETERMINED = "FIELDS_UNDETERMINED"
    FIELD_ANGLE_ROUNDED = "FIELD_ANGLE_ROUNDED"
    FIELD_WEIGHTS_INVALID = "FIELD_WEIGHTS_INVALID"
    FIELD_WEIGHTS_UNKNOWN = "FIELD_WEIGHTS_UNKNOWN"
    FIELD_AIM_NOT_EXPORTED = "FIELD_AIM_NOT_EXPORTED"
    WAVELENGTHS_UNDETERMINED = "WAVELENGTHS_UNDETERMINED"
    WAVELENGTH_AIR_CONVERTED = "WAVELENGTH_AIR_CONVERTED"
    WAVELENGTH_AIR_ROUNDED = "WAVELENGTH_AIR_ROUNDED"
    ENVIRONMENT_ROUNDED = "ENVIRONMENT_ROUNDED"
    ENVIRONMENT_UNREPRESENTABLE = "ENVIRONMENT_UNREPRESENTABLE"
    WAVELENGTH_UNREPRESENTABLE = "WAVELENGTH_UNREPRESENTABLE"
    FIELDS_NOT_EXPORTED = "FIELDS_NOT_EXPORTED"
    WAVELENGTHS_NOT_EXPORTED = "WAVELENGTHS_NOT_EXPORTED"
    SYSTEM_APERTURE_NOT_EXPORTED = "SYSTEM_APERTURE_NOT_EXPORTED"
    VALID_BAND_NOT_EXPORTED = "VALID_BAND_NOT_EXPORTED"
    OBSERVATION_AMBIGUOUS = "OBSERVATION_AMBIGUOUS"
    IMAGE_NOT_STATED = "IMAGE_NOT_STATED"
    IMAGE_DETAIL_NOT_EXPORTED = "IMAGE_DETAIL_NOT_EXPORTED"
    TARGETS_NOT_EXPORTED = "TARGETS_NOT_EXPORTED"
    # Read-back
    READBACK_FAILED = "READBACK_FAILED"
    DESCRIPTION_CHANGED = "DESCRIPTION_CHANGED"
    READBACK_DIFFERS = "READBACK_DIFFERS"


@dataclass(frozen=True)
class ExportEntry:
    """One report entry (module docstring)."""

    code: ExportCode
    status: str
    detail: str
    where: str | None = None
    field: str | None = None

    def as_dict(self) -> dict[str, str | None]:
        return {"code": self.code.value, "status": self.status, "where": self.where, "field": self.field, "detail": self.detail}


def worst(entries) -> str:
    """The status of a set of entries: its worst one (``EXACT`` when empty)."""

    return max((e.status for e in entries), key=_RANK.__getitem__, default=EXACT)


def refused(entries) -> list[ExportEntry]:
    return [e for e in entries if e.status == REFUSED]


__all__ = ["DEGRADED", "EXACT", "PRESCRIPTION_EXPORT_INVALID", "REFUSED", "STATUSES", "ExportCode", "ExportEntry", "refused", "worst"]
