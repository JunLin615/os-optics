"""Identity of one sequential prescription and the native Project from which it was extracted."""

from __future__ import annotations

from typing import Any

from .._vendor.shared_contracts.common.osc1 import osc1_digest
from .._vendor.shared_contracts.optical_design import ProjectDocumentV2
from .errors import PrescriptionErrorCode as E, refuse
from .export_report import REFUSED
from .surface_table import SurfaceTable, extract_surface_table, load


def _optical_data(value: Any) -> Any:
    """Ignore descriptive text while retaining the named grade, source edition, physics and interval limits."""
    if isinstance(value, dict):
        return {key: _optical_data(item) for key, item in value.items() if key not in {"display_name", "basis"}}
    if isinstance(value, list):
        return [_optical_data(item) for item in value]
    return value


def _identity(table: SurfaceTable, project: ProjectDocumentV2) -> dict[str, str | None]:
    # The read-back projection alone omits the dispersion coefficients. Equal n_d and V_d do not guarantee that
    # two materials agree at the operating wavelengths, nor do they establish equal transmittance or thermal behavior.
    data = table.optics()
    data["materials"] = [_optical_data(material.definition) for material in table.materials]
    coating_ids = {surface.coating_id for surface in table.surfaces if surface.coating_id}
    data["coatings"] = [_optical_data(coating.model_dump(mode="json", exclude_none=True))
                        for coating in project.model_coatings or () if coating.coating_id in coating_ids]
    return {"prescription_hash": osc1_digest(data), "configuration_id": table.configuration_id,
            "project_hash": project.content_hash() if table.configuration_id is not None else table.project_hash}


def prescription_identity(project: Any, *, configuration_id: str | None = None) -> dict[str, str | None]:
    """Identify one coaxial prescription and the entire source Project using the existing OSC1 digest.

    The prescription includes the selected state's ordered surface table, field and wavelength data, aperture,
    environment and the used material and coating definitions. It ignores the absolute axial origin, component
    names, unused definitions and evaluation targets. It is an exact identity, not a tolerance comparison or a
    digest of the original input file. An unrepresentable Project raises ``PrescriptionImportError``.
    """
    table, entries = extract_surface_table(project, configuration_id=configuration_id)
    if table is None:
        raise refuse(E.PROJECT_INVALID, "; ".join(f"{e.code.value}: {e.detail}" for e in entries if e.status == REFUSED))
    return _identity(table, load(project))


__all__ = ["prescription_identity"]
