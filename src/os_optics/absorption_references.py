"""Family comparisons only. These published reference points never populate a material or a Project budget."""

from __future__ import annotations

import math

from .units import MM_PER_CM

_UMICORE = (
    "https://web.archive.org/web/20161130171542id_/http://eom.umicore.com:80/en/materials/library/"
    "brochuresAndMarketingMaterial/show_GermaniumOpticsBrochure.pdf#page=5"
)

# Source wavelength in nm and absorption in inverse centimetres. No interpolation across rows.
_REFERENCES = {
    "Si": (
        ("Crystran silicon", None, "listed", {3000: 0.01}, "https://www.crystran.co.uk/optical-materials/silicon-si/"),
        ("CRYSTAL GmbH IR silicon", None, "listed", {5000: 0.01},
         "https://crystal-gmbh.com/shared/downloads/datenblaetter/optics_de/Silizium_Silicon_Si.pdf#page=1"),
    ),
    "Ge": (
        ("Umicore Standard Optical Grade Ge", 25, "typical", {3000: 0.0047, 4000: 0.0047, 5000: 0.0051}, _UMICORE),
        ("Umicore Standard Optical Grade Ge", 25, "maximum", {3000: 0.010, 4000: 0.010, 5000: 0.010}, _UMICORE),
    ),
    "ZnSe": (("MolTech CVD ZnSe", None, "listed", {3800: 0.0004}, "https://www.mt-berlin.com/frames_cryst/descriptions/znse.htm"),),
}


def absorption_references(family: str, wavelength_nm: float, thickness_mm: float | None) -> list[dict]:
    """Evaluate absorption alone at the source's own temperature, possibly unspecified."""
    rows = []
    for grade, temperature, statistic, points, source in _REFERENCES.get(family, ()):
        if wavelength_nm not in points:
            continue
        alpha = points[wavelength_nm]
        row = {"grade": grade, "source": source, "source_temperature_c": temperature, "wavelength_nm": wavelength_nm,
               "absorption_per_cm": alpha, "statistic": statistic}
        if thickness_mm is not None:
            row["thickness_mm"] = thickness_mm
            row["absorption_only_transmittance"] = math.exp(-alpha * thickness_mm / MM_PER_CM)
            row["transmittance_statistic"] = "lower_bound" if statistic == "maximum" else statistic
        rows.append(row)
    return rows
