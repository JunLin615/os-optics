"""Work beyond one imaging request: more field directions than it names, and exact pupil densities above its grid."""

from __future__ import annotations

import json

import numpy as np
import pytest

from os_optics.contracts.imaging import MAX_FIELDS, MAX_LAUNCH_GRID, ImagingRequestV1
from os_optics.local import sensor_imaging
from os_optics.results import ImagingError

from local_helpers import catalog_document
from through_focus_cases import LENS, LINES, evaluated, tilted_lens

ANGLES = np.linspace(-5.0, 5.0, MAX_FIELDS + 5).tolist()
#: The state every batch must repeat: an explicit frequency axis, weights, normalization and grid.
COMMON = {"polychromatic": True, "spectral_normalization": "TRANSMITTED_FLUX", "wavelengths_nm": [LINES[1]],
          "spectral_weights": [2.0], "launch_grid": 48, "frequencies_cyc_per_mm": [0.0, 10.0, 20.0], "psf_samples": 16, "psf_half_width_um": 25.0,
          "convergence": False, "launch_radius_beam_radii": 3.8}


def rows(report):
    """Every quantity and array of each position by the name that carries its source."""

    return [({q["quantity_id"]: q for q in p["analysis"]["quantities"]}, p["analysis"]["arrays"]) for p in report["positions"]]


def test_fields_in_batches_equal_one_analysis():
    """One request names at most 32 fields. Batches that differ in ``fields`` alone give each field the numbers it has in one analysis of
    the whole run, so the worst field of the batches is the worst field."""

    results = evaluated(tilted_lens(fields=ANGLES, lines=LINES[1:2]))
    names = [f"F{k}" for k in range(len(ANGLES))]
    asked = {"focus_offsets_mm": [0.0, 0.02], "imaging": COMMON}
    with pytest.raises(ImagingError, match="at most 32"):
        results.through_focus_imaging("sensor", {**asked, "imaging": {**COMMON, "fields": names}})
    whole = results.through_focus_imaging("sensor", asked)
    batches = [results.through_focus_imaging("sensor", {**asked, "imaging": {**COMMON, "fields": part}}) for part in (names[:MAX_FIELDS], names[MAX_FIELDS:])]
    assert sum(b["traces"]["nominal"]["rays_launched"] for b in batches) == whole["traces"]["nominal"]["rays_launched"]
    for expected, *parts in zip(rows(whole), *map(rows, batches), strict=True):
        together = [{**parts[0][k], **parts[1][k]} for k in (0, 1)]
        assert all(together[0][key] == value for key, value in expected[0].items()) and together[0].keys() == expected[0].keys()
        fields = {key: value for key, value in expected[1].items() if key.partition("#")[0] in names}
        assert len({key.partition("#")[0] for key in fields}) == len(names) and all(together[1][key] == value for key, value in fields.items())

        def worst(source):
            return min((source[1][f"{name}#poly.mtf_{axis}"][2], name, axis) for name in names for axis in ("tangential", "sagittal"))
        assert worst(together) == worst(expected)


def test_a_launch_grid_is_exact_and_its_refinement_doubles_it():
    """An odd or uneven number of rays per axis is possible and is compared with its double. More than 256 is not a launch grid."""

    assert MAX_LAUNCH_GRID == 256 and ImagingRequestV1(launch_grid=149).launch_grid == 149
    results = evaluated(tilted_lens(fields=(0.0,), lines=(587.56,)))
    for refused in (257, 700):
        with pytest.raises(ImagingError, match="launch_grid"):
            results.through_focus_imaging("sensor", {"focus_offsets_mm": [0.01], "imaging": {"launch_grid": refused}})
    report = results.through_focus_imaging("sensor", {"focus_offsets_mm": [0.01], "imaging": {
        "launch_grid": 149, "launch_radius_beam_radii": 3.8, "diffraction": False}})
    spot = next(q for q in report["positions"][0]["analysis"]["quantities"] if q["quantity_id"] == "F0#0.geometric_spot_rms_radius")
    assert spot["convergence"]["parameter"] == "launch_grid 149 doubled" and spot["convergence"]["converged"] is True


def test_sensor_imaging_takes_more_directions_and_exact_densities():
    """One sensor imaging request holds them all: the directions, uneven focus shifts and any increasing densities as stated."""

    project = json.loads(LENS.read_text(encoding="utf-8"))
    asked = {"observation_id": "sensor", "spectrum": [{"wavelength_nm": 587.56, "weight": 1.0}], "reference_wavelength_nm": 587.56,
             "fields": [{"field_id": f"F{k}", "angle_deg": abs(a), "azimuth_deg": 0.0 if a >= 0.0 else 180.0} for k, a in enumerate(ANGLES)],
             "frequencies_cyc_per_mm": [20.0], "pupil_samples": [17, 33], "sensor_shifts_mm": [-0.03, 0.0, 0.02],
             "convergence": {"mtf_absolute": 0.5, "relative_illumination_absolute": 0.5}}
    catalog = catalog_document()
    report = sensor_imaging(project, asked, catalog=catalog)
    assert len(report["fields"]) == len(ANGLES) and [p["sensor_shift_mm"] for p in report["positions"]] == [-0.03, 0.0, 0.02]
    for position in report["positions"]:
        for axis in ("meridional", "sagittal"):
            assert min(row["mtf"][0][axis]["value"] for row in position["fields"]) == position["extremes"]["mtf"][0][axis]["value"]
    # A tolerance no trace meets, so that every density is run.
    dense = sensor_imaging(project, {**asked, "fields": asked["fields"][-1:], "pupil_samples": [100, 258, 421], "sensor_shifts_mm": [0.0],
                                     "relative_illumination": False, "convergence": {"mtf_absolute": 1e-15, "relative_illumination_absolute": 0.5}}, catalog=catalog)
    assert [level["pupil_samples"] for level in dense["fields"][0]["levels"]] == [100, 258, 421]
