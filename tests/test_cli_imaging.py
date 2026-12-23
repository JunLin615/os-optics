"""The optional imaging text view reads the arrays and qualifications of the JSON analysis."""

from __future__ import annotations

import json

import numpy as np
import pytest

from os_optics.analysis import completed, document
from os_optics.cli import main
from os_optics.cli_imaging import imaging_summary
from os_optics.contracts.analysis import Quantity
from os_optics.contracts.basis import ValidityCheck, ValueBasis


def test_focus_imaging_default_json_and_text_curves(tmp_path, capsys, real_catalog_store):
    # The small fixture catalog puts the focus lens coating outside its range on the dense pupil.
    project, run = tmp_path / "focus.json", tmp_path / "run"
    assert main(["project", "example", "--kind", "focus"]) == 0
    project.write_text(capsys.readouterr().out, encoding="utf-8")
    assert main(["project", "run", str(project), "--out-dir", str(run)]) == 0
    capsys.readouterr()
    args = ["results", "imaging", str(run), "--monitor", "focal_plane"]
    assert main(args) == 0
    default = capsys.readouterr().out
    doc = json.loads(default)
    assert default == json.dumps(doc, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
    assert main([*args, "--format", "json"]) == 0
    assert capsys.readouterr().out == default
    assert main([*args, "--format", "text"]) == 0
    lines = capsys.readouterr().out.splitlines()
    curves = [q for q in doc["quantities"] if q["values_ref"] is not None]
    assert len(lines) == len(curves) > 0
    for line, q in zip(lines, curves):
        assert line.split()[:2] == [q["quantity_id"], q["state"]]
        values = doc["arrays"][q["values_ref"]]
        axis = doc["arrays"][q["values_ref"].rsplit(".", 1)[0] + ".frequencies_cyc_per_mm"]
        assert f"{len(values)} pts" in line and f"{min(axis)}-{max(axis)} cyc/mm" in line
        for f in (50, 100):
            assert f"@{f}={np.interp(f, axis, values):.6g}" in line

    request = tmp_path / "bad.json"
    request.write_text('{"launch_grid": 3}', encoding="utf-8")
    assert main([*args, "--request", str(request), "--format", "text"]) == 1
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "IMAGING_INVALID"


def test_summary_uses_each_fields_samples_and_keeps_the_estimate_qualified():
    geometric = Quantity(
        quantity_id="A.1#0.geometric_mtf_tangential", name="geometric MTF", values_ref="A.1#0.geometric_mtf_tangential",
        state="OUT_OF_MODEL_SCOPE", reason="GEOMETRIC_REGIME_NOT_MET", message="diffraction sets the MTF here: read mtf_tangential",
        value_basis=ValueBasis(kind="ESTIMATE", validity=(ValidityCheck(parameter="opd_rms_waves", within=False),)))
    limited = Quantity(quantity_id="A.1#1.diffraction_limited_mtf_sagittal", name="reference MTF",
                       state="KNOWN", values_ref="A.1#1.diffraction_limited_mtf_sagittal")
    doc = document("IMAGING", "1", {}, completed(), quantities=(geometric, limited), arrays={
        "A.1#0.frequencies_cyc_per_mm": [75, 25, 100], geometric.values_ref: [0.6, 0.9, 0.2],
        "A.1#1.frequencies_cyc_per_mm": [50], limited.values_ref: [0.0],
    })
    before = doc.model_dump_json()
    first, second = imaging_summary(doc).splitlines()
    assert all(s in first for s in (geometric.quantity_id, geometric.state.value, geometric.reason, geometric.message,
                                    "ESTIMATE", "25-100 cyc/mm", "@50=0.75", "@100=0.2"))
    assert "1 pt" in second and "@50=0" in second and "@100" not in second
    assert doc.model_dump_json() == before


@pytest.mark.parametrize("axis, values", [
    ([60, 80], [0.6, 0.4]),  # no extrapolation
    ([0, 75, 100], [1.0, None, None]),  # no interpolation across unresolved samples
    ([0, 50, 100], [1.0, None, None]),  # no value at an unresolved sample
])
def test_summary_omits_samples_outside_the_resolved_range(axis, values):
    q = Quantity(quantity_id="A#0.mtf_sagittal", name="MTF", state="KNOWN", values_ref="A#0.mtf_sagittal")
    doc = document("IMAGING", "1", {}, completed(), quantities=(q,),
                   arrays={"A#0.frequencies_cyc_per_mm": axis, q.values_ref: values})
    text = imaging_summary(doc)
    assert f"{len(values)} pts" in text and "cyc/mm" in text and "@" not in text


def test_complex_transfer_samples_interpolate_as_pairs_and_keep_missing_points():
    ref = "S.light#poly.otf_sagittal"
    q = Quantity(quantity_id=ref, name="OTF", state="KNOWN", values_ref=ref)
    doc = document("IMAGING", "1", {}, completed(), quantities=(q,), arrays={
        "S.light#poly.frequencies_cyc_per_mm": [110, 25, 120, 75, 95],
        ref: [[0.1, -0.2], [0.0, 0.5], None, [-0.5, -0.25], None],
    })
    before = doc.model_dump_json()
    line = imaging_summary(doc)
    assert "5 pts, 25-120 cyc/mm, @50=(-0.25,0.125)" in line and "@100" not in line
    assert doc.model_dump_json() == before


def test_focal_field_pixels_are_counted_once_without_an_mtf_axis():
    q = Quantity(quantity_id="electric_irradiance_maps", name="irradiance", state="KNOWN", values_ref="maps")
    image = [[0, 1, 0], [1, 2, 1]]
    maps = {"x_um": [0, 1, 2], "y_um": [0, 1], "planes": [
        {"z_um": 0, "electric_irradiance_W_per_um2": image, "axial_flux_W_per_um2": image}]}
    doc = document("FOCAL_FIELD", "1", {}, completed(), quantities=(q,), arrays={"maps": maps})
    line = imaging_summary(doc)
    assert q.quantity_id in line and "6 pts" in line and "cyc/mm" not in line and "@" not in line


def test_a_selection_without_arrays_points_to_the_complete_analysis():
    q = Quantity(quantity_id="A.field", name="field", state="NOT_APPLICABLE", reason="FIELD_NOT_A_BEAM_SOURCE")
    text = imaging_summary(document("IMAGING", "1", {}, completed(), quantities=(q,)))
    assert "--format json" in text and "@" not in text
