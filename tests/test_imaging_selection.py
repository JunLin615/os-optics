"""What an imaging document says about lines outside the plane and wavelengths supplied by the caller."""

from __future__ import annotations

import json

import pytest

from os_optics.analysis import settings_hash
from os_optics.cli import main as cli_main
from os_optics.contracts.analysis import AnalysisResultV1
from os_optics.local import json_api, run_optical_project
from os_optics.results import ImagingError, load_run

from declared_helpers import declared_component
from local_helpers import ALONG_X, plane, project, run, source
from test_diffraction_grating import grating, run as run_grating
from test_imaging import _hyperbolic, _lens_project
from test_spectral_line_identity import _lines

GRID = {"launch_grid": 16, "convergence": False, "diffraction": False}
D_LINE = 587.5618
F_LINE = 486.1327


def _lens() -> dict:
    doc = _lens_project(_hyperbolic(8.0, 75.0, D_LINE), 1.0, (2.5,))
    doc["observations"][0]["aperture"]["radius_mm"] = 2.0
    return doc


def test_default_field_beyond_the_aperture_and_an_unmatched_request_survive_every_reader(tmp_path, capsys):
    directory = tmp_path / "run"
    run_optical_project(_lens(), output_dir=str(directory))
    results = load_run(directory)
    (hit,) = results._observation("image").outside_active_area
    assert hit.uv_mm == pytest.approx((3.2745, 0.0), abs=1e-4)
    request = {**GRID, "fields": None, "wavelengths_nm": [587.0, D_LINE]}
    doc = results.imaging("image", request)
    assert doc.execution.complete and doc.identity.physical.settings_hash == settings_hash(doc.settings)
    assert {q.scope.source_id for q in doc.quantities} == {"SRC"}
    assert doc.arrays["omitted_fields"] == [{
        "reason": "OUTSIDE_ACTIVE_AREA", "line_id": "FIELD1#0", "source_id": "FIELD1", "spectral_index": 0,
        "wavelength_nm": D_LINE, "observation_id": "image", "path_id": "FIELD1#0", "crossing_index": 0,
        "uv_mm": list(hit.uv_mm), "miss_distance_mm": pytest.approx(hit.uv_mm[0] - 2.0),
    }]
    assert doc.arrays["unmatched_wavelengths"] == [{
        "reason": "WAVELENGTH_NOT_MATCHED", "wavelength_nm": 587.0, "nearest_line_id": "SRC#0", "nearest_wavelength_nm": D_LINE,
    }]
    default = results.imaging("image", GRID)
    assert default.quantities == doc.quantities and default.arrays["omitted_fields"] == doc.arrays["omitted_fields"]
    assert "unmatched_wavelengths" not in default.arrays
    # A named source is retraced even when the original run has no arrival on the active area.
    named = results.imaging("image", {**GRID, "fields": ["FIELD1"]})
    assert "omitted_fields" not in named.arrays and "FIELD1#0.rays" in named.arrays
    encoded = doc.model_dump_json(by_alias=True)
    assert encoded == results.imaging("image", request).model_dump_json(by_alias=True)
    assert AnalysisResultV1.model_validate_json(encoded) == doc
    old = json.loads(encoded)
    del old["arrays"]["unmatched_wavelengths"], old["arrays"]["omitted_fields"]
    assert AnalysisResultV1.model_validate(old).quantities == doc.quantities
    path = tmp_path / "request.json"
    path.write_text(json.dumps(request), encoding="utf-8")
    assert cli_main(["results", "imaging", str(directory), "--monitor", "image", "--request", str(path)]) == 0
    assert json.loads(capsys.readouterr().out) == json.loads(encoded)
    files = {p.name: p.read_bytes() for p in directory.iterdir() if p.is_file()}
    reply = json_api.run_results(files, {"kind": "imaging", "monitor": "image", "request": request})
    assert reply["result"] == json.loads(encoded)


def test_polychromatic_omissions_preserve_the_required_line_checks():
    results = load_run(run(_lens()))
    options = {"polychromatic": True, "launch_grid": 32, "psf_half_width_um": 55, "psf_samples": 64}
    doc = results.imaging("image", {**options, "wavelengths_nm": [D_LINE]})
    (off,) = doc.arrays["omitted_fields"]
    assert off["line_id"] == "FIELD1#0" and off["reason"] == "OUTSIDE_ACTIVE_AREA"
    assert "unmatched_wavelengths" not in doc.arrays
    assert any(q.quantity_id.startswith("SRC#poly.") for q in doc.quantities)
    with pytest.raises(ImagingError) as error:
        results.imaging("image", {**options, "wavelengths_nm": [D_LINE, 587.0]})
    assert error.value.code == "IMAGING_INVALID"


def test_filtering_clipped_spectral_lines_keeps_identity_and_one_hit_per_line():
    src = source("off.v#1:2", position=(-20.0, 4.0, 0.0))
    _lines(src["source_model"], (F_LINE, D_LINE))
    src["source_model"]["polarization"] = {"kind": "UNPOLARIZED"}
    results = load_run(run(project([src], [plane("image", (10.0, 0.0, 0.0), radius_mm=2.0)])))
    assert len(results._observation("image").outside_active_area) == 4
    assert [r["spectral_index"] for r in results.imaging("image").arrays["omitted_fields"]] == [0, 1]
    typo = results.imaging("image", {"wavelengths_nm": [587.0]})
    assert "omitted_fields" not in typo.arrays and typo.arrays["unmatched_wavelengths"][0]["nearest_wavelength_nm"] == D_LINE
    doc = results.imaging("image", {"wavelengths_nm": [D_LINE + 1e-6, D_LINE + 1.01e-6]})
    assert doc.execution.complete and not doc.quantities
    (item,) = doc.arrays["omitted_fields"]
    assert (item["source_id"], item["line_id"], item["spectral_index"], item["wavelength_nm"]) == ("off.v#1:2", "off.v#1:2#1", 1, D_LINE)
    assert item["path_id"] == "off.v#1:2#1" and item["crossing_index"] == 0
    (unmatched,) = doc.arrays["unmatched_wavelengths"]
    assert unmatched["wavelength_nm"] == D_LINE + 1.01e-6 and unmatched["nearest_line_id"] == item["line_id"]
    assert "omitted_fields" not in results.imaging("image", {"crossing_index": 1}).arrays
    exact = results.imaging("image", {"wavelengths_nm": [F_LINE]})
    assert "unmatched_wavelengths" not in exact.arrays
    assert [item["wavelength_nm"] for item in exact.arrays["omitted_fields"]] == [F_LINE]


def test_a_dispersed_beam_with_one_arrival_is_retraced_only_at_the_requested_lines():
    # Grating order +1 lands at y = 17.69 mm (F) and 21.49 mm (d). Only d reaches the 2 mm disc.
    src = source(position=(-100.0, 0.0, 0.0), waist_mm=0.5)
    _lines(src["source_model"], (F_LINE, D_LINE))
    optic = declared_component("G", "other_optical", "g", (0.0, 0.0, 0.0), ALONG_X)
    planes = [plane("image", (120.0, 21.5, 0.0), radius_mm=2.0), plane("off", (130.0, 45.0, 0.0), radius_mm=2.0)]
    results = load_run(run_grating([src, optic], planes, [grating(mode="TRANSMISSION", density="300", orders=(1,))]))
    obs = results._observation("image")
    assert [a.beam.wavelength_nm for a in obs.arrivals] == [D_LINE]
    assert [hit.path_id for hit in obs.outside_active_area] == ["SRC#0.0"]
    for wavelengths in ([D_LINE], [F_LINE, D_LINE]):
        doc = results.imaging("image", {**GRID, "wavelengths_nm": wavelengths})
        assert {q.scope.wavelength_nm for q in doc.quantities} == set(wavelengths)
        assert "omitted_fields" not in doc.arrays and "unmatched_wavelengths" not in doc.arrays
    # Both spectral lines miss the second plane, regardless of which lines reached the first one.
    (hit,) = results.imaging("off", {"wavelengths_nm": [D_LINE]}).arrays["omitted_fields"]
    assert (hit["observation_id"], hit["line_id"], hit["path_id"]) == ("off", "SRC#1", "SRC#1.0")


def test_unmatched_wavelengths_keep_request_order_and_respect_named_fields():
    results = load_run(run(project([source("A", wavelength_nm=590.0), source("B", wavelength_nm=584.0)],
                                   [plane("image", (100.0, 0.0, 0.0))])))
    doc = results.imaging("image", {"wavelengths_nm": [600.0, 587.0, 600.0]})
    assert doc.execution.complete and not doc.quantities
    rows = doc.arrays["unmatched_wavelengths"]
    assert [(r["wavelength_nm"], r["nearest_line_id"]) for r in rows] == [(600.0, "A#0"), (587.0, "B#0"), (600.0, "A#0")]
    named = results.imaging("image", {"fields": ["A"], "wavelengths_nm": [584.0]})
    assert named.arrays["unmatched_wavelengths"][0]["nearest_wavelength_nm"] == 590.0
    empty = results.imaging("image", {"fields": ["missing"], "wavelengths_nm": [584.0]})
    assert empty.quantity("missing.field").reason == "FIELD_NOT_A_BEAM_SOURCE"
    assert empty.arrays["unmatched_wavelengths"] == [{
        "reason": "WAVELENGTH_NOT_MATCHED", "wavelength_nm": 584.0, "nearest_line_id": None, "nearest_wavelength_nm": None,
    }]


@pytest.mark.parametrize("selection, paths", [
    ({"wavelengths_nm": [587.0, D_LINE]}, ("RETRACED", "NOMINAL", "RETRACED")),  # FIELD1 could reach the displaced plane
    ({"fields": ["SRC"], "wavelengths_nm": [587.0, D_LINE]}, ("SHARED", "NOMINAL", "SHARED")),
])
def test_a_displaced_plane_states_its_own_omissions(selection, paths):
    doc, request = _lens(), {**GRID, **selection}
    report = load_run(run(doc)).through_focus_imaging("image", {"focus_offsets_mm": [-30.0, 0.0, 0.05], "imaging": request})
    assert tuple(p["execution"]["path"] for p in report["positions"]) == paths
    for position in report["positions"]:
        there = _lens()
        there["observations"][0]["pose"]["position_mm"][0] += position["focus_offset_mm"]
        fresh = load_run(run(there)).imaging("image", request).model_dump(mode="json", by_alias=True)
        shown = position["analysis"]["arrays"]
        for note in ("omitted_fields", "unmatched_wavelengths"):
            assert shown.get(note) == fresh["arrays"].get(note)
        # 30 mm nearer the lens, the second field falls inside the area and is analysed.
        assert ("omitted_fields" in shown) == ("fields" not in selection and position["focus_offset_mm"] != -30.0)
        assert [q["quantity_id"] for q in position["analysis"]["quantities"]] == [q["quantity_id"] for q in fresh["quantities"]]


def test_a_sample_s_emission_is_not_an_imaging_field(monkeypatch):
    """A fluorescence sample's sampled rays are among the run's paths (``S#0.0``, ... at 680 nm), but the imaging analysis traces
    the beam sources alone (``imaging_trace.trace_fields`` keeps no emitter). Asked for, the sample is a field that is not a beam
    source, as an unknown id is, in the imaging analysis and at every position of a through-focus one; a default through-focus
    analysis probes only beam sources for the rays that may reach a displaced plane."""

    from os_optics.results import through_focus

    from test_ghost_completeness import sample_behind_a_plate_run

    results = sample_behind_a_plate_run()
    assert any(path.source_id == "S" for path in results.result.paths)
    refused = [("S.field", "NOT_APPLICABLE", "FIELD_NOT_A_BEAM_SOURCE")]
    for request in ({**GRID, "fields": ["S"]}, {**GRID, "fields": ["S"], "polychromatic": True, "diffraction": True}):
        # before: S#0.field UNKNOWN / NO_ARRIVAL (its 680 nm line selected); polychromatic, an IMAGING_INVALID error
        doc = results.imaging("sample_plane", request)
        assert [(q.quantity_id, q.state.value, q.reason) for q in doc.quantities] == refused
    report = results.through_focus_imaging("sample_plane", {"focus_offsets_mm": [0.0, 0.05], "imaging": {**GRID, "fields": ["S"]}})
    for position in report["positions"]:
        assert [(q["quantity_id"], q["state"], q["reason"]) for q in position["analysis"]["quantities"]] == refused
    probed: list[str] = []
    bundle = through_focus._Traces.bundle

    def spy(self, source, *args):
        probed.append(source)
        return bundle(self, source, *args)

    monkeypatch.setattr(through_focus._Traces, "bundle", spy)
    default = results.through_focus_imaging("sample_plane", {"focus_offsets_mm": [0.0, 0.05], "imaging": GRID})
    assert set(probed) == {"SRC"}
    for position in default["positions"]:
        assert {q["scope"]["source_id"] for q in position["analysis"]["quantities"]} == {"SRC"}


def test_a_beam_source_is_named_by_its_source_id_not_its_instance_id():
    """A beam source's paths, the lowered scene's sources and the dense trace carry ``source.source_id``
    (``scene.lower._lower_source``), which may differ from the component's instance id (``builders.laser(..., source_id=...)``).
    The imaging analysis keys its beam sources on that id: the component SRC whose source is ``beam`` is the field ``beam``,
    analysed as it is when the two ids agree."""

    from test_imaging_throughput import _project, _variant

    from local_helpers import run as run_project

    plain = load_run(run_project(_project()))
    renamed = _variant(plain, source={"source_id": "beam"})
    assert renamed.request["project"]["components"][0]["instance_id"] == "SRC"
    assert {path.source_id for path in renamed.result.paths} == {"beam"}
    for fields in (None, ["beam"]):
        # before: keyed on the instance id, the default and the named field were one ``beam.field`` NOT_APPLICABLE row
        doc = renamed.imaging("image", {**GRID, "fields": fields})
        same = plain.imaging("image", {**GRID, "fields": None if fields is None else ["SRC"]})
        shown = [(q.quantity_id, q.state.value, q.value) for q in doc.quantities]
        assert shown == [(q.quantity_id.replace("SRC#", "beam#"), q.state.value, q.value) for q in same.quantities]
        assert any(state == "KNOWN" for _, state, _ in shown)
    (refused,) = renamed.imaging("image", {**GRID, "fields": ["SRC"]}).quantities
    assert (refused.quantity_id, refused.state.value, refused.reason) == ("SRC.field", "NOT_APPLICABLE", "FIELD_NOT_A_BEAM_SOURCE")


@pytest.mark.parametrize("conjugate", ["FINITE", "INFINITE"])
def test_declared_pupil_sets_the_field_reference_for_line_and_combined_curves(conjugate):
    import math

    from test_system_aperture import aperture, project as pupil_project

    doc = pupil_project(aperture(conjugate=conjugate))
    half = math.radians(4) / 2
    doc["components"][0]["nominal_pose"] = {"position_mm": [-.6, .8, -10], "quaternion_wxyz": [math.cos(half), 0, math.sin(half), 0]}
    analysis = load_run(run(doc)).imaging("image", {"launch_grid": 16, "convergence": False, "polychromatic": True})
    for line in ("SRC#0", "SRC#1", "SRC#poly"):
        scope = analysis.quantity(line + ".mtf_tangential").scope
        assert scope.field_reference == "DESIGN_Z" and scope.field_reference_source_id is None
        if conjugate == "FINITE":
            assert scope.object_height_mm == pytest.approx(1.) and scope.field_angle_deg is None
        else:
            assert scope.field_angle_deg == pytest.approx(4.) and scope.object_height_mm is None
