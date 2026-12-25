"""The rays an analysis traces itself are judged against the elements' published models as the run's beams are
(``os_optics.results.own_rays``): a marginal ray, a ghost branch or a field's diffracted ray outside them marks the numbers
that read it and changes none.

Each case has light the run does not trace: the run lists no finding there, so what marks the analysis is its own check. The
reference is the same design with the published range widened (or the element taken out of the light's way).
"""

from __future__ import annotations

import copy
import math
from dataclasses import replace

import numpy as np
import pytest

from os_optics.errors.status import QuantityState
from os_optics.local import EvaluationSession, json_api
from os_optics.optics.rays.sampled import SampledScope
from os_optics.results import load_run
from os_optics.results.imaging_trace import LEG_STRIDE, _legs_kept, launch_grid
from os_optics.results.own_rays import NOT_CHECKED_KEY, beyond, merged

from declared_helpers import declared_component, sequence, surface, with_models
from local_helpers import ALONG_X, catalog_document, plane, project, quat_multiply, run, source, turn_about_z
from test_imaging import _hyperbolic, _lens_project

SETTINGS = {"psf_samples": 64}
DESIGN_NM = 587.5618
AOI = "COATING_AOI_OUTSIDE_RANGE"
BAND = "MODEL_WAVELENGTH_OUTSIDE_BAND"
BODY = "RAY_CROSSES_ELEMENT_BODY"
#: The imaging numbers that read where the rays go and no coefficient.
GEOMETRY = {"image_space_na", "geometric_spot_rms_radius", "opd_rms_waves", "opd_pv_waves"}


def _valued(q) -> bool:
    return q.value is not None or q.values_ref is not None


def _checks(q, code: str) -> list:
    return [c for c in (q.value_basis.validity if q.value_basis is not None else ()) if c.code == code]


def _coated_singlet(max_deg: str) -> dict:
    """The F/8 plano-hyperbolic singlet with a coating published for 0 to ``max_deg`` on its curved rear face: the chief ray
    meets it at 0 deg, the marginal ray at about 10.6 deg in air."""

    coating = copy.deepcopy(next(c for c in catalog_document()["coatings"] if c["kind"] == "ANTI_REFLECTION"))
    coating["coating_id"], coating["valid_aoi_deg"] = "OWN-AR", {**coating["valid_aoi_deg"], "min_deg": "0", "max_deg": max_deg}
    document = _lens_project(_hyperbolic(8.0, 40.0, DESIGN_NM), waist_mm=1.0)
    document["model_coatings"] = [coating]
    member = next(m for m in document["optical_models"] if m["model_id"] == "lens-L1")
    member["model"]["surfaces"][1]["coating_id"] = "OWN-AR"
    member["model"]["valid_band_nm"] = {"min_nm": "550", "max_nm": "620", "status": "SPECIFIED"}  # (inside the coating's band)
    return document


def test_the_numbers_a_marginal_ray_outside_a_coatings_angles_withholds_name_the_angles():
    """The numbers that need every pupil ray's transmission are withheld there already; the document now names the angles behind
    that. Where the light goes needs no coefficient and stays as it is."""

    wide, narrow = (load_run(run(_coated_singlet(limit))) for limit in ("40", "5"))
    assert not wide.targets()["model_scope_issues"] and not narrow.targets()["model_scope_issues"]
    reference, scoped = wide.imaging("image", SETTINGS), narrow.imaging("image", SETTINGS)
    assert NOT_CHECKED_KEY not in scoped.arrays and scoped.execution.outcome.value == "COMPLETED"
    assert not any(_checks(q, AOI) for q in reference.quantities)
    withheld = set()
    for before, after in zip(reference.quantities, scoped.quantities, strict=True):
        if after.quantity_id.rsplit(".", 1)[-1] in GEOMETRY:
            assert after == before
        elif _valued(before):
            withheld.add(after.quantity_id)
            assert not _valued(after) and after.reason == "COATING_OUT_OF_RANGE"
    record = scoped.arrays["SRC#0.rays"]["transfer_validity"]
    assert withheld and set(record["quantity_ids"]) == withheld
    (check,) = record["checks"]
    assert check["code"] == AOI and check["maximum"] == 5.0 and check["within"] is False and 5.0 < check["observed"] < 15.0
    assert check["at"][0].startswith("LENS")


def test_an_evaluation_in_memory_and_its_run_judge_the_same_rays():
    document = _coated_singlet("5")
    held = EvaluationSession().evaluate(document, outputs=("complete",)).results()
    assert held.lowered is not None
    assert held.imaging("image", SETTINGS) == load_run(run(document)).imaging("image", SETTINGS)


def test_where_the_run_judged_no_model_scope_the_analysis_judges_none(monkeypatch):
    results = load_run(run(_coated_singlet("5")))
    monkeypatch.setattr(type(results), "_scope_findings", lambda self: None)
    doc = results.imaging("image", SETTINGS)
    assert not any(_checks(q, AOI) for q in doc.quantities) and NOT_CHECKED_KEY not in doc.arrays


@pytest.mark.parametrize("analysis", ["imaging", "ghosts"])
def test_where_the_elements_cannot_be_had_the_document_says_the_rays_were_not_checked(analysis):
    results = replace(load_run(run(_coated_singlet("5"))), project=None)
    doc = getattr(results, analysis)("image")
    assert doc.arrays[NOT_CHECKED_KEY]["status"] == "NOT_CHECKED" and doc.arrays[NOT_CHECKED_KEY]["code"] == "RUN_NOT_READABLE"
    assert doc.execution.outcome.value == "COMPLETED" and not any(_checks(q, AOI) for q in doc.quantities)


def _window(model_id: str, *, band: tuple[str, str] | None = None, diameter: str = "25", index: str = "1.5") -> dict:
    """A window; ``band``: its model is published for these wavelengths (nm), its glass for 400 to 900."""

    window = json_api.build_native_model("plate.window", {"material": {"constant_index": index, "valid_band_nm": ["400", "900"]}, "thickness_mm": "5",
                                                          "diameter_mm": diameter, "model_id": model_id})
    if band is not None:
        window["optical_model"]["model"]["valid_band_nm"] = {"min_nm": band[0], "max_nm": band[1], "status": "SPECIFIED"}
    return window


def _with_windows(document: dict, *windows: dict) -> dict:
    return with_models(document, [w["optical_model"] for w in windows], [m for w in windows for m in w["model_materials"]],
                       [c for w in windows for c in w.get("model_coatings") or ()], design_intent="OPTICAL_SYSTEM")


#: A turn that lays a plate's faces parallel to the beam (its axis along the design frame's y).
EDGE_ON = quat_multiply(turn_about_z(math.cos(math.pi / 4), math.sin(math.pi / 4)), ALONG_X)


def _beside_an_edge(offset_mm: float) -> dict:
    """The singlet with a 10 mm window standing edge-on 6 mm before it, its near face ``offset_mm`` off the axis: rays further
    out than that run through its glass from rim to rim and meet neither face."""

    document = _lens_project(_hyperbolic(8.0, 40.0, DESIGN_NM), waist_mm=1.0)
    front = document["components"][1]["nominal_pose"]["position_mm"][0]
    document["components"].append(declared_component("PLATE", "window", "edge", (front - 12.0, offset_mm, 0.0), EDGE_ON))
    document["optical_models"].append({"model_id": "edge", "model": sequence([surface(1, "0", clear="4.5"), surface(2, "5", clear="4.5")], ["N-BK7"], edge="5")})
    return document



def test_the_combined_image_of_a_spectrum_carries_the_marks_of_its_lines():
    combined = {**SETTINGS, "polychromatic": True, "polychromatic_psf": True, "launch_grid": 128, "convergence": False}
    clear, crossing = (load_run(run(_beside_an_edge(offset))).imaging("image", combined) for offset in (30.0, 2.0))
    poly = {q.quantity_id.rsplit(".", 1)[-1]: q for q in crossing.quantities if q.quantity_id.startswith("SRC#poly.") and _valued(q)}
    before = {q.quantity_id.rsplit(".", 1)[-1]: q for q in clear.quantities if q.quantity_id.startswith("SRC#poly.")}
    assert "psf" in poly and any(name.startswith("mtf") for name in poly)
    for name, q in poly.items():
        assert q.state is QuantityState.OUT_OF_MODEL_SCOPE and q.reason == BODY and _checks(q, BODY)
        assert not _checks(before[name], BODY) and before[name].value == q.value


def _source_and_side(filter_band: tuple[str, str]) -> dict:
    """SRC (633 nm) through a window at 45 deg. Its transmitted light goes on to ``image``; what its faces reflect, which the
    run does not trace, goes to +-y through the window FILTER, published for ``filter_band``, to ``side``."""

    half = math.radians(45.0) / 2.0
    turned = quat_multiply(turn_about_z(math.cos(half), math.sin(half)), ALONG_X)
    along_y = quat_multiply(turn_about_z(math.cos(math.pi / 4), math.sin(math.pi / 4)), ALONG_X)
    sides = [(side, 40.0 if side == "up" else -40.0) for side in ("up", "down")]
    components = [source(position=(-50.0, 0.0, 0.0), wavelength_nm=633.0, waist_mm=1.0), declared_component("W", "window", "plain", (0.0, 0.0, 0.0), turned)]
    planes = [plane("image", (60.0, 0.0, 0.0), ALONG_X, radius_mm=30.0)]
    for side, y in sides:
        components.append(declared_component(f"FILTER-{side}", "window", "filter", (0.0, y, 0.0), along_y))
        planes.append(plane(side, (0.0, 1.5 * y, 0.0), along_y, radius_mm=30.0))
    return _with_windows(project(components, planes), _window("plain", diameter="50"), _window("filter", band=filter_band, index="1.51"))


def test_a_ghost_through_an_element_outside_its_band_marks_that_ghosts_numbers_from_there_on():
    reference, scoped = (load_run(run(_source_and_side(band))) for band in (("400", "900"), ("700", "900")))
    assert not scoped.targets()["model_scope_issues"]  # (no light of the run meets a filter)
    lit = [side for side in ("up", "down") if any(row["reaches_image_plane"] and len(row["bounce_surfaces"]) == 1
                                                  for row in reference.ghosts(side).arrays["SRC#0.ghosts"])]
    assert len(lit) == 1
    before, after = reference.ghosts(lit[0]), scoped.ghosts(lit[0])
    assert "model_scope" not in before.arrays
    rows = {row["path_id"]: row for row in after.arrays["SRC#0.ghosts"]}
    through = 0
    for old, new in zip(before.quantities, after.quantities, strict=True):
        assert (new.quantity_id, new.value) == (old.quantity_id, old.value)
        name = new.quantity_id.rsplit(".", 1)[-1]
        row = next((r for r in rows.values() if new.quantity_id in r["quantities"]), None)
        if row is None or not _valued(new):
            continue
        bounced = row["bounce_surfaces"]
        if row["reaches_image_plane"] and bounced[-1].startswith("W/") and name == "power_relative_to_line":
            through += 1
            assert new.state is QuantityState.OUT_OF_MODEL_SCOPE and new.reason == BAND
            assert {(c.minimum, c.maximum, c.observed) for c in _checks(new, BAND)} == {(700.0, 900.0, 633.0)}
        if name == "reflected_power_relative_to_line" and all(s.startswith("W/") for s in bounced) and len(bounced) == 1:
            assert new == old  # (made before the filter)
    assert through >= 2
    # the transmitted light's own ghosts never reach a filter on their way to the image
    image_before, image_after = reference.ghosts("image"), scoped.ghosts("image")
    for old, new in zip(image_before.quantities, image_after.quantities, strict=True):
        if new.quantity_id.rsplit(".", 1)[-1] in ("primary_power_relative_to_line", "primary_spot_rms_radius_um"):
            assert new == old


def test_a_body_only_marginal_rays_run_through_marks_every_number_of_the_field():
    clear, grazed = (load_run(run(_beside_an_edge(offset))) for offset in (4.0, 1.5))
    assert not [i for i in grazed.targets()["model_scope_issues"] if i["code"] == BODY]  # (the chief ray passes beside it)
    assert not any(_checks(q, BODY) for q in clear.imaging("image", SETTINGS).quantities)
    doc = grazed.imaging("image", SETTINGS)
    valued = [q for q in doc.quantities if _valued(q)]
    assert valued and all([c.at for c in _checks(q, BODY)] == [("PLATE",)] for q in valued)


def test_the_diffraction_cone_of_a_field_marks_its_numbers_outside_a_coatings_angles():
    """A flat-phase 633 nm Gaussian field of 0.03 mm waist: its rays run along the axis, its light spreads to lambda / (pi w)
    = 0.385 deg. A coated window published to 0.2 deg is met outside its angles by that cone alone, one published to 1 deg is not."""

    from test_sampled_sources import _component, _field, _gaussian_rows

    def design(limit: float) -> dict:
        amplitude = _gaussian_rows(64, 0.004, 0.03, amplitude=True)
        emitter = _component(_field(amplitude, [[0.0] * 64 for _ in range(64)], 0.004, wavelength_nm=633.0), "F")
        emitter["nominal_pose"] = {"position_mm": [-10.0, 0.0, 0.0], "quaternion_wxyz": list(ALONG_X)}
        window = json_api.build_native_model("plate.window", {
            "material": {"constant_index": "1.5", "valid_band_nm": ["400", "900"]}, "thickness_mm": "5", "diameter_mm": "25",
            "ar_coating": {"reflectance": "0.01", "valid_aoi_deg": [0, limit]}, "model_id": "w"})
        for glass in window["model_materials"]:
            glass["absorption_coefficient_per_mm"] = "0"  # (a glass of unstated loss leaves the sampled rays' power unknown)
        return _with_windows(project([emitter, declared_component("W", "window", "w", (0.0, 0.0, 0.0), ALONG_X)],
                                     [plane("behind", (20.0, 0.0, 0.0), ALONG_X, radius_mm=12.0)]), window)

    wide, narrow = (EvaluationSession().evaluate(design(limit), outputs=("complete",)).results() for limit in (1.0, 0.2))
    assert not narrow.targets()["model_scope_issues"]
    before, after = (r.field("behind", {"refinement": False}) for r in (wide, narrow))
    assert "model_scope" not in before.arrays and {f["code"] for f in after.arrays["model_scope"]} == {AOI}
    for old, new in zip(before.quantities, after.quantities, strict=True):
        assert new.value == old.value
        if _valued(new):
            assert new.state is QuantityState.OUT_OF_MODEL_SCOPE
            assert all(0.2 < c.observed < 0.4 for c in _checks(new, AOI))


def test_the_legs_kept_hold_the_rim_and_a_sparse_grid():
    grid = launch_grid(48, 1.0)
    radius = np.hypot(*grid.offsets.T)
    arrived = (radius < 0.8) & (radius > 0.3)  # (a hole inside: its edge is a rim too)
    kept = np.zeros(len(arrived), dtype=bool)
    kept[_legs_kept(arrived, grid)] = True
    assert not kept[~arrived].any()
    assert kept[arrived & ((radius > 0.8 - 0.7 * grid.step) | (radius < 0.3 + 0.7 * grid.step))].all()
    sparse = np.all(grid.index % LEG_STRIDE == LEG_STRIDE // 2, axis=1)
    assert kept[arrived & sparse].all() and kept.sum() < 0.5 * arrived.sum()


def test_scopes_of_several_traces_merge_and_a_stated_check_is_not_repeated():
    key = ("L/S1", "SRC", 0, "refract", 1.0)
    first, second = SampledScope(meets={key: [1.0, 4.0, 3]}), SampledScope(meets={key: [0.5, 3.0, 2]}, segments={("SRC", 0, "air"): [0.0] * 6})
    both = merged([first, None, second, first])
    assert both.meets == {key: [0.5, 4.0, 5]} and both.segments == {("SRC", 0, "air"): [0.0] * 6}
    assert first.meets[key] == [1.0, 4.0, 3]
    stated = [{"code": AOI, "validity": [{"at": ["L/S1"], "observed": 15.0}]}]
    own = [{"code": AOI, "validity": [{"at": ["L/S1"], "observed": 15.0 * (1 + 1e-13)}, {"at": ["L/S1"], "observed": 16.0}]}]
    assert beyond(stated, own) == [{"code": AOI, "validity": [{"at": ["L/S1"], "observed": 16.0}]}]
    assert beyond(own, stated) == []
