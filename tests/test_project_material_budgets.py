"""End-to-end checks of project-selected material budgets using the ordinary engine and verified run output."""
import copy
import json
import math

import pytest

from os_optics.local import run_optical_project
from os_optics.local.artifacts import verify_run_artifacts
from os_optics.local.material_budgets import set_budget_selection
from os_optics.results import load_run
from declared_helpers import declared_component, sequence, surface, with_models
from local_helpers import plane, project, source
from test_bulk_loss_unknown_bounds import AR


def window(material="SILICON", *, thickness=10, diameter=25.4, bare=False, powered=False, nm=4000):
    band = {"min_nm": "2000", "max_nm": "13000", "status": "SPECIFIED"}
    glass = {"material_id": material, "display_name": material, "valid_band_nm": band,
             "dispersion": {"kind": "CONSTANT_INDEX", "refractive_index": "2.4"}, "basis": "Test reference dispersion"}
    coating = {} if bare else {"coating_id": AR["coating_id"]}
    faces = [surface(1, "0", radius="100" if powered else None, clear="5", **coating),
             surface(2, str(thickness), radius="-100" if powered else None, clear="5", **coating)]
    model = {"model_id": "win", "model": sequence(faces, [material], edge=str(diameter/2), band=band)}
    detector = dict(plane("D", (50, 0, 0)), absorbing=True)
    target = {"target_id": "minimum", "metric": "power_W", "observation_id": "D", "minimum": 0.000985, "unit": "W"}
    doc = project([source(wavelength_nm=nm, power_w=0.001), declared_component("W", "window", "win")], [detector], [target])
    return with_models(doc, [model], [glass], [] if bare else [AR])


def choose(doc, option, material="SILICON", band=(3000, 5000), **kwargs):
    return set_budget_selection(doc, instance_id="W", material_id=material, band_nm=band, option_id=option, **kwargs)


def test_physical_ledger_and_comparison_remain_distinct_and_survive_offline(tmp_path):
    doc = window()
    edited = choose(doc, "si-kaji-attenuation")
    run = run_optical_project(edited, output_dir=tmp_path)
    assert run.request == run_optical_project(doc).request
    results = load_run(tmp_path)
    physical = results.power_budget()
    assert physical["total_sinks"] == {"BULK_LOSS_UNKNOWN": pytest.approx(0.001)}
    report, = physical["material_budgets"]
    assert report["evidence"]["quantity"] == "attenuation"
    obs, = report["observations"]
    assert obs["selected_power_W"]["minimum"] == pytest.approx(.001 * math.exp(-.01))
    assert obs["selected_power_W"]["kind"] == "LOWER_BOUND" and not obs["selected_power_W"]["minimum_inclusive"]
    assert obs["targets"][0]["baseline_assessment"] == "INDETERMINATE"
    assert obs["targets"][0]["selected_assessment"] == "MET"
    assert results.targets()["material_budgets"] == [report]
    assert not verify_run_artifacts(tmp_path)
    manifest_file = tmp_path / "manifest.json"
    manifest = json.loads(manifest_file.read_text())
    manifest["material_budgets"][0]["observations"][0]["selected_power_W"]["minimum"] = 1.0
    manifest_file.write_text(json.dumps(manifest))
    assert any("material budget comparison SHA-256 mismatch" in p for p in verify_run_artifacts(tmp_path))


def test_skip_and_reselect_stale_or_wrong_material():
    doc = window()
    selected = choose(doc, "si-kaji-attenuation")
    stale = copy.deepcopy(selected)
    stale["material_budget_selections"][0]["source_sha256"] = "f"*64
    with pytest.raises(ValueError, match="source changed"):
        run_optical_project(stale)
    skipped = choose(stale, None)
    run = run_optical_project(skipped)
    row, = run.material_budgets[0]["observations"]
    assert row["delta_power_W"]["minimum"] == row["delta_power_W"]["maximum"] == 0
    assert row["targets"][0]["assessment_changed"] is False
    with pytest.raises(ValueError, match="must use"):
        choose(doc, "si-kaji-attenuation", "ZNSE")
    with pytest.raises(ValueError, match="does not apply"):
        choose(doc, "znse-thorlabs-e4-minimum")


@pytest.mark.parametrize("powered", [False, True])
def test_bare_window_and_singlet_preserve_fresnel_losses_and_untraced_return(powered):
    run = run_optical_project(choose(window(bare=True, powered=powered), "si-kaji-attenuation"))
    obs, = run.material_budgets[0]["observations"]
    assert obs["status"] == "AVAILABLE"
    power = obs["selected_power_W"]
    assert 0 < power["minimum"] < power["maximum"] < .001
    assert power["minimum"] == pytest.approx(.001*(1-((2.4-1)/(2.4+1))**2)**2*math.exp(-.01), rel=1e-6)


def test_e4_replaces_complete_window_and_enforces_paired_part_dimensions():
    for thickness, diameter, status in ((3, 12.7, "AVAILABLE"), (5, 25.4, "AVAILABLE"), (3, 25.4, "UNAVAILABLE")):
        doc = window("ZNSE", thickness=thickness, diameter=diameter, bare=True)
        run = run_optical_project(choose(doc, "znse-thorlabs-e4-minimum", "ZNSE"))
        report, = run.material_budgets
        assert report["status"] == status
        if status == "AVAILABLE":
            assert report["observations"][0]["selected_power_W"]["minimum"] == pytest.approx(.00085)
        else:
            assert "diameter" in report["reason"]


def test_manufacturer_average_keeps_original_weighting():
    doc = window("ZNSE", thickness=5)
    with pytest.raises(ValueError, match="manufacturer"):
        choose(doc, "znse-thorlabs-e4-average", "ZNSE", band=(2000,13000))
    run = run_optical_project(choose(doc, "znse-thorlabs-e4-average", "ZNSE", band=(2000,13000), manufacturer_average=True))
    report, = run.material_budgets
    assert report["status"] == "MANUFACTURER_BAND_AVERAGE" and not report["observations"]
    assert report["component_transmission"]["minimum"] == pytest.approx(.92)


def test_two_instances_of_shared_material_and_model_leave_each_other_untouched():
    doc = window()
    doc["model_materials"][0]["absorption_coefficient_per_mm"] = "0.02"
    doc["components"].append(declared_component("W2", "window", "win", position=(25, 0, 0)))
    selected = choose(doc, "si-kaji-attenuation")
    selected = set_budget_selection(selected, instance_id="W2", material_id="SILICON", band_nm=(3000, 5000),
                                   option_id="si-nesmelova-allowance")
    run = run_optical_project(selected)
    a,b = run.material_budgets
    assert a["instance_id"] == "W" and b["instance_id"] == "W2"
    for row, alpha_cm in ((a, .01), (b, .02)):
        obs, = row["observations"]
        assert obs["baseline_power_W"]["minimum"] == pytest.approx(.001*math.exp(-.4))
        assert obs["unit_response_power_W"] == pytest.approx(.001*math.exp(-.2))
        assert obs["selected_power_W"]["minimum"] == pytest.approx(.001*math.exp(-.2-alpha_cm))
    assert run.result.observations[0].total_power_W == pytest.approx(.001*math.exp(-.4))


def test_evaluation_and_partial_scope_report_selection():
    from os_optics.local import evaluate_project

    selected = choose(window(), "si-kaji-attenuation")
    ev = evaluate_project(selected, outputs=["requirements", "plane_bounds", "model_scope"])
    report, = ev.results().targets()["material_budgets"]
    assert report["observations"][0]["targets"][0]["selected_assessment"] == "MET"
    assert ev.material_budgets is ev.material_budgets
    partial = evaluate_project(selected, outputs=["scene"])
    assert partial.material_budgets[0]["status"] == "NOT_COMPUTED"


def test_native_average_refuses_wrong_incidence():
    import math

    doc = window("ZNSE", thickness=5)
    # Tilt the window by ten degrees about its local Y, keeping the source and detector fixed.
    angle = math.radians(5)
    c,s = math.cos(angle), math.sin(angle)
    doc["components"][1]["nominal_pose"]["quaternion_wxyz"] = [(c-s)/2, (c-s)/2, (c+s)/2, (c+s)/2]
    edited = choose(doc, "znse-thorlabs-e4-average", "ZNSE", band=(2000,13000), manufacturer_average=True)
    report, = run_optical_project(edited).material_budgets
    assert report["status"] == "UNAVAILABLE" and "incidence" in report["reason"]
