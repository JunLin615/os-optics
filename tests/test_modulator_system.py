"""System-level acceptance of the modulator analysis through the normal entry points.

``scripts/modulator_system_evidence.py`` builds the Projects the way a user does (``native build modulator.lcos_phase``
/ ``modulator.dmd_tilt --into``, a pattern file beside the Project, ``project update --ops``), runs them with ``project
run`` and analyses the runs with ``results modulator``; its references are independent (numpy / scipy only). These tests
run both scenarios once and check them against those references:

* ``slm-vortex-fourier``: the ring diameter of a charge +5 vortex in the back focal plane of an f = 100 mm lens within 1 %
  of the Hankel integral (about 183.5 um), the signed winding of the focal field (+5 and -5), the blaze direction, an
  identical rerun from ``RUN/project.json`` and an identical result after ``set_component_product`` to the test catalog's
  LCOS (with the provenance naming the catalog product);
* ``dmd-diffraction-orders``: the law of reflection for all on / all off (run arrivals and the strongest lattice order),
  the orders of 4-on / 4-off stripes against the grating equation and a plane-wave array factor with the flux conserved per
  mirror state (1e-3), an observation plane's active area moved across an order in the far field (3 m) and the same
  angular size inside the beam's Rayleigh range (out of the model's domain), an absorbing plane between them refused, the mirror reflectance removed (absolute
  powers bounded with the reason, relative ones unchanged), a rerun and the catalog switch.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

from os_optics.local.json_api import run_results

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "modulator_system_evidence.py"


def _load():
    spec = importlib.util.spec_from_file_location("modulator_system_evidence", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


EVIDENCE = _load()


@pytest.fixture(scope="module")
def workdir(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("modulator_system")


@pytest.fixture(scope="module")
def slm(workdir) -> dict:
    return EVIDENCE.slm_vortex_fourier(workdir)


@pytest.fixture(scope="module")
def dmd(workdir) -> dict:
    return EVIDENCE.dmd_diffraction_orders(workdir)


# ------------------------------------------------------------------------------------------------ slm-vortex-fourier


def test_vortex_ring_diameter_matches_the_hankel_integral(slm):
    vortex = slm["vortex"]
    assert vortex["reference_ring_diameter_um"] == pytest.approx(183.5, abs=0.5)
    assert abs(vortex["ring_diameter_um"] / vortex["reference_ring_diameter_um"] - 1.0) < 0.01
    assert slm["reversed_vortex"]["ring_diameter_um"] == pytest.approx(vortex["ring_diameter_um"], rel=1e-9)


def test_vortex_winding_is_signed(slm):
    assert slm["vortex"]["winding"] == pytest.approx(5.0, abs=1e-6)
    assert slm["reversed_vortex"]["winding"] == pytest.approx(-5.0, abs=1e-6)


def test_blaze_sends_the_first_order_to_the_side_the_phase_rises_towards(slm):
    for name in ("blaze_rising_x", "blaze_falling_x"):
        blaze = slm[name]
        assert math.copysign(1.0, blaze["first_order_u_mm"]) == math.copysign(1.0, blaze["reference_u_mm"])
        assert abs(blaze["first_order_u_mm"] - blaze["reference_u_mm"]) <= blaze["focal_sample_mm"]


def test_vortex_power_accounting_without_a_stated_reflectance(slm):
    vortex = slm["vortex"]
    assert vortex["delivered_relative_power"] == pytest.approx(0.9555, rel=1e-6)  # (the fill factor)
    power = vortex["delivered_power_W"]
    assert power["state"] == "BOUNDED" and power["reason"] == "REFLECTANCE_NOT_STATED"
    assert power["interval"]["lower"] == 0.0 and power["interval"]["upper"] == pytest.approx(0.9555 * EVIDENCE.POWER_W, rel=1e-6)
    settings = vortex["settings"]
    assert settings["device_id"] == "M" and settings["pattern"]["content"] == "PHASE_RAD" and len(settings["pattern"]["sha256"]) == 64
    assert settings["wavelength_nm"] == EVIDENCE.WAVELENGTH_NM and settings["power_normalization"]["absolute"] == "BOUNDED"
    assert set(vortex["identity"]) >= {"engine_build_id", "engine_input_hash", "run_result_hash", "settings_hash"}


def test_vortex_rerun_from_the_saved_project_is_identical(slm):
    assert slm["rerun"] == {"engine_input_hash_equal": True, "result_hash_equal": True, "analysis_identity_equal": True,
                            "analysis_equal": True, "ring_diameter_um": slm["vortex"]["ring_diameter_um"]}


def test_slm_catalog_switch_keeps_the_physics_and_names_the_product(slm):
    switch = slm["catalog_switch"]
    assert switch["analysis_equal"] and switch["power_budget_equal"]
    model = {"instance_id": "M", "model_kind": "MODULATOR", "fidelity": "IDEAL_THIN_ELEMENT"}
    assert switch["declared"]["element_model"] == {**model, "optical_model_id": "slm"}
    assert switch["declared"]["simulated_parts"] == []
    assert switch["catalog"]["element_model"] == {**model, "optical_sku": EVIDENCE.SLM_SKU}
    assert [(p["instance_id"], p["optical_sku"], p["catalog_version"]) for p in switch["catalog"]["simulated_parts"]] == [
        ("M", EVIDENCE.SLM_SKU, EVIDENCE.CATALOG_VERSION)]


def test_json_api_returns_the_cli_document(slm, workdir):
    run_dir = workdir / "slm-vortex-fourier" / "vortex" / "RUN"
    request = {"output": {"kind": "ORDERS", "period_px": [1, 1], "max_order": 1}}
    files = {p.name: p.read_bytes() for p in run_dir.iterdir() if p.is_file()}
    reply = run_results(files, {"kind": "modulator", "device": "M", "request": request})
    assert reply["ok"], reply
    assert json.loads(json.dumps(reply["result"])) == EVIDENCE.analyse(run_dir, request)
    refused = run_results(files, {"kind": "modulator", "device": "SRC"})
    assert not refused["ok"] and refused["error"]["code"] == "MODULATOR_FIELD_NOT_A_MODULATOR"


# ------------------------------------------------------------------------------------------------ dmd-diffraction-orders


@pytest.mark.parametrize("state, from_normal_deg", [("all_on", 0.0), ("all_off", 48.0)])
def test_dmd_uniform_states_follow_the_law_of_reflection(dmd, state, from_normal_deg):
    result = dmd[state]
    assert result["angle_to_reference_deg"] < 1e-9 and result["angle_from_normal_deg"] == pytest.approx(from_normal_deg, abs=1e-9)
    # (the mirror lattice diffracts the beam: the trace states at most fill factor x reflectance of the power, not a value)
    assert result["run_power_W"] is None
    assert result["run_power_upper_bound_W"] == pytest.approx(EVIDENCE.POWER_W * 0.92 * 0.88, rel=1e-9)
    assert result["strongest_lattice_order"] == result["nearest_lattice_order"]
    assert dmd["reference_direction"]["engine"] == pytest.approx(dmd["reference_direction"]["reference"], abs=1e-9)


def test_dmd_stripe_orders_match_the_grating_equation_and_the_array_factor(dmd):
    rows = dmd["orders"]["rows"]
    # the strongest order of each state's cluster: on (along the normal) and off (48 deg), each state carrying the power its
    # mirrors receive (half of 0.92 each)
    assert [(r["p"], r["q"]) for r in rows[:2]] == [(32, -4), (-24, 3)]
    for row in rows:
        assert row["alpha"] == pytest.approx(row["grating_alpha"], abs=1e-9) and row["beta"] == pytest.approx(row["grating_beta"], abs=1e-9)
        assert row["relative_power"] == pytest.approx(row["reference"], rel=1e-3)  # (measured within 2.0e-4)


def test_dmd_absolute_powers_with_a_stated_reflectance(dmd):
    orders = dmd["orders"]
    incident = orders["incident_power_on_array_W"]
    assert incident["state"] == "KNOWN" and incident["value"] == pytest.approx(EVIDENCE.POWER_W, rel=1e-6)
    table = orders["table_power_W"]
    assert table["state"] == "KNOWN" and table["value"] == pytest.approx(orders["table_relative_power"] * incident["value"] * 0.88, rel=1e-9)


def test_mixed_mirror_orders_identify_the_flux_assumption_in_cli_and_json(dmd, workdir):
    request = {"output": {"kind": "ORDERS", "period_px": [8, 1], "max_order": 1}}
    for folder in ("RUN", "RUN_all_on", "RUN_all_off"):
        run_dir = workdir / "dmd-diffraction-orders" / folder
        files = {p.name: p.read_bytes() for p in run_dir.iterdir() if p.is_file()}
        reply = run_results(files, {"kind": "modulator", "device": "M", "request": request})
        assert reply["ok"], reply
        doc = EVIDENCE.analyse(run_dir, request)
        assert json.loads(json.dumps(reply["result"])) == doc
        validity = doc["arrays"]["summary"]["validity"]
        assert ("micromirror_interception" in validity) == (folder == "RUN")
        assert any("intercept" in item for item in doc["models"][0]["assumptions"]) == (folder == "RUN")


def test_dmd_collection_follows_the_moved_active_area(dmd):
    collection = dmd["collection"]
    # 3 m away: about ten Rayleigh ranges of the beam on the device, the far field the projection of directions needs
    assert collection["distance_mm"] / collection["rayleigh_range_mm"] > 10.0
    for sample in collection["scan"]:
        assert sample["far_field"]["in_domain"] and sample["far_field"]["error_bound"] < 0.005
        assert sample["collected_relative_power"]["state"] == "KNOWN" and sample["collected_power_W"]["state"] == "KNOWN"
    scan = {round(s["shift_mm"] / collection["order_spacing_mm"], 2): s["collected_relative_power"]["value"] for s in collection["scan"]}
    assert scan[0.0] == pytest.approx(collection["order_relative_power"], rel=1e-3)
    assert scan[0.5] < 1e-3 * collection["order_relative_power"]
    assert scan[1.0] == pytest.approx(collection["next_order_relative_power"], rel=1e-3)
    absolute = collection["scan"][0]["collected_power_W"]
    assert absolute["scope"]["observation_id"] == "C"
    assert absolute["value"] == pytest.approx(scan[0.0] * EVIDENCE.POWER_W * 0.88, rel=1e-9)
    assert collection["obstructed"]["code"] == "MODULATOR_FIELD_COLLECTION_OBSTRUCTED"


def test_dmd_collection_inside_the_rayleigh_range_is_out_of_the_model(dmd):
    """The same angular size of area 100 mm away (0.35 Rayleigh ranges): the projection of directions is not the light's
    propagation there (an independent Gaussian estimate collects 0.971 of the order, the projection all of it), so the
    collected values are out of the model's domain, never KNOWN."""
    near = dmd["collection"]["near"]
    assert not near["far_field"]["in_domain"] and near["far_field"]["reason"] == "COLLECTION_NOT_FAR_FIELD"
    for key in ("collected_relative_power", "collected_power_W"):
        assert near[key]["state"] == "OUT_OF_MODEL_SCOPE" and near[key]["reason"] == "COLLECTION_NOT_FAR_FIELD", near[key]
    projected = near["collected_relative_power"]["value"]
    assert projected == pytest.approx(dmd["collection"]["order_relative_power"], rel=1e-3)
    assert near["independent_gaussian_estimate"] < 0.98 * projected


def test_dmd_reflectance_removed_bounds_absolute_powers(dmd):
    removed = dmd["reflectance_removed"]
    assert removed["relative_equal"]
    bounded = removed["table_power_W"]
    assert bounded["state"] == "BOUNDED" and bounded["reason"] == "REFLECTANCE_NOT_STATED" and bounded["value"] is None
    assert bounded["interval"]["lower"] == 0.0
    assert bounded["interval"]["upper"] == pytest.approx(removed["with_reflectance_table_power_W"]["value"] / 0.88, rel=1e-9)


def test_dmd_rerun_and_catalog_switch(dmd):
    assert all(dmd["rerun"].values())
    switch = dmd["catalog_switch"]
    assert switch["analysis_equal"] and switch["power_budget_equal"]
    assert switch["declared"]["element_model"]["optical_model_id"] == "dmd" and switch["declared"]["simulated_parts"] == []
    assert switch["catalog"]["element_model"]["optical_sku"] == EVIDENCE.DMD_SKU
    assert [p["optical_sku"] for p in switch["catalog"]["simulated_parts"]] == [EVIDENCE.DMD_SKU]
