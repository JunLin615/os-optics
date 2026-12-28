"""Project edits in the tolerance guide, using the public JSON API and a catalog-free objective."""

from __future__ import annotations

import json
import math
import re
from decimal import Decimal
from pathlib import Path

import pytest

from declared_helpers import declared_component, flint, nbk7, objective_model, with_models
from local_helpers import plane, project, source
from os_optics.local import example_beam_expander_project, json_api

SURFACES = "optical_models/objective/model/surfaces"
INDEX = "model_materials/FLINT/dispersion/refractive_index"
FRAME = {"component": "OBJ"}


def _objective(*, dispersion=None, sag=None):
    """Local X, Y, Z point along design Y, Z, X. The nonzero origin matters when tilting."""
    targets = [{"target_id": metric, "metric": metric, "observation_id": "focus", "unit": "mm", "maximum": 100}
               for metric in ("position_u_mm", "beam_radius_mm")]
    doc = project([source(position=(-100, 0, 0), wavelength_nm=632.8), declared_component("OBJ", "lens", "objective", (10, 0, 0))],
                  [plane("focus", (80, 0, 0), radius_mm=20)], targets)
    model, glass = objective_model(), flint()
    if dispersion is not None:
        glass["dispersion"] = dispersion
    if sag is not None:
        model["model"]["surfaces"][-1]["sag"] = sag
    return with_models(doc, [model], [nbk7(), glass])


def _perturb(doc, operations, offset, metric="beam_radius_mm"):
    """Apply zero and a nonzero error independently. Check the actual reading as well as the hashes."""
    nominal = json_api.evaluate_project(doc, targets=[metric])
    assert nominal["ok"] and nominal["identity"]["result_hash"]
    original = nominal["identity"]["project_hash"]
    options = {"expected_project_hash": original, "require_check": True}
    zero = json_api.update_project(doc, operations(0), options)
    assert zero["ok"] and not zero["changed"] and zero["project_hash"] == original
    assert json_api.evaluate_project(zero["project"], targets=[metric]) == nominal

    edited = json_api.update_project(doc, operations(offset), options)
    assert edited["ok"] and edited["changed"] and edited["project_hash"] != original
    actual = json_api.evaluate_project(edited["project"], targets=[metric])
    assert actual["ok"] and actual["identity"]["result_hash"] != nominal["identity"]["result_hash"]
    before, after = nominal["targets"][0], actual["targets"][0]
    assert before["target_id"] == after["target_id"] == metric
    assert before["status"] == after["status"] == "PASS"
    assert before["value"] != after["value"]
    return edited["project"]


@pytest.mark.parametrize(("axis", "position"), [([1, 0, 0], [10, 0.02, 0]), ([0, 0, 1], [10.02, 0, 0])],
                         ids=["decenter", "axial-spacing"])
def test_local_translation(axis, position):
    def ops(delta):
        return [{"op": "transform", "selector": {"ids": ["OBJ"]}, "frame": FRAME, "translation_mm": [d * delta for d in axis]}]

    doc = _objective()
    out = _perturb(doc, ops, 0.02, "position_u_mm" if axis[0] else "beam_radius_mm")
    assert out["components"][1]["nominal_pose"] == {"position_mm": position, "quaternion_wxyz": [0.5] * 4}
    absolute = {"op": "set_component_pose", "instance_id": "OBJ", "position_mm": position}
    assert json_api.update_project(doc, [absolute])["project"] == out


@pytest.mark.parametrize("sign", [1, -1])
def test_local_tilt_preserves_the_pivot_and_rotates_about_local_y(sign):
    def ops(delta):
        return [{"op": "transform", "selector": {"ids": ["OBJ"]}, "frame": FRAME, "pivot": FRAME,
                 "rotation": {"axis": [0, 1, 0], "angle_deg": delta}}]

    doc = _objective()
    # Both quaternion signs describe the same orientation but hash differently.
    doc["components"][1]["nominal_pose"]["quaternion_wxyz"] = [sign * 0.5] * 4
    out = _perturb(doc, ops, 0.02, "position_u_mm")
    pose = out["components"][1]["nominal_pose"]
    assert pose["position_mm"] == [10, 0, 0]
    half = math.radians(0.02) / 2
    c, s = math.cos(half), math.sin(half)
    # Hamilton product of the nominal orientation with the local Y turn, in that order.
    assert pose["quaternion_wxyz"] == pytest.approx([(c - s) / 2] * 2 + [(c + s) / 2] * 2, abs=1e-15)
    absolute = {"op": "set_component_pose", "instance_id": "OBJ", "quaternion_wxyz": pose["quaternion_wxyz"]}
    assert json_api.update_project(doc, [absolute])["project"] == out


@pytest.mark.parametrize("scale", [1e-160, -1e-300, 1e300])
@pytest.mark.parametrize("frame", ["design", FRAME])
def test_the_length_of_a_relative_rotation_quaternion_does_not_change_the_motion(scale, frame):
    doc = _objective()
    doc["components"][1]["nominal_pose"]["quaternion_wxyz"] = [-0.5] * 4
    request = {"selector": {"ids": ["OBJ"]}, "frame": frame}
    for q in ([1, 0, 0, 0], [1, 0, 1, 0]):
        full = json_api.workspace_transform(doc, {**request, "rotation": {"quaternion_wxyz": q}})
        op = {**request, "rotation": {"quaternion_wxyz": [v * scale for v in q]}}
        scaled = json_api.workspace_transform(doc, op)
        assert full["ok"] and scaled["ok"]
        assert scaled["result"]["rotation_quaternion_wxyz"] == full["result"]["rotation_quaternion_wxyz"]
        assert scaled["workspace"]["project"] == full["workspace"]["project"]
        edit = json_api.update_project(doc, [{"op": "transform", **op}])
        assert edit["ok"] and edit["changed"] == bool(q[2])
        assert edit["project"] == full["workspace"]["project"]


@pytest.mark.parametrize(("magnitude", "code"), [(0, "ROTATION_INVALID"), (10**400, "REQUEST_INVALID")], ids=["zero", "overflow"])
def test_invalid_relative_quaternion_is_refused(magnitude, code):
    request = {"selector": {"ids": ["OBJ"]}, "rotation": {"quaternion_wxyz": [magnitude, 0, 0, 0]}}
    result = json_api.workspace_transform(_objective(), request)
    assert not result["ok"] and result["error"]["problems"][0]["code"] == code


def test_explicit_zero_turn_preserves_translation_and_reports_the_identity_rotation():
    doc = _objective()
    doc["components"][1]["nominal_pose"]["quaternion_wxyz"] = [-0.5] * 4
    request = {"selector": {"ids": ["OBJ"]}, "frame": FRAME, "translation_mm": [0, 0, 0.02]}
    plain = json_api.workspace_transform(doc, request)
    explicit = json_api.workspace_transform(doc, {**request, "rotation": {"axis": [0, 1, 0], "angle_deg": 0}})
    assert explicit["workspace"]["project"] == plain["workspace"]["project"]
    assert explicit["result"]["rotation_quaternion_wxyz"] == [1, 0, 0, 0]


def _attached_focus():
    doc = _objective()
    doc["observations"][0].update(device_instance_id="OBJ", pose={"position_mm": [0, 0, 70], "quaternion_wxyz": [-1, 0, 0, 0]})
    return doc


@pytest.mark.parametrize("tilt", [False, True], ids=["translation", "tilt"])
def test_attached_plane_preserves_its_local_pose_only_at_zero_error(tilt):
    def ops(delta):
        motion = {"rotation": {"axis": [0, 1, 0], "angle_deg": delta}} if tilt else {"translation_mm": [delta, 0, 0]}
        return [{"op": "transform", "selector": {"ids": ["focus"]}, "frame": FRAME, **motion}]

    doc = _attached_focus()
    out = _perturb(doc, ops, 0.02, "position_u_mm")
    angle = math.radians(0.02)
    expected = [70 * math.sin(angle), 0, 70 * math.cos(angle)] if tilt else [0.02, 0, 70]
    assert out["observations"][0]["pose"]["position_mm"] == pytest.approx(expected)
    assert out["components"][1]["nominal_pose"] == doc["components"][1]["nominal_pose"]


def test_zero_turn_keeps_the_sign_of_an_attached_pose_even_at_extreme_scale():
    doc = _attached_focus()
    doc["components"][1]["nominal_pose"]["quaternion_wxyz"] = [1, 0, 0, 0]
    op = {"op": "transform", "selector": {"ids": ["focus"]}, "frame": FRAME, "rotation": {"quaternion_wxyz": [1e-160, 0, 0, 0]}}
    result = json_api.update_project(doc, [op])
    assert result["ok"] and not result["changed"]
    assert result["project"]["observations"][0]["pose"] == doc["observations"][0]["pose"]


def test_attached_plane_reports_its_original_pose_at_zero_and_follows_a_moved_host():
    doc = _attached_focus()
    local = doc["observations"][0]["pose"]
    request = {"selector": {"ids": ["focus"]}, "frame": FRAME, "rotation": {"quaternion_wxyz": [1, 0, 0, 0]}}
    zero = json_api.workspace_transform(doc, request)
    (affected,) = zero["result"]["affected"]
    assert affected["before"] == affected["after"]
    assert affected["attached_to"] == "OBJ" and affected["local_pose"] == local
    shift = {**request, "translation_mm": [0.02, 0, 0]}
    moved = json_api.workspace_transform(doc, shift)
    assert moved["result"]["affected"][0]["local_pose"]["position_mm"] == [0.02, 0, 70]
    together = json_api.workspace_transform(doc, {**shift, "selector": {"ids": ["OBJ", "focus"]}})
    assert together["result"]["followers"] == [{"observation_id": "focus", "device_instance_id": "OBJ", "selected": True}]
    assert together["workspace"]["project"]["observations"][0]["pose"] == local
    assert together["workspace"]["project"]["components"][1]["nominal_pose"]["position_mm"] == [10, 0.02, 0]


def _shift(doc, addresses, offset):
    values = [Decimal(json_api.read_project_value(doc, path)["value"]) for path in addresses]

    def ops(delta):
        return [{"op": "set_value", "address": path, "value": str(value + delta)}
                for path, value in zip(addresses, values, strict=True)]

    return _perturb(doc, ops, Decimal(offset))


@pytest.mark.parametrize(("moved", "intervals"), [
    (["S3", "S4", "S5"], ["6", "2.52", "12", "4.5"]),
    (["S4", "S5"], ["6", "2.5", "12.02", "4.5"]),
], ids=["flint-thickness", "air-gap"])
def test_axial_error_changes_only_one_interval(moved, intervals):
    out = _shift(_objective(), [f"{SURFACES}/{sid}/vertex_z_mm" for sid in moved], "0.02")
    vertices = [Decimal(s["vertex_z_mm"]) for s in out["optical_models"][0]["model"]["surfaces"]]
    assert vertices[0] == 0
    assert [b - a for a, b in zip(vertices, vertices[1:])] == [Decimal(v) for v in intervals]


def test_radius_offset_is_added_to_the_signed_radius_in_mm():
    address = f"{SURFACES}/S2/radius_mm"
    out = _shift(_objective(), [address], "0.02")
    assert json_api.read_project_value(out, address)["value"] == "-44.62"


def test_constant_index_offset_is_dimensionless():
    out = _shift(_objective(), [INDEX], "0.0002")
    assert json_api.read_project_value(out, INDEX)["value"] == "1.7176"


def test_tabulated_index_offset_changes_only_the_selected_wavelength_node():
    table = {"kind": "TABULATED", "origin": "SOURCE_TABLE", "wavelength_nm": ["400", "632.8", "1100"],
             "refractive_index": ["1.72", "1.7174", "1.71"]}
    out = _shift(_objective(dispersion=table), [f"{INDEX}/1"], "0.0002")
    assert json_api.read_project_value(out, INDEX)["value"] == ["1.72", "1.7176", "1.71"]


@pytest.mark.parametrize("sag", [
    {"kind": "ZERNIKE", "indexing": "NOLL", "normalization": "RMS_ORTHONORMAL", "normalization_radius_mm": "9",
     "terms": [{"index": 4, "value_mm": "0.001"}]},
    {"kind": "XY_POLYNOMIAL", "normalization_radius_mm": "9", "terms": [{"x_power": 2, "y_power": 0, "value_mm": "0.001"}]},
], ids=["noll-defocus", "xy-quadratic"])
def test_explicit_surface_sag_coefficient_is_a_length_in_mm(sag):
    address = f"{SURFACES}/S5/sag/terms/0/value_mm"
    out = _shift(_objective(sag=sag), [address], "0.0002")
    assert json_api.read_project_value(out, address)["value"] == "0.0012"


def test_an_rms_error_alone_is_not_a_surface_model():
    op = {"op": "set_value", "address": f"{SURFACES}/S2/irregularity_rms_mm", "value": "0.0001"}
    reply = json_api.update_project(_objective(), [op])
    assert not reply["ok"] and reply["error"]["code"] == "PROJECT_REJECTED"
    assert "irregularity_rms_mm" in reply["error"]["problems"][0]["message"]


def test_both_guides_increase_the_stated_gaps_by_twenty_micrometres():
    def examples(language):
        path = Path(__file__).resolve().parents[1] / "docs" / language / "tolerances.md"
        return [json.loads(block) for block in re.findall(r"```json\n(.*?)```", path.read_text(encoding="utf-8"), re.DOTALL)]

    move, gap = examples("en")
    assert examples("zh-CN") == [move, gap]
    nominal = example_beam_expander_project().payload()
    trial = json_api.update_project(nominal, move, {"require_check": True})["project"]
    before, after = [next(c["nominal_pose"] for c in doc["components"] if c["instance_id"] == "L2") for doc in (nominal, trial)]
    assert after["position_mm"][0] - before["position_mm"][0] == pytest.approx(0.02)
    assert trial["observations"] == nominal["observations"]
    objective = json_api.update_project(_objective(), gap, {"require_check": True})["project"]
    assert [s["vertex_z_mm"] for s in objective["optical_models"][0]["model"]["surfaces"]] == ["0", "6", "8.5", "20.52", "25.02"]


def test_a_draw_on_a_nominal_sphere_adds_the_requested_pv_and_changes_the_trace():
    from os_optics._vendor.shared_contracts.design_catalog import PrescriptionSurfaceV1

    doc = _objective()

    def ops(signed_pv_nm):
        sag = {"kind": "ZERNIKE", "indexing": "FRINGE", "normalization": "PEAK_UNIT", "normalization_radius_mm": "9",
               "terms": [{"index": 4, "value_mm": str(Decimal(signed_pv_nm) / 2_000_000)}]}
        return [{"op": "set_value", "address": f"{SURFACES}/S4/sag", "value": sag}]

    trial = _perturb(doc, ops, 200)
    nominal, perturbed = [PrescriptionSurfaceV1.model_validate(d["optical_models"][0]["model"]["surfaces"][3])
                          for d in (doc, trial)]
    assert nominal.sag is None and nominal.radius_mm == perturbed.radius_mm == "52"
    assert nominal.clear_radius_mm == perturbed.clear_radius_mm == "9"
    for r, expected in [(0, "-0.0001"), (9, "0.0001")]:
        assert perturbed.sag_at(Decimal(r)) - nominal.sag_at(Decimal(r)) == Decimal(expected)


def test_surface_quality_follows_the_part_without_changing_the_trace(empty_catalog_store):
    from local_helpers import PCX_F100, catalog_document
    from os_optics._vendor.shared_contracts.design_catalog import PublicOpticalCatalogV2, required_catalog_schema_version

    quality = {"scratch_dig": "40-20", "iso_10110_5": "5/3x0.1", "roughness_ra_nm": "1",
               "roughness_rq_nm": "1.3", "basis": "Drawing A, polished surface limits"}
    catalog = catalog_document()
    lens = next(p for p in catalog["products"] if p["optical_sku"] == PCX_F100)
    lens["simulation_models"][0]["surfaces"][0]["surface_quality"] = quality
    catalog["schema_version"] = "3.7"
    with pytest.raises(ValueError, match="surface_quality requires"):
        PublicOpticalCatalogV2.model_validate(catalog)
    catalog["schema_version"] = "3.8"
    parsed = PublicOpticalCatalogV2.model_validate(catalog)
    assert required_catalog_schema_version(parsed.coatings, parsed.products, parsed.materials) == "3.8"
    assert json_api.install_catalog(json.dumps(catalog).encode())["ok"]
    part = json_api.catalog_product(PCX_F100)["product"]
    assert part["simulation_models"][0]["surfaces"][0]["surface_quality"] == quality
    assert json_api.catalog_model(PCX_F100)["optical_model"]["model"]["surfaces"][0]["surface_quality"] == quality

    doc = _objective()
    address = f"{SURFACES}/S4/surface_quality"
    edited = json_api.update_project(doc, [{"op": "set_value", "address": address, "value": quality}])["project"]
    assert json_api.read_project_value(edited, "components/OBJ/model/surfaces/S4/surface_quality")["value"] == quality
    assert json_api.evaluate_project(doc)["targets"] == json_api.evaluate_project(edited)["targets"]
    for invalid in ({}, {"basis": "unspecified"}, {"roughness_rq_nm": "-1"}, {"scratch_dig": " "}):
        assert not json_api.update_project(doc, [{"op": "set_value", "address": address, "value": invalid}])["ok"]
