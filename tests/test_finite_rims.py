"""Finite singlet inspections and explicitly selected standalone flat-rim requests.

The constants describe synthetic lenses. The expectations use closed-form parabolas,
a circular fillet and the projection of a circle onto the design Z axis.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from types import SimpleNamespace

import pytest

from declared_helpers import compound_model, cylinder, declared_component, nbk7, sequence, surface, with_models
from local_helpers import arrivals, plane, project, source
from os_optics import ValidationRequest, validate, validate_with_ray_paths
from os_optics._vendor.shared_contracts.common.sag_shapes import SagForm
from os_optics._vendor.shared_contracts.design_catalog import SurfaceSequenceModelV1
from os_optics.cli import main
from os_optics.local import LocalRunError, load_project, lower_project
from os_optics.local.lowering import repose_refusal, reposed_lowering
from os_optics.manifest import hash_exact
from os_optics.optical_solids import (
    EdgeThicknessBand, PlacedBody, PlacedElement, RimSpec, body_key, body_of, element_issues, flat_rim_request,
    inspect_lowered, inspect_optical_solids, pair_issues, rim_section, with_rims,
)
from os_optics.optical_view.optic_mesh import _radial_stations
from os_optics.optical_view.surface_mesh import Profile

IDENTITY = (1.0, 0.0, 0.0, 0.0)
ORIGIN = (0.0, 0.0, 0.0)


def _lens(front_edge="1", clear="0.8", back="0.8", front_radius="1", rear_radius="5"):
    # z_a = 0.5 r^2 until r = 1, z_b = 0.8 + 0.1 r^2 through r = 2.
    a = surface(1, "0", radius=front_radius, clear=clear, edge_radius_mm=front_edge, conic="-1")
    b = surface(2, back, radius=rear_radius, clear="2", conic="-1")
    return sequence([a, b], ["N-BK7"], edge="2")


def _element(model):
    return SimpleNamespace(instance_id="E", model=SurfaceSequenceModelV1.model_validate(model))


def _project(model, *, member=False):
    models = [{"model_id": "glass", "model": model}]
    if member:
        models.append(compound_model("unit", [("LENS", "glass", ORIGIN, IDENTITY)], cylinder("5", "-2", "3")))
    components = [source(position=(-20.0, 0.0, 0.0), waist_mm=0.1),
                  declared_component("E", "lens", "unit" if member else "glass")]
    return with_models(project(components, [plane("P", (20.0, 0.0, 0.0))]), models, [nbk7()])


@pytest.mark.parametrize("radius", [5.0, 7.0])
@pytest.mark.parametrize("additive", [False, True])
def test_conic_domain_end_has_one_height_and_radial_normal_for_both_signs_of_roundoff(radius, additive):
    # 1 - (1/R)^2 R^2 rounds negative at 5 mm and positive at 7 mm.
    form = SagForm("XY_POLYNOMIAL", terms=((2, 0, 0.00198),), scale=1.0) if additive else None
    profile = Profile(curvature=1 / radius, coefficients=(0.0000008,), form=form)
    expected = radius + 0.0000008 * radius**4 + (0.00198 * radius**2 if additive else 0.0)
    assert profile.sag(radius, 0) == pytest.approx(expected, abs=1e-14)
    assert profile.normal(radius, 0) == (-1.0, 0.0, 0.0)
    assert profile.sag_normal(radius, 0) == pytest.approx((expected, -1.0, 0.0, 0.0), abs=1e-14)
    for evaluate in (profile.sag, profile.normal, profile.sag_normal):
        assert evaluate(radius + 1e-7, 0) is None


def test_a_real_crossing_on_a_hemispherical_platform_cannot_disappear_at_the_domain_end():
    a = surface(1, "0", radius="5", aspheric_coefficients=["0.00008"], clear="4.5", edge_radius_mm="5")
    b = surface(2, "7", radius="-10", conic="-1", clear="4.5")
    model = sequence([a, b], ["N-BK7"], edge="7.5")
    body = body_of(_element(model))
    for tested in (body, with_rims(body, {"S1": RimSpec(7.5)})):
        assert tested.surfaces[0].z(7.5, 0) == pytest.approx(5.05)
        (error,), (gap,) = element_issues(tested)
        assert error.code == "SURFACES_INTERSECT" and error.reason == "FINITE_BODY_INTERSECTION"
        assert gap["min_at_mm"] == [7.5, 0.0]
        # The rear parabola is at 7 - 7.5^2/20, while the platform stays at 5 + 0.00008 * 5^4.
        assert gap["min_thickness_mm"] == -0.8625
    with pytest.raises(LocalRunError, match="SURFACES_INTERSECT"):
        lower_project(_project(model))


def test_contact_tolerance_cannot_extend_the_domain_of_a_platform():
    a = surface(1, "0", radius="5", aspheric_coefficients=["0.00008"], clear="4.5", edge_radius_mm="5")
    b = surface(2, "8", clear="7.5")
    good = sequence([a, b], ["N-BK7"], edge="7.5")
    lowered = lower_project(_project(good))
    assert lowered.solids.valid
    assert lowered.solids.elements[0]["gaps"][0]["min_thickness_mm"] == 2.95

    good["surfaces"][0]["edge_radius_mm"] = "5.0000001"
    with pytest.raises(LocalRunError, match="SAG_DOMAIN_INSIDE_OUTLINE"):
        lower_project(_project(good))


def test_extrapolation_and_finite_thickness_are_measured_at_the_same_point():
    body = body_of(_element(_lens()))
    (error,), (gap,) = element_issues(body)
    assert (error.code, error.reason, error.severity) == ("SURFACES_INTERSECT", "PROFILE_EXTRAPOLATION", "ERROR")
    assert error.value_mm == -0.8 and error.finite_thickness_mm == 0.7
    assert "0.7 mm thick at this point" in error.message
    comparison = gap["profile_comparison"]
    assert comparison["basis"] == "CONSERVATIVE" and not comparison["rims"]
    assert comparison["common_radius_mm"] == 1
    assert comparison["common_min_thickness_mm"] == pytest.approx(0.4)
    assert comparison["common_min_at_radius_mm"] == pytest.approx(1.0)
    point = comparison["at_untrimmed_minimum"]
    assert point["xy_mm"] == [2.0, 0.0] and point["beyond_edge"] == ["S1"]
    assert point["untrimmed_thickness_mm"] == pytest.approx(-0.8)
    assert point["platform_thickness_mm"] == pytest.approx(0.7)
    assert point["finite_thickness_mm"] == pytest.approx(0.7)
    assert gap["min_thickness_mm"] == 0.4
    assert [piece["front"] for piece in comparison["sections"]] == ["PROFILE", "PLATFORM"]

    # Declaring the other face cannot remove this refusal.
    assert element_issues(with_rims(body, {"S2": RimSpec(2)}))[0][0].code == "SURFACES_INTERSECT"
    issues, (finite,) = element_issues(with_rims(body, {"S1": RimSpec(2)}))
    assert not any(issue.severity == "ERROR" for issue in issues)
    assert finite["clear_aperture_min_thickness_mm"] == -0.8
    assert finite["profile_comparison"]["basis"] == "EXPLICIT_RIM"
    assert finite["profile_comparison"]["checked_clear_min_thickness_mm"] == pytest.approx(0.4)
    assert element_issues(body)[0] == [error]


def test_declared_flat_platform_can_leave_positive_glass_with_the_larger_clear_on_the_back():
    model = _lens(front_radius="2.5", back="0.644")
    model["surfaces"][1] = surface(2, "0.644", clear="2")
    body = body_of(_element(model))
    assert element_issues(body)[0][0].value_mm == -0.156
    issues, (gap,) = element_issues(with_rims(body, {"S1": RimSpec(2)}))
    assert not any(i.severity == "ERROR" for i in issues)
    assert gap["min_thickness_mm"] == gap["edge_thickness_mm"] == 0.444


@pytest.mark.parametrize("ct,minimum,edge,expected", [
    ("0.09", -0.01, 0.19, ["SURFACES_INTERSECT"]),
    ("0.1", 0.0, 0.2, ["KNIFE_EDGE"]),
    ("0.11", 0.01, 0.21, []),
])
def test_a_flat_platform_can_create_an_interior_crossing_or_tangency(ct, minimum, edge, expected):
    # On the flange, t(r) = 0.05 (r^2 - 2)^2 + CT - 0.10. Both endpoints are positive.
    model = _lens(clear="1", back=ct, front_radius="-5", rear_radius="-2.5")
    model["surfaces"][1]["aspheric_coefficients"] = ["0.05"]
    body = body_of(_element(model))
    for candidate in (body, with_rims(body, {"S1": RimSpec(2)})):
        issues, (gap,) = element_issues(candidate)
        assert [i.code for i in issues] == expected
        assert gap["min_at_mm"] == pytest.approx([math.sqrt(2), 0], abs=1e-6)
        assert gap["min_thickness_mm"] == minimum and gap["edge_thickness_mm"] == edge
        assert gap["clear_aperture_min_thickness_mm"] > 0
        if minimum < 0:
            assert issues[0].reason == "FINITE_BODY_INTERSECTION" and issues[0].severity == "ERROR"
        if minimum == 0:
            assert issues[0].severity == "WARNING"


def test_true_common_domain_intersection_keeps_its_error_with_a_platform():
    model = _lens(back="0.3")
    body = body_of(_element(model))
    (error,), (gap,) = element_issues(with_rims(body, {"S1": RimSpec(2)}))
    assert error.code == "SURFACES_INTERSECT" and error.reason == "FINITE_BODY_INTERSECTION"
    assert gap["profile_comparison"]["common_min_thickness_mm"] == pytest.approx(-0.1)


@pytest.mark.parametrize("sign", [1, -1])
def test_tangent_arc_closes_on_both_sides_and_the_bevel_removes_material(sign):
    body = body_of(_element(_lens(front_radius=str(sign))))
    # Enlarge both faces. S2 has no separate surface edge, so its old outline sets the platform level.
    rounded = with_rims(body, {"S1": RimSpec(2.2, 0.02, 0.01), "S2": RimSpec(2.2, bevel_width_mm=0.01)})
    a, b = rounded.surfaces
    arc = a.rim.shoulder
    r0, r1 = arc.start_radius_mm, arc.end_radius_mm
    assert 0.8 < r0 < 1 < r1 < 2
    assert arc.sign == sign
    assert a.rim.as_dict()["shoulder"]["center_r_mm"] == r1
    assert a.rim.height_and_cosine(r0) == pytest.approx((sign * 0.5 * r0**2, 1 / math.hypot(r0, 1)), abs=1e-12)
    assert a.rim.height_and_cosine(r1) == (sign * 0.5, 1)
    middle = (r0 + r1) / 2
    z = a.z(middle, 0)
    assert (middle - r1)**2 + (z - arc.center_z_mm)**2 == pytest.approx(0.02**2)
    assert a.cos_slope(middle, 0) == pytest.approx(abs(z - arc.center_z_mm) / 0.02)
    assert a.z(2.2, 0) == pytest.approx(sign * 0.5 + 0.01)
    assert b.z(2.2, 0) == pytest.approx(1.2 - 0.01)
    assert a.z(2.3, 0) is None
    assert a.cos_slope(2.2, 0) == pytest.approx(1 / math.sqrt(2))
    assert rounded.outline.r == 2.2 and rounded.pieces[0].front is a
    assert body.outline.r == 2 and body.surfaces[0].rim is None
    gap = element_issues(rounded)[1][0]
    assert [s["front"] for s in gap["profile_comparison"]["sections"]] == ["PROFILE", "SHOULDER", "PLATFORM", "PLATFORM", "BEVEL"]


def _normalized_quadratic(value):
    return {"kind": "XY_POLYNOMIAL", "normalization_radius_mm": "2",
            "terms": [{"x_power": i, "y_power": j, "value_mm": value} for i, j in ((2, 0), (0, 2))]}


def _normalized_lens():
    # Normalization radius 2 and weights 2 give a physical sag of (x² + y²) / 2.
    model = _lens()
    model["surfaces"][0] = surface(1, "0", clear="0.8", edge_radius_mm="1", sag=_normalized_quadratic("2"))
    return model


def test_normalized_a2_uses_the_same_radial_section_and_mesh_as_the_equivalent_parabola():
    body = body_of(_element(_normalized_lens()))
    profile = body.surfaces[0].profile
    assert body.rotational and profile.rotational
    assert profile.sag_rho_sq(1.0) == profile.sag(0.6, 0.8) == 0.5
    reference = Profile(curvature=1, conic=-1)
    assert profile.sag_normal(0.6, 0.8) == pytest.approx(reference.sag_normal(0.6, 0.8))
    stations = _radial_stations(profile, 0, 1, 0.001)
    assert len(stations) > 2 and stations == _radial_stations(reference, 0, 1, 0.001)
    (error,), _ = element_issues(body)
    assert error.reason == "PROFILE_EXTRAPOLATION"
    finished = with_rims(body, {"S1": RimSpec(2)})
    issues, (gap,) = element_issues(finished)
    expected = with_rims(body_of(_element(_lens())), {"S1": RimSpec(2)})
    assert (issues, [gap]) == element_issues(expected)
    assert gap["min_thickness_mm"] == 0.4
    assert finished.surfaces[0].z(2, 0) == 0.5


def test_anisotropic_or_mixed_xy_terms_do_not_gain_a_circular_platform():
    for terms in (((2, 0, 2.0), (0, 2, 2.001)), ((1, 1, 2.0), (2, 0, 2.0)),
                  ((2, 0, 2.0), (0, 2, 2.0), (1, 1, 1.0))):
        assert not Profile(form=SagForm("XY_POLYNOMIAL", terms=terms, scale=0.5)).rotational
    model = _normalized_lens()
    model["surfaces"][0]["sag"]["terms"][1]["value_mm"] = "2.001"
    body = body_of(_element(model))
    with pytest.raises(ValueError, match="rotational"):
        with_rims(body, {"S1": RimSpec(2)})


@pytest.mark.parametrize("normalized", [False, True])
def test_refine_the_narrower_of_two_minima_even_when_its_grid_point_is_higher(normalized):
    # The last dip lies between two coarse samples and is deeper than the apparently best inner dip.
    a = surface(1, "0", radius="0.1338030050614242232717213805", conic="-1",
                aspheric_coefficients=["-12.33986663818359375", "14.9765625", "-6"],
                clear="0.75", edge_radius_mm="1")
    a2 = 1 / (2 * float(a["radius_mm"]))
    if normalized:
        del a["radius_mm"], a["conic"]
        a["sag"] = _normalized_quadratic("14.9473474013671875")
    b = surface(2, "0.373540586761474609375", clear="0.75")
    body = body_of(_element(sequence([a, b], ["N-BK7"], edge="2")))
    radius = math.sqrt(0.998046875)
    assert body.surfaces[1].z(radius, 0) - body.surfaces[0].z(radius, 0) == pytest.approx(-4.982421875e-6, abs=1e-13)
    for tested in (body, with_rims(body, {"S1": RimSpec(2)})):
        (error,), (gap,) = element_issues(tested)
        assert error.code == "SURFACES_INTERSECT" and error.reason == "FINITE_BODY_INTERSECTION"
        common = gap["profile_comparison"]
        assert common["common_min_thickness_mm"] <= -4.982421875e-6
        r = common["common_min_at_radius_mm"]
        # The negative witness is close to the stationary point but has a nonzero derivative.
        slope = a2 + sum((i + 2) * float(c) * r**(2 * i + 2) for i, c in enumerate(a["aspheric_coefficients"]))
        assert r > radius and abs(slope) < 1e-6
        assert gap["min_at_mm"][0] == round(r, 6)
        assert gap["min_thickness_mm"] == -0.000005
        assert "is -" in error.message and "e-06 mm thick" in error.message


@pytest.mark.parametrize("outer", ["1", "1.0000001"])
def test_two_turns_in_the_last_conic_cell_cannot_hide_a_crossing(outer):
    # At r = 1 - 1/1024 the thickness is +2.782 nm. It increases to +4.054 nm,
    # falls to -3.480 nm, then rises to +2.000 nm at the edge.
    a = surface(1, "0", clear="1", radius="166.6669921872", conic="27776.77777778",
                aspheric_coefficients=["-1.853638"], sag=_normalized_quadratic("14.749455496"))
    b = surface(2, "1.834716027", clear="1", radius="200", conic="39998.9999999999")
    if outer != "1":
        b["edge_radius_mm"] = "1"
    model = sequence([a, b], ["N-BK7"], edge=outer)
    body = body_of(_element(model))
    rims = None
    if outer != "1":
        rims = {("E", None): {"S2": RimSpec(float(outer))}}
        body = with_rims(body, rims[("E", None)])
    front, back = body.surfaces
    witness = back.z(0.99999556, 0) - front.z(0.99999556, 0)
    assert witness == pytest.approx(-3.480336413e-6, abs=1e-12)
    issues, (gap,) = element_issues(body)
    (error,) = [i for i in issues if i.severity == "ERROR"]
    assert (error.code, error.reason, error.zone) == ("SURFACES_INTERSECT", "FINITE_BODY_INTERSECTION", "CLEAR_APERTURE")
    comparison = gap["profile_comparison"]
    assert comparison["common_min_thickness_mm"] <= witness
    # At a radius rounded to 1.0000 the thickness is positive. The reported
    # coordinate must still be a witness to the negative thickness.
    reported = float(error.message.split("mm thick at (")[1].split(",")[0])
    assert back.z(reported, 0) - front.z(reported, 0) == pytest.approx(comparison["common_min_thickness_mm"], abs=1e-12)
    assert comparison["checked_clear_min_thickness_mm"] <= witness
    assert comparison["at_untrimmed_minimum"]["untrimmed_thickness_mm"] <= witness
    assert gap["min_at_mm"][0] == pytest.approx(0.99999556, abs=1e-6)
    with pytest.raises(LocalRunError, match="SURFACES_INTERSECT"):
        lower_project(_project(model), flat_rims=rims)


def test_a_flat_finish_on_an_unrelated_face_preserves_the_overlap_with_the_first_glass_slab():
    # The second slab is always 20 nm clear of F. The first overlaps it by
    # 30 nm exactly where S2 stops, with a steeper slope on the inside.
    model = sequence([surface(1, "0", clear="0.8"),
                      surface(2, "1", clear="0.8", radius="1.25", conic="-1", edge_radius_mm="1"),
                      surface(3, "2.09999", clear="0.8"), surface(4, "3", clear="0.8")],
                     ["N-BK7", "AIR", "N-BK7"], edge="2")
    other = sequence([surface(1, "0", clear="0.8", radius="5", conic="-1"),
                      surface(2, "0.8", clear="0.4", edge_radius_mm="0.5005")], ["N-BK7"], edge="2")
    doc = _project(model)
    doc["optical_models"].append({"model_id": "other", "model": other})
    doc["components"].append(declared_component("F", "lens", "other", position=(1.29997, 0, 0)))
    a = PlacedBody(body_of(_element(model)), ORIGIN, IDENTITY)
    b = body_of(_element(other), instance_id="F")
    for rims in (None, {("F", None): {"S2": RimSpec(2)}}):
        placed = PlacedBody(b if rims is None else with_rims(b, rims[("F", None)]), (0, 0, 1.29997), IDENTITY)
        (error,) = pair_issues(a, placed)
        assert error.code == "OPTICAL_BODIES_OVERLAP" and error.value_mm == 0.00003
        assert error.position_mm == (1.0, 0.0, 1.399985)
        assert "1.399985" in error.message and "overlap by 0 mm" not in error.message
        assert "S1-S2" in error.message and "S3-S4" not in error.message
        with pytest.raises(LocalRunError, match="OPTICAL_BODIES_OVERLAP"):
            lower_project(doc, flat_rims=rims)


def test_two_native_platform_edges_enclose_an_overlap_even_without_a_finish():
    # The shared sag is 4 - (r² - 16)²/64. Only B is flat at the peak r = 4.
    profile = dict(clear="3.8", radius="1", conic="-1", aspheric_coefficients=["-0.015625"])
    first = sequence([surface(1, "0", clear="3.8"), surface(2, "4", edge_radius_mm="4.003", **profile)], ["N-BK7"])
    last = sequence([surface(1, "0", edge_radius_mm="3.997", **profile), surface(2, "7", clear="3.8")], ["N-BK7"])
    a, b = body_of(_element(first)), body_of(_element(last), instance_id="F")
    depth = (3.997**2 - 16)**2 / 64 - 0.000004
    for left, right in ((a, b), (with_rims(a, {"S1": RimSpec(10)}), b),
                        (with_rims(a, {"S2": RimSpec(10)}), with_rims(b, {"S1": RimSpec(10)}))):
        p = PlacedBody(left, ORIGIN, IDENTITY)
        q = PlacedBody(right, (0, 0, 4.000004), IDENTITY)
        for order in ((p, q), (q, p)):
            (error,) = pair_issues(*order)
            assert error.code == "OPTICAL_BODIES_OVERLAP" and error.value_mm == round(depth, 6)
            assert error.position_mm[0] == 4.0


@pytest.mark.parametrize("reverse", [False, True])
def test_a_second_slab_cannot_mask_an_interior_peak_between_two_radial_samples(reverse):
    # S2 = 8 + u0² - (r² - u0)². At both adjacent grid points the second slab's
    # constant 1.2 nm clearance is closer, but the first slab crosses the plate.
    u0 = 1 + 1 / 512
    model = sequence([surface(1, "0", clear="0.8"),
                      surface(2, "8", clear="0.8", sag=_normalized_quadratic("8.015625"), aspheric_coefficients=["-1"]),
                      surface(3, "10.0039092", clear="0.8"), surface(4, "11", clear="0.8")],
                     ["N-BK7", "AIR", "N-BK7"], edge="2")
    plate = sequence([surface(1, "0", clear="0.8"), surface(2, "1", clear="0.8")], ["N-BK7"], edge="2")
    a = PlacedBody(body_of(_element(model)), ORIGIN, IDENTITY)
    b = body_of(_element(plate), instance_id="F")
    q = (0.0, 1.0, 0.0, 0.0) if reverse else IDENTITY
    (issue,) = pair_issues(a, PlacedBody(b, (0, 0, 9.003908 + int(reverse)), q))
    assert issue.code == "OPTICAL_BODIES_OVERLAP"
    assert issue.position_mm[0] == round(math.sqrt(u0), 6)
    assert issue.value_mm == round(8 + u0**2 - 9.003908, 6)
    # Remove 5 nm from the first-facing side without changing the rear clearance.
    plate["surfaces"][1]["vertex_z_mm"] = "0.999995"
    thinner = body_of(_element(plate), instance_id="F")
    assert pair_issues(a, PlacedBody(thinner, (0, 0, 10.003908 if reverse else 9.003913), q)) == []


def test_switching_the_limiting_faces_can_be_the_only_peak_of_a_slab_pair():
    # A curved shell of constant thickness 30 nm passes through a flat one.
    # The signed overlap has a cusp at r² = 1.00195. The rear slabs have a
    # constant 10 nm clearance that masks both sides of this cusp.
    profile = dict(clear="0.8", radius="0.5", conic="-1")
    left = sequence([surface(1, "0", **profile), surface(2, "0.00003", **profile),
                     surface(3, "6.00001", clear="0.8"), surface(4, "7", clear="0.8")],
                    ["N-BK7", "AIR", "N-BK7"], edge="2")
    right = sequence([surface(1, "0", clear="0.8"), surface(2, "0.00003", clear="0.8"),
                      surface(3, "3.99805", clear="0.8"), surface(4, "4.99805", clear="0.8")],
                     ["N-BK7", "AIR", "N-BK7"], edge="2")
    a = PlacedBody(body_of(_element(left)), ORIGIN, IDENTITY)
    b = PlacedBody(body_of(_element(right), instance_id="F"), (0, 0, 1.00195), IDENTITY)
    (error,) = pair_issues(a, b)
    assert error.code == "OPTICAL_BODIES_OVERLAP" and error.value_mm == 0.00003
    assert error.position_mm == (round(math.sqrt(1.00195), 6), 0, 1.001965)


def test_a_peak_between_boundary_rings_must_survive_the_contact_bounds_check():
    # z = 1 + 2500 r^16 (1 - r²) peaks at sqrt(8/9), about 5 mm above
    # the nearest sampled ring. Both parts are thinner than that difference at their edges.
    peak = 1 + 2500 * (8 / 9)**8 / 9
    a = sequence([surface(1, "0", clear="0.8"),
                  surface(2, "1", clear="0.8", aspheric_coefficients=["0"] * 6 + ["2500", "-2500"])],
                 ["N-BK7"], edge="1")
    b = sequence([surface(1, "0", clear="0.8"), surface(2, "1", clear="0.8")], ["N-BK7"], edge="1")
    left = PlacedBody(body_of(_element(a)), ORIGIN, IDENTITY)
    right = PlacedBody(body_of(_element(b), instance_id="F"), (0, 0, peak - 0.005), IDENTITY)
    (issue,) = pair_issues(left, right)
    assert issue.code == "OPTICAL_BODIES_OVERLAP" and issue.value_mm == 0.005
    assert issue.position_mm[0] == round(math.sqrt(8 / 9), 6)


def test_the_maximum_shared_length_can_lie_between_two_individual_overlap_peaks():
    # Each slab overlaps by at most 0.8 nm. Halfway between their peaks in u = r²
    # their overlaps are both 0.55 nm and sum to more than the 1 nm tolerance.
    # The constant 1.14 nm clearance between the inner planes masks the grid samples.
    centre, shift = 1 + 1 / 512, 0.0005

    def peak(index, z, u):
        return surface(index, z, clear="0.8", sag=_normalized_quadratic(str(8 * u)), aspheric_coefficients=["-1"])

    left = sequence([surface(1, "0", clear="0.8"), peak(2, "8", centre - shift),
                     surface(3, "9.5029087", clear="0.8"), peak(4, "18", centre + shift)],
                    ["N-BK7", "AIR", "N-BK7"], edge="2")
    right = sequence([surface(1, "0", clear="0.8"), surface(2, "0.5", clear="0.8"),
                      surface(3, "10.00200390625", clear="0.8"), surface(4, "10.50200390625", clear="0.8")],
                     ["N-BK7", "AIR", "N-BK7"], edge="2")
    a = PlacedBody(body_of(_element(left)), ORIGIN, IDENTITY)
    offset = 8 + (centre - shift)**2 - 0.8e-6
    b = PlacedBody(body_of(_element(right), instance_id="F"), (0, 0, offset), IDENTITY)
    (issue,) = pair_issues(a, b)
    assert issue.code == "OPTICAL_BODIES_OVERLAP"
    assert issue.position_mm[0] == round(math.sqrt(centre), 6)


@pytest.mark.parametrize("obstruction, expected", [(1.0002, None), (1.0003, "OPTICAL_BODIES_TOUCH"),
                                                   (1.0009, "OPTICAL_BODIES_OVERLAP")])
def test_a_stop_obstruction_can_enter_another_plate_in_a_sub_grid_annulus(obstruction, expected):
    def stop(name, outer, opening, disc):
        model = SimpleNamespace(model_kind="APERTURE_STOP", opening_radius_mm=opening, opening_half_widths_mm=None,
                                obstruction_radius_mm=disc, edge_radius_mm=outer)
        geometry = SimpleNamespace(kind="CYLINDER", diameter_mm=2 * outer, z_min_mm=0, z_max_mm=1)
        body = body_of(SimpleNamespace(instance_id=name, model=model), design_geometry=geometry)
        return PlacedBody(body, ORIGIN, IDENTITY)

    # Only the outer wall of A's opening and B's central disc can meet.
    issues = pair_issues(stop("A", 2, 1.0003, None), stop("B", 3, 2.3, obstruction))
    assert [issue.code for issue in issues] == ([] if expected is None else [expected])
    if expected is not None:
        assert issues[0].value_mm == (1.0 if expected == "OPTICAL_BODIES_OVERLAP" else 0.0)


def test_a_sub_grid_shoulder_with_two_positive_endpoints_still_finds_the_crossing():
    # The 0.28 micrometre arc is narrower than a regular 2 / 1024 mm radial grid cell.
    # The back slope 0.2 r equals the tangent arc slope strictly inside this interval.
    body = body_of(_element(_lens(back="0.39997")))
    made = with_rims(body, {"S1": RimSpec(2, 0.0004)})
    arc = made.surfaces[0].rim.shoulder
    for radius in (arc.start_radius_mm, arc.end_radius_mm):
        assert made.surfaces[1].z(radius, 0) > made.surfaces[0].z(radius, 0)
    (issue,), (gap,) = element_issues(made)
    section = next(s for s in gap["profile_comparison"]["sections"] if s["front"] == "SHOULDER")
    r = section["min_at_radius_mm"]
    assert issue.reason == "FINITE_BODY_INTERSECTION" and section["min_thickness_mm"] < -1e-6
    assert arc.start_radius_mm < r < arc.end_radius_mm
    assert (arc.center_r_mm - r) / math.sqrt(arc.radius_mm**2 - (arc.center_r_mm - r)**2) == pytest.approx(0.2 * r, abs=1e-6)


def test_a_bevel_cannot_hide_negative_material():
    body = body_of(_element(_lens()))
    made = with_rims(body, {"S1": RimSpec(2, bevel_width_mm=0.8)})
    (error,), (gap,) = element_issues(made)
    assert error.reason == "FINITE_BODY_INTERSECTION" and gap["edge_thickness_mm"] == -0.1


def test_invalid_dimensions_inconsistent_edges_and_unresolved_shoulders_are_rejected():
    for bad in (math.inf, math.nan, True, -1, 0):
        with pytest.raises(ValueError):
            RimSpec(bad)
    body = body_of(_element(_lens()))
    for choices in ({}, {"missing": RimSpec(2)}, {"S1": RimSpec(1)}, {"S1": RimSpec(3)},
                    {"S1": RimSpec(3), "S2": RimSpec(4)}, {"S1": RimSpec(2, bevel_width_mm=1.1)}):
        with pytest.raises(ValueError):
            with_rims(body, choices)
    with pytest.raises(ValueError, match="outside the clear aperture"):
        with_rims(body_of(_element(_lens(clear="1"))), {"S1": RimSpec(2, 0.01)})


def test_section_reports_world_circles_and_conservative_band_bound():
    body = body_of(_element(_lens()))
    upright = PlacedBody(body, (3.0, 4.0, 10.0), IDENTITY)
    section = rim_section(upright, axial_band_mm=(10.75, 11.0))
    assert section["front_center_mm"] == [3, 4, 10.5] and section["back_z_mm"] == [11.2, 11.2]
    assert section["radial_upper_mm"] == 7 and section["radial_exact"]
    assert not rim_section(upright, axial_band_mm=(7, 8))["radial_exact"]
    assert rim_section(upright, radius_mm=0.5)["front_z_mm"] == pytest.approx([10.125] * 2)
    tilted = PlacedBody(body, ORIGIN, (math.cos(math.pi / 12), 0, math.sin(math.pi / 12), 0))
    lo, hi = 0.2, 1.6
    tilted_section = rim_section(tilted, axial_band_mm=(lo, hi))
    assert tilted_section["front_z_mm"] == pytest.approx([0.5 * math.cos(math.pi / 6) + d for d in (-1, 1)])
    assert not tilted_section["radial_exact"]
    for angle in range(80):
        x, y, z = tilted.to_world((2 * math.cos(angle), 2 * math.sin(angle), 0.8))
        if lo <= z <= hi:
            assert math.hypot(x, y) <= tilted_section["radial_upper_mm"]
    with pytest.raises(ValueError, match="band"):
        rim_section(upright, axial_band_mm=(1, -1))
    with pytest.raises(ValueError, match="radius"):
        rim_section(upright, radius_mm=2.1)


def test_selected_finish_isolated_from_cached_checks_and_other_bodies():
    base = PlacedElement(_element(_lens()), ORIGIN, IDENTITY)
    assert body_key(base)
    selected = replace(base, rims={"S1": RimSpec(2)})
    assert body_key(selected) is None
    memo = {}

    def cache(key, make):
        if key not in memo:
            memo[key] = make()
        return memo[key]

    assert not inspect_optical_solids([base], memo=cache).valid
    assert inspect_optical_solids([selected], memo=cache).valid
    assert not inspect_optical_solids([base], memo=cache).valid
    other = replace(base, instance_id="other", position_mm=(0.0, 0.0, 10.0))
    report = inspect_optical_solids([selected, other], memo=cache)
    assert [e.instance_id for e in report.errors] == ["other"]
    overlap = inspect_optical_solids([selected, replace(selected, instance_id="other")])
    assert "OPTICAL_BODIES_OVERLAP" in [e.code for e in overlap.errors]


def test_cli_keeps_the_unmodified_status_and_compares_the_selected_member(tmp_path, capsys):
    doc = _project(_lens(), member=True)
    path = tmp_path / "singlet.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    args = ["project", "solids", str(path), "--rim", "E/LENS", "S1", "2", "0", "0"]
    assert main(args) == 1
    reply = json.loads(capsys.readouterr().out)
    assert reply["status"] == "INVALID" and reply["rim_inspection"]["status"] == "VALID"
    assert reply["project_hash"] == load_project(doc).content_hash()
    assert main(args + args[3:]) == 64
    assert "duplicate" in capsys.readouterr().err


def test_explicit_request_refuses_invalid_geometry_unused_selectors_and_disabled_checks():
    doc = _project(_lens())
    for rims in ({}, {("E", "missing"): {"S1": RimSpec(2)}}, {("E", None): {"S3": RimSpec(2)}},
                 {("E", None): {"S1": RimSpec(2, 0.02)}}, {("E", None): {"S1": RimSpec(2, bevel_width_mm=0.01)}}):
        with pytest.raises(LocalRunError):
            flat_rim_request(doc, rims)
    choices = {("E", None): {"S1": RimSpec(2)}}
    with pytest.raises(LocalRunError, match="all solid checks"):
        lower_project(doc, flat_rims=choices, check_solids=False)
    with pytest.raises(LocalRunError, match="SURFACES_INTERSECT"):
        flat_rim_request(_project(_lens(back="0.3")), choices)
    with pytest.raises(LocalRunError, match="SURFACES_INTERSECT"):
        flat_rim_request(doc, {("E", None): {"S2": RimSpec(2)}})


@pytest.mark.parametrize(("member", "model"), [(False, _lens), (True, _lens), (False, _normalized_lens)])
def test_flat_rim_request_is_independent_replayable_and_obeys_the_declared_platform(member, model):
    doc = _project(model(), member=member)
    original = load_project(doc).content_hash()
    baseline = lower_project(doc, check_solids=False)
    choices = {("E", "LENS" if member else None): {"S1": RimSpec(2)}}
    assert not baseline.solids.valid
    assert inspect_lowered(baseline, load_project(doc), rims=choices).valid
    lowered = lower_project(doc, flat_rims=choices)
    request = flat_rim_request(doc, choices)
    assert request == lowered.request and lowered.solids.valid
    assert request.project.revision_id == original
    assert inspect_lowered(lowered, load_project(doc), edge_band=EdgeThicknessBand(review_ratio=0.5)).valid
    assert repose_refusal(load_project(doc), lowered) is not None
    with pytest.raises(LocalRunError, match="nominal poses"):
        reposed_lowering(lowered, load_project(doc), components=["E"])
    assert lowered.engine_input_hash == hash_exact(request.model_dump(mode="json")) != baseline.engine_input_hash
    replay = ValidationRequest.model_validate_json(request.model_dump_json())
    front = next(c for c in replay.project.components if c.instance_id == "E").surfaces[0]
    assert front.profile_edge.explicit_flat and front.profile_edge.edge.radius_mm == 1
    assert front.surface_id == ("LENS-S1" if member else "S1")
    result = validate(replay)
    assert arrivals(result, "P")
    assert result.manifest.input_hash == lowered.engine_input_hash
    assert load_project(doc).content_hash() == original
    with pytest.raises(LocalRunError, match="SURFACES_INTERSECT"):
        lower_project(doc)

    # A ray displaced from the clear aperture must stop at the selected platform.
    doc["components"][0]["nominal_pose"]["position_mm"][1] = 1.5
    with pytest.raises(ValueError, match="Project differs"):
        inspect_lowered(lowered, load_project(doc))
    moved = flat_rim_request(doc, choices)
    clipped, paths = validate_with_ray_paths(moved)
    assert paths.input_hash != lowered.engine_input_hash
    assert not arrivals(clipped, "P")
    chief = next(p for p in paths.paths if p.parent_path_id is None)
    assert chief.termination == "CLIPPED"
    assert chief.chief_points_mm[-1] == pytest.approx((0.5, 1.5, 0), abs=1e-8)


@pytest.mark.parametrize("make", [_lens, _normalized_lens])
def test_project_flat_platform_is_checked_and_traced_on_a_compound_member(make):
    model = make()
    baseline = load_project(_project(model, member=True))
    with pytest.raises(LocalRunError, match="SURFACES_INTERSECT"):
        lower_project(baseline)
    payload = baseline.payload()["optical_models"][0]["model"]["surfaces"][0]
    assert "rim_finish" not in payload and "odd_aspheric_coefficients" not in payload
    model["surfaces"][0]["rim_finish"] = "FLAT"
    doc = _project(model, member=True)
    declared = load_project(doc)
    assert declared.content_hash() != baseline.content_hash()
    lowered = lower_project(load_project(declared.payload()))
    assert lowered.solids.valid
    gap = lowered.solids.elements[0]["gaps"][0]
    assert gap["clear_aperture_min_thickness_mm"] == -0.8
    assert gap["profile_comparison"]["basis"] == "EXPLICIT_RIM"
    assert gap["profile_comparison"]["checked_clear_min_thickness_mm"] == pytest.approx(0.4)
    assert gap["profile_comparison"]["rims"]["S1"]["platform_z_mm"] == 0.5
    assert arrivals(validate(lowered.request), "P")
    doc["components"][0]["nominal_pose"]["position_mm"][1] = 1.5
    request = lower_project(doc).request
    front = next(c for c in request.project.components if c.instance_id == "E").surfaces[0]
    assert front.profile_edge.explicit_flat
    result, paths = validate_with_ray_paths(request)
    assert not arrivals(result, "P")
    chief = next(p for p in paths.paths if p.parent_path_id is None)
    assert chief.termination == "CLIPPED"
    assert chief.chief_points_mm[-1] == pytest.approx((0.5, 1.5, 0), abs=1e-8)


def test_flat_platform_at_a_cemented_interface_checks_both_glass_intervals():
    from declared_helpers import flint

    model = sequence([surface(1, "0", clear="1.5"),
                      surface(2, "1", radius="1", conic="-1", clear="1", edge_radius_mm="1", rim_finish="FLAT"),
                      surface(3, "1.8", clear="2")], ["N-BK7", "FLINT"], edge="2")
    doc = _project(model)
    doc["model_materials"].append(flint())
    lowered = lower_project(doc)
    first, last = lowered.solids.elements[0]["gaps"]
    assert first["edge_thickness_mm"] == 1.5
    assert last["edge_thickness_mm"] == 0.3
    assert last["profile_comparison"]["checked_clear_min_thickness_mm"] == pytest.approx(.3)
    assert arrivals(validate(lowered.request), "P")
    model["surfaces"][1].pop("rim_finish")
    with pytest.raises(LocalRunError, match="SURFACES_INTERSECT"):
        lower_project(doc)


def test_project_flat_finish_needs_a_real_round_edge_and_positive_glass():
    model = _normalized_lens()
    first = model["surfaces"][0]
    first["rim_finish"] = "FLAT"
    first["sag"]["terms"][0]["value_mm"] = "1"
    with pytest.raises(ValueError, match="rotational"):
        _element(model)
    del first["sag"], first["edge_radius_mm"]
    with pytest.raises(ValueError, match="edge_radius_mm"):
        _element(model)
    model = _lens(back="0.3")
    model["surfaces"][0]["rim_finish"] = "FLAT"
    with pytest.raises(LocalRunError, match="SURFACES_INTERSECT"):
        lower_project(_project(model))
