"""Physical sides of finite mirrors, including the air walls of a bore and independent coatings.

The aperture is a square channel. The two launch directions hit the same two walls in opposite order.
The second setup sends light to one face from air and through a glass slab from the opposite direction.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

from declared_helpers import BAND, compound_model, cylinder, declared_component, nbk7, with_models
from facet_helpers import extruded, ring
from local_helpers import ALONG_X, FLAT_MIRROR, POWER_W, catalog_document, element, plane, product_document, project, source
from os_optics import ValidationRequest
from os_optics._vendor.shared_contracts.design_catalog.optical_catalog import PosedSurfaceV1
from os_optics._vendor.shared_contracts.optical_design.optical_model import FacetGroupV1
from os_optics.assembly_plan.beam_routes import STEP_REFLECT, catalog_response, polarized_response
from os_optics.composition.importing import rename_model_references
from os_optics.config import DEFAULT_NUMERICAL_CONFIG
from os_optics.contracts import MirrorInteraction, MirrorResponse
from os_optics.local import ParaxialError, json_api, load_project, load_public_catalog, lower_project, paraxial_analysis, run_optical_project
from os_optics.local.project_ops import coatings_of, materials_of
from os_optics.local.validity import element_scope_issues
from os_optics.optical_view.glb import parse_glb, scene_glb_bytes
from os_optics.optics.materials.library import MaterialLibrary
from os_optics.optics.polarization.routing import ROUTE_PASS, PolarizationRouter
from os_optics.scene.lower import lower_scene
from os_optics.validation import resonance
from os_optics.validation.ray_paths import validate_with_ray_paths
from os_optics.viewer.model import view_document
from os_optics.viewer.optical import optical_scene_from
from test_facet_solid_project import _nbk7_index, _solid_model

IDENTITY = (1.0, 0.0, 0.0, 0.0)
REVERSE = (0.0, 1.0, 0.0, 0.0)


def _coating(name, reflectance, *, low="400", high="1100", angle="90"):
    return {"coating_id": name, "kind": "METALLIC_REFLECTOR", "display_name": name, "basis": "Synthetic constant response",
            "bands": [{"min_nm": low, "max_nm": high, "reflectance": str(reflectance), "transmittance": "0", "status": "SPECIFIED"}],
            "valid_aoi_deg": {"min_deg": "0", "max_deg": angle, "status": "SPECIFIED"}}


def _posed(k=1, *, origin=(0, 0, 0), normal=(0, 0, 1), u=(1, 0, 0), half=(5, 5), **fields):
    return {"surface_id": f"S{k}", "origin_mm": list(map(str, origin)), "normal": list(map(str, normal)),
            "u_axis": list(map(str, u)), "clear_half_widths_mm": list(map(str, half)), "medium_front": "AIR",
            "medium_back": "AIR", "traced": "REFLECTED", "status": "SPECIFIED", **fields}


def _set(surfaces, *, centre=("0", "0", "0")):
    return {"model_id": "Mirror", "model": {"model_kind": "SURFACE_SET", "surfaces": surfaces,
            "fidelity": "SPECIFICATION_ENVELOPE", "approximations": ["IDEAL_SURFACE_FIGURE", "TRANSMITTED_LIGHT_NOT_TRACED"],
            "status": "SPECIFIED", "valid_band_nm": dict(BAND)},
            "design_geometry": {"kind": "BOX", "center_mm": list(centre), "half_extents_mm": ["5", "5", "2"], "status": "SPECIFIED"}}


def _probe(name, position, quaternion, count=16):
    launch = source(name, position=position, quaternion=quaternion)
    launch["source_model"] = {"model_kind": "SAMPLED_INTENSITY", "wavelength_nm": 780.0, "power_w": POWER_W,
                              "intensity_map": {"grid": {"column_count": 1, "row_count": 1, "pitch_mm": [0.001, 0.001]},
                                                "values": [[1.0]], "unit": "RELATIVE", "interpolation": "PIECEWISE_CONSTANT"},
                              "angular_law": "COLLIMATED", "sampling": {"sample_count": count, "seed": 9}}
    return launch


def _channel(side):
    launches = []
    for name, a, b in (("AB", 0.5, 0.4), ("BA", 0.4, 0.5)):
        horizontal, vertical = ((0.25, 0.15) if a > b else (0.15, 0.25))
        aim = np.array([math.sqrt(1 + a * a + b * b) + 1, -b, a, 0.0])
        launches.append(_probe(name, (horizontal - 2 * a, vertical - 2 * b, -2.0), aim / np.linalg.norm(aim)))
    if side == "reference":
        # Exactly the same four walls, with their normals pointing into the channel.
        faces = [_posed(1, normal=(-1, 0, 0), u=(0, 1, 0), half=(1, 1.5), coating_id="M"),
                 _posed(2, origin=(-2, 0, 0), normal=(1, 0, 0), u=(0, 1, 0), half=(1, 1.5), coating_id="M"),
                 _posed(3, origin=(-1, 1, 0), normal=(0, -1, 0), half=(1, 1.5), coating_id="M"),
                 _posed(4, origin=(-1, -1, 0), normal=(0, 1, 0), half=(1, 1.5), coating_id="M")]
        model, materials, position = _set(faces, centre=("-1", "0", "0")), [], (1.0, 0.0, 1.5)
    else:
        vertices, triangles = ring(4, 1, 2, 0, 3, decimals=9)
        points = [(x - y, x + y, z) for x, y, z in vertices]
        inside = [k for k in range(len(triangles)) if k % 8 in (2, 3)]
        walls = {"triangles": inside, "traced": "REFLECTED", "coating_id": "M"}
        if side is not None:
            walls["reflective_side"] = side
        black = {"triangles": [k for k in range(len(triangles)) if k not in inside], "traced": "ABSORBED"}
        model = _solid_model("Mirror", points, triangles, facet_groups=[walls, black])
        materials, position = [nbk7()], (0.0, 0.0, 0.0)
    part = declared_component("Part", "other_optical", "Mirror", position=position, quaternion=IDENTITY)
    return with_models(project([*launches, part], [plane("D", (0.0, 0.0, 4.0), IDENTITY)]),
                       [model], materials, [_coating("M", "0.9")])


def _part_view(run):
    scene = run.optical_view
    view = view_document(optical_scene_from(scene, *parse_glb(scene_glb_bytes(scene))))
    return next(p for p in view["parts"] if p["id"] == "Part")


@pytest.mark.parametrize("side", [None, "INSIDE"])
def test_the_solid_side_remains_the_default_in_an_air_channel(side):
    doc = _channel(side)
    run = run_optical_project(doc)
    assert run.result.power_budget.conserved
    assert len(run.result.paths) == 32
    assert all(p.termination == "BLOCKED_BY_BACK_SIDE" for p in run.result.paths)
    assert run.result.observations[0].total_power_W == 0
    if side is None:
        group = load_project(doc).payload()["optical_models"][0]["model"]["facet_groups"][0]
        assert "reflective_side" not in group and "outside_coating_id" not in group
        assert "mirror_facets" not in _part_view(run)["facts"]


@pytest.mark.parametrize("side", ["OUTSIDE", "BOTH"])
def test_the_air_walls_of_a_bore_match_finite_mirrors_in_both_reflection_orders(side):
    run = run_optical_project(_channel(side))
    reference = run_optical_project(_channel("reference"))
    assert run.result.power_budget.conserved and reference.result.power_budget.conserved
    assert _part_view(run)["facts"]["mirror_facets"] == [{"group_index": 0, "triangle_count": 8, "reflective_side": side}]
    detector, expected = run.result.observations[0], reference.result.observations[0]
    assert detector.total_power_W == pytest.approx(2 * POWER_W * 0.9**2)
    assert sum(line.counted_crossing_count for line in detector.sampled_light) == 32
    for line, known in zip(detector.sampled_light, expected.sampled_light, strict=True):
        assert line.source_id == known.source_id
        assert line.crossings.sample_index == known.crossings.sample_index
        for name in ("u_mm", "v_mm", "direction_u", "direction_v", "direction_n", "power_W"):
            np.testing.assert_allclose(getattr(line.crossings, name), getattr(known.crossings, name), atol=1e-13, rtol=0)
    sequences = {p.source_id: tuple(hit for hit in p.lineage if hit.endswith(":reflect")) for p in run.result.paths}
    assert len(sequences["AB"]) == 2 and sequences["AB"] == sequences["BA"][::-1]


def _slab(*, facets, positive, attrs, coatings, sampled=False, unit=False):
    if facets:
        vertices, triangles, faces = extruded([(-5, -2), (5, -2), (5, 2), (-5, 2)], 5)
        group = {"traced": "REFLECTED", "triangles": faces[4], **attrs}
        mirror, materials = _solid_model("Mirror", vertices, triangles, facet_groups=[group]), [nbk7()]
    else:
        mirror, materials = _set([_posed(**attrs)]), []
    models = [mirror]
    if unit:
        models.append(compound_model("Unit", [("A", "Mirror", (0.0, 0.0, 0.0), IDENTITY)], cylinder("18", "-3", "3")))
    position, orientation = ((0.0, 0.0, 10.0), REVERSE) if positive else ((0.0, 0.0, -10.0), IDENTITY)
    src = _probe("L", position, orientation, count=64) if sampled else source("L", position=position, quaternion=orientation, waist_mm=0.2)
    part = declared_component("Part", "other_optical", models[-1]["model_id"], quaternion=IDENTITY)
    detector = plane("D", (0.0, 0.0, 5.0 if positive else -5.0), IDENTITY)
    return with_models(project([src, part], [detector]), models, materials, coatings)


@pytest.mark.parametrize("facets", [False, True])
@pytest.mark.parametrize("positive", [False, True])
@pytest.mark.parametrize("sampled", [False, True])
def test_coatings_on_opposite_sides_have_independent_powers_and_scope(facets, positive, sampled):
    # The negative-side record is measured in a different spectral band. Its warning belongs there alone.
    coatings = [_coating("HIGH", "0.9"), _coating("LOW", "0.25", high="600")]
    attrs = ({"coating_id": "LOW", "outside_coating_id": "HIGH"} if facets
             else {"coating_id": "HIGH", "back_coating_id": "LOW"})
    attrs["reflective_side"] = "BOTH"
    doc = _slab(facets=facets, positive=positive, attrs=attrs, coatings=coatings, sampled=sampled, unit=sampled)
    doc["optical_models"][0]["model"]["valid_band_nm"]["max_nm"] = "600"
    run = run_optical_project(doc)
    assert run.result.power_budget.conserved
    n = _nbk7_index(780.0)
    transmission = (4 * n / (1 + n)**2)**2 if facets and not positive else 1.0
    power = POWER_W * (0.9 if positive else 0.25) * transmission
    if sampled:
        # The detector is crossed twice, once in each direction. Read the returning crossings.
        (line,) = run.result.observations[0].sampled_light
        x = line.crossings
        returning = [p for p, d in zip(x.power_W, x.direction_n, strict=True) if (d > 0.0) == positive]
        assert len(returning) == 64
        assert sum(returning) == pytest.approx(power, rel=1e-11)
    else:
        (path,) = run.result.paths
        assert path.final_power_W == pytest.approx(power, rel=1e-11)
    for p in run.result.paths:
        (segment,) = [s for s in p.segments if s.end_event == "reflect"]
        assert segment.mirror_incidence_side == ("positive" if positive else "negative")
    problem = [i for i in run.model_scope_issues if i.code == "COATING_WAVELENGTH_OUTSIDE_BANDS"]
    if positive:
        assert not problem
    else:
        (issue,) = problem
        assert issue.details["mirror_incidence_side"] == "negative"
        assert issue.validity[0].maximum == 600.0
        assert issue.surface_id == ("A-" if sampled else "") + ("facets.t8" if facets else "S1")
    if not facets and not sampled:
        (face,) = _part_view(run)["surfaces"]
        assert face["reflective_side"] == "BOTH" and face["back_coating_kind"] == "METALLIC_REFLECTOR"
    if facets and sampled:
        (group,) = _part_view(run)["facts"]["mirror_facets"]
        assert group == {"member_id": "A", "group_index": 0, "triangle_count": 2, "reflective_side": "BOTH"}


@pytest.mark.parametrize("side,positive,allowed", [
    (None, True, True), (None, False, False), ("FRONT", True, True), ("BACK", False, True),
    ("FRONT", False, False), ("BACK", True, False), ("BOTH", False, True), ("BOTH", True, True)])
def test_a_posed_mirror_does_not_flip_its_geometry_to_choose_a_side(side, positive, allowed):
    doc = _slab(facets=False, positive=positive, attrs={"reflective_side": side}, coatings=[])
    run = run_optical_project(doc)
    (path,) = run.result.paths
    assert path.termination == ("ESCAPED" if allowed else "BLOCKED_BY_BACK_SIDE")
    face = _part_view(run)["surfaces"][0]
    assert face["normal"] == [0.0, 0.0, 1.0] and face.get("reflective_side") == side
    if side is None:
        surface = load_project(doc).payload()["optical_models"][0]["model"]["surfaces"][0]
        assert "reflective_side" not in surface and "back_coating_id" not in surface
        assert "mirror_incidence_side" not in path.segments[0].model_dump()


@pytest.mark.parametrize("facets", [False, True])
def test_one_coating_can_leave_the_other_side_ideal_and_is_a_real_dependency(facets):
    attrs = {"reflective_side": "BOTH", "outside_coating_id" if facets else "back_coating_id": "DARK"}
    doc = _slab(facets=facets, positive=facets, attrs=attrs, coatings=[_coating("DARK", "0.12")])
    run = run_optical_project(doc)
    assert run.result.paths[0].final_power_W == pytest.approx(POWER_W * 0.12)
    model = doc["optical_models"][0]["model"]
    assert coatings_of(model) == ["DARK"]
    renamed = rename_model_references(model, {}, {"DARK": "PAINT"}, {})
    assert coatings_of(renamed) == ["PAINT"]
    assert materials_of(model) == (["N-BK7"] if facets else [])
    (row,) = [e for e in run.summary()["element_models"] if e["instance_id"] == "Part"]
    (mirror,) = row["mirror_sides"]
    assert mirror["positive" if facets else "negative"] == {"coating_id": "DARK"}
    assert mirror["negative" if facets else "positive"] == {"ideal": True}
    assert "ideal_reflectors" not in row
    del doc["model_coatings"]
    assert not json_api.check_project(doc)["ok"]


def test_only_mirrors_have_reflecting_sides_and_only_two_sided_mirrors_have_a_second_response():
    with pytest.raises(ValidationError, match="reflective_side"):
        FacetGroupV1(triangles=(0,), traced="ABSORBED", reflective_side="OUTSIDE")
    with pytest.raises(ValidationError, match="reflective_side"):
        PosedSurfaceV1.model_validate(_posed(traced="TRANSMITTED", medium_front="N-BK7", reflective_side="BACK"))
    with pytest.raises(ValidationError, match="outside_coating_id"):
        FacetGroupV1(triangles=(0,), traced="REFLECTED", reflective_side="OUTSIDE", outside_coating_id="M")
    with pytest.raises(ValidationError, match="back_coating_id"):
        PosedSurfaceV1.model_validate(_posed(back_coating_id="M"))
    with pytest.raises(ValidationError, match="negative_response"):
        MirrorInteraction(negative_response=MirrorResponse())
    assert "negative_response" not in MirrorInteraction().model_dump()


@pytest.mark.parametrize("sampled", [False, True])
def test_independent_coating_accounts_for_untraced_transmission_and_the_absorbed_remainder(sampled):
    coating = _coating("FILM", "0.25")
    coating["bands"][0]["transmittance"] = "0.55"
    attrs = {"reflective_side": "BOTH", "back_coating_id": "FILM"}
    doc = _slab(facets=False, positive=False, attrs=attrs, coatings=[coating], sampled=sampled)
    result = run_optical_project(doc).result
    assert result.power_budget.conserved
    (line,) = result.power_budget.lines
    assert line.sinks == pytest.approx({"ESCAPED": 0.25 * POWER_W, "UNTRACED_TRANSMISSION": 0.55 * POWER_W,
                                        "COATING_ABSORPTION": 0.2 * POWER_W})
    assert all(p.termination == "ESCAPED" for p in result.paths)


def test_phase_peak_and_angle_data_come_from_the_side_that_the_ray_hits():
    from test_polarization_routing import POWER_W as launched
    from test_polarization_routing import QUARTER_WAVE_PHASES, X, Y, _phased_fold_before_polarizer

    # The 45 degree fold sees the rear coating, turning linear light circular.
    # The front would have much smaller R, an out-of-range angle and no phase retardation.
    doc = _phased_fold_before_polarizer(QUARTER_WAVE_PHASES, 45.0)
    doc["model_coatings"].append(_coating("FRONT", "0.05", angle="10"))
    face = _posed(normal=(0, 0, -1), reflective_side="BOTH", coating_id="FRONT",
                  back_coating_id=doc["model_coatings"][0]["coating_id"])
    doc["optical_models"][0] = {**_set([face]), "model_id": doc["optical_models"][0]["model_id"]}
    run = run_optical_project(doc)
    assert not run.model_scope_issues
    traced = sum(a.beam.power_W for o in run.result.observations for a in o.arrivals) / launched
    assert traced == pytest.approx(0.9 * 0.8 * (1.0 + 1.0 / 1000.0) / 2.0, rel=1e-9)
    router = PolarizationRouter.for_lowered(lower_project(doc, None))
    mirror = router.step("M", ROUTE_PASS, 780.0, (0.0, 0.0, 0.0), X, Y, router.source_state("SRC"))
    polarizer = router.step("P", ROUTE_PASS, 780.0, (0.0, 50.0, 0.0), Y, Y, mirror.state)
    assert mirror.best == pytest.approx(0.9) and not mirror.notes
    assert mirror.share * polarizer.share == pytest.approx(traced, rel=1e-9)


@pytest.mark.parametrize("front,rear", [(0.64, 0.81), (1.0, 0.25)])
def test_resonance_bounds_cover_both_sides_when_the_incident_side_is_unknown(front, rear):
    attrs = {"reflective_side": "BOTH", "back_coating_id": "B"}
    coatings = [_coating("B", rear)]
    if front != 1.0:
        attrs["coating_id"] = "F"
        coatings.append(_coating("F", front))
    doc = _slab(facets=False, positive=True, attrs=attrs, coatings=coatings)
    optical = lower_project(doc, None).request.project
    library = MaterialLibrary(optical.materials, DEFAULT_NUMERICAL_CONFIG)
    scene, _ = lower_scene(optical, DEFAULT_NUMERICAL_CONFIG, library)
    face = next(s for s in scene.surfaces if s.owner_id == "Part")
    for side, power in ((resonance.POSITIVE, front), (resonance.NEGATIVE, rear), (resonance.EITHER, max(front, rear))):
        assert resonance._coefficients(face, side, 0.0, 0.0, library, 780.0) == pytest.approx((math.sqrt(power), 0.0))


@pytest.mark.parametrize("side,positive,efl", [("BACK", False, -100.0), ("BOTH", False, -100.0), ("BOTH", True, 100.0),
                                               ("FRONT", False, None), ("BACK", True, None)])
def test_paraxial_analysis_signs_the_parent_curvature_from_the_incident_side(side, positive, efl):
    doc = _slab(facets=False, positive=positive, attrs={"radius_mm": "200", "reflective_side": side}, coatings=[])
    request = {"components": ["Part"], "wavelength_nm": 780.0, "source_id": "L"}
    if efl is None:
        with pytest.raises(ParaxialError) as info:
            paraxial_analysis(doc, request)
        assert info.value.problems[0]["code"] == "PARAXIAL_REFLECTOR_BACK_FACE"
        return
    ans = paraxial_analysis(doc, request)
    assert ans["system"]["efl_mm"] == efl
    assert ans["system"]["rear_focal_point_mm"] == [0.0, 0.0, 100.0]
    if side == "BACK":
        doc["components"] = doc["components"][1:]
        del request["source_id"]
        assert paraxial_analysis(doc, request)["system"] == ans["system"]


def test_closed_cavity_uses_the_inward_coating_of_its_second_mirror():
    from test_cavity_analysis import _q, _value, two_mirror_cavity

    doc = two_mirror_cavity("400", "200", 100.0)
    rear = _posed(radius_mm="-200", reflective_side="BOTH", coating_id="LOW", back_coating_id="HIGH")
    doc["optical_models"][1] = {**_set([rear]), "model_id": "m2"}
    doc["components"][1]["nominal_pose"]["quaternion_wxyz"] = list(ALONG_X)
    doc["model_coatings"].extend([_coating("LOW", "0.22"), _coating("HIGH", "0.94")])
    assert _value(_q(doc), "reflectance.M2") == pytest.approx(0.94)


@pytest.mark.parametrize("facets", [True, False])
def test_a_black_coating_absorbs_without_turning_the_other_side_black(facets):
    attrs = {"reflective_side": "BOTH", "outside_coating_id" if facets else "back_coating_id": "BLACK"}
    for active in (True, False):
        doc = _slab(facets=facets, positive=facets == active, attrs=attrs, coatings=[_coating("BLACK", "0")])
        result = run_optical_project(doc).result
        (line,) = result.power_budget.lines
        assert line.conserved
        if active:
            assert result.paths[0].termination == "ZERO_POWER"
            assert line.sinks["COATING_ABSORPTION"] == pytest.approx(POWER_W)
        else:
            assert result.paths[0].termination == "ESCAPED"
            assert line.sinks.get("COATING_ABSORPTION", 0.0) == 0.0


def test_a_catalog_mirror_uses_the_incident_coating_when_routing_and_neither_without_a_direction():
    catalog = catalog_document()
    product = product_document(FLAT_MIRROR, catalog)
    front = product["simulation_models"][0]["surfaces"][0]["coating_id"]
    back = next(row["coating_id"] for row in catalog["coatings"] if row["bands"][0]["reflectance"] == "0.005")
    mirror = _set([_posed(reflective_side="BOTH", coating_id=front, back_coating_id=back)])["model"]
    product["simulation_models"] = [{**mirror, "model_version": "1", "valid_band_nm": product["simulation_models"][0]["valid_band_nm"]}]
    product["frame"]["symmetry"] = "NONE"
    sku = product["optical_sku"]
    loaded = load_public_catalog(catalog)
    (model,) = loaded.get(sku).simulation_models
    assert set(model.coating_ids()) == {front, back}
    parts = [SimpleNamespace(instance_id="Part", optical_sku=sku, simulation_model=model)]
    for direction, expected in ((1, 0.005), (-1, 0.99)):
        src = source("L", position=(0., 0., -10.0 * direction), quaternion=REVERSE if direction < 0 else IDENTITY, waist_mm=0.2)
        part = element("Part", "mirror", sku, quaternion=IDENTITY)
        doc = project([src, part], [plane("D", (0., 0., -5.0 * direction), IDENTITY)])
        lowered = lower_project(doc, loaded)
        run = run_optical_project(doc, catalog=loaded)
        router = polarized_response(lowered.request, loaded, parts, engine_elements=lowered.elements)
        passage = router.step("Part", STEP_REFLECT, 780., (0., 0., 0.), (0., 0., direction), (0., 0., -direction), router.start("L"))
        assert run.result.power_budget.conserved
        assert run.result.paths[0].final_power_W == pytest.approx(POWER_W * expected)
        assert (passage.share, passage.best) == pytest.approx((expected, expected))
    assert catalog_response(loaded, parts)("Part", STEP_REFLECT, 780.) is None


@pytest.mark.parametrize("sampled, other, preview", [
    (False, "beam", 32), (True, "samples", 32), (True, "beam", 0), (True, "beam", 64),
    (True, "same_face", 0), (True, "same_face", 64),
])
def test_a_table_limit_on_the_back_only_marks_that_side_for_beams_and_unrecorded_samples(sampled, other, preview, monkeypatch):
    from os_optics.optics.rays import sampled as sampling

    monkeypatch.setattr(sampling, "DISPLAY_SAMPLES", preview)
    attrs = {"reflective_side": "BOTH", "back_coating_id": "B"}
    doc = _slab(facets=False, positive=False, attrs=attrs, coatings=[_coating("B", "0.9")], sampled=sampled)
    second = _slab(facets=False, positive=other != "same_face", attrs=attrs, coatings=[_coating("B", "0.9")],
                   sampled=other == "samples")
    if other == "same_face":
        second["components"][0]["source_model"]["wavelength_nm"] = 450.0  # inside the same coating's table
    else:
        doc["observations"].append(plane("FrontDetector", (0, 0, 5), IDENTITY))
    doc["components"].append({**second["components"][0], "instance_id": "Other"})
    lowered = lower_project(doc, None)
    # The lower-level Engine coating has a hard table edge as well as the Project's published range.
    request = lowered.request.model_dump(mode="json")
    part = next(c for c in request["project"]["components"] if c["instance_id"] == "Part")
    response = part["surfaces"][0]["interaction"]["negative_response"]
    response["coating"]["valid_wavelength_nm"] = [400.0, 500.0]
    result, paths = validate_with_ray_paths(ValidationRequest.model_validate(request))
    (problem,) = [i for i in result.issues if i.code.value == "COATING_OUT_OF_RANGE"]
    assert problem.numerical_context["mirror_incidence_side"] == "negative"
    if sampled:
        assert problem.numerical_context["sampled_ray_events"] == 64
    (finding,) = [i for i in element_scope_issues(result, lowered.elements, ray_paths=paths)
                  if i.code == "COATING_DATA_OUTSIDE_RANGE"]
    assert finding.details == {"mirror_incidence_side": "negative"}
    if sampled:
        assert finding.affected_sampled_lines == (("D", "L", 0),)
        assert not finding.affected_arrivals
    assert result.power_budget.conserved
