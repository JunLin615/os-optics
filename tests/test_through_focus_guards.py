"""When an image-plane position may share the nominal trace. Whatever stands between the two planes forces a trace of its own there, and
that trace equals a run of a Project whose plane was moved by hand."""

from __future__ import annotations

import copy
import importlib
import math
from dataclasses import replace

import numpy as np
import pytest

from os_optics import builders as B
from os_optics import evaluate
from os_optics.contracts import EngineeringComponentSnapshot, ProjectSnapshot
from os_optics.contracts.optics import AbsorberInteraction, DShapedAperture, JonesVector, PlaneSurface, PolygonAperture, SagSurface
from os_optics.contracts.request import ValidationRequest
from os_optics.local import run_optical_project
from os_optics.results import ImagingError, RunResults, load_run

from declared_helpers import declared_component, nbk7, sequence, stop_model, surface
from local_helpers import ALONG_X, PCX_F100, catalog_document, element, plane, project, quat_multiply, source, turn_about_z
from test_birefringent_crystals import displacer
from test_imaging import _covered_singlet, _lens_project
from through_focus_cases import COARSE, assert_same_analysis, evaluated, fresh, normal_of, tilted_lens, turned

module = importlib.import_module("os_optics.results.through_focus")
ONE = {"fields": (0.0,), "lines": (587.56,)}
SMALL = {**COARSE, "convergence": False}


def report_of(document, offsets, imaging=SMALL, monitor="sensor", results=None, **options):
    results = evaluated(document) if results is None else results
    return results.through_focus_imaging(monitor, {"focus_offsets_mm": list(offsets), "imaging": imaging}, **options)["positions"]


def reasons(position):
    return {(r["code"], r.get("at")) for r in position["execution"]["reasons"]}


def baffled(z_mm: float, opening: str = "0.4", **lens) -> dict:
    """The lens with a baffle ``z_mm`` along the axis, near the image plane at z = 35.81984."""

    document = tilted_lens(**{**ONE, **lens})
    document["components"].append(declared_component("BAFFLE", "aperture", "baffle", (0.0, 0.0, z_mm), (1.0, 0.0, 0.0, 0.0)))
    document["optical_models"].append(stop_model("baffle", opening_radius_mm=opening, edge_radius_mm="3", plane_z_mm="0"))
    return document


SENSOR_Z = 35.81984


@pytest.mark.parametrize("opening", ("0.4", "2"), ids=("cuts the light", "clears the light"))
def test_a_baffle_behind_the_plane_is_met_by_the_positions_behind_it(opening):
    """At +1.0 mm part of the converging cone has been cut. The nominal trace knows nothing of it."""

    document = baffled(SENSOR_Z + 0.8, opening)
    before, behind = report_of(document, (0.5, 1.0 if opening == "2" else 4.0))
    assert before["execution"] == {"path": "SHARED", "reasons": []}
    assert behind["execution"]["path"] == "RETRACED" and reasons(behind) == {("SURFACE_BETWEEN_POSITIONS", "BAFFLE/stop")}
    for position in (before, behind):
        assert_same_analysis(position["analysis"], fresh(document, "sensor", position["focus_offset_mm"], SMALL))


def test_a_baffle_before_the_plane_stops_sharing_at_the_baffle():
    """Light clipped at the baffle reaches the nominal plane without the clipped rays. A plane before the baffle still sees them."""

    document = baffled(SENSOR_Z - 1.0, "0.1")
    before, after = report_of(document, (-1.5, -0.9))
    assert before["execution"]["path"] == "RETRACED" and after["execution"]["path"] == "SHARED"
    expected = fresh(document, "sensor", -1.5, SMALL)
    assert_same_analysis(before["analysis"], expected)
    assert_same_analysis(after["analysis"], fresh(document, "sensor", -0.9, SMALL))
    arrived = [p["analysis"]["arrays"]["F0#0.rays"]["rays_arrived"][0] for p in (before, after)]
    assert arrived[0] != arrived[1]


def test_a_mount_beside_the_beam_is_not_taken_for_clear():
    """The rim of a wide stop reaches the slab only because it leans. No ray comes near it, and the position is still traced again."""

    document = baffled(SENSOR_Z + 0.3, "2.9")
    document["components"][-1]["nominal_pose"]["quaternion_wxyz"] = list(turned(1, 5.0))
    near, reached = report_of(document, (0.03, 0.05))
    assert near["execution"]["path"] == "SHARED" and near["analysis"] is not None  # (3 mm sin 5 deg = 0.261 mm)
    assert reached["execution"]["path"] == "RETRACED"
    assert_same_analysis(reached["analysis"], fresh(document, "sensor", 0.05, SMALL))


def test_a_plane_moved_through_the_cover_glass():
    """The plane 10 um behind a cover plate moves to 4 um from it, into the glass, and out on the other side."""

    document = _lens_project(_covered_singlet(8.0, 40.0, 587.5618, 0.0), waist_mm=1.0)
    clear, inside, across = report_of(document, (-0.006, -0.2, -0.6), monitor="image")
    assert clear["execution"]["path"] == "SHARED" and {p["execution"]["path"] for p in (inside, across)} == {"RETRACED"}
    for position in (clear, inside, across):
        assert_same_analysis(position["analysis"], fresh(document, "image", position["focus_offset_mm"], SMALL))
    assert {at.split("/")[0] for _, at in reasons(across)} == {"LENS"}


def test_other_observation_planes():
    """A transparent plane matters where the light crosses it, an absorbing one wherever it reaches."""

    document = tilted_lens(**ONE)
    normal = document["observations"][0]["pose"]["quaternion_wxyz"]
    document["observations"] += [plane("early", (0.0, 0.0, SENSOR_Z - 0.5), normal), plane("late", (0.0, 0.0, SENSOR_Z + 0.5), normal),
                                 plane("lengthways", (8.0, 0.0, 30.0), turned(1, 90.0))]
    for item in document["observations"][1:]:
        del item["aperture"]
    clear, early, late = report_of(document, (0.4, -0.6, 0.6))
    assert clear["execution"]["path"] == "SHARED"
    assert reasons(early) == {("PLANE_BETWEEN_POSITIONS", "observation/early")} and reasons(late) == {("PLANE_BETWEEN_POSITIONS", "observation/late")}
    for position in (clear, early, late):
        assert_same_analysis(position["analysis"], fresh(document, "sensor", position["focus_offset_mm"], SMALL))
    document["observations"][3]["absorbing"] = True
    (position,) = report_of(document, (0.4,))
    assert reasons(position) == {("PLANE_BETWEEN_POSITIONS", "observation/lengthways")}
    assert_same_analysis(position["analysis"], fresh(document, "sensor", 0.4, SMALL))


@pytest.mark.parametrize("absorbing", (False, True))
def test_an_active_area_has_to_count_the_beam_at_both_positions(absorbing):
    """The 5 degree field lands 1.75 mm off centre and drifts outward. The area ends just beyond it."""

    document = tilted_lens(fields=(5.0,), lines=(587.56,), aperture={"shape": "rectangle", "half_width_mm": 1.8, "half_height_mm": 1.8}, absorbing=absorbing)
    chief = evaluated(document).arrivals("sensor")[0]
    slope = chief["direction_u"] / chief["direction_n"]
    edge = float((np.copysign(1.8, slope) - chief["u_mm"]) / slope)
    assert 0.0 < edge < 5.0
    inside, outside = report_of(document, (round(edge - 0.01, 4), round(edge + 0.01, 4)))
    assert inside["execution"]["path"] == "SHARED"
    assert reasons(outside) == {("ACTIVE_AREA_NOT_ESTABLISHED", "observation/sensor")}
    for position in (inside, outside):
        assert_same_analysis(position["analysis"], fresh(document, "sensor", position["focus_offset_mm"], SMALL))


def test_a_field_that_only_a_displaced_area_counts_is_not_left_out():
    """The 5 degree field misses the area by 5 um. Without ``fields`` the nominal analysis does not name it. Nearer the lens it counts."""

    document = tilted_lens(lines=(587.56,), aperture={"shape": "rectangle", "half_width_mm": 1.7588, "half_height_mm": 1.7})
    for position, sources in zip(report_of(document, (-0.2, 0.1)), ({"F0", "F1"}, {"F0"}), strict=True):
        assert reasons(position) == {("ACTIVE_AREA_NOT_ESTABLISHED", "observation/sensor")}
        assert_same_analysis(position["analysis"], fresh(document, "sensor", position["focus_offset_mm"], SMALL))
        assert {q["scope"]["source_id"] for q in position["analysis"]["quantities"]} == sources
    # The other field alone shares: the request does not ask about the one beside the area.
    (named,) = report_of(document, (-0.2,), {**SMALL, "fields": ["F0"]})
    assert named["execution"]["path"] == "SHARED"


def test_a_beam_straight_from_its_source_is_held_to_the_active_area():
    """No element turns it, so its only leg starts at the source and leaves the scene."""

    lamp = source("S", (-60.0, 0.0, 0.0), wavelength_nm=633.0)
    lamp["nominal_pose"]["quaternion_wxyz"] = list(quat_multiply(turn_about_z(math.cos(math.radians(2.5)), math.sin(math.radians(2.5))), ALONG_X))
    document = project([lamp], [plane("image", (-20.0, 0.0, 0.0), ALONG_X, radius_mm=4.0)])
    imaging = {**SMALL, "launch_radius_beam_radii": 1.0, "diffraction": False}
    inside, outside = report_of(document, (1.0, 40.0), imaging, "image")
    assert inside["execution"]["path"] == "SHARED" and reasons(outside) == {("ACTIVE_AREA_NOT_ESTABLISHED", "observation/image")}
    for position in (inside, outside):
        assert_same_analysis(position["analysis"], fresh(document, "image", position["focus_offset_mm"], imaging))
    assert inside["analysis"]["quantities"] and not outside["analysis"]["quantities"]


@pytest.mark.parametrize("turn_deg, centre_mm, offset", ((45.0, 52.0, 10.0), (70.0, 60.0, 20.0)), ids=("side only", "face as well"))
def test_a_plane_moved_into_an_element_from_its_side(turn_deg, centre_mm, offset):
    """A glass rod turned across the beam behind the plane. The trace meets no face, and the numbers are out of the model's scope."""

    document = tilted_lens(**ONE)
    del document["observations"][0]["aperture"]
    turn = turned(1, turn_deg)
    document["components"].append(declared_component("ROD", "window", "rod", tuple(np.array([0.0, 0.0, centre_mm]) - 30.0 * normal_of(turn)), turn))
    document["optical_models"].append({"model_id": "rod", "model": sequence([surface(1, "0", clear="4"), surface(2, "60", clear="4")], ["N-BK7"], edge="5")})
    document["model_materials"].append(nbk7())
    imaging = {**SMALL, "diffraction": False}
    clear, inside = report_of(document, (0.1, offset), imaging)
    assert clear["execution"]["path"] == "SHARED" and inside["execution"]["path"] == "RETRACED"
    for position in (clear, inside):
        assert_same_analysis(position["analysis"], fresh(document, "sensor", position["focus_offset_mm"], imaging))
    assert {q["reason"] for q in inside["analysis"]["quantities"] if q["name"].startswith("RMS")} == {"RAY_CROSSES_ELEMENT_BODY"}


@pytest.mark.parametrize("shape", ("triangle", "D", "curved D"))
def test_a_vane_without_central_symmetry_is_bounded_on_both_sides(shape):
    """It stands along the axis behind the plane, with its base 3 mm away and its tip 0.4 mm. Mirrored about its base it would be clear."""

    aperture = (PolygonAperture(vertices_mm=((0.0, -3.0), (2.6, 0.0), (0.0, 3.0))) if shape == "triangle" else
                DShapedAperture(radius_mm=2.6, flat_distance_mm=0.05, flat_angle_deg=180.0))
    frame = {"surface_id": "s", "origin_mm": (0.0, 0.0, 0.0), "normal": (0.0, 0.0, 1.0), "aperture": aperture, "interaction": AbsorberInteraction()}
    vane = (SagSurface(u_axis=(1.0, 0.0, 0.0), curvature_per_mm=1e-4, **frame) if shape == "curved D" else
            PlaneSurface(aperture_u_axis=(1.0, 0.0, 0.0), **frame))
    results = engine_run(lambda engine: engine["components"].append(EngineeringComponentSnapshot.model_validate({
        "instance_id": "VANE", "pose": {"position_mm": [0.0, 0.0, SENSOR_Z + 3.0], "quaternion_wxyz": list(turned(1, 90.0))},
        "surfaces": [vane.model_dump(mode="json")]}).model_dump(mode="json")))
    near, reached = report_of(None, (0.3, 1.5), {**SMALL, "diffraction": False}, results=results)
    assert near["execution"]["path"] == "SHARED" and reasons(reached) == {("SURFACE_BETWEEN_POSITIONS", "VANE/s")}
    assert [p["analysis"]["arrays"]["F0#0.rays"]["rays_arrived"][0] > 0 for p in (near, reached)] == [True, True]


def test_rays_beside_an_obstruction_have_their_last_event_there():
    """A leaning plane behind a central disc. Beside the disc the rays pass its plane between the two positions, or beyond both."""

    def leaning(offset):
        across = math.sin(math.radians(35.0))
        normal = np.array([math.cos(math.radians(35.0)), across, 0.0])
        beam = B.laser("L", wavelength_nm=633.0, waist_radius_mm=0.003, waist_position_z_mm=100.0, position=(0.0, 0.0, 0.0), direction=(1.0, 0.0, 0.0), power_W=1e-3)
        scene = ProjectSnapshot(components=(beam, B.beam_dump("DISC", position=(40.0, 0.0, 0.0), axis=(1.0, 0.0, 0.0), radius_mm=1.2)),
                                observations=(B.observation_plane("S", position=tuple(np.array([41.0, 0.0, 0.0]) + offset * normal), normal=tuple(normal)),))
        parsed = ValidationRequest(project=scene)
        return RunResults(result=evaluate(parsed, capabilities=("readings",)), request=parsed.model_dump(mode="json"))

    imaging = {"launch_grid": 32, "convergence": False, "diffraction": False, "launch_radius_beam_radii": 1.0, "frequencies_cyc_per_mm": [0.0, 1.0]}
    (position,) = report_of(None, (5.0,), imaging, "S", leaning(0.0))
    assert {code for code, _ in reasons(position)} == {"SURFACE_BETWEEN_POSITIONS"}
    assert_same_analysis(position["analysis"], leaning(5.0).imaging("S", imaging).model_dump(mode="json", by_alias=True))


def test_a_transparent_plane_behind_an_absorbing_one():
    """The light ends at the absorbing plane, so the nominal trace never crosses the other plane. Moved past it, the plane is a step."""

    document = tilted_lens(**ONE, absorbing=True)
    document["observations"].append(plane("late", (0.0, 0.0, SENSOR_Z + 0.5), document["observations"][0]["pose"]["quaternion_wxyz"]))
    del document["observations"][1]["aperture"], document["observations"][0]["aperture"]
    before, past = report_of(document, (0.4, 0.6))
    assert before["execution"]["path"] == "SHARED" and reasons(past) == {("PLANE_BETWEEN_POSITIONS", "observation/late")}
    for position in (before, past):
        assert_same_analysis(position["analysis"], fresh(document, "sensor", position["focus_offset_mm"], SMALL))


def test_an_absorbing_area_with_a_surface_behind_it_is_traced_again():
    document = baffled(SENSOR_Z + 5.0, "2")
    document["observations"][0]["absorbing"] = True
    (position,) = report_of(document, (0.1,))
    assert reasons(position) == {("ACTIVE_AREA_NOT_ESTABLISHED", "observation/sensor")}
    assert_same_analysis(position["analysis"], fresh(document, "sensor", 0.1, SMALL))


def test_a_source_between_the_positions():
    document = tilted_lens(**ONE)
    document["observations"].append(plane("front", (0.0, 0.0, -10.0), (1.0, 0.0, 0.0, 0.0)))
    imaging = {**SMALL, "launch_radius_beam_radii": 2.0}
    near, past = report_of(document, (-9.0, -11.0), imaging, "front")
    assert near["execution"]["path"] == "SHARED" and reasons(past) == {("SOURCE_BETWEEN_POSITIONS", None)}
    # Behind the source the plane receives nothing, so there is no field to analyse.
    assert near["analysis"]["quantities"] and past["execution"]["path"] == "RETRACED"
    assert past["analysis"]["quantities"] == fresh(document, "front", -11.0, imaging)["quantities"] == []


def lamps(*places):
    """Collimated sources along x, each ``(id, x_mm, wavelength_nm)``, before a plane at x = 10 mm."""

    return project([source(name, position=(x, 0.0, 0.0), wavelength_nm=nm) for name, x, nm in places], [plane("image", (10.0, 0.0, 0.0), radius_mm=8.0)])


@pytest.mark.parametrize("places, offset, wavelengths", [
    ((("A", -20.0, 587.5618), ("B", -5.0, 590.0)), -20.0, [587.5618, 600.0]),
    ((("A", -20.0, 587.5618),), -40.0, [600.0]),
], ids=["one of two sources", "the only source"])
def test_a_source_without_a_requested_line_still_decides_what_arrives(places, offset, wavelengths):
    """No line of that source is analysed, but it ends between the positions and is no longer the nearest line behind it."""

    document, imaging = lamps(*places), {**SMALL, "wavelengths_nm": wavelengths}
    (position,) = report_of(document, (offset,), imaging, "image")
    assert reasons(position) == {("SOURCE_BETWEEN_POSITIONS", None)}
    expected = fresh(document, "image", offset, imaging)
    assert_same_analysis(position["analysis"], expected)
    assert position["analysis"]["arrays"]["unmatched_wavelengths"][-1]["nearest_line_id"] == ("A#0" if len(places) > 1 else None)


def test_a_spectrum_is_judged_by_the_sources_that_arrive_at_each_position():
    """At the plane B arrives too and has no line for the requested spectrum. Behind B the same request is valid."""

    document = lamps(("A", -20.0, 587.5618), ("B", -5.0, 590.0))
    imaging = {**SMALL, "polychromatic": True, "wavelengths_nm": [587.5618]}
    nominal, behind = report_of(document, (0.0, -20.0), imaging, "image")
    assert (nominal["status"], nominal["problem"]["code"], nominal["analysis"]) == ("REFUSED", "IMAGING_INVALID", None)
    assert behind["status"] == "AVAILABLE" and behind["execution"]["path"] == "RETRACED"
    assert_same_analysis(behind["analysis"], fresh(document, "image", -20.0, imaging))
    with pytest.raises(ImagingError, match="B: wavelengths_nm"):  # invalid at every position: the request is refused
        report_of(document, (0.0,), imaging, "image")


def test_reuse_can_be_declined():
    """Uneven positions in any order. A separate trace of each gives the same analysis as the shared rays."""

    document, offsets = tilted_lens(fields=(5.0,)), (0.03, -0.041, 0.0)
    results = evaluated(document)
    asked = {"focus_offsets_mm": list(offsets), "imaging": {**SMALL, "launch_grid": 64}}
    shared, separate = (results.through_focus_imaging("sensor", {**asked, "reuse_rays": reuse}, catalog=catalog_document()) for reuse in (True, False))
    assert [p["execution"]["path"] for p in shared["positions"]] == ["SHARED", "SHARED", "NOMINAL"]
    assert [p["execution"]["path"] for p in separate["positions"]] == ["RETRACED", "RETRACED", "NOMINAL"]
    assert reasons(separate["positions"][0]) == {("REUSE_NOT_REQUESTED", None)} and separate["traces"]["retraced"]["evaluations"] == 2
    for one, two in zip(shared["positions"], separate["positions"], strict=True):
        assert one["focus_offset_mm"] == two["focus_offset_mm"]
        assert_same_analysis(one["analysis"], two["analysis"])


def engine_run(edit) -> RunResults:
    """An Engine request of the lens, edited, and its own result. It carries no Project."""

    request = copy.deepcopy(evaluated(tilted_lens(**ONE)).request)
    edit(request["project"])
    parsed = ValidationRequest.model_validate(request)
    return RunResults(result=evaluate(parsed, capabilities=("readings",)), request=parsed.model_dump(mode="json"))


@pytest.mark.parametrize("loss, reason", ((None, "MEDIUM_LOSS_NOT_ESTABLISHED"), (0.0, None), (0.02, "MEDIUM_ABSORBS")))
def test_the_medium_before_the_plane(loss, reason):
    """The lens in a fluid. Only a stated zero loss leaves each ray's light the same at every distance."""

    def fluid(engine):
        engine["materials"].append({"material_id": "fluid", "kind": "constant", "refractive_index": 1.0003, "valid_wavelength_nm": [400.0, 800.0],
                                    **({} if loss is None else {"absorption_coefficient_per_mm": loss})})
        for component in engine["components"]:
            if component["source"] is not None:
                component["source"]["medium"] = "fluid"
            for face in component["surfaces"]:
                for side in ("medium_positive", "medium_negative"):
                    if face.get(side) == "air":
                        face[side] = "fluid"
        engine["observations"][0]["medium"] = "fluid"

    results = engine_run(fluid)
    (position,) = report_of(None, (0.5,), results=results)
    assert reasons(position) == (set() if reason is None else {(reason, "fluid")})
    there = engine_run(lambda engine: (fluid(engine), engine["observations"][0]["pose"].update(position_mm=[0.0, 0.0, SENSOR_Z + 0.5])))
    assert_same_analysis(position["analysis"], there.imaging("sensor", SMALL).model_dump(mode="json", by_alias=True))


def bundle(document):
    results = evaluated(document)
    traces = module._Traces(results, "sensor")
    traced, evidence = traces.bundle("F0", {}, 16, 2.0, None)
    return module._Clearance(traces.scene, traces.library, traces.cfg, "sensor"), traced, evidence


def test_rays_along_the_plane_or_both_ways_are_not_shared():
    """One such ray in the bundle is enough. On a plane almost edge on it is a real one."""

    clearance, traced, evidence = bundle(tilted_lens(**ONE))
    assert clearance.rays(0.1, traced, evidence) == []
    (key, fields), = traced.items()
    lit = np.flatnonzero(fields.arrived)
    for cosine, code in ((9e-4, "RAY_NEARLY_PARALLEL"), (-0.5, "RAYS_CROSS_BOTH_WAYS")):
        directions = fields.directions.copy()
        directions[lit[7]] = [np.sqrt(1.0 - cosine * cosine), 0.0, cosine]  # (one pupil ray, never the chief ray)
        assert [r.code for r in clearance.rays(0.1, {key: replace(fields, directions=directions)}, evidence)] == [code]
    steep = tilted_lens(**ONE, sensor=turned(1, 89.0))
    del steep["observations"][0]["aperture"]
    clearance, traced, evidence = bundle(steep)
    assert "RAY_NEARLY_PARALLEL" in {r.code for r in clearance.rays(0.001, traced, evidence)}


def test_a_gradient_medium_is_never_displaced_through():
    clearance, traced, evidence = bundle(tilted_lens(**ONE))
    (key, fields), = traced.items()
    clearance.gradients = {"rod"}
    assert [r.code for r in clearance.rays(0.1, {key: replace(fields, medium_id="rod")}, evidence)] == ["MEDIUM_NOT_HOMOGENEOUS"]
    assert [r.code for r in clearance.rays(0.1, {key: replace(fields, medium_id=None)}, evidence)] == ["MEDIUM_NOT_HOMOGENEOUS"]
    clearance.bodies = {"rod": (0.05, 2.0)}
    assert [r.code for r in clearance.scene(0.1)] == ["GRADIENT_MEDIUM_BETWEEN_POSITIONS"] and clearance.scene(0.04) == []


def test_a_plane_inside_a_crystal():
    """An extraordinary wave has its own index along every ray."""

    def inside(x_mm):
        crystal, component = displacer((1, 0, 1), length=60.0)
        beam = B.laser("L", wavelength_nm=633.0, waist_radius_mm=0.01, waist_position_z_mm=60.0, position=(-40.0, 0.0, 0.0), direction=(1.0, 0.0, 0.0),
                       polarization=JonesVector.linear(90.0), power_W=1e-3)
        scene = ProjectSnapshot(materials=(crystal,), components=(beam, component), observations=(B.observation_plane("IN", position=(x_mm, 0.0, 0.0), normal=(1, 0, 0)),))
        parsed = ValidationRequest(project=scene)
        return RunResults(result=evaluate(parsed, capabilities=("readings",)), request=parsed.model_dump(mode="json"))

    imaging = {**SMALL, "launch_radius_beam_radii": 1.0, "diffraction": False}
    (position,) = report_of(None, (5.0,), imaging, "IN", inside(0.0))
    assert {code for code, _ in reasons(position)} == {"MEDIUM_NOT_ISOTROPIC"}
    assert_same_analysis(position["analysis"], inside(5.0).imaging("IN", imaging).model_dump(mode="json", by_alias=True))


def test_displacing_a_bundle_leaves_the_nominal_one_as_it_was():
    clearance, traced, _ = bundle(tilted_lens(**ONE))
    fields, = traced.values()
    kept = {name: getattr(fields, name).copy() for name in ("points", "directions", "opl", "irradiance", "chief_point")}
    there = module._displaced(fields, 0.5, clearance.normal)
    assert there.points is not fields.points and not np.array_equal(there.points, fields.points)
    assert all(np.array_equal(getattr(fields, name), array) for name, array in kept.items())
    with pytest.raises(ValueError, match="read-only"):
        fields.points[0] = 0.0


def catalog_lens() -> dict:
    """A catalog singlet lit outside its published band: every number carries that finding."""

    return project([source(wavelength_nm=1700.0, waist_mm=2.0), element("L", "lens", PCX_F100)], [plane("image", (100.0, 0.0, 0.0), ALONG_X)])


def test_findings_follow_the_plane_and_a_position_that_cannot_be_evaluated_is_refused():
    """A retraced position evaluates the Project for its model-scope findings. Without the catalog release it is refused, alone."""

    document = catalog_lens()
    imaging = {**SMALL, "launch_radius_beam_radii": 1.0, "psf_half_width_um": 200.0}
    results = load_run(run_optical_project(document, catalog=catalog_document()))
    assert results._scope_findings()
    shared, again = report_of(None, (0.3, -99.0), imaging, "image", results, catalog=catalog_document())
    assert [p["execution"]["path"] for p in (shared, again)] == ["SHARED", "RETRACED"]
    for position in (shared, again):
        assert_same_analysis(position["analysis"], fresh(document, "image", position["focus_offset_mm"], imaging))
    assert {q["state"] for q in shared["analysis"]["quantities"]} == {"OUT_OF_MODEL_SCOPE"}
    first, refused = report_of(None, (0.0, -99.0), imaging, "image", replace(results, project=None))
    assert first["status"] == "AVAILABLE"
    assert refused["status"] == "REFUSED" and refused["analysis"] is None and refused["execution"]["path"] == "RETRACED"
    assert refused["problem"]["code"] == "RUN_NOT_READABLE"
    # Nor can a clear position show that it meets no element's body.
    (refused,) = report_of(None, (0.3,), imaging, "image", replace(results, project=None))
    assert refused["status"] == "REFUSED" and reasons(refused) == {("ELEMENT_BODIES_NOT_ESTABLISHED", None)}
    other = copy.deepcopy(results.project)
    other["components"][1]["nominal_pose"]["position_mm"][0] += 0.5
    _, refused = report_of(None, (0.3, -99.0), imaging, "image", replace(results, project=other), catalog=catalog_document())
    assert refused["problem"]["code"] == "RUN_INPUT_MISMATCH"
