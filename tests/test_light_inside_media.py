"""Sources and observation planes inside glass or a liquid (``medium`` of a source component and of an observation).

References are closed forms: Snell's law and the Fresnel coefficients at a plane face, the centre of a sphere (rays leave
undeviated), its aplanatic point (every ray leaves as from one virtual point, the sines in the ratio of the index), and the escape
cone of a flat face against a dome. The glass index is evaluated here from its published Sellmeier coefficients."""

from __future__ import annotations

import math

import numpy as np
import pytest

from composition_helpers import build, ok, place, project_of
from declared_helpers import declared_component, sequence, surface, with_models
from local_helpers import WINDOW, element, plane, project, sellmeier_index, source
from test_paraxial_mirrors_compounds import _material

from os_optics.config import DEFAULT_NUMERICAL_CONFIG
from os_optics.local import LocalRunError, json_api, load_project, run_optical_project, trace_system_pupil
from os_optics.local.paraxial import ParaxialError, paraxial_analysis
from os_optics.optics.materials.library import MaterialLibrary
from os_optics.prescription import export_prescription
from os_optics.scene.enclosed import encloses
from os_optics.scene.lower import lower_scene

Z = (1.0, 0.0, 0.0, 0.0)
N = sellmeier_index("N-BK7", 780.0)
#: N-BK7 without bulk loss.
GLASS = {**_material(), "absorption_coefficient_per_mm": "0"}
SLAB = sequence([surface(1, "0", clear="20"), surface(2, "10", clear="20")], ["N-BK7"], edge="25")


def tilted(deg: float) -> tuple[float, float, float, float]:
    """Local +Z turned by ``deg`` from +Z towards +X."""
    return math.cos(math.radians(deg) / 2.0), 0.0, math.sin(math.radians(deg) / 2.0), 0.0


def scene(light: dict, model: dict, observations: list[dict], *, medium: str | None = "N-BK7") -> dict:
    if medium is not None:
        light["medium"] = medium
    return with_models(project([light, declared_component("G", "window", "glass", (0.0, 0.0, 0.0), Z)], observations),
                       [{"model_id": "glass", "model": model}], [GLASS])


def beam(z: float, deg: float = 0.0, *, waist_mm: float = 1.0) -> dict:
    return source("S", (0.0, 0.0, z), quaternion=tilted(deg), waist_mm=waist_mm)


def emitter(z: float, *, count: int = 16384) -> dict:
    light = source("S", (0.0, 0.0, z), quaternion=Z)
    light["source_model"] = {"model_kind": "EXTENDED_EMITTER", "wavelength_nm": 780.0, "power_w": 1e-3, "angular_law": "ISOTROPIC",
                             "emitting_surface": {"shape": "DISC", "diameter_mm": 1e-3}, "sampling": {"sample_count": count, "seed": 1}}
    return light


def escape_share() -> float:
    """The share of an isotropic emitter's light that leaves the glass through a flat face: ``1/2 int T sin`` over the escape cone."""

    critical = math.asin(1.0 / N)
    x, w = np.polynomial.legendre.leggauss(400)
    # (the angle near the critical one as critical (1 - s^2): the transmittance falls there as a square root)
    s = 0.5 * (x + 1.0)
    inside = critical * (1.0 - s * s)
    outside = np.arcsin(np.minimum(N * np.sin(inside), 1.0))
    ci, co = np.cos(inside), np.cos(outside)
    r_s, r_p = (N * ci - co) / (N * ci + co), (ci - N * co) / (ci + N * co)
    return 0.5 * float(np.sum(0.5 * w * (1.0 - 0.5 * (r_s ** 2 + r_p ** 2)) * np.sin(inside) * 2.0 * critical * s))


def codes(run) -> set[str]:
    return {i.code.value for i in run.result.issues}


def refusal(document: dict):
    with pytest.raises(LocalRunError) as error:
        run_optical_project(document)
    (problem,) = error.value.problems
    return problem


@pytest.mark.parametrize("deg", [0.0, 20.0, 38.0])
def test_a_beam_that_starts_in_glass_leaves_it_by_snell_and_fresnel(deg):
    run = run_optical_project(scene(beam(5.0, deg), SLAB, [plane("P", (0.0, 0.0, 20.0), Z, radius_mm=60.0)]))
    (arrival,) = run.result.observations[0].arrivals
    inside, outside = math.radians(deg), math.asin(N * math.sin(math.radians(deg)))
    ci, co = math.cos(inside), math.cos(outside)
    r_p = (math.cos(inside) - N * co) / (ci + N * co)  # (polarized in the plane of incidence)
    assert arrival.beam.direction == pytest.approx((math.sin(outside), 0.0, co), abs=1e-14)
    assert arrival.beam.position_mm == pytest.approx((5.0 * math.tan(inside) + 10.0 * math.tan(outside), 0.0, 20.0), abs=1e-12)
    assert arrival.beam.optical_path_length_mm == pytest.approx(N * 5.0 / ci + 10.0 / co, rel=1e-14)
    assert arrival.beam.power_W == pytest.approx(1e-3 * (1.0 - r_p * r_p), rel=1e-12)
    assert "MEDIUM_MISMATCH" not in codes(run)


def test_from_the_centre_of_a_sphere_light_leaves_undeviated_with_its_waist_magnified_by_the_index():
    """The waist at the centre of the exit face's sphere is imaged onto itself, ``n`` times as wide (a solid immersion lens
    resolves ``n`` times finer), so the far field is as wide as inside: ``lambda / (pi n w)``."""

    hemisphere = sequence([surface(1, "0", clear="9"), surface(2, "10", radius="-10", clear="9")], ["N-BK7"], edge="9.5")
    run = run_optical_project(scene(beam(0.0, waist_mm=0.002), hemisphere, [plane("P", (0.0, 0.0, 30.0), Z, radius_mm=20.0)]))
    (arrival,) = run.result.observations[0].arrivals
    state = arrival.beam.gaussian
    assert state.waist_radius_x_mm == pytest.approx(N * 0.002, rel=1e-3) and state.waist_distance_x_mm == pytest.approx(30.0, rel=1e-5)
    assert state.far_field_half_angle_x_rad == pytest.approx(780e-6 / (math.pi * N * 0.002), rel=1e-3)
    assert arrival.beam.power_W == pytest.approx(1e-3 * (1.0 - ((N - 1.0) / (N + 1.0)) ** 2), rel=1e-12)


@pytest.mark.parametrize("deg", [10.0, 30.0, 45.0])
def test_from_the_aplanatic_point_of_a_sphere_every_ray_leaves_as_from_one_point(deg):
    """A point ``R / n`` from the centre is seen at ``n R``, whatever the angle, with ``sin(outside) = sin(inside) / n``: the
    front lens of an immersion objective."""

    radius = 10.0
    ball = sequence([surface(1, "0", clear="9"), surface(2, "18", radius="-10", clear="9.8")], ["N-BK7"], edge="9.9")
    run = run_optical_project(scene(beam(8.0 - radius / N, deg, waist_mm=0.05), ball, [plane("P", (0.0, 0.0, 38.0), Z, radius_mm=60.0)]))
    (arrival,) = run.result.observations[0].arrivals
    outside = math.asin(math.sin(math.radians(deg)) / N)
    assert arrival.beam.direction == pytest.approx((math.sin(outside), 0.0, math.cos(outside)), abs=1e-12)
    assert arrival.beam.position_mm[0] == pytest.approx((30.0 + N * radius) * math.tan(outside), abs=1e-10)


def test_light_from_an_emitter_leaves_a_flat_face_in_its_escape_cone_and_a_dome_whole():
    """An isotropic emitter in glass sends ``1/2 int T sin`` over the escape cone through a flat face. From the centre of a dome
    every ray meets the glass at normal incidence."""

    escape = escape_share()
    detector = {**plane("P", (0.0, 0.0, 10.001), Z), "aperture": None, "absorbing": True}
    del detector["aperture"]
    flat = run_optical_project(scene(emitter(9.9), SLAB, [detector]))
    (light,) = flat.result.observations[0].sampled_light
    assert light.collection_fraction == pytest.approx(escape, rel=5e-3)

    dome = sequence([surface(1, "0", clear="9.4"), surface(2, "10", radius="-10", clear="9.4")], ["N-BK7"], edge="9.5")
    detector["pose"]["position_mm"] = [0.0, 0.0, 10.5]
    (light,) = run_optical_project(scene(emitter(0.0), dome, [detector])).result.observations[0].sampled_light
    share = 0.5 * (1.0 - math.sqrt(1.0 - 0.94 ** 2))  # (of all directions, those that meet the dome inside its clear radius)
    assert light.collection_fraction == pytest.approx(share * (1.0 - ((N - 1.0) / (N + 1.0)) ** 2), rel=5e-3)


@pytest.mark.parametrize("name", ["N-BK7", "project:N-BK7"])
def test_a_plane_in_glass_names_its_material(name):
    inside = {**plane("P", (0.0, 0.0, 5.0), Z), "medium": name}
    run = run_optical_project(scene(beam(-5.0, 20.0), SLAB, [inside], medium=None))
    (arrival,) = run.result.observations[0].arrivals
    assert "MEDIUM_MISMATCH" not in codes(run)
    assert arrival.beam.direction[0] == pytest.approx(math.sin(math.radians(20.0)) / N, rel=1e-13)
    assert run.request.project.observations[0].medium == "project:N-BK7"


def test_a_source_and_a_plane_in_one_glass_see_free_space():
    inside = {**plane("P", (0.0, 0.0, 8.0), Z), "medium": "N-BK7"}
    run = run_optical_project(scene(beam(5.0, waist_mm=0.05), SLAB, [inside]))
    (arrival,) = run.result.observations[0].arrivals
    rayleigh = math.pi * 0.05 ** 2 * N / 780e-6
    assert arrival.beam.power_W == 1e-3
    assert arrival.beam.gaussian.beam_radius_x_mm == pytest.approx(0.05 * math.sqrt(1.0 + (3.0 / rayleigh) ** 2), rel=1e-12)


def test_light_in_glass_beside_a_face_is_the_elements_edge_loss():
    """The glass around a source is the element's body, not a space the element stands in: the part of a wide beam past the exit
    face's clear aperture is lost at the edge and reaches no plane."""

    small = sequence([surface(1, "0", clear="2"), surface(2, "10", clear="2")], ["N-BK7"], edge="2.2")
    run = run_optical_project(scene(beam(5.0, waist_mm=2.0), small, [{**plane("P", (0.0, 0.0, 20.0), Z, radius_mm=60.0), "absorbing": True}]))
    row = run.result.observations[0]
    kept = 1e-3 * (1.0 - math.exp(-2.0)) * (1.0 - ((N - 1.0) / (N + 1.0)) ** 2)
    assert row.total_power_W == pytest.approx(kept, rel=1e-3)
    # (the reflections between the two faces, and no light past the edge)
    assert row.power_upper_bound_W - row.total_power_W < 1e-3 * 2.0 * ((N - 1.0) / (N + 1.0)) ** 4


def test_which_media_an_element_encloses():
    project_ = run_optical_project(scene(beam(5.0), SLAB, [])).request.project
    lowered, _ = lower_scene(project_, DEFAULT_NUMERICAL_CONFIG, MaterialLibrary(project_.materials, DEFAULT_NUMERICAL_CONFIG))
    faces = [s for s in lowered.surfaces if s.owner_id == "G"]
    assert encloses(faces, "project:N-BK7") and not encloses(faces, "air") and not encloses(faces[:1], "project:N-BK7")


def test_a_source_whose_medium_is_not_there_is_refused():
    seen = [plane("P", (0.0, 0.0, 20.0), Z)]
    problem = refusal(scene(beam(5.0), SLAB, seen, medium="N-SF11"))
    assert problem.code.value == "PROJECT_INVALID" and "media of its elements: N-BK7" in problem.message
    problem = refusal(scene(beam(12.0), SLAB, seen))
    assert problem.code.value == "PROJECT_INVALID" and "2 mm from G" in problem.message
    problem = refusal(scene(beam(5.0), SLAB, [{**seen[0], "medium": "N-SF11"}]))
    assert problem.location == "observation P"
    window = scene(beam(5.0), SLAB, seen)
    window["components"][1]["medium"] = "N-BK7"
    assert "only an optical_role 'source'" in refusal(window).message


def test_a_source_in_glass_that_states_no_medium_is_told_to():
    document = scene(beam(5.0), SLAB, [plane("P", (0.0, 0.0, 20.0), Z)], medium=None)
    run = run_optical_project(document)
    issue = next(i for i in run.result.issues if i.code.value == "MEDIUM_MISMATCH")
    assert issue.status.value == "FAIL" and "state the medium the source lies in" in issue.suggested_action
    assert "medium" not in load_project(document).payload()["components"][0]


def test_a_beam_that_leaves_the_glass_through_its_side_is_not_known_on_any_plane():
    """At 30 degrees from the middle of a slab 2.2 mm in radius the chief ray reaches the side before the exit face: nothing says
    what the side does, so whether the beam reaches a plane behind is not known."""

    small = sequence([surface(1, "0", clear="2"), surface(2, "10", clear="2")], ["N-BK7"], edge="2.2")
    run = run_optical_project(scene(beam(2.0, 30.0, waist_mm=0.1), small, [plane("P", (0.0, 0.0, 20.0), Z, radius_mm=60.0)]))
    row = run.result.observations[0]
    assert not row.arrivals and row.status.value == "UNKNOWN" and row.untraced_power_W == pytest.approx(1e-3)
    assert ("OUT_OF_MODEL_SCOPE", "component:G") in {(i.code.value, i.location) for i in run.result.issues}


def test_a_catalog_element_gives_its_glass_by_the_catalog_name():
    light = {**source("S", (0.0, 0.0, 1.0), quaternion=tilted(20.0)), "medium": "N-BK7"}
    run = run_optical_project(project([light, element("W", "window", WINDOW, quaternion=Z)], [plane("P", (0.0, 0.0, 20.0), Z, radius_mm=60.0)]))
    (arrival,) = run.result.observations[0].arrivals
    assert arrival.beam.direction[0] == pytest.approx(N * math.sin(math.radians(20.0)), rel=1e-12)


def test_a_sample_emits_in_the_glass_it_lies_in():
    """A fluorescent sample inside the slab, excited through its face: its light leaves by the slab's escape cone."""

    laser = source("L", (0.0, 0.0, -20.0), quaternion=Z, wavelength_nm=488.0, waist_mm=0.5)
    sample = {**source("S", (0.0, 0.0, 9.9), quaternion=Z), "medium": "N-BK7", "source_model": {
        "model_kind": "FLUORESCENCE", "excitation": {"observation_id": "E", "wavelength_nm": 488.0}, "absorbance": 0.01, "quantum_yield": 0.9,
        "emission_lines": [{"wavelength_nm": 780.0, "photon_fraction": 1.0}], "emitting_surface": {"shape": "DISC", "diameter_mm": 1e-3},
        "angular_law": "ISOTROPIC", "sampling": {"sample_count": 4096, "seed": 1}}}
    excitation = {**plane("E", (0.0, 0.0, 9.0), Z), "medium": "N-BK7"}
    detector = {**plane("P", (0.0, 0.0, 10.001), Z), "absorbing": True}
    slab = declared_component("G", "window", "glass", (0.0, 0.0, 0.0), Z)
    run = run_optical_project(with_models(project([laser, sample, slab], [excitation, detector]), [{"model_id": "glass", "model": SLAB}], [GLASS]))
    (light,) = [s for o in run.result.observations if o.observation_id == "P" for s in o.sampled_light]
    assert light.collection_fraction == pytest.approx(escape_share(), rel=1e-2)


def test_an_object_numerical_aperture_in_glass_may_exceed_one():
    document = scene(beam(5.0), SLAB, [plane("P", (0.0, 0.0, 9.0), Z)])
    document["observations"][0]["medium"] = "N-BK7"
    document["system_aperture"] = {"kind": "OBJECT_NA", "value": 1.2, "object_conjugate": "FINITE", "entrance_pupil_z_mm": 8.0,
                                   "primary_wavelength_nm": 780.0}
    (ray,) = trace_system_pupil(document, source_id="S", pupil_coordinates=[(1.0, 0.0)])["rays"]
    assert N * math.hypot(*ray["direction"][:2]) == pytest.approx(1.2, rel=1e-12)
    document["system_aperture"] = {**document["system_aperture"], "kind": "IMAGE_F_NUMBER", "value": 5.0}
    with pytest.raises(ValueError, match="object in air"):
        trace_system_pupil(document, source_id="S", pupil_coordinates=[(1.0, 0.0)])


def test_analyses_that_take_an_object_in_air_refuse_a_source_in_glass():
    document = scene(beam(5.0), SLAB, [plane("P", (0.0, 0.0, 20.0), Z)])
    with pytest.raises(ParaxialError, match="starts inside an element"):
        paraxial_analysis(document, {"components": ["G"], "source_id": "S", "wavelength_nm": 780.0})
    export = export_prescription(document)
    assert not export.ok and [e["code"] for e in export.report["entries"] if e["field"] == "medium"] == ["SOURCE_UNSUPPORTED"]


def test_a_module_brings_the_medium_of_its_source_and_plane_under_the_new_material_name():
    window = {"material": {"constant_index": "1.45", "valid_band_nm": [400, 900], "material_id": "OIL"}, "thickness_mm": "3", "diameter_mm": "20"}
    cell = build("plate.window", window, model_id="cell")
    light = {**source("S", (0.0, 0.0, 1.0), quaternion=Z), "medium": "OIL"}
    module = project_of([place(cell, "W", (0, 0, 0), Z), light], [{**plane("P", (0.0, 0.0, 2.0), Z), "medium": "project:OIL"}], [], [cell])
    parent = ok(json_api.workspace_init(project_of([place(cell, "W0", (0, 0, -50), Z)], [], [], [cell])))["workspace"]
    merged = ok(json_api.workspace_import(parent, module, {"instance_key": "p"}))["workspace"]["project"]
    assert [c["medium"] for c in merged["components"] if c["instance_id"] == "p_S"] == ["P_OIL"]
    assert merged["observations"][0]["medium"] == "project:P_OIL"
    assert run_optical_project(merged).result.observations[0].arrivals
