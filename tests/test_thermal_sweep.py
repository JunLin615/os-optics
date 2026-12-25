"""One design at stated temperatures (``os_optics.local.thermal``).

Every expected number comes from this file or from an independent reference: the lensmaker's equation with the material's published
index law (``test_native_lens_temperature.project_relative_index``), a surface-by-surface ray-transfer matrix, the two-mirror
formulas, the decimal sag formulas of ``freeform_reference``, or the scaling law that a system enlarged by ``s`` has its focal
distances enlarged by ``s``. The expansion coefficients are values of the tests.
"""

from __future__ import annotations

import copy
import io
import json
import math
from contextlib import redirect_stdout
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from declared_helpers import compound_model, cylinder, declared_component, nbk7, sequence, stop_model, surface, thin_lens_model, with_models
from freeform_reference import base_sag, biconic_surface, toroid_surface, xy_surface, zernike_surface
from local_helpers import ALONG_X, PCX_F100, catalog_document, element, plane, project, quat_multiply, source
from os_optics.cli import main as cli_main
from os_optics.local import (
    LocalRunError,
    ThermalError,
    json_api,
    paraxial_analysis,
    project_at_temperature,
    run_optical_project,
    thermal_sweep,
)
from os_optics._vendor.shared_contracts.optical_design import ProjectDocumentV2
from test_diffractive_surfaces import arrival, plate, run as run_diffractive
from test_native_lens_temperature import _published, air_index, glass, project_relative_index
from test_paraxial_mirrors_compounds import _cassegrain

ZOOM = Path(__file__).resolve().parent / "fixtures" / "configurations" / "zoom_35_70_105.json"
WAVELENGTH = 632.8
CROWN, FLINT = "OHARA_S-FPL53", "CDGM_D-ZK79"
#: Linear expansion coefficients of the tests, 1/K: a fluor crown, a lanthanum flint, an aluminium barrel, an invar spacer.
CTE = {CROWN: 14.5e-6, FLINT: 7.2e-6}
BARREL, SPACER = 23.6e-6, 1.3e-6
AIR = {"temperature_c": "20", "pressure_pa": "101325"}
IDENTITY_Q = (1.0, 0.0, 0.0, 0.0)


def flint_glass() -> dict:
    published = _published(FLINT)
    return {key: published[key] for key in ("material_id", "display_name", "dispersion", "valid_band_nm", "index_reference", "thermo_optic", "basis", "bulk_loss")}


def index(material: dict, temperature: float) -> float:
    """The index relative to the air around, from the published law alone."""

    return project_relative_index(material, WAVELENGTH, temperature)


SINGLET = (60.0, -80.0, 6.0)


def singlet_project(*, detector: float = 70.0, at: float = 10.0) -> dict:
    r1, r2, t = SINGLET
    model = {"model_id": "s", "model": sequence([surface(1, "0", radius=str(r1)), surface(2, str(t), radius=str(r2))], [CROWN])}
    doc = project([source(wavelength_nm=WAVELENGTH), declared_component("L", "lens", "s", (at, 0.0, 0.0), ALONG_X)], [plane("image", (detector, 0.0, 0.0))], environment=AIR)
    return with_models(doc, [model], [glass()])


def thick_lens(n: float, r1: float, r2: float, t: float) -> tuple[float, float]:
    efl = 1.0 / ((n - 1.0) * (1.0 / r1 - 1.0 / r2 + (n - 1.0) * t / (n * r1 * r2)))
    return efl, efl * (1.0 - (n - 1.0) * t / (n * r1))


def request(temperatures, *components: str, detector: str | None = "image", expansion: dict | None = None, **extra) -> dict:
    first = {"components": list(components), "wavelength_nm": WAVELENGTH, **({"detector_id": detector} if detector else {})}
    return {"temperatures_c": list(temperatures), "expansion": expansion or {}, "first_order": first, **extra}


def codes(call) -> list[str]:
    with pytest.raises(ThermalError) as info:
        call()
    return [p["code"] for p in info.value.problems]


# ------------------------------------------------------------------------------------------------ one element


def test_a_singlet_over_temperature_matches_the_lensmaker_equation():
    """EFL, BFL and the defocus at a detector on an aluminium rail, against the hand calculation to 1e-7 mm (1 part in 1e9)."""

    r1, r2, t = SINGLET
    temperatures = (-40.0, 0.0, 20.0, 60.0)
    sweep = thermal_sweep(singlet_project(), request(temperatures, "L", expansion={"material_cte_per_K": {CROWN: CTE[CROWN]}, "mount_cte_per_K": BARREL}))
    expected = {}
    for temperature in temperatures:
        s, rail = 1.0 + CTE[CROWN] * (temperature - 20.0), 1.0 + BARREL * (temperature - 20.0)
        efl, bfl = thick_lens(index(glass(), temperature), r1 * s, r2 * s, t * s)
        expected[temperature] = (efl, bfl, bfl - (70.0 * rail - (10.0 * rail + t * s)))
    for state in sweep.states:
        row, (efl, bfl, defocus) = state.first_order, expected[state.temperature_c]
        assert state.problems == () and state.project.environment.temperature_c == str(int(state.temperature_c))
        assert row["efl_mm"] == pytest.approx(efl, abs=1e-7) and row["bfl_mm"] == pytest.approx(bfl, abs=1e-7)
        assert row["image_distance_mm"] == row["bfl_mm"]
        assert row["defocus_mm"] == pytest.approx(defocus, abs=1e-7)
        assert row["focus_shift_mm"] == pytest.approx(defocus - expected[20.0][2], abs=1e-7)
        assert row["efl_shift_mm"] == pytest.approx(efl - expected[20.0][0], abs=1e-7)
    assert sweep.held_constant == () and sweep.reference_temperature_c == 20.0
    # the effect is far above the tolerance: S-FPL53's falling index and its expansion both lengthen the focus
    assert sweep.states[3].first_order["efl_shift_mm"] > 0.08


def test_a_thin_lens_follows_the_opto_thermal_coefficient():
    """df/dT = f (a - (dn/dT) / (n - 1)), n relative to air: the textbook derivative against a one-kelvin central difference."""

    doc = singlet_project()
    for s, z in zip(doc["optical_models"][0]["model"]["surfaces"], ("0", "0.0001"), strict=True):
        s.update(vertex_z_mm=z, clear_radius_mm="0.05")
    doc["optical_models"][0]["model"]["edge_radius_mm"] = "0.06"
    cold, home, hot = (s.first_order["efl_mm"] for s in thermal_sweep(doc, request((19, 20, 21), "L", expansion={"material_cte_per_K": {CROWN: CTE[CROWN]}})).states)
    n, slope = index(glass(), 20.0), (index(glass(), 21.0) - index(glass(), 19.0)) / 2.0
    assert (hot - cold) / 2.0 / home == pytest.approx(CTE[CROWN] - slope / (n - 1.0), rel=1e-5)


SHAPES = {
    "conic asphere": ({"radius_mm": "50", "conic": "-0.8", "aspheric_coefficients": ["0.000001", "-0.0000000002"]},
                      lambda s: (lambda x, y: base_sag(x, y, s["radius_mm"], s["conic"]) + sum(
                          Decimal(a) * (x * x + y * y) ** (k + 2) for k, a in enumerate(s["aspheric_coefficients"])))),
    "zernike": ({"radius_mm": "50", "sag": {"kind": "ZERNIKE", "indexing": "NOLL", "normalization": "RMS_ORTHONORMAL", "normalization_radius_mm": "10",
                                             "terms": [{"index": 5, "value_mm": "0.002"}, {"index": 8, "value_mm": "-0.001"}]}},
                lambda s: zernike_surface(s["radius_mm"], None, s["sag"]["normalization_radius_mm"], {t["index"]: t["value_mm"] for t in s["sag"]["terms"]})),
    "xy": ({"radius_mm": "50", "sag": {"kind": "XY_POLYNOMIAL", "normalization_radius_mm": "8",
                                        "terms": [{"x_power": 1, "y_power": 2, "value_mm": "0.003"}, {"x_power": 4, "y_power": 0, "value_mm": "-0.002"}]}},
           lambda s: xy_surface(s["radius_mm"], None, s["sag"]["normalization_radius_mm"], {(t["x_power"], t["y_power"]): t["value_mm"] for t in s["sag"]["terms"]})),
    "biconic": ({"sag": {"kind": "BICONIC", "radius_x_mm": "60", "radius_y_mm": "110", "conic_x": "-0.7", "conic_y": "0.4"}},
                lambda s: biconic_surface(*(s["sag"][k] for k in ("radius_x_mm", "radius_y_mm", "conic_x", "conic_y")))),
    "toroid": ({"sag": {"kind": "TOROIDAL", "radius_y_mm": "90", "conic": "-0.3", "y_terms": ["0.0002"], "radius_of_rotation_mm": "70"}},
               lambda s: toroid_surface(s["sag"]["radius_y_mm"], s["sag"]["conic"], s["sag"]["y_terms"][0], s["sag"]["radius_of_rotation_mm"])),
}


@pytest.mark.parametrize("shape", SHAPES)
def test_an_expanded_surface_is_the_similar_surface(shape):
    """z'(s x, s y) = s z(x, y): the expanded prescription, read by the decimal reference formulas, is the enlarged surface."""

    fields, sag = SHAPES[shape]
    doc = singlet_project()
    first = doc["optical_models"][0]["model"]["surfaces"][0]
    first.pop("radius_mm")
    first.update(copy.deepcopy(fields))
    made = project_at_temperature(doc, 120, {"material_cte_per_K": {CROWN: 1e-4}}).project.payload()["optical_models"][0]["model"]
    s = Decimal("1.01")
    before, after = sag(first), sag(made["surfaces"][0])
    for x, y in (("0", "7"), ("5", "0"), ("-4", "6")):
        x, y = Decimal(x), Decimal(y)
        assert float(after(s * x, s * y)) == pytest.approx(float(s * before(x, y)), rel=1e-14)
    assert Decimal(made["surfaces"][1]["vertex_z_mm"]) == 6 * s
    assert Decimal(made["surfaces"][0]["clear_radius_mm"]) == 9 * s and Decimal(made["edge_radius_mm"]) == 10 * s


# ------------------------------------------------------------------------------------------------ several elements


def refract(c: float, n1: float, n2: float) -> np.ndarray:
    return np.array([[1.0, 0.0], [-(n2 - n1) * c, 1.0]])


def move(t: float, n: float) -> np.ndarray:
    return np.array([[1.0, t / n], [0.0, 1.0]])


#: Cemented crown / flint doublet, 12 mm of air, a crown lens: radii, the lengths between vertices and what lies there.
RADII = (61.47, -44.64, -129.94, 52.0, -400.0)
LENGTHS = (6.0, 2.5, 12.0, 4.5)
MEDIA = (CROWN, FLINT, "AIR", CROWN)


def train_matrix(temperature: float) -> tuple[float, float, float]:
    """(EFL, BFL, last vertex) of the train in its barrel, surface by surface. The barrel holds the doublet's first vertex and the last
    lens's first vertex; each glass grows from there; the cemented surface's radius takes the mean of both coefficients."""

    dt = temperature - 20.0
    a, b = CTE[CROWN], CTE[FLINT]
    growth = [1 + c * dt for c in (a, (a + b) / 2, b, a, a)]
    curvatures = [1 / (r * g) for r, g in zip(RADII, growth, strict=True)]
    held = sum(LENGTHS[:3]) * (1 + BARREL * dt)
    t1, t2, t4 = LENGTHS[0] * (1 + a * dt), LENGTHS[1] * (1 + b * dt), LENGTHS[3] * (1 + a * dt)
    lengths = (t1, t2, held - t1 - t2, t4)
    n = {CROWN: index(glass(), temperature), FLINT: index(flint_glass(), temperature), "AIR": 1.0}
    media = [1.0, *(n[m] for m in MEDIA), 1.0]
    system = np.eye(2)
    for k, c in enumerate(curvatures):
        system = refract(c, media[k], media[k + 1]) @ system
        if k < len(lengths):
            system = move(lengths[k], media[k + 1]) @ system
    return -1.0 / system[1, 0], -system[0, 0] / system[1, 0], held + t4


def train_surfaces() -> list[dict]:
    z = [0.0, *np.cumsum(LENGTHS)]
    return [surface(k + 1, f"{v:g}", radius=f"{r:g}") for k, (v, r) in enumerate(zip(z, RADII, strict=True))]


def train_project(form: str) -> dict:
    """The train as one element with an air gap, as two components of the barrel, or as a COMPOUND unit."""

    surfaces = train_surfaces()
    doublet = {"model_id": "doublet", "model": sequence(copy.deepcopy(surfaces[:3]), [CROWN, FLINT])}
    rear = copy.deepcopy(surfaces[3:])
    for k, (s, z) in enumerate(zip(rear, ("0", "4.5"), strict=True)):
        s.update(surface_id=f"S{k + 1}", vertex_z_mm=z)
    single = {"model_id": "single", "model": sequence(rear, [CROWN])}
    if form == "sequence":
        parts, models = [declared_component("T", "lens", "train", quaternion=ALONG_X)], [{"model_id": "train", "model": sequence(surfaces, list(MEDIA))}]
    elif form == "components":
        parts = [declared_component("T", "lens", "doublet", quaternion=ALONG_X), declared_component("L3", "lens", "single", (20.5, 0.0, 0.0), ALONG_X)]
        models = [doublet, single]
    else:
        parts = [declared_component("T", "lens", "unit", quaternion=ALONG_X)]
        models = [doublet, single, compound_model("unit", [("A", "doublet", (0.0, 0.0, 0.0), IDENTITY_Q), ("B", "single", (0.0, 0.0, 20.5), IDENTITY_Q)],
                                                  cylinder("24", "-1", "26"))]
    doc = project([source(wavelength_nm=WAVELENGTH), *parts], [plane("image", (55.0, 0.0, 0.0))], environment=AIR)
    return with_models(doc, models, [glass(), flint_glass()])


@pytest.mark.parametrize("form", ["sequence", "components", "compound"])
def test_a_doublet_and_a_lens_in_a_barrel_match_an_independent_matrix(form):
    ids = ("T", "L3") if form == "components" else ("T",)
    sweep = thermal_sweep(train_project(form), request((-30, 20, 70), *ids, expansion={"material_cte_per_K": CTE, "mount_cte_per_K": BARREL}))
    for state in sweep.states:
        efl, bfl, last = train_matrix(state.temperature_c)
        row = state.first_order
        assert row["efl_mm"] == pytest.approx(efl, abs=1e-7) and row["bfl_mm"] == pytest.approx(bfl, abs=1e-7)
        rail = 55.0 * (1 + BARREL * (state.temperature_c - 20.0))
        assert row["defocus_mm"] == pytest.approx(bfl - (rail - last), abs=1e-7)
    (cemented,) = sweep.cemented_surfaces
    assert cemented["surface_id"] == "S2" and cemented["materials"] == [CROWN, FLINT]
    assert cemented["cte_per_K"] == pytest.approx((CTE[CROWN] + CTE[FLINT]) / 2)
    assert sweep.held_constant == ()


def test_a_cemented_element_posed_at_a_point_inside_its_glass_grows_from_that_point():
    """The origin of the frame is the mount point: it stays put in the crown, and the mount's coefficient moves no surface about it."""

    faces = [surface(1, "-2", radius="61.47"), surface(2, "4", radius="-44.64"), surface(3, "6.5", radius="-129.94")]
    doc = project([source(wavelength_nm=WAVELENGTH), declared_component("T", "lens", "doublet", quaternion=ALONG_X)], [plane("image", (90.0, 0.0, 0.0))])
    doc = with_models(doc, [{"model_id": "doublet", "model": sequence(faces, [CROWN, FLINT])}], [glass(), flint_glass()])
    made = project_at_temperature(doc, 120, {"material_cte_per_K": CTE, "mount_cte_per_K": BARREL}).project.payload()
    crown, second = 1 + Decimal("0.00145"), 1 + Decimal("0.00072")
    assert [Decimal(s["vertex_z_mm"]) for s in made["optical_models"][0]["model"]["surfaces"]] == [-2 * crown, 4 * crown, 4 * crown + Decimal("2.5") * second]


def test_a_relief_deepens_with_its_plate():
    """The depth is a length of the body. The delay ``(n - n_air) depth / lambda`` then follows ``s`` and the glass's index."""
    def heated(relief: dict, cte: float):
        doc = plate({"normalization_radius_mm": "10", "coefficients_rad": ["-300"], "relief": relief}, absorbing=True)
        made = project_at_temperature({**doc, "environment": AIR}, 120, {"material_cte_per_K": {"N-BK7": cte}})
        return made, made.project.payload()["optical_models"][0]["model"]["surfaces"][1]["diffractive"]

    made, face = heated({"depth_um": "0.8"}, 1e-4)
    assert (Decimal(face["relief"]["depth_um"]), Decimal(face["normalization_radius_mm"])) == (Decimal("0.808"), Decimal("10.1"))
    assert "DIFFRACTIVE_RELIEF" not in {r["kind"] for r in made.held_constant}
    share = [arrival(run_diffractive(m.project).result).beam.power_W for m in (made, heated({"depth_um": "0.8"}, 0.0)[0])]
    waves = [(1.51509 - 1.0002) * depth / 0.633 for depth in (0.808, 0.8)]  # (N-BK7 at 633 nm in warm air)
    law = [math.sin(math.pi * (1 - a)) / (1 - a) for a in waves]
    assert share[0] / share[1] == pytest.approx((law[0] / law[1]) ** 2, rel=1e-4)
    made, face = heated({"design_wavelength_nm": "633"}, 1e-4)
    assert Decimal(face["relief"]["design_wavelength_nm"]) == 633
    assert {r["id"] for r in made.held_constant if r["kind"] == "DIFFRACTIVE_RELIEF"} == {"L/S2"}


def test_the_expanded_project_runs_and_its_traced_waist_moves_as_the_matrix_says():
    """The trace of the saved Project sees the expansion: the Gaussian waist against a q-parameter propagated here, in the air of 60 C."""

    doc = singlet_project()
    made = project_at_temperature(doc, 60, {"material_cte_per_K": {CROWN: 1e-4}, "mount_cte_per_K": 5e-5}).project
    saved = json.loads(json.dumps(made.payload()))
    beam = next(o for o in run_optical_project(saved).result.observations if o.observation_id == "image").arrivals[0].beam.gaussian
    r1, r2, t = (v * 1.004 for v in SINGLET)
    n = index(glass(), 60.0)
    matrix = refract(1 / r2, n, 1.0) @ move(t, n) @ refract(1 / r1, 1.0, n)
    air = air_index(WAVELENGTH, 60.0)
    q = complex(210.0 * 1.002, math.pi * air / (WAVELENGTH * 1e-6))  # (a waist of radius 1 mm at the source)
    (a, b), (c, d) = matrix
    out = (a * q + b) / (c * q + d)
    after = 70.0 * 1.002 - (10.0 * 1.002 + t)  # from the last vertex to the plane
    assert beam.waist_distance_x_mm == pytest.approx(out.real + after, abs=1e-9)  # (from the waist to the plane)
    nominal = next(o for o in run_optical_project(doc).result.observations if o.observation_id == "image").arrivals[0].beam.gaussian
    assert abs(beam.waist_distance_x_mm - nominal.waist_distance_x_mm) > 0.1  # the check sees the expansion


# ------------------------------------------------------------------------------------------------ mirrors


def mirror_request(cte_m1: float, cte_m2: float, mount: float, temperatures=(-60, 20, 90)) -> dict:
    return {**request(temperatures, "M1", "M2", expansion={"component_cte_per_K": {"M1": cte_m1, "M2": cte_m2}, "mount_cte_per_K": mount})}


def test_a_telescope_of_one_material_stays_in_focus():
    """Mirrors and structure of one coefficient: the whole telescope is a scaled copy, so the image stays on the detector."""

    for state in thermal_sweep(_cassegrain(), mirror_request(BARREL, BARREL, BARREL)).states:
        s = 1 + BARREL * (state.temperature_c - 20.0)
        assert state.first_order["efl_mm"] == pytest.approx(1200.0 * s, rel=1e-12)
        assert state.first_order["defocus_mm"] == pytest.approx(0.0, abs=1e-9)


def test_glass_mirrors_on_a_metal_structure_defocus_by_the_two_mirror_formula():
    glass_cte = 0.5e-6
    for state in thermal_sweep(_cassegrain(), mirror_request(glass_cte, glass_cte, BARREL)).states:
        dt = state.temperature_c - 20.0
        f1, f2, d = 400.0 * (1 + glass_cte * dt), -75.0 * (1 + glass_cte * dt), 350.0 * (1 + BARREL * dt)
        power = 1 / f1 + 1 / f2 - d / (f1 * f2)
        bfl = (1 - d / f1) / power
        assert state.first_order["efl_mm"] == pytest.approx(1 / power, rel=1e-11)
        assert state.first_order["defocus_mm"] == pytest.approx(bfl - 150.0 * (1 + BARREL * dt), abs=1e-8)


def test_a_mirror_without_a_coefficient_is_named_as_held():
    sweep = thermal_sweep(_cassegrain(), request((60,), "M1", "M2", expansion={"component_cte_per_K": {"M1": 1e-6}}))
    held = {(r["kind"], r["id"]): r["components"] for r in sweep.held_constant}
    assert held[("COMPONENT_DIMENSIONS", "M2")] == ["M2"] and ("COMPONENT_DIMENSIONS", "M1") not in held
    assert ("MOUNT", "mount") in held


# ------------------------------------------------------------------------------------------------ the reference temperature


def test_at_the_projects_own_temperature_nothing_changes():
    doc = train_project("components")
    expansion = {"material_cte_per_K": CTE, "mount_cte_per_K": BARREL}
    made = project_at_temperature(doc, 20, expansion)
    nominal = ProjectDocumentV2.model_validate(doc)
    assert made.project.content_hash() == nominal.content_hash() and made.project.payload() == nominal.payload()
    (state,) = thermal_sweep(doc, request((20.0,), "T", "L3", expansion=expansion, evaluate={"outputs": ["readings"]})).states
    system = paraxial_analysis(doc, {"components": ["T", "L3"], "wavelength_nm": WAVELENGTH})["system"]
    assert {k: state.first_order[k] for k in ("efl_mm", "bfl_mm", "ffd_mm")} == {k: system[k] for k in ("efl_mm", "bfl_mm", "ffd_mm")}
    assert state.first_order["focus_shift_mm"] == state.first_order["efl_shift_mm"] == 0.0
    reply = json_api.evaluate_project(doc, ["readings"])
    assert json_api._evaluation_reply(state.evaluation)["monitors"] == reply["monitors"]


def test_the_reference_is_the_temperature_the_project_states():
    doc = singlet_project()
    doc["environment"]["temperature_c"] = "50"
    made = project_at_temperature(doc, 60, {"material_cte_per_K": {CROWN: 1e-5}})
    assert made.reference_temperature_c == 50.0
    assert Decimal(made.project.payload()["optical_models"][0]["model"]["surfaces"][0]["radius_mm"]) == Decimal("60.006")


def test_going_there_and_back_returns_the_dimensions_to_first_order():
    """1 + a dT then 1 - a dT: the residue is (a dT)^2, the definition of a mean coefficient about each reference."""

    expansion = {"material_cte_per_K": {CROWN: 1e-5}}
    there = project_at_temperature(singlet_project(), 120, expansion).project
    back = project_at_temperature(there, 20, expansion).project.payload()["optical_models"][0]["model"]["surfaces"][0]["radius_mm"]
    assert Decimal(back) == Decimal("60") * (1 - Decimal("1e-6"))


# ------------------------------------------------------------------------------------------------ what is held, and what is not known


def test_materials_without_thermal_data_are_reported():
    doc = with_models(singlet_project(), [{"model_id": "s", "model": sequence([surface(1, "0", radius="60"), surface(2, "6")], ["N-BK7"])}], [nbk7()])
    sweep = thermal_sweep(doc, request((60,), "L"))
    held = {(r["kind"], r["id"]): r for r in sweep.held_constant}
    assert set(held) == {("MATERIAL_EXPANSION", "N-BK7"), ("MATERIAL_INDEX", "N-BK7"), ("MOUNT", "mount")}
    assert held[("MATERIAL_INDEX", "N-BK7")]["components"] == ["L"] and all(r["reason"] for r in held.values())
    # with nothing else to change, only the air's index moves the focus
    (state,) = sweep.states
    absolute = state.first_order["refractive_indices"]
    efl = 60.0 / (absolute["N-BK7"] / absolute["AIR"] - 1.0)
    assert state.first_order["efl_mm"] == pytest.approx(efl, rel=1e-12) and state.first_order["efl_shift_mm"] != 0.0


def test_a_thin_lens_keeps_its_stated_focal_length_and_a_stop_takes_its_plate():
    doc = project([source(), declared_component("L", "lens", "thin", quaternion=ALONG_X), declared_component("A", "aperture", "stop", (20.0, 0.0, 0.0), ALONG_X)],
                  [plane("image", (100.0, 0.0, 0.0))])
    doc = with_models(doc, [thin_lens_model(), stop_model(opening_radius_mm="4", edge_radius_mm="12")])
    made = project_at_temperature(doc, 120, {"component_cte_per_K": {"A": 2e-5}, "mount_cte_per_K": 2e-5})
    models = {m["model_id"]: m["model"] for m in made.project.payload()["optical_models"]}
    assert models["thin"]["focal_length_mm"] == "100" and Decimal(models["stop"]["opening_radius_mm"]) == Decimal("4.008")
    assert {r["kind"]: r["id"] for r in made.held_constant} == {"DECLARED_FOCAL_LENGTH": "L", "COMPONENT_DIMENSIONS": "L"}


# ------------------------------------------------------------------------------------------------ mount and spans


def test_a_span_sets_the_distance_of_its_own_spacer():
    doc = train_project("components")
    made = project_at_temperature(doc, 120, {"mount_cte_per_K": BARREL, "spans": [{"from_id": "T", "to_id": "L3", "cte_per_K": SPACER},
                                                                                {"from_id": "L3", "to_id": "image", "cte_per_K": 0.0}]}).project
    x = {c.instance_id: float(c.nominal_pose.position_mm[0]) for c in made.components}
    assert x["L3"] == pytest.approx(20.5 * (1 + SPACER * 100), abs=1e-12) and x["SRC"] == pytest.approx(-200 * (1 + BARREL * 100), abs=1e-12)
    assert float(made.observations[0].pose.position_mm[0]) == pytest.approx(x["L3"] + 34.5, abs=1e-12)


def test_every_configuration_keeps_its_own_spacings():
    doc = json.loads(ZOOM.read_text(encoding="utf-8"))
    made = project_at_temperature(doc, 120, {"mount_cte_per_K": 1e-4}).project
    for before, after in zip(doc["configurations"], made.payload()["configurations"], strict=True):
        for a, b in zip(before.get("component_poses", ()), after.get("component_poses", ()), strict=True):
            assert b["nominal_pose"]["position_mm"] == pytest.approx([1.01 * v for v in a["nominal_pose"]["position_mm"]], rel=1e-14)
    asked = {"temperatures_c": [120], "expansion": {"mount_cte_per_K": 1e-4},
             "first_order": {"components": ["G1", "G2", "G3"], "wavelength_nm": 633, "detector_id": "image"}}
    assert codes(lambda: thermal_sweep(doc, asked)) == ["THERMAL_REQUEST_INVALID"]
    efl = [thermal_sweep(doc, {**asked, "configuration_id": c["configuration_id"]}).states[0].first_order["efl_mm"] for c in doc["configurations"]]
    for c, value in zip(doc["configurations"], efl, strict=True):
        x = {i["instance_id"]: i["nominal_pose"]["position_mm"][0] for i in doc["components"]} | {
            p["instance_id"]: p["nominal_pose"]["position_mm"][0] for p in c.get("component_poses", ())}
        d1, d2 = 1.01 * (x["G2"] - x["G1"]), 1.01 * (x["G3"] - x["G2"])
        system = refract(1 / 50, 1, 2) @ move(d2, 1) @ refract(-1 / 30, 1, 2) @ move(d1, 1) @ refract(1 / 100, 1, 2)
        assert value == pytest.approx(-1 / system[1, 0], rel=1e-12)


def test_a_finite_object_is_imaged_at_each_temperature():
    doc = singlet_project(at=0.0)
    doc["components"][0]["nominal_pose"]["position_mm"] = [-150.0, 0.0, 0.0]
    asked = request((70,), "L", expansion={"material_cte_per_K": {CROWN: CTE[CROWN]}, "mount_cte_per_K": BARREL})
    asked["first_order"]["object_id"] = "SRC"
    row = thermal_sweep(doc, asked).states[0].first_order
    r1, r2, t = (v * (1 + CTE[CROWN] * 50) for v in SINGLET)
    n, away = index(glass(), 70.0), 150.0 * (1 + BARREL * 50)
    (a, b), (c, d) = refract(1 / r2, n, 1.0) @ move(t, n) @ refract(1 / r1, 1.0, n) @ move(away, 1.0)
    assert row["object_distance_mm"] == pytest.approx(away, abs=1e-12)
    assert row["image_distance_mm"] == pytest.approx(-b / d, abs=1e-6)


def test_the_reply_says_which_light_the_numbers_follow():
    """A second source on the axis, shining the other way, leaves the direction to the order of the components: the sweep says so.
    Named, each source gives its own back focal distance (the lens's two sides)."""

    doc = singlet_project()
    asked = request((20, 70), "L", detector=None, expansion={"material_cte_per_K": {CROWN: CTE[CROWN]}})
    alone = thermal_sweep(doc, asked)
    assert alone.light_direction["rule"] == "PROJECT_SOURCE" and alone.light_direction["source_ids"] == ["SRC"]
    other = source("BACK", position=(60.0, 0.0, 0.0), wavelength_nm=WAVELENGTH, quaternion=quat_multiply(ALONG_X, (0.0, 0.0, 1.0, 0.0)))
    both = {**doc, "components": [*doc["components"], other]}
    reply = thermal_sweep(both, asked).as_dict()
    assert reply["light_direction"] == paraxial_analysis(both, asked["first_order"])["light_direction"]
    assert reply["light_direction"]["rule"] == "ASSUMED" and reply["light_direction"]["notes"][0]["source_ids"] == ["SRC", "BACK"]
    named = {}
    for name in ("SRC", "BACK"):
        sweep = thermal_sweep(both, {**asked, "first_order": {**asked["first_order"], "source_id": name}})
        assert sweep.light_direction["rule"] == "SOURCE" and sweep.light_direction["source_ids"] == [name]
        named[name] = sweep.states[1].first_order
    assert named["SRC"]["bfl_mm"] == reply["temperatures"][1]["first_order"]["bfl_mm"] != named["BACK"]["bfl_mm"]
    assert all("light_direction" not in row["first_order"] for row in reply["temperatures"])
    assert thermal_sweep(doc, {"temperatures_c": [20], "expansion": {}, "evaluate": {}}).light_direction is None


# ------------------------------------------------------------------------------------------------ catalog products


def test_a_catalog_lens_that_expands_becomes_a_declared_copy():
    catalog = catalog_document()
    doc = project([source(), element("L", "lens", PCX_F100)], [plane("image", (100.0, 0.0, 0.0))])
    kept = project_at_temperature(doc, 60, {"mount_cte_per_K": BARREL}, catalog=catalog)
    assert kept.declared_copies == () and kept.project.components[1].product.optical_sku == PCX_F100
    assert ("MATERIAL_EXPANSION", "N-BK7") in {(r["kind"], r["id"]) for r in kept.held_constant}
    made = project_at_temperature(doc, 60, {"material_cte_per_K": {"N-BK7": 7.1e-6}}, catalog=catalog)
    (copied,) = made.declared_copies
    assert copied["instance_id"] == "L" and copied["optical_sku"] == PCX_F100 and made.project.components[1].product is None
    asked = {"components": ["L"], "wavelength_nm": 780}
    nominal, expanded = (paraxial_analysis(d, asked, catalog=catalog)["system"]["efl_mm"] for d in (doc, made.project))
    assert expanded == pytest.approx(nominal * (1 + 7.1e-6 * 40), rel=1e-12)  # (vacuum, constant index: a scaled lens)


# ------------------------------------------------------------------------------------------------ the sweep


def test_each_temperature_keeps_its_own_requirements_and_there_is_no_verdict_over_them():
    doc = singlet_project(detector=16.0 + thick_lens(index(glass(), 20.0), *SINGLET)[1])
    doc["targets"] = [{"target_id": "spot", "metric": "beam_radius_mm", "observation_id": "image", "maximum": 0.05, "unit": "mm"}]
    asked = request((20, 320), "L", expansion={"material_cte_per_K": {CROWN: 9e-5}, "mount_cte_per_K": -2e-4}, evaluate={})
    reply = json_api.thermal_sweep(doc, asked)
    assert reply["ok"] and not {"status", "outcome", "requirements", "verdict", "pass"} & set(reply)
    assert [r["temperature_c"] for r in reply["temperatures"]] == [20.0, 320.0]
    for row in reply["temperatures"]:
        alone = json_api.evaluate_project(project_at_temperature(doc, row["temperature_c"], asked["expansion"]).project.payload(), ["requirements"])
        assert row["evaluation"]["requirements"] == alone["requirements"] and row["evaluation"]["status"] == alone["status"]
        assert row["evaluation"]["execution"]["complete"] and row["problems"] == []
    assert [len(r["evaluation"]["requirements"]["met"]) for r in reply["temperatures"]] == [1, 0]
    assert reply["conventions"]["mount_points"] and "project" not in reply["temperatures"][0]


def test_a_temperature_the_geometry_does_not_survive_leaves_the_others_standing():
    """A 0.01 mm air gap closes when the glass outgrows its barrel."""

    surfaces = [surface(1, "0", radius="100"), surface(2, "20"), surface(3, "20.01"), surface(4, "24", radius="-200")]
    doc = singlet_project()
    doc["optical_models"][0]["model"] = sequence(surfaces, [CROWN, "AIR", CROWN])
    sweep = thermal_sweep(doc, request((30, 120), "L", expansion={"material_cte_per_K": {CROWN: CTE[CROWN]}, "mount_cte_per_K": SPACER}))
    good, bad = sweep.states
    assert good.answered and good.first_order["efl_mm"] > 0
    assert bad.project is None and bad.first_order is None and [p["code"] for p in bad.problems] == ["THERMAL_GEOMETRY_INVALID"]
    assert bad.problems[0]["stage"] == "EXPANSION" and "120 C" in bad.problems[0]["message"]


def test_requests_that_do_not_fit_are_refused_with_what_to_change():
    doc = singlet_project()
    assert codes(lambda: project_at_temperature(doc, 60, {"material_cte_per_K": {"N-SF11": 1e-6}})) == ["THERMAL_ID_UNKNOWN"]
    assert codes(lambda: project_at_temperature(doc, 60, {"component_cte_per_K": {"X": 1e-6}})) == ["THERMAL_ID_UNKNOWN"]
    assert codes(lambda: project_at_temperature(doc, 60, {"spans": [{"from_id": "L", "to_id": "X", "cte_per_K": 0}]})) == ["THERMAL_ID_UNKNOWN"]
    loop = [{"from_id": "L", "to_id": "image", "cte_per_K": 0}, {"from_id": "image", "to_id": "L", "cte_per_K": 0}]
    assert codes(lambda: project_at_temperature(doc, 60, {"spans": loop})) == ["THERMAL_REQUEST_INVALID"]
    with pytest.raises(ThermalError, match="per kelvin"):
        project_at_temperature(doc, 60, {"material_cte_per_K": {CROWN: 14.5}})
    for bad in ({"temperatures_c": []}, {"temperatures_c": [20, 20]}, {"temperatures_c": [-300]}, {"temperatures_c": [20], "cte": {}}, "x"):
        assert codes(lambda bad=bad: thermal_sweep(doc, bad)) == ["THERMAL_REQUEST_INVALID"]
    assert codes(lambda: thermal_sweep(doc, request((60,), "L", detector="nowhere"))) == ["THERMAL_ID_UNKNOWN"]
    assert not json_api.thermal_sweep(doc, request((60,), "nothing"))["ok"]
    with pytest.raises(LocalRunError):
        project_at_temperature({"schema": "opensci.project"}, 60)
    assert json_api.thermal_sweep(doc, {"temperatures_c": [60], "evaluate": {"outputs": ["nonsense"]}})["error"]["code"] == "UNKNOWN_CAPABILITY"


def test_the_command_sweeps_in_one_invocation_and_saves_each_project(tmp_path):
    path, asked, folder = tmp_path / "p.json", tmp_path / "r.json", tmp_path / "hot and cold"
    path.write_text(json.dumps(singlet_project()), encoding="utf-8")
    body = request((-20, 20, 60), "L", expansion={"material_cte_per_K": {CROWN: CTE[CROWN]}, "mount_cte_per_K": BARREL})
    asked.write_text(json.dumps(body), encoding="utf-8")

    def call(*args: str) -> tuple[int, dict]:
        out = io.StringIO()
        with redirect_stdout(out):
            code = cli_main(["project", "thermal", str(path), "--request", str(asked), *args])
        return code, json.loads(out.getvalue())

    code, reply = call("--projects-dir", str(folder))
    direct = json_api.thermal_sweep(singlet_project(), body)
    assert code == 0 and [r["first_order"] for r in reply["temperatures"]] == [r["first_order"] for r in direct["temperatures"]]
    for row in reply["temperatures"]:
        saved = ProjectDocumentV2.model_validate(json.loads(Path(row["project_file"]).read_text(encoding="utf-8")))
        assert saved.content_hash() == row["project_hash"] and float(saved.environment.temperature_c) == row["temperature_c"]
        assert "project" not in row
    assert sorted(p.name for p in folder.iterdir()) == ["at--20C.json", "at-20C.json", "at-60C.json"]
    asked.write_text(json.dumps({**body, "expansion": {"material_cte_per_K": {"N-SF11": 1e-6}}}), encoding="utf-8")
    code, reply = call()
    assert code == 65 and reply["error"]["code"] == "THERMAL_SWEEP_INVALID"
