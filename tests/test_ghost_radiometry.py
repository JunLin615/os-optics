"""Independent sensor ghost references. All materials and coatings are synthetic."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from os_optics.cli import main
from os_optics.contracts.ghosts import GhostRequestV1
from os_optics.errors.status import QuantityState, ValueKind
from os_optics.local import json_api, run_optical_project
from os_optics.results import GhostError, load_run
from os_optics.results.ghost_radiometry import _window
from os_optics.results.ghost_samples import Samples, pixel_of

from declared_helpers import declared_component, flint, sequence, stop_model, surface, with_models
from local_helpers import ALONG_X, plane, project, quat_multiply, source, turn_about_z
from test_coating_tables_and_phases import coating

R = 0.04  # air to n=1.5 at normal incidence
T = 1.0 - R


def _plate(*, tilt=0.0, polarization=0.0, clear="6", stop_position=None, lines=None, absorption="0"):
    angle = math.radians(tilt)
    direction = quat_multiply(turn_about_z(math.cos(angle / 2), math.sin(angle / 2)), ALONG_X)
    laser = source(position=(-5, -5 * math.tan(angle), 0), quaternion=direction, wavelength_nm=550,
                   polarization_deg=polarization, waist_mm=0.1, power_w=0.001)
    if lines:
        model = laser["source_model"]
        model.pop("wavelength_nm")
        model.pop("power_w")
        model["spectral_lines"] = [{"wavelength_nm": wave, "power_w": power} for wave, power in lines]
    components = [laser, declared_component("W", "lens", "plate")]
    faces = [surface(1, "0", clear=clear), surface(2, "1", clear="8")]
    models = [{"model_id": "plate", "model": sequence(faces, ["FLINT"])}]
    if stop_position:
        components.append(declared_component("A", "aperture", "stop", stop_position))
        models.append(stop_model(opening_radius_mm="0.25", edge_radius_mm="10"))
    glass = flint()
    glass["dispersion"]["refractive_index"] = "1.5"
    if absorption is None:
        glass.pop("absorption_coefficient_per_mm")
    else:
        glass["absorption_coefficient_per_mm"] = absorption
    return with_models(project(components, [plane("sensor", (3, 0, 0), radius_mm=20)]), models, [glass],
                       design_intent="OPTICAL_SYSTEM")


def _run(**kwargs):
    return load_run(run_optical_project(_plate(**kwargs), catalog=None))


def _spec(**options):
    return {"first_surface_id": "W/S1", "sensor_reflectance": 0.0, "sample_count": 4, "launch_radius_mm": 1,
            "detector": {"pixel_pitch_mm": [1, 1], "pixel_count": [32, 32]}, **options}


def _measure(run, **options):
    return run.ghosts("sensor", {"radiometry": _spec(**options)})


@pytest.fixture(scope="module")
def plate():
    return _run()


def _first(doc):
    return doc.arrays["SRC.radiometry"]["first_surface"]


def _constant(r, t):
    return {"kind": "constant", "reflectance_s": r, "reflectance_p": r, "transmittance_s": t, "transmittance_p": t}


def _table(rs, rp, *, angle=80, band=(500, 600), lost=0.0):
    def pair(x):
        return [[x, x], [x, x]]

    return {"kind": "tabulated", "wavelength_nm": band, "aoi_deg": [0, angle],
            "reflectance_s": pair(rs), "reflectance_p": pair(rp),
            "transmittance_s": pair(1 - rs - lost), "transmittance_p": pair(1 - rp - lost)}


def _coat(front, back=None, **more):
    return {"surface_id": "W/S1", "from_positive": front, "from_negative": front if back is None else back, **more}


def _limited_coating_run(*, also_back=False, model_min="400", gap=False):
    doc = _plate(tilt=30)
    band = {"min_nm": "400", "max_nm": "1100", "reflectance": "0.005", "transmittance": "0.995", "status": "DESIGN_BASIS"}
    doc["model_coatings"] = [coating(
        aoi_reference="AIR_EQUIVALENT", valid_aoi_deg={"min_deg": "0", "max_deg": "20", "status": "DESIGN_BASIS"},
        bands=[{**band, "max_nm": "520"}, {**band, "min_nm": "580"}] if gap else [band],
    )]
    model = doc["optical_models"][0]["model"]
    model["valid_band_nm"]["min_nm"] = model_min
    model["surfaces"][0]["coating_id"] = "OWN"
    if also_back:
        model["surfaces"][1]["coating_id"] = "OWN"
    return load_run(run_optical_project(doc, catalog=None))


@pytest.mark.parametrize("gap", [False, True])
def test_replacement_checks_its_own_response_and_preserves_original_run(gap):
    run = _limited_coating_run(gap=gap)
    original = _measure(run)
    old_reason = "COATING_WAVELENGTH_OUTSIDE_BANDS" if gap else "COATING_AOI_OUTSIDE_RANGE"
    assert old_reason in original.arrays["SRC#0.radiometry"]["failures"]
    pair = _coat(_constant(R, T))
    replaced = _measure(run, coatings=[pair])
    reference = _measure(_run(tilt=30), coatings=[pair])
    assert _first(replaced)["window_ppm"] == pytest.approx(_first(reference)["window_ppm"])
    assert "model_scope" not in replaced.arrays["SRC#0.radiometry"]
    invalid = _measure(run, coatings=[_coat(_table(R, R, angle=5))])
    failures = invalid.arrays["SRC#0.radiometry"]["failures"]
    assert "COATING_OUT_OF_RANGE" in failures and old_reason not in failures
    assert invalid.quantity("SRC.first_surface.window_ppm").value is None
    assert _measure(run) == original


@pytest.mark.parametrize(("options", "reason"), [
    ({"also_back": True}, "COATING_AOI_OUTSIDE_RANGE"),
    ({"model_min": "600"}, "MODEL_WAVELENGTH_OUTSIDE_BAND"),
])
def test_replacement_keeps_other_faces_and_element_scope(options, reason):
    doc = _measure(_limited_coating_run(**options), coatings=[_coat(_constant(R, T))])
    line = doc.arrays["SRC#0.radiometry"]
    assert [row["code"] for row in line["model_scope"]] == [reason]
    assert reason in line["failures"]
    assert doc.quantity("SRC.first_surface.window_ppm").value is None


@pytest.mark.parametrize("case", ["surface_id", "validity", "conflicting_surface", "conflicting_code", "material"])
def test_replacement_keeps_uncertain_or_unrelated_findings(monkeypatch, case):
    run = _limited_coating_run()
    row, = run._scope_findings()
    if case == "conflicting_surface":
        row["validity"][0]["at"] = ["W/S2"]
    elif case == "conflicting_code":
        row["validity"][0]["code"] = "MATERIAL_DATA_OUTSIDE_RANGE"
    elif case == "material":
        row["code"] = row["validity"][0]["code"] = "MATERIAL_DATA_OUTSIDE_RANGE"
    else:
        row.pop(case)
    monkeypatch.setattr(type(run), "_scope_findings", lambda self: [row])
    doc = _measure(run, coatings=[_coat(_constant(R, T))])
    assert row["code"] in doc.arrays["SRC#0.radiometry"]["failures"]
    assert doc.quantity("SRC.first_surface.window_ppm").value is None


def test_sensor_reflections_and_primary_are_distinct_and_reproducible(plate):
    before = plate.ghosts("sensor")
    assert "radiometry" not in before.settings["request"]
    doc = _measure(plate, sensor_reflectance=0.05)
    first = _first(doc)
    expected = {("W/S2", "W/S1"): T**2 * R**2,
                ("observation/sensor", "W/S2"): T**2 * 0.05 * R,
                ("observation/sensor", "W/S1"): T**4 * 0.05 * R}
    assert {tuple(p["bounce_surfaces"]): p["window_ppm"] for p in first["paths"]} == pytest.approx(
        {route: 1e6 * ratio for route, ratio in expected.items()})
    assert first["primary_window_W"] == pytest.approx(0.001 * T**2)
    assert first["window_ppm"] == pytest.approx(1e6 * sum(expected.values()))
    assert first["peak_pixel_ppm"] == pytest.approx(first["window_ppm"] / 4)
    assert first["by_order"][0]["window_W"] == 0
    assert first["by_order"][1]["window_W"] == first["window_W"]
    assert first["incident_W"] == 0.001
    assert not doc.completeness.proven and doc.completeness.unenumerated_power_upper_W is None
    metric = doc.quantity("SRC.first_surface.peak_pixel_ppm")
    assert metric.convergence.coarse == pytest.approx(metric.value * 2)
    assert metric.value_basis.kind == ValueKind.ESTIMATE and not metric.decides(1)
    assert plate.ghosts("sensor") == before
    assert _measure(plate, sensor_reflectance=0.05) == doc


def test_oblique_first_surface_projection_and_two_jones_states():
    # Uniform launch disc of radius 1. Its first-face subset is an ellipse of area pi cos(theta).
    tilted = _run(tilt=45, clear="1")
    doc = _measure(tilted, sample_count=128, polarization="UNPOLARIZED_JONES")
    line = doc.arrays["SRC#0.radiometry"]
    components = line["components"]
    assert len(components) == 2
    assert components[0]["sampled_entrance_area_mm2"] == pytest.approx(math.pi * math.sqrt(0.5), rel=0.05)
    assert _first(doc)["incident_W"] == pytest.approx(0.001 * math.sqrt(0.5), rel=0.05)
    c = math.sqrt(0.5)
    ct = math.sqrt(1 - 0.5 / 1.5**2)
    rs, rp = ((c - 1.5 * ct) / (c + 1.5 * ct))**2, ((1.5 * c - ct) / (1.5 * c + ct))**2
    expected = 0.5 * sum((1 - r)**2 * r**2 for r in (rs, rp))
    # A return to the same first face shifts the footprint by d, so two unit circles must overlap.
    d = 2 * math.tan(math.acos(ct))
    overlap = (2 * math.acos(d / 2) - d * math.sqrt(1 - (d / 2)**2)) / math.pi
    assert _first(doc)["window_ppm"] == pytest.approx(1e6 * expected * overlap, rel=0.06)
    wide = _measure(_run(tilt=45), polarization="UNPOLARIZED_JONES")
    assert _first(wide)["window_ppm"] == pytest.approx(1e6 * expected)
    assert _first(wide)["window_ppm"] != pytest.approx(1e6 * ((rs + rp) / 2)**2 * (1 - (rs + rp) / 2)**2)


def test_oblique_sensor_polarization_and_specular_return():
    # Each sensor return sees the same field and polarization through the plate in both directions.
    sensor = _table(0, 0, angle=60)
    sensor["reflectance_s"] = [[0.05, 0.25]] * 2
    sensor["reflectance_p"] = [[0.03, 0.05]] * 2
    sensor["transmittance_s"] = sensor["transmittance_p"] = [[0, 0]] * 2
    doc = _measure(_run(tilt=30), polarization="UNPOLARIZED_JONES", sensor_reflectance=sensor)
    c, ct = math.cos(math.pi / 6), math.sqrt(1 - 1 / 9)
    rs, rp = ((c - 1.5 * ct) / (c + 1.5 * ct))**2, ((1.5 * c - ct) / (1.5 * c + ct))**2
    paths = {tuple(p["bounce_surfaces"]): p["window_ppm"] for p in _first(doc)["paths"]}
    for face, passes in (("W/S1", 4), ("W/S2", 2)):
        expected = 0.5 * sum((1 - r)**passes * r * sensor_r for r, sensor_r in ((rs, 0.15), (rp, 0.04)))
        assert paths[("observation/sensor", face)] == pytest.approx(1e6 * expected)


def test_acceptance_limits_measurement_but_only_the_active_area_limits_reflection():
    def filtered(**options):
        design = _plate(tilt=30)
        design["observations"][0].update(options)
        return _measure(load_run(run_optical_project(design, catalog=None)), sensor_reflectance=0.05)

    cone = filtered(acceptance_half_angle_deg=5)
    outside = filtered(aperture={"shape": "circle", "radius_mm": 0.1})
    for doc in (cone, outside):
        assert _first(doc)["primary_window_W"] == _first(doc)["window_W"] == 0
    assert cone.arrays["SRC#0.radiometry"]["components"][0]["power_by_sink_W"]["SENSOR_RESIDUAL"] > 0
    assert "SENSOR_RESIDUAL" not in outside.arrays["SRC#0.radiometry"]["components"][0]["power_by_sink_W"]


def test_offset_stop_pairs_numerator_with_the_direct_launch_even_for_an_earlier_reflection():
    # In glass a round trip shifts the ray by twice tan(theta_t). Centre the stop on the displaced ghost.
    # The two accepted input discs are disjoint because 2 tan(theta_t) > 2 * 0.25.
    theta = math.radians(25)
    tt = math.asin(math.sin(theta) / 1.5)
    y = 3 * math.tan(tt) + math.tan(theta)
    run = _run(tilt=25, stop_position=(2, y, 0))
    out = _measure(run, stop_surface_id="A/stop", sample_count=64)
    record = out.arrays["SRC.radiometry"]
    full, stop = record["first_surface"], record["direct_stop"]
    assert full["incident_W"] > stop["incident_W"] > 0
    assert full["window_W"] > 0
    assert stop["window_W"] == stop["peak_pixel_ppm"] == 0
    assert stop["primary_window_W"] == pytest.approx(full["primary_window_W"])


def test_multi_line_scores_add_absolute_powers_before_normalizing():
    run = _run(lines=[(500, 0.001), (600, 0.003)])
    table = _table(0.01, 0.01)
    for index, reflectance in enumerate([0.01, 0.02]):
        for pol in "sp":
            table["reflectance_" + pol][index] = [reflectance] * 2
            table["transmittance_" + pol][index] = [1 - reflectance] * 2
    spec = _spec(coatings=[_coat(table)])
    doc = run.ghosts("sensor", {"radiometry": spec})
    expected = []
    for j, r in enumerate([0.01, 0.02]):
        row = doc.arrays[f"SRC#{j}.radiometry"]
        expected.append(1e6 * (1 - r) * R * r * T)
        assert row["first_surface"]["window_ppm"] == pytest.approx(expected[-1])
        assert row["wavelength_nm"] == 500 + 100 * j
    assert _first(doc)["window_ppm"] == pytest.approx((expected[0] + 3 * expected[1]) / 4)
    peak = sum(doc.arrays[f"SRC#{j}.radiometry"]["first_surface"]["at_source_peak_W"] for j in range(2))
    assert peak == pytest.approx(_first(doc)["peak_pixel_W"])
    red = run.ghosts("sensor", {"radiometry": spec, "wavelengths_nm": [600]})
    assert "SRC#0.radiometry" not in red.arrays and "SRC#1.radiometry" in red.arrays
    assert _first(red)["window_ppm"] == pytest.approx(expected[1])


def test_pixel_sum_precedes_peak_and_listing():
    req = GhostRequestV1.model_validate({"radiometry": _spec(), "max_listed": 1})
    paths = [(("S2", "reflect"), ("S1", "reflect")), (("S3", "reflect"), ("S2", "reflect"))]
    a = Samples(entrance={0: 0.25}, hits=[(0, paths[0], (1, 1), 0.04), (0, paths[1], (0, 1), 0.02)])
    b = Samples(entrance={0: 0.75}, hits=[(0, paths[1], (0, 1), 0.03), (0, paths[0], (0, 1), 0.01)])
    row = _window([a, b], "first_surface", 4, req)
    assert row["window_ppm"] == 100000
    assert row["peak_pixel_ppm"] == 60000
    assert row["peak_pixel_uv"] == [0, 1]
    assert row["unlisted_window_W"] == 0.05 and len(row["paths"]) == 1
    assert row["paths"][0]["peak_pixel_W"] == 0.04  # its own maximum is at (1, 1)
    assert row["paths"][0]["at_source_peak_W"] == 0.01
    assert row["unlisted_at_source_peak_W"] == 0.05
    first_line = _window([a], "first_surface", 4, req, row)
    assert first_line["source_peak_pixel_uv"] == [0, 1] and first_line["peak_pixel_uv"] == [1, 1]
    assert first_line["at_source_peak_W"] == 0.02 and first_line["paths"][0]["at_source_peak_W"] == 0


def test_window_edges_and_missed_stop_are_not_zero_incident_power_measurements(plate):
    detector = {"pixel_pitch_mm": [0.5, 1], "pixel_count": [2, 2], "center_uv_mm": [-1, 1]}
    request = GhostRequestV1.model_validate({"radiometry": _spec(detector=detector)})
    assert pixel_of(request.radiometry, -1.5, 0) == (0, 0)
    assert pixel_of(request.radiometry, -1, 1) == (1, 1)
    assert pixel_of(request.radiometry, -0.5, 1) is None
    assert pixel_of(request.radiometry, -1, 2) is None
    miss = _measure(_run(stop_position=(2, 5, 0)), stop_surface_id="A/stop")
    q = miss.quantity("SRC.direct_stop.window_ppm")
    assert q.value is None and q.reason == "NO_INCIDENT_SAMPLES"
    outside = _measure(plate, detector={**detector, "center_uv_mm": [5, 0]}, sensor_reflectance=0.5)
    assert _first(outside)["window_W"] == _first(outside)["primary_window_W"] == 0


def test_bulk_absorption_and_missing_loss(plate):
    # The two-reflection route traverses the plate three times.
    absorbed = _measure(_run(absorption="0.1"))
    assert _first(absorbed)["window_ppm"] == pytest.approx(_first(_measure(plate))["window_ppm"] * math.exp(-0.3))
    unknown = _measure(_run(absorption=None))
    assert unknown.quantity("SRC.first_surface.window_ppm").value is None
    assert "BULK_LOSS_NOT_ESTABLISHED" in unknown.arrays["SRC#0.radiometry"]["failures"]


def test_angular_table_and_reverse_incidence_use_independent_responses():
    run = _run(tilt=30, polarization=90)
    table = _table(0.01, 0.02, angle=60, lost=0.05)
    table["reflectance_s"] = [[0.01, 0.07]] * 2
    table["transmittance_s"] = [[0.94, 0.88]] * 2
    doc = _measure(run, coatings=[_coat(_constant(0.15, 0.75), table)])
    ranges = doc.arrays["SRC#0.radiometry"]["components"][0]["coating_ranges"]
    rows = {v["incident_side"]: v for v in ranges if v["surface_id"] == "W/S1"}
    assert rows["negative"]["aoi_deg"] == [30.0, 30.0]
    assert rows["negative"]["R_s"] == [0.04, 0.04] and rows["negative"]["A_s"] == pytest.approx([0.05, 0.05])
    assert rows["positive"]["R_s"] == [0.15, 0.15] and rows["positive"]["A_p"] == pytest.approx([0.1, 0.1])
    assert rows["positive"]["aoi_deg"][0] == pytest.approx(math.degrees(math.asin(1 / 3)))
    c, ct = math.cos(math.pi / 6), math.sqrt(1 - 1 / 9)
    rs = ((1.5 * ct - c) / (1.5 * ct + c))**2
    assert _first(doc)["window_ppm"] == pytest.approx(1e6 * 0.91 * rs * 0.15 * (1 - rs))


def _single_layer(scale, n_in, n_out):
    """Generate reference tables outside the engine with a lossless single-film characteristic matrix."""
    n_film, design_nm = 1.3, 550
    waves, angles = [500, design_nm, 600], [0, 15, 30]

    def power(wave, aoi, pol):
        invariant = n_in * math.sin(math.radians(aoi))

        def cosine(index):
            return math.sqrt(1 - (invariant / index)**2)

        def admittance(index):
            return index * cosine(index) if pol == "s" else index / cosine(index)

        phase = 0.5 * math.pi * scale * design_nm / wave * cosine(n_film)
        y0, y1, y2 = map(admittance, (n_in, n_film, n_out))
        a, b = math.cos(phase), 1j * math.sin(phase)
        y = (b * y1 + y2 * a) / (a + b * y2 / y1)
        return abs((y0 - y) / (y0 + y))**2

    table = {"kind": "tabulated", "wavelength_nm": waves, "aoi_deg": angles}
    for pol in "sp":
        values = [[power(wave, angle, pol) for angle in angles] for wave in waves]
        table["reflectance_" + pol] = values
        table["transmittance_" + pol] = [[1 - v for v in row] for row in values]
    return table


def test_six_film_and_sensor_conditions_use_distinct_precomputed_tables(plate):
    # Lossless single-layer reflection from a single coherent internal round trip summed to all orders.
    # The study builds a fresh table at each thickness. The engine interpolates those powers only.
    n, ns = 1.3, 1.5
    r01, r12 = (1 - n) / (1 + n), (n - ns) / (n + ns)
    identities = set()
    for scale in (0.85, 1.0, 1.15):
        phase = math.pi * scale
        e = complex(math.cos(phase), math.sin(phase))
        r = abs((r01 + r12 * e) / (1 + r01 * r12 * e))**2
        pair = _coat(_single_layer(scale, ns, 1), _single_layer(scale, 1, ns), thickness_scale=scale)
        for sensor in (0.02, 0.08):
            doc = _measure(plate, coatings=[pair], sensor_reflectance=sensor)
            identities.add(doc.identity.physical.settings_hash)
            expected = (1 - r) * T * (R * r + sensor * (R + T**2 * r))
            assert _first(doc)["window_ppm"] == pytest.approx(1e6 * expected)
            assert doc.settings["request"]["radiometry"]["coatings"][0]["thickness_scale"] == scale
            ranges = doc.arrays["SRC#0.radiometry"]["components"][0]["coating_ranges"]
            for row in (item for item in ranges if item["surface_id"] == "W/S1"):
                assert row["data_aoi_deg"] == [0, 30] and row["data_wavelength_nm"] == [500, 600]
                assert row["R_s"] == pytest.approx([r, r])
    assert len(identities) == 6
    # A thickness label without new optical data must never change a power.
    relabelled = _measure(plate, coatings=[{**pair, "thickness_scale": 1.5}], sensor_reflectance=sensor)
    assert _first(relabelled) == _first(doc)
    assert relabelled.identity.physical.settings_hash not in identities


@pytest.mark.parametrize("overrides", [
    {"coatings": [_coat(_table(0.01, 0.02, angle=5))]},
    {"coatings": [_coat(_table(0.01, 0.02, band=(600, 700)))]},
    {"sensor_reflectance": _table(0.03, 0.05, angle=5)},
])
def test_aoi_or_wavelength_outside_table_never_silently_scores_an_empty_sensor(overrides):
    doc = _measure(_run(tilt=20), **overrides)
    q = doc.quantity("SRC.first_surface.window_ppm")
    assert q.state == QuantityState.OUT_OF_MODEL_SCOPE and q.value is None
    assert "COATING_OUT_OF_RANGE" in doc.arrays["SRC#0.radiometry"]["failures"]


@pytest.mark.parametrize("limit", ["max_paths", "max_trace_steps"])
def test_budget_cannot_report_a_spurious_low_peak(plate, limit):
    doc = plate.ghosts("sensor", {"radiometry": _spec(), limit: 1})
    assert not doc.execution.complete and limit in doc.execution.budgets.exhausted
    assert doc.quantity("SRC.first_surface.peak_pixel_ppm").value is None


def test_spectral_selection_is_complete_and_unambiguous(plate):
    for selection in ({"fields": ["SRC", "SRC"]}, {"wavelengths_nm": [550, 630]},
                      {"wavelengths_nm": [550, 550]}, {"wavelengths_nm": [550, 550.0000002]}):
        with pytest.raises(GhostError):
            plate.ghosts("sensor", {"radiometry": _spec(), **selection})
    # A single request within tolerance of two distinct lines is ambiguous.
    close = _run(lines=[(550.0, 0.001), (550.0000015, 0.001)])
    with pytest.raises(GhostError):
        close.ghosts("sensor", {"radiometry": _spec(), "wavelengths_nm": [550.00000075]})


def test_selected_line_retains_its_original_index_in_budget_records():
    both = _run(lines=[(500.0, 0.001), (550.0, 0.001)])
    doc = both.ghosts("sensor", {"radiometry": _spec(), "wavelengths_nm": [550], "max_paths": 1})
    assert doc.arrays["SRC.radiometry"]["selected_wavelengths_nm"] == [550]
    assert doc.execution.budgets.affected_source_ids == ("SRC",)
    assert doc.execution.budgets.affected_path_ids
    assert all(path.startswith("SRC#1") for path in doc.execution.budgets.affected_path_ids)


def test_once_only_sensor_loss_and_separate_coating_residual(plate):
    sensor = _table(0.05, 0.05, lost=0.2)
    doc = _measure(plate, sensor_reflectance=sensor, coatings=[_coat(_constant(0.04, 0.86))])
    sums = doc.arrays["SRC#0.radiometry"]["components"][0]["power_by_sink_W"]
    first = _first(doc)
    total = first["primary_window_W"] + first["window_W"]
    assert sums["SENSOR_TRANSMISSION"] == pytest.approx(0.75 * total)
    assert sums["SENSOR_RESIDUAL"] == pytest.approx(0.2 * total)
    assert sums["COATING_ABSORPTION"] == pytest.approx(0.1 * 0.001 * (1 + 0.86 * (R + T**2 * 0.05)))


def test_fourth_order_and_floor_keep_distinct_path_meanings(plate):
    fourth = plate.ghosts("sensor", {"radiometry": _spec(), "max_bounce_order": 4, "convergence": False})
    assert fourth.quantity("SRC.first_surface.window_ppm").convergence.method.value == "NONE"
    first = _first(fourth)
    assert first["by_order"][3]["window_ppm"] == pytest.approx(1e6 * T**2 * R**4)
    assert first["window_ppm"] == pytest.approx(1e6 * T**2 * (R**2 + R**4))
    cut = plate.ghosts("sensor", {"radiometry": _spec(), "relative_power_floor": 0.01})
    assert _first(cut)["window_ppm"] == 0
    assert not cut.completeness.proven
    assert cut.completeness.not_followed


def test_declared_dense_side_validity_checks_air_equivalent_angle():
    run = _run(tilt=30)
    back = _table(0.05, 0.05)
    validity = {"record_id": "synthetic", "min_deg": 0, "max_deg": 25, "aoi_reference": "AIR_EQUIVALENT"}
    back["declared_validity"] = validity
    # n=1.5, AOI=19.47 deg in glass, 30 deg in air. The coefficient grid covers both.
    rejected = _measure(run, coatings=[_coat(back, _constant(0.03, 0.97))])
    assert _first(rejected)["reason"] == "OUTSIDE_DECLARED_VALIDITY"
    validity["aoi_reference"] = "INCIDENT_MEDIUM"
    accepted = _measure(run, coatings=[_coat(back, _constant(0.03, 0.97))])
    assert _first(accepted)["window_ppm"] > 0
    validity["wavelength_bands_nm"] = [[510, 520]]
    outside = _measure(run, coatings=[_coat(back, _constant(0.03, 0.97))])
    assert _first(outside)["reason"] == "OUTSIDE_DECLARED_WAVELENGTH"


def test_invalid_queries_are_refused_and_sensor_reflectance_never_comes_from_qe(plate):
    no_sensor = _spec()
    no_sensor.pop("sensor_reflectance")
    no_sensor["detector"]["quantum_efficiency"] = {"rows": [{"wavelength_nm": 550, "qe": 0.85}]}
    for bad in (no_sensor, _spec(sample_count=5), _spec(detector={}), _spec(sensor_reflectance=1.1),
                _spec(stop_surface_id="absent"), _spec(first_surface_id="observation/sensor"),
                _spec(coatings=[{"surface_id": "W/S1", "thickness_scale": 1.1}])):
        with pytest.raises(GhostError):
            plate.ghosts("sensor", {"radiometry": bad})


def test_cli_and_json_api_match_and_leave_the_run_unchanged(tmp_path, capsys):
    run = tmp_path / "run"
    run_optical_project(_plate(), catalog=None, output_dir=str(run))
    files = {p.name: p.read_bytes() for p in run.iterdir() if p.is_file()}
    specs = [json.loads((Path(__file__).parents[1] / "docs" / language / "ghost-radiometry.md")
                        .read_text(encoding="utf-8").split("```json\n")[1].split("```")[0]) for language in ("en", "zh-CN")]
    assert specs[0] == specs[1]
    spec = specs[0]
    path = tmp_path / "ghosts.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    assert main(["results", "ghosts", str(run), "--monitor", "sensor", "--request", str(path)]) == 0
    data = json.loads(capsys.readouterr().out)
    reply = json_api.run_results(files, {"kind": "ghosts", "monitor": "sensor", "request": spec})
    assert reply["ok"] and reply["result"]["arrays"] == data["arrays"]
    assert data["arrays"]["SRC.radiometry"]["pupil_basis"] == "entrance_bound"
    assert data["arrays"]["SRC.radiometry"]["launch_radius_mm"] == pytest.approx(6.0)
    assert data["arrays"]["SRC.radiometry"]["first_surface"]["window_ppm"] == pytest.approx(
        1e6 * T**2 * R * (R + 0.05 * (1 + T**2)))
    assert {p.name: p.read_bytes() for p in run.iterdir() if p.is_file()} == files
