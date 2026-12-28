"""Independent projected-solid-angle, flux and loss checks for direct radiometry."""

from __future__ import annotations

from dataclasses import replace
import json
import math

import pytest
from scipy.integrate import quad

from os_optics import ValidationRequest
from os_optics.manifest import hash_exact
from os_optics.results.radiometry import RadiometryError, forward_annuli, relative_illumination


def _stop(radius=2.0, obstruction=0.0):
    return {
        "surface_id": "stop", "geometry": "plane", "origin_mm": [0, 0, 0], "normal": [0, 0, 1],
        "aperture": {"shape": "circle", "radius_mm": radius, "obstruction_radius_mm": obstruction},
        "interaction": {"kind": "aperture_stop"},
    }


def _request(*surfaces, materials=(), distance=3):
    return {"project": {
        "components": [{"instance_id": "train", "surfaces": surfaces or [_stop()]}],
        "materials": materials,
        "observations": [{"observation_id": "image", "pose": {"position_mm": [0, 0, distance]},
                          "aperture": {"shape": "circle", "radius_mm": 0.1}}],
    }}


def _slab(*, alpha=0.25, coating=None):
    glass = {"material_id": "glass", "kind": "constant", "valid_wavelength_nm": [450, 700], "refractive_index": 1.5}
    if alpha is not None:
        glass["absorption_coefficient_per_mm"] = alpha
    a = dict(_stop(10), surface_id="front", medium_positive="glass", interaction={"kind": "refract", "coating": coating})
    b = dict(_stop(10), surface_id="back", medium_negative="glass", interaction={"kind": "refract"}, origin_mm=[0, 0, 1])
    return _request(a, b, materials=[glass])


def _point(request, radii=(0,), spectrum=((550, 1),), **kwargs):
    return relative_illumination(request, "image", radii_mm=radii, spectrum=spectrum, **kwargs)


def _disk(radius: float, height: float, distance: float = 3.0) -> float:
    # Exact projected solid angle subtended by a coaxial circular stop on a parallel plane.
    a = radius**2 - distance**2 - height**2
    return math.pi / 2 * (1 + a / math.sqrt(a * a + 4 * distance**2 * radius**2))


def _value(quantity, unit="sr"):
    assert quantity["unit"] == unit and quantity["status"] == "MODELED", quantity
    return quantity["value"]


def test_reverse_matches_exact_projected_stop_even_outside_the_saved_active_area():
    request = ValidationRequest.model_validate(_request())
    doc = _point(request, [1, 4])
    assert json.loads(json.dumps(doc, allow_nan=False)) == doc
    assert doc["request_hash"] == hash_exact(request.model_dump(mode="json"))
    assert doc["model"] == "direct_incoherent_radiometry"
    assert doc["method"] == "reverse_chords" and doc["conditions"]["rotational_symmetry"]
    assert [r["radius_mm"] for r in doc["samples"]] == [0, 1, 4]
    assert _value(doc["axis_acceptance"]) == pytest.approx(_disk(2, 0), abs=1e-6)
    for row in doc["samples"]:
        expected = _disk(2, row["radius_mm"])
        assert _value(row["acceptance"]) == pytest.approx(expected, rel=0.002)
        assert _value(row["relative_illumination"], "1") == pytest.approx(expected / _disk(2, 0), rel=0.002)
        assert row["diagnostics"]["converged"]


def test_split_chords_count_both_openings_and_remove_the_central_obstruction():
    doc = _point(_request(_stop(obstruction=0.8)), [0, 1], rows=256, chord_segments=128)
    axis, other = doc["samples"]
    assert _value(axis["acceptance"]) == pytest.approx(_disk(2, 0) - _disk(0.8, 0), abs=1e-6)
    assert _value(other["acceptance"]) == pytest.approx(_disk(2, 1) - _disk(0.8, 1), rel=0.002)
    assert other["diagnostics"]["split_chords"] > 0


def test_failed_quadrature_nodes_bracket_hidden_gaps_without_double_counting():
    # At 0.65 mm the small circular shadow falls between the coarse chord probes.
    request = _request(_stop(obstruction=0.1))
    row = _point(request, [0.65], rows=128, chord_segments=12)["samples"][1]
    assert row["diagnostics"]["refined_nodes"] > 0
    assert row["diagnostics"]["missed_nodes"] == 0
    assert row["diagnostics"]["split_chords"] > 0
    expected = _disk(2, 0.65) - _disk(0.1, 0.65)
    assert _value(row["acceptance"]) == pytest.approx(expected, rel=0.0005)

    # An imprecise edge cannot reliably enclose all the new probes.
    bad = _point(request, [0.65], rows=128, chord_segments=12, quadrature_order=32, boundary_iterations=4)["samples"][1]
    assert bad["diagnostics"]["missed_nodes"] > 0
    assert bad["diagnostics"]["refinement_delta_sr"] is None
    assert bad["acceptance"]["reason"] == "PUPIL_GAP_UNRESOLVED"


def test_illumination_cap_and_forestop_are_distinct_limits():
    cap = _point(_request(), half_angle_deg=15)
    hood = _point(_request(), hood={"radius_mm": 1, "setback_mm": 1})
    assert _value(cap["axis_acceptance"]) == pytest.approx(math.pi * math.sin(math.radians(15))**2, abs=1e-6)
    assert _value(hood["axis_acceptance"]) == pytest.approx(_disk(1, 0, 4), abs=1e-6)
    assert cap["conditions"] != hood["conditions"]
    assert hood["conditions"]["hood_reference"] == "first_surface_vertex"


def test_dark_at_resolution_is_separate_from_a_known_zero_and_never_normalizes():
    doc = _point(_request(_stop(obstruction=1)), [0, 1.5], half_angle_deg=5, rows=256)
    axis, other = doc["samples"]
    assert axis["acceptance"]["reason"] == "DARK_AT_RESOLUTION"
    assert "value" not in axis["acceptance"]
    assert _value(other["acceptance"]) > 0
    assert other["relative_illumination"]["reason"] == "NO_AXIS_REFERENCE"
    black = _stop()
    black["interaction"]["transmittance"] = 0
    row = _point(_request(black))["samples"][0]
    assert _value(row["acceptance"]) == 0 < _value(row["geometric_acceptance"])
    assert row["relative_illumination"]["reason"] == "NO_AXIS_REFERENCE"


def _slab_angles(t):
    air, glass = math.sqrt(1 - t), math.sqrt(1 - t / 1.5**2)
    ts = 1 - ((air - 1.5 * glass) / (air + 1.5 * glass))**2
    tp = 1 - ((1.5 * air - glass) / (1.5 * air + glass))**2
    return air, glass, ts, tp


def test_unpolarized_fresnel_pair_and_beer_lambert_use_actual_oblique_paths():
    # Integrate directly in sin²(theta_air). The two surfaces share their s/p basis.
    top = math.sin(math.radians(40))**2

    def through(t, *, bulk=True, interfaces=True):
        _, glass, ts, tp = _slab_angles(t)
        return (math.exp(-0.25 / glass) if bulk else 1) * (0.5 * (ts**2 + tp**2) if interfaces else 1)

    row = _point(_slab(), half_angle_deg=40, quadrature_order=16)["samples"][0]
    for key, kwargs in [("acceptance", {}), ("bulk_acceptance", {"interfaces": False}),
                        ("interface_acceptance", {"bulk": False})]:
        assert _value(row[key]) == pytest.approx(math.pi * quad(lambda t: through(t, **kwargs), 0, top)[0], abs=1e-6)


def test_reverse_reads_forward_coating_incidence_and_normalizes_after_spectral_sum():
    values = [[1.0, 0.1], [0.3, 0.25]]
    zeros = [[0, 0], [0, 0]]
    coating = {"kind": "tabulated", "wavelength_nm": [500, 600], "aoi_deg": [0, 90],
               "transmittance_s": values, "transmittance_p": values, "reflectance_s": zeros, "reflectance_p": zeros}
    req = _slab(alpha=0, coating=coating)
    doc = _point(req, [0, 9.5], [(600, 3), (500, 1)], half_angle_deg=40, rows=256, quadrature_order=16)
    axis, other = doc["samples"]
    assert doc["conditions"]["spectrum"] == [{"wavelength_nm": 500, "weight": 0.25}, {"wavelength_nm": 600, "weight": 0.75}]
    for line, (a, b) in zip(axis["lines"], values, strict=True):
        def reference(t):
            air, _, ts, tp = _slab_angles(t)
            film = a + (b - a) * math.degrees(math.acos(air)) / 90
            return film * 0.5 * (ts + tp)
        expected = math.pi * quad(reference, 0, math.sin(math.radians(40))**2)[0]
        assert _value(line["acceptance"]) == pytest.approx(expected, abs=1e-6)

    def combine(row):
        return sum(line["weight"] * _value(line["acceptance"]) for line in row["lines"])

    ri = _value(other["relative_illumination"], "1")
    assert ri == pytest.approx(combine(other) / combine(axis))
    assert abs(ri - sum(l["weight"] * _value(l["relative_illumination"], "1") for l in other["lines"])) > 1e-4


def test_missing_response_or_wavelength_never_reweights_the_rest():
    unknown = _point(_slab(alpha=None), half_angle_deg=30)["samples"][0]
    assert unknown["acceptance"]["reason"] == "BULK_LOSS_NOT_ESTABLISHED"
    assert _value(unknown["interface_acceptance"]) > 0
    out = _point(_slab(coating={"kind": "constant", "max_aoi_deg": 10}), half_angle_deg=30)["samples"][0]
    assert out["acceptance"]["reason"] == "INTERFACE_OUT_OF_SCOPE"
    assert _value(out["geometric_acceptance"]) > 0
    mixed = _point(_slab(), spectrum=[(500, 1), (800, 1)], half_angle_deg=30)["samples"][0]
    assert mixed["acceptance"]["reason"] == "MATERIAL_OUT_OF_RANGE"
    assert _value(mixed["lines"][0]["acceptance"]) > 0
    assert mixed["lines"][1]["acceptance"]["status"] == "UNAVAILABLE"


@pytest.mark.parametrize("reference,band,covered", [
    ("INCIDENT_MEDIUM", [500, 600], True), ("AIR_EQUIVALENT", [500, 600], False),
    ("INCIDENT_MEDIUM", [500, 510], False),
])
def test_glass_exit_uses_the_published_angle_and_band_in_both_directions(reference, band, covered):
    # The glass angle reaches 19.47 degrees, corresponding to 30 degrees in air.
    request = _slab()
    request["project"]["components"][0]["surfaces"][1]["interaction"]["coating"] = {
        "kind": "constant", "declared_validity": {
            "record_id": "film", "aoi_reference": reference, "min_deg": 0, "max_deg": 21,
            "wavelength_bands_nm": [band],
        },
    }
    reverse = _point(request, half_angle_deg=30)
    forward = forward_annuli(request, "image", spectrum=[(550, 1)], annuli_mm=[(0, 30)],
                             half_angle_deg=30, samples_per_stratum=512)
    for doc in (reverse, forward):
        if covered:
            assert _value(doc["axis_acceptance"]) > 0
        else:
            assert doc["axis_acceptance"]["reason"] == "INTERFACE_OUT_OF_SCOPE"


def _band_run(source_nm, *, catalog=False, compound=False, single=False):
    from os_optics.local import run_optical_project
    from os_optics.results import load_run

    from declared_helpers import compound_model, cylinder, declared_component, flint, sequence, surface, with_models
    from local_helpers import WINDOW, catalog_document, element, plane, product_document, project, source, with_lossless_bulk

    light = source(position=(-5, 0, 0), wavelength_nm=source_nm)
    image = plane("image", (9, 0, 0))
    band = {"min_nm": "530", "max_nm": "530" if single else "570", "status": "SPECIFIED"}
    if catalog:
        data = with_lossless_bulk(catalog_document())
        product_document(WINDOW, data)["simulation_models"][0]["valid_band_nm"] = band
        doc = project([light, element("W", "window", WINDOW)], [image])
        return load_run(run_optical_project(doc, catalog=data), verify=True)

    faces = [surface(1, "0"), surface(2, "1")]
    plate = {"model_id": "plate", "model": sequence(faces, ["FLINT"], band=band)}
    # An unused prescription in the same Project must not constrain any line.
    unused = {"model_id": "unused", "model": sequence(faces, ["FLINT"], band=dict(band, min_nm="700", max_nm="800"))}
    models = [unused, plate]
    if compound:
        members = [("L1", "wide", (0, 0, 0), (1, 0, 0, 0)), ("L2", "plate", (0, 0, 2), (1, 0, 0, 0))]
        models += [{"model_id": "wide", "model": sequence(faces, ["FLINT"])},
                   compound_model("unit", members, cylinder("22", "0", "3"))]
    window = declared_component("W", "lens", "unit" if compound else "plate")
    doc = with_models(project([light, window], [image]), models, [flint()], design_intent="OPTICAL_SYSTEM")
    if single:
        doc["numerical_settings"] = {"design_point": {"single_wavelength_rel": 0.03}}
    return load_run(run_optical_project(doc, catalog=None), verify=True)


@pytest.mark.parametrize("source_nm", [550, 600])
@pytest.mark.parametrize("sampling", [
    {"radii_mm": [0, 0.5], "rows": 64, "chord_segments": 48},
    {"annuli_mm": [(0, 30), (0, 40)], "samples_per_stratum": 512},
])
def test_model_band_uses_the_requested_spectrum_in_both_directions(source_nm, sampling):
    saved = _band_run(source_nm)
    assert not saved.integrity_problems
    assert any(f["code"] == "MODEL_WAVELENGTH_OUTSIDE_BAND" for f in saved._scope_findings()) == (source_nm == 600)

    def measure(*spectrum):
        return saved.radiometry("image", {**sampling, "half_angle_deg": 20, "spectrum": spectrum, "relative_tolerance": 0.05})

    good = measure((550, 1))
    assert _value(good["axis_acceptance"]) > 0
    assert measure((600, 1))["axis_acceptance"]["reason"] == "MODEL_WAVELENGTH_OUTSIDE_BAND"
    mixed = measure((600, 3), (550, 1))
    assert mixed["axis_acceptance"] == mixed["samples"][0]["acceptance"]
    for sample, reference in zip(mixed["samples"], good["samples"], strict=True):
        valid, outside = sample["lines"]
        assert valid == {**reference["lines"][0], "weight": 0.25}
        assert outside["weight"] == 0.75 and outside["diagnostics"]["rays"] == 0
        for row in (outside, sample):
            for metric in ("geometric_acceptance", "bulk_acceptance", "interface_acceptance", "acceptance"):
                assert row[metric]["status"] == "UNAVAILABLE" and "value" not in row[metric]
                assert row[metric]["reason"] == "MODEL_WAVELENGTH_OUTSIDE_BAND"
                assert "W" in row[metric]["message"] and "600" in row[metric]["message"]
            assert row["relative_illumination"]["status"] == "UNAVAILABLE"
            assert not row["diagnostics"]["converged"] and row["diagnostics"]["refinement_delta_sr"] is None


@pytest.mark.parametrize("catalog,compound", [(True, False), (False, True)])
def test_saved_model_bands_include_catalog_and_compound_members(catalog, compound):
    saved = _band_run(550, catalog=catalog, compound=compound)
    query = {"radii_mm": [0], "spectrum": [(529, 1), (530, 1), (570, 1), (571, 1)], "half_angle_deg": 20}
    lines = saved.radiometry("image", query)["samples"][0]["lines"]
    assert all(_value(line["acceptance"]) > 0 for line in lines[1:3])
    for line in (lines[0], lines[-1]):
        assert line["acceptance"]["reason"] == "MODEL_WAVELENGTH_OUTSIDE_BAND"
        if compound:
            assert "L2" in line["acceptance"]["message"]

    # Older manifests recorded model identities. The declared members are still in project.json.
    (element,) = saved.manifest["element_models"]
    for body in element.get("members", [element]):
        body.pop("valid_band_nm", None)
    old = saved.radiometry("image", query)
    if catalog:
        assert old["axis_acceptance"]["reason"] == "MODEL_BAND_NOT_RECORDED"
    else:
        assert old["samples"][0]["lines"] == lines


def test_old_catalog_run_recovers_its_band_from_the_matching_validity_check():
    saved = _band_run(600, catalog=True)
    saved.manifest["element_models"][0].pop("valid_band_nm")
    doc = saved.radiometry("image", {"radii_mm": [0], "half_angle_deg": 20, "spectrum": [(550, 1), (600, 1)]})
    good, bad = doc["samples"][0]["lines"]
    assert _value(good["acceptance"]) > 0
    assert bad["acceptance"]["reason"] == "MODEL_WAVELENGTH_OUTSIDE_BAND"


def test_single_design_wavelength_keeps_the_runs_matching_tolerance():
    saved = _band_run(530, single=True)
    assert saved.numerical.design_point_wavelength_rel == 0.03
    query = {"radii_mm": [0], "half_angle_deg": 20, "spectrum": [(545.9, 1), (546, 1)]}
    lines = saved.radiometry("image", query)["samples"][0]["lines"]
    assert _value(lines[0]["acceptance"]) > 0
    assert lines[1]["acceptance"]["reason"] == "MODEL_WAVELENGTH_OUTSIDE_BAND"


def test_accuracy_limits_are_reported_separately():
    row = _point(_request(), [1], rows=8, relative_tolerance=1e-9)["samples"][1]
    assert row["acceptance"]["reason"] == "INTEGRAL_NOT_CONVERGED"
    assert row["diagnostics"]["refinement_delta_sr"] > 0
    surface = dict(_stop(), geometry="sag", curvature_per_mm=0.2, aspheric_coefficients=[0.001],
                   u_axis=[1, 0, 0], interaction={"kind": "refract"})
    request = _request(surface)
    request["configuration"] = {"numerical": {"sag_max_iterations": 1}}
    row = _point(request)["samples"][0]
    assert row["acceptance"]["reason"] == "SAG_INTERSECTION_NOT_CONVERGED"
    assert row["diagnostics"]["failed_intersections"] > 0


def test_forward_annuli_match_independent_area_integral_and_conserve_proposed_flux():
    # At 60 degrees the cone fills both local annuli. The last disc collects every proposed ray.
    bins = [(0, 0.75), (1.0, 1.75), (0, 10.0)]
    doc = forward_annuli(_request(), "image", spectrum=[(550, 1)], annuli_mm=bins, half_angle_deg=60,
                         samples_per_stratum=32768, angular_breaks_deg=[15, 40], seed=89)
    assert doc["method"] == "forward_annuli"
    for (a, b), row in zip(bins[:2], doc["samples"][:2], strict=True):
        expected = quad(lambda h: 2 * h * _disk(2, h), a, b)[0] / (b**2 - a**2)
        assert _value(row["acceptance"]) == pytest.approx(expected, rel=0.02)
    full = doc["samples"][-1]
    assert _value(full["acceptance"]) * full["area_mm2"] == pytest.approx(math.pi**2 * 4 * 0.75)
    assert "radius_mm" not in full


@pytest.mark.parametrize("bad", [
    {"radii": [1, 1]}, {"radii": [-1]}, {"spectrum": [(550, 1), (550, 2)]}, {"spectrum": [(550, -1)]},
    {"half_angle_deg": 95}, {"half_angle_deg": 1e-12}, {"hood": {"radius_mm": 1}}, {"rows": True},
    {"hood": {"radius_mm": 1e300, "setback_mm": 0}},
])
def test_invalid_sampling_is_refused(bad):
    with pytest.raises(RadiometryError):
        _point(_request(), **bad)


def test_unsupported_routes_and_forward_proposals_are_refused():
    off_axis = _stop()
    off_axis["aperture"]["center_offset_mm"] = [0.1, 0.0]
    with pytest.raises(RadiometryError, match="coaxial"):
        _point(_request(off_axis))
    mount = dict(_stop(), mount_outline={"shape": "circle", "radius_mm": 3, "center_offset_mm": [0.1, 0]})
    with pytest.raises(RadiometryError, match="coaxial"):
        _point(_request(mount))
    for kwargs in [{"annuli_mm": [(1, 2)]}, {"angular_breaks_deg": [20, 15]}, {"samples_per_stratum": 100},
                   {"angular_breaks_deg": [120], "half_angle_deg": 80}, {"annuli_mm": [(0, 1e300)]},
                   {"annuli_mm": [(0, 1e-220)]}, {"pilot_samples_per_stratum": 24}]:
        with pytest.raises(RadiometryError):
            forward_annuli(_request(), "image", spectrum=[(550, 1)], **({"annuli_mm": [(0, 1)]} | kwargs))


def test_pilot_has_no_flux_weight_and_keeps_the_full_domain():
    # The small annulus occupies only a portion of the phase space.
    doc = forward_annuli(_request(), "image", spectrum=[(550, 1)], annuli_mm=[(0, 0.75), (1, 1.4)],
                         half_angle_deg=60, samples_per_stratum=32768, pilot_samples_per_stratum=2048, seed=24)
    assert doc["sampling"]["pilot_samples_per_stratum"] == 2048
    for row in doc["samples"]:
        a, b = row["inner_radius_mm"], row["outer_radius_mm"]
        expected = quad(lambda h: 2 * h * _disk(2, h), a, b)[0] / (b**2 - a**2)
        assert _value(row["acceptance"]) == pytest.approx(expected, rel=0.03)
        assert row["diagnostics"]["rays"] == 32768 + 16384


def test_query_cli_and_json_api_use_the_same_request_and_keep_the_run_intact(tmp_path, capsys):
    from os_optics.cli import main
    from os_optics.local import json_api
    from os_optics.results import ResultsError, load_run

    from declared_helpers import declared_component, stop_model, with_models
    from local_helpers import plane, project, run, source

    folder = tmp_path / "run"
    light = source(position=(-5, 0, 0), wavelength_nm=550)
    aperture = declared_component("stop", "aperture", "stop")
    doc = project([light, aperture], [plane("image", (3, 0, 0))])
    run(with_models(doc, [stop_model(opening_radius_mm="2", edge_radius_mm="3")]), output_dir=folder)
    files = {f.name: f.read_bytes() for f in folder.iterdir() if f.is_file()}
    query = {"radii_mm": [0, 1, 2], "spectrum": [[550, 1]], "half_angle_deg": 60,
             "hood": {"radius_mm": 3, "setback_mm": 1}}
    request, out = tmp_path / "request.json", tmp_path / "report.json"
    request.write_text(json.dumps(query), encoding="utf-8")
    args = ["results", "radiometry", str(folder), "--monitor", "image", "--request", str(request)]
    assert main([*args, "--out", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["unavailable"] == 0
    saved = json.loads(out.read_text(encoding="utf-8"))
    loaded = load_run(folder)
    assert saved == loaded.radiometry("image", query)
    changed = {**loaded.request, "configuration": {"numerical": {"sag_max_iterations": 1}}}
    with pytest.raises(ResultsError) as exc:
        replace(loaded, request=changed).radiometry("image", query)
    assert exc.value.code == "RUN_INPUT_MISMATCH"
    assert main([*args, "--out", str(folder / "extra.json")]) == 64
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "USAGE"
    assert saved["request_hash"] == saved["run"]["input_hash"]
    assert _value(saved["axis_acceptance"]) == pytest.approx(_disk(2, 0), abs=1e-6)
    reply = json_api.run_results(files, {"kind": "radiometry", "monitor": "image", "request": query})
    assert reply["ok"] and reply["result"] == saved
    request.write_text(json.dumps({**query, "relative_tolerance": 1e-10}), encoding="utf-8")
    assert main(args) == 2
    assert json.loads(capsys.readouterr().out)["samples"][1]["acceptance"]["status"] == "UNAVAILABLE"
    request.write_text(json.dumps({**query, "typo": 12}), encoding="utf-8")
    assert main(args) == 1
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "RADIOMETRY_INVALID"
    annular = {"annuli_mm": [[0, 0.75]], "half_angle_deg": 60, "spectrum": [[550, 1]], "samples_per_stratum": 32768}
    request.write_text(json.dumps(annular), encoding="utf-8")
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["method"] == "forward_annuli"
    assert {f.name: f.read_bytes() for f in folder.iterdir() if f.is_file()} == files


@pytest.mark.parametrize("order", [4, 8, 16])
def test_uncovered_outer_band_is_found_even_when_all_gauss_nodes_are_in_range(order):
    req = _slab(alpha=0, coating={"kind": "constant", "max_aoi_deg": 29.5})
    row = _point(req, half_angle_deg=30, quadrature_order=order)["samples"][0]
    assert _value(row["geometric_acceptance"]) == pytest.approx(math.pi / 4, abs=1e-6)
    assert _value(row["bulk_acceptance"]) == pytest.approx(math.pi / 4, abs=1e-6)
    assert row["acceptance"]["reason"] == "INTERFACE_OUT_OF_SCOPE"
    assert row["diagnostics"]["unknown_interfaces"] > 0


def test_forward_pilot_checks_response_without_contributing_flux():
    film = {"kind": "constant", "max_aoi_deg": 29.995}
    request = _request(dict(_stop(10), interaction={"kind": "refract", "coating": film}))
    row = forward_annuli(request, "image", spectrum=[(550, 1)], annuli_mm=[(0, 30)], half_angle_deg=30,
                         samples_per_stratum=32, pilot_samples_per_stratum=4096)["samples"][0]
    assert row["acceptance"]["reason"] == "INTERFACE_OUT_OF_SCOPE"
    assert row["diagnostics"]["rays"] == 48
    assert _value(row["geometric_acceptance"]) == pytest.approx(math.pi * 100 * 0.25 / 900)


def test_an_r2_term_equals_the_curvature_it_stands_for():
    def lens(share):
        request = _slab()
        for face, curvature in zip(request["project"]["components"][0]["surfaces"], (0.06, -0.04), strict=True):
            a2 = (1.0 - share) * curvature / 2
            face.update(geometry="sag", u_axis=[1, 0, 0], curvature_per_mm=share * curvature, conic=-1.0, aperture={"shape": "circle", "radius_mm": 2})
            if a2:
                face["sag_shape"] = {"kind": "XY_POLYNOMIAL", "normalization_radius_mm": 2.0, "terms": [
                    {"x_power": 2, "y_power": 0, "value_mm": 4 * a2}, {"x_power": 0, "y_power": 2, "value_mm": 4 * a2}]}
        return request
    plain, moved = (_point(lens(share), [0, 1]) for share in (1.0, -0.5))
    for a, b in zip(plain["samples"], moved["samples"], strict=True):
        assert _value(b["acceptance"]) == pytest.approx(_value(a["acceptance"]), rel=1e-9)
        assert _value(b["relative_illumination"], "1") == pytest.approx(_value(a["relative_illumination"], "1"), rel=1e-9)
    skewed = lens(0.0)
    skewed["project"]["components"][0]["surfaces"][0]["sag_shape"]["terms"][0]["value_mm"] *= 1.01
    with pytest.raises(RadiometryError, match="coaxial circular refractors"):
        _point(skewed)


@pytest.mark.parametrize("geometry", ["sag", "sphere"])
def test_curved_entrance_uses_incident_projected_area(geometry):
    # Equal media on both sides. From these image points, the whole cap is visible up to
    # its rim at z = 2/3 mm. Its projected solid angle is that of a disc in the rim plane.
    face = {"surface_id": "cap", "geometry": geometry, "interaction": {"kind": "refract"}}
    if geometry == "sag":
        face.update(origin_mm=[0, 0, 0], normal=[0, 0, 1], curvature_per_mm=0.3, u_axis=[1, 0, 0],
                    aperture={"shape": "circle", "radius_mm": 2})
    else:
        face.update(center_mm=[0, 0, 10/3], radius_mm=10/3, cap_axis=[0, 0, -1], aperture_radius_mm=2)
    request = _request(face)
    rev = _point(request, half_angle_deg=55)
    assert _value(rev["axis_acceptance"]) == pytest.approx(_disk(2, 0, 7/3), abs=1e-6)
    doc = forward_annuli(request, "image", spectrum=[(550, 1)], annuli_mm=[(0, 1)], half_angle_deg=55,
                         samples_per_stratum=32768, seed=24)
    expected = quad(lambda r: 2 * r * _disk(2, r, 7/3), 0, 1)[0]
    assert _value(doc["axis_acceptance"]) == pytest.approx(expected, rel=0.025)


def test_radiometry_per_call_work_limits():
    request = _request()
    with pytest.raises(RadiometryError):
        _point(request, quadrature_order=65)
    measured = _point(request, quadrature_order=65, work_limits={"quadrature_order": 65})
    assert measured["sampling"]["quadrature_order"] == measured["sampling"]["work_limits"]["quadrature_order"] == 65
    forward = dict(annuli_mm=[(0, 1)], spectrum=[(550, 1)], samples_per_stratum=64, pilot_samples_per_stratum=8192)
    with pytest.raises(RadiometryError):
        forward_annuli(request, "image", **forward)
    doc = forward_annuli(request, "image", **forward, work_limits={"pilot_samples_per_stratum": 8192})
    assert doc["sampling"]["pilot_samples_per_stratum"] == 8192
    with pytest.raises(RadiometryError):
        forward_annuli(request, "image", **{**forward, "samples_per_stratum": 2**31}, work_limits={"samples_per_stratum": 2**31})
