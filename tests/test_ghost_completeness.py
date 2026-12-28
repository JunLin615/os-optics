"""What the ghost analysis's bound on the light not listed covers (``os_optics.results.ghosts``, ``results.ghost_trace``).

References computed here, independently of the Engine:

* bulk scattering: a plate of thickness ``L`` with absorption ``alpha`` and scattering ``mu_s`` scatters, on the primary's single
  pass, ``P (1 - R) (1 - exp(-(alpha + mu_s) L)) mu_s / (alpha + mu_s)`` (``R`` the bare Fresnel reflectance at normal incidence);
* the beam-averaged reflectance of a tilted plate: a paraxial Gaussian beam's plane-wave spectrum, ``exp(-2 theta^2 / theta_0^2)``
  with ``theta_0 = lambda / (pi w_0)``, integrated on a grid; each plane wave meets the plate at its own angle of incidence and
  carries its own s and p shares of the source's linear polarization (the field projected across its direction);
* the geometric pupil-sample basis: behind a stop at 1 w (the Gaussian state no longer valid) and a stop at 0.5 w the power is
  ``P (1 - exp(-0.5))``, times ``T^2`` through a plate at normal incidence and ``T^2 R^2`` for its two-bounce ghost.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from os_optics import ValidationRequest
from os_optics import builders as B
from os_optics.contracts import JonesVector, ProjectSnapshot
from os_optics.contracts.materials import ConstantIndexLaw, ConstantIndexMaterial, UniaxialMaterial
from os_optics.contracts.optics import SurfaceScatter
from os_optics.errors.status import QuantityState
from os_optics.local import run_optical_project
from os_optics.results import GhostError, load_run
from os_optics.results.ghost_trace import SINK_REASONS
from os_optics.results.model import RunResults
from os_optics.optics.rays.tracer import UNKNOWN_FATE_SINKS
from os_optics.validation import validate

from test_gradient_index import grin_project

WL = 633.0
N_GLASS = 1.5
LINE_W = 1e-3


def _glass(**fields) -> ConstantIndexMaterial:
    # The reference models isolate scattering/reflectance: alpha=0 is an explicit test-only assumption.
    return ConstantIndexMaterial(material_id="g", valid_wavelength_nm=(400.0, 900.0), refractive_index=N_GLASS,
                                 absorption_coefficient_per_mm=fields.pop("absorption_coefficient_per_mm", 0.0), **fields)


def _results(components, materials, *, plane_x: float = 60.0) -> RunResults:
    image = B.observation_plane("image", position=(plane_x, 0.0, 0.0), normal=(1.0, 0.0, 0.0), radius_mm=50.0)
    request = ValidationRequest(project=ProjectSnapshot(name="ghosts", components=tuple(components), observations=(image,),
                                                        materials=tuple(materials)))
    return RunResults(result=validate(request), request=request.model_dump(mode="json"))


def _laser(**kwargs):
    defaults = {"wavelength_nm": WL, "power_W": LINE_W, "waist_radius_mm": 0.5, "position": (-20.0, 0.0, 0.0), "direction": (1.0, 0.0, 0.0)}
    return B.laser("L", **{**defaults, **kwargs})


def _line(doc) -> str:
    (key,) = [k for k in doc.arrays if k.endswith("ghosts")]
    return key[:-len("ghosts")]


def _bound(doc) -> tuple[float, str]:
    q = doc.quantity(_line(doc) + "unlisted_power_upper_relative_to_line")
    assert q.state is QuantityState.BOUNDED
    return float(q.interval.upper), q.interval.kind.value


def test_every_sink_of_unknown_fate_enters_the_bound_with_its_own_reason():
    # Unstated bulk loss is of unknown fate and uses the ghost tracer's OUT_OF_MODEL fallback, not SCATTERED. A sample's emission
    # beyond its traced emission (SOURCE_NOT_DERIVED) is booked after the trace, never by a tracer: a ghost trace does not meet it
    # (test_a_ghost_trace_does_not_meet_a_sample_s_underived_emission); were it met, the fallback would enter it as OUT_OF_MODEL.
    assert set(UNKNOWN_FATE_SINKS) - {"BULK_LOSS_UNKNOWN", "SOURCE_NOT_DERIVED"} <= set(SINK_REASONS)
    for sink in ("BULK_LOSS_UNKNOWN", "SOURCE_NOT_DERIVED"):
        assert sink in UNKNOWN_FATE_SINKS and SINK_REASONS.get(sink, "OUT_OF_MODEL") == "OUT_OF_MODEL"
    assert SINK_REASONS["BULK_SCATTER"] == SINK_REASONS["SURFACE_SCATTER"] == "SCATTERED"


def sample_behind_a_plate_run() -> RunResults:
    """A 633 nm Gaussian source SRC, a 5 mm homogeneous plate and, behind it, a fluorescence sample S excited at ``sample_plane``
    (its sampled 680 nm rays are among the run's paths)."""

    from local_helpers import ALONG_X, plane
    from test_gradient_index import material

    document = grin_project(length=5.0, planes=[plane("sample_plane", (19.0, 0.0, 0.0), radius_mm=5.0)])
    glass = material()
    del glass["gradient"]  # (a homogeneous plate)
    document["model_materials"] = [glass]
    document["components"].append({
        "instance_id": "S", "optical_role": "source", "custom_part": {"custom_part_key": "cuvette", "description": "Dye cuvette."},
        "nominal_pose": {"position_mm": [20.0, 0.0, 0.0], "quaternion_wxyz": list(ALONG_X)},
        "source_model": {"model_kind": "FLUORESCENCE", "excitation": {"observation_id": "sample_plane", "wavelength_nm": 633.0},
                         "absorbance": 0.01, "quantum_yield": 0.9, "emission_lines": [{"wavelength_nm": 680.0, "photon_fraction": 1.0}],
                         "emitting_surface": {"shape": "DISC", "diameter_mm": 0.02}, "angular_law": "ISOTROPIC",
                         "sampling": {"sample_count": 256, "seed": 1}}})
    run = run_optical_project(document, catalog=None)
    assert sum(line.sinks.get("SOURCE_NOT_DERIVED", 0.0) for line in run.result.power_budget.lines if line.source_id == "S") > 0.0
    return load_run(run)


@pytest.fixture(scope="module")
def sample_behind_a_plate() -> RunResults:
    return sample_behind_a_plate_run()


def test_a_ghost_trace_does_not_meet_a_sample_s_underived_emission(sample_behind_a_plate):
    """A glass plate before a fluorescence sample: the reflections between its faces may excite the sample too, so the run books
    what the sample may emit beyond its traced emission as SOURCE_NOT_DERIVED (``validation.sampled_light.book_underived_emission``,
    after the trace). The ghost analysis traces the run's beam sources again with no emitter: none of its flows is SOURCE_NOT_DERIVED,
    even with the sample asked for."""

    from os_optics.results.ghosts import _trace, parse_request

    results = sample_behind_a_plate
    for scale in (1, 2):
        traced = _trace(results.request, {"SRC", "S"}, parse_request(None), scale, results.patterns)
        assert traced.out.power_flows and all(flow.kind != "SOURCE_NOT_DERIVED" for flow in traced.out.power_flows)


def test_emitter_only_run_has_no_default_ghost_fields(tmp_path, capsys):
    import json

    from local_helpers import PCX_F50, element, project
    from test_extended_source_radiometry import detector, emitter, run

    from os_optics.cli import main

    document = project([emitter(rays=256), element("L", "lens", PCX_F50, (50.0, 0.0, 0.0))], [detector("D", 100.0, 5.0)])
    results = load_run(run(document, output_dir=str(tmp_path / "run")))
    assert results.result.observations[0].sampled_light[0].power_W > 0
    with pytest.raises(GhostError, match="beam source") as exc:
        results.ghosts("D")
    assert exc.value.code == "GHOSTS_INVALID"
    assert main(["results", "ghosts", str(tmp_path / "run"), "--monitor", "D"]) == 1
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "GHOSTS_INVALID"

    asked = results.ghosts("D", {"fields": ["EM"]})
    assert asked.quantity("EM.field").reason == "FIELD_NOT_A_BEAM_SOURCE"
    assert not asked.completeness.proven and asked.completeness.unenumerated_power_upper_W is None


def test_beam_in_free_space_has_a_proven_bound_for_the_gaussian_tail():
    doc = _results([_laser()], []).ghosts("image")
    assert doc.completeness.enumerated == 0
    assert doc.completeness.proven
    assert doc.completeness.unenumerated_power_upper_W == pytest.approx(2 * math.exp(-2 * 4**2) * LINE_W, abs=0, rel=1e-8)


def test_empty_wavelength_selection_does_not_prove_a_zero_power_bound(sample_behind_a_plate):
    doc = sample_behind_a_plate.ghosts("sample_plane", {"wavelengths_nm": [680.0]})
    assert not doc.completeness.proven and doc.completeness.unenumerated_power_upper_W is None
    assert "No beam source line" in doc.completeness.statement


def test_a_sample_s_emission_is_not_a_ghost_field(sample_behind_a_plate):
    """The sample's sampled rays are among the run's paths (``S#0.0``, ... at 680 nm), but the ghost trace follows the beam sources
    alone. Asked for, the sample is a field that is not a beam source; by default it is not among the fields."""

    from os_optics.results.ghosts import _beam_sources

    results = sample_behind_a_plate
    assert any(path.source_id == "S" for path in results.result.paths)
    assert set(_beam_sources(results)) == {"SRC"}
    # before: COMPLETED and proven with no quantity at all, the sample counted as traced while none of its light was
    asked = results.ghosts("sample_plane", {"fields": ["S"]})
    assert [(q.quantity_id, q.state, q.reason) for q in asked.quantities] == [("S.field", QuantityState.NOT_APPLICABLE, "FIELD_NOT_A_BEAM_SOURCE")]
    assert asked.completeness.enumerated == 0
    assert not asked.completeness.proven and asked.completeness.unenumerated_power_upper_W is None
    default = results.ghosts("sample_plane")
    assert default.completeness == results.ghosts("sample_plane", {"fields": ["SRC"]}).completeness
    assert default.completeness.unenumerated_power_upper_W is not None
    assert "excludes extended emitters" in default.completeness.statement
    assert default.quantities and {q.scope.source_id for q in default.quantities} == {"SRC"}


def test_a_beam_source_is_named_by_its_source_id_not_its_instance_id(sample_behind_a_plate):
    """The ghost trace follows the lowered scene's sources by ``source.source_id`` (``_trace``; ``scene.lower._lower_source``),
    which may differ from the component's instance id (``builders.laser(..., source_id=...)``): the component SRC whose source
    is ``beam`` is the field ``beam``, traced as SRC's is when the two ids agree, and the sample S is still no beam source."""

    import copy

    from os_optics.results.ghosts import _beam_sources

    base = copy.deepcopy(sample_behind_a_plate.request)
    (component,) = [c for c in base["project"]["components"] if c["instance_id"] == "SRC"]
    component["source"]["source_id"] = "beam"
    request = ValidationRequest.model_validate(base)
    renamed = RunResults(result=validate(request), request=request.model_dump(mode="json"))
    assert {path.source_id for path in renamed.result.paths} == {"beam", "S"}
    assert set(_beam_sources(renamed)) == {"beam"}
    same = sample_behind_a_plate.ghosts("sample_plane")
    expected = [(q.quantity_id.replace("SRC#", "beam#"), q.state, q.value) for q in same.quantities]
    assert any(state is QuantityState.KNOWN for _, state, _ in expected)
    for fields in (None, ["beam"]):
        # before: keyed on the instance id, the default traced no line at all and ``beam`` was a field that is not a beam source
        doc = renamed.ghosts("sample_plane", {"fields": fields})
        assert [(q.quantity_id, q.state, q.value) for q in doc.quantities] == expected
        assert doc.completeness.enumerated == same.completeness.enumerated > 0
    (refused,) = renamed.ghosts("sample_plane", {"fields": ["SRC"]}).quantities
    assert (refused.quantity_id, refused.state, refused.reason) == ("SRC.field", QuantityState.NOT_APPLICABLE, "FIELD_NOT_A_BEAM_SOURCE")

# ------------------------------------------------------------------------------------------------- scattered light


def test_bulk_scattered_light_enters_the_bound_and_is_named_as_not_followed():
    alpha, mu_s, length = 0.01, 0.5, 5.0
    plate = B.window("W", thickness_mm=length, clear_radius_mm=9.0, material="g", position=(10.0, 0.0, 0.0))
    results = _results([_laser(), plate], [_glass(absorption_coefficient_per_mm=alpha, scattering_coefficient_per_mm=mu_s, anisotropy_g=0.8)])
    doc = results.ghosts("image")
    r = ((N_GLASS - 1.0) / (N_GLASS + 1.0)) ** 2
    scattered = LINE_W * (1.0 - r) * (1.0 - math.exp(-(alpha + mu_s) * length)) * mu_s / (alpha + mu_s)
    ledger = results.result.power_budget.lines[0].sinks["BULK_SCATTER"]
    assert ledger == pytest.approx(scattered, rel=1e-3)  # (the primary's pass, plus its weak internal reflections)
    # before: the scattered 87 % of the line never reached the bound, which read 2.9e-8 of the line, COMPLETED and proven
    bound, kind = _bound(doc)
    assert kind == "PROVEN" and bound * LINE_W >= scattered
    assert doc.completeness.unenumerated_power_upper_W >= scattered
    assert any(item.reason == "SCATTERED" for item in doc.completeness.not_followed)
    assert not any(item.reason == "OUT_OF_MODEL" for item in doc.completeness.not_followed)
    # the enumeration ran to its end: the scattered light is in not_followed and in the bound, not in the execution record
    assert doc.execution.outcome.value == "COMPLETED" and doc.execution.complete and doc.execution.reason == ""


def test_surface_scatter_is_named_as_scattered_light_not_as_light_outside_the_model():
    plate = B.window("W", thickness_mm=5.0, clear_radius_mm=9.0, material="g", position=(10.0, 0.0, 0.0))
    front = plate.surfaces[0]
    rough = front.model_copy(update={"interaction": front.interaction.model_copy(update={"scatter": SurfaceScatter(fraction=0.05, side="transmit", sample_count=64)})})
    plate = plate.model_copy(update={"surfaces": (rough, plate.surfaces[1])})
    doc = _results([_laser(), plate], [_glass()]).ghosts("image")
    reasons = {item.reason for item in doc.completeness.not_followed}
    assert "SCATTERED" in reasons and "OUT_OF_MODEL" not in reasons
    assert doc.execution.outcome.value == "COMPLETED" and doc.execution.complete
    scattered = sum(item.power_upper_W for item in doc.completeness.not_followed if item.reason == "SCATTERED")
    assert scattered >= 0.05 * LINE_W  # (the front face scatters 5 % of the light that meets it)


# ------------------------------------------------------------------------------------------------- the budget


def test_a_source_line_the_budget_does_not_launch_enters_the_bound_whole():
    other = B.laser("M", wavelength_nm=WL, power_W=0.5 * LINE_W, waist_radius_mm=0.5, position=(-20.0, 3.0, 0.0), direction=(1.0, 0.0, 0.0))
    plate = B.window("W", thickness_mm=5.0, clear_radius_mm=9.0, material="g", position=(10.0, 0.0, 0.0))
    doc = _results([_laser(), other, plate], [_glass()]).ghosts("image", {"max_paths": 1})
    assert doc.execution.outcome.value == "PARTIAL" and doc.execution.termination.value == "BUDGET_EXHAUSTED"
    # before: the line not launched had no piece at all, and its bound read 0 (PROVEN)
    q = doc.quantity("M#0.unlisted_power_upper_relative_to_line")
    assert q.interval.kind.value == "PROVEN" and q.interval.upper == pytest.approx(1.0, rel=1e-9)
    assert any(item.item_id == "M:PATH_BUDGET" for item in doc.completeness.not_followed)


# ------------------------------------------------------------------------------------------------- the reflectance over the beam


def _beam_average(theta0: float, aoi: float, polarization: str) -> tuple[float, float, float, float]:
    """(front reflectance, rear reflection T R) at the chief ray and averaged over the beam's plane-wave spectrum (module
    docstring) of a plate of index ``N_GLASS`` tilted by ``aoi`` about z, met along +x."""
    normal = np.array([-math.cos(aoi), -math.sin(aoi), 0.0])
    d, across_y, across_z = np.eye(3)
    grid = np.linspace(-6.0 * theta0, 6.0 * theta0, 801)
    tx, ty = np.meshgrid(grid, grid)
    weight = np.exp(-2.0 * (tx * tx + ty * ty) / (theta0 * theta0))
    k = d[None, None, :] + tx[..., None] * across_y[None, None, :] + ty[..., None] * across_z[None, None, :]
    k = k / np.linalg.norm(k, axis=-1)[..., None]
    ci = np.abs(k @ normal)
    st = np.sqrt(1.0 - ci * ci) / N_GLASS
    ct = np.sqrt(1.0 - st * st)
    rs1, rp1 = ((ci - N_GLASS * ct) / (ci + N_GLASS * ct)) ** 2, ((N_GLASS * ci - ct) / (N_GLASS * ci + ct)) ** 2
    rs2, rp2 = ((N_GLASS * ct - ci) / (N_GLASS * ct + ci)) ** 2, ((ct - N_GLASS * ci) / (ct + N_GLASS * ci)) ** 2
    field = across_y if polarization == "p" else across_z
    e = field[None, None, :] - (k @ field)[..., None] * k
    e = e / np.linalg.norm(e, axis=-1)[..., None]
    s = np.cross(k, normal)
    s = s / np.linalg.norm(s, axis=-1)[..., None]
    a = np.sum(e * s, axis=-1) ** 2
    front = a * rs1 + (1.0 - a) * rp1
    rear = a * (1.0 - rs1) * rs2 + (1.0 - a) * (1.0 - rp1) * rp2
    c = grid.size // 2
    total = float(weight.sum())
    return float(front[c, c]), float((weight * front).sum()) / total, float(rear[c, c]), float((weight * rear).sum()) / total


@pytest.mark.parametrize("angle_deg, polarization", ((0.0, "p"), (90.0, "s")))
def test_the_bound_covers_the_beam_averaged_reflectance_above_the_chief_rays(angle_deg, polarization):
    """A 45 deg plate met by a beam of far-field half angle 0.2 rad: Fresnel reflectance is convex in the angle, so the beam's mean
    reflectance exceeds its chief ray's (p: by 11 %, s: by 3 %). The chief ray's value is what the trace lists; the bound on the
    light not listed must cover the mean."""
    waist = 0.001
    theta0 = WL * 1e-6 / (math.pi * waist)
    c = math.sqrt(0.5)
    plate = B.window("W", thickness_mm=2.0, clear_radius_mm=10.0, material="g", position=(5.0, 0.0, 0.0), axis=(c, c, 0.0))
    results = _results([_laser(waist_radius_mm=waist, position=(0.0, 0.0, 0.0), polarization=JonesVector.linear(angle_deg)), plate], [_glass()],
                       plane_x=30.0)
    chief_front, mean_front, chief_rear, mean_rear = _beam_average(theta0, math.radians(45.0), polarization)
    assert mean_rear > chief_rear * 1.02  # (the effect the bound must cover)
    listed = results.ghosts("image", {"max_bounce_order": 1, "max_listed": 2})
    line = _line(listed)
    rows = {tuple(row["bounce_surfaces"]): row["path_id"] for row in listed.arrays[line + "ghosts"]}
    front_q = listed.quantity(f"{line}{rows[('W/front',)]}.reflected_power_relative_to_line")
    rear_q = listed.quantity(f"{line}{rows[('W/back',)]}.reflected_power_relative_to_line")
    assert front_q.value == pytest.approx(chief_front, rel=1e-6) and rear_q.value == pytest.approx(chief_rear, rel=1e-6)
    # the rear reflection not listed: its bound covers the beam's mean (the chief ray's value, the bound before, did not)
    doc = results.ghosts("image", {"max_bounce_order": 1, "max_listed": 1})
    (item,) = [i for i in doc.completeness.not_followed if i.reason == "NOT_LISTED"]
    assert item.item_id == f"{rows[('W/back',)]}:NOT_LISTED"
    assert chief_rear * LINE_W < mean_rear * LINE_W <= item.power_upper_W
    assert doc.completeness.proven and _bound(doc)[1] == "PROVEN"


def test_a_collimated_beam_at_normal_incidence_keeps_the_bound_at_the_chief_rays_value():
    plate = B.window("W", thickness_mm=5.0, clear_radius_mm=9.0, material="g", position=(10.0, 0.0, 0.0))
    doc = _results([_laser(waist_radius_mm=1.0), plate], [_glass()]).ghosts("image")
    r = ((N_GLASS - 1.0) / (N_GLASS + 1.0)) ** 2
    bound, kind = _bound(doc)
    # the two-bounce ghost's reflection at the rear face born beyond the bounce order: T R^3, the reflectances within 1e-5
    assert kind == "PROVEN" and (1.0 - r) * r ** 3 <= bound <= (1.0 - r) * r ** 3 * (1.0 + 1e-5)


# ------------------------------------------------------------------------------------------------- the geometric pupil-sample basis


def test_powers_on_the_geometric_basis_state_their_sampling_resolution():
    laser = _laser(waist_radius_mm=1.0)
    stops = (B.aperture_stop("S1", position=(-10.0, 0.0, 0.0), axis=(1.0, 0.0, 0.0), radius_mm=1.0),
             B.aperture_stop("S2", position=(-5.0, 0.0, 0.0), axis=(1.0, 0.0, 0.0), radius_mm=0.5))
    plate = B.window("W", thickness_mm=5.0, clear_radius_mm=9.0, material="g", position=(10.0, 0.0, 0.0))
    doc = _results([laser, *stops, plate], [_glass()]).ghosts("image")
    r = ((N_GLASS - 1.0) / (N_GLASS + 1.0)) ** 2
    t = 1.0 - r
    passed = 1.0 - math.exp(-0.5)
    line = _line(doc)
    primary = doc.quantity(line + "primary_power_relative_to_line")
    resolution = primary.convergence.resolution
    assert resolution is not None and resolution > 0.0 and "sampling resolution" in primary.message
    assert abs(primary.value - passed * t * t) <= resolution
    (ghost,) = [row for row in doc.arrays[line + "ghosts"] if row["bounce_surfaces"] == ["W/back", "W/front"]]
    power = doc.quantity(f"{line}{ghost['path_id']}.power_relative_to_line")
    assert abs(power.value - passed * t * t * r * r) <= power.convergence.resolution
    relative = doc.quantity(f"{line}{ghost['path_id']}.relative_power")
    assert relative.value == pytest.approx(r * r, rel=1e-9) and relative.convergence.resolution > 0.0
    # (the ghost and the primary share the same sampled share: their ratio is the Fresnel one; its resolution says how far apart
    # the two sampled powers may be)
    # behind the stops no Gaussian beam is valid: the bound follows the light in its cells, those that may pass the second stop
    # counted whole
    bound, kind = _bound(doc)
    assert kind == "PROVEN" and doc.completeness.proven and passed * t * r ** 3 <= bound <= 1.5 * passed * t * r ** 3


# ------------------------------------------------------------------------------------------------- converging light, annular beams, media


@pytest.mark.parametrize("waist, ahead", ((1.0, 0.0), (0.004, 60.0)), ids=("collimated", "converging"))
def test_the_two_surface_ghost_of_a_plate_is_the_product_of_its_fresnel_reflectances(waist, ahead):
    """Collimated light, and light that converges with a far-field half angle of 0.05 rad towards a focus behind the plate:
    the ghost over the primary is ``R1 R2`` at normal incidence, which the average over the beam's plane waves, each at its own
    angle, meets within 1e-4."""
    plate = B.window("W", thickness_mm=5.0, clear_radius_mm=9.0, material="g", position=(10.0, 0.0, 0.0))
    doc = _results([_laser(waist_radius_mm=waist, waist_position_z_mm=ahead), plate], [_glass()]).ghosts("image")
    line = _line(doc)
    (row,) = [r for r in doc.arrays[line + "ghosts"] if r["bounce_surfaces"] == ["W/back", "W/front"]]
    relative = doc.quantity(f"{line}{row['path_id']}.relative_power").value
    r = ((N_GLASS - 1.0) / (N_GLASS + 1.0)) ** 2
    assert relative == pytest.approx(r * r, rel=1e-8)
    theta0 = WL * 1e-6 / (math.pi * waist)
    theta = np.linspace(0.0, 4.0 * theta0, 2001)
    ci = np.cos(theta)
    ct = np.sqrt(1.0 - (np.sin(theta) / N_GLASS) ** 2)
    rs, rp = ((ci - N_GLASS * ct) / (ci + N_GLASS * ct)) ** 2, ((N_GLASS * ci - ct) / (N_GLASS * ci + ct)) ** 2
    weight = theta * np.exp(-2.0 * (theta / theta0) ** 2)
    mean = [float(np.sum(weight * 0.5 * ((1.0 - rs) ** 2 * rs ** k + (1.0 - rp) ** 2 * rp ** k)) / np.sum(weight)) for k in (0, 2)]
    assert relative == pytest.approx(mean[1] / mean[0], rel=1e-4)
    # the light born beyond two bounces, T R^3 averaged over the beam, stays below the proven bound
    beyond = float(np.sum(weight * 0.5 * ((1.0 - rs) * rs ** 3 + (1.0 - rp) * rp ** 3)) / np.sum(weight))
    bound, kind = _bound(doc)
    assert kind == "PROVEN" and beyond <= bound <= 1.2 * beyond


def test_the_bound_of_an_annular_beam_is_proven():
    """A stop with a central obstruction leaves an annulus, which no Gaussian state describes."""
    stop = B.aperture_stop("S", position=(-5.0, 0.0, 0.0), axis=(1.0, 0.0, 0.0), radius_mm=2.0)
    face = stop.surfaces[0]
    stop = stop.model_copy(update={"surfaces": (face.model_copy(update={"aperture": face.aperture.model_copy(update={"obstruction_radius_mm": 0.5})}),)})
    plate = B.window("W", thickness_mm=5.0, clear_radius_mm=9.0, material="g", position=(10.0, 0.0, 0.0))
    doc = _results([_laser(waist_radius_mm=1.0), stop, plate], [_glass()]).ghosts("image")
    r = ((N_GLASS - 1.0) / (N_GLASS + 1.0)) ** 2
    ring = math.exp(-0.5) - math.exp(-8.0)
    bound, kind = _bound(doc)
    # (the plate's two back reflections meet the stop again, whose obstruction ends their chief ray's path: they count whole)
    back = ring * (r + (1.0 - r) ** 2 * r)
    assert kind == "PROVEN" and doc.completeness.proven and back <= bound <= 1.3 * back


def test_a_crystal_and_a_gradient_index_face_leave_the_bound_not_proven_and_say_why():
    c = math.sqrt(0.5)
    calcite = UniaxialMaterial(material_id="g", valid_wavelength_nm=(400.0, 1000.0), ordinary=ConstantIndexLaw(refractive_index=1.6557),
                               extraordinary=ConstantIndexLaw(refractive_index=1.4849), optic_axis=(c, c, 0.0), absorption_coefficient_per_mm=0.0)
    slab = B.window("W", thickness_mm=5.0, clear_radius_mm=9.0, material="g", position=(10.0, 0.0, 0.0))
    crystal = _results([_laser(), slab], [calcite]).ghosts("image")
    rod = load_run(run_optical_project(grin_project(), catalog=None)).ghosts("OUT")
    for doc, reason in ((crystal, "a crystal's face"), (rod, "the face of a gradient-index medium")):
        line = _line(doc)
        assert not doc.completeness.proven and _bound(doc)[1] == "NOMINAL" and "chief ray's coefficients" in doc.completeness.statement
        assert reason in doc.quantity(line + "unlisted_power_upper_relative_to_line").message
        assert doc.arrays[line + "completeness"]["ghost_surface_meetings_with_sampled_angles"] > 0
