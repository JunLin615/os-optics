"""A lens inside a beam wider than the lens: the light through it goes on as before, and the light beside it goes on as a branch
of its own (``beside``), an annulus with the Gaussian share beside the lens and the pupil rays beside it.

References computed here, apart from the Engine: the share of a Gaussian beam on an offset disc by SciPy (``disc``, as in
``test_obscured_pupil_blockers.py``), the closed form ``exp(-2 a^2 / w(z)^2)`` with ``w(z)`` of a diverging beam at the rim of
the lens, and for a tilted beam the integral of the Gaussian over the convex hull of the lens's two projected rims (Shapely
outline, polar quadrature)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import i0e
from shapely.geometry import MultiPoint

from os_optics import builders as B
from os_optics.config import NumericalConfig
from os_optics.contracts import EngineeringComponentSnapshot, ProjectSnapshot, Target

from helpers import arrivals, issue_codes, one_arrival, run

X = (1.0, 0.0, 0.0)
P_W, LAM, W = 1e-3, 633.0, 15.0
CLEAR, RIM = 5.0, 5.0 + B.DEFAULT_MOUNT_MARGIN_MM  # the lens's clear aperture and its edge (with the mount ring)
R1, R2, THICK = 60.0, -60.0, 3.0


def disc(a: float, r0: float, w: float) -> float:
    """The share of a Gaussian beam (radius ``w``) on a disc of radius ``a`` centred ``r0`` from its axis."""

    def f(r: float) -> float:
        return 4.0 * r / (w * w) * math.exp(-2.0 * (r - r0) ** 2 / (w * w)) * i0e(4.0 * r * r0 / (w * w))

    return quad(f, 0.0, a, epsabs=1e-15, epsrel=1e-13, limit=200)[0]


def _thin(name: str = "L", x: float = 0.0, radius: float = CLEAR) -> EngineeringComponentSnapshot:
    return B.thin_lens(name, focal_length_mm=100.0, clear_radius_mm=radius, position=(x, 0.0, 0.0))


def _singlet(axis: tuple[float, float, float] = X) -> EngineeringComponentSnapshot:
    return B.singlet_lens("L", r1_mm=R1, r2_mm=R2, thickness_mm=THICK, clear_radius_mm=CLEAR, material="N-BK7", position=(0.0, 0.0, 0.0),
                          axis=axis)


LENSES = {"thin": _thin, "singlet": _singlet}


def _project(*components: EngineeringComponentSnapshot, planes: tuple = (), y0: float = 0.0, **source) -> ProjectSnapshot:
    """A 15 mm beam along +X, collimated at the lens at x = 0 and ``y0`` off its axis; a plane without edges at x = 200 mm."""

    beam = {"waist_radius_mm": W, "position": (-200.0, y0, 0.0), "waist_position_z_mm": 200.0, **source}
    laser = B.laser("SRC", wavelength_nm=LAM, power_W=P_W, direction=X, **beam)
    return ProjectSnapshot(components=(laser, *components), observations=(*planes, B.observation_plane("END", position=(200.0, 0.0, 0.0), normal=X)))


def _split(result, oid: str = "END"):
    """The arrivals at the plane: (through the lens, beside it)."""
    found = arrivals(result, oid)
    beside = [a for a in found if "L" in {step.split("/")[0] for step in a.lineage if step.endswith(":beside")}]
    (through,) = [a for a in found if a not in beside]
    (past,) = beside
    return through, past


def _sink(result, kind: str) -> float:
    return sum(line.sinks.get(kind, 0.0) for line in result.power_budget.lines)


def _plane(result, oid: str = "END"):
    return next(o for o in result.observations if o.observation_id == oid)


@pytest.mark.parametrize("kind", ["thin", "singlet"])
@pytest.mark.parametrize("y0", [0.0, 2.0, 4.0])
def test_the_light_beside_a_lens_goes_on_next_to_the_light_through_it(kind: str, y0: float) -> None:
    """The branch carries ``1 - disc(7, y0, 15)`` of the beam, its rays straight on beside the lens; the light through the lens is
    what it was, ``disc(5, y0, 15)`` (less the two faces' reflections). Only the mount ring's share is lost, and the ledger closes."""

    result = run(_project(LENSES[kind](), y0=y0))
    through, past = _split(result)
    beside, clear = 1.0 - disc(RIM, y0, W), disc(CLEAR, y0, W)
    assert past.beam.power_W == pytest.approx(P_W * beside, rel=2e-7)
    reflected = _sink(result, "UNTRACED_REFLECTION")
    assert (reflected == 0.0) == (kind == "thin")
    assert through.beam.power_W + reflected == pytest.approx(P_W * clear, rel=2e-7)
    assert _sink(result, "APERTURE_TRUNCATION") == pytest.approx(P_W * (1.0 - clear - beside), rel=1e-6)
    budget = result.power_budget
    assert budget.conserved and abs(budget.lines[0].residual_W) <= 1e-9 * P_W
    assert past.chief_ray_obstructed and past.power_out_of_scope_at == () and past.pupil_rays_arrived > 0
    assert "GAUSSIAN_CENTRAL_OBSTRUCTION" in issue_codes(result)
    plane = _plane(result)
    assert plane.total_power_W == pytest.approx(P_W * (clear + beside) - reflected, rel=2e-7)
    if kind == "thin":  # (nothing is left untraced: the plane's power is complete)
        assert plane.power_complete and plane.power_upper_bound_W == plane.total_power_W


def test_the_rays_beside_the_lens_pass_it_undeviated() -> None:
    """Every ray of the branch crosses the plane 200 mm behind the lens where it left the source (the beam's far-field angle,
    1.3e-5 rad, moves none by more than 1e-2 mm) and outside the lens's edge; each pupil ray goes one way."""

    from os_optics.validation.ray_paths import trace_ray_paths

    from os_optics import EngineConfiguration, ValidationRequest

    request = ValidationRequest(project=_project(_singlet()), configuration=EngineConfiguration(run_layout=False))
    through, past = sorted(trace_ray_paths(request).paths, key=lambda path: path.parent_path_id is not None)
    assert past.parent_path_id == through.path_id
    start = {ray.ray_index: ray.points_mm[0] for ray in through.pupil_rays}
    assert past.pupil_rays
    for ray in past.pupil_rays:
        assert ray.surface_ids[-1] == "observation/END"
        x, y, z = ray.points_mm[-1]
        assert (x, y, z) == pytest.approx((200.0, *start[ray.ray_index][1:]), abs=1e-2)
        assert math.hypot(y, z) > RIM
    crossed = {ray.ray_index for ray in through.pupil_rays if ray.surface_ids[-1] == "observation/END"}
    assert not crossed & {ray.ray_index for ray in past.pupil_rays}


@pytest.mark.parametrize("converging", [False, True])
def test_in_a_diverging_or_converging_beam_the_wider_rim_decides(converging: bool) -> None:
    """A beam of 0.04 rad: the biconvex lens's rims stand at ``x = -/+ (THICK / 2 - sag)``. Diverging, the front rim stops the larger
    share, converging the back rim: ``exp(-2 a^2 / w(x)^2)`` passes, with ``w(x)`` at that rim."""

    w0, waist_at, source_x = 0.005, (200.0 if converging else -200.0), -150.0
    result = run(_project(_singlet(), waist_radius_mm=w0, position=(source_x, 0.0, 0.0), waist_position_z_mm=waist_at - source_x))
    _through, past = _split(result)
    sag = R1 - math.sqrt(R1 * R1 - RIM * RIM)
    rim_x = (1.0 if converging else -1.0) * (THICK / 2.0 - sag)
    zr = math.pi * w0 * w0 / (LAM * 1e-6)
    w = w0 * math.sqrt(1.0 + ((rim_x - waist_at) / zr) ** 2)
    assert past.beam.power_W == pytest.approx(P_W * math.exp(-2.0 * RIM * RIM / (w * w)), rel=1e-7)
    assert past.power_out_of_scope_at == () and past.power_taken_before_at == ()
    assert result.power_budget.conserved


def _hull_share(tilt: float) -> float:
    """The share of the collimated beam on the lens tilted by ``tilt``: over the convex hull of its rims seen along the beam."""

    sag = R1 - math.sqrt(R1 * R1 - RIM * RIM)
    x = np.linspace(0.0, 2.0 * math.pi, 4096, endpoint=False)
    points = []
    for along in (-(THICK / 2.0 - sag), THICK / 2.0 - sag):
        points += list(zip(along * math.sin(tilt) + RIM * np.cos(x) * math.cos(tilt), RIM * np.sin(x)))
    hull = np.array(MultiPoint(points).convex_hull.exterior.coords)
    # Green's theorem about the beam's centre: the share inside radius r along each direction is 1 - exp(-2 r^2 / w^2)
    a, b = hull[:-1], hull[1:]
    middle = 0.5 * (a + b)
    turn = np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(axis=1))
    return abs(float(np.sum(turn * (1.0 - np.exp(-2.0 * (middle**2).sum(axis=1) / (W * W)))) / (2.0 * math.pi)))


@pytest.mark.parametrize("tilt_deg", [2.0, 10.0])
def test_a_tilted_lens_states_the_interval_its_edge_leaves(tilt_deg: float) -> None:
    """A tilted lens's shadow is wider than either rim's: the branch's power is the share beside one rim, and what the other rim and
    the edge may take is stated as a bound. The hull's integral lies in that interval."""

    tilt = math.radians(tilt_deg)
    result = run(_project(_singlet(axis=(math.cos(tilt), math.sin(tilt), 0.0))))
    _through, past = _split(result)
    truth = P_W * (1.0 - _hull_share(tilt))
    taken = past.power_taken_before_upper_W
    assert past.power_taken_before_at and taken is not None
    assert past.beam.power_W - taken <= truth * (1.0 + 1e-6) and truth <= past.beam.power_W * (1.0 + 1e-6)
    assert 0.0 < taken < 0.1 * past.beam.power_W
    assert "POWER_TAKEN_BEFORE_PLANE" in issue_codes(result)
    assert result.power_budget.conserved


def test_a_detector_at_the_focus_leaves_the_light_beside_the_lens_alone() -> None:
    """A 1 mm detector in the lens's focus stands in its shadow: it detects the light through the lens, the light beside the lens is
    stated as what diffraction may still bring there, and goes on past it to the plane behind with its whole power."""

    detector = B.observation_plane("DET", position=(100.0, 0.0, 0.0), normal=X, radius_mm=1.0, absorbing=True)
    result = run(_project(_thin(), planes=(detector,)))
    clear, beside = P_W * disc(CLEAR, 0.0, W), P_W * (1.0 - disc(RIM, 0.0, W))
    focus = _plane(result, "DET")
    assert one_arrival(result, "DET").detected_power_W == pytest.approx(clear, rel=2e-7)
    assert not focus.power_complete and focus.power_upper_bound_W == pytest.approx(clear + beside, rel=2e-7)
    behind = one_arrival(result, "END")
    assert any(step.endswith(":beside") for step in behind.lineage)
    assert behind.beam.power_W == pytest.approx(beside, rel=2e-7)
    assert result.power_budget.conserved


def test_a_transparent_plane_changes_nothing_behind_it() -> None:
    small = B.observation_plane("SMALL", position=(60.0, 0.0, 0.0), normal=X, radius_mm=9.0)  # (it takes part of the annulus)
    with_plane, without = run(_project(_thin(), planes=(small,))), run(_project(_thin()))
    assert [a.beam.power_W for a in arrivals(with_plane, "END")] == [a.beam.power_W for a in arrivals(without, "END")]
    assert [line.sinks for line in with_plane.power_budget.lines] == [line.sinks for line in without.power_budget.lines]
    plane = _plane(with_plane, "SMALL")
    assert not plane.power_complete and plane.power_upper_bound_W >= P_W * (1.0 - disc(RIM, 0.0, W))


@pytest.mark.parametrize("radius", [CLEAR, 3.0])
def test_a_second_lens_in_the_shadow_of_the_first_is_passed(radius: float) -> None:
    """Two lenses in a row, the second no wider: the light beside the first passes both."""

    result = run(_project(_thin(), _thin("L2", 50.0, radius)))
    _through, past = _split(result)
    assert past.beam.power_W == pytest.approx(P_W * (1.0 - disc(RIM, 0.0, W)), rel=2e-7)
    assert not any("L2" in step for step in past.lineage)
    assert "ANNULAR_BEAM_NOT_FOLLOWED" not in issue_codes(result)


def test_a_wider_second_lens_leaves_the_power_not_known() -> None:
    """The second lens (edge at 10 mm) takes part of the light beside the first: that light's power behind it is not claimed."""

    result = run(_project(_thin(), _thin("L2", 50.0, 8.0)))
    _through, past = _split(result)
    assert past.beam.power_W is None and past.power_upper_bound_W == pytest.approx(P_W * (1.0 - disc(RIM, 0.0, W)), rel=2e-7)
    assert "ANNULAR_BEAM_NOT_FOLLOWED" in issue_codes(result)
    assert not _plane(result).power_complete and result.power_budget.conserved


def test_far_behind_the_lens_a_shadow_is_not_taken_as_dark() -> None:
    """1 km behind the lens the Fresnel number of its 7 mm edge is 0.08: diffraction has filled the shadow, so a second lens there is
    not passed as shaded."""

    far = B.thin_lens("FAR", focal_length_mm=100.0, clear_radius_mm=1.0, position=(1e6, 0.0, 0.0))
    result = run(_project(_thin(), far))
    assert "ANNULAR_BEAM_NOT_FOLLOWED" in issue_codes(result)


def test_light_another_element_takes_beside_the_lens_is_not_the_annulus_s() -> None:
    """A dump beside the axis before the lens stops pupil rays that would pass beside it: the branch's power is out of model scope."""

    side = B.beam_dump("SIDE", position=(-50.0, 12.0, 0.0), axis=X, radius_mm=4.0)
    result = run(_project(_thin(), side))
    _through, past = _split(result)
    assert past.power_out_of_scope_at == ("SIDE/dump",)


def test_a_chief_ray_on_the_mount_ring_keeps_the_light_beside_the_lens() -> None:
    result = run(_project(_thin(), y0=6.0))
    _through, past = _split(result)
    assert past.beam.power_W == pytest.approx(P_W * (1.0 - disc(RIM, 6.0, W)), rel=2e-7)
    assert result.power_budget.conserved


def test_a_beam_the_lens_takes_nearly_whole_starts_no_branch() -> None:
    """A 5 mm beam (the outermost pupil ring at 5.9 mm) passes no pupil ray beside the 7 mm edge: the tail stays an untraced branch."""

    result = run(_project(_thin(), waist_radius_mm=5.0))
    assert len(arrivals(result, "END")) == 1
    assert _sink(result, "APERTURE_TRUNCATION") == pytest.approx(P_W * math.exp(-2.0), rel=1e-6)


def test_the_path_budget_books_the_light_it_does_not_follow() -> None:
    result = run(_project(_thin()), numerical=NumericalConfig(max_paths=1))
    assert len(arrivals(result, "END")) == 1
    assert _sink(result, "PATH_LIMIT") == pytest.approx(P_W * (1.0 - disc(RIM, 0.0, W)), rel=2e-7)
    assert result.power_budget.conserved


def test_a_target_without_a_path_reads_the_light_through_the_lens() -> None:
    """A one-beam, alignment or pair target reads the light through the lens unless it names the path of the light beside it;
    references: the ideal lens's focus on its axis, the crossing angle of the two beams and their fringe period on the plane,
    ``lambda / sin(angle)`` (one beam along the plane's normal)."""
    angle = 0.3
    probe = B.laser("B", wavelength_nm=LAM, power_W=P_W, waist_radius_mm=2.0, direction=(math.cos(angle), -math.sin(angle), 0.0),
                    position=(100.0 - 300.0 * math.cos(angle), 300.0 * math.sin(angle), 0.0), coherence_group="G")
    focus = B.observation_plane("F", position=(100.0, 0.0, 0.0), normal=X)

    def read(metric: str, **selection):
        target = Target(target_id="t", metric=metric, observation_id="F", maximum=1e6, **selection)
        project = _project(_thin(), probe, planes=(focus,), coherence_group="G").model_copy(update={"targets": (target,)})
        result = run(project)
        return result, result.targets[0]

    result, spot = read("spot_rms_mm", source_id="SRC")
    (past,) = [a for a in arrivals(result, "F") if any(step.endswith(":beside") for step in a.lineage)]
    assert spot.value == pytest.approx(0.0, abs=1e-6)
    beside = read("spot_rms_mm", parameters={"path_id": past.beam.path_id})[1]
    assert beside.value == past.pupil_rms_radius_mm > RIM  # (an annulus outside the lens's edge)
    pair = {"source_id": "SRC", "source_id_b": "B"}
    assert read("angular_separation_rad", **pair)[1].value == pytest.approx(angle, abs=1e-12)
    assert read("beam_crossing_angle_deg", **pair)[1].value == pytest.approx(math.degrees(angle), abs=1e-9)
    assert read("fringe_period_nm", **pair)[1].value == pytest.approx(LAM / math.sin(angle), rel=1e-9)
    named = read("beam_crossing_angle_deg", **pair, parameters={"path_id_a": past.beam.path_id})[1]
    assert named.value == pytest.approx(math.degrees(angle), abs=1e-9)
    power = read("power_W", source_id="SRC")[1]
    assert power.value == pytest.approx(sum(a.beam.power_W for a in arrivals(result, "F", "SRC")), rel=1e-12)


def _reaches(front: float, rear: float) -> float:
    """The share of the beam that passes two ideal lenses of these clear radii (nearly without power) in a row, through each or
    beside its edge: all but the light on the two mount rings."""
    inside = [(a, a + B.DEFAULT_MOUNT_MARGIN_MM) for a in sorted((front, rear))]
    return 1.0 - sum(disc(edge, 0.0, W) - disc(clear, 0.0, W) for clear, edge in inside)


@pytest.mark.parametrize("front, rear", [(24.0, 5.0), (5.0, 24.0)])
def test_two_lenses_with_an_air_gap_in_one_component_keep_the_bound(front: float, rear: float) -> None:
    """Light beside the narrow lens passes the wide one, whichever comes first: the plane's bound holds it, and a target its value
    would break is not met. (The widest face of the component is not its outline.)"""

    parts = [B.thin_lens("L", focal_length_mm=1e6, clear_radius_mm=radius, position=(0.0, 0.0, 0.0)) for radius in (front, rear)]
    second = parts[1].surfaces[0].model_copy(update={"surface_id": "second", "origin_mm": (0.0, 0.0, 20.0)})
    pair = parts[0].model_copy(update={"surfaces": (parts[0].surfaces[0], second)})
    truth, through = P_W * _reaches(front, rear), P_W * disc(CLEAR, 0.0, W)
    limit = Target(target_id="t", metric="power_W", observation_id="END", maximum=0.5 * (truth + through))
    result = run(_project(pair).model_copy(update={"targets": (limit,)}))
    plane = _plane(result)
    assert plane.total_power_W <= truth * (1.0 + 1e-6) and truth <= plane.power_upper_bound_W * (1.0 + 1e-6)
    assert not plane.power_complete
    assert result.targets[0].status.value == "UNKNOWN"
    assert result.power_budget.conserved


def test_a_cemented_lens_is_one_body() -> None:
    """Three faces without an air gap: the light beside the lens goes on as beside a singlet."""

    from declared_helpers import declared_component, flint, nbk7, sequence, surface, with_models
    from local_helpers import plane as plane_, project, source

    from os_optics.local import run_optical_project

    faces = [surface(k + 1, z, clear="5", edge_radius_mm="7") for k, z in enumerate(("0", "3", "6"))]
    model = {"model_id": "m", "model": sequence(faces, ["N-BK7", "FLINT"], edge="7")}
    document = project([source(waist_mm=W, wavelength_nm=LAM, power_w=P_W), declared_component("L", "lens", "m")],
                       [plane_("END", (300.0, 0.0, 0.0), radius_mm=100.0)], [])
    result = run_optical_project(with_models(document, [model], [nbk7(), flint()]), catalog=None).result
    (past,) = [a for a in arrivals(result, "END") if any(step.endswith(":beside") for step in a.lineage)]
    assert past.beam.power_W == pytest.approx(P_W * (1.0 - disc(RIM, 0.0, W)), rel=1e-6)
