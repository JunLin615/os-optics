"""Light a surface beside a beam's chief ray turns out of the beam (issue #32): the planes it may reach read a bound that holds
it, or ``UNKNOWN``, and the planes it cannot reach stay known zeros (``validation/turned_light.py``).

The references do not use the tracer's bounds: the Gaussian share on a tilted mirror by direct integration over its disc, and
narrow beams launched inside the wide beam's envelope, whose chief rays the tracer follows through the same optics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from os_optics import ValidationRequest, builders as B, validate
from os_optics.contracts import ProjectSnapshot, Target
from os_optics.contracts.optics import CircularAperture, PlaneSurface, RectangularAperture, SagSurface, SphereSurface
from os_optics.validation.turned_light import _Graph

Q = math.sqrt(0.5)
WAIST_MM = 0.5
POWER_W = 1e-3


def _laser(y=0.0, z=0.0, waist=WAIST_MM):
    return B.laser("L", wavelength_nm=780.0, waist_radius_mm=waist, power_W=POWER_W, position=(-30.0, y, z), direction=(1.0, 0.0, 0.0))


def _mirror(name="M", position=(0.0, 1.3, 0.0), normal=(-Q, Q, 0.0), reflectance=1.0):
    return B.mirror(name, position=position, normal=normal, reflectance=reflectance, clear_radius_mm=1.0)


def _bare(component):
    """The component without the opaque rings around its clear apertures: the beam's tail meets the optical face."""
    return component.model_copy(update={"surfaces": tuple(s.model_copy(update={"mount_margin_mm": 0.0}) for s in component.surfaces)})


def _planes(dump=True):
    def plane(name, position, normal, **more):
        return B.observation_plane(name, position=position, normal=normal, radius_mm=50.0, **more)

    planes = (plane("up", (0.0, 60.0, 0.0), (0.0, 1.0, 0.0)), plane("down", (0.0, -60.0, 0.0), (0.0, 1.0, 0.0)),
              plane("back", (-60.0, 0.0, 0.0), (1.0, 0.0, 0.0)), plane("side", (0.0, 0.0, 60.0), (0.0, 0.0, 1.0)))
    return (*planes, plane("ahead", (60.0, 0.0, 0.0), (1.0, 0.0, 0.0), absorbing=True)) if dump else planes


def _run(*components, targets=(), dump=True, planes=None):
    return validate(ValidationRequest(project=ProjectSnapshot(components=components, observations=planes or _planes(dump), targets=targets)))


def _states(result):
    return {o.observation_id: o.quantity_state.value for o in result.observations}


def _observation(result, name):
    return next(o for o in result.observations if o.observation_id == name)


def _share_on_mirror(y):
    """The part of the Gaussian beam on the 45 deg mirror's 1 mm disc centred ``y`` beside the axis (an ellipse across the beam)."""
    u, v = np.meshgrid(np.linspace(-1.0, 1.0, 2001), np.linspace(-1.0, 1.0, 2001))
    inside = u * u + v * v <= 1.0
    across, along_z = y + Q * u[inside], v[inside]
    density = 2.0 / (math.pi * WAIST_MM**2) * np.exp(-2.0 * (across**2 + along_z**2) / WAIST_MM**2)
    return float(np.sum(density)) * Q * 1e-3 * 1e-3


@pytest.mark.parametrize(("y", "microwatts"), [(1.6, 0.136), (1.3, 7.21), (1.0, 105.0)])
def test_the_plane_a_mirror_beside_the_beam_turns_it_to_reads_a_bound_that_holds_the_turned_light(y, microwatts):
    turned = POWER_W * _share_on_mirror(y)
    assert turned == pytest.approx(microwatts * 1e-6, rel=0.01)

    def power(name, **limit):
        return Target(target_id=name, metric="power_W", observation_id="up", unit="W", **limit)

    result = _run(_laser(), _mirror(position=(0.0, y, 0.0)), targets=(
        power("below", maximum=1e-9), power("at_most", maximum=0.5e-3), power("at_least", minimum=0.5e-3),
        Target(target_id="coherent", metric="coherent_power_W", observation_id="up", unit="W", maximum=1e-9)))
    up = _observation(result, "up")
    assert up.quantity_state.value == "BOUNDED" and up.power_lower_bound_W == 0.0 and up.total_power_W is None
    assert turned <= up.power_upper_bound_W <= 7.0 * turned
    (light,) = up.followed_light
    assert (light.kind, light.surface_id, light.path_id) == ("TURNED_LIGHT", "M/face", "L#0")
    assert {t.target_id: t.assessment.value for t in result.targets} == {
        "below": "INDETERMINATE", "at_most": "MET", "at_least": "UNMET", "coherent": "INDETERMINATE"}
    # (the light goes nowhere else)
    assert [_states(result)[name] for name in ("down", "back", "side")] == ["KNOWN_ZERO"] * 3


def test_a_beam_that_leaves_the_scene_is_read_like_one_that_ends_on_a_dump():
    states = _states(_run(_laser(), _mirror(), dump=False))
    assert states == {"up": "BOUNDED", "down": "KNOWN_ZERO", "back": "KNOWN_ZERO", "side": "KNOWN_ZERO"}


@pytest.mark.parametrize("beside", [None, _mirror(position=(0.0, 4.0, 0.0)),
                                    B.beam_dump("M", position=(0.0, 1.3, 0.0), axis=(-1.0, 0.0, 0.0), radius_mm=0.8)],
                         ids=["nothing beside the beam", "a mirror the beam clears", "a dump beside the beam"])
def test_a_design_that_turns_no_light_aside_keeps_its_known_zeros(beside):
    result = _run(_laser(), *(() if beside is None else (beside,)),
                  targets=(Target(target_id="dark", metric="power_W", observation_id="up", maximum=1e-9, unit="W"),))
    assert [_states(result)[name] for name in ("up", "down", "back", "side")] == ["KNOWN_ZERO"] * 4
    assert _observation(result, "up").power_upper_bound_W == 0.0
    assert result.targets[0].assessment.value == "MET"


def test_a_dump_that_catches_the_turned_light_keeps_the_plane_behind_it_dark():
    dump = B.beam_dump("dump", position=(0.0, 30.0, 0.0), axis=(0.0, -1.0, 0.0), radius_mm=12.0)
    assert _states(_run(_laser(), _mirror(), dump))["up"] == "KNOWN_ZERO"


def test_light_turned_twice_is_followed_to_where_the_second_mirror_sends_it():
    result = _run(_laser(), _mirror(), _mirror("M2", (0.0, 30.0, 0.0), (-Q, -Q, 0.0)))
    states, turned = _states(result), POWER_W * _share_on_mirror(1.3)
    assert states["back"] == "BOUNDED" and _observation(result, "back").power_upper_bound_W >= turned
    assert states["down"] == states["side"] == "KNOWN_ZERO"


def test_a_splitter_beside_the_beam_sends_its_reflected_part_up():
    halves = B.ConstantCoating(reflectance_s=0.3, reflectance_p=0.3, transmittance_s=0.7, transmittance_p=0.7)
    splitter = B.beam_splitter("M", position=(0.0, 1.3, 0.0), normal=(-Q, Q, 0.0), clear_radius_mm=1.0, coating=halves)
    split, mirror = (_observation(_run(_laser(), beside), "up").power_upper_bound_W for beside in (splitter, _mirror()))
    assert split == pytest.approx(0.3 * mirror, rel=1e-9)


def _lens(r1, r2, thickness):
    return _bare(B.singlet_lens("M", position=(0.0, 6.7, 0.0), clear_radius_mm=6.0, r1_mm=r1, r2_mm=r2, thickness_mm=thickness, material="N-BK7"))


@pytest.mark.parametrize(("optics", "dark"), [
    ((_bare(B.window("M", position=(0.0, 3.7, 0.0), clear_radius_mm=3.0, thickness_mm=2.0, material="N-BK7")),), {"up", "down", "side"}),
    ((_bare(B.window("M", position=(0.0, 3.7, 0.0), axis=(0.8, 0.6, 0.0), clear_radius_mm=3.0, thickness_mm=2.0, material="N-BK7")),),
     {"up", "back", "side"}),
    ((_lens(30.0, -30.0, 3.0),), set()), ((_lens(-30.0, 30.0, 2.0),), set()),
    ((_bare(B.thin_lens("M", position=(0.0, 6.7, 0.0), clear_radius_mm=6.0, focal_length_mm=30.0)),), {"up", "down", "back", "side"}),
    ((_lens(30.0, -30.0, 3.0), _mirror("M2", (40.0, 3.0, 0.0), (-Q, Q, 0.0))), set()),
], ids=["window", "tilted window", "convex lens", "concave lens", "thin lens", "lens and mirror"])
def test_every_plane_the_turned_part_of_the_beam_lights_is_no_known_zero(optics, dark):
    states = _states(_run(_laser(), *optics))
    assert {name for name, state in states.items() if state == "KNOWN_ZERO"} == dark
    lit = set()
    for y in (0.75, 0.95, 1.2, 1.5):  # narrow beams inside the wide one, on the part of it the element meets
        for z in (0.0, 0.5):
            for o in _run(_laser(y, z, waist=0.05), *optics).observations:
                ghosts = sum(f.power_W for f in o.followed_light if f.reach == "ARRIVAL")
                if (o.total_power_W or 0.0) + ghosts > 0.0:
                    lit.add(o.observation_id)
    assert "ahead" in lit and not lit & dark


def _phase_face(shape):
    """An interface between air and air whose diffractive phase turns light that meets it 5 mm off its axis by more than 60 deg."""
    spec = {"normalization_radius_mm": 1.0, "coefficients_rad": [725.0], "ideal_efficiency": True}
    more = {"interaction": {"kind": "refract", "diffractive": spec}, "medium_positive": "air", "medium_negative": "air"}
    at = (0.0, 20.0, -5.0)
    if shape == "sphere":
        return SphereSurface(surface_id="face", center_mm=(0.0, 320.0, -5.0), radius_mm=300.0, cap_axis=(0.0, -1.0, 0.0), aperture_radius_mm=8.0, **more)
    aperture = CircularAperture(radius_mm=8.0)
    if shape == "plane":
        return PlaneSurface(surface_id="face", origin_mm=at, normal=(0.0, 1.0, 0.0), aperture=aperture, **more)
    return SagSurface(surface_id="face", origin_mm=at, normal=(0.0, 1.0, 0.0), u_axis=(1.0, 0.0, 0.0), curvature_per_mm=1.0 / 300.0, aperture=aperture, **more)


@pytest.mark.parametrize("shape", ["plane", "sag", "sphere"])
def test_turned_light_that_meets_a_diffractive_phase_goes_where_its_orders_go(shape):
    """The mirror beside the beam sends its part through a diffractive face, which turns it to a plane the law of refraction
    would leave dark."""
    element = B.mirror("D", position=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), up=(0.0, 1.0, 0.0))  # (its frame is the scene's)
    face = element.model_copy(update={"surfaces": (_phase_face(shape),)})
    narrow = _run(_laser(1.3, 0.0, waist=0.1), _mirror(), face)
    assert [o.observation_id for o in narrow.observations if (o.total_power_W or 0.0) > 0.9 * POWER_W] == ["side"]
    side = _observation(_run(_laser(), _mirror(), face), "side")
    assert side.quantity_state.value == "BOUNDED" and side.power_upper_bound_W >= POWER_W * _share_on_mirror(1.3)
    assert _states(_run(_laser(), _mirror()))["side"] == "KNOWN_ZERO"


def _knife_edge(ridge_y):
    """One mirror block with two 45 deg faces that meet in a ridge along z at ``(0, ridge_y, 0)``."""
    block = B.mirror("K", position=(0.0, ridge_y, 0.0), normal=(0.0, 0.0, 1.0), up=(0.0, 1.0, 0.0), reflectance=1.0)
    aperture = RectangularAperture(half_width_mm=5.0 / Q, half_height_mm=5.0)
    faces = tuple(PlaneSurface(surface_id=name, origin_mm=(5.0, 5.0 * way, 0.0), normal=(-Q, Q * way, 0.0), aperture=aperture,
                               aperture_u_axis=(Q, Q * way, 0.0), medium_positive="air", medium_negative="air",
                               interaction=block.surfaces[0].interaction) for name, way in (("lower", -1.0), ("upper", 1.0)))
    return block.model_copy(update={"surfaces": faces})


@pytest.mark.parametrize("ridge", [0.1, 0.3, 0.6])
def test_the_second_face_of_a_knife_edge_mirror_turns_what_passes_the_first(ridge):
    """The chief ray meets the lower face; the beam beyond the ridge meets the upper face of the same element."""
    result = _run(_laser(), _knife_edge(ridge), targets=(
        Target(target_id="dark", metric="power_W", observation_id="up", maximum=1e-9, unit="W"),))
    beyond = POWER_W * 0.5 * math.erfc(math.sqrt(2.0) * ridge / WAIST_MM)
    up, down = _observation(result, "up"), _observation(result, "down")
    assert down.total_power_W == pytest.approx(POWER_W - beyond, rel=1e-3)
    assert up.quantity_state.value == "BOUNDED" and beyond <= up.power_upper_bound_W <= 2.0 * beyond
    assert {f.surface_id for f in up.followed_light if f.kind == "TURNED_LIGHT"} == {"K/upper"}
    assert result.targets[0].assessment.value == "INDETERMINATE"


def test_a_knife_edge_mirror_whose_ridge_clears_the_beam_keeps_the_other_plane_dark():
    assert _states(_run(_laser(), _knife_edge(2.0)))["up"] == "KNOWN_ZERO"


@pytest.mark.parametrize("dump", [True, False], ids=["to a dump", "out of the scene"])
def test_a_face_of_the_body_the_beam_leaves_beside_its_chief_ray_turns_its_part(dump):
    """The chief ray enters a tilted plate and passes beside its back face; the outer rays that meet that face go straight on."""
    plate = _bare(B.window("W", position=(-1.578, 2.066, 0.0), axis=(0.5, math.sqrt(0.75), 0.0), clear_radius_mm=3.0,
                           thickness_mm=2.0, material="N-BK7"))
    far = B.observation_plane("far", position=(60.0, 0.0, 0.0), normal=(1.0, 0.0, 0.0), radius_mm=10.0)
    stop = B.observation_plane("stop", position=(80.0, 0.0, 0.0), normal=(1.0, 0.0, 0.0), radius_mm=70.0, absorbing=True)
    seen = _observation(_run(_laser(), plate, planes=(far, stop) if dump else (far,)), "far")
    (through,) = [f for f in seen.followed_light if f.kind == "TURNED_LIGHT"]
    assert seen.quantity_state.value == "BOUNDED" and through.surface_id == "W/back" and through.power_W > 0.01 * POWER_W


def test_a_beam_without_a_gaussian_state_is_followed_by_its_pupil_rays():
    """Behind an axicon the rays form a cone and no Gaussian beam: those a mirror beside the chief ray meets first reach the plane
    it sends them to, with up to the whole beam."""
    plate = B.window("AX", position=(-10.0, 0.0, 0.0), clear_radius_mm=5.0, thickness_mm=5.0, material="N-BK7")
    front, back = plate.surfaces
    cone = SagSurface(surface_id="cone", origin_mm=back.origin_mm, normal=back.normal, u_axis=(1.0, 0.0, 0.0), curvature_per_mm=0.0,
                      linear_sag_coefficient=-0.2, aperture=back.aperture, medium_positive=back.medium_positive,
                      medium_negative=back.medium_negative, interaction=back.interaction)
    axicon = plate.model_copy(update={"surfaces": (front, cone)})
    mirror = B.mirror("M", position=(40.0, 5.5, 0.0), normal=(-Q, Q, 0.0), reflectance=1.0, clear_radius_mm=3.0)

    def turned(*beside):
        result = _run(_laser(), axicon, *beside)
        return {o.observation_id: f.power_W for o in result.observations for f in o.followed_light if f.kind == "TURNED_LIGHT"}

    assert turned() == {}
    found = turned(mirror)
    assert 0.8 * POWER_W < found["up"] <= POWER_W and "back" not in found and "down" not in found


def test_a_plane_mirrors_send_the_turned_light_across_again_and_again_has_no_bound():
    facing = (_mirror("A", (0.0, 1.3, 0.0), (-Q, Q, 0.0)), B.mirror("B", position=(0.0, 30.0, 0.0), normal=(0.0, -1.0, 0.0), clear_radius_mm=12.0),
              B.mirror("C", position=(-25.0, 12.0, 0.0), normal=(1.0, 0.0, 0.0), clear_radius_mm=4.0),
              B.mirror("D", position=(0.0, 3.0, 8.0), normal=(0.0, 1.0, 0.0), clear_radius_mm=7.9))
    across = dict(position=(0.0, 15.0, 0.0), normal=(0.0, 1.0, 0.0), radius_mm=12.0)
    target = Target(target_id="most", metric="power_W", observation_id="across", maximum=POWER_W, unit="W")
    open_plane = _run(_laser(), *facing, planes=(B.observation_plane("across", **across),), targets=(target,))
    assert _states(open_plane) == {"across": "UNKNOWN"} and _observation(open_plane, "across").power_upper_bound_W is None
    assert open_plane.targets[0].assessment.value == "INDETERMINATE"
    # (an absorbing plane there takes each watt once)
    stops = _observation(_run(_laser(), *facing, planes=(B.observation_plane("across", absorbing=True, **across),)), "across")
    assert stops.quantity_state.value == "BOUNDED"
    assert POWER_W * _share_on_mirror(1.3) <= stops.power_upper_bound_W <= 6.0 * POWER_W * _share_on_mirror(1.3)


def _graph(ways, reached):
    """A graph of the nodes ``reached`` (their planes) with ``ways``: (from, to, weight, planes crossed on the way)."""
    graph = _Graph()
    for planes in reached:
        graph.add(None, frozenset(planes))
    for start, end, weight, crossed in ways:
        graph.follows[start].append((end, weight, frozenset(crossed)))
    return graph


def test_the_crossings_of_split_light_make_no_power():
    # (two ways on, each up to 0.7 of the light: at most all of it crosses plane 7 once)
    assert _graph([(0, 1, 0.7, ()), (0, 2, 0.7, ())], [{7}, {7}]).power(7) == 1.0
    # (one leg crosses it, and 0.25 of its light crosses it again)
    twice = _graph([(0, 1, 1.0, ()), (1, 2, 0.25, {7})], [{7}, {7}])
    assert twice.power(7) == 1.25 and twice.field(7) == 1.5 and twice.power(3) == 0.0


def test_returning_light_sums_its_round_trips_or_has_no_bound():
    # (a round trip across plane 7 and back that keeps ``g`` of the light: 1 + g + g^2 + ...)
    def cavity(g):
        return _graph([(0, 1, 1.0, ()), (1, 2, g, {7}), (2, 1, 1.0, {7})], [{7}, {7}])

    exact = (1.0 + 0.25) / (1.0 - 0.25)
    assert exact <= cavity(0.25).power(7) <= exact * (1.0 + 1e-6)
    assert cavity(1.0).power(7) == math.inf and cavity(1.0).field(7) == math.inf
    # (light held without a loss that never crosses the plane until it leaves crosses it once)
    held = _graph([(0, 1, 1.0, ()), (1, 1, 1.0, ()), (1, 2, 1.0, ())], [(), {7}])
    assert held.power(7) == 1.0
