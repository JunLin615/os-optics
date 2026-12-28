"""Solids the fold analysis does not take: their internal folds have no bound (issue #31).

The open paths' and the pairs' counts leave out every walk that closes through three or more faces of one solid, and the fold
analysis (``validation/solid_folds.py``) bounds those walks only in a convex plane-faced solid of one isotropic glass. A
plane-faced solid of two glasses or more, of a crystal or of a non-convex body whose faces may close such a walk is a closed
return without a series: no surface the left-out light reaches has an upper bound, and the run names the solid and why. Stacks of
parallel planes keep their all-orders series; so does a lens body, which is no plane-faced solid.

Every power rating is fixture data declared in the test project.
"""

from __future__ import annotations

import math

import pytest

from os_optics import builders as B
from os_optics.contracts import EngineeringComponentSnapshot, Pose3D, PowerRating, ProjectSnapshot, Target
from os_optics.contracts.materials import ConstantIndexLaw, ConstantIndexMaterial, UniaxialMaterial
from os_optics.contracts.optics import CircularAperture, PlaneSurface, RectangularAperture, RefractInteraction
from os_optics.local import lower_project
from os_optics.validation import resonance, solid_folds

from helpers import run
from local_helpers import element, plane, project as local_project, source
from test_catalog_polarizing_prisms import document as prisms, sku
from test_return_pairs import LAM, _constant, _scene

#: Test-only media of known zero bulk loss: two glasses, and a crystal of calcite's indices at 633 nm.
GLASS = ConstantIndexMaterial(material_id="GLASS", refractive_index=1.5168, valid_wavelength_nm=(400.0, 1100.0), absorption_coefficient_per_mm=0.0)
SECOND = ConstantIndexMaterial(material_id="SECOND", refractive_index=1.6, valid_wavelength_nm=(400.0, 1100.0), absorption_coefficient_per_mm=0.0)
CRYSTAL = UniaxialMaterial(material_id="CRYSTAL", valid_wavelength_nm=(400.0, 1000.0), ordinary=ConstantIndexLaw(refractive_index=1.6557),
                           extraordinary=ConstantIndexLaw(refractive_index=1.4849), optic_axis=(0.0, 0.0, 1.0))
FEED = B.laser("S", wavelength_nm=LAM, power_W=1.0, waist_radius_mm=0.5, position=(2.0, -40.0, 0.0), direction=(0.0, 1.0, 0.0))


def _extruded(corners, inside, internal=(), reflectance: float = 0.5, height: float = 6.0) -> EngineeringComponentSnapshot:
    """A solid ``P`` of the polygon ``corners`` (counter-clockwise in x, y) between z = -height and z = height, its side faces coated
    to reflect ``reflectance`` and its end faces left out (light there leaves the model). ``inside(face middle)`` names the
    medium behind each side face; ``internal``: planes inside it (origin, normal, medium on the positive side, on the negative
    side, half width)."""
    faces = []
    for k, (a, b) in enumerate(zip(corners, corners[1:] + corners[:1])):
        u = (b[0] - a[0], b[1] - a[1])
        length = math.hypot(*u)
        middle = ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0, 0.0)
        faces.append(PlaneSurface(surface_id=f"F{k}", origin_mm=middle, normal=(u[1] / length, -u[0] / length, 0.0),
                                  aperture=RectangularAperture(half_width_mm=length / 2.0, half_height_mm=height),
                                  aperture_u_axis=(u[0] / length, u[1] / length, 0.0), medium_positive="air", medium_negative=inside(middle),
                                  interaction=RefractInteraction(coating=_constant(reflectance))))
    for k, (origin, normal, positive, negative, half) in enumerate(internal):
        faces.append(PlaneSurface(surface_id=f"D{k}", origin_mm=origin, normal=normal, aperture=RectangularAperture(half_width_mm=half, half_height_mm=height),
                                  aperture_u_axis=(-normal[1], normal[0], 0.0), medium_positive=positive, medium_negative=negative,
                                  interaction=RefractInteraction()))
    return EngineeringComponentSnapshot(instance_id="P", pose=Pose3D(), surfaces=tuple(faces))


#: An equilateral triangle of sides 20 mm, its first side at the bottom.
TRIANGLE = [(-10.0, -10.0 / math.sqrt(3.0)), (10.0, -10.0 / math.sqrt(3.0)), (0.0, 20.0 / math.sqrt(3.0))]


#: Single-glass bodies that are not convex, whose faces' middles have their mean outside the glass (so the body side the
#: analysis reads from it puts air behind some face): an L, a U and a chevron.
NOT_CONVEX = {
    "L": [(-10.0, -10.0), (10.0, -10.0), (10.0, -4.0), (-4.0, -4.0), (-4.0, 10.0), (-10.0, 10.0)],
    "U": [(-10.0, -10.0), (10.0, -10.0), (10.0, 10.0), (5.0, 10.0), (5.0, -4.0), (-5.0, -4.0), (-5.0, 10.0), (-10.0, 10.0)],
    "chevron": [(-10.0, -10.0), (0.0, 0.0), (10.0, -10.0), (10.0, 0.0), (0.0, 10.0), (-10.0, 0.0)],
}


def _two_plates() -> EngineeringComponentSnapshot:
    """Two glass plates 3 mm thick in one element ``P``: one across the x axis, the other turned 45 deg about z, so that its
    planes cut the first plate's apertures (no row), every face at reflectance 0.1."""
    def face(sid, origin, normal):
        return PlaneSurface(surface_id=sid, origin_mm=origin, normal=normal, aperture=CircularAperture(radius_mm=12.0),
                            medium_positive="air", medium_negative="GLASS", interaction=RefractInteraction(coating=_constant(0.1)))

    c = s = math.sqrt(0.5)
    return EngineeringComponentSnapshot(instance_id="P", pose=Pose3D(), surfaces=(
        face("A1", (-6.0, 0.0, 0.0), (-1.0, 0.0, 0.0)), face("A2", (-3.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
        face("B1", (6.0 - 1.5 * c, -1.5 * s, 0.0), (-c, -s, 0.0)), face("B2", (6.0 + 1.5 * c, 1.5 * s, 0.0), (c, s, 0.0))))


def _unanalysed(name: str) -> tuple[ProjectSnapshot, str]:
    """A solid the fold analysis does not take, fed through a coated face, and why: a triangular prism of two glasses cemented
    along its height, one of a crystal, a square one with a notch in a side, an L, U and chevron of one glass, and two plates
    in one element."""
    if name in NOT_CONVEX:
        return ProjectSnapshot(components=(FEED, _extruded(NOT_CONVEX[name], lambda m: "GLASS")), materials=(GLASS,)), "NOT_ONE_CONVEX_BODY"
    if name == "two plates":
        feed = B.laser("S", wavelength_nm=LAM, power_W=1.0, waist_radius_mm=0.5, position=(-40.0, 1.0, 0.0), direction=(1.0, 0.0, 0.0))
        return ProjectSnapshot(components=(feed, _two_plates()), materials=(GLASS,)), "NOT_ONE_CONVEX_BODY"
    if name == "two glasses":
        solid = _extruded(TRIANGLE, lambda m: "SECOND" if m[0] > 0.0 else "GLASS", internal=(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), "SECOND", "GLASS", 20.0),))
        return ProjectSnapshot(components=(FEED, solid), materials=(GLASS, SECOND)), "SEVERAL_BODY_MEDIA"
    if name == "crystal":
        return ProjectSnapshot(components=(FEED, _extruded(TRIANGLE, lambda m: "CRYSTAL")), materials=(CRYSTAL,)), "CRYSTAL_BODY"
    notched = [(-10.0, -10.0), (10.0, -10.0), (10.0, 10.0), (3.0, 10.0), (0.0, 4.0), (-3.0, 10.0), (-10.0, 10.0)]
    return ProjectSnapshot(components=(FEED, _extruded(notched, lambda m: "GLASS")), materials=(GLASS,)), "NOT_ONE_CONVEX_BODY"


def _gains(project: ProjectSnapshot) -> resonance.ReturnGains:
    scene, library = _scene(project)
    return resonance.return_gains(scene, library, [LAM])[LAM]


def _rated(project: ProjectSnapshot) -> ProjectSnapshot:
    rating = PowerRating(regime="CW", value=1e12, unit="W/cm2", wavelength_nm=LAM, status="DECLARED", basis="fixture rating, not product data",
                         value_definition="PEAK", beam_diameter_mm=50.0, beam_diameter_definition="1/E2", polarization="LINEAR",
                         polarization_condition="linear")
    parts = tuple(c if c.source is not None else c.model_copy(update={"power_ratings": (rating,)}) for c in project.components)
    targets = tuple(Target(target_id=f"u-{c.instance_id}", device_id=c.instance_id, metric="power_rating_utilization", maximum=1.0)
                    for c in parts if c.power_ratings)
    return project.model_copy(update={"components": parts, "targets": targets})


@pytest.mark.parametrize("name", ("two glasses", "crystal", "notched", "L", "U", "chevron", "two plates"))
def test_a_solid_the_fold_analysis_does_not_take_has_no_bound(name, monkeypatch):
    """Such a solid whose faces may close a fold is a closed return without a series: no surface the left-out light reaches has an
    upper bound, the run names the solid and why, and its target stays undecided. Before, its faces kept the finite counts that
    leave its folds out. The L, U, chevron and two plates have the mean of their faces' middles outside the glass: before, the
    body side read from it named two media and the element was passed over without a word."""
    project, reason = _unanalysed(name)
    gains = _gains(project)
    (fold,) = gains.solid_folds
    assert (fold.owner_id, fold.uncertified, fold.bounded) == ("P", reason, False)
    assert gains.closed_return_screen == "POTENTIAL_RETURN"
    assert all(gains.crossing_field(sid) == math.inf for sid in fold.surfaces)
    result = run(_rated(project))
    bounds = {s.surface_id: s.ratings[0].exposure_upper_bound for s in result.exposures.surfaces if s.ratings}
    assert bounds and all(bound is None for bound in bounds.values())
    (named,) = [i for i in result.issues if i.code.value == "EXPOSURE_BOUND_WITHHELD" and i.numerical_context["cause"] == "CLOSED_RETURN_NOT_BOUNDED"]
    assert named.numerical_context["solid_fold_reasons"] == [f"P: {reason}"]
    assert named.numerical_context["closed_return_kinds"] == "solid_folds"
    assert [t.assessment.value for t in result.targets] == ["INDETERMINATE"]
    monkeypatch.setattr(solid_folds, "_classified", lambda sc, _old=solid_folds._classified: (_old(sc)[0], []))
    before = _gains(project)
    assert not before.solid_folds and before.closed_return_screen == "COMPLETED_NO_RETURN"
    assert all(before.crossing_field(sid) < math.inf for sid in fold.surfaces)


def _doublet() -> EngineeringComponentSnapshot:
    """A cemented doublet of GLASS and SECOND (radii 60, -40 and -200 mm, clear to 10 mm)."""
    first = B.singlet_lens("L", r1_mm=60.0, r2_mm=-40.0, thickness_mm=5.0, clear_radius_mm=10.0, material="GLASS", position=(0.0, 0.0, 0.0))
    second = B.singlet_lens("L", r1_mm=-40.0, r2_mm=-200.0, thickness_mm=3.0, clear_radius_mm=10.0, material="SECOND", position=(4.0, 0.0, 0.0))
    coated = RefractInteraction(coating=_constant(0.0025))
    surfaces = (first.surfaces[0].model_copy(update={"surface_id": "front", "interaction": coated}),
                first.surfaces[1].model_copy(update={"surface_id": "cement", "medium_positive": "SECOND", "interaction": RefractInteraction()}),
                second.surfaces[1].model_copy(update={"surface_id": "back", "interaction": coated}))
    return first.model_copy(update={"surfaces": surfaces})


def test_parallel_planes_and_lens_bodies_keep_their_counts():
    """Parallel stacks retain the all-orders series and the cemented doublet uses the lens analysis."""
    def face(sid, x, normal, positive, negative):
        return PlaneSurface(surface_id=sid, origin_mm=(x, 0.0, 0.0), normal=normal, aperture=CircularAperture(radius_mm=12.0),
                            medium_positive=positive, medium_negative=negative, interaction=RefractInteraction(coating=_constant(0.0025)))

    stack = EngineeringComponentSnapshot(instance_id="P", pose=Pose3D(), surfaces=(
        face("front", -3.0, (-1.0, 0.0, 0.0), "air", "GLASS"), face("cement", 0.0, (1.0, 0.0, 0.0), "SECOND", "GLASS"),
        face("back", 3.0, (1.0, 0.0, 0.0), "air", "SECOND")))
    feed = B.laser("S", wavelength_nm=LAM, power_W=1.0, waist_radius_mm=0.5, position=(-40.0, 1.0, 0.0), direction=(1.0, 0.0, 0.0))
    for name, solid in (("stack", stack), ("doublet", _doublet())):
        gains = _gains(ProjectSnapshot(components=(feed, solid), materials=(GLASS, SECOND)))
        assert not gains.solid_folds and "solid_folds" not in gains.closed_return_kinds, name
    # (a stack of parallel planes keeps its all-orders series of ``validation/closed_returns.py``; the doublet the open paths' count)
    assert all(gains.crossing_field(f"L/{s.surface_id}") < math.inf for s in _doublet().surfaces)


def test_tilted_crystal_rows_have_no_all_orders_certificate():
    for form in ("WOLLASTON_PRISM", "ROCHON_PRISM"):
        doc = local_project([source(position=(-100.0, 0.0, 0.0), wavelength_nm=633.0, waist_mm=0.3),
                             element("X", "splitter", sku(form), catalog_version="2000-01-01.1")], [plane("OUT", (60.0, 0.0, 0.0), radius_mm=40.0)])
        scene, library = _scene(lower_project(doc, catalog=prisms()).request.project)
        gains = resonance.return_gains(scene, library, [633.0])[633.0]
        assert gains.solid_folds and gains.closed_return_screen == "POTENTIAL_RETURN", form


def test_a_glan_prism_whose_bodies_may_fold_has_no_bound():
    """A Glan-Taylor prism: two calcite bodies across an air gap, the first with a side face for the light the gap reflects. Its
    faces may close a fold, and the fold analysis takes neither a crystal nor two bodies: a closed return."""
    doc = local_project([source(position=(-100.0, 0.0, 0.0), wavelength_nm=633.0, waist_mm=0.3),
                         element("X", "polarizer", sku("GLAN_TAYLOR_PRISM"), catalog_version="2000-01-01.1")], [plane("OUT", (60.0, 0.0, 0.0), radius_mm=40.0)])
    scene, library = _scene(lower_project(doc, catalog=prisms()).request.project)
    gains = resonance.return_gains(scene, library, [633.0])[633.0]
    (fold,) = gains.solid_folds
    assert (fold.owner_id, fold.uncertified) == ("X", "SEVERAL_BODY_MEDIA") and gains.closed_return_screen == "POTENTIAL_RETURN"


def test_a_curved_face_cannot_hide_the_prisms_plane_returns():
    prism = _extruded(TRIANGLE, lambda _: "GLASS")
    cap = _doublet().surfaces[0]
    mixed = prism.model_copy(update={"surfaces": (*prism.surfaces, cap)})
    gains = _gains(ProjectSnapshot(components=(FEED, mixed), materials=(GLASS,)))
    (fold,) = gains.solid_folds
    assert fold.uncertified == "CURVED_FACE" and gains.closed_return_screen == "POTENTIAL_RETURN"
    assert all(gains.crossing_field(sid) == math.inf for sid in fold.surfaces)


def test_a_body_of_unknown_index_has_no_bound():
    """A prism whose glass has no index at the wavelength (its data end at 700 nm) gives the analysis no body index: a closed
    return with ``BODY_INDEX_UNKNOWN``. Before, it was passed over and its faces kept the counts that leave its folds out."""
    visible = ConstantIndexMaterial(material_id="VISIBLE", refractive_index=1.5168, valid_wavelength_nm=(400.0, 700.0),
                                    absorption_coefficient_per_mm=0.0)
    gains = _gains(ProjectSnapshot(components=(FEED, _extruded(TRIANGLE, lambda m: "VISIBLE")), materials=(visible,)))
    (fold,) = gains.solid_folds
    assert (fold.owner_id, fold.uncertified, fold.bounded) == ("P", "BODY_INDEX_UNKNOWN", False)
    assert gains.closed_return_screen == "POTENTIAL_RETURN"
