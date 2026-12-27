"""Catalog-bound flat optics use the reviewed contacts, the actual substrate and a single native anchor."""

from copy import deepcopy
from dataclasses import replace
from decimal import Decimal
from hashlib import sha256
import json

import pytest
import derive_helpers as h
from test_component_interface import _case, _library
from test_component_micro import MOUNT, inputs as inputs
from test_component_stack_screen import _stack
from test_iris_kernel import BOARD, FORK, HOLDER, POST
from test_plan_lens_seat import packed
from test_post_joint import _joint, _update

from os_optics import assembly_plan as ap
from os_optics.assembly_plan import component_interface, project_fit
from os_optics.assembly_plan.component_trials import ComponentTrials, LIBRARY, TrialError, encode
from os_optics.assembly_plan.composition import CompositionPlanner, LIBRARY as INPUTS
from os_optics.assembly_plan.composition_layout import Layout


def _sha(raw):
    return sha256(raw).hexdigest()


def _project():
    project = h.with_hwp(h.project())
    project["components"][-1]["retained_dofs"] = []
    return project


def _plate(diameter, thickness):
    doc = json.loads(h.OPTICAL_FIXTURE.read_bytes())
    plate = next(p for p in doc["products"] if p["optical_sku"] == h.HWP)
    plate["design_geometry"].update(diameter_mm=str(diameter), z_max_mm=str(thickness))
    plate["specifications"]["outer_diameter_mm"]["value"] = str(diameter)
    plate["specifications"]["thickness_mm"]["value"] = str(thickness)
    plate["specifications"]["clear_aperture_diameter_mm"]["value"] = "18"
    plate["simulation_models"][0].update(edge_radius_mm=str(Decimal(str(diameter)) / 2), clear_radius_mm="9")
    return encode(doc)


def _trials(fixture, optics):
    mechanical, sku, doc = fixture()
    doc["optical_sha256"] = _sha(optics)
    raw = encode(doc)
    return ComponentTrials(mechanical, optics, raw, trusted_sha256=_sha(raw)), sku


def test_opposed_pair_recomputed_and_reopened_from_an_immutable_project():
    trials, sku = _trials(_library, _plate(30, 3))
    project = _project()
    previous = deepcopy(project)
    trial = trials.solve(sku, "test")
    assert trials.project_target(sku, "test") == dict(role="optic", source="catalog", instance_required=True)
    snapshot = trials.solve(sku, "test", project=project, instance="HWP", place=True)
    assert snapshot["case"]["request"]["thickness_mm"] == 3
    assert snapshot["case"]["reference"]["request"] == trial["case"]["request"]
    assert snapshot["external_project"]["centre_offset_mm"] == 1.5
    assert snapshot["result"]["fit"]["recess_each_mm"] == 2
    assert snapshot["result"]["placement"]["bodies"][0]["sku"] == h.HWP
    assert snapshot["result"]["design_bom"]["parts"][-1]["sku"] == h.HWP
    assert snapshot["status"] == "INCOMPLETE" and snapshot["purchase_bom"] == []
    assert trials.reopen(snapshot, project=project) == snapshot
    assert previous == project and trials.solve(sku, "test") == trial
    with pytest.raises(TrialError, match="PROJECT_THICKNESS_CONFLICT"):
        trials.solve(sku, "test", project=project, instance="HWP", place=True, thickness_mm=2)
    with pytest.raises(TrialError, match="REQUEST_CONFLICT"):
        trials.solve(sku, "test", project=project, instance="HWP", request=trial["case"]["request"])
    project["components"][-1]["nominal_pose"]["position_mm"][0] += 1
    with pytest.raises(TrialError, match="STALE_COMPONENT_TRIAL"):
        trials.reopen(snapshot, project=project)


def test_assumed_stack_derives_occupancy_without_inventing_a_stop_or_host_pose():
    trials, sku = _trials(_stack, _plate(20, 5))
    result = trials.solve(sku, "test", project=_project(), instance="HWP", place=True)["result"]
    assert result["fit"]["required_span_mm"] == 8
    assert "span_mm" not in result["fit"]
    assert result["placement"]["frame"] == "DISC_CENTER"
    assert "ADAPTER_SEATING_UNVERIFIED" in result["placement"]["warnings"]


@pytest.mark.parametrize("d,t,error", [(25.4, 4, "SIZE_MISMATCH"), (30, 7.01, "AXIAL_OVERRUN")])
def test_pair_does_not_extend_the_tested_diameter_or_clearance(d, t, error):
    trials, sku = _trials(_library, _plate(d, t))
    with pytest.raises(ValueError, match=error):
        trials.solve(sku, "test", project=_project(), instance="HWP", place=True)


def test_reference_contacts_are_fixed_and_curved_lenses_cannot_substitute_for_plates():
    entry = dict(kind="reference_disc")
    case = _case(dict(diameter_mm=25.4, thickness_mm=2), dict(contact_x_mm=[-1, 1]))
    args = (entry, case, _project())
    assert project_fit.bind_project(*args, "HWP", h.optical_catalog())[0] == case
    with pytest.raises(TrialError, match="CONTACT_PLANES_MISMATCH"):
        project_fit.bind_project(*args, "HWP", _plate(25.4, 1))
    with pytest.raises(TrialError, match="BARE_PARALLEL_PLATE_REQUIRED"):
        project_fit.bind_project(*args, "L1", h.optical_catalog())
    restricted = h.optical_catalog(**{h.HWP: {"opensci_mounting": "NOT_AVAILABLE"}})
    with pytest.raises(TrialError, match="OPTIC_MOUNTING_UNAVAILABLE"):
        project_fit.bind_project(*args, "HWP", restricted)
    for change in ({"commercial_readiness": "SIMULATION_ONLY"}, {"delivered_form": "HOUSED"}):
        blocked = h.optical_catalog(**{h.HWP: {"opensci_mounting": "NOT_AVAILABLE", **change}})
        with pytest.raises(TrialError, match="OPTIC_MOUNTING_UNAVAILABLE"):
            project_fit.bind_project(*args, "HWP", blocked, geometry_only=True)
    for kind in ("cube_relief", "self_centering"):
        with pytest.raises(TrialError, match="COMPONENT_HAS_NO_PROJECT_TARGET"):
            project_fit.bind_project(dict(kind=kind), case, _project(), "HWP", h.optical_catalog())


def test_unreviewed_jaw_contact_is_only_a_conditional_placement():
    jaw = dict(
        diameter_min_mm=5, diameter_max_mm=35, optic_axis_origin_mm=[0, 0, 25], jaws=[dict(body_key=k) for k in "abc"]
    )
    part = dict(kind="MOUNT", mount_kind="SELF_CENTERING", self_centering=jaw)
    arms = {k: dict(stem_axial_mm=[3, 8], angle_deg=-5) for k in "abc"}
    facts = dict(diameter_mm=25.4, arms=arms, shoulder_x_mm=8, contact_thicknesses_mm=[4, 5])
    case = _case(dict(diameter_mm=25.4, thickness_mm=5), facts)
    entry = dict(kind="jaw_contact", sku="jaw", identity=part)
    bound, pin = project_fit.bind_project(entry, case, _project(), "HWP", h.optical_catalog())
    with pytest.raises(ValueError, match="UNREVIEWED_CONTACT"):
        component_interface.solve(entry, bound, {}, optic=pin)
    result = component_interface.solve(entry, bound, {}, place=True, optic=pin)
    assert result["fit"]["remaining_mm"] == 3
    assert "JAW_CONTACT_UNVERIFIED" in result["placement"]["warnings"]


def _planner(inputs, tmp_path, *, restricted=False):
    doc = json.loads(inputs[0])
    mount = next(i for i in doc["identities"] if i["opensci_sku"] == MOUNT)
    doc["identities"].remove(mount)
    mount["post_thread"] = "M4"
    post = next(i for i in doc["identities"] if i["opensci_sku"] == POST)
    joint = _joint("STOCK")
    _update(joint, "identity", **mount)
    _update(joint, "post", **post)
    joint["evidence"].update(stock_projection_mm=8, stock_insert_mm=4, gauge_depth_mm=8)
    catalog = h.optical_catalog(**{h.HWP: {"opensci_mounting": "NOT_AVAILABLE"}}) if restricted else h.optical_catalog()
    base, optical = packed(doc), encode(catalog.model_dump(mode="json", by_alias=True, exclude_none=True))
    request = dict(diameter_mm=25.4, thickness_mm=6, ring="supplied", washer_mm=0)
    case = _case(request, dict(ring="supplied"))
    entry = dict(sku=MOUNT, kind="flat_seat", identity=mount, cases=[case])
    pins = dict(mechanical_sha256=_sha(base), optical_sha256=_sha(optical))
    library = encode(dict(schema=LIBRARY, schema_version="1.0", entries=[entry], **pins))
    support = dict(post_sku=POST, holder_sku=HOLDER, fork_sku=FORK, slot_offset_mm=25, insertion_mm=25)
    recipe = dict(kind="post", sku=MOUNT, case="test", support=support, joint=joint, missing=[], grid=[5, 6])
    raw = encode(dict(schema=INPUTS, schema_version="1.0", bindings=pins, libraries={_sha(library): library.decode()},
                      recipes={"plate": recipe}))
    plan = tmp_path / "native"
    ap.derive_plan(_project(), mechanical=[base], catalog=catalog, out_dir=plan, options={"beam_height_mm": 120})
    return CompositionPlanner(base, optical, raw, trusted_sha256=_sha(raw), plan=plan)


def test_board_reuses_native_plate_origin_and_recomputes_insertion_and_free_grid(inputs, tmp_path):
    planner = _planner(inputs, tmp_path)
    request = dict(board_sku=BOARD, groups=[dict(id="seat", choices=[dict(recipe="plate", instance="HWP")])],
                   base_digest=planner.pins["base_digest"])
    result = planner.solve(request)
    group = result["groups"]["seat"]
    assert group["insertion_mm"] == 30 and group["effective_case"]["request"]["thickness_mm"] == 2
    rows = result["design_bom"]["parts"]
    plate, = (i for i in rows if i["sku"] == h.HWP)
    mount, = (i for i in rows if i["sku"] == MOUNT)
    assert plate["pose"] == group["external_project"]["pose"]
    assert plate["parent"] == mount["id"] and not any(r["role"] == "FLAT_DISC" for r in rows)
    # This optic's design origin is on the front face. The rear face sits at the shoulder, x = 4.
    assert mount["pose"]["position_mm"][0] + 4 == plate["pose"]["position_mm"][0] + 2
    assert planner.reopen(result) == result
    request["groups"][0]["choices"][0]["grid"] = group["grid"]
    with pytest.raises(TrialError) as occupied:
        planner.solve(dict(request, occupied=[group["grid"]]))
    assert occupied.value.details["failures"][0]["reason"] == "BOARD_HOLE_OCCUPIED"


def test_geometry_preview_must_be_explicit_for_an_unmounted_product_and_survive_replay(inputs, tmp_path):
    planner = _planner(inputs, tmp_path, restricted=True)
    engine = planner.component(MOUNT)
    project = _project()
    with pytest.raises(TrialError, match="OPTIC_MOUNTING_UNAVAILABLE"):
        engine.solve(MOUNT, "test", project=project, instance="HWP", place=True)
    trial = engine.solve(MOUNT, "test", project=project, instance="HWP", place=True, geometry_only=True)
    assert trial["external_project"]["opensci_mounting"] == "NOT_AVAILABLE"
    assert trial["result"]["design_bom"]["parts"][-1]["source"] == "geometry_only"
    assert trial["result"]["geometry_only"] is True and not trial["purchase_bom"]
    assert engine.reopen(trial, project=project) == trial
    choice = dict(recipe="plate", instance="HWP")
    req = dict(board_sku=BOARD, groups=[dict(id="seat", choices=[choice])], base_digest=planner.pins["base_digest"])
    with pytest.raises(TrialError) as refused:
        planner.solve(req)
    assert refused.value.details["failures"][0]["reason"] == "OPTIC_MOUNTING_UNAVAILABLE"
    choice["approve"] = ["GEOMETRY_ONLY"]
    result = planner.solve(req)
    assert result["groups"]["seat"]["scope"] == "GEOMETRY_ONLY"
    assert planner.reopen(result) == result


def test_holder_reselection_is_opt_in_and_leaves_post_fork_and_failed_holes_alone(inputs, tmp_path):
    planner = _planner(inputs, tmp_path)
    holder = planner.catalog.member(HOLDER)
    second = replace(holder, identity=HOLDER + "-ALT", height_mm=45)
    third = replace(holder, identity=HOLDER + "-LOW", height_mm=40)
    planner.catalog = replace(planner.catalog, holders=(holder, second, third))
    layout = Layout(planner, planner.catalog.member(BOARD), {})
    support = dict(post_sku=POST, holder_sku=HOLDER, fork_sku=FORK, insertion_mm=20)

    def seat(draft, parts, depth):
        assert parts["post_sku"] == POST and parts["fork_sku"] == FORK
        assert parts["insertion_mm"] == depth
        draft.claim(parts["holder_sku"], [[1, 1]])
        if parts["holder_sku"] == second.identity:
            raise TrialError("INTER_GROUP_COLLISION")
        return dict(insertion_mm=depth)

    # The stock holder would need 50 mm insertion. The reviewed post limits it to 45.
    with pytest.raises(TrialError, match="INCOMPATIBLE_SUPPORT"):
        project_fit.with_holder(planner, layout, {}, support, 75, seat)
    choice = dict(approve=["RESELECT_SUPPORT"])
    selected = project_fit.with_holder(planner, layout, choice, support, 75, seat)
    assert selected == dict(holder_sku=third.identity, reference_holder_sku=HOLDER,
                            holder_reselected=True, insertion_mm=40)
    assert layout.holes[1, 1] == third.identity
    assert support["holder_sku"] == HOLDER and support["insertion_mm"] == 20
