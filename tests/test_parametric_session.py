"""``ParametricSession`` (os-optics#203 step 2): a candidate's evaluation equals ``EvaluationSession.evaluate`` of the edited
Project -- the same Project, Engine input hash and values, bit for bit -- whichever path it takes: a pose-only candidate is
lowered by moving poses (no lowering, no compilation), any other is the edited Project read, validated and lowered; a
lowering the poses enter otherwise falls back to the full path; variables and values are refused with their codes."""

from __future__ import annotations

import copy
import json
import random
from dataclasses import fields
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from os_optics.local import (EXAMPLE_KINDS, AddressError, EvaluationSession, LocalRunError, ParametricError, ParametricSession,
                             evaluate_project, example_project, example_project_of_kind, load_project, lower_project)
from os_optics.local.lowering import REPOSE_DETECTION, LoweredProject, repose_refusal, reposed_lowering, solid_check
from os_optics.local.project_address import set_value

from declared_helpers import declared_project
from local_helpers import catalog_document, plane, project, source

OUTPUTS = ("readings", "requirements", "solid_check")
RADIUS = "optical_models/m1/model/surfaces/S1/radius_mm"
WAVELENGTH = "components/SRC/source_model/wavelength_nm"
TOLERANCE = "targets/expanded_waist/tolerance_rel"
VARIABLES = {"r": RADIUS, "l2x": {"pose_of": "L2", "axis": "x"}, "outx": {"pose_of": "output", "axis": "x"}, "wl": WAVELENGTH,
             "tol": TOLERANCE}


def _expander() -> tuple[dict, dict]:
    """A Keplerian expander of declared lenses (models m1, m2; components SRC, L1, L2; plane ``output``) and its catalog."""

    catalog = catalog_document()
    return declared_project(example_project_of_kind("beam_expander", catalog=catalog).payload(), catalog), catalog


def _fingerprint(ev) -> dict:
    """Everything a candidate's evaluation states, as text (floats through their repr: bit for bit)."""

    return {"engine_input_hash": ev.engine_input_hash, "project": json.dumps(ev.project.payload()), "identity": ev.identity,
            "result": json.dumps(ev.result.model_dump(mode="json")), "requirements": json.dumps(ev.requirements()),
            "scope": json.dumps([i.as_dict() for i in ev.model_scope_issues]),
            "solids": json.dumps(None if ev.optical_solids is None else ev.optical_solids.as_dict()), "status": ev.status,
            "describe_scope": json.dumps(ev.describe_scope()),
            "ray_paths": ev.ray_paths}


def _edited(document: dict, values: dict) -> dict:
    """The reference edit, independent of the session: each value written as a caller writes it (a decimal member as the
    ``repr`` of the float, the Project storing its canonical decimal; a number member as the float), one ``set_value`` each."""

    payload = load_project(document).payload()
    for name, spec in VARIABLES.items():
        if isinstance(spec, dict):
            holder = "components" if spec["pose_of"] == "L2" else "observations"
            field = "nominal_pose" if holder == "components" else "pose"
            address = f"{holder}/{spec['pose_of']}/{field}/position_mm/{'xyz'.index(spec['axis'])}"
            payload = set_value(payload, address, float(values[name]))
        elif spec == RADIUS:
            payload = set_value(payload, spec, repr(float(values[name])))
        else:
            payload = set_value(payload, spec, float(values[name]))
    return payload


def _candidates(nominal: dict, count: int, seed: int) -> list[dict]:
    """``count`` candidates about ``nominal``: each perturbs a random non-empty subset of the variables by up to 0.5 %, about
    four in ten move only positions from the candidate before, and three repeat the one before exactly."""

    rng = random.Random(seed)
    out = [dict(nominal)]
    repeats = set(rng.sample(range(1, count), 3))
    poses = ("l2x", "outx")
    while len(out) < count:
        previous = out[-1]
        if len(out) in repeats:
            out.append(dict(previous))
            continue
        if rng.random() < 0.4:
            moved = rng.sample(poses, rng.randint(1, 2))
            out.append({**previous, **{n: nominal[n] * (1.0 + rng.uniform(-0.005, 0.005)) for n in moved}})
            continue
        names = rng.sample(sorted(nominal), rng.randint(1, len(nominal)))
        out.append({**nominal, **{n: nominal[n] * (1.0 + rng.uniform(-0.005, 0.005)) for n in names}})
    return out


def test_parametric_session_equals_evaluation_session_over_50_random_candidates():
    document, catalog = _expander()
    ps = ParametricSession(document, VARIABLES, outputs=OUTPUTS, catalog=catalog)
    assert ps.variables["r"].decimal and ps.variables["r"].kind == "VALUE" and ps.variables["l2x"].kind == "POSE_POSITION"
    reference = EvaluationSession(catalog=catalog)
    candidates = _candidates(ps.nominal(), 50, 203)
    paths = {"lowered": 0, "reposed": 0, "identical": 0}
    for index, values in enumerate(candidates):
        before = dict(ps.statistics()["candidates"])
        ev = ps.evaluate(values)
        after = ps.statistics()["candidates"]
        paths[next(k for k in paths if after[k] != before[k])] += 1
        edited = _edited(document, values)
        assert ps.edited_payload(values) == load_project(edited).payload()
        mine = _fingerprint(ev)
        assert mine == _fingerprint(reference.evaluate(edited, outputs=OUTPUTS)), (index, values)
        if index % 10 == 0:
            assert mine == _fingerprint(evaluate_project(edited, outputs=OUTPUTS, catalog=catalog)), (index, values)
    # (every path was taken: full lowerings, pose-only candidates and exact repeats; mixed pose + prescription candidates
    # take the full path)
    assert paths["lowered"] >= 10 and paths["reposed"] >= 10 and paths["identical"] >= 3, paths
    stats = ps.statistics()
    assert stats["prepared"] == paths["lowered"] and stats["reposed"] == paths["reposed"] + paths["identical"]


def test_a_pose_only_candidate_runs_no_lowering():
    document, catalog = _expander()
    ps = ParametricSession(document, VARIABLES, outputs=OUTPUTS, catalog=catalog)
    x0 = ps.nominal()
    first = ps.evaluate(x0)
    counted = ("prepared", "compiled_elements", "reused_elements")

    def counts():
        stats = ps.statistics()
        return {k: stats[k] for k in (*counted, "reposed")}

    before = counts()
    moved_lens = ps.evaluate({**x0, "l2x": x0["l2x"] + 0.25})
    after = counts()
    assert {k: after[k] for k in counted} == {k: before[k] for k in counted} and after["reposed"] == before["reposed"] + 1
    # (the elements are the lowering's own objects; the optical solids are checked again and equal a fresh check)
    assert all(a is b for a, b in zip(moved_lens.lowered.elements, first.lowered.elements))
    assert "solid_check" in moved_lens.executed
    fresh = evaluate_project(ps.edited_payload({**x0, "l2x": x0["l2x"] + 0.25}), outputs=OUTPUTS, catalog=catalog)
    assert moved_lens.optical_solids.as_dict() == fresh.optical_solids.as_dict()
    assert moved_lens.engine_input_hash == fresh.engine_input_hash != first.engine_input_hash
    moved_plane = ps.evaluate({**x0, "l2x": x0["l2x"] + 0.25, "outx": x0["outx"] - 0.5})
    assert counts()["prepared"] == before["prepared"] and counts()["reposed"] == before["reposed"] + 2
    assert moved_plane.project.observations[0].pose.position_mm[0] == x0["outx"] - 0.5
    # (a prescription candidate is lowered: the edited Project read, validated and lowered by the session)
    ps.evaluate({**x0, "r": x0["r"] * 1.001})
    assert counts()["prepared"] == before["prepared"] + 1 and counts()["reposed"] == before["reposed"] + 2
    assert ps.statistics()["compiled_elements"] > before["compiled_elements"]


def test_an_identical_candidate_keeps_its_lowering_and_reads_the_products_again():
    document, catalog = _expander()
    ps = ParametricSession(document, VARIABLES, outputs=("readings", "requirements"), catalog=catalog)
    x0 = ps.nominal()
    first = ps.evaluate(x0)
    again = ps.evaluate(dict(x0))
    assert again.project is first.project and again.request is first.request
    assert {"beam_trace", "ray_paths", "model_scope"} <= set(again.reused) and "ray_paths" not in again.executed
    assert ps.statistics()["candidates"] == {"evaluated": 2, "lowered": 1, "reposed": 0, "identical": 1}
    assert _fingerprint(again) == _fingerprint(first)
    # (-0.0 is not 0.0: a VALUE written as -0.0 is another candidate, a position too)
    assert ps._written({**x0, "tol": -0.0}).key != ps._written({**x0, "tol": 0.0}).key


def test_reposed_lowering_equals_lower_project_for_every_example_kind():
    """The guard of ``reposed_lowering``: in every reference design, moving each component and each observation plane on all
    three axes gives what lowering the moved Project gives -- request, Engine input hash, optical solids, the compiled
    elements themselves and every other product -- or the design is refused for a reason it has."""

    catalog = catalog_document()
    checked = 0
    for kind in EXAMPLE_KINDS:
        base = example_project_of_kind(kind, catalog=catalog)
        compiled: dict = {}
        lowered = lower_project(base, catalog, check_solids=False, compiled=compiled)
        refusal = repose_refusal(base, lowered)
        if refusal is not None:
            pytest.fail(f"{kind}: {refusal}")  # (no reference design has samples, detection, budgets or FILE patterns)
        holders = [("components", c.instance_id) for c in base.components] + [("observations", o.observation_id) for o in base.observations]
        for holder, ident in holders:
            payload = base.payload()
            item = next(i for i in payload[holder] if i["instance_id" if holder == "components" else "observation_id"] == ident)
            pose = item["nominal_pose" if holder == "components" else "pose"]
            pose["position_mm"] = [p + 0.37 for p in pose["position_mm"]]
            moved = load_project(payload)
            expected = lower_project(moved, catalog, check_solids=False, compiled=compiled)
            got = reposed_lowering(lowered, moved, components=[ident] if holder == "components" else [],
                                   observations=[ident] if holder == "observations" else [])
            assert json.dumps(got.request.model_dump(mode="json")) == json.dumps(expected.request.model_dump(mode="json")), (kind, ident)
            assert got.engine_input_hash == expected.engine_input_hash != lowered.engine_input_hash, (kind, ident)
            assert got.solids is None
            assert solid_check(got.elements, moved, refuse=False).as_dict() == expected.solids.as_dict(), (kind, ident)
            assert all(a is b for a, b in zip(got.elements, expected.elements)) and len(got.elements) == len(expected.elements)
            for field in fields(LoweredProject):
                if field.name not in ("request", "engine_input_hash", "solids", "elements", "patterns"):
                    assert getattr(got, field.name) == getattr(expected, field.name), (kind, ident, field.name)
            checked += 1
    assert checked >= 3 * len(EXAMPLE_KINDS)


def test_evaluate_batch_equals_one_by_one_in_order():
    document, catalog = _expander()
    outputs = ("readings", "requirements")
    ps = ParametricSession(document, VARIABLES, outputs=outputs, catalog=catalog)
    x0 = ps.nominal()
    bent = {**x0, "r": x0["r"] * 1.002}
    candidates = [x0, {**bent, "outx": x0["outx"] + 0.3}, {**x0, "l2x": x0["l2x"] - 0.2}, bent, dict(x0),
                  {**x0, "wl": 781.0}, {**bent, "l2x": x0["l2x"] + 0.1}, {**x0, "outx": x0["outx"] - 0.4},
                  {**x0, "wl": 781.0, "outx": x0["outx"] + 0.2}, dict(bent), {**x0, "tol": 0.02}, dict(x0)]
    batch = ps.evaluate_batch(candidates)
    one_by_one = ParametricSession(document, VARIABLES, outputs=outputs, catalog=catalog)
    assert [_fingerprint(ev) for ev in batch] == [_fingerprint(one_by_one.evaluate(c)) for c in candidates]
    # (grouped: one lowering per distinct set of VALUE numbers, the rest by moving poses)
    assert ps.statistics()["candidates"]["lowered"] == 4 and ps.statistics()["prepared"] == 4


def test_evaluate_batch_holds_or_raises_a_refused_candidate():
    document, catalog = _expander()
    ps = ParametricSession(document, VARIABLES, outputs=("readings",), catalog=catalog)
    x0 = ps.nominal()
    broken = {**x0, "r": 1.0}  # (a radius far inside the lens's clear aperture: its sag is undefined there)
    with pytest.raises(LocalRunError):
        ps.evaluate(broken)
    held = ps.evaluate_batch([x0, broken, {**x0, "outx": x0["outx"] + 0.1}], return_exceptions=True)
    assert isinstance(held[1], LocalRunError) and held[1].problems
    assert held[2].engine_input_hash == evaluate_project(ps.edited_payload({**x0, "outx": x0["outx"] + 0.1}),
                                                         catalog=catalog).engine_input_hash
    with pytest.raises(LocalRunError):
        ps.evaluate_batch([x0, broken])
    # (the values are checked before anything runs, with or without return_exceptions)
    evaluated = ps.statistics()["candidates"]["evaluated"]
    with pytest.raises(ParametricError) as refused:
        ps.evaluate_batch([x0, {**x0, "r": float("nan")}], return_exceptions=True)
    assert refused.value.code == "VALUE_INVALID" and ps.statistics()["candidates"]["evaluated"] == evaluated


def test_a_lowering_the_poses_enter_otherwise_is_lowered_for_every_candidate():
    """A plane that states detection (the lowering completes it with the request) is never reposed: each candidate is the
    edited Project lowered in full, and equals its fresh evaluation."""

    char = {"kind": "DATASHEET", "reference": "photodiode datasheet rev B"}
    qe = {"rows": [{"wavelength_nm": 400.0, "qe": 0.8}, {"wavelength_nm": 900.0, "qe": 0.8}], "source": char}
    detector = {**plane("D", (40.0, 0.0, 0.0), radius_mm=20.0), "absorbing": True, "detection": {
        "detector": {"quantum_efficiency": qe, "electrical": {
            "bandwidth_Hz": 10000.0, "bandwidth_definition": "FIRST_ORDER_3DB", "dark_current_A": 1e-12, "load_resistance_ohm": 1e8,
            "temperature_K": 295.0, "source": char}}}}
    document = project([source(position=(-100.0, 0.0, 0.0), waist_mm=0.5, power_w=1e-6)], [detector])
    assert repose_refusal(load_project(document), lower_project(document)) == REPOSE_DETECTION
    ps = ParametricSession(document, {"d": {"pose_of": "D", "axis": "x"}}, outputs=("readings", "plane_bounds"))
    for x in (40.0, 41.5, 39.0):
        ev = ps.evaluate({"d": x})
        assert _fingerprint(ev) == _fingerprint(evaluate_project(ps.edited_payload({"d": x}), outputs=("readings", "plane_bounds")))
    assert ps.statistics()["candidates"]["lowered"] == 3 and ps.statistics()["reposed"] == 0


def test_another_catalog_given_to_the_session_lowers_the_next_candidate_again():
    document, catalog = _expander()
    ps = ParametricSession(document, VARIABLES, outputs=("readings",), catalog=catalog)
    x0 = ps.nominal()
    ps.evaluate(x0)
    other = copy.deepcopy(catalog)
    other["catalog_version"] = "2026-01-02.1"
    ps.session.catalog = other  # (another release: the session loads it and lowers the Project with it)
    ev = ps.evaluate({**x0, "outx": x0["outx"] + 0.1})
    assert ps.statistics()["candidates"] == {"evaluated": 2, "lowered": 2, "reposed": 0, "identical": 0}
    assert ev.catalog_version == "2026-01-02.1" and ev.identity["catalog_version"] == "2026-01-02.1"
    ps.session.model_kind = "SURFACE_SEQUENCE"
    ps.evaluate({**x0, "outx": x0["outx"] + 0.2})
    assert ps.statistics()["candidates"]["lowered"] == 3


def test_variables_are_resolved_once_and_refused_with_their_code():
    document, catalog = _expander()

    def refused(variables, project=document):
        with pytest.raises((ParametricError, AddressError)) as caught:
            ParametricSession(project, variables, catalog=catalog)
        return caught.value

    missing = refused({"r": "optical_models/m1/model/surfaces/S9/radius_mm"})
    assert isinstance(missing, AddressError) and missing.code == "ADDRESS_NOT_FOUND" and missing.candidates == ["S1", "S2"]
    read_only = refused({"r": "components/L1/model/surfaces/S1/radius_mm"})
    assert read_only.code == "ADDRESS_READ_ONLY" and read_only.candidates == [RADIUS]
    assert refused({"m": "optical_models/m1/model/model_kind"}).code == "VARIABLE_INVALID"
    assert refused({"b": "observations/output/absorbing"}).code == "VARIABLE_INVALID"
    duplicate = refused({"a": RADIUS, "b": "/" + RADIUS})
    assert duplicate.code == "DUPLICATE_ADDRESS" and duplicate.context["variables"] == ["a", "b"]
    same_pose = refused({"a": {"pose_of": "L2", "axis": "x"}, "b": "components/L2/nominal_pose/position_mm/0"})
    assert same_pose.code == "DUPLICATE_ADDRESS"
    assert refused({"p": {"pose_of": "L9", "axis": "x"}}).code == "VARIABLE_INVALID"
    assert refused({"p": {"pose_of": "L2", "axis": "w"}}).code == "VARIABLE_INVALID"
    assert refused({"p": {"pose_of": "L2", "axis": "x", "of": "observation"}}).code == "VARIABLE_INVALID"
    assert refused({"p": {"pose_of": "L2", "axis": "x", "angle": 1}}).code == "VARIABLE_INVALID"
    both = copy.deepcopy(document)
    both["observations"][0]["observation_id"] = "L2"
    both["targets"][0]["observation_id"] = "L2"
    assert refused({"p": {"pose_of": "L2", "axis": "x"}}, both).code == "VARIABLE_INVALID"
    assert ParametricSession(both, {"p": {"pose_of": "L2", "axis": "x", "of": "observation"}},
                             catalog=catalog).variables["p"].address == "observations/L2/pose/position_mm/0"
    configured = example_project().payload()
    configured["configurations"] = [{"configuration_id": "near", "observation_poses": [
        {"observation_id": "focal_plane", "pose": {"position_mm": [90.0, 0.0, 0.0], "quaternion_wxyz": [0.5, 0.5, 0.5, 0.5]}}]}]
    unsupported = refused({"x": {"pose_of": "focal_plane", "axis": "x"}}, configured)
    assert unsupported.code == "CONFIGURATIONS_UNSUPPORTED" and unsupported.context["configurations"] == ["near"]
    with pytest.raises(ParametricError) as session_args:
        ParametricSession(document, VARIABLES, catalog=catalog, session=EvaluationSession())
    assert session_args.value.code == "SESSION_ARGUMENTS"

    ps = ParametricSession(document, VARIABLES, catalog=catalog)
    x0 = ps.nominal()
    for values, code in (({**x0, "q": 1.0}, "VARIABLE_UNKNOWN"), ({k: v for k, v in x0.items() if k != "r"}, "VARIABLE_MISSING"),
                         ({**x0, "r": float("nan")}, "VALUE_INVALID"), ({**x0, "r": float("inf")}, "VALUE_INVALID"),
                         ({**x0, "r": True}, "VALUE_INVALID"), ({**x0, "r": "25.8"}, "VALUE_INVALID")):
        with pytest.raises(ParametricError) as caught:
            ps.evaluate(values)
        assert caught.value.code == code and caught.value.as_dict()["code"] == code
    assert ps.statistics()["candidates"]["evaluated"] == 0 and ps.statistics()["evaluations"] == 0
    as_float = ps.edited_payload({**x0, "r": 25.5, "tol": 0.25})
    assert ps.edited_payload({**x0, "r": np.float64(25.5), "tol": Decimal("0.25")}) == as_float
    assert ps.edited_payload({**x0, "r": np.int64(26)}) == ps.edited_payload({**x0, "r": 26.0})
    with pytest.raises(ParametricError) as numpy_bool:
        ps.edited_payload({**x0, "r": np.bool_(True)})
    assert numpy_bool.value.code == "VALUE_INVALID"


def test_an_integer_member_is_written_as_an_int_and_refuses_a_fraction():
    """An integer member (a count the Project types ``int``) is written as the ``int`` of an integral value, so its nominal
    value and every integral candidate evaluate as ``EvaluationSession`` evaluates the Project holding that int; a value
    with a fraction is ``VALUE_INVALID`` before anything runs."""

    document = example_project().payload()
    document["compute_budget"] = {"pupil_ring_count": 3}
    ps = ParametricSession(document, {"n": "compute_budget/pupil_ring_count"}, outputs=("readings",))
    assert ps.variables["n"].integer and not ps.variables["n"].decimal and ps.nominal() == {"n": 3.0}
    for value in (4, 4.0, np.int64(4), np.float32(4.0), Decimal("4.000")):
        budget = ps.edited_payload({"n": value})["compute_budget"]
        assert budget == {"pupil_ring_count": 4} and type(budget["pupil_ring_count"]) is int
    for value in (4.5, Decimal("4.5"), float("inf"), float("nan"), Decimal("NaN"), True):
        with pytest.raises(ParametricError) as caught:
            ps.edited_payload({"n": value})
        assert caught.value.code == "VALUE_INVALID"
    with pytest.raises(ParametricError) as refused:
        ps.evaluate_batch([{"n": 4}, {"n": 3.5}])
    assert refused.value.code == "VALUE_INVALID" and ps.statistics()["evaluations"] == 0
    for values in (ps.nominal(), {"n": 4}):
        edited = set_value(load_project(document).payload(), "compute_budget/pupil_ring_count", int(values["n"]))
        reference = EvaluationSession().evaluate(edited, outputs=("readings",))
        assert _fingerprint(ps.evaluate(values)) == _fingerprint(reference)
    # A float member holding a whole number stays a float member.
    assert not ParametricSession(document, {"x": {"pose_of": "SRC", "axis": "x"}}).variables["x"].integer


@pytest.mark.parametrize("value", [3.1e-06, -0.0, 1e-300, 31.3825470238, 25.8, -40.0, 1e22])
def test_a_decimal_member_is_written_as_the_document_holds_it(value):
    """A decimal-string member is written as the canonical decimal of the float: what the Project stores for the float and
    for its repr (the kit writes the repr)."""

    from pydantic import TypeAdapter

    from os_optics._vendor.shared_contracts.common.decimal_string import OpticalDecimal

    document, catalog = _expander()
    ps = ParametricSession(document, {"r": RADIUS}, catalog=catalog)
    (written,) = ps._written({"r": value}).values
    stored = TypeAdapter(OpticalDecimal)
    assert written == stored.validate_python(value) == stored.validate_python(repr(value))
    if abs(value) >= 9.0:  # (a radius the lens accepts: at least its clear radius)
        base = load_project(document).payload()
        as_repr = load_project(set_value(base, RADIUS, repr(value))).payload()
        as_number = load_project(set_value(base, RADIUS, value)).payload()
        assert as_repr == as_number == ps.document({"r": value}).payload() == ps.edited_payload({"r": value})


def _members(ps: ParametricSession) -> dict:
    stats = ps.statistics()
    return {k: stats[k] for k in ("compiled_elements", "reused_elements", "compiled_members", "reused_members",
                                  "inspected_bodies", "reused_bodies", "prepared", "reposed")}


def _delta(before: dict, after: dict) -> dict:
    return {k: after[k] - before[k] for k in before}


def test_a_prescription_candidate_compiles_through_the_session_cache():
    # (os-optics#201 with #203: a prescription variable compiles again only the element its model places; the session's
    # CompiledElementCache hands every other element back, and the statistics say so)
    document, catalog = _expander()
    ps = ParametricSession(document, VARIABLES, outputs=("readings",), catalog=catalog)
    x0 = ps.nominal()
    ps.evaluate(x0)
    before = _members(ps)
    values = {**x0, "r": x0["r"] * 0.999}
    ev = ps.evaluate(values)
    delta = _delta(before, _members(ps))
    # (m1 is L1's model: L1 compiled, L2 taken from the session; no compound member anywhere)
    assert {k: delta[k] for k in ("compiled_elements", "reused_elements", "compiled_members", "reused_members",
                                  "prepared", "reposed")} == {"compiled_elements": 1, "reused_elements": 1,
                                                              "compiled_members": 0, "reused_members": 0, "prepared": 1,
                                                              "reposed": 0}
    assert _fingerprint(ev) == _fingerprint(evaluate_project(ps.edited_payload(values), catalog=catalog))
    # (a wavelength or a target compiles nothing: every element is taken from the session)
    before = _members(ps)
    ps.evaluate({**values, "wl": 781.0, "tol": 0.02})
    delta = _delta(before, _members(ps))
    assert (delta["compiled_elements"], delta["reused_elements"], delta["prepared"]) == (0, 2, 1)
    # (back to the base point: both elements are still held, nothing compiles)
    before = _members(ps)
    ps.evaluate(x0)
    assert _delta(before, _members(ps))["compiled_elements"] == 0


#: The double Gauss benchmark: component ``LENS`` is the COMPOUND unit ``lens`` of five members (L1, L2, STOP, L3, L4).
DOUBLE_GAUSS = Path(__file__).resolve().parents[1] / "benchmarks" / "evaluation" / "double_gauss" / "project.json"
DG_MEMBERS = 5


def test_a_prescription_candidate_recompiles_only_the_member_its_model_places():
    document = json.loads(DOUBLE_GAUSS.read_text(encoding="utf-8"))
    ps = ParametricSession(document, {"r": "optical_models/lens-L1/model/surfaces/S1/radius_mm",
                                      "x": {"pose_of": "LENS", "axis": "x"}}, outputs=("readings", "solid_check"))
    x0 = ps.nominal()
    first = ps.evaluate(x0)
    before = _members(ps)
    values = {**x0, "r": x0["r"] + 0.1}
    ev = ps.evaluate(values)
    delta = _delta(before, _members(ps))
    # (lens-L1 is one member's model: that member compiles, the unit is assembled again from it and the four others)
    assert {k: delta[k] for k in ("compiled_elements", "reused_elements", "compiled_members", "reused_members",
                                  "prepared", "reposed")} == {"compiled_elements": 1, "reused_elements": 0,
                                                              "compiled_members": 1, "reused_members": DG_MEMBERS - 1,
                                                              "prepared": 1, "reposed": 0}
    # (the solid check inspects the edited member's body again and takes the others from the session)
    assert delta["inspected_bodies"] >= 1 and delta["reused_bodies"] >= DG_MEMBERS - 1
    fresh = evaluate_project(ps.edited_payload(values), outputs=("readings", "solid_check"))
    assert _fingerprint(ev) == _fingerprint(fresh)
    # (a pose-only candidate compiles and lowers nothing, and its solid check inspects no body again: every body is the
    # session's, only the checks between bodies and envelopes run)
    before = _members(ps)
    moved = ps.evaluate({**values, "x": x0["x"] + 0.1})
    delta = _delta(before, _members(ps))
    assert {k: delta[k] for k in ("compiled_elements", "reused_elements", "compiled_members", "reused_members",
                                  "inspected_bodies", "prepared", "reposed")} == {
        "compiled_elements": 0, "reused_elements": 0, "compiled_members": 0, "reused_members": 0, "inspected_bodies": 0,
        "prepared": 0, "reposed": 1}
    assert delta["reused_bodies"] > 0 and all(a is b for a, b in zip(moved.lowered.elements, ev.lowered.elements))
    fresh = evaluate_project(ps.edited_payload({**values, "x": x0["x"] + 0.1}), outputs=("readings", "solid_check"))
    assert _fingerprint(moved) == _fingerprint(fresh)
    assert first.optical_solids.as_dict() == evaluate_project(document, outputs=("solid_check",)).optical_solids.as_dict()


def test_an_identical_candidate_without_kept_elements_makes_the_ray_paths_again():
    # (compiled_cache_size=0: every lowering compiles new element objects, so the session's memo of the ray paths and
    # model-scope findings never meets them again; the outputs equal those of the first evaluation)
    document, catalog = _expander()
    session = EvaluationSession(catalog=catalog, compiled_cache_size=0)
    first = session.evaluate(copy.deepcopy(document), outputs=("readings", "requirements"))
    again = session.evaluate(copy.deepcopy(document), outputs=("readings", "requirements"))
    assert not any(a is b for a, b in zip(again.lowered.elements, first.lowered.elements))
    assert {"ray_paths", "model_scope"} <= set(again.executed) and not {"ray_paths", "model_scope"} & set(again.reused)
    assert _fingerprint(again) == _fingerprint(first)
    stats = session.statistics()
    assert stats["held_elements"] == stats["reused_elements"] == 0 and stats["executions"]["ray_paths"] == 2
    # (with the default bound the same candidate hands back the held elements and the memo answers)
    kept = EvaluationSession(catalog=catalog)
    kept.evaluate(copy.deepcopy(document), outputs=("readings", "requirements"))
    hit = kept.evaluate(copy.deepcopy(document), outputs=("readings", "requirements"))
    assert {"ray_paths", "model_scope"} <= set(hit.reused) and kept.statistics()["executions"]["ray_paths"] == 1
    assert _fingerprint(hit) == _fingerprint(first)
