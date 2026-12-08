"""os-optics#201: the compiled elements a session keeps across lowerings (``local/compiled_cache.py``).

A declared element -- and each member of a ``COMPOUND`` unit apart -- is keyed by what its compilation reads (its own model
and the materials, coatings and member models that model names), never by the rest of the Project; the session keeps the
elements of earlier candidates within a bound, least recently used first out. What is reused is exactly what a fresh
compilation gives: every lowering here is compared with one made without any cache.
"""

from __future__ import annotations

import copy
import gc
import json
import random
import typing
from pathlib import Path

import pytest

from os_optics._vendor.shared_contracts.optical_design import ProjectSimulationModelV1
from os_optics.local import (CompiledElementCache, EvaluationSession, LocalRunError, evaluate_project, example_project,
                             load_public_catalog, lower_project, paraxial_analysis)
from os_optics.local.compiled_cache import AUTOMATIC_MINIMUM
from os_optics.local.configurations import lower_configurations

from declared_helpers import compound_model, cylinder, declared_component, declared_project
from local_helpers import catalog_document

ROOT = Path(__file__).resolve().parents[1]
#: A six-element double Gauss objective: component ``LENS``, the ``COMPOUND`` unit ``lens`` of the members L1, L2, STOP, L3
#: and L4 (models ``lens-L1`` ... ``lens-L4``, ``lens-STOP``; media N-SK16 and F2), lit by ``SRC``.
DOUBLE_GAUSS = ROOT / "benchmarks" / "evaluation" / "double_gauss" / "project.json"
MEMBERS = 5
#: The variable of the walks: the second radius of the first element (a model of one member).
MODEL, POINTER = "lens-L1", "/surfaces/1/radius_mm"
COUNTERS = ("compiled_elements", "reused_elements", "compiled_members", "reused_members", "evicted_elements")


def _double_gauss() -> dict:
    return json.loads(DOUBLE_GAUSS.read_text(encoding="utf-8"))


def _model(document: dict, model_id: str) -> dict:
    return next(m for m in document["optical_models"] if m["model_id"] == model_id)


def _edited(document: dict, model_id: str, pointer: str, edit: typing.Callable[[typing.Any], typing.Any]) -> dict:
    """A copy of ``document`` with the value at JSON pointer ``pointer`` of model ``model_id``'s ``model`` replaced by
    ``edit(value)`` (``set_optical_model_value``)."""

    out = copy.deepcopy(document)
    node: typing.Any = _model(out, model_id)["model"]
    *path, last = pointer.strip("/").split("/")
    for part in path:
        node = node[int(part)] if isinstance(node, list) else node[part]
    key = int(last) if isinstance(node, list) else last
    node[key] = edit(node[key])
    return out


def _scaled(document: dict, factor: float, model_id: str = MODEL, pointer: str = POINTER) -> dict:
    return _edited(document, model_id, pointer, lambda value: repr(float(value) * factor))


def _moved(document: dict, instance_id: str, dz_mm: float) -> dict:
    out = copy.deepcopy(document)
    component = next(c for c in out["components"] if c["instance_id"] == instance_id)
    component["nominal_pose"]["position_mm"][2] += dz_mm
    return out


def _counts(cache: CompiledElementCache | EvaluationSession) -> dict[str, int]:
    counts = cache.statistics() if isinstance(cache, EvaluationSession) else cache.counts()
    return {name: counts[name] for name in COUNTERS}


def _delta(before: dict[str, int], after: dict[str, int]) -> dict[str, int]:
    return {name: after[name] - before[name] for name in COUNTERS}


def _lowered(document: dict, cache: typing.Any = None, catalog: typing.Any = None) -> typing.Any:
    return lower_project(document, catalog, inspect_solids=False, compiled=cache)


def _same_request(a: typing.Any, b: typing.Any) -> bool:
    return a.engine_input_hash == b.engine_input_hash and a.request.model_dump_json() == b.request.model_dump_json()


# ------------------------------------------------------------------------------------------------ acceptance 1 and 2


def test_a_central_difference_walk_compiles_each_element_and_member_state_once():
    """base, +h, -h, base, +h: each distinct state of the unit and of its edited member is compiled once; the repeats take
    them from the session (``reused_elements``), and the other members are never compiled again (acceptance 1 and 2)."""

    base = _double_gauss()
    walk = [base, _scaled(base, 1.001), _scaled(base, 0.999), base, _scaled(base, 1.001)]
    session = EvaluationSession()
    deltas, results = [], []
    for candidate in walk:
        before = _counts(session)
        results.append(session.evaluate(candidate, outputs=("readings",)).result)
        deltas.append(_delta(before, _counts(session)))
    assert [d["compiled_elements"] for d in deltas] == [1, 1, 1, 0, 0]
    assert [d["reused_elements"] for d in deltas] == [0, 0, 0, 1, 1]
    assert [d["compiled_members"] for d in deltas] == [MEMBERS, 1, 1, 0, 0]
    assert [d["reused_members"] for d in deltas] == [0, MEMBERS - 1, MEMBERS - 1, 0, 0]
    assert all(d["evicted_elements"] == 0 for d in deltas)
    assert session.statistics()["held_elements"] == 1 + MEMBERS + 2 * 2  # (three units and the edited member's three states)
    # (a repeat is the same evaluation, and each state is the evaluation of a fresh session)
    assert results[3].model_dump(mode="json") == results[0].model_dump(mode="json")
    assert results[4].model_dump(mode="json") == results[1].model_dump(mode="json")
    for candidate, result in zip(walk[:3], results[:3], strict=True):
        assert result.manifest.result_hash == evaluate_project(candidate).result.manifest.result_hash


@pytest.fixture(scope="module")
def two_lenses() -> dict:
    """The beam expander with its two catalog lenses declared (models ``m1`` and ``m2``, one material and one coating)."""

    from os_optics.local import example_project_of_kind

    return declared_project(example_project_of_kind("beam_expander").payload(), catalog_document())


def test_a_walk_on_separate_declared_components_reuses_the_others(two_lenses):
    """Two declared components: editing one model's radius compiles that component alone; the other one's element is the
    very object compiled first (acceptance 2), and a candidate seen before (A, B, A) compiles nothing."""

    base = two_lenses
    plus, minus = _scaled(base, 1.001, "m1", "/surfaces/0/radius_mm"), _scaled(base, 0.999, "m1", "/surfaces/0/radius_mm")
    session = EvaluationSession()
    deltas, l2 = [], []
    for candidate in (base, plus, minus, base, plus):
        before = _counts(session)
        lowered = session.lowering(candidate, check_solids=False)
        deltas.append(_delta(before, _counts(session)))
        assert _same_request(lowered, _lowered(candidate))
        l2.append([element for key, element in session._compiled.items() if key[1] == "L2"])
    assert [d["compiled_elements"] for d in deltas] == [2, 1, 1, 0, 0]
    assert [d["reused_elements"] for d in deltas] == [0, 1, 1, 2, 2]
    assert all(d["compiled_members"] == d["reused_members"] == 0 for d in deltas)
    # (L2's compiled element is one object, held since the first lowering)
    assert all(len(held) == 1 and held[0] is l2[0][0] for held in l2)


@pytest.mark.parametrize("member", ["L2", "L3"])
def test_editing_one_model_recompiles_only_the_member_that_places_it(member):
    """Editing a radius of a member's model compiles that member again and assembles its unit again; every other member is
    taken from the store -- the same objects (acceptance 2)."""

    base = _double_gauss()
    cache = CompiledElementCache()
    first = _lowered(base, cache)
    others = {key: element for key, element in cache.items() if key[2] not in (None, member)}
    assert len(others) == MEMBERS - 1
    before = _counts(cache)
    edited = _scaled(base, 1.0005, f"lens-{member}", "/surfaces/0/radius_mm")
    second = _lowered(edited, cache)
    assert _delta(before, _counts(cache)) == {"compiled_elements": 1, "reused_elements": 0, "compiled_members": 1,
                                              "reused_members": MEMBERS - 1, "evicted_elements": 0}
    assert all(cache[key] is element for key, element in others.items())
    unit = second.elements[0]
    assert [m.member_id for m in unit.members] == ["L1", "L2", "STOP", "L3", "L4"]
    assert _same_request(second, _lowered(edited)) and not _same_request(first, second)


def test_a_model_placed_twice_recompiles_both_places(two_lenses):
    """One model placed by two components (and by two members of a unit): editing it compiles every place it is placed."""

    shared = copy.deepcopy(two_lenses)
    next(c for c in shared["components"] if c["instance_id"] == "L2")["optical_model_id"] = "m1"
    cache = CompiledElementCache()
    _lowered(shared, cache)
    before = _counts(cache)
    edited = _scaled(shared, 1.001, "m1", "/surfaces/0/radius_mm")
    assert _same_request(_lowered(edited, cache), _lowered(edited))
    assert _delta(before, _counts(cache))["compiled_elements"] == 2

    unit = _double_gauss()
    next(m for m in _model(unit, "lens")["model"]["members"] if m["member_id"] == "L4")["model_id"] = MODEL
    cache = CompiledElementCache()
    _lowered(unit, cache)
    before = _counts(cache)
    edited = _scaled(unit, 1.001)
    assert _same_request(_lowered(edited, cache), _lowered(edited))
    assert _delta(before, _counts(cache)) == {"compiled_elements": 1, "reused_elements": 0, "compiled_members": 2,
                                              "reused_members": MEMBERS - 2, "evicted_elements": 0}


# ------------------------------------------------------------------------------------------------ what a key depends on


def _with_unused_material(document: dict) -> dict:
    out = copy.deepcopy(document)
    unused = copy.deepcopy(next(m for m in out["model_materials"] if m["material_id"] == "F2"))
    unused["material_id"] = "UNUSED"
    out["model_materials"].append(unused)
    return out


def _with_coating_on_l3(document: dict, two_lenses: dict) -> dict:
    out = copy.deepcopy(document)
    out["model_coatings"] = copy.deepcopy(two_lenses["model_coatings"])
    model = _model(out, "lens-L3")["model"]
    model["surfaces"][0]["coating_id"] = out["model_coatings"][0]["coating_id"]
    model["valid_band_nm"] = {"min_nm": "400", "max_nm": "1100", "status": "DERIVED"}  # (within the coating's band)
    return out


def _sellmeier(document: dict, material_id: str, value: str) -> dict:
    out = copy.deepcopy(document)
    next(m for m in out["model_materials"] if m["material_id"] == material_id)["dispersion"]["b"][0] = value
    return out


def _coating_edit(document: dict) -> dict:
    out = copy.deepcopy(document)
    coating = out["model_coatings"][0]
    coating["display_name"] = f"{coating.get('display_name', '')} (edited)"
    return out


def _temperature(document: dict, value: str) -> dict:
    return {**copy.deepcopy(document), "environment": {"temperature_c": value}}


def _member_moved(document: dict, member_id: str, dz_mm: float) -> dict:
    out = copy.deepcopy(document)
    member = next(m for m in _model(out, "lens")["model"]["members"] if m["member_id"] == member_id)
    member["pose"]["position_mm"][2] += dz_mm
    return out


def _renamed(document: dict, model_id: str) -> dict:
    out = copy.deepcopy(document)
    _model(out, model_id)["display_name"] = "renamed member"
    return out


#: (case, how the base is made, the edit, (compiled_elements, compiled_members, reused_members) of the edited lowering).
INVALIDATIONS = {
    "material_of_two_members": (lambda d, _t: d, lambda d: _sellmeier(d, "F2", "1.346"), (1, 2, 3)),
    "material_of_every_lens": (lambda d, _t: d, lambda d: _sellmeier(d, "N-SK16", "1.3"), (1, 4, 1)),
    "material_no_model_names": (lambda d, _t: _with_unused_material(d), lambda d: _sellmeier(d, "UNUSED", "1.2"), (0, 0, 0)),
    "coating_of_one_member": (_with_coating_on_l3, _coating_edit, (1, 1, 4)),
    "environment_temperature": (lambda d, _t: d, lambda d: _temperature(d, "25"), (1, MEMBERS, 0)),
    "member_pose": (lambda d, _t: d, lambda d: _member_moved(d, "L4", 0.01), (1, 0, MEMBERS)),
    "component_pose": (lambda d, _t: d, lambda d: _moved(d, "LENS", 0.5), (0, 0, 0)),
    "member_display_name": (lambda d, _t: d, lambda d: _renamed(d, "lens-L2"), (1, 1, 4)),
}


@pytest.mark.parametrize("case", sorted(INVALIDATIONS))
def test_what_a_compiled_element_depends_on_invalidates_it(case, two_lenses):
    """Each input of a compilation, edited alone, compiles again exactly the elements and members that read it; anything
    else is taken from the store. The request equals one lowered without a cache, byte for byte."""

    make, edit, (elements, members, reused_members) = INVALIDATIONS[case]
    base = make(_double_gauss(), two_lenses)
    edited = edit(base)
    cache = CompiledElementCache()
    _lowered(base, cache)
    before = _counts(cache)
    lowered = _lowered(edited, cache)
    delta = _delta(before, _counts(cache))
    assert (delta["compiled_elements"], delta["compiled_members"], delta["reused_members"]) == (elements, members, reused_members)
    assert delta["reused_elements"] == 1 - elements
    assert _same_request(lowered, _lowered(edited))
    assert cache.unguarded == 0


def test_a_compilation_that_fails_is_never_kept(monkeypatch):
    """A member whose compilation fails is not kept, and neither is its unit; the members that compiled are (their keys
    do not depend on the failure), so the next lowering compiles the failed member and the unit alone."""

    from os_optics.local import lowering
    from os_optics.local.errors import LocalRunErrorCode, fail

    compile_declared = lowering.compile_declared
    failures = []

    def failing(instance_id, declared, resolver, *, where=None, member_id=None):
        if member_id == "L3" and not failures:
            failures.append(member_id)
            raise fail(LocalRunErrorCode.OPTICAL_MODEL_INVALID, "a compilation that fails (test)", where)
        return compile_declared(instance_id, declared, resolver, where=where, member_id=member_id)

    base = _double_gauss()
    cache = CompiledElementCache()
    monkeypatch.setattr(lowering, "compile_declared", failing)
    with pytest.raises(LocalRunError) as refused:
        _lowered(base, cache)
    assert [p.code.value for p in refused.value.problems] == ["OPTICAL_MODEL_INVALID"] and failures == ["L3"]
    assert sorted(key[2] for key in cache) == ["L1", "L2", "L4", "STOP"]  # (no unit, no L3)
    before = _counts(cache)
    assert _same_request(_lowered(base, cache), _lowered(base))
    assert _delta(before, _counts(cache)) == {"compiled_elements": 1, "reused_elements": 0, "compiled_members": 1,
                                              "reused_members": MEMBERS - 1, "evicted_elements": 0}


def test_configurations_share_their_elements():
    """Configurations move components: lowered through one session, each element is compiled once and each lowering
    equals the configured Project lowered on its own."""

    document = json.loads((ROOT / "tests" / "fixtures" / "configurations" / "zoom_35_70_105.json").read_text(encoding="utf-8"))
    session = EvaluationSession()
    lowerings = lower_configurations(document, session=session, check_solids=False)
    assert len(lowerings) == 3
    stats = session.statistics()
    assert stats["compiled_elements"] == 3 and stats["reused_elements"] == 6
    from os_optics.local import load_project

    loaded = load_project(document)
    for item in lowerings:
        assert _same_request(item.lowered, _lowered(loaded.configured(item.configuration_id)))


# ------------------------------------------------------------------------------------------------ acceptance 3: the bound


def test_the_cache_stays_within_its_bound_over_a_500_candidate_random_walk():
    """A seeded walk of 500 candidates (a random member's radius scaled, sometimes a return to an earlier candidate,
    sometimes the lens moved): after every lowering the store holds at most its bound, which stays the automatic one; the
    counters add up; a sample of the lowerings equals a lowering without a cache."""

    rng = random.Random(201)
    base = _double_gauss()
    lenses = ["lens-L1", "lens-L2", "lens-L3", "lens-L4"]
    cache = CompiledElementCache()
    seen: list[dict] = [base]
    candidate = base
    for step in range(500):
        roll = rng.random()
        if roll < 0.2:
            candidate = rng.choice(seen)
        elif roll < 0.3:
            candidate = _moved(candidate, "LENS", rng.uniform(-0.5, 0.5))
        else:
            candidate = _scaled(candidate, 1.0 + rng.uniform(-1e-3, 1e-3), rng.choice(lenses), "/surfaces/0/radius_mm")
            seen.append(candidate)
        lowered = _lowered(candidate, cache)
        assert len(cache) <= cache.bound and cache.counts()["held_elements"] == len(cache)
        if step % 50 == 0:
            assert _same_request(lowered, _lowered(candidate))
    counts = cache.counts()
    assert cache.bound == counts["compiled_cache_size"] == max(2 * (MEMBERS + 1), AUTOMATIC_MINIMUM)
    assert counts["evicted_elements"] > 0 and counts["held_elements"] == cache.bound
    assert counts["compiled_elements"] + counts["reused_elements"] == 500  # (one component element per lowering)
    assert counts["compiled_members"] + counts["reused_members"] == MEMBERS * counts["compiled_elements"]
    assert cache.unguarded == 0

    small = CompiledElementCache(8)
    for _step in range(40):
        candidate = _scaled(candidate, 1.0 + rng.uniform(-1e-3, 1e-3), rng.choice(lenses), "/surfaces/0/radius_mm")
        _lowered(candidate, small)
        assert len(small) <= 8 == small.bound


def test_compiled_cache_size_is_validated():
    for size in (-1, True, "8", 2.0):
        with pytest.raises(ValueError):
            EvaluationSession(compiled_cache_size=size)
    for size in (None, 0, 1, 64):
        assert EvaluationSession(compiled_cache_size=size).statistics()["compiled_cache_size"] == (
            AUTOMATIC_MINIMUM if size is None else size)


# ------------------------------------------------------------------------------------------------ acceptance 4: identity


def test_a_cache_on_and_a_cache_off_evaluation_are_byte_for_byte_equal(tmp_path):
    """One walk evaluated completely by a session that keeps its compiled elements and by one that keeps none
    (``compiled_cache_size=0``): every Engine request, input hash, result and run file is the same bytes."""

    base = _double_gauss()
    walk = [base, _scaled(base, 1.001), _scaled(base, 0.999), base, _scaled(base, 1.001), _moved(base, "LENS", 0.25),
            _sellmeier(base, "F2", "1.346")]
    on, off = EvaluationSession(), EvaluationSession(compiled_cache_size=0)
    for index, candidate in enumerate(walk):
        a = on.evaluate(candidate, outputs=("complete",))
        b = off.evaluate(candidate, outputs=("complete",))
        assert a.request.model_dump_json() == b.request.model_dump_json() == _lowered(candidate).request.model_dump_json()
        assert a.engine_input_hash == b.engine_input_hash
        assert a.result.model_dump_json() == b.result.model_dump_json()
        written = [(tmp_path / f"{name}-{index}") for name in ("on", "off")]
        a.write_run(written[0])
        b.write_run(written[1])
        files = [sorted(p.relative_to(root) for p in root.rglob("*") if p.is_file()) for root in written]
        assert files[0] == files[1] and files[0]
        for name in files[0]:
            assert (written[0] / name).read_bytes() == (written[1] / name).read_bytes(), name
    stats = off.statistics()
    assert stats["compiled_cache_size"] == stats["held_elements"] == stats["reused_elements"] == stats["reused_members"] == 0
    assert stats["compiled_elements"] == len(walk) and stats["compiled_members"] == MEMBERS * len(walk)
    assert on.statistics()["reused_elements"] == 3  # (base, +h and the moved lens)


def test_negative_zero_member_poses_are_not_shared():
    """A member at -0.0 is another input than one at 0.0 (the placed surfaces keep the sign): the units are two entries,
    and each request is the one lowered without a cache."""

    base = _double_gauss()
    negative = copy.deepcopy(base)
    next(m for m in _model(negative, "lens")["model"]["members"] if m["member_id"] == "L1")["pose"]["position_mm"][0] = -0.0
    cache = CompiledElementCache()
    for document in (base, negative):
        assert _same_request(_lowered(document, cache), _lowered(document))
    assert sum(1 for key in cache if key[2] is None) == 2


def _kind_projects() -> list[tuple[str, dict]]:
    """Projects that declare every model kind: each native library class placed in a Project, a facet solid (alone and as
    a unit's member) and a nonlinear crystal."""

    from os_optics.native_library import add_to_project, build_native_model
    from test_facet_solid_project import _corner_cube_design
    from test_native_library import ALL_CLASSES, empty_project
    from test_nonlinear_crystal_project import _design as _nonlinear_design

    projects = [(class_id, add_to_project(empty_project(), build_native_model(class_id, parameters), instance_id="X1",
                                          position_mm=(10, 0, 0))) for class_id, parameters in sorted(ALL_CLASSES.items())]
    facets = _corner_cube_design()
    unit = compound_model("UNIT", [("M1", "CC", (0.0, 5.0, 0.0), (1.0, 0.0, 0.0, 0.0))], cylinder("80", "-60", "60"))
    in_unit = {**facets, "optical_models": [facets["optical_models"][0], unit],
               "components": [facets["components"][0], declared_component("U", "prism", "UNIT", quaternion=(1.0, 0.0, 0.0, 0.0))]}
    return [*projects, ("facet_solid", facets), ("facet_solid_member", in_unit), ("nonlinear_crystal", _nonlinear_design())]


def test_every_model_kind_compiles_inside_its_key():
    """The key-completeness guard: compiling any model kind reads no material, coating or model its key does not name, so
    every declared element and member compiled is kept (a future kind that reads another reference is compiled every time
    instead -- and fails here)."""

    from os_optics.local import load_project

    kinds: set[str] = set()
    for name, document in _kind_projects():
        cache = CompiledElementCache()
        lowered = lower_project(document, inspect_solids=False, compiled=cache, require_pattern_files=False)
        assert cache.unguarded == 0, name
        counts = cache.counts()
        assert counts["held_elements"] == counts["compiled_elements"] + counts["compiled_members"] > 0, name
        assert _same_request(lowered, lower_project(document, inspect_solids=False, require_pattern_files=False)), name
        kinds.update(m.model.model_kind for m in load_project(document).optical_models or ())
    declared = {typing.get_args(cls.model_fields["model_kind"].annotation)[0]
                for cls in typing.get_args(typing.get_args(ProjectSimulationModelV1)[0])}
    assert kinds == declared


def test_a_product_entry_keeps_its_catalog_alive():
    """A catalog product's entry names its catalog by identity and holds it: the object is not collected (so its id cannot
    be taken by another catalog) while the entry exists, and another catalog object never takes the entry."""

    import weakref

    cache = CompiledElementCache()
    catalog = load_public_catalog(catalog_document()).model_copy(deep=True)
    document = example_project(catalog)
    _lowered(document, catalog=catalog, cache=cache)
    (key,) = cache
    held = weakref.ref(catalog)
    del catalog
    gc.collect()
    assert held() is not None and key[4].value is held()
    other = held().model_copy(deep=True)
    before = _counts(cache)
    _lowered(document, catalog=other, cache=cache)
    assert _delta(before, _counts(cache))["compiled_elements"] == 1 and len(cache) == 2
    del cache, key
    gc.collect()
    assert held() is None  # (the cache was what held it)


def test_a_plain_dictionary_keeps_the_latest_lowering_rule():
    """``compiled=`` given a dictionary: it holds the entries of the latest lowering (the unit and its members), so a
    candidate before the latest compiles again."""

    base, plus = _double_gauss(), _scaled(_double_gauss(), 1.001)
    cache: dict = {}
    _lowered(base, cache)
    first = dict(cache)
    assert len(first) == 1 + MEMBERS
    _lowered(plus, cache)
    assert len(cache) == 1 + MEMBERS and len(set(cache) & set(first)) == MEMBERS - 1  # (the unchanged members are reused)
    assert all(cache[key] is first[key] for key in set(cache) & set(first))
    assert _same_request(_lowered(base, cache), _lowered(base))
    assert cache.keys() == first.keys() and all(cache[key] is not first[key] for key in first if key[2] in (None, "L1"))


def test_a_paraxial_analysis_through_the_session_compiles_only_the_edited_member():
    base = _double_gauss()
    request = {"components": ["LENS"], "wavelength_nm": 587.6}
    session = EvaluationSession()
    session.evaluate(base, outputs=("readings",))
    before = _counts(session)
    assert session.paraxial_analysis(base, request) == paraxial_analysis(base, request)
    assert _delta(before, _counts(session))["reused_elements"] == 1
    plus = _scaled(base, 1.001)
    before = _counts(session)
    assert session.paraxial_analysis(plus, request) == paraxial_analysis(plus, request)
    assert _delta(before, _counts(session)) == {"compiled_elements": 1, "reused_elements": 0, "compiled_members": 1,
                                                "reused_members": MEMBERS - 1, "evicted_elements": 0}
    before = _counts(session)
    session.evaluate(plus, outputs=("readings",))
    assert _delta(before, _counts(session))["reused_elements"] == 1
