"""Rigid optimization must preserve the original Plan and use the same checks on replay."""

from copy import deepcopy
import json

import pytest

from os_optics.cli_assembly_plan import write_proposal
from os_optics.assembly_plan.board_search import optimize
from os_optics.assembly_plan.component_trials import TrialError
from os_optics.assembly_plan.workflow import open_plan
from test_component_micro import inputs  # noqa: F401
from test_composition_clamp import inputs as clamp_inputs, laser_row as laser_row  # noqa: F401
from test_composition_support import package  # noqa: F401
from test_composition_target import _planner, _proposal


@pytest.fixture
def bench(tmp_path, package):  # noqa: F811
    p = _planner(tmp_path, package)
    return p, dict(composition=_proposal(p))


def _frame(p, dx=0, angle=0):
    x, y, z = p.native[0].frame.translation_mm
    return dict(translation_mm=[x + dx, y, z], yaw_deg=angle)


def test_branch_is_portable_and_replays_the_real_seat(tmp_path, bench):
    p, request = bench
    original = p.native[0]
    path = p.path
    before = {f: f.read_bytes() for f in path.rglob("*") if f.is_file()}
    request["frames"] = [_frame(p, dx=3, angle=90)]
    request["composition"]["check_openings"] = True
    expected = deepcopy(request)
    out = tmp_path / "result"
    result = write_proposal(p, request, out)
    assert result["selected"] == 0 and result["status"] == "INCOMPLETE"
    assert not result["attempts"][0]["unsupported"]
    assert before == {f: f.read_bytes() for f in path.rglob("*") if f.is_file()}
    assert request == expected == json.loads((out / "request.json").read_text(encoding="utf-8"))
    assert original == p.native[0] and p.path == path and p.pins["base_digest"] == original.content_digest
    plan = open_plan(out / "plan", catalog=p.optical, mechanical=p.sources)
    assert not plan.verify() and plan.head.parent_digest == original.content_digest
    assert plan.head.frame.yaw_deg == 90 and plan.project().content_hash() == p.native[1].project.content_hash()
    p.path = out / "plan"
    snapshot = json.loads((out / "composition.json").read_text(encoding="utf-8"))
    assert p.reopen(snapshot)["digest"] == result["digest"]
    assert snapshot["groups"]["extra"]["scope"] == "NOMINAL" and not snapshot["purchase_bom"]
    snapshot["request"]["groups"][0]["choices"][0]["approve"] = []
    with pytest.raises(TrialError, match="STALE_OR_INCONSISTENT_COMPOSITION"):
        p.reopen(snapshot)


def test_retry_budget_and_narrowest_displacement(bench):
    p, r = bench
    # The first frame requests an out-of-board hole. Another frame has no such requirement.
    r["frames"] = [_frame(p, 7), dict(_frame(p), clear_fixations=[[9000, 0]]), _frame(p, 1), _frame(p, 1)]
    with pytest.raises(TrialError, match="BOARD_SEARCH_BUDGET_EXHAUSTED") as error:
        optimize(p, dict(r, frame_budget=1))
    assert error.value.details["truncated"]
    result, snap = optimize(p, r)
    assert result["candidates"] == 3 and result["selected"] == 1
    assert result["attempts"][0]["rejected"] and not result["truncated"]
    assert snap["bindings"]["base_digest"] != result["base_digest"]
    assert result == optimize(p, r)[0]


def test_no_inferred_approval_or_silent_group_removal(bench):
    p, r = bench
    r["composition"]["groups"][0]["choices"][0]["approve"] = []
    with pytest.raises(TrialError, match="NO_FEASIBLE_BOARD_FRAME") as error:
        optimize(p, r)
    (attempt,) = error.value.details["attempts"]
    (failure,) = attempt["details"]["failures"]
    assert failure["group"] == "extra" and failure["reason"] == "APPROVAL_REQUIRED"


def test_plan_and_search_guardrails(bench):
    p, r = bench
    for patch, reason in (
        (dict(frames=[]), "FRAMES_REQUIRED"),
        (dict(frames=[dict(_frame(p), arbitrary=True)]), "INVALID_FRAME"),
        (dict(frame_budget=True), "INVALID_FRAME_BUDGET"),
        (dict(align_source=dict(group="extra", radius_mm=-1)), "INVALID_ALIGNMENT_RADIUS"),
        (dict(align_source=dict(group="extra", radius_mm=10)), "SINGLE_CLAMP_CHOICE_REQUIRED"),
        (dict(composition=dict(r["composition"], board_sku="OTHER")), "BOARD_LOCKED"),
        (dict(composition=dict(r["composition"], base_digest="0" * 64)), "STALE_BASE_PLAN"),
    ):
        with pytest.raises(TrialError, match=reason):
            optimize(p, dict(r, **patch))
    for out in (p.path, p.path / "nested"):
        with pytest.raises(TrialError, match="NEW_OUTPUT_DIRECTORY_REQUIRED"):
            write_proposal(p, r, out)


def test_joint_clamp_alignment_and_nearest_detector_with_a_shared_hole(tmp_path, clamp_inputs):  # noqa: F811
    from local_helpers import FIXTURE_CATALOG, PCV_FN50, element, plane, project, source
    from os_optics.assembly_plan import derive_plan
    from os_optics.assembly_plan.component_trials import encode
    from os_optics.assembly_plan.composition import CompositionPlanner, digest
    from os_optics.local import load_public_catalog
    from test_composition_clamp import BOARD
    from test_composition_support import sha
    from test_mechanical_detector_adapter import row
    from test_plan_component_catalog import stage_document
    from test_plan_embedded_collision import packed

    _, library = clamp_inputs
    doc, stage = stage_document()
    base, optical = packed(doc), FIXTURE_CATALOG.read_bytes()
    pins = dict(mechanical_sha256=sha(base), optical_sha256=sha(optical))
    entry = json.loads(next(iter(library["libraries"].values())))
    sub = encode(dict(entry, **pins))
    plate = row()
    plate["collision"] = dict(
        mode="screen",
        quality="reviewed",
        bounds_mm=[-33, -33, 0, 33, 33, 8],
        bodies=[dict(id="b0", kind="box", min_mm=[-33, -33, 0], max_mm=[33, 33, 8])],
    )
    sku = stage["opensci_sku"]
    library.update(bindings=pins, libraries={sha(sub): sub.decode()})
    library["recipes"]["detect"] = dict(
        kind="stage",
        sku=sku,
        adapter=plate,
        requires=["ADAPTER"],
        stage=dict(stage_sku=sku, payload=plate["opensci_sku"]),
    )
    model = project([source(position=(0, 0, 0)), element("L", "lens", PCV_FN50, (36, 0, 0))], [plane("T", (60, 0, 0))])
    path = tmp_path / "original"
    derive_plan(
        model, out_dir=path, catalog=load_public_catalog(optical), mechanical=[base], options=dict(beam_height_mm=87)
    )
    original = open_plan(path, catalog=load_public_catalog(optical), mechanical=[base])
    original.edit([dict(op="set_board", opensci_sku=BOARD, recentre=True)])
    p = CompositionPlanner(base, optical, encode(library), trusted_sha256=digest(library), plan=path)
    laser = dict(recipe="straight", holes=[[3, 3], [6, 3]], instance="SRC", approve=["SUPPORT_SPACER", "TEST_HOUSING"])

    def plate_at(x, y):
        return dict(recipe="detect", approve=["ADAPTER"], holes=[[x + i, y + j] for i in (0, 2) for j in (0, 2)])

    assembly = dict(
        board_sku=BOARD,
        base_digest=p.pins["base_digest"],
        stage_targets={"sensor": "T"},
        groups=[
            dict(id="laser", require_board=True, choices=[laser]),
            dict(id="sensor", choices=[plate_at(3, 3), plate_at(2, 7), plate_at(8, 7)]),
        ],
    )
    r = dict(
        align_source=dict(group="laser", radius_mm=6),
        composition=assembly,
        frames=[dict(translation_mm=[233, 93, 87], yaw_deg=0)],
    )
    report, snapshot = optimize(p, r)
    assert snapshot["groups"]["laser"]["placement"]["holes"] == [[3, 3], [6, 3]]
    assert snapshot["groups"]["sensor"]["choice"] == plate_at(8, 7)
    offset = snapshot["screening"]["detector_offsets"]["sensor"]
    assert offset["target_mm"] == [293, 87.5, 87] and offset["detector_attachment"] == "UNVERIFIED"
    assert report["ops"][0]["translation_mm"] == [233, 87.5, 87]
    assert snapshot["search"]["failures"][0]["reason"] == "HOLE_OCCUPIED"
    assembly["occupied"] = [[3, 3]]
    with pytest.raises(TrialError, match="NO_ALIGNED_FRAME"):
        optimize(p, r)
