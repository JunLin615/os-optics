"""A Project receiver uses its own terminal and coverage, never the independent reference spot."""

import json

import pytest

from local_helpers import ALONG_Y, FIXTURE_CATALOG, PCV_FN50, element, plane, project, source
from os_optics.assembly_plan import derive_plan
from os_optics.assembly_plan.component_trials import TrialError, encode
from os_optics.assembly_plan.composition import CompositionPlanner, LIBRARY
from os_optics.assembly_plan.composition_layout import Layout, read_pose
from os_optics.local import load_public_catalog
from test_component_micro import inputs as inputs
from test_component_stack_screen import _screen
from test_composition_support import sha
from test_iris_kernel import BOARD, POST
from test_plan_lens_seat import packed
from test_reference_screen import _package, _reject, _request

_APPROVE = ["REFERENCE_ASSEMBLY", "SUBSTITUTE_POST", "REFERENCE_CLAMP", "PROJECT_SCREEN"]


def _planner(tmp_path, inputs, *, height=140, extra_part=None, recipes=None):
    original = _package(inputs)
    doc = json.loads(inputs[0])
    doc["identities"] = [i for i in doc["identities"] if i["kind"] != "MOUNT"]
    # A conservative stock envelope extends just beyond the measured 5 mm tip.
    first = next(i for i in doc["identities"] if i["opensci_sku"] == POST)
    first["collision"]["bodies"][1].update(center_mm=[0, 0, 75.2505], height_mm=9.501)
    if extra_part:
        doc["identities"].append(extra_part)
        doc["identities"].sort(key=lambda i: i["opensci_sku"])
    base = packed(doc)
    optical = FIXTURE_CATALOG.read_bytes()
    pins = dict(mechanical_sha256=sha(base), optical_sha256=sha(optical))
    _, _, lib = _screen()
    sub = encode(dict(lib, **pins))
    raw = encode(dict(schema=LIBRARY, schema_version="1.0", bindings=pins,
                      libraries={sha(sub): sub.decode()}, recipes=original.recipes | (recipes or {})))
    model = project(
        [source(position=(0, -60, 0), quaternion=ALONG_Y), element("L", "lens", PCV_FN50, quaternion=ALONG_Y)],
        [dict(plane("T", (0, 60, 0), ALONG_Y, radius_mm=3), absorbing=True)],
    )
    path = tmp_path / "plan"
    (tmp_path / "inputs.json").write_bytes(raw)
    derive_plan(model, out_dir=path, catalog=load_public_catalog(optical), mechanical=[base],
                options={"beam_height_mm": height})
    return CompositionPlanner(base, optical, raw, trusted_sha256=sha(raw), plan=path)


def _bound(planner, **updates):
    fields = dict(observation="T", approve=list(_APPROVE)) | updates
    return dict(_request(**fields), board_sku=BOARD, base_digest=planner.pins["base_digest"])


def test_screen_follows_board_observation_with_a_real_hole_and_an_offset(tmp_path, inputs):
    planner = _planner(tmp_path, inputs)
    snapshot = planner.solve(_bound(planner, spot_yz_mm=[4, 5]))
    joined = snapshot["groups"]["panel"]
    assert joined["scope"] == "ASSUMED_REFERENCE"
    assert joined["coverage_diameter_mm"] == 6 and joined["edge_margin_mm"] == 29.5
    assert joined["insertion_mm"] == pytest.approx(35)
    assert snapshot["occupied"] == [dict(grid=joined["grid"], owner="panel")]
    items = {p["id"]: p for p in snapshot["design_bom"]["parts"]}
    frame = read_pose(items["panel.panel"]["pose"])
    assert frame.apply((-1.5, 4, 5)) == pytest.approx(joined["endpoint_mm"])
    assert frame.position == pytest.approx([x + d for x, d in zip(joined["endpoint_mm"], (4, 1.5, -5))])
    assert joined["receiver"]["front_mm"] == pytest.approx(frame.apply((-1.5, 0, 0)))
    assert joined["receiver"]["observation"] == "T"
    assert joined["receiver"] == items["panel.panel"]["receiver"]
    assert items["panel.panel"]["parent"] == "panel.fixture"
    assert items["panel.fixture"]["parent"] == "panel.post"
    assert items["panel.post"]["parent"] == "panel.holder"
    assert items["panel.holder"]["parent"] == snapshot["board"]
    assert not snapshot["screening"]["risks"] and not snapshot["purchase_bom"]
    assert planner.reopen(snapshot) == snapshot
    _reject(planner, dict(_bound(planner, grid=joined["grid"], spot_yz_mm=[4, 5]), occupied=[joined["grid"]]),
            "BOARD_HOLE_OCCUPIED")


def test_screen_does_not_use_the_standalone_spot_or_bypass_the_fixture(tmp_path, inputs):
    planner = _planner(tmp_path, inputs)
    _reject(planner, _bound(planner, approve=[*_APPROVE[:-1], "STANDALONE_SPOT"]), "APPROVAL_REQUIRED")
    _reject(planner, _bound(planner, target_endpoint_mm=[0, 0, 0]), "UNSUPPORTED_CHOICE")
    _reject(planner, _bound(planner, spot_yz_mm=[35, 0]), "SPOT_OUTSIDE_SCREEN")
    _reject(planner, _bound(planner, spot_yz_mm=[8, -24]), "FRONT_SHADOW_RISK")
    # Clears the original knob projections but touches the wider substitute clamp.
    _reject(planner, _bound(planner, spot_yz_mm=[-7, -27]), "FRONT_SHADOW_RISK")
    _reject(planner, _bound(planner, spot_yz_mm=[False, 0]), "INVALID_SCREEN_DIMENSIONS")


def test_only_the_incoming_terminal_ray_may_enter_the_panel(tmp_path, inputs):
    planner = _planner(tmp_path, inputs)
    request = _bound(planner, spot_yz_mm=[4, 5])
    state = Layout(planner, planner.catalog.member(BOARD), request)
    state.group = "panel"
    x, y, z = state.observation_points["T"]
    state.beams.append(("cross", (x + 20, y - 10, z), (x + 20, y + 10, z), ("other", "exit")))
    planner._place(state, request["groups"][0]["choices"][0])
    assert state.risks == [dict(code="BEAM_ENVELOPE_OVERLAP", item="panel.panel", beam="cross")]


@pytest.mark.parametrize("failure", [None, "STUD_THREAD_MISMATCH", "UNREVIEWED_STUD_PROJECTION"])
def test_substitute_screen_post_must_match_the_original_end(tmp_path, inputs, failure):
    post = next(i for i in json.loads(inputs[0])["identities"] if i["opensci_sku"] == POST)
    post.update(length_mm=50, opensci_sku=POST.replace("L75", "L50"))
    body, tip = post["collision"]["bodies"]
    body["max_mm"][2] -= 25
    # Same exposed projection, with a slightly different internal stud length.
    tip.update(center_mm=[0, 0, 50.25], height_mm=9.502)
    if failure == "STUD_THREAD_MISMATCH":
        post["top_thread"] = "M6"
    if failure == "UNREVIEWED_STUD_PROJECTION":
        tip["center_mm"][2] += 1
    planner = _planner(tmp_path, inputs, height=115, extra_part=post)
    _reject(planner, _bound(planner), "INCOMPATIBLE_SUPPORT")
    request = _bound(planner, approve=[*_APPROVE, "RESELECT_POST"])
    if failure:
        with pytest.raises(TrialError) as error:
            planner.solve(request)
        assert error.value.details["failures"][0]["details"]["failures"][0]["reason"] == failure
    else:
        result = planner.solve(request)["groups"]["panel"]
        assert result["post_sku"] == post["opensci_sku"]
        assert result["post_reselected"] and result["insertion_mm"] == pytest.approx(30)
