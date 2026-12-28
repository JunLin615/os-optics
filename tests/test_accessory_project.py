"""A real native plan supplies the aperture or catalog lens to nominal accessory cases."""

from copy import deepcopy
import json

import pytest

import derive_helpers as h
from local_helpers import PCX_F50, PCX_F100
from os_optics.assembly_plan.component_trials import LIBRARY, TrialError, encode, trial_document
from os_optics.assembly_plan.composition import LIBRARY as COMPOSITION, CompositionPlanner
from os_optics.assembly_plan.iris_plan import IrisPlanner
from os_optics.assembly_plan.mechanical import MechanicalSources
from os_optics.assembly_plan.tube_plan import TubePlanner
from os_optics.assembly_plan.workflow import derive_plan
from test_component_accessory import _case
from test_component_micro import MOUNT, inputs as support  # noqa: F401
from test_component_trials import _sha
from test_iris_kernel import BOARD
from test_mechanical_iris import SMALL, trial  # noqa: F401
from test_mechanical_lens_tube import TUBE_SKU, trial_doc  # noqa: F401
from test_mechanical_tube_clamp import CLAMP, trial as tube_trial  # noqa: F401
from test_plan_iris import inputs  # noqa: F401
from test_plan_lens_seat import packed

SHORT = "OS-MECH-TEST-POST-D12P7-L50"


@pytest.fixture
def package(support, inputs, tube_trial, trial_doc):  # noqa: F811
    # The native plan has no ordinary mount and leaves both Project targets in place as anchors.
    base = json.loads(support[0])
    base["identities"] = [i for i in base["identities"] if i["opensci_sku"] != MOUNT]
    shorter = deepcopy(next(i for i in base["identities"] if i["kind"] == "POST"))
    shorter.update(opensci_sku=SHORT, length_mm=50, display_name="Short test post")
    shorter["visual"][0]["length_mm"] = shorter["collision"]["bodies"][0]["max_mm"][2] = 50
    shorter["collision"]["bodies"][1]["center_mm"][2] = 52
    base["identities"].append(shorter)
    base["identities"].sort(key=lambda i: i["opensci_sku"])
    mechanical, optical = packed(base), h.OPTICAL_FIXTURE.read_bytes()
    raw, stop, fields = inputs
    iris = next(i for i in json.loads(raw)["identities"] if i["opensci_sku"] == SMALL)
    tube = next(i for i in trial_doc["identities"] if i["opensci_sku"] == TUBE_SKU)
    clamp = dict(tube_trial[2], clamp_inner_diameter_mm=30.5, centre_height_mm=25.4)
    for identity, lo, hi in (
        (iris, [-3, -13, 0], [3, 13, 26]),
        (tube, [0, -16, -16], [25.4, 16, 16]),
        (clamp, [-6, -22, 0], [6, 22, 47]),
    ):
        identity["collision"] = dict(
            mode="screen", quality="reviewed", bounds_mm=lo + hi,
            bodies=[dict(kind="box", id="b0", min_mm=lo, max_mm=hi)],
        )
    combined = trial_document(mechanical, [iris, tube, clamp])
    diaphragm = IrisPlanner(combined, encode(stop), "IR").derive(dict(fields, iris_sku=SMALL))
    planner = TubePlanner(combined, optical)
    req = {k: v for k, v in fields.items() if k.endswith("_sku")}
    req.update(optical_sku=PCX_F50, tube_sku=TUBE_SKU, clamp_sku=CLAMP, origin_mm=[112.5, 112.5, 117.6],
               center_mm=12.7, a_mm=3.)
    lens = planner.derive(planner.request(req))
    entries, recipes = [], {}
    for kind, identity, case in (
        ("iris", iris, _case(diaphragm, stop)),
        ("lens_tube", tube, _case(lens)),
        ("tube_clamp", clamp, _case(lens)),
    ):
        sku = identity["opensci_sku"]
        case.update(id="sample", conditions=["reference only"], optical_path_status="UNVERIFIED")
        case["request"]["hole"] = (diaphragm if kind == "iris" else lens)["placement"]["hole"]
        entries.append(dict(sku=sku, kind=kind, identity=identity, cases=[case]))
        recipes[kind] = dict(sku=sku, kind=kind, case="sample", requires=["CHANGE_STUD"], conditions=case["conditions"])
    pins = dict(mechanical_sha256=_sha(mechanical), optical_sha256=_sha(optical))
    library = encode(dict(schema=LIBRARY, schema_version="1.0", entries=entries, **pins))
    raw = encode(dict(schema=COMPOSITION, schema_version="1.0", bindings=pins,
                      libraries={_sha(library): library.decode()}, recipes=recipes))
    return mechanical, optical, raw


def _project(stop):
    model = deepcopy(stop["optical_models"][0])
    model["model"]["opening_radius_mm"] = "5"
    component = deepcopy(stop["components"][0])
    component["instance_id"] = "STOP"
    component["nominal_pose"]["position_mm"] = [75.0, 75.0, 0.0]
    project = h.project().payload()
    project["components"].append(component)
    project["optical_models"] = [model]
    return project


@pytest.fixture
def planner(package, inputs, tmp_path, request):  # noqa: F811
    mechanical, optical, raw = package
    path = tmp_path / "plan"
    derive_plan(_project(inputs[1]), out_dir=path, mechanical=MechanicalSources.of(mechanical), catalog=h.optical_catalog(),
                options=h.options(beam_height_mm=getattr(request, "param", 117.6)))
    return CompositionPlanner(mechanical, optical, raw, trusted_sha256=_sha(raw), plan=path)


def _group(key, recipe, instance, **args):
    choice = dict(recipe=recipe, instance=instance, approve=["CHANGE_STUD"]) | args
    return dict(id=key, choices=[choice], require_board=True)


def _request(planner, *groups):
    return dict(board_sku=BOARD, base_digest=planner.pins.get("base_digest"), groups=list(groups))


@pytest.mark.parametrize("recipe", ["lens_tube", "tube_clamp"])
def test_project_anchors_kept_once_with_actual_hardware_and_replay(planner, recipe):
    request = _request(planner, _group("stop", "iris", "STOP"), _group("lens", recipe, "L1"))
    result = planner.solve(request)
    lens, stop = result["groups"]["lens"], result["groups"]["stop"]
    assert lens["placement"]["optical_sku"] == PCX_F100
    assert stop["placement"]["opening_diameter_mm"] == 10
    assert lens["placement"]["fit"]["contact_status"] == "TWO_SIDED"
    assert stop["placement"]["optic_mm"] == [187.5, 187.5, 117.6]
    assert lens["placement"]["optic_mm"] == [112.5, 112.5, 117.6]
    items = result["design_bom"]["parts"]
    assert [i["sku"] for i in items if i["role"] == "OPTIC"] == [PCX_F100]
    assert sorted(i["sku"] for i in items if i["sku"] in (TUBE_SKU, CLAMP, SMALL)) == sorted([TUBE_SKU, CLAMP, SMALL])
    for group, instance, parent in ((lens, "L1", "lens.tube"), (stop, "STOP", "stop.iris")):
        target, = [i for i in items if i.get("project_instance") == instance]
        assert target["id"] == group["target"] and target["parent"] == parent
        assert group["external_project"]["instance"] == instance
        assert group["reference"]["conditions"] == ["reference only"] and not group.get("conditions")
        original = planner.native[0].item(target["id"])
        assert target["pose"] == original.placement.pose_in_lab.model_dump(mode="json")
        assert original.placement.support is None
    assert len(result["occupied"]) == 2
    assert result["purchase_bom"] == [] and result["physical_fit"] == "UNVERIFIED"
    assert planner.reopen(result) == result
    assert planner.scene(result).identity["composition_digest"] == result["digest"]


@pytest.mark.parametrize("planner", [85.0], indirect=True)
@pytest.mark.parametrize(("recipe", "instance"), [("iris", "STOP"), ("lens_tube", "L1")])
def test_pinned_post_changes_only_with_explicit_approval(planner, recipe, instance):
    spec = planner.recipes[recipe]
    proposal = planner.candidates(spec["sku"], instance=instance)["recipes"][recipe]
    assert "RESELECT_SUPPORT" in proposal["requires"]
    choice = _group("low", recipe, instance)
    with pytest.raises(TrialError, match="FIXED_LAYOUT_REJECTED") as exc:
        planner.solve(_request(planner, choice))
    assert exc.value.details["failures"][0]["reason"] in {"HEIGHT_OUT_OF_RANGE", "NO_COMPATIBLE_POST_HOLDER"}
    choice["choices"][0]["approve"] = proposal["requires"]
    result = planner.solve(_request(planner, choice))
    placed = result["groups"]["low"]["placement"]
    assert proposal["placement"] == placed and placed["post_sku"] == SHORT
    assert placed["optic_mm"][2] == 85.0
    assert planner.reopen(result) == result


def test_grid_pin_occupied_hole_and_duplicate_binding(planner):
    group = _group("lens", "lens_tube", "L1")
    request = _request(planner, group)
    hole = planner.solve(request)["groups"]["lens"]["placement"]["hole"]
    other = planner.solve(dict(request, occupied=[hole]))["groups"]["lens"]["placement"]["hole"]
    assert other != hole
    pinned = _request(planner, _group("lens", "lens_tube", "L1", grid=hole))
    assert planner.solve(pinned)["groups"]["lens"]["placement"]["hole"] == hole
    for invalid, code in (
        (dict(pinned, occupied=[hole]), "BOARD_HOLE_OCCUPIED"),
        (_request(planner, group, _group("again", "tube_clamp", "L1")), "PROJECT_TARGET_UNAVAILABLE"),
        (_request(planner, _group("lens", "lens_tube", "STOP")), "PROJECT_TARGET_REQUIRED"),
        (_request(planner, _group("iris", "iris", "SRC")), "PROJECT_APERTURE_INSTANCE_REQUIRED"),
        (_request(planner, _group("lens", "tube_clamp", "L1", grid=[True, 2])), "INVALID_BOARD_HOLE"),
        (_request(planner, _group("lens", "lens_tube", "L1", optical_sku=PCX_F50)), "UNSUPPORTED_CHOICE"),
    ):
        with pytest.raises(TrialError) as exc:
            planner.solve(invalid)
        assert exc.value.details["failures"][0]["reason"] == code


@pytest.mark.parametrize(("sku", "instance"), [(SMALL, "STOP"), (TUBE_SKU, "L1"), (CLAMP, "L1")])
def test_component_project_recomputes_the_fit_and_holds_the_input_pins(planner, sku, instance):
    from os_optics.assembly_plan.composition_layout import Layout

    project = Layout(planner, planner.catalog.member(BOARD), {}).project
    engine = planner.component(sku)
    original = engine.solve(sku, "sample")
    result = engine.solve(sku, "sample", project=project, instance=instance)
    assert result["case"]["reference"]["request"] == original["case"]["request"]
    assert result["result"]["project"]["instance"] == instance
    assert result["result"]["placement"] != original["result"]["placement"]
    assert engine.reopen(result, project=project) == result
    assert engine.reopen(original) == original
    with pytest.raises(TrialError, match="ORIGINAL_PROJECT_REQUIRED"):
        engine.reopen(result)
    with pytest.raises(TrialError, match="COMPONENT_REQUEST_CONFLICT"):
        engine.solve(sku, "sample", project=project, instance=instance, request=original["case"]["request"])
    if sku == SMALL:
        project["optical_models"][0]["model"]["opening_radius_mm"] = "7"
        with pytest.raises(ValueError, match="APERTURE_OUT_OF_RANGE"):
            engine.solve(sku, "sample", project=project, instance=instance)
    else:
        with pytest.raises(TrialError, match="PROJECT_INSTANCE_REQUIRED"):
            engine.solve(sku, "sample", project=project)
        project["components"][1]["product"]["catalog_version"] = "2026-01-01.2"
        with pytest.raises(TrialError, match="CATALOG_VERSION_MISMATCH"):
            engine.solve(sku, "sample", project=project, instance=instance)
