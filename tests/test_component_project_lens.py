"""A reviewed fixed seat may hold another eligible catalog lens, without inheriting the trial disc's geometry."""

import json
from copy import deepcopy
from hashlib import sha256
from math import sqrt

import pytest

from derive_helpers import optical_catalog
from local_helpers import (
    ALONG_Y, FIXTURE_CATALOG, FLAT_MIRROR, PCV_FN50, PCX_F100, TEST_CATALOG_VERSION, element, project, source,
)
from os_optics.assembly_plan.component_trials import LIBRARY, ComponentTrials, TrialError, encode
from test_component_micro import inputs  # noqa: F401
from test_plan_lens_seat import MOUNT, packed


def _trials(data, optical=None):
    raw, case = data
    doc = json.loads(raw)
    part = next(p for p in doc["identities"] if p["opensci_sku"] == MOUNT)
    doc["identities"].remove(part)
    base = packed(doc)
    if optical is None:
        optical = FIXTURE_CATALOG.read_bytes()
    case = dict(case, geometry_status="NOMINAL_ONLY", optical_path_status="UNVERIFIED", conditions=["flat test disc"])
    library = encode(dict(
        schema=LIBRARY, schema_version="1.0", mechanical_sha256=sha256(base).hexdigest(),
        optical_sha256=sha256(optical).hexdigest(),
        entries=[dict(sku=MOUNT, kind="fixed_lens", identity=part, cases=[case])],
    ))
    return ComponentTrials(base, optical, library, trusted_sha256=sha256(library).hexdigest())


@pytest.fixture
def trials(inputs):  # noqa: F811
    return _trials(inputs)


@pytest.fixture
def design():
    return project([source(), element("A", "lens", PCV_FN50, (30, 10, 125), ALONG_Y)], [])


def test_project_lens_replaces_only_the_trial_disc(trials, design):
    before = deepcopy(design)
    target = dict(role="lens", source="catalog", instance_required=True)
    assert trials.project_target(MOUNT, "example") == target
    assert trials.candidates(kind="fixed_lens")["candidates"][0]["project_target"] == target
    assert trials.inspect(MOUNT)["cases"][0]["project_target"] == target
    flat = trials.solve(MOUNT, "example")
    snap = trials.solve(MOUNT, "example", project=design, instance="A")
    pin = snap["external_project"]
    assert pin["pose"] == design["components"][1]["nominal_pose"]
    assert pin["catalog_version"] == TEST_CATALOG_VERSION and pin["optical_sku"] == PCV_FN50
    assert snap["case"]["reference"]["request"] == flat["case"]["request"]
    assert snap["case"]["reference"]["conditions"] == ["flat test disc"]
    req = dict(flat["case"]["request"], optic=dict(source="catalog", sku=PCV_FN50))
    assert snap["case"]["request"] == req
    assert trials.solve(MOUNT, "example", project=design, instance="A", request=req) == snap
    result = snap["result"]
    # The negative front surface contacts the retainer at the edge. Its sag adds to the centre thickness.
    span = 3.5 + 25.7 - sqrt(25.7**2 - 12.7**2)
    assert result["seat"]["required_mm"] == pytest.approx(span)
    assert result["seat"]["remaining_mm"] == pytest.approx(7 - span)
    assert result["seat"]["bevel_gap_mm"] >= 0 and result["seat"]["clear_aperture_mm"] == 21
    assert result["seat"]["instance_id"] == "A" and result["seat"]["flipped"] is False
    assert result["stud_fit"] == flat["result"]["stud_fit"]
    assert result["poses"]["OPTIC"]["quaternion_wxyz"] == pytest.approx(ALONG_Y)
    assert result["frame"] == "LOCAL_TRIAL" and result["poses"]["OPTIC"]["position_mm"][2] == 120
    assert result["design_bom"]["parts"][-1] == dict(role="OPTIC", quantity=1, source="catalog", sku=PCV_FN50)
    assert result["status"] == "INCOMPLETE" and result["purchase_bom"] == []
    assert design == before and trials.solve(MOUNT, "example") == flat


def test_project_replay_recomputes_the_prescription_and_pose(trials, design):
    snap = trials.solve(MOUNT, "example", project=design, instance="A")
    assert trials.reopen(json.loads(encode(snap)), project=design) == snap
    with pytest.raises(TrialError, match="ORIGINAL_PROJECT_REQUIRED"):
        trials.reopen(snap)
    forged = deepcopy(snap)
    forged["result"]["seat"]["remaining_mm"] += 1
    forged["digest"] = sha256(encode({k: v for k, v in forged.items() if k != "digest"})).hexdigest()
    with pytest.raises(TrialError, match="STALE_COMPONENT_TRIAL"):
        trials.reopen(forged, project=design)
    lens = design["components"][1]
    lens["nominal_pose"]["position_mm"][1] += 1
    with pytest.raises(TrialError, match="STALE_COMPONENT_TRIAL"):
        trials.reopen(snap, project=design)
    lens["product"]["optical_sku"] = PCX_F100
    other = trials.solve(MOUNT, "example", project=design, instance="A")
    assert other["result"]["seat"]["required_mm"] < 3.6
    assert other["case"]["request"]["optic"]["sku"] == PCX_F100


def test_no_unreviewed_substitution_or_tilt(trials, design):
    with pytest.raises(TrialError, match="PROJECT_REQUIRED"):
        trials.solve(MOUNT, "example", instance="A")
    with pytest.raises(TrialError, match="PROJECT_INSTANCE_REQUIRED"):
        trials.solve(MOUNT, "example", project=design)
    for wrong in ("absent", "SRC"):
        with pytest.raises(TrialError, match="PROJECT_CATALOG_LENS_REQUIRED"):
            trials.solve(MOUNT, "example", project=design, instance=wrong)
    req, _ = trials.inputs(MOUNT, "example")
    effective = dict(req, optic=dict(source="catalog", sku=PCV_FN50))
    for bad in (req, dict(effective, ring=dict(source="supplied")), dict(effective, remove_original_stud=False)):
        with pytest.raises(TrialError, match="COMPONENT_REQUEST_CONFLICT"):
            trials.solve(MOUNT, "example", project=design, instance="A", request=bad)
    design["components"][1]["nominal_pose"]["quaternion_wxyz"] = [1, 0, 0, 0]
    with pytest.raises(ValueError, match="UNSUPPORTED_OPTIC_ORIENTATION"):
        trials.solve(MOUNT, "example", project=design, instance="A")


@pytest.mark.parametrize(("field", "value", "reason"), [
    ("catalog_version", "2025-01-01.1", "CATALOG_VERSION_MISMATCH"),
    ("optical_sku", "OS-OPT-TEST-LENS-ABSENT", "OPTICAL_SKU_NOT_PUBLISHED"),
    ("optical_sku", FLAT_MIRROR, "PRODUCT_ROLE_MISMATCH"),
])
def test_bound_catalog_only(trials, design, field, value, reason):
    design["components"][1]["product"][field] = value
    with pytest.raises(TrialError, match=reason):
        trials.solve(MOUNT, "example", project=design, instance="A")


def test_geometry_only_reference_does_not_authorize_a_project_lens(inputs, design):  # noqa: F811
    catalog = optical_catalog(**{PCV_FN50: {"opensci_mounting": "NOT_AVAILABLE"}})
    inputs[1]["request"]["optic"] = dict(source="geometry_only", sku=PCV_FN50)
    trials = _trials(inputs, catalog.model_dump_json().encode())
    assert trials.solve(MOUNT, "example")["result"]["design_bom"]["parts"][-1]["source"] == "geometry_only"
    with pytest.raises(TrialError, match="OPTIC_MOUNTING_UNAVAILABLE"):
        trials.solve(MOUNT, "example", project=design, instance="A")
    trial = trials.solve(MOUNT, "example", project=design, instance="A", geometry_only=True)
    assert trial["case"]["request"]["optic"] == dict(sku=PCV_FN50, source="geometry_only")
    assert "GEOMETRY_ONLY" in trial["case"]["conditions"]
    assert trial["external_project"]["opensci_mounting"] == trial["result"]["opensci_mounting"] == "NOT_AVAILABLE"
    assert trial["geometry_only"] is trial["external_project"]["geometry_only"] is trial["result"]["geometry_only"] is True
    assert trial["result"]["design_bom"]["parts"][-1]["source"] == "geometry_only"
    assert trial["purchase_bom"] == [] and trial["status"] == "INCOMPLETE"
    assert trials.reopen(trial, project=design) == trial
    trial["geometry_only"] = False
    with pytest.raises(TrialError, match="OPTIC_MOUNTING_UNAVAILABLE"):
        trials.reopen(trial, project=design)


@pytest.mark.parametrize("fields", [dict(commercial_readiness="SIMULATION_ONLY"), dict(delivered_form="HOUSED")])
def test_geometry_only_cannot_authorize_housed_or_unavailable_products(inputs, design, fields):  # noqa: F811
    catalog = optical_catalog(**{PCV_FN50: dict(fields, opensci_mounting="NOT_AVAILABLE")})
    trials = _trials(inputs, catalog.model_dump_json().encode())
    with pytest.raises(TrialError, match="OPTIC_MOUNTING_UNAVAILABLE"):
        trials.solve(MOUNT, "example", project=design, instance="A", geometry_only=True)


def test_preview_authorization_is_explicit_and_never_relaxes_mechanical_checks(inputs, design):  # noqa: F811
    inputs[1]["request"]["stud"]["mount_insert_mm"] += 1
    trials = _trials(inputs)
    for ambiguous in (1, "true", None):
        with pytest.raises(TrialError):
            trials.solve(MOUNT, "example", project=design, instance="A", geometry_only=ambiguous)
    with pytest.raises(TrialError):
        trials.solve(MOUNT, "example", geometry_only=True)
    for mode in (False, True):
        with pytest.raises(ValueError, match="INVALID_STUD_INSERTION"):
            trials.solve(MOUNT, "example", project=design, instance="A", geometry_only=mode)
