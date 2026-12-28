"""A free datum can move horizontally in a new Project. An observed spot conveys no detector qualification."""

from copy import deepcopy
from math import sqrt

import pytest

from os_optics.assembly_plan.component_trials import TrialError
from os_optics.assembly_plan.kernel.geometry import q_mul
from test_component_interface import _load
from test_component_mount import OBS, _observation
from test_component_stack_screen import _screen
from test_component_trials import GIMBAL, _trials, data, mechanical  # noqa: F401


def _turned():
    doc = _observation(45, 125)
    pose = doc["observations"][0]["pose"]
    pose["quaternion_wxyz"] = list(q_mul((sqrt(0.5), 0., 0., sqrt(0.5)), pose["quaternion_wxyz"]))
    return doc


def test_rotate_the_entire_fixture_without_reusing_the_example_axis(data):  # noqa: F811
    trials = _trials(data)
    target = _turned()
    original = deepcopy(target)
    result = trials.solve(GIMBAL, "example", project=target, instance=OBS)
    frame = result["result"]["body_poses"]["base"]
    assert frame["position_mm"] == pytest.approx([45, -14, 105])
    assert frame["quaternion_wxyz"] == pytest.approx([sqrt(0.5), 0, 0, sqrt(0.5)])
    assert target == original and trials.reopen(result, project=target) == result
    with pytest.raises(TrialError, match="GEOMETRY_PREVIEW"):
        trials.solve(GIMBAL, "example", project=target, instance=OBS, geometry_only=True)


def test_screen_uses_project_endpoint_and_requires_an_explicit_footprint():
    base, sku, doc = _screen()
    trials = _load(base, doc)
    target = _turned()
    args = dict(project=target, instance=OBS, place=True)
    result = trials.solve(sku, "test", **args, beam_mm=8, spot_yz_mm=[2, -3])
    assert trials.reopen(result, project=target) == result
    assert result["result"]["fit"]["front_center_mm"] == pytest.approx([47, 0, 128])
    panel, = result["result"]["placement"]["bodies"]
    assert panel["position_mm"] == pytest.approx([47, 1.5, 128])
    assert result["result"]["fit"]["support_status"] == "NOT_PLACED"
    assert result["purchase_bom"] == [] and result["status"] == "INCOMPLETE"
    for update in ({}, dict(endpoint_mm=[0, 0, 0], beam_mm=1)):
        with pytest.raises(TrialError, match="PROJECT_SCREEN"):
            trials.solve(sku, "test", **args, **update)
    with pytest.raises(ValueError, match="SPOT_OUTSIDE_SCREEN"):
        trials.solve(sku, "test", **args, beam_mm=1000)
    target["observations"][0]["pose"]["quaternion_wxyz"] = [1, 0, 0, 0]
    with pytest.raises(TrialError, match="HORIZONTAL_OPTICAL_AXIS_REQUIRED"):
        trials.solve(sku, "test", **args, beam_mm=1)
