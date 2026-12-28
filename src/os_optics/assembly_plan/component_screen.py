"""Apply an upright screen's local footprint check at an existing observation. No detector or support is implied."""

from ..local import load_project
from .component_trials import TrialError
from .kernel.geometry import AXIS_NORM_TOL, Pose, rotate, yaw_quaternion
from .translation_stage_plan import _digest


def bind_screen(case, project, instance, spot):
    design = load_project(project)
    if design.configurations:
        raise TrialError("CONFIGURATION_NOT_SELECTED")
    obs = next((o for o in design.observations if o.observation_id == instance), None)
    if obs is None or obs.device_instance_id is not None:
        raise TrialError("FREE_OBSERVATION_REQUIRED", instance=instance)
    axis = rotate(obs.pose.unit_quaternion(), (0.0, 0.0, 1.0))
    if abs(axis[2]) > AXIS_NORM_TOL:
        raise TrialError("HORIZONTAL_OPTICAL_AXIS_REQUIRED")
    # The reviewed footprint and front-shadow bounds are expressed in the upright panel's local YZ plane.
    request = dict(case["request"], endpoint_mm=[0, 0, 0], spot_yz_mm=[0, 0] if spot is None else spot)
    pin = dict(project_sha256=_digest(project), instance=instance, endpoint_mm=list(obs.pose.position_mm),
               quaternion_wxyz=list(yaw_quaternion(axis[:2])))
    return dict(case, request=request, conditions=["LOCAL_SCREEN_FRAME", "ASSUMED_CIRCULAR_FOOTPRINT"]), pin


def project_screen(result, pin):
    frame = Pose(tuple(pin["endpoint_mm"]), tuple(pin["quaternion_wxyz"]))
    for field in ("front_center_mm", "centre_mm"):
        result["fit"][field] = list(frame.apply(result["fit"][field]))
    panel, = result["placement"]["bodies"]
    panel.update(position_mm=result["fit"]["centre_mm"], quaternion_wxyz=pin["quaternion_wxyz"])
    result["placement"].update(frame="PROJECT", endpoint_mm=pin["endpoint_mm"])
    result["placement"]["warnings"].extend(["ASSUMED_SPOT_AND_INCIDENCE", "SPECTRAL_RESPONSE_UNVERIFIED"])
