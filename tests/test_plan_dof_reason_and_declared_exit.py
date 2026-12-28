"""Two plan contract additions of os-optics #110 (plan schema ``os-optics.assembly_plan`` 1.0, additive):

* ``DofNotDeliveredReasonV1.NOT_COMBINABLE_WITH_OTHER_DOFS``: a compatible mount delivers the DOF, but none delivers it
  together with the optic's other retained DOFs. The plan states the kernel's reason as it is (was
  ``NO_COMPATIBLE_HARDWARE``, with the kernel's reason only in ``details.kernel_reason``).
* ``DECLARED_OPTIC_BEAM_PATH_UNDEFINED`` (UNKNOWN, PLAN_OPTICS): a component whose declared optical model does not say
  where the beam leaves it is placed as a position-only anchor; the plan now says so (it said nothing).
"""

from __future__ import annotations

import io
import json
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace

import derive_helpers as h
import pytest
from declared_helpers import declared_component, nbk7, with_models
from plan_helpers import MECHANICAL

from os_optics import assembly_plan as ap
from os_optics._vendor.shared_contracts.optical_design import ProjectDocumentV2
from os_optics.assembly_plan.contract import (AssemblyPlanRevisionV1, DofNotDeliveredReasonV1, FindingCheckV1,
                                              FindingSeverityV1, PlanFindingCodeV1, PlanStateV1)
from os_optics.assembly_plan.findings import FINDING_RULES
from os_optics.assembly_plan.kernel import trace_beam_paths
from os_optics.assembly_plan.request import classify, kernel_request
from os_optics.cli import main
from os_optics.local import update_project

UNDEFINED = "DECLARED_OPTIC_BEAM_PATH_UNDEFINED"
NOT_COMBINABLE = "NOT_COMBINABLE_WITH_OTHER_DOFS"


def derive(project, out):
    catalog = h.optical_catalog()
    result = ap.derive_plan(project, out_dir=out, mechanical=MECHANICAL, catalog=catalog)
    return result, ap.open_plan(out, catalog=catalog, mechanical=MECHANICAL)


def of_code(findings, code):
    return [f for f in findings if f.code.value == code]


# ------------------------------------------------------------------------------------------------ DOF reason


def hwp_retaining(*axes: str, gap_mm: float = 55.0):
    """The focus design with a half-wave plate ``gap_mm`` before the lens, retaining ``axes``. 55 mm upstream the
    rotation mount fits and delivers Rz; Rx is delivered only by other mounts, which do not deliver Rz."""

    base = h.project("focus")
    hwp = {"instance_id": "HWP", "optical_role": "waveplate",
           "product": {"optical_sku": h.HWP, "catalog_version": base.components[1].product.catalog_version},
           "nominal_pose": {"position_mm": [-gap_mm, 0.0, 0.0], "quaternion_wxyz": [0.5, 0.5, 0.5, 0.5]},
           "retained_dofs": [{"axis": axis, "control": "MANUAL"} for axis in axes]}
    return update_project(base, [{"op": "add_component", "component": hwp}]).project


def test_a_dof_no_mount_delivers_with_the_others_keeps_the_kernels_reason(tmp_path):
    result, plan = derive(hwp_retaining("Rz", "Rx"), tmp_path / "plan")
    hwp = h.item(plan.head, instance="HWP")
    dofs = {d.axis.value: d for d in hwp.placement.dofs}
    assert dofs["Rz"].status.value == "DELIVERED"
    assert (dofs["Rx"].status.value, dofs["Rx"].not_delivered_reason.value) == ("NOT_DELIVERED", NOT_COMBINABLE)
    # derive, the recorded head and a check of it agree on the finding and its reason
    for findings in (result.revision.findings, plan.head.findings, ap.check_plan(plan).findings):
        (finding,) = of_code(findings, "DOF_NOT_DELIVERED")
        assert finding.item_ids == (hwp.item_id,) and finding.details["reason"] == NOT_COMBINABLE


def test_a_revision_stating_the_new_reason_loads_and_keeps_schema_1_0(tmp_path):
    _, plan = derive(hwp_retaining("Rz", "Rx"), tmp_path / "plan")
    stored = json.loads((tmp_path / "plan" / "revisions" / "r0001.json").read_text(encoding="utf-8"))
    assert AssemblyPlanRevisionV1.model_validate(stored).schema_version == "1.0"
    (hwp,) = [i for i in stored["items"] if i.get("design_instance_id") == "HWP"]
    (rx,) = [d for d in hwp["placement"]["dofs"] if d["axis"] == "Rx"]
    assert rx["not_delivered_reason"] == NOT_COMBINABLE
    # the value is added: the reasons a revision of 0.15.0 to 0.19.0 may state are all still read
    assert {r.value for r in DofNotDeliveredReasonV1} == {"NO_COMPATIBLE_HARDWARE", "HARDWARE_DID_NOT_FIT", "SLOT_NOT_ALONG_AXIS",
                                                         NOT_COMBINABLE}


# ------------------------------------------------------------------------------------------------ undefined beam exit

COATING = {"coating_id": "METAL", "kind": "METALLIC_REFLECTOR", "display_name": "metal", "aoi_reference": "AIR_EQUIVALENT",
           "bands": [{"min_nm": "400", "max_nm": "1100", "reflectance": "0.9", "transmittance": "0", "status": "DESIGN_BASIS"}],
           "valid_aoi_deg": {"min_deg": "0", "max_deg": "60", "status": "SPECIFIED"}, "basis": "Synthetic test coating."}
FACE = {"surface_id": "S1", "origin_mm": ["0", "0", "0"], "normal": ["0", "0", "1"], "u_axis": ["1", "0", "0"],
        "clear_radius_mm": "10", "medium_front": "AIR", "medium_back": "AIR", "coating_id": "METAL", "traced": "REFLECTED",
        "status": "SPECIFIED"}
FACE_NORMAL_FRAME = {"origin": "REFLECTING_FACE_CENTER", "nominal_propagation": "REFLECTED_ABOUT_+Z",
                     "reference_axis": "FACE_NORMAL", "symmetry": "NONE"}
BAND = {"min_nm": "400", "max_nm": "1100", "status": "SPECIFIED"}
APPROXIMATIONS = ["IDEAL_SURFACE_FIGURE", "NOMINAL_PRESCRIPTION"]


def mirror_face(frame=None) -> dict:
    """A declared reflecting face (a SURFACE_SET): without a frame it does not say where the beam leaves it."""

    model = {"model_id": "face", "model": {"model_kind": "SURFACE_SET", "model_version": "1", "fidelity": "SURFACE_PRESCRIPTION",
                                           "surfaces": [FACE], "valid_band_nm": dict(BAND), "approximations": APPROXIMATIONS,
                                           "status": "SPECIFIED"}}
    if frame is not None:
        model["frame"] = frame
    return model


def buried_reflector() -> dict:
    """A SURFACE_SEQUENCE whose reflecting face is not its last surface at z = 0, without a frame."""

    surfaces = [{"surface_id": "S1", "vertex_z_mm": "0", "clear_radius_mm": "9", "traced": "TRANSMITTED", "status": "SPECIFIED"},
                {"surface_id": "S2", "vertex_z_mm": "3", "clear_radius_mm": "9", "traced": "REFLECTED", "coating_id": "METAL",
                 "status": "SPECIFIED"}]
    return {"model_id": "face", "model": {"model_kind": "SURFACE_SEQUENCE", "model_version": "2", "fidelity": "SURFACE_PRESCRIPTION",
                                          "surfaces": surfaces, "media": ["N-BK7"], "edge_radius_mm": "10",
                                          "valid_band_nm": dict(BAND), "approximations": APPROXIMATIONS, "status": "SPECIFIED"}}


def with_mirror(model: dict, materials=()) -> dict:
    """The focus design with the declared component ``M`` 20 mm before the lens, on the beam axis (local +Z along +X)."""

    focus = h.project("focus").payload()
    focus["components"].append(declared_component("M", "mirror", "face", (-20.0, 0.0, 0.0), (0.5, 0.5, 0.5, 0.5)))
    return with_models(focus, [model], list(materials), [COATING])


@pytest.mark.parametrize(("model", "reason", "field"), [
    (mirror_face(), "PORTS_REQUIRED", "optical_models[face].frame"),
    (buried_reflector(), "FRAME_REQUIRED", "optical_models[face].frame"),
])
def test_a_declared_optic_without_a_beam_exit_is_reported_on_derive_reopen_and_check(tmp_path, model, reason, field):
    result, plan = derive(with_mirror(model, [nbk7()]), tmp_path / "plan")
    (axis,) = plan.context().beam_axes
    assert axis.through == ("SRC", "M")
    assert axis.points_design_mm[-1] == pytest.approx((-20, 0, 0))
    mirror = h.item(plan.head, instance="M")
    assert mirror.role.value == "COMPONENT"
    outcomes = (result.revision, plan.head, ap.check_plan(plan))
    found = [of_code(o.findings, UNDEFINED) for o in outcomes]
    assert all(len(f) == 1 for f in found) and len({f[0].finding_id for f in found}) == 1
    (finding,) = found[0]
    assert finding.item_ids == (mirror.item_id,)
    assert (finding.severity, finding.check) == (FindingSeverityV1.UNKNOWN, FindingCheckV1.PLAN_OPTICS)
    assert finding.details == {"instance_id": "M", "reason": reason, "fields": [field]}
    assert finding.message == FINDING_RULES[PlanFindingCodeV1(UNDEFINED)].message
    assert all(o.status.state is PlanStateV1.INCOMPLETE for o in outcomes)


def test_undefined_exit_stops_the_kernel_even_without_a_downstream_target():
    project, catalog = ProjectDocumentV2.model_validate(with_mirror(mirror_face())), h.optical_catalog()
    req = kernel_request(project, catalog, classify(project, catalog))
    source, mirror = req.externals
    for optics, observations in ((req.optics, req.observations), ((), ())):
        (path,) = trace_beam_paths(req.externals, optics, observations)
        assert path.through == ("SRC", "M") and path.steps[-1] == "STOP"
    # A miss leaves the rest of the path intact.
    off_axis = replace(mirror, position_design=(-20., 30., 0.))
    (path,) = trace_beam_paths((source, off_axis), req.optics, req.observations)
    assert path.through == ("SRC", "L1", "focal_plane")
    # Entering from the side stops at the near rim, even for a single plane.
    edge_on = replace(mirror, rotation_design=(1., 0., 0., 0.))
    (path,) = trace_beam_paths((source, edge_on), req.optics, req.observations)
    assert path.points_design[-1] == pytest.approx((-30., 0., 0.))


def test_a_declared_optic_that_states_its_frame_gets_no_finding(tmp_path):
    result, plan = derive(with_mirror(mirror_face(FACE_NORMAL_FRAME)), tmp_path / "plan")
    assert not of_code(result.revision.findings, UNDEFINED) and not of_code(ap.check_plan(plan).findings, UNDEFINED)


def test_the_cli_check_exits_incomplete_for_an_undefined_beam_exit(tmp_path):
    derive(with_mirror(mirror_face()), tmp_path / "plan")
    out = io.StringIO()
    with redirect_stdout(out), redirect_stderr(io.StringIO()):
        code = main(["assembly", "plan", "check", str(tmp_path / "plan"), "--catalog", str(h.OPTICAL_FIXTURE),
                     *[arg for path in MECHANICAL for arg in ("--mechanical", path)]])
    checked = json.loads(out.getvalue())
    assert code == 2 and checked["status"] == checked["recorded_status"] == "INCOMPLETE"
    (finding,) = [f for f in checked["findings"] if f["code"] == UNDEFINED]
    assert finding["severity"] == "UNKNOWN"


def test_the_finding_rule_is_fixed_and_bounded():
    rule = FINDING_RULES[PlanFindingCodeV1(UNDEFINED)]
    assert rule.severity is FindingSeverityV1.UNKNOWN and rule.item_counts == (1,) and rule.interface is None
    assert rule.checks == {FindingCheckV1.PLAN_OPTICS} and len(rule.message) <= 400
