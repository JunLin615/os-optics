"""Freestanding optical surfaces in sequential prescriptions."""

from math import sqrt

import pytest

from os_optics import validate_with_ray_paths
from os_optics.local import load_project, lower_project, run_optical_project
from os_optics.optical_view.optic_mesh import draw_body
from os_optics.optical_view.section import element_section
from os_optics.prescription import project_from_prescription
from os_optics.prescription.csv_table import read_csv_surface_table


@pytest.mark.parametrize("stop", ["yes", "no"])
def test_freestanding_coated_plane_transmits_in_air_after_reopen(stop):
    table = f"""#! wavelength_min_nm = 500
#! wavelength_max_nm = 800
surface,radius,thickness,material,semi_diameter,mech_semi_diameter,coating,stop
OBJ,,inf
1,,20,,4,5,FILM,{stop}
IMA
[coatings]
name,kind,wavelength_nm,reflectance,transmittance,min_aoi_deg,max_aoi_deg
FILM,ANTI_REFLECTION,400,0.01,0.97,0,10
FILM,,1100,0.01,0.97,,
"""
    report = {}
    project = project_from_prescription(read_csv_surface_table(table), report=report)
    assert report["members"][0]["substrate"] is False
    if stop == "yes":
        assert project.system_aperture.stop_surface_id == "F1/S1"
    reopened = load_project(project.payload())
    request = lower_project(reopened).request
    sheet, = next(c.surfaces for c in request.project.components if c.instance_id == "F1")
    assert sheet.medium_positive == sheet.medium_negative
    assert sheet.mount_margin_mm == 1
    run = run_optical_project(reopened)
    arrival, = [a for o in run.result.observations for a in o.arrivals]
    power = next(c.source_model.power_w for c in project.components if c.source_model)
    assert arrival.beam.power_W == pytest.approx(.97 * power)


@pytest.mark.parametrize("radius", [10, -10])
def test_stop_intercepts_the_ray_at_the_curved_profile(radius):
    table = f"""#! wavelength_min_nm = 500
#! wavelength_max_nm = 800
surface,radius,thickness,material,semi_diameter,mech_semi_diameter,stop
OBJ,,inf
1,{radius},20,,4,5,yes
IMA
"""
    project = project_from_prescription(read_csv_surface_table(table))
    assert project.system_aperture.stop_surface_id == "F1/S1"
    run = run_optical_project(project)
    assert any(o.arrivals for o in run.result.observations)
    body = next(e.geometry for e in run.optical_view.elements if e.element_id == "F1")
    assert body.surfaces[0].substrate_free
    assert not draw_body(body).body
    assert "substrate" not in element_section(body)

    doc = project.payload()
    source = next(c for c in doc["components"] if c.get("source_model"))
    source["nominal_pose"]["position_mm"][0] = 4.5
    request = lower_project(doc).request
    _, paths = validate_with_ray_paths(request)
    chief = next(p for p in paths.paths if p.parent_path_id is None)
    assert chief.termination == "CLIPPED"
    z = radius * (1 - sqrt(1 - (4.5 / radius)**2))
    assert chief.chief_points_mm[-1] == pytest.approx((4.5, 0, z), abs=1e-8)
