"""Freestanding optical surfaces in sequential prescriptions."""

import pytest

from os_optics.local import load_project, lower_project, run_optical_project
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
