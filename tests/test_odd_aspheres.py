"""Odd and even radial terms in the same surface, from prescription to ray."""
from decimal import Decimal as D
from pathlib import Path

import numpy as np
import pytest

from os_optics.local import load_public_catalog
from os_optics.local.lowering import lower_project
from os_optics.local.system_aperture import trace_system_pupil
from os_optics.optical_solids.radial import stationary
from os_optics.optical_view.surface_mesh import Profile
from os_optics.optics.materials.library import MaterialLibrary
from os_optics.optics.surfaces.sag import principal_curvatures, sag, sag_ds, sqrt_term
from os_optics.prescription import export_prescription, project_from_prescription
from os_optics.prescription.csv_table import read_csv_surface_table
from os_optics.prescription.zmx import read_zmx
from os_optics.scene.lower import lower_scene
from test_asphere_vendor_power_convention import _native, _table
from test_zmx_profiles import _lens


def test_patent_10139590_example_one_surface_three():
    terms = ("0,-4.4258557E-04,-1.9845611E-03,2.3590298E-03,-8.4077086E-04,-2.8379594E-04,2.6375152E-04,"
             "-1.7484872E-05,-2.5466482E-05,4.4810552E-06,1.0584876E-06,-2.5467682E-07,-1.6115682E-08,4.7985712E-09")
    table = _table(",".join(f"a{i}" for i in range(3, 17)), terms, "ODD")
    profile = _native(read_csv_surface_table(table.replace("48.81649", "39.31445").replace("-0.3901432", "-2.3121862")))
    for i, reading in enumerate([".003119", ".011749", ".024161", ".038569", ".056343"], 1):
        r = D(i) / 2
        for x, y in [(r, D(0)), (-r, D(0)), (D(".6") * r, D(".8") * r)]:
            assert abs(profile.sag_at(x, y) - D(reading)) < D(".0000005")


def test_odd_zmx_and_csv_units_and_order():
    face = read_zmx(_lens("TYPE ODDASPHE\nPARM 3 .25\nPARM 4 .1\nDIAM 1", unit="CM")).surfaces[0]
    csv = read_csv_surface_table(_table("a3,a4", ".25,.1", "EXTENDED", "cm")).surfaces[0]
    assert face.odd_aspheric_mm == csv.odd_aspheric_mm == (D(".0025"),)
    assert face.aspheric_mm == csv.aspheric_mm == (D(".0001"),)


def test_solid_profile_turns_with_and_without_a_conic():
    profile = Profile(odd_coefficients=(-1,), coefficients=(.75,))
    assert stationary([(1, profile)], 0, 2) == pytest.approx([1])
    # c/S - 3r = 0 with c=.5, so 9r^4 - 36r^2 + 1 = 0.
    profile = Profile(curvature=.5, odd_coefficients=(-1,))
    assert stationary([(1, profile)], 0, 2) == pytest.approx(np.sqrt(2 + np.array([-1, 1]) * np.sqrt(35) / 3))


def test_extended_odd_slope_curvature_export_and_pupil():
    catalog = load_public_catalog(Path(__file__).parent / "fixtures" / "zmx" / "microscope-glasses.json")
    terms = ["0", "0", ".016", ".001", *(["0"] * 12), "-.0002"]
    front = "TYPE XOSPHERE\nCURV .02\nDIAM 2\nMEMA 2 1\nXDAT 1 17\nXDAT 2 2\n"
    front += "\n".join(f"XDAT {i} {v}" for i, v in enumerate(terms, 3))
    rx = read_zmx(_lens(front))
    project = project_from_prescription(rx, catalog=catalog)
    request = lower_project(project, catalog).request
    cfg = request.configuration.numerical
    scene, _ = lower_scene(request.project, cfg, MaterialLibrary(request.project.materials, cfg))
    face = next(s for s in scene.surfaces if s.surface_id.endswith("/S1"))
    r = np.array([0., .125, .7, 1.4, 1.96, 2.])
    u = r / 2
    q = np.sqrt(1 - (.02 * r)**2)
    expected = .02 * r**2 / (1 + q) + .016 * u**3 + .001 * u**4 - .0002 * u**17
    slope = .02 * r / q + (.048 * u**2 + .004 * u**3 - .0034 * u**16) / 2
    bend = .02 / q**3 + (.096 * u + .012 * u**2 - .0544 * u**15) / 4
    np.testing.assert_allclose(sag(face, r**2)[0], expected)
    np.testing.assert_allclose(2 * r * sag_ds(face, r**2, sqrt_term(face, r**2)[0]), slope)
    for i, radius in enumerate(r):
        point = face.origin + radius * face.u_axis + expected[i] * face.normal
        local = principal_curvatures(face, point)
        assert local.k1 == pytest.approx(bend[i] / (1 + slope[i]**2)**1.5)
        assert local.k2 == pytest.approx(.02 if i == 0 else slope[i] / radius / np.sqrt(1 + slope[i]**2))

    exported = export_prescription(project, catalog=catalog)
    assert exported.ok, exported.report["entries"]
    assert "TYPE XOSPHERE" in exported.text
    assert exported.report["read_back"]["surface_table_equal"]
    other = project_from_prescription(read_zmx(exported.text), catalog=catalog)
    traces = [trace_system_pupil(p, source_id="SRC1", pupil_coordinates=[(.7, 0)], catalog=catalog) for p in (project, other)]
    a, b = (t["rays"][0]["observations"][0] for t in traces)
    assert a["u_mm"] == pytest.approx(b["u_mm"], abs=1e-12)


@pytest.mark.parametrize("mixed", [True, False])
def test_highest_radial_powers_survive_native_trace_and_export(mixed):
    catalog = load_public_catalog(Path(__file__).parent / "fixtures" / "zmx" / "microscope-glasses.json")
    terms = ["0"] * (20 if mixed else 10)
    if mixed:
        terms[-2] = "0.002"
    terms[-1] = "-0.0005"
    kind = "XOSPHERE" if mixed else "XASPHERE"
    front = f"TYPE {kind}\nCURV 0\nDIAM 2\nMEMA 2 1\nXDAT 1 {len(terms)}\nXDAT 2 2\n"
    front += "\n".join(f"XDAT {i} {v}" for i, v in enumerate(terms, 3))
    rx = read_zmx(_lens(front))
    project = project_from_prescription(rx, catalog=catalog)
    u = D(".9")
    expected = (D(".002") * u**19 if mixed else 0) - D(".0005") * u**20
    assert abs(_native(rx).sag_at(2 * u) - expected) < D("1e-22")
    trace = trace_system_pupil(project, source_id="SRC1", pupil_coordinates=[(.7, 0)], catalog=catalog)
    assert trace["rays"][0]["observations"]
    for fmt, reader in [("zmx", read_zmx), ("csv", read_csv_surface_table)]:
        exported = export_prescription(project, format=fmt, catalog=catalog)
        assert exported.ok, exported.report["entries"]
        face = reader(exported.text).surfaces[0]
        assert face.aspheric_mm == rx.surfaces[0].aspheric_mm
        assert face.odd_aspheric_mm == rx.surfaces[0].odd_aspheric_mm
