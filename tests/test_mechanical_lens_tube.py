"""The local 1.2 mechanical document and CLI accept a tube alongside a fixed lens seat."""

from __future__ import annotations

import json

import pytest

from mechanical_fixture import OPENSCI_FIXTURE, fixture_document
from os_optics.assembly_plan.mechanical import (
    LensTubeIdentityV1,
    MechanicalCatalogError,
    MechanicalErrorCode,
    MountIdentityV1,
    VisualPrimitiveV1,
    canonical_mechanical_bytes,
    canonical_visual,
    load_mechanical_catalog,
    seal_mechanical_document,
)
from os_optics.cli import main

TUBE_SKU = "OS-MECH-TEST-LENS-TUBE"
MOUNT_SKU = "OS-MECH-TEST-LENS-MOUNT-FIXED-D50"


@pytest.fixture
def trial_doc():
    doc = fixture_document(OPENSCI_FIXTURE)
    doc["schema_version"] = "1.2"
    mount = next(row for row in doc["identities"] if row["opensci_sku"] == MOUNT_SKU)
    centre = mount["centre_height_mm"]
    mount["envelope"] = dict(min_mm=[-5, -30, centre - 30], max_mm=[5, 30, centre + 30])
    mount.pop("seat_stop_x_mm", None)
    mount["holds"].update(size_tolerance_mm=0, clear_aperture_mm=46)
    for key in ("thickness_min_mm", "thickness_max_mm"):
        mount["holds"].pop(key, None)
    mount["basis"]["lens_seat"] = "PREVIEW_ASSUMPTION"
    mount["lens_seat"] = dict(trial_diameter_mm=50.8, span_mm=8, ring_thickness_mm=2, shoulder_bore_mm=47,
                              ring_bore_mm=46, shoulder_x_mm=3, flat_only=False, unshimmed_only=False)
    visual = canonical_visual(
        VisualPrimitiveV1(kind="CYLINDER", finish=finish, base_mm=(start, 0, 0), axis="x",
                          length_mm=length, radius_mm=outer / 2, inner_radius_mm=inner / 2)
        for start, length, outer, inner, finish in ((0, 25.4, 30.5, 26.3, "BODY"), (1, 2, 26.3, 23, "DARK"))
    )
    doc["identities"].append(dict(
        opensci_sku=TUBE_SKU, kind="LENS_TUBE", display_name="Test lens tube", display_name_zh_cn="测试透镜套筒",
        profile=dict(kind="SINGLE", conservative_parameters=[]), basis={"ring_opening_mm": "CAD_DERIVED"},
        visual=[v.payload() for v in visual], color_rgb=[0.1, 0.1, 0.1],
        length_mm=25.4, outer_diameter_mm=30.5,
        bore=dict(thread="SM1", gender="INTERNAL", pitch_mm=0.635, nominal_length_mm=25.4),
        ring_thread="SM1", bore_diameter_mm=26.3, ring_opening_mm=23, ring_thickness_mm=2, ring_starts_mm=[1],
    ))
    doc["identities"].sort(key=lambda i: i["opensci_sku"])
    return doc


def _bytes(doc):
    return canonical_mechanical_bytes(seal_mechanical_document(doc))


def test_tube_local_scene_uses_catalog_geometry_and_never_attaches_to_a_post(trial_doc):
    from os_optics.assembly_plan.kernel.catalog import KernelCatalog
    from os_optics.assembly_plan.kernel.lens_seat import LensProfile, LensSurface
    from os_optics.assembly_plan.mechanical.model import MechanicalSources
    from os_optics.viewer.lens_tube import lens_tube_scene
    from os_optics.viewer.model import view_document

    catalog = KernelCatalog.from_sources(MechanicalSources.of(_bytes(trial_doc)))
    assert not catalog.restricted_to({MOUNT_SKU}).lens_tubes
    selected = catalog.restricted_to({TUBE_SKU})
    assert len(selected.lens_tubes) == 1 and not selected.mounts
    tube = selected.member(TUBE_SKU).tube
    profile = LensProfile(25.4, LensSurface(0., 51.5), LensSurface(3.6, None), 22.86)
    original = lens_tube_scene(tube, profile, optical_sku="PCX")
    assert [p.part_id for p in original.parts] == ["tube", "minus", "optic"]
    for flipped in (True, False):
        scene = lens_tube_scene(tube, profile, optical_sku="PCX", mode="DUAL_RING",
                                a_mm=3., section=True, flipped=flipped)
        body, minus, plus, optic = scene.parts
        assert body.bounds[0][1] == 0 and original.parts[0].bounds[0][1] < 0
        assert plus.part_class == "TRIAL_RING" and minus.part_class == "RETAINING_RING"
        assert [v[0] for v in plus.bounds] == pytest.approx([5.29960159, 7.29960159])
        assert [v[0] for v in optic.bounds] == pytest.approx([3., 6.6] if flipped else [1.69960159, 5.29960159])
        assert view_document(scene)["frame"] == "TUBE_LOCAL"


def test_local_round_trip_does_not_add_unset_box_fields(trial_doc):
    mount = next(i for i in trial_doc["identities"] if i["kind"] == "MOUNT")
    mount["visual"] = [dict(kind="BOX", finish="BODY", min_mm=[0, 0, 0], max_mm=[1, 1, 1])]
    raw = _bytes(trial_doc)
    assert canonical_mechanical_bytes(load_mechanical_catalog(raw)) == raw


def test_end_cap_moves_the_stack_and_blocks_the_view(trial_doc):
    from os_optics.assembly_plan.kernel.lens_seat import LensProfile
    from os_optics.assembly_plan.kernel.lens_tube import ThreadInsert
    from os_optics.viewer.lens_tube import lens_tube_scene

    tube = load_mechanical_catalog(_bytes(trial_doc)).identity(TUBE_SKU)
    lens = LensProfile.flat(25.4, 4.)
    insert = ThreadInsert("SM1", "EXTERNAL", .635, 2., inner_diameter_mm=0)
    view = lens_tube_scene(tube, lens, optical_sku="TEST", mode="DUAL_RING", minus=insert, section=True)
    parts = {p.part_id: p for p in view.parts}
    assert parts["end.minus"].bounds[1][0] == pytest.approx(2.)
    assert parts["minus"].bounds[1][0] == pytest.approx((25.4 + 2 - 4) / 2)
    assert view.identity["trial_clear_aperture_mm"] == 0
    assert "OPTICAL_PATH_BLOCKED" in {n["code"] for n in view.notes}


def test_lens_seat_and_tube_coexist_and_round_trip(trial_doc):
    data = _bytes(trial_doc)
    catalog = load_mechanical_catalog(data)
    tube = catalog.identity(TUBE_SKU)
    mount = catalog.identity(MOUNT_SKU)
    assert isinstance(tube, LensTubeIdentityV1) and tube.ring_starts_mm == (1,)
    assert tube.cad_bore_mm == tube.bore_diameter_mm == 26.3
    assert "cad_bore_mm" not in tube.payload()
    assert tube.bore.front_depth_mm is None and tube.bore.rear_depth_mm is None
    assert isinstance(mount, MountIdentityV1) and mount.lens_seat is not None
    assert canonical_mechanical_bytes(catalog) == data

    trial_doc["schema_version"] = "1.1"
    with pytest.raises(MechanicalCatalogError) as error:
        load_mechanical_catalog(_bytes(trial_doc))
    assert "LENS_TUBE requires mechanical schema 1.2" in str(error.value.problems)
    trial_doc["identities"] = [i for i in trial_doc["identities"] if i["kind"] != "LENS_TUBE"]
    assert load_mechanical_catalog(_bytes(trial_doc)).identity(MOUNT_SKU).lens_seat is not None


@pytest.mark.parametrize("starts", [[], [1, 8, 16], [9, 1], [1, 2], [24]])
def test_invalid_cad_ring_layout_is_rejected(trial_doc, starts):
    next(i for i in trial_doc["identities"] if i["kind"] == "LENS_TUBE")["ring_starts_mm"] = starts
    with pytest.raises(MechanicalCatalogError) as error:
        load_mechanical_catalog(_bytes(trial_doc))
    assert error.value.code is MechanicalErrorCode.MECHANICAL_CATALOG_INVALID


def test_local_cli_lists_filters_and_shows_tube(trial_doc, tmp_path, capsys):
    path = tmp_path / "local-trial.json"
    path.write_bytes(_bytes(trial_doc))
    local = ["--mechanical", str(path)]

    assert main(["catalog", "mechanical", "list", *local]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert {"MOUNT", "LENS_TUBE"} <= {row["kind"] for row in listed["identities"]}

    assert main(["catalog", "mechanical", "list", "--kind", "LENS_TUBE", *local]) == 0
    row, = json.loads(capsys.readouterr().out)["identities"]
    assert row["opensci_sku"] == TUBE_SKU
    assert row["facts"]["length_mm"] == 25.4
    assert row["facts"]["outer_diameter_mm"] == 30.5
    assert row["facts"]["bore"]["thread"] == "SM1"

    assert main(["catalog", "mechanical", "show", TUBE_SKU, *local]) == 0
    assert json.loads(capsys.readouterr().out)["identity"]["ring_starts_mm"] == [1]
