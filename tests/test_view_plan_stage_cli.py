"""Native stage preview through the actual plan directory and view command."""

import json
from hashlib import sha256
from math import cos, radians, sin

import numpy as np
import plan_projection_fixture as fx
import pytest
from test_mechanical_translation_stage import VARIANTS, catalog_bytes, stage_row
from test_plan_stage_binding import adjust, derive, trial as trial
from test_plan_translation_stage import inputs  # noqa: F401
from test_translation_stage_kernel import BOARD, PAYLOAD, stage_sku
from test_viewer_display_geometry import Assets, _binding, _entry, _part

from os_optics import assembly_plan, cli
from os_optics.assembly_plan.contract import ItemRoleV1, StagePlacementV1
from os_optics.assembly_plan.derive import derive_plan_content
from os_optics.assembly_plan.kernel.catalog import KernelCatalog
from os_optics.assembly_plan.mechanical import MechanicalSources
from os_optics.assembly_plan.workflow import default_options
from os_optics.local import load_public_catalog
from os_optics.viewer import model_loader, plan_view_scene
from os_optics.viewer.model import ViewMesh


def test_view_mixed_plan_dir_with_explicit_stage_catalog(tmp_path, capsys, monkeypatch):
    mechanical = tmp_path / "mechanical.json"
    mechanical.write_bytes(catalog_bytes(stage_row(VARIANTS[1])))
    plan_dir = tmp_path / "plan"
    sources = MechanicalSources.of(mechanical.read_bytes())
    kernel = KernelCatalog.from_sources(sources)
    board = kernel.member(BOARD)
    design = fx.project()
    baseline = derive_plan_content(
        design, load_public_catalog(fx.FIXTURE_CATALOG), sources, default_options(sources),
        kcatalog=kernel.with_boards((board,)),
    )
    frame = baseline.content["frame"]
    # Put the freely placed observation at the target in the mixed assembly's board frame.
    tx, ty, tz = frame["translation_mm"]
    angle = radians(frame["yaw_deg"])
    x, y = 212.48799 - tx, 215.5 - ty
    target = (cos(angle) * x + sin(angle) * y, -sin(angle) * x + cos(angle) * y, 46. - tz)
    project = design.payload()
    project["observations"].append({
        "observation_id": "STAGE-OBS", "pose": fx.pose(target),
        "aperture": {"shape": "circle", "radius_mm": 2.5},
    })
    plan = assembly_plan.derive_plan(
        project, out_dir=plan_dir, mechanical=(mechanical,),
        options={"translation_stage": {
            "observation_id": "STAGE-OBS", "board_sku": BOARD, "payload": PAYLOAD,
            "required_normal": "+Z", "local_axes": ("X", "Y"), "stage_sku": stage_sku("XY"),
            "holes": ((7, 7), (7, 9), (9, 7), (9, 9)), "yaw_deg": 0, "assume_midstroke": True,
        }},
    )
    item = next(item for item in plan.revision.items if item.role is ItemRoleV1.TRANSLATION_STAGE)
    assert isinstance(item.stage, StagePlacementV1)
    assert item.stage.positions_mm["upper"] == pytest.approx(3.0)
    assert any(item.role is ItemRoleV1.MOUNT for item in plan.revision.items)

    from os_optics.catalog import display_geometry

    requests = []

    def open_catalog(**options):
        requests.append(options)
        return display_geometry.DisplayAssets(**{
            key: options[key] for key in ("mechanical_version", "mechanical_sha256", "usage")
        })

    monkeypatch.setattr(display_geometry, "open_display_catalog", open_catalog)
    shots = tmp_path / "shots"
    html = tmp_path / "view.html"
    code = cli.main([
        "view", str(plan_dir), "--revision", "1", "--mechanical", str(mechanical), "--catalog", str(fx.FIXTURE_CATALOG),
        "--snapshot", str(shots), "--views", "iso", "--size", "400x300", "--write-html", str(html),
    ])
    captured = capsys.readouterr()
    assert code == 0, captured
    assert "Stage component view only" in captured.err
    summary = json.loads((shots / "scene_summary.json").read_text(encoding="utf-8"))
    assert summary["identity"]["observation_id"] == "STAGE-OBS"
    assert summary["identity"]["positions_mm"]["upper"] == pytest.approx(3.0)
    assert any("Stage component view only" in note for note in summary["notes"])
    assert "MOUNT" not in summary["parts_by_class"]
    assert "PLAN_TRANSLATION_STAGE_ONLY" in html.read_text(encoding="utf-8")
    assert summary["identity"]["plan_state"] == "INCOMPLETE"
    assert requests == [dict(zip(("mechanical_version", "mechanical_sha256"), _binding(plan.revision)),
                             usage="export", fetch=False, automatic=False)]
    code = cli.main([
        "view", str(plan_dir), "--mechanical", str(mechanical), "--catalog", str(fx.FIXTURE_CATALOG),
        "--snapshot", str(shots), "--views", "iso", "--size", "400x300", "--fetch-display",
    ])
    assert code == 0, capsys.readouterr()
    assert requests[-1]["fetch"] is True


def _cad_ref(sku, keys, raw, fmt):
    digest = sha256(raw).hexdigest()
    prefix = "#" if fmt == "STEP" else "IGES:DE:"
    return dict(opensci_sku=sku, format=fmt, sha256=digest, unit="mm", size_bytes=len(raw), cacheable=False,
               frame=dict(origin_mm=(0., 0., 0.), x=(1., 0., 0.), y=(0., 1., 0.), z=(0., 0., 1.)),
               groups=[dict(body_key=key, entity_ids=[f"{prefix}{i * 2 + 1}"]) for i, key in enumerate(keys)])


@pytest.mark.parametrize("fmt", ["STEP", "IGS"])
def test_plan_reopen_and_adjust_reuse_authorized_local_cad(trial, monkeypatch, fmt):
    plan = derive(trial)
    _, _, sources, folder = trial
    revision, context, _ = assembly_plan.open_plan_view(folder, **sources)
    item = revision.item("stg-1")
    sku = item.stage.stage_sku
    keys = ("base", *item.stage.axis_keys)
    raw = b"synthetic CAD source"
    digest = sha256(raw).hexdigest()
    cad = _cad_ref(sku, keys, raw, fmt)
    assets = Assets(_binding(revision), [_entry(sku, cad=cad)], {digest: raw}, usage="internal_trial")
    decoded = []

    def load(data, ref):
        assert data == raw
        decoded.append(ref)
        return tuple(
            ViewMesh(np.array([[1., 0., i], [2., 0., i], [1., 0., i + 1.]]), np.array([[0, 1, 2]]),
                     (0.2, 0.4, 0.6), 1., "CAD", normals=np.tile([0., -1., 0.], (3, 1)))
            for i in range(len(ref.groups))
        )

    monkeypatch.setattr(model_loader, "load_cad", load)
    before = plan_view_scene(revision, context, display=assets)
    plan.edit([adjust("upper", 2)])
    updated, updated_context, _ = assembly_plan.open_plan_view(folder, **sources)
    after = plan_view_scene(updated, updated_context, display=assets)
    assert assets.reads == [digest, digest]
    assert len(decoded) == 1
    assert after.identity["plan_digest"] == updated.content_digest
    assert after.identity["plan_state"] == updated.status.state.value
    expected = {"base": "stg-1", **{key: f"stg-1.slide.{key}" for key in keys[1:]}}
    for key, part_id in expected.items():
        a, b = _part(before, part_id), _part(after, part_id)
        assert b.facts["item_id"] == "stg-1"
        assert b.facts["display_body_key"] == key and b.facts["display_source"] == fmt
        assert b.facts["display_fidelity"] == "F2_VENDOR_VISUAL"
        assert b.facts["display_motion_basis"] == "stage_motion_preview_estimate"
        assert b.meshes[0].triangles is a.meshes[0].triangles
        displacement = np.array(updated.item("stg-1").stage.body_offsets_mm[key]) - item.stage.body_offsets_mm[key]
        np.testing.assert_allclose(b.meshes[0].positions - a.meshes[0].positions, np.tile(displacement, (3, 1)))
    plain = plan_view_scene(updated, updated_context)
    assert np.array_equal(_part(after, "stg-1.payload").meshes[0].positions,
                          _part(plain, "stg-1.payload").meshes[0].positions)
    np.testing.assert_array_equal(after.markers[0].position, plain.markers[0].position)

    # Reapproval of the same bytes with a different full ref must be decoded.
    replacement = dict(cad, frame=dict(cad["frame"], origin_mm=(1., 0., 0.)))
    assets.catalog = Assets(_binding(revision), [_entry(sku, cad=replacement)], {},
                            usage="internal_trial").catalog
    plan_view_scene(updated, updated_context, display=assets)
    assert len(decoded) == 2
    assert decoded[0].frame != decoded[1].frame

    assets.data.clear()
    rejected = plan_view_scene(updated, updated_context, display=assets)
    assert [part.part_id for part in rejected.parts] == [part.part_id for part in plain.parts]
    assert _part(rejected, "stg-1").facts["display_source"] == "preview"
    assert len(decoded) == 2

    separate = Assets(_binding(revision), [_entry(sku, cad=cad)], {digest: raw}, usage="internal_trial")
    plan_view_scene(updated, updated_context, display=separate)
    assert len(decoded) == 3
    assert decoded[-1] == decoded[0]


def test_swap_reselects_the_new_product_under_the_same_item_id(trial, monkeypatch):
    project, options, sources, folder = trial
    project["observations"][0]["pose"].update(position_mm=[186.715681, 195.95, 62.489919], quaternion_wxyz=[1, 0, 0, 0])
    options["required_normal"] = "+Y"
    plan = derive(trial)
    plan.edit([adjust("z", 2)])
    old, old_context, _ = assembly_plan.open_plan_view(folder, **sources)
    old_sku, new_sku = stage_sku("XZ"), stage_sku("XYZ")
    assert old.item("stg-1").stage.stage_sku == old_sku
    plan.edit([dict(op="set_hardware", item_id="stg-1", opensci_sku=new_sku)])
    new, new_context, _ = assembly_plan.open_plan_view(folder, **sources)
    assert new.item("stg-1").stage.stage_sku == new_sku

    raw = b"synthetic CAD shared by products"
    stages = {old_sku: ("X", "Z"), new_sku: ("X", "Y", "Z")}
    entries = [_entry(sku, cad=_cad_ref(sku, ("base", *stages[sku]), raw, "STEP")) for sku in sorted(stages)]
    assets = Assets(_binding(old), entries, {sha256(raw).hexdigest(): raw}, usage="internal_trial")
    decoded = []

    def load(data, ref):
        assert data == raw
        decoded.append(ref.opensci_sku)
        offset = 10. if ref.opensci_sku == new_sku else 1.
        return tuple(ViewMesh(np.array([[offset, 0., 0.], [offset + 1., 0., 0.], [offset, 0., 1.]]),
                              np.array([[0, 1, 2]]), (0.2, 0.4, 0.6), 1., "CAD")
                     for group in ref.groups)

    monkeypatch.setattr(model_loader, "load_cad", load)
    before = plan_view_scene(old, old_context, display=assets)
    after = plan_view_scene(new, new_context, display=assets)
    again = plan_view_scene(old, old_context, display=assets)
    assert decoded == [old_sku, new_sku]
    assert _part(after, "stg-1").sku == new_sku
    assert _part(after, "stg-1.slide.Y").facts["item_id"] == "stg-1"
    assert all(part.part_id != "stg-1.slide.Y" for part in before.parts)
    assert _part(after, "stg-1").bounds[0][0] - _part(before, "stg-1").bounds[0][0] == pytest.approx(9.)
    np.testing.assert_array_equal(_part(before, "stg-1").meshes[0].positions, _part(again, "stg-1").meshes[0].positions)
