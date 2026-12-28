"""Static translation stage identities in explicit local mechanical catalogs."""

import json
from dataclasses import replace

import pytest

from mechanical_fixture import OPENSCI_FIXTURE, fixture_document
from os_optics.assembly_plan.kernel.catalog import KernelCatalog, KTranslationStage
from os_optics.assembly_plan.mechanical import (
    MechanicalCatalogError,
    MechanicalSources,
    TranslationStageIdentityV1,
    canonical_mechanical_bytes,
    load_mechanical_catalog,
    load_mechanical_document,
    seal_mechanical_document,
)
from os_optics.cli import main

VARIANTS = (
    ("S", ["single"], ["X"], [0.012, 0.012, 25.0], 65.0, "M3-6H"),
    ("XY", ["lower", "upper"], ["X", "Y"], [-0.012010, 0.0, 38.0], 64.9986, "M3-6H"),
    ("XZ", ["X", "Z"], ["X", "Z"], [-0.784319, 50.45, 62.489919], 64.8222, 2.413),
    ("YZ", ["Y", "Z"], ["Y", "Z"], [-0.000777, 47.307069, 62.270714], 64.8222, 2.518),
    ("XYZ", ["X", "Y", "Z"], ["X", "Y", "Z"], [-0.000077, 47.224138, 75.500114], 64.8222, 2.413),
)
SPEC_KEYS = (
    "control", "drive", "guide", "locking", "total_travel_mm", "base_fastener", "output_thread", "thread_scope",
)
CAD_KEYS = (
    "axis_keys", "guide_axes", "output_origin_mm", "output_normal", "output_size_mm",
    "base_counterbores_uv_mm", "output_taps_uv_mm", "auxiliary_uv_mm", "auxiliary_spec",
)


def stage_row(variant):
    token, keys, guides, origin, span, auxiliary = variant
    count = len(keys)
    axes = "axis" if count == 1 else "axes"
    series_only = token in ("XZ", "YZ")
    square = [[-12.5, -12.5], [-12.5, 12.5], [12.5, -12.5], [12.5, 12.5]]
    line = [[-25.0, 0.0], [0.0, 0.0], [25.0, 0.0]] if token == "S" else [[0.0, -25.0], [0.0, 0.0], [0.0, 25.0]]
    basis = dict.fromkeys(SPEC_KEYS, "DATASHEET") | dict.fromkeys(CAD_KEYS, "CAD_DERIVED")
    if auxiliary == "M3-6H":
        basis["auxiliary_spec"] = "DATASHEET"
    return dict(
        kind="TRANSLATION_STAGE", opensci_sku=f"OS-MECH-STAGE-{token}-T25",
        display_name=f"Manual translation stage, {count} {axes}, 25 mm",
        display_name_zh_cn=f"手动位移台，{count} 轴，25 毫米",
        description="Total travel per axis. Reference pose only.",
        description_zh_cn="行程为每轴全程，仅显示参考姿态。",
        profile={"kind": "SINGLE", "conservative_parameters": []}, visual=[],
        color_rgb=[0.2, 0.2, 0.2], basis=basis,
        control="MANUAL", drive="METRIC_MICROMETER", guide="CROSSED_ROLLER",
        locking="SIDE_PLATE", total_travel_mm=25.0, base_fastener="M6",
        output_thread="M6" if series_only else "M6-6H", thread_scope="SERIES" if series_only else "DRAWING",
        axis_keys=keys, guide_axes=guides, output_origin_mm=origin,
        output_normal="+Y" if "Z" in guides else "+Z", output_size_mm=[span, 65.0],
        base_counterbores_uv_mm=[[-25.0, -25.0], [-25.0, 25.0], [25.0, -25.0], [25.0, 25.0]],
        output_taps_uv_mm=sorted(square + line),
        auxiliary_uv_mm=[[-19.05, 0.0], [0.0, -19.05], [0.0, 19.05], [19.05, 0.0]],
        auxiliary_spec=(dict(kind="THREAD", thread=auxiliary) if auxiliary == "M3-6H"
                        else dict(kind="BORE", diameter_mm=auxiliary)),
    )


def catalog_bytes(*rows, version="1.2"):
    doc = fixture_document(OPENSCI_FIXTURE)
    doc["schema_version"] = version
    doc["identities"] = sorted([*doc["identities"], *rows], key=lambda row: row["opensci_sku"])
    return canonical_mechanical_bytes(seal_mechanical_document(doc))


def test_round_trip_and_kernel_index():
    rows = [stage_row(variant) for variant in VARIANTS]
    data = catalog_bytes(*rows)
    catalog = load_mechanical_catalog(data)
    assert canonical_mechanical_bytes(catalog) == data
    assert len(catalog.identities) == len(fixture_document(OPENSCI_FIXTURE)["identities"]) + 5
    kernel = KernelCatalog.from_sources(MechanicalSources.of(data))
    assert [view.identity for view in kernel.translation_stages] == sorted(row["opensci_sku"] for row in rows)
    for row in rows:
        sku = row["opensci_sku"]
        stage = catalog.identity(sku)
        view = kernel.member(sku)
        assert isinstance(stage, TranslationStageIdentityV1)
        assert isinstance(view, KTranslationStage)
        assert view.role == "TRANSLATION_STAGE"
        assert view.translation_stage == stage
        assert stage.payload() == row
        assert kernel.restricted_to({sku}).translation_stages == (view,)
    assert kernel.restricted_to(set()).translation_stages == ()
    with pytest.raises(ValueError, match="duplicate identity"):
        replace(kernel, translation_stages=(view, view))


@pytest.mark.parametrize("version", ["1.0", "1.1"])
def test_old_schema_rejected(version):
    with pytest.raises(MechanicalCatalogError) as error:
        load_mechanical_document(catalog_bytes(stage_row(VARIANTS[0]), version=version))
    assert "TRANSLATION_STAGE requires mechanical schema 1.2" in str(error.value.problems)


@pytest.mark.parametrize("source", ["STORE", "PLAN"])
def test_implicit_source_rejected(source):
    with pytest.raises(MechanicalCatalogError, match="TRANSLATION_STAGE requires an explicit local"):
        load_mechanical_document(catalog_bytes(stage_row(VARIANTS[0])), source=source)
    legacy = load_mechanical_document(catalog_bytes(version="1.0"), source=source)
    assert not any(isinstance(row, TranslationStageIdentityV1) for row in legacy.document.identities)


@pytest.mark.parametrize("source", ["DIRECT", "FILE", "ENVIRONMENT"])
def test_explicit_source_accepted(source):
    row = stage_row(VARIANTS[0])
    assert load_mechanical_document(catalog_bytes(row), source=source).document.identity(row["opensci_sku"])


@pytest.mark.parametrize("field", [*SPEC_KEYS, *CAD_KEYS, "visual", "basis"])
def test_engineering_fields_required(field):
    row = stage_row(VARIANTS[0])
    del row[field]
    with pytest.raises(ValueError, match=field):
        TranslationStageIdentityV1.model_validate(row)


@pytest.mark.parametrize(("field", "value"), [
    ("axis_keys", ["Z", "X"]),
    ("guide_axes", ["Y", "Z"]),
    ("total_travel_mm", True),
    ("total_travel_mm", "25"),
    ("total_travel_mm", 12.5),
    ("output_origin_mm", [0, 50, float("inf")]),
    ("output_origin_mm", [0, 50, float("nan")]),
    ("output_origin_mm", [0, 50, 0]),
    ("output_origin_mm", [0, 0, 62]),
    ("output_origin_mm", None),
    ("output_normal", "+Z"),
    ("output_size_mm", [32.0, 65.0]),
    ("output_thread", "M6-6H"),
    ("thread_scope", "DRAWING"),
    ("base_counterbores_uv_mm", [[-19.05, 0], [0, -19.05], [0, 19.05], [19.05, 0]]),
    ("output_taps_uv_mm", [[-25, 0], [-12.5, -12.5], [-12.5, 12.5], [0, 0], [12.5, -12.5], [12.5, 12.5], [25, 0]]),
    ("auxiliary_uv_mm", [[19.05, 0], [0, -19.05], [0, 19.05], [-19.05, 0]]),
    ("auxiliary_spec", {"kind": "THREAD", "thread": "M3-6H"}),
    ("auxiliary_spec", {"kind": "BORE", "diameter_mm": "2.413"}),
    ("archive_sha256", "0" * 64),
    ("offer_sku_id", "123456789"),
    ("evidence", []),
    ("resolution_mm", 0.01),
    ("negative_limit_mm", -12.5),
    ("visual", [{"kind": "BOX", "finish": "BODY", "min_mm": [0, 0, 0], "max_mm": [1, 1, 1]}]),
])
def test_reject_invalid_geometry_and_private_fields(field, value):
    row = stage_row(VARIANTS[2])
    with pytest.raises(ValueError):
        TranslationStageIdentityV1.model_validate(row | {field: value})


@pytest.mark.parametrize("variant", VARIANTS)
def test_auxiliary_basis_matches_hole_spec(variant):
    row = stage_row(variant)
    assert TranslationStageIdentityV1.model_validate(row)
    basis = row["basis"]
    basis["auxiliary_spec"] = "DATASHEET" if basis["auxiliary_spec"] == "CAD_DERIVED" else "CAD_DERIVED"
    with pytest.raises(ValueError, match="auxiliary_spec requires"):
        TranslationStageIdentityV1.model_validate(row)


def test_cli_explicit_list_and_show(tmp_path, capsys):
    row = stage_row(VARIANTS[-1])
    path = tmp_path / "mechanical.json"
    path.write_bytes(catalog_bytes(row))
    local = ["--mechanical", str(path)]
    assert main(["catalog", "mechanical", "list", "--kind", "TRANSLATION_STAGE", *local]) == 0
    rows = json.loads(capsys.readouterr().out)["identities"]
    assert [entry["opensci_sku"] for entry in rows] == [row["opensci_sku"]]
    assert rows[0]["facts"]["guide_axes"] == ["X", "Y", "Z"]
    assert rows[0]["facts"]["total_travel_mm"] == 25.0

    assert main(["catalog", "mechanical", "show", row["opensci_sku"], *local]) == 0
    assert json.loads(capsys.readouterr().out)["identity"] == row
