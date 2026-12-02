"""The ``MODULATOR`` model kind in the shared contracts (Project, catalog schema 3.7, scene) and the internal test catalog
``fixtures/catalog/test_modulators.v3_7.json``.

The fixture catalog is SYNTHETIC (written by hand for these tests, not a product): a reflective LCOS phase modulator
(``OS-OPT-TEST-SLM-1920X1200-8UM``: 1920 x 1200 pixels at 8 um, fill factor 0.9555, modulating light polarized along local
X, linear 256-level responses at 450 / 532 / 808 nm, no stated reflectance) and a digital micromirror device
(``OS-OPT-TEST-DMD-1920X1080-7P56UM``: 1920 x 1080 mirrors at 7.56 um, +12 / -12 deg about the 45 deg axis, fill factor 0.92,
mirror reflectance 0.88).

Old documents keep their bytes and hashes: the new Project field ``modulator_pattern`` defaults to ``None`` and is omitted,
so the content hash of every Project fixture is the one recorded before the modulator contracts (pinned below), and a
catalog of an earlier schema (3.0 to 3.6) validates and serializes as before.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from os_optics._vendor.shared_contracts.common.hashes import osc1_digest
from os_optics._vendor.shared_contracts.design_catalog import (
    DESIGN_ROLES_BY_CATEGORY,
    ModulatorModelV1,
    OpticalCategory,
    PublicOpticalCatalogV2,
    catalog_schema_3_7_features,
    required_catalog_schema_version,
)
from os_optics._vendor.shared_contracts.optical_design import ProjectDocumentV2
from os_optics._vendor.shared_contracts.optical_view import MODULATOR_SURFACE_ID, OpticBodyGeometryV1
from os_optics.local import load_public_catalog, lower_project
from os_optics.local.configurations import lower_configurations
from os_optics.local.errors import LocalRunError, LocalRunErrorCode
from os_optics.optical_view import optic_mesh, section
from os_optics.optical_view.builder import optic_body

from catalog_store_helpers import FIXTURE_CATALOG, REAL_CATALOG
from declared_helpers import declared_component, with_models
from local_helpers import plane, project, source

FIXTURES = Path(__file__).parent / "fixtures"
MODULATOR_CATALOG = FIXTURES / "catalog" / "test_modulators.v3_7.json"
PRISM_CATALOG = FIXTURES / "catalog" / "test_polarizing_prisms.v3_5.json"
SLM = "OS-OPT-TEST-SLM-1920X1200-8UM"
DMD = "OS-OPT-TEST-DMD-1920X1080-7P56UM"
FACE_FRAME = {"origin": "REFLECTING_FACE_CENTER", "reference_axis": "FACE_NORMAL", "nominal_propagation": "REFLECTED_ABOUT_+Z",
              "optical_axis": "+Z", "symmetry": "NONE"}

#: ``content_hash`` of every Project fixture, recorded with the contracts before the ``MODULATOR`` kind (commit ae716e8^).
PROJECT_FIXTURE_HASHES = {
    "beam_role_review/a10_mz_filters.json": "752156079fa7019b9fa6eb1247a909ec006827a54bb022aaad8da0c85aaf2152",
    "beam_role_review/a3_nd4_max.json": "f2527bbc66bf9f5732d9be9d3020b18069f7ceb678843de8e691fa5fbe8d7919",
    "beam_role_review/a3_nd4_none.json": "df80c4f71c8861b948036f12c050cbd9340b29f84bc6225f350467645a53ca29",
    "beam_role_review/a3_nd4abs_max.json": "4dac830c4dd27bf9f23f4f5de490d39f01d208b7fa468f9f84ffccdaa3dad4a4",
    "beam_role_review/a4_pick_nosrc_multi.json": "97aa62d7b8db39f6b2ec061df8f8543e1e582f741e45cc2cb344c68396490020",
    "beam_role_review/a5_multiline_nosrc.json": "2089529f88cb943d120b38127075034fe99cf039b93a149ae56aa6a1971f859c",
    "beam_role_review/a9_leak_min0.json": "eaf4d6b8379b2893cd407e83f95ba2cf4ecbe479822f166a55590aeb822a4632",
    "beam_role_review/a9_leak_pos.json": "6652afff26bfdf356b7ab4235c072758fdf4be6f6a6cb634fec57089ceff4b8f",
    "beam_role_review/a9_leak_tv0.json": "1da9526d13f1c91cdb86624315a10f39ae25466b0a0a34f52aaeb8d42151ac5c",
    "cavity/two_mirror_cavity_probe.json": "aaf0790378b8bd29cef14ecb3c8d71a6ac2e94a5d156d23bbc339d950883f05f",
    "composition/mzi_cascade_x8.project.json": "51d29a0108422fb7d6c92064ad160fd8c2954312ba709032de6924cc0a473f72",
    "configurations/zoom_35_70_105.json": "52a88b32daed55f83fee3b0107bfa0db9c0c7b810a436c16989f2ecdb630f8fc",
    "designs/dark_port_module.workspace.json/project": "d04de3a7863127f4b65ed858b4a4c640745933b2fdf01cfe1ad439b1db4f518d",
    "designs/mach_zehnder.project.json": "6d84024a77fa45e189f1e1296ea90eda8704ece3ef35f569cda26397d255d0f5",
    "designs/plate_blocked.project.json": "7a9ca16eb684c77080bf85c4c796432270d414e74747b8b772e6a3aa76ea5899",
    "designs/prism_fold.project.json": "f5c8f4e8bfcabf89709ba8c43070d45492160471a892e97dafb9d16e83a4c7c7",
    "ideal_lens_band.project.json": "0abfcf30cf6b839cb998de7502acc7614d24891a6b9a18f2588f225e47a86a66",
    "regressions/annular_probe_project.json": "f075b7080a1bf03aaf328ce28e8124679b3328bb350402aaa82f0d87e2902bab",
    "regressions/faint_leak_project.json": "28106a9026be5af02985619ddf5bd7e53ff9016dd9222f1bfe19d3449a27872b",
    "rotation/rotation_benches.json/projects/acylinder": "e263564b618406f6942226112ae7a0721ab2fdf7dac4d40902cc05430bb6bf42",
    "rotation/rotation_benches.json/projects/afocal_pair": "3d2e1b9a59f607c4cf9cf1afece780a5e284e64b8de9516765fb729e934ef677",
    "rotation/rotation_benches.json/projects/expander_module": "e15e084f3bc387718c0ba698c04c2658469cfe33e37b8124ac432e1c7f414b4a",
    "rotation/rotation_benches.json/projects/periscope_module": "87a6cfcbf067919ae5b3df19fdef6ed615a5c3bac408da4ab28da86588260ae6",
    "rotation/rotation_benches.json/projects/relay_rotated": "395ad3b551b142eb02335b53c26af309cb0206d3bfa0b5f36bdbd3c4369e433c",
    "rotation/rotation_benches.json/projects/rotated_layout": "df1b39837f4d25723d9a4b22eaea2aae84b07034057e3c7a2ba8fe2e515f7ead",
    "rotation/rotation_benches.json/projects/splitter_window_module": "f02746194b05c1d3dd08326a850c2287d9dd303d863a5339964bd3d0b19c8e18",
    "rotation/rotation_benches.json/projects/two_source_combiner": "6f284f23d1cb9b7d63e73dcb3f151ad7b0383336fe432b2fd0d00a6f50b6fcfa",
    "scope/thin_lens_band.project.json": "0abfcf30cf6b839cb998de7502acc7614d24891a6b9a18f2588f225e47a86a66",
}
#: ``osc1_digest`` of the serialized catalog fixtures (as stated, and stated as schema 3.6), recorded before the kind.
CATALOG_HASHES = {
    (FIXTURE_CATALOG.name, "3.0"): "725b0a2cbab3c301c0307591b119f96f8713fdf81920852ed50ce710840efa80",
    (FIXTURE_CATALOG.name, "3.6"): "97bd49e6cd2234b330d67a704943e81a882663dbab64284707f3bd19f29cc6eb",
    (PRISM_CATALOG.name, "3.5"): "1131963820fd242bc9a8c81679bb21cfc44d32c9fd0b36ab2827c9f07d27bdb8",
    (PRISM_CATALOG.name, "3.6"): "b43f9c7840b0938bcc2a3207793d1bc85730505a2f5b462faa1c02a998dd63c6",
}


def _projects(node, where):
    if isinstance(node, dict):
        if node.get("schema") == "opensci.project":
            yield where, node
            return
        for key, value in node.items():
            yield from _projects(value, f"{where}/{key}")
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from _projects(value, f"{where}[{i}]")


def project_fixtures() -> dict[str, dict]:
    """Every Project document of the test fixtures (a file's own, or one nested in it), but the Project-operation
    regressions (their documents are intermediate edits, incomplete by design)."""

    found = {}
    for path in sorted(FIXTURES.rglob("*.json")):
        if path.name == "project_ops_regressions.json":
            continue
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        found.update(_projects(document, path.relative_to(FIXTURES).as_posix()))
    return found


def modulator_catalog() -> dict:
    return json.loads(MODULATOR_CATALOG.read_text(encoding="utf-8"))


def lcos_model(**update) -> dict:
    model = {"model_kind": "MODULATOR", "model_version": "1", "mechanism": "LCOS_PHASE", "status": "DECLARED",
             "pixel_count": [64, 32], "pitch_mm": ["0.008", "0.008"], "fill_factor": "0.95", "modulated_polarization_angle_deg": "0",
             "phase_responses": [{"kind": "LINEAR", "wavelength_nm": "532", "levels": 256, "stroke_rad": "6.5", "data_kind": "ASSUMED"}]}
    model.update(update)
    return model


def dmd_model(**update) -> dict:
    model = {"model_kind": "MODULATOR", "model_version": "1", "mechanism": "DMD_BINARY_TILT", "status": "DECLARED",
             "pixel_count": [64, 32], "pitch_mm": ["0.00756", "0.00756"], "fill_factor": "0.92", "on_tilt_deg": "12",
             "off_tilt_deg": "-12", "tilt_axis_angle_deg": "45", "mirror_reflectance": "0.88"}
    model.update(update)
    return model


def modulator_project(model: dict, pattern: dict | None) -> dict:
    device = declared_component("SLM", "other_optical", "slm", position=(0.0, 0.0, 0.0), quaternion=(1.0, 0.0, 0.0, 0.0))
    if pattern is not None:
        device["modulator_pattern"] = pattern
    doc = project([source(position=(0.0, 0.0, 100.0), wavelength_nm=532.0, quaternion=(0.0, 1.0, 0.0, 0.0)), device],
                  [plane("OUT", (0.0, 0.0, 150.0), quaternion=(1.0, 0.0, 0.0, 0.0))])
    return with_models(doc, [{"model_id": "slm", "model": model, "frame": FACE_FRAME}])


# ------------------------------------------------------------------------------------------------ old documents


def test_every_project_fixture_keeps_its_content_hash():
    hashes = {where: ProjectDocumentV2.model_validate(document).content_hash() for where, document in project_fixtures().items()}
    assert hashes == PROJECT_FIXTURE_HASHES


def test_every_project_fixture_compiles():
    catalogs = {json.loads(path.read_bytes())["catalog_version"]: path.read_bytes() for path in (FIXTURE_CATALOG, PRISM_CATALOG)}
    if REAL_CATALOG.is_file():
        catalogs[json.loads(REAL_CATALOG.read_bytes())["catalog_version"]] = REAL_CATALOG.read_bytes()
    compiled = 0
    for where, document in project_fixtures().items():
        versions = {c["product"].get("catalog_version") for c in document["components"] if c.get("product")}
        if versions - set(catalogs):
            continue  # (a pinned release not held here: the real-catalog tests download it)
        catalog = catalogs[versions.pop()] if versions else None
        if document.get("configurations"):
            assert lower_configurations(document, catalog), where
        else:
            assert lower_project(document, catalog).elements, where
        compiled += 1
    assert compiled >= len(PROJECT_FIXTURE_HASHES) - 12  # (at most the real-catalog Projects are left to the download)


@pytest.mark.parametrize(("name", "version"), sorted(CATALOG_HASHES))
def test_an_earlier_catalog_validates_and_serializes_as_before(name, version):
    document = dict(json.loads((FIXTURES / "catalog" / name).read_bytes()), schema_version=version)
    catalog = PublicOpticalCatalogV2.model_validate(document)
    assert osc1_digest(catalog.model_dump(mode="json", exclude_none=True)) == CATALOG_HASHES[(name, version)]
    assert not catalog_schema_3_7_features(catalog.coatings, catalog.products)
    assert required_catalog_schema_version(catalog.coatings, catalog.products, catalog.materials) != "3.7"


# ------------------------------------------------------------------------------------------------ the test catalog


def test_the_test_modulator_catalog_loads_with_both_products():
    catalog = load_public_catalog(MODULATOR_CATALOG.read_bytes())
    assert catalog.schema_version == "3.7" and catalog.categories_offered == (OpticalCategory.MODULATOR,)
    assert required_catalog_schema_version(catalog.coatings, catalog.products, catalog.materials) == "3.7"
    assert "DECLARED" not in MODULATOR_CATALOG.read_text(encoding="utf-8")
    slm, dmd = catalog.get(SLM), catalog.get(DMD)
    (lcos,) = slm.simulation_models
    assert isinstance(lcos, ModulatorModelV1) and lcos.mechanism == "LCOS_PHASE" and slm.form.value == "LCOS_PHASE_MODULATOR"
    assert lcos.pixel_count == (1920, 1200) and lcos.pitch_mm == ("0.008", "0.008") and lcos.fill_factor == "0.9555"
    assert lcos.modulated_polarization_angle_deg == "0" and lcos.reflectance is None
    assert [(r.kind, r.wavelength_nm, r.levels, r.stroke_rad) for r in lcos.phase_responses] == [
        ("LINEAR", "450", 256, "7.5"), ("LINEAR", "532", 256, "6.5"), ("LINEAR", "808", 256, "4.25")]
    (tilt,) = dmd.simulation_models
    assert tilt.mechanism == "DMD_BINARY_TILT" and dmd.form.value == "DIGITAL_MICROMIRROR_DEVICE"
    assert (tilt.pixel_count, tilt.pitch_mm, tilt.fill_factor) == ((1920, 1080), ("0.00756", "0.00756"), "0.92")
    assert (tilt.on_tilt_deg, tilt.off_tilt_deg, tilt.tilt_axis_angle_deg, tilt.mirror_reflectance) == ("12", "-12", "45", "0.88")
    assert DESIGN_ROLES_BY_CATEGORY[OpticalCategory.MODULATOR] == frozenset({"other_optical"})


def test_a_modulator_product_needs_schema_3_7_and_its_forms_mechanism():
    document = modulator_catalog()
    with pytest.raises(ValidationError, match="3.7"):
        PublicOpticalCatalogV2.model_validate(dict(document, schema_version="3.6"))
    swapped = copy.deepcopy(document)
    swapped["products"][0]["form"] = "LCOS_PHASE_MODULATOR"  # (the DMD's model under the LCOS form)
    with pytest.raises(ValidationError, match="LCOS_PHASE modulator, not DMD_BINARY_TILT"):
        PublicOpticalCatalogV2.model_validate(swapped)
    small = copy.deepcopy(document)
    small["products"][1]["specifications"]["clear_aperture_dimensions_mm"]["value"] = ["15", "9.6"]
    with pytest.raises(ValidationError, match="pixel array"):
        PublicOpticalCatalogV2.model_validate(small)
    outside = copy.deepcopy(document)
    outside["products"][1]["simulation_models"][0]["phase_responses"][2]["wavelength_nm"] = "900"
    with pytest.raises(ValidationError, match="working band"):
        PublicOpticalCatalogV2.model_validate(outside)


# ------------------------------------------------------------------------------------------------ the Project


def test_a_declared_modulator_component_carries_a_pattern_and_omits_none():
    without = ProjectDocumentV2.model_validate(modulator_project(lcos_model(), None))
    assert "modulator_pattern" not in without.payload()["components"][1]
    uniform = ProjectDocumentV2.model_validate(modulator_project(lcos_model(), {"kind": "UNIFORM", "content": "LEVELS", "value": "128"}))
    assert uniform.payload()["components"][1]["modulator_pattern"] == {"kind": "UNIFORM", "content": "LEVELS", "value": "128"}
    assert uniform.content_hash() != without.content_hash()
    file = {"kind": "FILE", "content": "BINARY", "file_name": "frame_01.npy", "sha256": "ab" * 32}
    ProjectDocumentV2.model_validate(modulator_project(dmd_model(), file))


def test_a_pattern_must_suit_the_components_modulator():
    with pytest.raises(ValidationError, match="shows LEVELS or PHASE_RAD patterns, not BINARY"):
        ProjectDocumentV2.model_validate(modulator_project(lcos_model(), {"kind": "UNIFORM", "content": "BINARY", "value": "1"}))
    with pytest.raises(ValidationError, match="shows BINARY patterns"):
        ProjectDocumentV2.model_validate(modulator_project(dmd_model(), {"kind": "UNIFORM", "content": "PHASE_RAD", "value": "0"}))
    with pytest.raises(ValidationError, match="phase_responses"):
        ProjectDocumentV2.model_validate(modulator_project(lcos_model(phase_responses=None),
                                                           {"kind": "UNIFORM", "content": "LEVELS", "value": "3"}))
    with pytest.raises(ValidationError):
        ProjectDocumentV2.model_validate(modulator_project(lcos_model(), {"kind": "FILE", "content": "PHASE_RAD", "file_name": "../x.npy",
                                                                          "sha256": "ab" * 32}))
    doc = modulator_project(lcos_model(), None)
    doc["components"][0]["modulator_pattern"] = {"kind": "UNIFORM", "content": "PHASE_RAD", "value": "0"}  # (on the source)
    with pytest.raises(ValidationError, match="modulator_pattern"):
        ProjectDocumentV2.model_validate(doc)


def test_a_declared_modulator_states_the_face_frame():
    doc = modulator_project(lcos_model(), None)
    doc["optical_models"][0]["frame"] = {"origin": "FIRST_SURFACE_VERTEX", "symmetry": "NONE"}  # (a transmissive frame)
    with pytest.raises(ValidationError, match="MODULATOR"):
        ProjectDocumentV2.model_validate(doc)


def test_this_runtime_reads_a_modulator_and_refuses_to_simulate_it():
    with pytest.raises(LocalRunError) as caught:
        lower_project(modulator_project(lcos_model(), {"kind": "UNIFORM", "content": "PHASE_RAD", "value": "0"}))
    assert {p.code for p in caught.value.problems} == {LocalRunErrorCode.SIMULATION_MODEL_UNSUPPORTED}
    assert "MODULATOR" in str(caught.value)


@pytest.mark.parametrize(("sku", "pattern"), [(SLM, {"kind": "UNIFORM", "content": "PHASE_RAD", "value": "0"}),
                                              (DMD, {"kind": "UNIFORM", "content": "BINARY", "value": "1"})])
def test_a_catalog_modulator_is_read_and_refused_alike(sku, pattern):
    device = {"instance_id": "M", "optical_role": "other_optical", "product": {"optical_sku": sku, "catalog_version": "2000-01-01.1"},
              "nominal_pose": {"position_mm": [0.0, 0.0, 0.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}, "modulator_pattern": pattern}
    doc = project([source(position=(0.0, 0.0, 100.0), wavelength_nm=532.0, quaternion=(0.0, 1.0, 0.0, 0.0)), device],
                  [plane("OUT", (0.0, 0.0, 150.0), quaternion=(1.0, 0.0, 0.0, 0.0))])
    with pytest.raises(LocalRunError) as caught:
        lower_project(doc, MODULATOR_CATALOG.read_bytes())
    assert {p.code for p in caught.value.problems} == {LocalRunErrorCode.SIMULATION_MODEL_UNSUPPORTED}


# ------------------------------------------------------------------------------------------------ scene


def test_a_modulator_body_is_one_modulator_plane_inside_its_face():
    body = OpticBodyGeometryV1(kind="OPTIC_BODY", shape="BOX", center_mm=(0.0, 0.0, -1.0), half_extents_mm=(8.5, 5.5, 1.0),
                               model_kind="MODULATOR", fidelity="IDEAL_THIN_ELEMENT", basis="PROJECT_DECLARED_MODEL", edge_half_widths_mm=(8.5, 5.5),
                               surfaces=({"surface_id": MODULATOR_SURFACE_ID, "role": "MODULATOR", "vertex_z_mm": 0.0,
                                          "clear_half_widths_mm": (7.68, 4.8)},))
    assert body.surfaces[0].role.value == "MODULATOR" and MODULATOR_SURFACE_ID == "modulator"


def test_a_catalog_modulator_is_drawn_as_its_pixel_array_inside_its_face():
    catalog = load_public_catalog(MODULATOR_CATALOG.read_bytes())
    slm = catalog.get(SLM)
    body = optic_body(slm, slm.simulation_models[0], catalog)
    assert (body.model_kind, body.fidelity.value) == ("MODULATOR", "IDEAL_THIN_ELEMENT")
    assert body.edge_half_widths_mm == (8.5, 5.5) and body.surfaces[0].clear_half_widths_mm == (7.68, 4.8)
    assert body.surfaces[0].surface_id == MODULATOR_SURFACE_ID and body.surfaces[0].vertex_z_mm == 0.0
    assert [material for material, _ in optic_mesh.draw_body(body).meshes()][0] == "mirror_face"
    assert section.element_section(body)["surfaces"]
