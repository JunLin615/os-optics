"""Plans of imported and customer-owned Projects across the three repairs: placement findings (#136), the base geometry
of a Project with configurations (#135) and a drawing with nothing to dimension (#137). Each case runs through the CLI
derive, then ``show`` (a reopen) and ``check``, which must agree (status, exit code, finding ids), and then ``draw``.

Prescriptions are imported with ``read_prescription_project`` and saved as native Project files; the mechanical
document is passed with ``--mechanical`` and each fixture's sibling optical catalog with ``--catalog``."""

from __future__ import annotations

import io
import json
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import derive_helpers as h
import pytest
from mechanical_fixture import fixture_document
from plan_helpers import BOARD_150, MECHANICAL, catalog

from os_optics.assembly_plan.mechanical import canonical_mechanical_bytes, seal_mechanical_document
from os_optics.cli import main
from os_optics.local import load_public_catalog
from os_optics.prescription import read_prescription_project

FIXTURES = Path(__file__).resolve().parent / "fixtures"
GLASSES = (FIXTURES / "zmx" / "microscope-glasses.json").as_posix()
IMPORTS = {
    "keck": (FIXTURES / "zmx" / "Keck_f13.zmx", GLASSES),
    "kingslake": (FIXTURES / "len" / "kingslake.len", (FIXTURES / "len" / "catalog.json").as_posix()),
    "zoom": (FIXTURES / "zmx" / "zoom" / "US20130335830_Example01P.zmx",
             (FIXTURES / "zmx" / "zoom" / "catalog.json").as_posix()),
    "5000548a": (FIXTURES / "zmx" / "5000548a.zmx", GLASSES),
}
BELOW, OUTSIDE, ABOVE = "PLACEMENT_BELOW_BOARD", "PLACEMENT_OUTSIDE_BOARD", "PLACEMENT_ABOVE_HEIGHT_RANGE"
CONFIGURATION = "CONFIGURATION_NOT_SELECTED"
NOTHING = "DRAWING_NOTHING_TO_DIMENSION"

#: case -> (status, exit of derive and check, board, multiset of the WARNING / ERROR / UNKNOWN codes, draw error code).
EXPECTED = {
    "keck": ("HAS_ERRORS", 1, BOARD_150, {BELOW: 2, ABOVE: 2}, "PLAN_HAS_FINDINGS"),
    "kingslake": ("READY", 0, BOARD_150, {}, NOTHING),
    "zoom": ("READY_WITH_WARNINGS", 0, BOARD_150, {CONFIGURATION: 1}, NOTHING),
    "focus-customer-owned": ("READY", 0, BOARD_150, {}, NOTHING),
    "5000548a": ("READY", 0, BOARD_150, {}, NOTHING),
}


def run(*argv: str, catalog: str | None = None, mechanical: bool = True) -> tuple[int, dict | None]:
    extra = [arg for path in MECHANICAL for arg in ("--mechanical", path)] if mechanical else []
    extra += ["--catalog", catalog] if catalog else []
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main([*argv, *extra])
    text = out.getvalue()
    try:
        return code, json.loads(text) if text.strip() else None
    except ValueError:
        return code, None


def codes(summary: dict) -> Counter:
    """The WARNING / ERROR / UNKNOWN codes of a derive, show or check summary (INFO is not listed there)."""

    return Counter(f["code"] for f in summary["findings"])


def argv_of(command: list[str], **placeholders: str) -> list[str]:
    """A printed ``next_argv`` command as ``main`` argv; only its placeholders are replaced."""

    assert command[0] == "os-optics"
    out = []
    for token in command[1:]:
        for name, value in placeholders.items():
            if token == name or token.startswith(name + "/"):
                token = value + token[len(name):]
        out.append(token)
    return out


@pytest.fixture(scope="module")
def projects(tmp_path_factory) -> dict[str, tuple[Path, str | None, tuple[str, ...]]]:
    """case -> (native Project file, optical catalog for ``--catalog`` or None, extra derive options)."""

    root = tmp_path_factory.mktemp("imported-projects")
    out: dict[str, tuple[Path, str | None, tuple[str, ...]]] = {}
    for name, (source, catalog_file) in IMPORTS.items():
        project = read_prescription_project(source, catalog=load_public_catalog(Path(catalog_file)))
        path = root / f"{name}.project.json"
        path.write_text(json.dumps(project.payload()), encoding="utf-8")
        out[name] = (path, catalog_file, ())
    focus = root / "focus.project.json"
    focus.write_text(json.dumps(h.project("focus", catalog()).payload()), encoding="utf-8")
    out["focus-customer-owned"] = (focus, None, ("--customer-owned", "L1"))
    return out


@pytest.mark.parametrize("case", sorted(EXPECTED))
def test_imported_cases_statuses(case, projects, tmp_path):
    status, exit_code, board, expected_codes, draw_code = EXPECTED[case]
    project, catalog_file, options = projects[case]
    plan = (tmp_path / "plan").as_posix()
    code, derived = run("assembly", "plan", "derive", str(project), "--out", plan, *options, catalog=catalog_file)
    assert code == exit_code and derived["status"] == status and derived["board"] == board, derived
    assert codes(derived) == Counter(expected_codes), derived["findings"]
    code, shown = run("assembly", "plan", "show", plan, catalog=catalog_file)
    assert code == exit_code and shown["status"] == status and shown["content_digest"] == derived["content_digest"]
    code, checked = run("assembly", "plan", "check", plan, catalog=catalog_file)
    assert code == exit_code and checked["status"] == checked["recorded_status"] == status, checked
    finding_ids = {f["finding_id"] for f in derived["findings"]}
    assert {f["finding_id"] for f in shown["findings"]} == {f["finding_id"] for f in checked["findings"]} == finding_ids
    assert derived["counts"] == shown["counts"] == checked["counts"]
    code, drawn = run("assembly", "plan", "draw", plan, "--out", str(tmp_path / "drawing"), catalog=catalog_file)
    assert code == 65 and drawn["error"]["code"] == draw_code, drawn
    assert not (tmp_path / "drawing").exists()
    if draw_code == "PLAN_HAS_FINDINGS":  # the blocking findings, not the nothing-to-dimension reason
        below = {f["finding_id"] for f in derived["findings"] if f["code"] == BELOW}
        assert {f["finding_id"] for f in drawn["error"]["details"]["findings"]} == below
        assert all(f["changes"] == ["PROJECT_POSE"] for f in _details(plan, catalog_file, BELOW))
    else:
        assert drawn["error"]["details"]["reason"] == "NO_MOUNTED_PART"
        expected = "SET_SUPPLY_OPENSCI" if case == "focus-customer-owned" else "REPLACE_WITH_CATALOG_OPTIC"
        assert drawn["error"]["details"]["remedy"] == expected
        mountable = [entry["item_id"] for entry in drawn["error"]["details"]["mountable"]]
        assert mountable == (["opt-1"] if case == "focus-customer-owned" else [])


def _details(plan: str, catalog_file: str | None, code: str) -> list[dict]:
    """The details of a plan's findings of one code, from ``show --json``."""

    code, revision = run("assembly", "plan", "show", plan, "--json", catalog=catalog_file)
    assert code in (0, 1) and revision is not None
    return [f["details"] for f in revision["findings"] if f["code"] == code]


def test_a_placement_warning_does_not_mask_nothing_to_dimension(projects, tmp_path):
    project, _, options = projects["focus-customer-owned"]
    plan = (tmp_path / "plan").as_posix()
    code, derived = run("assembly", "plan", "derive", str(project), "--out", plan, *options,
                        "--max-board-size-mm", "150", "150")
    assert code == 0 and derived["status"] == "READY" and derived["board"] == BOARD_150, derived
    move = {"op": "move_optic", "item_id": "opt-1", "delta_design_mm": [100.0, 0.0, 0.0]}
    code, edited = run("assembly", "plan", "edit", plan, "--op", json.dumps(move))
    assert code == 0 and edited["status"] == "READY_WITH_WARNINGS" and codes(edited) == Counter({OUTSIDE: 1})
    (outside,) = edited["findings"]
    assert sorted(outside["item_ids"]) == ["brd-1", "opt-1"]
    code, checked = run("assembly", "plan", "check", plan)
    assert code == 0 and codes(checked) == Counter({OUTSIDE: 1})
    for extra in ((), ("--diagnostic",)):
        code, drawn = run("assembly", "plan", "draw", plan, "--out", str(tmp_path / "drawing"), *extra)
        assert code == 65 and drawn["error"]["code"] == NOTHING, drawn
        assert [entry["item_id"] for entry in drawn["error"]["details"]["mountable"]] == ["opt-1"]


def test_zoom_plans_combine_the_configuration_warning_and_nothing_to_dimension(projects, tmp_path):
    project, catalog_file, _ = projects["zoom"]
    plan = (tmp_path / "plan").as_posix()
    code, derived = run("assembly", "plan", "derive", str(project), "--out", plan, catalog=catalog_file)
    assert code == 0 and derived["status"] == "READY_WITH_WARNINGS"
    assert set(codes(derived)) == {CONFIGURATION}
    code, drawn = run("assembly", "plan", "draw", plan, "--out", str(tmp_path / "drawing"), catalog=catalog_file)
    assert code == 65 and drawn["error"]["code"] == NOTHING
    # the printed recovery: one run of every configuration, then the plan of config-1 from its own Project and run
    recovery = [c for c in derived["next_argv"] if c[:3] == ["os-optics", "project", "run"]
                or any("/configurations/" in word for word in c)]
    places = {"RUN_DIR": (tmp_path / "run").as_posix(), "NEW_PLAN_DIR_config-1": (tmp_path / "config-1").as_posix()}
    project_run = next(c for c in recovery if c[:3] == ["os-optics", "project", "run"])
    code, _ = run(*argv_of(project_run, **places), mechanical=False)  # it carries --catalog itself
    assert code == 0
    config_1 = next(c for c in recovery if "NEW_PLAN_DIR_config-1" in c)
    code, planned = run(*argv_of(config_1, **places), mechanical=False)  # and --mechanical, --catalog
    assert code == 0 and planned["optics_results"] == "CURRENT", planned
    assert planned["plan_id"] == derived["plan_id"] and planned["content_digest"] != derived["content_digest"]
    assert CONFIGURATION not in codes(planned) and not any(c.startswith("PLACEMENT_") for c in codes(planned))
    code, drawn = run("assembly", "plan", "draw", places["NEW_PLAN_DIR_config-1"], "--out", str(tmp_path / "d1"),
                      catalog=catalog_file)
    assert code == 65 and drawn["error"]["code"] == NOTHING


#: The mechanical fixture with no mount for a 25 mm lens (only the kinematic mirror mount stays).
MIRROR_MOUNT_ONLY = "OS-MECH-TEST-MIRROR-MOUNT-KIN-D25"


@pytest.fixture(scope="module")
def mirror_mount_only(tmp_path_factory) -> str:
    document = fixture_document()
    document["identities"] = [i for i in document["identities"] if i["kind"] != "MOUNT" or i["opensci_sku"] == MIRROR_MOUNT_ONLY]
    path = tmp_path_factory.mktemp("mechanical") / "mirror-mount-only.json"
    path.write_bytes(canonical_mechanical_bytes(seal_mechanical_document(document)))
    return path.as_posix()


@pytest.mark.parametrize("options", [(), ("--customer-owned", "L1")], ids=["opensci", "customer-owned"])
def test_an_optic_no_mount_holds_is_not_offered_for_mounting(projects, mirror_mount_only, tmp_path, options):
    """A lens no mount of the mechanical catalog holds: the drawing has nothing to dimension, and neither ``mountable``
    nor ``next`` offers an edit, a re-derive or a draw (each would place the lens as an anchor again)."""

    project, _, _ = projects["focus-customer-owned"]
    plan = (tmp_path / "plan").as_posix()
    mechanical = ("--mechanical", mirror_mount_only)
    code, derived = run("assembly", "plan", "derive", str(project), "--out", plan, *options, *mechanical, mechanical=False)
    assert code == 0, derived
    if options:
        assert derived["status"] == "READY" and codes(derived) == Counter()
    else:  # the derivation itself places the lens as an anchor
        assert derived["status"] == "READY_WITH_WARNINGS" and codes(derived) == Counter({"MOUNT_NOT_FOUND": 1})
    code, drawn = run("assembly", "plan", "draw", plan, "--out", str(tmp_path / "drawing"), *mechanical, mechanical=False)
    assert code == 65 and drawn["error"]["code"] == NOTHING, drawn
    assert drawn["error"]["details"]["mountable"] == []
    assert drawn["error"]["details"]["remedy"] is None
    assert drawn["error"]["details"]["next_argv"] and not any(word in c[:4] for c in drawn["error"]["details"]["next_argv"] for word in ("edit", "derive", "draw"))
    # with a catalog whose mount holds the lens, the same plan is offered for mounting (only you own the lens)
    code, drawn = run("assembly", "plan", "draw", plan, "--out", str(tmp_path / "drawing"))
    assert code == 65 and drawn["error"]["code"] == NOTHING, drawn
    expected = [{"item_id": "opt-1", "ops": [{"op": "set_supply", "item_id": "opt-1", "supply": "OPENSCI"}] if options else []}]
    assert drawn["error"]["details"]["mountable"] == expected
    assert drawn["error"]["details"]["remedy"] == ("SET_SUPPLY_OPENSCI" if options else "REDERIVE")
    # the guarded edit of the drawn head (no derive), then the draw; the plan is bound to the mirror-only document, so the
    # edit first binds the catalog whose mount it uses (#161)
    (edit,) = [c for c in drawn["error"]["details"]["next_argv"] if c[:4] == ["os-optics", "assembly", "plan", "edit"]]
    assert "--expect-base" in edit and "--require-check" in edit
    ops = [json.loads(edit[i + 1]) for i, word in enumerate(edit) if word == "--op"]
    assert ops == [{"op": "rebind_catalogs"}, *expected[0]["ops"], {"op": "set_mounting", "item_id": "opt-1", "mounting": "CHAIN"}]
    assert any(c[:4] == ["os-optics", "assembly", "plan", "draw"] for c in drawn["error"]["details"]["next_argv"])
    assert not any(c[:4] == ["os-optics", "assembly", "plan", "derive"] for c in drawn["error"]["details"]["next_argv"])


def test_a_customer_table_of_any_accepted_size_derives_and_a_larger_one_is_refused(projects, tmp_path):
    """#144: the hole markers of a large customer table no longer exceed the part's triangle limit (exit 70) or the local
    checker's budget (GEOMETRY_BUDGET_EXCEEDED); a side above MAX_TABLE_SIZE_MM is refused with its reason (exit 65)."""
    from os_optics import assembly_plan as ap
    from os_optics.assembly_plan.contract import MAX_TABLE_SIZE_MM
    from os_optics.assembly_plan.projection import MAX_TABLE_MARKERS

    project, catalog_file, _ = projects["kingslake"]
    for size in (("2400", "1200"), ("3600", "1500"), (str(MAX_TABLE_SIZE_MM), "600")):
        plan = (tmp_path / f"plan-{size[0]}").as_posix()
        code, derived = run("assembly", "plan", "derive", str(project), "--out", plan, "--customer-table", *size, catalog=catalog_file)
        assert code == 0 and derived["status"] == "READY" and not derived["findings"], derived
        opened = ap.open_plan(plan, catalog=load_public_catalog(Path(catalog_file)), mechanical=MECHANICAL)
        package = ap.plan_preview(opened)
        board = package.scene.part(opened.head.board_item_id)
        assert board.geometry.triangle_count <= 12 + 32 * MAX_TABLE_MARKERS
        grid = package.scene.breadboard.hole_grid
        assert grid.count[0] * grid.count[1] > MAX_TABLE_MARKERS  # the package still states the whole table's holes
    code, refused = run("assembly", "plan", "derive", str(project), "--out", (tmp_path / "too-large").as_posix(),
                        "--customer-table", str(MAX_TABLE_SIZE_MM + 1.0), "600", catalog=catalog_file)
    assert code == 65 and refused["error"]["code"] == "PROJECT_REJECTED" and "at most 32000 mm" in refused["error"]["message"]
    table = {"size_x_mm": MAX_TABLE_SIZE_MM + 1.0, "size_y_mm": 600.0, "pitch_mm": 25.0, "edge_offset_mm": 12.5, "thread": "M6"}
    code, edited = run("assembly", "plan", "edit", (tmp_path / "plan-2400").as_posix(), "--op",
                       json.dumps({"op": "set_board", "customer_table": table}), catalog=catalog_file)
    assert code == 65 and edited["error"]["details"]["location"] == "customer_table.size", edited


VERTICAL = "OPTICAL_AXIS_VERTICAL"
APERTURE = "SYSTEM_APERTURE_AXIS_MISMATCH"


def _vertical(plan: str, catalog_file: str | None) -> list[dict]:
    """The OPTICAL_AXIS_VERTICAL findings of a plan's head, from ``show --json`` (INFO, so not in the summary)."""

    code, revision = run("assembly", "plan", "show", plan, "--json", catalog=catalog_file)
    assert code in (0, 1) and revision is not None
    return [f for f in revision["findings"] if f["code"] == VERTICAL]


def _turn(project: Path, details: dict, out: Path, *, remove_apertures: bool = True) -> tuple[dict, list[str]]:
    """The PROJECT_POSE recipe of docs/en/assembly-plan.md with the numbers of an OPTICAL_AXIS_VERTICAL finding: every
    component and every free observation plane, a quarter turn about ``turn_axis`` around ``turn_pivot_mm``, then the move
    by ``translation_mm``, and each system aperture in ``left_behind`` removed (unless ``remove_apertures`` is false);
    written to ``out`` with ``project update``. Returns the turned document and the codes of its check's warnings."""

    document = json.loads(project.read_text(encoding="utf-8"))
    ids = [c["instance_id"] for c in document["components"]]
    ids += [o["observation_id"] for o in document.get("observations", []) if o.get("device_instance_id") is None]
    removals = [{"op": "set_value", "address": address, "value": None}
                for address in details["left_behind"]["system_aperture_addresses"]] if remove_apertures else []
    ops = project.parent / f"{out.stem}.ops.json"
    ops.write_text(json.dumps([
        {"op": "transform", "selector": {"ids": ids}, "pivot": {"point_mm": details["turn_pivot_mm"]},
         "rotation": {"axis": details["turn_axis"], "angle_deg": details["turn_angle_deg"]}},
        {"op": "transform", "selector": {"ids": ids}, "translation_mm": details["translation_mm"]}, *removals]), encoding="utf-8")
    code, report = run("project", "update", str(project), "--ops", str(ops), "-o", str(out), mechanical=False)
    assert code == 0 and report is not None
    return json.loads(out.read_text(encoding="utf-8")), [w["code"] for w in report["warnings"]]


def _image_distances(document: dict) -> list[float]:
    """The distance of each component origin from the free image plane: a rigid move of both keeps them."""

    (image,) = [o for o in document["observations"] if o.get("device_instance_id") is None]
    at = image["pose"]["position_mm"]
    return [sum((a - b) ** 2 for a, b in zip(c["nominal_pose"]["position_mm"], at, strict=True)) ** 0.5
            for c in document["components"]]


def test_the_vertical_axis_finding_lays_keck_horizontal_at_the_beam_height(projects, tmp_path):
    """#145: Keck's origins stand up to 17 m high along design +Z. The OPTICAL_AXIS_VERTICAL finding names its four
    components and gives the PROJECT_POSE recipe: a quarter turn about X, the axis its sources stand off along, around the
    mean of the origins, then a move by minus their mean height. After it no PLACEMENT_ABOVE_HEIGHT_RANGE remains, and
    PLACEMENT_BELOW_BOARD only for the bodies of its mirrors, metres in diameter (#141), beside the span off the board."""
    project, catalog_file, _ = projects["keck"]
    document = json.loads(project.read_text(encoding="utf-8"))
    height = sum(c["nominal_pose"]["position_mm"][2] for c in document["components"]) / len(document["components"])
    plan = (tmp_path / "plan").as_posix()
    code, derived = run("assembly", "plan", "derive", str(project), "--out", plan, catalog=catalog_file)
    assert code == 1 and codes(derived)[ABOVE] == 2 and codes(derived)[BELOW] == 2
    (vertical,) = _vertical(plan, catalog_file)
    details = vertical["details"]
    assert vertical["severity"] == "INFO" and vertical["item_ids"] == [] and vertical["check"] == "PLAN_LAYOUT"
    assert [entry["item_id"] for entry in details["items"]] == ["cmp-1", "cmp-2", "cmp-3", "cmp-4"]
    assert details["items_total"] == 4 and details["changes"] == ["PROJECT_POSE"] and details["beam_height_mm"] == 125
    assert details["turn_axis"] == [1, 0, 0] and details["turn_angle_deg"] == 90
    assert details["turn_pivot_mm"][2] == pytest.approx(height) and details["translation_mm"] == [0, 0, pytest.approx(-height)]
    assert details["left_behind"] == {"system_aperture_addresses": ["system_aperture"], "system_apertures_total": 1,
                                      "configuration_ids": [], "configurations_total": 0}
    turned, warnings = _turn(project, details, tmp_path / "turned.project.json")
    assert "system_aperture" not in turned and APERTURE not in warnings
    assert sum(c["nominal_pose"]["position_mm"][2] for c in turned["components"]) == pytest.approx(0.0, abs=1e-5)
    for c in turned["components"]:
        assert abs(c["nominal_pose"]["position_mm"][2]) < 10.0  # the axis at design z = 0 (the sources' 8 mm field offset)
    assert _image_distances(turned) == pytest.approx(_image_distances(document))  # the image plane turned with them
    code, again = run("assembly", "plan", "derive", str(tmp_path / "turned.project.json"), "--from", plan, catalog=catalog_file)
    assert code == 1 and again["status"] == "HAS_ERRORS", again
    assert set(codes(again)) == {OUTSIDE, BELOW} and codes(again)[BELOW] == 2
    assert not _vertical(plan, catalog_file)


@pytest.mark.parametrize("case", ["kingslake", "5000548a"])
def test_an_upright_imported_lens_stack_reports_its_vertical_axis_and_stays_ready(case, projects, tmp_path):
    """#145: an imported lens stack stands upright on the board with no placement finding. The plan states it with the
    INFO OPTICAL_AXIS_VERTICAL, which changes no status; derive, show and check give it the same id. Its recipe turns the
    stack about Y, the axis its field source stands off along, and the plan derived from the turned Project is READY
    without it, its axis horizontal at the beam height."""
    project, catalog_file, _ = projects[case]
    document = json.loads(project.read_text(encoding="utf-8"))
    plan = (tmp_path / "plan").as_posix()
    code, derived = run("assembly", "plan", "derive", str(project), "--out", plan, catalog=catalog_file)
    assert code == 0 and derived["status"] == "READY" and codes(derived) == Counter(), derived
    (vertical,) = _vertical(plan, catalog_file)
    code, checked = run("assembly", "plan", "check", plan, "--json", catalog=catalog_file)
    assert code == 0 and [f["finding_id"] for f in checked["findings"] if f["code"] == VERTICAL] == [vertical["finding_id"]]
    details = vertical["details"]
    upright = {c["instance_id"] for c in document["components"] if c["instance_id"] != "SRC2"}  # SRC2: the field source
    assert details["items_total"] == len(upright) and all(entry["optical_axis_lab"] == [0, 0, 1] for entry in details["items"])
    assert details["turn_axis"] == [0, 1, 0]
    assert details["left_behind"]["system_aperture_addresses"] == ["system_aperture"]
    turned, warnings = _turn(project, details, tmp_path / "turned.project.json")
    assert _image_distances(turned) == pytest.approx(_image_distances(document))
    assert "system_aperture" not in turned and APERTURE not in warnings
    code, again = run("assembly", "plan", "derive", str(tmp_path / "turned.project.json"), "--from", plan, catalog=catalog_file)
    assert code == 0 and again["status"] == "READY" and codes(again) == Counter(), again
    assert not _vertical(plan, catalog_file)


@pytest.mark.parametrize("case", ["kingslake", "5000548a"])
def test_a_turn_that_keeps_the_system_aperture_is_not_silently_valid(case, projects, tmp_path):
    """#145: a system aperture puts the entrance pupil perpendicular to design Z, and a transform does not move it. The
    finding lists it in left_behind; a turned Project that keeps it is still accepted, but its check warns
    SYSTEM_APERTURE_AXIS_MISMATCH, naming the field sources that no longer propagate along +Z, where the upright Project
    has no such warning. Removing it, as the recipe does, leaves no warning, and the pupil trace then says plainly that
    there is no system aperture instead of tracing a turned design against an upright pupil."""
    from os_optics.local import json_api, trace_system_pupil

    project, catalog_file, _ = projects[case]
    document = json.loads(project.read_text(encoding="utf-8"))
    assert document["system_aperture"]
    assert APERTURE not in [w["code"] for w in json_api.check_project(document)["warnings"]]
    plan = (tmp_path / "plan").as_posix()
    code, _ = run("assembly", "plan", "derive", str(project), "--out", plan, catalog=catalog_file)
    assert code == 0
    (vertical,) = _vertical(plan, catalog_file)
    kept, warnings = _turn(project, vertical["details"], tmp_path / "kept.project.json", remove_apertures=False)
    assert kept["system_aperture"] == document["system_aperture"] and warnings.count(APERTURE) == 1
    (warning,) = [w for w in json_api.check_project(kept)["warnings"] if w["code"] == APERTURE]
    assert warning["location"] == "system_aperture" and warning["details"]["source_ids"] == ["SRC1", "SRC2"]
    assert all(abs(axis[2]) < 1e-9 for axis in warning["details"]["beam_axes"])
    assert warning["details"]["entrance_pupil_z_mm"] == document["system_aperture"]["entrance_pupil_z_mm"]
    removed, warnings = _turn(project, vertical["details"], tmp_path / "removed.project.json")
    assert "system_aperture" not in removed and APERTURE not in warnings
    pupil_catalog = load_public_catalog(Path(catalog_file))
    with pytest.raises(ValueError, match="no declared system aperture"):
        trace_system_pupil(removed, source_id="SRC1", catalog=pupil_catalog)


def test_the_vertical_axis_finding_of_a_project_with_configurations_names_what_the_turn_leaves(projects, tmp_path):
    """#145: the zoom lens declares a system aperture of its own and in two of its three configurations, and those two
    state component poses of their own: left_behind names the three apertures and the two configurations. With the
    apertures kept, every configuration's check warns SYSTEM_APERTURE_AXIS_MISMATCH (config-2 inherits the Project's);
    with them removed, none does."""
    from os_optics.local import json_api

    project, catalog_file, _ = projects["zoom"]
    plan = (tmp_path / "plan").as_posix()
    code, _ = run("assembly", "plan", "derive", str(project), "--out", plan, catalog=catalog_file)
    assert code == 0
    (vertical,) = _vertical(plan, catalog_file)
    assert vertical["details"]["left_behind"] == {
        "system_aperture_addresses": ["system_aperture", "configurations/config-1/system_aperture",
                                      "configurations/config-3/system_aperture"],
        "system_apertures_total": 3, "configuration_ids": ["config-1", "config-3"], "configurations_total": 2}
    kept, _ = _turn(project, vertical["details"], tmp_path / "kept.project.json", remove_apertures=False)
    flagged = [w["configuration_id"] for w in json_api.check_project(kept)["warnings"] if w["code"] == APERTURE]
    assert flagged == ["config-1", "config-2", "config-3"]
    removed, warnings = _turn(project, vertical["details"], tmp_path / "removed.project.json")
    assert APERTURE not in warnings and all("system_aperture" not in c for c in removed["configurations"])
