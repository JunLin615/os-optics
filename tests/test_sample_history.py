"""Evidence from the primary sampled-light trace, including rays outside the preview and repeated crossings."""

from __future__ import annotations

import json
import math

import pytest
from local_helpers import (
    AGAINST_X, ALONG_X, FLAT_MIRROR, PCX_F50, PLATE_BS, WINDOW, catalog_document, element, plane, product_document, project,
    quat_multiply, source,
)
from test_extended_source_radiometry import detector, emitter
from test_local_evaluation_session import _Phases
from test_sampled_sources import _component, _intensity

from os_optics.local import EvaluationSession, SampleHistory, evaluate_project
from os_optics.local.artifacts import run_artifact_files
from os_optics.optics.rays.sample_history import HistoryTracer
from os_optics.run_control import RunStopped


def _source(n: int = 16) -> dict:
    # Collimated uniform 0.2 mm square. All rays meet the same plane sequence.
    return _component(_intensity([[1.0, 1.0], [1.0, 1.0]], 0.1, rays=n, power_w=1.0))


def _split(*, cavity: bool = False) -> tuple[dict, dict]:
    # Keep only the splitting face of the catalog plate (test_local_compile.py). At normal incidence
    # its equal-amplitude coating sends half into each arm.
    catalog = catalog_document() | {"catalog_version": "2026-01-01.2"}
    part = product_document(PLATE_BS, catalog)
    model = part["simulation_models"][0]
    model["surfaces"] = [model["surfaces"][1] | {"surface_id": "S1"}]
    model["media"] = []
    model["approximations"] = ["COATING_AT_SPECIFIED_BOUND", "EDGE_AS_OPAQUE_RIM", "SUBSTRATE_NOT_MODELLED"]
    part["specifications"]["materials"] = []
    components = [_source(), element("BS", "splitter", PLATE_BS, (2.0, 0.0, 0.0), AGAINST_X, catalog_version=None)]
    if cavity:
        components.append(element("M", "mirror", FLAT_MIRROR, (4.0, 0.0, 0.0), AGAINST_X, catalog_version=None))
    return project(components, [plane("P", (1.0, 0.0, 0.0)), plane("Q", (3.0, 0.0, 0.0))]), catalog


def _evidence(document, *, catalog=None, **options):
    ev = evaluate_project(document, catalog=catalog or catalog_document(), sample_history=SampleHistory(**options))
    data = ev.sample_history
    assert data is not None and data["engine_input_hash"] == ev.engine_input_hash
    assert data["trace_hash"] == ev.result.manifest.trace_hash
    return ev, data


@pytest.mark.parametrize("kwargs", [
    {"detail": "preview"}, {"max_crossings": -1}, {"max_paths": 1.1}, {"representatives": True},
    {"representatives": None}, {"surface_groups": {"": ["M"]}}, {"observation_ids": ["P", ""]},
])
def test_invalid_recording_options(kwargs):
    with pytest.raises(ValueError):
        SampleHistory(**kwargs)


def test_policy_is_a_snapshot_and_can_be_replayed():
    surfaces, monitors = ["M/S1"], ["Q", "P"]
    policy = SampleHistory(observation_ids=monitors, surface_groups={"A": surfaces}, representatives=3)
    surfaces.append("M/S2")
    monitors.clear()
    assert policy.as_dict()["observation_ids"] == ["P", "Q"]
    assert policy.as_dict()["surface_groups"] == {"A": ["M/S1"]}
    assert SampleHistory(**json.loads(json.dumps(policy.as_dict()))) == policy
    with pytest.raises(TypeError):
        EvaluationSession(sample_history="full")


def test_policy_never_expands_an_evaluation_or_changes_a_run(monkeypatch):
    doc = project([_source()], [detector("D", 2.0, 0.2)])
    seen = []
    trace = HistoryTracer.run_samples

    def observed(self, **options):
        seen.append(1)
        return trace(self, **options)

    monkeypatch.setattr(HistoryTracer, "run_samples", observed)
    original = evaluate_project(doc, catalog=catalog_document(), outputs="complete")
    assert original.sample_history is None and not seen
    session = EvaluationSession(catalog=catalog_document(), sample_history=SampleHistory(detail="events"))
    empty = session.evaluate(doc, outputs=())
    assert not empty.executed and empty.sample_history is None and not seen
    beams = session.evaluate(doc, outputs="beam_trace")
    assert beams.sample_history is None and not seen and "secondary_rays" not in beams.executed
    ev = beams.extend(outputs="readings")
    assert seen == [1] and ev.sample_history is not None
    assert ev.sample_history["selection"]["detail"] == "events"
    data = ev.sample_history["crossings"]
    ledger = ev.extend(outputs="power_ledger")
    assert ledger.sample_history["crossings"] is data and "secondary_rays" in ledger.reused
    assert "record" not in ledger.executed and "view" not in ledger.executed
    assert session.evaluate(doc, outputs="beam_trace").sample_history is None
    assert run_artifact_files(ledger.run()) == run_artifact_files(original.run())
    assert seen == [1]
    assert session.evaluate(project([source()], [plane("D", (1.0, 0.0, 0.0))])).sample_history is None
    # The default session retains two identities. Returning to the first must reuse its own trace and evidence.
    assert session.evaluate(doc).sample_history["crossings"] is data
    assert seen == [1]
    session.state.clear()
    # A new trace and an interrupted trace cannot replace the rows held by an earlier evaluation.
    assert ev.sample_history["crossings"] is data
    with pytest.raises(RunStopped):
        session.evaluate(doc, monitor=_Phases(stop_in="emitters", at=3))
    assert session.evaluate(doc).sample_history == ev.sample_history
    assert seen == [1, 1, 1]


def test_untraced_reflections_keep_native_branch_data_out_of_the_json_history():
    doc = project([_source(), element("L", "lens", PCX_F50, (50.0, 0.0, 0.0))], [detector("D", 100.0, 5.0)])
    ev, data = _evidence(doc, detail="events")
    native, = ev.ray_paths.sampled.lines
    assert native.branches
    line, = data["lines"]
    assert "branches" not in line
    json.dumps(data, allow_nan=False)
    assert math.fsum(s["power_W"] for s in data["sinks"] if s["kind"] == "UNTRACED_REFLECTION") > 0
    assert ev.result == evaluate_project(doc, catalog=catalog_document()).result


def test_spectrum_shares_samples_and_preserves_original_columns_and_world_geometry():
    # The ten colours use the same 32 launches, with deliberately unequal powers.
    lines = [{"wavelength_nm": 500.0 + i, "power_w": (i + 1) / 55} for i in range(10)]
    doc = project([emitter(rays=32, lines=lines)], [detector("D", 1.0, 100.0)])
    ev, history = _evidence(doc)
    assert json.loads(json.dumps(history, allow_nan=False)) == history
    rows = history["crossings"]
    assert len(rows) == 320 and len({(r["source_id"], r["sample_index"]) for r in rows}) == 32
    assert len({tuple(r["origin_mm"] + r["launch_direction"]) for r in rows}) == 32
    assert math.fsum(r["power_W"] for r in rows) == pytest.approx(1.0)
    assert math.fsum(r["power_W"] for r in history["summaries"]) == pytest.approx(1.0)
    for r in rows:
        c = ev.result.observations[0].sampled_light[r["spectral_index"]].crossings
        for name in ("counted", "sample_index", "power_W", "u_mm", "v_mm", "direction_u", "direction_v", "direction_n"):
            assert r[name] == getattr(c, name)[r["row_index"]]
        assert r["point_mm"] == pytest.approx([1.0, r["u_mm"], r["v_mm"]])
        assert r["direction"] == pytest.approx([r["direction_n"], r["direction_u"], r["direction_v"]])
        assert r["direction"] == r["launch_direction"]
        assert r["accepted"] is None and r["on_area"] and r["counted"] and r["termination"] == "DETECTED"
        assert r["events"] == [] and r["history_complete"]


def test_representative_finds_a_counted_ray_beyond_the_preview():
    # Pick one member of a later prefix, then place a small detector around it.
    doc = project([_source(64)], [detector("D", 2.0, 1.0)])
    reference = evaluate_project(doc, catalog=catalog_document())
    c = reference.result.observations[0].sampled_light[0].crossings
    doc["observations"] = [plane("D", (2.0, c.u_mm[47], c.v_mm[47]), radius_mm=1e-4)]
    ev, data = _evidence(doc, detail="summary", representatives=1)
    summary, = data["summaries"]
    assert summary["crossing_count"] == 64 and summary["counted_crossing_count"] == 1
    assert summary["power_W"] == pytest.approx(1 / 64)
    row, = data["representatives"]
    assert row["sample_index"] == 47 and row["counted"] and row["is_last"]
    assert "preceding_observation_id" not in row and "preceding_row_index" not in row
    assert row["path_id"] not in {p.path_id for p in ev.result.paths}
    assert not data["truncated"] and not data["crossings"] and not data["paths"]


def test_rejected_angle_outside_aperture_and_counted_are_separate():
    doc = project([emitter(rays=64)], [{**detector("D", 1.0, 2.0), "acceptance_half_angle_deg": 30.0}])
    _, data = _evidence(doc)
    observed = set()
    for r in data["crossings"]:
        assert r["accepted"] == (r["direction_n"] >= math.cos(math.radians(30.0)))
        assert r["on_area"] == (math.hypot(r["u_mm"], r["v_mm"]) <= 2.0)
        assert r["counted"] == (r["on_area"] and r["accepted"])
        observed.add((r["on_area"], r["accepted"]))
    assert observed == {(True, True), (True, False), (False, False)}


@pytest.mark.parametrize("detail", ["crossings", "events"])
def test_split_prefix_is_shared_and_repeated_crossings_change_the_all_crossings_sum(detail):
    doc, catalog = _split()
    ev, data = _evidence(doc, catalog=catalog, detail=detail, representatives=4,
                         surface_groups={"coated": ["BS/S1"], "splitters": ["BS/S1"]})
    p = [r for r in data["crossings"] if r["observation_id"] == "P"]
    q = [r for r in data["crossings"] if r["observation_id"] == "Q"]
    assert len(p) == 32 and len(q) == 16
    assert len([r for r in p if r["crossing_index"] == 0]) == len([r for r in p if r["is_last"]]) == 16
    for a, b, forward in zip(p[::2], p[1::2], q, strict=True):
        assert a["path_id"] == b["parent_path_id"] == forward["path_id"]
        assert a["previous_row_index"] is None and b["previous_row_index"] == a["row_index"]
        assert a["preceding_observation_id"] is None and a["preceding_row_index"] is None
        for r in (b, forward):
            assert (r["preceding_observation_id"], r["preceding_row_index"]) == ("P", a["row_index"])
        assert forward["previous_row_index"] is None
        assert not a["is_last"] and b["is_last"] and forward["is_last"]
        assert a["events"] == [] and b["history_complete"] and forward["history_complete"]
        er, = b["events"]
        et, = forward["events"]
        assert (er["kind"], er["event"], et["kind"], et["event"]) == (
            "reflection", "split_reflect", "transmission", "split_transmit")
        assert er["groups"] == et["groups"] == ["coated", "splitters"]
        assert er["surface_id"] == "BS/S1" and er["owner_id"] == "BS"
        assert b["direction_n"] == -1.0 and forward["direction_n"] == 1.0
        assert a["power_W"] == pytest.approx(b["power_W"] + forward["power_W"])
        if detail == "events":
            assert er["point_mm"][0] == 2.0 and er["power_in_W"] == pytest.approx(1 / 16)
            assert er["direction_out"] == b["direction"] and et["direction_out"] == forward["direction"]
            assert er["power_out_W"] == pytest.approx(1 / 32)
        else:
            assert "point_mm" not in er
    assert math.fsum(x["power_W"] for x in data["sinks"]) == pytest.approx(1.0)
    assert math.fsum(x["power_W"] for x in p) == pytest.approx(1.5)  # One monitor, forward and return.
    assert len(data["paths"]) == (32 if detail == "events" else 0)
    for obs in ev.result.observations:
        selected = [t for t in data["summaries"] if t["observation_id"] == obs.observation_id]
        assert math.fsum(t["power_W"] for t in selected) == pytest.approx(obs.sampled_light[0].power_W)
        assert all(t["sample_count"] == t["path_count"] == 16 for t in selected)
    reflected, = [t for t in data["summaries"] if t["reflections"]]
    assert reflected["group_counts"]["coated"] == {"hits": 1, "reflections": 1, "transmissions": 0}
    assert any(r["events"] and "point_mm" in r["events"][0] for r in data["representatives"])


def test_selection_and_record_caps_preserve_statistics_and_last_crossing():
    doc, catalog = _split()
    options = dict(observation_ids=("P", "missing"), surface_groups={"g": ["BS/S1", "nowhere"]})
    _, summary = _evidence(doc, catalog=catalog, detail="summary", **options)
    _, limited = _evidence(doc, catalog=catalog, detail="events", max_crossings=1, max_paths=2, **options)
    assert summary["summaries"] == limited["summaries"] and limited["truncated"]
    assert limited["crossings_truncated"] and limited["paths_truncated"]
    assert summary["trace_hash"] == limited["trace_hash"] and not limited["trace_budget_reached"]
    assert limited["observation_ids"] == ["P"] and limited["unmatched_observation_ids"] == ["missing"]
    assert limited["unmatched_surface_ids"] == ["nowhere"]
    assert len(limited["paths"]) == 2 and len(limited["crossings"]) == 1
    assert "preceding_row_index" not in limited["crossings"][0]
    assert not limited["crossings"][0]["is_last"]  # the omitted child returns through this plane
    coverage, = limited["coverage"]
    assert coverage["crossing_count"] == 32 and coverage["retained_crossings"] == 1
    assert limited["terminations"] == summary["terminations"]


def test_cavity_keeps_distinct_children_and_marks_remaining_ledger_power():
    doc, catalog = _split(cavity=True)
    _, data = _evidence(doc, catalog=catalog, detail="events", max_crossings=10, max_paths=12)
    p = [r for r in data["crossings"] if r["observation_id"] == "P"]
    assert len(p) >= 3 and p[0]["previous_row_index"] is None
    # The incoming packet splits, then the transmitted arm folds and splits again. Every return to P
    # descends from the same initial crossing, including the one on the parent packet's own path.
    assert all(r["crossing_index"] == 1 and r["previous_row_index"] == 0 and r["is_last"] for r in p[1:])
    assert [e["event"] for e in p[1]["events"]] == ["split_transmit", "reflect", "split_transmit"]
    assert [e["event"] for e in p[2]["events"]] == ["split_reflect"]
    assert (p[1]["preceding_observation_id"], p[1]["preceding_row_index"]) == ("Q", 1)
    assert (p[2]["preceding_observation_id"], p[2]["preceding_row_index"]) == ("P", 0)
    assert any(path["inherited_event_count"] > 0 for path in data["paths"])
    assert all(e["path_id"] == path["path_id"] for path in data["paths"] for e in path["events"])
    assert data["trace_budget_reached"] and data["truncated"]
    assert data["lines"][0]["launched"] < data["lines"][0]["sample_count"]
    assert any(f["kind"] == "PATH_LIMIT" and f["power_W"] > 0.0 for f in data["sinks"])
    assert math.fsum(f["power_W"] for f in data["sinks"]) == pytest.approx(1.0)


def test_cross_plane_link_skips_unselected_monitors_and_follows_the_prefix_at_each_split():
    doc, catalog = _split()
    doc["components"].append(element("B", "splitter", PLATE_BS, (4.0, 0.0, 0.0), AGAINST_X, catalog_version=None))
    doc["observations"][1]["pose"]["position_mm"] = [5.0, 0.0, 0.0]
    doc["observations"].append(plane("other", (3.0, 0.0, 0.0)))
    _, data = _evidence(doc, catalog=catalog, observation_ids=["P", "Q"], max_crossings=16)
    rows = data["crossings"]
    entry = rows[0]
    assert entry["observation_id"] == "P"
    assert not any(r["observation_id"] == "other" for r in rows)
    # The grandchild turns at B, turns again at BS, then passes through B. The parent's own return
    # to P was recorded earlier by the scheduler, but happened after the split into this branch.
    exit_row = next(r for r in rows if r["observation_id"] == "Q" and len(r["events"]) == 4)
    assert [e["event"] for e in exit_row["events"]] == [
        "split_transmit", "split_reflect", "split_reflect", "split_transmit"]
    assert exit_row["parent_path_id"] not in (None, entry["path_id"])
    assert any(r["path_id"] == exit_row["parent_path_id"] and r["observation_id"] == "P" for r in rows)
    assert exit_row["preceding_observation_id"] == "P" and exit_row["preceding_row_index"] == entry["row_index"]
    assert exit_row["previous_row_index"] is None and exit_row["crossing_index"] == 0


def test_cross_plane_links_are_local_to_a_source_and_spectral_line_even_for_rejected_crossings():
    lines = [{"wavelength_nm": 450.0, "power_w": 0.4}, {"wavelength_nm": 540.0, "power_w": 0.6}]
    lights = [emitter(rays=16, instance_id=name, lines=lines) for name in ("A", "B")]
    doc = project(lights, [plane("P", (1.0, 12.5, 0.0), radius_mm=0.01), plane("Q", (2.0, 0.0, 0.0))])
    _, data = _evidence(doc)
    previous = {}
    for row in data["crossings"]:
        key = (row["source_id"], row["spectral_index"])
        if row["observation_id"] == "P":
            assert row["preceding_observation_id"] is None and not row["counted"]
            previous[key, "P", row["row_index"]] = row
        else:
            prior = previous[key, row["preceding_observation_id"], row["preceding_row_index"]]
            assert prior["sample_index"] == row["sample_index"]
    assert len(previous) == 64
    _, summary = _evidence(doc, detail="summary", representatives=2)
    assert summary["representatives"] and all("preceding_row_index" not in r for r in summary["representatives"])


def test_unknown_bulk_power_has_no_known_crossing_and_no_invented_zero():
    # This synthetic catalog states no bulk loss for the window. The geometrically propagated ray reaches
    # D with only an upper power bound. The native known-power crossing table is empty.
    doc = project([_source(), element("W", "window", WINDOW, (1.0, 0.0, 0.0))], [detector("D", 8.0, 1.0)])
    ev, data = _evidence(doc, detail="events")
    assert not ev.result.observations[0].sampled_light[0].crossing_count
    assert not data["crossings"] and not data["summaries"]
    assert data["coverage"][0]["unknown_power_crossings"] == 16
    assert any(sink["kind"] == "BULK_LOSS_UNKNOWN" for sink in data["sinks"])
    assert all(p["final_power_W"] is None for p in data["paths"])


def test_events_can_record_terminations_without_any_monitor_selection():
    doc = project([_source(), element("back", "mirror", FLAT_MIRROR, (2.0, 0.0, 0.0))],
                  [detector("D", 3.0, 1.0)])
    _, history = _evidence(doc, detail="events", observation_ids=[])
    assert not history["crossings"] and not history["summaries"] and not history["observation_ids"]
    assert len(history["paths"]) == 16 and not history["truncated"]
    for path in history["paths"]:
        event, = path["events"]
        assert event["surface_id"] == path["termination_surface_id"] == "back/S1"
        assert event["kind"] == "other" and event["direction_out"] is None
        assert event["power_in_W"] == pytest.approx(1 / 16)


def test_rigid_motion_preserves_local_data_and_transforms_true_world_points():
    doc, catalog = _split()
    _, reference = _evidence(doc, catalog=catalog)

    def move(v):
        x, y, z = v
        return [z + 3.0, x - 7.0, y + 11.0]

    for pose in [c["nominal_pose"] for c in doc["components"]] + [o["pose"] for o in doc["observations"]]:
        pose["quaternion_wxyz"] = list(quat_multiply(ALONG_X, pose["quaternion_wxyz"]))
        pose["position_mm"] = move(pose["position_mm"])
    _, changed = _evidence(doc, catalog=catalog)
    assert reference["engine_input_hash"] != changed["engine_input_hash"]
    for a, b in zip(reference["crossings"], changed["crossings"], strict=True):
        assert b["events"] == a["events"] and b["path_id"] == a["path_id"]
        for key in ("origin_mm", "point_mm"):
            assert b[key] == pytest.approx(move(a[key]), abs=1e-12)
        for key in ("launch_direction", "direction"):
            x, y, z = a[key]
            assert b[key] == pytest.approx([z, x, y], abs=1e-12)
        for key in ("power_W", "u_mm", "v_mm", "direction_u", "direction_v", "direction_n"):
            assert b[key] == pytest.approx(a[key], abs=1e-12)


def test_zero_preview_does_not_change_evidence(monkeypatch):
    from os_optics.optics.rays import sampled

    doc, catalog = _split()
    ev, reference = _evidence(doc, catalog=catalog, detail="events", representatives=2)
    monkeypatch.setattr(sampled, "DISPLAY_SAMPLES", 0)
    ev2, other = _evidence(doc, catalog=catalog, detail="events", representatives=2)
    assert ev.result.paths and not ev2.result.paths
    for key in ("summaries", "crossings", "representatives", "paths", "coverage", "terminations", "sinks"):
        assert reference[key] == other[key]


def test_a_budget_can_drop_a_queued_branch_without_leaving_an_open_path(monkeypatch):
    doc, catalog = _split()
    original = HistoryTracer.run_samples

    def limited(self):
        # The first sample reaches P, then the splitter. There is no step left for its two outgoing packets.
        self.sampled.step_budget = self.schedule.max_trace_steps = 2
        return original(self)

    monkeypatch.setattr(HistoryTracer, "run_samples", limited)
    _, data = _evidence(doc, catalog=catalog, detail="events")
    assert data["step_budget_reached"] and not data["truncated"]
    assert {p["termination"] for p in data["paths"]} == {"TRACE_BUDGET", "NOT_TRACED"}
    assert data["lines"][0]["launched"] == 1
    assert math.fsum(flow["power_W"] for flow in data["sinks"] if flow["kind"] == "PATH_LIMIT") == pytest.approx(1.0)


@pytest.mark.parametrize("detail", ["summary", "crossings", "events"])
def test_faint_split_children_that_end_before_the_queue_stay_in_the_power_account(detail):
    from test_branch_below_power_floor import SPLITTER_COATING

    doc, catalog = _split()
    band = next(c for c in catalog["coatings"] if c["coating_id"] == SPLITTER_COATING)["bands"][0]
    band["reflectance"], band["transmittance"] = "0.01", "0.99"
    doc["components"][0]["source_model"]["power_w"] = 16 * 5e-14  # 5e-16 W per reflected child.
    ev, data = _evidence(doc, catalog=catalog, detail=detail)
    assert ev.result == evaluate_project(doc, catalog=catalog).result
    ends = {t["termination"]: t["path_count"] for t in data["terminations"]}
    assert ends == {"ZERO_POWER": 16, "ESCAPED": 16}
    # Ending a child inline must not erase the pending interaction of its transmitting parent.
    assert sum(v[2] for k, v in ev.ray_paths.sampled.scope.meets.items()
               if k[0] == "BS/S1" and k[3] == "split_transmit") == 16
    floor = math.fsum(s["power_W"] for s in data["sinks"] if s["kind"] == "BELOW_POWER_FLOOR")
    assert floor == pytest.approx(16 * 5e-16, abs=1e-27)
    if detail == "events":
        stopped = [p for p in data["paths"] if p["termination"] == "ZERO_POWER"]
        assert len(stopped) == 16
        for path in stopped:
            event, = path["events"]
            assert event["event"] == "split_reflect" and event["kind"] == "reflection"
            assert path["termination_surface_id"] == event["surface_id"] == "BS/S1"


def test_grating_order_and_unmodelled_response_are_separate():
    from declared_helpers import declared_component, with_models
    from test_diffraction_grating import WIDE, _emitter, grating, table, te_tm

    rows = [te_tm("550", a, 0, "0.7", "0.7") for a in ("-89.99", "89.99")]
    response = table(rows, max_conical_angle_deg="89.99")
    optical = grating(mode="TRANSMISSION", density="300", orders=(0,), response=response, **WIDE)
    gr = declared_component("G", "other_optical", "g")
    doc = with_models(project([_emitter(1.0), gr], [detector("D", 1.0, 100.0)]),
                      [optical], design_intent="OPTICAL_SYSTEM")
    _, data = _evidence(doc, detail="events")
    assert len(data["crossings"]) == 64
    for row in data["crossings"]:
        event, = row["events"]
        assert row["history_complete"] and row["parent_path_id"] is not None
        assert event["kind"] == "transmission" and event["event"] == "grating_transmit"
        assert row["power_W"] == pytest.approx(0.7 / 64)
    assert math.fsum(s["power_W"] for s in data["sinks"] if s["kind"] == "UNMODELLED_RESPONSE") == pytest.approx(0.3)


def test_surface_and_bulk_scatter_are_booked_without_inventing_stray_ray_paths():
    from test_surface_and_bulk_scatter import _milky_plate_document

    scatter = {"bsdf": "LAMBERTIAN", "fraction": "0.05", "side": "REFLECT", "sample_count": 128}
    doc = _milky_plate_document(scatter=scatter)
    source_in = doc["components"][0]
    source_in["source_model"] = _source()["source_model"]
    ev, data = _evidence(doc, detail="events", max_paths=0)
    assert data["paths_truncated"] and not data["crossings_truncated"]
    assert "power_ledger" not in ev.executed
    assert not data["paths"] and len(data["crossings"]) == 32  # incoming, then transmitted
    assert all(r["parent_path_id"] is None for r in data["crossings"])
    sinks = {}
    for flow in data["sinks"]:
        kind = flow["kind"]
        sinks[kind] = sinks.get(kind, 0.0) + flow["power_W"]
    assert sinks["SURFACE_SCATTER"] == pytest.approx(0.05)
    assert sinks["BULK_SCATTER"] > 0.0 and sinks["UNTRACED_REFLECTION"] > 0.0
    assert math.fsum(sinks.values()) == pytest.approx(1.0)
    ledger = ev.extend(outputs="power_ledger")
    assert "secondary_rays" in ledger.reused
    assert sinks == pytest.approx(ledger.result.power_budget.lines[0].sinks)
