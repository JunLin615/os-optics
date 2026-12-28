"""Monitors a host provides for the evaluations nobody monitors (``os_optics.monitor_providers``).

* A provider registered in the entry-point group ``os_optics.monitor_providers`` is asked once per evaluation that has no
  monitor (``provider(kind, origin_dir)``), its monitor observes that evaluation and is told its summary (``finished``),
  and every run file is the same, byte for byte, with or without it.
* A provider that raises is skipped and never asked again; a monitor that raises is told nothing more; neither changes
  the evaluation. ``OS_OPTICS_MONITOR_PROVIDERS=0`` turns every provider off.
* One evaluation inside another, or under a host's monitor, asks nothing.
* An ``os-optics`` command that evaluates nothing reports one command event; a run command reports its run alone.
"""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import pytest

from os_optics import monitor_providers
from os_optics.local import EvaluationSession, evaluate_project, json_api, run_optical_project
from os_optics.local.artifacts import run_artifact_files
from os_optics.local.configurations import run_configured_project
from os_optics.monitor_providers import DISABLE_ENV, GROUP, providing
from os_optics.run_control import RunStopped, monitored
from os_optics.run_monitor import RunMonitor

from composition_helpers import laser, power_target, project_of, screen

ZOOM = Path(__file__).resolve().parent / "fixtures" / "configurations" / "zoom_35_70_105.json"


def _project(minimum: float = 1e-4) -> dict:
    return project_of([laser("A", (-100.0, 0.0, 0.0)), laser("B", (-100.0, 3.0, 0.0))],
                      [screen("P", (100.0, 0.0, 0.0))], [power_target("t-P", "P", minimum)])


class Recorder:
    """A provider's monitor: every call it gets, and the summaries it is told."""

    def __init__(self, kind: str, origin_dir: Path | None) -> None:
        self.kind, self.origin_dir = kind, origin_dir
        self.calls: list[tuple] = []
        self.summaries: list[dict] = []

    def enter(self, name, total, unit):
        self.calls.append(("enter", name))

    def leave(self, name):
        self.calls.append(("leave", name))

    def unwind(self, name):
        self.calls.append(("unwind", name))

    def step(self, count):
        self.calls.append(("step", count))

    def finished(self, summary):
        self.summaries.append(summary)


class Provider:
    """A provider: the monitors it gave, in order (``raises``: it raises instead; ``give``: whether it gives one)."""

    def __init__(self, monitor=Recorder, raises: bool = False, give: bool = True) -> None:
        self.monitor, self.raises, self.give = monitor, raises, give
        self.asked: list[tuple[str, Path | None]] = []
        self.given: list = []

    def __call__(self, kind, origin_dir):
        self.asked.append((kind, origin_dir))
        if self.raises:
            raise RuntimeError("the provider is broken")
        if not self.give:
            return None
        monitor = self.monitor(kind, origin_dir)
        self.given.append(monitor)
        return monitor


class _Entry:
    def __init__(self, name: str, provider) -> None:
        self.name, self.value, self.provider = name, f"tests:{name}", provider

    def load(self):
        if isinstance(self.provider, Exception):
            raise self.provider
        return self.provider


@pytest.fixture
def providers(monkeypatch):
    """Install providers by name (``install(name=provider, ...)``) in place of the group's entry points."""

    monkeypatch.delenv(DISABLE_ENV, raising=False)
    monitor_providers._reset()

    def install(**named):
        entries = sorted(((((name, f"tests:{name}"), _Entry(name, p))) for name, p in named.items()), key=lambda e: e[0])
        monkeypatch.setitem(monitor_providers._REGISTRY, "entries", entries)
        return named

    yield install
    monitor_providers._reset()


def _files(directory: Path) -> dict[str, bytes]:
    return {p.relative_to(directory).as_posix(): p.read_bytes() for p in sorted(directory.rglob("*")) if p.is_file()}


# ------------------------------------------------------------------------------------------------- byte-identical runs
def test_a_run_is_the_same_byte_for_byte_with_and_without_a_provider(tmp_path, providers):
    plain = run_optical_project(_project(), output_dir=tmp_path / "plain")
    provider = providers(live=Provider())["live"]
    watched = run_optical_project(_project(), output_dir=tmp_path / "watched")
    assert run_artifact_files(watched) == run_artifact_files(plain)  # (every run file, byte for byte)
    assert _files(tmp_path / "watched") == _files(tmp_path / "plain")
    assert watched.result.manifest.result_hash == plain.result.manifest.result_hash
    (monitor,) = provider.given
    assert provider.asked == [("run", None)]
    entered = [name for call, name in monitor.calls if call == "enter"]
    assert {"lower", "trace", "targets", "record", "scene", "write"} <= set(entered)
    assert sorted(entered) == sorted(name for call, name in monitor.calls if call in ("leave", "unwind"))
    assert any(call == "step" for call, _ in monitor.calls)
    (summary,) = monitor.summaries
    assert summary["kind"] == "run" and summary["status"] == "COMPLETED"
    assert summary["targets"] == {"declared": 1, "met": 1, "unmet": 0, "indeterminate": 0}
    assert summary["merit"] is None and summary["project_hash"] == watched.local_validation.project.project_hash.digest
    assert isinstance(summary["duration_s"], float) and summary["duration_s"] >= 0.0
    assert list(summary) == ["kind", "status", "targets", "merit", "project_hash", "duration_s"]
    json.dumps(summary)  # (JSON-safe)


def test_an_evaluation_is_the_same_with_and_without_a_provider(providers):
    plain = EvaluationSession().evaluate(_project(), outputs=("complete",))
    plain_files = run_artifact_files(plain.run())
    provider = providers(live=Provider())["live"]
    watched = EvaluationSession().evaluate(_project(), outputs=("complete",))
    assert watched.identity == plain.identity
    assert watched.result.model_dump_json() == plain.result.model_dump_json()
    assert run_artifact_files(watched.run()) == plain_files
    assert [kind for kind, _ in provider.asked] == ["evaluate", "run"]  # (the evaluation, then its run)
    summary = provider.given[0].summaries[0]
    assert summary["kind"] == "evaluate" and summary["status"] == "COMPLETED"
    assert summary["targets"] == {"declared": 1, "met": 1, "unmet": 0, "indeterminate": 0}
    assert summary["project_hash"] == plain.identity["project_hash"]


def test_a_monitor_that_raises_is_told_nothing_more_and_changes_nothing(tmp_path, providers):
    class Breaks(Recorder):
        def step(self, count):
            super().step(count)
            raise RunStopped("CALLER", "a provider's monitor cannot stop a run", phase="trace")

    plain = run_optical_project(_project(), output_dir=tmp_path / "plain")
    provider = providers(live=Provider(Breaks))["live"]
    watched = run_optical_project(_project(), output_dir=tmp_path / "watched")
    assert _files(tmp_path / "watched") == _files(tmp_path / "plain")
    (monitor,) = provider.given
    assert monitor.calls[-1][0] == "step" and [c for c, _ in monitor.calls].count("step") == 1
    assert monitor.summaries[0]["status"] == "COMPLETED"  # (finished is still told)
    # (the provider is asked again: its monitor failed, not the provider)
    run_optical_project(_project())
    assert len(provider.asked) == 2
    assert watched.result.manifest.result_hash == plain.result.manifest.result_hash


# ------------------------------------------------------------------------------------------------ providers that fail
def test_a_provider_that_raises_is_skipped_and_never_asked_again(providers):
    broken, working = Provider(raises=True), Provider()
    unloadable = ImportError("no such module")
    providers(a_broken=broken, b_unloadable=unloadable, c_working=working)
    for _ in range(3):
        evaluate_project(_project())
    assert len(broken.asked) == 1  # (skipped from then on)
    assert len(working.asked) == 3 and all(m.summaries for m in working.given)


def test_providers_are_asked_in_name_order_and_the_first_monitor_serves(providers):
    first, second = Provider(give=False), Provider()
    third = Provider()
    providers(b_second=second, a_first=first, c_third=third)
    evaluate_project(_project())
    assert len(first.asked) == 1 and len(second.given) == 1 and third.asked == []


@pytest.mark.parametrize("value", ["0", " OFF ", "False", "nO"])
def test_the_environment_turns_every_provider_off(providers, monkeypatch, value):
    provider = providers(live=Provider())["live"]
    monkeypatch.setenv(DISABLE_ENV, value)
    evaluate_project(_project())
    run_optical_project(_project())
    assert provider.asked == []
    # (nor is the group read)
    monitor_providers._reset()
    monkeypatch.setattr(monitor_providers, "_entries", lambda: pytest.fail("the entry points were read"))
    evaluate_project(_project())
    monkeypatch.setenv(DISABLE_ENV, "1")
    monkeypatch.undo()
    monitor_providers._reset()
    providers(live=provider)
    evaluate_project(_project())
    assert len(provider.asked) == 1


def test_an_entry_point_of_an_installed_distribution_is_found(tmp_path, monkeypatch):
    """A provider registered the way a package registers it: a distribution's ``entry_points.txt``."""

    site = tmp_path / "site"
    (site / "probe_monitor_provider-1.0.dist-info").mkdir(parents=True)
    (site / "probe_monitor_provider-1.0.dist-info" / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: probe-monitor-provider\nVersion: 1.0\n", encoding="utf-8")
    (site / "probe_monitor_provider-1.0.dist-info" / "entry_points.txt").write_text(
        f"[{GROUP}]\nprobe = probe_monitor_provider:provide\n", encoding="utf-8")
    (site / "probe_monitor_provider.py").write_text(textwrap.dedent("""
        ASKED = []
        SUMMARIES = []

        class Monitor:
            def enter(self, name, total, unit): pass
            def leave(self, name): pass
            def unwind(self, name): pass
            def step(self, count): pass
            def finished(self, summary): SUMMARIES.append(summary)

        def provide(kind, origin_dir):
            ASKED.append((kind, origin_dir))
            return Monitor()
        """), encoding="utf-8")
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.delenv(DISABLE_ENV, raising=False)
    monitor_providers._reset()
    try:
        folder = tmp_path / "work"
        folder.mkdir()
        path = folder / "project.json"
        path.write_text(json.dumps(_project()), encoding="utf-8")
        EvaluationSession().evaluate(path)
        import probe_monitor_provider as probe

        assert probe.ASKED == [("evaluate", folder.absolute())]
        assert probe.SUMMARIES[0]["kind"] == "evaluate" and probe.SUMMARIES[0]["status"] == "COMPLETED"
        # the default readings assess no target
        assert probe.SUMMARIES[0]["targets"] == {"declared": 1, "met": 0, "unmet": 0, "indeterminate": 0}
    finally:
        monitor_providers._reset()
        sys.modules.pop("probe_monitor_provider", None)


# --------------------------------------------------------------------------------------------- where the Engine asks
def test_one_evaluation_inside_another_asks_once(providers):
    provider = providers(live=Provider())["live"]
    run_configured_project(ZOOM.read_bytes())  # (three configurations, each run through the session's run)
    assert [kind for kind, _ in provider.asked] == ["run"]
    (summary,) = provider.given[0].summaries
    assert summary["kind"] == "run" and summary["status"] == "COMPLETED"
    # a host's scope around several evaluations: one ask for all of them
    with providing("evaluate") as feed:
        for _ in range(3):
            evaluate_project(_project())
    assert len(provider.asked) == 2 and feed.monitor is provider.given[1]


def test_an_evaluation_under_a_host_monitor_asks_nothing(providers):
    provider = providers(live=Provider())["live"]
    with monitored(RunMonitor(preflight=False)):
        evaluate_project(_project())
        run_optical_project(_project())
    evaluate_project(_project(), monitor=RunMonitor(preflight=False))
    run_optical_project(_project(), monitor=RunMonitor(preflight=False))
    assert provider.asked == []


def test_a_json_evaluation_is_observed(providers):
    provider = providers(live=Provider())["live"]
    reply = json_api.evaluate_project(_project(), ["requirements"])
    assert reply["ok"]
    summary = provider.given[0].summaries[0]
    assert summary["kind"] == "evaluate" and summary["targets"]["met"] == 1
    assert summary["project_hash"] == reply["identity"]["project_hash"]
    refused = json_api.evaluate_project(_project(), ["no_such_capability"])
    assert refused["ok"] is False and provider.given[1].summaries[0]["status"] == "ERROR"


# ---------------------------------------------------------------------------------------------- the finished summary
def test_a_refused_evaluation_is_an_error(providers):
    from os_optics.evaluation.plan import EvaluationPlanError

    provider = providers(live=Provider())["live"]
    with pytest.raises(EvaluationPlanError):
        evaluate_project(_project(), outputs=("no_such_capability",))
    summary = provider.given[0].summaries[0]
    assert summary["status"] == "ERROR" and summary["project_hash"] is None and "targets" not in summary


def test_an_interrupted_run_is_stopped(providers):
    class Interrupts(Recorder):
        def enter(self, name, total, unit):
            super().enter(name, total, unit)
            if name == "trace":
                raise KeyboardInterrupt

    provider = providers(live=Provider(Interrupts))["live"]
    with pytest.raises(KeyboardInterrupt):
        run_optical_project(_project())
    (summary,) = provider.given[0].summaries
    assert summary["status"] == "STOPPED"


def test_a_project_without_targets_has_no_targets_in_its_summary(providers):
    provider = providers(live=Provider())["live"]
    run_optical_project(project_of([laser("A")], [screen("P", (100.0, 0.0, 0.0))]))
    assert "targets" not in provider.given[0].summaries[0]


def test_an_unmet_target_is_counted(providers):
    provider = providers(live=Provider())["live"]
    run_optical_project(_project(minimum=1.0))  # (1 W: far more than the 2 mW the lasers emit)
    assert provider.given[0].summaries[0]["targets"] == {"declared": 1, "met": 0, "unmet": 1, "indeterminate": 0}


# ------------------------------------------------------------------------------------------------------- the commands
def _command_events(provider):
    return [s for m in provider.given for s in m.summaries if s["kind"] == "command"]


def test_a_lookup_command_reports_one_command_event(providers, capsys, tmp_path, monkeypatch):
    from os_optics import cli

    monkeypatch.chdir(tmp_path)
    provider = providers(live=Provider())["live"]
    assert cli.main(["schema", "project"]) == 0
    assert cli.main(["project", "example"]) == 0
    with pytest.raises(SystemExit) as helped:
        cli.main(["--help"])
    assert helped.value.code == 0
    with pytest.raises(SystemExit):
        cli.main(["no-such-command"])
    capsys.readouterr()
    assert [kind for kind, _ in provider.asked] == ["command"] * 4
    assert all(origin == tmp_path for _, origin in provider.asked)
    events = _command_events(provider)
    assert [(e["argv"], e["exit_code"]) for e in events] == [
        (["schema", "project"], 0), (["project", "example"], 0), (["--help"], 0), (["no-such-command"], cli.USAGE_ERROR)]
    assert all(list(e) == ["kind", "argv", "exit_code", "duration_s"] for e in events)
    assert all(not m.calls for m in provider.given)


def test_a_run_command_reports_its_run_and_no_command_event(providers, capsys, tmp_path, monkeypatch):
    from os_optics import cli
    from os_optics.cli_exit import STATUS_CONTRACT_ENV

    monkeypatch.delenv(STATUS_CONTRACT_ENV, raising=False)
    path = tmp_path / "project.json"
    path.write_text(json.dumps(_project()), encoding="utf-8")
    plain = tmp_path / "plain"
    monkeypatch.setenv(DISABLE_ENV, "0")
    assert cli.main(["project", "run", str(path), "--out-dir", str(plain), "--progress", "none"]) == 0
    monkeypatch.delenv(DISABLE_ENV)
    provider = providers(live=Provider())["live"]
    out = tmp_path / "run"
    assert cli.main(["project", "run", str(path), "--out-dir", str(out), "--progress", "none"]) == 0
    assert _files(out) == _files(plain)
    assert provider.asked == [("run", tmp_path.absolute())]
    (summary,) = provider.given[0].summaries
    assert summary["kind"] == "run" and summary["status"] == "COMPLETED" and summary["targets"]["met"] == 1
    assert ("enter", "trace") in provider.given[0].calls
    # an evaluation command: its evaluation, no command event
    assert cli.main(["project", "evaluate", str(path), "--outputs", "requirements", "--progress", "none"]) == 0
    assert [kind for kind, _ in provider.asked] == ["run", "evaluate"]
    assert provider.given[1].summaries[0]["targets"]["met"] == 1
    capsys.readouterr()
    assert _command_events(provider) == []


def test_a_run_its_own_monitor_stops_is_stopped(providers, tmp_path):
    """As the command line does: a scope opened before the command's own monitor, which stops the run."""

    class StopInTrace(RunMonitor):
        def enter(self, name, total, unit):
            if name == "trace":
                self.cancel("cancelled in the trace")
            super().enter(name, total, unit)

    provider = providers(live=Provider())["live"]
    with pytest.raises(RunStopped) as stopped, providing("run", tmp_path):
        run_optical_project(_project(), monitor=StopInTrace(preflight=False))
    (monitor,) = provider.given
    assert ("unwind", "trace") in monitor.calls
    (summary,) = monitor.summaries
    assert summary["status"] == "STOPPED" and summary["project_hash"] == stopped.value.stopped.project_hash
    assert summary["targets"] == {"declared": 1, "met": 0, "unmet": 0, "indeterminate": 0}


def test_lookup_inside_host_monitor_skips_command_event(providers, capsys):
    from os_optics import cli

    provider = providers(live=Provider())["live"]
    with monitored(RunMonitor(preflight=False)):
        assert cli.main(["schema", "project"]) == 0
    capsys.readouterr()
    assert provider.asked == []


def test_doctor_lists_entries_and_process_local_failures_even_when_disabled(providers, monkeypatch, capsys):
    from os_optics import cli

    broken, live = Provider(raises=True), Provider()
    providers(a=broken, b=ImportError(), c=live)
    assert all(not e["skipped"] for e in monitor_providers.provider_report()["entries"])
    assert not broken.asked and not live.asked
    evaluate_project(_project())
    monkeypatch.setenv(DISABLE_ENV, "false")
    assert cli.main(["doctor"]) == 0
    report = json.loads(capsys.readouterr().out)["monitor_providers"]
    assert report == {"group": GROUP, "enabled": False, "variable": DISABLE_ENV, "entries": [
        {"name": "a", "value": "tests:a", "skipped": True}, {"name": "b", "value": "tests:b", "skipped": True},
        {"name": "c", "value": "tests:c", "skipped": False}]}
    assert len(live.asked) == 1


def test_monitor_without_step_or_finished_avoids_checkpoints_and_summaries(providers, monkeypatch):
    class Quiet(Recorder):
        step = finished = None

    provider = providers(live=Provider(Quiet))["live"]
    monkeypatch.setattr(monitor_providers.Feed, "summary", lambda self: pytest.fail("unused summary"))
    monkeypatch.setattr(monitor_providers._Guarded, "_checkpoint", lambda *a: pytest.fail("unused step"))
    EvaluationSession().evaluate(_project())
    assert provider.given[0].calls


def test_summary_reuses_project_digest_and_skips_unused_projection(providers, monkeypatch):
    from os_optics.local.evaluate import Evaluation

    provider = providers(live=Provider())["live"]
    session = EvaluationSession()
    monkeypatch.setattr(Evaluation, "identity", property(lambda self: pytest.fail("unused identity")))
    monkeypatch.setattr(Evaluation, "requirements", lambda self: pytest.fail("unused projection"))
    evaluation = session.evaluate(_project())
    assert provider.given[0].summaries[0]["project_hash"] == evaluation.project.content_hash()
    monkeypatch.setattr(EvaluationSession, "_project_hash", lambda *a: pytest.fail("already recorded"))
    complete = session.evaluate(_project(), outputs=("complete",))
    summary = provider.given[1].summaries[0]
    assert summary["project_hash"] == complete.local_validation.project.project_hash.digest
    assert summary["targets"]["met"] == 1
