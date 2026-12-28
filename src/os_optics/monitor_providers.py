"""Monitors a host provides for the evaluations nobody monitors: the ``os_optics.monitor_providers`` entry points.

A package installed beside the Engine (a viewer, an app, a notebook extension) can watch what the Engine computes in
any process -- an assistant's own optimizer script, ``os-optics project run`` in a terminal -- without wrapping the
call. It registers a provider in the entry-point group ``os_optics.monitor_providers``::

    [project.entry-points."os_optics.monitor_providers"]
    my-viewer = "my_viewer.live:provide"

``provide(kind, origin_dir)`` is called with ``kind`` one of ``run`` (a complete run: ``run_optical_project``,
``run_configured_project``, ``Evaluation.run`` / ``write_run``, ``os-optics project run``), ``evaluate`` (a selective
evaluation: ``EvaluationSession.evaluate`` and what calls it, ``Evaluation.extend``, the JSON API's
``evaluate_project`` / ``evaluate_prepared``, ``os-optics project evaluate``) or ``command`` (an ``os-optics`` command
that evaluated nothing: ``catalog …``, ``schema …``, ``--help``, ``results …``, ``project check`` and the other
lookups), and ``origin_dir`` the Project's folder when the Project was given as a file (an absolute
``pathlib.Path``; for ``command`` the current directory), else ``None``. It returns a monitor
(``run_control.RunMonitor``'s methods ``enter``, ``leave``, ``unwind``, ``step``; ``traced`` and ``artifact_bytes``
when it has them, as for any monitor) or ``None``; the first monitor returned, providers asked in the order of their
entry-point names, serves that evaluation. When the evaluation ends, its ``finished(summary)`` is called if it has one,
with a JSON-safe ``summary``:

* ``kind``; ``status``: ``COMPLETED``, ``STOPPED`` (a stop or Ctrl-C) or ``ERROR`` (a refusal, a failure);
* ``targets`` (when the Project declares targets): ``declared``, ``met``, ``unmet``, ``indeterminate``, counts of the
  declared targets and of the assessed ones by assessment;
* ``merit``: always ``None``. The Engine supplies no objective or optimization direction;
* ``project_hash`` (``None`` where the Project was not read) and ``duration_s``.

A command's summary is ``{"kind": "command", "argv": the first two arguments, "exit_code", "duration_s"}``.

When the Engine asks:

* At the outermost evaluation path of a context, and only when the caller gave no monitor and none is active
  (``run_control.monitored``): an evaluation a host monitors already (the Kit's own analyses, the JSON API's limits) is
  not offered to providers, and one evaluation inside another asks nothing (it is the outer one's). The command line's
  ``project run`` and ``project evaluate``, which install their own progress monitor, ask before installing it.
* For a command, once when it ends, if it has no active host monitor and reached no evaluation path (a run command sends no command event).

What a provider's monitor can do: observe. It is installed as the run's observer (``run_control.observed``) beside
the run's own monitor, never in its place, so the run's records, its stop rules and its Ctrl-C handling are those of
the run without it, and every number, hash and run file is the same byte for byte. Its calls are guarded: an exception
it raises (``RunStopped`` included) is swallowed and the monitor is told nothing more of that evaluation. A provider
that raises (or whose entry point cannot be loaded) is skipped and not asked again in that process.
``OS_OPTICS_MONITOR_PROVIDERS=0`` (also off, false or no, case-insensitive) turns every provider off. The entry points are read once per process, at the first
evaluation, command or installation report that asks.

``run_control`` keeps its rule of no clock and no I/O: the clock (``duration_s``) and the entry points are read here.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from . import run_control

#: The entry-point group a provider registers in.
GROUP = "os_optics.monitor_providers"
#: The environment variable that turns every provider off.
DISABLE_ENV = "OS_OPTICS_MONITOR_PROVIDERS"
RUN, EVALUATE, COMMAND = "run", "evaluate", "command"
#: The kinds of work a provider is asked about.
KINDS = (RUN, EVALUATE, COMMAND)
COMPLETED, STOPPED, ERROR = "COMPLETED", "STOPPED", "ERROR"
#: The statuses of a summary.
STATUSES = (COMPLETED, STOPPED, ERROR)

#: The exit code of a command a Ctrl-C ended (``cli_exit.INTERRUPTED_EXIT``).
_INTERRUPTED_EXIT = 130
# The per-process registry of the host boundary (no number of a run reads it): the group's entry points in name order,
# read once (``"entries"``), the providers loaded and those skipped. Two threads that read the group at once read the same.
_REGISTRY: dict[str, Any] = {"entries": None}
_LOADED: dict[tuple[str, str], Callable[..., Any]] = {}
_FAILED: set[tuple[str, str]] = set()


def enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Whether providers may be asked in this environment."""

    value = (os.environ if environ is None else environ).get(DISABLE_ENV, "")
    return value.strip().casefold() not in {"0", "off", "false", "no"}


def _entries() -> list[tuple[tuple[str, str], Any]]:
    """The group's entry points in name order, read once per process (none when they cannot be read)."""

    entries = _REGISTRY["entries"]
    if entries is None:
        try:
            from importlib.metadata import entry_points

            found = entry_points(group=GROUP)
            entries = sorted((((ep.name, ep.value), ep) for ep in found), key=lambda item: item[0])
        except Exception:  # noqa: BLE001 - unreadable metadata: no provider, never a failed evaluation
            entries = []
        _REGISTRY["entries"] = entries
    return entries


def provider_report() -> dict[str, Any]:
    """Installed providers and failures observed in this process. Reading metadata loads no provider."""

    return {"group": GROUP, "enabled": enabled(), "variable": DISABLE_ENV,
            "entries": [{"name": key[0], "value": key[1], "skipped": key in _FAILED} for key, _ in _entries()]}


def provide(kind: str, origin_dir: Path | None) -> Any:
    """The first monitor a provider gives for ``kind`` work from ``origin_dir`` (module docstring), else ``None``. A
    provider that raises, or cannot be loaded, is skipped and not asked again in this process."""

    if not enabled():
        return None
    for key, entry in _entries():
        if key in _FAILED:
            continue
        try:
            provider = _LOADED.get(key)
            if provider is None:
                provider = _LOADED[key] = entry.load()
            monitor = provider(kind, origin_dir)
        except Exception:  # noqa: BLE001 - a provider never fails an evaluation
            _FAILED.add(key)
            continue
        if monitor is not None:
            return monitor
    return None


def finish(monitor: Any, summary: Mapping[str, Any] | Feed) -> None:
    """``monitor.finished(summary)`` when the monitor has it; whatever it raises is swallowed."""

    try:
        hook = getattr(monitor, "finished", None)
        if hook is not None:
            hook(summary.summary() if isinstance(summary, Feed) else dict(summary))
    except Exception:  # noqa: BLE001 - a provider never fails an evaluation
        pass


def _method(monitor: Any, name: str) -> Any:
    try:
        return getattr(monitor, name, None)
    except Exception:  # noqa: BLE001 - (a property that raises: the monitor has no such method)
        return None


class _Guarded:
    """A provider's monitor as the run's observer (``run_control.observed``): each call passed on, an exception swallowed
    -- after which the monitor is told nothing more of this evaluation."""

    __slots__ = ("_enter", "_leave", "_unwind", "_step", "_traced", "_bytes", "broken")

    def __init__(self, monitor: Any) -> None:
        self._enter, self._leave = _method(monitor, "enter"), _method(monitor, "leave")
        self._unwind, self._step = _method(monitor, "unwind"), _method(monitor, "step")
        self._traced, self._bytes = _method(monitor, "traced"), _method(monitor, "artifact_bytes")
        self.broken = False

    def _call(self, method: Any, *args: Any) -> None:
        if method is None or self.broken:
            return
        try:
            method(*args)
        except Exception:  # noqa: BLE001 - RunStopped too: a provider's monitor decides nothing
            self.broken = True

    def enter(self, name: str, total: int | None, unit: str) -> None:
        self._call(self._enter, name, total, unit)

    def leave(self, name: str) -> None:
        self._call(self._leave, name)

    def unwind(self, name: str) -> None:
        self._call(self._unwind, name)

    @property
    def step(self) -> Callable[[int], None] | None:
        return self._checkpoint if self._step is not None else None

    def _checkpoint(self, count: int) -> None:
        self._call(self._step, count)

    def traced(self, paths: int, steps: int) -> None:
        self._call(self._traced, paths, steps)

    def artifact_bytes(self, count: int) -> None:
        # (as for a run's monitor: one without artifact_bytes counts the bytes as steps)
        if self._bytes is not None:
            self._call(self._bytes, count)
        else:
            self._call(self._step, count)


class Feed:
    """One evaluation path's provider scope (``providing``): ``monitor``, the provider's monitor (``None``: none), and
    what the evaluation returned (``outcome``), from which its summary is made."""

    __slots__ = ("kind", "monitor", "started", "status", "value", "stopped")

    def __init__(self, kind: str, monitor: Any, started: float) -> None:
        self.kind, self.monitor, self.started = kind, monitor, started
        self.status, self.value, self.stopped = COMPLETED, None, None

    def outcome(self, value: Any) -> Any:
        """Record what the evaluation returned (a run, an evaluation, a JSON reply); returns ``value``."""

        self.value = value
        return value

    def _left(self, exc: BaseException) -> None:
        if isinstance(exc, (run_control.RunStopped, KeyboardInterrupt)):
            self.status, self.stopped = STOPPED, exc
        else:
            self.status = ERROR

    def summary(self) -> dict[str, Any]:
        """The ``finished`` summary of this evaluation (module docstring)."""

        status, facts = self.status, {}
        try:
            status, facts = _facts(self.value if self.stopped is None else self.stopped, status)
        except Exception:  # noqa: BLE001 - what cannot be read is left out
            pass
        out: dict[str, Any] = {"kind": self.kind, "status": status}
        if facts.get("targets") is not None:
            out["targets"] = facts["targets"]
        out["merit"] = None
        out["project_hash"] = facts.get("project_hash")
        out["duration_s"] = round(time.perf_counter() - self.started, 3)
        return out


class _Idle:
    """The scope of an evaluation path that asks no provider (monitored already, or inside another evaluation)."""

    __slots__ = ()
    monitor = None

    def outcome(self, value: Any) -> Any:
        return value


_IDLE = _Idle()
#: The provider scope of the evaluation in progress in this context (``providing``).
_SCOPE: ContextVar[Feed | None] = ContextVar("os_optics_provider_scope", default=None)
#: The ``os-optics`` command in progress in this context (``command_scope``): whether it reached an evaluation path.
_COMMAND: ContextVar[dict[str, Any] | None] = ContextVar("os_optics_provider_command", default=None)


def _absolute(directory: Any) -> Path | None:
    if directory is None:
        return None
    try:
        return Path(directory).absolute()
    except Exception:  # noqa: BLE001 - (no current directory): the folder is not known
        return None


@contextmanager
def providing(kind: str, origin_dir: Any = None, monitor: Any = None) -> Iterator[Feed | _Idle]:
    """The provider scope of an evaluation path (module docstring): when ``monitor`` (the caller's) is ``None``, no
    monitor is active and no evaluation encloses this one, the providers are asked for ``kind`` work from ``origin_dir``,
    and a monitor one gives observes the enclosed evaluation and is told its summary when it ends. Yields the scope:
    ``outcome(value)`` records what the evaluation returned. Exceptions pass through unchanged."""

    command = _COMMAND.get()
    if command is not None:
        command["evaluated"] = True
    if monitor is not None or run_control.active_monitor() is not None or _SCOPE.get() is not None:
        yield _IDLE
        return
    started = time.perf_counter()
    provided = provide(kind, _absolute(origin_dir))
    feed = Feed(kind, provided, started)
    token = _SCOPE.set(feed)
    try:
        if provided is None:
            yield feed
        else:
            with run_control.observed(_Guarded(provided)):
                yield feed
    except BaseException as exc:
        feed._left(exc)
        raise
    finally:
        _SCOPE.reset(token)
        if provided is not None:
            finish(provided, feed)


def _exit_code(code: Any) -> int:
    if code is None:
        return 0
    return code if isinstance(code, int) else 1


@contextmanager
def command_scope(argv: Sequence[str]) -> Iterator[dict[str, Any]]:
    """The scope of one ``os-optics`` command (``argv``: its arguments): when it ends without having reached an evaluation
    path and with no active host monitor, providers are asked once for ``command`` work. A returned monitor is told
    ``{"kind": "command", "argv": argv[:2], "exit_code", "duration_s"}``. Yields a dictionary whose ``exit_code`` the
    command sets; a ``SystemExit`` (``--help``, a usage error) gives its own. Exceptions pass through unchanged."""

    started = time.perf_counter()
    scope: dict[str, Any] = {"evaluated": False, "exit_code": None}
    token = _COMMAND.set(scope)
    code: int | None = None
    try:
        yield scope
    except SystemExit as exc:
        code = _exit_code(exc.code)
        raise
    except KeyboardInterrupt:
        code = _INTERRUPTED_EXIT
        raise
    except BaseException:
        code = 1
        raise
    finally:
        _COMMAND.reset(token)
        if not scope["evaluated"] and run_control.active_monitor() is None:
            _command_event(argv, code if code is not None else _exit_code(scope["exit_code"]), started)


def _command_event(argv: Sequence[str], exit_code: int, started: float) -> None:
    try:
        if not enabled():
            return
        try:
            here: Path | None = Path.cwd()
        except OSError:
            here = None
        monitor = provide(COMMAND, here)
        if monitor is not None:
            finish(monitor, {"kind": COMMAND, "argv": [str(a) for a in list(argv)[:2]], "exit_code": exit_code,
                             "duration_s": round(time.perf_counter() - started, 3)})
    except Exception:  # noqa: BLE001 - a provider never fails a command
        pass


# ------------------------------------------------------------------------------------------------------------- summary
def _counts(declared: int, requirements: Mapping[str, Any] | None) -> dict[str, int] | None:
    """The ``targets`` of a summary: ``None`` when the Project declares none."""

    if declared <= 0:
        return None
    req = requirements or {}
    return {"declared": declared, **{key: len(req.get(key) or ()) for key in ("met", "unmet", "indeterminate")}}


_ASSESSMENTS = ("met", "unmet", "indeterminate", "not_applicable", "not_assessed")


def _facts(value: Any, status: str) -> tuple[str, dict[str, Any]]:
    """The status and the ``targets`` / ``project_hash`` of what an evaluation path returned or raised: a stop
    (``RunStopped`` with its ``StoppedRun``), a JSON API reply, an ``Evaluation``, a ``LocalOpticalRun`` or a
    ``ConfiguredProjectRun``."""

    if value is None:
        return status, {}
    if isinstance(value, run_control.RunStopped):
        record = value.stopped
        if record is None:
            return status, {}
        return status, {"project_hash": record.project_hash or None,
                        "targets": _counts(len(record.affected_target_ids), None)}
    if isinstance(value, Mapping):  # (a JSON API reply)
        if value.get("ok") is False:
            status = STOPPED if "stopped" in value else ERROR
        req = value.get("requirements")
        declared = sum(len(req.get(key) or ()) for key in _ASSESSMENTS) if isinstance(req, Mapping) else 0
        identity = value.get("identity")
        digest = value.get("project_hash") or (identity.get("project_hash") if isinstance(identity, Mapping) else None)
        return status, {"project_hash": digest, "targets": _counts(declared, req if isinstance(req, Mapping) else None)}
    if hasattr(value, "requirements") and hasattr(value, "session"):  # (an Evaluation)
        # Reuse a complete run's stored digest, or the session's identity cache. Avoid projecting a full
        # requirements document when nothing was assessed or there are no model-scope overrides.
        record = value.local_validation
        digest = record.project.project_hash.digest if record is not None else value.session._project_hash(value.project)
        declared = len(value.project.targets)
        if not declared or not value.result.targets:
            targets = _counts(declared, None)
        elif value.model_scope_issues or value.result.outcome is None:
            targets = _counts(declared, value.requirements())
        else:
            req = value.result.outcome.requirements
            targets = {"declared": declared, "met": len(req.met), "unmet": len(req.unmet),
                       "indeterminate": len(req.indeterminate)}
        return status, {"project_hash": digest, "targets": targets}
    if hasattr(value, "local_validation") and hasattr(value, "result"):  # (a LocalOpticalRun)
        outcome = value.local_validation.simulation.outcome
        req = None if outcome is None else outcome.requirements.model_dump(mode="json")
        return status, {"project_hash": value.local_validation.project.project_hash.digest,
                        "targets": _counts(len(value.project.targets), req)}
    if hasattr(value, "configurations") and hasattr(value, "project"):  # (a ConfiguredProjectRun)
        merged: dict[str, list[Any]] = {"met": [], "unmet": [], "indeterminate": []}
        declared = 0
        for configuration in value.configurations:
            run = getattr(configuration, "run", None)
            if run is None:
                continue
            declared += len(run.project.targets)
            outcome = run.local_validation.simulation.outcome
            if outcome is not None:
                for key in merged:
                    merged[key].extend(getattr(outcome.requirements, key))
        return status, {"project_hash": value.project.content_hash(), "targets": _counts(declared, merged)}
    return status, {}


def _reset() -> None:
    """Forget the entry points read and the providers loaded or skipped (tests)."""

    _REGISTRY["entries"] = None
    _LOADED.clear()
    _FAILED.clear()


__all__ = ["COMMAND", "COMPLETED", "DISABLE_ENV", "ERROR", "EVALUATE", "GROUP", "KINDS", "RUN", "STATUSES", "STOPPED",
           "Feed", "command_scope", "enabled", "finish", "provide", "provider_report", "providing"]
