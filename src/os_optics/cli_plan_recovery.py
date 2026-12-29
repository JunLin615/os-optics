"""The recovery operation: the one builder of the plan commands ``os-optics assembly plan`` prints for a person or an
Agent to run next (os-optics #146, #149).

Outputs include the derive summary (``next``; with its ``RUN_HAS_CONFIGURATIONS`` refusal), the ``run-optics``
``CONFIGURATION_NOT_SELECTED`` refusal, the ``check`` ``RUN_HAS_CONFIGURATIONS`` refusal (under ``error.details``) and
the ``draw`` ``DRAWING_NOTHING_TO_DIMENSION`` refusal. Every command is built as an argument list (``next_argv``) and
rendered per shell with ``shell_words`` (``next``, ``next_shells``, ``next_commands``; ``next_note`` says what the
commands cannot do). Paths are absolute (``command_path``). The catalog and mechanical files given explicitly to the
printing command are given again to every command that accepts them (``CommandInputs``).

* **Recorded settings** (``settings_argv``). A printed derive repeats the settings the plan's revision records in
  ``derive_options`` (customer table, beam height, board-size limit, time limit) and the customer-owned design instances
  the caller computes, with values the command line accepts. An invalid thread or a non-finite number leaves out the
  derives that need it, and ``next_note`` names the affected setting.
* **Configurations** (``configurations=True``): one ``project run`` of the Project the plan stores into ``RUN_DIR``, then
  per configuration a derive of its Project with its run, from the plan (``--from``), into ``NEW_PLAN_DIR_<id>``.
* **Drawing at the head** with optics a mount would hold (``mountable``): one guarded edit of the drawn plan
  (``--expect-base`` the drawn digest, ``--require-check``, ``rebind_catalogs`` when the plan is bound to other catalogs
  than the draw's, so the plan is bound to the catalog its new hardware comes from, the supply ops and
  ``set_mounting CHAIN``), which the draw first applies in memory (``pre_apply``); then the draw. The board, the recorded settings, the optic's place and the
  bound run stay as they are. When that edit does not apply, a derive of the drawn Project into the separate plan
  ``NEW_PLAN_DIR`` with the recorded settings (the drawn plan is not changed).
* **Drawing a historical revision**: read-only commands for that revision, and the draw of the head.

The words a person replaces with a directory of their own (the only ones): ``RUN_DIR``, ``NEW_PLAN_DIR_<id>``,
``NEW_PLAN_DIR`` and ``DRAWING_DIR``. ``preview.zip`` and ``BOM.json`` are output names written in the current directory.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from .client.shell_words import POSIX, POWERSHELL, command_line, command_path, device_shells, printed_commands, quote_portable

PLAN = ("os-optics", "assembly", "plan")
RUN_DIR = "RUN_DIR"
NEW_PLAN_DIR = "NEW_PLAN_DIR"
DRAWING_DIR = "DRAWING_DIR"
#: The ``--time-limit`` default of ``assembly plan derive`` (seconds).
CLI_TIME_LIMIT_S = 120.0
#: The thread alphabet of the plan's CustomerTableV1.
THREAD_HINT = "letters, digits, '.', '/' or '-', as in 1/4-20"


@dataclass(frozen=True)
class CommandInputs:
    """The optical catalog file and mechanical documents given explicitly to the printing command."""

    catalog: str | None = None
    mechanical: tuple[str, ...] = ()

    def argv(self, *, catalog: bool = True, mechanical: bool = True) -> list[str]:
        out = [word for path in (self.mechanical if mechanical else ()) for word in ("--mechanical", command_path(path))]
        if catalog and self.catalog:
            out += ["--catalog", command_path(self.catalog)]
        return out


def inputs_of(args: Any) -> CommandInputs:
    return CommandInputs(catalog=getattr(args, "catalog", None) or None, mechanical=tuple(getattr(args, "mechanical", None) or ()))


# ------------------------------------------------------------------------------------------------ recorded settings


@dataclass(frozen=True)
class SettingsArgv:
    """``argv``: the derive flags; ``unexpressible``: recorded settings the command line cannot repeat (the derives that
    need them are left out); ``search_only``: search limits it cannot repeat (the derive uses the policy budget)."""

    argv: list[str]
    unexpressible: list[str] = field(default_factory=list)
    search_only: list[str] = field(default_factory=list)


def number_text(value: Any) -> str | None:
    """``value`` as the command line reads it back to the same float: ``repr`` without a trailing ``.0``, positional
    (never an exponent, so a negative number never looks like an option); None when it is not finite."""

    number = float(value)
    if not math.isfinite(number):
        return None
    text = repr(number)
    if text.endswith(".0"):
        text = text[:-2]
    if "e" in text or "E" in text:
        text = format(Decimal(text), "f")
    return text


def _single(option: str, value: str) -> list[str]:
    """One single-valued option; ``--opt=value`` when the value starts with ``-`` (never read as an option)."""

    return [f"{option}={value}"] if value.startswith("-") else [option, value]


def settings_argv(options: Mapping[str, Any], *, customer_owned: Sequence[str],
                  policy_budget: Mapping[str, Any] | None = None) -> SettingsArgv:
    """The derive flags that repeat ``options`` (a ``DeriveOptionsV1`` payload, or the options ``assembly plan derive``
    builds from its flags) and ``customer_owned`` (in the given order): all five customer-table flags,
    ``--beam-height-mm``, ``--max-board-size-mm``, ``--time-limit`` when it is not the command-line default (none: ``0``)
    and ``--customer-owned=I``. ``policy_budget``: the policy's ``max_chain_placements`` / ``max_geometry_checks``, to name
    a recorded budget the command line cannot repeat."""

    from pydantic import ValidationError

    from .assembly_plan.contract import THREAD_MAX, CustomerTableV1

    argv: list[str] = []
    unexpressible: list[str] = []
    search_only: list[str] = []

    def numbers(option: str, what: str, *values: Any) -> list[str] | None:
        texts = [number_text(v) for v in values]
        if any(t is None for t in texts):
            unexpressible.append(f"the {what} {', '.join(str(v) for v in values)} ({option} takes a finite number)")
            return None
        return [t for t in texts if t is not None]

    table = options.get("customer_table")
    if table:
        size = numbers("--customer-table", "customer table size", table["size_x_mm"], table["size_y_mm"])
        pitch = numbers("--table-pitch-mm", "table pitch", table["pitch_mm"])
        edge = numbers("--table-edge-offset-mm", "table edge offset", table["edge_offset_mm"])
        thread = str(table["thread"])
        try:
            recorded = CustomerTableV1.model_validate(table)
        except ValidationError as exc:
            valid_thread = not any(e["loc"] == ("thread",) for e in exc.errors())
        else:
            valid_thread = recorded.at_plan_precision().mate_problem() is None
        if not valid_thread:
            unexpressible.append(f"the table thread {thread!r} (--table-thread takes {THREAD_HINT}, "
                                 f"up to {THREAD_MAX} characters including the grid designation)")
        if size is not None:
            argv += ["--customer-table", *size]
        if pitch is not None:
            argv += _single("--table-pitch-mm", pitch[0])
        if edge is not None:
            argv += _single("--table-edge-offset-mm", edge[0])
        if valid_thread:
            argv += _single("--table-thread", thread)
        if table.get("thickness_mm") is not None:
            thickness = numbers("--table-thickness-mm", "table thickness", table["thickness_mm"])
            if thickness is not None:
                argv += _single("--table-thickness-mm", thickness[0])
    if options.get("beam_height_mm") is not None:
        height = numbers("--beam-height-mm", "beam height", options["beam_height_mm"])
        if height is not None:
            argv += _single("--beam-height-mm", height[0])
    if options.get("max_board_size_mm"):
        board = numbers("--max-board-size-mm", "board-size limit", *options["max_board_size_mm"])
        if board is not None:
            argv += ["--max-board-size-mm", *board]
    budget = options.get("budget")
    time_limit = (budget or {}).get("time_limit_s") if budget is not None else options.get("time_limit_s", CLI_TIME_LIMIT_S)
    if time_limit is None:
        argv += ["--time-limit", "0"]
    elif float(time_limit) != CLI_TIME_LIMIT_S:
        limit = numbers("--time-limit", "time limit", time_limit)
        if limit is not None:
            argv += _single("--time-limit", limit[0])
    for key in ("max_chain_placements", "max_geometry_checks"):
        if budget and policy_budget and key in budget and policy_budget.get(key) is not None and budget[key] != policy_budget[key]:
            search_only.append(f"{key} {budget[key]} (the policy's: {policy_budget[key]})")
    argv += [f"--customer-owned={instance}" for instance in customer_owned]
    return SettingsArgv(argv=argv, unexpressible=unexpressible, search_only=search_only)


def policy_budget_of(sources: Any) -> dict[str, Any]:
    policy = sources.policy
    return {"max_chain_placements": policy.max_chain_placements, "max_geometry_checks": policy.max_geometry_checks}


# ------------------------------------------------------------------------------------------------ the guarded edit


@dataclass(frozen=True)
class PreApplied:
    """The in-memory application of the drawing recovery's edit to the head: ``applies`` when it raised nothing and every
    optic it mounts is CHAIN; else the refusal ``code`` and ``op_code`` (None when an optic stays an anchor)."""

    applies: bool
    code: str | None = None
    op_code: str | None = None


def recovery_ops(mountable: Sequence[Mapping[str, Any]], *, rebind: bool = False) -> list[dict[str, Any]]:
    """The ops of the drawing recovery's edit: ``rebind_catalogs`` first when ``rebind`` (the plan is bound to other
    catalogs than the draw's), then per ``mountable`` entry its own ops and ``set_mounting CHAIN``."""

    ops: list[dict[str, Any]] = [{"op": "rebind_catalogs"}] if rebind else []
    for entry in mountable:
        ops += [dict(op) for op in entry.get("ops") or ()]
        ops.append({"op": "set_mounting", "item_id": entry["item_id"], "mounting": "CHAIN"})
    return ops


def pre_apply(plan: Any, head: Any, ops: Sequence[Mapping[str, Any]], mechanical: Any) -> PreApplied:
    """Apply ``ops`` to ``head`` in memory as the printed edit would (``workflow.apply_plan_ops`` with the head's Project,
    ``plan.context(head, mechanical=...)`` and ``require_check``); nothing is written."""

    return pre_apply_revision(head, plan.context(head, mechanical=mechanical), ops)


def pre_apply_revision(head: Any, context: Any, ops: Sequence[Mapping[str, Any]]) -> PreApplied:
    """Test the guarded drawing edit on the supplied revision, including in-memory JSON API inputs."""

    from .assembly_plan.contract import AssemblyPlanError
    from .assembly_plan.workflow import apply_plan_ops

    try:
        revision, *_ = apply_plan_ops(head, context.project, list(ops), context=context,
                                      require_check=True)
    except AssemblyPlanError as exc:
        return PreApplied(False, exc.code.value, (exc.details or {}).get("op_code"))
    except ValueError:
        return PreApplied(False, "PLAN_OP_INVALID", "OP_MALFORMED")
    mounted = [op["item_id"] for op in ops if op.get("op") == "set_mounting"]
    for item_id in mounted:
        item = revision.item(item_id)
        if item is None or item.mounting is None or item.mounting.value != "CHAIN":
            return PreApplied(False)
    return PreApplied(True)


# ------------------------------------------------------------------------------------------------ the commands


@dataclass
class Recovery:
    argvs: list[list[str]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def note(self) -> str | None:
        return " ".join(self.notes) if self.notes else None

    def extend(self, other: Recovery) -> Recovery:
        self.argvs += other.argvs
        self.notes += [n for n in other.notes if n not in self.notes]
        return self


def _plan(*words: str) -> list[str]:
    return [*PLAN, *words]


def _path(plan_dir: Any, *parts: str) -> str:
    """The JSON API has no directory. Use the symbolic PLAN root without exposing the process working directory."""

    if plan_dir is None:
        return "/".join(("PLAN", *parts))
    return command_path(Path(plan_dir, *parts))


def _stored(plan_dir: Any, revision: Any) -> str:
    from .assembly_plan.contract import PROJECTS_DIR

    return _path(plan_dir, PROJECTS_DIR, f"{revision.bindings.project.project_hash.digest}.json")


def named_command(argv: Sequence[str]) -> str:
    """A command a note names in prose: a text both shells read back unchanged, or the ``sh`` text where none does."""

    words = [quote_portable(str(word)) for word in argv]
    return " ".join(words) if all(word is not None for word in words) else command_line([str(w) for w in argv], POSIX)  # type: ignore[arg-type]


def _view(plan_dir: str, inputs: CommandInputs, revision: list[str], recovery: Recovery) -> None:
    recovery.argvs.append(["os-optics", "view", plan_dir, *revision, *inputs.argv()])


def summary_tail(plan_dir: Any, inputs: CommandInputs, *, drawable: bool) -> Recovery:
    """The derive summary's commands after configuration recovery. Offer draw only for a drawable revision."""

    p = _path(plan_dir)
    out = Recovery([_plan("show", p, "--items", *inputs.argv()), _plan("check", p, *inputs.argv())])
    _view(p, inputs, [], out)
    if drawable:
        out.argvs.append(_plan("draw", p, "--out", DRAWING_DIR, *inputs.argv()))
    out.argvs.append(_plan("bom", p, "--purchase", "--out", "BOM.json", *inputs.argv()))
    return out


def read_only_tail(plan_dir: str, inputs: CommandInputs, revision: int | None = None) -> Recovery:
    """preview, view and the design BOM of ``plan_dir`` (``--revision`` when given)."""

    pinned = [] if revision is None else ["--revision", str(revision)]
    out = Recovery([_plan("preview", plan_dir, *pinned, "--out", "preview.zip", *inputs.argv())])
    _view(plan_dir, inputs, pinned, out)
    out.argvs.append(_plan("bom", plan_dir, "--design", *pinned, *inputs.argv()))
    return out


def _missing_settings(settings: SettingsArgv, what: str) -> list[str]:
    notes = []
    if settings.unexpressible:
        notes.append(f"{what} left out because the plan records {', '.join(settings.unexpressible)}. "
                     "Correct the setting before deriving with the command line or os_optics.assembly_plan.derive_plan.")
    if settings.search_only:
        notes.append(f"The printed derive searches with the policy budget: the plan records {'; '.join(settings.search_only)}, "
                     "which the command line cannot repeat (os_optics.assembly_plan.derive_plan with options=... repeats it).")
    return notes


def reopened_configurations(plan: Any, revision: Any, inputs: CommandInputs) -> dict[str, Any]:
    """Direct derives for a reopened base geometry. Each writes a different, new plan directory."""

    from .assembly_plan.interfaces import CONFIGURATION_LIST_MAX

    if not any(f.code.value == "CONFIGURATION_NOT_SELECTED" for f in revision.findings):
        return {}
    project = plan.project(revision)
    stored = _stored(plan.path, revision)
    base = ["--from", _path(plan.path)] if revision.revision == plan.head.revision else []
    note = None if base else "This historical revision supplies the Project only. Derive without the current head's settings."
    commands = [_plan("derive", stored, *_single("--configuration", c.configuration_id), *base,
                      "--out", f"NEW_PLAN_DIR_{c.configuration_id}", *inputs.argv())
                for c in (project.configurations or ())[:CONFIGURATION_LIST_MAX]]
    return next_payload(commands, note)


def _configurations(plan_dir: Any, head: Any, project: Any, inputs: CommandInputs,
                    policy_budget: Mapping[str, Any] | None) -> Recovery:
    from .assembly_plan.interfaces import CONFIGURATION_LIST_MAX
    from .local.configurations import configuration_directory

    if not project.configurations:
        return Recovery()
    p = _path(plan_dir)
    out = Recovery([["os-optics", "project", "run", _stored(plan_dir, head), "--out-dir", RUN_DIR, *inputs.argv(mechanical=False)]])
    opensci = {item.design_instance_id for item in head.items
               if item.role.value == "OPTIC" and item.supply.value == "OPENSCI" and item.design_instance_id is not None}
    options = head.derive_options.model_dump(mode="json")
    owned = [instance for instance in options.get("customer_owned") or () if instance not in opensci]
    settings = settings_argv(options, customer_owned=owned, policy_budget=policy_budget)
    out.notes += _missing_settings(settings, "The configuration derives are")
    if settings.unexpressible:
        return out
    for configuration in project.configurations[:CONFIGURATION_LIST_MAX]:
        cid = configuration.configuration_id
        run = f"{RUN_DIR}/{configuration_directory(cid)}"
        out.argvs.append(_plan("derive", f"{run}/project.json", "--run", run, "--from", p, "--out", f"NEW_PLAN_DIR_{cid}",
                               *settings.argv, *inputs.argv()))
    return out


def recovery_argvs(plan_dir: Any, *, head: Any, project: Any, inputs: CommandInputs, drawn: Any = None,
                   mountable: Sequence[Mapping[str, Any]] | None = None, pre_applied: PreApplied | None = None,
                   run_record: Any = None, configurations: bool = False,
                   policy_budget: Mapping[str, Any] | None = None, rebind: bool = False) -> Recovery:
    """The recovery operation (module docstring). ``configurations``: the commands that plan one configuration of the
    plan's Project (empty when it declares none). Otherwise the commands after a ``DRAWING_NOTHING_TO_DIMENSION``
    refusal of revision ``drawn`` (default the head): ``mountable`` (the refusal's), ``pre_applied`` (``pre_apply`` of
    ``recovery_ops(mountable, rebind=rebind)`` to the head), ``run_record`` (the bound run's record file in the plan, when
    its Project is the head's: the separate-plan derive binds it), ``rebind`` (the head is bound to other catalogs than
    the draw's: the edit rebinds them first)."""

    if configurations:
        return _configurations(plan_dir, head, project, inputs, policy_budget)
    p = _path(plan_dir)
    if drawn is not None and drawn.revision != head.revision:
        out = read_only_tail(p, inputs, drawn.revision)
        out.argvs.append(_plan("draw", p, "--out", DRAWING_DIR, *inputs.argv()))
        out.notes.insert(0, f"Revision {drawn.revision} is not the head ({head.revision}): these commands read revision "
                            f"{drawn.revision}. The commands that let OpenSci mount its optics change the head, so draw the head "
                            "(the last command) to get them.")
        return out
    if not mountable:
        return read_only_tail(p, inputs)
    ops = recovery_ops(mountable, rebind=rebind)
    if pre_applied is not None and pre_applied.applies:
        edit = _plan("edit", p, *inputs.argv(), "--expect-base", head.content_digest, "--require-check",
                     *[word for op in ops for word in ("--op", json.dumps(op))])
        out = Recovery([edit, _plan("draw", p, "--out", DRAWING_DIR, *inputs.argv())])
        return out.extend(read_only_tail(p, inputs))
    return _fallback(plan_dir, head, inputs, mountable, pre_applied or PreApplied(False), run_record, policy_budget)


def drawing_templates(head: Any, context: Any, details: Mapping[str, Any]) -> dict[str, Any]:
    """CLI templates for the same inputs as an in-memory drawing request, assuming its revision is the head."""

    from .assembly_plan.interfaces import catalog_binding_changes

    mountable = details.get("mountable") or ()
    rebind = bool(mountable and catalog_binding_changes(head, context))
    pre = pre_apply_revision(head, context, recovery_ops(mountable, rebind=rebind)) if mountable else None
    recovery = recovery_argvs(None, head=head, project=context.project, inputs=CommandInputs(), mountable=mountable,
                              pre_applied=pre, rebind=rebind, policy_budget=policy_budget_of(context.mechanical))
    recovery.notes.insert(0, "Replace PLAN with a local plan directory whose head is this revision. "
                          "Supply the same --catalog and --mechanical files as in the drawing request.")
    return next_payload(recovery.argvs, recovery.note)


def _fallback(plan_dir: Any, head: Any, inputs: CommandInputs, mountable: Sequence[Mapping[str, Any]], pre: PreApplied,
              run_record: Any, policy_budget: Mapping[str, Any] | None) -> Recovery:
    """The drawing recovery when the guarded edit does not apply: derive the drawn Project into the separate plan
    NEW_PLAN_DIR with the recorded settings, OpenSci supplying the mountable optics; the drawn plan is not changed."""

    p = _path(plan_dir)
    ids = [entry["item_id"] for entry in mountable]
    owned = [item.design_instance_id for item in head.items
             if item.role.value == "OPTIC" and item.identity.kind.value == "OS_OPT" and item.supply.value == "CUSTOMER_OWNED"
             and item.item_id not in ids and item.design_instance_id is not None]
    settings = settings_argv(head.derive_options.model_dump(mode="json"), customer_owned=owned, policy_budget=policy_budget)
    reason = (f"{pre.code}{', ' + pre.op_code if pre.op_code else ''}" if pre.code
              else "an optic stays placed as an anchor")
    out = Recovery(notes=[f"The edit that mounts {', '.join(ids)} cannot be applied to this plan ({reason}). The commands derive "
                          "the drawn Project again into the separate plan NEW_PLAN_DIR with the recorded settings, OpenSci "
                          f"supplying {', '.join(ids)}; {p} is not changed, and its edits other than supply are not carried."])
    out.notes += _missing_settings(settings, "The derive is")
    if not settings.unexpressible:
        bound = ["--run", command_path(run_record)] if run_record is not None else []
        if not bound:
            command = named_command(["os-optics", "assembly", "plan", "run-optics", NEW_PLAN_DIR, "--out", "RUN_DIR", *inputs.argv()])
            out.notes.append(f"NEW_PLAN_DIR has no optics run bound: bind one with: {command}")
        if (pin := head.external_collision_sha256) is not None:
            bound += ["--collision", _path(plan_dir, "collision", f"{pin}.json"), "--collision-sha256", pin]
        out.argvs += [_plan("derive", _stored(plan_dir, head), "--out", NEW_PLAN_DIR, *settings.argv, *bound, *inputs.argv()),
                      _plan("draw", NEW_PLAN_DIR, "--out", DRAWING_DIR, *inputs.argv())]
    return out.extend(read_only_tail(p, inputs))


def bound_run_record(plan: Any, head: Any) -> Path | None:
    """The bound run's record file in the plan (``runs/<hash>.json``) when it is readable and ran the head's Project."""

    from .assembly_plan.contract import RUNS_DIR

    bound = head.bindings.optics_run
    if bound is None:
        return None
    digest = bound.local_validation_hash.digest
    record = plan.directory.run_record(digest)
    if record is None or record.project.project_hash.digest != head.bindings.project.project_hash.digest:
        return None
    return Path(plan.path) / RUNS_DIR / f"{digest}.json"


def run_directory_argvs(exc: Any, run: Any, command: str, *, inputs: CommandInputs, plan_dir: Any = None,
                        settings: SettingsArgv | None = None, from_plan: Any = None, revision: int | None = None,
                        plan_id: str | None = None, tolerances: Sequence[tuple[str, Any]] = (),
                        collision: str | None = None, collision_sha256: str | None = None) -> Recovery:
    """The commands of a ``RUN_HAS_CONFIGURATIONS`` refusal, per completed configuration of the run: ``derive`` its
    Project with its run, with the user's own derive ``settings`` (and ``--from``, ``--plan-id``), into
    ``NEW_PLAN_DIR_<id>``; or ``check`` the plan against its run (``--revision`` and each ``--tolerance`` when given)."""

    from .local.configurations import configuration_directory

    out = Recovery()
    if command == "derive" and settings is not None:
        out.notes += _missing_settings(settings, "The derives are")
        if settings.unexpressible:
            return out
    for cid in exc.details.get("run_configurations") or ():
        directory = command_path(Path(str(run)) / configuration_directory(cid))
        if command == "derive":
            base = ["--from", command_path(from_plan)] if from_plan else []
            named = ["--plan-id", plan_id] if plan_id else []
            if collision and collision_sha256:
                named += ["--collision", command_path(collision), "--collision-sha256", collision_sha256]
            out.argvs.append(_plan("derive", f"{directory}/project.json", "--run", directory, *base, "--out",
                                   f"NEW_PLAN_DIR_{cid}", *(settings.argv if settings else []), *named, *inputs.argv()))
        else:
            pinned = [] if revision is None else ["--revision", str(revision)]
            limits = [word for name, value in tolerances for word in ("--tolerance", f"{name}={_tolerance_text(value)}")]
            out.argvs.append(_plan("check", command_path(plan_dir), "--run", directory, *pinned, *limits, *inputs.argv()))
    return out


def _tolerance_text(value: Any) -> str:
    """A ``--tolerance`` value as the command line reads it back: an integer as written, a number without an exponent."""

    return str(value) if isinstance(value, int) else (number_text(value) or str(value))


# ------------------------------------------------------------------------------------------------ the output keys


def next_payload(argvs: Sequence[Sequence[str]], note: str | None = None) -> dict[str, Any]:
    """The output keys of printed commands: ``next`` (the texts for the device's default shell, or the only shell they
    are for), ``next_argv``, ``next_shells``, ``next_commands`` (``{shell: [text, ...]}``) and ``next_note`` (only when
    there is something to say). When some command has no PowerShell text, the whole payload is for ``posix``."""

    commands = [[str(word) for word in argv] for argv in argvs]
    shells = list(device_shells())
    notes = [note] if note else []
    if POWERSHELL in shells:
        for index, argv in enumerate(commands, 1):
            try:
                command_line(argv, POWERSHELL)
            except ValueError:
                shells = [POSIX]
                notes.append(f"No PowerShell text exists for command {index}: an argument that holds '\"' (or ends with a "
                             "backslash) also holds a line break, or the program name holds '\"'. Run these texts in Git "
                             "Bash (sh), or run next_argv without a shell.")
                break
    texts, for_shells, by_shell = printed_commands(commands, shells)
    payload: dict[str, Any] = {"next": texts, "next_argv": commands, "next_shells": for_shells, "next_commands": by_shell}
    if notes:
        payload["next_note"] = " ".join(notes)
    return payload


__all__ = ["CommandInputs", "PreApplied", "Recovery", "SettingsArgv", "bound_run_record", "drawing_templates", "inputs_of", "next_payload",
           "number_text", "pre_apply", "recovery_argvs", "recovery_ops", "reopened_configurations", "run_directory_argvs", "settings_argv",
           "summary_tail"]
