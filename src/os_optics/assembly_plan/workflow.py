"""The Python API of local assembly plans (DESIGN 2.4): derive into a plan directory, reopen it, edit, check, preview,
draw, list its BOMs and bind an optics run. No token, no network: the mechanical documents come from ``--mechanical``
files, ``OS_OPTICS_MECHANICAL_CATALOG``, the plan's own copies or the local catalog store (``local.catalog``).

Every write goes through ``directory.PlanDirectory`` (lock, revision, journal); every revision written carries the check
made when it was written (``check.check_content``). An edit call is atomic and journaled: the same ``op_id`` with the same
ops is answered from the journal (``replayed``) and writes nothing, the same ``op_id`` with other ops is refused
(``OP_ID_REUSED``), an ``expected_base`` other than the head's plan digest is refused (``BASE_CHANGED``), and with
``require_check`` an edit that adds an ERROR or UNKNOWN finding is refused (``PLAN_CHECK_REFUSED``); a refusal writes
nothing.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .._vendor.shared_contracts.common.hashes import osc1_digest
from .._vendor.shared_contracts.optical_design import LocalValidationRecordV1, ProjectDocumentV2
from .check import CheckOutcome, check_content
from .context import PlanContext, plan_context
from .collision import invalid as invalid_collision, load_collision, verify_collision_binding
from .contract import (AssemblyPlanError, AssemblyPlanErrorCode, AssemblyPlanRevisionV1, DeriveOptionsV1,
                       EditRequestV1, HistoryLineV1, OpResultV1, PlanCallResultV1, PlanCallSummaryV1, PlanOriginV1, content_payload)
from .directory import PlanDirectory
from .findings import blocking_new_findings, findings_diff
from .mechanical import MechanicalCatalogError, MechanicalSources
from .mechanical.model import MechanicalPlanBinding

#: ``op_id`` of a call that names none: ``auto-`` + this many hex digits (unique in the journal).
AUTO_PREFIX = "auto-"
AUTO_ID_DIGITS = 32
#: The record file of a run directory (``project run --out-dir``).
RUN_RECORD_FILE = "local_validation.json"
LOCAL_VALIDATION_SUBJECT = "local_validation_record"
PROJECT_SUBJECT = "project"
#: What one derive budget defaults to (the public policy's bounds).
DEFAULT_TIME_LIMIT_S = None


@dataclass(frozen=True)
class PlanResult:
    """One derive / edit call: the revision it wrote (or the head, when replayed), its Project, the call result."""

    revision: AssemblyPlanRevisionV1
    project: ProjectDocumentV2
    result: PlanCallResultV1
    plan_dir: Path | None = None
    check: CheckOutcome | None = None

    @property
    def exit_state(self) -> str:
        return self.revision.status.state.value


# ------------------------------------------------------------------------------------------------ inputs


def _load_project(project: Any) -> ProjectDocumentV2:
    from ..local.catalog import load_project
    from ..local.errors import LocalRunError

    if isinstance(project, ProjectDocumentV2):
        return project
    try:
        return load_project(project)
    except LocalRunError as exc:
        raise AssemblyPlanError(AssemblyPlanErrorCode.PROJECT_REJECTED, "the Project cannot be read",
                                {"problems": [p.as_dict() for p in exc.problems]}) from None


def _load_catalog(catalog: Any, project: ProjectDocumentV2, version: str | None = None) -> Any:
    from ..local.catalog import load_public_catalog, pinned_catalog_version
    from ..local.errors import LocalRunError

    try:
        return load_public_catalog(catalog, catalog_version=version or pinned_catalog_version(project))
    except LocalRunError as exc:
        raise AssemblyPlanError(AssemblyPlanErrorCode.PROJECT_REJECTED, "the public optical catalog of the Project is not available",
                                {"problems": [p.as_dict() for p in exc.problems]}) from None


def resolve_mechanical(mechanical: Any = None, plan_binding: MechanicalPlanBinding | None = None) -> MechanicalSources:
    """The mechanical documents of a call: ``MechanicalSources`` as given; else files / bytes a caller names (``--mechanical``)
    resolved with the environment, the plan's binding and the store (``local.catalog.mechanical_sources``)."""

    from ..local.catalog import mechanical_sources

    if isinstance(mechanical, MechanicalSources):
        return mechanical
    given = tuple(mechanical or ())
    try:
        if given and all(isinstance(m, (bytes, bytearray)) for m in given):
            return MechanicalSources.of(*(bytes(m) for m in given))
        return mechanical_sources(tuple(str(m) for m in given), plan_binding)
    except MechanicalCatalogError as exc:
        code = exc.code.value if exc.code.value in AssemblyPlanErrorCode.__members__ else AssemblyPlanErrorCode.MECHANICAL_CATALOG_INVALID.value
        raise AssemblyPlanError(AssemblyPlanErrorCode(code), exc.message, {**dict(exc.details), "mechanical_code": exc.code.value}) from None


def _require(sources: MechanicalSources) -> MechanicalSources:
    if sources.empty:
        raise AssemblyPlanError(AssemblyPlanErrorCode.MECHANICAL_CATALOG_NOT_AVAILABLE,
                                "no mechanical catalog is available on this device: run 'os-optics catalog sync' or pass "
                                "--mechanical FILE", {"recovery": ["os-optics catalog sync", "--mechanical FILE"]})
    return sources


def _completed_configurations(read: Callable[[str], bytes]) -> list[str]:
    """The configurations a run of a Project's configurations completed (its ``manifest.json``), in its order."""

    from ..local.configurations import MANIFEST_FILE

    try:
        entries = json.loads(read(MANIFEST_FILE)).get("configurations")
    except (OSError, ValueError, TypeError, AttributeError):
        entries = None
    return [str(e.get("configuration_id")) for e in (entries if isinstance(entries, list) else ())
            if isinstance(e, dict) and e.get("manifest_sha256") is not None]


def _configurations_run_refusal(run: Any, completed: list[str], message: str, **extra: Any) -> AssemblyPlanError:
    from ..local.configurations import CONFIGURATIONS_DIRECTORY, configuration_directory
    from .interfaces import CONFIGURATION_LIST_MAX

    details: dict[str, Any] = {"run": str(run)} if isinstance(run, (str, Path)) else {}
    details.update(run_configurations=completed[:CONFIGURATION_LIST_MAX], run_configurations_total=len(completed),
                   configuration_prefixes=[configuration_directory(cid) + "/" for cid in completed[:CONFIGURATION_LIST_MAX]],
                   layout=f"{CONFIGURATIONS_DIRECTORY}/<id>", **extra)
    return AssemblyPlanError(AssemblyPlanErrorCode.RUN_HAS_CONFIGURATIONS, message, details)


def refuse_configurations_run(run: Any) -> Any:
    """``run`` unchanged, unless it is a run of a Project's configurations (a ``project run`` directory with
    ``manifest.json``, its files or a ``run_project`` reply): that run holds one run per configuration, none of them the
    run of one plan, so it is refused (``RUN_HAS_CONFIGURATIONS``, with the configurations it completed)."""

    from ..local.configurations import CONFIGURATIONS_DIRECTORY, run_reader

    if run is None or isinstance(run, LocalValidationRecordV1):
        return run
    read = run_reader(run)
    if read is None:
        return run
    raise _configurations_run_refusal(run, _completed_configurations(read),
                                      "This run holds the runs of a Project's configurations: each configuration's run is in "
                                      f"{CONFIGURATIONS_DIRECTORY}/<id>, beside the project.json it ran. Plan one configuration "
                                      "from that project.json, with that configuration's directory as the run.")


def configuration_project(document: ProjectDocumentV2, configuration_id: str) -> ProjectDocumentV2:
    """The Project of configuration ``configuration_id`` of ``document`` (``configured(id)``): ``CONFIGURATION_UNKNOWN``
    for an id the Project does not declare, or for a Project without configurations."""

    from ..local.configurations import configured_project
    from ..local.errors import LocalRunError
    from .interfaces import CONFIGURATION_LIST_MAX

    try:
        return configured_project(document, configuration_id)
    except LocalRunError as exc:
        declared = [c.configuration_id for c in document.configurations or ()]
        message = (exc.problems[0].message if declared else
                   "the Project declares no configurations: plan it as one Project, without a configuration")
        raise AssemblyPlanError(AssemblyPlanErrorCode.CONFIGURATION_UNKNOWN, message[:MAX_TEXT],
                                {"configuration_id": configuration_id, "configurations": declared[:CONFIGURATION_LIST_MAX],
                                 "configurations_total": len(declared)}) from None


def configuration_run(run: Any, configuration_id: str) -> Any:
    """The run of configuration ``configuration_id`` in ``run``: for a run of a Project's configurations (a ``project run``
    directory with ``manifest.json``, its files or a ``run_project`` reply) the run of that configuration
    (``configurations/<id>``; ``RUN_HAS_CONFIGURATIONS`` when the run holds no completed run of it); any other run as it is."""

    from ..local.configurations import CONFIGURATIONS_DIRECTORY, configuration_directory, run_reader

    if run is None or isinstance(run, LocalValidationRecordV1):
        return run
    read = run_reader(run)
    if read is None:
        return run
    completed = _completed_configurations(read)
    if configuration_id not in completed:
        raise _configurations_run_refusal(run, completed, f"This run of a Project's configurations holds no completed run of "
                                          f"configuration {configuration_id} (each configuration's run is in "
                                          f"{CONFIGURATIONS_DIRECTORY}/<id>): run it, or give the run that holds it.",
                                          configuration_id=configuration_id)
    if isinstance(run, (str, Path)):
        return Path(run) / configuration_directory(configuration_id)
    try:
        return LocalValidationRecordV1.model_validate(json.loads(read(f"{configuration_directory(configuration_id)}/{RUN_RECORD_FILE}")))
    except (OSError, ValueError, ValidationError) as exc:
        raise AssemblyPlanError(AssemblyPlanErrorCode.PROJECT_REJECTED,
                                f"the run of configuration {configuration_id} holds no readable {RUN_RECORD_FILE}",
                                {"configuration_id": configuration_id, "reason": type(exc).__name__}) from None


def run_configuration_id(run: Any) -> str | None:
    """The configuration a run directory is the run of: ``RUN_DIR/configurations/<id>`` (or its record file) of a run of a
    Project's configurations that completed configuration ``<id>``; None for any other run."""

    from ..local.configurations import CONFIGURATIONS_DIRECTORY, run_reader

    if not isinstance(run, (str, Path)):
        return None
    path = Path(run)
    directory = path.parent if path.name == RUN_RECORD_FILE and path.is_file() else path
    if directory.parent.name != CONFIGURATIONS_DIRECTORY or not directory.is_dir():
        return None
    read = run_reader(directory.parent.parent)
    return directory.name if read is not None and directory.name in _completed_configurations(read) else None


def read_run_record(run: Any) -> LocalValidationRecordV1 | None:
    """The Local Validation record of a run: a record model or document, a run directory or a record file (a run of a
    Project's configurations is refused, ``refuse_configurations_run``)."""

    run = refuse_configurations_run(run)
    if run is None or isinstance(run, LocalValidationRecordV1):
        return run
    directory = False
    try:
        if isinstance(run, Mapping):
            return LocalValidationRecordV1.model_validate(dict(run))
        path = Path(run)
        directory = path.is_dir()
        path = path / RUN_RECORD_FILE if directory else path
        return LocalValidationRecordV1.model_validate(json.loads(path.read_bytes()))
    except (OSError, ValueError, ValidationError) as exc:
        where = f" (the directory holds no readable {RUN_RECORD_FILE})" if directory else ""
        raise AssemblyPlanError(AssemblyPlanErrorCode.PROJECT_REJECTED,
                                f"not a readable run or Local Validation record: {run}{where}",
                                {"run": str(run), "reason": type(exc).__name__}) from None


def run_binding(record: LocalValidationRecordV1, run: Any, context: PlanContext) -> dict[str, Any]:
    from .run_axes import verified_axes

    axes = verified_axes(run, record, context)
    return {"local_validation_hash": {"profile": "osc1", "digest": record.record_hash(), "subject": LOCAL_VALIDATION_SUBJECT},
            "project_hash": {"profile": "osc1", "digest": record.project.project_hash.digest, "subject": PROJECT_SUBJECT},
            **({"chief_axes": axes} if axes else {})}


def default_options(sources: MechanicalSources, **changes: Any) -> DeriveOptionsV1:
    policy = sources.policy
    budget = {"max_chain_placements": policy.max_chain_placements, "max_geometry_checks": policy.max_geometry_checks}
    time_limit = changes.pop("time_limit_s", DEFAULT_TIME_LIMIT_S)
    if time_limit is not None:
        budget["time_limit_s"] = float(time_limit)
    return DeriveOptionsV1.model_validate({"budget": budget, **{k: v for k, v in changes.items() if v is not None}})


def user_document_bytes(sources: MechanicalSources) -> dict[str, bytes]:
    """``{sha256: bytes}`` of the USER documents in use, for the plan's copies (a document whose bytes are not at hand is
    left out: the plan then needs ``--mechanical`` to reopen)."""

    from .mechanical.model import canonical_mechanical_bytes

    out: dict[str, bytes] = {}
    for doc in sources.users:
        candidates = []
        if doc.location:
            try:
                candidates.append(Path(doc.location).read_bytes())
            except OSError:
                pass
        candidates.append(canonical_mechanical_bytes(doc.document))
        for data in candidates:
            if hashlib.sha256(data).hexdigest() == doc.sha256:
                out[doc.sha256] = data
                break
    return out


def _build_id() -> tuple[str, str]:
    from .._version import ENGINE_VERSION
    from ..manifest.build import engine_build_id

    return ENGINE_VERSION, engine_build_id()


def _generated_op_id(lines: list[HistoryLineV1], request_digest: str | None, base: str | None) -> str:
    previous = lines[-1].op_id if lines else None
    taken = {line.op_id for line in lines}
    salt = 0
    while True:
        op_id = AUTO_PREFIX + osc1_digest({"previous": previous, "count": len(lines), "request_digest": request_digest,
                                           "base": base, "salt": salt})[:AUTO_ID_DIGITS]
        if op_id not in taken:
            return op_id
        salt += 1


def _call_result(plan_dir: Path, revision: AssemblyPlanRevisionV1, *, op_id: str, base: AssemblyPlanRevisionV1 | None,
                 ops: list[OpResultV1], project_changed: bool, run_freshness: dict[str, Any] | None,
                 replayed: bool = False) -> PlanCallResultV1:
    added, resolved = findings_diff(() if base is None else base.findings, revision.findings)
    return PlanCallResultV1(ok=True, plan_dir=str(plan_dir), plan_id=revision.plan_id, revision=revision.revision,
                            content_digest=revision.content_digest, base_digest=None if base is None else base.content_digest,
                            replayed=replayed, op_id=op_id, ops=tuple(ops), project_hash=revision.bindings.project.project_hash.digest,
                            configuration_id=revision.bindings.project.configuration_id, project_changed=project_changed, run_freshness=run_freshness, findings_added=added,
                            findings_resolved=resolved, status=revision.status, findings=revision.findings)


def _line(lines: list[HistoryLineV1], kind: PlanOriginV1, op_id: str, request_digest: str | None, base: AssemblyPlanRevisionV1 | None,
          revision: AssemblyPlanRevisionV1, result: PlanCallResultV1) -> HistoryLineV1:
    version, build = _build_id()
    summary = PlanCallSummaryV1.model_validate(result.model_dump(mode="json", exclude={"findings"}))
    return HistoryLineV1(seq=len(lines) + 1, op_id=op_id, kind=kind, request_digest=request_digest,
                         base_revision=None if base is None else base.revision, base_digest=None if base is None else base.content_digest,
                         result_revision=revision.revision, result_digest=revision.content_digest,
                         project_hash=revision.bindings.project.project_hash.digest, result=summary, engine_version=version,
                         engine_build_id=build)


# ------------------------------------------------------------------------------------------------ derive


def _collision_sources(sources: MechanicalSources, base_dir: OpenPlan | None, base: AssemblyPlanRevisionV1 | None,
                       collision: bytes | None, collision_sha256: str | None) -> tuple[MechanicalSources, bytes | None]:
    """Resolve legacy external bytes. The pure derive function binds the resulting evidence."""

    if sources.embedded_collision:
        if collision is not None or collision_sha256 is not None:
            raise invalid_collision("cannot override collision geometry embedded in the mechanical catalog")
    else:
        if sources.collision is not None:
            raise invalid_collision("pass raw bytes and a verified SHA-256 to derive_plan")
        if base_dir is not None and base is not None and collision is None and collision_sha256 is None:
            if (collision_sha256 := base.external_collision_sha256) is not None:
                collision = base_dir.directory.collision_bytes(collision_sha256)
        if collision is not None or collision_sha256 is not None:
            if collision is None or collision_sha256 is None:
                raise invalid_collision("supply a file and its verified SHA-256 for a static support plan")
            sources = replace(sources, collision=load_collision(collision, collision_sha256, sources))
    return sources, collision


def derive_plan(project: Any, *, out_dir: str | Path | None = None, run: Any = None, from_plan: str | Path | None = None,
                mechanical: Any = None, catalog: Any = None, options: DeriveOptionsV1 | Mapping[str, Any] | None = None,
                collision: bytes | None = None, collision_sha256: str | None = None,
                plan_id: str | None = None, op_id: str | None = None, on_recovery: Callable[[int], None] | None = None,
                configuration_id: str | None = None) -> PlanResult:
    """Derive a plan of ``project`` (DESIGN 2.3) and write it: revision 1 of a new plan directory ``out_dir`` (absent or
    empty, else ``PLAN_DIR_NOT_EMPTY``), or with ``from_plan`` a REDERIVE revision of that plan (ids, supply, purchase and
    pins kept; into ``from_plan`` itself when ``out_dir`` is None or the same directory). Without a directory the plan is
    derived and checked in memory only (``plan_dir`` None). Schema 1.3 binds the mechanical document and its collision
    geometry together. Earlier catalogs accept collision bytes with their independently verified SHA-256.
    Re-deriving a bound plan reuses its evidence by default.

    The configuration a plan mounts (``bindings.project.configuration_id``): ``configuration_id`` selects one of the
    Project's configurations (its ``configured(id)`` Project is planned; ``CONFIGURATION_UNKNOWN`` for an id it does not
    declare) and takes a run of the Project's configurations as that configuration's run (``configurations/<id>``).
    Without it, a run directory ``RUN_DIR/configurations/<id>`` of the derived Project's own run names the configuration;
    else a ``from_plan`` whose head binds the same Project keeps its configuration."""

    from .derive import derive_plan_content

    document = _load_project(project)
    if configuration_id is not None:
        document = configuration_project(document, configuration_id)
        run = configuration_run(run, configuration_id)
    base_dir = None if from_plan is None else open_plan(from_plan, catalog=catalog, mechanical=mechanical, on_recovery=on_recovery)
    base = None if base_dir is None else base_dir.head
    target = Path(out_dir) if out_dir is not None else (None if base_dir is None else base_dir.path)
    rederive = base_dir is not None and target is not None and target.resolve() == base_dir.path.resolve()
    if target is not None and not rederive and not PlanDirectory.at(target).is_empty():
        raise AssemblyPlanError(AssemblyPlanErrorCode.PLAN_DIR_NOT_EMPTY, f"{target} is not empty: give a new directory "
                                "(or --from PLAN_DIR with --out the same directory to derive it again)", {"plan_dir": str(target)})
    # the plan's binding stands for every publisher the caller does not name (as ``OpenPlan.sources``): a USER
    # --mechanical keeps the bound OPENSCI release, an OPENSCI one keeps the plan's USER documents
    binding = None if base_dir is None else base_dir.directory.mechanical_binding(base)  # type: ignore[arg-type]
    sources = _require(resolve_mechanical(mechanical, binding))
    if sources.embedded_collision and binding and (prior := binding.opensci) is not None:
        current = sources.opensci
        assert current is not None
        if prior.sha256 != current.sha256:
            if not mechanical or (current.source not in ("DIRECT", "FILE") and not isinstance(mechanical, MechanicalSources)):
                raise invalid_collision("changing the embedded collision release requires an explicit mechanical catalog")
    optical = _load_catalog(catalog, document)
    if options is None:
        derive_options = default_options(sources)
    elif isinstance(options, DeriveOptionsV1):
        derive_options = options
    else:
        changes = dict(options)
        try:
            derive_options = (DeriveOptionsV1.model_validate(changes) if "budget" in changes else default_options(sources, **changes))
        except ValidationError as exc:
            first = exc.errors()[0]
            location = ".".join(str(p) for p in first["loc"])
            raise AssemblyPlanError(AssemblyPlanErrorCode.PROJECT_REJECTED,
                                    f"invalid derive option {location}: {first['msg']}"[:MAX_TEXT],
                                    {"location": location}) from None
    if base is not None and base.derive_options.translation_stage and derive_options.translation_stage is None:
        inherited = {"translation_stage": base.derive_options.translation_stage}
        if options is None or (isinstance(options, Mapping) and "beam_height_mm" not in options):
            inherited["beam_height_mm"] = base.derive_options.beam_height_mm
        derive_options = derive_options.model_copy(update=inherited)
    sources, collision = _collision_sources(sources, base_dir, base, collision, collision_sha256)
    record = read_run_record(run)
    configuration_id = _recorded_configuration(document, configuration_id, run, record, base)
    revision_number = 1 if not rederive else base.revision + 1  # type: ignore[union-attr]
    parent = None if not rederive else base.content_digest  # type: ignore[union-attr]
    try:
        context = plan_context(document, optical, sources, local_validation=record)
        outcome = derive_plan_content(document, optical, sources, derive_options, from_revision=base,
                                      run=None if record is None else run_binding(record, run, context), plan_id=plan_id,
                                      revision=revision_number, parent_digest=parent, configuration_id=configuration_id)
    except (KeyError, ValueError) as exc:
        raise AssemblyPlanError(AssemblyPlanErrorCode.PROJECT_REJECTED, f"the Project cannot be planned: {exc}"[:MAX_TEXT]) from None
    content = outcome.content
    check = check_content(content, context, derive_findings=outcome.derive_findings)
    revision = check.revision(content)
    if target is None:
        result = _call_result(Path("."), revision, op_id=op_id or "in-memory", base=None, ops=[], project_changed=False,
                              run_freshness=check.freshness)
        return PlanResult(revision=revision, project=document, result=result, plan_dir=None, check=check)
    directory = PlanDirectory.at(target)
    with directory.locked():
        # (the derivation ran outside the lock: a write that landed meanwhile is refused here, never overwritten)
        if rederive:
            head = directory.revision()
            if head.content_digest != parent:
                raise AssemblyPlanError(AssemblyPlanErrorCode.BASE_CHANGED, "the plan changed while it was derived again; "
                                        "nothing was written: run the derive again", {"head": head.content_digest,
                                                                                      "expected_base": parent,
                                                                                      "revision": head.revision})
        elif not directory.is_empty(held=True):
            raise AssemblyPlanError(AssemblyPlanErrorCode.PLAN_DIR_NOT_EMPTY, f"{target} is not empty: another command wrote "
                                    "into it while the plan was derived; give a new directory", {"plan_dir": str(target)})
        lines = directory.history() if rederive else []
        request = osc1_digest({"project_hash": document.content_hash(), "options": revision.derive_options.model_dump(mode="json"),
                               "mechanical": [r.model_dump(mode="json") for r in sources.binding()],
                               **({} if configuration_id is None else {"configuration_id": configuration_id})})
        call_id = op_id or _generated_op_id(lines, request, None if not rederive else parent)
        kind = revision.origin
        result = _call_result(target, revision, op_id=call_id, base=base if rederive else None, ops=[], project_changed=False,
                              run_freshness=check.freshness)
        line = _line(lines, kind, call_id, request, base if rederive else None, revision, result)
        directory.commit(revision, document, line, user_documents=user_document_bytes(sources), run_record=record, collision=collision)
    return PlanResult(revision=revision, project=document, result=result, plan_dir=target, check=check)


def _recorded_configuration(document: ProjectDocumentV2, selected: str | None, run: Any, record: LocalValidationRecordV1 | None,
                            base: AssemblyPlanRevisionV1 | None) -> str | None:
    """The configuration a derived plan records (``derive_plan``): the one selected; else the configuration whose run
    directory is the run, when that run ran the derived Project; else, for a Project of its own, the ``--from`` head's
    when it binds the same Project. A Project that declares configurations (its base geometry) records none."""

    if selected is not None:
        return selected
    if document.configurations:
        return None
    project_hash = document.content_hash()
    found = run_configuration_id(run)
    if found is not None and record is not None and record.project.project_hash.digest == project_hash:
        return found
    if base is not None and base.bindings.project.project_hash.digest == project_hash:
        return base.bindings.project.configuration_id
    return None


# ------------------------------------------------------------------------------------------------ an open plan


@dataclass(frozen=True)
class OpenPlan:
    """A verified plan directory (``open_plan``)."""

    directory: PlanDirectory
    catalog: Any = None
    mechanical: Any = None
    recovered_revision: int | None = None

    @property
    def path(self) -> Path:
        return self.directory.path

    @property
    def head(self) -> AssemblyPlanRevisionV1:
        return self.directory.revision()

    def revision(self, number: int | None = None) -> AssemblyPlanRevisionV1:
        return self.directory.revision(number)

    def history(self, op_id: str | None = None, limit: int | None = None) -> list[HistoryLineV1]:
        return self.directory.history(op_id, limit)

    def verify(self) -> list[str]:
        return self.directory.verify()

    def project(self, revision: AssemblyPlanRevisionV1 | None = None) -> ProjectDocumentV2:
        revision = revision or self.head
        return self.directory.project(revision.bindings.project.project_hash.digest)

    def sources(self, revision: AssemblyPlanRevisionV1, mechanical: Any = None) -> MechanicalSources:
        binding = self.directory.mechanical_binding(revision)
        sources = _require(resolve_mechanical(mechanical or self.mechanical or None, binding))
        if (external := revision.external_collision_sha256) is not None:
            return replace(sources, collision=load_collision(self.directory.collision_bytes(external), external, sources))
        if sources.collision is not None and not sources.embedded_collision:
            raise invalid_collision("unexpected external collision evidence")
        verify_collision_binding(revision, sources.collision)
        return sources

    def context(self, revision: AssemblyPlanRevisionV1 | None = None, *, mechanical: Any = None) -> PlanContext:
        """The check / output context of ``revision`` (default the head): its Project, optical catalog, mechanical
        documents, bound run record and design BOM."""

        revision = revision or self.head
        project = self.project(revision)
        optical = _load_catalog(self.catalog, project, revision.bindings.optical_catalog.catalog_version)
        bound = revision.bindings.optics_run
        record = None if bound is None else self.directory.run_record(bound.local_validation_hash.digest)
        return plan_context(project, optical, self.sources(revision, mechanical), local_validation=record, revision=revision)

    def check(self, revision: int | None = None, *, mechanical: Any = None, run: Any = None, tolerances: Any = None) -> CheckOutcome:
        """The check of a revision with this Engine and the documents supplied now (nothing written)."""

        run = refuse_configurations_run(run)
        target = self.revision(revision)
        context = self.context(target, mechanical=mechanical)
        carried = [f for f in target.findings if f.source.value == "DERIVE"]
        return check_content(target, context, derive_findings=carried, run=run, tolerances=tolerances)

    def edit(self, ops: Iterable[Any], *, op_id: str | None = None, expected_base: str | None = None,
             require_check: bool = False, mechanical: Any = None) -> PlanResult:
        """Apply ``ops`` as one new revision (module docstring)."""

        try:
            request = EditRequestV1.model_validate({"ops": [o if isinstance(o, dict) else o.model_dump(mode="json") for o in ops],
                                                    "op_id": op_id, "expected_base": expected_base, "require_check": require_check})
        except ValidationError as exc:
            raise op_validation_error(exc) from None
        return self._edit(request, mechanical)

    def _edit(self, request: EditRequestV1, mechanical: Any) -> PlanResult:
        from .ops import apply_ops, carried_findings

        digest = request.request_digest()
        with self.directory.locked():
            lines = self.directory.history()
            head = self.directory.revision()
            if request.op_id is not None:
                recorded = [line for line in lines if line.op_id == request.op_id]
                if recorded:
                    line = recorded[-1]
                    if line.request_digest == digest:
                        answered = self.directory.revision(line.result_revision)
                        result = PlanCallResultV1.model_validate({**line.result.model_dump(mode="json"), "replayed": True,
                                                                  "findings": [f.model_dump(mode="json") for f in answered.findings]})
                        return PlanResult(revision=answered, project=self.project(answered), result=result, plan_dir=self.path)
                    raise AssemblyPlanError(AssemblyPlanErrorCode.OP_ID_REUSED, f"op_id {request.op_id!r} was already used for "
                                            "other ops; use a new op_id", {"op_id": request.op_id})
            if request.expected_base is not None and request.expected_base != head.content_digest:
                raise AssemblyPlanError(AssemblyPlanErrorCode.BASE_CHANGED, "the plan changed since the edit was written; read it "
                                        "again", {"head": head.content_digest, "expected_base": request.expected_base,
                                                  "revision": head.revision})
            def context_for_revision(target: AssemblyPlanRevisionV1) -> PlanContext:
                return self.context(target, mechanical=mechanical)

            def revisions(number: int) -> tuple[AssemblyPlanRevisionV1, ProjectDocumentV2]:
                target = self.directory.revision(number)
                return target, self.project(target)

            # A leading revert needs only its target's catalogs. The head may be bound to a different release.
            context = None if request.ops[0].op == "revert_to" else context_for_revision(head)
            project = self.project(head) if context is None else context.project
            outcome = apply_ops(head, project, request.ops, context, revisions=revisions,
                                context_for_revision=context_for_revision)
            content = dict(outcome.content)
            content.update(revision=head.revision + 1, parent_digest=head.content_digest, origin=outcome.origin.value)
            edited = outcome.context
            carried = carried_findings(head, outcome)
            try:
                check = check_content(content_payload(content), edited, derive_findings=carried)
            except ValueError as exc:
                raise AssemblyPlanError(AssemblyPlanErrorCode.PLAN_OP_INVALID, f"the ops leave an invalid plan: {exc}"[:MAX_TEXT],
                                        {"op_index": len(request.ops) - 1, "op_code": "OP_MALFORMED"}) from None
            if request.require_check:
                blocking = blocking_new_findings(head.findings, check.findings)
                if blocking:
                    raise AssemblyPlanError(AssemblyPlanErrorCode.PLAN_CHECK_REFUSED,
                                            "the edit adds ERROR or UNKNOWN findings (require_check); nothing was written",
                                            {"findings": [f.model_dump(mode="json") for f in blocking]})
            revision = check.revision(content)
            call_id = request.op_id or _generated_op_id(lines, digest, head.content_digest)
            result = _call_result(self.path, revision, op_id=call_id, base=head, ops=outcome.results,
                                  project_changed=outcome.project_changed, run_freshness=check.freshness if outcome.project_changed else None)
            line = _line(lines, outcome.origin, call_id, digest, head, revision, result)
            if revision.derive_options.translation_stage:
                line = line.model_copy(update={"stage_plan_ops": request.ops})
            self.directory.commit(revision, outcome.project, line, user_documents=user_document_bytes(edited.mechanical))
        return PlanResult(revision=revision, project=outcome.project, result=result, plan_dir=self.path, check=check)

    def bind_run(self, run: Any, *, op_id: str | None = None, mechanical: Any = None) -> PlanResult:
        """A REBIND revision binding the optics run ``run`` (a run directory, record file or record) to the head."""

        record = read_run_record(run)
        assert record is not None
        with self.directory.locked():
            lines = self.directory.history()
            head = self.directory.revision()
            context = self.context(head, mechanical=mechanical)
            payload = head.content()
            payload["bindings"] = {**payload["bindings"], "optics_run": run_binding(record, run, context)}
            payload.update(revision=head.revision + 1, parent_digest=head.content_digest, origin=PlanOriginV1.REBIND.value)
            from dataclasses import replace

            context = replace(context, local_validation=record)
            carried = [f for f in head.findings if f.source.value == "DERIVE"]
            check = check_content(payload, context, derive_findings=carried)
            revision = check.revision(payload)
            digest = osc1_digest({"bind_run": record.record_hash()})
            call_id = op_id or _generated_op_id(lines, digest, head.content_digest)
            result = _call_result(self.path, revision, op_id=call_id, base=head, ops=[], project_changed=False,
                                  run_freshness=check.freshness)
            line = _line(lines, PlanOriginV1.REBIND, call_id, digest, head, revision, result)
            self.directory.commit(revision, context.project, line, run_record=record)
        return PlanResult(revision=revision, project=context.project, result=result, plan_dir=self.path, check=check)


def open_plan(plan_dir: str | Path, *, catalog: Any = None, mechanical: Any = None, verify: bool = True,
              on_recovery: Callable[[int], None] | None = None) -> OpenPlan:
    """A verified plan directory. If only the head copy is missing or stale, the opener restores it under the
    write lock and reports its number in ``recovered_revision`` and to the optional ``on_recovery`` callback.
    Other inconsistencies give ``PLAN_DIR_INCONSISTENT``.
    Use ``open_plan(path, verify=False).verify()`` to inspect without repairing. ``catalog`` /
    ``mechanical``: the optical catalog and mechanical documents its calls use when they name none (default: the
    releases the plan binds, from the local store and the plan's own copies)."""

    directory = PlanDirectory.at(plan_dir)
    if not directory.is_plan():
        raise AssemblyPlanError(AssemblyPlanErrorCode.PLAN_DIR_INCONSISTENT, f"{plan_dir} is not a plan directory (no history.jsonl)",
                                {"plan_dir": str(plan_dir)}, ["history.jsonl: missing"])
    recovered = directory.require_consistent() if verify else None
    if recovered is not None and on_recovery is not None:
        on_recovery(recovered)
    plan = OpenPlan(directory=directory, catalog=catalog, mechanical=mechanical, recovered_revision=recovered)
    if verify and plan.head.derive_options.translation_stage:
        from .stage_binding import verify_stage_history

        try:
            verify_stage_history(plan)
        except ValueError as exc:
            raise AssemblyPlanError(AssemblyPlanErrorCode.PLAN_DIR_INCONSISTENT, f"stage replay failed: {exc}") from None
    return plan


def op_validation_error(exc: ValidationError) -> AssemblyPlanError:
    errors = exc.errors()
    first = errors[0] if errors else {}
    loc = list(first.get("loc", ()))
    index = loc[1] if len(loc) > 1 and loc[0] == "ops" and isinstance(loc[1], int) else -1
    return AssemblyPlanError(AssemblyPlanErrorCode.PLAN_OP_INVALID, f"the edit is not valid: {first.get('msg', exc)}"[:MAX_TEXT],
                             {"op_index": index, "op_code": "OP_MALFORMED",
                              "location": ".".join(str(p) for p in loc)})


def apply_plan_ops(revision: AssemblyPlanRevisionV1, project: ProjectDocumentV2, ops: Iterable[Any], *, context: PlanContext,
                   require_check: bool = False) -> tuple[AssemblyPlanRevisionV1, ProjectDocumentV2, list[OpResultV1], CheckOutcome]:
    """The pure form of an edit (the JSON API's): the next revision of ``revision``, its Project, the op results and the
    check. Nothing is written; ``revert_to`` is not available without the plan directory."""

    from .ops import apply_ops, carried_findings

    try:
        request = EditRequestV1.model_validate({"ops": [o if isinstance(o, dict) else o.model_dump(mode="json") for o in ops],
                                                "require_check": require_check})
    except ValidationError as exc:
        raise op_validation_error(exc) from None
    outcome = apply_ops(revision, project, request.ops, context)
    content = dict(outcome.content)
    content.update(revision=revision.revision + 1, parent_digest=revision.content_digest, origin=outcome.origin.value)
    carried = carried_findings(revision, outcome)
    check = check_content(content_payload(content), outcome.context, derive_findings=carried)
    if require_check:
        blocking = blocking_new_findings(revision.findings, check.findings)
        if blocking:
            raise AssemblyPlanError(AssemblyPlanErrorCode.PLAN_CHECK_REFUSED, "the edit adds ERROR or UNKNOWN findings (require_check)",
                                    {"findings": [f.model_dump(mode="json") for f in blocking]})
    return check.revision(content), outcome.project, outcome.results, check


def open_plan_view(plan_dir: str | Path, *, revision: int | None = None, mechanical: Any = (),
                   on_recovery: Callable[[int], None] | None = None, catalog: Any = None
                   ) -> tuple[AssemblyPlanRevisionV1, PlanContext, tuple[Any, ...]]:
    """``(revision, context, findings)`` of a plan directory for the viewer (``os-optics view PLAN_DIR``): the revision
    (default the head), its projection context and its findings recomputed with this Engine. ``catalog``: the optical
    catalog the plan was derived with, as ``open_plan`` takes it (default: the release the Project pins, from the local
    store)."""

    plan = open_plan(plan_dir, catalog=catalog, mechanical=mechanical, on_recovery=on_recovery)
    target = plan.revision(revision)
    context = plan.context(target, mechanical=mechanical or None)
    carried = [f for f in target.findings if f.source.value == "DERIVE"]
    check = check_content(target, context, derive_findings=carried)
    return check.revision(target), context.for_revision(target), check.findings


def _target(plan_or_dir: Any, revision: int | None,
            on_recovery: Callable[[int], None] | None, mechanical: Any = None) -> tuple[OpenPlan, AssemblyPlanRevisionV1]:
    plan = plan_or_dir if isinstance(plan_or_dir, OpenPlan) else open_plan(plan_or_dir, mechanical=mechanical, on_recovery=on_recovery)
    return plan, plan.revision(revision)


def check_plan(plan_or_dir: Any, *, revision: int | None = None, mechanical: Any = None, run: Any = None,
               tolerances: Any = None, on_recovery: Callable[[int], None] | None = None) -> CheckOutcome:
    """Check a revision (default the head) without changing history. Opening a path may restore the head copy
    and report its revision to ``on_recovery``."""

    plan, target = _target(plan_or_dir, revision, on_recovery, mechanical)
    return plan.check(target.revision, mechanical=mechanical, run=run, tolerances=tolerances)


def plan_preview(plan_or_dir: Any, *, revision: int | None = None, out: str | Path | None = None, as_directory: bool = False,
                 mechanical: Any = None, on_recovery: Callable[[int], None] | None = None) -> Any:
    """The LOCAL_PLAN Assembly Preview Package of a revision (``PLAN_USER_HARDWARE_NOT_PROJECTABLE`` for a plan holding the
    user's own hardware); with ``out`` also written there (the archive, or the package files with ``as_directory``)."""

    from ..output_files import replace_files
    from .projection import project_plan_package

    plan, target = _target(plan_or_dir, revision, on_recovery, mechanical)
    package = project_plan_package(target, plan.context(target, mechanical=mechanical))
    if out is not None:
        if as_directory:
            replace_files(out, dict(package.files))
        else:
            replace_files(Path(out).parent, {Path(out).name: package.archive_bytes()})
    return package


def plan_drawing(plan_or_dir: Any, out_dir: str | Path | None = None, *, locale: str = "en", diagnostic: bool = False,
                 revision: int | None = None, mechanical: Any = None, on_recovery: Callable[[int], None] | None = None) -> Any:
    """The assembly drawing of a revision (``drawing.plan_drawing``), judged by the findings this Engine computes now.
    Refusals (``AssemblyPlanError``): ``PLAN_HAS_FINDINGS``, ``PLAN_USER_HARDWARE_NOT_PROJECTABLE``,
    ``DRAWING_NOTHING_TO_DIMENSION`` (see the ``drawing`` module docstring)."""

    from .drawing import plan_drawing as draw

    plan, target = _target(plan_or_dir, revision, on_recovery, mechanical)
    context = plan.context(target, mechanical=mechanical)
    carried = [f for f in target.findings if f.source.value == "DERIVE"]
    check = check_content(target, context, derive_findings=carried)
    return draw(target, out_dir, context=context, locale=locale, diagnostic=diagnostic, findings=check.findings,
                validation=check.validation)


def design_bom(plan_or_dir: Any, *, revision: int | None = None,
               on_recovery: Callable[[int], None] | None = None) -> dict[str, Any]:
    """The design BOM of a revision (``bom.design_bom``)."""

    from .bom import design_bom as build

    if isinstance(plan_or_dir, AssemblyPlanRevisionV1):
        return build(plan_or_dir)
    return build(_target(plan_or_dir, revision, on_recovery)[1])


def purchase_bom(plan_or_dir: Any, *, revision: int | None = None, schema_version: str = "2",
                 on_recovery: Callable[[int], None] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(body, report)``: the purchase BOM of a revision (``bom.purchase_bom``)."""

    from .bom import purchase_bom as build

    if isinstance(plan_or_dir, AssemblyPlanRevisionV1):
        return build(plan_or_dir, schema_version=schema_version)
    return build(_target(plan_or_dir, revision, on_recovery)[1], schema_version=schema_version)


#: Characters of a refusal text kept.
MAX_TEXT = 400

__all__ = ["OpenPlan", "PlanResult", "apply_plan_ops", "check_plan", "default_options", "derive_plan", "design_bom", "open_plan",
           "open_plan_view", "plan_drawing", "plan_preview", "purchase_bom", "read_run_record", "refuse_configurations_run",
           "resolve_mechanical"]
