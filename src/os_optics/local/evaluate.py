"""Selective evaluation of a Project: ``EvaluationSession``, ``Evaluation`` and ``evaluate_project``.

An evaluation computes what its caller asks for -- capability ids and the presets ``complete`` and ``readings``
(``os_optics.evaluation.capability_table()``) -- with what those require, and nothing else::

    from os_optics.local import EvaluationSession, example_project

    session = EvaluationSession()
    ev = session.evaluate(example_project(), outputs=("readings",))
    ev.scope                # what the caller asked for: requested, executed, added (with what required each), not executed
    ev.describe_scope()     # the same as plain JSON, with the declared targets not selected
    ev.result               # the Engine ValidationResult; ev.result.evaluation is the Engine-level scope (below)
    ev.results().monitor("focal_plane")       # the scientific results, read from memory
    ev.results().power_budget()               # ResultsError NOT_COMPUTED: request power_ledger
    full = ev.extend(outputs=("plane_bounds",))   # runs what the readings did not compute, reusing the Engine products
    run = ev.run()          # the complete run (LocalOpticalRun): record and 3D view; ev.write_run(directory)
    session.statistics()    # what the session prepared, compiled, executed and reused

``readings`` computes the plane readings: each beam's arrival at each observation plane with its traced power, and the
model-scope findings that say whether a number applies; it leaves out the probe traces of light the beam trace does
not follow, the power ledger, the plane bounds, the surface exposures, the beam pairs, the requirements (no declared
target is assessed), the optical-solid check, the record and the view. ``complete`` is the run of
``run_optical_project``: ``run_optical_project(project)`` is
``EvaluationSession().evaluate(project, outputs=("complete",)).run()``. In a Project evaluation the plane readings and
the requirements always come with the model-scope findings (``model_scope``, which reads the ray paths): excluding
either is refused while they run.

``ev.result.evaluation`` is the scope of the Engine evaluation the local one asked for: its ``requested`` and
``executed`` list the Engine capabilities of the plan by id, with no preset and no local capability. What the caller
asked for, with the local capabilities and what was added, is ``ev.scope`` / ``ev.describe_scope()`` (and the
``evaluation`` of a JSON reply).

A session keeps, for the evaluations made through it: the catalogs it loaded, the compiled elements of the Projects it
lowered (a ``CompiledElementCache``: up to ``compiled_cache_size`` of them, automatic by default, least recently used
first out), the Engine build id and one ``EvaluationState`` holding the products of the Engine's capabilities. A
compiled element is kept by what it compiles from, never its pose: a catalog product by product, catalog release and
model kind; a declared element, and each member of a ``COMPOUND`` unit apart, by its own model and the materials,
coatings and member models that model names, never by the rest of the Project. A candidate that differs physically (a
pose, a source, a plane, a budget, a prescription, a material) selects its own set of Engine products. A moved element, a
changed source, plane or budget reuse the catalog and the compiled elements; a changed prescription, material or coating
compiles again only the elements and members that use it (a unit holding a changed member is assembled again from its
members), and a candidate seen before -- the base point of a finite-difference step -- reuses its elements while they
are held. A changed target threshold reuses every product. Declaring or removing a requirement that reads the bound
of the light the trace does not follow (a power rating, or a target such as ``power_W``: ``metrics.UNTRACED_BOUND_METRICS``)
can change the probes' budget of a Project whose compute budget is above the probe allowance (``untraced.probe_budget``),
and then the probe traces, the plane bounds and the exposures run again; at or below the allowance, and for a changed
threshold, they are reused. ``session.paraxial_analysis`` lowers with the same catalogs
and compiled elements and leaves the Engine's products in place. One evaluation (or analysis) at a time per session.

A Local Validation record is made only of an evaluation that ran every capability the request enables, the
optical-solid check and the model scope, for every declared target (what ``record`` requires; the view is not part of
it), and only of optical bodies that are valid solids: an ERROR finding of the optical-solid check refuses an evaluation
that makes the record (``LocalRunError`` carrying the report). An evaluation that asks for ``solid_check`` without the
record is not refused for one: ``ev.optical_solids`` is the report (``valid`` false, each finding with its ``zone`` and
measured value, the thickness of every gap) beside the readings. A run directory or a submission is made of the complete run (record and view): ``run()`` /
``write_run(directory)`` first compute whatever is missing, every declared target included. An evaluation made with
``exclude=`` is not completed that way: the plan runs nothing that is excluded, so ``run()`` / ``write_run(directory)``
refuse it (``EvaluationPlanError`` ``EXCLUDED_CAPABILITY_REQUIRED``) before anything runs; evaluate the Project again
without the exclusion, or call ``run_optical_project``. ``record`` requested with an exclusion it needs is refused the
same way, and so is ``record`` with a selection of targets that leaves a declared target out
(``TARGET_SELECTION_INCOMPLETE``). An evaluation writes nothing: the run directory (``run_files``) is written by
``write_run`` alone.

An identical candidate -- an equal Project document (the same JSON text) or the same ``ProjectDocumentV2`` -- is not
parsed again, and reads the ray paths and model-scope findings of the evaluation before it again (listed in
``Evaluation.reused``, not executed or counted again) when nothing they are made from changed: the same trace recorder
unchanged since, the same Engine input hash, the same compiled element objects (those the session's
``CompiledElementCache`` hands back; with ``compiled_cache_size=0`` every lowering compiles new ones, and they are made
again) and an equal result. They are shared, read-only objects. ``ParametricSession`` (``local/parametric.py``) evaluates candidates that differ in a few numbers.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from weakref import WeakKeyDictionary

from .._vendor.shared_contracts.optical_design import (
    LocalRuntimeKindV1,
    ProjectDocumentV2,
    nominal_retained_dof_states,
    validated_project_ref,
)
from .._vendor.shared_contracts.optical_design.dof import dof_sort_index
from .._vendor.shared_contracts.optical_view import OpticalSimulationSceneV1, OpticalViewSettingsV1
from ..contracts.request import ValidationRequest
from ..contracts.results import ValidationResult
from ..evaluation.capabilities import (
    ANALYSIS,
    BEAM_TRACE,
    CAPABILITY_BY_ID,
    COMPLETE,
    ENGINE,
    EXPORT,
    EXPORT_BY_ID,
    LOCAL,
    LOCAL_PRESET_MEMBERS,
    MODEL_SCOPE,
    PLANE_BOUNDS,
    PLANE_READINGS,
    PRESETS,
    PRIMARY_VIEW,
    RAY_PATHS,
    READINGS,
    RECORD,
    RUN_FILES,
    SECONDARY_RAYS,
    SOLID_CHECK,
    VIEW,
    analyses,
    capability,
    exports,
    level_capabilities,
    not_computed_produces,
)
from ..evaluation.plan import EXCLUDED_CAPABILITY_REQUIRED, EvaluationPlan, EvaluationPlanError, plan_evaluation
from ..evaluation.reference_costs import describe
from ..evaluation.state import EvaluationState
from ..manifest import engine_build_id
from ..monitor_providers import EVALUATE, RUN, providing
from ..optics.rays.sample_history import SampleHistory
from ..run_control import RunStopped, active_monitor, begin_attempt, end_attempt, monitored
from ..validation.ray_paths import RAY_DATA_FULL, RAY_DATA_LEVELS, RayPathTrace, ray_path_recorder, ray_paths_document
from .artifacts import recorded_status
from .catalog import load_project
from .compiled_cache import CompiledElementCache
from .readings import parse_readings, read_quantities
from .patterns import project_directory
from . import run as stages  # (the capabilities of a local run, one function each)
from .run import LocalOpticalRun, completed_write, element_models, outcome_lead, requirements_coverage, stop_run
from .record import scientific_projection, validation_status_of
from .sample_emission import check_excitation
from .validity import ModelScopeIssue


def _ids(value: Iterable[str] | str | None) -> tuple[str, ...]:
    if value is None:
        return ()
    return (value,) if isinstance(value, str) else tuple(value)


def _members(names: tuple[str, ...]) -> set[str]:
    """The capabilities ``names`` stand for at the local level, presets expanded (``complete``: every capability)."""

    out: set[str] = set()
    for name in names:
        if name == COMPLETE:
            out.update(row.id for row in level_capabilities(LOCAL) if row.id != PRIMARY_VIEW)
        elif name in PRESETS:
            out.update(LOCAL_PRESET_MEMBERS[name])
            out.add(PLANE_READINGS)
        else:
            out.add(name)
    return out


def _configured(project: Any, configuration_id: str | None) -> Any:
    """``project`` itself, or the Project of its configuration ``configuration_id`` (``configurations.configured_project``)."""

    if configuration_id is None:
        return project
    from .configurations import configured_project  # (configurations.py imports this module)

    return configured_project(project, configuration_id)


def _same_physics(a: ValidationRequest | None, b: ValidationRequest) -> bool:
    """Whether two requests trace the same: everything but their targets equal (a target threshold traces nothing)."""

    if a is None or a.configuration != b.configuration:
        return False
    return a.project.model_copy(update={"targets": ()}) == b.project.model_copy(update={"targets": ()})


class EvaluationSession:
    """Evaluations of Projects that reuse what they share (module docstring).

    ``catalog``: the public catalog every evaluation uses (default: the release each Project pins when this runtime holds
    it, else the active one -- resolved at each evaluation, so a release installed or made active since is used, and
    loaded once while held). A catalog file (a path) is read on each evaluation and known by its content: the
    file edited on disk is loaded, and its elements compiled, anew at the next evaluation; an unchanged file is reused.
    Another catalog is read on each evaluation by the identity of the object: assigning another catalog to
    ``session.catalog`` takes effect at the next evaluation (its elements are compiled anew), while a catalog document
    edited in place after its first use is not read again -- pass a new object. ``model_kind``: the simulation
    model of catalog products that publish several. New Local Validation records use ``PYTHON_LOCAL``. An explicit
    ``runtime_kind`` must match it. ``pattern_files`` (``{file name: bytes}``) and ``pattern_dir``: where the
    ``FILE`` modulator patterns of the Projects it evaluates are read from (``local/patterns.py``); without ``pattern_dir``,
    the directory of a Project given as a file path. ``compiled_cache_size``: how many compiled elements (components and
    compound members) the session keeps between lowerings, least recently used first out (``CompiledElementCache``):
    ``None``, automatic -- twice the most one lowering used, at least 32; ``0`` keeps none, so every lowering compiles every
    element (``ValueError`` for a negative or non-integer size). ``identity_cache_size``: number of physical identities
    to retain, including the active one (at least one). ``catalog_cache_size``: number of catalogs to retain (zero
    disables catalog caching). Both default to two and evict the least recently used entry.

    ``sample_history`` optionally records the histories of extended-emitter samples whenever an evaluation actually
    traces secondary rays. A fixed policy belongs to this session. It adds no capabilities to the plan. Its records
    are available from ``Evaluation.sample_history`` and never added to the validation result or run files.
    """

    def __init__(self, catalog: Any = None, model_kind: str | None = None, runtime_kind: LocalRuntimeKindV1 | str | None = None,
                 *, pattern_files: Mapping[str, bytes] | None = None, pattern_dir: Path | str | None = None,
                 compiled_cache_size: int | None = None, identity_cache_size: int = 2, catalog_cache_size: int = 2,
                 sample_history: SampleHistory | None = None) -> None:
        self._compiled = CompiledElementCache(compiled_cache_size)  # (first: a bad size is refused before anything else)
        if sample_history is not None and not isinstance(sample_history, SampleHistory):
            raise TypeError("sample_history must be a SampleHistory policy or None")
        self._sample_history = sample_history
        self.catalog = catalog
        self.model_kind = model_kind
        self.runtime_kind = runtime_kind
        self.pattern_files = pattern_files
        self.pattern_dir = pattern_dir
        self._origin_dir: Path | None = None
        self.state = EvaluationState(identity_cache_size=identity_cache_size)
        self._catalogs = stages.CatalogCache(catalog_cache_size)
        self._recorder: Any = None
        self._recorded_requests: WeakKeyDictionary[Any, ValidationRequest] = WeakKeyDictionary()
        self._counts: dict[str, int] = {"evaluations": 0, "prepared": 0}
        self._local_executions: dict[str, int] = {}
        # (#203: what an identical candidate reads again instead of making it: the latest Project document parsed, the
        # ray paths and model-scope findings of the latest evaluation, and the hash of the latest Project identified)
        self._parsed: _Parsed | None = None
        self._pupil: _PupilLowering | None = None
        self._checked: Any = None  # latest pending check for run_project
        self._derived: _Derived | None = None
        self._hashed: tuple[ProjectDocumentV2, str] | None = None
        self._counts["reposed"] = 0

    # ------------------------------------------------------------------------------------------------------ public
    def evaluate(self, project: Any, outputs: Iterable[str] | str = (READINGS,), exclude: Iterable[str] | str = (),
                 targets: Iterable[str] | None = None, monitor: Any = None, *,
                 view_settings: OpticalViewSettingsV1 | None = None, configuration_id: str | None = None,
                 readings: Any = None) -> Evaluation:
        """Evaluate ``project`` (a ``ProjectDocumentV2``, its JSON document or text, or a file path) for ``outputs``:
        capability ids and presets (``readings``, the default: the plane readings with their model-scope findings;
        ``complete``: everything a run computes). The plan adds what they require; ``exclude`` names capabilities that
        must not run (refused, ``EvaluationPlanError``, when something requested requires one); ``targets`` the declared
        targets to evaluate (naming targets requests ``requirements``). ``view_settings``: what the view draws, when
        ``view`` is computed. ``monitor``: progress, cancellation and limits as for ``run_optical_project``; a stop raises
        ``RunStopped`` and leaves the session holding what finished before it, so the next evaluation continues.
        ``configuration_id``: the configuration to evaluate, of a Project that declares configurations (its
        ``configured(id)``: ``configurations.configured_project``; ``CONFIGURATION_UNKNOWN`` for an id it does not
        declare); the evaluation records it (``Evaluation.configuration_id``, ``identity``) and equals the evaluation of
        the configured Project given as a Project of its own. ``readings``: quantities to read without a requirement
        (``contracts/readings.py``: ``[{reading_id, metric, observation_id, source_id, wavelength_nm, parameters, ...}]``,
        ``local/readings.py``): the plan adds what each one's metric reads (``needed_by`` ``reading:<id>``), and
        ``Evaluation.readings`` answers each one with a ``Quantity`` or its own refusal; malformed readings are refused whole
        (``READINGS_INVALID``).

        Raises ``LocalRunError`` for a Project that cannot be simulated as given and ``EvaluationPlanError`` for a
        selection that cannot be planned."""

        # (a configured Project is a document: keep its file's directory)
        return self._monitored(monitor, project_directory(project), lambda facts: self.evaluation(
            _configured(project, configuration_id), outputs, exclude, targets, view_settings=view_settings, facts=facts,
            configuration_id=configuration_id, readings=readings))

    def statistics(self) -> dict[str, Any]:
        """What the session did: ``evaluations``; ``prepared`` (Projects lowered); ``compiled_elements`` /
        ``reused_elements`` (component elements compiled, and taken from the session instead); ``compiled_members`` /
        ``reused_members`` (the same for the members of the compound units it compiled: a unit taken from the session
        takes its members with it); ``evicted_elements`` (compiled elements and members dropped for the bound);
        ``held_elements`` (held now) and ``compiled_cache_size`` (the bound now); ``inspected_bodies`` / ``reused_bodies`` /
        ``evicted_bodies`` / ``held_bodies`` (the optical bodies of the solid checks, kept in the same bound:
        ``CompiledElementCache``); ``reposed`` (candidates of a ``ParametricSession`` lowered by moving poses of a lowering
        it made before: nothing lowered, compiled or taken); ``catalogs`` (loaded); ``executions``
        per capability (Engine and local; a capability whose product was reused did not execute); ``invalidations`` of
        the Engine's products by reason; ``retained``: the Engine capabilities whose products the session holds."""

        executions = {**self.state.executions, **self._local_executions}
        return {**self._counts, **self._compiled.counts(), "catalogs": len(self._catalogs),
                "catalog_cache_size": self._catalogs.size, "evicted_catalogs": self._catalogs.evicted,
                "identity_cache_size": self.state.identity_cache_size, "held_identities": self.state.held_identities,
                "evicted_identities": self.state.evicted_identities,
                "executions": {c: executions[c] for c in (*CAPABILITY_BY_ID, *EXPORT_BY_ID) if c in executions},
                "invalidations": dict(sorted(self.state.invalidations.items())), "retained": list(self.state.retained),
                "engine_build_id": self.state.build_id}

    def cache_evictions(self) -> dict[str, int]:
        """Cumulative capacity evictions from the product and catalog caches."""
        return {"identity": self.state.evicted_identities, "catalog": self._catalogs.evicted}

    @property
    def build_id(self) -> str:
        """The Engine build id of this session's evaluations (its Engine state's ``build_id``), identified once."""

        if self.state.build_id is None:
            self.state.build_id = engine_build_id()
        return self.state.build_id

    def lowering(self, project: Any, *, check_solids: bool = True) -> Any:
        """``project`` lowered to its Engine request with the catalogs and compiled elements this session keeps
        (``lower_project``, optical solids checked; ``check_solids=False`` reports them without refusing), outside any
        phase: a lowering made before the evaluations that use it (``evaluation(..., lowered=...)``) -- every configuration
        of a Project is lowered before any is traced (``local/configurations.py``)."""

        lowered = stages.lowered_project(load_project(project), self.catalog, model_kind=self.model_kind, check_solids=check_solids,
                                         catalogs=self._catalogs, compiled=self._compiled, engine_state=self.state,
                                         **self._pattern_sources(project))
        self._count_lowering()
        return lowered

    def paraxial_analysis(self, project: Any, request: Mapping[str, Any]) -> dict[str, Any]:
        """``os_optics.local.paraxial_analysis(project, request)`` with this session's catalog, catalogs, model kind and
        compiled elements: the reply equals the function's with the same catalog and model kind, and the analysis of the
        Project the session evaluated last compiles none of its elements again. It is counted as a lowering
        (``statistics``: ``prepared``, ``compiled_elements`` / ``reused_elements``) and adds the elements it compiles to the
        session's compiled elements (those of the configured Project for a request that names ``configuration_id``), as an
        evaluation does; the Engine's products are not touched. Raises as ``paraxial_analysis`` does."""

        from .paraxial import _analysed

        document = load_project(project)
        catalog = stages.project_catalog(document, self.catalog, self._catalogs)  # (the object the session's elements compile from)
        reply, _lowered = _analysed(document, request, catalog=catalog, model_kind=self.model_kind, compiled=self._compiled)
        self._count_lowering()
        return reply

    # ------------------------------------------------------------------------------------------------------ internals
    def _monitored(self, monitor: Any, origin_dir: Path | None, call: Callable[[dict[str, Any]], Evaluation]) -> Evaluation:
        """``call(facts)`` under ``monitor`` (default: the active one), with ``origin_dir`` the directory ``FILE`` patterns
        are read from when the session names none: a stop raises ``RunStopped`` with its record (``stop_run``: the
        Project and the Engine input hash ``facts`` holds by then), as ``evaluate`` states. Without a monitor (given or
        active), a host's monitor provider observes the evaluation (``os_optics.monitor_providers``)."""

        with providing(EVALUATE, origin_dir if origin_dir is not None else self.pattern_dir, monitor) as feed:
            return feed.outcome(self._monitored_call(monitor, origin_dir, call))

    def _monitored_call(self, monitor: Any, origin_dir: Path | None, call: Callable[[dict[str, Any]], Evaluation]) -> Evaluation:
        monitor = monitor if monitor is not None else active_monitor()
        facts: dict[str, Any] = {}
        try:
            with monitored(monitor):
                self._origin_dir = origin_dir
                return call(facts)
        except RunStopped as stopped:
            raise stop_run(stopped, facts.get("document"), monitor, engine_input_hash=facts.get("engine_input_hash")) from None
        except KeyboardInterrupt:
            if monitor is None or not hasattr(monitor, "stopped_by_interrupt"):
                raise
            raise stop_run(monitor.stopped_by_interrupt(), facts.get("document"), monitor,
                           engine_input_hash=facts.get("engine_input_hash")) from None
        finally:
            self._origin_dir = None

    def _document(self, project: Any) -> ProjectDocumentV2:
        """``load_project(project)``; a JSON document (a ``dict`` of plain JSON values) equal to the one parsed last is not
        parsed again: the session answers with the ``ProjectDocumentV2`` it parsed from it. Equal means the same JSON text
        (``1`` and ``1.0``, ``0.0`` and ``-0.0`` differ) of values of exactly the JSON types; a document mutated in place
        since gives another text and is parsed again. A model passes through; a path, text or bytes is read each time."""

        if type(project) is not dict:
            return load_project(project)
        try:
            text = json.dumps(project, allow_nan=True)  # (refuses a cycle, and a value of no JSON type)
        except (TypeError, ValueError, RecursionError):
            return load_project(project)
        if not _plain_json(project):  # (a subclass of a JSON type writes the same text: parsed each time)
            return load_project(project)
        held = self._parsed
        if held is not None and held.text == text:
            return held.document
        document = load_project(project)  # (a refusal raises and is not kept)
        self._parsed = _Parsed(text, document)
        return document

    def _pupil_lowering(self, project: Any, document: ProjectDocumentV2) -> Any:
        """Reuse one checked lowering for multiple batches of geometric pupil rays.

        Compare the configured document's full JSON, including poses and the source prescription.
        Resolve the catalog again even on a hit. A file pattern needs validation on every read,
        and explicit cache bounds must apply to every element held between calls.
        """
        catalog = stages.project_catalog(document, self.catalog, self._catalogs)
        text = document.model_dump_json()
        held = self._pupil
        if (held is not None and held.text == text and held.model_kind == self.model_kind
                and held.catalog is catalog):
            return held.lowered
        self._pupil = None
        lowered = stages.lowered_project(document, catalog, model_kind=self.model_kind, compiled=self._compiled,
                                         engine_state=self.state, **self._pattern_sources(project))
        self._count_lowering()
        if not lowered.patterns and self._compiled.max_entries is None:
            self._pupil = _PupilLowering(text, catalog, self.model_kind, lowered)
        return lowered

    def _project_hash(self, document: ProjectDocumentV2) -> str:
        """``document.content_hash()``, computed once for the latest Project identified (a model is immutable)."""

        held = self._hashed
        if held is None or held[0] is not document:
            held = self._hashed = (document, document.content_hash())
        return held[1]

    def _held_derived(self, lowered: Any, result: ValidationResult, recorder: Any) -> _Derived | None:
        """The ray paths and model-scope findings the session read last, when they are those of this evaluation: the same
        recorder unchanged since (``epoch``), the same Engine input (hash), the same compiled element objects (their
        validity envelopes are no part of the request) and an equal result -- everything ``recorded_ray_paths`` and
        ``model_scope_issues`` read. ``None`` otherwise."""

        held = self._derived
        if (held is None or recorder is None or held.recorder is not recorder or held.epoch != recorder.epoch
                or held.engine_input_hash != lowered.engine_input_hash or len(held.elements) != len(lowered.elements)
                or any(a is not b for a, b in zip(held.elements, lowered.elements))):
            return None
        try:
            same = held.result == result
        except (TypeError, ValueError):  # (a value no equality decides: made again)
            same = False
        return held if same else None

    def _count_reposed(self) -> None:
        self._counts["reposed"] += 1

    def _count_lowering(self) -> None:
        """Count one lowering (the elements it compiled and reused are counted by the session's ``CompiledElementCache``)."""

        self._counts["prepared"] += 1

    def _pattern_sources(self, project: Any) -> dict[str, Any]:
        """Where the ``FILE`` modulator patterns of ``project`` are read from: the session's files, and its pattern directory
        or else the directory of a Project given as a file path."""

        directory = self.pattern_dir if self.pattern_dir is not None else (project_directory(project) or self._origin_dir)
        return {"pattern_files": self.pattern_files, "pattern_dir": directory}

    def _count(self, capability: str) -> None:
        self._local_executions[capability] = self._local_executions.get(capability, 0) + 1

    def _recorder_for(self, request: ValidationRequest) -> Any:
        """Reuse an observer only for the trace it recorded. The state owns each observer's lifetime."""
        for recorder in self.state.recorders():
            if _same_physics(self._recorded_requests.get(recorder), request):
                self._recorder = recorder
                return recorder
        self._recorder = ray_path_recorder(sample_history=self._sample_history)
        self._recorded_requests[self._recorder] = request
        return self._recorder

    def evaluation(self, project: Any, outputs: Iterable[str] | str = (READINGS,), exclude: Iterable[str] | str = (),
                   targets: Iterable[str] | None = None, *, view_settings: OpticalViewSettingsV1 | None = None,
                   ray_data: str = RAY_DATA_FULL, writes: bool = False, facts: dict[str, Any] | None = None,
                   prepared: Evaluation | None = None, lowered: Any = None, configuration_id: str | None = None,
                   readings: Any = None) -> Evaluation:
        """``evaluate`` inside the caller's monitor context, without converting a stop (``run_optical_project`` keeps its
        own stop handling). ``prepared``: an evaluation of the same Project whose lowering is reused (``extend``);
        ``lowered``: the Project's lowering by ``lowering`` (with its optical solids checked), used instead of lowering it
        again. ``configuration_id``: the configuration ``project`` is (already configured: ``configured(id)``), which the
        evaluation records; ``None``: a Project of its own. ``readings``: as for ``evaluate`` (``prepared``: default its
        readings)."""

        facts = {} if facts is None else facts
        ran: list[str] = []  # (the local capabilities this call runs)

        def did(capability: str) -> None:
            ran.append(capability)
            self._count(capability)

        names, excluded_names = _ids(outputs), _ids(exclude)
        target_ids = None if targets is None else _ids(targets)
        if readings is None and prepared is not None:
            asked = prepared.reading_requests
        else:
            asked = None if readings is None else parse_readings(readings)  # (malformed: refused before anything runs)
        reading_metrics = None if asked is None else [(r.reading_id, r.metric) for r in asked]
        # (whether the optical solids are checked is known from the names alone: it decides how the Project is lowered.
        # An ERROR finding refuses the Project only when the record is made -- the record is made of valid bodies;
        # any other evaluation that asks for the check carries its report, findings included, beside what it computed)
        named = plan_evaluation(names, level=LOCAL, what="outputs")
        solids = SOLID_CHECK in named.executed and SOLID_CHECK not in _members(excluded_names)
        records = RECORD in named.executed
        plan: EvaluationPlan | None = None
        if prepared is not None:
            document, catalog, lowered = prepared.project, prepared.catalog, prepared.lowered
            facts["document"] = document
            # (its request is known: a selection that cannot be planned is refused before anything runs or is counted)
            plan = plan_evaluation(names, exclude=excluded_names, targets=target_ids, request=lowered.request, level=LOCAL,
                                   what="outputs", readings=reading_metrics)
            if solids and lowered.solids is None:
                lowered = stages.checked_solids(document, lowered, refuse=records, compiled=self._compiled)
                did(SOLID_CHECK)
        else:
            document = self._document(project)
            facts["document"] = document  # (a run stopped from here on states this Project's observations and targets)
            if lowered is not None:
                catalog, lowered = stages.prepare_project(document, self.catalog, model_kind=self.model_kind, solids=solids,
                                                          catalogs=self._catalogs, compiled=self._compiled, lowered=lowered,
                                                          refuse_solids=records)
            else:
                catalog, lowered = stages.prepare_project(document, self.catalog, model_kind=self.model_kind, solids=solids,
                                                          catalogs=self._catalogs, compiled=self._compiled, engine_state=self.state,
                                                          refuse_solids=records, **self._pattern_sources(project))
                self._count_lowering()
            if solids:
                did(SOLID_CHECK)
        if records:
            # (a lowering made earlier -- by an evaluation without the record, or by ``lowering`` -- holds its report unrefused)
            stages.require_valid_solids(lowered)
        facts["engine_input_hash"] = lowered.engine_input_hash
        request = lowered.request
        if plan is None:
            plan = plan_evaluation(names, exclude=excluded_names, targets=target_ids, request=request, level=LOCAL, what="outputs",
                                   readings=reading_metrics)
        self._counts["evaluations"] += 1
        complete_run = plan.runs(RECORD) and plan.runs(VIEW)
        if complete_run:
            stages.install_preflight(active_monitor(), document, lowered, ray_data=ray_data, view_settings=view_settings, writes=writes)
        engine = tuple(c for c in plan.executed if CAPABILITY_BY_ID[c].level == ENGINE)
        engine_excluded = tuple(c for c in plan.excluded if c in PRESETS or CAPABILITY_BY_ID[c].level == ENGINE)
        recorder = self._recorder_for(request) if plan.runs(BEAM_TRACE) else None
        result, _ = stages.traced_evaluation(request, capabilities=engine, exclude=engine_excluded, targets=target_ids,
                                             state=self.state, recorder=recorder, ray_paths=False, patterns=lowered.patterns)
        # (the ray paths and model-scope findings of an identical evaluation are read again, not made again: _held_derived)
        held = self._held_derived(lowered, result, recorder)
        read_again: list[str] = []
        ray_paths: RayPathTrace | None = None
        if recorder is not None and plan.runs(RAY_PATHS):
            if held is not None and held.ray_paths is not None:
                ray_paths = held.ray_paths
                read_again.append(RAY_PATHS)
            else:
                ray_paths = stages.ray_paths_of(request, result, recorder)
                did(RAY_PATHS)
        stages.require_complete(request, result)
        if plan.runs(PLANE_BOUNDS):
            # (a sample's emission rests on the excitation this run delivers: the check reads the planes' completed power,
            # which the plane bounds give, so it is made only when they run)
            check_excitation(request, result)
        scope_issues: tuple[ModelScopeIssue, ...] | None = None
        if plan.runs(MODEL_SCOPE):
            assert ray_paths is not None
            if held is not None and held.scope is not None and held.ray_paths is ray_paths:
                scope_issues = held.scope
                read_again.append(MODEL_SCOPE)
            else:
                scope_issues = stages.scope_findings(lowered, result, ray_paths)
                did(MODEL_SCOPE)
        if ray_paths is not None:
            assert recorder is not None
            kept_scope = scope_issues
            if kept_scope is None and held is not None and held.ray_paths is ray_paths:
                kept_scope = held.scope  # (findings read before, for an evaluation of the same that asks for them again)
            self._derived = _Derived(recorder, recorder.epoch, lowered.engine_input_hash, lowered.elements, result, ray_paths,
                                     kept_scope)
        if scope_issues is not None and result.targets:
            from .mtf import assess_mtf

            result = assess_mtf(document, lowered, request, result, scope_issues, catalog)
        record = None
        if plan.runs(RECORD):
            assert scope_issues is not None
            record = stages.run_record(document, lowered, result, scope_issues, runtime_kind=self.runtime_kind)
            did(RECORD)
        primary = None
        if plan.runs(PRIMARY_VIEW):
            assert ray_paths is not None
            primary = stages.run_view(document, catalog, lowered, result, ray_paths, view_settings=view_settings,
                                      model_kind=self.model_kind, primary_state=self.state)
            did(PRIMARY_VIEW)
        scene = None
        if plan.runs(VIEW):
            assert ray_paths is not None
            scene = stages.run_view(document, catalog, lowered, result, ray_paths, view_settings=view_settings, model_kind=self.model_kind)
            did(VIEW)
        budgets = ()
        if document.material_budget_selections:
            if plan.runs(PLANE_BOUNDS) and scope_issues is not None:
                from .material_budgets import material_budget_reports

                budgets = material_budget_reports(document, request, result, scope_issues, lowered.patterns)
            else:
                budgets = tuple({**selection.model_dump(mode="json", exclude_none=True), "status": "NOT_COMPUTED",
                                "reason": "evaluate plane_bounds and model_scope, or use project run"}
                               for selection in document.material_budget_selections)
        answers = None
        if asked is not None:
            answers = read_quantities(asked, document, request, result, state=self.state, executed=engine,
                                      excluded={r.reading_id: r.excluded for r in plan.readings if r.excluded}, scope_rows=scope_issues,
                                      configuration_id=prepared.configuration_id if prepared is not None else configuration_id)
        history = None
        if (self._sample_history is not None and plan.runs(SECONDARY_RAYS) and recorder is not None
                and recorder.sampled is not None and not recorder.secondary_open):
            history = recorder.sampled.history
        return Evaluation(
            session=self, project=document, catalog=catalog, lowered=lowered, scope=plan, result=result, ray_paths=ray_paths,
            model_scope_issues=scope_issues, local_validation=record, optical_view=scene, primary_view=primary, targets=target_ids,
            view_settings=view_settings, material_budgets=budgets,
            executed=(*self.state.last_executed, *ran), reused=(*self.state.last_reused, *read_again),
            configuration_id=prepared.configuration_id if prepared is not None else configuration_id,
            reading_requests=asked, readings=answers, _sample_history=history)


@dataclass(frozen=True)
class _Parsed:
    """The Project document an ``EvaluationSession`` parsed last: its JSON text and the ``ProjectDocumentV2`` parsed."""

    text: str
    document: ProjectDocumentV2


@dataclass(frozen=True)
class _PupilLowering:
    """The latest checked Project of a system pupil trace. Each batch still traces its own rays."""

    text: str
    catalog: Any
    model_kind: str | None
    lowered: Any


@dataclass(frozen=True)
class _Derived:
    """The ray paths and model-scope findings an ``EvaluationSession`` read last, with what they were read from: the
    recorder and its ``epoch``, the Engine input hash, the compiled elements and the result (``_held_derived``)."""

    recorder: Any
    epoch: int
    engine_input_hash: str
    elements: tuple[Any, ...]
    result: ValidationResult
    ray_paths: RayPathTrace
    scope: tuple[ModelScopeIssue, ...] | None


_JSON_SCALARS = (str, int, float, bool, type(None))


def _plain_json(document: dict[str, Any]) -> bool:
    """Whether ``document`` holds JSON values of exactly the JSON types (``dict`` with ``str`` keys, ``list``, ``str``,
    ``int``, ``float``, ``bool``, ``None``): two such documents with the same JSON text are equal, value and type."""

    stack: list[Any] = [document]
    while stack:
        node = stack.pop()
        kind = type(node)
        if kind is dict:
            for key, value in node.items():
                if type(key) is not str:
                    return False
                stack.append(value)
        elif kind is list:
            stack.extend(node)
        elif kind not in _JSON_SCALARS:
            return False
    return True


@dataclass(frozen=True)
class Evaluation:
    """One evaluation of a Project (``EvaluationSession.evaluate``, ``evaluate_project``).

    ``result``: the Engine ``ValidationResult`` (``result.evaluation`` is the scope of the Engine evaluation, ``None`` when
    complete: its ``requested`` / ``executed`` are the Engine capabilities of the plan by id); ``scope``: the plan of what
    the caller asked for (``requested`` as written, ``executed`` with the local capabilities, ``added`` with what required
    each, ``not_executed``);
    ``model_scope_issues``: the model-scope findings (``None`` when ``model_scope`` was not computed); ``ray_paths``,
    ``local_validation``, ``optical_view``: the products of ``ray_paths``, ``record`` and ``view`` (``None`` when not
    computed); ``executed`` / ``reused``: the capabilities this call ran and those whose retained products it read (facts
    of this call, part of no hash).
    """

    session: EvaluationSession
    project: ProjectDocumentV2
    catalog: Any
    lowered: Any
    scope: EvaluationPlan
    result: ValidationResult
    ray_paths: RayPathTrace | None = None
    model_scope_issues: tuple[ModelScopeIssue, ...] | None = None
    local_validation: Any = None
    optical_view: OpticalSimulationSceneV1 | None = None
    targets: tuple[str, ...] | None = None
    view_settings: OpticalViewSettingsV1 | None = None
    executed: tuple[str, ...] = ()
    reused: tuple[str, ...] = ()
    material_budgets: tuple[dict[str, Any], ...] = ()
    #: The configuration this evaluation is of (``project`` is that configuration's Project, ``configured(id)``); ``None``:
    #: a Project of its own.
    configuration_id: str | None = None
    #: The readings of quantities asked for (``evaluate(readings=...)``; ``None``: none) and the answer to each, in order
    #: (``ReadingResultV1``: a ``Quantity``, or the refusal of that reading alone). ``extend`` reads them again.
    reading_requests: tuple[Any, ...] | None = None
    readings: tuple[Any, ...] | None = None
    #: Optional preview. A run always takes the complete scene from optical_view.
    primary_view: OpticalSimulationSceneV1 | None = None
    _sample_history: dict[str, Any] | None = None

    @property
    def sample_history(self) -> dict[str, Any] | None:
        """Optional sample evidence as read-only JSON data, bound to this evaluation's ``identity``.

        ``None`` when disabled or when this evaluation did not include a completed extended-emitter trace. An
        extension reuses the underlying rows. Reading them never runs a trace or computes missing capabilities.
        """
        return None if self._sample_history is None else {**self.identity, **self._sample_history}

    @property
    def request(self) -> ValidationRequest:
        return self.lowered.request

    @property
    def engine_input_hash(self) -> str:
        return self.lowered.engine_input_hash

    @property
    def catalog_version(self) -> str | None:
        return self.lowered.catalog_version

    @property
    def optical_solids(self) -> Any:
        """The optical-solid report of ``solid_check`` (``os_optics.optical_solids.OpticalSolidsReport``; ``None`` when the
        check was not computed): ``valid`` and every finding with its code, severity, location, ``zone`` and measured
        value, and per element the centre, minimum and edge thickness of every gap. An evaluation without the record
        carries a report with ERROR findings beside its readings; the record, and so the complete run, is refused for it."""
        return self.lowered.solids

    @property
    def complete(self) -> bool:
        """Whether this is a complete run's evaluation: every capability the request enables, every target, the record and
        the view."""
        return self.result.evaluation is None and self.local_validation is not None and self.optical_view is not None

    @property
    def status(self) -> str:
        """The diagnostic summary of what this evaluation computed: the worst status of its targets, planes and issues, at
        least ``OUT_OF_MODEL_SCOPE`` when a model-scope finding exists (the requirements' outcome is ``result.outcome``).
        It is no verdict on a declared target this evaluation did not assess (``requirements()['not_assessed']``): when the
        Project declares targets and it assessed none, a summary that would be ``PASS`` is ``NOT_APPLICABLE``."""
        return validation_status_of(self.result, bool(self.model_scope_issues)).value

    @property
    def identity(self) -> dict[str, Any]:
        """What the numbers belong to: Engine version and build, the Engine input hash, the hash of the design's physical
        inputs (targets excluded), the result and trace hashes, the Project hash (of the Project evaluated: a
        configuration's ``configured(id)``) and the catalog release; ``configuration_id`` for the evaluation of one
        configuration of a Project (absent otherwise). Computed when read, a new dictionary each time; the session hashes
        the Project of its latest evaluation once."""

        m = self.result.manifest
        return {"engine_version": m.engine_version if m else None, "engine_build_id": m.engine_build_id if m else None,
                "engine_input_hash": self.engine_input_hash,
                "design_projection_hash": m.design_projection_hash if m else None,
                "result_hash": m.result_hash if m else None, "trace_hash": m.trace_hash if m else None,
                "project_hash": self.session._project_hash(self.project), "catalog_version": self.catalog_version,
                **({} if self.configuration_id is None else {"configuration_id": self.configuration_id})}

    def not_computed(self) -> list[dict[str, Any]]:
        """Each capability of the request's complete scope this evaluation did not compute: why (``NOT_REQUESTED`` /
        ``EXCLUDED``) and what it produces."""

        # (the surface exposures read the return-light analysis for a design that states a power rating)
        rated = any(part.power_ratings for part in self.request.project.components)
        return [{"capability": c, "reason": "EXCLUDED" if c in self.scope.excluded_capabilities else "NOT_REQUESTED",
                 "produces": list(not_computed_produces(c, self.scope.executed, rated))} for c in self.scope.not_executed]

    def describe_scope(self) -> dict[str, Any]:
        """The scope of this evaluation as plain JSON: requested, executed, added, not computed, the declared targets not selected
        (``ValidationResult.evaluation``) and whether it is complete."""

        scope = self.result.evaluation
        return {"requested": list(self.scope.requested), "executed": list(self.scope.executed),
                "added": [{"capability": a.capability, "needed_by": a.needed_by} for a in self.scope.added],
                "excluded": list(self.scope.excluded), "not_computed": self.not_computed(),
                "targets_not_evaluated": [] if scope is None else [t.model_dump(mode="json") for t in scope.targets_not_evaluated],
                "complete": self.complete}

    def requirements(self) -> dict[str, Any] | None:
        """The requirements of this evaluation, as its JSON reply leads with them: ``declared``, the targets it assessed by
        assessment (``met``, ``unmet``, ``indeterminate``, ``not_applicable``; the published models' applicability counted)
        and ``not_assessed``: each declared target it did not assess, in Project order, with its reason. The five lists
        name every declared target once, so a target that was not assessed never reads as met. ``None`` for a result that
        states no outcome."""

        summary = scientific_projection(self.result, self.model_scope_issues or ())
        return requirements_coverage(outcome_lead(summary.outcome, self.status)["requirements"], self.result.evaluation)

    def results(self) -> Any:
        """The scientific results of this evaluation (``os_optics.results.RunResults``), built from memory. A query of a
        part this evaluation did not compute raises ``ResultsError`` ``NOT_COMPUTED`` naming the capability to request."""

        from ..results.model import RunResults

        document = self.project
        status: dict[str, Any] = {}
        if self.local_validation is not None and self.model_scope_issues is not None:
            # (an evaluation with its record states what its run directory's manifest states)
            status = recorded_status(self.local_validation, self.model_scope_issues)
        elif self.model_scope_issues is not None:
            status["model_scope_issues"] = [issue.as_dict() for issue in self.model_scope_issues]
        recorded = {"status": status,
                    **({"material_budgets": list(self.material_budgets)} if self.material_budgets else {}),
                    "project": validated_project_ref(document).model_dump(mode="json", by_alias=True, exclude_none=True),
                    "catalog_version": self.catalog_version, "element_models": [dict(m) for m in element_models(self.lowered)],
                    # (the record's order -- component id, then Tx..Rz -- so the list is the one the run directory's
                    # manifest states)
                    "retained_dofs": [d.model_dump(mode="json", exclude_none=True) for d in sorted(
                        nominal_retained_dof_states(document), key=lambda d: (d.instance_id, dof_sort_index(d.axis)))],
                    "evaluation": self.describe_scope()}
        ray_data = ray_paths_document(self.ray_paths) if self.ray_paths is not None else None
        return RunResults(result=self.result, ray_data=ray_data, numerical=self.request.configuration.numerical,
                          request=self.request.model_dump(mode="json"), project=document.payload(), recorded=recorded,
                          executed=self.scope.executed, engine_build_id=self.session.build_id,
                          configuration_id=self.configuration_id,
                          pattern_files=dict(self.lowered.pattern_files), lowered=self.lowered)

    def extend(self, outputs: Iterable[str] | str = (), *, monitor: Any = None) -> Evaluation:
        """The evaluation of what this one computed and ``outputs``, over the same session: the Engine products this one
        left in the session are reused (the beam trace, the secondary rays and the probe traces are not made again); the
        ray-path record and the model-scope findings are made again from the retained trace when the result changes
        (listed in ``executed`` and counted in ``statistics()["executions"]``), and read again when it does not (an
        extension that adds only the view: listed in ``reused``). The result equals a fresh
        evaluation of the same scope. It evaluates the targets this one selected, except when ``outputs`` bring in the
        record (``record``, ``complete``): the record is made of every declared target, so the selection is dropped and
        every declared target is evaluated. The exclusions this evaluation was made with (``exclude=``) still apply:
        ``outputs`` that need an excluded capability are refused (``EvaluationPlanError``
        ``EXCLUDED_CAPABILITY_REQUIRED``) before anything runs. ``monitor``: progress, cancellation and limits as for
        ``run_optical_project``; a stop or Ctrl-C raises ``RunStopped`` with its record."""

        names = (*self.scope.requested, *(n for n in _ids(outputs) if n not in self.scope.requested))
        targets = None if plan_evaluation(names, level=LOCAL, what="outputs").runs(RECORD) else self.targets
        with providing(EVALUATE, self.session.pattern_dir, monitor) as feed:
            return feed.outcome(self._again(names, targets, monitor))

    def run(self, *, ray_data: str = RAY_DATA_FULL, monitor: Any = None) -> LocalOpticalRun:
        """The complete run of this evaluation (``LocalOpticalRun``): what this evaluation did not compute is computed first,
        reusing the Engine products it left in the session; every declared target is evaluated (a selection of targets is
        dropped). An evaluation made with ``exclude=`` is not completed: the complete run computes every capability and the
        plan runs nothing that is excluded, so it is refused (``EvaluationPlanError`` ``EXCLUDED_CAPABILITY_REQUIRED``)
        before anything runs -- evaluate the Project again without the exclusion and call ``run()`` on that evaluation, or
        call ``run_optical_project``. ``ray_data``: what ``ray_data.json`` records. ``monitor``: progress, cancellation
        and limits as for ``run_optical_project``; a stop or Ctrl-C raises ``RunStopped`` with its record."""

        if ray_data not in RAY_DATA_LEVELS:
            raise ValueError(f"ray_data is one of {', '.join(RAY_DATA_LEVELS)}, not {ray_data!r}")
        self._require_completable("run()", "run_optical_project(project)")
        with providing(RUN, self.session.pattern_dir, monitor) as feed:
            return feed.outcome(self._complete_run(ray_data, monitor, writes=False))

    def write_run(self, output_dir: Path | str, *, ray_data: str = RAY_DATA_FULL, monitor: Any = None) -> LocalOpticalRun:
        """``run()`` written to the run directory ``output_dir`` (``run_files``); the run, with ``artifacts``. Every
        declared target is evaluated (a selection of targets is dropped). An evaluation made with ``exclude=`` is refused
        as ``run()`` refuses it (``EvaluationPlanError`` ``EXCLUDED_CAPABILITY_REQUIRED``), before anything runs or
        ``output_dir`` is touched. ``monitor``: progress, cancellation and limits
        as for ``run_optical_project``, the writing of the files included: a run that stops, or fails before the run is
        moved into place, leaves ``output_dir`` as it found it (a stop adds its record, ``run_stopped.json``), so an earlier
        run there still verifies; a failure or Ctrl-C while the run is moved into place (a file held open elsewhere) leaves
        what a process killed there leaves -- no ``manifest.json``, so no run that verifies, and the Engine's records of
        what is there -- and any run then completes there, as ``run_optical_project`` does; a stop or a Ctrl-C once the
        manifest is in place returns the completed run, with no stop record."""

        if ray_data not in RAY_DATA_LEVELS:
            raise ValueError(f"ray_data is one of {', '.join(RAY_DATA_LEVELS)}, not {ray_data!r}")
        self._require_completable("write_run(output_dir)", "run_optical_project(project, output_dir=output_dir)")
        with providing(RUN, self.session.pattern_dir, monitor) as feed:
            return feed.outcome(self._write_run(output_dir, ray_data, monitor))

    def _write_run(self, output_dir: Path | str, ray_data: str, monitor: Any) -> LocalOpticalRun:
        monitor = monitor if monitor is not None else active_monitor()
        held: dict[str, Any] = {}  # (the run being written: what a stop after its move into place answers with)
        attempt = begin_attempt()
        try:
            with monitored(monitor):
                run = self._complete_run(ray_data, monitor, writes=True)
                held["run"] = run
                run = replace(run, artifacts=run.write_artifacts(output_dir))
                self.session._count(RUN_FILES)
                return run
        except RunStopped as stopped:
            if (written := completed_write(held, output_dir)) is not None:
                return written
            raise stop_run(stopped, self.project, monitor, engine_input_hash=self.engine_input_hash,
                           output_dir=output_dir) from None
        except KeyboardInterrupt:
            if (written := completed_write(held, output_dir)) is not None:
                return written
            if monitor is None or not hasattr(monitor, "stopped_by_interrupt"):
                raise
            raise stop_run(monitor.stopped_by_interrupt(), self.project, monitor, engine_input_hash=self.engine_input_hash,
                           output_dir=output_dir) from None
        finally:
            end_attempt(attempt)

    def _require_completable(self, method: str, direct: str) -> None:
        """Refuse ``method`` (``run()`` / ``write_run(output_dir)``) of an evaluation made with an exclusion the complete
        run computes, before anything runs or a directory is touched: in the words of that call, which has neither
        ``outputs`` nor ``exclude`` -- the exclusion was written where the evaluation was made. ``direct``: the call that
        makes the complete run without this evaluation."""

        if self.complete:
            return
        try:
            plan_evaluation((*self.scope.requested, RECORD, VIEW), exclude=self.scope.excluded, targets=None,
                            request=self.request, level=LOCAL, what="outputs")
        except EvaluationPlanError as refused:
            if refused.code != EXCLUDED_CAPABILITY_REQUIRED:
                raise
            raise EvaluationPlanError(
                EXCLUDED_CAPABILITY_REQUIRED,
                f"{method} makes the complete run, which computes {refused.context['capability']}, and this evaluation was "
                f"made with exclude={', '.join(self.scope.excluded)}: the evaluation plan runs nothing that is excluded and "
                f"computes nothing in its place. Evaluate the Project again without exclude and call {method} on that "
                f"evaluation (in the same session it reuses the Engine products this one left), or make the complete run "
                f"with {direct}.", **refused.context) from None

    def _complete_run(self, ray_data: str, monitor: Any, *, writes: bool) -> LocalOpticalRun:
        """The complete run: this evaluation when it is complete, else the evaluation of the rest (every declared target)."""

        ev = self if self.complete else self._again((*self.scope.requested, RECORD, VIEW), None, monitor, ray_data=ray_data,
                                                    writes=writes)
        assert ev.local_validation is not None and ev.optical_view is not None and ev.ray_paths is not None
        assert ev.model_scope_issues is not None
        # (the record, the scene and the result are made by this evaluation from one result object: that they agree is held
        # by tests; the run directory's manifest states the binding checks once, where the run is written)
        return LocalOpticalRun(
            project=ev.project, catalog_version=ev.catalog_version, simulated_parts=ev.lowered.simulated_parts,
            request=ev.request, engine_input_hash=ev.engine_input_hash, result=ev.result, local_validation=ev.local_validation,
            ray_paths=ev.ray_paths, optical_view=ev.optical_view, model_scope_issues=ev.model_scope_issues,
            element_models=element_models(ev.lowered), ray_data=ray_data, material_budgets=ev.material_budgets,
            pattern_files=ev.lowered.pattern_files)

    def _again(self, names: tuple[str, ...], targets: tuple[str, ...] | None, monitor: Any, *, ray_data: str = RAY_DATA_FULL,
               writes: bool = False) -> Evaluation:
        """The evaluation of ``names`` over this one (its lowering reused). ``ray_data`` / ``writes``: what the complete
        run's estimate models (the ray data recorded, whether run files are written)."""

        session = self.session
        monitor = monitor if monitor is not None else active_monitor()
        try:
            with monitored(monitor):
                return session.evaluation(self.project, names, self.scope.excluded, targets, view_settings=self.view_settings,
                                          ray_data=ray_data, writes=writes, prepared=self)
        except RunStopped as stopped:
            raise stop_run(stopped, self.project, monitor, engine_input_hash=self.engine_input_hash) from None
        except KeyboardInterrupt:
            if monitor is None or not hasattr(monitor, "stopped_by_interrupt"):
                raise
            raise stop_run(monitor.stopped_by_interrupt(), self.project, monitor,
                           engine_input_hash=self.engine_input_hash) from None


def evaluate_project(project: Any, outputs: Iterable[str] | str = (READINGS,), exclude: Iterable[str] | str = (),
                     targets: Iterable[str] | None = None, monitor: Any = None, *, catalog: Any = None,
                     model_kind: str | None = None, view_settings: OpticalViewSettingsV1 | None = None,
                     configuration_id: str | None = None, readings: Any = None,
                     pattern_files: Mapping[str, bytes] | None = None, pattern_dir: Path | str | None = None,
                     sample_history: SampleHistory | None = None) -> Evaluation:
    """One evaluation in a session of its own (``EvaluationSession(catalog, model_kind).evaluate(...)``): its ``extend``
    and ``run`` still reuse the Engine products it computed. ``configuration_id``: the configuration to evaluate, of a
    Project that declares configurations (its ``configured(id)``; ``configurations.configured_project``). ``readings``:
    quantities to read without a requirement (``EvaluationSession.evaluate``). ``pattern_files`` / ``pattern_dir``: where
    its ``FILE`` modulator patterns are read from. ``sample_history`` selects optional extended-emitter evidence
    (``EvaluationSession``)."""

    if pattern_dir is None:
        pattern_dir = project_directory(project)
    session = EvaluationSession(catalog=catalog, model_kind=model_kind, pattern_files=pattern_files,
                                pattern_dir=pattern_dir, sample_history=sample_history)
    return session.evaluate(project, outputs, exclude, targets, monitor, view_settings=view_settings,
                            configuration_id=configuration_id, readings=readings)


#: What each preset computes, in words (``capability_index``).
PRESET_SUMMARIES = {
    COMPLETE: "Everything a run computes: every capability the Project's request enables, every declared target, the optical-solid "
              "check, the ray paths, the model scope, the Local Validation record and the 3D view (run_optical_project). "
              "The run directory is written by Evaluation.write_run.",
    READINGS: "The plane readings: each beam's arrival at each observation plane with its traced power, and the model-scope "
              "findings that say whether a number applies. Without the probe traces of untraced light, the power ledger, the "
              "plane bounds, the surface exposures, the beam pairs, the requirements (no declared target is assessed), the "
              "optical-solid check, the record and the view.",
}


def _preset_members(preset: str) -> list[str]:
    return list(plan_evaluation((preset,), level=LOCAL).executed)


def capability_index() -> dict[str, Any]:
    """What a Project evaluation selects from, in brief: the capabilities (``id``, ``level``, ``kind``, ``summary``,
    ``requires``, and ``local_requires`` where the model-scope findings come with it), the presets (``summary``,
    ``members``), the analyses run on demand and the exports written by ``Evaluation.write_run`` (``summary``,
    ``requires``, ``entry_point``: the Python call with its arguments, ``command``): what ``capability_descriptor``
    describes in full, and ``preset_descriptor`` for a preset. The layout checks and the control analysis are capabilities
    of an Engine request only (``os_optics.evaluate``) and are not listed."""

    return {"capabilities": [{"id": row.id, "level": row.level, "kind": row.kind, **describe(row.id, row.summary),
                              "requires": list(row.requires),
                              **({"local_requires": list(row.local_requires)} if row.local_requires else {})}
                             for row in level_capabilities(LOCAL)],
            "presets": {name: _preset_summary(name) for name in PRESETS},
            "analyses": [{"id": row.id, **describe(row.id, row.summary), "requires": list(row.requires), "entry_point": row.entry_point,
                          "command": row.command} for row in analyses()],
            "exports": [{"id": row.id, **describe(row.id, row.summary), "requires": list(row.requires), "entry_point": row.entry_point,
                         "command": row.command} for row in exports()]}


def _preset_summary(name: str) -> dict[str, Any]:
    members = _preset_members(name)
    return {**describe(name, PRESET_SUMMARIES[name], tuple(members)), "members": members}


def preset_descriptor(preset_id: str) -> dict[str, Any]:
    """One preset of a Project evaluation in full: ``id``, ``summary``, ``members`` (the capabilities it runs, in
    execution order) and ``leaves_out`` (the capabilities of a Project evaluation it does not run; each is described by
    ``capability_descriptor``). ``KeyError`` for an id that is not a preset."""

    if not isinstance(preset_id, str) or preset_id not in PRESETS:
        raise KeyError(preset_id)
    preset = _preset_summary(preset_id)
    return {"id": preset_id, **preset,
            "leaves_out": [row.id for row in level_capabilities(LOCAL) if row.id not in preset["members"]]}


def capability_descriptor(capability_id: str) -> dict[str, Any]:
    """One capability, analysis or export of a Project evaluation in full: ``id``, ``level`` (``engine`` / ``local``),
    ``description`` (English and Simplified Chinese), ``cost`` (reference time, class, scope, phases and benchmark),
    ``kind`` (``computation``, ``recording``, ``presentation``, ``analysis`` or ``export``), ``summary``, ``requires``
    (and ``traced_requires``: what it reads as well when the request traces; ``rated_requires``: what it requires as well
    of a Project that states a power rating; ``local_requires``: what a Project evaluation runs with it and does not let
    be excluded; ``requires_complete_scope``: true where it also requires every capability the Project's request enables
    and every declared target -- the record), ``produces`` (the result sections and fields it produces), ``metrics`` (the target metrics that read
    it: ``MetricDescriptor.requires``), ``controls`` (the ``NumericalConfig`` fields that affect it; of them, the
    ``compute_budget`` ones and the ``numerical_settings`` ones a Project sets), ``phases`` (the run phases it enters), ``method``, ``version``, the presets
    that include it, and for an analysis or an export its ``entry_point`` (the Python call with its arguments),
    ``command`` and ``request_schema``. The model-scope capability also states ``quantity_kinds``: the ``kinds`` of
    quantity, per finding code the kinds it touches (``findings``) and per target metric the kinds it reads (``metrics``);
    a finding names a target when the two lists share a kind. ``KeyError`` for an id a Project evaluation does not hold (the layout checks and
    the control analysis are capabilities of an Engine request only) and for a preset (``preset_descriptor``)."""

    from .._vendor.shared_contracts.optical_design.compute_budget import BUDGET_RANGES
    from .._vendor.shared_contracts.optical_design.numerical_settings import SETTING_NAMES
    from ..validation.metrics import METRIC_REQUIRES
    from ..validation.quantity_kinds import METRIC_QUANTITY_KINDS, QuantityKind
    from .validity import MODEL_SCOPE_AFFECTS

    row = capability(capability_id)
    if row.id in CAPABILITY_BY_ID and row not in level_capabilities(LOCAL):
        raise KeyError(capability_id)
    doc: dict[str, Any] = {
        "id": row.id, "level": row.level, "kind": row.kind, **describe(row.id, row.summary), "requires": list(row.requires),
        **({"traced_requires": list(row.traced_requires)} if row.traced_requires else {}),
        **({"rated_requires": list(row.rated_requires)} if row.rated_requires else {}),
        **({"local_requires": list(row.local_requires)} if row.local_requires else {}),
        **({"requires_complete_scope": True} if row.complete_scope else {}),
        "produces": list(row.produces),
        "metrics": sorted(m for m, needs in METRIC_REQUIRES.items() if row.id in needs),
        "controls": list(row.controls), "compute_budget": [c for c in row.controls if c in BUDGET_RANGES],
        "numerical_settings": [c for c in row.controls if c in SETTING_NAMES],
        "phases": list(row.phases), "method": row.method, "version": row.version,
    }
    if row.id == MODEL_SCOPE:
        doc["quantity_kinds"] = {
            "kinds": [kind.value for kind in QuantityKind],
            "findings": {code: [kind.value for kind in QuantityKind if kind in kinds] for code, kinds in MODEL_SCOPE_AFFECTS.items()},
            "metrics": {metric: [kind.value for kind in QuantityKind if kind in kinds]
                        for metric, kinds in sorted(METRIC_QUANTITY_KINDS.items())}}
    if row.kind in (ANALYSIS, EXPORT):
        doc["entry_point"] = row.entry_point
        doc["command"] = row.command
        doc["request_schema"] = row.request_schema or None
    else:
        doc["presets"] = [name for name in PRESETS if row.id in _preset_members(name)]
    return doc


__all__ = ["COMPLETE", "PRESET_SUMMARIES", "READINGS", "Evaluation", "EvaluationSession", "capability_descriptor",
           "capability_index", "evaluate_project", "preset_descriptor"]
