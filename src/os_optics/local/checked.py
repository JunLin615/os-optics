"""One edit check and its handoff to a run. Only the immutable inputs and outcome cross calls."""

from __future__ import annotations

from contextvars import ContextVar
from copy import copy
from dataclasses import dataclass
from typing import Any

from .errors import LocalRunError
from .patterns import pattern_bytes
from .run import project_catalog


@dataclass(frozen=True)
class Checked:
    project: str
    catalog: Any
    model_kind: str | None
    lowered: Any = None  # LoweredProject, or a tuple of ConfigurationLowering for a configured Project
    problems: tuple = ()

    def mismatch(self, document: Any, bound: Any) -> str | None:
        if self.project != document.model_dump_json():
            return "PROJECT_CHANGED"
        if self.catalog is not bound.catalog:
            return "CATALOG_CHANGED"
        if self.model_kind != bound.model_kind:
            return "MODEL_KIND_CHANGED"
        # Read external bytes again. Never replay a file refusal after a host may have repaired the file.
        if any(c.modulator_pattern is not None for c in document.components):
            outcomes = ([c.lowered for c in self.lowered] if document.configurations and self.lowered
                        else [self.lowered])
            for outcome in outcomes:
                if outcome is None:
                    return "PATTERN_RECHECK"
                for name, data in outcome.pattern_files.items():
                    if pattern_bytes(name, bound.pattern_files, bound.pattern_dir) != data:
                        return "PATTERN_CHANGED"
        return None


# A JSON caller cannot pass a Python session. Its latest successful edit supplies one check to its next
# run in this context. Independent contexts never share a mutable session, products or counters.
PENDING: ContextVar[Checked | None] = ContextVar("pending_project_edit", default=None)


def bind_inputs(session: Any, document: Any, files: Any, directory: Any, catalog: Any = None) -> Any:
    """Bind the catalog once for this call, retaining the session's shared caches and counters."""
    bound = copy(session)
    source = session.catalog if catalog is None else catalog
    # Resolve external inputs again, including mutable catalog documents and local files. The
    # catalog loader reuses parsed objects by content. Bind that object for all configurations.
    bound.catalog = project_catalog(document, source)
    if files is not None:
        bound.pattern_files = files
    if directory is not None:
        bound.pattern_dir = directory
    return bound


def check(session: Any, document: Any, files: Any, directory: Any, catalog: Any) -> Any:
    from .configurations import lower_configurations

    session._checked = None
    bound = bind_inputs(session, document, files, directory, catalog)
    key = (document.model_dump_json(), bound.catalog, bound.model_kind)
    try:
        lowered = (lower_configurations(document, session=bound) if document.configurations
                   else bound.lowering(document))
    except LocalRunError as exc:
        session._checked = Checked(*key, problems=exc.problems)
        raise
    session._checked = Checked(*key, lowered=lowered)
    return lowered


def prepare_run(session: Any, document: Any, files: Any, directory: Any, report: dict) -> tuple[Any, Any]:
    checked, session._checked = session._checked, None
    bound = bind_inputs(session, document, files, directory)
    reason = "NO_CHECK" if checked is None else checked.mismatch(document, bound)
    report.update(reused=reason is None, reason=reason)
    if reason is not None:
        return bound, None
    if checked.problems:
        raise LocalRunError(checked.problems)
    return bound, checked.lowered
