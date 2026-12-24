"""Exit pupil and cold-stop match of a Project without an evaluation run (``results.cold_stop``)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from .catalog import load_project
from .configurations import lower_configurations
from .errors import LocalRunError
from .evaluate import EvaluationSession

if TYPE_CHECKING:
    from ..contracts.analysis import AnalysisResultV1


def cold_stop(project: Any, request: Any, *, configuration_ids: Sequence[str] | None = None, catalog: Any = None,
              session: EvaluationSession | None = None) -> AnalysisResultV1:
    """Lower ``project`` and compute what a ``ColdStopRequestV1`` asks for.

    A Project with configurations is analysed in each of them, or in those ``configuration_ids`` names, and the document adds the
    drift of the exit pupil and the worst configurations. Raises ``LocalRunError`` for a Project that cannot be lowered and
    ``SequentialError`` for a request or lens outside the model."""

    from ..results.cold_stop import ColdStopCase
    from ..results.cold_stop import cold_stop as analyse

    if session is not None and catalog is not None:
        raise ValueError("set catalog on the session when using session=")
    session = session if session is not None else EvaluationSession(catalog=catalog)
    document = load_project(project)
    if document.configurations is None and configuration_ids is None:
        lowered = session.lowering(document)
        return analyse([ColdStopCase(lowered.request, lowered.engine_input_hash)], request)
    # Every selected configuration must lower: a range over the others would hide the missing one.
    states = lower_configurations(document, configuration_ids=configuration_ids, session=session)
    problems = [problem for state in states for problem in state.problems]
    if problems:
        raise LocalRunError(problems)
    return analyse([ColdStopCase(s.lowered.request, s.lowered.engine_input_hash, s.configuration_id) for s in states], request)


__all__ = ["cold_stop"]
