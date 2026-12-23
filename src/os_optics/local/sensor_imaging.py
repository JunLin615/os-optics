"""Sensor imaging of a Project without an evaluation run (``results.sensor_imaging``)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .configurations import configured_project
from .evaluate import EvaluationSession
from .lowering import lower_project
from .run import element_models


def sensor_imaging(project: Any, request: Any, *, configuration_id: str | None = None, catalog: Any = None,
                   session: EvaluationSession | None = None, clock: Callable[[], float] | None = None) -> dict[str, Any]:
    """Lower ``project`` and compute what a ``SensorImagingRequestV1`` asks for, at the poses the Project states.

    ``project`` and ``catalog`` accept the same inputs as ``lower_project``. Pass an ``EvaluationSession``, which then holds the
    catalog, for repeated calls on one design. Raises ``LocalRunError`` for a Project that cannot be lowered and
    ``SequentialError`` for a request or lens outside the model."""

    # (results reads local's run files, so it is imported on use)
    from ..results.radiometry import _RunRequest
    from ..results.sensor_imaging import sensor_imaging as analyse

    if session is None:
        document = configured_project(project, configuration_id)
        lowered = lower_project(document, catalog)
    else:
        if catalog is not None:
            raise ValueError("set catalog on the session when using session=")
        document = configured_project(session._document(project), configuration_id)
        lowered = session._pupil_lowering(project, document)
    run = _RunRequest(lowered.request.model_dump(mode="json"), list(element_models(lowered)), document.model_dump(mode="json"), [])
    doc = analyse(run, request, clock=clock)
    return {**doc, "project": {"project_hash": document.content_hash(), "engine_input_hash": lowered.engine_input_hash,
                               "catalog_version": lowered.catalog_version, "configuration_id": configuration_id}}


__all__ = ["sensor_imaging"]
