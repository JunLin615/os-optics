"""Native viewer boundary for the explicitly configured external CAD reader."""

import os

from .optical import ViewerInputError

_CAD_WORKER_TIMEOUT_SECONDS = 120


def local_cache_options() -> tuple[str, ...]:
    cache = os.environ.get("OPENSCI_CAD_CACHE_DIR")
    return ("--cache-dir", cache) if cache else ()


def run(*args: str, payload: bytes | None = None) -> bytes:
    import subprocess

    python = os.environ.get("OPENSCI_CAD_PYTHON")
    if not python:
        raise ViewerInputError("CAD viewing requires OPENSCI_CAD_PYTHON and the optional CAD worker")
    env = os.environ.copy()
    env.pop("OPENSCI_DISPLAY_TRIAL_TOKEN", None)
    try:
        result = subprocess.run(
            [python, "-B", "-m", "opensci_display_geometry_tool.cad_reader", "--npz-stdout", *args],
            input=payload, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env, timeout=_CAD_WORKER_TIMEOUT_SECONDS,
        )
    except (OSError, ValueError, subprocess.TimeoutExpired):
        raise ViewerInputError("The configured CAD worker could not be run") from None
    if result.returncode == 3 and payload is not None:
        raise ViewerInputError("The CAD worker cannot import catalog IGES in memory on this host")
    if result.returncode:
        raise ViewerInputError("The CAD worker could not read or fully tessellate the model")
    return result.stdout
