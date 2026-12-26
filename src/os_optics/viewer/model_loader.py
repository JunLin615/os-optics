"""Bridge to an optional standalone CAD worker. The engine only receives mesh arrays."""

from __future__ import annotations

import json
import os
import subprocess
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .._cad_format import local_cad_format
from .._vendor.shared_contracts.display_geometry import DisplayCadRefV2
from .model import ASSEMBLY_VIEW, ViewerScene, ViewMesh, ViewPart
from .optical import ViewerInputError

_UNITS = frozenset({"mm", "cm", "m", "in", "ft"})
_ARRAYS = ("positions_mm", "triangles", "normals", "face_ends", "entity_ends", "cad_bounds_mm")


def _worker(*args: str, payload: bytes | None = None) -> bytes:
    python = os.environ.get("OPENSCI_CAD_PYTHON")
    if not python:
        raise ViewerInputError("CAD viewing requires OPENSCI_CAD_PYTHON and the optional CAD worker")
    env = os.environ.copy()
    env.pop("OPENSCI_DISPLAY_TRIAL_TOKEN", None)
    try:
        result = subprocess.run(
            [python, "-B", "-m", "opensci_display_geometry_tool.cad_reader", "--npz-stdout", *args],
            input=payload, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env, timeout=120,
        )
    except (OSError, ValueError, subprocess.TimeoutExpired):
        raise ViewerInputError("The configured CAD worker could not be run") from None
    if result.returncode == 3 and payload is not None:
        raise ViewerInputError("The CAD worker cannot import catalog IGES in memory on this host")
    if result.returncode:
        raise ViewerInputError("The CAD worker could not read or fully tessellate the model")
    return result.stdout


def _mesh(arrays, prefix: str, body: dict, key: str, entity_count: int) -> ViewMesh:
    p, t, n, faces, entities, cad_bounds = (arrays[prefix + name] for name in _ARRAYS)
    if (
        p.dtype.kind != "f" or p.ndim != 2 or p.shape[1] != 3 or not len(p)
        or n.dtype.kind != "f" or n.shape != p.shape
        or t.dtype.kind not in "iu" or t.ndim != 2 or t.shape[1] != 3 or not len(t)
        or t.min() < 0 or t.max() >= len(p) or t.max() > np.iinfo(np.uint32).max
        or not np.isfinite(p).all() or np.abs(p).max() > np.finfo(np.float32).max
        or not np.allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-5)
        or cad_bounds.dtype.kind != "f" or cad_bounds.shape != (2, 3)
        or not np.isfinite(cad_bounds).all() or np.any(cad_bounds[0] > cad_bounds[1])
    ):
        raise ValueError("invalid CAD mesh arrays")
    for ends, length in ((faces, len(t)), (entities, len(faces))):
        if (ends.dtype.kind not in "iu" or ends.ndim != 1 or not len(ends)
                or ends[0] < 1 or ends[-1] != length or np.any(ends[1:] <= ends[:-1])):
            raise ValueError("invalid CAD mesh coverage")
    bounds = np.stack((p.min(axis=0), p.max(axis=0)))
    counts = ("entities", "faces", "triangles")
    if (not isinstance(body, dict) or any(type(body.get(name)) is not int for name in counts)
            or len(entities) != entity_count or body != {
        "key": key, "entities": len(entities), "faces": len(faces), "triangles": len(t),
        "bounds_mm": bounds.tolist(), "envelope_deviation_mm": float(np.abs(bounds - cad_bounds).max()),
    }):
        raise ValueError("CAD mesh manifest disagrees with arrays")
    for array in (p, t, n):
        array.setflags(write=False)
    return ViewMesh(p, t, (0.58, 0.60, 0.63), 1.0, "cad", normals=n)


def _unique_members(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON member")
    return result


def _digest(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _decode(payload: bytes, ref: DisplayCadRefV2 | None = None) -> tuple[tuple[ViewMesh, ...], dict]:
    groups = tuple((g.body_key, len(g.entity_ids)) for g in ref.groups) if ref else ()
    groups = groups or (("base", 1),)
    expected_arrays = {"manifest", *(f"body_{i}_{name}" for i in range(len(groups)) for name in _ARRAYS)}
    try:
        with np.load(BytesIO(payload), allow_pickle=False) as arrays:
            if set(arrays) != expected_arrays or len(arrays.files) != len(expected_arrays):
                raise ValueError("unexpected CAD archive members")
            manifest = arrays["manifest"]
            if manifest.ndim != 0 or manifest.dtype.kind != "U":
                raise ValueError("invalid CAD mesh manifest")
            info = json.loads(manifest.item(), object_pairs_hook=_unique_members)
            if (
                set(info) - {"cache_warning"} != {"revision", "source_sha256", "source_unit", "cache_key", "cache_hit",
                                                  "unit", "appearance", "bodies"}
                or type(info["revision"]) is not int or info["revision"] != 1
                or info["unit"] != "mm" or info["source_unit"] not in _UNITS
                or info["appearance"] != "neutral_default" or not _digest(info["source_sha256"])
                or not _digest(info["cache_key"]) or info["cache_hit"] not in ("miss", "memory", "disk")
                or ("cache_warning" in info and (ref or info["cache_hit"] == "disk"
                                                  or info["cache_warning"] != "write_failed"))
                or not isinstance(info["bodies"], list) or len(info["bodies"]) != len(groups)
                or (ref and (info["source_sha256"] != ref.sha256 or info["source_unit"] != ref.unit
                             or info["cache_hit"] == "disk"))
            ):
                raise ValueError("invalid CAD mesh manifest")
            meshes = tuple(
                _mesh(arrays, f"body_{i}_", info["bodies"][i], key, count)
                for i, (key, count) in enumerate(groups)
            )
            return meshes, info
    except (ValueError, TypeError, KeyError, OSError, AttributeError, EOFError, BadZipFile, OverflowError):
        raise ViewerInputError("The CAD worker returned an invalid mesh archive") from None


def load_cad(data: bytes, ref: DisplayCadRefV2) -> tuple[ViewMesh, ...]:
    """Return meshes ordered by the public reference's groups (base for an ungrouped model)."""
    if not isinstance(data, bytes) or len(data) != ref.size_bytes or sha256(data).hexdigest() != ref.sha256:
        raise ViewerInputError("CAD bytes disagree with the catalog reference")
    request = ref.model_dump_json().encode() + b"\n" + data
    meshes, _ = _decode(_worker("--catalog-stdin", payload=request), ref)
    return meshes


def cad_view_scene(path: str | Path) -> ViewerScene:
    """Open one local CAD file in the native source frame, expressed in millimetres."""
    path = Path(path)
    source_format = local_cad_format(path)
    if source_format is None:
        raise ViewerInputError("Expected a STEP, STP, IGS or IGES file")
    cache = os.environ.get("OPENSCI_CAD_CACHE_DIR")
    options = ("--cache-dir", cache) if cache else ()
    meshes, info = _decode(_worker(*options, "--", str(path.absolute())))
    facts = {key: info[key] for key in ("source_unit", "source_sha256", "cache_hit")}
    facts["display_source"] = source_format
    notes = [{"code": "CAD_SOURCE", "text": f"Source unit: {info['source_unit']}. Display unit: mm."}]
    if "cache_warning" in info:
        facts["cache_warning"] = info["cache_warning"]
        notes.append({"code": "CAD_CACHE_WRITE_FAILED", "text": "The optional CAD mesh cache could not be written."})
    part = ViewPart("cad", "OTHER_SUPPORT", "CAD model", None, meshes, facts)
    lo, hi = part.bounds
    return ViewerScene(
        ASSEMBLY_VIEW, "CAD_SOURCE", "CAD model", (part,), (), (), lo, hi, lo, hi,
        identity={"source_sha256": info["source_sha256"]},
        notes=tuple(notes),
    )
