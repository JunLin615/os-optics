"""The patterns a Project's modulators show: where a pattern file's bytes come from, and which patterns a lowering accepts.

A placed modulator (a component whose optical model -- declared or a catalog product's -- is a ``MODULATOR``) shows the
``modulator_pattern`` of its component (``design_catalog.modulator``): a ``UNIFORM`` value, or a ``FILE``: a NumPy ``.npy``
array beside the Project, bound by the SHA-256 of its bytes. The Engine request carries the pattern's digest, never the
array (``compile.engine_modulator_pattern``), so the Engine input hash, the Project hash and a run's freshness bind the
pattern's content; the arrays travel beside the request in a pattern store keyed by their SHA-256
(``LoweredProject.patterns``, the ``patterns`` of ``os_optics.evaluate``).

Where a ``FILE`` pattern's bytes come from (``pattern_bytes``), in this order:

1. the ``pattern_files`` a caller passes, ``{file name: bytes}`` (a JSON host's file map, a Python caller's mapping);
2. the file of that name in the pattern directory: the directory a caller names (``--pattern-dir`` of the command line),
   else the directory of the Project file when the Project was given as a path (``project_directory``).

Every check, run and evaluation of a Project reads them so, also those of a workspace and of a temperature sweep, and the
trace that excites a ``FLUORESCENCE`` / ``RAMAN`` sample while the Project is lowered. The paraxial, layout and solid analyses
read no pattern array themselves. The cavity analysis reads one only to trace a source to the cavity
(``injection.source_id``); without the file it says the source's light was not traced.

A run copies every ``FILE`` pattern into its run directory under its file name, beside ``project.json``
(``artifacts.py``): ``RUN/project.json`` reopens and reruns with its patterns.

What a lowering checks (``resolve_patterns``), each a ``LocalRunProblem`` at ``component <instance_id>``:

* ``MODULATOR_PATTERN_REQUIRED``: a modulator component that shows no pattern;
* ``MODULATOR_PATTERN_CONTENT_UNSUPPORTED``: a pattern on a component whose model is not a ``MODULATOR``, a content the
  mechanism does not show (``PATTERN_CONTENTS_BY_MECHANISM``), or drive levels (``LEVELS``) of a modulator that states no
  phase response at the wavelength of any of the Project's light sources;
* ``MODULATOR_PATTERN_MISSING``: a pattern file found neither among the given files nor in the pattern directory;
* ``MODULATOR_PATTERN_HASH_MISMATCH``: a pattern file whose bytes do not have the SHA-256 the Project states;
* ``MODULATOR_PATTERN_INVALID``: a pattern file name that differs from another pattern's only by case, or is a Windows
  device name (``CON.npy``, ``NUL.npy``, ...): a run directory holds every pattern file beside ``project.json`` on any file
  system; a pattern file that is no NumPy ``.npy`` array (read with ``allow_pickle=False``: never
  unpickled), whose shape is not ``(rows, columns)`` = ``(pixel_count[1], pixel_count[0])``, or whose values do not suit
  its content: finite floating-point phases (``PHASE_RAD``), integer drive levels ``0 <= level < levels`` of every phase
  response used (``LEVELS``: the responses at the sources' wavelengths), integer or boolean mirror states 0 / 1 (``BINARY``);
  and a uniform drive level outside those levels.

An accepted array is kept as a read-only ``float64`` array of shape ``(rows, columns)`` (``[row][column]``, row 0 at the
device's +Y: ``optics/modulator.py``) under its SHA-256.

An ``LCOS_PHASE`` pattern (uniform or a file) may state ``subpixel_fields``: the field it produces finer than one pixel, one
per wavelength (``design_catalog.modulator.SubpixelFieldV1``), each a ``.npy`` file found, named, bound and copied as a
pattern file is. Its array is refused (``MODULATOR_PATTERN_INVALID``) when ``optics.modulator.subpixel_problem`` refuses it
(a shape other than ``(rows s_y, columns s_x)`` or that and ``(2, 2)``, values that are not finite complex or real numbers,
a sample that is not passive) and, in its a-a form, when the modulator's phase response at its wavelength states a
reflection matrix (state each sample's whole matrix then). An accepted field is kept as a read-only ``complex128`` array
under its SHA-256.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from pathlib import Path, PurePath
from typing import Any

import numpy as np

from .._vendor.shared_contracts.design_catalog import PATTERN_CONTENTS_BY_MECHANISM, FilePatternV1, ModulatorModelV1
from .._vendor.shared_contracts.design_catalog.modulator import JONES_PASSIVITY_TOL
from ..optics.modulator import RESPONSE_WAVELENGTH_REL_TOL, subpixel_problem
from .errors import LocalRunErrorCode, LocalRunProblem

#: The kinds of NumPy array a pattern of each content may hold (``numpy.dtype.kind``): floating-point phases, integer drive
#: levels, integer or boolean mirror states.
PATTERN_DTYPE_KINDS = {"PHASE_RAD": frozenset("f"), "LEVELS": frozenset("iu"), "BINARY": frozenset("iub")}
#: What a JSON host's ``pattern_files`` is.
PATTERN_FILES_SHAPE = "pattern_files is a {file name: bytes} map of the Project's FILE modulator patterns"

PatternStore = Mapping[str, np.ndarray]
#: The names Windows keeps for its devices, with or without an extension: no pattern file may be named so.
WINDOWS_DEVICE_NAMES = frozenset({"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))})
#: The first bytes of every NumPy ``.npy`` file (``numpy.lib.format.MAGIC_PREFIX``).
NPY_MAGIC = b"\x93NUMPY"


def project_directory(project: Any) -> Path | None:
    """The directory of a Project given as a file path (``pathlib`` path, or a ``str`` that is not JSON text): where its
    ``FILE`` patterns are looked for by default. ``None`` for a Project given as a document, text or bytes."""

    if isinstance(project, PurePath) or (isinstance(project, str) and not project.lstrip().startswith(("{", "["))):
        return Path(project).parent
    return None


def pattern_bytes(file_name: str, files: Mapping[str, bytes] | None, directory: Path | str | None) -> bytes | None:
    """The bytes of the pattern file ``file_name``: the given ``files``' entry, else the plain file of that name in
    ``directory``; ``None`` when neither holds it."""

    if files is not None and file_name in files:
        return bytes(files[file_name])
    if directory is None:
        return None
    path = Path(directory) / file_name
    try:
        return path.read_bytes() if path.is_file() else None
    except OSError:
        return None


def _responses_used(element: Any, wavelengths_nm: Iterable[float]) -> tuple[Any, ...] | None:
    """The phase responses of a modulator element the light uses: those stated at a source wavelength (all of them when the
    Project has no source); ``None`` when it has sources and none of their wavelengths has a response."""

    (surface,) = element.surfaces
    responses = tuple(surface.interaction.responses or ())
    waves = tuple(wavelengths_nm)
    if not waves:
        return responses
    used = tuple(r for r in responses if any(abs(r.wavelength_nm - w) <= RESPONSE_WAVELENGTH_REL_TOL * r.wavelength_nm for w in waves))
    return used or None


def _levels(response: Any) -> int:
    return response.levels if response.kind == "linear" else len(response.phase_rad)


def pattern_array(data: bytes) -> np.ndarray:
    """The array of a ``.npy`` file's bytes (``ValueError``: no single NumPy array; never unpickled)."""

    from ..results.export import arrays_of  # (the one reader of .npy bytes; results imports the local runtime)

    if not data.startswith(NPY_MAGIC):
        raise ValueError("not an .npy file (it does not start with the NumPy .npy magic; an .npz archive is not a pattern)")
    arrays = arrays_of(data)
    if set(arrays) != {"array"}:
        raise ValueError("not an .npy file of one array")
    return arrays["array"]


def _file_name_problem(file_name: str, names: dict[str, str]) -> str | None:
    """Why the pattern file name ``file_name`` cannot be a file of every file system (``None``: it can), recording it in
    ``names`` (the names met so far by their case-folded form): a name that differs from another pattern's only by case
    (one file where the file system ignores case), or a device name of Windows (``CON``, ``NUL``, ``COM1``, ...)."""

    stem = file_name.split(".", 1)[0].upper()
    if stem in WINDOWS_DEVICE_NAMES:
        return (f"the pattern file name {file_name!r} is a device name on Windows, where it can be no file: give the pattern "
                "file another name")
    other = names.setdefault(file_name.casefold(), file_name)
    if other != file_name:
        return (f"the pattern file names {other!r} and {file_name!r} differ only by case: on a file system that ignores case they "
                "are one file (a run directory holds both beside project.json); give the patterns names that differ otherwise")
    return None


def _array_problem(array: np.ndarray, content: str, shape: tuple[int, int], levels: int | None) -> str | None:
    if array.ndim != 2 or tuple(array.shape) != shape:
        return f"its shape is {list(array.shape)}, the modulator's pixel array is {list(shape)} (rows, columns)"
    if array.dtype.kind not in PATTERN_DTYPE_KINDS[content]:
        wanted = {"PHASE_RAD": "floating-point phases", "LEVELS": "integer drive levels", "BINARY": "integer or boolean mirror states"}
        return f"a {content} pattern holds {wanted[content]}, not {array.dtype}"
    if content == "PHASE_RAD":
        with np.errstate(over="ignore"):  # (finite wider floats beyond the float64 range become inf where the array is kept)
            finite = bool(np.all(np.isfinite(np.asarray(array, dtype=np.float64))))
        if not finite:
            return "its phases are not all finite float64 values"
    if content == "BINARY" and array.dtype.kind != "b" and not bool(np.all((array == 0) | (array == 1))):
        return "its mirror states are not all 0 or 1"
    if content == "LEVELS" and array.size and levels is not None:
        low, high = int(array.min()), int(array.max())
        if low < 0 or high >= levels:
            return f"its drive levels run {low} .. {high}; the phase responses used take 0 .. {levels - 1}"
    return None


def resolve_patterns(project: Any, elements: Iterable[Any], wavelengths_nm: Iterable[float], *,
                     files: Mapping[str, bytes] | None = None, directory: Path | str | None = None,
                     require_files: bool = True) -> tuple[dict[str, np.ndarray], dict[str, bytes], list[LocalRunProblem]]:
    """Check the pattern of every compiled element of ``project`` (module docstring) and read its ``FILE`` patterns:
    ``(store, file_bytes, problems)`` -- the arrays by SHA-256, the files' bytes by file name, and a problem per component
    whose pattern is refused. ``require_files=False``: a pattern file found nowhere is not refused (an identity of the
    Project: the request binds the file by its SHA-256 alone); one that is found is checked."""

    waves = tuple(wavelengths_nm)
    by_id = {c.instance_id: c for c in project.components}
    store: dict[str, np.ndarray] = {}
    file_bytes: dict[str, bytes] = {}
    problems: list[LocalRunProblem] = []
    names: dict[str, str] = {}  # (the pattern file names met so far, by their case-folded form)

    def refuse(code: LocalRunErrorCode, message: str, where: str) -> None:
        problems.append(LocalRunProblem(code, message, where))

    for element in elements:
        component = by_id[element.instance_id]
        where = f"component {element.instance_id}"
        pattern = component.modulator_pattern
        model = element.model
        if not isinstance(model, ModulatorModelV1):
            if pattern is not None:
                refuse(LocalRunErrorCode.MODULATOR_PATTERN_CONTENT_UNSUPPORTED,
                       f"{element.identity.label} is a {element.model.model_kind} model, not a MODULATOR: it shows no modulator_pattern "
                       "(remove it, or place a modulator)", where)
            continue
        if pattern is None:
            refuse(LocalRunErrorCode.MODULATOR_PATTERN_REQUIRED,
                   f"{element.identity.label} is a {model.mechanism} modulator: its component states the pattern it shows "
                   "(modulator_pattern: a UNIFORM value, or a FILE .npy array beside the Project with its SHA-256)", where)
            continue
        allowed = PATTERN_CONTENTS_BY_MECHANISM[model.mechanism]
        if pattern.content not in allowed:
            refuse(LocalRunErrorCode.MODULATOR_PATTERN_CONTENT_UNSUPPORTED,
                   f"a {model.mechanism} modulator shows {' or '.join(sorted(allowed))} patterns, not {pattern.content}", where)
            continue
        levels = None
        if pattern.content == "LEVELS":
            used = _responses_used(element, waves)
            if not used:
                stated = ", ".join(f"{r.wavelength_nm:g}" for r in element.surfaces[0].interaction.responses or ()) or "none"
                refuse(LocalRunErrorCode.MODULATOR_PATTERN_CONTENT_UNSUPPORTED,
                       f"a LEVELS pattern needs the modulator's phase response at the light's wavelength: {element.identity.label} "
                       f"states responses at {stated} nm, the sources emit at {', '.join(f'{w:g}' for w in waves)} nm "
                       "(show PHASE_RAD values, or state the response)", where)
                continue
            levels = min(_levels(r) for r in used)
        for stated in pattern.subpixel_fields or ():
            why_field = _subpixel_problem(element, model, stated, names, files, directory, require_files, store, file_bytes)
            if why_field is not None:
                refuse(why_field[0], why_field[1], where)
        if not isinstance(pattern, FilePatternV1):
            if levels is not None and int(float(pattern.value)) >= levels:
                refuse(LocalRunErrorCode.MODULATOR_PATTERN_INVALID,
                       f"the uniform drive level {pattern.value} is outside 0 .. {levels - 1} of the phase responses used", where)
            continue
        why_name = _file_name_problem(pattern.file_name, names)
        if why_name is not None:
            refuse(LocalRunErrorCode.MODULATOR_PATTERN_INVALID, why_name, where)
            continue
        data = pattern_bytes(pattern.file_name, files, directory)
        if data is None and not require_files:
            continue
        if data is None:
            beside = "the given pattern files" if directory is None else f"the given pattern files or {Path(directory) / pattern.file_name}"
            refuse(LocalRunErrorCode.MODULATOR_PATTERN_MISSING,
                   f"the pattern file {pattern.file_name!r} is in none of {beside} (put it beside the Project, name its "
                   "directory, or pass its bytes)", where)
            continue
        digest = hashlib.sha256(data).hexdigest()
        if digest != pattern.sha256:
            refuse(LocalRunErrorCode.MODULATOR_PATTERN_HASH_MISMATCH,
                   f"the pattern file {pattern.file_name!r} has SHA-256 {digest}; the Project states {pattern.sha256}", where)
            continue
        try:
            array = pattern_array(data)
        except ValueError as exc:
            refuse(LocalRunErrorCode.MODULATOR_PATTERN_INVALID, f"the pattern file {pattern.file_name!r}: {exc}", where)
            continue
        shape = (model.pixel_count[1], model.pixel_count[0])
        why = _array_problem(array, pattern.content, shape, levels)
        if why is not None:
            refuse(LocalRunErrorCode.MODULATOR_PATTERN_INVALID, f"the pattern file {pattern.file_name!r}: {why}", where)
            continue
        file_bytes[pattern.file_name] = data
        if digest not in store:
            kept = np.array(array, dtype=np.float64)
            kept.setflags(write=False)
            store[digest] = kept
    return store, file_bytes, problems


def _subpixel_problem(element: Any, model: ModulatorModelV1, stated: Any, names: dict[str, str], files: Mapping[str, bytes] | None,
                      directory: Path | str | None, require_files: bool, store: dict[str, np.ndarray],
                      file_bytes: dict[str, bytes]) -> tuple[LocalRunErrorCode, str] | None:
    """Check and read one sub-pixel field of a pattern (module docstring): ``(code, message)`` when it is refused, else
    ``None`` with its array in ``store`` and its bytes in ``file_bytes`` (a file found nowhere with ``require_files`` false:
    neither)."""

    name = stated.file_name
    why_name = _file_name_problem(name, names)
    if why_name is not None:
        return LocalRunErrorCode.MODULATOR_PATTERN_INVALID, why_name
    data = pattern_bytes(name, files, directory)
    if data is None:
        if not require_files:
            return None
        beside = "the given pattern files" if directory is None else f"the given pattern files or {Path(directory) / name}"
        return (LocalRunErrorCode.MODULATOR_PATTERN_MISSING,
                f"the sub-pixel field file {name!r} is in none of {beside} (put it beside the Project, name its directory, or pass its bytes)")
    digest = hashlib.sha256(data).hexdigest()
    if digest != stated.sha256:
        return (LocalRunErrorCode.MODULATOR_PATTERN_HASH_MISMATCH,
                f"the sub-pixel field file {name!r} has SHA-256 {digest}; the Project states {stated.sha256}")
    try:
        array = pattern_array(data)
    except ValueError as exc:
        return LocalRunErrorCode.MODULATOR_PATTERN_INVALID, f"the sub-pixel field file {name!r}: {exc}"
    why = subpixel_problem(array, tuple(stated.oversampling), (model.pixel_count[0], model.pixel_count[1]), JONES_PASSIVITY_TOL)
    if why is None and array.ndim == 2:
        wavelength = float(stated.wavelength_nm)
        (surface,) = element.surfaces
        for response in surface.interaction.responses or ():
            if (abs(response.wavelength_nm - wavelength) <= RESPONSE_WAVELENGTH_REL_TOL * response.wavelength_nm
                    and getattr(response, "states_jones", False)):
                why = (f"it states the a-a element alone, and the modulator's phase response at {wavelength:g} nm states its reflection "
                       "matrix: state each sample's whole matrix (shape (rows s_y, columns s_x, 2, 2))")
    if why is not None:
        return LocalRunErrorCode.MODULATOR_PATTERN_INVALID, f"the sub-pixel field file {name!r}: {why}"
    file_bytes[name] = data
    if digest not in store:
        kept = np.array(array, dtype=np.complex128)
        kept.setflags(write=False)
        store[digest] = kept
    return None
