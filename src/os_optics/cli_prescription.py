"""``os-optics project import-prescription``: a lens prescription file -> Project-native optical models;
``os-optics project export-prescription``: a Project -> a sequential prescription file and its export report.

Prints the import as JSON (``os_optics.prescription.api``): the ``COMPOUND`` unit and its member models, the
materials and coatings they use, the suggested component and the import report. With ``--into PROJECT.json`` the import
is added to that Project (``--instance-id``, ``--pose``) and the updated Project is written to ``--out`` (or printed).
The CSV format is described in ``os_optics.prescription.csv_table``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .prescription import PRESCRIPTION_FORMATS, DEFAULT_MODEL_ID

USAGE_ERROR = 64
IMPORT_REFUSED = 65
EXPORT_REFUSED = 65
DESCRIPTION = (
    "Import a sequential lens prescription (a CSV surface table, format csv-surface-table/1) as Project-native optical models: one "
    "COMPOUND unit whose members are the physical elements (SURFACE_SEQUENCE) and aperture stops (APERTURE_STOP), with the "
    "materials and coatings they use. Glasses the file does not define are copied from the public optical catalog."
)


def register_project(project_commands: argparse._SubParsersAction) -> None:
    """Add ``os-optics project import-prescription``."""

    command = project_commands.add_parser(
        "import-prescription", help="import a lens prescription (CSV surface table) as Project-native optical models",
        description=DESCRIPTION,
        epilog="exit codes: 0 = imported, 65 = the prescription (or the Project) is refused (JSON problems on stdout), "
               "64 = usage error / unreadable or unwritable file")
    command.add_argument("file", help="the prescription file (e.g. lens.csv)")
    command.add_argument("--format", default=PRESCRIPTION_FORMATS[0], choices=list(PRESCRIPTION_FORMATS), help="the file's format")
    command.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="id of the imported unit; members are <id>-L1, <id>-STOP, ...")
    command.add_argument("--units", help="length unit to read the file in (mm, cm, m, in; default: the file's own units "
                         "directive, else mm); a file that states another unit is refused")
    command.add_argument("--wavelength-min-nm", help="the band the models are valid for (with --wavelength-max-nm)")
    command.add_argument("--wavelength-max-nm")
    command.add_argument("--glass-source", default="catalog", choices=["catalog", "inline"],
                         help="catalog: glasses the file does not define come from the public optical catalog; inline: only the file's own")
    command.add_argument("--catalog", help="use this public optical catalog JSON instead of the active release")
    command.add_argument("--ignore-column", action="append", default=[], metavar="NAME",
                         help="an extra column of the file the import does not read (repeatable); listed in report.ignored_columns")
    command.add_argument("--into", help="add the import to this Project JSON file")
    command.add_argument("--instance-id", help="with --into: the component's instance id (default: the model id)")
    command.add_argument("--pose", help="with --into: the component's pose, 'x,y,z' (mm) or 'x,y,z,w,qx,qy,qz' (position and unit quaternion)")
    command.add_argument("--out", help="with --into: write the updated Project here (default: include it in the printed result)")
    command.set_defaults(handler=_import)
    register_export(project_commands)


EXPORT_DESCRIPTION = (
    "Write a Project's optics as a sequential prescription file: zmx (zemax-zmx/1, a documented subset of the .zmx "
    "text format), seq (codev-seq/1, a documented subset of the CODE V-style .seq text format), csv (csv-surface-table/1, "
    "the engine's own CSV surface table, which states the optics without fields, wavelengths or system aperture) or "
    "surface-table-json (ordered rows including placed optics), agf (the table's glasses). The report says, per feature, EXACT, "
    "DEGRADED (a valid approximation and its consequence) or REFUSED (the file would change the optics: nothing is "
    "written), with a stable code. A .zmx, .seq or .csv file is opened again with the engine's own reader for that format "
    "(not an independent program) and every difference is reported."
)


def register_export(project_commands: argparse._SubParsersAction) -> None:
    """Add ``os-optics project export-prescription``."""

    from .prescription.export import FORMAT_ALIASES
    from .prescription.zmx_writer import GLASS_MODES

    command = project_commands.add_parser(
        "export-prescription", help="write a Project's optics as a sequential prescription (.zmx or .seq subset, CSV or JSON surface table, AGF glasses)",
        description=EXPORT_DESCRIPTION,
        epilog="exit codes: 0 = written (the report may say DEGRADED), 65 = refused (the report on stdout, no file written), "
               "64 = usage error / unreadable or unwritable file")
    command.add_argument("project", help="the Project JSON file")
    command.add_argument("--format", default="zmx", choices=list(dict.fromkeys([*FORMAT_ALIASES, *FORMAT_ALIASES.values()])), help="the file format")
    command.add_argument("--out", required=True, help="the prescription file to write (e.g. lens.zmx, lens.seq, lens.csv)")
    command.add_argument("--configuration", help="the single configuration to export")
    command.add_argument("--all-configurations", action="store_true",
                         help="write every zoom state in one .zmx and require matching optics on read-back")
    command.add_argument("--glass", default="name", choices=list(GLASS_MODES),
                         help="name: a public catalog glass is written as its catalogue name (default); model: every glass as the "
                              "format's own glass form (.zmx: a model glass n_d, V_d; .seq: a private index table; .csv: a "
                              "[materials] law)")
    command.add_argument("--report", help="also write the export report JSON here")
    command.add_argument("--catalog", help="use this public optical catalog JSON instead of the active release")
    command.add_argument("--no-read-back", action="store_true", help="do not reopen the written text with the engine's reader for the format")
    command.add_argument("--require-optical-match", action="store_true",
                         help="withhold a .zmx or .seq file unless the engine reopens the selected prescription with matching optics")
    command.set_defaults(handler=_export)


def _out(doc: object) -> None:
    print(json.dumps(doc, indent=2, ensure_ascii=True))


def _pose(text: str) -> dict | None:
    try:
        values = [float(v) for v in text.split(",")]
    except ValueError:
        return None
    if len(values) == 3:
        return {"position_mm": values, "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}
    if len(values) == 7:
        return {"position_mm": values[:3], "quaternion_wxyz": values[3:]}
    return None


def _import(args: argparse.Namespace) -> int:
    from .local import load_public_catalog
    from .prescription.api import import_prescription_json

    try:
        text = Path(args.file).read_bytes()
        into = json.loads(Path(args.into).read_bytes()) if args.into else None
        catalog_bytes = Path(args.catalog).read_bytes() if args.catalog else None
    except (OSError, ValueError) as exc:
        print(f"error: cannot read an input file: {exc}", file=sys.stderr)
        return USAGE_ERROR
    if (args.wavelength_min_nm is None) != (args.wavelength_max_nm is None):
        print("error: give both --wavelength-min-nm and --wavelength-max-nm", file=sys.stderr)
        return USAGE_ERROR
    if into is None and (args.instance_id or args.pose or args.out):
        print("error: --instance-id, --pose and --out need --into PROJECT.json", file=sys.stderr)
        return USAGE_ERROR
    options: dict = {"format": args.format, "model_id": args.model_id, "glass_source": args.glass_source}
    if args.units is not None:
        options["units"] = args.units
    if args.ignore_column:
        options["ignore_columns"] = list(args.ignore_column)
    if args.wavelength_min_nm is not None:
        options["wavelength_band_nm"] = {"min_nm": args.wavelength_min_nm, "max_nm": args.wavelength_max_nm}
    if into is not None:
        options["into"] = into
        if args.instance_id:
            options["instance_id"] = args.instance_id
        if args.pose:
            pose = _pose(args.pose)
            if pose is None:
                print("error: --pose is 'x,y,z' or 'x,y,z,w,qx,qy,qz'", file=sys.stderr)
                return USAGE_ERROR
            options["pose"] = pose

    def catalog():
        if catalog_bytes is not None:
            return load_public_catalog(catalog_bytes)
        return load_public_catalog()

    result = import_prescription_json(text, options, catalog=catalog)
    if not result["ok"]:
        _out(result)
        return IMPORT_REFUSED
    if args.out and "project" in result:
        try:
            Path(args.out).write_text(json.dumps(result["project"], indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"error: cannot write the Project: {exc}", file=sys.stderr)
            return USAGE_ERROR
        result = {**{k: v for k, v in result.items() if k != "project"}, "project_written": args.out}
    _out(result)
    return 0


def _same_file(a: str, b: str) -> bool:
    """Whether two paths name one file: the same resolved path (``..``, symlinks), or one existing file (hard links)."""

    first, second = Path(a), Path(b)
    if first.resolve() == second.resolve():
        return True
    try:
        return first.samefile(second)
    except OSError:  # either does not exist yet
        return False


def _colliding(args: argparse.Namespace) -> str | None:
    """The first pair of paths that would make one file overwrite another (an output over an input or both outputs on one
    file), or ``None``."""

    outputs = [("--out", args.out)] + ([("--report", args.report)] if args.report else [])
    others = outputs[1:] + [("PROJECT", args.project)] + ([("--catalog", args.catalog)] if args.catalog else [])
    for i, (name, path) in enumerate(outputs):
        for other, other_path in (others if i == 0 else others[1:]):
            if _same_file(path, other_path):
                return f"{name} and {other} name the same file ({path})"
    return None


def _export(args: argparse.Namespace) -> int:
    from .local import load_public_catalog
    from .prescription.export import export_prescription_json

    collision = _colliding(args)
    if collision is not None:  # refused before anything is read or written: no output overwrites another or an input
        print(f"error: {collision}; give each output its own path", file=sys.stderr)
        return USAGE_ERROR
    try:
        document = json.loads(Path(args.project).read_bytes())
        catalog_bytes = Path(args.catalog).read_bytes() if args.catalog else None
    except (OSError, ValueError) as exc:
        print(f"error: cannot read an input file: {exc}", file=sys.stderr)
        return USAGE_ERROR

    named = None
    if catalog_bytes is not None:  # a catalog the caller names must load: a glass is never renamed for a broken file
        try:
            named = load_public_catalog(catalog_bytes)
        except ValueError as exc:
            print(f"error: the catalog {args.catalog} cannot be used: {exc}", file=sys.stderr)
            return USAGE_ERROR

    def catalog():
        return named if named is not None else load_public_catalog()

    options = {"format": args.format, "glass": args.glass, "read_back": not args.no_read_back,
               "require_optical_match": args.require_optical_match, "all_configurations": args.all_configurations}
    if args.configuration:
        options["configuration_id"] = args.configuration
    result = export_prescription_json(document, options, catalog=catalog)
    report = result.get("report")
    try:  # the file first: a report on disk never states a write that failed
        if result.get("text") is not None:
            Path(args.out).write_text(result["text"], encoding="utf-8", newline="")
        if report is not None and args.report:
            Path(args.report).write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    except OSError as exc:
        print(f"error: cannot write the output: {exc}", file=sys.stderr)
        return USAGE_ERROR
    if not result["ok"]:
        _out({k: v for k, v in result.items() if k != "text"})
        return EXPORT_REFUSED
    _out({"ok": True, "format": result["format"], "written": args.out, "status": report["status"],
          "report": args.report or report})
    return 0
