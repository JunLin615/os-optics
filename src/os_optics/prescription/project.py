"""Open a sequential prescription as an editable, standalone optical Project."""

from __future__ import annotations

import math
from dataclasses import replace
from decimal import Decimal, localcontext
from pathlib import Path

from pydantic import ValidationError

from .._vendor.shared_contracts.design_catalog.optical_catalog import DECIMAL_CONTEXT
from .._vendor.shared_contracts.optical_design import ProjectDocumentV2
from ..composition.rotation import norm, sub
from . import DESCRIPTION_MAX, PrescriptionImport, _contract_text, _import_models
from .aperture import follow_sequence, validate_aperture
from .csv_table import read_csv_surface_table
from .errors import PrescriptionErrorCode as E, PrescriptionImportError, ProblemList, SourceLocation, refuse
from .glass import UNKNOWN_GLASS, Catalog, CatalogSource, _Catalog
from .illumination import illumination
from .ir import ImportWarning, Prescription
from .len_reader import read_len
from .placement import Place, places
from .seq import read_seq
from .spaces import IMAGE_SPACE_END, OBJECT_SPACE_END, SPACE_ENDS
from .zmx import read_zmx
from .zmx_config import configuration_states

#: An image this far (mm) behind the last surface is virtual; nearer, it lies on it to rounding.
_IMAGE_BEHIND_MM = 1e-9
#: Less room (mm) than this around the image's centre is no image aperture; the trace then says what the light meets.
_IMAGE_ROOM_MIN_MM = 1e-3
#: How far (mm) back the light from an infinite object is followed, and the sides of the prism that stands for a leg's tube.
_OBJECT_AT_INFINITY_MM = 1e6
_TUBE_SIDES = 72
_READERS = {".zmx": read_zmx, ".seq": read_seq, ".len": read_len, ".csv": read_csv_surface_table}


def _text(path: Path) -> str:
    data = path.read_bytes()
    encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    try:
        return data.decode(encoding)
    except UnicodeDecodeError as exc:
        raise refuse(E.TEXT_INVALID, f"Cannot read {path.name} at byte {exc.start}. Save a text prescription as UTF-8 or UTF-16 with a byte-order mark.") from None


def _dot(a, b) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b) -> tuple[float, float, float]:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _tilted_image(rx: Prescription, imported: PrescriptionImport, details: dict) -> tuple[list[dict], list[str]]:
    """The image observation of a prescription whose light leaves the axis, and the sentence where none can record it."""

    at, image = places(rx)
    if image is None or rx.image is None:
        return [], []
    reversed_axis = sum(surface.is_mirror for surface in rx.surfaces) % 2 == 1
    physical = {label for member in details.values() for label in member["surfaces"]}
    last = next(place for surface, place in zip(reversed(rx.surfaces), reversed(at)) if surface.label in physical)
    axis = image.frame.axis
    ahead = _dot(axis, sub(image.vertex_mm, last.vertex_mm)) * (-1.0 if reversed_axis else 1.0)
    if ahead < -_IMAGE_BEHIND_MM:
        imported.report.setdefault("warnings", []).append(ImportWarning(
            "IMAGE_NOT_RECORDED", "the saved image is virtual (it lies behind the last surface along the light, so arrivals cannot be "
            "recorded on it); the optics are imported as written and no image plane is recorded -- add an observation plane where the "
            "image should form", rx.image).as_dict())
        return [], ["The saved image is virtual: it lies behind the last surface along the light, so no plane inside the prescription "
                    "records an arrival. Add an observation plane where the image should form."]
    pose = {"position_mm": image.vertex_mm, "quaternion_wxyz": image.frame.turned((0.0, 1.0, 0.0, 0.0) if reversed_axis else (1.0, 0.0, 0.0, 0.0))}
    observation = {"observation_id": "image", "pose": pose}
    if rx.image_semi_diameter_mm:
        observation["aperture"] = {"shape": "circle", "radius_mm": float(rx.image_semi_diameter_mm)}
    else:
        room = _image_room(rx, at, image, physical)
        if room is not None and room > _IMAGE_ROOM_MIN_MM:
            observation["aperture"] = {"shape": "circle", "radius_mm": room}
            imported.report.setdefault("warnings", []).append(ImportWarning(
                "IMAGE_APERTURE_BOUNDED", f"an earlier leg of the light passes the image plane {room:g} mm from its centre. The image observation "
                "is bounded to that radius so that it records the image alone and does not stand in the light's way; give it another "
                "aperture to see more of the plane", rx.image).as_dict())
    return [observation], []


def _image_room(rx: Prescription, at: list[Place], image: Place, physical: set[str]) -> float | None:
    """The radius (mm) about the image's centre that the light's earlier legs leave free; ``None`` when none comes near the plane.

    A leg is a tube between the centres of consecutive elements' clear apertures, as wide as the narrower of the two (the first
    comes from the object). It is cut with the plane as a prism of ``_TUBE_SIDES`` sides."""

    stands = [(place.frame.point(*(float(c) for c in surface.aperture_center_mm or (0, 0)), place.z_mm), float(surface.clear_semi_diameter_mm))
              for surface, place in zip(rx.surfaces, at) if surface.label in physical]
    finite = rx.object is not None and rx.object.distance_mm is not None and not rx.object.infinite
    start = (0.0, 0.0, -float(rx.object.distance_mm) if finite else -_OBJECT_AT_INFINITY_MM)  # type: ignore[union-attr, arg-type]
    legs = [(start, stands[0][0], stands[0][1]), *((a, b, min(ra, rb)) for (a, ra), (b, rb) in zip(stands, stands[1:]))]
    centre, normal = image.vertex_mm, image.frame.axis
    free = []
    for begin, end, wide in legs:
        step = sub(end, begin)
        length = norm(step)
        if length == 0.0:
            continue
        along = tuple(c / length for c in step)
        aside = _cross(along, min(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), key=lambda e: abs(_dot(e, along))))
        aside = tuple(c / norm(aside) for c in aside)
        other = _cross(along, aside)
        rel = sub(begin, centre)
        rims = [tuple(r + wide * (math.cos(turn) * a + math.sin(turn) * b) for r, a, b in zip(rel, aside, other))
                for turn in (2.0 * math.pi * k / _TUBE_SIDES for k in range(_TUBE_SIDES))]
        way = -_dot(rel, along)
        if 0.0 <= way <= length and norm(tuple(r + way * a for r, a in zip(rel, along))) <= wide:
            free.append(0.0)
            continue
        for one, two in zip(rims, (*rims[1:], rims[0])):
            side = (one, two, tuple(a + b for a, b in zip(two, step)), tuple(a + b for a, b in zip(one, step)))
            cuts = []
            for a, b in zip(side, (*side[1:], side[0])):
                low, high = _dot(a, normal), _dot(b, normal)
                if (low < 0.0) != (high < 0.0):
                    part = low / (low - high)
                    cuts.append(tuple(p + part * (q - p) for p, q in zip(a, b)))
            if len(cuts) == 2:
                free.append(_from_origin(*cuts))
    return min(free, default=None)


def _from_origin(a, b) -> float:
    """The distance of the origin from the segment between two points."""

    way = sub(b, a)
    square = _dot(way, way)
    nearest = min(max(-_dot(a, way) / square, 0.0), 1.0) if square else 0.0
    return norm(tuple(p + nearest * w for p, w in zip(a, way)))


def _source_losses(imported: PrescriptionImport) -> list[dict]:
    """Keep import-time losses separate from the later export of an edited Project."""
    losses = []
    for surface in imported.prescription.surfaces:
        if surface.comment:
            losses.append({"code": "COMMENT_LOST", "where": surface.location.describe() or surface.label,
                           "field": "comment", "detail": "The source surface comment is not editable in the Project."})
    models = {m.model_id: m.model for m in imported.optical_models}
    for member in imported.report["members"]:
        if member["model_kind"] != "SURFACE_SEQUENCE":
            continue
        model = models[member["model_id"]]
        for label, face in zip(member["surfaces"], model.surfaces):
            if label not in SPACE_ENDS and label != face.surface_id:
                losses.append({"code": "LABEL_RENUMBERED", "where": f"surface {label}", "field": "surface_id",
                               "detail": f"The imported surface is {member['member_id']}/{face.surface_id}."})
    for warning in imported.report["warnings"]:
        code = warning["code"]
        if not (code.endswith("_NOT_MODELLED") or code in {
            "COMMENT_LOST", "DUMMY_SURFACE", "FROZEN_SURFACE_SOLVE", "GLASS_SUBSTITUTED", "GLASS_OUTSIDE_CATALOGUES",
            "CONFIG_CELL_NOT_APPLIED", "PROFILE_EXTENT_AMBIGUOUS", "IMAGE_NOT_RECORDED", "FIELD_NOT_AIMED",
        }):
            continue
        location = SourceLocation(**warning.get("location", {}))
        losses.append({"code": code, "where": location.describe() or imported.prescription.source_format,
                       "field": location.column or location.section or "prescription", "detail": warning["message"]})
    return losses


def _standalone(imported: PrescriptionImport) -> ProjectDocumentV2:
    rx = imported.prescription
    for glass in imported.report["glasses"]:
        # Every glass that reached here resolved: [materials] defines it, a catalog record answers to it, or the source
        # states its index. A record that resolved outside the catalogues the file names is a substitution the import
        # already states (GLASS_OUTSIDE_CATALOGUES) -- the design is opened, not refused, because the geometry is what
        # the file says and the material is the one that answers to the name. Only a glass that resolved to nothing is
        # a refusal, and the resolver has already reported it.
        if not glass.get("material_id"):
            ref = next((m for m in rx.media if m.key == glass.get("written")), None)
            raise refuse(E.GLASS_UNKNOWN, f"Cannot identify glass {glass.get('written')!r}: no material answers to it in "
                         f"{' '.join(rx.glass_catalogs) or 'the catalog'}. Supply the matching catalog record.",
                         ref.location if ref else None)
    unit, *models = imported.optical_models
    components = []
    details = {member["member_id"]: member for member in imported.report["members"]}
    # A glass the file names but its catalogues do not publish under that maker is a substitution: the element says
    # which material was read, so a reader of the file sees it beside the surfaces it applies to.
    # Notes that belong to no single element but to the whole read (a conjugate the sequence cannot reach): they ride
    # on the last element so the saved file states them where the reader looks.
    carried: list[str] = []
    substituted: dict[str, list[str]] = {}
    guessed: set[str] = set()
    explicit: set[str] = set()
    across: dict[str, str] = {}  # a substitute of another maker than the file names (unknown_glass substitute_any_maker)
    renamed: dict[str, str] = {}
    for glass in imported.report["glasses"]:
        # Two ways a name reaches a different glass: it resolved outside the catalogue order the file names, or the
        # release publishes nothing under that name and the closest record stood in (``GLASS_SUBSTITUTED``).
        if glass.get("outside_catalogue_order") or glass.get("substituted_for"):
            if glass.get("substituted_for"):
                if glass.get("explicit_substitution"):
                    explicit.add(str(glass["written"]))
                else:
                    guessed.add(str(glass["written"]))
                if glass.get("cross_maker"):
                    across[str(glass["written"])] = str(glass.get("manufacturer") or "no stated maker")
            substituted.setdefault(str(glass["written"]), []).append(str(glass["material_id"]))
        elif glass.get("renamed_from"):
            # The maker reissued the designation under its current catalogue: the same glass, a current name.
            renamed.setdefault(str(glass["written"]), str(glass["material_id"]))
    for member in unit.model.members:
        detail = details[member.member_id]
        kind = detail["model_kind"]
        surfaces = [s for s in rx.surfaces if s.label in detail["surfaces"]]
        role = "aperture" if kind == "APERTURE_STOP" else "lens"
        if any(s.is_mirror for s in surfaces):
            role = "mirror"
        labels = ", ".join(label for label in detail["surfaces"] if label not in SPACE_ENDS)
        description = f"{rx.source_format} surfaces {labels}."
        for end, space in ((OBJECT_SPACE_END, "object"), (IMAGE_SPACE_END, "image")):
            if end in detail["surfaces"]:
                description += (f" It includes the {space} space of {imported.report[f'{space}_space_medium']}, closed by a plane face "
                                f"beyond the {space}.")
        for surface in surfaces:
            if surface.is_stop:
                description += f" Aperture stop at surface {surface.label}."
        for edge in detail.get("profiled_edges", ()):
            radius = edge["mechanical_semi_diameter_mm"]
            reach = edge["model_outline_radius_mm"]
            if radius is not None and radius != reach:
                description += (f" Surface {edge['surface']} has a source mechanical radius of {radius} mm. "
                                f"The model ends at {reach} mm. Check the outer flat land separately.")
        for warning in rx.warnings:
            if (warning.code == "PROFILE_EXTENT_AMBIGUOUS" and warning.location
                    and warning.location.surface in detail["surfaces"]):
                description += f" {warning.message}"
        solves = sorted({w.location.column for w in rx.warnings if w.code == "FROZEN_SURFACE_SOLVE" and w.location
                         and w.location.surface in detail["surfaces"]})
        if solves:
            description += f" {', '.join(solves)} imported at the saved numeric values."
        for surface in surfaces:
            if surface.material and surface.material.key in substituted:
                published = ", ".join(substituted[surface.material.key])
                if surface.material.key in explicit:
                    description += f" Glass {surface.material.key} explicitly replaced with {published} in the AGF mapping."
                elif surface.material.key in across:
                    description += (f" Glass {surface.material.key}: its maker publishes nothing close; opened with {published} "
                                    f"({across[surface.material.key]}), another maker's substitute.")
                elif surface.material.key in guessed:
                    description += (f" Glass {surface.material.key} is not published in the catalogues this file names; the "
                                    f"element is opened with {published}, the closest published glass. Replace it with a glass "
                                    "the catalogues give, or state this one in [materials].")
                else:
                    description += (f" Glass {surface.material.key} is read as {published}, which catalogues "
                                    f"{' '.join(rx.glass_catalogs)} do not give for that name (a substitution).")
            elif surface.material and surface.material.key in renamed:
                description += (f" Glass {surface.material.key} is read as {renamed[surface.material.key]}: the maker "
                                "reissued this designation under its current catalogue.")
        components.append({"instance_id": member.member_id, "optical_role": role,
                           "custom_part": {"custom_part_key": member.model_id, "description": description[:DESCRIPTION_MAX]},
                           "optical_model_id": member.model_id, "nominal_pose": member.pose})
    observations = []
    image_z = imported.report["image_plane_z_mm"]
    if rx.leaves_axis:
        observations, notes = _tilted_image(rx, imported, details)
        carried += notes
    elif image_z is not None:
        mirrors = [surface for surface in rx.surfaces if surface.is_mirror]
        reversed_axis = len(mirrors) % 2
        if len(mirrors) == 2 and Decimal(image_z) <= Decimal(details["M1"]["z_mm"]):
            raise refuse(E.UNSUPPORTED_FEATURE, "The image lies on an earlier reflection leg. A two-sided native observation "
                         "would record extra arrivals. Export a final image beyond the first mirror.", rx.image)
        physical = {label for member in details.values() for label in member["surfaces"]}
        distance = 0
        for surface in reversed(rx.surfaces):
            distance += surface.thickness_mm
            if surface.label in physical:
                break
        virtual = distance < 0 and not reversed_axis or distance > 0 and reversed_axis
        if virtual:
            # The saved image is virtual: the light leaves the last surface diverging, so there is no plane inside the
            # prescription where arrivals are recorded. The optics are complete without it -- the file is opened as
            # written and the reader is told to place the evaluation plane where the image should be.
            sentence = (f"The saved image at z={image_z} mm is virtual: the light leaves the last surface diverging, so "
                        "no plane inside the prescription records an arrival. Add an observation plane where the image "
                        "should form.")
            imported.report.setdefault("warnings", []).append(ImportWarning(
                "IMAGE_NOT_RECORDED", f"the saved image at z={image_z} mm is virtual (the light leaves the last surface "
                f"diverging, so arrivals cannot be recorded on it); the optics are imported as written and no image plane "
                "is recorded -- add an observation plane where the image should form", rx.image).as_dict())
            carried.append(sentence)
        image = None if virtual else {"observation_id": "image", "pose": {"position_mm": [0, 0, float(image_z)],
                 "quaternion_wxyz": [0, 1, 0, 0] if reversed_axis else [1, 0, 0, 0]}}
        if image is not None:
            if rx.image_semi_diameter_mm:
                image["aperture"] = {"shape": "circle", "radius_mm": float(rx.image_semi_diameter_mm)}
            observations.append(image)
    if medium := imported.report.get("image_space_medium"):
        # (the light ends on the image: the face that closes the image space is not part of the design)
        observations = [{**item, "medium": medium, "absorbing": True} for item in observations]
    probes, aperture = illumination(imported)
    if carried:
        lens = next((c for c in reversed(components) if c["optical_role"] != "aperture"), None) or components[-1]
        lens["custom_part"]["description"] = f"{lens['custom_part']['description']} {' '.join(carried)}"[:DESCRIPTION_MAX]
    payload = {
        "schema": "opensci.project", "project_schema_version": "2.0", "design_intent": "OPTICAL_SYSTEM",
        "components": [*probes, *components], "optical_models": models, "model_materials": imported.model_materials or None,
        "model_coatings": imported.model_coatings or None, "environment": imported.environment, "observations": observations,
        "system_aperture": aperture,
    }
    if losses := _source_losses(imported):
        payload["prescription_import_losses"] = losses
    project = ProjectDocumentV2.model_validate(payload)
    if rx.leaves_axis:
        follow_sequence(project, imported)
    vignetting = validate_aperture(project, imported)
    if vignetting is None:
        return project
    # The declared aperture is wider than the design: the surfaces stay as written and the element that clips the
    # marginal ray says so, where a reader of the file sees it (the import report states it with its source location).
    member, sentence = vignetting
    for component in payload["components"]:
        if component["instance_id"] == member:
            part = component["custom_part"]
            part["description"] = f"{part['description']} {sentence}"[:DESCRIPTION_MAX]
    return ProjectDocumentV2.model_validate(payload)


def _configuration(base: ProjectDocumentV2, state: ProjectDocumentV2, imported: PrescriptionImport, number: int) -> dict:
    # The reader accepts changes to spacings, fields and system aperture. A spacing inside a
    # glass element would change a surface model, beyond the native pose override.
    rx = imported.prescription
    originals = {model.model_id: model.model for model in base.optical_models}
    details = {member["model_id"]: member for member in imported.report["members"]}
    if originals.keys() != details.keys():
        raise refuse(E.UNSUPPORTED_FEATURE, "The number or grouping of elements changes. Export this state separately.",
                     SourceLocation(configuration=number))
    for current in state.optical_models:
        if originals[current.model_id] != current.model:
            member = details[current.model_id]
            surface = next(label for label in member["surfaces"] if label not in SPACE_ENDS)
            where = next(s.location for s in rx.surfaces if s.label == surface)
            raise refuse(E.UNSUPPORTED_FEATURE, f"The element at surfaces {', '.join(member['surfaces'])} changes shape or aperture. "
                         "Export this state as a separate prescription, or use a spacing between optical elements.",
                         replace(where, configuration=number))
    component_poses, source_models = [], []
    for original, current in zip(base.components, state.components, strict=True):
        if original.nominal_pose != current.nominal_pose:
            component_poses.append({"instance_id": current.instance_id, "nominal_pose": current.nominal_pose})
        if original.source_model != current.source_model:
            source_models.append({"instance_id": current.instance_id, "source_model": current.source_model})
    if len(base.observations) != len(state.observations):
        raise refuse(E.UNSUPPORTED_FEATURE, "The state changes between a finite and an infinite image. Export it separately.",
                     replace(rx.image, configuration=number))
    observation_poses = []
    for original, current in zip(base.observations, state.observations):
        if original.aperture != current.aperture:
            raise refuse(E.UNSUPPORTED_FEATURE, "The physical image aperture changes between states. Export this state separately.",
                         replace(rx.image, configuration=number))
        if original.pose != current.pose:
            observation_poses.append({"observation_id": current.observation_id, "pose": current.pose})
    label = f"Configuration {number}"
    if rx.entrance_pupil_diameter_mm is not None:
        label += f", entrance pupil {rx.entrance_pupil_diameter_mm:g} mm"
    elif rx.image_f_number is not None:
        label += f", f/{rx.image_f_number:g}"
    elif rx.object_na is not None:
        label += f", object NA {rx.object_na:g}"
    return {"configuration_id": f"config-{number}", "label": label,
            "component_poses": component_poses, "source_models": source_models, "observation_poses": observation_poses,
            **({"system_aperture": state.system_aperture} if state.system_aperture != base.system_aperture else {})}


def _check_options(unknown_glass: str, require_full_rims: bool) -> None:
    if unknown_glass not in UNKNOWN_GLASS:
        raise refuse(E.OPTIONS_INVALID, f"unknown_glass must be one of {', '.join(UNKNOWN_GLASS)}, got {unknown_glass!r}")
    if not isinstance(require_full_rims, bool):
        raise refuse(E.OPTIONS_INVALID, "require_full_rims must be true or false")


def _project_state(rx: Prescription, catalog, unknown_glass: str, require_full_rims: bool):
    # Parsed prescriptions bypass import_prescription. Keep the same precision while building their models and Project.
    with localcontext(DECIMAL_CONTEXT):
        imported = _import_models(rx, catalog=catalog, unknown_glass=unknown_glass)
        if require_full_rims:
            problems = ProblemList()
            for warning in imported.report["warnings"]:
                if warning["code"] in {"MECHANICAL_RIM_NOT_MODELLED", "PROFILE_EXTENT_AMBIGUOUS"}:
                    problems.add(E.UNSUPPORTED_FEATURE, warning["message"], SourceLocation(**warning["location"]))
            problems.raise_if_any()
        return _standalone(imported), imported


def project_from_prescription(rx: Prescription, *, catalog: Catalog | CatalogSource | None = None,
                              unknown_glass: str = "refuse", report: dict | None = None,
                              require_full_rims: bool = False) -> ProjectDocumentV2:
    """Lower a single, already parsed millimetre prescription with the file reader's checks and report.

    A format adapter supplies a complete ``Prescription``, including source locations and the source digest. Its
    inline material definitions are used first. No catalog is loaded unless supplied explicitly. By default an
    unknown glass is refused. Set ``require_full_rims`` to refuse changes to a declared mechanical outline or
    an ambiguous profile extent in a ZMX file.
    """
    _check_options(unknown_glass, require_full_rims)
    if not isinstance(rx, Prescription) or not rx.surfaces:
        raise refuse(E.SURFACE_ORDER_INVALID, "supply a Prescription with at least one optical surface")
    for surface in rx.surfaces[:-1]:
        if surface.thickness_mm is None:
            raise refuse(E.THICKNESS_INVALID, "an interior surface needs a finite spacing", surface.location)
    try:
        project, imported = _project_state(rx, catalog, unknown_glass, require_full_rims)
    except ValidationError as exc:
        raise refuse(E.PROJECT_INVALID, f"Cannot construct the optical Project. {_contract_text(exc)}") from None
    if report is not None:
        report.update(imported.report)
    return project


def read_prescription_project(path: str | Path, *, catalog: Catalog | CatalogSource | None = None,
                             unknown_glass: str = "substitute", report: dict | None = None,
                             require_full_rims: bool = False) -> ProjectDocumentV2:
    """Read a supported file, resolving named glasses once. Save the returned Project with ``project.payload()``.

    ``catalog`` may be a public catalog, an explicit local AGF selection or a callable that loads one.
    The AGF path requires exact record selection or explicit substitutions. By default the active local catalog is used
    when a glass needs it. ``PrescriptionImportError.problems`` locates unsupported features in the input.

    ``unknown_glass`` decides what happens to a material the catalog does not publish and the file does not define:
    ``"substitute"`` (the default) opens the element with the closest published designation and reports
    ``GLASS_SUBSTITUTED``, so a layout is never lost over a material name; ``"refuse"`` states ``GLASS_UNKNOWN`` and
    stops, for a caller that needs the specified glass or nothing. A maker the file names is kept: ``"substitute"`` lets
    only that maker's glass stand in (``GLASS_UNKNOWN`` when it has none), and ``"substitute_any_maker"`` also lets the
    closest glass of another maker stand in, reported as a cross-maker substitution.

    ``report``: a dict the reader fills with the import report of the active state -- every warning it raised (with its
    source location), how each glass resolved, and the members. The Project keeps located conversion losses in
    ``prescription_import_losses``. Keep this report for other warnings and the complete material resolution.

    ``require_full_rims=True`` refuses a mechanical outline the native surface sequence cannot preserve and
    ambiguous ZMX profile extents. Otherwise the report locates each affected surface with
    ``MECHANICAL_RIM_NOT_MODELLED`` or ``PROFILE_EXTENT_AMBIGUOUS``.
    """
    _check_options(unknown_glass, require_full_rims)
    path = Path(path)
    extension = path.suffix.lower()
    reader = _READERS.get(extension)
    if reader is None:
        if extension == ".zda":
            message = f"Open the matching {path.with_suffix('.zmx').name} prescription beside this session file."
        elif extension == ".zar":
            message = "Restore the archive and open its text .zmx prescription with its referenced material catalog."
        else:
            message = f"Export a sequential text prescription as {', '.join(_READERS)} to open {path.name}."
        raise refuse(E.FORMAT_UNSUPPORTED, message)
    if catalog is None:
        from ..local.catalog import load_public_catalog
        catalog = load_public_catalog
    # All configurations of this file resolve against the same lazily loaded release and name index.
    materials = _Catalog(catalog, "catalog")
    return _read_project_text(_text(path), extension, materials, unknown_glass, require_full_rims, report)


def _read_project_text(text, extension, materials, unknown_glass, require_full_rims=False, report=None):
    """Same configuration expansion, lowering and validation for a file and for export read-back."""
    reader = _READERS[extension]
    aperture_locations: dict[int, SourceLocation] = {}
    notes: list[tuple[str, str, SourceLocation]] = []
    active, texts = (configuration_states(text, aperture_locations=aperture_locations, notes=notes)
                     if extension == ".zmx" else (1, [text]))
    dropped = tuple(ImportWarning(code, message, location) for code, message, location in notes)
    states = []
    for number, state_text in enumerate(texts, 1):
        try:
            rx = reader(state_text)
            if number in aperture_locations:
                rx = replace(rx, aperture_location=aperture_locations[number])
            if dropped:
                rx = replace(rx, warnings=rx.warnings + dropped)
            states.append(_project_state(rx, materials, unknown_glass, require_full_rims))
        except PrescriptionImportError as exc:
            if len(texts) == 1:
                raise
            raise PrescriptionImportError([replace(p, location=replace(p.location or SourceLocation(), configuration=number))
                                           for p in exc.problems]) from None
        except ValidationError as exc:
            raise refuse(E.PROJECT_INVALID, f"Cannot construct the optical Project. {_contract_text(exc)}",
                         SourceLocation(configuration=number) if len(texts) > 1 else None) from None
    base, imported_active = states[active - 1]
    if report is not None:
        report.update(imported_active.report)
    if len(states) == 1:
        return base
    configurations = [_configuration(base, state, imported, n) for n, (state, imported) in enumerate(states, 1)]
    payload = {**base.payload(), "configurations": configurations}
    # Keep warnings unique to non-active configurations, too. Shared file records need only one entry.
    by_loss = {}
    for n, (state, _) in enumerate(states, 1):
        for loss in state.prescription_import_losses or ():
            by_loss.setdefault(loss, set()).add(n)
    losses = []
    for loss, numbers in by_loss.items():
        item = loss.model_dump()
        if len(numbers) != len(states):
            item["where"] = f"configurations {', '.join(map(str, sorted(numbers)))}, {loss.where}"
        losses.append(item)
    if losses:
        payload["prescription_import_losses"] = losses
    return ProjectDocumentV2.model_validate(payload)
