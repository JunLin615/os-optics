"""Editable native Gaussian alignment probes for a standalone sequential prescription."""

from __future__ import annotations

import math
from decimal import Decimal
from typing import TYPE_CHECKING

from .._vendor.shared_contracts.common.decimal_string import canonical_decimal
from .._vendor.shared_contracts.design_catalog.material_physics import STANDARD_TEMPERATURE_C
from ..composition.rotation import QUARTER_TURN_DEG, Vector, cos_sin_deg, norm, normalize_quaternion, sub
from ..units import NM_TO_MM
from .chief import aim, can_follow
from .errors import ImportWarning, PrescriptionErrorCode as E, SourceLocation, refuse
from .ir import IrSurface, Prescription
from .placement import places
from .spaces import launch_distance_mm

if TYPE_CHECKING:
    from . import PrescriptionImport


# The prescription describes design fields and relative spectral weights. Optical power is a probe setting.
FIELD_MERIT_WEIGHT = "field_merit_weight"
_PROBE_POWER_W = Decimal('0.001')
_DEFAULT_PROBE_WAVELENGTH_NM = Decimal(550)
# The collimated Gaussian probe waist samples 4% of the clear pupil radius.
_PUPIL_TO_PROBE_WAIST_RATIO = 25.0
#: The axial ray meets a surface at its vertex within this (mm; files round decentres), and along its axis within this cosine.
_ON_AXIS_MM = 1e-6
_ON_AXIS_COS = 1e-12


def _spectrum(imported: PrescriptionImport) -> tuple[float, dict, str]:
    rx = imported.prescription
    location = rx.wavelength_location or SourceLocation(section="wavelengths")
    band = imported.report["wavelength_band_nm"]
    bounds = (Decimal(band["min_nm"]), Decimal(band["max_nm"])) if band else None
    waves = rx.wavelengths_nm
    if not waves:
        wave = _DEFAULT_PROBE_WAVELENGTH_NM
        if bounds:
            wave = max(bounds[0], min(wave, bounds[1]))
        waves = (wave,)
    if not 0 <= rx.primary_wavelength_index < len(waves):
        raise refuse(E.VALUE_INVALID, "the primary wavelength must name a declared line", location)
    primary = waves[rx.primary_wavelength_index]
    weights = rx.wavelength_weights or (Decimal(1),) * len(waves)
    if len(weights) != len(waves) or any(w < 0 for w in weights) or not any(weights):
        raise refuse(E.VALUE_INVALID, "give each wavelength a nonnegative weight and at least one positive weight", location)
    lines: dict[float, Decimal] = {}
    for wave, weight in zip(waves, weights, strict=True):
        if wave <= 0:
            raise refuse(E.VALUE_INVALID, f"the probe wavelength {wave} nm must be positive", location)
        if bounds and (weight or wave == primary) and not bounds[0] <= wave <= bounds[1]:
            raise refuse(E.MATERIAL_OUTSIDE_BAND, f"the probe wavelength {wave} nm lies outside the supported band {bounds[0]} to {bounds[1]} nm", location)
        if weight:
            key = float(wave)
            lines[key] = lines.get(key, Decimal(0)) + weight
    total = sum(lines.values())
    emission = [{"wavelength_nm": wave, "power_w": float(_PROBE_POWER_W * w / total)} for wave, w in lines.items()]
    if any(line["power_w"] <= 0 for line in emission):
        raise refuse(E.VALUE_INVALID, "the relative spectral weights exceed the native source power range", location)
    model = emission[0] if len(emission) == 1 else {"spectral_lines": emission}
    note = f"Primary wavelength {primary:g} nm in vacuum." if rx.wavelengths_nm else f"Assumed probe wavelength {primary:g} nm in vacuum."
    return float(primary), model, note


def _curvature(s: IrSurface, axis: str) -> float:
    if s.linear_sag or s.sag and s.sag.kind not in {"BICONIC", "TOROIDAL", "XY_POLYNOMIAL"}:
        raise refuse(E.UNSUPPORTED_FEATURE, "cannot determine the entrance pupil through this surface profile", s.location)
    radius = s.radius_mm
    if s.cylinder_axis == axis:
        return 0.0
    extra = Decimal(0)
    if s.sag and s.sag.kind == "XY_POLYNOMIAL":
        terms = {(x, y): value for x, y, value in s.sag.terms}
        if terms.get((1, 1)):
            raise refuse(E.UNSUPPORTED_FEATURE, "the XY cross term couples the two entrance-pupil sections", s.location)
        power = (2, 0) if axis == "X" else (0, 2)
        extra = 2 * terms.get(power, Decimal(0)) / s.sag.normalization_radius_mm**2
    elif s.sag:
        radius = s.sag.radius_y_mm if axis == "Y" else (
            s.sag.radius_x_mm if s.sag.kind == "BICONIC" else s.sag.radius_of_rotation_mm)
        if s.sag.kind == "TOROIDAL" and axis == "Y" and s.sag.y_terms:
            extra = 2 * s.sag.y_terms[0]
    return (1.0 / float(radius) if radius else 0.0) + float(extra)


def _spacings(rx: Prescription, stop_index: int) -> tuple[float, list[float], bool]:
    """The way of the axial ray to the stop: the distance from the unit's origin to the first vertex, and from each row up to
    the stop to the next (negative after an odd number of mirrors, as the signed spacings of a coaxial file); and whether
    the paraxial transfer over it is exact.

    With coordinate breaks the distances are those between the vertices. The transfer is exact when the axial ray meets each
    optical surface at its vertex and, unless that surface is a plane mirror, along its axis: a tilted or decentred lens or
    curved mirror before the stop images the stop astigmatically and shifts its pupil."""

    if not rx.has_breaks:
        return 0.0, [float(s.thickness_mm) for s in rx.surfaces[:stop_index]], True  # type: ignore[arg-type]
    at, _image = places(rx)
    exact, sign = True, 1.0
    here, along = (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)
    ways = [0.0] * (stop_index + 1)  # [0]: to the first optical row; [i + 1]: from row i on
    slot, glass = 0, False
    for i, (surface, place) in enumerate(zip(rx.surfaces[:stop_index + 1], at)):
        optical = surface.is_mirror or glass or surface.material is not None
        if not optical and i < stop_index:
            continue
        step = sub(place.vertex_mm, here)
        length = norm(step)
        travelled = sum(a * b for a, b in zip(step, along))
        exact = exact and travelled >= -_ON_AXIS_MM and norm(sub(step, tuple(travelled * c for c in along))) <= _ON_AXIS_MM
        axis = place.frame.axis
        cosine = sum(a * b for a, b in zip(along, axis))
        if optical and not (surface.is_mirror and surface.is_plane):
            exact = exact and 1.0 - abs(cosine) <= _ON_AXIS_COS
        ways[slot] = sign * math.copysign(length, travelled)
        here, slot, glass = place.vertex_mm, i + 1, surface.material is not None
        if surface.is_mirror:
            along = sub(along, tuple(2.0 * cosine * c for c in axis))
            sign = -sign
    return ways[0], ways[1:], exact


def _indices(imported: PrescriptionImport, stop_index: int, primary: float) -> list[float]:
    """The refractive index ahead of each row up to the stop, evaluated as the native trace does (including the atmospheric and
    thermal reference)."""

    from ..config import DEFAULT_NUMERICAL_CONFIG
    from ..local.compile import engine_material, environment_air, surrounding_index
    from ..optics.materials.index import build_evaluator

    rx = imported.prescription
    resolved = {g["written"]: g["material_id"] for g in imported.report["glasses"]}
    materials = {m.material_id: m for m in imported.model_materials}
    try:
        n_air = surrounding_index(environment_air(imported.environment), primary)
    except ValueError as exc:
        raise refuse(E.MATERIAL_OUTSIDE_BAND, str(exc), rx.wavelength_location or SourceLocation(section="wavelengths")) from None
    indices = []
    cache = {"VACUUM": 1.0}
    media = [rx.object_medium]
    for surface in rx.surfaces[:stop_index]:
        media.append(media[-1] if surface.is_mirror else surface.material)
    for ref in media:
        if ref is None:
            indices.append(n_air)
            continue
        material_id = resolved.get(ref.key, ref.name.upper())
        if material_id not in cache:
            temperature = float(imported.environment.temperature_c) if imported.environment else float(STANDARD_TEMPERATURE_C)
            evaluator = build_evaluator(engine_material(materials[material_id], temperature_c=temperature), DEFAULT_NUMERICAL_CONFIG, temperature)
            value, issue = evaluator.index(primary)
            if value is None:
                raise refuse(E.MATERIAL_INVALID, issue.message if issue else f"no index for {ref.key} at {primary} nm", ref.location)
            cache[material_id] = value
        indices.append(cache[material_id])
    return indices


def _diffractive_power(s: IrSurface, primary: float) -> float:
    """The paraxial power ``-m lambda A_1 / (pi R^2)`` of a surface's diffractive phase (1/mm)."""
    phase = s.diffractive
    if phase is None:
        return 0.0
    return -phase.order * (primary * NM_TO_MM / math.pi) * float(phase.coefficients_rad[0]) / float(phase.normalization_radius_mm)**2


def _stop_transfer(rx: Prescription, stop_index: int, indices: list[float], lead: float,
                   spacings: list[float], primary: float) -> list[tuple[float, float]]:
    """Coefficients A, B for each section: stop-plane height = A * first-vertex-plane height + B * incident slope.

    Back-propagate that linear functional through each preceding gap and refracting interface. B/A is the signed
    entrance-pupil position in mm.
    """
    before_stop = rx.surfaces[:stop_index]
    result = []
    for axis in ("X", "Y"):
        a, b = 1.0, 0.0
        for i in reversed(range(stop_index)):
            s = before_stop[i]
            b += a * spacings[i]
            if s.is_mirror:
                # With u = dy/dz in the fixed frame, reflection gives u_out = -u_in - 2*c*y.
                a -= 2 * b * _curvature(s, axis)
                b = -b
            elif indices[i] != indices[i + 1] or s.diffractive is not None:
                b /= indices[i + 1]
                a -= b * ((indices[i + 1] - indices[i]) * _curvature(s, axis) + _diffractive_power(s, primary))
                b *= indices[i]
        b += a * lead
        result.append((a, b))
    return result


def _slope(angle: Decimal, location: SourceLocation) -> float:
    if not -QUARTER_TURN_DEG < angle < QUARTER_TURN_DEG:
        raise refuse(E.UNSUPPORTED_FEATURE, f"angular field {angle} degrees does not propagate towards increasing z", location)
    # Reduce the unsigned angle so tiny negative slopes retain the same precision as positive ones.
    c, s = cos_sin_deg(float(abs(angle)))
    if c == 0.0:
        raise refuse(E.UNSUPPORTED_FEATURE, f"angular field {angle} degrees is at grazing incidence at native precision", location)
    return (-s if angle < 0 else s) / c


def _native_stop(imported: PrescriptionImport, stop: IrSurface) -> tuple[str | None, float]:
    """Use the physical opening for both the pupil and the probe, including a merged cemented face."""
    if not stop.is_stop:
        return None, float(stop.clear_semi_diameter_mm)
    # On a return leg the member's labels and faces are both in physical +Z order.
    for member, declared in zip(imported.report["members"], imported.optical_models[1:], strict=True):
        if stop.label == member.get("return_surface"):
            return f"{member['member_id']}/S1", float(stop.clear_semi_diameter_mm)
        if stop.label not in member["surfaces"]:
            continue
        if member["model_kind"] == "APERTURE_STOP":
            opening = declared.model.opening_radius_mm or min(map(Decimal, declared.model.opening_half_widths_mm))
            return f"{member['member_id']}/stop", float(opening)
        face = declared.model.surfaces[member["surfaces"].index(stop.label)]
        clear = face.clear_radius_mm if face.clear_radius_mm is not None else min(map(Decimal, face.clear_half_widths_mm))
        return f"{member['member_id']}/{face.surface_id}", float(clear)
    raise refuse(E.SURFACE_ORDER_INVALID, "the marked stop has no physical surface", stop.location)


def _system_aperture(imported: PrescriptionImport, stop: IrSurface, stop_id: str | None,
                     transfer: list[tuple[float, float]], primary: float, finite: bool, clear: float) -> dict | None:
    rx = imported.prescription
    location = rx.aperture_location or stop.location
    if rx.entrance_pupil_diameter_mm is not None:
        definition = {"kind": "ENTRANCE_PUPIL_DIAMETER", "value": float(rx.entrance_pupil_diameter_mm)}
    elif rx.image_f_number is not None:
        definition = {"kind": "IMAGE_F_NUMBER", "value": float(rx.image_f_number)}
    elif rx.object_na is not None:
        if not finite:
            raise refuse(E.UNSUPPORTED_FEATURE, "Object-space NA requires a finite object. Supply an entrance pupil diameter "
                         "for a collimated object.", location)
        definition = {"kind": "OBJECT_NA", "value": float(rx.object_na)}
    elif stop_id is not None:
        definition = {"kind": "FLOAT_BY_STOP", "stop_surface_id": stop_id}
    elif rx.aperture_location is not None:
        raise refuse(E.FIELD_MISSING, "Float by stop requires a marked stop surface. Mark its physical aperture "
                     "or supply an entrance pupil diameter.", location)
    else:
        return None

    (ax, bx), (ay, by) = transfer
    if not ax or not ay:
        raise refuse(E.UNSUPPORTED_FEATURE, "The entrance pupil lies at infinity. Export a finite entrance pupil "
                     "or explicitly sampled rays.", location)
    pupil_z = bx / ax
    if not math.isfinite(pupil_z) or not math.isclose(pupil_z, by / ay):
        raise refuse(E.UNSUPPORTED_FEATURE, "The two sections have different or nonfinite entrance pupil positions. "
                     "A circular pupil requires one finite plane.", location)
    if definition["kind"] == "FLOAT_BY_STOP":
        if not math.isclose(abs(ax), abs(ay)):
            raise refuse(E.UNSUPPORTED_FEATURE, "The entrance optics image the stop as an ellipse. "
                         "The Project sampler requires a circular pupil.", location)
        if rx.object_medium is not None:
            # (the Project projects a floating stop into air: in another medium the pupil is stated as it is now)
            definition = {"kind": "ENTRANCE_PUPIL_DIAMETER", "value": 2.0 * clear / abs(ax), "entrance_pupil_z_mm": pupil_z}
    else:
        definition["entrance_pupil_z_mm"] = pupil_z
    return {**definition, "object_conjugate": "FINITE" if finite else "INFINITE", "primary_wavelength_nm": primary}


def illumination(imported: PrescriptionImport) -> tuple[list[dict], dict | None]:
    """One alignment probe per field and its shared primary-wavelength entrance pupil in the first-vertex frame."""
    rx = imported.prescription
    primary, emission, spectrum_note = _spectrum(imported)
    fields = rx.fields or ((Decimal(0), Decimal(0)),)
    finite = rx.object is not None and rx.object.distance_mm is not None and not rx.object.infinite
    if finite and rx.object.distance_mm <= 0:
        raise refuse(E.UNSUPPORTED_FEATURE, "a source waist on or behind the first vertex cannot launch a real finite-object probe", rx.object.location)
    field_loc = rx.field_location or SourceLocation(section="fields")
    off_axis = any(x or y for x, y in fields)
    if off_axis and (rx.field_type not in {"angle", "height"} or rx.field_type == "height" and not finite):
        raise refuse(E.UNSUPPORTED_FEATURE, f"off-axis field type {rx.field_type!r} needs an object-space angle or a height at a finite real object", field_loc)

    stop_index = next((i for i, s in enumerate(rx.surfaces) if s.is_stop), 0)
    stop = rx.surfaces[stop_index]
    stop_id, clear = _native_stop(imported, stop)
    hole = float(stop.hole_radius_mm or 0)
    target = ((clear + hole) / 2 if hole else 0.0, 0.0)
    if stop.aperture_center_mm:
        target = tuple(float(c) for c in stop.aperture_center_mm)  # the light that passes goes through the section
    lead, spacings, exact = _spacings(rx, stop_index)
    indices = _indices(imported, stop_index, primary)
    transfer = _stop_transfer(rx, stop_index, indices, lead, spacings, primary)
    # Without a marked stop the central ray runs along the object's axis, not to wherever the first element stands.
    follow = rx.leaves_axis and (stop.is_stop or stop.aperture_center_mm is not None) and can_follow(rx.surfaces[:stop_index + 1])
    stated = rx.entrance_pupil_diameter_mm or rx.image_f_number or rx.object_na
    if stop.is_section and not stated:
        system_aperture = None
        imported.report.setdefault("warnings", []).append(ImportWarning(
            "ENTRANCE_PUPIL_NOT_LOCATED", f"stop {stop.label} is not a circle about its vertex and the file states no pupil size, so the "
            "Project states no system aperture. Give an entrance pupil diameter to sample the pupil", stop.location).as_dict())
    elif rx.object_medium is not None and rx.image_f_number is not None:
        system_aperture = None
        imported.report.setdefault("warnings", []).append(ImportWarning(
            "ENTRANCE_PUPIL_NOT_LOCATED", f"the image-space f-number is read for an object in air, and the object space is {rx.object_medium.written}: "
            "the Project states no system aperture. Give an entrance pupil diameter or an object-space NA", rx.aperture_location or stop.location).as_dict())
    elif exact:
        system_aperture = _system_aperture(imported, stop, stop_id, transfer, primary, finite, clear)
    else:
        system_aperture = None
        imported.report.setdefault("warnings", []).append(ImportWarning(
            "ENTRANCE_PUPIL_NOT_LOCATED", f"a tilted or decentred element before stop {stop.label} leaves no paraxial entrance pupil on "
            "the object's axis. The Project states no system aperture", rx.aperture_location or stop.location).as_dict())
    front = float(imported.optical_models[0].model.envelope.z_min_mm)
    if finite:
        z = -float(rx.object.distance_mm)
        # Waist giving the smallest paraxial spot at one object distance, at the primary vacuum wavelength.
        waist = math.sqrt(-z * (primary * NM_TO_MM / math.pi) / (indices[0] if rx.object_medium is not None else 1.0))
        conjugate = f"Finite object at z={z:g} mm."
    else:
        z = min(0.0, front) - max(1.0, clear) if rx.object_medium is None else -float(launch_distance_mm(rx))
        # Sample 4% of the specified entrance-pupil radius. For a holed stop, keep the probe inside the clear annulus.
        radius = float(rx.entrance_pupil_diameter_mm) / 2 if rx.entrance_pupil_diameter_mm else clear
        waist = (min(radius, clear - hole) if hole else radius) / _PUPIL_TO_PROBE_WAIST_RATIO
        conjugate = "Object at infinity." if rx.object and rx.object.infinite else "Assumed object at infinity."
    # A native observation records crossings in either direction. On a single reflection the image can sit
    # on the incoming leg. A collimated field can start past that plane in the gap ahead of all the optics.
    image_z = imported.report["image_plane_z_mm"]
    if image_z is not None and not rx.leaves_axis and sum(s.is_mirror for s in rx.surfaces) == 1 and z <= float(image_z):
        plane = float(image_z)
        if finite:
            raise refuse(E.UNSUPPORTED_FEATURE, "the reflected image observation lies on the incident path from the finite object. "
                         "A two-sided observation would also record incident light", rx.image)
        if rx.surfaces[-1].is_mirror and rx.image_medium is not None:
            if rx.object_medium is None:
                raise refuse(E.UNSUPPORTED_FEATURE, "the absorbing image would intercept light before the mirror", rx.image)
            front = 0.0  # the synthetic object-space closure is behind the probe
        z = (plane + front) / 2
        if not plane < z < front:
            raise refuse(E.UNSUPPORTED_FEATURE, "the reflected image observation leaves no free launch plane between the image "
                         "and the front of the optics for a collimated field", rx.image)
    aperture = []
    if rx.object_na is not None:
        aperture.append(f"object-space NA {rx.object_na:g}")
    if rx.entrance_pupil_diameter_mm is not None:
        aperture.append(f"entrance pupil diameter {rx.entrance_pupil_diameter_mm:g} mm")
    if rx.image_f_number is not None:
        aperture.append(f"image-space f/{rx.image_f_number:g}")
    aperture_note = f" The prescription specifies {', '.join(aperture)}." if aperture else ""
    aimed_at = f"aim at stop {stop.label}" if stop.is_stop else "aim at the first vertex plane (no marked stop)"
    aimed_at += ", midway across its clear annulus on +X" if hole else ", at the centre of its section" if stop.aperture_center_mm else ", on axis"

    at = places(rx)[0] if follow else []
    last: list[tuple[float, float]] = []  # the launch of the field before: a second place to start the search
    unaimed: list[str] = []
    components = []
    object_medium = imported.report.get("object_space_medium")
    for i, field in enumerate(fields, 1):
        slopes, positions = [], []
        for value, hit, (a, b) in zip(field, target, transfer, strict=True):
            # y_stop = A*(y_launch - z_launch*u) + B*u. For an angular field the signed incoming slope is known;
            # for an object height the launch coordinate is known. The zero-field central ray also holds at a singular pupil.
            if value == 0 and hit == 0:
                slope, coord = 0.0, 0.0
            elif rx.field_type == "height":
                coord = float(value)
                if b - a * z == 0:
                    raise refuse(E.UNSUPPORTED_FEATURE, "the object plane is conjugate to the stop; its height does not determine a unique probe direction", field_loc)
                slope = (hit - a * coord) / (b - a * z)
            else:
                slope = _slope(value, field_loc)
                if a == 0:
                    raise refuse(E.UNSUPPORTED_FEATURE, "the entrance pupil is at infinity; the angle does not determine a unique probe position", field_loc)
                # The angle locates the chief ray at the pupil centre. A finite annular field keeps that
                # same object point and changes its launch direction to sample the clear annulus.
                coord = (z - b / a) * slope
                if hit and finite:
                    if b == a * z:
                        raise refuse(E.UNSUPPORTED_FEATURE, "the finite object plane is conjugate to the annular stop", field_loc)
                    slope += hit / (b - a * z)
                elif hit:
                    coord += hit / a
            slopes.append(slope)
            positions.append(coord)
        how = "paraxial "
        if follow:
            # Beside the axis the paraxial launch is only where the search for the ray through the stop starts.
            given = slopes if not finite else positions

            def launch(u: float, v: float) -> tuple[Vector, Vector]:
                position, slope = ((u, v), given) if not finite else (given, (u, v))
                length = math.hypot(*slope, 1.0)
                return (*position, z), (slope[0] / length, slope[1] / length, 1.0 / length)

            first = tuple(positions if not finite else slopes)
            solved = next((found for start in (first, *last) if (found := aim(rx, at, indices, stop_index, launch, start, target))), None)
            if solved is None:
                unaimed.append(f"SRC{i}")
            else:
                how, last = "real-ray ", [solved]
                if finite:
                    slopes = list(solved)
                else:
                    positions = list(solved)
        dx, dy = slopes
        if not all(math.isfinite(v) for v in (*slopes, *positions, z, waist)) or waist <= 0:
            raise refuse(E.VALUE_INVALID, "the derived probe pose or waist exceeds native numerical precision", field_loc)
        # Shortest rotation of local +Z to normalize((dx,dy,1)), without independent Euler-angle approximations.
        length = math.hypot(dx, dy, 1.0)
        q = normalize_quaternion((1.0 + 1.0 / length, -dy / length, dx / length, 0.0))
        if rx.field_type == "height":
            coordinates = f"object height ({field[0]:g}, {field[1]:g}) mm"
        elif rx.field_type == "angle":
            coordinates = f"incoming angle ({field[0]:g}, {field[1]:g}) deg"
        else:
            coordinates = "axial field"
        merit_note = f" Field merit weight {rx.field_weights[i - 1]:g}." if rx.field_weights else ""
        description = (f"Gaussian alignment probe for field {i}. Base {coordinates}.{merit_note} {conjugate} {spectrum_note} "
                       f"Primary-wavelength {how}{aimed_at}.{aperture_note} Narrow Gaussian sampling with 1 mW per field and "
                       "local-X linear polarization.")
        components.append({"instance_id": f"SRC{i}", "optical_role": "source", **({"medium": object_medium} if object_medium else {}),
                           "custom_part": {"custom_part_key": "field-probe", "description": description},
                           "nominal_pose": {"position_mm": [*positions, z], "quaternion_wxyz": list(q)},
                           "source_model": {"model_kind": "GAUSSIAN_BEAM", **emission, "waist_radius_mm": waist,
                                            "waist_position_mm": 0.0, "m2": 1.0, "polarization": {"kind": "LINEAR", "angle_deg": 0.0}}})
        if rx.field_weights:
            try:
                weight = canonical_decimal(rx.field_weights[i - 1])
            except ValueError as exc:
                raise refuse(E.VALUE_INVALID, f"field {i} merit weight: {exc}", field_loc) from None
            components[-1]["selected_parameters"] = [{"semantic_key": FIELD_MERIT_WEIGHT, "value_kind": "DECIMAL", "value": weight}]
    if unaimed:
        imported.report.setdefault("warnings", []).append(ImportWarning(
            "FIELD_NOT_AIMED", f"no ray of {', '.join(unaimed)} through the rows meets stop {stop.label} at the point aimed for. Those probes keep "
            "their paraxial launch and may miss the optics", stop.location).as_dict())
    return components, system_aperture
