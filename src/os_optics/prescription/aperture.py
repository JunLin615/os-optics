"""Check a numerical system aperture against the original sequential surfaces on axis."""

from collections import Counter

from .._vendor.shared_contracts.optical_design import ProjectDocumentV2
from ..local.system_aperture import trace_chief_rays, trace_system_pupil
from . import PrescriptionImport
from .spaces import SPACE_ENDS
from .errors import ImportWarning, PrescriptionErrorCode as E, refuse


# Use a point just inside the rim so coincident calculated and machined boundaries can pass.
_RIM_FRACTION = 1.0 - 1e-7
# A design may vignette its pupil rim: the axial marginal ray then misses the clear aperture of a surface narrower
# than the declared pupil. That is a property of these files (a stop, a field lens, a baffle), not a defect, so the
# import states how much of the pupil the design passes and keeps the surfaces as written. An aperture whose declared
# radius is more than twice what the design passes is a different system, and that is still refused.
_FLOOR_FRACTION = 0.5
_BISECTION_STEPS = 8
#: A fraction written as a percentage in a report sentence.
_PERCENT = 100


# Reasons a path leaves the prescribed interfaces. A ray clipped by a clear aperture is a vignetted design (the file
# is opened and the depth stated); a ray that returns to a surface it already left, or is stopped on the way back,
# describes a different system than the surfaces say, whatever the aperture: those stay refusals.
_VIGNETTING = 'cannot pass'
_STRUCTURAL = frozenset({'returns to', 'is blocked on its return at', 'cannot reach'})


def validate_aperture(project: ProjectDocumentV2, imported: PrescriptionImport) -> tuple[str, str] | None:
    """``None`` when the declared aperture passes, else ``(member id, sentence)``: the import keeps the surfaces as
    written and states how much of the declared pupil the design passes (the report also gets the warning)."""
    definition = project.system_aperture
    if definition is None or definition.kind == 'FLOAT_BY_STOP':
        return None
    rx = imported.prescription
    if rx.entrance_pupil_diameter_mm is None and rx.object_na is None and rx.image_f_number is None:
        return None  # (the pupil is the stop's own image: ``illumination``)
    stop = next((s for s in rx.surfaces if s.is_stop), rx.surfaces[0])
    where = rx.aperture_location or stop.location
    if stop.is_section:
        imported.report.setdefault('warnings', []).append(ImportWarning(
            'APERTURE_NOT_SAMPLED', f'the stop {stop.label} uses a section of its surface, and the declared pupil is a circle on the '
            "object's axis: the section passes the part of that pupil it covers", where).as_dict())
        return None
    # The marginal ray is that of the axial field. A design that uses sections of its mirrors serves the fields beside the axis,
    # so there it is the ray of the first field the file states.
    sectioned = rx.sections_leave_axis
    axial, source = (project, project.components[0]) if sectioned else _axial(project)
    ray = f"marginal ray of field {source.instance_id}" if sectioned else 'axial marginal ray'
    first = _trace(axial, source, definition, _RIM_FRACTION)
    if 'unavailable' in first:
        # The probe is a diagnostic, not a gate: when the engine cannot build the geometry it needs to sample the
        # pupil, the surfaces, spacings and materials are still complete and the layout is what the reader asked for.
        imported.report.setdefault('warnings', []).append(ImportWarning(
            'APERTURE_NOT_SAMPLED',
            f'the declared system aperture could not be sampled, so the import states no vignetting depth: '
            f'{first["unavailable"]}. The surfaces are imported as written; check the declared aperture against the '
            'physical clear apertures before relying on it', where).as_dict())
        return None
    radius = first['entrance_pupil_radius_mm']
    conflict = _conflict(project, imported, axial, source, definition, _RIM_FRACTION)
    if conflict is None:
        return None  # the declared pupil traverses every interface: nothing to state
    label, model, reason = conflict
    clipping = next((s for s in rx.surfaces if s.label == label), None)
    if reason not in _STRUCTURAL and clipping is not None and clipping.is_section and not clipping.is_mirror:
        # A lens face that passes light through a rectangle or a part beside its vertex clips a circular pupil by design.
        imported.report.setdefault('warnings', []).append(ImportWarning(
            'APERTURE_NOT_SAMPLED', f'the {ray} at the declared entrance pupil radius {radius:g} mm {reason} source surface {label} '
            f'({model}), whose clear aperture is a rectangle or lies beside its vertex, and the declared pupil is a circle on the '
            "object's axis: the face passes the part of that pupil it covers", where).as_dict())
        return None
    if reason in _STRUCTURAL:
        raise refuse(E.UNSUPPORTED_FEATURE,
                     f'The primary-wavelength {ray} at entrance pupil radius {radius:g} mm {reason} '
                     f'source surface {label} ({model}). Reduce the declared system aperture or verify the physical '
                     f'clear aperture.', where)
    if _conflict(project, imported, axial, source, definition, _FLOOR_FRACTION) is not None:
        raise refuse(E.UNSUPPORTED_FEATURE,
                     f'The primary-wavelength {ray} at entrance pupil radius {radius:g} mm {reason} '
                     f'source surface {label} ({model}). Even half the declared aperture does not pass: verify the '
                     f'length unit and the physical clear apertures.', where)
    passes = _passing_fraction(project, imported, axial, source, definition) * radius
    imported.report.setdefault('warnings', []).append(ImportWarning(
        'APERTURE_VIGNETTING',
        f'the primary-wavelength {ray} at the declared entrance pupil radius {radius:g} mm {reason} source '
        f'surface {label} ({model}); the design passes a marginal ray up to {passes:g} mm ({passes / radius * _PERCENT:.1f}% '
        f'of the declared pupil). The surfaces are imported as written: the declared aperture is wider than the design',
        where).as_dict())
    return model.split('/')[0], (f'Vignetted at the declared pupil: the {ray} passes {passes / radius * _PERCENT:.1f}% '
                                 f'of it (up to {passes:g} mm of {radius:g} mm), clipped first at source surface {label}.')


def follow_sequence(project: ProjectDocumentV2, imported: PrescriptionImport) -> None:
    """Trace each field's chief ray through a prescription whose light leaves the axis and compare the surfaces it meets with the rows.

    The native scene is not sequential: light meets whatever stands in its way. A tilted design leads the light past its own
    elements, so the rows' order is checked on the light instead of on positions along one axis. A field whose chief ray does
    not follow the rows is reported (``SEQUENCE_NOT_FOLLOWED``); when none does, and not because an aperture stops it, the native
    design is not the one the file describes and the import is refused."""

    rx = imported.prescription
    expected, labels = _expected(project, imported)
    traced = trace_chief_rays(project)
    found = {}
    for name, paths in traced.items():
        failures = [_path_conflict(path, expected, labels, imported.prescription.leaves_axis) for path in paths]
        if not any(failure is None for failure in failures):
            _, surface, reason = max(failures)
            clipped = reason == _VIGNETTING and any(path['termination'] == 'CLIPPED' for path in paths)
            found[name] = (labels[surface], surface, reason, clipped)
    where = {s.label: s.location for s in rx.surfaces}
    for name, (label, surface, reason, _) in found.items():
        imported.report.setdefault('warnings', []).append(ImportWarning(
            'SEQUENCE_NOT_FOLLOWED', f'the chief ray of {name} {reason} source surface {label} ({surface}): the native trace meets the '
            "surfaces in the light's way, and for this field they are not the file's rows in order", where[label]).as_dict())
    if found and len(found) == len(traced) and not any(clipped for *_, clipped in found.values()):
        label, surface, reason, _ = next(iter(found.values()))
        raise refuse(E.UNSUPPORTED_FEATURE, f"no field's chief ray follows the rows in order: it {reason} source surface {label} "
                     f'({surface}). The light meets the elements in another order than the file lists them, so the native design '
                     'would not be the one the file describes. Check the coordinate breaks, clear apertures and spacings', where[label])


def _axial(project: ProjectDocumentV2):
    # An explicitly off-axis-only design still defines its pupil on the optical axis. A separate axial launch also
    # keeps a field's annular Gaussian alignment point from becoming the center of a system aperture.
    source, *rest = project.components
    pose = source.nominal_pose.model_copy(update={'position_mm': (0.0, 0.0, source.nominal_pose.position_mm[2]),
                                                 'quaternion_wxyz': (1.0, 0.0, 0.0, 0.0)})
    return project.model_copy(update={'components': (source.model_copy(update={'nominal_pose': pose}), *rest)}), source


def _trace(axial, source, definition, fraction) -> dict:
    """The pupil sample, or ``{'unavailable': why}`` when the engine's geometry cannot carry it."""
    try:
        return trace_system_pupil(axial, source_id=source.instance_id, wavelength_nm=definition.primary_wavelength_nm,
                                  pupil_coordinates=[(fraction, 0.0), (0.0, fraction)])
    except ValueError as exc:
        return {'unavailable': str(exc)}


def _passing_fraction(project, imported, axial, source, definition) -> float:
    """The largest fraction of the declared pupil at which the axial marginal ray still traverses every interface."""
    low, high = 0.0, 1.0
    for _ in range(_BISECTION_STEPS):
        middle = (low + high) / 2
        if _conflict(project, imported, axial, source, definition, middle) is None:
            low = middle
        else:
            high = middle
    return low


def _expected(project, imported):
    """The optical events the rows ask for, in order, as ``(event, source label, is a stop)``, and each model surface's label."""
    # A ray may miss a glass element altogether and still cross the image plane. Follow the ordered optical
    # interactions to find the first missed, blocked or internally reflected surface, including in folded systems.
    expected = []
    roles = {c.instance_id: c.optical_role for c in project.components}
    for member in imported.report['members']:
        component = member['member_id']
        role = roles[component]
        if role == "mirror" and len(member["surfaces"]) == 2:
            front, mirror = member["surfaces"]
            if front not in SPACE_ENDS:
                expected.append((f"{component}/S1:refract", front, False))
            expected.append((f"{component}/S2:reflect", mirror, False))
            if returned := member.get("return_surface"):
                expected.append((f"{component}/S1:refract", returned, False))
            continue
        event = {'aperture': 'aperture_stop', 'mirror': 'reflect', 'lens': 'refract'}[role]
        for i, label in enumerate(member['surfaces'], 1):
            if label in SPACE_ENDS:
                continue
            surface = 'stop' if role == 'aperture' else f'S{i}'
            expected.append((f'{component}/{surface}:{event}', label, role == 'aperture'))
    return expected, {event.split(':')[0]: label for event, label, _ in expected}


def _conflict(project, imported, axial, source, definition, fraction):
    """``(source label, model surface, why)`` for the first surface the axial marginal ray cannot traverse; ``None``
    when it traverses every prescribed interface."""
    trace = _trace(axial, source, definition, fraction)
    if 'unavailable' in trace:
        return None

    expected, labels = _expected(project, imported)
    for ray in trace['rays']:
        failures = [_path_conflict(path, expected, labels, imported.prescription.leaves_axis) for path in ray['paths']]
        if any(failure is None for failure in failures):
            continue
        # If a coating splits the ray, report the path that reached the most prescribed interfaces.
        _, surface, reason = max(failures, default=(0, next(iter(labels)), 'cannot reach'))
        return labels[surface], surface, reason
    return None


def _path_conflict(path, expected, labels, folded):
    lineage = path['lineage']
    observed = 'observation/image:observe' in lineage
    if observed:
        # (a tilted leg can cross the image plane beside its aperture on the way in; only the last crossing is the image's)
        crossings = [i for i, event in enumerate(lineage) if event == 'observation/image:observe']
        lineage = lineage[:crossings[-1 if folded else 0]]
        lineage = [event for event in lineage if event != 'observation/image:observe']
    interfaces = iter(lineage)
    for i, (event, _, is_stop) in enumerate(expected):
        # A curved lens can extend through a nearby stop's opening. Its front face may precede the stop
        # for an inner ray and follow it for an outer ray. Both rays must traverse the same optical interfaces.
        if event not in (lineage if is_stop else interfaces):
            return i, event.split(':')[0], 'cannot pass'
    remaining = Counter(event.partition(':')[0] for event, _, _ in expected)
    for event in lineage:
        surface, _, action = event.partition(':')
        if action in {'reflect', 'refract'} and surface in labels:
            if not remaining[surface]:
                return len(expected), surface, 'returns to'
            remaining[surface] -= 1
    blocker = path['termination_surface_id']
    if not observed and path['termination'] == 'CLIPPED' and blocker in labels:
        return len(expected), blocker, 'is blocked on its return at'
    return None
