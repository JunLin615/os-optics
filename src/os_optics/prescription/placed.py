"""Surface tables in design coordinates. Use actual ray encounters to order a folded train."""
from __future__ import annotations

from dataclasses import replace
from decimal import Decimal, localcontext

from .export_report import REFUSED, ExportCode as C
from .surface_table import _EXACT, SurfaceTable, _d, _direction


def _encounters(extraction, surfaces, observation):
    from ..local.system_aperture import trace_chief_rays

    expected = {s.where: {"REFLECTIVE": "reflect", "REFRACTIVE": "refract", "APERTURE": "aperture_stop"}[s.kind]
                for s in surfaces}
    if observation:
        expected[f"observation/{observation.observation_id}"] = "observe"
    try:
        paths = trace_chief_rays(extraction.project)
    except ValueError as exc:
        extraction.refuse(C.ORDER_UNPROVEN, f"Cannot trace field probes: {exc}", "components")
        return None
    order = None
    for source, rays in paths.items():
        roots = [r for r in rays if r["parent_path_id"] is None]
        if len(roots) != 1:
            extraction.refuse(C.ORDER_UNPROVEN, "A single primary path is required to order a fold.", source)
            return None
        events = [step.rsplit(":", 1) for step in roots[0]["lineage"]]
        seen = []
        for where, event in events:
            if where in seen or expected.get(where) != event:
                extraction.refuse(C.ORDER_UNPROVEN, f"{source} encounters {where}:{event} outside a single traversal.", where)
                return None
            seen.append(where)
        missing = [key for key in expected if key not in seen]
        if missing:
            extraction.refuse(C.ORDER_UNPROVEN, f"{source} does not encounter {', '.join(missing)}.", missing[0])
            return None
        if observation and seen.pop() != f"observation/{observation.observation_id}":
            extraction.refuse(C.ORDER_UNPROVEN, "The image precedes optics on a primary path.", observation.observation_id)
            return None
        if order is not None and seen != order:
            extraction.refuse(C.ORDER_UNPROVEN, "The field probes encounter different orders.", source)
            return None
        order = seen
    if not order:
        extraction.refuse(C.ORDER_UNPROVEN, "Supply a field probe to establish the folded order.", surfaces[0].where)
    return order


def placed_table(extraction, elements, sources):
    """Keep the profile in its own frame. A thickness in this table is a signed design-Z difference."""
    project = extraction.project
    observations = project.observations or ()
    if len(observations) > 1:
        extraction.refuse(C.OBSERVATION_AMBIGUOUS, "A sequential table has only one image plane.", "observations")
        return None
    observation = next(iter(observations), None)
    image = project.observation_design_pose(observation) if observation else None
    poses = {c.instance_id: c.nominal_pose for c in project.components}
    flat = [s for element in elements for s in element.surfaces]
    folded = any(s.kind == "REFLECTIVE" or any(poses[s.element].quaternion_wxyz[1:]) for s in flat)
    if folded:
        order = _encounters(extraction, flat, observation)
        if not order:
            return None
    else:
        ordered = extraction.order(elements)
        if not ordered:
            return None
        order = [s.where for element in ordered for s in element.surfaces]

    rows = {}
    with localcontext(_EXACT):
        for element in elements:
            pose = poses[element.instance_id]
            axis = _direction(pose.quaternion_wxyz)
            names = [s.where for s in element.surfaces]
            actual = [key for key in order if key in names]
            if actual != names and actual != names[::-1]:
                extraction.refuse(C.ORDER_UNPROVEN, "The probe does not traverse the element in face order.", element.instance_id)
                return None
            media = element.media if actual == names else [*element.media[:-1][::-1], None]
            for s in element.surfaces:
                dz = s.z_mm - element.z
                vertex = [_d(x) + dz * _d(u) for x, u in zip(pose.position_mm, axis)]
                location = {"position_mm": [str(x) for x in vertex], "quaternion_wxyz": list(pose.quaternion_wxyz)}
                rows[s.where] = replace(s, pose=location, z_mm=vertex[2], material=media[actual.index(s.where)])
    surfaces = [rows[key] for key in order]
    materials = extraction.table_materials(list(dict.fromkeys(s.material for s in surfaces if s.material)))
    if materials is None:
        return None
    aperture = project.system_aperture
    waves, weights, primary = extraction.spectrum(sources, aperture)
    wavelength = float(waves[primary]) if primary is not None else None
    pupil = aperture.entrance_pupil_z_mm if aperture else None
    if folded and aperture and aperture.kind != "FLOAT_BY_STOP":
        if pupil is not None and _d(pupil) == surfaces[0].z_mm and not any(_direction(poses[surfaces[0].element].quaternion_wxyz)[:2]):
            stop = 0
        else:
            extraction.refuse(C.STOP_UNDETERMINED, "Cannot invert a pupil through a fold. Name a floating stop.",
                              "system_aperture", "entrance_pupil_z_mm")
            return None
    else:
        stop = extraction.locate_stop(surfaces, aperture, wavelength)
    first = surfaces[0].z_mm
    field_type, points, ids, infinity, distance = extraction.fields(sources, aperture, first, first, pupil)
    if any(e.status == REFUSED for e in extraction.entries):
        return None
    end = _d(image.position_mm[2]) if image else None
    if not folded and end is not None and end < surfaces[-1].z_mm:
        extraction.refuse(C.ORDER_UNPROVEN, "The image precedes the last vertex.", observation.observation_id)
        return None
    for i, surface in enumerate(surfaces):
        next_z = surfaces[i + 1].z_mm if i + 1 < len(surfaces) else end
        thickness = None if next_z is None else _EXACT.subtract(next_z, surface.z_mm)
        surfaces[i] = replace(surface, thickness_mm=thickness, stop=i == stop)
    environment = project.effective_environment
    return SurfaceTable(
        surfaces=tuple(surfaces), materials=materials, origin_z_mm=first,
        temperature_c=Decimal(environment.temperature_c), pressure_pa=Decimal(environment.pressure_pa), air_model=environment.air_model,
        wavelengths_vacuum_nm=waves, wavelength_weights=weights, primary_wavelength_index=primary,
        field_type=field_type, fields=points, field_sources=ids, field_weights=extraction.field_weights(sources, ids),
        aperture_kind=aperture.kind if aperture else None, aperture_value=_d(aperture.value) if aperture and aperture.value is not None else None,
        object_at_infinity=infinity, object_distance_mm=distance, image_observation=observation.observation_id if observation else None,
        image_pose=image.model_dump(mode="json") if image else None,
        image_aperture=observation.aperture.model_dump(mode="json") if observation and observation.aperture else None,
        source_poses=tuple(s.nominal_pose.model_dump(mode="json") for s in sources),
        configuration_id=extraction.configuration_id, project_hash=project.content_hash())
