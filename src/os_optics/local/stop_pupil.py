"""First-order entrance image of a physical aperture in a selected, centered native Project."""

from __future__ import annotations

import math

from ..contracts.optics import CircularAperture, SphereSurface
from .compile import IDENTITY, _check_paraxial_profiles, _multiply, _sequence_matrix, _xy_vertex_curvature, paraxial_matrix, reflecting_surface, reflector_vertex_z_mm
from .paraxial import (
    AXIS_COSINE_TOLERANCE, LATERAL_TOLERANCE_MM, PERPENDICULAR_COSINE_TOLERANCE, _holds_crystal,
    _local_axes, _member_stations, _turn, _vertex_span,
)


def _span(element):
    mirror = reflecting_surface(element)
    if mirror is not None:
        return (reflector_vertex_z_mm(mirror),) * 2
    if element.model_kind == 'SURFACE_SEQUENCE':
        return _vertex_span(element)
    return (float(getattr(element.model, 'plane_z_mm', 0)),) * 2


def _stations(project, lowered):
    poses = {c.instance_id: c.nominal_pose for c in project.components}
    stations = []
    for element in lowered.elements:
        pose = poses[element.instance_id]
        origin, axes = pose.position_mm, _local_axes(pose.quaternion_wxyz)
        if element.is_compound:
            stations.extend(_member_stations(element, origin, axes))
        else:
            stations.append((element, origin, axes))
    # Use sequential encounter order. A face can extend through an adjacent diaphragm opening, and a return leg
    # travels toward decreasing Z. Sorting their vertices would put the wrong optical power ahead of the stop.
    return stations


def _opening(surface, stop_id):
    if isinstance(surface, SphereSurface):
        return surface.aperture_radius_mm
    aperture = getattr(surface, 'aperture', None)
    if not isinstance(aperture, CircularAperture) or any(aperture.center_offset_mm):
        raise ValueError(f'FLOAT_BY_STOP requires a centered circular opening on {stop_id}')
    return aperture.radius_mm


def _section_pair(element, turned, axis_x, wave, air, stop_index):
    """Matrices along the two design sections, from the entrance vertex up to the stop or exit vertex."""
    mirror = reflecting_surface(element)
    if element.model_kind == 'SURFACE_SEQUENCE':
        faces = element.model.surfaces
        if mirror is not None:
            if mirror is not faces[-1] or not turned or (stop_index is not None and faces[stop_index] is not mirror):
                raise ValueError(f'FLOAT_BY_STOP cannot reach the reflecting face of {element.instance_id} on its front side')
            if stop_index is not None:
                return (IDENTITY, IDENTITY)
        indices = range(len(faces))
        if stop_index is not None:
            indices = range(stop_index, len(faces)) if turned else range(stop_index + 1)
        upstream = [faces[i] for i in indices if i != stop_index]
        _check_paraxial_profiles(element.identity.name, upstream, 'X', centered_xy=True)
        sectioned = any(s.is_cylindrical or s.is_freeform for s in upstream)
    elif stop_index is not None:
        if element.model_kind != 'APERTURE_STOP':
            raise ValueError(f'FLOAT_BY_STOP requires an aperture stop or a sequential surface on {element.instance_id}')
        return (IDENTITY, IDENTITY)
    else:
        sectioned = False
    axes = ('X', 'Y')
    if sectioned and 1 - abs(axis_x[0]) > AXIS_COSINE_TOLERANCE:
        if abs(axis_x[0]) > PERPENDICULAR_COSINE_TOLERANCE:
            raise ValueError(f'FLOAT_BY_STOP cannot separate the rotated X and Y sections of {element.instance_id}')
        axes = ('Y', 'X')
    if _holds_crystal(element):
        raise ValueError(f'FLOAT_BY_STOP has no single refractive index for {element.instance_id}')
    matrices = []
    for axis in axes:
        if element.model_kind == 'SURFACE_SEQUENCE' and mirror is None:
            matrix = _sequence_matrix(element, wave, axis, air, indices, stop_index=stop_index)
        elif mirror is not None and mirror.sag is not None and mirror.sag.kind == 'XY_POLYNOMIAL':
            matrix = ((1.0, 0.0), (-2.0 * _xy_vertex_curvature(mirror, axis), 1.0))
        else:
            matrix = paraxial_matrix(element, wave, axis=axis, air=air)
        matrices.append(_turn(matrix) if turned and mirror is None else matrix)
    return matrices


def projected_stop(project, lowered):
    """Return the pupil plane in design Z and outer radius. Resolve an old snapshot when it has one native iris."""
    definition = project.system_aperture
    stop_id = definition.stop_surface_id
    stations = _stations(project, lowered)
    if stop_id is None:
        irises = [e.engine_surface_id(e.surfaces[0].surface_id) for e, _, _ in stations if e.model_kind == 'APERTURE_STOP']
        # Earlier imports only recorded a marked refracting/mirror face in the component description. That mark
        # rules out inferring a different diaphragm. Only the structured reference can identify a face reliably.
        conflicting_mark = any(c.custom_part is not None and ' Aperture stop at surface ' in (c.custom_part.description or '')
                               and not any(iris.startswith(f'{c.instance_id}/') for iris in irises) for c in project.components)
        if len(irises) != 1 or conflicting_mark:
            raise ValueError('FLOAT_BY_STOP cannot identify one physical stop. Set stop_surface_id to the native stop surface or reimport the prescription.')
        stop_id, = irises

    matrices = (IDENTITY, IDENTITY)
    direction = 1
    previous_exit = None
    for element, origin, axes in stations:
        local_z = axes[2][2]
        if math.hypot(*origin[:2]) > LATERAL_TOLERANCE_MM or 1 - abs(local_z) > AXIS_COSINE_TOLERANCE:
            raise ValueError(f'FLOAT_BY_STOP requires centered optics along design Z at {element.instance_id}')
        stop_index = next((i for i, s in enumerate(element.surfaces) if element.engine_surface_id(s.surface_id) == stop_id), None)
        if element.model_kind == 'APERTURE_STOP' and stop_index is None and element.model.sample is None:
            continue  # an unpowered clear opening contributes no matrix or reference plane
        turned = direction * local_z < 0
        front, back = _span(element)
        entrance = origin[2] + local_z * (back if turned else front)
        if previous_exit is None:
            first_vertex = entrance
            gap = 0.0
        else:
            gap = direction * (entrance - previous_exit)
            if gap < -LATERAL_TOLERANCE_MM and element.model_kind != 'APERTURE_STOP':
                raise ValueError(f'FLOAT_BY_STOP encounters {element.instance_id} out of order on its path to {stop_id}')
        previous_exit = origin[2] + local_z * (front if turned else back)
        pair = _section_pair(element, turned, axes[0], definition.primary_wavelength_nm, lowered.air, stop_index)
        translation = ((1.0, gap), (0.0, 1.0))
        matrices = tuple(_multiply(piece, _multiply(translation, total)) for piece, total in zip(pair, matrices, strict=True))
        if stop_index is not None:
            opening = _opening(element.surfaces[stop_index], stop_id)
            pupils = []
            for (a, b), _ in matrices:
                if not a:
                    raise ValueError(f'The entrance pupil of {stop_id} lies at infinity')
                pupils.append((first_vertex + b / a, opening / abs(a)))
            (zx, rx), (zy, ry) = pupils
            if not all(math.isfinite(v) for p in pupils for v in p) or not (math.isclose(zx, zy) and math.isclose(rx, ry)):
                raise ValueError(f'{stop_id} does not project to a circular entrance pupil in one finite plane')
            return zx, rx
        if reflecting_surface(element) is not None:
            direction = -direction
    raise ValueError(f'FLOAT_BY_STOP cannot find native stop surface {stop_id!r}')
