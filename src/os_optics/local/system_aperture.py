"""Analyze a Project's declared pupil and trace selected geometric samples through its physical optics."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from .._vendor.shared_contracts.optical_design import SystemApertureV1
from ..optics.materials.library import MaterialLibrary
from ..optics.polarization.partial import source_components
from ..optics.rays.emitter_samples import EmitterSamples
from ..optics.rays.sampled import SampleTracer
from ..scene.lower import lower_scene
from ..scene.model import EmitterG
from .compile import environment_air, in_air, surrounding_index
from .configurations import configured_project
from .evaluate import EvaluationSession
from .lowering import lower_project
from .paraxial import paraxial_analysis
from .patterns import project_directory
from .stop_pupil import projected_stop


_DEFAULT_PUPIL = ((0.0, 0.0), (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0))


def _focal_length(project, wavelength_nm, catalog, session):
    # The first-order system is measured on its optical axis, including when every light source is an off-axis field.
    optics = tuple(c for c in project.components if c.optical_role != 'source')
    components = [c.instance_id for c in optics if c.optical_role not in ('aperture', 'detector', 'dump')]
    if not components:
        raise ValueError('IMAGE_F_NUMBER requires a system with optical power')
    axial = project.model_copy(update={'components': optics, 'targets': ()})
    request = {'components': components, 'wavelength_nm': wavelength_nm}
    result = (session.paraxial_analysis(axial, request) if session is not None
              else paraxial_analysis(axial, request, catalog=catalog))
    focal = result['system']['efl_mm']
    if focal is None:
        raise ValueError('IMAGE_F_NUMBER requires a finite effective focal length at the primary wavelength')
    return focal


def _geometry(project, source_id, catalog, lowered=None, session=None):
    aperture = project.system_aperture
    if project.configurations:
        raise ValueError('select a configuration_id for the system aperture')
    if aperture is None:
        raise ValueError('the Project has no declared system aperture')
    field = next((c for c in project.components if c.instance_id == source_id and c.optical_role == 'source'), None)
    if field is None or getattr(field.source_model, 'model_kind', None) != 'GAUSSIAN_BEAM':
        raise ValueError(f'{source_id!r} must identify a field source with an origin and a beam axis')
    n = surrounding_index(environment_air(project.effective_environment), aperture.primary_wavelength_nm)
    if not in_air(field.medium):  # (an immersed object: the pupil and its angles are those in the medium the field starts in)
        if aperture.kind in ('FLOAT_BY_STOP', 'IMAGE_F_NUMBER'):
            raise ValueError(f'{aperture.kind} is computed for an object in air, and {source_id!r} starts in {field.medium!r}: '
                             'declare OBJECT_NA or ENTRANCE_PUPIL_DIAMETER in that medium')
        if lowered is None:
            lowered = lower_project(project, catalog, check_solids=False, require_pattern_files=False)
        medium = next(c.source.medium for c in lowered.request.project.components if c.instance_id == source_id)
        n = surrounding_index(next(m for m in lowered.request.project.materials if m.material_id == medium), aperture.primary_wavelength_nm)
    pupil_z = aperture.entrance_pupil_z_mm
    if aperture.kind == 'FLOAT_BY_STOP':
        if lowered is None:
            lowered = lower_project(project, catalog, check_solids=False, require_pattern_files=False)  # (geometry alone)
        pupil_z, radius = projected_stop(project, lowered)
    distance = abs(pupil_z - float(field.nominal_pose.position_mm[2]))
    if distance == 0 and aperture.object_conjugate == 'FINITE':
        raise ValueError('the finite object coincides with the entrance pupil plane')
    focal = None
    if aperture.kind == 'ENTRANCE_PUPIL_DIAMETER':
        radius = aperture.value / 2
    elif aperture.kind == 'OBJECT_NA':
        if aperture.value >= n:
            raise ValueError(f'object NA must be smaller than the object-space refractive index ({n:g})')
        sine = aperture.value / n
        radius = distance * sine / math.sqrt((1 - sine) * (1 + sine))
    elif aperture.kind == 'IMAGE_F_NUMBER':
        focal = _focal_length(project, aperture.primary_wavelength_nm, catalog, session)
        radius = abs(focal) / (2 * aperture.value)
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError('the declared system aperture has no finite positive entrance pupil radius')
    return {**aperture.model_dump(mode='json', exclude_none=True), 'source_id': source_id,
            'entrance_pupil_z_mm': pupil_z, 'entrance_pupil_radius_mm': radius, 'entrance_pupil_diameter_mm': 2 * radius,
            'object_space_index': n, 'object_na': n * (radius / math.hypot(distance, radius))
            if aperture.object_conjugate == 'FINITE' else None,
            'focal_length_mm': focal, 'image_f_number': aperture.value if focal is not None else None}


def system_aperture_analysis(project: Any, *, source_id: str, configuration_id: str | None = None, catalog: Any = None) -> dict:
    """Resolve the centered entrance pupil in design coordinates at the stated primary vacuum wavelength.

    For a finite conjugate, ``object_na`` is the axial numerical aperture at the field's object plane. The pupil
    coordinate frame is shared by all fields. A paraxial image f-number uses the effective focal length of the selected
    state's ordered optical components. ``catalog`` and ``project`` accept the same inputs as ``lower_project``.
    """
    document = configured_project(project, configuration_id)
    return {**_geometry(document, source_id, catalog), 'configuration_id': configuration_id}


def _launch_points(source, geometry, coordinates):
    z = geometry['entrance_pupil_z_mm']
    pupil = np.column_stack((coordinates * geometry['entrance_pupil_radius_mm'], np.full(len(coordinates), z)))
    dz = z - source.position[2]
    if geometry['object_conjugate'] == 'FINITE':
        origins = np.broadcast_to(source.position, pupil.shape)
        vectors = (pupil - origins) * math.copysign(1, dz)  # virtual pupils behind the object still launch towards +Z
        return origins, vectors / np.hypot.reduce(vectors, axis=1, keepdims=True)
    if source.direction[2] <= 0:
        raise ValueError('a centered infinite field must propagate towards increasing design Z')
    directions = np.broadcast_to(source.direction, pupil.shape)
    return pupil - directions * (dz / source.direction[2]), directions


def _trace_component(scene, library, cfg, src, spectrum, share, origins, directions, rays):
    count = len(origins)
    emitter = EmitterG(source_id=src.source_id, owner_id=src.owner_id, position=src.position, direction=src.direction,
                       e1=src.e1, e2=src.e2, spectrum=spectrum, power_W=src.power_W * share, medium=src.medium,
                       shape='disc', half_x=0, half_y=0, law='COLLIMATED', sample_count=count, seed=0,
                       coherence_lengths_mm=None, polarization_component=src.polarization_component)
    # A sampled geometric ray is passed or clipped whole, including when its axis meets a central obstruction.
    samples = EmitterSamples(origins, directions, np.zeros(count, dtype=bool), np.broadcast_to(src.jones, (count, 2)))
    tracer = SampleTracer(replace(scene, sources=[], emitters=[emitter]), library, cfg)
    trace = tracer.run_samples(pupil_samples=samples)
    parents = {path.path_id: path.parent_path_id for path in tracer.out.paths}
    for path in tracer.out.paths:
        root = path.path_id
        while parents.get(root) is not None:
            root = parents[root]
        sample = int(root.rsplit('.', 1)[1])
        rays[(path.wavelength_nm, sample)]['paths'].append(path.model_dump(mode='json'))
    for (plane, _, spectral_index), rows in trace.rows.items():
        wavelength = spectrum[spectral_index][0]
        for k, sample in enumerate(rows.sample_index):
            n = rows.refractive_indices[k]
            rays[(wavelength, sample)]['observations'].append({
                'observation_id': plane, 'path_id': rows.path_ids[k], 'u_mm': rows.u_mm[k], 'v_mm': rows.v_mm[k],
                'direction_u': rows.direction_u[k], 'direction_v': rows.direction_v[k], 'direction_n': rows.direction_n[k],
                'refractive_index': n, 'numerical_aperture': n * math.hypot(rows.direction_u[k], rows.direction_v[k]),
                'power_W': rows.power_W[k], 'counted': bool(rows.counted[k]),
            })
    return [issue.model_dump(mode='json') for issue in tracer.out.issues]


def trace_chief_rays(project: Any, catalog: Any = None) -> dict[str, list[dict]]:
    """The paths of each Gaussian source's chief ray at its first line, traced as one geometric ray (the path rows of
    ``trace_system_pupil``), by the source's instance id. No system aperture is needed and overlapping bodies are not checked."""

    lowered = lower_project(project, catalog, check_solids=False)
    cfg = lowered.request.configuration.numerical
    library = MaterialLibrary(lowered.request.project.materials, cfg)
    scene, _ = lower_scene(lowered.request.project, cfg, library, patterns=lowered.patterns)
    found: dict[str, list[dict]] = {}
    for source in scene.sources:
        line = source.spectrum[:1]
        rays = {(line[0][0], 0): {'paths': [], 'observations': []}}
        _trace_component(scene, library, cfg, source, line, 1.0, source.position.reshape(1, 3), source.direction.reshape(1, 3), rays)
        found[source.source_id] = rays[(line[0][0], 0)]['paths']
    return found


def trace_system_pupil(project: Any, *, source_id: str, pupil_coordinates: Sequence[Sequence[float]] = _DEFAULT_PUPIL,
                       wavelength_nm: float | None = None, configuration_id: str | None = None, catalog: Any = None,
                       pattern_files: Any = None, pattern_dir: Any = None,
                       session: EvaluationSession | None = None) -> dict:
    """Trace geometric rays at normalized (X, Y) entrance-pupil coordinates through the selected native Project.

    The default samples the center and four cardinal rim points. Explicit radii greater than one probe physical clipping
    outside the declared pupil. All emitted lines share the primary aiming geometry. A named wavelength selects one line,
    or the primary reference at zero emitted power if it is absent from the source spectrum. ``pattern_files`` /
    ``pattern_dir`` (default: the directory of a Project given as a file path): where the Project's ``FILE`` modulator
    patterns are read from (``local/patterns.py``), which the trace needs.

    Pass an ``EvaluationSession`` for repeated batches. Supply the catalog and pattern sources on that session.
    With automatic caching, an unchanged configured Project without file patterns can reuse its checked
    lowering. Source, spectral line, coordinates and rays are selected afresh for each batch.
    """
    if session is None:
        if pattern_dir is None:
            pattern_dir = project_directory(project)
        document = configured_project(project, configuration_id)
        lowered = lower_project(document, catalog, pattern_files=pattern_files, pattern_dir=pattern_dir)
    else:
        if catalog is not None or pattern_files is not None or pattern_dir is not None:
            raise ValueError("set catalog, pattern_files and pattern_dir on the session when using session=")
        document = configured_project(session._document(project), configuration_id)
        lowered = session._pupil_lowering(project, document)
    geometry = _geometry(document, source_id, catalog, lowered, session)
    coords = np.asarray(pupil_coordinates, dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 2 or not len(coords) or not np.isfinite(coords).all():
        raise ValueError('pupil_coordinates must be a nonempty sequence of finite (x, y) normalized coordinates')
    request = lowered.request
    cfg = request.configuration.numerical
    library = MaterialLibrary(request.project.materials, cfg)
    scene, _ = lower_scene(request.project, cfg, library, patterns=lowered.patterns)
    source = next(s for s in scene.sources if s.source_id == source_id)
    origins, directions = _launch_points(source, geometry, coords)
    spectrum = source.spectrum
    if wavelength_nm is not None:
        spectrum = tuple((w, weight) for w, weight in spectrum if w == wavelength_nm)
        if not spectrum and wavelength_nm == geometry['primary_wavelength_nm']:
            spectrum = ((wavelength_nm, 1.0),)
        if not spectrum:
            raise ValueError('wavelength_nm must select an emitted vacuum wavelength or the primary wavelength')
    emitted = dict(source.spectrum)
    rays = {(w, k): {'pupil_coordinate': coord.tolist(), 'inside_system_aperture': math.hypot(*coord) <= 1,
                      'wavelength_nm': w, 'spectral_weight': emitted.get(w, 0.0), 'reference_only': w not in emitted,
                      'origin_mm': origins[k].tolist(),
                      'direction': directions[k].tolist(), 'paths': [], 'observations': []}
            for k, coord in enumerate(coords) for w, weight in spectrum}
    issues = []
    for component, share in source_components(source):
        issues.extend(_trace_component(scene, library, cfg, component, spectrum, share, origins, directions, rays))
    # A zero-weight primary uses a unit-weight geometric probe internally. No emitted power belongs to its paths.
    for ray in rays.values():
        if ray['reference_only']:
            for crossing in ray['observations']:
                crossing['power_W'] = 0.0
            for path in ray['paths']:
                path['final_power_W'] = 0.0
                for segment in path['segments']:
                    segment['power_start_W'] = segment['power_end_W'] = 0.0
    return {**geometry, 'configuration_id': configuration_id, 'rays': list(rays.values()), 'issues': issues}


__all__ = ['system_aperture_analysis', 'trace_chief_rays', 'trace_system_pupil', 'SystemApertureV1']
