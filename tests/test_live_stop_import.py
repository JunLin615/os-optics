"""Imported floating stops project the current native geometry after a Project is edited and reopened."""

import json

import pytest

from os_optics.cli import main
from os_optics.local import load_project, system_aperture_analysis, trace_system_pupil
from os_optics.prescription import read_prescription_project


HEADER = '''MODE SEQ
FLOA
ENVD 20 0 0
WAVM 1 0.55 1
SURF 0
DISZ INFINITY
'''

SIMPLE = HEADER + '''SURF 1
STOP
DIAM 2 1
MEMA 4 1
DISZ 10
SURF 2
DIAM 5 1
'''

# Refractive index from the fixture catalog's N-BK7 Sellmeier coefficients at 550 nm in vacuum.
GLASS_INDEX = 1.5185223876207927
FRONT = HEADER + '''SURF 1
CURV .05
DIAM 6 1
GLAS N-BK7
DISZ 3
'''
POWERED = FRONT + '''SURF 2
DIAM 6 1
DISZ 8
SURF 3
STOP
DIAM 2 1
MEMA 4 1
DISZ 10
SURF 4
DIAM 5 1
MNUM 2 1
THIC 2 1 8 0 0 0 1 1 1 0 0 "" 0
THIC 2 2 14 0 0 0 2 1 1 0 0 "" 0
'''


def import_payload(tmp_path, prescription):
    source = tmp_path / 'bench.zmx'
    source.write_text(prescription, encoding='utf-8')
    return read_prescription_project(source).payload()


def reopen(path, payload):
    path.write_text(json.dumps(payload), encoding='utf-8')
    return load_project(path)


def stop_height(ray):
    hit = next(s for s in ray['paths'][0]['segments'] if s['end_surface_id'] == 'STOP/stop')
    return hit['end_mm'][1]


@pytest.mark.parametrize('distance', ['INFINITY', '20'])
def test_edit_imported_stop_radius_and_reopen(tmp_path, distance):
    payload = import_payload(tmp_path, SIMPLE.replace('INFINITY', distance))
    stop, = payload['optical_models']
    assert stop['model']['opening_radius_mm'] == '2'
    path = tmp_path / 'stop.project.json'
    for radius in (2, 1):
        if radius == 1:
            stop['model']['opening_radius_mm'] = '1'
        project = reopen(path, payload)
        geometry = system_aperture_analysis(project, source_id='SRC1')
        traced = trace_system_pupil(project, source_id='SRC1', pupil_coordinates=[(0, .9)])
        ray, = traced['rays']
        assert geometry['kind'] == 'FLOAT_BY_STOP'
        assert geometry['entrance_pupil_radius_mm'] == pytest.approx(radius)
        assert geometry['entrance_pupil_z_mm'] == pytest.approx(0)
        expected_height = .9 * radius
        assert stop_height(ray) == pytest.approx(expected_height)
        image, = ray['observations']
        assert image['observation_id'] == 'image'
        # An infinite field is collimated. From z=-20, the ray travels another 10 mm past the stop.
        assert image['v_mm'] == pytest.approx(expected_height * (1 if distance == 'INFINITY' else 1.5))
    assert payload['system_aperture']['stop_surface_id'] == 'STOP/stop'


@pytest.fixture
def rear_stop_payload(tmp_path):
    return import_payload(tmp_path, FRONT + '''SURF 2
STOP
DIAM 2 1
DISZ 8
SURF 3
CLAP 0 4 0
DIAM 4 1
MEMA 6 1
DISZ 10
SURF 4
DIAM 5 1
''')


def test_marked_rear_lens_face_controls_pupil_with_separate_diaphragm(tmp_path, rear_stop_payload):
    payload = rear_stop_payload
    lens, diaphragm = (entry['model'] for entry in payload['optical_models'])
    rear = lens['surfaces'][1]
    assert rear['clear_radius_mm'] == '2'
    assert diaphragm['opening_radius_mm'] == '4'
    # Only refraction at the front surface and the 3 mm glass path precede the designated stop.
    b = 3 / GLASS_INDEX
    a = 1 - b * (GLASS_INDEX - 1) / 20
    for radius in (2, 1):
        rear['clear_radius_mm'] = str(radius)
        project = reopen(tmp_path / 'rear-stop.project.json', payload)
        traced = trace_system_pupil(project, source_id='SRC1', pupil_coordinates=[(0, .9), (0, 1.1)])
        assert traced['entrance_pupil_radius_mm'] == pytest.approx(radius / a, abs=1e-8)
        assert traced['entrance_pupil_z_mm'] == pytest.approx(b / a, abs=1e-8)
        inside, outside = traced['rays']
        assert inside['origin_mm'][1] == pytest.approx(.9 * radius / a)
        image, = inside['observations']
        assert image['observation_id'] == 'image'
        assert outside['paths'][0]['termination_surface_id'] == 'L1/S2'
        assert not outside['observations']
    assert payload['system_aperture']['stop_surface_id'] == 'L1/S2'


def test_legacy_marked_lens_and_separate_iris_requires_explicit_stop(tmp_path, rear_stop_payload):
    # These aperture values and component descriptions were saved by the pre-binding importer.
    payload = rear_stop_payload
    payload['system_aperture'] = {'kind': 'FLOAT_BY_STOP', 'object_conjugate': 'INFINITE',
                                  'primary_wavelength_nm': 550, 'entrance_pupil_z_mm': 2.082257457688454,
                                  'entrance_pupil_radius_mm': 2.107969710860182}
    parts = {c['instance_id']: c['custom_part'] for c in payload['components']}
    parts['L1']['description'] = '.zmx surfaces 1, 2. Aperture stop at surface 2.'
    parts['STOP']['description'] = '.zmx surfaces 3.'
    payload['optical_models'][0]['model']['surfaces'][1]['clear_radius_mm'] = '1'
    path = tmp_path / 'legacy.project.json'
    project = reopen(path, payload)
    with pytest.raises(ValueError, match='stop_surface_id|reimport'):
        trace_system_pupil(project, source_id='SRC1', pupil_coordinates=[(0, .9)])

    payload['system_aperture']['stop_surface_id'] = 'L1/S2'
    traced = trace_system_pupil(reopen(path, payload), source_id='SRC1', pupil_coordinates=[(0, .9)])
    assert traced['entrance_pupil_radius_mm'] == pytest.approx(1.0539848554, abs=1e-8)
    image, = traced['rays'][0]['observations']
    assert image['v_mm'] == pytest.approx(.4571829794, abs=1e-8)


def check_powered_state(project, configuration_id, lens_z, rear_gap):
    # The curved front face subtracts power*height from the reduced slope. Through
    # 3 mm of glass, the plane rear face and a vacuum gap, y_stop = A*y_front + B*slope.
    power = (GLASS_INDEX - 1) / 20
    b = 3 / GLASS_INDEX + rear_gap
    a = 1 - power * b
    radius = 2 / abs(a)
    pupil_z = lens_z + b / a
    kwargs = {'source_id': 'SRC1', 'configuration_id': configuration_id}
    geometry = system_aperture_analysis(project, **kwargs)
    traced = trace_system_pupil(project, pupil_coordinates=[(0, .01), (0, .9)], **kwargs)
    for result in (geometry, traced):
        assert result['entrance_pupil_radius_mm'] == pytest.approx(radius, abs=1e-8)
        assert result['entrance_pupil_z_mm'] == pytest.approx(pupil_z, abs=1e-8)
    paraxial, marginal = traced['rays']
    assert paraxial['origin_mm'][1] == pytest.approx(.01 * radius)
    # In this near-axis sample the exact ray stays within 2e-8 mm of the first-order result.
    assert stop_height(paraxial) == pytest.approx(.01 * 2, abs=2e-8)
    paraxial_image, = paraxial['observations']
    assert paraxial_image['v_mm'] == pytest.approx(.01 * radius * (a - 10 * power), abs=2e-8)
    assert marginal['origin_mm'][1] == pytest.approx(.9 * radius)
    image, = marginal['observations']
    assert image['observation_id'] == 'image'


def test_stop_behind_configured_lens_tracks_state_specific_edit(tmp_path, capsys):
    payload = import_payload(tmp_path, POWERED)
    path = tmp_path / 'configured.project.json'
    original = reopen(path, payload)
    check_powered_state(original, 'config-1', lens_z=0, rear_gap=8)
    check_powered_state(original, 'config-2', lens_z=0, rear_gap=14)

    # Move only configuration 2's lens 4 mm towards its physical stop at z=17 mm.
    config = next(c for c in payload['configurations'] if c['configuration_id'] == 'config-2')
    config['component_poses'].append({'instance_id': 'L1', 'nominal_pose': {
        'position_mm': [0, 0, 4], 'quaternion_wxyz': [1, 0, 0, 0]}})
    edited = reopen(path, payload)
    check_powered_state(edited, 'config-2', lens_z=4, rear_gap=10)
    check_powered_state(edited, 'config-1', lens_z=0, rear_gap=8)

    assert main(['project', 'pupil', str(path), '--source', 'SRC1', '--configuration', 'config-2',
                 '--sample', '0', '.9']) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['entrance_pupil_radius_mm'] == pytest.approx(2.9005725401)
    ray, = result['rays']
    assert ray['origin_mm'][1] == pytest.approx(.9 * 2.9005725401)
    # For launch height y, the sphere's inward normal tilts by -asin(y/20). Snell gives
    # glass angle asin(y/(20*n)) - asin(y/20), then vacuum angle asin(n*sin(glass_angle)).
    # Propagating from the spherical sag to each plane gives these nonparaxial crossings.
    assert stop_height(ray) == pytest.approx(1.8013718152, abs=1e-8)
    image, = ray['observations']
    assert image['observation_id'] == 'image'
    assert image['v_mm'] == pytest.approx(1.1191535500, abs=1e-8)
