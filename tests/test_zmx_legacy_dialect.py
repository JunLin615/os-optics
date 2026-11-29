"""The Zemax 6-era dialect: header names, records and cells a file written before 2005 states differently."""

from decimal import Decimal

import pytest

from os_optics.prescription.errors import PrescriptionImportError
from os_optics.prescription.zmx import read_zmx
from os_optics.prescription.zmx_config import configuration_states


HEADER = '''VERS 6133
NAME LEGACY DOUBLET
UNIT MM
ENPD 20
PUPD 92.2856 20
GFAC 0 0
GCAT schott
RAIM 1.0E-8 0 1 1 0 0
PUSH 0 0 0 0
SDMA 0 1
FTYP 0
ROPD 2
PICB 1
XFLD 0 0 0
YFLD 0 4 9
FWGT 1 1 1
ZVDX 0 0 0
ZVDY 0 -0.1 0
ZVCX 0 0 0
ZVCY 0 0.1 0
WAVL 0.4861327 0.5875618 0.6562725
WWGT 1 1 1
PWAV 2
POLS 1 0 1 0 0
GLRS 1
'''


def surface(index, curv, disz, diam, glass=None, extra=''):
    text = f'SURF {index}\n  TYPE STANDARD\n  CURV {curv} 0 0 0\n  TCED 0 0 0\n  COAT \n'
    if glass:
        text += f'  GLAS {glass}\n'
    return text + f'  DISZ {disz}\n  DIAM {diam}\n  OBSC{extra}' if extra else text + f'  DISZ {disz}\n  DIAM {diam}\n'


BODY = (surface(0, 0, 'INFINITY', '0 0 0')
        + surface(1, '0.02', 5, '10 1 0', 'K5 0 0 1.522490 59.484240 0.000000 0 0 0 0.00000000 0.00000000')
        + surface(2, '-0.02', 40, '10 1 0')
        + surface(3, 0, 0, '5 1 0')
        + 'BLNK\nMNUM 1\nCSUM 123456789\n')


def test_zemax6_header_without_mode_and_with_pupd():
    rx = read_zmx(HEADER + BODY)
    assert rx.entrance_pupil_diameter_mm == Decimal('20')
    assert len(rx.wavelengths_nm) == 3
    assert rx.primary_wavelength_index == 1
    assert len(rx.fields) == 3
    assert rx.field_type == 'angle'
    assert rx.surfaces[0].material is not None
    assert rx.surfaces[0].material.name == 'K5'


def test_pupd_states_the_entrance_pupil_when_enpd_is_absent():
    text = HEADER.replace('ENPD 20\n', '').replace('PUPD 92.2856 20', 'PUPD 0 7.5')
    rx = read_zmx(text + BODY)
    assert rx.entrance_pupil_diameter_mm == Decimal('7.5')


def test_pupd_that_contradicts_enpd_is_refused():
    text = HEADER.replace('PUPD 92.2856 20', 'PUPD 0 19')
    with pytest.raises(PrescriptionImportError) as caught:
        read_zmx(text + BODY)
    assert 'PUPD and ENPD state different entrance pupil diameters' in str(caught.value)


def test_nonzero_legacy_vignetting_is_reported_and_not_refused():
    rx = read_zmx(HEADER + BODY)
    codes = {warning.code for warning in rx.warnings}
    assert 'VIGNETTING_NOT_MODELLED' in codes


def test_empty_coat_states_no_coating():
    assert read_zmx(HEADER + BODY).surfaces[0].coating is None


def test_legacy_analysis_records_after_the_surfaces_are_ignored():
    text = HEADER + BODY + 'TOLE 6 7.63\nOPDX 1 0.2\nXDAT 3 1 2\n'
    assert len(read_zmx(text).surfaces) == 2


def test_model_glass_becomes_a_named_constant_index_medium():
    body = BODY.replace('K5 0 0 1.522490 59.484240 0.000000 0 0 0 0.00000000 0.00000000',
                        'MOD 1 0 1.516330 64.100000 0.000000 0 0 0 0.00000000 0.00000000')
    material = read_zmx(HEADER + body).surfaces[0].material
    assert material is not None
    assert material.name == 'MOD-1.516330-64.100000'
    assert material.source_index == Decimal('1.516330')


def test_a_clear_aperture_a_rounding_step_inside_the_pupil_is_fitted_and_reported():
    body = BODY.replace('DISZ 5\n  DIAM 10 1 0', 'DISZ 5\n  DIAM 9.9995 1 0')
    rx = read_zmx(HEADER + body)
    assert rx.surfaces[0].clear_semi_diameter_mm == Decimal('10')
    assert 'APERTURE_FITTED' in {warning.code for warning in rx.warnings}


def test_a_clear_aperture_short_of_the_pupil_beyond_rounding_is_left_to_the_geometry_checks():
    body = BODY.replace('DISZ 5\n  DIAM 10 1 0', 'DISZ 5\n  DIAM 9 1 0')
    rx = read_zmx(HEADER + body)
    assert rx.surfaces[0].clear_semi_diameter_mm == Decimal('9')


def test_central_obscuration_is_refused_with_its_own_reason():
    body = BODY.replace('DISZ 5\n  DIAM 10 1 0', 'DISZ 5\n  DIAM 10 1 0\n  OBSC 0 4')
    with pytest.raises(PrescriptionImportError) as caught:
        read_zmx(HEADER + body)
    assert 'central obscuration' in str(caught.value)


TABLES = '''VERS 6133
NAME LEGACY ZOOM
UNIT MM
ENPD 10
FTYP 0
XFLD 0
YFLD 0 5
FWGT 1 1
WAVL 0.5875618
WWGT 1
PWAV 1
POLS 1 0 1 0 0
'''


def test_mnum_without_an_active_configuration_opens_the_first_state():
    text = TABLES + surface(0, 0, 'INFINITY', '0 0 0') + surface(1, '0.02', 5, '10 1 0') \
        + surface(2, 0, 40, '5 1 0') + 'MNUM 2\nTHIC 1 1 5 0 0\nTHIC 1 2 6 0 0\n'
    active, states = configuration_states(text)
    assert active == 1
    assert len(states) == 2
    assert 'DISZ 5' in states[0] and 'DISZ 6' in states[1]


def test_legacy_cell_without_solve_fields_is_read():
    text = TABLES + surface(0, 0, 'INFINITY', '0 0 0') + surface(1, '0.02', 5, '10 1 0') \
        + surface(2, 0, 40, '5 1 0') + 'MNUM 2\nTHIC 1 1 5 0 0\nTHIC 1 2 6 0 0\n'
    _, states = configuration_states(text)
    disz = [line.strip() for line in states[0].splitlines() if line.strip().startswith('DISZ')]
    assert disz[1] == 'DISZ 5'


def test_a_cell_that_states_only_a_value_is_still_refused():
    text = TABLES + surface(0, 0, 'INFINITY', '0 0 0') + surface(1, '0.02', 5, '10 1 0') \
        + surface(2, 0, 40, '5 1 0') + 'MNUM 2\nTHIC 1 1 5\nTHIC 1 2 6 0 0\n'
    with pytest.raises(PrescriptionImportError):
        configuration_states(text)
