"""Small synthetic assembly. No private CAD, catalog or preflight dependency."""
import copy
import pytest

from os_optics.assembly_plan.sequence import decide
from os_optics.cli_sequence import load


def sample():
    scene=dict(unit='mm',boxes=dict(a=[3,0,0,4,2,2],b=[7,0,0,10,2,2]),
               steps=[dict(name='A',members=['a'],requires=[],start_offset_mm=[0,0,10]),
                      dict(name='B',members=['b'],requires=[],start_offset_mm=[-10,0,0])],
               cylinder_axes={'b':0},witnesses={'a':[[3.5,1,1]]})
    binding=dict(plan_id='p',revision=1,plan_digest='x')
    bom=dict(bom_digest='b',lines=[dict(role='OPTIC',supply='OPENSCI',opensci_sku='lens',quantity=1,item_ids=['a'],
                                         purchase=dict(quantity=1,spare_units=0))])
    evidence=dict(binding,schema='opensci.sequence_evidence/1',bom_digest='b',scenes={'IN':scene},
                  units=dict(a=dict(item_id='a',role='OPTIC',sku='lens',supply='native_selected'),
                             b=dict(item_id='b',role='CLAMP',sku=None,supply='trial_only')),
                  member_units=dict(a='a',b='b'),limits=[],assumptions=[],
                  requirements=dict(length=dict(op='>',target=4)))
    req=dict(schema='opensci.sequence_request/1',plan_digest='x',evidence_sha256='digest',
             installed_prefix=[],entry='AUTO',allow_reorder=False,measurements={})
    return binding,bom,evidence,'digest',req


def test_conflicts_need_explicit_grant():
    args=sample()
    plan=decide(*args)
    assert plan['decision']=='ORDER_CONFLICT' and not plan['steps']
    assert plan['choices'][0]['conflicts'][0]['status']=='witness_crossing'
    assert plan['choices'][1]['reasons']==['REORDER_NOT_AUTHORIZED']
    args[-1].update(allow_reorder=True,installed_prefix=['B'])
    plan=decide(*args)
    assert [s['name'] for s in plan['steps']]==['B','A']
    assert [s['installed'] for s in plan['steps']]==[True,False]
    assert plan['missing']==['length'] and not plan['purchase_authorized']
    args[-1].update(installed_prefix=['A'])
    assert decide(*args)['decision']=='ORDER_CONFLICT'


def test_prefer_the_unchanged_route_and_never_authorize_purchase():
    args=sample()
    second=copy.deepcopy(args[2]['scenes']['IN'])
    second['steps'][1]['start_offset_mm']=[10,0,0]
    args[2]['scenes']['OUT']=second
    args[-1].update(allow_reorder=True,measurements={'length':5})
    plan=decide(*args)
    assert plan['selected']=={'side':'OUT','mode':'preferred'}
    assert not plan['missing'] and plan['physical_fit']=='UNVERIFIED' and not plan['purchase_authorized']
    args[-1]['measurements']['length']=4
    assert decide(*args)['decision']=='MEASUREMENT_CONFLICT'
    second['boxes']['a'][0]=2
    with pytest.raises(ValueError,match='INCONSISTENT_ROUTES'):
        decide(*args)


@pytest.mark.parametrize('field,value',[('entry','SIDE'),('allow_reorder',1),('measurements',{'length':True}),
                                       ('plan_digest','old'),('evidence_sha256','old'),('installed_prefix',['unknown']),
                                       ('force',True)])
def test_refuse_malformed_or_stale_requests(field,value):
    args=sample()
    args[-1][field]=value
    with pytest.raises(ValueError):
        decide(*args)


def test_supply_mismatch():
    args=sample()
    args[2]['units']['a']['sku']='other'
    with pytest.raises(ValueError,match='NATIVE_BOM_CHANGED'):
        decide(*args)


@pytest.mark.parametrize('text',[b'{"x":false,"x":true}',b'{"x":NaN}',b'[]'])
def test_json_rejections(text):
    with pytest.raises(ValueError):
        load(text)


def with_source():
    args=sample()
    args[1]['lines'].append(dict(role='COMPONENT',identity_kind='CUSTOMER_PART',opensci_sku=None,
                                supply='CUSTOMER_OWNED',supply_reason='CUSTOMER_LIGHT_SOURCE',quantity=1,
                                item_ids=['src'],purchase=dict(quantity=0,spare_units=0)))
    args[2]['units']['src']=dict(item_id='src',role='COMPONENT',sku=None,supply='customer_owned')
    args[2]['source_anchors']=['src']
    args[-1]['allow_reorder']=True
    return args


def test_design_source_is_never_a_checked_body():
    args=with_source()
    plan=decide(*args)
    assert plan['unmodelled_sources']==['src'] and plan['bom_units']==3
    assert sum(len(s['units']) for s in plan['steps'])==2
    assert not plan['purchase_authorized'] and plan['physical_fit']=='UNVERIFIED'
    del args[2]['source_anchors']
    with pytest.raises(ValueError, match='INCOMPLETE_GEOMETRY'):
        decide(*args)


@pytest.mark.parametrize('bad',[['src','src'],['a'],['b'],['unknown'],'src',None])
def test_anchor_must_be_a_distinct_declared_customer_source(bad):
    args=with_source()
    args[2]['source_anchors']=bad
    with pytest.raises(ValueError, match='INVALID_SOURCE_ANCHORS'):
        decide(*args)


def test_mapped_or_purchased_source_cannot_be_excluded():
    args=with_source()
    args[2]['member_units']['a']='src'
    with pytest.raises(ValueError, match='INVALID_SOURCE_ANCHORS'):
        decide(*args)
    args=with_source()
    args[1]['lines'][-1]['purchase']['quantity']=1
    with pytest.raises(ValueError, match='INVALID_SOURCE_ANCHORS'):
        decide(*args)


def test_known_member_ids_cannot_trade_bom_units():
    args = sample()
    args[2]['member_units'] = {'a': 'b', 'b': 'a'}
    with pytest.raises(ValueError, match='UNIT_ID_MISMATCH'):
        decide(*args)


def test_distinct_aliases_can_still_form_one_preassembled_kit():
    args = sample()
    args[-1]['allow_reorder'] = True
    scene = args[2]['scenes']['IN']
    args[2]['member_units'] = {'a': 'a', 'left': 'b', 'right': 'b'}
    scene['boxes']['left'] = scene['boxes'].pop('b')
    scene['boxes']['right'] = [7, 5, 0, 10, 7, 2]
    scene['steps'][1]['members'] = ['left', 'right']
    scene['cylinder_axes'] = {'left': 0}
    assert decide(*args)['steps'][0]['units'] == [args[2]['units']['b']]


def test_reorder_cannot_put_a_part_before_its_native_support():
    args = sample()
    args[-1]['allow_reorder'] = True
    with pytest.raises(ValueError, match='MISSING_SUPPORT_DEPENDENCY'):
        decide(*args, supports=[('b', 'a')])
    args[2]['scenes']['IN']['steps'][1]['requires'] = ['A']
    assert decide(*args, supports=[('b', 'a')])['decision'] == 'ORDER_CONFLICT'


def test_transitive_support_and_joint_installation_are_valid():
    args = sample()
    scene = args[2]['scenes']['IN']
    scene['steps'][1].update(requires=['A'], start_offset_mm=[10, 0, 0])
    scene['steps'].append(dict(name='C', members=['c', 'd'], requires=['B'], start_offset_mm=[0, 0, 10]))
    for i, key in enumerate(('c', 'd')):
        scene['boxes'][key] = [12, i, 0, 13, i+1, 1]
        args[2]['member_units'][key] = key
        args[2]['units'][key] = dict(item_id=key, role='CLAMP', sku=None, supply='trial_only')
    assert decide(*args, supports=[('c', 'a'), ('d', 'c')])['decision'] == 'CONDITIONAL_PREVIEW'


def test_deselecting_a_purchase_does_not_change_ownership():
    args = sample()
    args[-1]['allow_reorder'] = True
    line = args[1]['lines'][0]
    line['purchase']['quantity'] = 0
    unit = args[2]['units']['a']
    unit['supply'] = 'customer_owned'
    with pytest.raises(ValueError, match='NATIVE_BOM_CHANGED'):
        decide(*args)
    unit['supply'] = 'native_unselected'
    assert decide(*args)['steps'][1]['units'] == [unit]
    line['supply'] = 'UNRESOLVED'
    with pytest.raises(ValueError, match='UNSUPPORTED_SUPPLY'):
        decide(*args)


@pytest.mark.parametrize('field, value', [('members', {'a': True}), ('members', 'a'),
                                           ('requires', {}), ('requires', '')])
def test_step_arrays_cannot_be_other_iterables(field, value):
    args = sample()
    args[2]['scenes']['IN']['steps'][0][field] = value
    with pytest.raises(ValueError, match='Invalid step arrays'):
        decide(*args)


def test_viewer_rejects_nonarray_members_in_a_precomputed_plan():
    from os_optics.assembly_plan.sequence_view import render

    args = sample()
    args[-1]['allow_reorder'] = True
    plan = decide(*args)
    document = dict(identity=dict(plan_id='p', plan_revision=1, plan_digest='x'), frame='ASSEMBLY_WORLD',
                    length_unit='mm', parts=[dict(id=k, meshes=[{}]) for k in ('a', 'b')])
    plan['scenes']['IN']['steps'][0]['members'] = plan['steps'][1]['members'] = {'a': True}
    with pytest.raises(ValueError, match='Invalid sequence step'):
        render(document, plan)
