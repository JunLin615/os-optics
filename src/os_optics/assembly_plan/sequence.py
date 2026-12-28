"""Assembly order for an explicit, reviewed, digest-pinned envelope set. No CAD imports."""
from .sequence_solver import solve, measurements, require


def bind_units(evidence, bom, scene, supports):
    mapping, units = evidence['member_units'], evidence['units']
    # A customer source may be a design point only. Keep it in the BOM and
    # report it explicitly, without inventing a body or an installation step.
    anchors = evidence.get('source_anchors', [])
    require(isinstance(anchors, list) and all(isinstance(k, str) and k for k in anchors)
            and len(anchors) == len(set(anchors)), 'INVALID_SOURCE_ANCHORS')
    eligible = {key for line in bom['lines']
                if line['role'] == 'COMPONENT' and line.get('identity_kind') == 'CUSTOMER_PART'
                and line.get('supply') == 'CUSTOMER_OWNED' and line.get('supply_reason') == 'CUSTOMER_LIGHT_SOURCE'
                and line['opensci_sku'] is None and line['purchase']['quantity'] == 0
                for key in line['item_ids']}
    require(set(anchors) <= eligible and set(anchors).isdisjoint(mapping)
            and set(anchors).isdisjoint(mapping.values()), 'INVALID_SOURCE_ANCHORS')
    require(mapping.keys() == scene['boxes'].keys() and set(mapping.values()) == units.keys() - set(anchors),
            'INCOMPLETE_GEOMETRY')
    # An alias may identify part of a kit. A known unit ID cannot act as another unit's alias.
    require(all(mapping[key] == key for key in mapping.keys() & units.keys()), 'UNIT_ID_MISMATCH')
    native = set()
    for line in bom['lines']:
        count = line['purchase']['quantity']
        require(count in (0, line['quantity']) and not line['purchase']['spare_units'], 'PARTIAL_SUPPLY_UNSUPPORTED')
        if line['supply'] == 'OPENSCI':
            supply = 'native_selected' if count else 'native_unselected'
        else:
            require(line['supply'] == 'CUSTOMER_OWNED' and count == 0, 'UNSUPPORTED_SUPPLY')
            supply = 'customer_owned'
        for key in line['item_ids']:
            require(key not in native and units[key] == dict(item_id=key, role=line['role'], sku=line['opensci_sku'],
                    supply=supply), 'NATIVE_BOM_CHANGED')
            native.add(key)
    for key, item in units.items():
        require(item['item_id'] == key and (key in native or item['supply'] == 'trial_only'), 'UNKNOWN_SUPPLY')
    steps = {}
    installed_by = {}
    ancestors = {}
    for step in scene['steps']:
        name = step['name']
        keys = list(dict.fromkeys(mapping[m] for m in step['members']))
        require(installed_by.keys().isdisjoint(keys), 'SPLIT_BOM_UNIT')
        installed_by.update(dict.fromkeys(keys, name))
        steps[name] = dict(step, units=[units[k] for k in keys])
        # solve() has checked that the input follows its declared dependencies.
        parents = set(step['requires'])
        ancestors[name] = parents.union(*(ancestors[p] for p in parents))
    require(installed_by.keys() | set(anchors) == units.keys(), 'INCOMPLETE_BOM')
    for child, parent in supports:
        require(child in installed_by and parent in installed_by, 'MISSING_SUPPORT_GEOMETRY')
        group = installed_by[child]
        require(installed_by[parent] == group or installed_by[parent] in ancestors[group],
                'MISSING_SUPPORT_DEPENDENCY')
    return steps


def decide(binding, bom, evidence, digest, request, *, supports=()):
    require(evidence['schema'] == 'opensci.sequence_evidence/1' and
            request['schema'] == 'opensci.sequence_request/1', 'UNSUPPORTED_SCHEMA')
    require(set(request) == {'schema','entry','measurements','allow_reorder','plan_digest','evidence_sha256',
                             'installed_prefix'}, 'INVALID_REQUEST')
    require(all(evidence[k] == binding[k] for k in ('plan_id','revision','plan_digest')) and
            type(evidence['revision']) is int and request['plan_digest'] == binding['plan_digest'] and
            request['evidence_sha256'] == digest and evidence['bom_digest'] == bom['bom_digest'], 'STALE_REQUEST')
    prefix, entry = request['installed_prefix'], request['entry']
    scenes = evidence['scenes']
    require(isinstance(scenes, dict) and scenes and 'AUTO' not in scenes and
            all(k.strip() for k in scenes) and (entry == 'AUTO' or entry in scenes) and
            type(request['allow_reorder']) is bool and isinstance(prefix, list) and
            all(isinstance(k,str) for k in prefix) and isinstance(request['measurements'],dict), 'INVALID_CONSTRAINTS')
    states = measurements(evidence['requirements'], request['measurements'])
    results, choices, routes = {}, [], {}
    reference = None
    for side, scene in scenes.items():
        result = results[side] = solve(scene)
        routes[side] = bind_units(evidence, bom, scene, supports)
        # Each entry may vary the feed offset only. Never silently swap parts or supports.
        common = dict(scene, steps=[{k:v for k,v in step.items() if k!='start_offset_mm'} for step in scene['steps']])
        if reference is None:
            reference = common
        require(common==reference, 'INCONSISTENT_ROUTES')
        for mode in ('preferred','candidate'):
            row = result[mode]
            if not row or (mode=='candidate' and row['order']==result['preferred']['order']):
                continue
            reasons = []
            if entry not in ('AUTO', side):
                reasons.append('ENTRY_LOCKED')
            if row['conflicts']:
                reasons.append('PATH_CONFLICT')
            if mode=='candidate' and not request['allow_reorder']:
                reasons.append('REORDER_NOT_AUTHORIZED')
            if row['order'][:len(prefix)]!=prefix:
                reasons.append('INSTALLED_PREFIX_LOCKED')
            choices.append(dict(side=side, mode=mode, reasons=reasons, conflicts=row['conflicts']))
    require(any('INSTALLED_PREFIX_LOCKED' not in c['reasons'] for c in choices), 'UNKNOWN_INSTALLED_PREFIX')
    # AUTO always prefers an unchanged order before trying an authorized reordering.
    selected = next((dict(side=c['side'],mode=mode) for mode in ('preferred','candidate')
                     for c in choices if c['mode']==mode and not c['reasons']), None)
    failed = [k for k,v in states.items() if v=='OUTSIDE_CONDITION']
    if failed:
        selected = None
    plan = dict(binding, schema='opensci.sequence_plan/1', evidence_sha256=digest, request=request,
                decision='MEASUREMENT_CONFLICT' if failed else 'CONDITIONAL_PREVIEW' if selected else 'ORDER_CONFLICT',
                choices=choices, selected=selected, scenes=scenes, results=results, steps=[],
                measurement_status=states, requirements=evidence['requirements'], failed=failed,
                missing=[k for k,v in states.items() if v=='MISSING'], limits=evidence['limits'],
                assumptions=evidence['assumptions'], bom_digest=bom['bom_digest'], bom_units=len(evidence['units']),
                physical_fit='UNVERIFIED', purchase_authorized=False)
    if evidence.get('source_anchors'):
        plan['unmodelled_sources'] = evidence['source_anchors']
        plan['geometry_scope'] = 'EXCLUDES_SOURCE_HOUSING_AND_INSTALLATION'
    if selected:
        side = selected['side']
        order = results[side][selected['mode']]['order']
        plan['steps'] = [dict(routes[side][key], number=i+1, installed=i<len(prefix)) for i,key in enumerate(order)]
    return plan
