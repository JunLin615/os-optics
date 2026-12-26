"""Screen rigid subassemblies moving along one signed Cartesian axis. Millimetres.

Only the swept exterior is screened. Mating surfaces and connections inside
subassemblies are recorded separately. This module has no CAD dependencies.
"""
from collections import Counter
from math import dist, isfinite, sqrt

EPS = 1e-6


def require(ok, why):
    if not ok:
        raise ValueError(why)


def number(v):
    return type(v) in (float, int) and isfinite(v)


def name_list(value):
    return isinstance(value, list) and all(isinstance(x, str) and x for x in value)


def validate(scene):
    boxes = scene['boxes']
    steps = scene['steps']
    require(scene['unit']=='mm' and boxes and steps, 'Expected a nonempty millimetre scene')
    for label,b in boxes.items():
        require(isinstance(label,str) and label and len(b)==6 and all(map(number,b))
                and all(b[i]<b[i+3] for i in range(3)), 'Bad enclosure')
    owners = {}
    names = [s['name'] for s in steps]
    require(len(names)==len(set(names)) and all(type(x) is str and x for x in names), 'Duplicate step')
    for s in steps:
        require(name_list(s['members']) and s['members'] and name_list(s['requires']), 'Invalid step arrays')
        require(set(s['requires'])<=set(names)
                and s['name'] not in s['requires'], 'Bad support dependency')
        v = s['start_offset_mm']
        require(len(v)==3 and all(map(number,v)) and sum(x!=0 for x in v)==1,
                'Only straight axis-aligned feed is supported')
        for item in s['members']:
            require(item in boxes and item not in owners, 'Invalid or duplicate member')
            owners[item] = s['name']
    require(set(owners)==set(boxes), 'Incomplete assembly')
    for key,i in scene.get('cylinder_axes',{}).items():
        require(key in boxes and type(i) is int and 0<=i<3,'Bad cylinder')
        b=boxes[key]
        widths=[b[j+3]-b[j] for j in range(3) if j!=i]
        require(abs(widths[0]-widths[1])<EPS,'Non-circular housing')
    for key,points in scene.get('witnesses',{}).items():
        require(key in boxes,'Bad witness owner')
        for p in points:
            require(len(p)==3 and all(map(number,p))
                    and all(boxes[key][j]-EPS<=p[j]<=boxes[key][j+3]+EPS for j in range(3)),
                    'Witness outside part')
    return owners


def sweep(b,v):
    return [b[j]+min(t,0) for j,t in enumerate(v)]+[b[j+3]+max(t,0) for j,t in enumerate(v)]


def compare(b,other,axis,points):
    gaps=[max(0,b[i]-other[i+3],other[i]-b[i+3]) for i in range(3)]
    if axis is None:
        return sqrt(sum(x*x for x in gaps)),None
    # Exact gap between the swept coaxial cylinder and the other enclosure.
    j,k=[i for i in range(3) if i!=axis]
    center=[(b[i]+b[i+3])/2 for i in (j,k)]
    r=(b[j+3]-b[j])/2
    q=[min(other[i+3],max(other[i],c)) for i,c in zip((j,k),center)]
    gap=dist((gaps[axis],max(0,dist(center,q)-r)),(0,0))
    hit=next((p for p in points if b[axis]+EPS<p[axis]<b[axis+3]-EPS
              and dist(center,(p[j],p[k]))<r-EPS),None)
    return gap,hit


def order(names,edges):
    """Stable Kahn sort, retaining the supplied preference wherever possible."""
    done=[]
    while len(done)<len(names):
        choice=next((n for n in names if n not in done and edges[n]<=set(done)),None)
        if choice is None:
            return None
        done.append(choice)
    return done


def solve(scene):
    owners=validate(scene)
    boxes=scene['boxes']
    names=[s['name'] for s in scene['steps']]
    base={s['name']:set(s['requires']) for s in scene['steps']}
    require(order(names,base)==names,'Input order violates support constraints')
    # Skip hypothetical reverse moves already forbidden by the support graph.
    ancestors={}
    for n in names:
        ancestors[n]=base[n].union(*(ancestors[parent] for parent in base[n]))
    contacts={}
    for row in scene.get('interfaces',[]):
        a,b=row['parts']
        key=frozenset((a,b))
        require(a!=b and a in owners and b in owners and key not in contacts and row['basis'],
                'Invalid interface')
        contacts[key]=row['basis']
    edges={n:base[n].copy() for n in names}
    checks=[]
    for s in scene['steps']:
        v=s['start_offset_mm']
        for moving in s['members']:
            limits=sweep(boxes[moving],v)
            axis=scene.get('cylinder_axes',{}).get(moving)
            require(axis is None or v[axis]!=0,'Cylinder feed must be coaxial')
            for other,b in boxes.items():
                if s['name']==owners[other] or s['name'] in ancestors[owners[other]]:
                    continue
                gap,point=compare(limits,b,axis,scene.get('witnesses',{}).get(other,[]))
                row=dict(moving=moving,other=other,gap_lower_mm=gap)
                joint=contacts.get(frozenset((moving,other)))
                if gap>EPS:
                    row.update(status='separated')
                elif joint and point is None:
                    row.update(status='interface_review',basis=joint)
                else:
                    row.update(status='witness_crossing' if point else 'envelope_review',point_mm=point)
                    # This sweep must happen before the other subassembly is present.
                    edges[owners[other]].add(s['name'])
                checks.append(row)
    def evaluate(seq):
        if seq is None:
            return None
        active=[r for r in checks if seq.index(owners[r['other']])<seq.index(owners[r['moving']])]
        return dict(order=seq,counts=dict(Counter(r['status'] for r in active)),
                    conflicts=[r for r in active if r['status'] in ('envelope_review','witness_crossing')],
                    interfaces=[r for r in active if r['status']=='interface_review'],
                    nearest_separation_mm=min((r['gap_lower_mm'] for r in active
                                               if r['status']=='separated'),default=None))
    candidate=order(names,edges)
    return dict(preferred=evaluate(names),candidate=evaluate(candidate),
                status='NO_ORDER_WITHOUT_REVIEW' if candidate is None else 'CONDITIONAL_ORDER',
                internal_pairs=sum(len(s['members'])*(len(s['members'])-1)//2 for s in scene['steps']),
                new_precedence=[[a,n] for n in names for a in sorted(edges[n]-base[n])],
                unverified_internal_interfaces=[row for row in scene.get('interfaces',[])
                                                 if len({owners[x] for x in row['parts']})==1],
                physical_fit='UNVERIFIED')


def measurements(specs,values):
    """Check reported dimensions only. A met inequality never certifies a fit."""
    require(set(values)<=set(specs),'Unknown measurement')
    results={}
    for name,spec in specs.items():
        value=values.get(name)
        op=spec['op']
        expected=spec['target']
        require(op in ('>','>=','<','==') and (type(expected) is str if op=='==' else number(expected)),
                'Invalid measurement rule')
        if value is None:
            results[name]='MISSING'
            continue
        if op=='==':
            require(type(value) is str and value.strip(),'Invalid designation')
            ok=value==expected
        else:
            require(number(value) and value>=0,'Invalid dimension')
            ok={'>':value>expected,'>=':value>=expected,'<':value<expected}[op]
        results[name]='MEETS_CONDITION' if ok else 'OUTSIDE_CONDITION'
    return results
