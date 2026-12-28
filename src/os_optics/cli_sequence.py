"""CLI boundary for the optional assembly order review."""
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from .assembly_plan.sequence import decide, require


def load(raw):
    def unique(pairs):
        data = dict(pairs)
        require(len(data)==len(pairs), 'DUPLICATE_FIELD')
        return data
    data = json.loads(raw, object_pairs_hook=unique)
    require(isinstance(data, dict), 'EXPECTED_OBJECT')
    json.dumps(data, allow_nan=False)
    return data


def command(args):
    from .assembly_plan import check_plan, design_bom
    from .cli_assembly_plan import _open, _out, _summary, INPUT_REFUSED
    try:
        dest = Path(args.out)
        require(not dest.is_symlink() and not dest.exists() and
                not dest.resolve().is_relative_to(Path(args.plan_dir).resolve()), 'NEW_OUTPUT_REQUIRED')
        native = _open(args)
        head = native.head
        checked = check_plan(native, revision=head.revision).revision(head)
        status = _summary(checked, native.path)
        require(status['optics_results']=='CURRENT', 'OPTICS_NOT_CURRENT')
        require(status['layout_validation']=='PASS' and status['status'] in ('READY','READY_WITH_WARNINGS'),
                'PLAN_NOT_READY')
        binding = dict(plan_id=head.plan_id, revision=head.revision, plan_digest=head.content_digest)
        raw = Path(args.evidence).read_bytes()
        evidence = load(raw)
        supports = [(item.item_id, item.placement.support.parent_item_id) for item in head.items
                    if item.placement and item.placement.support]
        result = decide(binding, design_bom(native, revision=head.revision), evidence, sha256(raw).hexdigest(),
                        load(Path(args.request).read_bytes()), supports=supports)
        result['findings'] = status['findings']
        summary = {k:v for k,v in result.items() if k not in ('scenes','results','request','steps','limits',
                                                              'assumptions','measurement_status','requirements')}
        summary.update(steps=len(result['steps']), sequence=str(dest/'sequence.json'), viewer=None,
                       optics_results=status['optics_results'], layout_validation=status['layout_validation'])
        viewer = None
        if args.scene and result['selected']:
            from .assembly_plan.sequence_view import render
            scene = Path(args.scene).read_bytes()
            require(sha256(scene).hexdigest()==evidence['scene_sha256'], 'SCENE_CHANGED')
            viewer = render(load(scene), result)
            summary['viewer'] = str(dest/'assembly.html')
        require(native.head.content_digest==head.content_digest, 'HEAD_CHANGED')
        dest.parent.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as folder:
            staged = Path(folder)/'result'
            staged.mkdir()
            for name,data in [('sequence',result),('decision',summary)]:
                (staged/(name+'.json')).write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
            if viewer:
                (staged/'assembly.html').write_bytes(viewer)
            require(not dest.exists(), 'NEW_OUTPUT_REQUIRED')
            staged.rename(dest)
        _out(summary)
        return 0 if result['selected'] else 2
    except (KeyError, ValueError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        _out(dict(status='ERROR',error=dict(code='SEQUENCE_REFUSED',message=str(exc)),
                  physical_fit='UNVERIFIED',purchase_authorized=False))
        return INPUT_REFUSED


def register(add, common):
    parser = add('sequence','screen a reviewed, revision-bound assembly order without editing the plan',command,
                 '0 conditional preview, 2 blocked, 64 file or usage error, 65 invalid or stale evidence, 66 inconsistent plan')
    parser.add_argument('plan_dir')
    parser.add_argument('--evidence',required=True,help='reviewed motion envelopes and unit mapping JSON')
    parser.add_argument('--request',required=True,help='entry, installed steps, measurements and authorized reorder JSON')
    parser.add_argument('--scene',help='matching scene JSON for a standalone interactive Viewer')
    parser.add_argument('--out',required=True,help='new output directory outside the plan')
    common(parser,revision=False)
