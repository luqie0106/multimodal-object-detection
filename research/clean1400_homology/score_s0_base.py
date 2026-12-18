"""Three locked base S0 scores only, after both signed bank sets and CPU admission."""
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import sys
from time import monotonic

from export_final6 import atomic, digest, verify
from s0_core import IDS, WT, image_s0, numeric_bank, stream_mapping

ROOT=Path.home()/'projects/mmd'
SPEC_HASH='9a80707eaff8d22007a1c7c0338c7a54c408504f4eabde336ce18b680d0bf986'
PINS={
    'research/r44_production/fusion.py':'9f5d9b0ba0b1bdf2b6e4c9e129459058d404b34868b79b964ef1eafbbbfa887b',
    'postproc_eval.py':'cdb6f6eef11ee59e5a4c010347c018ad7e7bd2529c7c76c9a3803f559675d702',
    'e05_competition_eval.py':'22e1ed8895aa9081875fd4385369caa3cf64fad89a6a3bbbd102f1f57ce728a2',
    'r38_r39_credit.py':'d0c24ff909899d9775ebeca9fbf9be78eccb8383faf24cdc6415b416f82fe249',
    'runs/val/mmd-r4-claude-diagnostics/scene_lists.json':'130c5025503c85d13d6a2634d968052f67df1267370f0b7bd4301837ec4a5964'}
CLEAN_SLOT_IDS={1:'b2long_1024',7:'r1_1280',8:'r1_1280_flip',9:'r1_1536',10:'r1_tiles_2x2',11:'b2long_1280'}
FULL_SLOT_IDS={1:'f3_b2long_1024',6:'f3_r0_1024',11:'f3_b2long_1280',12:'RTFull',14:'RFFull',22:'C4Full'}
R1_IDS=['r1full_1280','r1full_1280_flip','r1full_1536','r1full_tiles_2x2']
R1_PINS=['ef6c38901a7acb26321099b4ba27d266ae30051055f6cf0ec6e67f5d98fb20be',
         '7dd2c4ac71948d3a254d7a3f7c67808d565ff7a465039a9c734796b6ee113ebc',
         '7ca9fdad29641aeae417f29a98db5b13234f056c7fa0b4a9d4ba9f578b0031f8',
         'fb7a50f06b28822215a3a444d795bd4bf7b661ec0e9651ec59f1564a7cecd130']
R45_PINS=['34b151e2fb5e93d058a89eefe57aee551dca5c491779e825d5c2249adba40437',
          '024ba68c90d70371dd0ccf4e07c91959cae7fce10dc123d9e52b5723d45de3ae']
R34_PIN='62ccc14ba0285b3d0bfb3ac07406390506cc6978f3bc2346448dcbf6719d3348'
DEPLOY={158:'82abf782a5b0a8362a959bee242a8e972bab6ddb37bf9d713ecf74babe7b89b2',
        159:'603e92efc2a38258fe17cde8195010a0712c616fb7e1fb9c2fc4c889d7f115b0'}
IMSHA='9355235334b4d26576fb35fa359e6d9db89136eebce4529e10d1a76cce4ed693'

def rd(f):return json.loads(Path(f).read_bytes())

def cpu():
    a=resource.getrusage(resource.RUSAGE_SELF)
    return a.ru_utime+a.ru_stime

def qualified_results(num,slots,is_full):
    def common(p,v):
        verify(p,v);return rd(p)
    d=ROOT/'runs/research'/('clean1400-full6-20261218a' if is_full else 'clean1400-final6-20261218a')
    pin=common(d/'deployment.json',DEPLOY[num]); z=rd(d/'complete.json')
    if z['outcome']!='SEALED_SIX_BANKS' or z['deployment_sha256']!=DEPLOY[num] or z['score_started']:
        raise ValueError('original completion is not a valid extraction-only seal')
    inner=common(d/'exports/complete.json',z['export_receipt_sha256'])
    expected='SEALED_SIX_MISSING_FULL_H600_BANKS' if is_full else 'SEALED_SIX_TRAIN1400_FINAL150_H600_BANKS'
    if inner['status']!=expected or inner['scored'] or inner['test1000_read']:
        raise ValueError('unexpected inner extraction scope')
    reports={x['view']:x for x in inner['views']}
    if len(reports)!=6 or set(reports)!=set(slots.values()):
        raise ValueError('not the exact six original banks')
    dst={}
    for i,name in slots.items():
        if name not in ('RTFull','RFFull','C4Full'):
            p=d/'exports/candidates'/f'{name}.json'; bank=p.with_suffix('.json.gz')
        else:
            p=d/'exports'/name/'report.json';bank=p.with_name('candidates.json.gz')
        rec=common(p,reports[name]['sidecar_sha256'])
        if rec['image_list_sha256']!=IMSHA or rec.get('image_count',rec.get('images'))!=600:
            raise ValueError('H600 coverage drift')
        dst[i]=dict(path=str(bank),sha256=rec['candidate_sha256'],checkpoint=rec['checkpoint_sha256'])
    return dst

def bound(u,inv):
    cl=qualified_results(158,CLEAN_SLOT_IDS,False); fs=qualified_results(159,FULL_SLOT_IDS,True)
    result={'full':{},'clean':{}}
    for s in inv['slots']:
        i=s['production_slot']
        if i!=19:
            m=s['h600_proxy_metadata']; q={**m['candidate']}
            q['selector']=m.get('json_selector','')
            q['checkpoint']=m['checkpoint_sha256']
            if i==25:q['selector']='rows'
            if i in (23,24):
                n=s['production_checkpoint_alias']
                p=ROOT/'runs/ops/r45-joint-production-20261207/attempt-02/results/prepared'/f'{n}-nms70.json.receipt.json'
                verify(p,R45_PINS[i-23]); cert=rd(p)
                if cert['source_sha256']!=q['sha256'] or cert['nms_iou']!=.7 or cert['score_floor']!=.001 or not cert['full_r45_contract_validated']:
                    raise ValueError('frozen LT ingress cache does not prove original raw')
                q=dict(path=str(p.with_name(f'{n}-nms70.json.gz')),sha256=cert['cache_sha256'],checkpoint=q['checkpoint'])
            if i in cl:
                exp=s['last_checkpoint_if_required']['sha256']
                if cl[i]['checkpoint']!=exp:raise ValueError('Clean final checkpoint drift')
                q=cl[i]
            result['clean'][i]=q
        if i in fs:
            if fs[i]['checkpoint']!=s['production_checkpoint_sha256']:raise ValueError('Full exact checkpoint drift')
            v=fs[i]
        elif i in range(7,11):
            n=R1_IDS[i-7];p=ROOT/'runs/val/mmd-r7-f2/r1-20261125-223518-r1/holdout/candidates'/f'{n}.json'
            verify(p,R1_PINS[i-7]); d=rd(p)
            if d['scope']!='holdout' or d['image_list_sha256']!=IMSHA or d['checkpoint_sha256']!=s['production_checkpoint_sha256']:
                raise ValueError('old R1Full scope or checkpoint drift')
            v=dict(path=str(p.with_suffix('.json.gz')),sha256=d['candidate_sha256'],checkpoint=d['checkpoint_sha256'])
        elif i==19:
            p=ROOT/'runs/ops/r34-x-full/endpoint/report.json';verify(p,R34_PIN);d=rd(p)
            if d['split']!='H600' or not d['h600_training_overlap'] or d['images']!=600 or d['checkpoint_sha256']!=s['production_checkpoint_sha256']:
                raise ValueError('old R34Full scope or checkpoint drift')
            v=dict(path=str(p.with_name('candidates.json.gz')),sha256=d['candidate_sha256'],checkpoint=d['checkpoint_sha256'])
        else:v=result['clean'][i]
        result['full'][i]=v
    if len(result['full'])!=26 or len(result['clean'])!=25 or set(result['clean'])!=set(IDS['Mixed25']):
        raise ValueError('wrong explicit physical slots')
    return result

def execute(inv_path,out):
    if out.exists() or os.environ.get('CUDA_VISIBLE_DEVICES')!='' or not os.environ.get('INVOCATION_ID'):
        raise ValueError('only isolated systemd one-time CPU scorer')
    for path,dg in PINS.items():verify(ROOT/path,dg)
    verify(ROOT/'mmd_r38_r39_v16.json',SPEC_HASH)
    spec=rd(ROOT/'mmd_r38_r39_v16.json');inv=rd(inv_path)
    refs=bound(spec,inv) # No scoring or labels if missing a single sealed parent.
    sys.path.insert(0,str(ROOT))
    import joblib
    from threadpoolctl import threadpool_limits
    from e05_competition_eval import validation_images,score_competition
    import r38_r39_evaluate as registered
    import r15_score as P
    ds=ROOT/'datasets/Train2000'
    vp=ROOT/spec['manifest']['path'];verify(vp,spec['manifest']['sha256'])
    ims=validation_images(vp,ds)
    image_fingerprint=sha256(''.join(f'{q.relative_to(ds).as_posix()}\n' for q in ims).encode()).hexdigest()
    if image_fingerprint!=IMSHA:raise ValueError('wrong H600 scope')
    st=[v.stem for v in ims]
    fp=ROOT/spec['folds']['path'];verify(fp,spec['folds']['sha256'])
    fold={z['stem']:i for i,f in enumerate(rd(fp)['folds']) for z in f}
    if set(fold)!=set(st) or len(fold)!=600:raise ValueError('wrong original group folds')
    heads=[]
    for record in spec['heads']:
        f=ROOT/record['path'];verify(f,record['sha256']);h=joblib.load(f)
        if h.n_features_in_!=32:raise ValueError('wrong historical OOF head')
        heads.append(h)
    scene=rd(ROOT/'runs/val/mmd-r4-claude-diagnostics/scene_lists.json')
    if set(scene['shared'])&set(scene['novel']) or set(scene['shared']+scene['novel'])!=set(st):raise ValueError('scene split drift')
    w={x['production_slot']:x['original_weight'] for x in inv['slots']}
    start=monotonic();banks={};pack={}
    with threadpool_limits(limits=1):
        for k in ('full','clean'):
            pack[k]={}
            for i,x in refs[k].items():
                path=ROOT/x['path']; dg=x['sha256']; key=(str(path),dg,x.get('selector'))
                if cpu()>840-15:raise ValueError('stage CPU budget')
                if key not in banks:
                    verify(path,dg)
                    if x.get('selector'):
                        q=P.read(path)
                        for s in x['selector'].split('.'):q=q[s]
                        v=numeric_bank(q.items(),st);del q
                    else:v=numeric_bank(stream_mapping(path),st)
                    banks[key]=v
                pack[k][i]=banks[key]
        gt,dim=registered.truth_inputs(ROOT,spec,st)
        if len(dim)<600 or sum(map(len,gt.values()))!=4028:raise ValueError('authoritative H600 label scope drift')
        out.mkdir(mode=0o700)
        pred={k:{} for k in IDS}; wall0=monotonic(); c0=cpu()
        for idx,s in enumerate(st,1):
            if cpu()>840 or monotonic()-start>1150:raise ValueError('approved stage budget')
            for name,inds in IDS.items():
                n='clean' if name=='Clean1400-25' else 'full'
                pred[name][s]=image_s0({i:pack[n][i][s] for i in inds},w,heads[fold[s]],name)
            if idx==32:
                per=(cpu()-c0)/32
                gate=dict(projected_core_s=cpu()+1.2*per*568+35,passed=cpu()+1.2*per*568+35<840,
                          measured_core_s=cpu()-c0,measured_wall_s=monotonic()-wall0,first_images_reused=True)
                atomic(out/'admission.json',gate)
                if not gate['passed']:raise ValueError('first32 projected CPU cost')
        scores={}
        for name,rows in pred.items():
            registered.save_bank(out/(name+'.json.gz'),rows)
            scores[name]={'full':score_competition(gt,rows)}
            for k,subset in scene.items():
                sub=set(subset)
                scores[name][k]=score_competition({s:gt[s] for s in st if s in sub},{s:rows[s] for s in st if s in sub})
        main={n:s['full']['mAP50-95'] for n,s in scores.items()}
        summary=dict(stage='S0_ONLY',passed=True,cpu_s=cpu(),wall_s=monotonic()-start,
                     mAP50_95=main,delta_pp={'Mixed25_minus_REF26':100*(main['Mixed25']-main['REF26']),
                     'Clean1400_25_minus_Mixed25':100*(main['Clean1400-25']-main['Mixed25'])},
                     weights=WT,images=600,test_access=False,gpu=False,
                     production=False,variant_mechanism_runs=0,heads='existing frozen scene OOF no refitting')
        atomic(out/'inputs.json',refs);atomic(out/'base-scores.json',scores);atomic(out/'complete.json',summary)

if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit('approved immutable inventory + dedicated scorer output only')
    terminal=Path(sys.argv[2]).parent/'terminal.json'
    try:
        execute(Path(sys.argv[1]),Path(sys.argv[2]))
    except Exception as exc:
        atomic(terminal,dict(outcome='ENGINEERING_STOP',error_type=type(exc).__name__,gpu=False,score_variants=False))
        raise
    else:
        atomic(terminal,dict(outcome='THREE_LOCKED_BASES_SCORED',gpu=False,variant_runs=0,
                             score_sha256=digest(Path(sys.argv[2])/'complete.json')))
