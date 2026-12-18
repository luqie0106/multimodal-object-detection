"""One Terra mean variant with two exact original mature S0 controls; no Test1000/GPU."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import monotonic, process_time
import json
import os
import resource
import sys

ROOT=Path.home()/'projects/mmd'
P1=ROOT/'runs/research/wbf-stage2-p1-20261218a'
PINS={
 'e05_competition_eval.py':'22e1ed8895aa9081875fd4385369caa3cf64fad89a6a3bbbd102f1f57ce728a2',
 'postproc_eval.py':'cdb6f6eef11ee59e5a4c010347c018ad7e7bd2529c7c76c9a3803f559675d702',
 'r9_cpu/d2_rt_duplicates_lib.py':'57a903a5451e3ab2c4992ed86dc4ed98b4dfe59ee84e1b32a9da1ac82528c394',
 'r9_cpu/util.py':'5bfadeed3aa9f94b0005b3cc026cba26840b723330c09bcccc5c044e73a92208',
 'r15_score.py':'c150e6c4d1379583a24d1d31ef35de4029605fa7b60b32c053742d1f332dfc8f',
 'r38_r39_evaluate.py':'61e0d885e80a6ce34c42b11be99423a449147b0a2c64ecc4449d32614eaf3f40',
 'runs/research/r22-kiro-20261215/r22.py':'504c311eebdf382b5457b1387f3d33f57c569bb4062c7eee6789a03e2cd996db'}
P1_PINS={'export_final6.py':'82326dc1f5378731589d888e17211721526b88a5ddba2f106457e8f3eb6b4beb',
 'score_wbf_p1.py':'d8fd932b48902411134c268b5da5ca548332a2083e685db8bba7c79399d4060a',
 'score_s0_base.py':'be34b09626f42e71cbbd5d7dc28d120785bd42688a1f07c35c5ac770087f260a',
 's0_core.py':'e4cad41c0173b6600d9b1c3c8cf51deb0083a96f3bec3112eca3e31218f3839e'}
POOLS={'Mixed25':'full','Clean1400-25':'clean'}
CPU=600
WALL=720
MEM=3*(1<<30)
DISK=int(.15*(1<<30))
PREP_CPU=5.
PREP_WALL=5.
SEED=20261207
DRAWS=300

def sh(path):
    h=sha256()
    with Path(path).open('rb') as f:
        for s in iter(lambda:f.read(1024**2),b''):h.update(s)
    return h.hexdigest()

def check(path,sha):
    if sh(path)!=sha:raise ValueError('source differs: '+str(path))

def admission():
    if Path.cwd()!=ROOT or os.environ.get('CUDA_VISIBLE_DEVICES')!='' or not os.environ.get('INVOCATION_ID'):
        raise ValueError('native systemd CPU-only path required')
    if os.sched_getaffinity(0)!={int(os.environ['MMD_TERRA_CORE'])} or resource.getrlimit(resource.RLIMIT_CPU)[0]>CPU-PREP_CPU:
        raise ValueError('one physical core and CPU ceiling required')
    g=Path('/sys/fs/cgroup')/next(l.split('::',1)[1].lstrip('/') for l in Path('/proc/self/cgroup').read_text().splitlines() if l.startswith('0::'))
    for k,v in {'memory.max':str(MEM),'memory.swap.max':'0','memory.swap.current':'0'}.items():
        if (g/k).read_text().strip()!=v:raise ValueError('systemd cgroup '+k)
    return g

def run(out):
    t0=monotonic();g=admission()
    for p,h in PINS.items():check(ROOT/p,h)
    for p,h in P1_PINS.items():check(P1/p,h)
    sys.path[:0]=[str(ROOT),str(P1)]
    import numpy as np
    from numba import njit
    from threadpoolctl import threadpool_limits
    from e05_competition_eval import Box,CLASSES,IOU_THRESHOLDS,validation_images,top_predictions,score_competition
    from export_final6 import atomic,verify
    from s0_core import IDS,WT,numeric_bank,stream_mapping,image_s0
    from score_s0_base import SPEC_HASH,IMSHA,rd
    import score_wbf_p1 as p1
    from r38_r39_evaluate import truth_inputs
    import r15_score
    import joblib
    import postproc_eval as post
    from terra import fuse_mean
    out.mkdir(mode=0o700)
    B=p1.BASE
    pins={k:h for k,h in p1.BASE_PIN.items() if k!='output/REF26.json.gz'}
    for f,h in pins.items():verify(B/f,h)
    term=rd(B/'terminal.json');comp=rd(B/'output/complete.json')
    if (term['outcome']!='THREE_LOCKED_BASES_SCORED' or term['score_sha256']!=pins['output/complete.json']
        or term['variant_runs'] or comp['images']!=600 or comp['stage']!='S0_ONLY'
        or comp['test_access'] or comp['weights']!=WT):raise ValueError('original frozen S0 terminal')
    inputs=rd(B/'output/inputs.json');official=rd(B/'output/base-scores.json')
    check(ROOT/'mmd_r38_r39_v16.json',SPEC_HASH)
    spec=rd(ROOT/'mmd_r38_r39_v16.json')
    mf=ROOT/spec['manifest']['path'];verify(mf,spec['manifest']['sha256'])
    ds=ROOT/'datasets/Train2000';im=validation_images(mf,ds);stems=[p.stem for p in im]
    if len(stems)!=600 or len(set(stems))!=600 or sha256(''.join(p.relative_to(ds).as_posix()+'\n' for p in im).encode()).hexdigest()!=IMSHA:
        raise ValueError('H600 image identity/order')
    anchors={k:{s:p1.pred_rows(Box,v) for s,v in stream_mapping(B/'output'/f'{k}.json.gz')} for k in POOLS}
    if any(list(v)!=stems or any(top_predictions(row)!=row for row in v.values()) for v in anchors.values()):
        raise ValueError('noncanonical frozen anchor identity/order')
    # B/output/inputs.json and stream inventory are signed rank/parent identities.
    from score_s0_base import PINS as base_code
    for p,h in base_code.items():verify(ROOT/p,h)
    gf=ROOT/spec['folds']['path'];verify(gf,spec['folds']['sha256'])
    gfold={z['stem']:i for i,f in enumerate(rd(gf)['folds']) for z in f}
    if set(gfold)!=set(stems) or len(gfold)!=600:raise ValueError('original fold heads not aligned')
    heads=[]
    for record in spec['heads']:
        f=ROOT/record['path'];verify(f,record['sha256']);head=joblib.load(f)
        if head.n_features_in_!=32:raise ValueError('historical frozen head')
        heads.append(head)
    iv=P1/'stream_inventory.json'
    verify(iv,'07dfbe9ef0a476b1d7786506e0f5bb4f31b65500389252465a70ec883215dc0e')
    w={x['production_slot']:x['original_weight'] for x in rd(iv)['slots']}
    banks={};loaded={};bank_receipt={}
    def pressure_cpu():
        return int(dict(x.split() for x in (g/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6
    def cap(reserve=0.):
        if pressure_cpu()+PREP_CPU+reserve>=CPU-3 or monotonic()-t0+PREP_WALL+reserve>=WALL-6:
            raise TimeoutError('insufficient CPU/wall in original Terra envelope')
        if (g/'memory.swap.current').read_text().strip()!='0':
            raise TimeoutError('swap guard')
    with threadpool_limits(limits=1):
        for pool,m in POOLS.items():
            banks[pool]={}
            for j in IDS[pool]:
                cap(4.)
                z=inputs[m][str(j)];f=ROOT/z['path'];dig=z['sha256'];selector=z.get('selector','')
                if not z.get('checkpoint') or 'Test1000' in str(f):raise ValueError('unbound non-H600 parent')
                identity=(str(f),dig,selector)
                if identity not in loaded:
                    verify(f,dig)
                    if selector:
                        doc=r15_score.read(f)
                        for key in selector.split('.'):doc=doc[key]
                        b=numeric_bank(doc.items(),stems)
                    else:b=numeric_bank(stream_mapping(f),stems)
                    loaded[identity]=b
                banks[pool][j]=loaded[identity]
                bank_receipt[f'{pool}/{j}']=dict(checkpoint=z['checkpoint'],path=z['path'],sha256=dig,selector=selector)

        orig=post.fuse
        pred={k:{} for k in POOLS};act={k:Counter() for k in POOLS}
        for i,stem in enumerate(stems,1):
            if i%16==0:cap(45.)
            head=heads[gfold[stem]]
            for k in POOLS:
                slots={j:banks[k][j][stem] for j in IDS[k]}
                # Reuse the original 100% S0 runtime; recompute each reference exactly.
                got=image_s0(slots,w,head,k)
                if got!=anchors[k][stem]:
                    ref=anchors[k][stem]
                    bad=next((j for j,(a,b) in enumerate(zip(got,ref)) if a!=b),min(len(got),len(ref)))
                    raise ValueError(('sealed reference pointwise mismatch',k,stem,bad,len(got),len(ref)))
                post.fuse=fuse_mean
                try:out_rows=image_s0(slots,w,head,k)
                finally:post.fuse=orig
                pred[k][stem]=out_rows
                act[k]['baseline_replayed_images']+=1
                act[k]['changed_images']+=out_rows!=got
                act[k]['before_rows']+=len(got)
                act[k]['after_rows']+=len(out_rows)
                common=Counter((b.category,b.xywh) for b in got)&Counter((b.category,b.xywh) for b in out_rows)
                act[k]['same_class_geometry']+=sum(common.values())
            if i==32:
                # First32 actually reproduces both REF and variant, no labels yet. Full runtime
                # has one compilation, so use last16 steady formula (still safety ×1.20).
                current=pressure_cpu()
                forecast=current+1.20*(current-p_16)*(568/16)+45+PREP_CPU
                atomic(out/'admission.json',dict(images_reused=32,GT_open=False,forecast_core_s=forecast,
                        arm='terra-mean',reference_exact={k:v['baseline_replayed_images'] for k,v in act.items()},expected_max_cpu_s=CPU))
                print('first32 Terra',round(forecast,2),'CPU sec',flush=True)
                if forecast>=CPU-3:raise TimeoutError('first32 projection exceeds fixed total 10 CPU core minutes')
            if i==16:p_16=pressure_cpu()
            if i%200==0:print('replayed full S0',i,flush=True)
        seals={k:p1.stable_sha_frozen(out/f'{k}.jsonl.gz',v) for k,v in pred.items()}
        atomic(out/'sealed.json',dict(base=pins,source=bank_receipt,prediction=seals,no_label_decisions=True,
                controls={'new_variants':1,'no_retuning':True,'SAM':False,'production':False,'GPU':False},actions={k:dict(v) for k,v in act.items()}))
        if sum(p.stat().st_size for p in out.iterdir())>=DISK:raise TimeoutError('output disk envelope')
        cap(35)
        for v in ('folds','truth'):
            z=spec[v];verify(ROOT/z['path'],z['sha256'])
        gf=rd(ROOT/spec['folds']['path'])['folds']
        groups={z['stem']:(i,str(z['scene'])) for i,f in enumerate(gf) for z in f}
        if len(groups)!=600 or set(groups)!=set(stems) or len({x[1] for x in groups.values()})!=364:
            raise ValueError('frozen H600 folds/scenes')
        gt,_=truth_inputs(ROOT,spec,stems)
        if list(gt)!=stems or sum(map(len,gt.values()))!=4028:raise ValueError('nominal GT identity')
        scenes={s:i for i,s in enumerate(sorted({d[1] for d in groups.values()}))}
        gix=np.array([scenes[groups[s][1]] for s in stems])
        scope=ROOT/'runs/val/mmd-r4-claude-diagnostics/scene_lists.json'
        from score_s0_base import PINS as base_code
        verify(scope,base_code[str(scope.relative_to(ROOT))]);sc=rd(scope)
        if set(sc['shared'])|set(sc['novel'])!=set(stems) or set(sc['shared'])&set(sc['novel']):
            raise ValueError('frozen scene strata')
        strata=[set(sc[k]) for k in ('shared','novel')]
        draws=np.random.default_rng(SEED).multinomial(364,np.full(364,1/364),size=DRAWS)[:,gix]
        weights=np.vstack([np.ones(600,dtype=int),draws,
          *[np.array([int(groups[s][0]==i) for s in stems]) for i in range(5)],
          *[np.array([int(s in q) for s in stems]) for q in strata]])
        cnt=np.array([np.bincount([b.category for b in gt[s]],minlength=12) for s in stems])
        ix=np.r_[0,np.cumsum(cnt.sum(1))][:-1]
        pair,=p1.frozen_functions('runs/research/r22-kiro-20261215/r22.py',['paired'],{'np':np,'njit':njit})
        def assess(p):
            cap(3);return p1.numerical_witnesses(p,stems,gt,weights,groups,cnt,ix,pair)
        def official_pc(o):
            return 100*np.asarray([list(o['per_class'][c]['by_iou'].values()) for c in CLASSES])
        def view(d):
            return dict(delta_pp=d[0].tolist(),ci95_pp=np.quantile(d[1:1+DRAWS],[.025,.975],axis=0).tolist(),
                        five_folds_pp=d[1+DRAWS:6+DRAWS].tolist(),shared_novel_pp=d[6+DRAWS:8+DRAWS].tolist())
        results={};delta={}
        for k in POOLS:
            base,new=assess(anchors[k]),assess(pred[k])
            if not np.allclose(base['pc'],official_pc(official[k]['full']),atol=1e-9,rtol=0):
                raise ValueError('sealed baseline nominal AP mismatch')
            cap(3)
            if not np.allclose(official_pc(score_competition(gt,pred[k])),new['pc'],atol=1e-9,rtol=0):
                raise ValueError('exact official scorer deviation')
            delta[k]=new['ap']-base['ap']
            results[k]=dict(**view(delta[k]),baseline_ap_pct=base['ap'][0].tolist(),ap_pct=new['ap'][0].tolist(),
                 matched_new=(new['winners']&~base['winners']).sum(0).tolist(),matched_lost=(base['winners']&~new['winners']).sum(0).tolist(),
                 actions=dict(act[k]))
            print('scored',k,'terra-mean',round(float(delta[k][0,0]),6),'pp',flush=True)
        peak=int((g/'memory.peak').read_text())
        atomic(out/'complete.json',dict(arm='terra-mean',status='COMPLETE',scope='H600 Clean1400-25/Mixed25 S0-only, exploratory historical migration',
          results=results,clean_minus_mixed_change=view(delta['Clean1400-25']-delta['Mixed25']),draws=DRAWS,
          order=['mAP50-95',*map(float,IOU_THRESHOLDS)],seals=seals,source=bank_receipt,nominal_pool_weight=42.5,
          gpu_s=0,swap=0,wall_s=monotonic()-t0+PREP_WALL,process_core_s=pressure_cpu()+PREP_CPU,rss_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,cgroup_peak_bytes=peak))
    return g


if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('exact bound service run directory')
    result=Path(sys.argv[1])
    try:run(result)
    except Exception as e:
        if result.is_dir():
            (result/'error.json').write_text(json.dumps(dict(state='ENGINEERING_STOP',error=str(e),process_core_s=process_time())))
        raise
