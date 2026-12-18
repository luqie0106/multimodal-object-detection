"""Exactly one historical geometric rule, two sealed S0 endpoints, single-core CPU."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import monotonic, process_time
import argparse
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
DONOR=ROOT/'runs/val/mmd-r15-jobs/job-20261129-003315/deimv2-large-1400/final'
W_FINAL='2a7062702a43803525025bb9ffdc5d9a21b53329ce93fda2f7b49d5f8b6450d4'
W_RAW='944b0962044725637aa192afb91c9dd7b336f043d36a7e90c8a48f0a6ca2e547'
W_REPORT='103d9c7a767ede739892e855ecdd6e620a8f97a09e321e9b9481eb6436f3296d'
POOLS={'Mixed25':'full','Clean1400-25':'clean'}
SLOTS=(12,13,14)
CPU={'r20':240,'r16':360}
WALL={'r20':420,'r16':540}
MEM=2684354560
DISK=150*1024**2
ALPHA=.50
LAMBDA=.03
DUP=.98
SEED=20261207
DRAWS=300

def sh(path):
    h=sha256()
    with Path(path).open('rb') as f:
        for s in iter(lambda:f.read(1024**2),b''):h.update(s)
    return h.hexdigest()

def check(path,sha):
    if sh(path)!=sha:raise ValueError('source differs: '+str(path))

def admission(arm):
    if Path.cwd()!=ROOT or os.environ.get('CUDA_VISIBLE_DEVICES')!='' or not os.environ.get('INVOCATION_ID'):
        raise ValueError('native systemd CPU-only path required')
    if os.sched_getaffinity(0)!={6} or resource.getrlimit(resource.RLIMIT_CPU)[0]>CPU[arm]:
        raise ValueError('one physical core and CPU ceiling required')
    g=Path('/sys/fs/cgroup')/next(l.split('::',1)[1].lstrip('/') for l in Path('/proc/self/cgroup').read_text().splitlines() if l.startswith('0::'))
    for k,v in {'memory.max':str(MEM),'memory.swap.max':'0','memory.swap.current':'0'}.items():
        if (g/k).read_text().strip()!=v:raise ValueError('systemd cgroup '+k)
    return g

def r20_move(anchor, donor, C):
    import numpy as np
    from e05_competition_eval import Box
    from r9_cpu.util import arr,iou_matrix
    C['baseline_rows']+=len(anchor)
    if not anchor or not donor:return anchor
    bc,bx,_=arr(anchor);nc,nx,_=arr(donor)
    M=iou_matrix(bx,nx)*(bc[:,None]==nc[None,:])
    j=M.argmax(1);q=M.max(1)
    used=set();out=[]
    for i,b in enumerate(anchor):
        if q[i]>=.50:
            C['qualified_seats']+=1
            k=int(j[i]);used.add(k)
            b2=Box(b.category,tuple((1-ALPHA)*np.asarray(b.xywh)+ALPHA*np.asarray(donor[k].xywh)),b.confidence)
            C['coordinates_changed']+=b2.xywh!=b.xywh
            out.append(b2)
        else:out.append(b)
    C['donor_ordinal_unique_per_image']+=len(used)
    if [(b.category,b.confidence) for b in out]!=[(b.category,b.confidence) for b in anchor]:
        raise ValueError('R20 changed class/score/order/seat')
    C['changed_images']+=out!=anchor
    return out

def r16_tail(anchor, source, C):
    import numpy as np
    from e05_competition_eval import Box, valid_box
    from postproc_eval import CUTOFF, submit
    from r9_cpu.d2_rt_duplicates_lib import nms
    from r9_cpu.util import arr,iou_matrix
    if submit(anchor,0)!=anchor:
        raise ValueError('sealed anchor is not exactly unchanged under original submit cutoff/competition')
    cl,xy,_=arr(anchor);new=[];origin={};origkeys={id(b) for b in anchor}
    C['baseline_rows']+=len(anchor)
    for slot in SLOTS:
        # R14 load native R,D uses .70; R15 per_model_lists F also .70. Each once.
        p=f'slot{slot}_'
        v=source[slot];C[p+'native_input']+=len(v)
        active=nms(v,.70);C[p+'native_nms70']+=len(active)
        eligible=[b for b in active if b.confidence>=CUTOFF];C[p+'eligible_input_cutoff']+=len(eligible)
        if not eligible:continue
        ec,ex,_=arr(eligible);ex=np.clip(ex,0,1)
        positive=(ex[:,2]-ex[:,0])*(ex[:,3]-ex[:,1])>0
        ious=iou_matrix(ex,xy)*(ec[:,None]==cl[None,:])
        near=ious.max(1)>=DUP if len(anchor) else np.zeros(len(eligible),bool)
        C[p+'rejected_duplicate_against_original']+=int((near&positive).sum())
        C[p+'rejected_bad_clipped_area']+=int((~positive).sum())
        for i in np.flatnonzero((~near)&positive):
            x,y,u,v=ex[i]
            b=Box(int(ec[i]),((x+u)/2,(y+v)/2,u-x,v-y),min(float(eligible[i].confidence*LAMBDA),1.0))
            if not valid_box(b):raise ValueError('unexpected R16 clipped donor')
            new.append(b);origin[id(b)]=slot
            C[p+'append_pre_competition']+=1
            C[p+'above_output_cutoff']+=b.confidence>CUTOFF
    out=submit([*anchor,*new],0)
    C['total_accepted_new']+=sum(id(b) in origin for b in out)
    C['displaced_original']+=len(origkeys-{id(b) for b in out})
    for b in out:
        k=origin.get(id(b))
        if k is not None:C[f'slot{k}_kept_top100']+=1
    C['changed_images']+=out!=anchor
    C['rows_after']+=len(out)
    return out

def run(arm,out):
    t0=monotonic();g=admission(arm)
    for p,h in PINS.items():check(ROOT/p,h)
    for p,h in P1_PINS.items():check(P1/p,h)
    sys.path[:0]=[str(ROOT),str(P1)]
    import numpy as np
    from numba import njit
    from threadpoolctl import threadpool_limits
    from e05_competition_eval import Box,CLASSES,IOU_THRESHOLDS,validation_images,top_predictions,score_competition
    from export_final6 import atomic,verify
    from s0_core import IDS,WT,numeric_bank,stream_mapping
    from score_s0_base import SPEC_HASH,IMSHA,rd
    import score_wbf_p1 as p1
    from r38_r39_evaluate import truth_inputs
    import r15_score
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
    banks={};bank_receipt={}
    if arm=='r20':
        check(DONOR/'report.json',W_REPORT);check(DONOR/'candidates.json.gz',W_RAW);z=rd(DONOR/'report.json')
        if z['checkpoint_sha256']!=W_FINAL or z['candidate_sha256']!=W_RAW or z['training_images']!=1400 or z['h600_training_overlap']:
            raise ValueError('R20 historical donor provenance')
        for pool,m in POOLS.items():
            records=[inputs[m][str(j)] for j in IDS[pool]]
            if any(not r.get('checkpoint') or r.get('checkpoint')==W_FINAL or r.get('sha256')==W_RAW for r in records):
                raise ValueError('R20 donor already voting or unproved active endpoint')
        w=r15_score.read_candidate_rows(DONOR/'candidates.json.gz',stems)
        bank_receipt={'report':W_REPORT,'raw':W_RAW,'checkpoint':W_FINAL,'active_pool_donor_vote_count':0}
    else:
        for pool,m in POOLS.items():
            banks[pool]={}
            for j in SLOTS:
                z=inputs[m][str(j)]; f=ROOT/z['path'];h=z['sha256']
                if z.get('selector') or not z.get('checkpoint'):raise ValueError('not a bound native R/D/F route')
                if h not in bank_receipt:
                    check(f,h)
                    bank_receipt[h]=(z['checkpoint'],z['path'],numeric_bank(stream_mapping(f),stems))
                elif bank_receipt[h][:2]!=(z['checkpoint'],z['path']):
                    raise ValueError('conflicting index')
                banks[pool][j]=bank_receipt[h][2]
        bank_receipt={k:{'checkpoint':v[0],'path':v[1]} for k,v in bank_receipt.items()}
    def cap(reserve=0.):
        p=process_time()
        if p+reserve>=CPU[arm]-2 or monotonic()-t0+reserve>=WALL[arm]-5:
            raise TimeoutError('insufficient CPU/wall in original arm envelope')
        if (g/'memory.swap.current').read_text().strip()!='0':
            raise TimeoutError('swap guard')
    pred={k:{} for k in POOLS};act={k:Counter() for k in POOLS}
    with threadpool_limits(limits=1):
        p_start=process_time()
        for i,stem in enumerate(stems,1):
            if i%16==0:cap()
            for k in POOLS:
                p=anchors[k][stem]
                pred[k][stem]=(r20_move(p,w[stem],act[k]) if arm=='r20' else
                    r16_tail(p,{j:p1.pred_rows(Box,banks[k][j][stem]) for j in SLOTS},act[k]))
            if i==32:
                # Carry first32 forward; scoring reserve from measured prior P0,
                # excluding its bigger variant construction. Never drop either pool.
                forecast=process_time()+1.30*(process_time()-p_start)*(568/32)+145
                atomic(out/'admission.json',dict(images_reused=32,GT_open=False,forecast_core_s=forecast,
                        arm=arm,qualifying={k:dict(v) for k,v in act.items()},expected_max_cpu_s=CPU[arm]))
                print('first32',arm,round(forecast,2),'CPU sec',flush=True)
                if forecast>=CPU[arm]-3:raise TimeoutError('full two-pool projection exceeds fixed CPU cap')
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
            print('scored',k,arm,round(float(delta[k][0,0]),6),'pp',flush=True)
        peak=int((g/'memory.peak').read_text())
        atomic(out/'complete.json',dict(arm=arm,status='COMPLETE',scope='H600 Clean1400-25/Mixed25 S0-only, exploratory historical migration',
          results=results,clean_minus_mixed_change=view(delta['Clean1400-25']-delta['Mixed25']),draws=DRAWS,
          order=['mAP50-95',*map(float,IOU_THRESHOLDS)],seals=seals,source=bank_receipt,nominal_pool_weight=42.5,
          gpu_s=0,swap=0,wall_s=monotonic()-t0,process_core_s=process_time(),rss_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,cgroup_peak_bytes=peak))
    return g

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('arm',choices=CPU);p.add_argument('out',type=Path);a=p.parse_args()
    try:
        run(a.arm,a.out)
    except Exception as e:
        if a.out.is_dir():
            (a.out/'error.json').write_text(json.dumps(dict(state='ENGINEERING_STOP',error=str(e),process_core_s=process_time())))
        raise
