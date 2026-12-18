"""One approved frozen discovery/reserve trial. No GPU, images, fitting or SAM."""
from collections import Counter
from hashlib import sha256
import gc
import json
import math
import os
from pathlib import Path
import pickle
import sys
import time

ROOT=Path.cwd()
OUT=Path(__file__).resolve().parent
CORE=ROOT/'runs/research/mature-replay-20261217a/joint/core.py'
CORE_SHA='59890746152df9d25786f367b4cd44c51ad08b572ca02e684729448d17a5ebea'
FROZEN='f7b3eac315460e9f825667c2c26142135453fc4a'
PROTOTYPE_SHA='cf4ae31aa82b968a52eb7a3404f391f69a14dc8a6fc2fb1439007d1452b5dadc'
POOLS=('P2E2','P13E2')
WEIGHTS=('YOLO','RT','DFINE','RF','DEIMv2','LT','IRX')
ORDER=('REF',*(f'W-{g}' for g in WEIGHTS),'G_TARGET','G_BLIND')
WINNERS=ORDER[1:-1]
CG=Path('/sys/fs/cgroup') / Path('/proc/self/cgroup').read_text().strip().split('::')[-1].lstrip('/')
MAX_CORE=1500.
MAX_DISK=int(.5*2**30)
ST=time.monotonic()
MS=('mAP50-95','AP50','AP75','AP90','AP95')
IX=[0,1,6,9,10]
def sha(p):
    h=sha256()
    with p.open('rb') as f:
        for z in iter(lambda:f.read(2**20),b''):h.update(z)
    return h.hexdigest()
def put(p,obj):
    file=OUT/p; tmp=file.with_suffix(file.suffix+'.tmp')
    with tmp.open('x') as fx:json.dump(obj,fx,indent=2,allow_nan=False,default=lambda a:a.tolist());fx.write('\n')
    if file.exists():raise IOError(f'existing {p}')
    tmp.rename(file)
def cpu():
    return int(dict(x.split() for x in (CG/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6
def resources(*,initial=False):
    u=cpu()
    if u>=MAX_CORE-6:raise RuntimeError(('aggregate CPU budget',u))
    disk=sum(q.stat().st_size for q in OUT.rglob('*') if q.is_file())
    if disk>=MAX_DISK:raise RuntimeError(('new disk cap',disk))
    mem=int(next(r.split()[1] for r in Path('/proc/meminfo').read_text().splitlines() if r.startswith('MemAvailable:')))
    if mem<(6 if initial else 3)*1024**2:raise RuntimeError(('coexistence memory',mem))
    for p in ('memory','io'):
        def recent():
            return float(Path('/proc/pressure',p).read_text().splitlines()[1].split()[1].split('=')[1])
        if recent()>2.00:
            time.sleep(1.)
            if recent()>2.00:raise RuntimeError(('coexistence sustained pressure',p,recent()))
    return u

def official_inputs(c,stems):
    # One legacy archive holds all H600 labels; deliver only the current
    # stage's labels and dimensions to the unchanged official scorer.
    from collections import Counter
    import numpy as np
    sys.path.insert(0,str(c.R/'ap-preservation-a-20261216a'))
    import assess as S
    S.ledger.Counter=Counter
    for k in ('truth','folds','dimensions'):c.Ev.checked(ROOT,c.spec[k])
    raw=c.P.read(c.Ev.checked(ROOT,c.spec['truth']))
    if set(raw)!=set(c.stems):raise ValueError('old GT identity differs')
    gt=c.E.unpack({s:raw[s] for s in stems}); del raw
    olddim=c.P.read(c.Ev.checked(ROOT,c.spec['dimensions']))
    assert set(stems)<=set(olddim) and all(len(olddim[s])==2 and min(olddim[s])>0 for s in stems)
    fields=c.P.read(c.Ev.checked(ROOT,c.spec['folds']))['folds']
    scene={r['stem']:str(r['scene']) for f in fields for r in f}
    g=sorted({scene[s] for s in stems})
    ix={x:i for i,x in enumerate(g)}
    ids=np.array([ix[scene[s]] for s in stems])
    draw=np.random.default_rng(20261207).multinomial(len(g),np.full(len(g),1/len(g)),size=600)[:,ids]
    ws=np.vstack([np.ones(len(stems),dtype=int),draw,*[
        np.asarray([int(c.fold[s]==k) for s in stems]) for k in range(5)]])
    count=np.array([np.bincount([r.category for r in gt[s]],minlength=12) for s in stems])
    keys={(s,j):i for i,(s,j) in enumerate((s,j) for s in stems for j in range(len(gt[s])))}
    if len(g)!=182:raise ValueError('frozen scene split cardinality differs')
    return S,gt,ws,count,keys,dict(scenes=len(g),images=len(stems),GT=count.sum(0),
       fold_images=ws[601:].sum(1),truth_sha256=c.spec['truth']['sha256'])

def score_stage(c,name,stems,seals):
    import numpy as np
    S,gt,ws,cnt,keys,meta=official_inputs(c,stems)
    result={}
    for pool,asset in seals.items():
        resources()
        p=OUT/asset['file']
        if sha(p)!=asset['sha256']:raise ValueError('stage output seal differs')
        with p.open('rb') as f:bank=pickle.load(f)
        old={}
        for a,z in bank.items():
            if list(z)!=list(stems):raise ValueError('prediction/image ordering mismatch')
            resources()
            same=next((k for k,v in old.items() if bank[k]==z),None)
            old[a]=(old[same] if same else S.assess_arm(z,gt,stems,ws,cnt,keys,None,name+'-'+pool+'-'+a))
        result[pool]={}
        for a,cur in old.items():
            pp={}
            against=('REF','G_BLIND') if a=='G_TARGET' else ('REF',)
            for k in against:
                d=c.delta(cur,old[k])
                pp[k]=dict(delta_pp=dict(zip(MS,d['delta'][IX])),scene_ci95_pp=dict(zip(MS,d['ci95'][:,IX].T)),
                    fold_mAP_delta_pp=d['fold'],new_GT=d['new'],damaged_GT=d['loss'],reference_GT=d['old'])
            result[pool][a]=dict(metrics_pct=dict(zip(MS,cur['ap'][0,IX])),comparison=pp,rows=cur['lengths'].sum(),
                                 class_metrics=cur['per_class'])
        np.savez_compressed(OUT/(name+'-'+pool+'-score.npz'),stems=stems,
          **{a+'_'+k:v[k] for a,v in old.items() for k in ('ap','winners','lengths')})
        del bank,old
        gc.collect()
    return dict(cohort=meta, scores=result)

def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or os.sched_getaffinity(0)!={6}:
        raise RuntimeError('deployment must use isolated core 6 with no GPU')
    if (CG/'memory.swap.max').read_text().strip()!='0':raise RuntimeError('no-swap cgroup required')
    if sha(CORE)!=CORE_SHA or sha(OUT/'prototype.py')!=PROTOTYPE_SHA:
        raise RuntimeError('original code or frozen algorithm did not match')
    resources(initial=True)
    sys.path[:0]=[str(OUT),str(CORE.parent)]
    import core as c
    import prototype as v
    sdoc=c.P.read(c.Ev.checked(ROOT,c.spec['folds']))['folds']
    if c.spec['folds']['sha256']!='b05532eab1779ced64328d93be1d1024fae4b9011a5d1b438b549a51e05d9e5f':
        raise RuntimeError('scene asset differs')
    g={r['stem']:str(r['scene']) for f in sdoc for r in f}
    d,h=v.scene_partition(c.stems,g)
    if (len(d),len(h))!=(325,275):raise ValueError('frozen image counts differ')
    sample=tuple(sorted(d,key=lambda s:sha256(f'VG-v1:scope-admission:{s}'.encode()).digest())[:32])
    left={
        pool:{a:{} for a in ORDER} for pool in POOLS
    }
    counts={p:Counter() for p in POOLS}
    rolehist={p:[] for p in POOLS}
    slots={}
    def step(pool, stems, *, winner=None, pred, stats, events, counter0=0):
        c.switch(pool)
        slots[pool]=dict(families=dict(zip(c.labels,v.MATURE_FAMILY)),weights=dict(zip(c.labels,c.ww)),
                        total=sum(c.ww),anchor=c.scope[pool]['sha256'])
        if winner is None:kw={}
        elif winner=='G_TARGET':kw=dict(weights=(),geometry=True)
        else:kw=dict(weights=(winner[2:],),geometry=False)
        for i,s in enumerate(stems,1):
            pp=[rows[s] for _,rows,_ in c.streams]
            a,n=v.discovery_frame(c,pp,s,c.refs[pool][s],**kw)
            for k,b in a.items():
                if len(b)>100 or not all(c.valid_box(x) for x in b):
                    raise RuntimeError('invalid S0 per-frame output')
                if s in pred[k]:raise RuntimeError('already evaluated same frame in same arm')
                pred[k][s]=b
            for k,b in n.items():stats[k]+=b
            if n.get('eligible_common'):events.append((s,n))
            if i%20==0:resources()
            if i%50==0:print('UNLABELLED',pool,winner or 'discovery',counter0+i,'cpu_s',cpu(),flush=True)
    cold=resources()
    for p in POOLS:step(p,sample,pred=left[p],stats=counts[p],events=rolehist[p])
    used=resources()
    # Reserve branch at most one of [REF+selected W] / [REF+G trace+two NMS].
    # Allocate no less than 35% of full per-pair envelope for either.
    full_pair=(used-cold)/64
    predicted=used+1.2*(586*full_pair+550*.35*full_pair+70.)
    put('admission.json',dict(frozen=FROZEN,scope='mature S0',labels_opened=False,
        sample_per_pool=len(sample),verified_pairs=64,exact_anchor=True,exact_WBF_trace=True,
        initial_cpu_s=cold,used_cpu_s=used,projected_total_cpu_s=predicted,counts=counts))
    print('GATE_PASSED_EXACT_ANCHOR',used,predicted,counts,flush=True)
    if predicted>MAX_CORE:raise RuntimeError(('resource forecast over hard limit',predicted))
    def seal(stage,stems,preds,stats,events):
        files={}
        for p,bank in preds.items():
            for a in bank:
                if set(bank[a])!=set(stems):raise ValueError('incomplete stage')
                bank[a]={s:bank[a][s] for s in stems}
            dst=OUT/(stage+'-'+p+'.pkl')
            with dst.open('xb') as fp:pickle.dump(bank,fp,protocol=5)
            events_path=stage+'-'+p+'-geometry-audit.json'
            put(events_path,dict(counts=stats[p],action_frames=events[p]))
            files[p]=dict(file=dst.name,sha256=sha(dst),geometry_audit=events_path,
                          geometry_audit_sha256=sha(OUT/events_path),counts=stats[p])
            resources()
        put(stage+'-sealed.json',dict(files=files,slots=slots,scope_size=len(stems)))
        return files
    for p in POOLS:step(p,(s for s in d if s not in left[p]['REF']),pred=left[p],
                       stats=counts[p],events=rolehist[p],counter0=32)
    odk=seal('discovery',d,left,counts,rolehist)
    del left,counts,rolehist
    gc.collect()
    disc=score_stage(c,'discovery',d,odk)
    val={k:math.fsum(disc['scores'][p][k]['comparison']['REF']['delta_pp']['mAP50-95'] for p in POOLS)/2
         for k in WINNERS}
    winner=max(WINNERS,key=val.__getitem__)
    winner=winner if val[winner]>0 else None
    put('selection.json',dict(frozen=FROZEN,winner=winner,discovery_mean_delta_pp=val,reserve_outcomes_used=False,
          discovery_seal=sha(OUT/'discovery-sealed.json')))
    sel=sha(OUT/'selection.json')
    put('discovery-result.json',disc)
    print('DISCOVERY_COMPLETE',winner,val,resources(),flush=True)
    result=dict(frozen=FROZEN,core_sha256=CORE_SHA,selection_sha256=sel,
       discovery=disc,selection=dict(winner=winner,mean_delta_pp=val),discovery_input_seals=odk,original_slots=slots,
       reserve=None,score_calls_planned=dict(discovery=20,reserve=(6 if winner=='G_TARGET' else 4) if winner else 0))
    if winner is not None:
        order=('REF','G_TARGET','G_BLIND') if winner=='G_TARGET' else ('REF',winner)
        reserve={p:{a:{} for a in order} for p in POOLS}
        rc={p:Counter() for p in POOLS}
        re={p:[] for p in POOLS}
        for p in POOLS:step(p,h,winner=winner,pred=reserve[p],stats=rc[p],events=re[p])
        rdk=seal('reserve',h,reserve,rc,re)
        del reserve,rc,re
        gc.collect()
        assert sha(OUT/'selection.json')==sel
        result.update(reserve=score_stage(c,'reserve',h,rdk),reserve_input_seals=rdk)
    result.update(outcome='COMPLETE' if winner else 'COMPLETE_NO_POSITIVE_DISCOVERY',cpu_s=resources(),
                  wall_s=time.monotonic()-ST, prod_sam_calls=0,gpu_calls=0)
    put('RESULT.json',result)
    print('TERMINAL',result['outcome'],result['cpu_s'],winner,flush=True)

if __name__=='__main__':
    try:
        main()
    except Exception as e:
        put('STOP.json',dict(type=type(e).__name__,message=str(e),cpu_s=cpu(),wall_s=time.monotonic()-ST))
        raise
