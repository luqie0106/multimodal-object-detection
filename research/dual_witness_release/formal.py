"""Frozen 9e2adb9 DWR: historical mature H600, three locked arms, one run."""
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from collections import Counter

START=time.monotonic()
OUT=Path(__file__).resolve().parent
ROOT=Path.cwd()
CORE=ROOT/'runs/research/mature-replay-20261217a/joint/core.py'
CORE_SHA='59890746152df9d25786f367b4cd44c51ad08b572ca02e684729448d17a5ebea'
PROTOTYPE='9e2adb9fa0eb62f5ddf5ec044db74b4b4806e40a'
APPROVAL='Sentinel_eb26b2e5110c8191b11b047273dbb3f5'
BANKS={
 'D': ('XFinal','runs/ops/r28-jobs/mmd-r28-x-1024-cpu3/managed/final/candidates.json.gz','130487c7593187563636cb9f7ebc6505fad82c10c9a620e40c8d42c2631e57b3'),
 'E': ('ECDet','runs/research/irx-r12-20261213a/train/final_export/final_ema_h600_raw_top300.json','537443f994342e54f44e391e373c24bfd90bcdfe6d3e97ae30b917d902202fec'),
 'R': ('RF-native-Final','runs/val/mmd-r12-rf-native/job-20261128-210723/result/candidates.json.gz','afc2e94e017b341907d0b561b46605389bbadae357856c92a29abfc5b83af895'),
}
POOLS=('P2E2','P13E2')
ARMS=('REF','DWR','GEOM-same-ticket')
LIM_CPU=720.; LIM_DISK=int(.3*2**30)
CG=Path('/sys/fs/cgroup') / Path('/proc/self/cgroup').read_text().strip().split('::')[-1].lstrip('/')
START_CPU=time.process_time()
def SHA(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()
def write(name,data):
    p=OUT/name
    tmp=p.with_suffix(p.suffix+'.tmp')
    with tmp.open('x') as f:json.dump(data,f,indent=2,allow_nan=False,default=lambda a:a.tolist());f.write('\n')
    assert not p.exists()
    tmp.rename(p)
def guard():
    stats=dict(x.split() for x in (CG/'cpu.stat').read_text().splitlines())
    use=float(stats['usage_usec'])/1e6
    if use>=LIM_CPU-3:raise RuntimeError(('cpu_budget',use))
    n=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())
    if n>LIM_DISK:raise RuntimeError(('disk_budget',n))
    mem=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))
    if mem<2*1024**2:raise RuntimeError(('coexistence_memory_available_kib',mem))
    for name in ('io','memory'):
        psi=float(Path('/proc/pressure',name).read_text().splitlines()[1].split()[1].split('=')[1])
        if psi>2.:raise RuntimeError(('coexistence_pressure_full_avg10',name,psi))
    return use
def stats(notes):
    out=Counter()
    for n in notes:
        for k in ('checked','certified','fallback_nonlocal','fallback_no_capacity'):
            out[k]+=n[k]
        out['released']+=(n['action']=='release')
        out['control_differs']+=n['control_differs']
        out['displaced_tail']+=len(n.get('dropped',[]))
    return dict(out)
def serial(b):return (b.category,*b.xywh,b.confidence)
def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.sched_getaffinity(0)=={6}
    assert (CG/'memory.swap.max').read_text().strip()=='0'
    assert SHA(CORE)==CORE_SHA
    sys.path[:0]=[str(OUT),str(CORE.parent)]
    import core as c
    from mature_bridge import raw_bare,from_mature_core
    import numpy as np
    guard()
    rec={r['name']:r for r in c.records}
    raw={}
    prov={}
    for k,(slot,rel,h) in BANKS.items():
        p=ROOT/rel
        assert SHA(p)==h,k
        if k=='E':assert p==c.IRX and c.PROTECTED[p]==h
        else:
            assert c.Ev.checked(ROOT,rec[slot])==p and rec[slot]['sha256']==h and rec[slot]['nms']==.7,k
        doc=c.P.read(p)
        doc=doc['rows'] if k=='E' else doc
        assert set(doc)==set(c.stems),k
        raw[k]=doc
        prov[k]=dict(slot=slot,sha256=h,min_rows=min(map(len,doc.values())),max_rows=max(map(len,doc.values())),
                     rows=sum(map(len,doc.values())),identity='archived row ordinal',route='historical pre-native-NMS')
    print('PREP',guard(),flush=True)
    def one(p,s):
        pp=[rows[s] for _,rows,_ in c.streams]
        witnesses=[x for k,d in raw.items() for x in raw_bare(d[s],family=k,route=BANKS[k][0])]
        a,n=from_mature_core(c,pp,s,witnesses,expected_stock=c.refs[p][s])
        assert all(len(z)<=100 and all(c.valid_box(b) for b in z) for z in a.values())
        return a,n
    # Deterministic equal-spaced indices, chosen solely from the existing manifest order.
    gate=[c.stems[(i*600)//32] for i in range(32)]
    work={p:{a:{} for a in ARMS} for p in POOLS}
    notes={p:{} for p in POOLS}
    begin=guard()
    def batch(p,b):
        c.switch(p)
        for j,s in enumerate(b):
            a,n=one(p,s)
            for k,v in a.items():work[p][k][s]=v
            notes[p][s]=n
            if j%25==0:guard()
            if (j+1)%100==0:print('UNLABELLED',p,len(notes[p]),guard(),flush=True)
    for p in POOLS:batch(p,gate)
    now=guard()
    estimate=(now-begin)/64*1136*1.2+now+70
    write('admission.json',dict(images=32,pool_rows=64,anchor_parity=True,labels_opened=False,raw=prov,
         prototype=PROTOTYPE,approval=APPROVAL,core_sha256=CORE_SHA,cpu_s=now,projected_cpu_s=estimate,
         thresholds=dict(terminal=.9,own_margin=.03,association=.75,seat_cap=100),
         summary={p:stats(list(n.values())) for p,n in notes.items()}))
    print('GATE',now,estimate,flush=True)
    if estimate>LIM_CPU:raise RuntimeError(('unlabelled_resource_forecast',estimate))
    for p in POOLS:
        batch(p,(s for s in c.stems if s not in notes[p]))
        for a in ARMS:work[p][a]={s:work[p][a][s] for s in c.stems}
        assert list(work[p]['REF'])==c.stems and len(notes[p])==600
    eligible={p:stats(list(n.values())) for p,n in notes.items()}
    print('SEALED IDENTITY/ELIGIBILITY',eligible,guard(),flush=True)
    changes={p:{s:dict(notes[p][s], output={k:[serial(b) for b in work[p][k][s]] for k in ARMS})
                  for s in c.stems if notes[p][s]['action']=='release'} for p in POOLS}
    # Changed identity, geometries and local action provenance sealed before loading GT.
    write('locked-actions.json',dict(counts=eligible,changes=changes))
    seal=SHA(OUT/'locked-actions.json')
    del changes,raw,notes
    gc.collect()
    result=dict(prototype=PROTOTYPE,approval=APPROVAL,paired_scene_count=364,anchors={p:c.scope[p]['sha256'] for p in POOLS},
                core_sha256=CORE_SHA,raw=prov,action_seal=seal,opportunity=eligible,
                scores={},cpu_s=guard(),wall_s=time.monotonic()-START)
    if not any(n['released'] for n in eligible.values()):
        result.update(outcome='STOP_NO_LEGAL_TOP100_ACTION',new_scoring=False,
             archived_reference={p:c.scope[p]['irx_pct'] for p in POOLS})
        assert all(work[p]['REF']==work[p]['DWR']==work[p]['GEOM-same-ticket'] for p in POOLS)
        write('RESULT.json',result)
        return
    S,gt,ws,cnt,keys=c.evaluation()
    cols=[0,1,6,9,10]  # mAP, AP50, AP75, AP90, AP95
    measures=('mAP50-95','AP50','AP75','AP90','AP95')
    for p in POOLS:
        bank=work.pop(p)
        scored={}
        for j,a in enumerate(ARMS):
            guard()
            same=next((b for b in ARMS[:j] if bank[b]==bank[a]),None)
            scored[a]=scored[same] if same else S.assess_arm(bank[a],gt,c.stems,ws,cnt,keys,None,p+'-'+a)
        assert abs(scored['REF']['ap'][0,0]-c.scope[p]['irx_pct']['mAP50-95'])<1e-8,p
        result['scores'][p]={}
        for a,s in scored.items():
            paired={}
            for target in ('REF','GEOM-same-ticket') if a=='DWR' else ('REF',):
                d=c.delta(s,scored[target])
                paired[target]=dict(delta_pp=dict(zip(measures,d['delta'][cols])),
                     scene_ci95_pp=dict(zip(measures,d['ci95'][:,cols].T)),fold_mAP_delta_pp=d['fold'],
                     matched_gt_recovered=d['new'],matched_gt_damaged=d['loss'],matched_gt_baseline=d['old'])
            result['scores'][p][a]=dict(metrics_pct=dict(zip(measures,s['ap'][0,cols])),
                rows=s['lengths'].sum(),comparison=paired,per_class_AP=s['per_class'])
        np.savez_compressed(OUT/(p+'-score.npz'),stems=c.stems,
           **{a+'_'+k:v[k] for a,v in scored.items() for k in ('ap','winners','lengths')})
        del bank,scored
        gc.collect()
    result.update(outcome='COMPLETE',new_scoring=True,cpu_s=guard(),wall_s=time.monotonic()-START)
    write('RESULT.json',result)

if __name__=='__main__':
    try:
        main()
    except Exception as e:
        write('STOP.json',dict(outcome='ENGINEERING_STOP',exception=type(e).__name__,detail=str(e),
             cpu_process_s=time.process_time(),wall_s=time.monotonic()-START,approval=APPROVAL))
        raise
