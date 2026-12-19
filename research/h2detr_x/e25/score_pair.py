"""Independent CPU replay from existing E10 and E25 H600 banks. Not a GPU stage."""
from __future__ import annotations
from dataclasses import replace
import fcntl
import gzip
import json
import math
import os
from pathlib import Path
import pickle
import re
import resource
import subprocess as sp
import sys
import time

import runtime as R
from export_h600 import M

CORE_SHA='4299242d61acc47a0d83d70710de67942832648a2ad225b1435dc2a9035311d9'
CUTOFF=.001
NATIVE_NMS=.70
WBF=.75
BACKEND_NMS=.90
POOLS=dict(P2E2=38.5,P13E2=42.5)
MODES=('id','hflip')
CPU_LIMIT=1500
CPU_RAM=5<<30
CPU_UNIT='mmd-'+R.RUN+'-score.service'
CPU_GUARD=R.ROOT/'runs/ops/cpu-sidecar-guard-20261217a'
OLD_AUTH={'Sentinel_13eff4a5551c8191adfb26ca25ec96ef','Sentinel_6538151e5ff08191b90974ecf67cb332'}


def score_cap(out,end_receipt_sha,permit_sha):
    R.must(os.getenv('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={6}
           and out.parent==R.OUT and not out.exists() and
           'MMD_GPU_LOCK_FD' not in os.environ and 'MMD_QUEUE_RUN_TOKEN' not in os.environ,
           'use original CPU6 guard; GPU authority is not inherited')
    c=R.cg()
    R.must(c.name==CPU_UNIT and bool(os.environ.get('INVOCATION_ID'))
           and int((c/'memory.max').read_text())<=CPU_RAM
           and int((c/'memory.swap.max').read_text())==0
           and 0<resource.getrlimit(resource.RLIMIT_CPU)[0]<=CPU_LIMIT,'unprotected score cgroup/CPU budget')
    pp=R.OUT/'cpu-score-permit.json'
    z=R.read(pp)
    R.must(R.sha(pp)==permit_sha and re.fullmatch(r'Sentinel_[0-9a-f]{32}',z['approval'])
           and z['approval'] not in OLD_AUTH and z['unit']==CPU_UNIT and z['core']==6
           and z['e10_candidate_sha256']==R.PREVIOUS_BANK and z['e25_native_receipt_sha256']==end_receipt_sha
           and z['cpu_core_seconds']==CPU_LIMIT
           and z['wall_seconds']<=CPU_LIMIT and z['wall_seconds']>30,
           'missing distinct actual 25-core-minute paired score approval')
    R.ready(z['ready_sha256'])
    a=sp.run(['systemctl','--user','is-active','--quiet','mmd-cpu-sidecar-guard-20261217a.service'],timeout=5)
    R.must(a.returncode==0,'native CPU guard not active')
    lease=R.read(CPU_GUARD/'state.json')['units'][CPU_UNIT]
    R.must(lease['cpus']==[6] and lease['swap_ceiling']==0 and
           int((c/'memory.max').read_text())<=lease['memory_ceiling']<=CPU_RAM,
           'no exact CPU6 low-priority reservation')
    guard=R.module(R.HOST,'h2x_e25_cpu_score_host').RuntimeGuard(lambda d:print(d,flush=True))
    started=time.monotonic()
    def check():
        q=R.read(R.Q)
        R.must(q['paused'] and q['pause_policy']['manual'] and q['pause_policy']['system'] is None
            and not q.get('release_fence') and not any(x['status']=='running' and x['spec'].get('gpu',True) for x in q['tasks']),
            'CPU score needs a genuine idle/held queue, do not interrupt active work')
        guard.check()
        m=R.mem(c)
        R.must(m['cpu_s']<CPU_LIMIT-5 and time.monotonic()-started<z['wall_seconds']-5
            and m['memory.peak']<=CPU_RAM and m['memory.swap.current']==0, 'paired score budget reached')
    check()
    return check


def read_bank(p,receipt_sha,endpoint,steps,stems):
    q=p/'native.receipt.json';r=R.read(q)
    R.must(R.sha(q)==receipt_sha and r['endpoint_sha256']==endpoint and r['steps']==steps
           and r['images']==600 and r['train_overlap']==0 and r['views']==list(MODES)
           and r['manifest_sha256']==M.MAN_SHA,'mismatched candidate lineage/contract')
    f=p/'native.json.gz';R.must(R.sha(f)==r['raw_sha256'],'candidate payload changed')
    with gzip.open(f,'rt') as h:x=json.load(h)
    R.must(set(x)==set(stems),'candidate missing H600 image')
    for row in x.values():
        R.must(set(row)==set(MODES),'native views differ')
        for boxes in row.values():
            R.must(0<=len(boxes)<=300 and all(len(b)==6 and all(math.isfinite(v) for v in b)
                    and int(b[0])==b[0] and 0<=b[0]<12 and min(b[3:5])>0 and 0<=b[5]<=1 for b in boxes),
                    'invalid model rows')
    return x,r['raw_sha256']


def run(out,end_receipt_sha,check):
    check();start=time.monotonic()
    out.mkdir(mode=0o700)
    import numpy as np
    train,_,s=M.dataset_contract(R.ROOT)
    endpoint=R.evidence()[-1]
    R.must(endpoint['optimizer_steps']==R.TARGET,'only actual independently verified E25 is comparable')
    e10,b10=read_bank(R.PREVIOUS/'h600',R.PREVIOUS_NATIVE,R.INIT_SHA,R.START_STEP,s)
    R.must(b10==R.PREVIOUS_BANK,'original E10 bank changed')
    e25,b25=read_bank(R.OUT/'h600',end_receipt_sha,endpoint['sha256'],R.TARGET,s)
    lib=R.ROOT/M.STAGE2
    R.must(R.sha(lib/'core.py')==CORE_SHA,'mature pool code diverged')
    sys.path[:0]=[str(lib),str(R.ROOT)]
    import core as O
    from e05_competition_eval import top_predictions
    from postproc_eval import fuse,submit
    from r9_cpu.d2_rt_duplicates_lib import nms
    from research.r44_production.fusion import make_pool,pool_features
    R.must(Path(O.__file__).resolve()==(lib/'core.py').resolve() and set(O.stems)==set(s),'wrong matched pool')
    names=[name for name,*_ in O.streams]
    R.must(len(names)==len(set(names))==25 and names.count('C3')==1,'wrong frozen pool identity')
    slot=names.index('C3')
    def prepare(raw,modes):
        unpack=O.E.unpack({s:[b for m in modes for b in raw[s][m]] for s in O.stems})
        return {s:nms([b for b in v if b.confidence>=CUTOFF],NATIVE_NMS) for s,v in unpack.items()}
    tta={'E10':prepare(e10,MODES),'E25':prepare(e25,MODES)}
    native={'E10':prepare(e10,('id',)),'E25':prepare(e25,('id',))}
    del e10,e25
    arms={tag+'/'+k:{s:top_predictions(v) for s,v in b.items()}
          for tag in ('E10','E25') for k,b in (('native-id',native[tag]),('native-id-hflip',tta[tag]))}
    def match(b):return (b.category,tuple(b.xywh),b.confidence)
    for pool,total in POOLS.items():
        O.switch(pool);w=O.ww.tolist()
        R.must(w[slot]==4 and sum(w)==total,'fixed mature reference membership changed')
        block={k:{} for k in ('REF','E10-C3','E25-C3','E10-add2','E25-add2')}
        for i,s in enumerate(O.stems):
            if i%32==0:check()
            per=[b[s] for _,b,_ in O.streams]
            witnesses=[per[O.ix[k]] for k in ('R6','R7')]
            def call(inputs,weights,tw):
                p,kind=make_pool(fuse(inputs,WBF,weights),O.c4[s],O.best[s],tw,O.cfg['best_weight'])
                pred=np.clip(O.heads[O.fold[s]].predict(pool_features(p,*witnesses,kind,'TransferExpanded')),.001,1.)
                return submit(nms([replace(b,confidence=float(np.sqrt(b.confidence*q))) for b,q in zip(p,pred)],BACKEND_NMS),0)
            ref=call(per,w,total)
            R.must(list(map(match,ref))==list(map(match,O.refs[pool][s])),'frozen REF row mismatch '+pool)
            block['REF'][s]=ref
            for tag in tta:
                x=tta[tag][s]
                block[tag+'-C3'][s]=call(per[:slot]+[x]+per[slot+1:],w,total)
                block[tag+'-add2'][s]=call(per+[x],w+[2],total+2)
        arms.update({pool+'/'+k:v for k,v in block.items()})
    path=out/'sealed-arms.pkl';tmp=path.with_suffix('.pending')
    with tmp.open('xb') as h:pickle.dump(arms,h,protocol=5);h.flush();os.fsync(h.fileno())
    os.link(tmp,path);R.fsync_dir(out);tmp.unlink()
    S,gt,ws,cnt,keys=O.evaluation()
    scenes=M.j(M.chk(R.ROOT/'runs/val/mmd-r4a-scene-reviewed.json',M.SCENE_SHA))['scene_groups']
    exposure={str(scenes[s]) for s in train}
    fresh=np.array([int(str(scenes[s]) not in exposure) for s in O.stems])
    R.must(0<fresh.sum()<600,'wrong scene partition')
    ws=np.vstack((ws,fresh))
    policy={}
    pairs={}
    for k,v in arms.items():
        check();z=S.assess_arm(v,gt,O.stems,ws,cnt,keys,None,k)
        policy[k]=dict(ap=z['ap'][0].tolist(),scene_disjoint_ap=z['ap'][-1].tolist(),
            per_class=np.asarray(z['per_class']).mean(1).tolist(),rows=int(z['lengths'].sum()))
        pairs[k]=z['ap']
    contrast={}
    for k,end in pairs.items():
        if 'E25' not in k:continue
        names=[k.replace('E25','E10')]
        if k.split('/')[0] in POOLS:names.insert(0,k.split('/')[0]+'/REF')
        for ref in names:
            delta=end-pairs[ref]
            contrast[k+' minus '+ref]=dict(ap_delta=delta[0].tolist(),
                paired_scene_ci95=np.quantile(delta[1:601],[.025,.975],axis=0).tolist(),
                folds=delta[601:606].tolist(),scene_disjoint_delta=delta[-1].tolist())
    check();R.publish(out/'metrics.json',dict(status='FORMAL_H600_PAIRED_E10_E25_S0',stems=600,
        train_image_overlap=0,scene_disjoint_images=int(fresh.sum()),e10_bank=b10,e25_bank=b25,
        exact_refs={k:600 for k in POOLS},arms_sha256=R.sha(path),metrics=policy,contrast=contrast,
        wall_s=time.monotonic()-start,cpu_s=time.process_time(),test1000_read=False))


if __name__=='__main__':
    out,sha,permit=Path(sys.argv[1]).resolve(),sys.argv[2],sys.argv[3]
    check=score_cap(out,sha,permit)
    with (CPU_GUARD/'replay-heavy.lock').open('r+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(out,sha,check)
