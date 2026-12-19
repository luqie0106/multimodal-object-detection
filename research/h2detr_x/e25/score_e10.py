"""Owner-authorized CPU-only exact #199 H600 E10 replay; no E25/weights/CUDA/Test1000."""
from __future__ import annotations
from dataclasses import replace
import math
import os
from pathlib import Path
import pickle
import re
import resource
import signal
import subprocess as sp
import sys
import time

import runtime as R
from score_pair import (M, read_bank, CORE_SHA, POOLS, MODES, NATIVE_NMS,
                        BACKEND_NMS, WBF, CUTOFF, CPU_GUARD, OLD_AUTH)

GPU0_CPU=18*60
RAM=5<<30
WALL=25*60
DISK=256<<20
RUN=R.ROOT/'runs/research/astra-h2x-e10-score-20261219a'
REF=R.ROOT/'runs/research/astra-codetr-l6-b10-append-dual-20261218a/ledger'
REFS={
 'P2E2':('d62dbb4dc0c025e9bf4db583a54d9ca4a842a37a71bdffe32fc29048b4e2aa7f',60.3765),
 'P13E2':('cc622bc532e6182c3cb150665efe0e69f1e809183868b0e60c6e1c603cc08b73',60.4641),
}

def enter(permit,digest):
    started=time.monotonic()
    p=R.read(permit)
    R.must(R.sha(permit)==digest and re.fullmatch(r'Sentinel_[0-9a-f]{32}',p['approval'])
           and p['approval'] not in OLD_AUTH and p['e10_candidate_sha256']==R.PREVIOUS_BANK
           and p['h600_native_receipt_sha256']==R.PREVIOUS_NATIVE and p['cpu_s']==GPU0_CPU
           and 0<p['wall_s']<=WALL and p['memory_bytes']==RAM and p['swap_bytes']==0
           and p['disk_bytes']==DISK and p['gpu_s']==0,'not the fixed CPU-only approval')
    out=RUN/'out';c=R.cg()
    R.must(not out.exists() and permit.resolve()==RUN/'permit.json'
           and os.getenv('CUDA_VISIBLE_DEVICES')=='' and bool(os.getenv('INVOCATION_ID'))
           and 'MMD_GPU_LOCK_FD' not in os.environ and 'MMD_QUEUE_RUN_TOKEN' not in os.environ
           and os.sched_getaffinity(0)=={p['core']} and c.name==p['unit']
           and int((c/'memory.max').read_text())<=RAM and int((c/'memory.swap.max').read_text())==0
           and 0<resource.getrlimit(resource.RLIMIT_CPU)[0]<=GPU0_CPU,'CPU guard/cgroup required')
    q,period=(c/'cpu.max').read_text().split()
    R.must(q.isdigit() and 0<int(q)<=int(period),'single CPU quota required')
    R.must(sp.run(['systemctl','--user','is-active','--quiet','mmd-cpu-sidecar-guard-20261217a.service'],
        timeout=5).returncode==0,'existing CPU guard is inactive')
    lease=R.read(CPU_GUARD/'state.json')['units'][p['unit']]
    R.must(lease['cpus']==[p['core']] and lease['swap_ceiling']==0 and
           int((c/'memory.max').read_text())<=lease['memory_ceiling']<=RAM,'actual CPU reservation missing')
    guard=R.module(R.HOST,'h2x_e10_cpu_host').RuntimeGuard(lambda q:print(q,flush=True))
    def timeout(*a):raise TimeoutError('E10 scoring limit')
    signal.signal(signal.SIGALRM,timeout);signal.signal(signal.SIGXCPU,timeout)
    signal.setitimer(signal.ITIMER_REAL,max(.1,p['wall_s']-5-(time.monotonic()-started)))
    def check():
        guard.check()
        m=R.mem(c)
        R.must(m['cpu_s']<GPU0_CPU-5 and time.monotonic()-started<p['wall_s']-5
               and m['memory.peak']<=RAM and m['memory.swap.current']==0
               and sum(f.stat().st_size for f in out.glob('*') if f.is_file())<DISK,
               'CPU-only score resource limit')
        return m
    check()
    return out,check,started

def run(out,check,started):
    check();out.mkdir(mode=0o700)
    import numpy as np
    t=R.PREVIOUS/'gpu-terminal.json'
    R.must(R.sha(t)==R.PREVIOUS_TERM,'wrong #199 GPU terminal')
    q=R.read(t)
    R.must(q['outcome']=='COMPLETE' and q['verified_gpu_release'] and q['latest']['optimizer_steps']==7000
           and q['latest']['sha256']==R.INIT_SHA and not q['test1000_read'],'unsealed E10 endpoint')
    _,_,stems=M.dataset_contract(R.ROOT)
    raw,bank=read_bank(R.PREVIOUS/'h600',R.PREVIOUS_NATIVE,R.INIT_SHA,7000,stems)
    R.must(bank==R.PREVIOUS_BANK,'actual original bank changed')
    lib=R.ROOT/M.STAGE2
    R.must(R.sha(lib/'core.py')==CORE_SHA,'mature pool implementation drift')
    sys.path[:0]=[str(lib),str(R.ROOT)]
    import core as O
    from e05_competition_eval import top_predictions
    from postproc_eval import fuse,submit
    from r9_cpu.d2_rt_duplicates_lib import nms
    from research.r44_production.fusion import make_pool,pool_features
    R.must(Path(O.__file__).resolve()==(lib/'core.py').resolve() and set(O.stems)==set(stems),
           'not the actual matched E05 mature pool')
    names=[name for name,*_ in O.streams]
    R.must(len(names)==len(set(names))==25 and names.count('C3')==1,'wrong mature stream count')
    slot=names.index('C3')
    def prepare(modes):
        unpack=O.E.unpack({s:[b for m in modes for b in raw[s][m]] for s in O.stems})
        ans={}
        for i,(s,v) in enumerate(unpack.items()):
            if i%48==0:check()
            ans[s]=nms([b for b in v if b.confidence>=CUTOFF],NATIVE_NMS)
        return ans
    native,tta=prepare(('id',)),prepare(MODES)
    del raw
    arms={'native-id':{s:top_predictions(v) for s,v in native.items()},
          'native-id-hflip':{s:top_predictions(v) for s,v in tta.items()}}
    ledger={}
    for pool,total in POOLS.items():
        O.switch(pool);w=O.ww.tolist()
        R.must(w[slot]==4 and sum(w)==total,'fixed mature reference membership drift')
        rh,rp=REFS[pool];file=REF/(pool+'-REF.npz')
        R.must(R.sha(file)==rh,'original frozen REF raw ledger changed')
        with np.load(file,allow_pickle=False) as f:
            R.must(list(f['stems'])==list(O.stems) and abs(float(f['ap'][0,0])-rp)<.00006
                   and list(f['lengths'])==[len(O.refs[pool][s]) for s in O.stems],
                   'REF ledger does not match the actual archived pool order/rows/formal point')
            ledger[pool]=f['ap'].copy()
        a,b={},{}
        for i,s in enumerate(O.stems):
            if i%32==0:check()
            per=[v[s] for _,v,_ in O.streams]
            witnesses=[per[O.ix[k]] for k in ('R6','R7')]
            def call(inputs,weights,tw):
                z,k=make_pool(fuse(inputs,WBF,weights),O.c4[s],O.best[s],tw,O.cfg['best_weight'])
                pred=np.clip(O.heads[O.fold[s]].predict(pool_features(z,*witnesses,k,'TransferExpanded')),.001,1.)
                return submit(nms([replace(x,confidence=float(np.sqrt(x.confidence*q)))
                                   for x,q in zip(z,pred)],BACKEND_NMS),0)
            x=tta[s]
            a[s]=call(per+[x],w+[2],total+2)
            b[s]=call(per[:slot]+[x]+per[slot+1:],w,total)
        arms[pool+'-add2']=a;arms[pool+'-C3']=b
    check();p=out/'sealed-arms.pkl';tmp=out/'sealed-arms.pending'
    with tmp.open('xb') as f:pickle.dump(arms,f,protocol=5);f.flush();os.fsync(f.fileno())
    os.link(tmp,p);R.fsync_dir(out);tmp.unlink()
    S,gt,ws,cnt,keys=O.evaluation()
    metrics={};contrast={}
    for i,(name,pred) in enumerate(arms.items()):
        check();z=S.assess_arm(pred,gt,O.stems,ws,cnt,keys,None,name)
        v=dict(ap=z['ap'][0].tolist(),per_class=np.asarray(z['per_class']).mean(1).tolist(),
               rows=int(z['lengths'].sum()))
        metrics[name]=v
        pool=name.split('-')[0]
        if pool in ledger:
            R.must(z['ap'].shape==ledger[pool].shape,'REF exact paired evaluator length mismatch')
            d=z['ap']-ledger[pool]
            contrast[name]=dict(ap_delta=d[0].tolist(),paired_scene_ci95=np.quantile(d[1:601],[.025,.975],axis=0).tolist(),
                                folds=d[601:606].tolist())
        R.publish(out/f'cell-{i:02d}.json',dict(arm=name,metric=v,contrast=contrast.get(name)))
        print(name,'mAP',v['ap'][0],flush=True)
    resources=check()
    R.publish(out/'metrics.json',dict(status='FORMAL_H600_H2X_E10_AND_MATURE_POOLS',images=600,steps=7000,
      ap_index={'mAP50-95':0,'AP50':1,'AP75':6,'AP90':9,'AP95':10},
      raw_e05_ap_fields=['mAP50-95',*[f'AP{x}' for x in range(50,100,5)],'E05_auxiliary_column'],
      references={q:x[0].tolist() for q,x in ledger.items()},
      metrics=metrics,contrast=contrast,bank_sha256=bank,arms_sha256=R.sha(p),no_ref_replay=True,
      runtime_s=time.monotonic()-started,resources=resources,gpu_s=0,test1000_read=False))

if __name__=='__main__':
    p,d=Path(sys.argv[1]),sys.argv[2]
    dest,check,started=enter(p,d)
    run(dest,check,started)
