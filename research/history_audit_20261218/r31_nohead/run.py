"""One-shot R31-style no-head full S0 selection, on sealed mature H600 LB parent pools."""
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import resource
import sys
from time import monotonic

from mechanism import compose_both

ROOT=Path.home()/'projects/mmd'
WORK=Path(__file__).resolve().parent
OLD=ROOT/'runs/research/astra-codetr-l6-b10-append-dual-20261218a'
PINS={
    'complete.json':'ca2b9b4eaea77d653b91bde1a5738db7fd3e581ce027b601e1856cf8387cfa93',
    'e6_mature_replay.py':'9ed0ad9c748fbe45b0e377956a155a4a8913914fe9453b9f78528a74b800fbfd',
    'lb_frozen_mature_replay.py':'54b81d73de645f0df33031a968d84c45c1a5a696a1ec83bd1b6560ebbebb7ec9',
    'ledger/P2E2-LB.json.gz':'347d59a8ff459ea85279c3fbcf89ac8773d344006125120080ea180c64203b5b',
    'ledger/P2E2-LB.npz':'d558aa03a0879ddcbf5c97cc99f697fe0a93b3e657887bb292221efe410f1a1a',
    'ledger/P13E2-LB.json.gz':'f52e7eb6bec753ded463aac6bbc1779eb00c68fc16c48fe76c436fab5572e6d6',
    'ledger/P13E2-LB.npz':'6c6fa12f2eb35f1b12230a6015d6b8d5c34e0f43c278dbb52c16c3219c3693cf',
}
POOLS=('P2E2','P13E2')
CPU=720.
WALL=900.
DISK=int(.20*(1<<30))
MEM=3<<30
PREP_CPU=5.
PREP_WALL=5.


def seal(path,z):
    temp=path.with_suffix(path.suffix+'.tmp')
    with temp.open('x') as f:
        json.dump(z,f,indent=2,allow_nan=False,default=lambda a:a.tolist());f.write('\n')
        f.flush();os.fsync(f.fileno())
    assert not path.exists()
    temp.replace(path)


def run(out):
    start=monotonic()
    assert Path.cwd()==ROOT and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ.get('INVOCATION_ID')
    assert os.sched_getaffinity(0)=={6} and resource.getrlimit(resource.RLIMIT_CPU)[0]<=CPU-PREP_CPU
    cg=Path('/sys/fs/cgroup')/next(x[3:].lstrip('/') for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))
    def val(k):return int((cg/k).read_text())
    assert val('memory.max')==MEM and val('memory.swap.max')==0
    def cpu():return int(dict(x.split() for x in (cg/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6
    def disk():return sum(max(q.stat().st_size,q.stat().st_blocks*512) for q in WORK.rglob('*') if q.is_file())
    def bound(extra=0.):
        if (cpu()+PREP_CPU+extra>=CPU-2 or monotonic()-start+PREP_WALL+extra>=WALL-4 or
            disk()>=DISK or val('memory.swap.current')):
            raise TimeoutError('approved resource ceiling / swap safety')
    out.mkdir(mode=0o700)
    bound()
    sys.path.insert(0,str(OLD))
    import numpy as np
    from e05_competition_eval import valid_box,score_competition
    from threadpoolctl import threadpool_limits
    import e6_mature_replay as p
    import lb_frozen_mature_replay as law
    for f,h in PINS.items():
        if p.sha(OLD/f)!=h:raise ValueError('old full-pool provenance mismatch: '+f)
    assert p.sha(p.CORE)==p.CORE_SHA
    m=p.read(p.MANIFEST)
    assert {k:version(k) for k in m['environment']}==m['environment']
    assert p.sha(ROOT/m['inputs']['C3']['path'])==p.C3_SHA
    old=p.read(OLD/'complete.json')
    assert old['outcome']=='FINISHED_EXACT_ALL_ARMS' and old['core_sha256']==p.CORE_SHA and not old['test1000_read']
    core=p.mod(p.CORE,'r31_full_credit_scope')
    core.OUT=out
    bank_l,lid=p.bank(core);bank_b=law.swb(core)
    assert lid==old['L']['identity'] and sum(map(len,bank_b.values()))==old['B']['nms70_rows']
    assert len(core.labels)==25 and core.labels.count('C3')==1 and core.ww[core.labels.index('C3')]==4.
    assert len(core.stems)==600
    anchor={};pred={k:{} for k in POOLS}; stats={k:Counter() for k in POOLS}
    with threadpool_limits(limits=1):
        for k in POOLS:
            _,weight,prior_pin=p.ANCHORS[k];f=OLD/f'ledger/{k}-LB.json.gz'
            ca=old['pools'][k]
            assert ca['ref_sha256']==prior_pin==p.sha(core.DATA/'fixed_pool'/k/'predictions.json.gz')
            assert ca['arms']['LB']['prediction_sha256']==PINS[str(f.relative_to(OLD))]
            assert (ca['arms']['LB']['streams'],ca['arms']['LB']['weights_sum'])==(27,weight+4.)
            anchor[k]=core.take(p.read(f))
        # Core.switch mutates the physical R45 coefficients. Keep each pool's raw
        # front end in one pass per frame, without replaying or narrowing the output menu.
        for i,s in enumerate(core.stems,1):
            for k in POOLS:
                core.switch(k)
                with law.append(core,np,2) as back:
                    assert float(core.ww.sum())==p.ANCHORS[k][1]+4. and core.ww[-2:].tolist()==[2.,2.]
                    pp=[r[s] for _,r,_ in core.streams]+[bank_l[s],bank_b[s]]
                    ref,treated,act=compose_both(core,pp,s)
                if ref!=anchor[k][s]:
                    golden=anchor[k][s]
                    j=next((j for j,(a,b) in enumerate(zip(ref,golden)) if a!=b),min(len(ref),len(golden)))
                    raise ValueError(('true full LB REF differs',k,s,j,len(ref),len(golden)))
                assert len(treated)<=100 and all(map(valid_box,treated))
                stats[k].update(act)
                pred[k][s]=treated
            if i==16:at16=cpu()
            if i==32:
                elapsed=cpu();guess=elapsed+1.2*(elapsed-at16)/16*568+50+PREP_CPU
                seal(out/'admission.json',dict(prefix=32,refs_exact_each=32,labels_read=False,cpu_projection_s=guess,
                     sufficient=guess<CPU-2,actions={k:dict(v) for k,v in stats.items()}))
                if guess>=CPU-2:raise TimeoutError('both full S0 arms cannot fit approved budget')
            if i%16==0:bound(45.)
            if i%200==0:print('complete dual S0',i,flush=True)

        exports={k:p.save_preds(out,k+'-NOHEAD',pred[k]) for k in POOLS}
        seal(out/'sealed.json',dict(prediction_sha256=exports,stock_exact_images={k:600 for k in POOLS},
             prelabel=True,old_artifact_pins=PINS,actions={k:dict(v) for k,v in stats.items()}))
        bound(35.)
        s,gt,ws,cnt,keys=core.evaluation()
        result={}
        for k in POOLS:
            bound(5.)
            with np.load(OLD/f'ledger/{k}-LB.npz',allow_pickle=False) as frozen:
                assert frozen['stems'].tolist()==core.stems and frozen['winners'].shape==(4028,10)
                ref={x:frozen[x] for x in ('ap','winners','per_class','lengths')}
            assert np.array_equal(ref['ap'][0],np.asarray(old['pools'][k]['arms']['LB']['ap']))
            z=s.assess_arm(pred[k],gt,core.stems,ws,cnt,keys,None,k+'-NOHEAD')
            official=score_competition(gt,pred[k])
            assert abs(100*official['mAP50-95']-z['ap'][0,0])<1e-10
            result[k]=dict(base=core.stat(ref),nohead=core.stat(z),paired=core.delta(z,ref),actions=dict(stats[k]))
            print(k,'mAP Δ pp',float(result[k]['paired']['delta'][0]),flush=True)
        bound()
        seal(out/'complete.json',dict(outcome='SCORED',cohort='shared historical H600',source_weights_preserved=True,
             stage='S0 only, no SAM/Agree20/HS, no Test1000 or production',two_pools=result,
             core_sha256=p.CORE_SHA,scope='Same original precredit whole pool, drop only the credit transform before live NMS90 and Top100',
             output_prediction_sha256=exports,stock_exact_images_each=600,cpu_s=cpu()+PREP_CPU,
             wall_s=monotonic()-start+PREP_WALL,memory_peak=val('memory.peak'),swap=0,gpu=0))


if __name__=='__main__':
    dst=Path(sys.argv[1])
    try:run(dst)
    except BaseException as e:
        if dst.is_dir():
            seal(dst/'error.json',dict(outcome='ENGINEERING_OR_RESOURCE_STOP',message=repr(e)))
        raise
