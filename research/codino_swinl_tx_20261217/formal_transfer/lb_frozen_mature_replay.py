"""Four predetermined CPU H600 arms on the exact same mature IRX Real anchors."""
import contextlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

import e6_mature_replay as prior

ROOT=prior.ROOT
OUT=ROOT/'runs/research/astra-codetr-l6-b10-append-dual-20261218a'
B=ROOT/'runs/research/astra-codetr-swinb-last-stage-10e-dual-20261218a'
B_RECOVERY=ROOT/'runs/research/astra-codetr-swinb-b10-dual-recovery-20261218a'
UNIT='mmd-astra-codetr-l6-b10-append-dual-20261218a.service'
B_SHA='491ee7a1f0af96f96f8f1614319a32a28b3ad6b3adec666089ed0b7a9a59697a'
B_ENDPOINT='8d6cbb8eecae731b3bd973aaf48d8919d8bc5a0ecdfb3900bc982f9bbc251ebc'
B_CODE='a7a938a4d1bd63c459587edd9d9ac9d90d1deb05b05429594a9e21d40aaa86f8'
B_EXPORT='480b0f852d8f9eb35ac55bb6a4e27bfbf2db28f95d952bc518621a28fc498301'
B_FIT='c3aecdfa3622784bf5bd24a847d85c8f2c019ba77d8748e9100877288439e5a3'
ARMS=(('REF',()),('L',('L',)),('B',('B',)),('LB',('L','B')))


def swb(core):
    from e05_competition_eval import Box, valid_box
    exp,fit,lock=(B/'export-release.json',B/'fit-release.json',B/'code/locked_dual_pool.py')
    assert (prior.sha(exp),prior.sha(fit),prior.sha(lock))==(B_EXPORT,B_FIT,B_CODE)
    assert prior.read(exp)['outcome']==prior.read(fit)['outcome']=='PHASE_PASS'
    assert prior.read(exp)['raw300_sha256']==B_SHA and prior.read(fit)['endpoint_sha256']==B_ENDPOINT
    previous=prior.read(B_RECOVERY/'dual-pool-anchor.json')
    assert previous['outcome']=='POINTWISE_EXACT_BOTH_FROZEN_ANCHORS' and previous['raw300_sha256']==B_SHA
    x=B/'export/fusion-raw300.json'
    assert prior.sha(x)==B_SHA
    raw=prior.read(x)
    assert raw['endpoint']==B_ENDPOINT and set(raw['rows'])==set(core.stems)
    out={}
    for s in core.stems:
        source=raw['rows'][s]
        assert len(source)==300 and len({(r[6],r[0]) for r in source})==300
        assert all(r[6] in range(300) and r[0] in range(12) for r in source)
        rows=[Box(int(r[0]),tuple(r[1:5]),float(r[5])) for r in source]
        assert all(map(valid_box,rows)) and all(a.confidence>=b.confidence for a,b in zip(rows,rows[1:]))
        out[s]=core.nms(rows,.7)
    # Do not change the historical E10 NMS->WBF .001 order.
    return out


@contextlib.contextmanager
def append(core,np,n):
    initial=core.ww
    core.ww=np.concatenate((initial,np.full(n,2.))) if n else initial
    try:
        yield initial
    finally:
        core.ww=initial


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.sched_getaffinity(0)=={6}
    assert Path.cwd()==ROOT
    prior.UNIT=UNIT
    cg=prior.cgroup()
    assert (cg/'memory.swap.max').read_text().strip()=='0'
    assert int((cg/'memory.max').read_text())<=5<<30
    resource.setrlimit(resource.RLIMIT_CPU,(1192,1197))
    def sigcpu(*_):raise TimeoutError('CPU limit imminent')
    signal.signal(signal.SIGXCPU,sigcpu)
    t0=time.monotonic()
    gd=prior.mod(prior.GUARD,'ordinary_existing_host_guard')
    guard=gd.RuntimeGuard(lambda a: print(json.dumps(a),flush=True))
    def check(extra=0):
        guard.check()
        if prior.usage(cg)['cpu_s']+extra>=1180 or time.monotonic()-t0+extra>=1450:
            raise TimeoutError('Frozen replay cannot fit remaining CPU/wall')
    check()
    env=prior.read(prior.MANIFEST)['environment']
    assert {k:version(k) for k in env}==env and prior.sha(prior.CORE)==prior.CORE_SHA
    assert prior.sha(ROOT/prior.read(prior.MANIFEST)['inputs']['C3']['path'])==prior.C3_SHA
    core=prior.mod(prior.CORE,'same_locked_irx_real_mature')
    import numpy as np
    bank_l,lid=prior.bank(core)
    banks=dict(L=bank_l,B=swb(core))
    core.OUT=OUT/'ledger'
    core.OUT.mkdir(exist_ok=False)
    out=dict(outcome='FINISHED_EXACT_ALL_ARMS',pools={},scope='paired H600 IRX-real mature pre-SAM',
             L={'candidate_sha256':prior.PRED_SHA,'identity':lid},B={'candidate_sha256':B_SHA,
             'endpoint_sha256':B_ENDPOINT,'nms70_rows':sum(map(len,banks['B'].values()))},
             gpu=False,test1000_read=False,production=False,configuration=ARMS,core_sha256=prior.CORE_SHA)
    prior.publish(OUT/'started.json',out)
    recipes=prior.read(prior.PRECEDENT)
    for pool,(precedent,total,pin) in prior.ANCHORS.items():
        core.switch(pool); check()
        assert len(core.labels)==25 and core.labels.count('C3')==1
        assert core.ww[core.labels.index('C3')]==4. and core.ww.sum()==total
        assert prior.sha(core.DATA/'fixed_pool'/pool/'predictions.json.gz')==pin
        cfg=recipes[precedent]['job']
        assert cfg==core.scope[pool]['recipe'] and cfg['family']==[['ECDet',2.]] and not cfg['replace_c3']
        pp=out['pools'][pool]=dict(ref_sha256=pin,arms={})
        scored={}
        for name,extra in ARMS:
            rows={}
            with append(core,np,len(extra)) as initial:
                assert core.ww.sum()==total+2*len(extra) and np.array_equal(core.ww[:25],initial)
                for j,s in enumerate(core.stems,1):
                    source=[b[s] for _,b,_ in core.streams]
                    row=core.compose(source+[banks[b][s] for b in extra],s,'REF')['REF']
                    if name=='REF' and row!=core.refs[pool][s]:
                        raise ValueError(f'{pool} original REF exact row mismatch on image {j}')
                    rows[s]=row
                    if j%24==0:check()
            scored[name]=core.evaluate(rows,pool+'-'+name)
            check()
            res=dict(**core.stat(scored[name]),weights_sum=total+2*len(extra),streams=25+len(extra))
            if name=='REF':
                assert abs(scored[name]['ap'][0,0]-core.scope[pool]['irx_pct']['mAP50-95'])<1e-8
                res['row_reproduced']=600
            else:
                res['paired']=core.delta(scored[name],scored['REF'])
                res['prediction_sha256']=prior.save_preds(core.OUT,pool+'-'+name,rows)
            pp['arms'][name]=res
            prior.publish(OUT/f'{pool}-{name}.json',res)
            print(pool,name,float(res['ap'][0]),'elapsed',round(time.monotonic()-t0,2),flush=True)
        ap={k:v['ap'][:,0] for k,v in scored.items()}
        d=ap['LB']-np.maximum(ap['L'],ap['B'])
        interaction=ap['LB']-ap['L']-ap['B']+ap['REF']
        def summary(a):
            return dict(point_pp=float(a[0]),scene_nominal95_pp=np.quantile(a[1:601],[.025,.975]),
                        fold_pp=a[601:606])
        pp.update(lb_minus_stronger_single=summary(d),interaction=summary(interaction),
                  strongest_single_at_point='L' if ap['L'][0]>=ap['B'][0] else 'B')
        prior.publish(OUT/f'{pool}-complete.json',pp)
    out.update(resources=prior.usage(cg),elapsed_s=time.monotonic()-t0)
    prior.publish(OUT/'complete.json',out)


if __name__=='__main__':
    try:
        main()
    except BaseException as e:
        prior.publish(OUT/'failed.json',dict(outcome='ENGINEERING_STOP_NOT_AP',error=repr(e),
                       resources=prior.usage(prior.cgroup())))
        raise
