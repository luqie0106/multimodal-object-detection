"""Only when the P13 scoring release and single-core host reservation are approved."""
import argparse, contextlib, json, os, pathlib, resource, signal, time
from importlib.metadata import version
from hashlib import sha256
R=pathlib.Path.home()/'projects/mmd'
CORE=R/'runs/research/mature-replay-20261217a/joint/core.py'
CORE_SHA='59890746152df9d25786f367b4cd44c51ad08b572ca02e684729448d17a5ebea'
SVC=R/'runs/research/r15-maturity-deim-import-recovery-20261218a'
E100=R/'runs/val/mmd-r15-jobs/job-20261129-003315/deimv2-large-1400/final/candidates.json.gz'
E100_SHA='944b0962044725637aa192afb91c9dd7b336f043d36a7e90c8a48f0a6ca2e547'
OLD_SLOT_SHA='f2470b0253c23c6d63f5bbc9f050ed83b372e5451529274824f51dd1cbf17c98'
REF_SHA='21a645b25f94d324d23c1e4cb213c709d511d945eae00b23e01967a927876db2'
MANIFEST=R/'runs/ops/rpsb-final60-pool-20261208/attempt-06/results/manifest.json'
ORIGINAL_SLOT='DEIM-Native-Final'
ARM_ORDER=(('REF',None,None),('replace',100,2.),('replace',25,2.),('replace',50,2.),
           ('append',100,2.),('append',25,2.),('append',50,2.))
def digest(p):
    h=sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def read(s):return json.loads(s.read_text())
def mod(path,n):
    import importlib.util
    p=importlib.util.spec_from_file_location(n,path)
    m=importlib.util.module_from_spec(p);p.loader.exec_module(m);return m
def atom(s,doc):
    partial=s.with_suffix('.part')
    with partial.open('x') as f:
        json.dump(doc,f,indent=2,allow_nan=False,default=lambda a:a.tolist())
        f.write('\n');f.flush();os.fsync(f.fileno())
    os.link(partial,s);partial.unlink()
def host(a, cfg):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={6} and pathlib.Path.cwd()==R
    assert cfg['action']=='single_p13_maturity_replay_no_production'
    assert cfg['source_sha256']==digest(pathlib.Path(__file__)) and cfg['input_terminal']==digest(SVC/'complete.json')
    assert str(cfg['owner_authorization']).startswith('Sentinel_')
    assert type(cfg['cpu_limit_s']) is int and cfg['cpu_limit_s']<=840
    assert type(cfg['wall_limit_s']) is int and cfg['wall_limit_s']<=1080
    group=next(v[3:] for v in pathlib.Path('/proc/self/cgroup').read_text().splitlines() if v.startswith('0::'))
    assert group==cfg['service_cgroup_path'] and group.endswith('.service')
    cg=pathlib.Path('/sys/fs/cgroup')/group.strip('/')
    assert int((cg/'memory.max').read_text())<=4<<30 and int((cg/'memory.swap.max').read_text())==0
    assert not a.out.exists()
    resource.setrlimit(resource.RLIMIT_CPU,(cfg['cpu_limit_s']-7,cfg['cpu_limit_s']-2))
    signal.signal(signal.SIGXCPU,lambda *_: (_ for _ in ()).throw(TimeoutError('CPU boundary')))
    return cg
def main(a):
    cfg=read(a.release);cg=host(a,cfg)
    guard=mod(R/'runs/ops/recovery-memory-v1-20261218a/admission.py','native_guard')
    t0=time.monotonic()
    def check():
        gs.check()
        cpu=int(dict(row.split() for row in (cg/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6
        if cpu>=cfg['cpu_limit_s']-5 or time.monotonic()-t0>=cfg['wall_limit_s']-6:raise TimeoutError('aggregate formal CPU/wall budget')
    a.out.mkdir()
    def log(row):
        with (a.out/'resource-log.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    gs=guard.RuntimeGuard(log);check()
    m=read(MANIFEST); assert {k:version(k) for k in m['environment']}==m['environment']
    assert digest(CORE)==CORE_SHA and m['inputs'][ORIGINAL_SLOT]['sha256']==OLD_SLOT_SHA
    assert m['inputs'][ORIGINAL_SLOT]['weight']==2 and digest(R/m['inputs'][ORIGINAL_SLOT]['path'])==OLD_SLOT_SHA
    done=read(SVC/'complete.json')
    assert done['status']=='SEALED_DEIM_TWO' and done['verified_gpu_release'] is True
    assert digest(E100)==E100_SHA
    c=mod(CORE,'unchanged_p13_mature_core')
    from r15_score import read_candidate_rows
    import numpy as np
    c.switch('P13E2');c.OUT=a.out/'score';c.OUT.mkdir()
    assert len(c.labels)==25 and np.sum(c.ww)==42.5 and (c.labels.count(ORIGINAL_SLOT)==1) and len(c.stems)==600
    slot=c.labels.index(ORIGINAL_SLOT); old_weights=c.ww
    assert c.ww[slot]==2.
    assert digest(c.DATA/'fixed_pool/P13E2/predictions.json.gz')==REF_SHA
    files={100:E100}; identities={100:E100_SHA}
    for ep in (25,50):
        sub=SVC/f'exports/deim-e{ep}';d=read(sub/'terminal.json');p=sub/'candidates.json.gz'
        assert d['epoch']==ep and d['family']=='deim' and d['status']=='SEALED_600' and d['counts']==600
        assert digest(p)==d['sha256'];files[ep]=p;identities[ep]=d['sha256']
    def bank(ep):
        r=read_candidate_rows(files[ep],c.stems)
        # This slot uses native classwise NMS70 BEFORE original WBF cutoff.
        return {s:c.nms(r[s],.7) for s in c.stems}
    done_s={};t_check=0
    for scheme,ep,weight in ARM_ORDER:
        key='REF' if ep is None else f'{scheme}-E{ep:03}'
        check(); new=bank(ep) if ep else None;result={}
        try:
            c.ww=np.r_[old_weights,[weight]] if scheme=='append' else old_weights
            assert np.array_equal(c.ww[:25],old_weights) and np.sum(c.ww)==42.5+(2 if scheme=='append' else 0)
            for j,s in enumerate(c.stems,1):
                if j%16==0:check()
                per=[b[s] for _,b,_ in c.streams]
                if scheme=='replace':per[slot]=new[s]
                elif scheme=='append':per.append(new[s])
                r=c.compose(per,s,'REF')['REF']
                if ep is None and r!=c.refs['P13E2'][s]:raise ValueError(f'official P13 REF differs at row {j}; stop')
                result[s]=r
        finally:
            c.ww=old_weights
        re=c.evaluate(result,'P13E2-'+key)
        if ep is None:
            assert abs(re['ap'][0,0]-c.scope['P13E2']['irx_pct']['mAP50-95'])<1e-8
        done_s[key]=re
        d=dict(key=key,**c.stat(re),endpoint_sha256=identities[ep] if ep else None,
                delta_mature_native_pool=c.delta(re,done_s['REF']))
        if ep in (25,50):d['matched_vs_same_recipe_E100']=c.delta(re,done_s[scheme+'-E100'])
        atom(a.out/(key+'.json'),d)
        print(key, float(re['ap'][0,0]), 'wall',round(time.monotonic()-t0,1),flush=True)
    atom(a.out/'complete.json',dict(outcome='P13E2_EXACT_SEVEN_ARMS_COMPLETE',ref_sha256=REF_SHA,
          original_R12_not_R15_slot=OLD_SLOT_SHA,release_sha256=digest(a.release),identity=identities,
          arms={k:float(v['ap'][0,0]) for k,v in done_s.items()},elapsed_s=time.monotonic()-t0,
          gpu=False,Test1000=False,production=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--release',type=pathlib.Path,required=True);p.add_argument('--out',type=pathlib.Path,required=True)
    main(p.parse_args())
