"""Existing e6 candidate-only mature replay, distinct output, CPU only."""
import contextlib
import gzip
import hashlib
import importlib.util
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time

ROOT = Path('/home/luqie/projects/mmd')
E6 = ROOT/'runs/research/astra-codino-swinl-train1400-20261218a'
OUT = ROOT/'runs/research/astra-codino-l-e6-mature-20261218a'
CORE = ROOT/'runs/research/mature-replay-20261217a/joint/core.py'
CORE_SHA = '59890746152df9d25786f367b4cd44c51ad08b572ca02e684729448d17a5ebea'
MANIFEST = ROOT/'runs/ops/rpsb-final60-pool-20261208/attempt-06/results/manifest.json'
PRECEDENT = ROOT/'runs/ops/ecdet-closeout-fusion-20261210/results/summary.json'
GUARD = ROOT/'runs/ops/recovery-memory-v1-20261218a/admission.py'
PREDS = E6/'export/native.jsonl'
PRED_SHA = 'fc86d96b6903b4c12002ed015e428f8f7cac228bfd7678486efa94aff857ad77'
END_SHA = '6df1872d992d8e647f1d124ba408d2cdd7c09d65110f301afbbc673c39364482'
VAL_SHA = '0c57974a0a4e56f102a8da8deffcb10e99875bccddc73449291139133ade304d'
C3_SHA = '168e1c920eed4ef801ebb4ce8435debaf43f839ab4abf1fce173bd291466d9cc'
ANCHORS = {'P2E2':('V38-dual22-control-ECDet2',38.5,
          '144c048edc8a3fc6a792388f67d4cee9efaa34fa4108efcb5139acd34e402388'),
           'P13E2':('V38-dual44-control-ECDet2',42.5,
          '21a645b25f94d324d23c1e4cb213c709d511d945eae00b23e01967a927876db2')}
ADD_WEIGHT = 2.
UNIT = 'mmd-astra-codino-l-e6-mature-20261218a.service'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hash310(stream)


def hash310(stream):
    h=hashlib.sha256()
    for b in iter(lambda:stream.read(1<<20),b''):
        h.update(b)
    return h.hexdigest()


def mod(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def encode(x):
    if hasattr(x,'tolist'):
        return x.tolist()
    raise TypeError(type(x))


def publish(path,obj):
    tmp=path.with_name('.'+path.name+'.tmp')
    with tmp.open('x') as f:
        json.dump(obj,f,indent=2,allow_nan=False,default=encode); f.write('\n')
        f.flush(); os.fsync(f.fileno())
    os.link(tmp,path)
    tmp.unlink()


def cgroup():
    rel=next(s[3:] for s in Path('/proc/self/cgroup').read_text().splitlines() if s.startswith('0::'))
    assert rel.rsplit('/',1)[-1]==UNIT
    return Path('/sys/fs/cgroup')/rel.lstrip('/')


def usage(cg):
    cs=dict(s.split() for s in (cg/'cpu.stat').read_text().splitlines())
    return dict(cpu_s=int(cs['usage_usec'])/1e6,memory_peak_bytes=int((cg/'memory.peak').read_text()),
                swap_peak_bytes=int((cg/'memory.swap.peak').read_text()))


def bank(core):
    seal=read(E6/'export/export-result.json'); prior=read(E6/'complete.json')
    assert seal['status']=='EXPORT_COMPLETE_NOT_SCORED' and seal['images']==600
    assert prior['status']=='NATIVE_SCORED_MATURE_BLOCKED'
    assert prior['h600_annotation_sha256']==VAL_SHA
    assert prior['checkpoint_sha256']==seal['checkpoint_sha256']==END_SHA
    assert prior['predictions_sha256']==seal['pred_sha256']==sha(PREDS)==PRED_SHA
    manifest=read(E6/'h600-images-only.json')['images']
    im={x['id']:x for x in manifest}
    assert len(im)==len(manifest)==600
    seen=set(); native={}
    with PREDS.open() as f:
        for line in f:
            p=json.loads(line); q=im[p['image_id']]
            assert p['image_id'] not in seen and p['image']==q['file_name']
            seen.add(p['image_id'])
            stem=Path(p['image']).stem; assert stem not in native
            w,h=q['width'],q['height']; out=[]
            assert len(p['boxes'])==len(p['labels'])==len(p['scores'])<=300
            for (x1,y1,x2,y2),cat,s in zip(p['boxes'],p['labels'],p['scores']):
                assert type(cat) is int and 0<=cat<12 and 0<=s<=1
                assert all(math.isfinite(v) for v in (x1,y1,x2,y2))
                if s<.001:continue
                x1,y1,x2,y2=max(0,x1),max(0,y1),min(w,x2),min(h,y2)
                if x2>x1 and y2>y1:
                    out.append([cat,(x1+x2)/(2*w),(y1+y2)/(2*h),(x2-x1)/w,(y2-y1)/h,s])
            native[stem]=out
    assert set(native)==set(core.stems) and seen==set(im)
    candidate=core.take(native,thr=.7,minp=.001)
    return candidate,dict(history_status=prior['status'],history_sha256=sha(E6/'complete.json'),
                    sampler_scope='native BF16 post-SoftNMS bank; not raw Top300',
                    before_rows=sum(map(len,native.values())),after_rows=sum(map(len,candidate.values())))


@contextlib.contextmanager
def added(core,np):
    shared=core.ww
    core.ww=np.concatenate([shared,np.asarray([ADD_WEIGHT])])
    try:
        yield
    finally:
        core.ww=shared


def save_preds(out, name,pred):
    p=out/(name+'.json.gz')
    with gzip.open(p,'xt') as f:
        json.dump({s:[[b.category,*b.xywh,b.confidence] for b in v] for s,v in pred.items()},f,allow_nan=False)
    return sha(p)


def execute():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.sched_getaffinity(0)=={6}
    assert Path.cwd()==ROOT
    cg=cgroup()
    assert (cg/'memory.swap.max').read_text().strip()=='0'
    assert int((cg/'memory.max').read_text())<=5<<30
    resource.setrlimit(resource.RLIMIT_CPU,(1192,1197))
    def sigcpu(*_):
        raise TimeoutError('admitted CPU time ending')
    signal.signal(signal.SIGXCPU,sigcpu)
    t0=time.monotonic()
    guard_api=mod(GUARD,'mmd_old_host_guard')
    guard=guard_api.RuntimeGuard(lambda a:print(json.dumps(a),flush=True))
    def check():
        guard.check()
        if usage(cg)['cpu_s']>=1190 or time.monotonic()-t0>=1770:
            raise TimeoutError('CPU/wall hard envelope')
    check()
    env=read(MANIFEST)['environment']
    assert {k:version(k) for k in env}==env, 'canonical pinned replay environment differs'
    assert sha(CORE)==CORE_SHA and sha(ROOT/read(MANIFEST)['inputs']['C3']['path'])==C3_SHA
    with (OUT/'start.json').open('x') as f:
        json.dump(dict(unit=UNIT,canonical=sys.executable,environment=env,
                       pool_contract=ANCHORS,inference='existing epoch6 only',
                       no_gpu=True,added_weight=ADD_WEIGHT),f,indent=2)
    core=mod(CORE,'mmd_mature_frozen_core')
    import numpy as np
    cand, identity=bank(core)
    core.OUT=OUT/'ledger';core.OUT.mkdir(exist_ok=False)
    i,= [index for index,name in enumerate(core.labels) if name=='C3']
    precedents=read(PRECEDENT)
    terminal=dict(outcome='MATURE_COMPLETE',pools={},identity=identity,inputs=dict(candidate_sha256=PRED_SHA,
                       c3_candidate_sha256=C3_SHA,e6_endpoint_sha256=END_SHA),
                  numpy=version('numpy'),core_sha256=CORE_SHA,test1000=False,gpu=False)
    for name,(precedent,expected,pin) in ANCHORS.items():
        check();core.switch(name)
        assert len(core.labels)==25 and len(core.ww)==25 and core.ww.sum()==expected
        weights=core.ww.copy()
        original=core.DATA/'fixed_pool'/name/'predictions.json.gz'
        pp=terminal['pools'][name]=dict(status='PENDING_IDENTITY',reference_sha256=pin, arms={})
        old=precedents[precedent]['job']
        use_add = (old==core.scope[name]['recipe'] and old['kind']=='ecdet-add'
                   and not old['replace_c3'] and old['tau']==.001
                   and old['family']==[['ECDet',ADD_WEIGHT]])
        pp['add2_precedent']=dict(historical_recipe=precedent,matched=use_add,
                        added_weight=ADD_WEIGHT if use_add else None)
        if not use_add:
            pp['arms']['ADD2']=dict(status='BLOCKED_PRECEDENT_IDENTITY')
        refs={}
        try:
            if sha(original)!=pin:raise ValueError('frozen reference identity')
            for j,s in enumerate(core.stems,1):
                if j%20==0:check()
                streams=[banks[s] for _,banks,_ in core.streams]
                row=core.compose(streams,s,'REF')['REF']
                if row!=core.refs[name][s]:raise ValueError(f'REF row mismatch {j}/{len(core.stems)}')
                refs[s]=row
            ref=core.evaluate(refs,name+'-REF')
            # Validate the exact metric, not the similarity of the rounded table.
            if abs(ref['ap'][0,0]-core.scope[name]['irx_pct']['mAP50-95'])>=1e-8:
                raise ValueError('REF official AP mismatch')
        except (AssertionError,ValueError) as e:
            pp.update(status='BLOCKED_REFERENCE_IDENTITY',detail=str(e) or repr(e))
            terminal['outcome']='PARTIAL_OR_BLOCKED'
            publish(OUT/(name+'-receipt.json'),pp);continue
        pp.update(status='REF_EXACT_ALL_600',reference=core.stat(ref))
        print(name,'REF_EXACT',ref['ap'][0,0],flush=True)
        for arm in ('REPLACE_C3','ADD2') if use_add else ('REPLACE_C3',):
            check();preds={}
            with (added(core,np) if arm=='ADD2' else contextlib.nullcontext()):
                assert core.ww.sum()==expected+(ADD_WEIGHT if arm=='ADD2' else 0)
                assert np.array_equal(core.ww[:25],weights)
                for j,s in enumerate(core.stems,1):
                    if j%20==0:check()
                    streams=[b[s] for _,b,_ in core.streams]
                    if arm=='ADD2':
                        streams.append(cand[s])
                    else:
                        streams[i]=cand[s]
                    preds[s]=core.compose(streams,s,'REF')['REF']
            check()
            scored=core.evaluate(preds,name+'-'+arm)
            check()
            v=dict(status='SCORED',**core.stat(scored),paired=core.delta(scored,ref),
                   prediction_sha256=save_preds(core.OUT,name+'-'+arm,preds),
                   wbf_streams=len(core.labels)+(1 if arm=='ADD2' else 0),
                   wbf_total_weight=float(expected+(ADD_WEIGHT if arm=='ADD2' else 0)),
                   swin_l_weight=float(ADD_WEIGHT if arm=='ADD2' else weights[i]))
            pp['arms'][arm]=v
            publish(OUT/(name+'-'+arm+'-receipt.json'),v)
            print(name,arm,v['ap'][0],v['paired']['delta'][0],flush=True)
        if not use_add:terminal['outcome']='PARTIAL_OR_BLOCKED'
        publish(OUT/(name+'-receipt.json'),pp)
    terminal.update(resources=usage(cg),wall_s=time.monotonic()-t0)
    publish(OUT/'complete.json',terminal)


if __name__=='__main__':
    try:
        execute()
    except BaseException as e:
        publish(OUT/'failure.json',dict(outcome='ENGINEERING_STOP',error=repr(e),resources=usage(cgroup())))
        raise
