"""Read-only exact 25-route REF/E10 parity probe: 16 predeclared images, no GT/AP."""
import gzip, hashlib, importlib.util, json, os, pickle, resource, struct, sys, time
from dataclasses import replace
from pathlib import Path

t0=time.monotonic()
root=Path.cwd().resolve()
R=root/'runs/research'
c=R/'mature-replay-20261217a/stage2-recovery/core.py'
h=R/'irx-real-k-pair-20261217a/source/contract.py'
overlay=R/'astra-fusion-round3-a-20261219a-r1-source/run_a.py'
old=R/'astra-h2x-e10-score-20261219a/out'
raw=R/'astra-h2x-step52-e10-20261219a/h600/native.json.gz'
idx=tuple(19+i*37 for i in range(16))
def pin(p,x):
    with p.open('rb') as f:
        a=hashlib.sha256()
        for b in iter(lambda:f.read(1024**2),b''):a.update(b)
    assert a.hexdigest()==x,('asset pin',p,a.hexdigest())
    return p
def read(p):return json.loads(p.read_bytes())
def current():
    m=resource.getrusage(resource.RUSAGE_SELF)
    mem=int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')))*1024
    assert mem>=8<<30 and m.ru_maxrss*1024<2<<30 and m.ru_utime+m.ru_stime<32 and time.monotonic()-t0<52,('actual guard',mem,m.ru_maxrss)
    assert 'torch' not in sys.modules,'model library loaded'
    return {'cpu_s':m.ru_utime+m.ru_stime,'wall_s':time.monotonic()-t0,'peak_bytes':m.ru_maxrss*1024,'available_bytes':mem}
def module(p,n):
    t=importlib.util.spec_from_file_location(n,p);a=importlib.util.module_from_spec(t)
    sys.modules[n]=a;t.loader.exec_module(a);return a
def run():
    assert sys.executable==str(Path.home()/'miniconda3/envs/fusion/bin/python') and os.getenv('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={5}
    fscale=read(root/'mmd_r38_r39_v16.json')
    denied={str((root/fscale['truth']['path']).resolve()),str((root/'runs/data/mmd-r11-coco/val.json').resolve())}
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            n=os.path.abspath(os.fsdecode(args[0]))
            assert n not in denied and 'test1000' not in n.lower(), 'ground truth/Test1000 path not permitted'
    sys.addaudithook(audit)
    abi=module(pin(overlay,'3cd89c4903d8913085bd51a3536c1acbd333911ea7490a941a48628e75740367'),'hqa_stable_overlay')
    versions=abi.select_overlay({'compat_sha256':'d4860bbe7093a4466913e947c7474572c2a64b682e3b66a94dfd26575ef237c5'})
    import numpy as np,numpy.core.multiarray as npma
    # Only the selected stem set changes. Verify original executable source SHA and original
    # coordinates/scoring unchanged. Core parses source banks once; instantiate only 16 rows/stems.
    h=module(pin(root/'runs/research/irx-real-k-pair-20261217a/source/contract.py','e33f3ee381cf05d7b45c383f74fba93fcc9f5de4f8652a9c0b9be291143a6bfc'),'contract')
    pin(c,'4299242d61acc47a0d83d70710de67942832648a2ad225b1435dc2a9035311d9')
    ts=c.read_text(); rule='chosen=set(allstem)'
    assert ts.count(rule)==1
    import types
    O=types.ModuleType('hqa_old_core16');O.__file__=str(c);O.selected_idxs=idx
    base_compile=compile(ts.replace(rule,'chosen={allstem[i] for i in selected_idxs}'),str(c),'exec')
    exec(base_compile,O.__dict__)
    assert len(O.stems)==16 and O.stems==[O.allstem[i] for i in idx]
    current()
    from e05_competition_eval import Box
    from postproc_eval import fuse,submit
    from r9_cpu.d2_rt_duplicates_lib import nms
    from research.r44_production.fusion import make_pool,pool_features
    # Native E10 score_pair.py CUTOFF is exactly .001, unlike postproc float32 PRIMARY.
    native_cutoff=.001
    m=read(pin(old/'metrics.json','77c4f27058b5922f0207a4bb007761ad1b1badb492969c7dae6a7864fceb9dfd'))
    assert m['bank_sha256']=='f9de9a8f45e710756ee25e82520d34d27f63a5696b930dea3644697763ef24f6' and m['steps']==7000 and m['images']==600 and m['arms_sha256']=='4ce5df6894b5ed2d0929cf096704dc5298ec50448e7b265c3e0f5b7e61046e69' and m['status']=='FORMAL_H600_H2X_E10_AND_MATURE_POOLS'
    allowed={('e05_competition_eval','Box'):Box,('numpy','dtype'):np.dtype,('numpy.core.multiarray','scalar'):npma.scalar,('numpy._core.multiarray','scalar'):npma.scalar}
    class Reader(pickle.Unpickler):
        def find_class(self,mo,n):
            if (mo,n) not in allowed:raise pickle.UnpicklingError(f'unrecognized pinned old scalar/Box type {mo}:{n}')
            return allowed[mo,n]
    with pin(old/'sealed-arms.pkl',m['arms_sha256']).open('rb') as f:
        A=Reader(f).load()
    E10={p:{s:A[p+'-C3'][s] for s in O.stems} for p in ('P2E2','P13E2')};del A
    with gzip.open(pin(raw,m['bank_sha256']),'rt') as f:
        bank=json.load(f)
    hm=root/'.e02-split/multimodal_val_30.txt'
    manifest=[Path(v.replace(chr(92),'/')).stem for v in pin(hm,'eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa').read_text().splitlines() if v.strip()]
    assert set(bank)==set(O.allstem)==set(manifest) and list(bank)==manifest and all(set(bank[s])=={'id','hflip'} for s in O.stems),'historical bank/manifest identity' 
    e=O.E.unpack({s:[b for v in ('id','hflip') for b in bank[s][v]] for s in O.stems});del bank
    e={s:nms([q for q in c if q.confidence>=native_cutoff],.70) for s,c in e.items()}
    current()
    def bind(v):return [struct.pack('!B5d',int(b.category),*b.xywh,b.confidence) for b in v]
    labels=[n for n,_,_ in O.streams]
    assert len(labels)==len(set(labels))==25 and labels.count('C3')==1
    ix=labels.index('C3');counts={};mismatch={}
    for p,want in [('P2E2',38.5),('P13E2',42.5)]:
        O.switch(p);w=O.ww.tolist()
        assert w[ix]==4 and sum(w)==want
        counts[p]={'REF':0,'E10':0}
        for i,s in enumerate(O.stems):
            if i%4==0:current()
            pp=[v[s] for _,v,_ in O.streams];wit=[pp[O.ix[k]] for k in ('R6','R7')]
            def run(v):
                pool,k=make_pool(fuse(v,.75,w),O.c4[s],O.best[s],want,O.cfg['best_weight'])
                q=np.clip(O.heads[O.fold[s]].predict(pool_features(pool,*wit,k,'TransferExpanded')),.001,1.)
                return submit(nms([replace(a,confidence=float(np.sqrt(a.confidence*b))) for a,b in zip(pool,q)],.90),0)
            for arm,nn,ref in [('REF',pp,O.refs[p][s]),('E10',pp[:ix]+[e[s]]+pp[ix+1:],E10[p][s])]:
                got=bind(run(nn));expected=bind(ref)
                if got==expected:counts[p][arm]+=1
                elif f'{p}:{arm}' not in mismatch:
                    j=next((j for j,(a,b) in enumerate(zip(got,expected)) if a!=b),min(len(got),len(expected)))
                    mismatch[p+':'+arm]={'sentinel_index':idx[i],'first_row':j+1,'counts':[len(got),len(expected)],
                       'field_positions':[k for k,(a,b) in enumerate(zip(struct.unpack('!B5d',got[j]),struct.unpack('!B5d',expected[j]))) if a!=b] if j<min(len(got),len(expected)) else [],
                       'same_rows_in_order':sum(a==b for a,b in zip(got,expected))}
    print(json.dumps(dict(outcome='PASS_HQA_ARCHIVE25_TRACES' if not mismatch else 'INEXACT_HQA_ARCHIVE25_TRACES',exact=counts,first=mismatch,
                         indices=idx,python=sys.executable,package_versions={k:v['version'] for k,v in versions.items()},
                         no_label_no_ap_no_gpu=True,no_train=True,resources=current()),sort_keys=True))
if __name__=='__main__':run()
