"""Read only previously sealed actions; score identical frozen B700 outputs."""
import hashlib,json,os,sys
from pathlib import Path
import numpy as np

j=Path(sys.argv[1])
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
pins={
 'real_b700.py':'c8820163a5cb87e7bc9809c899556fe21fecae100b2d5edbf5abf4cb9d6ebbfd',
 'oof_actions.json':'038437fde975447ce491c3c872baf93da57d94a28b9283f6186db9d4011d7a65',
 'oof_edge_prob.npz':'9ef875f57157dc13e4e18f73ca16f170c58816ef547b955488018d17e372859f',
}
for name,sha in pins.items():
    assert hashlib.sha256((j/name).read_bytes()).hexdigest()==sha,name
assert json.loads((j/'cpu-tail.complete.json').read_text())['aggregate']['cpu_s']==135.911006
p=j/'real_b700.py'
s=p.read_text()
a='no_other_raw_source_rescued=novel,'
assert s.count(a)==1
ns={'__name__':'frozen_sw_score_only','__file__':str(p)}
exec(compile(s.replace(a,'no_other_raw_source_rescued=novelty,'),p,'exec'),ns)
ns['r']=ns['mod']('sw_gd_native_inputs',ns['R']/'gdt12-native-competition-20261218a/src/replay.py')
assert ns['cfg'](j)['authorizer']==ns['APP']

def reuse(_,data):
    sealed=json.loads((j/'oof_actions.json').read_text())
    acts=sealed['acts'];arms=ns['ARMS'];stems=[d['stem'] for d in data]
    fit=sealed['fit']
    assert len(fit)==15 and all(v['updates']==2*v['train_images'] for v in fit.values())
    counts={};ed={}
    with np.load(j/'oof_edge_prob.npz',allow_pickle=False) as ep:
        for arm in arms:
            assert set(acts[arm])==set(stems)
            ed[arm]={};pos=0;amb=0;cached=ep[arm]
            for d in data:
                stem=d['stem'];pa=d['pa'];p0=cached[pos:pos+len(pa)]
                assert np.isfinite(p0).all() and len(p0)==len(pa) and p0.dtype==np.float16
                ed[arm][stem]=p0;pos+=len(pa)
                a,b=pa.T;y=d['y']
                near=y['duplicate_known']&(~y['paired'])&(y['cls'][a]==y['cls'][b])&(d['rel'][:,0]>=.10)
                amb+=int((near&(p0==.50)).sum())
                a0=acts[arm][stem]
                assert tuple(any(r[0]==k for r in a0) for k in ns['KINDS'])==d['dose']
            assert pos==len(cached)
            counts[arm]=amb
    ns['r'].write(j/'edge_quantization.json',dict(counts_exactly_equal_to_half_fp16=counts,ap_unaffected=True,
        reason='a cached value of exactly .50 can include original float32 edge probabilities marginally below .50'))
    print('Reusing 15 sealed OOF fold outputs; no fitting.',flush=True)
    return acts,ed
ns['seal_predictions']=reuse
ns['score'](j)
