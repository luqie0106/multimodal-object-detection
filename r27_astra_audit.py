"""Postrun artifact and output-contract audit; no training or effect selection."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
from pathlib import Path
import numpy as np
from e05_competition_eval import valid_box
from r24_data import read,save,sha,unpack

out=Path('runs/research/mmd-r27-astra'); meta=read(out/'metadata.json')
for path,digest in meta['public_hashes'].items(): assert sha(path)==digest,path
assert sha(out/'predictions/Identity.json.gz')=='4740185dd498b7d49db210f8f525d863cd9b6fdddc11183b4eb7ddeee1943e8e'
base=unpack(read(out/'predictions/Identity.json.gz')); cases={}
for name in ['A-G','A-N','A-S','B-G','B-N','B-S','B-score']:
    pred=unpack(read(out/f'predictions/{name}.json.gz'))
    assert list(pred)==list(base)
    for s in base:
        assert len(pred[s])==len(base[s])==100
        assert all(valid_box(b) for b in pred[s])
        if name.startswith('A'):
            assert [(b.category,b.confidence) for b in pred[s]]==[(b.category,b.confidence) for b in base[s]]
        else: assert [(b.category,b.xywh) for b in pred[s]]==[(b.category,b.xywh) for b in base[s]]
    cases[name]=dict(passed=True,sha256=sha(out/f'predictions/{name}.json.gz'))
qm=meta['query_metadata']; checks=[]
for f in range(5):
    p=np.load(out/f'shuffle/fold{f}.npz')['donor']
    assert all((a[5]==f)==(qm[j][5]==f) and a[2]==qm[j][2] and a[4]!=qm[j][4] for a,j in zip(qm,p))
    checks.append(dict(fold=f,queries=len(p),passed=True))
save(out/'audit.json',dict(public_hashes_unchanged=True,identity_sha_exact=True,case_contracts=cases,
                          shuffle_checks=checks,exit_code=0))
print('Artifact and output contracts passed')
