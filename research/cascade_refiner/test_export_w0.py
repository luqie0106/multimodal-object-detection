"""Read-only B700 archive plus CPU tensors; no image IO, labels, model forward, or scoring."""
from pathlib import Path
import os
import sys
import numpy as np
import torch
import refiner as R
import run as C

assert os.environ['CUDA_VISIBLE_DEVICES']=='' and torch.get_num_threads()==1
root=Path(sys.argv[1])
_,_,p=C.roots(root)
assert C.sha(p)==C.WSHA
with np.load(p,allow_pickle=False) as z:
    base=C.inherited_w0(z)
    # Validate the original Box constructor accepts this XYWH, while XYXY strict rejects it.
    raw=z['boxes'].reshape(700,100,4)[2,31]
    assert C.valid_box(C.Box(int(z['cls'][231]),tuple(raw),float(z['confidence'][231])))
    row=base[2,31]
    image=base[2].copy()
    ix=np.array([31,30],dtype=int)
    b=torch.tensor(base[2,ix],dtype=torch.float32)
    assert not bool(R.legal(b).all())
    x=b.clone()
    x[1,0]+=float(.001)
    keep=torch.tensor([False,True])
    assert bool(R.legal(x[1:]).all())
    assert C.apply_selected(image,ix,b,x,keep)==1
    assert image[31].tobytes()==row.tobytes() and np.flatnonzero((image!=base[2]).any(1)).tolist()==[30]
    def reject(test):
        try:test()
        except AssertionError:return
        raise ValueError('negative regression unexpectedly passed')
    reject(lambda:C.apply_selected(image,ix,b,x,torch.tensor([True,True])))  # strict changed-box rule
    reject(lambda:C.apply_selected(image,ix,b,x,torch.tensor([False,False]))) # mutated rollback rejected
    reject(lambda:C.inherited_w0({'boxes':np.array(z['boxes'])*1.01})) # not generic tolerance
    # A legal alternative on the legacy seat must be written if the original gate selects it.
    # This fabricated box is only a unit test, not a fallback correction or production rule.
    x[0,2]=.999
    assert C.apply_selected(image,ix,b,x,torch.tensor([True,True]))==2
    assert image[31,2]==float(x[0,2]) and not np.array_equal(image[31],row)
job=root/'runs/research/cas-r-wbf-roi-20261218a'
fit=C.read(job/'result/fit.json'); preload=C.read(job/'result/train-admission.json')
a=job/'result/endpoints.pt'
assert C.sha(a)==fit['checkpoint_sha']=='e2b17efa986f201b8a5ec472d96be7f75ccffe953a3e2c246ca249e9be044273'
assert fit['updates']==700 and fit['positives']==[[5190,4574],[5190,4573]] and preload['passed'] and preload['step']==32
ck=torch.load(a,map_location='cpu',weights_only=True)
assert ck['parent']==C.CKSHA and ck['steps']==700
T,V=C.init('cpu');T.load_state_dict(ck['T'],strict=True);V.load_state_dict(ck['V'],strict=True)
assert all(torch.isfinite(p).all() for m in (T,V) for p in m.parameters())
print('PASS: real W0 row (2,31), one FP32 successor edge, exact rollback, approved alternative, invalid new/other input/unselected edits rejected; sealed two-arm endpoints strict-loaded, steps=700 each. GPU=0, no scoring.')
