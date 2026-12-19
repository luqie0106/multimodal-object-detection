"""Actual CPU PyTorch save/read/restore; never represents CUDA or real E10."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import json
import os
import random
import subprocess
import time

import numpy as np
import torch
import b_night_checkpoint as C

def group(h):
    return torch.optim.AdamW([dict(params=[h.weight],lr=.0001,initial_lr=.0001,weight_decay=.05),
                              dict(params=[h.bias],lr=.0001,initial_lr=.0001,weight_decay=0.)])
def pair():
    q={k:torch.nn.Linear(2,2) for k in C.ARMS}
    return SimpleNamespace(heads=q,opts={k:group(q[k]) for k in C.ARMS})
def tick(x):
    z=torch.rand(1,2)+random.random()+float(np.random.rand())
    for k,h in x.heads.items():
        o=x.opts[k];o.zero_grad();h(z).square().mean().backward();o.step()
def rng_fake():
    n=np.random.get_state()
    return dict(torch_cpu=torch.get_rng_state(),torch_cuda=torch.zeros(8,dtype=torch.uint8),python=random.getstate(),
                numpy=(n[0],n[1].tolist(),n[2],n[3],n[4]))
def state(q):
    return {k:{n:v.detach().clone() for n,v in h.state_dict().items()} for k,h in q.heads.items()}
def run(out):
    torch.manual_seed(46);random.seed(46);np.random.seed(46)
    a=pair()
    for i in range(700):tick(a)
    with patch.object(C,'_rng',rng_fake):
        e1=C.seal(out,a,1,'a'*64,'b'*64,lambda:130.,{'R_positive':1400})
    x=out/'checkpoints/epoch-01.json'
    assert json.loads(x.read_bytes())['cursor']['updates']==700
    immutable=C.sha(x)
    for i in range(700):tick(a)
    expected=state(a)
    # Harsh stopped writer after actual temporary serialization: no accepted E2
    # and old latest remains exactly the last independently verified epoch.
    with patch.object(C,'_rng',rng_fake),patch.object(C.subprocess,'run',side_effect=subprocess.CalledProcessError(1,['cpu-independent-reader'])):
        try:C.seal(out,a,2,'a'*64,'c'*64,lambda:130.,{})
        except subprocess.CalledProcessError:pass
        else:raise RuntimeError('failed independent read was promoted')
    assert not (out/'checkpoints/epoch-02.json').exists() and C.sha(x)==immutable
    assert C.load(out/'checkpoints/latest-verified.json')['sha256']==e1['sha256']
    b=pair()
    old=C.restore(b,out,1,'a'*64,'b'*64,False)
    assert old['cursor']['updates']==700 and old['training_totals']['R_positive']==1400
    for _ in range(700):tick(b)
    assert all(torch.equal(vv,expected[k][n]) for k,v in state(b).items() for n,vv in v.items())
    with patch.object(C,'_rng',rng_fake):e2=C.seal(out,b,2,'a'*64,'c'*64,lambda:130.,{})
    assert e2['pid']!=e1['pid'] and C.load(out/'checkpoints/latest-verified.json')['cursor']['updates']==1400 and C.sha(x)==immutable
    try:C.seal(out,b,2,'a'*64,'c'*64,lambda:130.,{})
    except ValueError:pass
    else:raise RuntimeError('earlier valid checkpoint overwritten')
    print(json.dumps(dict(outcome='B_ROI_CHECKPOINT_PYTORCH_CPU_LIFECYCLE_PASS',e1=700,e2=1400,
        independent_new_process_twice=True,failed_read_preserves_e1=True,
        restored_training_bitwise_equal=True,collision_rejected=True,real_GPU_or_E10=False,
        torch_version=torch.__version__,illustrative_CUDA_rng_not_exercised=True)))
if __name__=='__main__':
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    torch.set_num_threads(1)
    with TemporaryDirectory() as d:run(Path(d))
