"""CPU-only math fixture plus optional genuine pinned official terminal MLP weights."""
import argparse
import hashlib
import json
import torch
from torch import nn
from residual import EndpointArms, FrozenQueries

def oracle_branch():
    seq=nn.Sequential(nn.Linear(256,256),nn.ReLU(),nn.Linear(256,256),nn.ReLU(),nn.Linear(256,4))
    with torch.no_grad():
        seq[2].weight.zero_();seq[2].bias.fill_(-2.)
    return seq

def official_branch(path, expected):
    from pathlib import Path
    p=Path(path)
    h=hashlib.sha256()
    with p.open('rb') as f:
        for raw in iter(lambda:f.read(8*2**20),b''):h.update(raw)
    if h.hexdigest()!=expected:raise ValueError('wrong pinned official checkpoint')
    sd=torch.load(p,map_location='cpu',weights_only=True,mmap=True)
    sd=sd.get('state_dict',sd.get('model',sd))
    m=oracle_branch()
    pre='query_head.reg_branches.5.'
    m.load_state_dict({k[len(pre):]:v for k,v in sd.items() if k.startswith(pre)},strict=True)
    return m

def exercise(mlp):
    h=torch.randn(1,300,256)
    qlog=torch.randn(1,300,4)
    q=FrozenQueries(h,torch.randn(1,300,12),qlog,qlog.sigmoid())
    target=(q.box+torch.tensor([.04,-.03,.09,-.05])).clamp(0,1)
    arms=EndpointArms(mlp)
    out=arms(q)
    assert all(torch.equal(b,q.box) for b in out.values())
    L=sum((x-target).abs().mean() for x in out.values())
    L.backward()
    gr={k: float(p.grad.abs().max()) for k,p in arms.named_parameters() if p.grad is not None}
    act=int((arms.native_learner[:4](h)>0).any(-1).sum())
    if act==0:
        assert all(gr['native_learner.'+k]==0. for k in ['0.weight','0.bias','2.weight','2.bias','4.weight'])
        assert gr['native_learner.4.bias']>0
    assert gr['new.weight']>0 and gr['new.bias']>0
    opt=arms.optimizer();opt.step();updated=arms(q)
    assert all(not torch.equal(box,q.box) for box in updated.values())
    assert all(torch.equal(pa,pb) for pa,pb in zip(arms.native_init.parameters(),mlp.parameters()))
    return dict(second_relu_rows_active_of_300=act,all_initial_exact=True,grads_max=gr,both_updated=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--official')
    p.add_argument('--sha')
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(4619)
    print(json.dumps({'synthetic_dead_gate': exercise(oracle_branch()),
         'official_mlp_on_synthetic_hidden_only': exercise(official_branch(a.official,a.sha)) if a.official else None},
         sort_keys=True,allow_nan=False))
