"""One frozen-source relation experiment; candidates retain their exact source coordinates."""
from dataclasses import dataclass
import json,math,os,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from extract import ROOT,JOB,splits,sha,seal
sys.path.insert(0,str(ROOT))

NAMES='DER';SEED=20261217; EPOCHS=4; WIDTH=64; HEADS=4
THR=np.linspace(.5,.95,10)

def build_gt():
    doc,sub=splits();out={}
    for fold,frames in sub.items():
        stems={k:Path(v['file_name']).stem for k,v in frames.items()};d={s:[] for s in stems.values()}
        for r in doc[fold]['annotations']:
            if r['image_id'] not in stems:continue
            f=frames[r['image_id']]
            x,y,w,h=r['bbox'];W,H=f['width'],f['height']
            d[stems[r['image_id']]].append([r['category_id'],(x+w/2)/W,(y+h/2)/H,w/W,h/H])
        out[fold]=d
    return out

def corners(a):
    return torch.cat((a[...,:2]-a[...,2:]/2,a[...,:2]+a[...,2:]/2),dim=-1)

def iou(a,b):
    a,b=corners(a),corners(b)
    lt=torch.maximum(a[:,None,:2],b[None,:,:2]);rb=torch.minimum(a[:,None,2:],b[None,:,2:])
    inter=(rb-lt).clamp_min(0).prod(-1)
    return inter/((a[:,2:]-a[:,:2]).prod(-1)[:,None]+(b[:,2:]-b[:,:2]).prod(-1)[None,:]-inter).clamp_min(1e-12)

def matching(rows,truth):
    """Maximize integer ten-threshold utility; at most one positive per GT/candidate.
    Unassigned candidates and other-class candidates receive zero."""
    from scipy.optimize import linear_sum_assignment
    truth=rows.new_tensor(truth).reshape(-1,5)
    target=np.zeros(len(rows),np.float32)
    if not len(truth):return torch.from_numpy(target)
    same=rows[:,0,None]==truth[None,:,0]
    mat=iou(rows[:,1:5],truth[:,1:5]).numpy()
    q=(mat[...,None]>=THR).sum(-1)*same.numpy()
    good=(q>0)
    utility=q+good*(.0001*mat+.000001*rows[:,-1,None].numpy())
    # One private no-match column per GT; zero-credit real matches also carry zero loss target.
    cost=-np.concatenate((utility,np.zeros((len(rows),len(truth)))),axis=0)
    ir,ic=linear_sum_assignment(cost)
    for r,c in zip(ir,ic):
        if r<len(rows) and good[r,c]:target[r]=q[r,c]/10.
    assert np.count_nonzero(target)<=len(truth)
    return torch.from_numpy(target)

@dataclass
class Sample:
    rows: torch.Tensor
    parts: list
    target: torch.Tensor | None


def join(parts,truth=None):
    rows=torch.cat([p['rows'] for p in parts])
    assert 3<=len(rows)<=900
    for p in parts:
        assert p['rows'].shape[0]==p['native_feature'].shape[0]==p['native_logits'].shape[0]==len(p['query_id'])
        assert torch.isfinite(p['native_feature']).all() and torch.isfinite(p['native_logits']).all()
    tgt=None if truth is None else matching(rows,truth)
    return Sample(rows,parts,tgt)

class Relation(nn.Module):
    def __init__(self,dims):
        super().__init__()
        self.embedding=nn.Embedding(12,16)
        self.input=nn.ModuleList(nn.Sequential(nn.LayerNorm(f),nn.Linear(f,WIDTH)) for f in dims)
        self.meta=nn.Linear(16+12+5,WIDTH)
        self.qkv=nn.Linear(WIDTH,WIDTH*3)
        self.norm=nn.LayerNorm(WIDTH)
        self.relation_scale=nn.Parameter(torch.ones(HEADS))
        self.head=nn.Sequential(nn.LayerNorm(WIDTH),nn.Linear(WIDTH,WIDTH),nn.GELU(),nn.Linear(WIDTH,1))
    def forward(self,s,device):
        rows=s.rows.to(device=device,dtype=torch.float32)
        base=torch.cat([self.input[i](p['native_feature'].to(device=device,dtype=torch.float32)) for i,p in enumerate(s.parts)])
        responses=torch.cat([p['native_logits'][:,:12] for p in s.parts]).to(device=device,dtype=torch.float32).tanh()
        x=base+self.meta(torch.cat([responses,self.embedding(rows[:,0].long()),rows[:,1:]],-1))
        n=len(rows);q,k,v=self.qkv(self.norm(x)).reshape(n,3,HEADS,WIDTH//HEADS).permute(1,2,0,3)
        ov=iou(rows[:,1:5],rows[:,1:5]).log1p()
        # Geometry modulates messaging; output remains anchored to unmodified source boxes.
        a=torch.softmax((q@k.transpose(-2,-1))/(WIDTH//HEADS)**.5+ov[None]*self.relation_scale[:,None,None],-1)
        return self.head(x+(a@v).transpose(0,1).reshape(n,WIDTH)).squeeze(-1)

def loss_on(net,s,device):
    logits=net(s,device)
    target=s.target.to(device)
    prob=logits.detach().sigmoid()
    weights=torch.where(target>0,3.,prob.square()*.15+.02)
    return (F.binary_cross_entropy_with_logits(logits,target,reduction='none')*weights).sum()/weights.sum().clamp_min(1.)

def collect(split,truth=None,smoke=False):
    files=[JOB/(('smoke-' if smoke else 'features-')+s+split+'.pt') for s in NAMES]
    b=[torch.load(f,weights_only=True) for f in files]
    assert set(b[0])==set(b[1])==set(b[2])
    assert (smoke and len(b[0])==1) or (not smoke and set(b[0])==set(truth))
    return b


def smoke():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    truth=build_gt()['B']
    b=collect('B',truth,True);k=next(iter(b[0]))
    s=join([a[k] for a in b],truth[k]); assert s.target.max()>0
    torch.manual_seed(SEED)
    net=Relation([a['native_feature'].shape[1] for a in s.parts])
    opt=torch.optim.AdamW(net.parameters(),lr=3e-4)
    l=loss_on(net,s,'cpu');l.backward()
    assert torch.isfinite(l) and float(net.qkv.weight.grad.abs().sum())>0
    b0=net.qkv.weight.detach().clone();opt.step();assert not torch.equal(b0,net.qkv.weight)
    p=pick(s,net,'cpu')
    assert len(p)==100 and all(any(a[0]==r[0] and tuple(a[1:5])==r[1] for a in s.rows.tolist()) for r in p)
    print(json.dumps(dict(actual_native_candidates=len(s.rows),one_to_one_positives=int((s.target>0).sum()),
         hidden_dims=[a['native_feature'].shape[1] for a in s.parts],loss=float(l),native_top100_geometry_exact=True)),flush=True)

def pick(s,net,device):
    pred=net(s,device).sigmoid(); assert torch.isfinite(pred).all()
    ix=pred.argsort(descending=True,stable=True)[:100].cpu()
    return [(int(r[0]),tuple(r[1:5]),float(p)) for r,p in zip(s.rows[ix].tolist(),pred[ix.to(device)].tolist())]

def formal():
    import fcntl
    lock=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'; fd=int(os.environ['MMD_GPU_LOCK_FD'])
    assert os.path.samestat(os.fstat(fd),os.stat(lock));fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    deadline=float(os.environ['MMD_NRF_DEADLINE']);assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
    truth=build_gt();b=collect('B',truth['B']);t=time.monotonic()
    train={k:join([a[k] for a in b],truth['B'][k]) for k in b[0]}
    torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    g=np.random.default_rng(SEED)
    net=Relation([next(iter(a.values()))['native_feature'].shape[1] for a in b]).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=1e-4)
    for i in range(EPOCHS):
        for k in g.permutation(sorted(train)):
            if time.monotonic()+4>deadline or torch.cuda.max_memory_reserved()>4<<30:raise TimeoutError('NRF cumulative GPU budget')
            opt.zero_grad(set_to_none=True); loss=loss_on(net,train[k],'cuda')
            assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
        print('Epoch',i+1,float(loss),time.monotonic()-t,flush=True)
    seal(JOB/'relation-final.pth',{k:v.detach().cpu() for k,v in net.state_dict().items()})
    del train,b
    b=collect('H',truth['H'])
    out={}
    net.eval()
    with torch.inference_mode():
        for k in b[0]:
            if time.monotonic()+2>deadline:raise TimeoutError('holdout export deadline')
            s=join([a[k] for a in b]);out[k]=pick(s,net,'cuda')
    tmp=JOB/'nrf-predictions.json.tmp'
    tmp.write_text(json.dumps(out,allow_nan=False));tmp.rename(JOB/'nrf-predictions.json')

if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    {'smoke':smoke,'formal':formal}[sys.argv[1]]()
