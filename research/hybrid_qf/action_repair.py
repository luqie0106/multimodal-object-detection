"""A proposed B-only repair: learn whether an executable set edit earns AP.
Do not use a learned binary gate to delete every unmatched anchor.
"""
import json, os, time
import torch
from torch import nn
from stage_a import build, cached, b_truth, fromrow
from residual import overlaps
from e05_competition_eval import score_competition

class Value(nn.Module):
    def __init__(self):
        super().__init__()
        self.p=nn.ModuleList(nn.Linear(256+12,40) for _ in range(3))
        self.meta=nn.Linear(6+3,40)
        self.head=nn.Sequential(nn.Linear(82,48),nn.GELU(),nn.Linear(48,1))
    def tokens(self,f):
        m=f.present.float()
        x=torch.stack([p(torch.cat((torch.nn.functional.layer_norm(f.feat[:,j].float(),(256,)),f.logits[:,j].float().tanh()),1))
                        for j,p in enumerate(self.p)],1)
        return (x*m[:,:,None]).sum(1)/m.sum(1,keepdim=True).clamp_min(1.)+self.meta(torch.cat((torch.tensor(f.rows,dtype=torch.float32),m),1))
    def forward(self,f,acts):
        x=self.tokens(f)
        v=[]
        for i,drop in acts:
            subject=x[-1]*0 if i<0 else x[i]
            removed=x[list(drop)].mean(0) if drop else x[-1]*0
            v.append(torch.cat((subject,removed,x.new_tensor([float(i<0),len(drop)]))))
        return self.head(torch.stack(v)).squeeze(1)

def candidates(f):
    x=torch.tensor(f.rows,dtype=torch.float64)
    iou=overlaps(x[f.anchor:,1:5],x[:f.anchor,1:5])
    conflict=(iou>.70)&(x[f.anchor:,0,None]==x[None,:f.anchor,0])
    # A single candidate can evict zero, one, or many conflicting anchors.
    # Deletion is an independent action, not a default output for unpaired boxes.
    return [(-1,(i,)) for i in range(f.anchor)]+[
        (f.anchor+j,tuple(torch.where(t)[0].tolist())) for j,t in enumerate(conflict)]

def emit(f,acts):
    # Execute ordered edits in the same deterministic contract used to create targets.
    removed=set();added=[]
    for i,drop in acts:
        if any(j in removed for j in drop):continue
        if i>=0:
            r=f.rows[i].copy()
            if added:
                a=torch.tensor([r[1:5]],dtype=torch.float64)
                b=torch.tensor([s[1:5] for s in added],dtype=torch.float64)
                if any(s[0]==r[0] and q>.70 for s,q in zip(added,overlaps(a,b)[0])):continue
            # Preserve calibrated anchor confidence for replacement; for addition
            # keep the native evidence, not action-value research scale.
            if drop:r[5]=max(f.rows[j][5] for j in drop)
            added.append(r)
        removed.update(drop)
    mids=[r for j,r in enumerate(f.rows[:f.anchor]) if j not in removed]+added
    return sorted(mids,key=lambda r:-r[5])[:100]

def value_labels(f,acts,gt):
    # Exact one-image ten-threshold AP delta with the actual emitter; not statistical
    # proxy for full-dataset AP. Train only on B, then validate model-blind H mAP.
    truth={'B': [fromrow(r+[1.]) for r in gt]}
    def quality(rows):
        return score_competition(truth,{'B':[fromrow(r) for r in rows]})['mAP50-95']
    q0=quality(f.rows[:f.anchor])
    return torch.tensor([12*(quality(emit(f,[act]))-q0) for act in acts])

@torch.no_grad()
def propose(model,f):
    acts=candidates(f)
    val=model(f,acts)
    assert torch.isfinite(val).all()
    ix=val.argsort(descending=True,stable=True)
    return emit(f,[acts[i] for i in ix.tolist() if val[i]>0])

def smoke():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    t=time.monotonic();cpu=time.process_time()
    b=cached('B');ids=sorted(b[0])[:8];k=ids[0]
    f=build([d[k] for d in b])
    gt=b_truth([k])[k]
    acts=candidates(f)
    # Deterministic B-only representative engineering panel, not an H research sweep.
    a0=acts[:f.anchor:5]+acts[f.anchor::20]
    targets=value_labels(f,a0,gt)
    model=Value();o=torch.optim.AdamW(model.parameters(),lr=3e-4)
    loss=torch.nn.functional.huber_loss(model(f,a0),targets)
    loss.backward();assert torch.isfinite(loss) and model.head[0].weight.grad.abs().sum()>0
    o.step()
    seen={(r[0],*r[1:5]) for r in f.rows}
    assert emit(f,[])==f.rows[:f.anchor]
    assert all((r[0],*r[1:5]) in seen for a in a0 for r in emit(f,[a]))
    assert len(propose(model,f))<=100
    bgt=b_truth(ids)
    seen_targets=[targets]
    for k in ids[1:]:
        f=build([d[k] for d in b])
        a=candidates(f);subset=a[:f.anchor:5]+a[f.anchor::20]
        seen_targets.append(value_labels(f,subset,bgt[k]))
    yy=torch.cat(seen_targets)
    print(json.dumps(dict(dev_images=len(ids),arms=len(yy),positive=int((yy>0).sum()),negative=int((yy<0).sum()),
        zero=int((yy==0).sum()),updates=1,geometry_exact=True,loss=float(loss),
        cpu_s=time.process_time()-cpu,wall_s=time.monotonic()-t)))

if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1);smoke()
