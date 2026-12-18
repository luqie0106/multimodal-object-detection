"""True CPU gradients and native-passthrough contract on synthetic data only."""
import json
import time
import torch
from setfusion import SetFuse, assisted, corners, detection_loss, neighborhood, decoded, feature_arm
from pathlib import Path

torch.set_num_threads(1)
torch.manual_seed(251218)
t=time.monotonic()
model=SetFuse()
box=torch.tensor([[
    [.31,.33,.21,.18], [.69,.70,.22,.16],
    [.34,.32,.18,.16], [.71,.68,.19,.18],
    [.30,.34,.22,.21], [.68,.71,.16,.15], [0,0,0,0],
]])
score=torch.tensor([[.89,.71,.81,.65,.77,.60,0.]])
category=torch.tensor([[2,7,2,7,2,7,0]])
source=torch.tensor([[0,0,1,1,2,2,0]])
f=torch.randn(1,7,256)
valid=torch.tensor([[True]*6+[False]])
seen=valid.clone()
gt=torch.tensor([[.322,.326,.197,.191],[.699,.695,.215,.17]])
labels=torch.tensor([2,7])
args=(box,score,category,source,f,valid,seen)
assert feature_arm(f,score,category,source,valid,seen,"REAL") is f
assert not feature_arm(f,score,category,source,valid,seen,"GEOM").any()
same_label=category.clone()
same_label[0,1]=same_label[0,0]  # only the first two rows share source/class/bin
p=feature_arm(f,score,same_label,source,valid,seen,"PERM")
assert torch.equal(p[0,:2],f[0,:2].flip(0)) and torch.equal(p[0,2:],f[0,2:])
out=model(*args)
y=detection_loss(out,[(gt,labels)])
assert y['matches']==2 and len(set(y['pairs'][0][0]))==len(set(y['pairs'][0][1]))==2
q0=out['cls'].detach().clone()
optim=torch.optim.AdamW(model.parameters(),lr=3e-4)
optim.zero_grad()
y["loss"].backward()
grad={n:float(p.grad.norm()) for n,p in model.named_parameters() if p.grad is not None}
needed=('projections.0.weight','projections.1.weight','projections.2.weight','q.weight',
        'kproj.weight','edge.0.weight','delta.weight','klass.weight','iou_head.weight')
assert all(grad[n]>0 for n in needed)
before={n:dict(model.named_parameters())[n].detach().clone() for n in needed}
optim.step()
p=dict(model.named_parameters())
assert all(not torch.equal(before[n],p[n]) for n in needed)
out1=model(*args)
out2=model(*args,relation=False)
assert out2["cross_mass"]==0 and 0<float(out1["cross_mass"])<1
assert not torch.equal(q0,out1["cls"]) and not torch.equal(out1["cls"],out2["cls"])
assert torch.equal(out1["box"], model(*args)["box"])
box1=out1["box"][valid]
lohi=corners(box1)
assert (lohi>=-1e-7).all() and (lohi<=1+1e-7).all() and (box1[:,2:]>0).all()
assert ((box1[:,None]!=box[valid][None,:]).any(-1)).all(-1).any()
native=torch.cat((category[valid][:,None],box[valid],score[valid][:,None]),-1)
assert torch.equal(native,assisted(native,decoded(out1,0),enabled=False))
assert torch.equal(native,assisted(native,native[:0],enabled=True))
dup=native[:1].clone()
dup[0,-1]=.999
assert torch.equal(native,assisted(native,dup,enabled=True))
assert len(assisted(native,decoded(out1,0)))<=100
assert torch.equal(native[:,1:5],box[valid])
empty=detection_loss(out1,[(gt[:0],labels[:0])])
assert empty['matches']==0 and torch.isfinite(empty['loss'])
# Single-source contact-free rows keep a self route and remain finite.
one=valid&(source==0)
solo=model(box,score,category,source,f,one,one)
assert solo["cross_mass"]==0 and torch.isfinite(solo["cls"]).all()
result=dict(mode="synthetic CPU only", params=sum(z.numel() for z in model.parameters()),
            matched=y['matches'],grads={n:grad[n] for n in needed},native_exact=True,
            real_generated_coordinates=True,cross_mass=float(out1["cross_mass"]),
            no_cross_logit_delta=float((out1["cls"]-out2["cls"]).abs().max()),
            first_loss=float(y['loss']),empty_target_loss=float(empty['loss']),
            seconds=time.monotonic()-t,torch=torch.__version__)
print(json.dumps(result,indent=2))
