"""CPU cold determinism using real H2 source method bodies and synthetic features only."""
import ast,hashlib,json,os,resource,sys,time
from pathlib import Path
from types import ModuleType
from typing import List
import torch
from torch import nn

ROOT=Path.home()/'projects/mmd/runs/research/astra-h2detr-prep-20261217a/v1/upstream/engine/h2detr'
PINS={
 'decoder.py':'c3227fb13ee4575396aac8c23dac9261a90105859eb1cfdc96bf3b99ffffaaa0',
 'utils.py':'5bac24d0e1f8b33364121a9ba6e972c717a7bd01517a5ef9b84961ebd315d242',
 'modeling.py':'674910808fbb7b818e264227de3b3130a998ad71aeed3c617f864d429cb685db'}

def fns(p):
    z=(ROOT/p).read_bytes();assert hashlib.sha256(z).hexdigest()==PINS[p];return ast.parse(z)
def exercise(G):
    assert os.getenv('CUDA_VISIBLE_DEVICES')=='' and len(os.sched_getaffinity(0))==1
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(46)
    c0,t0=time.process_time(),time.monotonic()
    d=fns('decoder.py');u=fns('utils.py');m=fns('modeling.py')
    utils=next(x for x in u.body if getattr(x,'name',None)=='get_activation')
    mlp=next(x for x in d.body if getattr(x,'name',None)=='MLP')
    h=next(x for x in d.body if getattr(x,'name',None)=='H2DETRTransformer')
    rect=[x for x in h.body if getattr(x,'name',None) in ('_get_encoder_input','_generate_anchors')]
    base=next(x for x in m.body if getattr(x,'name',None)=='_H2DETRBase')
    n={'torch':torch,'nn':nn,'List':List}
    exec(compile(ast.Module(body=[utils,mlp,base,*rect],type_ignores=[]),'<pinned-native-method-bodies>','exec'),n)
    class Head(nn.Module):
        _get_encoder_input=n['_get_encoder_input']
        _generate_anchors=n['_generate_anchors']
        num_levels=3;feat_strides=(8,16,32);eps=.01;num_classes=12
        def __init__(self):
            super().__init__()
            self.input_proj=nn.ModuleList([nn.Identity() for _ in range(3)])
            self.enc_score_head=nn.Linear(256,12)
            self.enc_bbox_head=n['MLP'](256,256,4,3,act='silu')
        def forward(self,x):
            a,shape=self._get_encoder_input(x);return self.enc_score_head(a)[:,:4,:]
    class BackboneFixture(nn.Module):
        counter=0
        def forward(self,x):
            self.counter+=1
            return [torch.full((1,256,n,n),x.float().mean().item()+j/47.) for j,n in enumerate((128,64,32))]
    model=G.freeze_parent(n['_H2DETRBase'](BackboneFixture(),nn.Identity(),Head()))
    img=torch.full((1,3,1024,1024),.25)
    nproj=[]
    sentinel=[q.register_forward_hook(lambda m,a,o:nproj.append(tuple(o.shape[-2:]))) for q in model.decoder.input_proj]
    try:v=G.capture(model,img,with_native=True)
    finally:
        for q in sentinel:q.remove()
    assert model.backbone.counter==1 and nproj==list(G.LEVELS) and not v.feature.requires_grad
    plain=G.capture(model,img,with_native=False)
    assert torch.equal(v.feature[:,v.valid],plain.feature[:,plain.valid])
    T,C=G.GapP3(model),G.GapP3(model)
    ref=[z.detach().clone() for z in model.parameters()]
    pre1,ids1=T.export(v,0)
    pre2,ids2=C.export(v,0)
    assert torch.equal(pre1,pre2) and torch.equal(ids1,ids2) and len(ids1.unique())==len(ids1)==300
    gx,gy=(32,23)
    fake=[128*gy+gx,128*gy+gx+1,128*(gy+1)+gx,128*(gy+1)+gx+1]
    a=T.sparse_loss(v,0,fake[:2],[3,3],[[.18,.17,.34,.28]]*2,fake[2:])
    b=C.sparse_loss(v,0,fake[:2],[3,3],[[.18,.17,.34,.28]]*2,fake[2:])
    assert torch.equal(a,b)
    a.backward(); b.backward()
    norms={i:float(t.grad.norm()) for i,t in T.named_parameters()}
    assert all(z>0 for z in norms.values()) and all(x.grad is None and torch.equal(x,old) for x,old in zip(model.parameters(),ref))
    assert all(torch.equal(x.grad,y.grad) for x,y in zip(T.parameters(),C.parameters()))
    fo,fi=T.export(v,0,horizontal_reflection=True)
    assert torch.equal(ids1,fi) and torch.allclose(1-pre1[:,1],fo[:,1],atol=1e-7,rtol=0)
    assert torch.allclose(pre1[:,2:],fo[:,2:],atol=2e-7,rtol=0)
    assert not torch.cuda.is_initialized()
    print(json.dumps(dict(outcome='P3_CLONED_NATIVE_MLP_SEAM_LOCAL_CPU_FIXTURE',true_source_sha=PINS,
      feature_scope='synthetic tensors; real H2 source method bodies, native strides/eps, exact 3-layer MLP; no weights/image/dataset',
      one_original_projection_per_level_when_exporting_both_heads=True,supplied_own_hook_captured_actual_native_pre_top300_projection=True,original_parameters_bitwise=True,training_role_equal_inputs_bitwise=True,
      no_shared_positive_ids=True,export_raw_top300_exact_identity=True,aux_grad_norm=norms,flip_identity=True,
      no_gpu_no_training_no_labels=True,total_cpu_s=time.process_time()-c0,wall_s=time.monotonic()-t0,
      peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),sort_keys=True))
