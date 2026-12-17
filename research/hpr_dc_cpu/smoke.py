import os, json, math, copy, sys, time, resource
import torch, torchvision
import hpr_dc as h
from engine.core import YAMLConfig

torch.set_num_threads(1)
assert not torch.cuda.is_initialized()
base = sys.argv[1]
cfg = YAMLConfig(base+"/configs/deimv2/deimv2_dinov3_x_coco.yml",
                 num_classes=12, eval_spatial_size=None)
cfg.yaml_cfg["DINOv3STAs"]["weights_path"] = None  # No weights in synthetic CPU smoke.
torch.manual_seed(771)
cp=cfg.model.eval()
# Upstream LinearKMaskedBias uses NaN sentinel until a DINO weight loads.
# Fill only the synthetic fixture's missing checkpoint buffers (K has no bias).
for name, buf in cp.backbone.named_buffers():
    if name.endswith(".bias_mask"):
        assert buf.ndim==1 and buf.numel()%3==0 and buf.isnan().all()
        d=buf.numel()//3
        buf.fill_(1); buf[d:2*d].zero_()
with torch.no_grad():
    last_bbox=cp.decoder.dec_bbox_head[-1].layers[-1]
    assert torch.count_nonzero(last_bbox.weight)==0
    # Fresh DEIM initializes final FDR head weights to zero, unlike a trained C3.
    # Seed this synthetic head only, otherwise it cannot witness a query intervention.
    last_bbox.weight.normal_(std=.01)

print("parent",type(cp.backbone).__name__,type(cp.encoder).__name__,type(cp.decoder).__name__,
      cp.decoder.num_queries,len(cp.decoder.decoder.layers),cp.decoder.eval_idx,flush=True)
assert cp.decoder.num_queries==300 and cp.decoder.num_classes==12
for m in (cp.encoder,cp.decoder):
    assert m.eval_spatial_size is None
det=cp
j=det.decoder.eval_idx
plain=det.decoder.decoder.layers[j]
torch.manual_seed(77)
a=h.install(det,spatial=True)
a_initial={k:v.detach().clone() for k,v in h.patch_state(a).items()}
criterion=cfg.criterion.train()
g=torch.Generator().manual_seed(243)
rgb=torch.rand((2,3,128,128),generator=g)
targets=[
    {"labels":torch.tensor([1,4,9]), "boxes":torch.tensor([[.22,.34,.10,.15],[.60,.55,.30,.18],[.51,.80,.26,.24]])},
    {"labels":torch.tensor([7,11]), "boxes":torch.tensor([[.49,.27,.12,.14],[.73,.61,.16,.22]])},
]
sizes=torch.tensor([[173,151],[167,193]])
def eq(x,y):
    if isinstance(x,torch.Tensor): return torch.equal(x,y)
    if isinstance(x,dict): return x.keys()==y.keys() and all(eq(x[k],y[k]) for k in x)
    if isinstance(x,(tuple,list)): return len(x)==len(y) and all(eq(c,d) for c,d in zip(x,y))
    return x==y

t0=time.monotonic()
with torch.no_grad():
    det.decoder.decoder.layers[j]=plain
    ff=det.backbone(rgb); ee=det.encoder(ff)
    print("stage finite", [float(x.abs().max()) for x in ff], [float(x.abs().max()) for x in ee], flush=True)
    z=det.decoder(ee)
    print("z finite", {k: int(torch.isfinite(v).sum()) for k,v in z.items()}, flush=True)
    det.decoder.decoder.layers[j]=a
    other=det.eval()(rgb)
    print("zero eval max differences", {k: float((z[k]-other[k]).abs().max()) for k in z}, flush=True)
    assert eq(z,other)
det.decoder.decoder.layers[j]=plain
det.train().requires_grad_(False); det.backbone.eval(); det.encoder.eval()
torch.manual_seed(59)
with torch.no_grad():
    z=det(rgb,targets)
    criterion(z,targets,epoch=0)
det.decoder.decoder.layers[j]=a
for name,p in a.named_parameters():
    p.requires_grad_(not name.startswith("base."))
def gn(grad):
    assert grad is not None and torch.isfinite(grad).all()
    f=float(grad.detach().float().norm())
    assert f>0
    return f

reports=[]
for spatial in (True,False):
    model,branch=det,a
    branch.spatial=spatial
    assert all(torch.equal(v,a_initial[k]) for k,v in h.patch_state(a).items())
    h.train_mode(model,branch)
    branch.debug=True
    torch.manual_seed(59)
    yy,losses,aux=h.forward_loss(model,branch,criterion,rgb,targets)
    assert eq(z,yy), "native detector training outputs differ at zero init, including DN"
    assert aux['pred_boxes'].shape==(2,300,4) and aux['pred_logits'].shape==(2,300,12)
    assert len([k for k in losses if k.startswith('roi_')]) == 3
    assert all(torch.isfinite(v).all() for v in losses.values())
    main,al=[sum(v for k,v in losses.items() if k.startswith('roi_')==flag) for flag in (False,True)]
    injection=gn(torch.autograd.grad(main,branch.inject.weight,retain_graph=True)[0])
    (main+al).backward()
    gen=gn(branch.gen.weight.grad)
    rg=branch.debug_regions.grad
    reg=gn(rg)
    maps_grad=[gn(v.grad) if v.grad is not None else None for v in branch.debug_maps]
    assert any(f is not None and f>0 for f in maps_grad)
    cell_dev=(rg-rg.mean(dim=1,keepdim=True)).abs().max().item()
    assert (cell_dev>1e-8 if branch.spatial else cell_dev<1e-8), cell_dev
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
    reports.append(dict(spatial=branch.spatial,aux=float(al.detach()),gen_grad=gen,
                        native_inject_grad=injection,roi_grad=reg,roi_cell_nonuniform=cell_dev,roi_sampler_map_grad=maps_grad))
    model.zero_grad(set_to_none=True)
    branch.debug=False
    branch.debug_regions=None
    branch.debug_maps=None
    # Nonzero synthetic intervention to verify it reaches actual heads without a training update.
    with torch.no_grad(): branch.inject.weight.diagonal().fill_(.02)
    torch.manual_seed(59)
    with torch.no_grad():
        yy=model(rgb,targets)
        criterion(yy,targets,epoch=0)
    assert eq(z["dn_outputs"],yy["dn_outputs"]) and eq(z["dn_pre_outputs"],yy["dn_pre_outputs"])
    assert not torch.equal(z["pred_logits"],yy["pred_logits"])
    assert not torch.equal(z["pred_boxes"],yy["pred_boxes"])
    # Restore zero for native postprocessor equality under deploy.
    with torch.no_grad(): branch.inject.weight.zero_()
    
a.spatial=True
train_param_count=sum(p.numel() for p in det.parameters() if p.requires_grad)
assert train_param_count==sum(v.numel() for v in h.patch_state(a).values())
with torch.no_grad():
    sizes_nominal=[(128,128),(64,64),(32,32)]
    constant_maps=tuple(torch.full((1,8,32,H*W), float(i+1)) for i,(H,W) in enumerate(sizes_nominal))
    refs=torch.tensor([[[.50,.50,.05,.05],[.50,.50,.15,.15],[.50,.50,.40,.40]]])
    selected=a.read_region(refs,constant_maps,sizes_nominal)
    assert torch.equal(selected,torch.tensor([1.,2.,3.])[:,None,None].expand_as(selected))
post=copy.deepcopy(cfg.postprocessor)
det.decoder.decoder.layers[j]=plain
det,post=h.deploy(det,post)
with torch.no_grad():
    before=post(det(rgb),sizes)
    det.decoder.decoder.layers[j]=a
    a.eval()
    after=post(det(rgb),sizes)
    assert eq(before,after)
    a.inject.weight.diagonal().fill_(.02)
    altered=post(det(rgb),sizes)
    assert not eq(altered,after)
assert not torch.cuda.is_initialized()
rec=dict(torch=torch.__version__,torchvision=torchvision.__version__,native_deploy=True,classes=12,
         spatial=tuple(rgb.shape),queries=300,steps=0,arm_trainable_params=train_param_count,three_level_selection=True,
         dn_equal=True,zero_identity=True,actual_spatial_to_main=True,reports=reports,
         peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
         elapsed_s=time.monotonic()-t0)
print(json.dumps(rec,ensure_ascii=False,indent=2),flush=True)
