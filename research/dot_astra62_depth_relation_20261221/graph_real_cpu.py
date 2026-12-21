"""Run full real Mask E5 FPN→RPN with gradients, real ROI decode, no CPU mAP or CUDA."""
import os,sys,json,random,math,resource,time,hashlib
from pathlib import Path
assert os.getenv('CUDA_VISIBLE_DEVICES')==''
from depth_graph import *
from torchvision.ops import box_iou
T0=time.monotonic()
ROOT=Path.cwd();R=ROOT/'runs/research';CP=R/'dot-p0-mask-corner-e1-20261221a'
sys.path.insert(0,str(CP));sys.argv=['graph_real_cpu.py','cold'];import p0
m=p0.model()
ds=p0.d.trainset()
def identity(row):
    for k in ('path','image','image_path','file_name','rgb'):
        if k in row and isinstance(row[k],(str,Path)):return row[k]
    raise ValueError(tuple(row))
by=None
with torch.no_grad():
    # Fixed first admissible real loader batch; only train-depth availability
    # (not label, detector status or effect) may determine this smoke choice.
    for st in range(16):
        aa=p0.order[st*2:st*2+2]; names=[identity(ds[i]) for i in aa]
        dd=[read_raw(ROOT,n) for n in names]
        if any(x is not None and x.ndim==2 and x.dtype==np.uint16 for x in dd):
            by=(st,aa,names,dd);break
    assert by is not None
    st,aa,names,dd=by
    imgs,gt=p0.load_pair(ds,st);b,gb=m.base.transform(imgs,gt)
    fc=m.base.backbone(b.tensors)
    ns=list(fc)
    k=next(k for k in ns if fc[k].shape[-1]==b.tensors.shape[-1]//8 and fc[k].shape[-2]==b.tensors.shape[-2]//8)
    f=fc[k];assert f.shape[0]==2 and f.shape[1]==256
    shape=f.shape[2:]
    weights=np.stack([graph_tensors(img.permute(1,2,0).numpy(),raw,random.Random(47+i).random()<.5,dsz,shape)
                      for img,raw,i,dsz in zip(imgs,dd,aa,b.image_sizes,strict=True)])
    w=torch.from_numpy(weights.copy())
    assert torch.equal(w[:,0]>0,w[:,1]>0) and torch.equal(w[:,0]>0,w[:,2]>0) and int((w[:,1]>0).sum())>0
    assert not torch.equal(w[:,1],w[:,2])
    refs,_=m.base.rpn(b,fc)
    org=p0.readout(m,b,fc,refs,imgs)
    assert org==p0.ex.original(m,imgs)['vanilla']
losses={}
for j,arm in enumerate(('C','T','S')):
    torch.manual_seed(46);a=Adapter();o=torch.optim.AdamW(a.parameters(),lr=2e-4,weight_decay=.01)
    raw_logits=None;G=[];delta=[];states=[]
    for step in range(2):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(46000+step)
            o.zero_grad(set_to_none=True);f2=dict(fc);f2[k]=a(f,w[:,j]);d=f2[k]-f
            if step==0:assert torch.equal(f2[k],f)
            else:assert float(d.detach().abs().max())>0
            u,v,p,q=rpn_loss(m.base.rpn,b,f2,gb);loss=u+v
            assert torch.isfinite(loss)
            loss.backward();g=float(a.up.weight.grad.norm());assert g>0 and math.isfinite(g)
            o.step()
            G.append(g);delta.append(float(d.detach().abs().max()))
            states.append(dict(loss=float(loss.detach()),objectness=float(u.detach()),regression=float(v.detach())))
    with torch.no_grad():
        f2=dict(fc);f2[k]=a(f,w[:,j]);ps,_=m.base.rpn(b,f2)
        n=p0.readout(m,b,fc,ps,imgs)
        assert len(n)==2
        losses[arm]=dict(grad_norm=G,feature_delta=delta,steps=states,proposal_rows=[len(y) for y in ps],
           changed_proposal_geometry=[bool(not torch.equal(u,v)) for u,v in zip(refs,ps)],native_rows=[len(y) for y in n],
           changed_native_rows=[v!=u for v,u in zip(org,n)],out_weight_sha256=hashlib.sha256(a.up.weight.detach().numpy().tobytes()).hexdigest())
assert len({v['out_weight_sha256'] for v in losses.values()})==3
assert not torch.cuda.is_initialized()
z=dict(op='frozen Mask E5 backbone＋RPN→native head, depth relational P3 CPU',valid_shape=list(f.shape),
       train_batch=2,frozen_native_identity=True,arm_depth_edges=int((w[:,0]>0).sum()),
       graph_intervened_edges=int((w[:,1]!=w[:,2]).sum()),pos_lattice_offset=2,feature= k,
       arm_results=losses,formal_gpu=False,wall_s=time.monotonic()-T0,peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2)
(Path(__file__).parent/'formal-path-cpu.json').write_text(json.dumps(z,indent=1));print(json.dumps(z),flush=True)
