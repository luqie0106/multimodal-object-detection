"""One true Train1400 RGB sample through the loaded parent; no eval or GPU."""
import os,sys,random
import numpy as np
import torch
from torchvision.transforms.v2 import Resize, Normalize
from run import *
assert os.environ['CUDA_VISIBLE_DEVICES']==''
torch.set_num_threads(1)
verify_parent()
cfg,m,native=setup('cpu')
from model import mode_dec, tensor, clean_rgb, decode, build_grid, side_rgb
from transport import Transport
from engine.data.transforms._transforms import ConvertPILImage
tr,gt=ids_ann(ANN/'train.json')
assert len(tr)==1400
# No signal-driven sample selection: earliest original 1080p RGB in COCO ID order.
r=next(tr[i] for i in sorted(tr) if tr[i]['width']>=1920 and tr[i]['height']>=1080)
im=image(r)
reference=Normalize([.485,.456,.406],[.229,.224,.225])(ConvertPILImage()(Resize((1024,1024))(im)))
assert torch.equal(reference,tensor([clean_rgb(im)],'cpu')[0])
with torch.no_grad():
    f,clean=m.clean_pass([im]); rows=m.clean_guides(f,[im])
    tile=build_grid(rows[0],*im.size)
    assert tile is not None,'first known high-res image yielded no guides'
    vt=side_rgb(np.asarray(im),tile)
    vl=side_rgb(clean[0],tile)
    assert np.count_nonzero(vt!=vl)>0
    s,a,ii=m.second([im],clean,[tile],'T')
    p=Transport()
    markers=[]
    def record(module,args):
        markers.append(tuple(v.detach().clone() for v in args[1:4]))
    h=m.parent.decoder.decoder.register_forward_pre_hook(record)
    base=m.parent.decoder(f);h.remove()
    def verify(q,ref,after,before):
        assert q.shape==(1,300,256)
        assert torch.equal(q,markers[0][0]) and torch.equal(ref,markers[0][1])
        assert torch.equal(after,before) and torch.equal(before,markers[0][2])
    y=decode(m.parent.decoder,f,p,s,a,ii,witness=verify)
    assert torch.equal(base['pred_logits'],y['pred_logits']) and torch.equal(base['pred_boxes'],y['pred_boxes'])
    assert torch.count_nonzero(p.write.weight)==0
    no=decode(m.parent.decoder,f,p,None,None,None)
    assert torch.equal(no['pred_boxes'],base['pred_boxes'])
    print('zero initialization: bit-exact native 300 queries/refs/boxes/logits; same 1024 grid T!=L pixels',flush=True)
tv=[targets(torch,r,gt[r['id']],'cpu')]
with mode_dec(m.parent,True):
    z=decode(m.parent.decoder,f,p,s,a,ii,tv)
assert len(z['dn_outputs'])==4 and z['dn_pre_outputs']['pred_logits'].shape[1]>0
res=cfg.criterion(z,tv,epoch=0,step=0,global_step=0,epoch_step=STEPS)
loss=sum(res.values())
loss.backward()
assert p.write.weight.grad is not None and p.write.weight.grad.isfinite().all() and p.write.weight.grad.abs().sum()>0
assert all(v.grad is None for v in m.parent.parameters())
print('native FP32 DETR loss and DN backprop reached adapter',float(loss),
      float(p.write.weight.grad.norm()),'data',r['id'],im.size,flush=True)
assert not torch.cuda.is_initialized()
