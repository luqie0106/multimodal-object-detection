"""Run in exact TX lite runtime, CUDA hidden; upstream numeric fixture + gradcheck."""
import json
import os
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
root=Path(__file__).resolve().parent
sys.path[:0]=[str(root/'py'),str(root/'mmdetection')]
torch.set_num_threads(1)
from ops_bridge import install,CALLS
install()
from mmcv.ops import sigmoid_focal_loss
from mmdet.models.losses.focal_loss import sigmoid_focal_loss as detector_focal

x=torch.tensor([[1.,0.],[0.,1.]],requires_grad=True)
y=torch.tensor([0,1])
z=sigmoid_focal_loss(x,y,2.,.25,None,'mean')
z.backward()
assert abs(z.item()-.13562961)<1e-7
assert torch.allclose(x.grad,torch.tensor([[-.00657264,.11185755],[.11185755,-.00657264]]),rtol=2e-6,atol=2e-8)
upstream=[z.item(),x.grad.tolist()]
dtypes={}
for dtype in (torch.float64,torch.float32,torch.float16,torch.bfloat16):
  x=torch.tensor([[-3.,.4,2.2],[.1,-.2,.5],[1.,-1.2,-.8]],dtype=dtype,requires_grad=True)
  y=torch.tensor([2,0,3])  # C is background, all negative
  w=torch.tensor([1.,2.,4.],dtype=dtype)
  for indices,weights in ((y,None),(y.clamp_max(2),w)):
    for reduce in ('none','sum','mean'):
      with torch.autocast('cpu',dtype=torch.bfloat16):
        z=sigmoid_focal_loss(x,indices,2.,.25,weights,reduce)
      assert z.dtype==x.dtype
      k=torch.linspace(.5,1.5,z.numel(),dtype=dtype).reshape(z.shape)
      grad=torch.autograd.grad(z,x,k)[0]
      assert grad.dtype==dtype
      ref=x.detach().double().requires_grad_()
      one=indices[:,None].eq(torch.arange(x.shape[1])[None,:]).double()
      p=ref.sigmoid()
      a=.25*one+.75*(1-one)
      f=a*((1-p)*one+p*(1-one)).square()*F.binary_cross_entropy_with_logits(ref,one,reduction='none')
      if weights is not None:f=f*weights[indices,None].double()
      if reduce=='sum':f=f.sum()
      if reduce=='mean':f=f.sum()/x.shape[0] # not N*C
      g=torch.autograd.grad(f,ref,k.double())[0]
      lim={torch.float64:2e-12,torch.float32:3e-7,torch.float16:.003,torch.bfloat16:.025}[dtype]
      assert torch.allclose(z.double(),f,atol=lim,rtol=lim)
      assert torch.allclose(grad.double(),g,atol=lim,rtol=lim)
  dtypes[str(dtype)]='forward/backward/reductions/dtype/background/target-row-weight'

x=torch.tensor([[-1000.,1000.],[1000.,-1000.]],requires_grad=True)
p=sigmoid_focal_loss(x,torch.tensor([0,1]),2.,.25,None,'none')
assert torch.isfinite(p).all()
assert torch.allclose(p.detach().sum(dim=1),torch.tensor([87.33654,87.33654]),atol=1e-4,rtol=0)
assert torch.allclose(torch.autograd.grad(p.sum(),x)[0],torch.tensor([[-.25,.75],[.75,-.25]]))

# Actual MMDet outer reduction/sample weighting: keep original N×C masked weight.
x=torch.tensor([[-.7,.4,.3],[1.,-1.2,-.8]],requires_grad=True)
idx=torch.tensor([2,3]); sw=torch.tensor([0.3,0.])
d=detector_focal(x,idx,weight=sw,gamma=2,alpha=.25,reduction='mean',avg_factor=2)
native=sigmoid_focal_loss(x,idx,2.,.25,None,'none')
assert torch.equal(d,(native*sw[:,None]).sum()/2)
assert torch.equal(torch.autograd.grad(d,x)[0][1],torch.zeros(3))
assert all(CALLS[k]>0 for k in ('sigmoid_focal_loss_forward','sigmoid_focal_loss_backward'))
assert not torch.cuda.is_initialized()
print(json.dumps(dict(upstream_cuda_fixture=upstream,dtypes=dtypes,background=3,
                     finite_extremes=True,actual_mmdet_wrapper=True,operators=dict(CALLS),cuda_initialized=False)))
