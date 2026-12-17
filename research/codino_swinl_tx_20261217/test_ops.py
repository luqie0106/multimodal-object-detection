import torch,os,sys
from pathlib import Path
P=Path(__file__).parent
sys.path[:0]=[str(P/'py'),str(P/'mmdetection')]
from ops_bridge import install,deform,roi,nms,softnms
install()
assert os.getenv('CUDA_VISIBLE_DEVICES')==''
torch.set_num_threads(1)
torch.manual_seed(46)
from mmcv.ops.multi_scale_deform_attn import REFERENCE_CPU
shape=torch.tensor([[3,4],[2,2],[1,2]],dtype=torch.long)
v=torch.randn(2,18,4,4,requires_grad=True)
l=(torch.rand(2,19,4,3,4,2)*1.6-.3).requires_grad_()
w=torch.rand(2,19,4,3,4,requires_grad=True)
a=deform(v,shape,l,w,chunk=8)
b=REFERENCE_CPU(v,shape,l,w)
reader=torch.randn_like(a)
av=torch.autograd.grad((a*reader).sum(),(v,l,w))
bv=torch.autograd.grad((b*reader).sum(),(v,l,w))
torch.testing.assert_close(a,b,atol=3e-6,rtol=2e-5)
for x,y in zip(av,bv):torch.testing.assert_close(x,y,atol=1e-5,rtol=2e-5)
print('MSDA CPU value max diff',float((a-b).abs().max()),'VJP max diffs',[float((x-y).abs().max()) for x,y in zip(av,bv)])
x=torch.arange(16,dtype=torch.float32).reshape(1,1,4,4).requires_grad_()
y=roi(x,torch.tensor([[0,1,1,3,3]],dtype=x.dtype),(2,2),1.,1,'avg',True)
torch.testing.assert_close(y,torch.tensor([[[[5,6],[9,10]]]],dtype=x.dtype))
y.sum().backward()
assert x.grad.sum()==4
boxes=torch.tensor([[0.,0.,10.,10.],[0.,0.,10.,10.],[12.,12.,22.,22.]])
scores=torch.tensor([.9,.8,.7])
assert nms(boxes,scores,.5,0).tolist()==[0,2]
q=torch.empty((3,5));i=softnms(boxes,scores,q,.5,.5,.001,1,0)
assert i.tolist()==[0,2]
tv1=torch.tensor([[.9,.7]])
torch.testing.assert_close(q[:2,4][None],tv1)
assert not torch.cuda.is_initialized()
print('ROIAlign planar value/feature gradient, TorchVision NMS and native-rule SoftNMS pass; no CUDA')
