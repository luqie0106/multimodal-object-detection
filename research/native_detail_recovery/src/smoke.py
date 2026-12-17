"""Low-priority synthetic only; no model, labels or CUDA."""
import os
assert os.environ['CUDA_VISIBLE_DEVICES']==''
import torch
torch.set_num_threads(1)
import detail as D
from torchvision.transforms import v2 as T
from PIL import Image
from torchvision.tv_tensors import BoundingBoxes
import quality as q
from engine.data.transforms._transforms import ConvertBoxes
im=Image.new('RGB',(1920,1080),color=(140,50,210))
win,ann=D.window(*im.size,[dict(id=3,bbox=[1650,910,42,35],category_id=4)])
assert win==[.375,.375,1.,1.] and len(ann)==1
x=D.raster(im,win)
assert x.shape==(2,3,1024,1024) and torch.equal(x[0],x[1])
for f in (False,True):
    tfm=T.RandomHorizontalFlip(p=float(f))
    tfm.register_forward_hook(D.tag_flip)
    ops=T.Compose([tfm,T.Resize((1024,1024)),T.SanitizeBoundingBoxes(min_size=1),ConvertBoxes(fmt='cxcywh',normalize=True)])
    y,labels=ops((im,{'boxes':BoundingBoxes([[1650.,910.,1692.,945.]],format='XYXY',canvas_size=(1080,1920)),'labels':torch.tensor([4])}))
    st,te,xy=D.grids(ann,win,f)
    assert bool(labels['nd_flip'])==f
    assert (xy-labels['boxes']).abs().max()<2e-6
    assert torch.allclose((te+1)*.625/2+torch.tensor([0 if f else .375,.375]),(st+1)/2)
    z=torch.ones(1,256,128,128,requires_grad=True)
    v=D.extract(z,st[None]);assert v.shape==(1,1,9,256)
    v.sum().backward();assert z.grad.abs().sum()>0
print('PASS synthetic H/L field, identity, native flip hook, RGB geometry, P3 gradients, CPU only')
