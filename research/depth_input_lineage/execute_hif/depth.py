"""HIF-Depth frozen input/side path; no native detector changes."""
from pathlib import Path
import math, struct, hashlib
import numpy as np
from PIL import Image
import cv2
import torch
from torch import nn
from torch.nn import functional as F
from collections import Counter

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
TAU=.125

def frame_depth(visible,name,size):
    assert Path(name).name==name and visible.name=='visible'
    # Existing native reader indexes the same RGB basename. Check orientation,
    # not content, also for abstaining formats.
    with Image.open(visible/name) as im:
        if im.size!=size or im.getexif().get(274,1)!=1:
            raise ValueError(f'RGB size/orientation mismatch: {name}')
    path=visible.parent/'depth'/name
    with path.open('rb') as f: header=f.read(29)
    with Image.open(path) as im:
        if im.size!=size or im.getexif().get(274,1)!=1:
            raise ValueError(f'Depth size/orientation mismatch: {name}')
        fmt=im.format
    if fmt=='PNG':
        if len(header)!=29 or header[:16]!=b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR' or struct.unpack('>II',header[16:24])!=size:
            raise ValueError(f'PNG header mismatch: {name}')
        fmt=f'PNG/{header[24]}/{header[25]}'
    raw=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
    if raw is None or raw.shape[:2]!=size[::-1]: raise ValueError(f'Depth decode mismatch: {name}')
    if fmt!='PNG/16/0': return None,fmt,'abstain'
    if raw.dtype!=np.uint16 or raw.ndim!=2: raise ValueError(f'expected unmodified uint16 grayscale: {name}')
    return torch.from_numpy(raw.astype(np.int32,copy=True)),fmt,hashlib.sha256(np.packbits(raw>0).tobytes()).hexdigest()

def valid_resize(z,m,size):
    x=F.interpolate(torch.cat((z*m,m),1),size=size,mode='bilinear',align_corners=False,antialias=True)
    n,u=x[:,0:1],x[:,1:2]
    ok=u>=TAU
    return torch.where(ok,n/u.clamp_min(TAU),0.),torch.where(ok,u,0.)

def batch_planes(payload, device, arm):
    planes=[]
    info=[]
    for image_id,flipped,raw,fmt,mask_digest in payload:
        if raw is None:
            z=torch.zeros((1,1,1024,1024),device=device,dtype=torch.float32)
            m=torch.zeros_like(z)
        else:
            d=raw.to(device=device,dtype=torch.float32)[None,None]
            m=(d>0).float()
            log=d.clamp_min(1.).log()
            z=(log-(log*m).sum()/m.sum().clamp_min(1.))*m
            z,m=valid_resize(z,m,(1024,1024))
            if flipped: z,m=z.flip(-1),m.flip(-1)
        info.append((int(image_id),bool(flipped),fmt,mask_digest,float(m.mean()),float(z.abs().mean())))
        planes.append((z if arm=='T' else torch.zeros_like(z),m))
    return torch.cat([a for a,b in planes]),torch.cat([b for a,b in planes]),info

class MaskFlip(nn.Module):
    def __init__(self, op):
        super().__init__()
        self.op=op
    def forward(self,*items):
        inp=items[0] if len(items)==1 else items
        out=self.op(*items)
        if not isinstance(out,(list,tuple)) or len(out)!=len(inp) or not isinstance(out[1],dict):
            raise RuntimeError('native flip hook return contract')
        out[1]['_hif_flip']=out[0] is not inp[0]
        return out

def track(ds):
    ops=ds._transforms.transforms
    i,=[i for i,op in enumerate(ops) if type(op).__name__=='RandomHorizontalFlip']
    ops[i]=MaskFlip(ops[i])

class Collate:
    def __init__(self, native, ds, training):
        self.native=native
        self.visible=Path(ds.img_folder)
        self.frames=ds.coco.imgs
        self.training=training
    def __getattr__(self,k):
        if k=='native': raise AttributeError(k)
        return getattr(self.native,k)
    def set_epoch(self,e): self.native.set_epoch(e)
    def __call__(self,items):
        a=[]
        for _,t in items:
            i=int(t['image_id'].item())
            f=self.frames[i]
            sz=int(f['width']),int(f['height'])
            assert tuple(t['orig_size'].tolist())==sz
            flip=t.pop('_hif_flip') if self.training else False
            raw,fmt,mask_digest=frame_depth(self.visible,f['file_name'],sz)
            a.append((i,flip,raw,fmt,mask_digest))
        return (*self.native(items),a)

class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        # Conv constructors normally consume torch RNG. Preserve the parent's
        # sequence and use an independent fixed generator for actual weights.
        with torch.random.fork_rng(devices=[]):
            self.stages=nn.ModuleList(nn.Conv2d(a,b,3,2,1,bias=False)
                                      for a,b in ((2,8),(9,8),(9,16)))
            self.project=nn.Conv2d(16,256,1,bias=False)
        g=torch.Generator().manual_seed(20261216)
        for w in self.stages: nn.init.kaiming_uniform_(w.weight,a=math.sqrt(5),generator=g)
        nn.init.zeros_(self.project.weight)
        assert sum(p.numel() for p in self.parameters())==6184
    def forward(self,x,m):
        with torch.autocast('cuda',enabled=False),torch.backends.cudnn.flags(enabled=torch.backends.cudnn.enabled,benchmark=torch.backends.cudnn.benchmark,deterministic=torch.backends.cudnn.deterministic,allow_tf32=False):
            for layer in self.stages:
                u=F.avg_pool2d(m,3,2,1,count_include_pad=True)
                x=layer(torch.cat((m*x,m),1))
                ok=u>=TAU
                x=torch.where(ok,F.silu(x/u.clamp_min(TAU)),0.)
                m=torch.where(ok,u,0.)
            return self.project(x),m

def predict(net,adapter,img,d=None,targets=None):
    # Guarded upstream ECDet calls decoder(encoder(backbone(x)), targets).
    feats=list(net.backbone(img))
    assert [tuple(f.shape[1:]) for f in feats]==[(256,128,128),(256,64,64),(256,32,32)]
    if d is not None:
        dv,m=adapter(*d)
        f=feats[0]
        feats[0]=torch.where(m>0,f+dv.to(f.dtype),f)
    return net.decoder(net.encoder(feats),targets)

def synthetic():
    x=torch.full((1,1,8,8),2.)
    m=torch.ones_like(x)
    m[...,2:6,3:5]=0
    x[m==0]=99.
    z,w=valid_resize(x,m,(4,4))
    assert torch.allclose(z[w>0],torch.full_like(z[w>0],2.))
    mz=valid_resize(x,torch.zeros_like(m),(4,4))
    assert not any(t.any() for t in mz)
    zf,mf=valid_resize(x.flip(-1),m.flip(-1),(4,4))
    assert torch.allclose(z.flip(-1),zf,atol=1e-6,rtol=0) and torch.allclose(w.flip(-1),mf,atol=1e-6,rtol=0)
