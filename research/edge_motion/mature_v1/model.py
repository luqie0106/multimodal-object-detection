"""Thin adapter on the original guarded ECTransformer; it never changes native queries."""
from contextlib import contextmanager
import cv2
import numpy as np
import torch
from torch import nn
from PIL import Image
from density import maps
from transport import Transport

SIDE=1024

def clean_rgb(im):
    return np.asarray(im.resize((SIDE,SIDE), Image.Resampling.BILINEAR))

def tensor(rs, device):
    # Match native ConvertPILImage(scale=True, dtype=float32) and Normalize.
    a=torch.from_numpy(np.stack(rs)).permute(0,3,1,2).contiguous().to(device=device,dtype=torch.float32)/255.
    m=a.new_tensor([.485,.456,.406]).view(1,3,1,1)
    s=a.new_tensor([.229,.224,.225]).view(1,3,1,1)
    return (a-m)/s

def build_grid(rows,w,h):
    # Frozen post-NMS rows [class, cx, cy, w, h, confidence], normalized.
    if max(w,h)<=SIDE:
        return None
    g=np.array([(max(0.,(x-bw/2)*w),max(0.,(y-bh/2)*h),
                 min(w,(x+bw/2)*w),min(h,(y+bh/2)*h),p)
                for _,x,y,bw,bh,p in rows if p>=.10],dtype=float).reshape(-1,5)
    g=g[(g[:,2]>g[:,0]) & (g[:,3]>g[:,1])]
    return maps(g,w,h,'edge') if len(g) else None

def side_rgb(raw, axes):
    # Fixed reference chart is 1024² in both arms. Integrals retain original
    # physical edge units, so T/L share inverse positions, not pixel indices.
    coord=[]
    for f,n in zip(axes,raw.shape[1::-1]):
        m=len(f)-1
        z=(np.arange(SIDE)+.5)*(m/SIDE)
        u=np.interp(z,f,np.arange(m+1))
        coord.append((u*(n/m)-.5).astype(np.float32))
    return cv2.remap(raw,*np.meshgrid(*coord),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)

@contextmanager
def mode_dec(parent, train):
    outer, inner=parent.decoder, parent.decoder.decoder
    orig=outer.training,inner.training
    # Native ECTransformer DN / encoder auxiliary semantics and the inner
    # all-layer return. Frozen children retain eval (BN / dropout inactive).
    outer.training=inner.training=train
    try:yield
    finally:outer.training,inner.training=orig

def decode(outer,features,adapter,side,axes,idx,targets=None,witness=None):
    inner=outer.decoder
    fired=0
    def replace(module,args):
        nonlocal fired
        fired+=1
        spatial,q,refs,memory,shapes,*rest=args
        h,w=map(int,shapes[0])
        assert (h,w)==(128,128) and list(map(tuple,shapes))==[(128,128),(64,64),(32,32)]
        first=memory[:,:h*w]
        p3=first.reshape(first.shape[0],h,w,first.shape[-1]).permute(0,3,1,2)
        # View axes is per active image. Preserve inactive images exactly.
        new=adapter(p3[idx],side,axes).to(first.dtype)
        repl=first.index_copy(0,idx,new.flatten(2).transpose(1,2))
        merged=torch.cat((repl,memory[:,h*w:]),dim=1)
        if witness is not None:witness(q,refs,merged,memory)
        return (spatial,q,refs,merged,shapes,*rest)
    hook=inner.register_forward_pre_hook(replace) if idx is not None else None
    try:
        result=outer(features,targets)
        assert fired==int(hook is not None)
        return result
    finally:
        if hook is not None:hook.remove()

class Session:
    def __init__(self, parent,post,select,device):
        self.parent=parent.requires_grad_(False).eval()
        self.post=post.eval()
        self.select=select
        self.device=device

    def clean_pass(self, ims):
        rgb=[clean_rgb(im) for im in ims]
        with torch.no_grad():
            f=self.parent.forward_features(tensor(rgb,self.device))
        return f,rgb

    def clean_guides(self, f, ims):
        with torch.no_grad(), mode_dec(self.parent,False):
            z=self.parent.decoder(f)
        with torch.autocast(self.device,enabled=False):
            return self.select(z,ims)

    def second(self, ims,clean,axes,mode):
        good=[i for i,a in enumerate(axes) if a is not None]
        if not good:return None,None,None
        aa=[axes[i] for i in good]
        rgb=[side_rgb(np.asarray(ims[i]) if mode=='T' else clean[i],axes[i]) for i in good]
        with torch.no_grad():
            feat=self.parent.forward_features(tensor(rgb,self.device))
            # Exact projection used on the corresponding clean encoder level.
            extra=self.parent.decoder.input_proj[0](feat[0])
        return extra,aa,torch.tensor(good,dtype=torch.long,device=self.device)

    def run(self,ims,adapter,mode,targets=None,rows=None,witness=None,capture=None):
        f,clean=self.clean_pass(ims)
        if rows is None:rows=self.clean_guides(f,ims)
        if capture is not None:capture.extend(rows)
        axes=[build_grid(r,*im.size) for r,im in zip(rows,ims)]
        s,a,idx=self.second(ims,clean,axes,mode)
        with mode_dec(self.parent,targets is not None):
            return decode(self.parent.decoder,f,adapter,s,a,idx,targets,witness),len(ims) if idx is None else len(ims)-len(idx)
