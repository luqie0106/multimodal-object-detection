"""Fixed local RGB and raw-depth affinities BEFORE independent proposals; CPU prototype."""
import hashlib, math, os, random, tempfile, time
from pathlib import Path
import cv2 as cv
import numpy as np
import torch
from torch import nn
from torchvision.models.detection.rpn import concat_box_prediction_layers

OFF=((-2,0),(2,0),(0,-2),(0,2),(-2,-2),(-2,2),(2,-2),(2,2))
STRIDE=8
def graph_tensors(rgb,raw,flip,hw,shape):
    """Pure sensor input; no labels, scores, proposals or scene ID. Equal support C/T/S."""
    oy,ox=hw;fh,fw=shape
    h,w=oy//STRIDE,ox//STRIDE
    if min(h,w)<8:raise ValueError('unexpected feature shape')
    y=np.mgrid[:fh,:fw]
    allowed=(y[0]<h)&(y[1]<w); sw=w//2;tail=(w%2==1)
    rr=np.zeros((fh,fw,3),np.float32)
    c=cv.cvtColor(cv.resize(np.asarray(rgb,np.float32), (w,h), interpolation=cv.INTER_AREA),cv.COLOR_RGB2LAB)
    rr[:h,:w]=c
    z=np.full((fh,fw),np.nan,np.float32)
    has=raw is not None and raw.ndim==2 and raw.dtype==np.uint16
    if has:
        if flip:raw=raw[:,::-1]
        ys=((np.arange(h)[:,None]+np.array([1/6,.5,5/6]))*STRIDE/oy*raw.shape[0]).astype(int).ravel()
        xs=((np.arange(w)[:,None]+np.array([1/6,.5,5/6]))*STRIDE/ox*raw.shape[1]).astype(int).ravel()
        q=raw[np.ix_(ys,xs)].reshape(h,3,w,3).transpose(0,2,1,3).reshape(h,w,9)
        n=(q!=0).sum(2);v=np.take_along_axis(np.sort(q,axis=2),(8-n//2)[...,None],2)[...,0]
        z[:h,:w]=np.where(n>=5,np.log(np.maximum(v,1)).astype(np.float32),np.nan)
    zs=np.full_like(z,np.nan)
    zs[:h,:2*sw]=np.roll(z[:h,:2*sw],sw,axis=1)
    valid=np.isfinite(z)&np.isfinite(zs)
    def shift(x,dy,dx):return np.roll(x,(-dy,-dx),axis=(0,1))
    vv=[]
    for dy,dx in OFF:
        yj,xj=y[0]+dy,y[1]+dx
        within=allowed&(yj>=0)&(yj<h)&(xj>=0)&(xj<2*sw)&(y[1]<2*sw)
        valid_pair=within&((y[1]//sw)==(xj//sw))&valid&shift(valid,dy,dx)
        co=np.linalg.norm(shift(rr,dy,dx)-rr,axis=-1)/24.
        # Same relative spatial cost for each arm; self-surrogate absent in all.
        base=co+.7*(math.hypot(dy,dx)/2.)
        real=base+np.abs(shift(z,dy,dx)-z)/.12
        null=base+np.abs(shift(zs,dy,dx)-zs)/.12
        vv.append(np.exp(-np.where(valid_pair,np.array([base,real,null]),np.inf)))
    return np.stack(vv,1).astype(np.float32)
class Adapter(nn.Module):
    """Order-invariant neighbor blending only; no auxiliary supervision."""
    def __init__(self):
        super().__init__()
        self.down=nn.Sequential(nn.Conv2d(256,32,1),nn.GroupNorm(4,32),nn.SiLU())
        self.up=nn.Conv2d(32,256,1,bias=False)
        nn.init.zeros_(self.up.weight)
    def forward(self,f,w):
        x=self.down(f.float());den=w.sum(1,keepdim=True)
        mean=sum(torch.roll(x,(-dy,-dx),dims=(-2,-1))*w[:,j:j+1] for j,(dy,dx) in enumerate(OFF))
        z=(mean/torch.clamp_min(den,1e-8)-x)*(den>0)
        return f+self.up(z).to(f.dtype)
def rpn_loss(rpn,b,f,gt):
    # This is exactly the TorchVision RPN training branch, before proposals/ROI.
    y,z=rpn.head(list(f.values()))
    anc=rpn.anchor_generator(b,list(f.values()))
    yy,zz=concat_box_prediction_layers(y,z)
    labels,bboxes=rpn.assign_targets_to_anchors(anc,gt)
    targets=rpn.box_coder.encode(bboxes,anc)
    obj,box=rpn.compute_loss(yy,zz,labels,targets)
    return obj,box,yy,zz
def read_raw(root,fn):
    p=root/'datasets/Train2000/depth'/Path(fn).name
    with p.open('rb') as fp:
        if fp.read(8)!=b'\x89PNG\r\n\x1a\n':return None
    q=cv.imread(str(p),-1)
    if q is None:raise ValueError('native depth read failed')
    return q
