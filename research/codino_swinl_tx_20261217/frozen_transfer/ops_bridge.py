"""Bridge only the operators actually used by fixed Co-DINO Swin-L.

MMCV lite's untouched Python registries/config/data tooling are used. No binary
compiled for a different CUDA / Torch ABI is loaded. An unexpected MMCV op
fails at call time with its exact name.
"""
import importlib,importlib.util,sys,types,math
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import ops as tv
from collections import Counter

CALLS=Counter()
def deform(value,shapes,locations,weights,chunk=512):
    with torch.autocast(value.device.type,enabled=False):
        return _deform(value,shapes,locations,weights,chunk)

def _deform(value,shapes,locations,weights,chunk):
    CALLS['msda']+=1
    b,_,heads,d=value.shape
    _,queries,_,levels,points,_=locations.shape
    runs=[(int(h),int(w)) for h,w in shapes.tolist()]
    assert len(runs)==levels
    vv=[v.permute(0,2,3,1).reshape(b*heads,d,h,w).to(dtype=torch.float32,memory_format=torch.contiguous_format)
        for v,(h,w) in zip(value.split([h*w for h,w in runs],dim=1),runs)]
    def one(q,g,a,h,w):
        n=g.shape[1]
        g=(g.float()*2-1).permute(0,2,1,3,4).reshape(b*heads,n,points,2)
        z=F.grid_sample(q,g,align_corners=False,padding_mode='zeros',mode='bilinear')
        a=a.float().permute(0,2,1,3).reshape(b*heads,1,n,points)
        return (z*a).sum(dim=-1)
    pieces=[]
    for start in range(0,queries,chunk):
        stop=min(start+chunk,queries)
        total=None
        for i,((h,w),v) in enumerate(zip(runs,vv)):
            a=one(v,locations[:,start:stop,:,i],weights[:,start:stop,:,i],h,w)
            total=a if total is None else total+a
        pieces.append(total.reshape(b,heads*d,stop-start).transpose(1,2))
    return torch.cat(pieces,dim=1).contiguous().to(value.dtype)

class _MSDA:
    @staticmethod
    def apply(value,shapes,starts,locations,weights,step):
        return deform(value,shapes,locations,weights)

def roi(input,rois,output_size,spatial_scale=1.,sampling_ratio=0,pool_mode='avg',aligned=True):
    assert pool_mode=='avg','unsupported MMCV RoIAlign aggregation'
    CALLS['roi_align']+=1
    # FP32 sampling under autocast, gradient through input cast preserved.
    with torch.autocast(input.device.type,enabled=False):
        return tv.roi_align(input.float(),rois.float(),output_size,spatial_scale,sampling_ratio,aligned).to(input.dtype)

def roi_forward(self,input,rois):
    return roi(input,rois,self.output_size,self.spatial_scale,self.sampling_ratio,self.pool_mode,self.aligned)

def nms(boxes,scores,iou_threshold,offset):
    CALLS['nms']+=1
    q=boxes.float()
    if offset==1:
        q=q.clone();q[:,2:4]+=1.
    else:
        assert offset==0
    with torch.autocast(boxes.device.type,enabled=False):
        return tv.nms(q,scores.float(),iou_threshold)

def softnms(boxes,scores,dets,iou_threshold,sigma,min_score,method,offset):
    # Port of MMCV v2.1.0 ops/csrc/pytorch/cpu/nms.cpp softnms_cpu;
    # retain exactly its argmax/last-element removal and tie order.
    CALLS['softnms']+=1
    src=boxes.detach().float().cpu().numpy().copy()
    sc=scores.detach().float().cpu().numpy().copy()
    ids=np.arange(len(sc),dtype=np.int64)
    off=np.float32(offset)
    area=(src[:,2]-src[:,0]+off)*(src[:,3]-src[:,1]+off)
    output=np.zeros((len(sc),5),np.float32)
    n=len(sc);i=0
    while i<n:
        j=i+int(np.argmax(sc[i:n]))
        src[[i,j]]=src[[j,i]];sc[[i,j]]=sc[[j,i]]
        ids[[i,j]]=ids[[j,i]];area[[i,j]]=area[[j,i]]
        output[i,:4]=src[i];output[i,4]=sc[i]
        a=src[i];pos=i+1
        while pos<n:
            four=src[pos]
            w=max(np.float32(0),min(a[2],four[2])-max(a[0],four[0])+off)
            h=max(np.float32(0),min(a[3],four[3])-max(a[1],four[1])+off)
            ov=(w*h)/(area[i]+area[pos]-w*h)
            wt=np.float32(1)
            if method==0 and ov>=iou_threshold:wt=np.float32(0)
            elif method==1 and ov>=iou_threshold:wt=np.float32(1)-ov
            elif method==2:wt=np.exp(-(ov*ov)/np.float32(sigma))
            sc[pos]*=wt
            if sc[pos]<min_score:
                n-=1
                src[pos]=src[n];sc[pos]=sc[n];area[pos]=area[n];ids[pos]=ids[n]
            else:pos+=1
        i+=1
    dets.copy_(torch.from_numpy(output).to(dets))
    return torch.from_numpy(ids[:n].copy())

@torch.no_grad()
def _sigmoid_focal_into(input, target, weight, output, gamma, alpha, backward):
    # MMCV 2.1 CUDA kernel: one positive class, C denotes background.
    # Preserve the original Function's output buffer, reduction and upstream
    # grad_output handling. Optional weight is selected by the target row,
    # not by the column; native has no defined weighted background bin.
    assert input.ndim == 2 and target.shape == (input.shape[0],)
    assert target.dtype == torch.long and target.device == input.device
    assert output.shape == input.shape and output.dtype == input.dtype
    assert output.device == input.device
    with torch.autocast(input.device.type, enabled=False):
        x = input if input.dtype == torch.float64 else input.float()
        p = torch.sigmoid(x)
        q = 1 - p
        floor = torch.finfo(torch.float32).tiny  # CUDA uses FLT_MIN
        lp, lq = p.clamp_min(floor).log(), q.clamp_min(floor).log()
        match = target[:, None].eq(torch.arange(input.size(1), device=input.device)[None, :])
        if backward:
            a = -alpha * q.pow(gamma) * (q - gamma * p * lp)
            b = -(1 - alpha) * p.pow(gamma) * (gamma * q * lq - p)
        else:
            a = -alpha * q.pow(gamma) * lp
            b = -(1 - alpha) * p.pow(gamma) * lq
        out = torch.where(match, a, b)
        if weight.numel():
            assert weight.shape == (input.size(1),) and weight.device == input.device
            assert bool(((target >= 0) & (target < input.size(1))).all()), 'MMCV weighted target has no background bin'
            out.mul_(weight.index_select(0, target).to(x.dtype)[:, None])
        output.copy_(out)


def sigmoid_focal_loss_forward(input, target, weight, output, gamma, alpha):
    CALLS['sigmoid_focal_loss_forward'] += 1
    _sigmoid_focal_into(input, target, weight, output, gamma, alpha, False)


def sigmoid_focal_loss_backward(input, target, weight, grad_input, gamma, alpha):
    CALLS['sigmoid_focal_loss_backward'] += 1
    _sigmoid_focal_into(input, target, weight, grad_input, gamma, alpha, True)


def install():
    import mmcv
    from mmcv.utils import ext_loader
    if getattr(mmcv,'_mmd_codino_ops',False):return
    assert mmcv.__version__=='2.1.0',mmcv.__version__
    # With no .so, import-time registries may request many irrelevant
    # declarations. Only supported, tested operator calls resolve.
    class Ops(types.ModuleType):
        def __getattr__(self,k):
            if k.startswith('__'):raise AttributeError(k)
            def missing(*a,**kw):raise NotImplementedError('Unvalidated MMCV op in actual graph: '+k)
            return missing
    s=Ops('mmcv._ext')
    s.__spec__=importlib.util.spec_from_loader(s.__name__,loader=None)
    s.nms=nms;s.softnms=softnms
    s.sigmoid_focal_loss_forward=sigmoid_focal_loss_forward
    s.sigmoid_focal_loss_backward=sigmoid_focal_loss_backward
    sys.modules[s.__name__]=s
    import mmcv.ops as ops
    sub=importlib.import_module('mmcv.ops.multi_scale_deform_attn')
    sub.REFERENCE_CPU=sub.multi_scale_deformable_attn_pytorch
    sub.MultiScaleDeformableAttnFunction=_MSDA
    sub.multi_scale_deformable_attn_pytorch=deform
    ops.MultiScaleDeformableAttnFunction=_MSDA
    ops.multi_scale_deformable_attn_pytorch=deform
    rs=importlib.import_module('mmcv.ops.roi_align')
    rs.roi_align=roi;rs.RoIAlign.forward=roi_forward
    ops.roi_align=roi
    mmcv._mmd_codino_ops=True
