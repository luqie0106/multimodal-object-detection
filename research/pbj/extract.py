"""One original-image frozen Lightly ConvNeXt stride-8 forward per B700 image."""
import hashlib
import importlib.metadata
import io
import os
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.nn.functional import pad
from prep import ROOT,JOB,WEIGHT,WEIGHT_SHA,NFEAT,STRIDE,check,sha,read,write
from contract import sides, overlap, paired

NREG=21

def rectangles(aa,bb,hw):
    h,w=hw
    out=[]
    for a,b in zip(aa,bb,strict=True):
        ab=overlap(a,b)
        out.append([ab,a,b,*[r for s in sides(a,8) for r in s],*[r for s in sides(b,8) for r in s]])
    z=np.asarray(out,dtype=np.float64).reshape(-1,NREG,4)
    z=z.clip(0,np.asarray([w,h,w,h]))
    return z


def pooled(feat, aa, bb, hw):
    """Integrate the piecewise-constant feature cells over clipped exact rectangles.
    Integral interpolation at fractional cell boundaries extends the prefix
    integral exactly inside a cell; never interpolate across image padding.
    """
    n=len(aa)
    if not n: return np.empty((0,NREG,feat.shape[0]+1),np.float32)
    rr=rectangles(aa,bb,hw)
    C,H,W=feat.shape
    z=torch.as_tensor(rr.reshape(-1,4)/STRIDE,device=feat.device,dtype=torch.float64)
    s=pad(feat.double().cumsum(-2).cumsum(-1),(1,0,1,0)).view(C,-1).T.contiguous()
    def integral(x,y):
        x,y=x.clamp(0,W),y.clamp(0,H)
        i,j=x.floor().long().clamp_max(W-1),y.floor().long().clamp_max(H-1)
        u,v=(x-i).unsqueeze(1),(y-j).unsqueeze(1)
        k=j*(W+1)+i
        return (1-v)*((1-u)*s[k]+u*s[k+1]) + v*((1-u)*s[k+W+1]+u*s[k+W+2])
    l,t,r,b=z.T
    numerical=(integral(r,b)-integral(l,b)-integral(r,t)+integral(l,t)).reshape(n,NREG,C)
    mass=np.maximum(0.,rr[:,:,2]-rr[:,:,0])*np.maximum(0.,rr[:,:,3]-rr[:,:,1])/(STRIDE**2)
    # Express A/B disagreement by subtracting common *integral*, not means.
    numerical[:,1:3]-=numerical[:,:1]
    mass[:,1:3]-=mass[:,:1]
    mass=np.maximum(mass,0.)
    m=torch.as_tensor(mass,device=feat.device,dtype=torch.float64).unsqueeze(-1)
    # Guard relative cancellation from mathematically empty intervals.
    z=torch.where(m>0,numerical/m.clamp_min(1e-16),0.)
    out=torch.cat((torch.log1p(m),z),dim=-1).float().cpu().numpy()
    check(np.isfinite(out).all(),'invalid area-weighted feature vector')
    return out


def synthetic():
    torch.set_num_threads(1)
    rng=np.random.default_rng(310)
    for h,w in ((67,99),(192,257)):
        s=STRIDE
        f=rng.uniform(-1,1,(5,(h+s-1)//s,(w+s-1)//s)).astype(np.float32)
        a=[(6.2,9.,32.1,48.),(12.,8.,float(w),float(h))]
        b=[(8.,9.1,34.1,48.),(16.,14.,float(w),float(h))]
        z=pooled(torch.from_numpy(f),a,b,(h,w))
        for i,(aa,bb) in enumerate(zip(a,b)):
            c,x,y=paired(f,aa,bb,(h,w),s)
            ref=np.r_[c,x[:len(c)],y[:len(c)],x[len(c):],y[len(c):]].reshape(NREG,-1)
            check(np.abs(ref-z[i]).max()<.001,'prefix area differs from frozen geometry contract')
        oo=pooled(torch.from_numpy(f),b,a,(h,w))
        check(np.array_equal(z,np.concatenate([oo[:,:1],oo[:,2:3],oo[:,1:2],oo[:,11:],oo[:,3:11]],axis=1)),
              'exact pooled order reversal')
    print('PASS: fast integral pooling matches direct fractional masks with exact exchange.',flush=True)


def model():
    check(importlib.metadata.version('lightly-train')=='0.18.0','LightlyTrain version drift')
    from lightly_train._task_models.task_model_helpers import load_model
    from lightly_train._task_models.ltdetr_object_detection.dinov3_convnext_wrapper import DINOv3ConvNextWrapper
    d=load_model(str(WEIGHT),device='cpu').eval().requires_grad_(False)
    check(isinstance(d.backbone,DINOv3ConvNextWrapper),'official checkpoint does not use frozen ConvNeXt')
    wrapper=d.backbone._model_wrapper
    check(wrapper.multiscale_feature_strides()==[4,8,16,32] and wrapper.multiscale_feature_dims()==[192,384,768,1536],
          'official frozen native stride or channel contract')
    # Use exactly the stage-1 tensor chosen by original Lightly backbone;
    # only compute the upstream stages that generate it. No trained detector neck.
    src=wrapper.get_model()
    check(src.patch_size in (None,8),'wrapper would resample stage-1; do not silently swap feature source')
    dev='cuda'
    m=dict(down=src.downsample_layers[:2].to(dev),stages=src.stages[:2].to(dev),norm=src.norms[1].to(dev))
    mean=torch.as_tensor(d.image_normalize['mean'],device=dev)[:,None,None]
    std=torch.as_tensor(d.image_normalize['std'],device=dev)[:,None,None]
    check(mean.numel()==std.numel()==3 and bool((std>0).all()) and not d.training,'eval RGB normalization')
    del d,src,wrapper
    return m,mean,std


def infer(nn, x):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for down,stage in zip(nn['down'],nn['stages'],strict=True):
            x=stage(down(x))
        h,w=x.shape[-2:]
        x=nn['norm'](x.flatten(-2).permute(0,2,1)).permute(0,2,1).reshape(NFEAT,h,w)
    return x


def read_rgb(name, hw, mean, std):
    path=ROOT/'datasets/Train2000/visible'/name
    data=path.read_bytes()
    with Image.open(io.BytesIO(data)) as img:
        h,w=hw
        check(img.size==(w,h),'changed B700 image dimensions')
        check(img.getexif().get(274,1)==1,'ambiguous frozen native orientation')
        arr=np.array(img.convert('RGB'))
    x=torch.from_numpy(arr).to('cuda').permute(2,0,1).float().div_(255.)
    x=(x-mean)/std
    x=pad(x,(0,(-w)%32,0,(-h)%32),value=0.)
    return x[None],hashlib.sha256(data).hexdigest()


def extract():
    envelope={key:int(os.environ[key]) for key in ('PBJ_GPU_CAP','PBJ_CUDA_CAP')}
    deadline=float(os.environ['PBJ_GPU_DEADLINE'])
    begin=deadline-envelope['PBJ_GPU_CAP']
    check(torch.cuda.is_available() and torch.cuda.device_count()==1,'single locked CUDA device')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    synthetic()
    wt=read(JOB/'weight-identity.json')
    s=WEIGHT.stat()
    check(wt['sha256']==WEIGHT_SHA and wt['size']==s.st_size==920562163 and wt['mtime_ns']==s.st_mtime_ns and wt['inode']==s.st_ino,
          'frozen COCO weights changed after CPU verification')
    ns,mean,std=model()
    rows=read(JOB/'extract-geometry.json')
    check(len(rows)==700 and len({r['stem'] for r in rows})==700,'complete original B700 geometry order')
    n=sum(len(r['ids']) for r in rows)
    check([i for r in rows for i in r['ids']]==list(range(n)),'global pair index continuity')
    raw=np.lib.format.open_memmap(JOB/'vision.npy',mode='w+',dtype='float16',shape=(n,NREG,NFEAT+1))
    count=0; identity=[]; times=[]
    with torch.inference_mode():
        for j,r in enumerate(rows,1):
            t=time.monotonic()
            w,h=r['wh']
            a=np.asarray(r['a'],dtype=np.float64).reshape(-1,4)*[w,h,w,h]
            b=np.asarray(r['b'],dtype=np.float64).reshape(-1,4)*[w,h,w,h]
            check(r['ids']==list(range(count,count+len(a))) and len(a)==len(b), 'per-image pair index continuity')
            x,hsh=read_rgb(r['filename'],(h,w),mean,std)
            feat=infer(ns,x)
            hh,ww=(h+7)//8,(w+7)//8
            check(tuple(feat.shape)==(NFEAT,x.shape[-2]//8,x.shape[-1]//8) and not feat.requires_grad,
                  'native stride8 geometry / frozen visual endpoint')
            v=pooled(feat[:,:hh,:ww],a,b,(h,w))
            if j<=32 and len(a):
                # Recompute compact stats for one actual pair against direct
                # original grid. Never decode or forward the image twice.
                c,aa,bb=paired(feat[:,:hh,:ww].float().float().cpu().numpy(),a[0],b[0],(h,w),STRIDE)
                exact=np.r_[c,aa[:len(c)],bb[:len(c)],aa[len(c):],bb[len(c):]].reshape(NREG,-1)
                d=np.abs(exact-v[0])
                # Tight absolute and relative tolerance on pooled arithmetic,
                # not a tolerance on candidate identity or coordinates.
                check(np.allclose(exact,v[0],atol=2e-3,rtol=2e-3),
                      f'original-rectangle fractional feature mismatch (max {d.max()})')
            raw[count:count+len(a)]=v.astype(np.float16)
            count+=len(a)
            identity.append(dict(stem=r['stem'],size=[h,w],image_sha=hsh))
            torch.cuda.synchronize()
            elapsed=time.monotonic()-t
            times.append(elapsed)
            reserve=torch.cuda.max_memory_reserved()
            check(reserve<=envelope['PBJ_CUDA_CAP'],'hard CUDA-reserved limit')
            if j==32 or j%100==0 or j==700:
                remain=700-j
                cost=(time.monotonic()-begin)+max(np.median(times[max(3,j-32):j]),.001)*1.2*remain+6
                rec=dict(images=j,pairs=count,stage='extract',held_s=time.monotonic()-begin,
                         projected_hold_s=float(cost),max_cuda_reserved_bytes=reserve)
                print(json_text(rec),flush=True)
                if j==32:write(JOB/'admission.json',rec)
                check(cost <= envelope['PBJ_GPU_CAP'],'extraction cannot complete under hard GPU cap')
            check(time.monotonic()+5 <= deadline,'GPU holding time exhausted')
    check(count==n,'no duplicate or missing pair exports')
    raw.flush(); del raw
    write(JOB/'vision.json',dict(images=700,pairs=count,stride=STRIDE,channels=NFEAT,
                weight_sha=WEIGHT_SHA,geometry_sha=sha(JOB/'extract-geometry.json'),
                image_identities=identity,sha256=sha(JOB/'vision.npy'),
                max_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),held_s=time.monotonic()-begin))


def json_text(v):
    import json
    return json.dumps(v,allow_nan=False)


if __name__=='__main__':
    synthetic() if sys.argv[1:]==['synthetic'] else extract()
