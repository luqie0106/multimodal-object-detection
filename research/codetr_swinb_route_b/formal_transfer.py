"""CPU-staged Train1400 transfer entry. No launcher, permit or queue is created."""
from collections import defaultdict
from pathlib import Path
import argparse
import fcntl
import json
import math
import os
import random
import re
import sys
import time
from statistics import median

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader

from route_b import (ANN_SHA,WEIGHT_SHA,TRAIN_PATHS,build,pin_precision,
                     seed_everywhere,sha)
from transfer_profiles import PROFILES,set_profile,optimizer,rate

ROOT=Path.home()/'projects/mmd'
TX143=ROOT/'runs/research/astra-codetr-swinb-frozen-20261218a'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
ANN=ROOT/'runs/data/mmd-r11-coco/train.json'
RGB=ROOT/'datasets/Train2000/visible'
KERNEL=ROOT/'runs/research/astra-codino-prep-20261217a/v5-fused-msda'
PREP_AUTH='Sentinel_bcdaffc3f99c81918487e4563cc89e9d'
ADMISSION_AUTH='Sentinel_f6f84dffc7088191a5074f0ba501a7d0'
HARD_RES=int(7.35*(1<<30))
EPOCHS=10
N=1400
COHORT='Train1400-RGB-official-list'
KERNEL_SHA=dict(
    cubin='ddeacd131db7b57e373e2766c27a033b3a1929ed27c84fae2ddb283e6b4508f7',
    shim='527013035daaca4c965daf705291d61c79826c061ebe525275aa80efa1368a40',
    manifest='c539ddb8480b6ee318d71b7c8a9a21e7997cd4dc10b6bd019bdbba95a05e7be0')


def write(p,d):
    t=p.with_suffix(p.suffix+'.part')
    with t.open('x') as f:
        json.dump(d,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(t,p)


def original_scope(a):
    """Hard deny direct use with the CPU-prep or the earlier admission authorization."""
    x=json.loads(a.permit.read_bytes())
    if sha(a.permit)!=a.permit_sha:
        raise ValueError("permit hash differs")
    u=x.get('owner_approval','')
    if not re.fullmatch(r'Sentinel_[0-9a-f]{32}',u) or u in {PREP_AUTH,ADMISSION_AUTH}:
        raise ValueError('a distinct future GPU authorization is mandatory')
    if x['schema']!='codetr-swinb-formal-transfer-v1' or x['profile'] not in PROFILES or x['mode']!=a.mode:
        raise ValueError('permit scope mismatch')
    if x['entry_sha256']!=sha(Path(__file__)) or x['profile_code_sha256']!=sha(Path(__file__).with_name('transfer_profiles.py')):
        raise ValueError('entry changed after authorizing')
    if a.out.resolve()!=Path(x['output']).resolve() or not a.out.resolve().is_relative_to(ROOT/'runs/research'):
        raise ValueError('unapproved output destination')
    if x['parent_sha256']!=WEIGHT_SHA or x['fit_annotation_sha256']!=ANN_SHA or x['input_area_side']!=1024 or x['accumulation']!=2:
        raise ValueError('parent or shape/clock mismatch')
    if x['allowed_reserved_bytes']>HARD_RES or x['allowed_reserved_bytes']<=0:
        raise ValueError('over hardware guard')
    if not os.environ.get('INVOCATION_ID') or os.environ.get('CUDA_VISIBLE_DEVICES')!='0':
        raise RuntimeError('not a dedicated future GPU systemd scope')
    f=int(os.environ['MMD_TRANSFER_DISPATCH_FD'])
    pid=int(os.environ['MMD_TRANSFER_DISPATCH_PID'])
    if not os.path.samefile(f'/proc/{pid}/fd/{f}',LOCK):
        raise ValueError('invalid official shared GPU lease')
    with LOCK.open('a+') as lk:
        try:fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:pass
        else:raise ValueError('exclusive GPU lock not held')
    if sha(TX143/'result/complete.json')!='cb9a82578b288d55b3073b4e0f266aaef728b56588be4506df22b82da3349846':
        raise ValueError('reuse the actual qualified #143 run, not its label')
    for k,p in (('cubin','msda-sm120.cubin'),('shim','fused_msda.py'),('manifest','native-build.json')):
        if sha(KERNEL/p)!=KERNEL_SHA[k]:raise ValueError('A/B kernel identity drift')
    dl=float(os.environ['MMD_TRANSFER_DEADLINE'])
    if not 0<dl-time.monotonic()<=x['gpu_lock_seconds']:
        raise ValueError('invalid one-time GPU runtime deadline')
    if a.mode=='probe' and (x['gpu_lock_seconds']>360 or x['updates']!=(2 if x['profile']=='full' else 10)):
        raise ValueError('one bounded fixed admission dose only')
    if a.mode=='fit':
        if (x['epochs'],x['updates'])!=(EPOCHS,N//2*EPOCHS) or x['gpu_lock_seconds']>210*60:
            raise ValueError('fixed terminal epoch and proposed outer budget only')
        p=Path(x['profile_probe_receipt']).resolve(strict=True)
        if not p.is_relative_to(ROOT/'runs/research') or sha(p)!=x['profile_probe_sha256']:
            raise ValueError('unsealed profile-specific admission')
        w=json.loads(p.read_bytes())
        if (w.get('scope')!='probe' or w.get('profile')!=x['profile'] or
                w.get('updates')!=10 or not w.get('can_propose_10e') or
                w.get('kernel_sha256')!=KERNEL_SHA):
            raise ValueError('no admitted post-warmup throughput for this exact profile')

    if a.mode=='export' and (x['dataset']!='H600_LOCKED_SCORE_ONLY' or not x.get('manifest_sha256') or x['gpu_lock_seconds']>720):
        raise ValueError('export may only use separately sealed lawful H600 input')
    return x,dl


def legal_rows(labels=True):
    if sha(ANN)!=ANN_SHA:raise ValueError('not the official fixed Train1400')
    j=json.loads(ANN.read_bytes())
    rows=sorted(j['images'],key=lambda a:a['id'])
    if len(rows)!=N or len({Path(z['file_name']).stem for z in rows})!=N:
        raise ValueError('missing/duplicated Train1400 observation')
    if not labels:return rows
    g=defaultdict(list)
    for a in j['annotations']:
        if not a.get('iscrowd',0):g[a['image_id']].append((a['category_id'],a['bbox']))
    if not all(g[a['id']] for a in rows):raise ValueError('missing official labels')
    return rows,g


def pack_rgb(x, labels, flip=False):
    """Native 1024² area, preserve aspect and original RGB affine semantics."""
    oh,ow=x.shape[:2]
    k=math.sqrt((1024*1024)/(oh*ow));w,h=round(ow*k),round(oh*k)
    x=cv2.resize(x,(w,h),interpolation=cv2.INTER_LINEAR)
    x=(x[:,:,::-1].astype(np.float32)-np.array([123.675,116.28,103.53],np.float32))/np.array([58.395,57.12,57.375],np.float32)
    if flip:x=x[:,::-1].copy()
    b=[];l=[]
    for cat,(xx,yy,ww,hh) in labels:
        if not 0<=cat<12:raise ValueError('expected official 12 classes')
        x0,x1=max(0,xx)*w/ow,min(ow,xx+ww)*w/ow
        y0,y1=max(0,yy)*h/oh,min(oh,yy+hh)*h/oh
        if x0<x1 and y0<y1:
            if flip:x0,x1=w-x1,w-x0
            b.append([x0,y0,x1,y1]);l.append(cat)
    if labels and not b:raise ValueError('all annotations lost from an official labeled image')
    meta=dict(img_shape=(h,w,3),pad_shape=(h,w,3),ori_shape=(oh,ow,3),batch_input_shape=(h,w),
              scale_factor=np.array((w/ow,h/oh,w/ow,h/oh),np.float32),flip=flip,
              flip_direction='horizontal' if flip else None)
    return torch.from_numpy(x.transpose(2,0,1).copy())[None],meta,torch.tensor(b,dtype=torch.float32).reshape(-1,4),torch.tensor(l,dtype=torch.int64)


def read_rgb(row,root):
    p=(root/row['file_name']).resolve(strict=True)
    if not p.is_relative_to(root.resolve(strict=True)):raise ValueError('image path escape')
    x=cv2.imread(str(p),cv2.IMREAD_COLOR)
    if x is None or x.shape[:2]!=(row['height'],row['width']):
        raise ValueError('image identity/dimensions do not match the frozen manifest')
    return x


class Samples(Dataset):
    def __init__(self,rows,labels,flip):
        self.rows=rows;self.labels=labels;self.flip=flip
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]
        return pack_rgb(read_rgb(r,RGB),self.labels[r['id']],self.flip[i])
def singleton(batch):
    if len(batch)!=1:raise ValueError('native single-image compute batch')
    return batch[0]


def gpu_inputs(sample):
    x,m,b,l=sample
    return x.to('cuda',non_blocking=True),[m],[b.to('cuda',non_blocking=True)],[l.to('cuda',non_blocking=True)]


def order_for_probe(rows,n):
    seed=[x for x in rows if (x['height'],x['width'])==(1080,1920)][:4]
    assert len(seed)==4
    extra=[x for x in rows if x['id'] not in {z['id'] for z in seed}]
    return (seed+extra)[:2*n],[bool(j%2) for j in range(2*n)]


def snapshots(model):
    return {k:(p._version,id(p),str(p.dtype)) for k,p in model.named_parameters() if not p.requires_grad}


def save_tensor_only_model(model,p):
    t=p.with_suffix('.part')
    if p.exists() or t.exists():raise FileExistsError('fixed checkpoint already exists')
    # Torch tensors only, save one state (no on-device EMA or duplicated optimizer).
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},t)
    os.replace(t,p)


def run_training(a,x,deadline,model):
    import fused_msda
    train_rows,labels=legal_rows()
    replay=set_profile(model,x['profile'])
    model.cuda()
    opt,mem=optimizer(model,x['profile'],fused=True)
    frozen=snapshots(model); ledger=[]
    hook,counts=pin_precision(model)
    def close_enough(new):
        return torch.cuda.max_memory_reserved()<=x['allowed_reserved_bytes'] and time.monotonic()<deadline-8
    for ep in range(1 if a.mode=='probe' else EPOCHS):
        if a.mode=='probe':
            rows,flip=order_for_probe(train_rows,x['updates'])
        else:
            order=list(range(len(train_rows)));rng=random.Random(46+ep);rng.shuffle(order)
            rows=[train_rows[i] for i in order];flip=[bool(rng.randrange(2)) for _ in rows]
        data=DataLoader(Samples(rows,labels,flip),batch_size=1,shuffle=False,num_workers=2,
                        prefetch_factor=1,pin_memory=True,collate_fn=singleton)
        feed=iter(data)
        for j in range(len(rows)//2):
            s=len(ledger);t=time.monotonic()
            if not close_enough(s):raise TimeoutError('an approved budget or memory cap was reached')
            if a.mode=='fit':
                f=rate(s,x['updates'])
                for k in opt.param_groups:k['lr']=k['initial_lr']*f
            opt.zero_grad(set_to_none=True)
            segments=[]
            for k in range(2):
                replay.clear()
                b=next(feed); im,meta,bb,ll=gpu_inputs(b)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    parts=model.forward_train(im,meta,bb,ll)
                if not {'loss_cls_aux0','loss_cls_aux1','loss_rpn_cls'}<=parts.keys():raise ValueError('lost native training paths')
                loss,_=model._parse_losses(parts)
                if loss.dtype!=torch.float32 or not loss.isfinite():raise FloatingPointError('loss not finite and FP32')
                (loss/2).backward()
                if not replay or set(replay.values())!={2}:
                    raise ValueError('checkpointed native blocks failed to replay exactly once per microbatch')
                segments.append(float(loss.detach()))
                del b,im,meta,bb,ll,parts,loss
            groups={}
            prefixes={**TRAIN_PATHS, **{f'swin_stage_{i}':f'backbone.layers.{i}.' for i in PROFILES[x['profile']]}}
            observe=(a.mode=='probe' or s<2 or (s+1)%50==0)
            for g,prefix in (prefixes.items() if observe else ()):
                ts=[p.grad.detach().norm() for n,p in model.named_parameters() if n.startswith(prefix) and p.grad is not None]
                if not ts:raise ValueError('missing active gradient '+g)
                z=torch.stack(ts)
                if not z.isfinite().all() or (s<2 and not (z>0).any()):
                    raise FloatingPointError('unusable gradient '+g)
                groups[g]=float(z.norm())
            before = None
            if a.mode=='probe':
                # Explicitly observe one element of the strongest nonzero
                # tensor per differential-LR group before/after the fused step.
                before=[]
                for group in opt.param_groups:
                    available=[p for p in group['params'] if p.grad is not None]
                    if not available:raise ValueError('optimizer group received no gradients')
                    t0=max(available,key=lambda q: float(q.grad.detach().norm()))
                    i=t0.grad.detach().abs().reshape(-1).argmax()
                    before.append((t0,i,t0.detach().reshape(-1)[i].clone()))
            gn=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],.1,error_if_nonfinite=True)
            if not gn.isfinite() or gn<=0:raise FloatingPointError('invalid global gradient')
            opt.step();torch.cuda.synchronize()
            if before and any(torch.equal(p.detach().reshape(-1)[i],z) for p,i,z in before):
                raise ValueError('optimizer update not observed in a declared group')
            if snapshots(model)!=frozen or not close_enough(s):
                raise ValueError('frozen identity or resource boundary lost')
            ledger.append(dict(update=s+1,epoch=ep+1,seconds=time.monotonic()-t,
                 loss=segments,gradient_groups=groups,allocated=torch.cuda.max_memory_allocated(),
                 reserved=torch.cuda.max_memory_reserved(),calls=dict(fused_msda.COUNTS),fp32_hungarian=len(counts)))
            if a.mode=='probe' or (j+1)%50==0 or j+1==len(rows)//2:
                write(a.out/'progress.json',{'updates':len(ledger),'latest':ledger[-16:]})
            if a.mode=='probe' and s==1 and x['updates']>2:
                pace=max(ledger[0]['seconds'],ledger[1]['seconds'])
                if 1.2*(pace*(x['updates']-2)+15)>deadline-time.monotonic():
                    raise TimeoutError('first two updates cannot admit fixed timing dose')
    if fused_msda.COUNTS['cpu_reference'] or not fused_msda.COUNTS['fused_forward'] or not fused_msda.COUNTS['fused_backward']:
        raise ValueError('qualified fused-only operator contract lost')
    assert len(ledger)==x['updates']
    if a.mode=='fit':
        if deadline-time.monotonic()<8:raise TimeoutError('no safe remaining final-save window')
        save_tensor_only_model(model,a.out/'final-native.pth')
    steady=None
    if a.mode=='probe' and len(ledger)==10:
        q=sorted(v['seconds'] for v in ledger[2:])
        steady=dict(seconds=q,median=median(q),p90=q[-1],
                    forecast_10e_seconds_including_20pct=1.2*(7000*median(q)+600))
    forecast_ok=bool(steady and steady['forecast_10e_seconds_including_20pct']<=210*60 and
                    torch.cuda.max_memory_reserved()<=int(6.75*(1<<30)))
    write(a.out/'finished.json',dict(scope=a.mode,profile=x['profile'],updates=len(ledger),
          steady=steady,first_two_seconds=[p['seconds'] for p in ledger[:2]],
          can_propose_10e=forecast_ok,kernel_sha256=KERNEL_SHA,
          parameter_resident=mem,ops=dict(fused_msda.COUNTS),reserved=torch.cuda.max_memory_reserved(),
          final_sha256=sha(a.out/'final-native.pth') if a.mode=='fit' else None,h600=False,test1000=False))


def ready_manifest(d,train_rows):
    if set(d)!={'scope','images','visible_root'} or d['scope']!='H600_LOCKED_SCORE_ONLY':
        raise ValueError('expected evaluation image metadata only; labels are not an inference input')
    rows=d['images']; old={Path(a['file_name']).stem for a in train_rows}
    stems=[Path(x['file_name']).stem for x in rows]
    if len(stems)!=600 or len(set(stems))!=600 or old.intersection(stems):
        raise ValueError('H600 expected image count, uniqueness or Train1400 holdout failed')
    return rows,Path(d['visible_root'])


def normalized_rows(detections,labels,w,h):
    if len(detections)!=len(labels) or len(labels)>100:
        raise ValueError('native output identity/cap altered')
    result=[]
    for (x,y,z,t,s),c in zip(detections,labels):
        if not (0<=int(c)<12 and int(c)==c and 0<=x<z<=w and 0<=y<t<=h and 0<=s<=1):
            raise ValueError('illegal native class or box; no silent clipping')
        # Native query_head already clipped in its actual resized coordinate
        # frame. Normalize there, rather than introduce an unnecessary BF16
        # inverse-resize roundoff or reorder class/score ties.
        result.append([int(c),float((x+z)/(2*w)),float((y+t)/(2*h)),float((z-x)/w),float((t-y)/h),float(s)])
    if any(previous[-1] < following[-1] for previous,following in zip(result,result[1:])):
        raise ValueError('native result order changed')
    return result


def run_export(a,x,deadline,model):
    if sha(a.manifest)!=x['manifest_sha256'] or sha(a.endpoint)!=x['endpoint_sha256']:
        raise ValueError('unlocked endpoint or metadata')
    rows,root=ready_manifest(json.loads(a.manifest.read_bytes()),legal_rows(False))
    model.load_state_dict(torch.load(a.endpoint,map_location='cpu',weights_only=True),strict=True)
    set_profile(model,x['profile']); model.eval().cuda(); pin_precision(model)
    result={}
    for r in rows:
        if time.monotonic()>deadline-10:raise TimeoutError('no partial official H600 report')
        im,meta,*_=pack_rgb(read_rgb(r,root),[],False)
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            features=model.extract_feat(im.cuda(),[meta])
            output,_=model.query_head.simple_test(features,[meta],rescale=False,return_encoder_output=True)
            b,l=output[0]
        h,w=im.shape[-2:]
        result[Path(r['file_name']).stem]=normalized_rows(b.cpu().tolist(),l.cpu().tolist(),w,h)
    assert len(result)==600
    write(a.out/'native-H600.json',dict(rows=result,endpoint=x['endpoint_sha256'],scope='LOCKED_H600_EVAL_ONLY'))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['probe','fit','export'])
    for k in ('upstream','weight','permit','out'):p.add_argument(k,type=Path)
    p.add_argument('permit_sha')
    p.add_argument('--manifest',type=Path);p.add_argument('--endpoint',type=Path)
    a=p.parse_args()
    x,deadline=original_scope(a)
    if not torch.cuda.is_bf16_supported() or torch.cuda.get_device_capability()!=(12,0):
        raise ValueError('expected same TX native SM120 target')
    torch.set_num_threads(1);torch.set_num_interop_threads(1);cv2.setNumThreads(1);seed_everywhere()
    torch.cuda.set_per_process_memory_fraction(x['allowed_reserved_bytes']/torch.cuda.get_device_properties(0).total_memory)
    sys.path.insert(0,str(KERNEL))
    m,_,_=build(a.upstream,a.weight,'fused_msda')
    a.out.mkdir()
    if a.mode=='export':run_export(a,x,deadline,m)
    else:run_training(a,x,deadline,m)


if __name__=='__main__': main()
