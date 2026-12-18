"""Linux TX component for authorized two-update Route B; not a trainer."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import base64
import copy
import hashlib
import json
import os
import resource
import time

import torch
import cv2
from route_b import (ANN_SHA, build, freeze_profile, grad_groups, pin_precision,
                     seed_everywhere, sha, snapshot, witness, TRAIN_PATHS)
import ops

GIB = 1 << 30
RESERVED = int(7.35 * GIB)
ROOT = Path.home() / "projects/mmd"
ANN = ROOT / 'runs/data/mmd-r11-coco/train.json'
RGB = ROOT / 'datasets/Train2000/visible'


def dump(p, x):
    with p.with_suffix('.tmp').open('x') as f:
        json.dump(x, f, indent=2, allow_nan=False); f.write('\n')
        f.flush(); os.fsync(f.fileno())
    os.replace(p.with_suffix('.tmp'), p)


def frames():
    if sha(ANN) != ANN_SHA:
        raise ValueError("Train1400 annotation seal differs")
    d = json.loads(ANN.read_bytes())
    labels=defaultdict(list)
    for a in d['annotations']:
        if not a.get('iscrowd',0):
            labels[a['image_id']].append((a['category_id'],a['bbox']))
    if len(d['images']) != 1400: raise ValueError("not fixed Train1400")
    rows=[i for i in sorted(d['images'],key=lambda i:i['id'])
          if i['width']==1920 and i['height']==1080][:4]
    assert len(rows)==len({x['id'] for x in rows})==4 and all(labels[x['id']] for x in rows)
    return rows,labels


def batch(part, labels, area, flip, dev):
    src=(RGB/part['file_name']).resolve(strict=True)
    if not src.is_relative_to(RGB.resolve(strict=True)):
        raise ValueError("RGB data root escape")
    b=src.read_bytes(); hh=hashlib.sha256(b).hexdigest()
    d=dict(data='MMD fixed Train1400',annotation_sha256=ANN_SHA,image_sha256=hh,
           width=part['width'],height=part['height'],labels=labels[part['id']],
           base64=base64.b64encode(b).decode())
    img,meta,b,l=witness(d,area,"cpu")
    if flip:
        img=img.flip(-1); w=img.shape[-1]
        b[0][:,[0,2]]=w-b[0][:,[2,0]]
        meta[0].update(flip=True,flip_direction='horizontal')
    if dev=="cuda":
        img=img.pin_memory().to(dev,non_blocking=True)
        b=[q.pin_memory().to(dev,non_blocking=True) for q in b]; l=[q.pin_memory().to(dev,non_blocking=True) for q in l]
    return img,meta,b,l,hh


def watch_pointers(m):
    return [(n,id(t),t._version,str(t.dtype),tuple(t.shape))
            for n,t in [*m.backbone.named_parameters(), *m.backbone.named_buffers()]]


def loss(m, p):
    img,meta,boxes,labels,_=p
    with torch.autocast(img.device.type,dtype=torch.bfloat16):
        d=m.forward_train(img,copy.deepcopy(meta),boxes,labels)
    required={"loss_cls_aux0","loss_cls_aux1","loss_rpn_cls","loss_rpn_bbox"}
    if not required<=d.keys():raise ValueError("original positive query or proposal loss absent")
    out,_=m._parse_losses(d)
    if out.dtype!=torch.float32 or not torch.isfinite(out):
        raise FloatingPointError("non-finite/non-FP32 native loss")
    return out,len(d)


def verify_shape(p, *, native=True):
    img=p[0]; h,w=img.shape[-2:]
    if native:
        assert tuple(img.shape)==(1,3,768,1365)
    else:
        assert tuple(img.shape)==(1,3,144,256)


def common(a, *, cuda=False):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    seed_everywhere()
    x,ident,manifest=build(a.upstream,a.weight,'fused_msda' if cuda else None)
    p,c=pin_precision(x)
    freeze_profile(x,'frozen')
    return x,ident,manifest,p,c


def stat():
    return {k:int(v()) for k,v in (
        ("peak_allocated",torch.cuda.max_memory_allocated),
        ("peak_reserved",torch.cuda.max_memory_reserved),
        ("allocated",torch.cuda.memory_allocated),("reserved",torch.cuda.memory_reserved))}


def cpu(a):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    t0,c0=time.monotonic(),time.process_time()
    m,i,manifest,prec,calls=common(a)
    rows,labels=frames()
    p=batch(rows[0],labels,192,False,'cpu')
    verify_shape(p,native=False)
    with torch.no_grad():
        q,_=loss(m,p)
    assert calls and ops.CALLS["msda_cpu_reference"] and ops.CALLS["roi_align"] and ops.CALLS["rpn_nms_fp32_boundary"]
    dump(a.out,dict(outcome='CPU_ONLY_READY',optimizer_updates=0,full_training=False,
        cuda_or_mps=False,torch=torch.__version__,source_manifest=manifest,model=i,
        fp32_paths=prec,hungarian=len(calls),hardware_ops=dict(ops.CALLS),loss=float(q),
        nrows=4,official_annotation_sha=ANN_SHA,admission_row_ids=[x["id"] for x in rows],
        native_geometry=[768,1365],fixture_geometry=list(p[0].shape),
        seconds=dict(cpu=time.process_time()-c0,wall=time.monotonic()-t0),
        rss_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))


def accounting():
    group=next(x[3:] for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))
    p=Path('/sys/fs/cgroup')/group.lstrip('/')
    d={k:int(v) for k,v in (x.split() for x in (p/'cpu.stat').read_text().splitlines())}
    return dict(cgroup=group,cpu_usage_s=d['usage_usec']/1e6,
                memory_peak_bytes=int((p/'memory.peak').read_text()),
                swap_current_bytes=int((p/'memory.swap.current').read_text()))


def gpu(a):
    # Standalone CUDA execution is intentionally impossible outside the
    # authorized inherited lease, signed A identity and one-use systemd worker.
    from dispatch_tx import authorize, worker_lease
    gate=authorize()
    worker_lease()
    assert (os.environ.get('CUDA_VISIBLE_DEVICES')=='0' and torch.cuda.device_count()==1
            and torch.cuda.get_device_capability()==(12,0) and torch.cuda.is_bf16_supported()
            and torch.__version__=='2.7.1+cu128')
    total=torch.cuda.get_device_properties(0).total_memory
    if total<RESERVED: raise ValueError("device smaller than authorized profile")
    torch.cuda.set_per_process_memory_fraction(RESERVED/total)
    aroot=Path(gate['kernel_directory'])
    import sys
    sys.path.insert(0,str(aroot))
    from fused_msda import COUNTS, CUDAKernel
    k=Counter()
    raw_call=CUDAKernel._call
    def measured(self,n,*args):
        o=raw_call(self,n,*args)
        if n in ('cuLaunchKernel','cuModuleLoadData'):
            k[n]+=1
        return o
    CUDAKernel._call=measured
    m,identity,manifest,precision,calls=common(a,cuda=True)
    before=snapshot(m,True)
    m.cuda();m.train()
    proof=watch_pointers(m)
    rows,labels=frames()
    pilot=json.loads((a.out/'../cpu-readiness.json').resolve().read_bytes())
    if pilot['admission_row_ids'] != [v['id'] for v in rows]:
        raise ValueError("Changed Train1400 admission row list")
    pp=[x for x in m.parameters() if x.requires_grad]
    assert all(x.dtype==torch.float32 for x in pp) and not m.backbone.training
    opt=torch.optim.AdamW(pp,lr=1e-5,weight_decay=.05,fused=True)
    count=[]
    torch.cuda.reset_peak_memory_stats()
    base=stat()
    for j in range(2):
        d0=time.monotonic()
        b0=Counter(COUNTS)
        opt.zero_grad(set_to_none=True)
        micros=[]
        for u in range(2):
            worker_lease()
            if time.monotonic() > float(os.environ['MMD_ROUTE_B_DEADLINE'])-10:
                raise TimeoutError('no complete update within the single authorized admission')
            tk=time.monotonic()
            row=rows[2*j+u]
            p=batch(row,labels,1024,bool(u),'cuda')
            verify_shape(p)
            q,n=loss(m,p)
            (q/2).backward()
            torch.cuda.synchronize()
            micros.append(dict(wall=time.monotonic()-tk,loss=float(q.detach()),loss_parts=n,
                               input=list(p[0].shape),image_id=row['id'],image_sha256=p[4],**stat()))
            del p,q
            assert watch_pointers(m)==proof
            assert all(t.grad is None for t in m.backbone.parameters())
        # One scalar from each component checks the step without copying its
        # full multi-MiB parameter tensor to device as an instrumentation cost.
        groups={}
        taps={}
        for tag,prefix in TRAIN_PATHS.items():
            pg=[p for name,p in m.named_parameters() if name.startswith(prefix) and p.grad is not None]
            if not pg: raise RuntimeError(f'dead {tag}')
            norms=torch.stack([p.grad.detach().float().norm() for p in pg])
            if not torch.isfinite(norms).all() or not (norms>0).any():
                raise FloatingPointError(f'bad gradient {tag}')
            t=pg[int(norms.argmax())]
            idx=t.grad.detach().abs().reshape(-1).argmax()
            groups[tag]=float(norms.norm())
            taps[tag]=(t,idx,t.detach().reshape(-1)[idx].clone())
        g=torch.nn.utils.clip_grad_norm_(pp,.1,error_if_nonfinite=True)
        if not g.isfinite() or g<=0:raise FloatingPointError("bad global gradient")
        opt.step()
        torch.cuda.synchronize()
        if watch_pointers(m)!=proof or not all(not torch.equal(t.detach().reshape(-1)[i],old) for t,i,old in taps.values()):
            raise ValueError('step missing or frozen state changed')
        st=stat()
        if st['peak_reserved']>RESERVED:raise torch.cuda.OutOfMemoryError('over 7.35 GiB reserved')
        elapsed=time.monotonic()-d0
        count.append(dict(update=j+1,wall_seconds=elapsed,microbatches=micros,images_per_second=2/elapsed,
                          gradient_by_group=groups,fused_delta=dict(COUNTS-b0),**st))
        dump(a.out/'steps.json',count)
    assert len(calls)==28 and ops.CALLS['focal_forward']>0 and ops.CALLS['focal_backward']>0         and ops.CALLS['roi_align']>=4 and ops.CALLS['rpn_nms_fp32_boundary']>=4
    if not (COUNTS['fused_forward']==COUNTS['fused_backward']==ops.CALLS['msda_cuda_fused']>0 and
            k['cuModuleLoadData']==1 and k['cuLaunchKernel']==COUNTS['fused_forward']+COUNTS['fused_backward'] and
            not (COUNTS['cpu_reference'] or ops.CALLS['msda_cpu_reference'])):
        raise ValueError('fused path did not launch exactly the verified runtime contract')
    after=snapshot(m,True)
    if [(n,x) for n,_,_,x in before] != [(n,x) for n,_,_,x in after]:
        raise ValueError('frozen backbone differs bytewise')
    elapsed=sum(z['wall_seconds'] for z in count)
    dump(a.out/'probe.json',dict(outcome='ADMITTED_NOT_LONG_TRAIN',updates=2,images=4,details=count,
         data='fixed Train1400 RGB',classes=12,decoder_queries=300,frozen=True,frozen_unchanged=True,
         timings_1400_rough_seconds=1400*elapsed/4,admission_images_per_second=4/elapsed,
         estimate_not_steady_state=True,ops=dict(ops.CALLS),fused_counts=dict(COUNTS),driver_calls=dict(k),
         kernel_identity=gate['kernel_sha256'],source_manifest=manifest,model_identity=identity,
         gpu_alloc_before_updates=base,precision_paths=precision,fp32_hungarian_calls=len(calls),
         cpu_accounting_end=accounting(),service_invocation=os.environ['INVOCATION_ID'],
         **stat(),h600_read=False,test1000_read=False,no_checkpoint_written=True))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['cpu','gpu'])
    for k in ('upstream','weight','out'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    return {'gpu':gpu,'cpu':cpu}[a.mode](a)


if __name__=='__main__': main()
