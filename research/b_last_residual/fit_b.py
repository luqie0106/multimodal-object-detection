"""Formal GPU entry, disabled until independently authorized/dispatched. No FIFO mutation."""
import argparse
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time


ROOT=Path.home()/'projects/mmd'
B=ROOT/'runs/research/astra-codetr-swinb-last-stage-10e-dual-20261218a'
A=ROOT/'runs/research/astra-codetr-swinb-frozen-20261218a'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
END='8d6cbb8eecae731b3bd973aaf48d8919d8bc5a0ecdfb3900bc982f9bbc251ebc'
HM='1a6bf43a5483a918e96246600bc5beaadae40c9defa7779a2d517bf696ce7657'
FILES={
    'formal_transfer.py':'425a390bd9e6aff8f7ff9459702812aefa548bcc88e477c066e63d90df1909f6',
    'route_b.py':'e2d2f20d28a750826c3fbcd8971e9eb38da7ff53c3e4d4917a81355cb450d041',
    'transfer_profiles.py':'2c2f13a31d7a682f886d21f3ff0228ffef9c693ce3eec03d7a9ddd0b2040bd9a',
}
GPU_S, HOST_CAP, CUDA_CAP, CPU_S, DISK_CAP=1500, 8<<30, int(4.5*(1<<30)), 2100, 1<<29

def sha(p):
    with Path(p).open('rb') as f:
        s=hashlib.sha256()
        for b in iter(lambda:f.read(4<<20),b''):s.update(b)
    return s.hexdigest()

def absolute(p,root):
    return Path(p).resolve().relative_to(root.resolve())

def authorized(a):
    x=json.loads(a.permit.read_bytes())
    if (sha(a.permit)!=a.permit_sha or x.get('schema')!='b-e10-fixed-local-residual-v1' or
          not re.fullmatch('Sentinel_[a-f0-9]{32}',x.get('owner_approval','')) or
          x.get('endpoint_sha256')!=END or x.get('entry_sha256')!=sha(__file__) or
          x.get('arm_sha256')!=sha(Path(__file__).with_name('residual.py')) or
          x.get('output')!=str(a.out.resolve()) or x.get('gpu_s')!=GPU_S):
        raise ValueError('need a separate, pinned one-shot owner permit')
    absolute(a.out,ROOT/'runs/research')
    if (not os.environ.get('INVOCATION_ID') or os.environ.get('CUDA_VISIBLE_DEVICES')!='0'):
        raise RuntimeError('must be invoked by a checked dedicated service')
    fd,pid=map(int,[os.environ['MMD_TRANSFER_DISPATCH_FD'],os.environ['MMD_TRANSFER_DISPATCH_PID']])
    if not os.path.samefile(f'/proc/{pid}/fd/{fd}',LOCK):
        raise RuntimeError('wrong native flock owner')
    with LOCK.open('rb') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:pass
        else:raise RuntimeError('native flock is not held')
    dl=float(os.environ['MMD_TRANSFER_DEADLINE'])
    if not 0 < dl-time.monotonic() <= GPU_S:
        raise ValueError('invalid cumulative GPU deadline')
    cg=Path('/sys/fs/cgroup')/next(s.split(':',2)[2].strip('/') for s in Path('/proc/self/cgroup').read_text().splitlines() if s.startswith('0::'))
    if int((cg/'memory.max').read_text())!=HOST_CAP or int((cg/'memory.swap.max').read_text())!=0:
        raise RuntimeError('wrong systemd memory envelope')
    return cg,dl

def arm_save(arms,p):
    import torch
    tmp=p.with_suffix('.partial')
    if p.exists() or tmp.exists():raise FileExistsError('one-shot head seal already exists')
    use=lambda m:{k:v.detach().cpu() for k,v in m.state_dict().items()}
    torch.save({'bypass':use(arms.new),'native_mlp':use(arms.native_learner)},tmp)
    with tmp.open('rb') as h:os.fsync(h.fileno())
    tmp.rename(p)
    return sha(p)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--permit',required=True,type=Path)
    p.add_argument('--permit-sha',required=True)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    cg,deadline=authorized(a)
    start=time.monotonic()
    a.out.mkdir(parents=False,exist_ok=False)
    sys.path[:0]=[str(B/'code'),str(A/'tx-pure')]
    if any(sha(B/'code'/f)!=v for f,v in FILES.items()):raise ValueError('existing native entry changed')
    import cv2
    import torch
    from torch.utils.data import DataLoader
    import formal_transfer as ft
    from residual import EndpointArms, fit_epoch, same_forward, score_readout
    torch.set_num_threads(1);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    ft.seed_everywhere()
    for k,p in (('cubin','msda-sm120.cubin'),('shim','fused_msda.py'),('manifest','native-build.json')):
        if sha(ft.KERNEL/p)!=ft.KERNEL_SHA[k]:raise ValueError('SM120 kernel identity changed')
    if subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():
        raise ValueError('unexpected other CUDA context at startup')
    sys.path.insert(0,str(ft.KERNEL))
    import fused_msda
    if torch.cuda.get_device_capability()!=(12,0) or not torch.cuda.is_bf16_supported():
        raise ValueError('requires existing admitted SM120 B endpoint')
    end=B/'fit/final-native.pth'
    if sha(end)!=END or sha(A/'input/official.pth')!=ft.WEIGHT_SHA:raise ValueError('wrong sealed E10')
    model,_,_=ft.build(A/'upstream',A/'input/official.pth','fused_msda')
    from projects.models.co_deformable_detr_head import inverse_sigmoid
    model.load_state_dict(torch.load(end,map_location='cpu',weights_only=True,mmap=True),strict=True)
    ft.set_profile(model,'last_stage')
    model.requires_grad_(False).eval().cuda()
    ft.pin_precision(model)
    arms=EndpointArms(model.query_head.reg_branches[5]).cuda()
    opt=arms.optimizer()
    frozen={k:p._version for k,p in model.named_parameters()}
    rows,gt=ft.legal_rows()
    if len(rows)!=1400:raise ValueError('only official Train1400')
    def guard():
        wall_left=deadline-time.monotonic()
        cs=int(dict(line.split() for line in (cg/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6
        if (wall_left < 5 or cs > CPU_S-80 or torch.cuda.max_memory_reserved()>CUDA_CAP or
            (cg/'memory.swap.current').read_text().strip()!='0' or
             sum(v.stat().st_size for v in a.out.iterdir() if v.is_file())>DISK_CAP-(2<<20)):
            raise TimeoutError('original capped resources (including CPU scorer allowance)')
        return wall_left,cs
    with (a.out/'updates.jsonl').open('x') as progress:
        for epoch in range(2):
            order=list(range(len(rows)))
            rng=random.Random(46+epoch)
            rng.shuffle(order)
            ds=ft.Samples([rows[i] for i in order],gt,[bool(rng.randrange(2)) for _ in order])
            loader=DataLoader(ds,batch_size=1,shuffle=False,num_workers=2,collate_fn=ft.singleton,pin_memory=True)
            def update(k,g,delta,l):
                left,cpu=guard()
                row=dict(step=epoch*700+k,grad=g,delta=delta,loss=l,cpu_s=cpu,gpu_elapsed=time.monotonic()-start,
                         reserved=torch.cuda.max_memory_reserved(),kernels=dict(fused_msda.COUNTS))
                progress.write(json.dumps(row,allow_nan=False)+'\n');progress.flush()
                if row['step']==20:
                    elapsed=max(1.,time.monotonic()-phase0)
                    # Use actual admitted first 40 plus reserve for same-endpoint export/output.
                    if 1.2*elapsed/40*3360+25>=left or 1.2*(cpu-cpu0)/40*3360+80>=CPU_S-cpu:
                        raise TimeoutError('frozen stages do not fit all hard limits')
                    if float(arms.new.weight.detach().abs().max())<=0 or g['bypass'] <= 0:
                        raise ValueError('not a genuine endpoint optimizer update')
            if epoch==0:
                phase0=time.monotonic();_,cpu0=guard()
            fit_epoch(model,arms,opt,(ft.gpu_inputs(s) for s in loader),inverse_sigmoid,update)
    if frozen!={k:p._version for k,p in model.named_parameters()}:raise ValueError('frozen parent modified')
    digest=arm_save(arms,a.out/'heads.pt')
    ft.write(a.out/'fit.json',dict(gpu_elapsed=time.monotonic()-start,updates=1400,heads_sha256=digest,
                                  endpoint_sha256=END,heldout_unopened=True))
    mh=B/'h-images-only.json'
    if sha(mh)!=HM:raise ValueError('changed label-free H600 universe')
    images=json.loads(mh.read_bytes())['images']
    if len(images)!=600 or len({r['file_name'] for r in images})!=600:raise ValueError('H600 universe')
    partial=a.out/'predictions.jsonl.partial.gz'
    with gzip.open(partial,'xt') as stream:
        for i,row in enumerate(images,1):
            image,m,*_=ft.pack_rgb(ft.read_rgb(row,ft.RGB),[],False)
            cap=same_forward(model,image.cuda(),[m],inverse_sigmoid)
            bank=score_readout(model.query_head,cap,arms,[m])
            ids=cap.logits[0].sigmoid().flatten().topk(100)[1]; q,c=(ids//12,ids%12)
            h,w=m['img_shape'][:2]
            record={}
            for name, readout in bank.items():
                b,l=readout[0]
                if not torch.equal(c,l):raise ValueError('candidate class not bound to native query')
                record[name]=[[int(cl),x/w,y/h,(X-x)/w,(Y-y)/h,sc,int(qi)]
                              for (x,y,X,Y,sc),cl,qi in zip(b.cpu().tolist(),l.cpu().tolist(),q.cpu().tolist())]
            stream.write(json.dumps(dict(image=Path(row['file_name']).stem,arms=record),allow_nan=False)+'\n')
            guard()
    with partial.open('rb') as h:os.fsync(h.fileno())
    final=a.out/'predictions.jsonl.gz';partial.rename(final)
    ft.write(a.out/'export.json',dict(outcome='SEALED_EXPORT_PENDING_LOCKED_CPU_E05', predictions_sha256=sha(final),
        heads_sha256=digest, images=len(images), gpu_elapsed=time.monotonic()-start,
        peak_reserved=torch.cuda.max_memory_reserved(), no_labels_read_in_evaluation=True))

if __name__=='__main__':main()
