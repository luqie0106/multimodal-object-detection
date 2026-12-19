"""Only the X admission service invokes this child. No inference or retry."""
from __future__ import annotations
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

import admit_runtime as R
from preflight import PIN, X_SHA, verified_fit

SEED = 46
EPOCH_STEPS = 700
WARMUP = 200
COSINE_TARGET = 35000  # frozen admission schedule, no authorization to run it
FIRST = 48
COLD = 4


def lr_scale(completed):
    after = max(0., min(1., (completed - WARMUP) / (COSINE_TARGET - WARMUP)))
    return min(1., (completed + 1) / WARMUP) * (.2 + .8 * (1 + math.cos(after * math.pi)) / 2)


def sampler(data, step, torch=None):
    epoch, off = divmod(step, EPOCH_STEPS)
    ids = list(range(1400))
    random.Random(SEED + epoch).shuffle(ids)
    chosen = ids[2*off:2*off+2]
    if data is None:
        return dict(seed=SEED, epoch=epoch, batch_in_epoch=off, grad_accum=0,
                    next_indices=chosen)
    rows = [data[j] for j in chosen]
    flips = [random.Random((SEED << 28) + epoch * 1400 + v['id']).random() < .5 for v, _ in rows]
    return rows, flips


def typed_ema(torch, ema, params, blend):
    a, b = [], []
    with torch.no_grad():
        for e, p in zip(ema, params, strict=True):
            if e.is_floating_point():
                a.append(e); b.append(p)
            else:
                e.copy_(p)
        torch._foreach_lerp_(a, b, blend)


def rng_get(torch, np):
    st = np.random.get_state()
    return dict(python=random.getstate(), numpy=[st[0],st[1].tolist(),int(st[2]),int(st[3]),float(st[4])],
                cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(0))


def rng_set(torch, np, st):
    random.setstate(st['python'])
    a,b,c,d,e=st['numpy']
    np.random.set_state((a,np.array(b,dtype=np.uint32),c,d,e))
    torch.set_rng_state(st['cpu'])
    torch.cuda.set_rng_state(st['cuda'],0)


def seal(torch, np, fit, model, opt, ema, step):
    model_cpu = {k:v.detach().cpu() for k,v in model.state_dict().items()}
    full_ema = dict(model_cpu)
    for (k,_), e in zip(model.named_parameters(), ema, strict=True):
        full_ema[k] = e.detach().cpu()
    def cpu_tree(v):
        if torch.is_tensor(v):return v.detach().cpu()
        if isinstance(v,dict):return {k:cpu_tree(x) for k,x in v.items()}
        if isinstance(v,list):return [cpu_tree(x) for x in v]
        if isinstance(v,tuple):return tuple(cpu_tree(x) for x in v)
        return v
    scheduler = dict(global_step=step, warmup_steps=WARMUP, planned_cosine_steps=COSINE_TARGET,
                     floor_multiplier=.2, base_lrs=[g['base_lr'] for g in opt.param_groups],
                     last_lrs=[g['lr'] for g in opt.param_groups])
    p=R.OUT / f'step-{step:06d}.ckpt'
    item=dict(format='h2x-admission-full-v1',variant='X',source_commit=PIN,parent_sha256=X_SHA,
              train_manifest_sha256=fit.TRAIN_SHA,optimizer_steps=step,num_classes=12,image_size=1024,
              model=model_cpu,ema=dict(module=full_ema,updates=step),optimizer=cpu_tree(opt.state_dict()),
              scheduler=scheduler,rng=rng_get(torch,np),sampler=sampler(None,step))
    # Never overwrite a prior valid boundary or advertise a partial file.
    t=p.with_suffix('.pending')
    with t.open('xb') as f:
        torch.save(item,f)
        f.flush();os.fsync(f.fileno())
    os.link(t,p);R.fsync_dir(p.parent);t.unlink()
    out=dict(path=p.name,sha256=R.sha(p),bytes=p.stat().st_size,optimizer_steps=step)
    R.publish(p.with_suffix('.json'),out)
    return out


def checkpoint_read(torch, step):
    p=R.OUT/f'step-{step:06d}.ckpt'
    receipt=json.loads(p.with_suffix('.json').read_text())
    R.must(receipt['sha256']==R.sha(p) and receipt['bytes']==p.stat().st_size,'sealed checkpoint identity')
    z=torch.load(p,map_location='cpu',weights_only=True,mmap=True)
    R.must((z['format'],z['parent_sha256'],z['optimizer_steps'],z['ema']['updates'])==
           ('h2x-admission-full-v1',X_SHA,step,step),'checkpoint scope/progress')
    R.must(z['scheduler']['global_step']==step and z['sampler']==sampler(None,step),'scheduler or sampler discontinuity')
    R.must(z['scheduler']['warmup_steps']==WARMUP and z['scheduler']['planned_cosine_steps']==COSINE_TARGET,'schedule mismatch')
    R.must(z['model'].keys()==z['ema']['module'].keys() and len(z['model'])==831,'bad model/EMA state keys')
    R.must(len(z['optimizer']['state'])>=500 and set(z['rng'])=={'cpu','cuda','numpy','python'},'incomplete optimizer or RNG')
    for slot in z['optimizer']['state'].values():
        R.must({'step','exp_avg','exp_avg_sq'}<=slot.keys() and 0<float(slot['step'])<=step,'bad AdamW slot')
    R.must(max(float(slot['step']) for slot in z['optimizer']['state'].values())==step,'optimizer step is not current')
    base=z['scheduler']['base_lrs']
    R.must(all(abs(a-b*lr_scale(step-1))<1e-15 for a,b in zip(z['scheduler']['last_lrs'],base,strict=True))
        and [g['lr'] for g in z['optimizer']['param_groups']]==z['scheduler']['last_lrs'],'LR mismatch')
    R.must(z['rng']['cpu'].dtype==torch.uint8 and z['rng']['cuda'].dtype==torch.uint8 and z['rng']['cuda'].numel()>0,
           'random state incompatible dtype')
    return z,receipt


def source():
    return verified_fit(R.PREP, R.PARENT)


def verifier(step):
    import torch
    R.must(os.getenv('CUDA_VISIBLE_DEVICES')=='','independent reader must be CPU-only')
    torch.set_num_threads(1)
    z,ret=checkpoint_read(torch,step)
    R.must(z['train_manifest_sha256']==R.TRAIN_SHA and not torch.cuda.is_initialized(),'invalid checkpoint input provenance')
    # Storage read+identity over the whole file above, independently check actual numerical payload.
    for k in ('backbone.backbone.stem.convs.0.conv.weight','decoder.dec_score_head.0.weight'):
        for bank in (z['model'],z['ema']['module']):
            R.must(torch.isfinite(bank[k]).all().item(),'nonfinite checkpoint tensors')
    R.publish(R.OUT/f'independent-step-{step:06d}.json',
        dict(status='PASS',pid=os.getpid(),cuda_initialized=False,model_tensors=len(z['model']),
             optimizer_slots=len(z['optimizer']['state']),scheduler=z['scheduler'],sampler=z['sampler'],
             rng_fields=sorted(z['rng']),**ret))


def gpu(phase, tag):
    boot=time.monotonic()
    R.child_gate(tag, gpu=True)
    import numpy as np
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    R.must(torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(),'RTX BF16 not available')
    card=torch.cuda.get_device_properties(0)
    R.must('5050' in card.name,'wrong CUDA device')
    fit=source()
    cold=phase=='cold'
    torch.manual_seed(SEED);random.seed(SEED);np.random.seed(SEED)
    if cold:
        z,old=checkpoint_read(torch,FIRST)
        rd=R.read(R.OUT/f'independent-step-{FIRST:06d}.json')
        R.must(rd['sha256']==old['sha256'] and rd['status']=='PASS' and not rd['cuda_initialized']
               and rd['pid']!=os.getpid(),'independent reader missing')
        cfg=fit.cfg_variant('X','cuda')
        model=cfg.model
        model.load_state_dict(z['model'],strict=True)
    else:
        cfg,model,_=fit.make(torch,'X','cuda',expected=X_SHA)
    model.cuda();fit.set_modes(model)
    criterion=cfg.criterion.cuda().train()
    params=list(model.parameters())
    opt=torch.optim.AdamW(fit.groups(model,'X'))
    data=fit.data()
    if cold:
        opt.load_state_dict(z['optimizer'])
        ema=[z['ema']['module'][k].to('cuda',copy=True) for k,_ in model.named_parameters()]
        rng_set(torch,np,z['rng'])
        now=rng_get(torch,np)
        R.must(now['python']==z['rng']['python'] and now['numpy']==z['rng']['numpy']
               and torch.equal(now['cpu'],z['rng']['cpu']) and torch.equal(now['cuda'],z['rng']['cuda']),
               'actual CUDA/CPU RNG roundtrip failed')
        R.must([g['lr'] for g in opt.param_groups]==z['scheduler']['last_lrs'],'optimizer groups not restored')
        del z
    else:
        ema=[p.detach().clone() for p in params]
    torch.cuda.synchronize()
    initial_load_s=time.monotonic()-boot
    times=[]
    first=FIRST if cold else 0
    stop=FIRST+COLD if cold else FIRST
    peak_driver=0
    peak_driver_process=0
    p=R.OUT/f'{phase}-updates.jsonl'
    def read_driver():
        driver=R.cmd('nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits',timeout=3)
        apps=R.cmd('nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits',timeout=3)
        own=[int(row.split(',')[1]) for row in apps.splitlines()
             if row.split(',')[0].strip()==str(os.getpid()) and row.split(',')[1].strip().isdecimal()]
        return int(driver.strip()), max(own,default=0)
    with p.open('x', buffering=1) as log:
        for i in range(first,stop):
            R.must(time.monotonic()+15<R.deadline(),'GPU admission budget check')
            R.must(not Path(os.environ['H2X_PAUSE']).exists(),'user pause requested')
            watched=next(p for n,p in model.named_parameters() if n=='decoder.dec_score_head.0.weight')
            oldparam=watched.detach().clone() if i==first else None
            tick=time.monotonic()
            for g in opt.param_groups:
                g['lr']=g['base_lr']*lr_scale(i)
            rows,flips=sampler(data,i)
            loss,norm=fit.exact_step(torch,model,criterion,opt,rows,'cuda',2,flips,validate=i==first)
            typed_ema(torch,ema,params,1-min(.999,(1+i)/(10+i)))
            torch.cuda.synchronize()
            times.append(time.monotonic()-tick)
            if i==first:
                R.must(not torch.equal(oldparam,watched.detach()),'first update did not change real new head')
            if i==first or (i+1)%8==0 or i+1==stop:
                x,y=read_driver();peak_driver=max(peak_driver,x);peak_driver_process=max(peak_driver_process,y)
            log.write(json.dumps(dict(step=i+1,loss=float(loss),grad_norm_before_clip=float(norm),
                    step_s=times[-1],lrs=[g['lr'] for g in opt.param_groups],
                    alloc=int(torch.cuda.max_memory_allocated()),reserved=int(torch.cuda.max_memory_reserved())),
                    allow_nan=False)+'\n')
            # Preserve a useful earlier boundary if the admission later fails.
            if not cold and i+1==24:
                seal(torch,np,fit,model,opt,ema,i+1)
        log.flush();os.fsync(log.fileno())
    ret=seal(torch,np,fit,model,opt,ema,stop)
    R.publish(R.OUT/f'{phase}-done.json',dict(status='PASS',pid=os.getpid(),checkpoint=ret,first_step=first+1,last_step=stop,
      cold_restore=cold,sampler_first=sampler(None,first),rng_roundtrip=cold,batch=2,resolution=1024,
      precision='BF16 autocast + FP32 criterion',card=card.name,load_s=initial_load_s,
      first_step_s=times[0],steady_step_median_s=statistics.median(times[8:] or times[1:]),
      update_s=times,gpu_allocated_peak=int(torch.cuda.max_memory_allocated()),
      gpu_reserved_peak=int(torch.cuda.max_memory_reserved()),driver_sampled_peak_mib=peak_driver,
      driver_process_sampled_peak_mib=peak_driver_process))


if __name__=='__main__':
    a=sys.argv[1:]
    if a[0]=='verify':
        R.child_gate(a[2],gpu=False);verifier(int(a[1]))
    elif a[0] in ('fresh','cold'):
        gpu(a[0],a[1])
    else:
        raise SystemExit('bad child stage')
