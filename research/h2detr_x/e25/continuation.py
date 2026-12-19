"""H2-X E10→E25 exact continuation and independently verified epoch boundaries."""
from __future__ import annotations
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess as sp
import sys
import time

import runtime as R  # separately authorized E25 scope, not the E10 launcher

sys.path.insert(1,str(R.ADM/'source'))
import admit_step as A
from preflight import PIN,X_SHA,verified_fit

H600_RESERVE=410
MATERIAL=('backbone.backbone.stem.convs.0.conv.weight','decoder.dec_score_head.0.weight')


def fit_source():
    return verified_fit(R.PREP,R.PARENT)


def cpu_tree(torch,v):
    if torch.is_tensor(v):return v.detach().cpu()
    if isinstance(v,dict):return {k:cpu_tree(torch,x) for k,x in v.items()}
    if isinstance(v,list):return [cpu_tree(torch,x) for x in v]
    if isinstance(v,tuple):return tuple(cpu_tree(torch,x) for x in v)
    return v


def load_verified(torch,path,digest,step):
    clock=time.monotonic()
    R.must(R.sha(path)==digest,'complete checkpoint digest mismatch')
    z=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    wanted=('h2x-admission-full-v1',R.TRAIN_SHA,X_SHA,PIN,'X',1024,12,step,step)
    actual=tuple(z[k] for k in ('format','train_manifest_sha256','parent_sha256','source_commit',
        'variant','image_size','num_classes','optimizer_steps'))+(z['ema']['updates'],)
    R.must(actual==wanted,'wrong identity, dataset or optimizer/EMA step')
    R.must(z['sampler']==A.sampler(None,step) and len(z['model'])==831 and
           z['model'].keys()==z['ema']['module'].keys(),'bad true sampler/model state')
    sched=z['scheduler']; optim=z['optimizer']; states=list(optim['state'].values())
    R.must((sched['global_step'],sched['warmup_steps'],sched['planned_cosine_steps'],sched['floor_multiplier'])
          ==(step,A.WARMUP,A.COSINE_TARGET,.2),'wrong original scheduler')
    R.must(sched['last_lrs']==[x*A.lr_scale(step-1) for x in sched['base_lrs']]
           and sched['last_lrs']==[g['lr'] for g in optim['param_groups']]
           and sched['base_lrs']==[g['base_lr'] for g in optim['param_groups']], 'LR changed at checkpoint')
    R.must(len(states)>=500 and max(float(a['step']) for a in states)==step,'wrong AdamW updates')
    for a in states:
        R.must(a['exp_avg'].shape==a['exp_avg_sq'].shape and 0<float(a['step'])<=step,'AdamW state mismatch')
    st=z['rng']
    R.must(set(st)=={'python','numpy','cpu','cuda'} and st['cpu'].dtype==st['cuda'].dtype==torch.uint8
           and st['cpu'].numel()>0 and st['cuda'].numel()>0,'wrong random state')
    for k in MATERIAL:
        for bank in (z['model'],z['ema']['module']):R.must(torch.isfinite(bank[k]).all().item(),'nonfinite checkpoint')
    return z,time.monotonic()-clock


def actual_read(path,digest,step,out,restore_cpu=False):
    import numpy as np
    import torch
    R.must(os.getenv('CUDA_VISIBLE_DEVICES')=='','independent readback must not see CUDA')
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    stamp=R.checkpoint_stamp(path,with_change=True)
    z,s=load_verified(torch,path,digest,step)
    evidence=dict(model_loaded=False,optimizer_loaded=False,rng_restored_cpu=False)
    if restore_cpu:
        fit=fit_source()
        cfg=fit.cfg_variant('X','cpu');model=cfg.model
        model.load_state_dict(z['model'],strict=True);fit.set_modes(model)
        o=torch.optim.AdamW(fit.groups(model,'X'));o.load_state_dict(z['optimizer'])
        R.must(len(o.state)==len(z['optimizer']['state']) and
               [g['lr'] for g in o.param_groups]==z['scheduler']['last_lrs'],'CPU AdamW restore')
        identities=[(k,torch.equal(model.state_dict()[k],z['model'][k])) for k in MATERIAL]
        R.must(all(v for _,v in identities),'CPU model restore')
        torch.set_rng_state(z['rng']['cpu'])
        random.setstate(z['rng']['python'])
        a,b,c,d,e=z['rng']['numpy']; np.random.set_state((a,np.array(b,dtype=np.uint32),c,d,e))
        st=np.random.get_state()
        R.must(torch.equal(torch.get_rng_state(),z['rng']['cpu']) and random.getstate()==z['rng']['python']
               and [st[0],st[1].tolist(),st[2],st[3],st[4]]==z['rng']['numpy'],'CPU RNG restore')
        rows,_=A.sampler(fit.data(),step)
        evidence=dict(model_loaded=True,optimizer_loaded=True,rng_restored_cpu=True,
                      checked_model=identities,cursor_actual_ids=[v['id'] for v,_ in rows])
    R.must(not torch.cuda.is_initialized(),'unexpected CUDA in readback')
    R.must(R.checkpoint_stamp(path,with_change=True)==stamp,'readback checkpoint inode or bytes changed')
    R.publish(out,dict(status='PASS',scope='FULL_STATE_COLD_READBACK',pid=os.getpid(),bytes=stamp[2],
        checkpoint_stamp=stamp,checkpoint_sha256=digest,optimizer_steps=step,optimizer_slots=len(z['optimizer']['state']),
        scheduler=z['scheduler'],next_lr=[v*A.lr_scale(step) for v in z['scheduler']['base_lrs']],
        sampler=z['sampler'],rng_fields=sorted(z['rng']),cuda_initialized=False,sha_and_load_s=s,**evidence))


def save_checkpoint(torch,np,fit,model,opt,ema,step):
    model_cpu={k:v.detach().cpu() for k,v in model.state_dict().items()}
    ema_cpu=dict(model_cpu)
    for (k,_),e in zip(model.named_parameters(),ema,strict=True):ema_cpu[k]=e.detach().cpu()
    return dict(format='h2x-admission-full-v1',variant='X',source_commit=PIN,parent_sha256=X_SHA,
        train_manifest_sha256=fit.TRAIN_SHA,num_classes=12,image_size=1024,optimizer_steps=step,
        model=model_cpu,ema=dict(module=ema_cpu,updates=step),
        optimizer=cpu_tree(torch,opt.state_dict()),rng=A.rng_get(torch,np),sampler=A.sampler(None,step),
        scheduler=dict(global_step=step,warmup_steps=A.WARMUP,planned_cosine_steps=A.COSINE_TARGET,floor_multiplier=.2,
             base_lrs=[g['base_lr'] for g in opt.param_groups],last_lrs=[g['lr'] for g in opt.param_groups]))


def prior_slots(ep,owned):
    first=R.START_STEP//700+1
    latest=R.ART/'latest.ckpt'
    if ep==first:
        R.must(not os.path.lexists(latest),'foreign first latest.ckpt; do not overwrite')
    else:
        previous=R.ART/f'epoch-{ep-1:02d}.ckpt'
        R.must(ep-1 in owned and R.checkpoint_stamp(previous)==R.checkpoint_stamp(latest)==owned[ep-1],
               'latest.ckpt is not this invocation’s preceding independently verified checkpoint')
    old=R.ART/f'epoch-{ep-2:02d}.ckpt'
    if ep-2>=first:
        R.must(ep-2 in owned and R.checkpoint_stamp(old)==owned[ep-2],
               'historical checkpoint is not this invocation’s file; do not prune')
    return latest,old


def checkpoint_paths(ep):
    return tuple(R.ART/f'epoch-{ep:02d}{s}' for s in ('.pending','.reader.json','.ckpt'))


def check_next_slots(ep,owned):
    prior_slots(ep,owned)
    pending,proof,durable=checkpoint_paths(ep)
    for p in (pending,proof,proof.with_name(proof.name+'.tmp'),durable,R.ART/'latest.ckpt.new'):
        R.must(not os.path.lexists(p),'occupied new checkpoint slot: '+str(p))


def promote_verified(path,proof,step,digest,owned):
    ep=step//700
    R.must(step==ep*700 and (path,proof)==checkpoint_paths(ep)[:2],
           'not the actual checkpoint slot for a completed epoch')
    R.checkpoint_stamp(proof)
    check=R.read(proof)
    stamp=R.checkpoint_stamp(path,with_change=True)
    R.must(check['status']=='PASS' and check['checkpoint_sha256']==digest and check['pid']!=os.getpid()
           and check['optimizer_steps']==step and check['cuda_initialized'] is False
           and check['bytes']==stamp[2] and check['checkpoint_stamp']==stamp,
           'independent scope or staged checkpoint inode mismatch')
    latest,old=prior_slots(ep,owned)
    durable=checkpoint_paths(ep)[2]
    os.link(path,durable,follow_symlinks=False);R.fsync_dir(R.ART)
    # Positive independent readback always precedes a visible latest update.
    if ep==R.START_STEP//700+1:
        os.link(durable,latest,follow_symlinks=False)  # atomic NOREPLACE for first publication
    else:
        latest_next=R.ART/'latest.ckpt.new'
        os.link(durable,latest_next,follow_symlinks=False)
        prior_slots(ep,owned)  # single native writer; recheck immediately before atomic replacement
        os.replace(latest_next,latest)
    R.fsync_dir(R.ART)
    R.must(R.checkpoint_stamp(durable)==R.checkpoint_stamp(latest)==stamp[:4],
           'published latest does not point to the independently verified file')
    owned[ep]=stamp[:4]
    R.must(R.checkpoint_stamp(path)==owned[ep],'do not remove a changed staged file')
    path.unlink()
    if ep-2 in owned:
        R.must(R.checkpoint_stamp(old)==owned[ep-2],'changed historical file; do not prune')
        old.unlink()
        del owned[ep-2]
    R.fsync_dir(R.ART)
    return durable


def save_epoch(torch,np,fit,model,opt,ema,step,owned):
    ep=step//700
    # Finalization is deliberately independent of reports and score exports.
    start=time.monotonic()
    check_next_slots(ep,owned)
    path,proof,_=checkpoint_paths(ep)
    with path.open('xb') as f:
        torch.save(save_checkpoint(torch,np,fit,model,opt,ema,step),f)
        f.flush();os.fsync(f.fileno())
    digest=R.sha(path)
    keep=R.remaining()-6
    R.must(keep>=5,'insufficient stage budget for readback; pending and prior retained')
    r=sp.run([sys.executable,'-Bu',str(R.SRC/'continuation.py'),'verify',str(path),digest,str(step),str(proof)],
        env={**os.environ,'CUDA_VISIBLE_DEVICES':''},timeout=min(65,keep))
    R.must(r.returncode==0,'independent epoch readback rejected; prior retained')
    durable=promote_verified(path,proof,step,digest,owned)
    result=dict(epoch=ep,optimizer_steps=step,checkpoint=durable.name,bytes=durable.stat().st_size,
                sha256=digest,readback_sha256=R.sha(proof),checkpoint_s=time.monotonic()-start)
    try:R.publish(R.ART/f'epoch-{ep:02d}.complete.json',result)
    except OSError as e:print('epoch convenience receipt failed; accepted checkpoint remains',repr(e),flush=True)
    return result


def train(tag):
    R.child_gate(tag,mode='train')
    import numpy as np
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    R.must(torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported() and '5050' in torch.cuda.get_device_properties(0).name,
           'not the admitted RTX 5050 BF16 device')
    t0=time.monotonic()
    z,_=load_verified(torch,R.INIT,R.INIT_SHA,R.START_STEP)
    fit=fit_source();cfg=fit.cfg_variant('X','cuda')
    model=cfg.model;model.load_state_dict(z['model'],strict=True);model.cuda();fit.set_modes(model)
    crit=cfg.criterion.cuda().train()
    opt=torch.optim.AdamW(fit.groups(model,'X'));opt.load_state_dict(z['optimizer'])
    params=list(model.parameters())
    ema=[z['ema']['module'][k].to('cuda',copy=True) for k,_ in model.named_parameters()]
    ds=fit.data()
    A.rng_set(torch,np,z['rng'])
    s=A.rng_get(torch,np)
    R.must(s['python']==z['rng']['python'] and s['numpy']==z['rng']['numpy'] and
           torch.equal(s['cpu'],z['rng']['cpu']) and torch.equal(s['cuda'],z['rng']['cuda'])
           and [g['lr'] for g in opt.param_groups]==z['scheduler']['last_lrs'],'first actual restore mismatch')
    del z
    torch.cuda.synchronize()
    R.publish(R.OUT/'restore.json',dict(source_sha256=R.INIT_SHA,optimizer_steps=R.START_STEP,
                first_step=R.START_STEP+1,sampler=A.sampler(None,R.START_STEP),optimizer_slots=len(opt.state),rng_restored=True,
                previous_lrs=[g['lr'] for g in opt.param_groups],load_s=time.monotonic()-t0))
    current=R.START_STEP; boundary=None; series=[]; checkpoint_times=[]; reason='E25'
    owned={}
    with (R.OUT/'updates.jsonl').open('x',buffering=1) as j:
        while current<R.TARGET:
            next_boundary=min(R.TARGET,(current//700+1)*700)
            median=statistics.median(series[-128:]) if series else .55
            # 12% dose headroom, plus observed independent readback, and an E25
            # export reservation (never use it to start an incomplete next epoch).
            upper=max(.55, median)*1.12
            overhead=max(18.,max(checkpoint_times,default=0)*1.2)
            pred=(next_boundary-current)*upper+overhead
            export_margin=H600_RESERVE if next_boundary==R.TARGET else 0
            if Path(os.environ['H2X_PAUSE']).is_file():
                reason='REQUESTED_BOUNDARY_PAUSE';break
            if pred+export_margin+10>min(R.remaining(),R.preferred_remaining()):
                reason='NEXT_EPOCH_WOULD_EXCEED_BUDGET_OR_TARGET_WINDOW';break
            check_next_slots(next_boundary//700,owned)
            epoch_started=time.monotonic()
            epoch_norm=[];epoch_loss=[]
            for i in range(current,next_boundary):
                R.must(R.remaining()>9,'hard deadline mid-epoch; preserve prior accepted checkpoint')
                tick=time.monotonic()
                rows,flips=A.sampler(ds,i)
                for g in opt.param_groups:g['lr']=g['base_lr']*A.lr_scale(i)
                loss,gn=fit.exact_step(torch,model,crit,opt,rows,'cuda',2,flips,validate=i==current)
                A.typed_ema(torch,ema,params,1-min(.999,(1+i)/(10+i)))
                torch.cuda.synchronize()
                elapsed=time.monotonic()-tick
                series.append(elapsed);epoch_norm.append(float(gn));epoch_loss.append(float(loss))
                j.write(json.dumps(dict(step=i+1,loss=float(loss),grad_before_clip=float(gn),wall_s=elapsed,
                     lrs=[g['lr'] for g in opt.param_groups]),allow_nan=False)+'\n')
            current=next_boundary
            boundary=save_epoch(torch,np,fit,model,opt,ema,current,owned)
            checkpoint_times.append(boundary['checkpoint_s'])
            # Milestone is already sealed independently; reporting cannot roll it back.
            try:
                with (R.OUT/'epochs.jsonl').open('a',buffering=1) as f:
                    f.write(json.dumps(dict(**boundary,lr=[g['lr'] for g in opt.param_groups],loss_mean=statistics.mean(epoch_loss),
                        grad_median=statistics.median(epoch_norm),seconds=time.monotonic()-epoch_started,
                        steady_step_s=statistics.median(series[-128:]),allocated=torch.cuda.max_memory_allocated(),
                        reserved=torch.cuda.max_memory_reserved()),allow_nan=False)+'\n')
            except OSError as e:
                print('epoch summary write failed; continuing after accepted checkpoint',repr(e),flush=True)
            if Path(os.environ['H2X_PAUSE']).is_file():
                reason='REQUESTED_BOUNDARY_PAUSE' if current<R.TARGET else 'E25'
                break
    R.publish(R.OUT/'train-done.json',dict(status='E25_COMPLETE' if current==R.TARGET else 'BOUNDARY_HOLD',
          optimizer_steps=current,planned_target=R.TARGET,reason=reason,latest=boundary,
          steady_s=statistics.median(series[-128:]) if series else None,
          allocated_bytes=torch.cuda.max_memory_allocated(),reserved_bytes=torch.cuda.max_memory_reserved(),
          training_wall_s=time.monotonic()-t0))


if __name__=='__main__':
    a=sys.argv[1:]
    if a[0]=='train':train(a[1])
    elif a[0]=='verify':
        R.must(Path(a[1]).parent.resolve()==R.ART.resolve(),'readback path outside this run')
        actual_read(Path(a[1]),a[2],int(a[3]),Path(a[4]))
    elif a[0]=='cpu-restore':
        actual_read(R.INIT,R.INIT_SHA,R.START_STEP,R.OUT/'cpu-restore.json',restore_cpu=True)
    else:raise SystemExit('bad action')
