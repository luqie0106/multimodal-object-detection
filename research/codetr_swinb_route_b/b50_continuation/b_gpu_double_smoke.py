"""B genuine two-process GPU resume probe. No evaluation or formal schedule."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

from b50_guard import (B, ROOT, INITIAL, GPU_LOCK, B_KERNEL, check, read, sha,
    use_original, legacy_state_contract, numeric_state_checks, rows_for_epoch, order_digest)
from b50_continue import tick

ORIG_NATIVE='8d6cbb8eecae731b3bd973aaf48d8919d8bc5a0ecdfb3900bc982f9bbc251ebc'
ORIG_RESUME='e9d4e5d0e67c7fa5710a42e438696abe5dbf9229d83270cfc5f4c6ddeafb89d5'
ORIG_FIT='c3aecdfa3622784bf5bd24a847d85c8f2c019ba77d8748e9100877288439e5a3'
AUTH='Sentinel_3f13b995dca48191b847c9d40b4e6f05'
EPOCH=11
START=7000
END=7003
RESERVED=int(7.35*(1<<30))
DOSE={'first':2,'second':1}


def live_rng(state,rs):
    import torch
    x=state['rng']
    y=rs.np.random.get_state();ym=(y[0],y[1].tolist(),*y[2:])
    a=torch.cuda.get_rng_state_all()
    if (not torch.equal(torch.get_rng_state(),x['cpu']) or len(a)!=1
        or not torch.equal(a[0],x['cuda'][0]) or random.getstate()!=x['python'] or ym!=x['numpy']):
        raise ValueError('not all four actual RNG states were restored')


def verified_gpu_opt(opt,serialized):
    import torch
    new=opt.state_dict()
    if new['param_groups']!=serialized['param_groups'] or set(new['state'])!=set(serialized['state']):
        raise ValueError('real AdamW CUDA group/order/options/state identity')
    for n,x in serialized['state'].items():
        y=new['state'][n]
        if x.keys()!=y.keys() or any(not y[k].is_cuda or not torch.equal(y[k].detach().cpu(),p)
                                    for k,p in x.items()):
            raise ValueError('real CUDA AdamW state restoration differs at '+str(n))
    return len(new['state'])


def verify_live_model(model,state):
    import torch
    v=model.state_dict()
    if any(not v[k].is_cuda or not torch.equal(v[k].detach().cpu(),p)
           for block in ('active','buffers') for k,p in state[block].items()):
        raise ValueError('real CUDA restored model differs from its admitted serialized state')


def fixture_clock(update):
    return dict(epoch=EPOCH,global_updates=update,next_microbatch=2*(update-START),
                accumulation=2,microbatches_per_epoch=1400,max_updates=END)


def model_identity(mpin,path,rb):
    return dict(official_parent_sha=rb.WEIGHT_SHA,training_labels_sha=rb.ANN_SHA,
        spec_sha=mpin,source_sha=sha(path),kernel_sha=B_KERNEL)


def owned_service(out,mpin,phase):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0' or not os.environ.get('INVOCATION_ID'):
        raise ValueError('isolated CUDA systemd only')
    q=read(check(out/'manifest.json',mpin))
    if q['approval']!=AUTH or q['scope']!='ONE_B_DOUBLE_RESTORE_TRACE_NO_FORMAL_TRAINING':
        raise ValueError('wrong owner command')
    f=os.environ['MMD_TRANSFER_DISPATCH_FD'];pid=os.environ['MMD_TRANSFER_DISPATCH_PID']
    if not os.path.samefile(f'/proc/{pid}/fd/{f}',GPU_LOCK):raise ValueError('not old queue GPU lease')
    with GPU_LOCK.open('r') as lk:
        try:fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:pass
        else:raise ValueError('original scheduler exclusive reservation absent')
    limit=float(os.environ['MMD_TRANSFER_DEADLINE'])
    if limit<=time.monotonic() or limit>time.monotonic()+300:
        raise ValueError('closed cumulative diagnostic budget')
    if phase=='second':
        seal=read(out/'between.json')
        if not(seal['outcome']=='FIRST_EXITED_DRIVER_EMPTY' and not seal['gpu']['apps']):
            raise ValueError('no verified independent process release')
    return q,limit


def run(phase,out,mpin):
    q,deadline=owned_service(out,mpin,phase)
    for name,dg in q['source'].items():check(out/name,dg)
    source=Path(__file__).resolve()
    ft,rb,tp,rs=use_original()
    import torch
    import cv2
    from torch.utils.data import DataLoader
    from types import SimpleNamespace
    for k,n in (('cubin','msda-sm120.cubin'),('shim','fused_msda.py'),('manifest','native-build.json')):
        check(ft.KERNEL/n,ft.KERNEL_SHA[k])
    if ft.KERNEL_SHA['cubin']!=B_KERNEL:raise ValueError('not #147 native operator')
    sys.path.insert(0,str(ft.KERNEL))
    import fused_msda
    if Path(fused_msda.__file__).resolve()!=ft.KERNEL/'fused_msda.py':raise ValueError('wrong CUDA extension')
    torch.set_num_threads(1);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    if torch.cuda.get_device_capability()!=(12,0) or not torch.cuda.is_bf16_supported():
        raise ValueError('expected deployed SM120 BF16')
    torch.cuda.set_per_process_memory_fraction(RESERVED/torch.cuda.get_device_properties(0).total_memory)
    rows,labs=ft.legal_rows()
    order,flip=rows_for_epoch(rows,EPOCH)
    transform=sha(B/'code'/'formal_transfer.py')
    sampler=dict(seed=46,epoch_order_sha=order_digest(rows,EPOCH),transform_sha=transform)
    identity=model_identity(mpin,source,rb)
    if phase=='first':
        p=B/'fit'/'final-resume.pth'
        rr=read(check(B/'fit-release.json',ORIG_FIT))
        o=SimpleNamespace(launch_permit=read(B/'fit.permit.json'),result_meta=rr['resume'])
        state=torch.load(check(p,ORIG_RESUME),map_location='cpu',weights_only=True,mmap=True)
        source_identity=legacy_state_contract(o,state,rows)
        start=START
    else:
        p=out/'temporary-restart.ckpt'
        prev=read(out/'phase-first.json');b=read(out/'between.json')
        if not (prev['outcome']=='PHASE_PASS' and b['first_receipt_sha256']==sha(out/'phase-first.json')
                and prev['temporary_sha256']==b['temporary_sha256'] and prev['end_updates']==START+2):
            raise ValueError('temporary restart from a different invocation')
        state=torch.load(check(p,prev['temporary_sha256']),map_location='cpu',weights_only=True,mmap=True)
        source_identity=identity; start=START+2
        if state['identity']!=identity or state['clock']!=fixture_clock(start) or state['sampler']!=sampler:
            raise ValueError('temporary epoch/optimizer cursor disallows reset or skip')
        if state['scheduler']['policy_sha']!=sha(source):
            raise ValueError('unexpected short saved-boundary scheduler')
    rb.seed_everywhere()
    model,_,_=rb.build(INITIAL/'upstream',INITIAL/'input'/'official.pth','fused_msda')
    replay=tp.set_profile(model,'last_stage')
    model.cuda();opt,_=tp.optimizer(model,'last_stage',fused=True)
    check_state=numeric_state_checks(state,opt,.10)
    if check_state['active_adam_states']!=386 or check_state['adam_state_step_min']!=start or check_state['adam_state_step_max']!=start:
        raise ValueError('actual mature optimizer state does not match original active ages')
    if state['sampler']!=sampler:raise ValueError('actual Train1400 epoch11 order/flip contract')
    clock=state['clock'];lr=state['scheduler']
    if lr['next_global_update']!=start:raise ValueError('actual scheduler cursor')
    rs.restore_values(model,opt,state,source_identity,lambda c,s,k:None)
    opt_matches=verified_gpu_opt(opt,state['optimizer']);verify_live_model(model,state)
    frozen=ft.snapshots(model)
    hook,prec=rb.pin_precision(model)
    rates=list(lr['last_group_lrs'])
    # Saved boundary multiplier only, not the B50 curve -- no hidden training dose or rewarm.
    kwargs=dict(batch_size=1,shuffle=False,num_workers=2,prefetch_factor=1,
                pin_memory=True,collate_fn=ft.singleton)
    ds=ft.Samples(order,labs,flip)
    if phase=='first':
        rs.restore_rng(state,cuda=True);live_rng(state,rs)
        iterator_cpu_origin=torch.get_rng_state().clone()
        feed=iter(DataLoader(ds,**kwargs))
    else:
        iterator_cpu_origin=state['epoch_iterator_cpu_origin']
        # Recreate the worker seed and ordinal. Prefix replay decodes but NEVER trains.
        gen=torch.Generator(device='cpu').set_state(iterator_cpu_origin)
        feed=iter(DataLoader(ds,generator=gen,**kwargs))
        for _ in range(clock['next_microbatch']):next(feed)
        rs.restore_rng(state,cuda=True);live_rng(state,rs)
    del state
    led=[]
    for step in range(start,start+DOSE[phase]):
        t=time.monotonic()
        if t>deadline-25:raise TimeoutError('insufficient safe diagnostic tail')
        if [g['lr'] for g in opt.param_groups]!=rates:raise ValueError('old LR not kept')
        opt.zero_grad(set_to_none=True);losses=[]
        for _ in range(2):
            replay.clear();im,meta,b,l=ft.gpu_inputs(next(feed))
            with torch.autocast('cuda',dtype=torch.bfloat16):
                losses_raw=model.forward_train(im,meta,b,l)
            if not {'loss_cls_aux0','loss_cls_aux1','loss_rpn_cls'}<=losses_raw.keys():
                raise ValueError('native heads changed')
            loss,_=model._parse_losses(losses_raw)
            if loss.dtype!=torch.float32 or not loss.isfinite():raise FloatingPointError('nonfinite FP32 loss')
            (loss/2).backward()
            if len(replay)!=2 or set(replay.values())!={2}:raise ValueError('native checkpoint replay lost')
            losses.append(float(loss.detach()));del im,meta,b,l,losses_raw,loss
        gn=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],.1,error_if_nonfinite=True)
        if not gn.isfinite() or gn<=0:raise ValueError('no finite global gradient')
        group_witness=[]
        for g in opt.param_groups:
            available=[p for p in g['params'] if p.grad is not None]
            if not available:raise ValueError('missing group gradient')
            p=max(available,key=lambda x:float(x.grad.detach().norm()))
            i=p.grad.detach().reshape(-1).abs().topk(min(8,p.numel())).indices
            group_witness.append((p,i,p.detach().reshape(-1)[i].clone()))
        opt.step();torch.cuda.synchronize()
        moves=[int(torch.count_nonzero(p.detach().reshape(-1)[i]!=before)) for p,i,before in group_witness]
        if not all(moves) or ft.snapshots(model)!=frozen:
            raise ValueError('mutation of frozen weights or real AdamW update not observed in group')
        state_steps=[int(x['step'].item()) for x in opt.state.values()]
        if len(state_steps)!=386 or min(state_steps)!=step+1 or max(state_steps)!=step+1:
            raise ValueError('real AdamW ages did not follow continuation clock')
        used=torch.cuda.max_memory_reserved()
        if used>RESERVED or time.monotonic()>deadline-12:
            raise TimeoutError('approved native resource boundary')
        led.append(dict(update=step+1,seconds=time.monotonic()-t,losses=losses,gradient=float(gn),
               group_witness_changed=moves,adam_states=len(state_steps),lr=list(rates),reserve_bytes=used,
               allocated_bytes=torch.cuda.max_memory_allocated()))
    if fused_msda.COUNTS.get('cpu_reference',0) or not fused_msda.COUNTS.get('fused_forward') or not fused_msda.COUNTS.get('fused_backward'):
        raise ValueError('true SM120 launch not evidenced without fallback')
    final=start+DOSE[phase]
    # Python process owns worker lifetime; explicitly clean prefetched workers before release proof.
    del feed,ds
    t_sha=None
    if phase=='first':
        temp=out/'temporary-restart.ckpt'
        if time.monotonic()>deadline-55:raise TimeoutError('cannot commit a near-deadline restart checkpoint')
        sched=dict(policy_sha=sha(source),next_global_update=final,last_group_lrs=rates)
        x=rs.pack(model,opt,identity,fixture_clock(final),sampler,sched,cuda=True)
        x['epoch_iterator_cpu_origin']=iterator_cpu_origin
        rs.atomic_save(x,temp)
        if temp.stat().st_size>1<<30:raise ValueError('temporary sidecar exceeds disk budget')
        t_sha=sha(temp)
    tick(out/f'phase-{phase}.json',dict(outcome='PHASE_PASS',phase=phase,start_updates=start,
         end_updates=final,next_microbatch=2*(final-START),saved_boundary_lr_only=True,
         original_resume_sha256=ORIG_RESUME,original_native_sha256=ORIG_NATIVE,loaded_CUDA_rng=True,
         loaded_Python_NumPy_Torch_CPU_rng=True,checked_active_model_buffers=True,loaded_adam_identical=opt_matches,
         epoch=EPOCH,train_order_sha256=sampler['epoch_order_sha'],temporary_sha256=t_sha,
         temporary_bytes=(out/'temporary-restart.ckpt').stat().st_size,recorded_steps=led,
         native_dispatch=dict(fused_msda.COUNTS),pinned_cubin=B_KERNEL,systemd_invocation=os.environ['INVOCATION_ID'],
         h600=False,test1000=False,fit_clock_advanced=False,scientific_AP_measured=False))

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('phase',choices=DOSE);a.add_argument('out',type=Path);a.add_argument('manifest_pin')
    v=a.parse_args();run(v.phase,v.out,v.manifest_pin)
