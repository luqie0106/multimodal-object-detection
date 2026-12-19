"""Independent continuation runner. No permit, queue launcher or CUDA work supplied."""
import argparse,ctypes,fcntl,json,math,os,re,shutil,stat,sys,time,uuid
from pathlib import Path
from b50_guard import (B,ROOT,INITIAL,B_KERNEL,GPU_LOCK,check,read,sha,terminal,
                     use_original,clock,order_digest,rows_for_epoch,
                     STEPS_PER_EPOCH,END_STEP,legacy_state_contract,numeric_state_checks)

TODAY_B_APPROVALS={
    'Sentinel_bcdaffc3f99c81918487e4563cc89e9d','Sentinel_f6f84dffc7088191a5074f0ba501a7d0',
    'Sentinel_410363bb54f8819181842a1457caf227','Sentinel_c1474bf304c081919a74061fc23b554a',
    'Sentinel_904082f1b8948191b8000f3eeac7df89',
}
PROFILE='last_stage'; G=1<<30
TRAIN_GPU_LIMIT=30000
HARD_RES=int(7.35*G)


def fraction(global_update):
    if not 7000<=global_update<END_STEP:raise ValueError('outside independent, approved extension clock')
    k=global_update-7000
    return .10+.40*k/700 if k<=700 else .10+.20*(1+math.cos(math.pi*(k-700)/(27999-700)))


def tick(path,obj,*,replace=False):
    p=Path(path); q=p.with_name('.'+p.name+'.part')
    if p.exists() and not replace:raise FileExistsError(p)
    with q.open('x') as f:
        json.dump(obj,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    if replace:
        os.replace(q,p)  # progress.json is intentionally mutable
    else:
        os.link(q,p)  # no overwrite, including a collision after the check
        q.unlink()
    fd=os.open(p.parent,os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)


def segment_approval(path,digest,out):
    p=read(check(path,digest))
    if p['scope']!='MMD_B50_CONTINUATION_SEPARATELY_AUTHORIZED' or p['profile']!=PROFILE:
        raise ValueError('unrecognized scope')
    u=p['owner_approval']
    if not re.fullmatch('Sentinel_[a-f0-9]{32}',u) or u in TODAY_B_APPROVALS:
        raise ValueError('existing first-10/test approvals cannot authorize continuation')
    if p['original_b10_fit_release_sha256']!=sha(B/'fit-release.json'):
        raise ValueError('not the admitted actual B10')
    here=Path(__file__).resolve()
    if p['runner_sha256']!=sha(here) or p['guard_sha256']!=sha(here.with_name('b50_guard.py')):
        raise ValueError('independent frozen continuation code differs')
    out=out.resolve()
    if (str(out)!=p['output'] or not out.is_relative_to(ROOT/'runs/research')
        or out.is_relative_to(B) or out.is_relative_to(INITIAL)):
        raise ValueError('need separate new output directory, never overwrite #147')
    start,target=p['prior_epoch'],p['target_epoch']
    if (start,target) not in ((10,20),(20,30),(30,40),(40,50)) or p['max_updates']!=END_STEP:
        raise ValueError('one fixed 10-epoch segment of planned 28,000 extra updates')
    if not 0<p['segment_gpu_seconds']<=TRAIN_GPU_LIMIT or not 0<=p['previous_total_gpu_seconds']<TRAIN_GPU_LIMIT:
        raise ValueError('bad cumulative training clock')
    if p['segment_gpu_seconds']+p['previous_total_gpu_seconds']>TRAIN_GPU_LIMIT:
        raise ValueError('over cumulative training GPU allowance')
    if not 0<p['reserved_cap_bytes']<=HARD_RES or not 0<p['disk_cap_bytes']<=8*G:
        raise ValueError('authorized caps not met')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0' or not os.environ.get('INVOCATION_ID'):
        raise ValueError('needs separately provisioned exact CUDA systemd process, not shell')
    f=int(os.environ['MMD_TRANSFER_DISPATCH_FD']);pid=int(os.environ['MMD_TRANSFER_DISPATCH_PID'])
    if not os.path.samefile(f'/proc/{pid}/fd/{f}',GPU_LOCK):raise ValueError('not existing shared TX GPU lease')
    with GPU_LOCK.open('a+') as lk:
        try:fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:pass
        else:raise ValueError('the dispatch does not own the sole GPU lease')
    deadline=float(os.environ['MMD_TRANSFER_DEADLINE'])
    if not 0<deadline-time.monotonic()<=p['segment_gpu_seconds']:
        raise ValueError('invalid admitted phase runtime cap')
    return p,out,deadline


def new_identity(permit,rb,old_transform):
    here=Path(__file__).resolve()
    return dict(official_parent_sha=rb.WEIGHT_SHA,training_labels_sha=rb.ANN_SHA,
                spec_sha=permit['continuation_protocol_sha256'],source_sha=sha(here),kernel_sha=B_KERNEL)


def human_output_dir(out):
    if out.exists():raise FileExistsError('refuse overwrite existing continuation')
    out.mkdir(parents=True,exist_ok=False)
    if shutil.disk_usage(out).free<2*G:
        raise ValueError('less than one complete checkpoint pair + margin on actual device')


def latest_payload(p,b10,fp,signed_identity,rows,rs):
    import torch
    if p['prior_epoch']==10:
        if p['prior_checkpoint_sha256']!=b10.result_meta['sha256']:
            raise ValueError('does not consume exact B10 actual resume state')
        st=torch.load(b10.resume,map_location='cpu',mmap=True,weights_only=True)
        return st,legacy_state_contract(b10,st,rows),True
    prior=Path(p['prior_checkpoint']).resolve(strict=True)
    if not prior.is_relative_to(ROOT/'runs/research') or prior.is_relative_to(B):
        raise ValueError('prior milestone must belong to proved isolated continuation')
    rec=read(check(prior.parent/'manifest.json',p['prior_manifest_sha256']))
    if rec['completed_epoch']!=p['prior_epoch'] or rec['ckpt_sha256']!=p['prior_checkpoint_sha256']:
        raise ValueError('prior approved milestone contract differs')
    st=torch.load(check(prior,p['prior_checkpoint_sha256']),map_location='cpu',mmap=True,weights_only=True)
    if st['clock']!=clock(p['prior_epoch']) or st['identity']!=signed_identity or st['completed_epoch']!=p['prior_epoch']:
        raise ValueError('incomplete milestone or clock drift')
    model_state=st.pop('model_full')
    st['active']={k:v for k,v in model_state.items() if k in {n for g in st['group_names'] for n in g}}
    st['buffers']={k:v for k,v in model_state.items() if k in st['buffer_names']}
    return st,signed_identity,False


def _checkpoint_slot_is_clear(fd, *, ignore=None):
    # Ignore only actual diagnostics (never symlinks or directories) and the
    # caller's own pending directory immediately before publishing.
    for name in os.listdir(fd):
        if name==ignore:
            continue
        diagnostic=name in ('restored.json','progress.json') or re.fullmatch(r'epoch-[0-9]{2}-log\.json',name)
        if not diagnostic or not stat.S_ISREG(os.stat(name,dir_fd=fd,follow_symlinks=False).st_mode):
            raise FileExistsError('refuse checkpoint write into occupied block: '+name)


def _publish_checkpoint(fd, staged, final):
    # os.rename() is unsafe here: on Linux, it replaces an existing empty
    # directory. All real releases are on Linux; unsupported filesystems or
    # libc fail closed, with no overwrite-capable fallback.
    rename=getattr(ctypes.CDLL(None,use_errno=True),'renameat2',None)
    if rename is None:
        raise OSError('checkpoint publishing needs renameat2(RENAME_NOREPLACE)')
    rename.argtypes=(ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint)
    rename.restype=ctypes.c_int
    if rename(fd,os.fsencode(staged),fd,os.fsencode(final),1):  # RENAME_NOREPLACE
        e=ctypes.get_errno()
        raise OSError(e,os.strerror(e),final)


def _write_private_torch_file(torch, obj, p):
    # The enclosing directory is still unpublished. O_EXCL avoids replacing
    # even a stray artifact inside it, and a partial write stays unsealed.
    with p.open('xb') as f:
        torch.save(obj,f);f.flush();os.fsync(f.fileno())


def save_pair(out,epoch,model,opt,identity,ft,rs,rows,moment_digest,counters,guards):
    import torch
    fd=os.open(out,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        _checkpoint_slot_is_clear(fd)
        if guards['deadline']-time.monotonic()<45:
            raise TimeoutError('too near cap for safely sealed checkpoint pair')
        pending=f'.epoch-{epoch:02d}.pending-{uuid.uuid4().hex[:8]}'
        os.mkdir(pending,mode=0o700,dir_fd=fd)
        d=out/pending
        grad_clock=clock(epoch)
        src=sha(B/'code'/'formal_transfer.py')
        s=dict(seed=46,epoch_order_sha=order_digest(rows,epoch+1),transform_sha=src)
        lr=dict(policy_sha=sha(Path(__file__)),next_global_update=grad_clock['global_updates'],last_group_lrs=[x['lr'] for x in opt.param_groups])
        state=rs.pack(model,opt,identity,grad_clock,s,lr,cuda=True)
        state['buffer_names']=list(state.pop('buffers'));state.pop('active')
        state['model_full']={k:v.detach().cpu() for k,v in model.state_dict().items()}
        state['completed_epoch']=epoch
        state['source_checkpoint_sha256']=moment_digest
        state['scheduler_expression']='B50 absolute continuous rate(.10→.50 over 700 then cosine .10 at 34999)'
        ck=d/'resume-full.ckpt'; native=d/'native.pth'
        _write_private_torch_file(torch,state,ck)
        _write_private_torch_file(torch,state['model_full'],native)
        total=sum(x.stat().st_size for x in out.rglob('*') if x.is_file())
        if total>guards['disk_cap'] or time.monotonic()>guards['deadline']-6:
            raise TimeoutError('phase exceeded resource envelope; do not publish pending checkpoint')
        manifest=dict(completed_epoch=epoch,updates=epoch*STEPS_PER_EPOCH,ckpt_sha256=sha(ck),pth_sha256=sha(native),
                      ckpt_bytes=ck.stat().st_size,pth_bytes=native.stat().st_size,original_b10_native_immutable=True,
                      single_endpoint_only=True,scope='SAME_FROZEN_STAGES_REAL_RESUME',previous_checkpoint=moment_digest,
                      monitor=counters,test1000_read=False,h600_read=False)
        tick(d/'manifest.json',manifest)  # fsyncs manifest and staged directory
        if time.monotonic()>guards['deadline']-6:
            raise TimeoutError('phase deadline crossed while hashing; retain unpublished checkpoint')
        final=f'epoch-{epoch:02d}'
        # Detect any other checkpoint artifact that arrived during the write.
        # Ignore only our own pending directory in this second check.
        _checkpoint_slot_is_clear(fd,ignore=pending)
        _publish_checkpoint(fd,pending,final)
        os.fsync(fd)
        return manifest
    finally:
        os.close(fd)


def resume_and_fit(a):
    p,out,dl=segment_approval(a.permit,a.permit_sha256,a.out)
    m,status=terminal()
    if m is None:raise ValueError('no immutable B10 to resume: '+status)
    ft,rb,tp,rs=use_original()
    import torch
    from torch.utils.data import DataLoader
    import cv2
    for kind,name in (('cubin','msda-sm120.cubin'),('shim','fused_msda.py'),('manifest','native-build.json')):
        check(ft.KERNEL/name,ft.KERNEL_SHA[kind])
    if ft.KERNEL_SHA['cubin']!=B_KERNEL:raise ValueError('not the real #147-certified kernel')
    sys.path.insert(0,str(ft.KERNEL))
    import fused_msda
    if Path(fused_msda.__file__).resolve()!=ft.KERNEL/'fused_msda.py':raise ValueError('wrong production MSDA backend')
    torch.set_num_threads(1);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    if torch.cuda.get_device_capability()!=(12,0) or not torch.cuda.is_bf16_supported():
        raise ValueError('original RTX5050/SM120 BF16 required')
    torch.cuda.set_per_process_memory_fraction(p['reserved_cap_bytes']/torch.cuda.get_device_properties(0).total_memory)
    epoch0=p['prior_epoch'];target=p['target_epoch']
    rows,labels=ft.legal_rows()
    native_src=sha(B/'code'/'formal_transfer.py')
    ident=new_identity(p,rb,native_src);rs.checked_identity(ident)
    state,earlier_identity,old=latest_payload(p,m,ft,ident,rows,rs)
    if state['sampler']!={'seed':46,'epoch_order_sha':order_digest(rows,epoch0+1),'transform_sha':native_src}:
        raise ValueError('epoch boundary dataset/augmentation drift')
    if not old and state['scheduler']['policy_sha']!=sha(Path(__file__)):
        raise ValueError('cannot change already approved continuation LR policy')
    rb.seed_everywhere()
    model,_,_=rb.build(INITIAL/'upstream',INITIAL/'input'/'official.pth','fused_msda')
    replay=tp.set_profile(model,PROFILE)
    # Restore against exact original FP32 model, then bound real optimizer on GPU;
    # optimizer loading hooks cast CPU moments to its actual parameter devices.
    model.cuda()
    opt,mem=tp.optimizer(model,PROFILE,fused=True)
    lo=.10 if old else fraction(epoch0*STEPS_PER_EPOCH-1)
    state_meta=numeric_state_checks(state,opt,lo)
    rs.restore_values(model,opt,state,earlier_identity,lambda c,s,k:None)
    frozen=ft.snapshots(model)
    hook,counts=rb.pin_precision(model)
    human_output_dir(out)
    step=epoch0*STEPS_PER_EPOCH; t0=time.monotonic()
    tick(out/'restored.json',dict(prior_epoch=epoch0,global_update=step,prior_sha256=p['prior_checkpoint_sha256'],
                 old_b10_sha256=m.result_meta['sha256'],rng_slots=sorted(state['rng']),state_meta=state_meta,
                 exact_model_profile=PROFILE,diagnostic='restored_without_optimizer_reset'))
    rs.restore_rng(state,cuda=True)
    del state
    for epoch in range(epoch0+1,target+1):
        ordinal,flip=rows_for_epoch(rows,epoch)
        if len({r['id'] for r in ordinal})!=1400:
            raise ValueError('not exactly one legal Train1400 epoch')
        d=DataLoader(ft.Samples(ordinal,labels,flip),batch_size=1,num_workers=2,prefetch_factor=1,
                     pin_memory=True,shuffle=False,collate_fn=ft.singleton)
        feed=iter(d); start=time.monotonic()
        for j in range(STEPS_PER_EPOCH):
            if time.monotonic()>dl-55 or torch.cuda.max_memory_reserved()>p['reserved_cap_bytes']:
                raise TimeoutError('bounded RTX5050 segment resource stop')
            opt.zero_grad(set_to_none=True)
            for group in opt.param_groups:group['lr']=group['initial_lr']*fraction(step)
            for _ in range(2):
                replay.clear()
                im,met,b,l=ft.gpu_inputs(next(feed))
                with torch.autocast('cuda',dtype=torch.bfloat16):parts=model.forward_train(im,met,b,l)
                if not {'loss_cls_aux0','loss_cls_aux1','loss_rpn_cls'}<=parts.keys():
                    raise ValueError('one original native branch absent')
                loss,_=model._parse_losses(parts)
                if loss.dtype!=torch.float32 or not loss.isfinite():raise FloatingPointError('FP32 loss bad')
                (loss/2).backward()
                if len(replay)!=2 or set(replay.values())!={2}:raise ValueError('last-stage native checkpoint replay lost')
                last_loss=float(loss.detach());del im,met,b,l,parts,loss
            g=torch.nn.utils.clip_grad_norm_([x for x in model.parameters() if x.requires_grad],.1,error_if_nonfinite=True)
            if not g.isfinite() or g<=0:raise FloatingPointError('invalid model gradient at resume')
            if step<epoch0*STEPS_PER_EPOCH+2 and not any(x.grad is not None and bool(torch.any(x.grad!=0))
                              for n,x in model.named_parameters() if n.startswith('backbone.layers.3.')):
                raise ValueError('true last-stage gradients did not resume')
            opt.step()
            if ft.snapshots(model)!=frozen:raise ValueError('frozen original parameter updated')
            step+=1
            if j%25==0 or j+1==STEPS_PER_EPOCH:
                torch.cuda.synchronize()
                tick(out/'progress.json',dict(epoch=epoch,update=step,loss=last_loss,grad=float(g),
                     wall_seconds=time.monotonic()-t0,epoch_step_seconds=(time.monotonic()-start)/(j+1),
                     peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
                     dispatch=dict(fused_msda.COUNTS)),replace=True)
        if step!=epoch*STEPS_PER_EPOCH:raise ValueError('wrong continuous optimizer clock')
        reserve=1.15*(time.monotonic()-start)/STEPS_PER_EPOCH*((target-epoch)*STEPS_PER_EPOCH)+45
        if deadline_left(dl)<reserve:raise TimeoutError('empirical segment projection no longer fits hard cap')
        tick(out/f'epoch-{epoch:02d}-log.json',dict(epoch=epoch,global_updates=step,images=1400,
             epoch_wall=time.monotonic()-start,sha_order=order_digest(rows,epoch),peak_reserved=torch.cuda.max_memory_reserved()))
    torch.cuda.synchronize()
    ops=dict(fused_msda.COUNTS)
    if ops.get('cpu_reference',0) or not ops.get('fused_forward') or not ops.get('fused_backward'):
        raise ValueError('true fused path lost')
    result=save_pair(out,target,model,opt,ident,ft,rs,rows,p['prior_checkpoint_sha256'],
          dict(wall=time.monotonic()-t0,peak_reserved=torch.cuda.max_memory_reserved(),kernel=ops,adam=state_meta),
          dict(deadline=dl,disk_cap=p['disk_cap_bytes']))
    tick(out/'complete.json',result)


def deadline_left(deadline):return deadline-time.monotonic()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['fit-approved-block'])
    p.add_argument('permit',type=Path);p.add_argument('permit_sha256');p.add_argument('out',type=Path)
    resume_and_fit(p.parse_args())
