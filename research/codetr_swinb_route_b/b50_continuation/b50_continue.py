"""Independent continuation runner. No permit, queue launcher or CUDA work supplied."""
import argparse,ctypes,fcntl,hashlib,json,math,os,re,shutil,stat,subprocess,sys,time,uuid
from pathlib import Path
from b50_guard import (B,ROOT,INITIAL,B_KERNEL,GPU_LOCK,check,read,sha,terminal,
                     use_original,clock,order_digest,rows_for_epoch,
                     STEPS_PER_EPOCH,END_STEP,legacy_state_contract,numeric_state_checks,check_rng_layout)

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
    with os.fdopen(os.open(q,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600),'w') as f:
        json.dump(obj,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
        created=os.fstat(f.fileno())
    if replace:
        os.replace(q,p)  # progress.json is intentionally mutable
    else:
        os.link(q,p)  # no overwrite, including a collision after the check
        q.unlink()
    fd=os.open(p.parent,os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
    return (created.st_dev,created.st_ino)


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
        or out.is_relative_to(B) or out.is_relative_to(INITIAL)
        or out.is_relative_to(ROOT/'runs/research/astra-codetr-swinb-b50-continue-20261218a')):
        raise ValueError('need separate new output directory, never overwrite #147')
    start,target=p['prior_epoch'],p['target_epoch']
    rolling=p.get('prior_kind')=='sealed_rolling_resume'
    from b_epoch_hold import EpochControl
    EpochControl(out.parent/'epoch-control',p)  # pins the same one-attempt identity even at CUDA admission
    check(here.with_name('b_epoch_readback.py'),p['boundary_reader_sha256'])
    exact_block=(start,target) in ((10,20),(20,30),(30,40),(40,50))
    in_block=(target in (20,30,40,50) and target-10<start<target)
    if (p.get('checkpoint_policy')!='B50_ATOMIC_EVERY_COMPLETED_EPOCH_V1'
        or p.get('prior_kind') not in ('sealed_rolling_resume','sealed_ordinary_boundary')
        or not ((in_block or (exact_block and start>10)) if rolling else exact_block) or p['max_updates']!=END_STEP):
        raise ValueError('fixed 10-epoch block or an explicitly signed partial-block rolling boundary')
    if rolling and not all(re.fullmatch('[a-f0-9]{64}',p.get(k,'')) for k in
                           ('prior_checkpoint_sha256','prior_rolling_release_sha256','prior_readback_sha256','prior_fit_permit_sha256')):
        raise ValueError('missing independent prior rolling file and stopped systemd release pins')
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
    prior=Path(p['prior_checkpoint'])
    if not prior.is_absolute() or prior.is_symlink():raise ValueError('require independently pinned regular prior checkpoint')
    prior=prior.resolve(strict=True)
    if not prior.is_relative_to(ROOT/'runs/research') or prior.is_relative_to(B):
        raise ValueError('prior milestone must belong to proved isolated continuation')
    if p.get('prior_kind')=='sealed_rolling_resume':
        if prior.name!='latest.ckpt' or prior.parent==Path(p['output']).resolve():
            raise ValueError('recovery must read the pinned prior latest in its own stopped run')
        block=prior.parent.parent
        source=read(check(block/'fit-release.json',p['prior_rolling_release_sha256']))
        from b_epoch_hold import STOP,released_hold,released_window
        from b_day_window import WINDOW_STOP
        if (source.get('outcome') not in (STOP,WINDOW_STOP,'ENGINEERING_OR_RESOURCE_STOP','B50_EXACT_BLOCK_AND_SAFE_RELEASE')
            or source.get('gpu_released') is not True or type(source.get('exit_code')) is not int
            or not (source.get('invocation') or {}).get('invocation')):
            raise ValueError('prior rolling source lacks a pinned stopped systemd release')
        prev=read(check(block/'fit.permit.json',p['prior_fit_permit_sha256']))
        if (prev['task_id']==p['task_id'] or prev['run_token']==p['run_token']
            or prev['recipe_sha256']!=p['recipe_sha256'] or prev['owner_approval']==p['owner_approval']
            or prev['runner_sha256']!=p['runner_sha256'] or prev['boundary_reader_sha256']!=p['boundary_reader_sha256']
            or p['previous_total_gpu_seconds']<source['actual_gpu_lock_s']):
            raise ValueError('fresh authority with cumulative resource accounting required for continuation')
        r=read(check(block/'epoch-control'/'verified'/f"epoch-{p['prior_epoch']:02d}.json",p['prior_readback_sha256']))
        if (r['outcome']!='INDEPENDENT_EPOCH_CPU_LOAD_VERIFIED' or r['epoch']!=p['prior_epoch']
            or r['absolute_update']!=p['prior_epoch']*STEPS_PER_EPOCH
            or r['checkpoint_sha256']!=p['prior_checkpoint_sha256'] or r['fit_invocation']!=source['invocation']['invocation']
            or r['task_id']!=prev['task_id'] or r['run_token']!=prev['run_token']
            or r['reader_sha256']!=prev['boundary_reader_sha256']):
            raise ValueError('need independently loaded exact last rolling checkpoint from that fit invocation')
        if source.get('outcome') in (STOP,WINDOW_STOP):
            z=released_hold(block,prev) if source['outcome']==STOP else released_window(block,prev)
            if z is None or z['epoch']!=p['prior_epoch'] or z['compact_sha256']!=p['prior_checkpoint_sha256']:
                raise ValueError('not the actual saved intentional boundary')
        q=check(prior,p['prior_checkpoint_sha256'])
        i=q.lstat()
        if [i.st_dev,i.st_ino,i.st_size,i.st_mtime_ns]!=r['stamp']:
            raise ValueError('prior independently loaded checkpoint inode differs')
        st=torch.load(q,map_location='cpu',mmap=True,weights_only=True)
        validate_rolling(st,signed_identity,p['prior_epoch'],rows,sha(B/'code'/'formal_transfer.py'))
        if st['rolling']['kind']=='full_final_endpoint':
            if p['prior_epoch']!=prev['target_epoch'] or source.get('epoch')!=p['prior_epoch']:
                raise ValueError('full rolling checkpoint is not the prior block terminal')
            model_state=st.pop('model_full')
            st['active']={k:v for k,v in model_state.items() if k in {n for g in st['group_names'] for n in g}}
            st['buffers']={k:v for k,v in model_state.items() if k in st['buffer_names']}
        return st,signed_identity,False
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


def _admission_stamp(fd,name):
    # A checked record is a small, regular, single-link file. Bind both the
    # observed inode and contents to this one driver's successful tick().
    with os.fdopen(os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=fd),'rb') as f:
        before=os.fstat(f.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_nlink!=1 or not 0<before.st_size<=16384:
            raise ValueError('unowned checkpoint admission sidecar: '+name)
        r=f.read(16385)
        after=os.fstat(f.fileno())
        t=lambda q:(q.st_dev,q.st_ino,q.st_size,q.st_mtime_ns,q.st_ctime_ns,q.st_nlink)
        if t(before)!=t(after) or len(r)!=before.st_size:
            raise ValueError('checkpoint admission sidecar changed while reading: '+name)
        return (*t(after),hashlib.sha256(r).hexdigest())


def _write_day_admission(out,record,owned,*,completed_epoch=None):
    if completed_epoch is None:
        name='first-epoch-admission.json'
    else:
        if type(completed_epoch) is not int or not 11<=completed_epoch<20 or record['next_epoch']!=completed_epoch+1:
            raise ValueError('not this real completed epoch admission')
        name=f'epoch-{completed_epoch:02d}-next-admission.json'
    if name in owned:raise FileExistsError('duplicate checkpoint admission receipt '+name)
    written=tick(out/name,record)
    digest=hashlib.sha256((json.dumps(record,indent=2,allow_nan=False)+'\n').encode()).hexdigest()
    fd=os.open(out,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        observed=_admission_stamp(fd,name)
        if observed[:2]!=written or observed[-1]!=digest:
            raise ValueError('checkpoint admission file is not the sidecar just published: '+name)
        owned[name]=observed
    finally:os.close(fd)


def _checkpoint_slot_is_clear(fd, *, ignore=None,allow_latest=False,day_admission=None):
    # Ignore only actual diagnostics (never symlinks or directories) and the
    # caller's own pending directory immediately before publishing.
    owned={} if day_admission is None else day_admission
    seen=set()
    for name in os.listdir(fd):
        if name==ignore:
            continue
        if name in owned:
            if (name!='first-epoch-admission.json' and not re.fullmatch(r'epoch-1[1-9]-next-admission\.json',name)
                    or _admission_stamp(fd,name)!=owned[name]):
                raise FileExistsError('refuse replaced/foreign checkpoint admission sidecar: '+name)
            seen.add(name)
            continue
        diagnostic=(allow_latest and name=='latest.ckpt') or name in ('restored.json','progress.json') or re.fullmatch(r'epoch-[0-9]{2}-log\.json',name)
        if not diagnostic or not stat.S_ISREG(os.stat(name,dir_fd=fd,follow_symlinks=False).st_mode):
            raise FileExistsError('refuse checkpoint write into occupied block: '+name)
    if seen!=set(owned):raise FileNotFoundError('checkpoint admission sidecar disappeared')


def _before_day_epoch(out,owned,*,previous=None):
    # Stop immediately on a rogue fit-directory entry, not at the end of the
    # next 700-update epoch. The writer also rechecks the exact same contract.
    fd=os.open(out,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        _checkpoint_slot_is_clear(fd,allow_latest=previous is not None,day_admission=owned)
        if previous is not None:
            p=os.stat('latest.ckpt',dir_fd=fd,follow_symlinks=False)
            if [p.st_dev,p.st_ino,p.st_size,p.st_mtime_ns]!=previous['stamp']:
                raise ValueError('existing latest changed before next epoch')
    finally:os.close(fd)


def _rename_flags(fd, staged, final, flag):
    # os.rename() is unsafe here: on Linux, it replaces an existing empty
    # directory. All real releases are on Linux; unsupported filesystems or
    # libc fail closed, with no overwrite-capable fallback.
    rename=getattr(ctypes.CDLL(None,use_errno=True),'renameat2',None)
    if rename is None:
        raise OSError('checkpoint publishing needs renameat2(RENAME_NOREPLACE/RENAME_EXCHANGE)')
    rename.argtypes=(ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint)
    rename.restype=ctypes.c_int
    if rename(fd,os.fsencode(staged),fd,os.fsencode(final),flag):
        e=ctypes.get_errno()
        raise OSError(e,os.strerror(e),final)


def _publish_checkpoint(fd, staged, final):
    _rename_flags(fd,staged,final,1)  # RENAME_NOREPLACE


def disk_bytes(path):
    # Hard links to the final full resume do not occupy a second copy.
    unique={}
    for p in path.rglob('*'):
        x=p.lstat()
        if stat.S_ISREG(x.st_mode):unique[(x.st_dev,x.st_ino)]=x.st_size
    return sum(unique.values())


def _write_private_torch_file(torch, obj, p, *, headroom=None):
    # The enclosing directory is still unpublished. O_EXCL avoids replacing
    # even a stray artifact inside it, and a partial write stays unsealed.
    class Bounded:
        def __init__(self,f,cap):self.f=f;self.left=cap;self.name=f.name
        def write(self,buf):
            if len(buf)>self.left:raise OSError('checkpoint serialization would exceed remaining disk envelope')
            n=self.f.write(buf)
            if n!=len(buf):raise OSError('checkpoint short write')
            self.left-=n
            return n
        def flush(self):return self.f.flush()
    if headroom is not None and headroom<=0:raise OSError('no remaining checkpoint disk envelope')
    with p.open('xb') as f:
        torch.save(obj,f if headroom is None else Bounded(f,headroom))
        f.flush();os.fsync(f.fileno())


def _roll_context(epoch, rows, transform, opt):
    grad_clock=clock(epoch)
    sampler=dict(seed=46,epoch_order_sha=order_digest(rows,epoch+1),transform_sha=transform)
    lr=dict(policy_sha=sha(Path(__file__)),next_global_update=grad_clock['global_updates'],
            last_group_lrs=[g['lr'] for g in opt.param_groups])
    return grad_clock,sampler,lr


def validate_rolling(st, ident, epoch, rows, transform, *, require_cuda=True):
    import torch
    a=st['rolling']; r=st['rng']; lr=st['scheduler']
    groups=st['optimizer']['param_groups']
    if (st['schema']!='b10-compact-resume-v1' or st['identity']!=ident
        or st['clock']!=clock(epoch) or st['completed_epoch']!=epoch
        or st['sampler']!={'seed':46,'epoch_order_sha':order_digest(rows,epoch+1),'transform_sha':transform}
        or lr['policy_sha']!=sha(Path(__file__)) or lr['next_global_update']!=epoch*STEPS_PER_EPOCH
        or lr['last_group_lrs']!=[g['lr'] for g in groups]
        or a.get('epoch')!=epoch or a.get('ema')!='DISABLED_ORIGINAL'
        or a.get('scaler')!='DISABLED_ORIGINAL_BF16' or a.get('pending_accumulation')!=0
        or not re.fullmatch('[a-f0-9]{64}',st['source_checkpoint_sha256'])
        or not re.fullmatch('[a-f0-9]{64}',st['frozen_fingerprint'])):
        raise ValueError('rolling epoch, identity or absolute training-state contract differs')
    if not all(g['lr']==g['initial_lr']*fraction(epoch*STEPS_PER_EPOCH-1) for g in groups):
        raise ValueError('serialized AdamW group scheduler is not the fixed continuity point')
    if require_cuda:check_rng_layout(r)
    if (not isinstance(r['python'],tuple) or len(r['python'])!=3
        or len(r['numpy'])!=5 or r['numpy'][0]!='MT19937' or len(r['numpy'][1])!=624
        or not torch.is_tensor(r['cpu']) or r['cpu'].dtype!=torch.uint8
        or r['cpu'].device.type!='cpu'):
        raise ValueError('incomplete Python/NumPy/Torch RNG state')
    names=st['group_names']
    if len(names)!=len(groups) or any(len(g['params'])!=len(n) for g,n in zip(groups,names)):
        raise ValueError('AdamW groups do not bind original live parameter identities')
    table={i:n for g,nn in zip(groups,names) for i,n in zip(g['params'],nn)}
    if len(table)!=sum(len(n) for n in names) or len(set(table.values()))!=len(table):
        raise ValueError('non-bijective optimizer parameter mapping')
    if a['kind']=='compact_reconstructable':
        model=st['active']
        if 'model_full' in st or set(model)!=set(table.values()) or set(model)&set(st['buffers']):
            raise ValueError('rolling active/buffer state not complete')
        tensors={**model,**st['buffers']}
    elif a['kind']=='full_final_endpoint':
        model=st['model_full']
        if not set(table.values())<=set(model) or not set(st['buffer_names'])<=set(model):
            raise ValueError('rolling final full model state not complete')
        tensors=dict(model)
    else:raise ValueError('unknown rolling checkpoint representation')
    mo=st['optimizer']['state']
    if not mo or not set(mo)<=set(table):raise ValueError('no real AdamW moments')
    for i,v in mo.items():
        if set(v)!={'step','exp_avg','exp_avg_sq'} or v['step'].numel()!=1:
            raise ValueError('incomplete AdamW step/moments')
        u=v['step'].item()
        if not 1<=u<=st['clock']['global_updates'] or int(u)!=u:
            raise ValueError('AdamW step out of range')
        for key in ('exp_avg','exp_avg_sq'):
            t=v[key]
            if t.shape!=model[table[i]].shape or t.dtype!=torch.float32:
                raise ValueError('AdamW shape/dtype drift')
            tensors[(i,key)]=t
    for v in tensors.values():
        if not torch.is_tensor(v) or v.device.type!='cpu':
            raise ValueError('checkpoint includes a non-CPU tensor entry')
        if v.is_floating_point() and not torch.isfinite(v).all().item():
            raise ValueError('checkpoint includes non-finite tensor values')
    return a


def _publish_latest(fd,pending,had_old):
    # Exchange atomically so the old inode remains at the private pending name
    # until the directory fsync establishes new durability.
    if had_old:_rename_flags(fd,pending,'latest.ckpt',2)  # RENAME_EXCHANGE
    else:_publish_checkpoint(fd,pending,'latest.ckpt')
    try:
        os.fsync(fd)
        if had_old:os.unlink(pending,dir_fd=fd)
    except OSError:
        if had_old:_rename_flags(fd,pending,'latest.ckpt',2)
        else:_rename_flags(fd,'latest.ckpt',pending,1)
        os.fsync(fd)
        raise


def save_rolling(out,epoch,model,opt,identity,rs,rows,previous_hash,guards,*,full,expected=None,cuda=True,independent=None,day_admission=None):
    import torch
    t0=time.monotonic()
    if not 0<guards['disk_cap'] or guards['deadline']-t0<45:
        raise TimeoutError('insufficient existing rolling save envelope')
    fd=os.open(out,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        _checkpoint_slot_is_clear(fd,allow_latest=expected is not None,day_admission=day_admission)
        current=out/'latest.ckpt'
        if expected is not None:
            now=current.lstat()
            if (now.st_dev,now.st_ino,now.st_size,now.st_mtime_ns)!=tuple(expected['stamp']) or expected['epoch']!=epoch-1:
                raise ValueError('latest checkpoint inode or monotonic epoch changed')
        name=f'.latest-{epoch:02d}-{uuid.uuid4().hex}.part';tmp=out/name
        transform=sha(B/'code'/'formal_transfer.py')
        g,s,lr=_roll_context(epoch,rows,transform,opt)
        state=rs.pack(model,opt,identity,g,s,lr,cuda=cuda)
        state.update(completed_epoch=epoch,source_checkpoint_sha256=previous_hash,
                     scheduler_expression='B50 absolute continuous rate(.10→.50 over 700 then cosine .10 at 34999)',
                     rolling=dict(kind='full_final_endpoint' if full else 'compact_reconstructable',epoch=epoch,
                                  ema='DISABLED_ORIGINAL',scaler='DISABLED_ORIGINAL_BF16',pending_accumulation=0))
        if full:
            state['buffer_names']=list(state.pop('buffers'));state.pop('active')
            state['model_full']={k:v.detach().cpu() for k,v in model.state_dict().items()}
        _write_private_torch_file(torch,state,tmp,headroom=guards['disk_cap']-disk_bytes(out)-1_048_576)
        del state
        before=tmp.stat()
        st=torch.load(tmp,map_location='cpu',weights_only=True,mmap=True)
        validate_rolling(st,identity,epoch,rows,transform,require_cuda=cuda)
        del st
        dg=sha(tmp);now=tmp.stat()
        if (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)!=(now.st_dev,now.st_ino,now.st_size,now.st_mtime_ns):
            raise ValueError('candidate rolling checkpoint changed while verifying')
        if time.monotonic()>guards['deadline']-6:
            raise TimeoutError('epoch save exceeded closure deadline; retain prior latest')
        _checkpoint_slot_is_clear(fd,ignore=name,allow_latest=expected is not None,day_admission=day_admission)
        if expected is not None:
            prior=current.lstat()
            if (prior.st_dev,prior.st_ino,prior.st_size,prior.st_mtime_ns)!=tuple(expected['stamp']):
                raise ValueError('prior latest inode changed while writing')
        result=dict(epoch=epoch,sha256=dg,bytes=now.st_size,
                    stamp=[now.st_dev,now.st_ino,now.st_size,now.st_mtime_ns],
                    kind='full_final_endpoint' if full else 'compact_reconstructable')
        if independent is not None:
            v=independent(tmp,result)
            if (v['outcome']!='INDEPENDENT_EPOCH_CPU_LOAD_VERIFIED' or v['epoch']!=epoch
                or v['stamp']!=result['stamp'] or v['checkpoint_sha256']!=dg):
                raise ValueError('independent boundary proof differs from candidate')
            result['independent']=v
            now=tmp.stat()
            if [now.st_dev,now.st_ino,now.st_size,now.st_mtime_ns]!=result['stamp']:
                raise ValueError('staged checkpoint changed after CPU reader')
            if time.monotonic()>guards['deadline']-6:
                raise TimeoutError('epoch independent readback exceeded remaining hard budget')
            _checkpoint_slot_is_clear(fd,ignore=name,allow_latest=expected is not None,day_admission=day_admission)
            if expected is not None:
                z=current.lstat()
                if [z.st_dev,z.st_ino,z.st_size,z.st_mtime_ns]!=expected['stamp']:
                    raise ValueError('previous good latest changed during CPU readback')
        _publish_latest(fd,name,expected is not None)
        return dict(result,wall_s=time.monotonic()-t0)
    finally:os.close(fd)


def save_pair(out,epoch,model,opt,identity,ft,rs,rows,moment_digest,counters,guards,*,rolling=None,day_admission=None):
    import torch
    fd=os.open(out,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        _checkpoint_slot_is_clear(fd,allow_latest=rolling is not None,day_admission=day_admission)
        if guards['deadline']-time.monotonic()<45:
            raise TimeoutError('too near cap for safely sealed checkpoint pair')
        pending=f'.epoch-{epoch:02d}.pending-{uuid.uuid4().hex[:8]}'
        os.mkdir(pending,mode=0o700,dir_fd=fd)
        d=out/pending
        ck=d/'resume-full.ckpt'; native=d/'native.pth'
        if rolling is None:
            grad_clock,s,lr=_roll_context(epoch,rows,sha(B/'code'/'formal_transfer.py'),opt)
            state=rs.pack(model,opt,identity,grad_clock,s,lr,cuda=True)
            state['buffer_names']=list(state.pop('buffers'));state.pop('active')
            state['model_full']={k:v.detach().cpu() for k,v in model.state_dict().items()}
            state['completed_epoch']=epoch
            state['source_checkpoint_sha256']=moment_digest
            state['scheduler_expression']='B50 absolute continuous rate(.10→.50 over 700 then cosine .10 at 34999)'
            _write_private_torch_file(torch,state,ck,headroom=guards['disk_cap']-disk_bytes(out)-1_048_576)
        else:
            latest=check(out/'latest.ckpt',rolling['sha256'])
            if rolling['epoch']!=epoch or rolling['kind']!='full_final_endpoint':
                raise ValueError('only the verified terminal rolling file can be archived as endpoint')
            now=latest.lstat()
            if (now.st_dev,now.st_ino,now.st_size,now.st_mtime_ns)!=tuple(rolling['stamp']):
                raise ValueError('terminal rolling inode changed')
            state=torch.load(latest,weights_only=True,map_location='cpu',mmap=True)
            os.link(latest,ck)  # unique immutable alias; future latest replacements never touch its bytes
        _write_private_torch_file(torch,state['model_full'],native,headroom=guards['disk_cap']-disk_bytes(out)-1_048_576)
        total=disk_bytes(out)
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
        _checkpoint_slot_is_clear(fd,ignore=pending,allow_latest=rolling is not None,day_admission=day_admission)
        _publish_checkpoint(fd,pending,final)
        os.fsync(fd)
        return manifest
    finally:
        os.close(fd)


def load_fit_state(model,opt,state,signed_identity,rs,*,prior_epoch,legacy):
    # Shared production and real CPU admission entry. No optimizer/schedule reset.
    lo=.10 if legacy else fraction(prior_epoch*STEPS_PER_EPOCH-1)
    checks=numeric_state_checks(state,opt,lo)
    rs.restore_values(model,opt,state,signed_identity,lambda c,s,k:None)
    return checks


def real_cpu_entry(output):
    # No fit, forwards, signed release, candidate access, or epoch simulation with real files.
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or Path(output).exists():
        raise ValueError('require CUDA-hidden real read-only E10 preflight and fresh external receipt')
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    from b50_guard import verify_loaded_optimizer,tensor_bytes_equal
    from e20_independent_reader import E10,E10N,E10_RELEASE,e10_meta
    m,status=terminal()
    if m is None:raise ValueError(status)
    ft,rb,tp,rs=use_original()
    d,native=e10_meta(torch,verify_bytes=False) # actual terminal() already checks exact pinned checkpoint bytes
    rows,labels=ft.legal_rows()
    st,ident,legacy=latest_payload({'prior_epoch':10,'prior_checkpoint_sha256':E10},m,ft,None,rows,rs)
    if st['clock']!=d['clock'] or st['rng']['cuda'][0].ne(d['rng']['cuda'][0]).any().item():
        raise ValueError('same exact checkpoint or authenticated CUDA RNG changed')
    del d
    model,_,_=rb.build(INITIAL/'upstream',INITIAL/'input'/'official.pth')
    tp.set_profile(model,PROFILE)
    opt,_=tp.optimizer(model,PROFILE,fused=False)
    checked=load_fit_state(model,opt,st,ident,rs,prior_epoch=10,legacy=legacy)
    actual=verify_loaded_optimizer(opt,st['optimizer'])
    x=model.state_dict()
    if set(x)!=set(native) or any(not tensor_bytes_equal(v,native[n]) for n,v in x.items()):
        raise ValueError('CPU original E10 model weights are not exact native')
    if set(st['rng'])!={'python','numpy','cpu','cuda'}:raise ValueError('incomplete restart')
    c={**st,'rng':{**st['rng'],'cuda':[]}}
    rs.restore_rng(c,cuda=False) # CPU real; original exact CUDA bytes were only validated above
    from torch.utils.data import DataLoader
    ordinal,flip=rows_for_epoch(rows,st['clock']['epoch'])
    if order_digest(rows,11)!=st['sampler']['epoch_order_sha']:raise ValueError('not next actual sampler')
    ds=ft.Samples(ordinal,labels,flip)
    it=iter(DataLoader(ds,batch_size=1,num_workers=0,shuffle=False,collate_fn=ft.singleton))
    item=next(it) # actual data loader/one authorized Train1400 image, no evaluator/forward
    if item is None or torch.cuda.is_initialized():raise ValueError('expected only actual CPU input')
    tick(output,dict(outcome='ACTUAL_E10_PRODUCTION_STATE_LOAD_AND_NEXT_TRAIN1400_INPUT_CPU_ONLY',
       e10_checkpoint_sha256=E10,native_checkpoint_sha256=E10N,outer_sha256=E10_RELEASE,
       model_tensors=len(x),optimizer=actual,rng=checked,sampler=st['sampler'],
       official_images=len(rows),next_update=st['scheduler']['next_global_update'],
       next_epoch=st['clock']['epoch'],cpu_loader_first_microbatch_present=True,
       cuda_initialized=False,optimizer_updates_executed=0,gpu_forward=False,h600_read=False,test1000_read=False))

def resume_and_fit(a):
    p,out,dl=segment_approval(a.permit,a.permit_sha256,a.out)
    from b_epoch_hold import EpochControl
    from b_day_window import decision
    ctl=EpochControl(out.parent/'epoch-control',p)
    reader=check(Path(__file__).with_name('b_epoch_readback.py'),p['boundary_reader_sha256'])
    def independent(path,saved):
        epoch=saved['epoch']
        staged=ctl.dir/'verified'/f'epoch-{epoch:02d}-staged.json'
        tick(staged,saved)
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
        timeout=min(30,deadline_left(dl)-6)
        if timeout<4:raise TimeoutError('no approved time for independent epoch read')
        subprocess.run([sys.executable,'-Bu',str(reader),str(a.permit),a.permit_sha256,str(path),str(epoch)],
                       env=env,check=True,timeout=timeout)
        q=read(ctl.dir/'verified'/f'epoch-{epoch:02d}.json')
        if q['reader_sha256']!=p['boundary_reader_sha256'] or q['fit_invocation']!=os.environ['INVOCATION_ID']:
            raise ValueError('independent readback came from another fit or source')
        return q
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
    state_meta=load_fit_state(model,opt,state,earlier_identity,rs,prior_epoch=epoch0,legacy=old)
    frozen=ft.snapshots(model)
    hook,counts=rb.pin_precision(model)
    human_output_dir(out)
    step=epoch0*STEPS_PER_EPOCH; t0=time.monotonic()
    tick(out/'restored.json',dict(prior_epoch=epoch0,global_update=step,prior_sha256=p['prior_checkpoint_sha256'],
                 old_b10_sha256=m.result_meta['sha256'],rng_slots=sorted(state['rng']),state_meta=state_meta,
                 exact_model_profile=PROFILE,diagnostic='restored_without_optimizer_reset'))
    rs.restore_rng(state,cuda=True)
    del state
    last_saved=None
    day_admission={}
    first=decision(p,epoch0+1,phase_remaining=deadline_left(dl))
    _write_day_admission(out,first,day_admission)
    if not first['admitted']:raise TimeoutError('no complete first epoch after actual startup; zero additional updates')
    _before_day_epoch(out,day_admission)
    ctl.first_epoch(epoch0+1)
    for epoch in range(epoch0+1,target+1):
        if last_saved is not None:_before_day_epoch(out,day_admission,previous=last_saved)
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
        epoch_wall=time.monotonic()-start
        if (fused_msda.COUNTS.get('cpu_reference',0) or not fused_msda.COUNTS.get('fused_forward')
            or not fused_msda.COUNTS.get('fused_backward')):
            raise ValueError('original real CUDA dispatch lost before epoch seal')
        del feed,d
        saved=save_rolling(out,epoch,model,opt,ident,rs,rows,p['prior_checkpoint_sha256'],
              dict(deadline=dl,disk_cap=p['disk_cap_bytes']),full=epoch==target,expected=last_saved,independent=independent,day_admission=day_admission)
        last_saved=saved
        tick(out/f'epoch-{epoch:02d}-log.json',dict(epoch=epoch,global_updates=step,images=1400,
             epoch_wall=epoch_wall,sha_order=order_digest(rows,epoch),peak_reserved=torch.cuda.max_memory_reserved(),
             latest_sha256=saved['sha256'],latest_bytes=saved['bytes'],checkpoint_wall_s=saved['wall_s']))
        end=None
        if epoch==target:
            ops=dict(fused_msda.COUNTS)
            end=save_pair(out,target,model,opt,ident,ft,rs,rows,p['prior_checkpoint_sha256'],
              dict(wall=time.monotonic()-t0,peak_reserved=torch.cuda.max_memory_reserved(),kernel=ops,adam=state_meta),
              dict(deadline=dl,disk_cap=p['disk_cap_bytes']),rolling=last_saved,day_admission=day_admission)
        next_window=None
        if epoch<target:
            admit=decision(p,epoch+1,time.monotonic()-start,deadline_left(dl))
            _write_day_admission(out,admit,day_admission,completed_epoch=epoch)
            if not admit['admitted']:next_window=admit
        stop=ctl.boundary(epoch,saved,saved['independent'],out/'latest.ckpt',
                          final_pair=sha(out/f'epoch-{epoch:02d}'/'manifest.json') if end is not None else None,
                          window=next_window)
        if stop is not None:return  # intentional stop never rolls back or calls H600
        if end is not None:
            tick(out/'complete.json',end)
            return



def deadline_left(deadline):return deadline-time.monotonic()


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='cpu-acceptance':
        real_cpu_entry(Path(sys.argv[2]));raise SystemExit(0)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['fit-approved-block'])
    p.add_argument('permit',type=Path);p.add_argument('permit_sha256');p.add_argument('out',type=Path)
    resume_and_fit(p.parse_args())
