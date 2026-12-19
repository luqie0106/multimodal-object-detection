"""Pinned independent CPU real-tensor readback before publication of a B epoch."""
import os
from pathlib import Path
import random
import sys
import time

import b50_guard as G
from b50_continue import fraction, tick
from b_epoch_hold import EpochControl
from e20_independent_reader import e10_meta

def stamp(path):
    st=path.lstat()
    return [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns]

def verify_checkpoint(torch, path, witness, p, initial, meta, rows, transform, *, require_cuda):
    """Production and CPU fixture use the same actual deserializer and checks."""
    f=G.check(path,witness['sha256'])
    if f.is_symlink() or not f.is_file() or stamp(f)!=witness['stamp']:
        raise ValueError('checkpoint is not the witnessed staging inode')
    d=torch.load(f,weights_only=True,map_location='cpu',mmap=True)
    q=witness['epoch'];u=q*G.STEPS_PER_EPOCH
    if (d['schema']!='b10-compact-resume-v1' or d['completed_epoch']!=q or d['clock']!=G.clock(q)
        or d['identity']!=dict(official_parent_sha=initial['identity']['official_parent_sha'],
               training_labels_sha=initial['identity']['training_labels_sha'],
               spec_sha=p['continuation_protocol_sha256'],source_sha=p['runner_sha256'],kernel_sha=G.B_KERNEL)
        or d['source_checkpoint_sha256']!=p['prior_checkpoint_sha256']
        or d['frozen_fingerprint']!=initial['frozen_fingerprint']
        or d['group_names']!=initial['group_names']
        or d['rolling']!=dict(kind=witness['kind'],epoch=q,ema='DISABLED_ORIGINAL',
                              scaler='DISABLED_ORIGINAL_BF16',pending_accumulation=0)
        or d['sampler']!=dict(seed=46,epoch_order_sha=G.order_digest(rows,q+1),transform_sha=transform)
        or d['scheduler']['next_global_update']!=u or d['scheduler']['policy_sha']!=p['runner_sha256']):
        raise ValueError('independent epoch model/sampler/schedule ancestry mismatch')
    active={n for group in d['group_names'] for n in group}; buffers=set(initial['buffers'])
    frozen=set(meta)-active-buffers
    if not frozen:raise ValueError('missing frozen parent model tensors')
    if witness['kind']=='full_final_endpoint':
        values=d['model_full']
        if set(values)!=set(meta) or set(d['buffer_names'])!=buffers:
            raise ValueError('wrong full endpoint tensor keys')
    elif witness['kind']=='compact_reconstructable':
        values={**d['active'],**d['buffers']}
        if set(d['active'])!=active or set(d['buffers'])!=buffers or 'model_full' in d:
            raise ValueError('wrong reconstructable active/buffer keys')
    else:raise ValueError('unexpected rolling payload kind')
    for name,x in values.items():
        old=meta[name]
        if (x.device.type!='cpu' or x.shape!=old.shape or x.dtype!=old.dtype
            or (x.is_floating_point() and not torch.isfinite(x).all().item())):
            raise ValueError('inference tensor metadata/finite check failed: '+name)
        if name in frozen and not G.tensor_bytes_equal(x,old):
            raise ValueError('immutable frozen tensor changed: '+name)
    new=d['optimizer'];old=initial['optimizer']
    if set(new['state'])!=set(old['state']) or len(new['param_groups'])!=len(old['param_groups']):
        raise ValueError('AdamW parameter group/state slot set changed')
    ages=[]; rates=[]
    for before,after in zip(old['param_groups'],new['param_groups']):
        if ({k:v for k,v in before.items() if k!='lr'}!={k:v for k,v in after.items() if k!='lr'}
            or after['lr']!=before['initial_lr']*fraction(u-1)):
            raise ValueError('AdamW options or absolute schedule differs')
        rates.append(after['lr'])
    for slot,s in new['state'].items():
        original=old['state'][slot]
        t=s['step'].item()
        if (set(s)!=set(original) or t!=int(t) or not 7000<t<=u
            or s['step'].dtype!=original['step'].dtype or s['step'].numel()!=1):
            raise ValueError('AdamW step identity/range invalid')
        ages.append(int(t))
        for n in ('exp_avg','exp_avg_sq'):
            x=s[n]; y=original[n]
            if x.device.type!='cpu' or x.shape!=y.shape or x.dtype!=y.dtype or not torch.isfinite(x).all().item():
                raise ValueError('AdamW moments metadata or finiteness invalid')
    if not ages or max(ages)!=u or d['scheduler']['last_group_lrs']!=rates:
        raise ValueError('not the actual end of this epoch')
    r=d['rng']
    if require_cuda:G.check_rng_layout(r)
    import numpy as np
    random.Random().setstate(r['python'])
    n=r['numpy']
    np.random.RandomState().set_state((n[0],np.asarray(n[1],dtype=np.uint32),*n[2:]))
    torch.Generator(device='cpu').set_state(r['cpu'])
    if torch.cuda.is_initialized() or stamp(f)!=witness['stamp']:
        raise ValueError('checkpoint changed or reader initialized CUDA')
    return dict(outcome='INDEPENDENT_EPOCH_CPU_LOAD_VERIFIED',epoch=q,absolute_update=u,
         checkpoint_sha256=witness['sha256'],stamp=witness['stamp'],kind=witness['kind'],
         reader_sha256=G.sha(Path(__file__)),task_id=p['task_id'],run_token=p['run_token'],
         optimizer_states=len(ages),max_adam_step=max(ages),next_group_lrs=rates,
         next_sampler=d['sampler'],rng_slots=sorted(r),reader_pid=os.getpid(),cpu_only=True)

def audit(permit,pin,path,epoch):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or not os.environ.get('INVOCATION_ID'):
        raise ValueError('CPU-only proof inside the actual admitted fit invocation')
    p=G.read(G.check(permit,pin))
    if G.sha(Path(__file__))!=p['boundary_reader_sha256']:
        raise ValueError('unapproved epoch reader')
    ctl=EpochControl(permit.parent/'epoch-control',p)
    out=Path(p['output']).resolve()
    if (permit!=permit.parent/'fit.permit.json' or path.parent.resolve()!=out
        or not path.name.startswith(f'.latest-{epoch:02d}-') or not path.name.endswith('.part')
        or path.is_symlink() or not p['prior_epoch']<epoch<=p['target_epoch']):
        raise ValueError('foreign readback inputs')
    w=G.read(ctl.dir/'verified'/f'epoch-{epoch:02d}-staged.json')
    if w['epoch']!=epoch:raise ValueError('staged clock mismatch')
    import torch
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    d,n=e10_meta(torch,verify_bytes=False) # separate exact E10 byte proof precedes the admitted fit
    ft,_,_,_=G.use_original()
    rows=ft.legal_rows(False)
    start=time.monotonic()
    rr=verify_checkpoint(torch,path,w,p,d,n,rows,G.sha(G.B/'code/formal_transfer.py'),require_cuda=True)
    tick(ctl.dir/'verified'/f'epoch-{epoch:02d}.json',
         dict(rr,fit_invocation=os.environ['INVOCATION_ID'],wall_seconds=time.monotonic()-start))

if __name__=='__main__':
    if len(sys.argv)!=5:raise SystemExit('fit.permit.json, digest, staged file, epoch required')
    audit(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]),int(sys.argv[4]))
