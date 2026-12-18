"""Unwired draft compact full-resume state for a separately approved trajectory."""
from hashlib import sha256
from pathlib import Path
import json,os,random,re
import numpy as np
import torch

REQUIRED=('official_parent_sha','training_labels_sha','spec_sha','source_sha','kernel_sha')

def checked_identity(x):
    if set(x)!=set(REQUIRED) or any(not re.fullmatch(r'[a-f0-9]{64}',z) for z in x.values()):
        raise ValueError('need complete independent weight/data/code/solver/kernel identity')

def cpu_tree(x):
    if torch.is_tensor(x):return x.detach().cpu()
    if isinstance(x,dict):return {k:cpu_tree(v) for k,v in x.items()}
    if isinstance(x,list):return [cpu_tree(v) for v in x]
    if isinstance(x,tuple):return tuple(cpu_tree(v) for v in x)
    if x is None or isinstance(x,(int,float,bool,str)):return x
    raise TypeError(type(x).__name__)

def frozen_sha(model):
    h=sha256()
    for n,p in model.named_parameters():
        if not p.requires_grad:
            q=p.detach().cpu().contiguous()
            h.update(json.dumps([n,str(q.dtype),list(q.shape)],separators=(',',':')).encode())
            h.update(q.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

def live_groups(model,optimizer):
    name={id(p):n for n,p in model.named_parameters() if p.requires_grad}
    seen=[k for g in optimizer.param_groups for k in [id(p) for p in g['params']]]
    if len(seen)!=len(set(seen)) or set(seen)!=set(name):
        raise ValueError('optimizer parameters mismatch live/frozen model')
    return [[name[id(p)] for p in g['params']] for g in optimizer.param_groups]

def pack(model,opt,identity,clock,sampler,scheduler, *, cuda):
    checked_identity(identity)
    required_clock={'epoch','global_updates','next_microbatch','accumulation','microbatches_per_epoch','max_updates'}
    if set(clock)!=required_clock:
        raise ValueError('incomplete restart clock')
    mb=clock['next_microbatch']; npe=clock['microbatches_per_epoch'];a=clock['accumulation']
    if not (1<=clock['epoch'] and 0<=mb<npe and mb%a==0 and
       clock['global_updates']==((clock['epoch']-1)*npe+mb)//a and clock['global_updates']<=clock['max_updates']):
        raise ValueError('checkpoint only at optimizer boundary; no uncommitted accumulation')
    if set(sampler)!={'seed','epoch_order_sha','transform_sha'} or not all(re.fullmatch('[a-f0-9]{64}',sampler[k]) for k in ('epoch_order_sha','transform_sha')):
        raise ValueError('cursor must bind deterministic row order and transform')
    if set(scheduler)!={'policy_sha','next_global_update','last_group_lrs'} or scheduler['next_global_update']!=clock['global_updates']:
        raise ValueError('scheduler should reconstruct next learning rates on original global clock')
    if cuda and not torch.cuda.is_initialized():raise ValueError('declared CUDA resume without live CUDA')
    if [g['lr'] for g in opt.param_groups]!=scheduler['last_group_lrs']:raise ValueError('wrong saved group LR')
    groups=live_groups(model,opt)
    live={n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad}
    buffers={k:v.detach().cpu() for k,v in model.state_dict().items() if k not in dict(model.named_parameters())}
    numpy=np.random.get_state()
    return dict(schema='b10-compact-resume-v1',identity=identity,clock=clock,sampler=sampler,scheduler=scheduler,
        frozen_fingerprint=frozen_sha(model),active=live,buffers=buffers,group_names=groups,
        optimizer=cpu_tree(opt.state_dict()),rng=dict(cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if cuda else [],python=random.getstate(),
        numpy=(numpy[0],numpy[1].tolist(),int(numpy[2]),int(numpy[3]),float(numpy[4]))))

def atomic_save(state,destination):
    p=Path(destination)
    if p.exists():raise FileExistsError('publish new independently authorized epoch and keep prior until verified')
    t=p.with_suffix('.tmp')
    with t.open('xb') as f:
        torch.save(state,f);f.flush();os.fsync(f.fileno())
    os.replace(t,p)
    fd=os.open(p.parent,os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)

def restore_values(model,opt,state, pinned, schema_guard):
    checked_identity(pinned)
    if state['schema']!='b10-compact-resume-v1' or state['identity']!=pinned:
        raise ValueError('old checkpoint/permit binding differs')
    if frozen_sha(model)!=state['frozen_fingerprint']:raise ValueError('frozen official/native transferred parameters not reconstructed')
    if live_groups(model,opt)!=state['group_names']:raise ValueError('parameter/name order differs')
    live={k:v for k,v in model.named_parameters() if v.requires_grad}
    target={k:v for k,v in model.state_dict().items() if k not in dict(model.named_parameters())}
    for received,destination in ((state['active'],live),(state['buffers'],target)):
        if set(received)!=set(destination):raise ValueError('incomplete model state')
        with torch.no_grad():
            for k,p in destination.items():
                t=received[k]
                if t.shape!=p.shape or t.dtype!=p.dtype:raise ValueError('shape/dtype drift: '+k)
                p.copy_(t)
    opt.load_state_dict(state['optimizer'])
    schema_guard(state['clock'],state['sampler'],state['scheduler'])

def restore_rng(state, *, cuda):
    # Call *after* creating a mid-epoch replacement deterministic loader
    # iterator; its worker seeding advances main Torch RNG but data/flip are sealed.
    # At an epoch boundary restore first, then create the normal next iterator.
    x=state['rng']
    if cuda:
        if not torch.cuda.is_initialized() or len(x['cuda'])!=torch.cuda.device_count():
            raise ValueError('GPU RNG state incompatible with existing CUDA scope')
        torch.cuda.set_rng_state_all(x['cuda'])
    elif x['cuda']:
        raise ValueError('GPU state restoration needs separate CUDA authority/device')
    torch.set_rng_state(x['cpu']);random.setstate(x['python'])
    a,b,c,d,e=x['numpy'];np.random.set_state((a,np.asarray(b,dtype=np.uint32),c,d,e))
