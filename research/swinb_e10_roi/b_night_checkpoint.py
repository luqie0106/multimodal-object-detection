"""Immutable two-arm endpoint and independent CPU read/restore contract."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import uuid

SCOPE='B_FROZEN_E10_NATIVE_ROI_ROLLING_V1'
E10='8d6cbb8eecae731b3bd973aaf48d8919d8bc5a0ecdfb3900bc982f9bbc251ebc'
ARMS=('R','U')

def require(ok,m):
    if not ok:raise ValueError(m)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def syncdir(path):
    fd=os.open(path,os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
def pub(path,z,replace=False):
    p=Path(path);q=p.with_name('.'+p.name+'.'+uuid.uuid4().hex+'.pending')
    try:
        with q.open('x') as f:
            json.dump(z,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
        if replace:os.replace(q,p)
        else:os.link(q,p);q.unlink()
        syncdir(p.parent)
    finally:q.unlink(missing_ok=True)
def load(p):return json.loads(Path(p).read_bytes())

def _rng():
    import numpy as np
    import torch
    n=np.random.get_state()
    return dict(torch_cpu=torch.get_rng_state(),torch_cuda=torch.cuda.get_rng_state(0),python=random.getstate(),
                numpy=(n[0],n[1].tolist(),n[2],n[3],n[4]))

def matched(*items):
    require(len({len(x) for x in items})==1,'same paired cardinality')
    return zip(*items)

def _spec(head,opt):
    names={id(p):n for n,p in head.named_parameters()}
    return [[names[id(p)] for p in g['params']] for g in opt.param_groups]

def _identity(epoch):
    return dict(completed_epoch=epoch,next_epoch=epoch+1,updates=700*epoch,
                microbatch_offset=0,seed=46,replay_rule='native Train1400 sorted IDs, shuffle and flips Random(46+zero_based_epoch)')

def _load(path,epoch,recipe,order):
    import torch
    q=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    d=_identity(epoch)
    require(q['scope']==SCOPE and q['parent']==E10 and q['recipe']==recipe and q['cursor']==d and
            q['epoch_order_sha256']==order and q['scheduler']==dict(kind='frozen_absolute_warm100_then_flat',
              next_effective_update=d['updates'],last_multiplier=1.0) and q['ema'] is None and
            set(q['model'])==set(q['optimizer'])==set(q['param_groups'])==set(ARMS),'wrong checkpoint parent, recipe, sampler, or LR cursor')
    require(len(recipe)==len(order)==64 and all(c in '0123456789abcdef' for c in recipe+order),'invalid pinned hex policy')
    require(isinstance(q['training_totals'],dict) and all(isinstance(n,str) and type(v) is int and v>=0 for n,v in q['training_totals'].items()),'missing cumulative real training totals')
    r=q['rng']
    require(set(r)=={'torch_cpu','torch_cuda','numpy','python'} and
            all(isinstance(r[k],torch.Tensor) and r[k].device.type=='cpu' and r[k].dtype==torch.uint8
                and r[k].ndim==1 and r[k].numel()>0 for k in ('torch_cpu','torch_cuda')) and
            tuple(r['numpy'][:1])==('MT19937',) and len(r['numpy'][1])==624 and len(r['numpy'])==5 and
            len(r['python'])==3,'missing exact independent RNG streams')
    torch.Generator(device='cpu').set_state(r['torch_cpu'])
    random.Random().setstate(r['python'])
    import numpy as np
    nn=r['numpy']; np.random.RandomState().set_state((nn[0],np.asarray(nn[1],dtype=np.uint32),*nn[2:]))
    a=q['model']['R'];b=q['model']['U'];require(set(a)==set(b) and bool(a),'ROIs do not share exact architecture')
    require(all(a[k].shape==b[k].shape and a[k].dtype==b[k].dtype for k in a),'R/U model structure differs')
    for arm in ARMS:
        v=q['model'][arm];o=q['optimizer'][arm];groups=q['param_groups'][arm]
        require(all(torch.isfinite(z).all().item() for z in v.values()) and len(groups)==len(o['param_groups']),
                'nonfinite native head or wrong group cardinality')
        rows={}
        all_ids=[]
        for ns,g in matched(groups,o['param_groups']):
            require(len(ns)==len(g['params']) and g['initial_lr'] in (2.5e-5,1e-4) and g['lr']==g['initial_lr'] and
                    tuple(g['betas'])==(.9,.999) and g['weight_decay'] in (0.,.05),'changed AdamW groups/LR/decay')
            for n,i in matched(ns,g['params']):
                d0=o['state'][i]; t=v[n]
                require(n not in rows and i not in all_ids and t.dtype==torch.float32 and
                        float(d0['step'])==d['updates'] and all(d0[k].shape==t.shape and d0[k].dtype==t.dtype and
                            bool(torch.isfinite(d0[k]).all()) for k in ('exp_avg','exp_avg_sq')),'wrong AdamW moment/update shape')
                rows[n]=i;all_ids.append(i)
        require(bool(rows) and set(all_ids)==set(o['state']),'missing/unbound optimizer states')
    return q

def verify_cli(path,epoch,recipe,order,out):
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','checkpoint reader never sees CUDA')
    import torch
    torch.set_num_threads(1)
    q=_load(path,epoch,recipe,order)
    require(not torch.cuda.is_initialized(),'independent reader used GPU')
    z=dict(outcome='VERIFIED_B_PAIRED_NATIVE_FULL_CPU_NO_CUDA',pid=os.getpid(),scope=SCOPE,
           sha256=sha(path),bytes=path.stat().st_size,recipe=recipe,cursor=q['cursor'],order_sha256=order,
           arm_state_entries={k:len(q['optimizer'][k]['state']) for k in ARMS},cuda_initialized=False)
    pub(out,z)
    return z

def seal(out,pair,epoch,recipe,order,guard,totals):
    import torch
    out=Path(out);root=out/'checkpoints';root.mkdir(exist_ok=True,mode=0o700)
    marker=root/f'epoch-{epoch:02}.json'
    require(not marker.exists(),'immutable previously accepted epoch')
    p=root/f'epoch-{epoch:02}-{uuid.uuid4().hex}.pth'; check=p.with_suffix('.verified.json')
    q=p.with_suffix('.pending')
    d=_identity(epoch)
    v=dict(scope=SCOPE,parent=E10,recipe=recipe,cursor=d,epoch_order_sha256=order,
           scheduler=dict(kind='frozen_absolute_warm100_then_flat',next_effective_update=d['updates'],last_multiplier=1.0),
           ema=None,training_totals=totals,model={k:pair.heads[k].state_dict() for k in ARMS},
           optimizer={k:pair.opts[k].state_dict() for k in ARMS},
           param_groups={k:_spec(pair.heads[k],pair.opts[k]) for k in ARMS},rng=_rng())
    guard()
    try:
        with q.open('xb') as f:torch.save(v,f);f.flush();os.fsync(f.fileno())
        os.link(q,p);q.unlink();syncdir(root)
        seconds=guard()
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONNOUSERSITE':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
        require(seconds>8,'insufficient window for independent full checkpoint readback')
        subprocess.run([sys.executable,'-Bu',str(Path(__file__).resolve()),'read',str(p),str(epoch),recipe,order,str(check)],
                       env=env,check=True,timeout=min(90.,seconds-5.))
        got=load(check)
        require(got['outcome']=='VERIFIED_B_PAIRED_NATIVE_FULL_CPU_NO_CUDA' and got['pid']!=os.getpid() and
                got['sha256']==sha(p) and got['bytes']==p.stat().st_size and got['cursor']==d,'readback must independently prove fresh paired state')
        guard()
        row=dict(checkpoint=p.name,verification=check.name,verification_sha256=sha(check),training_totals=totals,**got)
        pub(marker,row);pub(root/'latest-verified.json',row,replace=True)
        return row
    finally:q.unlink(missing_ok=True)

def restore(pair,root,expected,recipe,order,device_cuda=True):
    import torch
    import numpy as np
    root=Path(root); p=root/'checkpoints'/f'epoch-{expected:02}.json'
    v=load(p); ck=p.parent/Path(v['checkpoint']).name; n=p.parent/Path(v['verification']).name
    require(sha(n)==v['verification_sha256'] and sha(ck)==v['sha256'] and ck.stat().st_size==v['bytes'] and
            v['cursor']==_identity(expected) and v['recipe']==recipe and v['order_sha256']==order and not v['cuda_initialized'],
            'only exact independently read complete epoch may resume')
    q=_load(ck,expected,recipe,order)
    for k in ARMS:
        require(_spec(pair.heads[k],pair.opts[k])==q['param_groups'][k],'restored AdamW groups differ from actual live architecture')
        pair.heads[k].load_state_dict(q['model'][k],strict=True)
        pair.opts[k].load_state_dict(q['optimizer'][k])
        require(all(g['lr']==g0['lr'] and g['initial_lr']==g0['initial_lr'] and g['weight_decay']==g0['weight_decay']
                    for g,g0 in matched(pair.opts[k].param_groups,q['optimizer'][k]['param_groups'])),
                    'live optimizer LR/group restoration mismatch')
        for g0,g1 in matched(pair.opts[k].param_groups,q['optimizer'][k]['param_groups']):
            for param,i in matched(g0['params'],g1['params']):
                dst=pair.opts[k].state[param];original=q['optimizer'][k]['state'][i]
                require(all(torch.equal(dst[n].detach().cpu(),original[n]) for n in ('step','exp_avg','exp_avg_sq')),
                        'live restored AdamW moments differ')
    r=q['rng'];torch.set_rng_state(r['torch_cpu'])
    if device_cuda:
        torch.cuda.set_rng_state(r['torch_cuda'],0)
        require(torch.equal(torch.cuda.get_rng_state(0),r['torch_cuda']),'native CUDA RNG failed restoration')
    random.setstate(r['python']);n=r['numpy'];np.random.set_state((n[0],np.asarray(n[1],dtype=np.uint32),*n[2:]))
    return v

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['read']);p.add_argument('checkpoint',type=Path)
    p.add_argument('epoch',type=int,choices=[1,2]);p.add_argument('recipe');p.add_argument('order');p.add_argument('receipt',type=Path)
    a=p.parse_args();verify_cli(a.checkpoint,a.epoch,a.recipe,a.order,a.receipt)
if __name__=='__main__':main()
