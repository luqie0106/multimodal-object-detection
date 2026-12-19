"""Epoch-boundary durable publication and CUDA-hidden independent reader."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import uuid

HERE=Path(__file__).resolve().parent


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def syncdir(p):
    fd=os.open(p,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)


def publish(p,x):
    tmp=p.with_name(f'.{p.name}.{uuid.uuid4().hex}.part')
    try:
        with tmp.open('x') as f:
            json.dump(x,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
        os.link(tmp,p);syncdir(p.parent)
    finally:tmp.unlink(missing_ok=True)


def check(path,arm):
    import torch
    from fit import fraction,contract
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not torch.cuda.is_initialized()
    torch.set_num_threads(1)
    try:
        d=torch.load(path,map_location='cpu',mmap=True,weights_only=True)
        n=d['next_update']; e=n//700; b=contract()['base_learning_rates']
        assert e in (1,2) and n==e*700 and d['last_epoch']==e-1 and d['arm']==arm
        assert d['contract_sha256']==sha(HERE/'train_contract.json') and d['parent_sha256']==contract()['initialization_file_sha256']
        assert len(d['model'])==len(d['ema']['module'])==775 and d['ema']['updates']==n
        assert d['model'].keys()==d['ema']['module'].keys()
        assert all((v.shape,v.dtype)==(d['ema']['module'][k].shape,d['ema']['module'][k].dtype)
                   for k,v in d['model'].items())
        assert d['schedule']=='fixed: index equals next_update' and d['base_learning_rates']==b
        groups=d['optimizer']['param_groups'];opt=d['optimizer']['state']
        keys=[i for group in groups for i in group['params']]
        # Model has 538 parameter tensors; some legitimate branches may
        # lack gradients. Require group integrity and inspect all created states.
        assert [len(g['params']) for g in groups]==[56,109,131,229,6,5]
        assert 0<len(opt)<=len(keys)==len(set(keys))==536
        assert all(i in keys for i in opt)
        assert all(0<int(m['step'])<=n and m['exp_avg'].shape==m['exp_avg_sq'].shape and
                   m['exp_avg'].dtype==m['exp_avg_sq'].dtype for m in opt.values())
        assert max(int(z['step']) for z in opt.values())==n
        assert all(math.isclose(g['lr'],q*fraction(min(1399,n)),abs_tol=1e-15,rel_tol=0)
                   for g,q in zip(d['optimizer']['param_groups'],b,strict=True))
        assert isinstance(d['rng']['train_loader_generator'],torch.Tensor) and d['rng']['torch_cuda']
        assert set(d['rng'])=={'python','numpy','torch_cpu','torch_cuda','train_loader_generator'}
        # Read actual model/EMA/Adam storage, not metadata headers only.
        for st in (d['model'],d['ema']['module']):
            chosen=next(v for v in st.values() if torch.is_floating_point(v) and v.numel()>1000)
            assert torch.isfinite(chosen.reshape(-1)[[0,-1]]).all()
        sv=next(iter(d['optimizer']['state'].values()))
        assert sv['exp_avg'].shape==sv['exp_avg_sq'].shape
        assert torch.isfinite(sv['exp_avg'].reshape(-1)[[0,-1]]).all()
        return dict(epoch=e,updates=n,ema=n,checkpoint_sha256=sha(path),bytes=path.stat().st_size,
                    adam_states=len(d['optimizer']['state']),next_lr=[g['lr'] for g in d['optimizer']['param_groups']],
                    cuda_initialized=False,reader_pid=os.getpid())
    except BaseException as exc:
        raise RuntimeError(f'Invalid actual checkpoint: {path}') from exc


def independent(p,arm):
    e=os.environ.copy();e['CUDA_VISIBLE_DEVICES']='';e.pop('MMD_GPU_LOCK_FD',None)
    r=subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),str(p),arm],text=True,
                     capture_output=True,check=False,timeout=110,env=e)
    if r.returncode:raise RuntimeError(f'Independent checkpoint verification rc={r.returncode}: {r.stderr[-4000:]}')
    return json.loads(r.stdout)


def save(torch,out,arm,e,payload):
    # Do not replace latest until entire write and independent real torch.load pass.
    dst=out/'latest.pth'
    tmp=out/f'.epoch-{e}.{uuid.uuid4().hex}.candidate'
    with tmp.open('xb') as f:
        torch.save(payload,f);f.flush();os.fsync(f.fileno())
    proof=independent(tmp,arm)
    assert proof['epoch']==e
    os.replace(tmp,dst);syncdir(out)
    return proof


def announce(out,arm,proof,metrics=None):
    e=proof['epoch']; latest=out/'latest.pth'
    # Files are fixed by identity; never rewrite or follow a symlink.
    p=out/f'epoch-{e}.pth'
    if p.exists():
        assert os.path.samestat(p.stat(),latest.stat())
    else:
        os.link(latest,p);syncdir(out)
    r=out/f'epoch-{e}.json'
    if not r.exists():publish(r,dict(**proof,train_metrics=metrics))
    else:assert json.loads(r.read_text())['checkpoint_sha256']==proof['checkpoint_sha256']
    return proof


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('path',type=Path);a.add_argument('arm',choices=('ORDINARY','CONTEXT'));g=a.parse_args()
    print(json.dumps(check(g.path,g.arm),allow_nan=False))
