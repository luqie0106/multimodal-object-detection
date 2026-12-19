"""One retained complete training checkpoint plus immutable final; validate before advancing."""
import json,math,os,subprocess,sys
from pathlib import Path
from geometry import HW,sha

BASE=Path(__file__).resolve().parent
SCOPE=json.loads((BASE/'contract.json').read_text())
ENDS=tuple(range(1400,7001,1400))+(SCOPE['steps'],)

def fsync_dir(p):
    f=os.open(p,os.O_DIRECTORY|os.O_RDONLY)
    try:os.fsync(f)
    finally:os.close(f)

def publish(path,x,replace=False):
    tmp=path.with_suffix(path.suffix+'.pending')
    with tmp.open('x') as f:
        json.dump(x,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    if replace:os.replace(tmp,path)
    else:os.link(tmp,path);tmp.unlink()
    fsync_dir(path.parent)

def check(path,require_cuda_rng=True):
    import torch
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not torch.cuda.is_initialized()
    torch.set_num_threads(1)
    d=torch.load(path,map_location='cpu',mmap=True,weights_only=True)
    n=d['next_update']
    assert n in ENDS and d['images']==n and d['ema']['updates']==n
    assert d['canvas']==list(HW) and d['parent_sha256']==SCOPE['parent_sha256']
    assert d['config_sha256'] and d['contract_sha256']==sha(BASE/'contract.json')
    assert d['base_lr']==SCOPE['lr_group_max'] and d['sampler_seed']==46 and d['next_epoch']==n//1400
    m=d['model'];em=d['ema']['module'];opt=d['adamw']
    assert m.keys()==em.keys() and all((p.shape,p.dtype)==(em[k].shape,em[k].dtype) for k,p in m.items())
    # Validate the actual optimizer state identities and next state shape, not just staleness.
    assert [len(g['params']) for g in opt['param_groups']]==[56,109,131,229,6,5]
    assert len(set(i for g in opt['param_groups'] for i in g['params']))==536
    expected=d['param_groups']
    for g,l,names in zip(opt['param_groups'],d['base_lr'],expected,strict=True):
        assert math.isclose(g['lr'],l*min(1.,n/200),rel_tol=0,abs_tol=1e-15)
        for i,k in zip(g['params'],names,strict=True):
            if i not in opt['state']:continue
            o=opt['state'][i]
            assert 0<int(o['step'])<=n and all(o[z].shape==m[k].shape for z in ('exp_avg','exp_avg_sq'))
    assert max(int(r['step']) for r in opt['state'].values())==n
    for st in (m,em):
        v=next(x for x in st.values() if torch.is_floating_point(x) and x.numel()>32)
        assert torch.isfinite(v.reshape(-1)[[0,-1]]).all()
    rng=d['rng'];assert set(rng)=={'python','numpy','torch_cpu','torch_cuda'}
    torch.Generator().set_state(rng['torch_cpu'])
    assert not require_cuda_rng or len(rng['torch_cuda'])==1
    assert all(x.dtype==torch.uint8 and x.ndim==1 and x.numel()>0 for x in rng['torch_cuda'])
    return dict(next_update=n,sha256=sha(path),bytes=path.stat().st_size,adam_state_count=len(opt['state']),
                cpu_load=True,cuda_initialized=False)

def seal(torch,dest,payload,reader_timeout=90):
    step=payload['next_update'];name=f'step-{step:05d}.pth'
    file=dest/name;tmp=file.with_suffix('.candidate');latest=dest/'latest.json'
    prior=json.loads(latest.read_bytes()) if latest.is_file() else None
    assert not file.exists() and (not prior or prior['next_update']<step)
    with tmp.open('xb') as f:
        torch.save(payload,f);f.flush();os.fsync(f.fileno())
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='';env.pop('MMD_GPU_LOCK_FD',None)
    sub=subprocess.run([sys.executable,'-Bu',str(BASE/'rolling.py'),str(tmp)],env=env,
                       capture_output=True,text=True,timeout=reader_timeout,check=True)
    proof=json.loads(sub.stdout)
    assert proof['next_update']==step and proof['bytes']==tmp.stat().st_size
    os.link(tmp,file);tmp.unlink();fsync_dir(dest)
    record={**proof,'path':name,'identity':'wide-Dense1400-no-replay'}
    publish(dest/f'step-{step:05d}.json',record)
    publish(latest,record,replace=True)
    assert json.loads(latest.read_bytes())==record and file.is_file()
    # Previous full checkpoint survives ANY precommit/verify/pointer failure.
    # Only its immutable digest receipt remains once the later durable current commits.
    if prior:
        old=dest/prior['path'];assert old.name==f"step-{prior['next_update']:05d}.pth" and old.stat().st_size==prior['bytes']
        old.unlink();fsync_dir(dest)
    return record

if __name__=='__main__':
    print(json.dumps(check(Path(sys.argv[1])),allow_nan=False))
