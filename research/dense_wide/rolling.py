"""One retained complete training checkpoint plus immutable final; validate before advancing."""
import json,math,os,re,shutil,subprocess,sys
from uuid import uuid4
from pathlib import Path
from geometry import HW,sha

BASE=Path(__file__).resolve().parent
SCOPE=json.loads((BASE/'contract.json').read_text())
ENDS=tuple(range(1400,7001,1400))+(SCOPE['steps'],)
# Actual older full state is 800,448,474 B; one candidate fits with its good
# predecessor, not with two full files. Include extents left by failed attempts.
FULL_FILE_MAX=850_000_000
DISK_MARGIN=16<<20

def attempt_stem(step,attempt):
    assert re.fullmatch(r'[0-9a-f]{32}',attempt)
    return f'step-{step:05d}-{attempt}'

def check_room(root,cap=None,estimate=FULL_FILE_MAX):
    if cap is None:cap=SCOPE['proposed_new_disk_bytes']
    files={}
    for p in root.rglob('*'):
        if p.is_symlink() or not p.is_file():continue
        st=p.stat();files[st.st_dev,st.st_ino]=st.st_size
    used=sum(files.values())
    if used+estimate+DISK_MARGIN>cap or shutil.disk_usage(root).free<estimate+DISK_MARGIN:
        raise OSError(f'insufficient checkpoint space before any replay: {used=} {estimate=} {cap=}; retain current and abandoned evidence')
    return used

class BoundedWriter:
    def __init__(self,f):self.f=f
    def write(self,b):
        if self.f.tell()+len(b)>FULL_FILE_MAX:
            raise OSError('checkpoint exceeds reserved one-file extent')
        return self.f.write(b)
    def flush(self):self.f.flush()

def fsync_dir(p):
    f=os.open(p,os.O_DIRECTORY|os.O_RDONLY)
    try:os.fsync(f)
    finally:os.close(f)

def publish(path,x,replace=False):
    tmp=path.with_name(path.name+'.pending-'+uuid4().hex)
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

def seal(torch,dest,payload,attempt,reader_timeout=90):
    step=payload['next_update'];stem=attempt_stem(step,attempt);name=stem+'.pth'
    file=dest/name;tmp=dest/(stem+'.candidate');latest=dest/'latest.json'
    prior=json.loads(latest.read_bytes()) if latest.is_file() else None
    old=None
    if prior:
        assert prior['next_update']<step
        assert prior['path']==attempt_stem(prior['next_update'],prior['attempt'])+'.pth'
        old=dest/prior['path']
        assert old.is_file() and not old.is_symlink() and old.stat().st_size==prior['bytes']
    assert not file.exists()
    check_room(dest.parent)
    with tmp.open('xb') as f:
        torch.save(payload,BoundedWriter(f));f.flush();os.fsync(f.fileno())
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='';env.pop('MMD_GPU_LOCK_FD',None)
    sub=subprocess.run([sys.executable,'-Bu',str(BASE/'rolling.py'),str(tmp)],env=env,
                       capture_output=True,text=True,timeout=reader_timeout,check=True)
    proof=json.loads(sub.stdout)
    assert proof['next_update']==step and proof['bytes']==tmp.stat().st_size
    os.link(tmp,file);tmp.unlink();fsync_dir(dest)
    record={**proof,'path':name,'attempt':attempt,'identity':'wide-Dense1400-no-replay'}
    publish(dest/(stem+'.json'),record)
    publish(latest,record,replace=True)
    assert json.loads(latest.read_bytes())==record and file.is_file()
    # Reclaim only the previously referenced verified payload after replacement.
    # Orphans/failed attempts are never mistaken for resume points or deleted.
    if old is not None:old.unlink();fsync_dir(dest)
    return record

if __name__=='__main__':
    print(json.dumps(check(Path(sys.argv[1])),allow_nan=False))
