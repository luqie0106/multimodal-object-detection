"""Separate CPU-only reader for both standalone outputs, on stable inodes."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
import sys

def fields(s):return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)

def open_and_verify(p,want_sha,want_bytes,*,torch):
    fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW)
    with os.fdopen(fd,'rb') as f:
        aa=os.fstat(f.fileno())
        assert stat.S_ISREG(aa.st_mode) and aa.st_size==want_bytes
        h=sha256()
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
        if h.hexdigest()!=want_sha:raise ValueError(f'independent SHA256 mismatch: {p.name}')
        # Same opened inode as the byte digest. No fallback to unsafe pickle/GPU.
        payload=torch.load(f'/proc/self/fd/{f.fileno()}',map_location='cpu',mmap=True,weights_only=True)
        aa=fields(aa)
        assert aa==fields(os.fstat(f.fileno()))==fields(p.stat(follow_symlinks=False))
        return payload,dict(name=p.name,sha256=want_sha,bytes=want_bytes,inode=aa[1],signature=list(aa))

def same_tensor_bits(a,b,torch):
    if not (torch.is_tensor(a) and torch.is_tensor(b)
            and a.device.type==b.device.type=='cpu'
            and a.layout==b.layout==torch.strided
            and a.shape==b.shape and a.dtype==b.dtype):
        return False
    # Compare serialization payload bits (including signed zero and NaN
    # payloads), not floating equality. At most one tensor at a time; mmap
    # keeps the model from being reconstructed in RAM.
    x=a.detach().contiguous().reshape(-1).view(torch.uint8)
    y=b.detach().contiguous().reshape(-1).view(torch.uint8)
    return torch.equal(x,y)

def verify_shape(ck,pt,compact,epoch,parent,source,*,torch,production=True):
    assert ck['kind']=='swinl_full_milestone_training_state'
    assert ck['epoch']==epoch and ck['update']==epoch*700 and ck['source_checkpoint_sha256']==source
    assert (ck['parent_e6_sha256'],ck['history']['original_e6_digest'])==(parent,parent)
    assert (ck['scheduler']['absolute_update'],ck['sampler']['next_epoch'],ck['sampler']['next_microbatch'])==(epoch*700,epoch+1,0)
    assert ck['grad_scaler'] is None and ck['ema'] is None and ck['pending_accumulation']==0
    assert {'python_rng','torch_rng','cuda_rng','numpy_rng'}<=ck.keys()
    opt=ck['optimizer']
    group,=opt['param_groups']
    assert len(opt['state'])==len(group['params'])==(356 if production else 2)
    assert {int(x['step'].item()) for x in opt['state'].values()}=={epoch*700}
    assert ck['scheduler']['stored_group_lr']==group['lr']
    assert list(pt)==['state_dict']
    a,b=ck['model_state'],pt['state_dict']
    assert a and a.keys()==b.keys()
    if production:assert any(k.startswith('backbone.') for k in a) and ck['history']['source_numpy_rng_present']
    assert compact['kind']=='extension_epoch_training_state'
    assert (compact['epoch'],compact['update'],compact['parent_e6_sha256'])==(epoch,epoch*700,parent)
    assert compact['extension_plan_sha256']==ck['extension_plan_sha256']
    assert compact['official_sha256']==ck['official_sha256']
    active=compact['trainable_model_state']
    assert active and set(active)=={k for k in a if not k.startswith('backbone.')}
    for k in a:
        if not same_tensor_bits(a[k],b[k],torch):
            raise ValueError(f'full checkpoint vs inference tensor bytes differ: {k}')
        if k in active and not same_tensor_bits(a[k],active[k],torch):
            raise ValueError(f'full checkpoint vs compact active tensor bytes differ: {k}')
    return len(a),len(active)

def read_verify(directory,epoch,parent,compact_path,source,*,production=True):
    import torch
    torch.set_num_threads(1)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not torch.cuda.is_initialized()
    x=json.loads((directory/'progress.jsonl').read_text().splitlines()[-1])
    assert x['kind']=='CPU_MILESTONE_PUBLISH_COMPLETE' and x['source_sha256']==source and x['epoch']==epoch
    a,ra=open_and_verify(directory/f'epoch{epoch:02d}.ckpt',x['ckpt_sha256'],x['ckpt_bytes'],torch=torch)
    b,rb=open_and_verify(directory/f'epoch{epoch:02d}.pth',x['pth_sha256'],x['pth_bytes'],torch=torch)
    compact,rc=open_and_verify(compact_path,source,compact_path.stat(follow_symlinks=False).st_size,torch=torch)
    k,n=verify_shape(a,b,compact,epoch,parent,source,torch=torch,production=production)
    for p,r in ((directory/ra['name'],ra),(directory/rb['name'],rb),(compact_path,rc)):
        assert list(fields(p.stat(follow_symlinks=False)))==r['signature']
    assert not torch.cuda.is_initialized() and len({ra['inode'],rb['inode'],rc['inode']})==3
    return dict(outcome='INDEPENDENT_MILESTONE_BYTES_AND_CPU_OPEN_VERIFIED',epoch=epoch,
                source_sha256=source,parent_e6=parent,model_tensors=k,active_tensors=n,
                files={'ckpt':ra,'pth':rb},compact=rc,verified_against_writer=True,
                full_vs_inference_bits_equal=True,full_vs_compact_active_bits_equal=True,cuda_visible=False)

def durable_new(path,x):
    p=Path(path);scratch=p.with_suffix('.pending')
    with scratch.open('x') as f:
        json.dump(x,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.link(scratch,p)
    scratch.unlink()
    d=os.open(p.parent,os.O_DIRECTORY)
    try:os.fsync(d)
    finally:os.close(d)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('directory',type=Path);a.add_argument('epoch',type=int,choices=(10,20,24))
    a.add_argument('parent_e6');a.add_argument('compact_path',type=Path)
    a.add_argument('compact_sha256');a.add_argument('receipt',type=Path)
    v=a.parse_args()
    durable_new(v.receipt,read_verify(v.directory,v.epoch,v.parent_e6,v.compact_path,v.compact_sha256))
