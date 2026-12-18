"""Staged CPU-only independent epoch NN.ckpt and NN.pth publisher."""
import argparse
import json
import os
from pathlib import Path
import sys

import formal as F
import epoch_resume_prep as E
from continue_entry import NEW, ROOT, boundary, legacy_validate, proposed, phase_lr
from verify_e6_source import pinned_read


def publish(torch, dest, data):
    tmp=dest.with_suffix(dest.suffix+'.tmp')
    with tmp.open('xb') as f:
        torch.save(data,f)
        f.flush()
        os.fsync(f.fileno())
    os.link(tmp,dest)
    tmp.unlink()
    fd=os.open(dest.parent,os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)


def main(args):
    a=json.loads(args.approval.read_text())
    if (os.environ.get('CUDA_VISIBLE_DEVICES')!=''
           or a.get('scope')!='swinl_extension_cpu_publish_milestone'
           or not str(a.get('owner_authorization')).startswith('Sentinel_')
           or a.get('epoch')!=args.epoch or a.get('source_sha256')!=args.source_sha256
           or a.get('parent_e6_sha256')!=args.parent_e6_sha256
           or a.get('publisher_sha256')!=F.digest(__file__)
           or a.get('extension_plan_sha256')!=F.digest(NEW)):
        raise PermissionError('separate approved CPU milestone publish release required')
    doc, observed, _ = pinned_read(args.source,args.source_sha256)
    if observed!=args.source_sha256:
        raise ValueError('wrong source identity')
    base=F.config(); p=proposed()
    if args.epoch==6:
        assert args.parent_e6_sha256==observed
        s=legacy_validate(doc,base,p)
    else:
        s=boundary(doc,base,p,args.epoch+1,args.parent_e6_sha256)
    assert s['epoch_completed']==args.epoch
    sys.path.insert(0,str(ROOT/F.CACHE))
    import freeze,torch
    torch.set_num_threads(1)
    model,official=freeze.build(base['weights_sha256'])
    E.merge_nonbackbone(doc,model,torch,official['weights_sha256'])
    full=model.state_dict()
    assert all(v.device.type=='cpu' for v in full.values()) and not torch.cuda.is_initialized()
    await_disk=os.statvfs(args.out.parent)
    if await_disk.f_bavail*await_disk.f_frsize<3*(1<<30):
        raise OSError('milestone copy needs 3 GiB of local free space')
    args.out.mkdir(exist_ok=False,mode=0o700)
    a=args.out/f'epoch{args.epoch:02d}.ckpt'
    b=args.out/f'epoch{args.epoch:02d}.pth'
    c={k:v for k,v in doc.items() if k!='trainable_model_state'}
    c.update(kind='swinl_full_milestone_training_state',model_state=full,ema=None,
             source_checkpoint_sha256=observed,architecture='Swin-L frozen; full auxiliary Co-DINO',
             scheduler=dict(kind=p['continuation']['lr_phase_kind'],frozen_plan_sha256=F.digest(NEW),
                 absolute_update=s['update_completed'],stored_group_lr=doc['optimizer']['param_groups'][0]['lr'],
                 next_lr=phase_lr(s['update_completed'],p) if s['update_completed']<16800 else None),
             sampler=dict(kind='Python Random(seed+epoch) permutation; sequential native sampler',
                 next_epoch=args.epoch+1,next_microbatch=0,seed=base['seed'],train_sha256=base['train_sha256']),
             grad_scaler=None,pending_accumulation=0,
             history=dict(source_numpy_rng_present='numpy_rng' in doc,
                          original_e6_digest=args.parent_e6_sha256))
    publish(torch,a,c)
    publish(torch,b,{'state_dict':full})
    assert not torch.cuda.is_initialized()
    F.progress(args.out,dict(kind='CPU_MILESTONE_PUBLISH_COMPLETE',source_sha256=observed,
                epoch=args.epoch,ckpt_sha256=F.digest(a),pth_sha256=F.digest(b),
                ckpt_bytes=a.stat().st_size,pth_bytes=b.stat().st_size))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('approval','source','out'):
        p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--epoch',choices=(6,10,20,24),type=int,required=True)
    p.add_argument('--source-sha256',required=True)
    p.add_argument('--parent-e6-sha256',required=True)
    main(p.parse_args())
