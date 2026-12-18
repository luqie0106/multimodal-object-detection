"""Staged CPU inspection / future epoch restore helpers. Never start training."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import stat
import hashlib

import formal as F

REQUIRED = {'kind','epoch','update','plan_sha256','official_sha256',
            'trainable_model_state','optimizer','torch_rng','cuda_rng','python_rng'}


def open_verified(path, sha, maximum_bytes=720 << 20):
    """Verify and load one same-file object. Operate on a copy or stopped run only."""
    import torch
    if len(sha) != 64 or any(x not in '0123456789abcdef' for x in sha):
        raise ValueError('independent lowercase SHA256 pin required')
    with os.fdopen(os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK),'rb') as f:
        st=os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode) or not 0 < st.st_size <= maximum_bytes:
            raise ValueError('expect one finalized compact epoch checkpoint')
        stamps=lambda t:(t.st_dev,t.st_ino,t.st_size,t.st_ctime_ns,t.st_mtime_ns)
        h=hashlib.sha256()
        for b in iter(lambda:f.read(1 << 20),b''):h.update(b)
        if h.hexdigest()!=sha or stamps(os.fstat(f.fileno()))!=stamps(st):
            raise ValueError('checkpoint changed, or wrong origin')
        f.seek(0)
        doc=torch.load(f,map_location='cpu',weights_only=True)
        if stamps(os.fstat(f.fileno()))!=stamps(st):
            raise ValueError('checkpoint mutated during CPU load')
    return doc


def validate(doc, plan, plan_sha):
    import torch
    if set(doc) not in (REQUIRED,REQUIRED|{'numpy_rng'}):
        raise ValueError('epoch state schema mismatch')
    if (doc['kind']!='epoch_training_state' or doc['plan_sha256']!=plan_sha
            or doc['official_sha256']!=plan['weights_sha256']):
        raise ValueError('checkpoint belonged to another run, plan or official initialization')
    e,u=doc['epoch'],doc['update']
    per=plan['images']//plan['accumulate']
    if type(e) is not int or type(u) is not int or not 1 <= e <= plan['epochs'] or u!=e*per:
        raise ValueError('not an exact full completed epoch')
    random.Random().setstate(doc['python_rng'])
    if any(not isinstance(doc[k],torch.Tensor) or
           doc[k].device.type!='cpu' or doc[k].dtype!=torch.uint8 or doc[k].ndim!=1 or not doc[k].numel()
           for k in ('torch_rng','cuda_rng')):
        raise ValueError('unexpected Torch serialized RNG')
    g,=doc['optimizer']['param_groups']
    lst=g['params']
    if (len(lst)!=356 or len(set(lst))!=len(lst) or not set(doc['optimizer']['state'])<=set(lst)
            or g['fused'] is not True or tuple(g['betas'])!=(.9,.999) or g['eps']!=1e-8
            or g.get('amsgrad',False) or g.get('maximize', False)
            or g['weight_decay']!=plan['weight_decay']
            or not math.isclose(g['lr'],F.learning_rate(plan,u-1),rel_tol=1e-12,abs_tol=0)):
        raise ValueError('optimizer group or stored schedule disagreed with validated #145')
    for s in doc['optimizer']['state'].values():
        if set(s)!={'step','exp_avg','exp_avg_sq'} or not 1<=float(s['step'])<=u:
            raise ValueError('bad AdamW step or moment schema')
        if any(s[k].dtype!=torch.float32 or s[k].device.type!='cpu'
               for k in ('exp_avg','exp_avg_sq')):
            raise ValueError('expected FP32 saved moment buffers')
    tensors=doc['trainable_model_state']
    if (not tensors or any(n.startswith('backbone.') or not isinstance(v,torch.Tensor) or
                           v.device.type!='cpu' for n,v in tensors.items())):
        raise ValueError('expected CPU non-backbone model state only')
    return dict(epoch_completed=e,update_completed=u,next_epoch=e+1,
                next_lr=F.learning_rate(plan,u) if e<plan['epochs'] else None,
                python_rng=True,torch_cpu_rng=True,torch_cuda0_rng=True,numpy_rng='numpy_rng' in doc)


def capture_numpy():
    """For future checkpoint-writing versions only, not an edit to active #145."""
    import numpy as np
    name, keys, pos, flag, cached = np.random.get_state()
    return dict(kind=name,keys=keys.tolist(),pos=pos,has_gauss=flag,cached_gaussian=cached)


def merge_nonbackbone(doc, model, torch, official_sha):
    """Restore into a verified fresh CPU (or CUDA) model without touching Swin."""
    if official_sha!=doc['official_sha256']:
        raise ValueError('frozen backbone source no longer matches')
    current=model.state_dict()
    subset=doc['trainable_model_state']
    if {k for k in current if not k.startswith('backbone.')}!=set(subset):
        raise ValueError('model keys changed')
    if any(v.shape!=current[k].shape or v.dtype!=current[k].dtype for k,v in subset.items()):
        raise ValueError('model shape/dtype mismatch')
    with torch.no_grad():
        for n,v in subset.items():current[n].copy_(v)


def restore_cuda_epoch(doc, model, optimizer, plan, plan_sha, official_sha, *,
                       reviewed_legacy_numpy_unused=False):
    """Only call inside a future authorized resume service after model build."""
    import torch
    summary=validate(doc,plan,plan_sha)
    if summary['next_lr'] is None:
        raise ValueError('all formal updates already completed; do not restart training')
    if 'numpy_rng' not in doc and not reviewed_legacy_numpy_unused:
        raise ValueError('older checkpoint has no NumPy snapshot; explicit known-use review required')
    group,=optimizer.param_groups
    old,=doc['optimizer']['param_groups']
    states=doc['optimizer']['state']
    want=[p for k,p in model.named_parameters() if not k.startswith('backbone.') and p.requires_grad]
    assert [id(p) for p in group['params']]==[id(p) for p in want]
    if not torch.cuda.is_initialized() or not torch.cuda.device_count()==1 or             not all(p.device.type=='cuda' and p.dtype==torch.float32 for p in want) or             not all(not p.requires_grad and p.grad is None for p in model.backbone.parameters()) or             any(m.training for m in model.backbone.modules()):
        raise ValueError('restore only into the exact frozen model on CUDA:0')
    for uid,param in zip(old['params'],want):
        if uid in states and any(states[uid][k].shape!=param.shape
                                 for k in ('exp_avg','exp_avg_sq')):
            raise ValueError('AdamW parameter order or shape changed')
    merge_nonbackbone(doc,model,torch,official_sha)
    optimizer.load_state_dict(doc['optimizer'])
    optimizer.zero_grad(set_to_none=True)
    random.setstate(doc['python_rng'])
    if 'numpy_rng' in doc:
        import numpy as np
        n=doc['numpy_rng']
        np.random.set_state((n['kind'],np.array(n['keys'],dtype=np.uint32),n['pos'],
                             n['has_gauss'],n['cached_gaussian']))
    torch.set_rng_state(doc['torch_rng'])
    torch.cuda.set_rng_state(doc['cuda_rng'],0)
    # Restore before creating any new DataLoader iterator.
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--checkpoint-sha256',required=True)
    args=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise PermissionError('CPU inspection must start with CUDA masked')
    val=validate(open_verified(args.checkpoint,args.checkpoint_sha256),F.config(),F.digest(F.PLAN))
    import torch
    assert not torch.cuda.is_initialized()
    print(json.dumps(val,indent=2))


if __name__=='__main__':
    main()
