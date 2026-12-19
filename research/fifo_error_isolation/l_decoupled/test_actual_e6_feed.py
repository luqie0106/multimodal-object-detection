"""Read-only actual E6 optimizer load + native Train1400 next CPU feed; never step."""
import hashlib
import json
import os
from pathlib import Path
import random
import sys

if __name__=='__main__':
    import numpy as np
    import torch
    run=Path(sys.argv[1])
    sys.path.insert(0,str(run/'code/base'))
    import formal as F,continue_entry as C
    from verify_e6_source import pinned_read
    torch.set_num_threads(1)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not torch.cuda.is_initialized()
    root=Path.home()/'projects/mmd'
    e6=root/'runs/research/astra-codino-swinl-source-preserved-20261218a/checkpoint-inode-10498050.ckpt'
    sha='7dc2828e49b02b8b8f5b84956855b2d6fa438336fb0aee130a0dfd3054986b09'
    d,h,_=pinned_read(e6,sha)
    cfg=F.config();plan=C.proposed()
    assert h==sha and C.legacy_validate(d,cfg,plan)['update_completed']==4200
    state=d['optimizer'];g,=state['param_groups']
    # Tensor-only stand-ins of the *actual* ordered slot shapes. This invokes
    # actual AdamW.load_state_dict; no official model construction or update.
    params=[torch.nn.Parameter(torch.empty_like(state['state'][i]['exp_avg'])) for i in g['params']]
    opt=torch.optim.AdamW(params,lr=cfg['peak_lr'],weight_decay=cfg['weight_decay'],fused=True)
    opt.load_state_dict(state)
    assert len(opt.state)==356 and {int(v['step']) for v in opt.state.values()}=={4200}
    assert opt.param_groups[0]['lr']==C.phase_lr(4200,plan)==1e-6
    del opt,params
    sys.path.insert(0,str(root/F.CACHE))
    import fit
    from feed import loader
    data=fit.annotation();order=F.order(data,cfg['seed'],7)
    assert len(order)==1400
    random.setstate(d['python_rng'])
    torch.set_rng_state(d['torch_rng'])
    if 'numpy_rng' in d:C.restore_numpy(np,d['numpy_rng'])
    else:np.random.seed(cfg['seed'])
    it=iter(loader(order[:2]))
    observed=[]
    for i in range(2):
        x,b,y,m=next(it)
        expected=fit.raw_batch(order[i],flip=bool(i%2))
        assert m==expected[3] and all(torch.equal(a,z) for a,z in zip((x,b,y),expected[:3]))
        assert m['img_id']==order[i][0]['id'] and m['flip']==bool(i%2)
        observed.append(hashlib.sha256(x.contiguous().numpy()).hexdigest())
    try:next(it)
    except StopIteration:pass
    else:raise AssertionError('loader test exceeded two CPU microbatches')
    assert not torch.cuda.is_initialized()
    print(json.dumps(dict(outcome='REAL_E6_ADAMW_CPU_LOAD_AND_NATIVE_NEXT_TWO_TRAIN1400_FEEDS',sha256=h,
        optimizer_loaded_slots=356,absolute_update=4200,first_lr=1e-6,checked_microbatches=len(observed),
        deterministic_two_input_witness=observed,optimizer_updates_performed=0,cuda_initialized=False,scope='CPU only')))
