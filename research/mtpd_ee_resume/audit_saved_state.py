"""CPU-only restore validation; no model constructor, dataset, inference, CUDA or optimizer update."""
import ast,copy,json,os,sys,time,resource
from pathlib import Path
import random
import numpy as np
import torch
import run_ee as R

def main(expected):
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and len(os.sched_getaffinity(0))==1
    assert not torch.cuda.is_initialized()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    p=R.permit(expected)
    last=R.checked(R.LEG/'EE/last.pth',R.OLD_LAST)
    state=torch.load(last,map_location='cpu',weights_only=False,mmap=True)
    hist=R.read(R.checked(R.LEG/'EE/identity.json',p['old_identity_sha256']))
    assert state['next_epoch']==1 and state['global_update']==state['ema_updates']==state['ema_bn_reference_updates']==700
    assert state['scheduler']==dict(policy='linear-100-then-constant-v1',global_update=700) and state['gate_state']['status']=='passed'
    assert hist['mode']=='train' and hist['precision']=='BF16+FP32' and hist['data']['image_order_sha256']==R.ORDER
    assert hist['teacher_schedule']==['ECDet','ECDet']
    assert all(k in state for k in ('model','ema','optimizer','initial_bn','ema_bn_reference'))
    opt=state['optimizer']
    cur=[int(t['step'].item()) for t in opt['state'].values()]
    assert cur and min(cur)>0 and max(cur)==700 and bool(opt['param_groups'])
    rng=state['rng'];assert len(rng['torch_cuda'])==1 and rng['torch_cuda'][0].dtype==torch.uint8 and rng['torch_cuda'][0].numel()>0
    random.setstate(rng['python']); np.random.set_state(rng['numpy']);torch.set_rng_state(rng['torch_cpu'])
    newrng=np.random.get_state()
    assert random.getstate()==rng['python'] and newrng[0]==rng['numpy'][0] and np.array_equal(newrng[1],rng['numpy'][1]) and newrng[2:]==rng['numpy'][2:]
    assert torch.equal(torch.get_rng_state(),rng['torch_cpu'])
    m=R.DEP/'research/heterogeneous_kd/train.py'
    t=ast.parse(m.read_text());n=next(v for v in t.body if isinstance(v,ast.FunctionDef) and v.name=='ee_identity_pair')
    ns=dict(json=json,CODE_ROOT=R.DEP)
    exec(compile(ast.Module(body=[n],type_ignores=[]),str(m),'exec'),ns)
    curid=copy.deepcopy(state['identity'])
    curid['source']['code_checkout']=str(R.DEP)
    curid['source']['sources']['research/heterogeneous_kd/train.py']=p['new_source_sha256']
    check=ns['ee_identity_pair'];check(state['identity'],curid,(p,hist))
    for k in ('seed','teacher_schedule'):
        bad=copy.deepcopy(curid);bad[k]=None
        try:check(state['identity'],bad,(p,hist))
        except ValueError:pass
        else:raise AssertionError('Changed identity was accepted: '+k)
    bad=copy.deepcopy(curid);bad['source']['sources']['research/heterogeneous_kd/train.py']=p['old_source_sha256']
    try:check(state['identity'],bad,(p,hist))
    except ValueError:pass
    else:raise AssertionError('Old SHA was reported as actual recovery runtime')
    assert not torch.cuda.is_initialized()
    print(json.dumps(dict(checkpoint_sha256=R.OLD_LAST,next_epoch=1,global_update=700,ema_updates=700,
          optimization_state_tensors=len(opt['state']),adam_step_min=min(cur),adam_step_max=max(cur),model_entries=len(state['model']),
          ema_entries=len(state['ema']['module']),scheduler=state['scheduler'],rr='CPU RNG restored exactly (no CUDA context)',
          cuda_rng_state_nbytes=rng['torch_cuda'][0].numel(),source_pair_exact=True,other_identity_mutation_refused=True,
          actual_full_CUDA_restore_runtime_required=True,teacher=hist['teacher_schedule'],data=hist['data'],
          process_cpu_s=time.process_time(),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),sort_keys=True))
if __name__=='__main__':main(sys.argv[1])
