"""Restore the pinned canonical L fit/export, with exact epoch checkpoint seals."""
import hashlib
import json
import os
from pathlib import Path
import sys

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'base'))
import recovery as R
import continue_entry as C
import formal as F
import epoch_resume_prep as E
from memory_evidence import snapshot

WATCH={'last_reserved_warning':False}
def note_memory(torch, plan):
    val=int(torch.cuda.max_memory_reserved())
    if not WATCH['last_reserved_warning'] and val>int(7.35*(1<<30)):
        print(json.dumps(dict(event='TORCH_RESERVE_WARNING_NOT_CUDA_OOM',
              **snapshot(torch.cuda))),flush=True)
        WATCH['last_reserved_warning']=True
    return val
F.budget_guard=note_memory

def sha(v,torch):
    h=hashlib.sha256()
    def update(t):
        if torch.is_tensor(t):
            h.update(str((t.dtype,tuple(t.shape))).encode())
            x=t.detach().to('cpu').contiguous().reshape(-1).view(torch.uint8)
            h.update(memoryview(x.numpy()))
        elif isinstance(t,dict):
            for k in sorted(t,key=str):update(k);update(t[k])
        elif isinstance(t,(list,tuple)):
            h.update(b'[')
            for k in t:update(k)
            h.update(b']')
        else:h.update(json.dumps(t,sort_keys=True,allow_nan=False).encode()+b'\0')
    update(v)
    return h.hexdigest()

def witness(d,ctx,torch):
    u=d['update'];e=d['epoch']; p=C.proposed();b=F.config()
    assert 4200<u<=16800 and u==e*700 and len(d['trainable_model_state'])>=356
    C.boundary(d,b,p,e+1,ctx['parent_e6_sha256'])
    ob=d['optimizer']
    assert len(ob['state'])==356 and {int(v['step'].item()) for v in ob['state'].values()}=={u}
    clock=dict(phase_plan=F.digest(C.NEW),update=u,scaler='DISABLED_ORIGINAL',ema='DISABLED_ORIGINAL')
    sampler=dict(order='Random(seed+epoch) shuffle; batched sampler',seed=b['seed'],
                 epoch=e+1,next_microbatch=0,train_sha256=b['train_sha256'])
    sig=dict(model=sha((d['official_sha256'],d['trainable_model_state']),torch),
              optimizer=sha(ob,torch),scheduler=sha(clock,torch),sampler=sha(sampler,torch),
              rng=sha({k:d[k] for k in ('torch_rng','cuda_rng','python_rng','numpy_rng')},torch),
              scaler='DISABLED_ORIGINAL',ema='DISABLED_ORIGINAL')
    nxt=C.phase_lr(u,p) if u<16800 else ob['param_groups'][0]['lr']
    return dict(identity=ctx['identity'],cursor=dict(update=u,next_epoch=e+1,next_microbatch=0),
                pending_accumulation=0,state_sha256=sig,lrs=[ob['param_groups'][0]['lr']],next_lrs=[nxt])

def inspect_checkpoint(f,ctx,torch):
    return witness(torch.load(f'/proc/self/fd/{f.fileno()}',map_location='cpu',
                              mmap=True,weights_only=True),ctx,torch)

def teach(ctx):
    import argparse,random,torch
    claim=ctx['claim']; identity=R.Identity(**ctx['identity'])
    p=C.proposed()
    source=Path(ctx['source'])
    out=Path(ctx['out'])
    epoch_start,epoch_end=C.SEGS[ctx['segment']]
    h=ctx['source_sha256']
    inv=os.environ['INVOCATION_ID']
    assert R.INV.fullmatch(inv)
    wk={'completed':(epoch_start-1)*700}
    def progress(path,record):
        if isinstance(record.get('update'),int):wk['completed']=record['update']
        old_progress(path,record)
    old_progress=F.progress;F.progress=progress
    before_use=None
    C.SEGS[ctx['segment']]=(ctx['begin'],epoch_end)
    def save(torch,dst,payload):
        assert wk['completed']==payload['update']
        marker=R.seal_checkpoint(Path(ctx['rolling']),identity,lambda f:torch.save(payload,f),
                               lambda f:inspect_checkpoint(f,ctx,torch))
        stored=R.read(marker)
        # Every seal is a genuinely completed epoch boundary. The master,
        # its external segment-final states and the immutable e6 are not rolling.
        if dst.name!='last-complete-epoch.ckpt':
            os.link(marker.parent/stored['payload'],dst)
            R.fsync_parent(dst.parent)
        for prior in marker.parent.glob('update-*.seal.json'):
            if prior==marker:continue
            prior_doc=R.read(prior)
            if prior_doc['witness']['cursor']['update']<stored['witness']['cursor']['update']:
                prior.unlink()
                (prior.parent/prior_doc['payload']).unlink()
        R.fsync_parent(marker.parent)
    F.atomic_torch_save=save
    def before(doc,opt,model,base,torch):
        nonlocal before_use
        # These are observed actual live training states, not an echoed receipt.
        if claim['attempt']:
            import numpy as np
            old=ctx['retry_checkpoint']
            actual=dict(doc,
                 trainable_model_state=F.trainable_state(model,torch),
                 optimizer=F.to_cpu(torch,opt.state_dict()),torch_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state(0),python_rng=random.getstate(),numpy_rng=E.capture_numpy())
            R.seal_restored(out/'restored.json',old,witness(actual,ctx,torch),identity,claim,inv)
            del actual
        note=Path(ctx['out'])/'before-first-update.json'
        R.publish(note,dict(status='FROZEN_STATE_LOADED_BEFORE_REAL_UPDATE',
          update=doc['update'],epoch=ctx['begin'],original_e6_sha256=ctx['parent_e6_sha256'],
          source_sha256=h,real_optimizer_slots=len(opt.state),opt_saved_lr=opt.param_groups[0]['lr'],
          next_lr=C.phase_lr(doc['update'],p),
          original_numpy_state_present='numpy_rng' in doc,real_cuda=True,invocation=inv))
    before_use=before
    C.RESTORE_HOOK=before_use
    try:
        C.main(argparse.Namespace(root=C.ROOT,segment=ctx['segment'],parent_e6_sha256=ctx['parent_e6_sha256'],
          resume=source,resume_sha256=h,out=out,approval=Path(ctx['permit'])),p)
        term=R.read(out/'segment-terminal.json')
        assert term['absolute_updates']==identity.updates
        R.publish(out/'complete-authenticated.json',dict(schema='mmd-worker-complete-v1',
          run=ctx['identity'],nonce=claim['nonce'],attempt=claim['attempt'],invocation=inv,
          completed_update=identity.updates,artifact_sha256=term['boundary_state_sha256']))
    except Exception as exc:
        # An operational exception never writes a model boundary. The helper
        # uses exact class/MMD invocation evidence before it may authorize retry.
        R.record_exception(Path(ctx['failure']),exc,identity,claim,inv,wk['completed'],
                           torch.cuda.OutOfMemoryError,getattr(torch,'AcceleratorError',None))
        raise

if __name__=='__main__':
    if sys.argv[1]=='train':
        teach(R.read(Path(sys.argv[2])))
    elif sys.argv[1]=='export':
        import runpy
        sys.argv=[str(D/'base/export_milestone_dual.py'),*sys.argv[1:]]
        runpy.run_path(sys.argv[0],run_name='__main__')
    elif sys.argv[1]=='publish':
        import runpy
        sys.argv=[str(D/'base/materialize_milestone.py'),*sys.argv[2:]]
        runpy.run_path(sys.argv[0],run_name='__main__')
    else:raise ValueError('unexpected scope')
