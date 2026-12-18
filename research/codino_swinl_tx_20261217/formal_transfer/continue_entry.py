"""Prepared e6->e24 continuation, independent approval required, never enrolls."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import time

import formal as F
import epoch_resume_prep as E

HERE=Path(__file__).resolve().parent
NEW=HERE/'continue_6_to_24.json'
SCOPE='formal_swinl_6_to_24_independent_extension'
ROOT=Path('/home/luqie/projects/mmd')
SEGS={'7-10':(7,10),'11-20':(11,20),'21-24':(21,24)}
RESTORE_HOOK=None


def proposed():
    return json.loads(NEW.read_text())


def phase_lr(global_completed,p):
    t=p['continuation']
    j=global_completed-p['source_training']['required_successful_updates']
    n=t['new_updates'];ww=t['warmup_updates']
    lo,hi,end=t['lr_first'],t['lr_peak'],t['lr_last']
    if not 0<=j<n:raise ValueError('wrong absolute extension step')
    if j<ww:return lo+(hi-lo)*j/(ww-1)
    return end+(hi-end)*(1+math.cos(math.pi*(j-ww)/(n-ww-1)))/2


def legacy_validate(doc,base,p):
    b=p['source_training']
    z=E.validate(doc,base,b['old_plan_sha256'])
    if z['epoch_completed']!=6 or z['update_completed']!=4200:
        raise ValueError('requires genuine original finished e6, not e5 or inference')
    assert z['next_lr'] is None
    return z


def boundary(t,base,p,begin,parent_hash):
    if begin==7:return legacy_validate(t,base,p)
    import torch
    if set(t)!={'kind','epoch','update','parent_e6_sha256','extension_plan_sha256',
                'official_sha256','trainable_model_state','optimizer','torch_rng',
                'cuda_rng','python_rng','numpy_rng'}:
        raise ValueError('incomplete extension training state')
    if (t['kind']!='extension_epoch_training_state'
            or t['parent_e6_sha256']!=parent_hash
            or t['extension_plan_sha256']!=F.digest(NEW)
            or t['official_sha256']!=base['weights_sha256']
            or t['epoch']!=begin-1 or t['update']!=(begin-1)*700):
        raise ValueError('wrong extension parent or position')
    g,=t['optimizer']['param_groups']
    assert g['fused'] is True and len(g['params'])==356
    assert len(set(g['params']))==356 and tuple(g['betas'])==(.9,.999)
    assert g['weight_decay']==base['weight_decay'] and g['eps']==1e-8
    assert not g.get('amsgrad',False) and not g.get('maximize',False)
    assert math.isclose(g['lr'],phase_lr(t['update']-1,p),rel_tol=1e-12)
    for k,v in t['optimizer']['state'].items():
        assert k in g['params'] and set(v)=={'step','exp_avg','exp_avg_sq'}
        assert 1<=int(v['step'])<=t['update']
        assert v['exp_avg'].dtype==v['exp_avg_sq'].dtype==torch.float32
    random.Random().setstate(t['python_rng'])
    for key in ('torch_rng','cuda_rng'):
        u=t[key];assert u.device.type=='cpu' and u.dtype==torch.uint8 and u.ndim==1
    return dict(epoch_completed=t['epoch'],update_completed=t['update'],numpy_rng=True)


def restore_numpy(np, saved):
    np.random.set_state((saved['kind'], np.array(saved['keys'],dtype=np.uint32),
                        saved['pos'],saved['has_gauss'],saved['cached_gaussian']))


def release(args,p):
    a=json.loads(args.approval.read_text())
    requested=a.get('gpu_seconds')
    required=('extension_plan_sha256','entry_sha256','parent_e6_sha256','resume_sha256',
              'owner_authorization','gpu_seconds','segment','scope',
              'remaining_train_gpu_seconds','remaining_total_gpu_seconds')
    if not set(required)<=set(a) or not str(a.get('owner_authorization')).startswith('Sentinel_')             or a['scope']!=SCOPE or a['segment']!=args.segment             or a['extension_plan_sha256']!=F.digest(NEW) or a['entry_sha256']!=F.digest(__file__)             or a['parent_e6_sha256']!=args.parent_e6_sha256 or a['resume_sha256']!=args.resume_sha256             or type(requested) is not int or not 30<requested<=min(
                a['remaining_train_gpu_seconds'],a['remaining_total_gpu_seconds'],
                p['proposed_extension_hard_resources']['gpu_train_minutes']*60):
        raise PermissionError('future owner, exact release and remaining real budget required')
    if args.segment=='7-10' and args.parent_e6_sha256!=args.resume_sha256 and a.get('typed_retry_checkpoint_sha256')!=args.resume_sha256:
        raise PermissionError('first extension must use the actual e6 file')
    if not args.resume.is_absolute():
        raise ValueError('require exactly pinned resume file')
    sys.path.insert(0,str(args.root/F.CACHE));from isolate_a import lease
    lease()
    return float(os.environ['MMD_CODINO_GPU_T0'])+requested-5


def main(args,p):
    base=F.config();begin,end=SEGS[args.segment]
    assert F.digest(F.PLAN)==p['source_training']['old_plan_sha256']
    due=release(args,p)
    # Load trusted source separately, preserving real optimizer payload. No
    # training state is invented by this entry. Old preparation has no lease.
    from verify_e6_source import pinned_read
    d, _, _ = pinned_read(args.resume,args.resume_sha256)
    b=boundary(d,base,p,begin,args.parent_e6_sha256)
    F.require_time(due,15)
    args.out.mkdir(parents=True,exist_ok=False)
    model,fit,freeze,torch=F.setup(args,base,due)
    import numpy as np
    from feed import loader
    from fused_msda import COUNTS
    from ops_bridge import CALLS
    E.merge_nonbackbone(d,model,torch,base['weights_sha256'])
    model.cuda().train()
    model.data_preprocessor._non_blocking=True
    sig=freeze.signature(model)
    params=freeze.opt_groups(model)
    assert len(params)==356
    opt=torch.optim.AdamW(params,lr=base['peak_lr'],betas=(.9,.999),
                          weight_decay=base['weight_decay'],fused=True)
    old,=d['optimizer']['param_groups']
    for i,q in zip(old['params'],params):
        s=d['optimizer']['state'].get(i)
        if s:assert q.shape==s['exp_avg'].shape==s['exp_avg_sq'].shape
    opt.load_state_dict(d['optimizer'])
    opt.zero_grad(set_to_none=True)
    random.setstate(d['python_rng'])
    if 'numpy_rng' in d:
        restore_numpy(np,d['numpy_rng'])
    else:
        assert begin==7 # documented legacy omission; deterministic NEW state only
        np.random.seed(base['seed'])
    torch.set_rng_state(d['torch_rng'])
    torch.cuda.set_rng_state(d['cuda_rng'],0)
    if RESTORE_HOOK is not None: RESTORE_HOOK(d,opt,model,base,torch)
    del d
    fit.safe_loss(model,torch,'cuda')
    data=fit.annotation()
    assert len(data)==1400
    step=b['update_completed']
    first=True
    F.budget_guard(torch,base)
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(begin,end+1):
        rows=F.order(data,base['seed'],epoch)
        it=iter(loader(rows)); times=[]; losses=[]; ep_lr=phase_lr(step,p)
        for j in range(0,len(rows),2):
            F.require_time(due,3)
            tt=time.monotonic()
            lr=phase_lr(step,p)
            opt.param_groups[0]['lr']=lr
            opt.zero_grad(set_to_none=True)
            msda=CALLS['msda']; f0=COUNTS['fused_forward']; b0=COUNTS['fused_backward']
            keep=[]
            for k in range(2):
                raw=next(it)
                assert raw[3]['img_id']==rows[j+k][0]['id']
                pack=fit.native_pack(model,raw,pin=True)
                del raw
                assert tuple(pack['inputs'].shape)==(1,3,768,1365)
                loss,parts=fit.loss_parts(model,pack,torch,'cuda')
                (loss/2).backward()
                keep.append(loss.detach())
                del loss,parts,pack
                F.budget_guard(torch,base)
            assert not COUNTS['cpu_reference'] and COUNTS['fused_backward']>b0
            assert 0<COUNTS['fused_forward']-f0==CALLS['msda']-msda
            g=torch.nn.utils.clip_grad_norm_(params,base['clip_grad'],error_if_nonfinite=True)
            if first:
                fit.save(args.out/'resumed_gradients.json',freeze.group_grad(model))
                first=False
            opt.step()
            n=float(torch.stack(keep).mean()); gn=float(g)
            assert math.isfinite(n) and math.isfinite(gn) and gn>0
            del keep,g
            step+=1; elapsed=time.monotonic()-tt; times.append(elapsed);losses.append(n)
            F.progress(args.out,dict(epoch=epoch,update=step,lr=lr,loss=n,grad_norm=gn,
                      elapsed=elapsed,reserved=F.budget_guard(torch,base)))
        del it
        freeze.check_immutable(model,sig)
        opt.zero_grad(set_to_none=True)
        F.require_time(due,10)
        assert step==epoch*700
        payload=dict(kind='extension_epoch_training_state',epoch=epoch,update=step,
            parent_e6_sha256=args.parent_e6_sha256,extension_plan_sha256=F.digest(NEW),
            official_sha256=base['weights_sha256'],trainable_model_state=F.trainable_state(model,torch),
            optimizer=F.to_cpu(torch,opt.state_dict()),torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(0),python_rng=random.getstate(),
            numpy_rng=E.capture_numpy())
        name=f'epoch-{epoch:02d}-compact.ckpt' if epoch==end else 'last-complete-epoch.ckpt'
        dest=args.out/name
        F.atomic_torch_save(torch,dest,payload)
        del payload
        fit.save(args.out/f'epoch-{epoch:02d}-log.json',
            dict(epoch=epoch,global_updates=step,avg_loss=statistics.mean(losses),
                lr_first=ep_lr,lr_last=lr,median_s=statistics.median(times),
                p95_s=sorted(times)[int((len(times)-1)*.95)],
                reserved=torch.cuda.max_memory_reserved(),allocated=torch.cuda.max_memory_allocated()))
    fit.save(args.out/'segment-terminal.json',dict(status='SEGMENT_TRAIN_COMPLETE',
            absolute_updates=step,epoch=end,boundary_state_sha256=F.digest(dest),
            next_eval_authorized=False,consumed_no_h600=True,dispatch=dict(COUNTS)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    sub.add_parser('plan')
    i=sub.add_parser('inspect-resume')
    i.add_argument('--segment',choices=SEGS,required=True)
    i.add_argument('--resume',type=Path,required=True)
    i.add_argument('--resume-sha256',required=True)
    i.add_argument('--parent-e6-sha256',required=True)
    q=sub.add_parser('train')
    q.add_argument('--segment',choices=SEGS,required=True)
    for name in ('approval','resume','parent-e6-sha256','resume-sha256','out'):
        q.add_argument('--'+name,required=True,type=Path if name in ('approval','resume','out') else str)
    a=p.parse_args()
    a.root=ROOT
    P=proposed()
    if a.action=='plan':
        print(json.dumps(dict(proposal=P,entry_sha256=F.digest(__file__),segments=SEGS),indent=2))
    elif a.action=='inspect-resume':
        if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
            raise PermissionError('resume inspection must run with GPU masked')
        from verify_e6_source import pinned_read
        base=F.config()
        assert F.digest(F.PLAN)==P['source_training']['old_plan_sha256']
        begin=SEGS[a.segment][0]
        if begin==7 and a.resume_sha256!=a.parent_e6_sha256:
            raise ValueError('first resume is not the independently pinned e6 source')
        d,h,st=pinned_read(a.resume,a.resume_sha256)
        b=boundary(d,base,P,begin,a.parent_e6_sha256)
        print(json.dumps(dict(status='PASS_CPUMMAP_RESUME_SCHEMA_NOT_CUDA',
            checkpoint_sha256=h,bytes=st.st_size,global_updates=b['update_completed'],
            next_global_update=b['update_completed']+1,next_epoch=begin,
            next_lr=phase_lr(b['update_completed'],P),numpy_rng=b['numpy_rng'],
            official_swin_sha256=d['official_sha256'],field_keys=sorted(d),
            adamw_set=len(d['optimizer']['state']),original_dose_still_frozen=True),
            indent=2))
    elif a.action=='train':
        main(a,P)
