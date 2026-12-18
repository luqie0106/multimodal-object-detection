"""CPU-only signer for exact B50 training and fixed export. It cannot launch or enqueue."""
import argparse
import json
import os
from pathlib import Path
import shutil

from b50_guard import ROOT, B, terminal, check, read, sha
from b50_continue import tick, fraction

SCOPE='MMD_B50_CONTINUATION_SEPARATELY_AUTHORIZED'
LR_AUTH='Sentinel_3795391389e48191bc0129586ef3b6da'
B_SMOKE=ROOT/'runs/research/astra-codetr-swinb-b10-gpu-double-restore-20261218a-v4/complete.json'
BASE=ROOT/'runs/research/astra-codetr-swinb-b50-continue-20261218a'
MAXTRAIN=30000
MAXCPU=33000
MAXWALL=31200
MAXDISK=8<<30
G=1<<30


def proof(q):
    b=read(check(B_SMOKE,q['b_smoke_sha256']))
    if b['outcome']!='DOUBLE_GPU_RESTORE_VERIFIED_NO_FORMAL_TRAINING' or not b['verified_gpu_release'] or len(b['phases'])!=2 or b['formal_train_started']:
        raise ValueError('genuine independent B double-restore with safe release is mandatory')
    for name,updates in (('first',7002),('second',7003)):
        x=b['phases'][name]
        if x['result']['end_updates']!=updates or x['gpu_after']['apps']:
            raise ValueError('B smoke diagnostic clock or expired release')
    l=ROOT/'runs/research/astra-codino-l-e7-one-update-20261218a/complete.json'
    if q['l_smoke_terminal']!=str(l):raise ValueError('wrong L E7 diagnostic')
    native=read(check(l,q['l_smoke_sha256']))
    if (native.get('outcome')!='E7_SINGLE_UPDATE_VERIFIED_NO_FORMAL_TRAINING' or native.get('child_return')!=0
        or native['gpu_after']['compute_apps'] or not native['verified_gpu_release'] or native['allowed_to_start_L_formal']):
        raise ValueError('independent L diagnostic release invalid')
    inner=read(check(l.parent/'probe/exactly-one-update.json',native['smoke_receipt_sha256']))
    if (inner.get('status')!='PASS_GPU_E7_UPDATE4201_SMOKE_NOT_CONTINUATION' or inner['epoch']!=7
        or inner['update']!=4201 or inner['steps']!=1 or inner['microbatches']!=2 or inner['lr']!=1e-6
        or inner['long_training_authorized'] or inner['test1000'] or inner['h600']):
        raise ValueError('not exact observed L single step at loaded E6 LR')
    return b


def load_history(prior_epoch):
    result=[]
    for epoch in (20,30,40,50):
        if epoch>prior_epoch:break
        d=BASE/f'block-{epoch}'
        fit=read(d/'fit-release.json')
        if fit['outcome']!='B50_EXACT_BLOCK_AND_SAFE_RELEASE' or fit['epoch']!=epoch or not fit['gpu_released']:
            raise ValueError('past training phase not safely sealed')
        if fit['updates']!=700*epoch:raise ValueError('absolute clock lost')
        p=d/'fit'/f'epoch-{epoch:02d}'/'manifest.json'
        t=read(check(p,fit['milestone_sha256']))
        if t['completed_epoch']!=epoch or t['updates']!=700*epoch:
            raise ValueError('prior full restart and pair not sealed at exact dose')
        result.append((p,fit,t))
    return result


def block(source,pin,epoch):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise ValueError('manifest staging must be explicitly CUDA hidden')
    q=read(check(source,pin))
    for name,h in q['source'].items():check(source.parent/name,h)
    if q['scope']!=SCOPE or q['owner_approval']!=LR_AUTH or q['target_updates']!=35000 or q['fit_time_gpus']!=MAXTRAIN:
        raise ValueError('outside independently approved formal schedule')
    if epoch not in (20,30,40,50):raise ValueError('exact milestone only')
    b=proof(q)
    bm,status=terminal()
    if bm is None or bm.result_meta['sha256']!=b['original_resume_sha256']:
        raise ValueError('no intact real first 10 checkpoint: '+status)
    hs=load_history(epoch-10)
    total_gpu=sum(f['actual_gpu_lock_s'] for _,f,_ in hs)
    total_cpu=sum(f['actual_cpu_core_s'] for _,f,_ in hs)
    total_wall=sum(f['actual_wall_s'] for _,f,_ in hs)
    # Equal per-block budget; no new GPU allocation, use saved budgets only with independent release.
    nominal=int(q['fit_block_gpu_s'])
    if not 0<nominal<=7500:raise ValueError('cannot stretch a nominal ten-epoch budget')
    gpu_s=int(min(nominal,MAXTRAIN-total_gpu))
    if gpu_s<60 or MAXCPU-total_cpu<60 or MAXWALL-total_wall<60:
        raise TimeoutError('cumulative formal train budget already insufficient')
    d=BASE/f'block-{epoch}'
    if d.exists() or shutil.disk_usage(BASE.parent).free<2*G:raise ValueError('no new exclusive milestone space')
    d.mkdir(parents=True,exist_ok=False)
    if hs:
        pf,_,mt=hs[-1]; prior=pf.parent/'resume-full.ckpt'
        hp=sha(pf); h=sha(check(prior,mt['ckpt_sha256']))
    else:
        prior=bm.resume; h=bm.result_meta['sha256']; hp=sha(bm.fit_release)
    fit=dict(scope=SCOPE,profile='last_stage',owner_approval=LR_AUTH,
             original_b10_fit_release_sha256=sha(bm.fit_release),original_b10_resume_sha256=bm.result_meta['sha256'],
             output=str(d/'fit'),prior_epoch=epoch-10,target_epoch=epoch,max_updates=35000,
             runner_sha256=sha(Path(__file__).with_name('b50_continue.py')),
             guard_sha256=sha(Path(__file__).with_name('b50_guard.py')),
             segment_gpu_seconds=gpu_s,previous_total_gpu_seconds=total_gpu,
             reserved_cap_bytes=int(7.35*G),disk_cap_bytes=2*G,continuation_protocol_sha256=q['continuation_protocol_sha256'],
             prior_checkpoint=str(prior),prior_checkpoint_sha256=h,prior_manifest_sha256=hp,
             remaining_train_cpu_core_s=MAXCPU-total_cpu,remaining_train_wall_s=MAXWALL-total_wall,
             formal_owner_release_sha256=pin,smoke_state_never_used=True)
    tick(d/'fit.permit.json',fit)
    e10p=read(B/'preflight.json')
    template=dict(authorization=LR_AUTH,scope='B50_LOCKED_MILESTONE_1_H600_FORWARD_DUAL',
                  epoch=epoch,updates=epoch*700,gpu_seconds=720,
                  h600_manifest_sha256=e10p['h_manifest_sha256'],
                  epoch_directory=str(d/'fit'/f'epoch-{epoch:02d}'),
                  checkpoint_pair_sha256=None)
    tick(d/'export.template.json',template)
    tick(d/'release-contract.json',dict(approval=LR_AUTH,formal_manifest=pin,
         fit_permit_sha256=sha(d/'fit.permit.json'),export_template_sha256=sha(d/'export.template.json'),
         fit_max_new_gpu_s=gpu_s,formal_update_index_bounds=[(epoch-10)*700,epoch*700-1],
         expected_next_lr_multiplier=fraction((epoch-10)*700),prior_checkpoint_sha256=h,
         exact_historical_h600_scope=True,no_Test1000=True,queue_started=False))
    print(json.dumps(dict(status='CPU_STAGED_ONLY',path=str(d),epoch=epoch,manifest=sha(d/'release-contract.json'))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('formal_owner_manifest',type=Path);p.add_argument('sha256')
    p.add_argument('epoch',type=int,choices=(20,30,40,50));a=p.parse_args()
    block(a.formal_owner_manifest,a.sha256,a.epoch)
