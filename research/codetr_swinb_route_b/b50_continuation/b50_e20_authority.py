"""The owner-approved one E10→E20 queue release; never edits the queue."""
import fcntl
import importlib.util
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import time

from b50_guard import ROOT,B,GPU_LOCK,check,read,sha
from b50_continue import tick
from b50_vram_policy import SOFT
from e20_independent_reader import E10,E10N,E10_RELEASE,exact_base

AUTH='Sentinel_47898b6db79c8191aedd2854f9e226e9'
ID='astra-codetr-b50-e20-rolling-20261219a'
BASE=ROOT/'runs/research'/ID
BLOCK=BASE/'block-20'
SOURCE=BASE/'code'
STATE=ROOT/'runs/ops/training-queue/state.json'
G=1<<30
CPU=8100
WALL=8100
LOCK=7500
GPU_H=720
MEM_GUARD=ROOT/'runs/ops/recovery-memory-v1-20261218a/admission.py'
PY=ROOT/'.r45-envs/ltdetr/bin/python'
BOOT_SAFETY=125
SCIENTIFIC='MMD_B50_CONTINUATION_SEPARATELY_AUTHORIZED'
CHECKPOINT='B50_ATOMIC_EVERY_COMPLETED_EPOCH_V1'
B_SMOKE=ROOT/'runs/research/astra-codetr-swinb-b10-gpu-double-restore-20261218a-v4/complete.json'
L_SMOKE=ROOT/'runs/research/astra-codino-l-e7-one-update-20261218a/complete.json'
R_OLD=ROOT/'runs/research/astra-codetr-swinb-b50-continue-20261218a/block-20/fit-release.json'

def lease():
    fd=int(os.environ['MMD_GPU_LOCK_FD'])
    if not os.path.samefile(f'/proc/self/fd/{fd}',GPU_LOCK):
        raise ValueError('requires the native shared FIFO lease')
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return fd

def vram_fields(q):
    v=q.get('reserved_policy')
    if v is None:return {}  # current frozen hard behavior; no scope expansion
    if (v.get('reserved_mode')!=SOFT or set(v)!={'reserved_mode','reserved_mode_owner_confirmation'}
        or not re.fullmatch(r'Sentinel_[0-9a-f]{32}',v['reserved_mode_owner_confirmation'])
        or v['reserved_mode_owner_confirmation']==AUTH):
        raise PermissionError('separate verified owner confirmation for telemetry-only behavior required')
    return v


def signed(pin):
    q=read(check(SOURCE/'owner-manifest.json',pin))
    if ((q.get('authorization'),q.get('run_id'),q.get('scope'))!=(AUTH,ID,SCIENTIFIC)
        or q.get('approved_epoch_pair')!=[10,20] or q.get('checkpoints')!=CHECKPOINT
        or q['training_limits']!=dict(lock_seconds=LOCK,cpu_core_s=CPU,wall_s=WALL,
          ram_bytes=9*G,reserved_bytes=int(7.35*G),disk_bytes=2*G,swap_bytes=0)
        or q['evaluation_limits']!=dict(lock_seconds=GPU_H,cpu_core_s=1200,wall_s=1800,
          ram_bytes=8*G,reserved_bytes=int(7.35*G),disk_bytes=int(.35*G),swap_bytes=0)):
        raise ValueError('outside the current one E20-only signed release')
    for n,h in q['source'].items():
        if Path(n).name!=n:raise ValueError('independent pinned local source only')
        check(SOURCE/n,h)
    check(MEM_GUARD,q['memory_guard_sha256'])
    vram_fields(q)
    return q

def old_proofs():
    o=read(check(B_SMOKE,'622ded8349cd43e5c5fec67863357ff385ab7df0897c68fd8fb2b2e5e162ad53'))
    l=read(check(L_SMOKE,'b0773a8461ecafeeb2860017cef32a553f0a7818c6c834bef49e20561b6ed652'))
    fail=read(check(R_OLD,'bd5b7d4af3bbcaf693b1eda8cd8ea37da2be00530f82def0b1074411b82c41be'))
    if (o['outcome']!='DOUBLE_GPU_RESTORE_VERIFIED_NO_FORMAL_TRAINING' or o['original_resume_sha256']!=E10
        or o['formal_train_started'] or not o['verified_gpu_release']
        or l['outcome']!='E7_SINGLE_UPDATE_VERIFIED_NO_FORMAL_TRAINING' or not l['verified_gpu_release']
        or fail['outcome']!='ENGINEERING_OR_RESOURCE_STOP' or not fail['gpu_released'] or fail['milestone_sha256']):
        raise ValueError('old re-run exclusion and real proofs invalid')
    return exact_base()

def prepare(pin):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CUDA-masked preparation only')
    q=signed(pin); base=old_proofs()
    if BLOCK.exists() or shutil.disk_usage(BASE).free<3*G:
        raise ValueError('fresh block and safe disk headroom required')
    BLOCK.mkdir(mode=0o700)
    plan=dict(scope=SCIENTIFIC,profile='last_stage',owner_approval=AUTH,checkpoint_policy=CHECKPOINT,
        prior_kind='sealed_ordinary_boundary',original_b10_fit_release_sha256=E10_RELEASE,original_b10_resume_sha256=E10,
        output=str(BLOCK/'fit'),prior_epoch=10,target_epoch=20,max_updates=35000,
        runner_sha256=q['source']['b50_continue.py'],guard_sha256=q['source']['b50_guard.py'],
        segment_gpu_seconds=LOCK,previous_total_gpu_seconds=0,reserved_cap_bytes=int(7.35*G),disk_cap_bytes=2*G,
        continuation_protocol_sha256=q['source']['b50_continue.py'],
        prior_checkpoint=str(base/'final-resume.pth'),prior_checkpoint_sha256=E10,prior_manifest_sha256=E10_RELEASE,
        remaining_train_cpu_core_s=CPU,remaining_train_wall_s=WALL,formal_owner_release_sha256=pin,
        smoke_state_never_used=True)
    plan.update(vram_fields(q))
    tick(BLOCK/'fit.permit.json',plan)
    e10p=read(B/'preflight.json')
    if e10p['h_manifest_sha256']!='1a6bf43a5483a918e96246600bc5beaadae40c9defa7779a2d517bf696ce7657':
        raise ValueError('unknown H600 image-only fixed set')
    tick(BLOCK/'export.template.json',dict(authorization=AUTH,scope='B50_LOCKED_MILESTONE_1_H600_FORWARD_DUAL',
        epoch=20,updates=14000,gpu_seconds=720,h600_manifest_sha256=e10p['h_manifest_sha256'],
        epoch_directory=str(BLOCK/'fit/epoch-20'),checkpoint_pair_sha256=None,independent_reader_sha256=None,
        **vram_fields(q)))
    h=lambda n:sha(BLOCK/n)
    tick(BLOCK/'release-contract.json',dict(owner=AUTH,run_id=ID,formal_manifest=pin,
         fit_permit_sha256=h('fit.permit.json'),export_template_sha256=h('export.template.json'),
         runner_sha256=q['source']['b50_continue.py'],independent_reader_sha256=q['source']['e20_independent_reader.py'],
         prior_resume_sha256=E10,prior_native_sha256=E10N,prior_milestone_immutable=True,
         absolute_updates=[7000,14000],no_e30_plus=True,no_test1000=True))
    cli=['/usr/bin/env','CUDA_VISIBLE_DEVICES=','PYTHONDONTWRITEBYTECODE=1','/usr/bin/python3','-Bu']
    branch=cli+[str(SOURCE/'b50_e20_authority.py')]
    wrap=cli+[str(SOURCE/'dispatch_b50_block.py'),'20']
    spec=dict(id=ID,authorized=True,authorization=AUTH,cwd=str(ROOT),gpu=True,directory=str(BASE/'fifo'),
      terminal_receipt=str(BLOCK/'complete.json'),complete_outcomes=['B50_E20_TRAIN_FORWARD_AND_OFFICIAL_NATIVE_SCORE_COMPLETE'],
      stages=[dict(name='B-E20-prior-CPU-proof',argv=branch+['prior',pin]),
              dict(name='B-E20-exact-fit',argv=wrap+['fit',str(BLOCK)]),
              dict(name='B-E20-independent-CPU-reader',argv=branch+['milestone',pin]),
              dict(name='B-E20-native-raw300-H600',argv=wrap+['forward',str(BLOCK)]),
              dict(name='B-E20-CPU-official-native-score',argv=branch+['score',pin])])
    tick(BASE/'queue.ready.json',spec)
    print(json.dumps(dict(status='READY_TO_ADD_ONLY',spec=str(BASE/'queue.ready.json'),
      sha256=sha(BASE/'queue.ready.json'),fit_permit_sha256=h('fit.permit.json'),pin=pin)))

def resolve_release(pin=None):
    r=read(BLOCK/'release-contract.json')
    if r['owner']!=AUTH or r['run_id']!=ID or (pin is not None and pin!=r['formal_manifest']):
        raise ValueError('wrong separately authorized contract')
    q=signed(r['formal_manifest'])
    for k,n in (('fit_permit_sha256','fit.permit.json'),('export_template_sha256','export.template.json')):
        check(BLOCK/n,r[k])
    if (r['runner_sha256']!=q['source']['b50_continue.py']
        or r['independent_reader_sha256']!=q['source']['e20_independent_reader.py']):
        raise ValueError('independent reader and writer must match original source pins')
    return r

def queue_lock_age():
    r=[v for v in read(STATE)['tasks'] if v['spec']['id']==ID]
    if len(r)!=1 or r[0]['status']!='running' or r[0]['spec']!=read(BASE/'queue.ready.json'):
        raise ValueError('not the one actually running signed FIFO entry')
    return max(0.,time.time()-r[0]['started'])

def gated_reader(phase,pin):
    lease()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('reader wrapper never sees CUDA')
    r=resolve_release(pin);old_proofs()
    name=f'mmd-b-e20-roll-20261219-{phase}'
    mod=importlib.util.spec_from_file_location('native_cpu_guard',MEM_GUARD)
    guard=importlib.util.module_from_spec(mod);mod.loader.exec_module(guard)
    with guard.one_recovery_lease():
        mem=guard.await_low_pressure(check=lambda:None,receipt=lambda _:None,timeout=12,
              memory_limit=4*G,minimum_memory=4*G,minimum_available=7*G,
              swap_limit=0,requested_swap=0)
        aim=50 if phase=='prior' else 90
        cap=int(min(aim,LOCK-queue_lock_age()-8))
        if cap<25:raise TimeoutError('not enough remaining contiguous training lock for CPU reader')
        cmd=['systemd-run','--user','--wait','--pipe','--service-type=exec','--unit='+name]
        for p in ('CPUQuota=100%','Nice=19','IOSchedulingClass=idle','KillMode=control-group','UMask=0077',
                  'LimitCPU='+str(cap),'RuntimeMaxSec='+str(cap),'TimeoutStopSec=3s','MemoryAccounting=yes',
                  *guard.property_args(mem)):
            cmd+=['-p',p]
        for k,v in dict(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
            OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',
            PYTHONPATH=str(ROOT/'runs/research/astra-codetr-swinb-frozen-20261218a/tx-pure')).items():
            cmd+=['--setenv='+k+'='+v]
        cmd += [str(PY),'-Bu',str(SOURCE/'e20_independent_reader.py'),phase]
        subprocess.run(cmd,check=True)
    f=BLOCK/('prior-readback.json' if phase=='prior' else 'independent-e20-readback.json')
    d=read(f);a=queue_lock_age()
    k='E10_ACTUAL_INDEPENDENT_PRIOR_PASS' if phase=='prior' else 'E20_INDEPENDENT_REAL_CPU_MODEL_AND_STATE_PASS'
    if d['outcome']!=k or d['owner']!=AUTH or a>=LOCK:
        raise ValueError('independent CPU reader did not close within original lock')
    tick(BLOCK/f'{phase}-readback-release.json',dict(outcome=k,reader_receipt_sha256=sha(f),
         cpu_upper_bound_s=cap,shared_lease_age_s=a,fit_permit_sha256=r['fit_permit_sha256'],
         gpu_owner='only original FIFO',CUDA=False,test1000=False))

def gated_score(pin):
    lease();r=resolve_release(pin)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('score wrapper must be CUDA hidden')
    fwd=read(BLOCK/'forward-release.json')
    if fwd['outcome']!='B50_EXACT_H600_FORWARD_AND_SAFE_RELEASE' or fwd['gpu_released'] is not True:
        raise ValueError('no real H600 forward and GPU release')
    start=read(BLOCK/'h-forward-start.json')['start_unix']
    cpu=1200-fwd['actual_cpu_core_s']
    p=BLOCK/'h.permit.json';pid=sha(p)
    name='mmd-b-e20-roll-20261219-native-score'
    mod=importlib.util.spec_from_file_location('native_cpu_score_guard',MEM_GUARD)
    guard=importlib.util.module_from_spec(mod);mod.loader.exec_module(guard)
    with guard.one_recovery_lease():
        mem=guard.await_low_pressure(check=lambda:None,receipt=lambda _:None,timeout=12,
              memory_limit=2*G,minimum_memory=2*G,minimum_available=6*G,swap_limit=0,requested_swap=0)
        cap=int(min(100,720-(time.time()-start)-8,cpu-2))
        if cap<15:raise TimeoutError('no remaining H600 evaluation envelope')
        cmd=['systemd-run','--user','--wait','--pipe','--service-type=exec','--unit='+name]
        for z in ('CPUQuota=100%','Nice=19','IOSchedulingClass=idle','KillMode=control-group','UMask=0077',
                  'RuntimeMaxSec='+str(cap),'LimitCPU='+str(cap),'TimeoutStopSec=3s',*guard.property_args(mem)):
            cmd+=['-p',z]
        cmd+=['--setenv=CUDA_VISIBLE_DEVICES=','--setenv=OMP_NUM_THREADS=1','--setenv=OPENBLAS_NUM_THREADS=1',
              '--setenv=PYTHONDONTWRITEBYTECODE=1',str(PY),'-Bu',str(SOURCE/'b50_milestone_export.py'),'score',str(p),pid,
              str(BLOCK/'eval')]
        subprocess.run(cmd,check=True)
    sr=BLOCK/'eval/score.json';s=read(sr)
    if (s['outcome']!='EXACT_NATIVE_ONLY_H600_SCORE' or s['epoch']!=20 or s['test1000_read']
        or s['source_native_sha256']!=fwd['forward']['native_sha256'] or time.time()-start>=720):
        raise ValueError('no exact official scoped score within H600 resources')
    fit=read(BLOCK/'fit-release.json')
    tick(BLOCK/'complete.json',dict(outcome='B50_E20_TRAIN_FORWARD_AND_OFFICIAL_NATIVE_SCORE_COMPLETE',
         owner=AUTH,verified_gpu_release=True,fit_release_sha256=sha(BLOCK/'fit-release.json'),
         fit_invocation=fit['invocation']['invocation'],reader_sha256=sha(BLOCK/'independent-e20-readback.json'),
         forward_release_sha256=sha(BLOCK/'forward-release.json'),score_sha256=sha(sr),
         score_cpu_upper_bound_s=cap,fit_gpu_lock_seconds=fit['actual_gpu_lock_s'],
         H600_gpu_lock_seconds=fwd['actual_gpu_lock_s'],H600_total_lease_wall_s=time.time()-start,
         no_E30_plus=True,pool_variants=0,test1000_read=False))

if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit('prepare/prior/milestone and pinned manifest SHA')
    if sys.argv[1]=='prepare':prepare(sys.argv[2])
    elif sys.argv[1] in ('prior','milestone'):gated_reader(*sys.argv[1:])
    elif sys.argv[1]=='score':gated_score(sys.argv[2])
    else:raise SystemExit('unauthorized phase')
