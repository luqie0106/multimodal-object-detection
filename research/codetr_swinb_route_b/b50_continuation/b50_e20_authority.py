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
from b_epoch_hold import EpochControl, OUTCOMES, STOP, AUTH as HOLD_AUTH, released_hold, released_window
from b_day_window import (DAY_OWNER,BASE_E20_AUTH,FROZEN_WINDOW,WINDOW_STOP,NO_START,decision,remaining_wall)
from b_resume_contract import prior_rolling
from e20_independent_reader import E10,E10N,E10_RELEASE,exact_base

AUTH=DAY_OWNER
AFTER='astra-swinl-lr-e7-e8-20261219a'
SOURCE=Path(__file__).resolve().parent
BASE=SOURCE.parent
ID=BASE.name
BLOCK=BASE/'block-20'
ID_RE=r'astra-codetr-b50-e20-hold-[a-z0-9-]{1,44}'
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

def signed(pin):
    q=read(check(SOURCE/'owner-manifest.json',pin))
    a=q.get('authorization','')
    pair=q.get('approved_epoch_pair')
    source=q.get('prior_rolling')
    if (SOURCE!=ROOT/'runs/research'/ID/'code' or not re.fullmatch(ID_RE,ID)
        or q.get('run_id')!=ID or q.get('scope')!=SCIENTIFIC or q.get('checkpoints')!=CHECKPOINT
        or q.get('hold_feature_authorization')!=HOLD_AUTH
        or q.get('day_window')!=FROZEN_WINDOW or q.get('order_after')!=AFTER
        or not isinstance(pair,list) or len(pair)!=2 or type(pair[0]) is not int or not 10<=pair[0]<pair[1]==20
        or (source is None)!=(pair[0]==10)
        or (source is None and a!=AUTH) or (source is not None and (a in (AUTH,HOLD_AUTH) or not re.fullmatch(r'Sentinel_[a-f0-9]{32}',a)))
        or not re.fullmatch(r'[a-f0-9]{40}',q.get('reviewed_source',''))
        or not re.fullmatch(r'[a-f0-9]{32}',q.get('run_token',''))
        or q['training_limits']!=dict(lock_seconds=LOCK,cpu_core_s=CPU,wall_s=WALL,
          ram_bytes=9*G,reserved_bytes=int(7.35*G),disk_bytes=2*G,swap_bytes=0)
        or q['evaluation_limits']!=dict(lock_seconds=GPU_H,cpu_core_s=1200,wall_s=1800,
          ram_bytes=8*G,reserved_bytes=int(7.35*G),disk_bytes=int(.35*G),swap_bytes=0)):
        raise ValueError('outside current E20-only signed release/approved protected limits')
    need={'b50_e20_authority.py','b50_continue.py','dispatch_b50_block.py','b50_guard.py','e20_independent_reader.py',
          'b_epoch_hold.py','b_epoch_readback.py','b_resume_contract.py','b50_milestone_export.py','dispatch_b_gpu_double_smoke.py','b_day_window.py'}
    if not need<=set(q['source']):raise ValueError('incomplete trusted source manifest')
    for n,h in q['source'].items():
        if Path(n).name!=n:raise ValueError('independent pinned local source only')
        check(SOURCE/n,h)
    check(MEM_GUARD,q['memory_guard_sha256'])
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
    resume=q['approved_epoch_pair'][0]>10
    old=dict(prior_kind='sealed_ordinary_boundary',prior_checkpoint=str(base/'final-resume.pth'),
          prior_checkpoint_sha256=E10,prior_manifest_sha256=E10_RELEASE,previous_total_gpu_seconds=0,
          previous_total_cpu_core_s=0,previous_total_wall_s=0,segment_gpu_seconds=LOCK,
          remaining_train_cpu_core_s=CPU,remaining_train_wall_s=WALL)
    plan=dict(scope=SCIENTIFIC,profile='last_stage',owner_approval=q['authorization'],checkpoint_policy=CHECKPOINT,
        original_b10_fit_release_sha256=E10_RELEASE,original_b10_resume_sha256=E10,
        output=str(BLOCK/'fit'),prior_epoch=q['approved_epoch_pair'][0],target_epoch=20,max_updates=35000,
        runner_sha256=q['source']['b50_continue.py'],guard_sha256=q['source']['b50_guard.py'],
        reserved_cap_bytes=int(7.35*G),disk_cap_bytes=2*G,continuation_protocol_sha256=q['source']['b50_continue.py'],
        task_id=ID,run_token=q['run_token'],recipe_sha256=q['source']['b50_continue.py'],
        boundary_reader_sha256=q['source']['b_epoch_readback.py'],epoch_hold_feature_authorization=HOLD_AUTH,
        formal_owner_release_sha256=pin,smoke_state_never_used=True,day_window=FROZEN_WINDOW,**(prior_rolling(q,BLOCK,LOCK,CPU,WALL) if resume else old))
    EpochControl(BLOCK/'epoch-control',plan).prepare()
    tick(BLOCK/'fit.permit.json',plan)
    e10p=read(B/'preflight.json')
    if e10p['h_manifest_sha256']!='1a6bf43a5483a918e96246600bc5beaadae40c9defa7779a2d517bf696ce7657':
        raise ValueError('unknown H600 image-only fixed set')
    tick(BLOCK/'export.template.json',dict(authorization=BASE_E20_AUTH,day_window_authorization=AUTH,scope='B50_LOCKED_MILESTONE_1_H600_FORWARD_DUAL',
        epoch=20,updates=14000,gpu_seconds=720,h600_manifest_sha256=e10p['h_manifest_sha256'],
        epoch_directory=str(BLOCK/'fit/epoch-20'),checkpoint_pair_sha256=None,independent_reader_sha256=None))
    h=lambda n:sha(BLOCK/n)
    tick(BLOCK/'release-contract.json',dict(owner=q['authorization'],run_id=ID,formal_manifest=pin,
         fit_permit_sha256=h('fit.permit.json'),export_template_sha256=h('export.template.json'),
         runner_sha256=q['source']['b50_continue.py'],independent_reader_sha256=q['source']['e20_independent_reader.py'],
         prior_resume_sha256=E10,prior_native_sha256=E10N,prior_milestone_immutable=True,
         absolute_updates=[700*q['approved_epoch_pair'][0],14000],no_e30_plus=True,no_test1000=True))
    cli=['/usr/bin/env','CUDA_VISIBLE_DEVICES=','PYTHONDONTWRITEBYTECODE=1','/usr/bin/python3','-Bu']
    branch=cli+[str(SOURCE/'b50_e20_authority.py')]
    spec=dict(id=ID,authorized=True,authorization=q['authorization'],cwd=str(ROOT),gpu=True,directory=str(BASE/'fifo'),
      after=[AFTER],terminal_receipt=str(BLOCK/'complete.json'),complete_outcomes=[*OUTCOMES,WINDOW_STOP,NO_START,
        'E20_GPU_ARCHIVE_SEALED_CPU_SCORE_SEPARATE','E20_TRAIN_SEALED_EXPORT_NOT_IN_WINDOW'],
      stages=[dict(name='B-E20-day-window-fit-and-scoped-forward-separate-cgroups',
                   argv=branch+['day-run',pin])])
    tick(BASE/'queue.ready.json',spec)
    print(json.dumps(dict(status='READY_TO_ADD_ONLY',spec=str(BASE/'queue.ready.json'),
      sha256=sha(BASE/'queue.ready.json'),fit_permit_sha256=h('fit.permit.json'),pin=pin)))

def resolve_release(pin=None):
    r=read(BLOCK/'release-contract.json')
    if r['run_id']!=ID or (pin is not None and pin!=r['formal_manifest']):
        raise ValueError('wrong separately authorized contract')
    q=signed(r['formal_manifest'])
    if r['owner']!=q['authorization']:raise ValueError('owner release differs')
    for k,n in (('fit_permit_sha256','fit.permit.json'),('export_template_sha256','export.template.json')):
        check(BLOCK/n,r[k])
    if (r['runner_sha256']!=q['source']['b50_continue.py']
        or r['independent_reader_sha256']!=q['source']['e20_independent_reader.py']):
        raise ValueError('independent reader and writer must match original source pins')
    return r

def independent_ready(q,pin):
    r=EpochControl._private_json(BASE/'independent-review.json')
    if (r.get('outcome')!='INDEPENDENT_PASS_B_DAY_WINDOW_PRECHECK'
        or r.get('task_id')!=ID or r.get('source')!=q['reviewed_source']
        or r.get('manifest_sha256')!=pin
        or r.get('ready_sha256')!=sha(BLOCK/'release-contract.json')
        or r.get('fifo_spec_sha256')!=sha(BASE/'queue.ready.json')):
        raise ValueError('independent actual published source and matching ready/spec not affirmed')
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
    permit=read(BLOCK/'fit.permit.json')
    if phase=='milestone' and (released_hold(BLOCK,permit) is not None or released_window(BLOCK,permit) is not None):return
    name='mmd-b-e20-'+permit['run_token'][:12]+'-'+phase
    mod=importlib.util.spec_from_file_location('native_cpu_guard',MEM_GUARD)
    guard=importlib.util.module_from_spec(mod);mod.loader.exec_module(guard)
    with guard.one_recovery_lease():
        mem=guard.await_low_pressure(check=lambda:None,receipt=lambda _:None,timeout=12,
              memory_limit=4*G,minimum_memory=4*G,minimum_available=7*G,
              swap_limit=0,requested_swap=0)
        aim=50 if phase=='prior' else 90
        cap=int(min(aim,permit['segment_gpu_seconds']-queue_lock_age()-8,remaining_wall(permit)-8))
        if cap<25:raise TimeoutError('not enough remaining contiguous training lock for CPU reader')
        cmd=['systemd-run','--user','--wait','--pipe','--service-type=exec','--unit='+name]
        for prop in ('CPUQuota=100%','Nice=19','IOSchedulingClass=idle','KillMode=control-group','UMask=0077',
                  'LimitCPU='+str(cap),'RuntimeMaxSec='+str(cap),'TimeoutStopSec=3s','MemoryAccounting=yes',
                  *guard.property_args(mem)):
            cmd+=['-p',prop]
        for k,v in dict(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
            OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',
            PYTHONPATH=str(ROOT/'runs/research/astra-codetr-swinb-frozen-20261218a/tx-pure')).items():
            cmd+=['--setenv='+k+'='+v]
        cmd += [str(PY),'-Bu',str(SOURCE/'e20_independent_reader.py'),phase]
        subprocess.run(cmd,check=True)
    f=BLOCK/('prior-readback.json' if phase=='prior' else 'independent-e20-readback.json')
    d=read(f);a=queue_lock_age()
    k=('E10_ACTUAL_INDEPENDENT_PRIOR_PASS' if permit['prior_epoch']==10 else 'SEALED_ROLLING_PRIOR_PASS') if phase=='prior' else 'E20_INDEPENDENT_REAL_CPU_MODEL_AND_STATE_PASS'
    if (d['outcome']!=k or d['owner']!=r['owner'] or a>=permit['segment_gpu_seconds']
        or remaining_wall(permit)<=8):
        raise ValueError('independent CPU reader did not close within original lock')
    tick(BLOCK/f'{phase}-readback-release.json',dict(outcome=k,reader_receipt_sha256=sha(f),
         cpu_upper_bound_s=cap,shared_lease_age_s=a,fit_permit_sha256=r['fit_permit_sha256'],
         gpu_owner='only original FIFO',CUDA=False,test1000=False))

def gated_score(pin):
    r=resolve_release(pin)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('score wrapper must be CUDA hidden')
    done=BLOCK/'complete.json';z=read(done)
    q=read(STATE)
    own=[t for t in q['tasks'] if t['spec']['id']==ID]
    if len(own)!=1 or own[0]['status']!='done' or not own[0]['release_proof']['safe'] or (
        own[0]['formal_terminal']['sha256']!=sha(done) or z['outcome']!='E20_GPU_ARCHIVE_SEALED_CPU_SCORE_SEPARATE'):
        raise ValueError('standalone CPU score cannot touch a partial or unreleased GPU task')
    if any(t['status']=='running' and t['spec'].get('gpu') for t in q['tasks']):
        raise RuntimeError('defer detached CPU scoring rather than competing with an authorized GPU task')
    fwd=read(check(BLOCK/'forward-release.json',z['forward_release_sha256']))
    if fwd['outcome']!='B50_EXACT_H600_FORWARD_AND_SAFE_RELEASE' or fwd['gpu_released'] is not True:
        raise ValueError('no real H600 forward and GPU release')
    start=time.monotonic()
    forward_wall=fwd['actual_wall_s']
    cpu=1200-fwd['actual_cpu_core_s']
    p=BLOCK/'h.permit.json';pid=sha(p)
    name='mmd-b-e20-'+read(BLOCK/'fit.permit.json')['run_token'][:12]+'-score'
    mod=importlib.util.spec_from_file_location('native_cpu_score_guard',MEM_GUARD)
    guard=importlib.util.module_from_spec(mod);mod.loader.exec_module(guard)
    extra=ROOT/'runs/ops/cpu-sidecar-guard-20261217a'
    ac=subprocess.check_output(['systemctl','--user','is-active','mmd-cpu-sidecar-guard-20261217a.service'],text=True,timeout=6)
    if ac.strip()!='active':raise RuntimeError('native CPU watcher unavailable')
    side=(extra/'replay-heavy.lock').open('r+b')
    try:
        fcntl.flock(side,fcntl.LOCK_EX|fcntl.LOCK_NB)
        subprocess.run(['/usr/bin/python3','-Bu',str(extra/'control.py'),'reserve',name+'.service','4','6','2048','0'],check=True,timeout=9)
    except BaseException:
        side.close();raise
    with side,guard.one_recovery_lease():
        mem=guard.await_low_pressure(check=lambda:None,receipt=lambda _:None,timeout=12,
              memory_limit=2*G,minimum_memory=2*G,minimum_available=6*G,swap_limit=0,requested_swap=0)
        cap=int(min(140,1800-forward_wall-(time.monotonic()-start)-8,cpu-2))
        if cap<15:raise TimeoutError('no remaining H600 evaluation envelope')
        cmd=['systemd-run','--user','--wait','--pipe','--service-type=exec','--unit='+name]
        for z in ('CPUQuota=100%','CPUAffinity=6','AllowedCPUs=6','Nice=19','IOSchedulingClass=idle','KillMode=control-group','UMask=0077',
                  'RuntimeMaxSec='+str(cap),'LimitCPU='+str(cap),'TimeoutStopSec=3s',*guard.property_args(mem)):
            cmd+=['-p',z]
        cmd+=['--setenv=CUDA_VISIBLE_DEVICES=','--setenv=OMP_NUM_THREADS=1','--setenv=OPENBLAS_NUM_THREADS=1',
              '--setenv=PYTHONDONTWRITEBYTECODE=1',str(PY),'-Bu',str(SOURCE/'b50_milestone_export.py'),'score',str(p),pid,
              str(BLOCK/'eval')]
        subprocess.run(cmd,check=True)
    sr=BLOCK/'eval/score.json';s=read(sr)
    if (s['outcome']!='EXACT_NATIVE_ONLY_H600_SCORE' or s['epoch']!=20 or s['test1000_read']
        or s['source_native_sha256']!=fwd['forward']['native_sha256']
        or forward_wall+time.monotonic()-start>=1800 or s['cpu_s']+fwd['actual_cpu_core_s']>1200):
        raise ValueError('no exact official scoped score within H600 resources')
    fit=read(BLOCK/'fit-release.json')
    tick(BLOCK/'detached-score-release.json',dict(outcome='B50_E20_TRAIN_FORWARD_AND_OFFICIAL_NATIVE_SCORE_COMPLETE',
         owner=r['owner'],verified_gpu_release=True,fit_release_sha256=sha(BLOCK/'fit-release.json'),
         fit_invocation=fit['invocation']['invocation'],reader_sha256=sha(BLOCK/'independent-e20-readback.json'),
         forward_release_sha256=sha(BLOCK/'forward-release.json'),score_sha256=sha(sr),
         score_cpu_upper_bound_s=cap,fit_gpu_lock_seconds=fit['actual_gpu_lock_s'],
         H600_gpu_lock_seconds=fwd['actual_gpu_lock_s'],H600_active_wall_s=forward_wall+time.monotonic()-start,
         no_E30_plus=True,pool_variants=0,test1000_read=False))

def day_run(pin):
    """Single native GPU lease, separate fit/reader/forward cgroups; never score under this lease."""
    fd=lease()
    q=resolve_release(pin)
    p=read(check(BLOCK/'fit.permit.json',q['fit_permit_sha256']))
    queue_lock_age()
    independent_ready(signed(pin),pin)
    state=read(STATE)
    lr=[t for t in state['tasks'] if t['spec']['id']==AFTER]
    if len(lr)!=1 or lr[0]['status'] not in ('done','failed','interrupted','skipped','blocked','cancelled'):
        raise ValueError('required earlier L-R E8 attempt not terminal; no bypass of native queue ordering')
    proof=lr[0].get('release_proof') or {}
    if lr[0]['status'] in ('done','failed','interrupted') and not proof.get('safe'):
        raise ValueError('no real safety release from earlier GPU attempt')
    # Only new read/write at start, no data, fit or GPU if the first whole epoch cannot finish.
    allow=decision(p,p['prior_epoch']+1,phase_remaining=p['segment_gpu_seconds']-queue_lock_age()-BOOT_SAFETY)
    tick(BLOCK/'day-window-start.json',allow)
    if not allow['admitted']:
        tick(BLOCK/'complete.json',dict(outcome=NO_START,fit_updates=0,
             prior_checkpoint_sha256=p['prior_checkpoint_sha256'],decision=allow,
             GPU_child_started=False,H600_read=False,automatic_retry=False))
        return 0
    from dispatch_b50_block import run as isolated_phase
    phase='prior_cpu_reader'
    try:
        gated_reader('prior',pin)
        phase='fit'
        status=isolated_phase(20,'fit',BLOCK)
        if status!=0:raise RuntimeError('fit child did not return a safe whole-epoch finish')
        f=read(BLOCK/'fit-release.json')
        paused=released_hold(BLOCK,p) if f['outcome']==STOP else released_window(BLOCK,p) if f['outcome']==WINDOW_STOP else None
        if paused:
            tick(BLOCK/'complete.json',dict(paused,fit_release_sha256=sha(BLOCK/'fit-release.json'),
                 verified_gpu_release=True,fit_gpu_lock_seconds=f['actual_gpu_lock_s'],H600_read=False,native_score=False))
            return 0
        if f['outcome']!='B50_EXACT_BLOCK_AND_SAFE_RELEASE' or not f['gpu_released']:
            raise ValueError('no complete E20 training endpoint')
        def defer_export(admit,reader_pin=None):
            tick(BLOCK/'complete.json',dict(outcome='E20_TRAIN_SEALED_EXPORT_NOT_IN_WINDOW',global_updates=14000,
                 milestone_sha256=f['milestone_sha256'],fit_release_sha256=sha(BLOCK/'fit-release.json'),
                 independent_e20_sha256=reader_pin,decision=admit,verified_gpu_release=True,
                 H600_read=False,native_score=False,automatic_retry=False))
            return 0

        # No CPU read of the large duplicate E20 pair under this GPU lease after
        # time to complete the separately approved GPU export has already expired.
        before_reader=decision(p,None,phase_remaining=min(GPU_H,remaining_wall(p)-90),export=True)
        tick(BLOCK/'h-before-reader-admission.json',before_reader)
        if not before_reader['admitted']:return defer_export(before_reader)
        phase='independent_E20_CPU_reader'
        gated_reader('milestone',pin)
        phase='H600_window_admission'
        allow2=decision(p,None,phase_remaining=GPU_H,export=True)
        tick(BLOCK/'h-day-window-admission.json',allow2)
        if not allow2['admitted']:
            return defer_export(allow2,sha(BLOCK/'independent-e20-readback.json'))
        phase='one_H600_GPU_forward'
        if isolated_phase(20,'forward',BLOCK)!=0:raise RuntimeError('one H600 forward failed; E20 fit remains sealed')
        h=read(BLOCK/'forward-release.json')
        if h['outcome']!='B50_EXACT_H600_FORWARD_AND_SAFE_RELEASE' or not h['gpu_released']:
            raise ValueError('cannot verify native export terminal and device release')
        tick(BLOCK/'complete.json',dict(outcome='E20_GPU_ARCHIVE_SEALED_CPU_SCORE_SEPARATE',global_updates=14000,
             milestone_sha256=f['milestone_sha256'],fit_release_sha256=sha(BLOCK/'fit-release.json'),
             independent_e20_sha256=sha(BLOCK/'independent-e20-readback.json'),
             forward_release_sha256=sha(BLOCK/'forward-release.json'),verified_gpu_release=True,
             H600_read=True,h600_labels_read=False,native_score=False,automatic_retry=False,test1000_read=False))
        return 0
    except Exception as exc:
        # Never manufacture safe-release proof; the real native worker checks
        # driver/cgroup separately even after a Python/IO/timeout failure.
        receipts={}
        for n in ('fit-release.json','independent-e20-readback.json','forward-release.json'):
            v=BLOCK/n
            if v.is_file():receipts[n]=sha(v)
        tick(BLOCK/'complete.json',dict(outcome='ENGINEERING_OR_RESOURCE_STOP',exit_code=1,
             failed_phase=phase,error=repr(exc),available_receipts=receipts,
             preserved_prior_weights=True,no_auto_resume=True,test1000_read=False))
        return 1

if __name__=='__main__':
    if len(sys.argv)==5 and sys.argv[1]=='request_next_epoch':
        q=resolve_release(sys.argv[2]);p0=read(check(BLOCK/'fit.permit.json',q['fit_permit_sha256']))
        print(json.dumps(EpochControl(BLOCK/'epoch-control',p0).submit(Path(sys.argv[3]),sys.argv[4])))
        raise SystemExit(0)
    if len(sys.argv)!=3:raise SystemExit('start/resume/prior/milestone/score and pinned manifest SHA; stop uses request_next_epoch PIN packet SHA')
    if sys.argv[1] in ('start','resume','prepare'):
        q=signed(sys.argv[2])
        if (sys.argv[1]=='start' and q['prior_rolling'] is not None
            or sys.argv[1]=='resume' and q['prior_rolling'] is None):raise ValueError('start/resume operation differs from signed authorization')
        prepare(sys.argv[2])
    elif sys.argv[1] in ('prior','milestone'):gated_reader(*sys.argv[1:])
    elif sys.argv[1]=='score':gated_score(sys.argv[2])
    elif sys.argv[1]=='day-run':raise SystemExit(day_run(sys.argv[2]))
    else:raise SystemExit('unauthorized phase')
