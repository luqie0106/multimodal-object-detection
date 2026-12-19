#!/usr/bin/env python3
"""After a genuine E7/4900 close, release only Medoid then R16 and pause."""
import argparse
from contextlib import contextmanager
import copy
import ctypes
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid
import fcntl

ROOT=Path.home()/'projects/mmd'
Q=ROOT/'runs/ops/training-queue'
WORKER=Q/'deploy-fault-isolation-20261219'
OPS=Q/'e7-priority-production-20261219a'
WATCH=Q/'l-e7-boundary-stop-20261219a'
L='astra-codino-l-e24-continue-20261218a-order-r1'
L_RUN=ROOT/'runs/research'/L
L_RELEASE='18361cff83bd1bb24ef1b528f1c2c2898aaab14f01564ede3555399acec71e2b'
APPROVAL='Sentinel_bdab2ecef9708191bbb35d6c3a712ad2'
PRIORITY='Sentinel_a7afd230bc088191aec7b4c6220ae4ea'
MONITORING='Sentinel_fac5fdf260d481919f3226718f0dd5a9'
WATCH_SHA='256c60ee385a1f5479d92616138f3d374caee42fbf9c0cd80686138668285c51'
READ_SHA='af267588cf8631208d7c9f9b0a8ad3dbcb399957b5be305ac5fe391fc4593889'
PERMIT_SHA='7e1232f9d540c8c6e68e65aae05da6fd0ac810b7d4d00a750e21a6fef6fa62c0'
KEY='owner_e7_priority_production_v1'
GPU=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
END='e7-priority-production-manual-hold-20261219a'
MEDOID='p2-medoid-lb-realhs-20261218a-after-json-recovery'
R16='r16-lb-realhs-20261218a'
CROP='clean1400-crop-verifier-20261219a'
C4='c4-e25-e50-history-20261218a'
B='astra-codetr-b50-e20-rolling-20261219a'
TERMINAL={'done','failed','cancelled','skipped','blocked','interrupted'}
FILES={
 MEDOID:dict(slot=174,spec='59f1136e9e80f6aadcfc1ca9d148595e1585764e047e95de2495b3ebdbd3ee73',
        original='788a2690a88893d9ddcb8c156b346a01783cace3c8a428b3e6645ac0fede5916',
        new='f5662be17bdc668b72c9f06bb73fbc2995e3a5fec96fa81b28c8f726f80a7c19',
        old_commit='83c07d509425b0a564e053e946c10b4e3f6b04a5',new_commit='b1a51c27478c0e21a0dc15b58e66a55f0732d24e'),
 R16:dict(slot=169,spec='646bbe68fc7c7bb3783055ad32c589480d52f1b30f2aa1ba1a0205991ba2fe06',
        original='87f492c5186eca1afc8fcccbe7f9029999e56c5a0188e417c50fa9a86029a71d',
        new='2c9326ccf60a362eea7df2b7e554f980af5627becf1d3112c3cf78caf308b1ba',
        old_commit='fba9b966b3a12f30833b781f5e8f52900f3a9b74',new_commit='57e4013ebe812abb4e9daaaa0341bc693cc01147'),
}
CODE={'queue.py':'51cf28acbe48942329974f8a24f0ea7d54fefb5f5efbf426831c1922a3609419',
      'outcome.py':'9ba373dfb65d2ac6d957011bfb3be81c4e6355a516b0e10dc3843c4fab9a0b15',
      'release.py':'d37a6d94042fe36ed4f20e60e9e5cf29888ab1c2c7817206ff0d8a56fc293799'}


def sha(p):return sha256(p.read_bytes()).hexdigest()
def rd(p):return json.loads(p.read_bytes())
def pin(p,h):
    if not isinstance(h,str) or not re.fullmatch('[a-f0-9]{64}',h) or not p.is_file() or p.is_symlink() or sha(p)!=h:
        raise ValueError('wrong reviewed asset identity: '+str(p))
    return p


def syncdir(p):
    f=os.open(p,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(f)
    finally:os.close(f)


def atomic(p,data,replace=False):
    t=p.with_name('.'+p.name+'.'+uuid.uuid4().hex+'.pending')
    try:
        with t.open('x') as f:
            os.fchmod(f.fileno(),p.stat().st_mode&0o777 if replace else 0o600)
            json.dump(data,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
        if replace:os.replace(t,p)
        else:os.link(t,p)
        syncdir(p.parent)
    finally:t.unlink(missing_ok=True)


def worker():
    for n,h in CODE.items():pin(WORKER/n,h)
    sys.path.insert(0,str(WORKER))
    try:
        spec=importlib.util.spec_from_file_location('native_e7_approval_fifo',WORKER/'queue.py')
        m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    finally:sys.path.pop(0)
    if set(m.outcome.TERMINAL)!=TERMINAL:raise ValueError('worker terminal semantics changed')
    return m


@contextmanager
def lock(p):
    with p.open('r+b') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def lookup(s,ident):
    z=[r for r in s['tasks'] if r['spec']['id']==ident]
    if len(z)!=1:raise ValueError('not unique native slot '+ident)
    return z[0]


def paused(s):
    if (s.get('paused') is not True or s.get('pause_policy')!={'manual':True,'system':None}
        or s.get('release_fence') or any(t['status']=='running' for t in s['tasks'])):
        raise ValueError('E7 slot must actually be drained, manually paused and fence-cleared')
    r=lookup(s,L)
    # Existing Medoid/R16 contracts accept the orderly failed/skipped/done
    # predecessor release; do not promote an unresolved "interrupted" row.
    if (r['status'] not in ('done','failed','skipped') or r.get('pid')
        or not r.get('release_proof',{}).get('safe') or (r.get('logical_slot'),r.get('attempt_ordinal'))!=(168,1)):
        raise ValueError('original L dispatcher is still eligible or has no true release')
    return r


def untouched(row):
    return (row['status']=='queued' and row.get('stage')==0 and not any(row.get(k) for k in
            ('run_token','attempt_start_ns','started','pid','formal_terminal','resume','explicit_retry_token')))


def complete_gate(s,plan,m):
    orig=paused(s)
    pin(WATCH/'e7_boundary_watch.py',WATCH_SHA);pin(WATCH/'verify_e7_after_pause.py',READ_SHA)
    permit=rd(pin(WATCH/'permit.json',PERMIT_SHA))
    watch=rd(pin(WATCH/'terminal.json',plan['watcher_terminal_sha256']))
    if watch['outcome']!='E7_COMPACT_VERIFIED_NATIVE_PAUSE_REQUESTED_PENDING_DRAIN':
        raise ValueError('watcher did not independently reach original E7 pause request')
    readback=rd(pin(WATCH/'e7-independent-cpu-readback.json',plan['independent_e7_cpu_readback_sha256']))
    if (readback['outcome']!='E7_OWNER_STOP_AND_INDEPENDENT_CPU_TORCH_REOPEN_VERIFIED'
        or readback['old_run_release_sha256']!=L_RELEASE
        or readback['final_drained']['actual_queue_release'] is not True
        or readback['found_complete_E8_checkpoint'] is not False or readback['native_open_no_cuda'] is not True
        or readback['no_auto_resume'] is not True or watch['no_auto_resume'] is not True):
        raise ValueError('not the genuine CPU-verified E7 release receipt')
    w=watch['verification']
    if (permit['owner_authorization']!=APPROVAL or permit['independent_reader_sha256']!=READ_SHA
        or (permit['epoch'],permit['update'])!=(7,4900) or w['approval']!=APPROVAL
        or (w['epoch'],w['step'],w['next_epoch'])!=(7,4900,8)
        or any(w[k]!=readback[k] for k in ('checkpoint','sha256','bytes','inode'))
        or not 0<=readback['unsealed_E8_completed_updates_seen_in_log']<permit['maximum_discarded_unsealed_updates']):
        raise ValueError('watcher/reader disagreement or not enough conservative unsealed-step allowance')
    v=readback['checkpoint_validation']
    cursor=v['witness']['cursor']
    if (cursor['update'],cursor['next_epoch'],cursor['next_microbatch'])!=(4900,8,0):
        raise ValueError('never substitute E8/E10 or an in-epoch cursor')
    slots=v.get('optimizer_slots_verified',v['witness'].get('optimizer_slots_verified',readback.get('optimizer_slots_verified')))
    if slots!=356:raise ValueError('original optimizer state was not independently verified')
    path=Path(readback['checkpoint'])
    if (path!=WATCH/'preserved-e7-compact.ckpt' or not path.is_file() or path.is_symlink()
        or (path.stat().st_ino,path.stat().st_size)!=(readback['inode'],readback['bytes'])
        or not re.fullmatch('[a-f0-9]{64}',readback['sha256']) or (L_RUN/'epoch-20').exists()):
        raise ValueError('preserved sealed compact path changed or old L resumed')
    proof=orig.get('formal_terminal',{})
    launch=L_RUN/'complete.json'
    if (proof.get('kind')!='fresh' or proof.get('path')!=str(launch)
        or proof.get('sha256')!=plan['original_dispatch_terminal_sha256']):
        raise ValueError('not original FIFO-bound true L terminal')
    ending=rd(pin(launch,plan['original_dispatch_terminal_sha256']))
    if ending.get('release_sha256')!=L_RELEASE or ending.get('verified_gpu_release') is not True:
        raise ValueError('original L supervisor has not certified release')
    unit=plan['fit_unit'];inv=plan['fit_invocation']
    if (not re.fullmatch(r'mmd-'+re.escape(L)+r'-e10-a[0-9]+-[a-f0-9]{12}\.service',unit)
        or not re.fullmatch('[a-f0-9]{32}',inv) or readback['expected_fitter_invocation']!=inv):
        raise ValueError('not the real original training systemd invocation')
    h=readback['final_drained']['fitter']
    if h['MainPID']!='0' or h['ControlPID']!='0':
        raise ValueError('independent evidence says fit not drained')
    n=dict(z.split('=',1) for z in m.release.command('systemctl','--user','show',unit,
           '--property=MainPID,ControlPID,ControlGroup,ActiveState,SubState,InvocationID').splitlines())
    if (n['MainPID']!='0' or n['ControlPID']!='0' or (n['ActiveState'] not in ('inactive','failed') and n['SubState']!='exited')
        or n['InvocationID'] not in ('','0'*32,inv) or m.release.populated(n['ControlGroup'])):
        raise ValueError('actual fitter/cgroup still live or invocation changed')
    reader=m.release.command('systemctl','--user','show','mmd-astra-l-e7-cpu-reopen-20261219a.service',
                   '--property=MainPID,ControlPID,ActiveState,ControlGroup')
    x=dict(z.split('=',1) for z in reader.splitlines())
    if (x['MainPID']!='0' or x['ControlPID']!='0' or x['ActiveState']!='inactive'
        or m.release.populated(x['ControlGroup'])):
        raise ValueError('actual independent E7 reopen service has not departed cleanly')
    g=m.release.gpu_snapshot()
    if g['compute_apps'] or len(g['devices_mib'])!=1 or max(g['devices_mib'].values())>172:
        raise ValueError('actual GPU release threshold is unmet')
    return dict(epoch=7,absolute_updates=4900,sha256=readback['sha256'],bytes=readback['bytes'],
                independent_cpu_readback_sha256=plan['independent_e7_cpu_readback_sha256'],
                unsealed_E8_completed_updates_seen_in_log=readback['unsealed_E8_completed_updates_seen_in_log'],fit_unit=unit,gpu=g)


def verify_source(d,h,rev):
    if d.is_symlink() or not d.is_dir():raise ValueError('source directory missing')
    r=rd(pin(d/'ready.json',h))
    if r['source']!=rev or set(r['files'])|{'ready.json'}!={f.name for f in d.iterdir()}:
        raise ValueError('source or manifest exact inventory mismatch')
    for n,h in r['files'].items():
        if n!=Path(n).name:raise ValueError('invalid source path')
        pin(d/n,h)
    return d.stat().st_ino


def swap(a,b):
    fn=ctypes.CDLL(None,use_errno=True).renameat2
    fn.argtypes=(ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint)
    fn.restype=ctypes.c_int
    if fn(-100,os.fsencode(a),-100,os.fsencode(b),2)!=0:
        e=ctypes.get_errno();raise OSError(e,os.strerror(e))
    syncdir(a.parent);syncdir(b.parent)


def slot_source(ident):
    d=ROOT/'runs/production'/ident
    alt=d.with_name(ident+'-release-candidate')/'source'
    dst=d/'source';m=FILES[ident]
    if dst.stat().st_dev!=alt.stat().st_dev or dst.samefile(alt):
        raise ValueError('distinct same filesystem source required')
    old=pin(d/'fifo-spec.json',m['spec'])
    q=sha(dst/'ready.json')
    if q==m['original']:
        verify_source(dst,m['original'],m['old_commit']);verify_source(alt,m['new'],m['new_commit'])
        return dst,alt,False,rd(old)
    if q==m['new']:
        verify_source(dst,m['new'],m['new_commit']);verify_source(alt,m['original'],m['old_commit'])
        return dst,alt,True,rd(old)
    raise ValueError('unrecognized deployed original/fixed source')


def verify_prepared_inputs():
    p=ROOT/'runs/production/p2-medoid-lb-realhs-20261218a-after-b-release'
    failed=rd(pin(p/'complete.json','b698aeef0e398b47b99446a79e6a2272f723c50c1db40b17a51e39d6e313770d'))
    p2='2c55ab48be545b5c42ed875726e5fd9400ac75b45c0b830119bd1e22b98c4358'
    if (failed['outcome']!='ENGINEERING_STOP' or failed['gpu_lock_seconds']!=0 or failed['assets']['p2_s0.json.gz']!=p2):
        raise ValueError('wrong authorized real previous CPU output')
    pin(p/'p2_s0.json.gz',p2)
    b=ROOT/'runs/production/swin-lb-add2-realhs-20261218a-after-sidecar'
    lb='53a7673491b362c43a4f708767203aa4e7b63feab5f8d73690bcc353ac83d5a0'
    z='93e61055458002464ec169f6b578605fa28f8463283ed17598a7977846deb507'
    pin(b/'swin_s0.json.gz',lb);pin(b/'delivery/results.zip',z)
    return dict(medoid_previous_cpu_bank=p2,incumbent_61_8_s0=lb,incumbent_61_8_zip=z,
                actual_crc_before_delivery_required_by_production_entries=True)


def new_hold(planpath,h):
    d=OPS/END
    return dict(id=END,authorized=True,authorization=APPROVAL,directory=str(d/'fifo'),cwd=str(ROOT),
       gpu=False,env=dict(CUDA_VISIBLE_DEVICES=''),terminal_receipt=str(d/'hold.json'),
       stages=[dict(name='pause_before_visual_or_old_training',argv=['/usr/bin/python3','-Bu',str(Path(__file__).resolve()),'hold',str(planpath),h])])


def stage_state(s,bar,specs,m,h):
    paused(s)
    if len(s['tasks'])!=175 or s.get('task_holds') or s.get(KEY):
        raise ValueError('concurrent FIFO change or unexpected scope')
    n=copy.deepcopy(s)
    for a,(ident,tie) in enumerate(((MEDOID,2),(R16,3))):
        ix=FILES[ident]['slot']-1;old=n['tasks'][ix]
        if old['spec']!=specs[a] or not untouched(old):
            raise ValueError('not exact original untouched pending slot')
        old.update(logical_slot=168,attempt_ordinal=tie,e7_owner_plan=h)
    n['tasks'].append(dict(spec=bar,status='queued',stage=0,added=time.time(),logical_slot=168,attempt_ordinal=4,e7_owner_plan=h))
    order=[x['spec']['id'] for x in m.logical_rows(n) if x['status'] not in TERMINAL]
    expected=[MEDOID,R16,END,C4,CROP,B]
    if order!=expected or len({(x.get('logical_slot',i),x.get('attempt_ordinal',0)) for i,x in enumerate(n['tasks'],1)})!=176:
        raise ValueError('effective schedule would open unexpected work')
    n[KEY]=dict(approval=APPROVAL,plan_sha256=h,order=order,state='STAGED_STILL_PAUSED')
    m.validate(bar)
    return n


def arm(bar):
    q=Path(bar['directory']);q.mkdir(parents=True,exist_ok=True,mode=0o700)
    f=q/'pause.request'
    if not f.is_file():
        with f.open('x') as dest:
            dest.write('pause original worker before any visual or old training job\n')
            dest.flush();os.fsync(dest.fileno())
        syncdir(q)
    if f.is_symlink() or {x.name for x in q.iterdir()}!={'pause.request'}:
        raise ValueError('invalid, duplicate or previously invoked administrative marker')


def visit(mode,planpath,digest,m):
    p=Q/'state.json';bar=new_hold(planpath,digest)
    plan=rd(pin(planpath,digest))
    if (plan['approval'],plan['production_order_authorization'],plan['monitoring_authorization'],plan['transaction_sha256'])!=(APPROVAL,PRIORITY,MONITORING,sha(Path(__file__).resolve())):
        raise ValueError('wrong signed plan or version (E7 only)')
    before=OPS/(digest+'.before.json')
    with lock(Q/'control.lock'):
        s=rd(p)
        if mode=='hold':
            own=[r for r in s['tasks'] if r['status']=='running']
            if len(own)!=1 or own[0]['spec']!=bar or s[KEY]['plan_sha256']!=digest or s[KEY]['state']!='ONLY_PRODUCTION_PAIR_RELEASED':
                raise ValueError('not the registered bound control-only stage')
            if os.environ.get('MMD_GPU_LOCK_FD') or os.environ.get('MMD_PAUSE_FILE')!=str(Path(bar['directory'])/'pause.request'):
                raise ValueError('wrong native hold environment')
            reports=[lookup(s,x) for x in (MEDOID,R16)]
            if any(r['status'] not in TERMINAL for r in reports):raise ValueError('production pair not terminal')
            atomic(Path(bar['terminal_receipt']),dict(outcome='COMPLETE',role='ADMINISTRATIVE_NO_GPU_HOLD_BEFORE_VISUAL_OR_LONG_TRAIN',
                  approval=APPROVAL,plan_sha256=digest,formal_production=[dict(id=x['spec']['id'],state=x['status'],terminal=x.get('formal_terminal')) for x in reports],
                  online_submitted=False))
            return
        prior=s.get(KEY)
        src=[slot_source(x) for x in (MEDOID,R16)]
        old=rd(before) if prior else s
        n=stage_state(old,bar,[x[3] for x in src],m,digest)
        for ident in (MEDOID,R16):
            r=lookup(s,ident)
            q=Path(r['spec']['directory']);d=q.parent
            if not untouched(r) or any((d/k).exists() for k in ('invoked','attempt','complete.json','service.json')) or (q.exists() and any(q.iterdir())):
                raise ValueError('a priority production entry already claimed')
        if prior:
            if prior!=n[KEY] or s['tasks'][:175]!=n['tasks'][:175] or s['tasks'][175]['spec']!=bar:
                raise ValueError('immutable staged scope has changed')
        with lock(GPU):
            proof=complete_gate(s,plan,m)
            anchored=verify_prepared_inputs()
            if mode=='preview':
                print(json.dumps(dict(outcome='DRY_RUN',production_order=n[KEY]['order'],e7=proof,preexisting_seals=anchored)));return
            if mode=='stage':
                if prior:
                    if not all(x[2] for x in src):raise ValueError('staged source swap inconsistent')
                    print(json.dumps(dict(outcome='ALREADY_STAGED_STILL_PAUSED',order=prior['order'])));return
                if before.exists():
                    if rd(before)!=s:raise ValueError('different pre-transaction backup')
                else:atomic(before,s)
                changed=[]
                try:
                    for a,b,already,_ in src:
                        if not already:
                            changed.append((a,b));swap(a,b)
                    if not all(slot_source(x)[2] for x in (MEDOID,R16)):
                        raise ValueError('source exchange did not verify both sides')
                    arm(bar);atomic(p,n,replace=True)
                    if rd(p)!=n:raise ValueError('wrong durable FIFO state after staging')
                except BaseException:
                    if rd(p)==s:
                        for a,b in reversed(changed):
                            ident=a.parent.name
                            if slot_source(ident)[2]:swap(a,b)
                    raise
                print(json.dumps(dict(outcome='PAUSED_PRODUCTION_PAIR_STAGED',order=n[KEY]['order'],e7=proof)));return
            if mode!='activate' or not prior or not all(x[2] for x in src):
                raise ValueError('explicit stage then activate of production only')
            arm(bar)
            s['paused']=False;s['pause_policy']={'manual':False,'system':None}
            s[KEY]['state']='ONLY_PRODUCTION_PAIR_RELEASED'
            if m.eligible(s)[0]['spec']['id']!=MEDOID:raise ValueError('would start other than explicitly prioritized Medoid')
            atomic(p,s,replace=True)
            if rd(p)!=s:raise ValueError('activation readback mismatch')
            print(json.dumps(dict(outcome='ONLY_MEDOID_THEN_R16_RELEASED',e7=proof)))


if __name__=='__main__':
    c=argparse.ArgumentParser(description=__doc__)
    c.add_argument('mode',choices=('preview','stage','activate','hold'))
    c.add_argument('plan',type=Path);c.add_argument('sha256')
    a=c.parse_args()
    if a.plan.is_symlink() or not a.plan.resolve().is_relative_to(OPS):raise SystemExit('exact local E7 owner plan required')
    visit(a.mode,a.plan.resolve(),a.sha256,worker())
