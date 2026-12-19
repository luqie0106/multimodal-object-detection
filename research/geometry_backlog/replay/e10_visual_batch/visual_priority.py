#!/usr/bin/env python3
"""Root-only batch transaction for the three independently authorized E10 visual exports."""
import argparse
from contextlib import contextmanager
import copy
import fcntl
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

ROOT=Path.home()/'projects/mmd'
Q=ROOT/'runs/ops/training-queue'
WORKER=Q/'deploy-fault-isolation-20261219'
OPS=Q/'e10-visual-first-20261219a'
WATCH=Q/'l-e10-boundary-stop-20261219a-v3'
AUTH='Sentinel_9b4f8afe789c81918a5214ba58dc457a'
W_SHA='790d71306c192599d95f22cc389fd4360ab18e10743d2a221cb28a5d1cbecca8'
CODE={'queue.py':'51cf28acbe48942329974f8a24f0ea7d54fefb5f5efbf426831c1922a3609419',
      'outcome.py':'9ba373dfb65d2ac6d957011bfb3be81c4e6355a516b0e10dc3843c4fab9a0b15',
      'release.py':'d37a6d94042fe36ed4f20e60e9e5cf29888ab1c2c7817206ff0d8a56fc293799'}
L='astra-codino-l-e24-continue-20261218a-order-r1'
CROP='clean1400-crop-verifier-20261219a'
BEFORE_CROP=ROOT/'runs/research'/CROP/'fifo-spec.json'
SYNCHRONOUS_CROP=ROOT/'runs/research'/(CROP+'-split-v2')/'fifo-spec.json'
OLD_CROP_SHA='1937b4c93ec0958410589443e41d906c359e4b47f5658f7970d20200f1da5cf1'
SYNCHRONOUS_CROP_SHA='8a4e81597596cb04d167abac479a364e98b0d7bf7a9c0dcea5e02e70f63ea924'
KNOWN3=ROOT/'runs/research/clean1400-image-presence-20261219a/fifo-spec.json'
KNOWN3_SHA='4c67e976dca2ab7e9538cfbf4b4af8975e06b056af0e47437d991b82520f6300'
KEEP={169:'r16-lb-realhs-20261218a',170:'c4-e25-e50-history-20261218a',
      174:'p2-medoid-lb-realhs-20261218a-after-json-recovery',175:'astra-codetr-b50-e20-rolling-20261219a'}
END='e10-visual-short-batch-owner-hold-20261219a'
KEY='owner_e10_visual_priority_v1'
TERMINAL={'done','failed','cancelled','skipped','blocked','interrupted'}
LEASE=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
L_RUN=ROOT/'runs/research'/L


def sha(p):return sha256(p.read_bytes()).hexdigest()
def rd(p):return json.loads(p.read_bytes())
def check(p,digest):
    if not isinstance(digest,str) or not re.fullmatch('[a-f0-9]{64}',digest) or not p.is_file() or p.is_symlink() or sha(p)!=digest:
        raise ValueError('wrong reviewed SHA/path: '+str(p))
    return p


def call(*args,timeout=5):
    return subprocess.run(args,check=True,capture_output=True,text=True,timeout=timeout).stdout.strip()


def atomic(p,obj,*,replace=False):
    t=p.with_name('.'+p.name+'.'+uuid.uuid4().hex+'.pending')
    try:
        with t.open('x') as f:
            os.fchmod(f.fileno(),p.stat().st_mode&0o777 if replace else 0o600)
            json.dump(obj,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
        if replace:os.replace(t,p)
        else:os.link(t,p)
        d=os.open(p.parent,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(d)
        finally:os.close(d)
    finally:t.unlink(missing_ok=True)


def load_worker(directory):
    for name,pin in CODE.items():check(directory/name,pin)
    sys.path.insert(0,str(directory))
    try:
        s=importlib.util.spec_from_file_location('reviewed_native_fifo',directory/'queue.py')
        m=importlib.util.module_from_spec(s)
        s.loader.exec_module(m)
    finally:sys.path.pop(0)
    if (set(m.outcome.TERMINAL),str(m.DEFAULT))!=(TERMINAL,str(Q)):
        raise ValueError('unexpected active worker semantics')
    return m


def untouched(t):
    return (t['status']=='queued' and t.get('stage')==0 and not any(t.get(k) for k in (
        'pid','run_token','attempt_start_ns','started','resume','explicit_retry_token','formal_terminal')))


def state_safe(s):
    if (s['paused'] is not True or s.get('pause_policy')!={'manual':True,'system':None}
        or s.get('release_fence') or any(t['status']=='running' for t in s['tasks'])):
        raise ValueError('requires true manual-only paused empty-fence FIFO')
    r=[r for r in s['tasks'] if r['spec']['id']==L]
    if (len(r)!=1 or r[0]['status'] not in TERMINAL or not r[0].get('release_proof',{}).get('safe')
        or r[0].get('pid') or r[0].get('status') in ('blocked','cancelled')):
        raise ValueError('original L has not reached verifiable drained terminal; no E11 eligible')


def gpu_seconds(spec):
    r=spec['resource_envelope']
    values=[r[k] for k in ('gpu_s','gpu_cap_s') if k in r]
    if not values or any(type(x) is not int or not 0<x for x in values) or min(values)!=max(values):
        raise ValueError('ambiguous/invalid reviewed GPU cap')
    return values[0]


def reviewed_plan(path,digest,m):
    check(path,digest)
    plan=rd(path)
    if plan.get('approval')!=AUTH or plan.get('transaction_sha256')!=sha(Path(__file__).resolve()):
        raise ValueError('wrong owner batch instruction or transaction source')
    if not re.fullmatch('[a-f0-9]{64}',plan.get('e10_terminal_sha256','')):
        raise ValueError('needs actual locked E10 receipt hash')
    items=plan['items']
    if [z['section'] for z in items]!=[1,2,3]:
        raise ValueError('exact §1, §2, §3 order')
    specs=[]
    for item,cap in zip(items,(360,1200,900)):
        source=Path(item['spec_path'])
        if str(source.resolve())!=str(source) or not source.is_relative_to(ROOT/'runs/research'):
            raise ValueError('reviewed local research source only')
        path=check(source,item['sha256'])
        spec=rd(path)
        m.validate(spec)
        if spec['cwd']!=str(ROOT) or not spec.get('terminal_receipt') or len(spec['stages'])!=1 or spec.get('gpu') is not False:
            raise ValueError('one protected extraction-only wrapper exercising its own lock, exact terminal path required')
        if gpu_seconds(spec)!=item['gpu_s'] or not 0<item['gpu_s']<=cap:
            raise ValueError('no budget widening or unsigned GPU envelope')
        signature=item['extraction_argv']
        if (not isinstance(signature,list) or signature!=spec['stages'][0]['argv']
            or not any(isinstance(x,str) and x in ('dispatch-gpu','dispatch-extract','extract-only') for x in signature)):
            raise ValueError('root must pin a reviewed extraction-only argv; no synchronous scoring path')
        if item['section']==1:
            if not path.parent.name.startswith(CROP+'-') or item['sha256'] in (OLD_CROP_SHA,SYNCHRONOUS_CROP_SHA) or spec['id']!=CROP:
                raise ValueError('wrong independent original-ID crop replacement (old synchronous entry forbidden)')
        elif spec.get('authorization')!=AUTH:
            raise ValueError('new independent spec authorization must match the current instruction')
        if item['section']==3 and (path!=KNOWN3 or item['sha256']!=KNOWN3_SHA):
            raise ValueError('outside explicitly reviewed §3 image-presence extraction')
        specs.append(spec)
    if len({s['id'] for s in specs})!=3 or len({s['directory'] for s in specs})!=3:
        raise ValueError('owners must supply independent run/spec identities')
    return plan,specs


def barrier_spec(planpath,digest):
    d=OPS/END
    return dict(id=END,cwd=str(ROOT),directory=str(d/'fifo'),authorized=True,authorization=AUTH,gpu=False,
        env={'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1'},
        terminal_receipt=str(d/'hold.json'),stages=[dict(name='hold_for_owner_after_three_short_exports',
            argv=['/usr/bin/python3','-Bu',str(Path(__file__).resolve()),'barrier',str(planpath),digest])])


def derive(old,m,previous_crop,specs,bar,plan_sha):
    state_safe(old)
    all_=old['tasks']
    if len(all_)!=175 or old.get('task_holds') or any((k in old) for k in (KEY,)):
        raise ValueError('unexpected queue append/hold; do not silently re-prioritize more work')
    if any(all_[i-1]['spec']['id']!=name for i,name in KEEP.items()):
        raise ValueError('original physical entries changed')
    if all_[172]['spec']!=previous_crop or not untouched(all_[172]):
        raise ValueError('original #173 exact same untouched queued crop entry required')
    if any(not untouched(all_[i-1]) for i in KEEP):
        raise ValueError('expected existing old queued entries at stage zero')
    if any(r['status'] not in TERMINAL for i,r in enumerate(all_,1) if i not in (*KEEP,173)):
        raise ValueError('additional eligible work before scoped batch; no generic resume')
    record_l=next(r for r in all_ if r['spec']['id']==L)
    if (record_l.get('logical_slot'),record_l.get('attempt_ordinal'))!=(168,1):
        raise ValueError('not after exact L recovery slot')
    if [x for x in all_ if x.get('logical_slot')==168]!=[record_l]:
        raise ValueError('logical insert key occupied')
    s=copy.deepcopy(old)
    s['tasks'][172]['spec']=specs[0]
    s['tasks'][172].update(logical_slot=168,attempt_ordinal=2,owner_visual_batch=plan_sha)
    for i,x in enumerate((*specs[1:],bar),3):
        s['tasks'].append(dict(spec=x,status='queued',stage=0,added=time.time(),
                               logical_slot=168,attempt_ordinal=i,owner_visual_batch=plan_sha))
    ids=[r['spec']['id'] for r in s['tasks']]
    dirs=[r['spec']['directory'] for r in s['tasks']]
    axes=[(r.get('logical_slot',i),r.get('attempt_ordinal',0)) for i,r in enumerate(s['tasks'],1)]
    if len(set(ids))!=len(ids) or len(set(dirs))!=len(dirs) or len(set(axes))!=len(axes):
        raise ValueError('conflicted ID, directory or logical key')
    order=[r['spec']['id'] for r in m.logical_rows(s) if r['status'] not in TERMINAL]
    if order!=[x['id'] for x in specs]+[bar['id']]+list(KEEP.values()):
        raise ValueError('logical order is not the exact reviewed batch prefix')
    for run in (*specs,bar):
        rows=m.logical_rows(s)
        idx=next(i for i,r in enumerate(rows) if r['spec']['id']==run['id'])
        previous={r['spec']['id'] for r in rows[:idx]}
        refs=set(run.get('after',()))|{r['task_id'] for r in run.get('requires_artifacts',())}
        if not refs<=previous:raise ValueError('elevated spec still depends on a later pending task')
    s[KEY]=dict(approval=AUTH,plan_sha256=plan_sha,logical_order=order,status='STAGED_MANUAL_PAUSE_RETAINED')
    return s


def e10(plan,m):
    path=check(WATCH/'terminal.json',plan['e10_terminal_sha256'])
    check(WATCH/'e10_boundary_watch_v3.py',W_SHA)
    x=rd(path);p=x['verification']
    if (x['outcome']!='E10_VERIFIED_ORIGINAL_PAUSE_REQUESTED_PENDING_ACTUAL_DRAIN'
        or x.get('manual_paused_readback') is not True or x.get('no_e11_start_seen') is not True
        or (p['epoch'],p['absolute_updates'])!=(10,7000)):
        raise ValueError('not exact independent E10 boundary')
    f=Path(p['checkpoint'])
    if (not f.is_relative_to(L_RUN/'epoch-10') or f.name!='epoch-10-compact.ckpt'
        or not f.is_file() or f.is_symlink() or (f.stat().st_ino,f.stat().st_size)!=(p['inode'],p['bytes'])
        or not re.fullmatch('[a-f0-9]{64}',p['sha256']) or (L_RUN/'epoch-20').exists()):
        raise ValueError('E10 checkpoint identity changed or E11 path already entered')
    unit=p['fit_unit']
    if not re.fullmatch(r'mmd-'+re.escape(L)+r'-e10-a[0-9]+-[a-f0-9]{12}\.service',unit):
        raise ValueError('wrong actual E10 trainer unit')
    q=dict(v.split('=',1) for v in call('systemctl','--user','show',unit,
        '--property=MainPID,ControlPID,ControlGroup,ActiveState,SubState,InvocationID').splitlines())
    if q['MainPID']!=q['ControlPID'] or q['MainPID']!='0' or (q['ActiveState'] not in ('inactive','failed') and q['SubState']!='exited'):
        raise ValueError('formal L fit has not drained')
    if q['InvocationID'] not in ('','0'*32,p['formal_worker_invocation']) or m.release.populated(q['ControlGroup']):
        raise ValueError('live cgroup/invocation differs from E10 proof')
    g=m.release.gpu_snapshot()
    if g['compute_apps'] or len(g['devices_mib'])!=1 or max(g['devices_mib'].values())>172:
        raise ValueError('GPU driver not idle at accepted baseline')
    return dict(epoch=10,updates=7000,checkpoint_sha256=p['sha256'],checkpoint_bytes=p['bytes'],
                receipt_sha256=plan['e10_terminal_sha256'],fit_unit=unit,gpu=g)


@contextmanager
def lock_state():
    with (Q/'control.lock').open('r+b') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


@contextmanager
def idle_lease():
    with LEASE.open('r+b') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def arm_barrier(bar):
    fifo=Path(bar['directory'])
    fifo.mkdir(parents=True,mode=0o700,exist_ok=True)
    mark=fifo/'pause.request'
    if not mark.exists():
        with mark.open('x') as f:
            f.write('original FIFO pause after three short exports\n');f.flush();os.fsync(f.fileno())
        fd=os.open(fifo,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)
    if sorted(p.name for p in fifo.iterdir())!=['pause.request'] or mark.is_symlink():
        raise ValueError('hold barrier already claimed or invalid')


def unopened(spec):
    d=Path(spec['directory'])
    t=Path(spec['terminal_receipt'])
    if (t.exists() or any((d.parent/x).exists() for x in ('invoked','attempt','claimed','runclaim'))
        or d.is_symlink() or (d.exists() and (not d.is_dir() or any(d.iterdir())))):
        raise ValueError('prepared study already has signs of dispatch or output: '+spec['id'])


def barrier(plan_path,digest,bar,statefile):
    with lock_state():
        s=rd(statefile)
        running=[x for x in s['tasks'] if x['status']=='running']
        if len(running)!=1 or running[0]['spec']!=bar or s[KEY]['plan_sha256']!=digest:
            raise ValueError('not the actively registered control-only barrier')
        if os.environ.get('MMD_PAUSE_FILE')!=str(Path(bar['directory'])/'pause.request') or not Path(os.environ['MMD_PAUSE_FILE']).is_file():
            raise ValueError('missing native pause marker')
        if os.environ.get('MMD_GPU_LOCK_FD') is not None:
            raise ValueError('control-only barrier must not take GPU')
        prefix=s[KEY]['logical_order'][:3]
        completed=[]
        for name in prefix:
            row=next(x for x in s['tasks'] if x['spec']['id']==name)
            if row['status'] not in TERMINAL:raise ValueError('short task not terminal')
            completed.append([name,row['status'],row.get('task_outcome')])
        atomic(Path(bar['terminal_receipt']),dict(outcome='COMPLETE',role='ADMINISTRATIVE_FIFO_HOLD_NO_COMPUTE',
            trials=completed,gpu_compute=False,authorization=AUTH,plan_sha256=digest,
            await_worker_manual_pause_and_actual_release=True))


def transact(mode,plan_path,digest,m):
    plan,specs=reviewed_plan(plan_path,digest,m)
    p=Q/'state.json'
    bar=barrier_spec(plan_path,digest)
    if mode=='barrier':
        barrier(plan_path,digest,bar,p);return
    key=OPS/(digest+'.before.json')
    with lock_state():
        s=rd(p)
        state_safe(s)
        already=s.get(KEY)
        if already and already['plan_sha256']!=digest:
            raise ValueError('different or concurrent batch enrolled')
        previous=rd(check(BEFORE_CROP,OLD_CROP_SHA))
        reference=rd(key) if already else s
        n=derive(reference,m,previous,specs,bar,digest)
        # Timestamp values may differ under reconstruction, compare persisted specs,
        # order and all other physical historical rows without rebuilding their values.
        if already:
            if (already['status']!='STAGED_MANUAL_PAUSE_RETAINED'
                or already['logical_order']!=n[KEY]['logical_order']
                or len(s['tasks'])!=len(n['tasks'])
                or s['tasks'][:175]!=n['tasks'][:175]
                or any({k:v for k,v in x.items() if k!='added'}!={k:v for k,v in y.items() if k!='added'}
                       for x,y in zip(s['tasks'][175:],n['tasks'][175:]))):
                raise ValueError('staged records changed; cannot resume scope')
        for spec in specs:unopened(spec)
        unopened(previous)
        with idle_lease():
            proof=e10(plan,m)
            if mode=='preview':
                print(json.dumps(dict(state='DRY_RUN_NO_WRITE',order=n[KEY]['logical_order'],e10=proof)));return
            if mode=='stage':
                if already:
                    print(json.dumps(dict(state='ALREADY_STAGED_STILL_PAUSED',order=already['logical_order'])));return
                if key.exists():
                    if rd(key)!=s:raise ValueError('different pre-transaction backup already exists')
                else:atomic(key,s)
                arm_barrier(bar)
                atomic(p,n,replace=True)
                if rd(p)!=n:raise ValueError('queue state readback differs; do not activate')
                print(json.dumps(dict(state='STAGED_PAUSE_RETAINED',order=n[KEY]['logical_order'],e10=proof)));return
            if mode!='activate' or not already:
                raise ValueError('explicit exact stage-then-activate only')
            arm_barrier(bar)
            s['pause_policy']={'manual':False,'system':None};s['paused']=False
            s[KEY]['status']='ACTIVATED_BATCH_ENDS_IN_MANUAL_PAUSE'
            t,_=m.eligible(s)
            if t['spec']['id']!=CROP:
                raise ValueError('would not start first authorized short trial')
            atomic(p,s,replace=True)
            if rd(p)!=s:raise ValueError('activation readback differs')
            print(json.dumps(dict(state='ONLY_SHORT_PREFIX_RELEASED',order=already['logical_order'],e10=proof)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('preview','stage','activate','barrier'))
    p.add_argument('plan',type=Path);p.add_argument('digest')
    a=p.parse_args()
    if a.plan.is_symlink() or not a.plan.resolve().is_relative_to(OPS):
        raise SystemExit('exact local staged plan path within authorized ops folder required')
    transact(a.mode,a.plan.resolve(),a.digest,load_worker(WORKER))
