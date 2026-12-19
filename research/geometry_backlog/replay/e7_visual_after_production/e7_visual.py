#!/usr/bin/env python3
"""Root-only batch transaction for the three independently authorized E7 visual exports after the production hold."""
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
OPS=Q/'e7-visual-after-production-20261219a'
PROD=Q/'e7-priority-production-20261219a'
P_SCRIPT=PROD/'checked/e7_production.py'
P_SHA='6a39622c22fc6a36d8a6b38074520de74c089b5ab0cac1a4070138d70d41574a'
BOUNDARY_OWNER='Sentinel_bdab2ecef9708191bbb35d6c3a712ad2'
P_KEY='owner_e7_priority_production_v1'
P_END='e7-priority-production-manual-hold-20261219a'
WATCH=Q/'l-e7-boundary-stop-20261219a'
AUTH='Sentinel_9b4f8afe789c81918a5214ba58dc457a'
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
EDGE=ROOT/'runs/research/clean1400-edge320-20261219a-v3/fifo-spec.json'
EDGE_SHA='00e3a0d15542f9e3c8602bc61aa0e9aee003099a6299b7aa4d7421fecb3d4ee8'
EDGE_READY='906a601ce7994d1f3bad5de33c6d63590c4ef343c5d221b697c7ad2dba58b4ba'
EDGE_PERMIT='7c90efe90659148198039659087ed4bd7b031ac0acfd906afa878ff806d216aa'
EDGE_AUTH='7c12f0db158c37de2610380a1a699dff8eec91cf058445b233912b345a7bea11'
KEEP={169:'r16-lb-realhs-20261218a',170:'c4-e25-e50-history-20261218a',
      174:'p2-medoid-lb-realhs-20261218a-after-json-recovery',175:'astra-codetr-b50-e20-rolling-20261219a'}
END='e7-visual-short-batch-owner-hold-20261219a'
KEY='owner_e7_visual_after_production_v1'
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
    if plan.get('boundary_owner')!=BOUNDARY_OWNER or not re.fullmatch('[a-f0-9]{64}',plan.get('production_plan_sha256','')):
        raise ValueError('requires already authorized and verified E7 production plan, never E8/E10')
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
        section=item['section']
        if section==2:
            if path!=EDGE or item['sha256']!=EDGE_SHA:
                raise ValueError('wrong authorized edge320 extraction/CPU protected boundary')
            ready=rd(check(path.with_name('ready.json'),EDGE_READY))
            permit=rd(check(path.with_name('permit.json'),EDGE_PERMIT))
            auth=rd(check(path.with_name('boundary-authority.json'),EDGE_AUTH))
            if (auth['approval'],auth['epoch'],auth['absolute_updates'],auth['prior_task'])!=(BOUNDARY_OWNER,7,4900,L) or ready['boundary_authority_sha256']!=EDGE_AUTH:
                raise ValueError('§2 has wrong actual E7 admission authority')
            x=spec['protected_cpu_tail']
            check(Path(x['entry']),x['sha256'])
            if (ready['approval']!=AUTH or permit['owner_approval']!=AUTH or not permit['approved_gpu']
                or ready['limits']['gpu_s']!=permit['gpu_seconds'] or ready['permit_sha256']!=EDGE_PERMIT
                or spec['stages'][0]['argv'][-2:]!=[x['entry'],'dispatch']):
                raise ValueError('invalid exact edge320 source/owner/budget')
            valid_cap=ready['limits']['gpu_s']
        else:
            valid_cap=gpu_seconds(spec)
        if valid_cap!=item['gpu_s'] or not 0<item['gpu_s']<=cap:
            raise ValueError('no budget widening or unsigned GPU envelope')
        signature=item['extraction_argv']
        if (not isinstance(signature,list) or signature!=spec['stages'][0]['argv']
            or (section!=2 and not any(isinstance(x,str) and x in ('dispatch-gpu','dispatch-extract','extract-only') for x in signature))):
            raise ValueError('root must pin a reviewed extraction-only argv; no synchronous scoring path')
        if item['section']==1:
            if not path.parent.name.startswith(CROP+'-') or item['sha256'] in (OLD_CROP_SHA,SYNCHRONOUS_CROP_SHA) or spec['id']!=CROP:
                raise ValueError('wrong independent original-ID crop replacement (old synchronous entry forbidden)')
        elif section!=2 and spec.get('authorization')!=AUTH:
            raise ValueError('new independent spec authorization must match the current instruction')
        if item['section']==3 and (path!=KNOWN3 or item['sha256']!=KNOWN3_SHA):
            raise ValueError('outside explicitly reviewed §3 image-presence extraction')
        specs.append(spec)
    if len({s['id'] for s in specs})!=3 or len({s['directory'] for s in specs})!=3:
        raise ValueError('owners must supply independent run/spec identities')
    return plan,specs


def barrier_spec(planpath,digest,section):
    ident=END+'-section-'+str(section)
    d=OPS/ident
    return dict(id=ident,cwd=str(ROOT),directory=str(d/'fifo'),authorized=True,authorization=AUTH,gpu=False,
        env={'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1'},
        terminal_receipt=str(d/'hold.json'),stages=[dict(name='hold_for_owner_after_three_short_exports',
            argv=['/usr/bin/python3','-Bu',str(Path(__file__).resolve()),'barrier',str(planpath),digest,'--section',str(section)])])


def derive(old,m,previous_crop,specs,bars,plan_sha):
    state_safe(old)
    all_=old['tasks']
    if len(all_)!=176 or old.get('task_holds') or any((k in old) for k in (KEY,)):
        raise ValueError('unexpected queue append/hold; do not silently re-prioritize more work')
    if any(all_[i-1]['spec']['id']!=name for i,name in KEEP.items()):
        raise ValueError('original physical entries changed')
    if all_[172]['spec']!=previous_crop or not untouched(all_[172]):
        raise ValueError('original #173 exact same untouched queued crop entry required')
    if any(not untouched(all_[i-1]) for i in (170,175)):
        raise ValueError('C4 and old B must remain original unstarted tail entries')
    if any(r['status'] not in TERMINAL for i,r in enumerate(all_,1) if i not in (170,173,175)):
        raise ValueError('production or older work has not reached terminal')
    expected_prod=(L,KEEP[174],KEEP[169],P_END)
    named_slots=sorted((r for r in all_ if r.get('logical_slot')==168),key=lambda r:r['attempt_ordinal'])
    if [r['spec']['id'] for r in named_slots]!=list(expected_prod) or [r['attempt_ordinal'] for r in named_slots]!=[1,2,3,4]:
        raise ValueError('production prefix identities or native order changed')
    if old[P_KEY]['state']!='ONLY_PRODUCTION_PAIR_RELEASED' or named_slots[-1]['status']!='done':
        raise ValueError('production batch has not reached its native hold')
    if not all(r.get('release_proof',{}).get('safe') for r in named_slots):
        raise ValueError('a producer or earlier hold has not actually released resources')
    s=copy.deepcopy(old)
    s['tasks'][172]['spec']=specs[0]
    s['tasks'][172].update(logical_slot=168,attempt_ordinal=5,owner_visual_batch=plan_sha)
    ordered=[y for pair in zip(specs,bars) for y in pair]
    for i,x in enumerate(ordered[1:],6):
        s['tasks'].append(dict(spec=x,status='queued',stage=0,added=time.time(),
                               logical_slot=168,attempt_ordinal=i,owner_visual_batch=plan_sha))
    ids=[r['spec']['id'] for r in s['tasks']]
    dirs=[r['spec']['directory'] for r in s['tasks']]
    axes=[(r.get('logical_slot',i),r.get('attempt_ordinal',0)) for i,r in enumerate(s['tasks'],1)]
    if len(set(ids))!=len(ids) or len(set(dirs))!=len(dirs) or len(set(axes))!=len(axes):
        raise ValueError('conflicted ID, directory or logical key')
    order=[r['spec']['id'] for r in m.logical_rows(s) if r['status'] not in TERMINAL]
    if order!=[x['id'] for x in ordered]+[KEEP[170],KEEP[175]]:
        raise ValueError('logical order is not the exact reviewed batch prefix')
    for run in ordered:
        rows=m.logical_rows(s)
        idx=next(i for i,r in enumerate(rows) if r['spec']['id']==run['id'])
        previous={r['spec']['id'] for r in rows[:idx]}
        refs=set(run.get('after',()))|{r['task_id'] for r in run.get('requires_artifacts',())}
        if not refs<=previous:raise ValueError('elevated spec still depends on a later pending task')
    s[KEY]=dict(approval=AUTH,plan_sha256=plan_sha,logical_order=order,status='HOLD_BETWEEN_STUDIES',active_section=0,closed=[])
    return s


def e7(plan,m,s):
    path=Path(plan['production_plan_path'])
    if path.is_symlink() or not path.resolve().is_relative_to(PROD):
        raise ValueError('requires previously used verified E7 production plan')
    now=s[P_KEY]
    h=plan['production_plan_sha256']
    if now['plan_sha256']!=h or now['state']!='ONLY_PRODUCTION_PAIR_RELEASED':
        raise ValueError('signed production prefix not executed/held')
    check(P_SCRIPT,P_SHA)
    s0=importlib.util.spec_from_file_location('verified_e7_prod',P_SCRIPT)
    prod=importlib.util.module_from_spec(s0);s0.loader.exec_module(prod)
    earlier=rd(check(path,h))
    proof=prod.complete_gate(s,earlier,m)
    rec=named(s,P_END)
    if rec['status']!='done' or rec.get('formal_terminal',{}).get('kind')!='fresh' or not rec.get('release_proof',{}).get('safe'):
        raise ValueError('production native hold has not actually paused and drained')
    r=rec['formal_terminal'];t=rd(check(Path(r['path']),r['sha256']))
    if t['plan_sha256']!=h or t['role']!='ADMINISTRATIVE_NO_GPU_HOLD_BEFORE_VISUAL_OR_LONG_TRAIN':
        raise ValueError('wrong prior administrative hold')
    return proof,earlier


def write_edge_admission(state,earlier,*,stage):
    proof=named(state,L)['release_proof']
    d=EDGE.parent
    dest=d/'l-release-admission.json'
    q=dict(boundary_authority_sha256=EDGE_AUTH,
           native_watcher_terminal_sha256=earlier['watcher_terminal_sha256'],
           independent_readback_sha256=earlier['independent_e7_cpu_readback_sha256'],
           fifo_release_proof_sha256=sha256(json.dumps(proof,sort_keys=True,separators=(',',':'),
                                                       allow_nan=False).encode()).hexdigest())
    if proof.get('safe') is not True or proof['gpu']['compute_apps']:
        raise ValueError('cannot grant edge320 metadata from uncleared native queue evidence')
    if dest.exists():
        if dest.is_symlink() or rd(dest)!=q:raise ValueError('conflicting exact edge320 E7 metadata')
    elif stage:atomic(dest,q)
    else:raise ValueError('required exact §2 E7 metadata was not staged')
    return q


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


def barrier(digest,bar,section,statefile):
    with lock_state():
        s=rd(statefile)
        running=[x for x in s['tasks'] if x['status']=='running']
        if (len(running)!=1 or running[0]['spec']!=bar or s[KEY]['plan_sha256']!=digest
            or s[KEY]['active_section']!=section):
            raise ValueError('not the one registered control-only pause marker for this study')
        if os.environ.get('MMD_PAUSE_FILE')!=str(Path(bar['directory'])/'pause.request') or not Path(os.environ['MMD_PAUSE_FILE']).is_file():
            raise ValueError('missing native pause marker')
        if os.environ.get('MMD_GPU_LOCK_FD') is not None:
            raise ValueError('control-only barrier must not take GPU')
        ids=s[KEY]['logical_order'][:section*2-1:2]
        prior=[]
        for name in ids:
            row=next(x for x in s['tasks'] if x['spec']['id']==name)
            if row['status'] not in TERMINAL:raise ValueError('short extraction not terminal')
            prior.append([name,row['status'],row.get('task_outcome')])
        atomic(Path(bar['terminal_receipt']),dict(outcome='COMPLETE',role='ADMINISTRATIVE_FIFO_HOLD_NO_COMPUTE',
            trials=prior,section=section,gpu_compute=False,authorization=AUTH,plan_sha256=digest,
            await_worker_manual_pause_and_actual_release=True))


def named(s,ident):
    arr=[r for r in s['tasks'] if r['spec']['id']==ident]
    if len(arr)!=1:raise ValueError('unique explicit owner identity missing: '+ident)
    return arr[0]


def drained(unit,m):
    if not re.fullmatch(r'mmd-[A-Za-z0-9_.-]+[.]service',unit):
        raise ValueError('CPU worker should be explicitly named')
    r=dict(z.split('=',1) for z in call('systemctl','--user','show',unit,
      '--property=MainPID,ControlPID,ActiveState,ControlGroup').splitlines())
    if (r['MainPID']!='0' or r['ControlPID']!='0' or r['ActiveState'] not in ('inactive','failed')
        or m.release.populated(r['ControlGroup'])):
        raise ValueError('CPU process still running/draining')


def close_prior(s,j,plan,specs,bars,m,digest,evidence,evidence_sha):
    """Allow the next GPU only after the preceding study has closed its own CPU window."""
    a=named(s,specs[j-1]['id']);b=named(s,bars[j-1]['id'])
    if b['status']!='done' or not b.get('release_proof',{}).get('safe'):
        raise ValueError('native pause barrier not terminal and truly released')
    bp=b.get('formal_terminal',{})
    if bp.get('kind')!='fresh':raise ValueError('no actual fresh native pause receipt')
    actual=rd(check(Path(bp['path']),bp['sha256']))
    if (actual['section'],actual['plan_sha256'])!=(j,digest):
        raise ValueError('wrong native per-study hold proof')
    if a['status'] in ('blocked','failed','cancelled','interrupted'):
        if a['status']!='blocked' and not a.get('release_proof',{}).get('safe'):
            raise ValueError('preceding failure has no real release proof')
        return dict(section=j,disposition='GPU_NOT_ADMITTED_OR_NOT_COMPLETE',gpu_status=a['status'],
                    research_complete=False)
    if a['status']!='done' or not a.get('release_proof',{}).get('safe') or a.get('formal_terminal',{}).get('kind')!='fresh':
        raise ValueError('preceding extraction not known terminal')
    g=a['formal_terminal']
    pp=Path(specs[j-1]['terminal_receipt'])
    if str(pp)!=g['path']:raise ValueError('wrong prior sealed extraction path')
    ready=rd(check(pp,g['sha256']))
    item=plan['items'][j-1]
    if ready.get('exit_code')!=0 or ready.get(item.get('gpu_release_key','verified_gpu_release')) is not True:
        raise ValueError('previous GPU receipt is not exact extraction with release')
    if not evidence or not evidence_sha or evidence.is_symlink() or not evidence.resolve().is_relative_to(OPS):
        raise ValueError('root must pin prior CPU outcome or genuine original elapsed-wall exhaustion')
    v=rd(check(evidence,evidence_sha))
    if (v['approval'],v['plan_sha256'],v['section'],v['extraction_sha256'])!=(AUTH,digest,j,g['sha256']):
        raise ValueError('CPU handoff refers to different approval, study, or extraction')
    drained(item['cpu_unit'],m)
    with (ROOT/'runs/ops/cpu-sidecar-guard-20261217a/replay-heavy.lock').open('r+b') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(f,fcntl.LOCK_UN)
    term=Path(item['cpu_terminal_path'])
    if not term.is_relative_to(Path(specs[j-1]['terminal_receipt']).parent):
        raise ValueError('CPU closure not inside the correctly named prior study run')
    if v['disposition']=='CPU_TERMINAL':
        t=rd(check(term,v['terminal_sha256']))
        key=item['cpu_outcome_key']
        value=t.get(key)
        if value not in item['cpu_terminal_values']:
            raise ValueError('unrecognized actual CPU terminal schema')
        return dict(section=j,disposition=v['disposition'],evidence_sha256=evidence_sha,
                    cpu_terminal_sha256=v['terminal_sha256'],cpu_state=value)
    if v['disposition']!='ORIGINAL_CONTINUOUS_WALL_EXPIRED' or term.exists():
        raise ValueError('CPU result must be reported, not called an expiry')
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    if item.get('clock_kind')!='continuous-monotonic':
        raise ValueError('original active-service wall is not a continuous elapsed-time expiry')
    cap=specs[j-1]['resource_envelope']['wall_s']
    origin=ready[item['extract_monotonic_origin_key']]
    if (v.get('boot_id')!=boot or type(origin) not in (int,float) or not 0<origin<time.monotonic()
        or time.monotonic()-origin<cap):
        raise ValueError('original continuous wall budget still open or clock unverified')
    return dict(section=j,disposition=v['disposition'],original_wall_cap_s=cap,
                elapsed_monotonic_s=time.monotonic()-origin,evidence_sha256=evidence_sha,research_complete=False)


def transact(mode,plan_path,digest,m,section=None,evidence=None,evidence_sha=None):
    plan,specs=reviewed_plan(plan_path,digest,m)
    p=Q/'state.json'
    bars=[barrier_spec(plan_path,digest,j) for j in (1,2,3)]
    if mode=='barrier':
        if section not in (1,2,3):raise ValueError('exact internal section required')
        barrier(digest,bars[section-1],section,p);return
    key=OPS/(digest+'.before.json')
    with lock_state():
        s=rd(p)
        state_safe(s)
        already=s.get(KEY)
        if already and already['plan_sha256']!=digest:
            raise ValueError('different or concurrent batch enrolled')
        previous=rd(check(BEFORE_CROP,OLD_CROP_SHA))
        reference=rd(key) if already else s
        n=derive(reference,m,previous,specs,bars,digest)
        if already:
            visible={x['id'] for x in (*specs,*bars)}
            def strip(row):
                if row['spec']['id'] not in visible:return row
                return {k:v for k,v in row.items() if k in ('spec','logical_slot','attempt_ordinal','owner_visual_batch')}
            if (already['logical_order']!=n[KEY]['logical_order'] or len(s['tasks'])!=len(n['tasks'])
                or any(strip(a)!=strip(b) for a,b in zip(s['tasks'],n['tasks']))):
                raise ValueError('staged records changed or old work dispatched')
        earliest=(already['active_section']+1) if already else 1
        for item in specs[earliest-1:]:unopened(item)
        unopened(previous)
        with idle_lease():
            proof,earlier=e7(plan,m,s)
            if mode=='preview':
                print(json.dumps(dict(state='DRY_RUN_NO_WRITE',next_section=earliest,order=n[KEY]['logical_order'],e7=proof)));return
            if mode=='stage':
                if already:
                    print(json.dumps(dict(state='ALREADY_STAGED_STILL_PAUSED',order=already['logical_order'])));return
                if key.exists():
                    if rd(key)!=s:raise ValueError('different pre-transaction backup already exists')
                else:atomic(key,s)
                for marker in bars:arm_barrier(marker)
                write_edge_admission(s,earlier,stage=True)
                atomic(p,n,replace=True)
                if rd(p)!=n:raise ValueError('queue state readback differs; do not activate')
                print(json.dumps(dict(state='STAGED_PAUSE_RETAINED',order=n[KEY]['logical_order'],e7=proof)));return
            if mode!='activate' or not already or section!=earliest or section not in (1,2,3):
                raise ValueError('explicit exact next study stage activation only')
            if section>1:
                already['closed'].append(close_prior(s,section-1,plan,specs,bars,m,digest,evidence,evidence_sha))
            if section==2:write_edge_admission(s,earlier,stage=False)
            arm_barrier(bars[section-1])
            s['pause_policy']={'manual':False,'system':None};s['paused']=False
            s[KEY]['active_section']=section
            t,_=m.eligible(s)
            if t['spec']['id']!=specs[section-1]['id']:
                raise ValueError('wrong study would start; no old training released')
            atomic(p,s,replace=True)
            if rd(p)!=s:raise ValueError('activation readback differs')
            print(json.dumps(dict(state='ONE_SHORT_EXTRACTION_RELEASED',section=section,order=already['logical_order'],e7=proof)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('preview','stage','activate','barrier'))
    p.add_argument('plan',type=Path);p.add_argument('digest')
    p.add_argument('--section',type=int)
    p.add_argument('--previous-close',type=Path);p.add_argument('--previous-close-sha')
    a=p.parse_args()
    if a.plan.is_symlink() or not a.plan.resolve().is_relative_to(OPS):
        raise SystemExit('exact local staged plan path within authorized ops folder required')
    transact(a.mode,a.plan.resolve(),a.digest,load_worker(WORKER),a.section,a.previous_close,a.previous_close_sha)
