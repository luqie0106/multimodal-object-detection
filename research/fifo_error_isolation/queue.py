#!/usr/bin/env python3
"""Disk FIFO for explicitly prepared, authorized command lists. Linux stdlib only."""
import argparse
import contextlib
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
import uuid

import outcome
import release

DEFAULT = '/home/luqie/projects/mmd/runs/ops/training-queue'
GPU_LOCK = '/home/luqie/projects/mmd/runs/ops/mmd-next-stage-20261209.gpu.lock'


def write(p, obj):
    tmp = p.with_suffix('.tmp')
    with tmp.open('w') as f:
        json.dump(obj, f, indent=2); f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, p)
    fd = os.open(p.parent, os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)


@contextlib.contextmanager
def state(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root/'control.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        p = root/'state.json'
        obj = json.loads(p.read_text()) if p.exists() else {'paused': False, 'tasks': []}
        yield obj
        write(p, obj)


def validate(spec):
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', spec['id']):
        raise ValueError('id must be a simple experiment ID')
    if spec.get('authorized') is not True:
        raise ValueError('task must be explicitly authorized and prepared')
    if not Path(spec['directory']).is_absolute() or not Path(spec['cwd']).is_dir():
        raise ValueError('absolute independent directory and existing cwd required')
    if not spec['stages']:
        raise ValueError('stages required')
    after=spec.get('after',[])
    if not isinstance(after,list) or len(after)!=len(set(after)) or any(not re.fullmatch(r'[A-Za-z0-9_.-]+',n) for n in after):
        raise ValueError('after: ordered prior task identities')
    declared=spec.get('complete_outcomes',[])
    if not isinstance(declared,list) or any(not isinstance(x,str) for x in declared):raise ValueError('complete_outcomes')
    prereq=spec.get('requires_artifacts',[])
    if not isinstance(prereq,list):raise ValueError('requires_artifacts list required')
    for a in prereq:
        if not re.fullmatch(r'[A-Za-z0-9_.-]+',a['task_id']) or not Path(a['path']).is_absolute():
            raise ValueError('artifact earlier parent + absolute path required')
        if not re.fullmatch(r'[0-9a-f]{64}',a['sha256']) or a.get('accepted_result','COMPLETED') not in ('COMPLETED','SCIENTIFIC_STOP'):
            raise ValueError('artifact SHA256 and terminal identity required')
    for s in spec['stages']:
        if not re.fullmatch(r'[A-Za-z0-9_.-]+', s['name']): raise ValueError('bad stage name')
        for key in ('argv', 'resume_argv'):
            if key in s and (not s[key] or not all(isinstance(x,str) for x in s[key])):
                raise ValueError('stage commands must be nonempty argv arrays')


def init_policy(q):
    if 'pause_policy' not in q:
        # Cannot reliably distinguish the old overloaded flag. Always retain it.
        q['pause_policy']={'manual':bool(q.get('paused')),'system':None}
    sync_pause(q)

def sync_pause(q):
    p=q['pause_policy'];q['paused']=bool(p['manual'] or p['system'])

def failure(q,reason):
    q['pause_policy']['system']=reason;sync_pause(q)

def find(q,ident):return next(t for t in q['tasks'] if t['spec']['id']==ident)

def logical_rows(q):
    return [r for _,r in sorted((( (r.get('logical_slot',i),r.get('attempt_ordinal',0)),r)
                                 for i,r in enumerate(q['tasks'],1)),key=lambda pair:pair[0])]

def add_recovery_batch(q,packet):
    if not q['paused'] or not q['pause_policy']['manual'] or q.get('release_fence') or any(t['status']=='running' for t in q['tasks']):
        raise ValueError('requires preserved explicit manual pause and no running or fenced task')
    originals=q['tasks']
    pairs=packet['attempts']
    if [x['logical_slot'] for x in pairs]!=[167,168] or not re.fullmatch(r'Sentinel_[0-9a-f]+',packet['approval']):
        raise ValueError('exact owner-approved 167/168 single batch')
    if len(originals)!=packet['expected_physical_count'] or len(originals)<170:
        raise ValueError('concurrent queue edit; restage against actual state')
    past=[(x['spec']['id'],x['status']) for x in originals[165:170]]
    if past!=[tuple(y) for y in packet['historical_tail']]:
        raise ValueError('historical task identity/state mismatch')
    ids={t['spec']['id'] for t in originals};dirs={t['spec']['directory'] for t in originals}
    new=[]
    for row,expected in zip(pairs,('p2-medoid-lb-realhs-20261218a','astra-codino-l-e24-continue-20261218a')):
        slot=row['logical_slot'];old=originals[slot-1];spec=row['spec']
        validate(spec)
        if old['spec']['id']!=expected or row['recovery_of']!=expected or old['status'] not in outcome.TERMINAL:
            raise ValueError('recovery historical row does not match')
        if any(t.get('logical_slot')==slot for t in originals):
            raise ValueError('one recovery per original logical slot')
        if spec['id'] in ids or spec['directory'] in dirs or spec.get('gpu') is not (slot==168):
            raise ValueError('independent original lease mode and new directory required')
        p=outcome.terminal_path(spec)
        if p is None or p.exists() or Path(spec['directory']).exists():
            raise ValueError('clean new attempt required; no recycling previous outputs')
        new.append(dict(spec=spec,status='queued',stage=0,added=time.time(),logical_slot=slot,attempt_ordinal=1,
                        recovery_of=expected,recovery_approval=packet['approval']))
        ids.add(spec['id']);dirs.add(spec['directory'])
    originals.extend(new)

def eligible(q):
    if q.get('paused') or q.get('release_fence'):return None
    ordered=logical_rows(q)
    for i,t in enumerate(ordered):
        if t['status'] in outcome.TERMINAL:continue
        if t['status']!='queued':raise RuntimeError('unknown/unreconciled FIFO state '+repr(t['status']))
        return t,ordered[:i]
    return None

def stage_finished(q,t,proof,code,last=False,value=None,terminal=None,pause_requested=False):
    spec=t['spec'];now=time.time()
    t.update(release_proof=proof,pid=None,exit_code=code)
    if terminal is not None:t['formal_terminal']=terminal
    explicit_stop=isinstance(value,dict) and any(value.get(k) is False for k in ('verified_gpu_release','safe_gpu_handoff'))
    if not proof['safe'] or explicit_stop:
        t.update(status='interrupted',task_outcome='RESOURCE_RELEASE_UNVERIFIED',finished=now)
        failure(q,'RESOURCE_RELEASE_UNVERIFIED:'+spec['id'])
        # Keep the unresolved resource fence and kernel lease. Never keep
        # calling the original launch argv on a failed/in-flight attempt.
        return
    q.pop('release_fence',None)
    if pause_requested:
        q['pause_policy']['manual']=True
    cls=outcome.assess(value,code,spec.get('complete_outcomes',()))
    if code!=0 or (last and cls=='ENGINEERING_FAILURE'):
        t.update(status='failed',task_outcome=('INTERRUPTED_BY_PAUSE' if pause_requested else cls),finished=now)
    else:
        t['stage']+=1
        t['resume']=False
        if last:
            t.update(status='done',task_outcome=cls,finished=now)
        elif pause_requested or q['pause_policy']['system']:
            # Explicit pause-current stopped at a stage boundary. A plain
            # pause preserves the original semantics: don't start a new task.
            t.update(status='queued',task_outcome='PAUSED_AFTER_SAFE_STAGE')
    sync_pause(q)

def rehydrate(q):
    init_policy(q)
    for t in q['tasks']:
        if t['status']=='queued' and t.get('resume') and not t.get('explicit_retry_token'):
            # A legacy worker could already have promoted a crash to queued.
            # Only a new explicit operator retry can create this token.
            t.update(status='interrupted',task_outcome='LEGACY_RECOVERY_NOT_STARTED',finished=time.time())
            failure(q,'LEGACY_RESTART_PROVENANCE_UNVERIFIED:'+t['spec']['id'])
        elif t['status']=='running':
            t.update(status='interrupted',task_outcome='INTERRUPTED_NO_AUTORETRY',finished=time.time())
            # Known run state can later be re-proven passively. A legacy
            # orphan has no trustworthy baseline and needs operator review.
            if not q.get('release_fence'):
                q['release_fence']={'id':t['spec']['id'],'baseline':None,'gpu':bool(t['spec'].get('gpu',True))}
            failure(q,'WORKER_RESTART_INTERRUPTED:'+t['spec']['id'])

def acquire():
    g=open(GPU_LOCK,'a+')
    try:fcntl.flock(g,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        g.close();return None
    return g

def try_drain(root,fence,gpu):
    if fence.get('gpu') and gpu is None:
        gpu=acquire()
        if gpu is None:return None
    r=release.probe(fence.get('baseline'),fence.get('pgid'),fence.get('token'),1)
    if r['safe']:
        with state(root) as q:
            if q.get('release_fence')==fence:
                q.pop('release_fence');q['last_recovered_release']=r
                # Clearing a proven fence doesn't clear the system pause.
                sync_pause(q)
        if gpu:gpu.close()
        return None
    return gpu

def run_task(root,ident,gpu,lock_start):
    with state(root) as q:
        t=find(q,ident)
        if q['paused'] or t['status']!='queued':return
        spec=t['spec']
    directory=Path(spec['directory']);directory.mkdir(parents=True,exist_ok=True)
    pause_file=directory/'pause.request'
    while True:
        with state(root) as q:
            t=find(q,ident)
            if (t['status'] not in ('running','queued') or
                (q['paused'] and (t['status']=='queued' or pause_file.exists() or q['pause_policy']['system']))):return
            i=t['stage'];recovery=t.get('resume',False)
        stage=spec['stages'][i];last=(i==len(spec['stages'])-1)
        # If passive resource inventory is unavailable, stop before spawning.
        baseline=release.before(bool(gpu))
        if 'protected_cpu_tail' in spec:
            baseline['protected_cpu_tail']=spec['protected_cpu_tail']
        token=uuid.uuid4().hex;ns=time.time_ns()
        with state(root) as q:
            t=find(q,ident)
            if q['paused'] and (t['status']=='queued' or pause_file.exists() or q['pause_policy']['system']):return
            if i==0 or 'attempt_start_ns' not in t or recovery:
                t['attempt_start_ns']=ns
                t['terminal_before']=outcome.stamp(outcome.terminal_path(spec))
                t.pop('formal_terminal',None)
                t['started']=lock_start
            attempt_start=t['attempt_start_ns'];prior=t['terminal_before']
            t['status']='running';t['run_token']=token
            q['release_fence']={'id':ident,'baseline':baseline,'token':token,'gpu':bool(gpu),'pgid':None}
            # The fence prevents *another* task, not the current serial stage.
        argv=stage.get('resume_argv') if recovery else stage['argv']
        rec={'stage':stage['name'],'argv':argv,'started':time.time(),'logs':str(directory),
             'checkpoint':spec.get('checkpoint'),'run_token':token}
        child=None
        try:
            if argv is None:raise FileNotFoundError('no prepared explicit recovery command')
            env=os.environ.copy();env.update(spec.get('env',{}))
            env.update(MMD_PAUSE_FILE=str(pause_file),MMD_QUEUE_RUN_TOKEN=token)
            env.pop('MMD_GPU_LOCK_FD',None)
            if gpu:env['MMD_GPU_LOCK_FD']=str(gpu.fileno())
            with (directory/(stage['name']+'.stdout.log')).open('ab') as stdout,(directory/(stage['name']+'.stderr.log')).open('ab') as stderr:
                child=subprocess.Popen(argv,cwd=spec['cwd'],env=env,stdout=stdout,stderr=stderr,
                                       pass_fds=(gpu.fileno(),) if gpu else (),start_new_session=True)
                with state(root) as q:
                    find(q,ident)['pid']=child.pid;q['release_fence']['pgid']=child.pid
                print(f'{ident} stage={stage["name"]} pid={child.pid}',flush=True)
                code=child.wait()
        except (OSError,ValueError) as exc:
            code=70;rec['error']=repr(exc)
        rec.update(exit_code=code,finished=time.time())
        # Never reuse an older .result.json; preserve both archives.
        write(directory/(stage['name']+f'.attempt-{ns}.json'),rec)
        write(directory/(stage['name']+'.result.json'),rec)
        proof=release.probe(baseline,child.pid if child else None,token)
        value,m=outcome.fresh(spec,attempt_start,prior)
        if not last and not code and outcome.assess(value) != 'ENGINEERING_FAILURE':
            value,m=None,None
        if not last and outcome.assess(value)=='ENGINEERING_FAILURE':
            last=True
        with state(root) as q:
            t=find(q,ident)
            t['failed_stage']=stage['name'] if code or outcome.assess(value)=='ENGINEERING_FAILURE' else None
            stage_finished(q,t,proof,code,last,value,m,pause_file.exists())
            ended=last or t['status']!='running'
        if ended:
            print(f'{ident} outcome={outcome.assess(value,code)} safe={proof["safe"]}',flush=True)
            return

def tick(root,held):
    with state(root) as q:
        init_policy(q)
        fence=q.get('release_fence')
        try:task=None if fence else eligible(q)
        except RuntimeError as exc:
            failure(q,'QUEUE_SYSTEM_ERROR:'+repr(exc));task=None
    if fence:return try_drain(root,fence,held)
    if not task:return None
    task,earlier=task
    ident=task['spec']['id']
    issues=outcome.unmet(task,earlier) # outside control lock, before GPU acquisition
    if issues:
        with state(root) as q:
            t=find(q,ident)
            if not q['paused'] and t['status']=='queued' and t['spec']==task['spec']:
                t.update(status='blocked',task_outcome='BLOCKED_ARTIFACT_OR_ORDER_DEPENDENCY',blockers=issues,finished=time.time())
        return None
    gpu=acquire() if task['spec'].get('gpu',True) else None
    lock_start=time.time()
    if task['spec'].get('gpu',True) and gpu is None:return None
    try:run_task(root,ident,gpu,lock_start)
    except Exception as exc:
        with state(root) as q:
            t=find(q,ident)
            if t['status']=='running':t.update(status='interrupted',task_outcome='INTERRUPTED_NO_AUTORETRY',error=repr(exc))
            failure(q,'QUEUE_SYSTEM_ERROR:'+repr(exc))
        print(f'{ident} queue system failure: {exc!r}',flush=True)
    finally:
        with state(root) as q:
            keep=bool(q.get('release_fence'))
        if gpu and not keep:gpu.close();gpu=None
    return gpu

def worker(root):
    root.mkdir(parents=True,exist_ok=True)
    with (root/'worker.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with state(root) as q:rehydrate(q)
        held=None
        while True:
            held=tick(root,held)
            time.sleep(1)



def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(DEFAULT))
    p.add_argument('command',choices=['worker','status','add','add-recovery-batch','cancel','pause','resume','retry','skip','pause-current'])
    p.add_argument('value',nargs='?'); a=p.parse_args();root=a.root
    if a.command == 'worker': return worker(root)
    if a.command == 'add':
        spec=json.loads(Path(a.value).read_text());validate(spec)
    if a.command=='add-recovery-batch':packet=json.loads(Path(a.value).read_text())
    with state(root) as q:
        init_policy(q)
        if a.command == 'status': print(json.dumps(q,indent=2));return
        if a.command == 'add':
            if any(t['spec']['id']==spec['id'] or t['spec']['directory']==spec['directory'] for t in q['tasks']):
                raise ValueError('experiment ID and directory must be unique')
            before={t['spec']['id'] for t in q['tasks']}
            refs=set(spec.get('after',()))|{a['task_id'] for a in spec.get('requires_artifacts',())}
            if not refs<=before:raise ValueError('references must already precede task')
            q['tasks'].append({'spec':spec,'status':'queued','stage':0,'added':time.time()})
        elif a.command=='add-recovery-batch': add_recovery_batch(q,packet)
        elif a.command == 'pause': q['pause_policy']['manual']=True
        elif a.command == 'resume':
            if q.get('release_fence') and q['pause_policy']['system']:raise ValueError('resources remain unresolved; cannot resume')
            for old in q['tasks']:
                if old['status']=='queued' and old.get('task_outcome')=='PAUSED_AFTER_SAFE_STAGE':
                    (Path(old['spec']['directory'])/'pause.request').unlink(missing_ok=True)
            q['pause_policy']={'manual':False,'system':None}
        else:
            if a.command == 'pause-current':
                t=next(t for t in q['tasks'] if t['status']=='running')
                Path(t['spec']['directory'],'pause.request').touch();q['pause_policy']['manual']=True
            else:
                t=next(t for t in q['tasks'] if t['spec']['id']==a.value)
                if a.command == 'cancel':
                    if t['status']!='queued' or t['stage']!=0: raise ValueError('only unstarted queued tasks can be cancelled')
                    t['status']='cancelled'
                elif a.command in ('retry','skip'):
                    if t['status'] not in ('failed','interrupted','blocked'): raise ValueError('invalid task history for explicit action')
                    if q.get('release_fence') and q['pause_policy']['system']:raise ValueError('resources not yet proven released')
                    if a.command=='skip': t['status']='skipped'
                    else:
                        idx=t['stage']; stages=t['spec']['stages']
                        if idx>=len(stages) or not stages[idx].get('resume_argv'):
                            raise ValueError('no prepared explicit recovery; enqueue separately after owner approval')
                        Path(t['spec']['directory'],'pause.request').unlink(missing_ok=True)
                        t['status']='queued'; t['resume']=True; t['explicit_retry_token']=uuid.uuid4().hex; t.pop('attempt_start_ns',None)
        sync_pause(q)
    print(a.command+' recorded atomically')

if __name__=='__main__': main()
