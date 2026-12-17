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
    for s in spec['stages']:
        if not re.fullmatch(r'[A-Za-z0-9_.-]+', s['name']): raise ValueError('bad stage name')
        for key in ('argv', 'resume_argv'):
            if key in s and (not s[key] or not all(isinstance(x,str) for x in s[key])):
                raise ValueError('stage commands must be nonempty argv arrays')


def worker(root):
    root.mkdir(parents=True, exist_ok=True)
    singleton = (root/'worker.lock').open('a+')
    fcntl.flock(singleton, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with state(root) as q:
        for t in q['tasks']:
            if t['status'] == 'running':
                if t.get('restart_recoveries', 0) >= 1:
                    t['status'] = 'failed'; t['error'] = 'repeated service interruption; manual retry required'; q['paused'] = True
                    continue
                t['restart_recoveries'] = t.get('restart_recoveries', 0) + 1
                t['status'] = 'queued'; t['resume'] = True
                t['recovery_note'] = 'service interrupted; restart earliest incomplete stage with prepared resume command'
    while True:
        with state(root) as q:
            candidates = [t for t in q['tasks'] if t['status'] not in ('done','cancelled','skipped')]
            task = candidates[0] if candidates and not q['paused'] else None
            if task and task['status'] != 'queued': task = None
            if task: ident = task['spec']['id']
        if not task:
            time.sleep(1); continue
        gpu = None
        if task['spec'].get('gpu', True):
            gpu = open(GPU_LOCK, 'a+')
            try: fcntl.flock(gpu, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                gpu.close(); time.sleep(2); continue
        try:
            with state(root) as q:
                t = next(t for t in q['tasks'] if t['spec']['id'] == ident)
                if q['paused'] or t['status'] != 'queued': continue
                t['status'] = 'running'; t['started'] = time.time()
                spec = t['spec']; stage_index = t['stage']; recovery = t.get('resume',False)
            directory = Path(spec['directory']); directory.mkdir(parents=True,exist_ok=True)
            pause_file = directory/'pause.request'
            for i in range(stage_index,len(spec['stages'])):
                stage = spec['stages'][i]
                receipt_path = directory/(stage['name']+'.result.json')
                previous = json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
                if previous.get('exit_code') == 0:
                    code = 0
                else:
                    argv = stage.get('resume_argv') if recovery else stage['argv']
                    if argv is None:
                        code = 78
                        receipt = {'stage':stage['name'],'exit_code':code,'error':'no prepared recovery command; manual resolution required'}
                    else:
                        env = os.environ.copy(); env.update(spec.get('env',{}))
                        env['MMD_PAUSE_FILE'] = str(pause_file)
                        if gpu: env['MMD_GPU_LOCK_FD'] = str(gpu.fileno())
                        begun = time.time()
                        with (directory/(stage['name']+'.stdout.log')).open('ab') as stdout, (directory/(stage['name']+'.stderr.log')).open('ab') as stderr:
                            child = subprocess.Popen(argv,cwd=spec['cwd'],env=env,stdout=stdout,stderr=stderr,pass_fds=(gpu.fileno(),) if gpu else ())
                            with state(root) as q:
                                t = next(t for t in q['tasks'] if t['spec']['id'] == ident)
                                t.update(stage=i,pid=child.pid)
                            print(f'{ident} stage={stage["name"]} pid={child.pid}',flush=True)
                            code = child.wait()
                        receipt = {'stage':stage['name'],'argv':argv,'exit_code':code,'started':begun,'finished':time.time(),'logs':str(directory),'checkpoint':spec.get('checkpoint')}
                    # Preserve attempts, including historical failures.
                    write(directory/(stage['name']+f'.attempt-{time.time_ns()}.json'),receipt)
                    write(receipt_path,receipt)
                with state(root) as q:
                    t = next(t for t in q['tasks'] if t['spec']['id'] == ident)
                    t['pid'] = None; t['exit_code'] = code
                    if code:
                        t['status'] = 'interrupted' if code == 75 else 'failed'
                        t['failed_stage'] = stage['name']; q['paused'] = True
                    else:
                        t['stage'] = i+1; t['resume'] = False; t['restart_recoveries'] = 0
                if code: break
                recovery = False
            else:
                with state(root) as q:
                    t = next(t for t in q['tasks'] if t['spec']['id'] == ident)
                    t.update(status='done',finished=time.time(),exit_code=0)
                print(f'{ident} all required stages completed',flush=True)
        except Exception as exc:
            with state(root) as q:
                t = next(t for t in q['tasks'] if t['spec']['id'] == ident)
                t.update(status='failed',exit_code=1,error=repr(exc),pid=None)
                q['paused'] = True
            print(f'{ident} engineering failure: {exc!r}',flush=True)
        finally:
            if gpu: gpu.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(DEFAULT))
    p.add_argument('command',choices=['worker','status','add','cancel','pause','resume','retry','skip','pause-current'])
    p.add_argument('value',nargs='?'); a=p.parse_args();root=a.root
    if a.command == 'worker': return worker(root)
    if a.command == 'add':
        spec=json.loads(Path(a.value).read_text());validate(spec)
    with state(root) as q:
        if a.command == 'status': print(json.dumps(q,indent=2));return
        if a.command == 'add':
            if any(t['spec']['id']==spec['id'] or t['spec']['directory']==spec['directory'] for t in q['tasks']):
                raise ValueError('experiment ID and directory must be unique')
            q['tasks'].append({'spec':spec,'status':'queued','stage':0,'added':time.time()})
        elif a.command == 'pause': q['paused']=True
        elif a.command == 'resume': q['paused']=False
        else:
            if a.command == 'pause-current':
                t=next(t for t in q['tasks'] if t['status']=='running')
                Path(t['spec']['directory'],'pause.request').touch();q['paused']=True
            else:
                t=next(t for t in q['tasks'] if t['spec']['id']==a.value)
                if a.command == 'cancel':
                    if t['status']!='queued' or t['stage']!=0: raise ValueError('only unstarted queued tasks can be cancelled')
                    t['status']='cancelled'
                elif a.command in ('retry','skip'):
                    if t['status'] not in ('failed','interrupted'): raise ValueError('task must be failed/interrupted')
                    if a.command=='skip': t['status']='skipped'
                    else:
                        Path(t['spec']['directory'],'pause.request').unlink(missing_ok=True)
                        t['status']='queued'; t['resume']=True; t['restart_recoveries']=0
                    q['paused']=False
    print(a.command+' recorded atomically')

if __name__=='__main__': main()
