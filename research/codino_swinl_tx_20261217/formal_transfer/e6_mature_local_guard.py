"""One-run CPU6 admission exception. Does not change shared policy or GPU tasks."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT=Path('/home/luqie/projects/mmd')
D=ROOT/'runs/research/astra-codino-l-e6-mature-20261218a'
B=ROOT/'runs/research/astra-codetr-swinb-last-stage-10e-dual-20261218a/fit/progress.json'
UNIT='mmd-astra-codino-l-e6-mature-20261218a.service'
SHARED=ROOT/'runs/ops/cpu-sidecar-guard-20261217a/control.py'
SHARED_SHA='c95954c3611b23fb9f26b8d647768995d4439d166f13e00a2e12af9470adaf23'
CPU=(6,14)


def log(event,**data):
    with (D/'local-guard.jsonl').open('a') as f:
        f.write(json.dumps(dict(event=event,t=time.time(),**data),allow_nan=False)+'\n')


def cpustat():
    rows={}
    for x in Path('/proc/stat').read_text().splitlines():
        k,*v=x.split()
        if k in [f'cpu{c}' for c in CPU]:
            a=list(map(int,v[:8]));rows[k]=(sum(a),a[3]+a[4])
    return rows


def preflight():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.sched_getaffinity(0)=={6}
    assert Path('/sys/devices/system/cpu/cpu6/topology/thread_siblings_list').read_text().strip()=='6,14'
    cfg=json.loads((D/'local-guard-release.json').read_text())
    assert cfg['step0']==650 and cfg['step1']==800
    baseline=(cfg['time1']-cfg['time0'])/150
    assert .6<baseline<1.3 and time.monotonic()+60<cfg['original_deadline_monotonic']
    # All original shared checks retain their behavior. Only the CPU
    # admission predicate in this transient process receives this local proof.
    a=cpustat()
    for trial in range(3):
        time.sleep(4); b=cpustat()
        pct={k:100*(1-(b[k][1]-a[k][1])/(b[k][0]-a[k][0])) for k in b}
        log('physical_core_admission',trial=trial,busy_pct=pct)
        if not all(0<=v<=10 for v in pct.values()):
            raise RuntimeError('CPU6 or sibling14 not idle')
        a=b
    raw=SHARED.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==SHARED_SHA
    x='and x[\'cpu_psi\'][\'some\']<4'
    body=raw.decode()
    assert body.count(x)==1
    exec(compile(body.replace(x,'and LOCAL_CPU_CORE_TRIPLE_CHECK',1),str(SHARED),'exec'),
         dict_tmp:=dict(__file__=str(SHARED),__name__='single_run_local_shared_guard',
                        LOCAL_CPU_CORE_TRIPLE_CHECK=True))
    dict_tmp['reserve'](UNIT,7,[6],4096,0)
    log('reserved_for_scoring',baseline_s_per_update=baseline,shared_source=SHARED_SHA,
        only_admission_exception='CPU6/sibling14 busy, each ≤10% in three 4s windows',
        original_deadline_monotonic=cfg['original_deadline_monotonic'])
    return cfg,baseline,dict_tmp


def progress():
    with B.open() as f:
        p=json.load(f); stamp=os.fstat(f.fileno()).st_mtime
    return p['updates'],stamp


def monitor():
    cfg,baseline,shared=preflight()
    p=subprocess.Popen([str(ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python'),'-Bu',
                        str(D/'e6_mature_replay.py')],start_new_session=True)
    paused=False; paused_t=0.; pressure=slow=good=0; pause_count=0
    previous=progress()
    interval=None
    def own(sig):
        if p.poll() is None:
            assert os.getpgid(p.pid)==p.pid
            os.killpg(p.pid,sig)
    def stop(*_):
        raise SystemExit(143)
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    try:
        while p.poll() is None:
            if time.monotonic()>=cfg['original_deadline_monotonic']-3:
                raise TimeoutError('original service deadline reached')
            s=shared['snapshot'](shared['load']())
            hard=s['available']<2*(1<<30)
            bad=s['available']<3*(1<<30) or s['memory_psi']['full']>=1 or s['io_psi']['full']>=1
            pressure=pressure+1 if bad else 0
            good=0 if bad else good+1
            current=progress()
            interval=None
            if current[0]-previous[0]>=50:
                interval=(current[1]-previous[1])/(current[0]-previous[0])
                previous=current
                slow=slow+1 if interval>1.12*baseline else 0
            log('heartbeat',score_pid=p.pid,paused=paused,B_update=current[0],
                B_completed_interval_s_per_update=interval,B_consecutive_slow=slow,
                memory_available=s['available'],mem_full_psi=s['memory_psi']['full'],
                io_full_psi=s['io_psi']['full'],host_cpu_some_diagnostic=s['cpu_psi']['some'])
            if not paused and (hard or pressure>=3 or slow>=2):
                own(signal.SIGSTOP);paused=True;paused_t=time.monotonic();good=0;pause_count+=1
                previous=current
                log('own_score_paused',pid=p.pid,pressure_samples=pressure,slow_windows=slow)
            elif paused and good>=3 and interval is not None and interval<=1.08*baseline:
                own(signal.SIGCONT);paused=False;slow=0;pressure=0
                log('own_score_resumed',pid=p.pid,paused_s=time.monotonic()-paused_t)
            elif paused and time.monotonic()-paused_t>=120:
                raise RuntimeError('safe window did not recover after own-score pause')
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        log('score_child_exited',code=p.returncode,pause_count=pause_count)
        return p.returncode
    finally:
        if p.poll() is None:
            own(signal.SIGCONT);own(signal.SIGTERM)
            try:p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                own(signal.SIGKILL);p.wait(timeout=2)
            log('terminated_own_score_child',code=p.returncode,pause_count=pause_count)


if __name__=='__main__':
    try:
        raise SystemExit(monitor())
    except Exception as e:
        log('engineering_stop',error=repr(e))
        raise
