"""Dedicated stage in existing FIFO; no auto-retry or next-run enqueue."""
import json, os, sys, subprocess
from pathlib import Path
from time import monotonic, sleep, time
from hashlib import sha256
import smoke

D=Path(__file__).resolve().parent
R=smoke.R
ID='astra-codino-l-e7-one-update-20261218a'
UNIT='mmd-'+ID+'.service'
BID='astra-codetr-swinb-b10-gpu-double-restore-20261218a'
B=R/'runs/research/astra-codetr-swinb-b10-gpu-double-restore-20261218a-v2/complete.json'
PY=R/'.r45-envs/ltdetr/bin/python'
Q=R/'runs/ops/training-queue/state.json'
A_PRE='ed151c03aeade3a430445a80cd50d0549c8ef4d105c70186a0b9d98cb7ffb154'
TRUST={'formal.py':'b766617485894711982d6b8e7f04547dc57c15e6c6fefb8b2ae8a8077cd59eeb',
       'plan.json':smoke.OLD_PLAN,'asset-pins.json':'cc7e13ebd9168630d4f25e7af3e9e94968633e07a98265eab2fdaca434720fe4'}
def read(p):return json.loads(p.read_text())
def sha(p):return sha256(p.read_bytes()).hexdigest()
def cgstat(p):
    def counters(q): return dict(x.split()[:2] for x in q.read_text().splitlines())
    base=Path('/sys/fs/cgroup')/p.strip('/')
    return dict(cpu_usage_usec=int(counters(base/'cpu.stat')['usage_usec']),
                memory_peak_bytes=int((base/'memory.peak').read_text()),
                memory_swap_peak_bytes=int((base/'memory.swap.peak').read_text()))

def prequeue():
    q=read(Q)
    assert not q['paused']
    pred,=[r for r in q['tasks'] if r['spec']['id']==BID]
    assert pred['status']=='done'
    b=read(B)
    assert b['verified_gpu_release'] is True
    assert b.get('outcome')=='DOUBLE_GPU_RESTORE_VERIFIED_NO_FORMAL_TRAINING'
    assert all(b['phases'][x]['accounting']['invocation'] and not b['phases'][x]['gpu_after']['apps'] for x in ('first','second'))
    return q
def run(expected):
    rel=D/'release.json'; a=read(rel)
    assert sha(rel)==expected and a['dispatch_sha256']==sha(Path(__file__))
    assert a['scope']==smoke.SCOPE and a['id']==ID and a['B_id']==BID
    assert a['B_terminal_path']==str(B) and sha(B)==a['B_terminal_sha256']
    assert 30<a['gpu_s']<=300 and a['old_preflight_sha256']==A_PRE and a['source_code_sha256']==TRUST
    assert a['ram_bytes']==10*(1<<30) and a['swap_bytes']==1<<30
    assert a['cpu_s']==360 and a['wall_s']==360
    q=prequeue()
    me,=[r for r in q['tasks'] if r['spec']['id']==ID]
    assert me['status']=='running' and me['spec']['gpu'] is True and me['spec']['authorized'] is True
    sys.path.insert(0,str(smoke.OLD/'code'))
    import formal as F
    sys.path.insert(0,str(R/F.CACHE))
    import isolate_a as old
    fd=int(os.environ['MMD_GPU_LOCK_FD'])
    assert os.path.samefile(old.LOCK,f'/proc/self/fd/{fd}')
    env=dict(MMD_CODINO_DISPATCH_PID=str(os.getpid()),MMD_CODINO_DISPATCH_FD=str(fd),
             MMD_CODINO_DISPATCH_TICKS=old.startticks(os.getpid()),CUDA_VISIBLE_DEVICES='0',
             NO_ALBUMENTATIONS_UPDATE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
             OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
             PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1')
    os.environ.update(env);old.lease()
    start=float(me['started']); t0=monotonic(); remain=min(a['gpu_s']-(time()-start),a['wall_s'])
    if remain<120:raise TimeoutError('approved GPU time already used before startup')
    pre=old.gpu_snapshot(); assert not pre['compute_apps']
    m=old.shared.snapshot()
    assert m['sidecar_memory_tail']==0 and m['sidecar_swap_tail']==0
    def trace(o):
        with (D/'host-admission.jsonl').open('a') as f: f.write(json.dumps(o)+'\n')
    with old.shared.one_recovery_lease():
        # Same machinery as formal; require the budget consistent with observed 7.825 GiB peak.
        pol=old.shared.await_low_pressure(check=old.lease,receipt=trace,timeout=14,
                 memory_limit=10<<30,swap_limit=1<<30,requested_swap=1<<30,minimum_memory=8<<30)
        secs=int(remain-(monotonic()-t0)-9); assert secs>90
        pol['memory_high']=old.bounded_high(pol['memory_high'],pol['memory_max'])
        props=['RuntimeMaxSec='+str(secs),'CPUQuota=100%','CPUAccounting=yes',
               'Nice=19','IOWeight=25','IOSchedulingClass=idle','TasksMax=64',
               'OOMPolicy=kill','TimeoutStopSec=4','KillMode=control-group','UMask=0077',
               *old.shared.property_args(pol)]
        cmd=['systemd-run','--user','--wait','--pipe','--unit='+UNIT,
             '--service-type=exec','--working-directory='+str(R)]
        for x in props:cmd+=['-p',x]
        for k,v in env.items():cmd+=['--setenv='+k+'='+v]
        cmd+=[str(PY),'-Bu',str(D/'smoke.py'),str(rel),str(D/'probe'),str(t0+remain-12)]
        cpu_usage=0; mem_peak=0;swap_peak=0;cgroups=set();info=None;error=None
        guard=old.RuntimeMemory(trace)
        with (D/'service.log').open('x') as f:
            p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT)
            try:
                while p.poll() is None:
                    st=old.unitstat(UNIT)
                    if g:=st.get('ControlGroup'):
                        cgroups.add(g)
                        try:
                            cs=cgstat(g)
                            cpu_usage=max(cpu_usage,cs['cpu_usage_usec'])
                            mem_peak=max(mem_peak,cs['memory_peak_bytes'])
                            swap_peak=max(swap_peak,cs['memory_swap_peak_bytes'])
                        except FileNotFoundError: pass
                    guard.check()
                    if monotonic()>t0+remain-7 or cpu_usage>360e6:
                        raise TimeoutError('smoke remaining budget')
                    sleep(.5)
            except Exception as e:
                error=repr(e)
                old.call('systemctl','--user','stop','--no-block',UNIT,ok=False)
            finally:
                if p.poll() is None:
                    try:p.wait(timeout=3)
                    except subprocess.TimeoutExpired:p.kill();p.wait(timeout=2)
                end=min(t0+remain,monotonic()+7)
                while monotonic()<end:
                    st=old.unitstat(UNIT)
                    if old.drained(st,cgroups):
                        now=old.gpu_snapshot()
                        if old.healthy_again(pre,now):info=now;break
                    sleep(.25)
                if not old.drained(st,cgroups):
                    old.call('systemctl','--user','kill','--kill-whom=all','--signal=SIGKILL',UNIT,ok=False)
                    old.retain_until_empty(lambda:old.unitstat(UNIT),cgroups)
        success=D/'probe/exactly-one-update.json'
        ok=info is not None and error is None and p.returncode==0 and success.exists() and read(success)['update']==4201
        smoke.write(D/'complete.json',dict(outcome='E7_SINGLE_UPDATE_VERIFIED_NO_FORMAL_TRAINING' if ok else 'ENGINEERING_STOP',
            verified_gpu_release=info is not None,action='lone same-optimizer E7 update',child_return=p.returncode,operator_error=error,
            governor=pol,active_state=st,boundary_checkpoint_sha256=smoke.S,peak_rss_cgroup_bytes=mem_peak,
            swap_peak_cgroup_bytes=swap_peak,observed_cpu_s=cpu_usage/1e6,actual_lock_wall_s=time()-start,gpu_after=info,
            smoke_receipt_sha256=sha(success) if success.exists() else None,
            allowed_to_start_L_formal=False))
        return 0 if ok else 77
if __name__=='__main__':
    try:sys.exit(run(sys.argv[1]))
    except Exception as e:
        if not (D/'complete.json').exists():smoke.write(D/'complete.json',dict(outcome='ENGINEERING_STOP',
               error=repr(e),no_gpu_release_claim=True,allowed_to_start_L_formal=False))
        raise
