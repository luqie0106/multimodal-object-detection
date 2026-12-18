"""Single original persistent FIFO entry; authorization scoped to 600s admission."""
import json,sys,os,subprocess,signal,time
from pathlib import Path
from fit import ROOT,HERE,REF,sha,save
from release import RUN,gpu_authorization
PY=ROOT/'.r45-envs/ltdetr/bin/python'
OUT=RUN/'result'
UNIT='mmd-'+RUN.name
def spec(yes):
    token=gpu_authorization() if yes else "HOLD"
    return dict(id=RUN.name,authorized=yes,authorization=token,cwd=str(HERE),gpu=True,
       directory=str(RUN/'fifo'),terminal_receipt='result/complete.json',
       stages=[dict(name='admission',argv=[str(PY),'-Bu',str(HERE/'isolate.py'),token])])
def superv():
    from isolate import lease
    lease()
    assert os.environ['MMD_CODINO_DISTINCT_GPU_APPROVAL']==gpu_authorization()
    budget=json.loads((HERE/'prep-budget.json').read_text())
    cg=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split('::')[-1].lstrip('/')
    assert cg.name.startswith(UNIT)
    admission=json.loads((HERE/'cpu-admission.json').read_text())
    assert admission['status']=='PASS' and admission['cuda_initialized'] is False
    # Verify the actual staged code, not a conventional external wheel.
    for n in ('fit.py','launch.py','probe.py','ops_bridge.py','isolate.py','freeze.py','release.py','feed.py',
              'test_frozen_cpu.py','frozen-cpu.json','prep-budget.json','shared-policy.json','host-policy-regression.json','test_host_policy.py','mmdetection/mmdet/models/dense_heads/rpn_head.py',
              'rpn-regression.log','focal-cpu.log','focal-cpu.time','test_focal_cpu.py'):
        s=next(x.split()[0] for x in (HERE/'SHA256SUMS').read_text().splitlines() if x.split()[-1]==n)
        assert sha(HERE/n)==s
    f=json.loads((HERE/'focal-cpu.log').read_text())
    assert f['actual_mmdet_wrapper'] and f['cuda_initialized'] is False
    fc=json.loads((HERE/'frozen-cpu.json').read_text())
    assert fc['status']=='PASS_CPU_ONLY' and not fc['cuda_initialized'] and fc['cpu_fixture_updates']==1
    assert fc['official']['weights_sha256']==admission['weights_sha256']
    a=time.monotonic()
    OUT.mkdir(exist_ok=False,parents=True)
    outer=Path('/proc/'+os.environ['MMD_CODINO_DISPATCH_PID']+'/cgroup').read_text().strip().split('::')[-1]
    inner='/'+str(cg.relative_to('/sys/fs/cgroup'))
    assert outer!=inner and cg.name.startswith(UNIT)
    save(OUT/'worker-cgroup.json',dict(cgroup=inner,dispatcher_cgroup=outer,
        memory_high=(cg/'memory.high').read_text().strip(),memory_max=(cg/'memory.max').read_text().strip(),
        memory_swap_max=(cg/'memory.swap.max').read_text().strip(),
        memory_oom_group=(cg/'memory.oom.group').read_text().strip()))
    r=dict(outcome='ENGINEERING_STOP',approval=gpu_authorization(),test1000_read=False,h600_read=False,exit_code=1)
    def cost():
        x=dict(s.split() for s in (cg/'cpu.stat').read_text().splitlines())
        return dict(cpu_s=int(x['usage_usec'])/1e6,wall_s=time.monotonic()-a,
           mem_peak=int((cg/'memory.peak').read_text()),
           disk_bytes=sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file()))
    try:
        gt=float(os.environ['MMD_CODINO_GPU_T0'])
        p=subprocess.Popen([str(PY),'-Bu',str(HERE/'probe.py'),str(OUT)],
                           env=os.environ.copy())
        try:
            while p.poll() is None:
                m=cost()
                if time.monotonic()-gt>=472 or m['cpu_s']>=budget['remaining_cumulative_cpu_s'] or m['disk_bytes']>=budget['remaining_disk_bytes']:
                    raise RuntimeError(('cumulative hard guard',m))
                time.sleep(.25)
            if p.returncode:raise RuntimeError('probe process exit '+str(p.returncode))
        finally:
            if p.poll() is None:
                p.terminate()
                try:p.wait(timeout=3)
                except subprocess.TimeoutExpired:p.kill();p.wait()
        result=json.loads((OUT/'probe.json').read_text())
        assert result['outcome']=='ADMITTED_NOT_LONG_TRAIN' and result['updates']==2 and result['immutable_backbone']
        r.update(**result,exit_code=0)
    except Exception as e:
        r['error']=repr(e)
        raise
    finally:
        r.update(cost());save(OUT/'service-result.json',r)
if __name__=='__main__':
    q=sys.argv[1:]
    if q==['--draft']:print(json.dumps(spec(False),indent=2))
    elif len(q)==2 and q[0]=='--release-spec' and q[1]==gpu_authorization():print(json.dumps(spec(True),indent=2))
    elif q==['--supervise',REF] and __debug__:superv()
    else:raise SystemExit('Expected release for 10-minute admission only')
