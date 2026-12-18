"""Single original persistent FIFO entry; authorization scoped to 600s admission."""
import json,sys,os,subprocess,signal,time
from pathlib import Path
from fit import ROOT,HERE,REF,sha,save
from release_a import RUN,gpu_authorization
PY=ROOT/'.r45-envs/ltdetr/bin/python'
OUT=RUN/'result'
UNIT='mmd-'+RUN.name
def spec(yes):
    token=gpu_authorization() if yes else "HOLD"
    return dict(id=RUN.name,authorized=yes,authorization=token,cwd=str(HERE),gpu=True,
       directory=str(RUN/'fifo'),terminal_receipt='result/complete.json',
       stages=[dict(name='admission',argv=[str(PY),'-Bu',str(HERE/'isolate_a.py'),token])])
def superv():
    from isolate_a import lease
    lease()
    assert os.environ['MMD_CODINO_DISTINCT_GPU_APPROVAL']==gpu_authorization()
    cg=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split('::')[-1].lstrip('/')
    assert cg.name.startswith(UNIT)
    subprocess.run(['sha256sum','--quiet','-c','ROUTE-A-RUN-SHA256SUMS'],cwd=HERE,check=True)
    subprocess.run(['sha256sum','--quiet','-c','STAGED-SHA256SUMS'],cwd=HERE,check=True)
    assert sha(HERE/'STAGED-SHA256SUMS')=='b96fbc477b770021ed718e4fbac912ba7c8a6608a6cfe4ee4d610c2a76e70ee3'
    old=HERE.parent/'v4-frozen/frozen-cpu.json'
    assert sha(old)=='c4870676fb09b154f0f1793e59aafd5251d1395130c91dbe251803e5cde9794c'
    cpu=json.loads((HERE/'operator-cpu.json').read_text())
    tcpu=json.loads((HERE/'transformer-cpu.json').read_text())
    assert cpu['tests']==7 and not cpu['cuda_initialized'] and tcpu['cpu_real_encoder_decoder_aux'] and not tcpu['cuda_initialized']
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
        p=subprocess.Popen([str(PY),'-Bu',str(HERE/'actual_a.py'),str(OUT)],
                           env=os.environ.copy())
        try:
            while p.poll() is None:
                m=cost()
                if time.monotonic()-gt>=336 or m['cpu_s']>=480. or m['disk_bytes']>=64*(1<<20):
                    raise RuntimeError(('cumulative hard guard',m))
                time.sleep(.25)
            if p.returncode:raise RuntimeError('probe process exit '+str(p.returncode))
        finally:
            if p.poll() is None:
                p.terminate()
                try:p.wait(timeout=3)
                except subprocess.TimeoutExpired:p.kill();p.wait()
        result=json.loads((OUT/'probe.json').read_text())
        parity=json.loads((OUT/'parity-verified.json').read_text())
        assert parity['outcome']=='PASS_TRUE_CUDA_PARITY' and parity['case_count']==4 and parity['capability']==[12,0]
        assert result['outcome'] in ('ADMITTED_NOT_LONG_TRAIN','A_BENCHMARK_INCOMPLETE') and result['immutable_backbone']
        assert len(result['warmup_update_seconds'])==2 and 0<=len(result['measured_update_seconds'])<=4
        result['parity_sha256']=sha(OUT/'parity-verified.json')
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
