"""Low-priority bounded CPU evaluations of sealed milestones (not a GPU gate)."""
import importlib.util,json,os,sys,subprocess,time
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'base'))
from score import read,write,stats_cgroup,cpu_cgroup
RUN=D.parent
ROOT=Path('/home/luqie/projects/mmd')
GUARD=ROOT/'runs/ops/cpu-sidecar-guard-20261217a/control.py'
PY=ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python'
UNIT='mmd-astra-codino-l-e24-continue-20261218a-score.service'
def body(cap):
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    due=time.monotonic()+cap
    gpu=RUN/'complete.json'
    while not gpu.exists() and time.monotonic()+10<due:time.sleep(.25)
    assert read(gpu)['verified_gpu_release']
    # Existing registry watches the actual named scorer cgroup and its
    # reserved resources; no queue pause or custom memory-guard replacement.
    if os.environ.get('INVOCATION_ID') and not os.environ.get('MMD_L_SCORE_WORKER'):
        prop=subprocess.run(['/usr/bin/python3','-Bu',str(GUARD),'reserve',UNIT,'2','6','5120','0'],capture_output=True,text=True,timeout=4)
        if prop.returncode:
            write(RUN/'score-deferred.json',dict(reason=prop.stderr[-900:],
                 no_export_repeat=True,scoring_not_training_prerequisite=True))
            return 0
        args=['systemd-run','--user','--wait','--pipe','--unit='+UNIT.removesuffix('.service'),'--service-type=exec',
              '-p','RuntimeMaxSec='+str(int(due-time.monotonic()-3)),'-p','CPUQuota=100%','-p','MemoryMax=5G',
              '-p','MemorySwapMax=0','-p','Nice=19','-p','IOWeight=10','-p','IOSchedulingClass=idle','-p','KillMode=control-group',
              '-p','OOMPolicy=kill','-p','UMask=0077','-p','CPUAffinity=6',
              '--setenv=MMD_L_SCORE_WORKER=1','--setenv=CUDA_VISIBLE_DEVICES=','--setenv=OMP_NUM_THREADS=1',
              '--setenv=OPENBLAS_NUM_THREADS=1','--setenv=MKL_NUM_THREADS=1','--setenv=NUMEXPR_NUM_THREADS=1',
              str(PY),'-Bu',str(__file__),str(int(due-time.monotonic()-5))]
        policy=ROOT/'runs/ops/recovery-memory-v1-20261218a/admission.py'
        from formal import digest
        assert digest(policy)=='8eb2ff11951dd32dc4b09abfd09b5bae6a08848889b02f65f8711ec4a9d34042'
        mod=importlib.util.spec_from_file_location('swinl_score_original_policy',policy)
        gp=importlib.util.module_from_spec(mod);mod.loader.exec_module(gp)
        def trace(x):
            with (RUN/'score-pressure.jsonl').open('a') as f:f.write(json.dumps(x)+'\n')
        guard=gp.RuntimeGuard(trace); io_bad=0; last=0
        proc=subprocess.Popen(args)
        try:
            while proc.poll() is None:
                guard.check()
                t=time.monotonic()
                if t-last>=5:
                    last=t
                    line=next(x for x in Path('/proc/pressure/io').read_text().splitlines() if x.startswith('full '))
                    iop=float(line.split()[1].split('=')[1])
                    io_bad=io_bad+1 if iop>=1 else 0
                    if io_bad>=4:raise gp.HostPressure('sustained original sidecar IO pressure')
                if t>=due-3:raise TimeoutError('absolute detached score deadline')
                time.sleep(.7)
            return proc.returncode
        except Exception as e:
            subprocess.run(['systemctl','--user','stop','--no-block',UNIT],check=False,timeout=3)
            write(RUN/'score-deferred.json',dict(reason=repr(e),no_export_repeat=True))
            return 0
    assert os.sched_getaffinity(0)=={6} and os.environ['MMD_L_SCORE_WORKER']=='1'
    res={}
    # Numerical pool code requires its exact historical package versions;
    # native score uses the same evaluator. Do not fabricate pool results if
    # canonical environment unavailable; native artifact remains valid.
    for e in (10,20,24):
        b=RUN/f'epoch-{e:02d}'
        if not (b/'gpu-complete.json').exists():continue
        t=int(min(18*60,due-time.monotonic()-4))
        if t<=10:break
        try:
            p=subprocess.run([sys.executable,'-Bu',str(D/'base/score.py'),str(b),'--milestone',str(e)],
                  capture_output=True,text=True,timeout=t)
            res[str(e)]=dict(exit=p.returncode,stdout=p.stdout[-300:],stderr=p.stderr[-1200:])
            if (b/'complete.json').is_file():res[str(e)]['status']=read(b/'complete.json')['status']
        except subprocess.TimeoutExpired:
            res[str(e)]=dict(status='CPU_SCORE_TIME_CAPPED_SAVED_CANDIDATES_UNCHANGED')
    write(RUN/'score-tail-result.json',dict(milestones=res,resources=stats_cgroup(cpu_cgroup()),
           no_GPU=True,no_Test1000=True,atoms_unmodified=True))
    return 0

if __name__=='__main__':raise SystemExit(body(int(sys.argv[1])))
