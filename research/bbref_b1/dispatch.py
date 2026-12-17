"""One-shot B1 service launched by the existing FIFO, no standalone scheduling."""
import fcntl, importlib.util, json, os, signal, subprocess, sys, time
from pathlib import Path
ROOT=Path.cwd()
JOB=Path(__file__).resolve().parent
ID="bbref-b1-20261217a"
QUEUE=ROOT/"runs/ops/training-queue"
ORIG=ROOT/"runs/research/ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py"
LOCK=ROOT/"runs/ops/mmd-next-stage-20261209.gpu.lock"
UNIT="mmd-"+ID
GPU=ROOT/".r45-envs/ltdetr/bin/python"
CPU=ROOT/"runs/ops/r45-production-20261207/prodenv/bin/python"
ME=Path(__file__).resolve()
def enqueue():
    s=importlib.util.spec_from_file_location("original_fifo",ORIG)
    q=importlib.util.module_from_spec(s); s.loader.exec_module(q)
    assert q.DEFAULT==str(QUEUE)
    argv=["/usr/bin/python3","-Bu",str(ME),"dispatch"]
    x=dict(id=ID,directory=str(JOB/"fifo"),cwd=str(ROOT),gpu=False,authorized=True,
           stages=[dict(name="B1_fullscreen",argv=argv,resume_argv=argv)],
           env=dict(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1"))
    q.validate(x)
    with q.state(QUEUE) as st:
        assert not st["paused"] and all(t["spec"]["id"]!=ID for t in st["tasks"])
        assert any(t["spec"]["id"]=="irx-real-k-pair-20261217a" for t in st["tasks"])
        st["tasks"].append(dict(spec=x,status="queued",stage=0,added=time.time()))
    print("APPENDED",ID,flush=True)

def dispatch():
    v=json.loads((QUEUE/"state.json").read_text())
    assert sum(t["spec"]["id"]==ID and t["status"]=="running" for t in v["tasks"])==1
    with (JOB/"invoked").open("x") as f: f.write(time.strftime("%FT%T%z")+"\n")
    log=str(JOB/"service.log")
    props=["Type=exec","RuntimeMaxSec=2698s","TimeoutStopSec=2s","MemoryMax=8G","MemorySwapMax=0",
           "CPUAccounting=yes","MemoryAccounting=yes","CPUQuota=400%","TasksMax=32","Nice=19",
           "IOSchedulingClass=idle","UMask=0077","KillMode=control-group","Restart=no",
           "LimitFSIZE=512M","StandardOutput=append:"+log,"StandardError=append:"+log]
    cores=",".join(map(str,sorted(os.sched_getaffinity(0))[:4]))
    p=subprocess.run(["systemd-run","--user","--wait","--unit="+UNIT,"--working-directory="+str(ROOT),
                      *["--property="+x for x in props],"--property=CPUAffinity="+cores,
                      "/usr/bin/python3","-Bu",str(ME),"service"])
    return p.returncode

def service():
    begin=time.monotonic()
    cg=Path("/sys/fs/cgroup")/next(x[3:].lstrip("/") for x in Path("/proc/self/cgroup").read_text().splitlines() if x.startswith("0::"))
    cpu=lambda:int(dict(x.split() for x in (cg/"cpu.stat").read_text().splitlines())["usage_usec"])/1e6
    disk=lambda:sum(max(p.stat().st_size,p.stat().st_blocks*512) for p in JOB.rglob("*") if p.is_file())/1024**3
    note=dict(outcome="ENGINEERING_STOP",exit_code=1,gpu_lock_s=0.)
    startcpu=cpu()
    def run(bin,fn,deadline,gpu):
        e=os.environ.copy()
        e.update(CUDA_VISIBLE_DEVICES="0" if gpu else "",PYTHONDONTWRITEBYTECODE="1",HF_HUB_OFFLINE="1",
                 TRANSFORMERS_OFFLINE="1",NUMBA_CACHE_DIR=str(JOB/"numba"),PYTHONPATH=str(JOB/"timm.whl") if gpu else "")
        for name in ("OMP","OPENBLAS","MKL","NUMEXPR","NUMBA"): e[name+"_NUM_THREADS"]="2" if gpu else "1"
        argv=[str(bin),"-Bu",str(JOB/fn)]
        if not gpu: argv=["taskset","-c",str(min(os.sched_getaffinity(0))),*argv]
        p=subprocess.Popen(argv,env=e,start_new_session=True)
        try:
            while p.poll() is None:
                if time.monotonic()>=deadline-2 or cpu()-startcpu>=4498 or disk()>=.99:
                    raise RuntimeError("hard resource stop: "+fn)
                time.sleep(.25)
            if p.returncode: raise RuntimeError(f"{fn} exit={p.returncode}")
        finally:
            if p.poll() is None:
                try: os.killpg(p.pid,signal.SIGKILL)
                except ProcessLookupError: pass
                p.wait(timeout=1)
    try:
        with LOCK.open("a") as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            t=time.monotonic()
            try: run(GPU,"b1_gpu.py",t+1800,True)
            finally: note["gpu_lock_s"]=time.monotonic()-t
        run(CPU,"b1_score.py",begin+2696,False)
        result=json.loads((JOB/"result.json").read_text())
        note.update(outcome="PASS_DEV" if result["passed"] else "SCIENTIFIC_STOP",exit_code=0)
    except BaseException as ex:
        note.update(error=repr(ex))
    finally:
        note.update(wall_s=time.monotonic()-begin,cpu_core_s=cpu()-startcpu,disk_gib=disk(),
                    memory_peak=int((cg/"memory.peak").read_text()),memory_swap_max=(cg/"memory.swap.max").read_text().strip())
        (JOB/"receipt.json").write_text(json.dumps(note,indent=2)+"\n")
        print(note,flush=True)
    return note["exit_code"]

if __name__=="__main__":
    if sys.argv[1:] not in (["enqueue"],["dispatch"],["service"]): raise SystemExit("expected explicit mode")
    raise SystemExit({"enqueue":enqueue,"dispatch":dispatch,"service":service}[sys.argv[1]]())

