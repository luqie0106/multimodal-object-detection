"""One durable authorized IRX invocation; gate RF handoff before opening predictions."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess as S
import time
from sealed import ROOT,RUN,SOURCE,ANCHOR,atomic,sha

UNIT="mmd-irx-realpair-hs-20261216a.service"
A_UNIT="mmd-rf2-a-to-f-20261216a.service"
A=ROOT/"runs/research/rf2-a-to-f-20261216a"
LOCK=ROOT/"runs/ops/mmd-next-stage-20261209.gpu.lock"
CPU=ROOT/"runs/ops/r45-production-20261207/prodenv/bin/python"
SAM=ROOT/".sam-envs/g1-411f0f1/venv/bin/python"
BUDGET_CPU=1440
BUDGET_GPU=600
BUDGET_WALL=1920
BUDGET_DISK=int(1.5*2**30)
t0=time.monotonic()
cg=Path('/sys/fs/cgroup')/Path(next(x[3:] for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::')).lstrip('/'))
gpu=0.0
stages={}
child=None

def need(ok,why):
    if not ok:raise RuntimeError(why)

def stop(sig,_):
    raise InterruptedError(sig)

signal.signal(signal.SIGTERM,stop)
signal.signal(signal.SIGINT,stop)

def rec(path):return json.loads(path.read_text())
def cores():return int((cg/"cpu.stat").read_text().split()[1])/1e6
def disk():return sum(f.stat().st_size for f in RUN.rglob("*") if f.is_file() and not f.is_symlink())
def resources():
    return dict(cpu_core_seconds=cores(),gpu_lock_seconds=gpu,service_wall_seconds=time.monotonic()-t0,
                memory_peak_bytes=int((cg/"memory.peak").read_text()),disk_bytes=disk(),stages=stages)

def stage(name,exe,file,*args,fd=None,deadline=None):
    global child
    logs=RUN/f"{name}.log"
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="0" if fd is not None else "",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
             OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",NUMBA_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1",
             HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1")
    if fd is not None:env["MMD_GPU_LOCK_FD"]=str(fd)
    tick=time.monotonic()
    argv=[exe,"-Bu",SOURCE/file,*args]
    with logs.open("xb") as out:
        child=S.Popen(argv,stdout=out,stderr=S.STDOUT,env=env,start_new_session=True,pass_fds=() if fd is None else (fd,))
        try:
            while child.poll() is None:
                need(cores()<BUDGET_CPU-8,"CPU budget")
                need(disk()<BUDGET_DISK,"Disk budget")
                need(time.monotonic()-t0<BUDGET_WALL-8,"Wall budget")
                if deadline is not None:need(time.monotonic()<deadline-7,"GPU lock budget")
                time.sleep(1)
        finally:
            if child.poll() is None:
                os.killpg(child.pid,signal.SIGTERM)
                try:child.wait(4)
                except S.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
        code=child.returncode
        child=None
    stages[name]=dict(exit_code=code,wall_seconds=time.monotonic()-tick)
    print(name,stages[name],flush=True)
    need(code==0,f"{name} exit {code}")

def handoff():
    assert __debug__
    need(cg.name==UNIT and (cg/"memory.max").read_text().strip()==str(8*2**30) and
         (cg/"memory.swap.max").read_text().strip()=="0","Wrong persistent service/cgroup")
    need(S.check_output(["loginctl","show-user",str(os.getuid()),"-p","Linger","--value"],text=True).strip()=="yes",
         "Linger not enabled")
    owner=rec(SOURCE/"handoff.json")
    need(owner["run"]==RUN.name and owner["recipe"]=="IRX Real-Real x2; single HS",
         "Missing deployment authorization")
    need(owner["rules_checked"] is True and owner["A_result_sha256"]==sha(A/"result.json") and
         owner["A_log_sha256"]==sha(A/"run.jsonl"),"A sealed handoff mismatch")
    lines=[json.loads(x) for x in (A/"run.jsonl").read_text().splitlines()]
    need(lines[-1]["event"]=="terminal" and
         any(x["event"]=="A_complete" for x in lines) and
         any(x["event"]=="stage_exit" and x["name"]=="B-score" and x["exit_code"]==0 for x in lines) and
         not any(x.get("phase")=="F" or x.get("stage")=="F" for x in lines),"A not verifiably complete")
    state=S.check_output(["systemctl","--user","show",A_UNIT,"-p","ActiveState","--value"],text=True).strip()
    need(state in ("inactive","failed"),f"A unit not terminal: {state}")
    need(not (A/"F/complete.json").exists(),"Unexpected F execution")
    return owner

def main():
    global gpu
    owner=handoff()
    need(shutil.disk_usage(RUN).free >= BUDGET_DISK+512*2**20,"No production disk margin")
    mem=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024
    need(mem>=8*2**30,"Insufficient host memory margin")
    (RUN/"started").touch(exist_ok=False)
    print("IRX gate passed, A terminal result recorded; beginning replay.",flush=True)
    stage("anchor",SAM,"geometry.py","anchor")
    stage("fusion",CPU,"fusion.py")
    with LOCK.open("r+") as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        tg=time.monotonic()
        try:
            need("RTX 5050" in S.check_output(["nvidia-smi","--id=0","--query-gpu=name","--format=csv,noheader"],text=True,timeout=5),
                 "Wrong device")
            need(not S.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],text=True,timeout=5).strip(),
                 "GPU in use")
            stage("sam",SAM,"geometry.py","sam",fd=lk.fileno(),deadline=tg+BUDGET_GPU)
        finally:
            fcntl.flock(lk,fcntl.LOCK_UN)
            gpu=time.monotonic()-tg
    need(gpu<=BUDGET_GPU,"GPU lock overrun")
    stage("emit",SAM,"geometry.py","emit")
    package=rec(RUN/"package.json")
    assert package["images"]==1000 and package["crc_pass"] and package["max_rows"]<=100
    assert sha(Path(package["zip_path"]))==package["zip_sha256"]
    r=resources()
    need(r["cpu_core_seconds"]<=BUDGET_CPU and r["service_wall_seconds"]<=BUDGET_WALL and r["disk_bytes"]<=BUDGET_DISK,
         "Terminal resource limit")
    atomic(RUN/"complete.json",dict(**package,status="complete",anchor_sha256=ANCHOR,anchor_exact=True,
                resources=r,gpu_lock_released=True,source_sha256=sha(SOURCE/"SHA256SUMS"),A_handoff=owner,
                sam=rec(RUN/"sam.json"),fusion=rec(RUN/"fusion.json"),no_test_training=True))
    print("IRX complete",package["zip_sha256"],r,flush=True)

if __name__=="__main__":
    try:
        need(not (RUN/"complete.json").exists() and not (RUN/"failure.json").exists(),"Already invoked")
        S.run(["sha256sum","-c","--quiet","SHA256SUMS"],cwd=SOURCE,check=True)
        main()
    except BaseException as exc:
        if not (RUN/"complete.json").exists() and not (RUN/"failure.json").exists():
            atomic(RUN/"failure.json",dict(status="failed",exit_code=1,error=repr(exc),resources=resources()))
        raise
