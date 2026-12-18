"""Stage T lifecycle, reusing the legacy native queue and one user systemd service."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess as sp
import sys
import time

ID="v2-train1400-stage-t-dref-20261219a"
UNIT="mmd-"+ID+".service"
APPROVAL="Sentinel_8fd990d18804819188a45ae5178682cd"
PROTOCOL="4b9661832a3a7ab127f1ee8f36c18a6ec0616a2d"
RECOVERY="Sentinel_382906d35a9481919d21da1f91a08d52"
MATURE_R_APPROVAL="Sentinel_facc2030a4008191a922bed087afcb0c"
GPU_TOTAL_S=3780  # explicit latest owner global hard cap, not sum of enlarged phase caps
LIM=dict(gpu_s=2700,cpu_core_s=3900,wall_s=4500,ram=7<<30,reserved=5<<30,swap=0,disk=int(.9*(1<<30)))
ROOT=Path.cwd().resolve()
QUEUE=ROOT/"runs/ops/training-queue"
LOCK=ROOT/"runs/ops/mmd-next-stage-20261209.gpu.lock"
SIDE_LOCK=ROOT/"runs/ops/cpu-sidecar-guard-20261217a/replay-heavy.lock"
NET=ROOT/".r45-envs/ltdetr/bin/python"
REPLAY=ROOT/"runs/ops/r45-production-20261207/prodenv/bin/python"
SRC=Path(__file__).resolve().parent


def _read(p):
    return json.loads(Path(p).read_bytes())


def _sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):
            h.update(b)
    return h.hexdigest()


def _write(p,data):
    p=Path(p)
    t=p.with_name(p.name+".tmp")
    with t.open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    t.replace(p)


def sealed(job,tag):
    p=job/"run_plan.json"
    if _sha(p)!=tag:
        raise ValueError("run plan identity changed")
    d=_read(p)
    if d.get("protocol")!=PROTOCOL or d.get("authorization")!=APPROVAL or not d.get("sealed") \
       or d.get("evaluation_scope")!="mature_dual_S0" or d.get("service_limits")!=LIM \
       or Path(d["gpu_lock"])!=LOCK:
        raise ValueError("authorization and hardware envelope mismatch")
    for name,v in d["source_files"].items():
        if _sha(SRC/name)!=v:
            raise ValueError("source hash changed: "+name)
    if d["recovery_authorization"]!=RECOVERY or d["mature_R_endpoint_approval"]!=MATURE_R_APPROVAL \
       or set(d["prerequisite_receipts"])!={"A700","B700","H600","B457_D","B457_R"}:
        raise ValueError("all 3 admitted cohorts required")
    for k,receipt in d["prerequisite_receipts"].items():
        q=Path(receipt["path"])
        if _sha(q)!=receipt["sha256"] or _read(q)["outcome"]!=receipt["outcome"]:
            raise ValueError(f"{k} terminal identity mismatch")
    enclosing=d["cumulative_gpu_binding"]
    a_h_gpu={k:float(_read(d["prerequisite_receipts"][k]["path"])["cumulative_gpu_lock_seconds"])
             for k in ("A700","H600")}
    cap=min(LIM["gpu_s"],math.floor(GPU_TOTAL_S-sum(a_h_gpu.values())))
    if cap<=0 or enclosing!={"cap_s":GPU_TOTAL_S,"prior_A_H_s":a_h_gpu,"stage_T_gpu_s":cap} \
       or any(d["limits"][k]["gpu_s"]!=cap for k in ("train","eval")):
        raise ValueError("cumulative GPU budget seal mismatch")
    admission_path=Path(d["archive_admission"])
    if _sha(admission_path)!=d["archive_admission_sha256"]:
        raise ValueError("archive admission manifest changed")
    admitted=_read(admission_path)["archives"]
    for split in ("A","B","H"):
        for kind in "DER":
            for f in d["splits"][split]["banks"][kind]:
                p=Path(f["path"])
                a=admitted[str(p)]
                if p.stat().st_size!=a["size"] or a["sha256"]!=f["sha256"] \
                   or (a["split"],a["kind"])!=(split,kind):
                    raise ValueError(f"{split}/{kind} candidate seal incomplete")
    if Path(d["mature_s0"]["replay_receipt"])!=job/"result/mature_s0_replay.json":
        raise ValueError("replay receipt must be in this isolated job")
    return d


def make_spec(job,tag):
    sealed(job,tag)
    argv=[sys.executable,"-Bu",str(Path(__file__).resolve()),"dispatch",str(job),tag]
    spec=dict(id=ID,directory=str(job/"fifo"),cwd=str(ROOT),gpu=False,
        authorized=True,approval=APPROVAL,resource_envelope=LIM,
        terminal_receipt=str(job/"complete.json"),env={"CUDA_VISIBLE_DEVICES":""},
        stages=[dict(name="v2_stage_t",argv=argv,resume_argv=argv)])
    _write(job/"spec.json",spec)


def owned():
    active=[x["spec"]["id"] for x in _read(QUEUE/"state.json")["tasks"] if x["status"]=="running"]
    if ID not in active:
        raise RuntimeError("no existing queue claim for this task")


def dispatch(job,tag):
    sealed(job,tag)
    owned()
    terminal=job/"complete.json"
    if terminal.exists():
        if _read(terminal)["plan"]!=tag:
            raise ValueError("existing task completed another plan")
        return 0
    (job/"started").touch(exist_ok=False)
    props=["Type=exec","RuntimeMaxSec=4497s","TimeoutStopSec=2s",
        "MemoryMax=7G","MemorySwapMax=0","CPUQuota=100%","Nice=19","IOSchedulingClass=idle",
        "KillMode=control-group","Restart=no","UMask=0077",
        "StandardOutput=append:"+str(job/"service.log"),"StandardError=append:"+str(job/"service.log")]
    rc=sp.run(["systemd-run","--user","--wait","--unit="+UNIT,"--working-directory="+str(ROOT),
               *("--property="+p for p in props),sys.executable,"-Bu",str(Path(__file__).resolve()),
               "service",str(job),tag]).returncode
    if not terminal.exists():
        if sp.run(["systemctl","--user","is-active","--quiet",UNIT]).returncode==0:
            raise RuntimeError("systemd completion cannot be proven")
        _write(terminal,dict(plan=tag,outcome="ENGINEERING_STOP",exit_code=rc or 1,resources="unavailable"))
    return 0  # Accurate child receipt, and no pause of unrelated queue tasks.


def service(job,tag):
    approved=sealed(job,tag)
    owned()
    p=job/"run_plan.json"
    out=job/"result"
    out.mkdir(exist_ok=False)
    cg=Path("/sys/fs/cgroup")/Path("/proc/self/cgroup").read_text().strip().split("::")[-1].lstrip("/")
    if UNIT not in str(cg) or int((cg/"memory.max").read_text())!=LIM["ram"] \
       or int((cg/"memory.swap.max").read_text())!=0:
        raise RuntimeError("independent systemd cgroup is not enforcing the agreed limits")
    start=time.monotonic()
    ledger={}
    held=0.
    fail=None

    def cpu():
        return int(dict(x.split() for x in (cg/"cpu.stat").read_text().splitlines())["usage_usec"])/1e6

    def disk():
        return sum(q.stat().st_size for q in job.rglob("*") if q.is_file())

    disk0=disk()
    def on_signal(sig,_):
        raise InterruptedError(sig)
    signal.signal(signal.SIGTERM,on_signal)

    def run(name,command,fd=None,deadline=None):
        t,c=time.monotonic(),cpu()
        env={**os.environ,"CUDA_VISIBLE_DEVICES":"0" if fd is not None else "",
             "OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1",
             "NUMBA_NUM_THREADS":"1","PYTHONDONTWRITEBYTECODE":"1",
             "HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1",
             "MMD_GPU_LOCK_FD":str(fd),"MMD_V2_GPU_DEADLINE":str(deadline),
             "NUMBA_CACHE_DIR":str(job/"cache")}
        with (job/f"{name}.log").open("xb") as logs:
            x=sp.Popen([str(c) for c in command],env=env,cwd=ROOT,
                stdout=logs,stderr=sp.STDOUT,start_new_session=True,
                pass_fds=() if fd is None else (fd,))
            try:
                while x.poll() is None:
                    seconds=time.monotonic()
                    if seconds-start>LIM["wall_s"]-5 or cpu()>LIM["cpu_core_s"]-4 \
                       or disk()-disk0>LIM["disk"]:
                        raise TimeoutError("stage T service budget")
                    if deadline is not None and seconds>deadline-2:
                        raise TimeoutError("stage T cumulative GPU budget")
                    time.sleep(.25)
            finally:
                if x.poll() is None:
                    os.killpg(x.pid,signal.SIGTERM)
                    try:
                        x.wait(timeout=1.)
                    except sp.TimeoutExpired:
                        os.killpg(x.pid,signal.SIGKILL)
                        x.wait()
                ledger[name]=dict(cpu_core_s=cpu()-c,wall_s=time.monotonic()-t,exit_code=x.returncode)
        if x.returncode:
            raise RuntimeError(f"{name} exited {x.returncode}")
        if disk()-disk0>LIM["disk"]:
            raise TimeoutError("stage T final disk budget")

    try:
        # Fail on a mismatched old anchor before spending on the fusion head.
        with SIDE_LOCK.open("r+") as rlock:
            fcntl.flock(rlock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            run("real_s0_replay",("taskset","-c","6",REPLAY,"-Bu",SRC/"replay_open_set_v2_mature.py",p,out))
        with LOCK.open("r+") as lock:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            claimed=time.monotonic()
            try:
                if sp.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],
                                      timeout=4,text=True).strip():
                    raise RuntimeError("GPU not idle under the shared lock")
                end=claimed+approved["cumulative_gpu_binding"]["stage_T_gpu_s"]
                for phase in ("train","eval"):
                    run(phase,(NET,"-Bu",SRC/"train_open_set_v2.py",phase,p,out),lock.fileno(),end)
            finally:
                held=time.monotonic()-claimed
        run("score",(NET,"-Bu",SRC/"train_open_set_v2.py","score",p,out))
    except BaseException as err:
        fail=repr(err)
    # Queue controller releases the stage only after this persisted terminal.
    _write(job/"complete.json",dict(plan=tag,protocol=PROTOCOL,outcome="COMPLETE" if fail is None else "STOP",
             exit_code=int(fail is not None),error=fail,stages=ledger,gpu_hold_s=held,
             cumulative_gpu_binding=approved["cumulative_gpu_binding"],
             cumulative_gpu_s=held+sum(approved["cumulative_gpu_binding"]["prior_A_H_s"].values()),
             cpu_core_s=cpu(),wall_s=time.monotonic()-start,ram_bytes=int((cg/"memory.peak").read_text()),
             disk_bytes=disk()-disk0,result=str(out)))
    return int(fail is not None)


def main():
    args=argparse.ArgumentParser(__doc__)
    args.add_argument("command",choices=("freeze","dispatch","service"))
    args.add_argument("job",type=Path)
    args.add_argument("plan_sha256")
    z=args.parse_args()
    return {"freeze":make_spec,"dispatch":dispatch,"service":service}[z.command](z.job.resolve(),z.plan_sha256)


if __name__=="__main__":
    sys.exit(main())
