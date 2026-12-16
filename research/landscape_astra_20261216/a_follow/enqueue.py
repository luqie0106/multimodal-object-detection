#!/usr/bin/env python3
"""Append one approved A T→conditional P without changing night holds."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path.cwd()
SRC=Path(__file__).resolve().parent
JOB=SRC.parent
ID="landscape-a-short-20261216a"
UNIT="mmd-"+ID+".service"
APPROVAL="Sentinel_724ff930efc48191b133bf345123eb12"
L=ROOT/"runs/research/ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py"
Q=ROOT/"runs/ops/training-queue"
TERMINAL={"done","cancelled","skipped"}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(p,v):
    t=p.with_suffix(".tmp")
    with t.open("x") as f:
        json.dump(v,f,ensure_ascii=False,indent=2)
        f.write("\n")
    t.rename(p)


def source():
    proof=json.loads((SRC/"ready.json").read_bytes())
    assert proof["approval"]==APPROVAL
    assert all(sha(SRC/n)==s for n,s in proof["files_sha256"].items())
    return proof


def running():
    text=subprocess.check_output(["systemctl","--user","list-units","--type=service",
        "--state=running,activating","--no-legend","--no-pager"],text=True,timeout=5)
    return [z.split()[0] for z in text.splitlines() if z.strip().startswith("mmd-") and
            z.split()[0]!="mmd-training-queue.service"]


def append():
    ready=source()
    assert not running(), "existing MMD service running; do not contend or enqueue"
    assert JOB==ROOT/"runs/research"/ID
    assert not (JOB/"invoked").exists()
    spec0=importlib.util.spec_from_file_location("original_fifo", L)
    fifo=importlib.util.module_from_spec(spec0)
    spec0.loader.exec_module(fifo)
    assert Path(fifo.DEFAULT)==Q
    argv=["/usr/bin/python3","-IBu",str(SRC/"enqueue.py"),"execute"]
    spec=dict(id=ID,directory=str(JOB/"fifo"),cwd=str(ROOT),gpu=False,authorized=True,
              stages=[dict(name="A_T_then_conditional_P",argv=argv,resume_argv=argv)],
              env=dict(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1"))
    fifo.validate(spec)
    row=dict(spec=spec,status="queued",stage=0,added=time.time())
    with fifo.state(Q) as s:
        assert not s["paused"]
        assert all(t["spec"]["id"]!=ID and t["status"] in TERMINAL for t in s["tasks"])
        holds=sorted(s.get("task_holds",{}))
        s["tasks"].append(row)
    dump(JOB/"queue.json", dict(source=ready["git_commit"],approval=APPROVAL,row=row,
                               prior_runnable_tasks=0,holds_left_intact=holds))
    print("queued",ID,flush=True)


def execute():
    receipt=JOB/"service.json"
    if receipt.is_file():
        print("A is one-shot; preserved existing service receipt",flush=True)
        return
    begun=time.time()
    launched=False
    note=dict(approval=APPROVAL,begun=begun,max_service_seconds=1260,
              max_cpu_core_seconds=1440,max_ram_bytes=7<<30,max_gpu_lock_seconds=720)
    try:
        with (JOB/"invoked").open("x") as mark:
            mark.write(str(begun)+"\n")
        proof=source()
        assert not running()
        s=json.loads((Q/"state.json").read_bytes())
        assert not s["paused"] and sum(t["status"]=="running" for t in s["tasks"])==1
        assert any(t["spec"]["id"]==ID and t["status"]=="running" for t in s["tasks"])
        assert all(t["spec"]["id"]==ID or t["status"] in TERMINAL for t in s["tasks"])
        active_gpu=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],text=True,timeout=5)
        assert not active_gpu.strip(),"GPU incumbent"
        cpus=sorted(os.sched_getaffinity(0))[:2]
        assert len(cpus)==2
        affinity=",".join(map(str,cpus))
        log=JOB/"service.log"
        cmd=["systemd-run","--user","--wait","--unit="+UNIT,"--working-directory="+str(ROOT),
             "--property=Type=exec","--property=RuntimeMaxSec=1257s","--property=TimeoutStopSec=2s",
             "--property=CPUAccounting=yes","--property=MemoryAccounting=yes",
             "--property=MemoryMax=7G","--property=MemorySwapMax=0","--property=Nice=19",
             "--property=IOSchedulingClass=idle","--property=CPUQuota=200%",
             "--property=CPUAffinity="+affinity,"--property=UMask=0077",
             "--property=TasksMax=40","--property=KillMode=control-group","--property=Restart=no",
             "--property=StandardOutput=append:"+str(log),"--property=StandardError=append:"+str(log),
             "--setenv=CUDA_VISIBLE_DEVICES=","--setenv=PYTHONDONTWRITEBYTECODE=1",
             "--setenv=OMP_NUM_THREADS=1","--setenv=OPENBLAS_NUM_THREADS=1","--setenv=MKL_NUM_THREADS=1",
             "--setenv=HF_HUB_OFFLINE=1","--setenv=TRANSFORMERS_OFFLINE=1","/usr/bin/python3","-IBu",str(SRC/"run.py")]
        note.update(argv=cmd,source_commit=proof["git_commit"], holds_left_intact=sorted(s.get("task_holds",{})))
        launched=True
        out=subprocess.run(cmd,text=True,capture_output=True,timeout=1259)
        note.update(exit_code=out.returncode,stdout=out.stdout,stderr=out.stderr)
        assert out.returncode==0
        p=JOB/"complete.json"
        r=json.loads(p.read_bytes())
        assert p.stat().st_mtime>=begun and r["outcome"]=="COMPLETE"
        assert r["academic_decision"] in ("STOP_T","STOP_P","MIGRATION_PROPOSAL_ELIGIBLE_ONLY")
        note.update(status="COMPLETE", scientific_decision=r["academic_decision"], result_sha256=sha(p))
    except Exception as e:
        note.update(status="BLOCKED_OR_ENGINEERING_STOP",error=repr(e),retry=False)
    finally:
        if launched and UNIT in running():
            subprocess.run(["systemctl","--user","stop",UNIT],timeout=5,check=True)
        active=running()
        note.update(ended=time.time(),active_MMD_after=active)
        dump(receipt,note)
        print(json.dumps(note),flush=True)
        if UNIT in active:
            raise RuntimeError("A child not confirmed terminal")


if __name__=="__main__":
    {"append":append,"execute":execute}[sys.argv[1]]()
