#!/usr/bin/env python3
"""Deploy the approved one-shot after K in the existing serial FIFO."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT=Path.cwd()
SRC=Path(__file__).resolve().parent
JOB=SRC.parent
ID="box-aff0-20261216a"
UNIT="mmd-"+ID+".service"
APPROVAL="Sentinel_2c6d4a10838081919e7b55c8bd753bd8"
K="z-roi-k-mature-20261216a"
HOLDS={"ecdet-dense-a700-20261216a","rf2-full-after-irx-deferred-20261216a"}
Q=ROOT/"runs/ops/training-queue"
QUEUE=ROOT/"runs/research/ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py"
PY=ROOT/"runs/ops/r45-production-20261207/prodenv/bin/python"
TERMINAL={"done","skipped","cancelled"}
ENV=dict(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
         OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",OMP_DYNAMIC="FALSE")
DISK_BYTES=107374182

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    return json.loads(p.read_bytes())

def dump(p,v):
    tmp=p.with_suffix(".tmp")
    with tmp.open("x") as f:
        json.dump(v,f,indent=2,ensure_ascii=False,allow_nan=False);f.write("\n");f.flush();os.fsync(f.fileno())
    tmp.rename(p)

def source():
    ready=read(SRC/"ready.json")
    assert ready["approval"]==APPROVAL and re.fullmatch("[0-9a-f]{40}",ready["git_commit"])
    assert set(ready["files_sha256"])=={"audit.py","fifo.py","PROTOCOL.md"}
    assert all(sha(SRC/x)==h for x,h in ready["files_sha256"].items())
    assert JOB==ROOT/"runs/research"/ID and PY.is_file()
    return ready["git_commit"]

def dependencies(state,at,run=False):
    assert not state["paused"]
    holds=state.get("task_holds",{})
    assert HOLDS<=holds.keys()
    assert all(holds[h]["release_only_on_explicit_owner"]=="今日收工" for h in HOLDS)
    tasks=state["tasks"]
    past=[t for t in tasks[:at] if t["spec"]["id"]==K]
    assert len(past)==1 and past[0]["status"] in (TERMINAL if run else TERMINAL|{"queued","running"})
    assert all(not t.get("pid") and t["stage"]==0 and t["status"]=="cancelled"
               for t in tasks if t["spec"]["id"] in HOLDS)
    return past[0]["status"]

def append():
    rev=source()
    assert not (JOB/"invoked").exists() and not (JOB/"queue.json").exists()
    spec=importlib.util.spec_from_file_location("original_training_queue",QUEUE)
    fifo=importlib.util.module_from_spec(spec);spec.loader.exec_module(fifo)
    assert Path(fifo.DEFAULT)==Q
    argv=["/usr/bin/python3","-IBu",str(SRC/"fifo.py"),"execute"]
    task=dict(id=ID,directory=str(JOB/"fifo"),cwd=str(ROOT),gpu=False,authorized=True,
              stages=[dict(name="box-aff0",argv=argv,resume_argv=argv)],env=ENV)
    fifo.validate(task)
    with fifo.state(Q) as s:
        assert all(t["spec"]["id"]!=ID for t in s["tasks"])
        k=dependencies(s,len(s["tasks"]))
        s["tasks"].append(dict(spec=task,status="queued",stage=0,added=time.time()))
    dump(JOB/"queue.json",dict(id=ID,source=rev,approval=APPROVAL,after=K,k_status=k,gpu=False,holds_untouched=sorted(HOLDS)))
    print("queued",ID,"after",K,k,flush=True)

def show():
    fields=("ActiveState","SubState","MainPID","Result","ExecMainCode","ExecMainStatus","InvocationID",
            "ExecMainStartTimestampMonotonic","ExecMainExitTimestampMonotonic","CPUUsageNSec",
            "MemoryPeak","MemoryMax","MemorySwapMax","CPUAffinity","RuntimeMaxUSec",
            "TasksMax","Nice","IOSchedulingClass","LimitCPU","LimitCPUSoft","StandardOutput","StandardError")
    p=subprocess.run(["systemctl","--user","show",UNIT,*["-p"+v for v in fields]],check=True,
                     text=True,capture_output=True,timeout=5)
    return dict(l.split("=",1) for l in p.stdout.splitlines() if "=" in l)

def stop():
    subprocess.run(["systemctl","--user","stop",UNIT],capture_output=True,text=True,timeout=6)

def execute():
    start=time.monotonic()
    if (JOB/"service.json").exists():
        print("Existing one-shot receipt retained.",flush=True)
        return
    receipt=dict(id=ID,approval=APPROVAL,decision="ENGINEERING_STOP",second_run_authorized=False,
                 hard_cpu_s=300,hard_wall_s=420,hard_memory_bytes=2*2**30,hard_disk_bytes=DISK_BYTES,budget_gpu_s=0)
    launched=False
    terminal=False
    try:
        rev=source()
        s=read(Q/"state.json")
        pos=next(i for i,t in enumerate(s["tasks"]) if t["spec"]["id"]==ID and t["status"]=="running")
        receipt.update(source=rev,after=K,k_terminal=dependencies(s,pos,True),holds_untouched=sorted(HOLDS))
        assert "MMD_GPU_LOCK_FD" not in os.environ and os.environ.get("CUDA_VISIBLE_DEVICES")==""
        with (JOB/"invoked").open("x") as f:
            f.write(rev+"\n")
        live=subprocess.check_output(["systemctl","--user","list-units","--type=service",
                                      "--state=running,activating","--no-legend","--no-pager"],text=True,timeout=5)
        assert not any(l.split()[0].startswith("mmd-") and l.split()[0]!="mmd-training-queue.service"
                       for l in live.splitlines() if l.strip()),"other MMD service active"
        mem=next(int(l.split()[1])*1024 for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemAvailable:"))
        assert mem>=3*2**30,"insufficient available RAM for isolated 2GiB job"
        cpu=min(os.sched_getaffinity(0))
        logfile=JOB/"service.log"
        assert not logfile.exists() and not (JOB/"result.json").exists()
        props=["Type=exec","RuntimeMaxSec=405s","TimeoutStopSec=2s","CPUAccounting=yes",
               "CPUQuota=100%","MemoryAccounting=yes","MemoryMax=2G","MemorySwapMax=0",
               f"CPUAffinity={cpu}","Nice=19","IOSchedulingClass=idle","TasksMax=4",
               "UMask=0077","KillMode=control-group","LimitFSIZE=8M","LimitCPU=288:292",
               f"StandardOutput=append:{logfile}",f"StandardError=append:{logfile}"]
        command=["systemd-run","--user","--remain-after-exit","--unit="+UNIT,
                 "--working-directory="+str(ROOT),*["--property="+p for p in props],
                 *[f"--setenv={k}={v}" for k,v in dict(ENV,FROZEN_SHA=rev).items()],
                 str(PY),"-IBu",str(SRC/"audit.py")]
        p=subprocess.run(command,capture_output=True,text=True,timeout=10)
        receipt.update(unit=UNIT,launch_code=p.returncode,launch_stdout=p.stdout,launch_stderr=p.stderr,
                       logical_cpu=cpu,available_memory_bytes=mem)
        assert p.returncode==0
        launched=True
        while True:
            status=show()
            if status["MainPID"]=="0" and status["SubState"] in {"exited","failed","dead"}:
                terminal=True
                break
            if time.monotonic()-start>=412:
                raise TimeoutError("one-shot BOX-AFF0 service budget")
            time.sleep(.7)
        disk=sum(f.stat().st_size for f in JOB.rglob("*") if f.is_file())
        cpu_s=int(status["CPUUsageNSec"])/1e9
        wall_s=(int(status["ExecMainExitTimestampMonotonic"])-int(status["ExecMainStartTimestampMonotonic"]))/1e6
        rc=int(status["ExecMainStatus"])
        receipt.update(systemd=status,exit_code=rc,cpu_s=cpu_s,wall_s=wall_s,disk_bytes_before_receipt=disk,
                       gpu_s=0,terminal_verified=True)
        assert status["Result"]=="success" and status["ExecMainCode"]=="1" and rc==0
        assert 0<cpu_s<=300 and 0<wall_s<=411 and time.monotonic()-start<420
        assert int(status["MemoryPeak"])<=2*2**30 and status["MemorySwapMax"]=="0" and disk<DISK_BYTES
        result=read(JOB/"result.json")
        assert result["source"]==rev and result["decision"] in {"STOP_SUPPORT","PASS_PROPOSAL_ONLY","STOP_COST"}
        receipt.update(decision=result["decision"],result_sha256=sha(JOB/"result.json"))
    except Exception as e:
        receipt.update(error=repr(e))
        if launched and not terminal:
            try:
                stop()
                receipt.update(last_systemd=show())
            except Exception as stop_error:
                receipt.update(stop_error=repr(stop_error))
    finally:
        receipt["wrapper_wall_s"]=time.monotonic()-start
        dump(JOB/"service.json",receipt)
        print(json.dumps(receipt),flush=True)

if __name__=="__main__":
    {"append":append,"execute":execute}[sys.argv[1]]()
