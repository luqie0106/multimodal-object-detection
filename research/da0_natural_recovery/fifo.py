#!/usr/bin/env python3
"""DA-0: append after E-SIDE, SIB-0 and Z-ROI using original TX FIFO."""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path.cwd()
SRC = Path(__file__).resolve().parent
JOB = SRC.parent
ID = "da0-natural-recovery-20261216a"
UNIT = "mmd-"+ID+".service"
APPROVAL = "Sentinel_679796507cb08191856fd0e54fae4220"
PROD = ("c22-nor1-realhs-20261216a", "e-side-realhs-20261216a", "e-side-realhs-20261216a-receipt-resume",
        "sib0-exemplar-sibling-20261216a", "z-roi-b700-20261216a")
HOLDS = {"ecdet-dense-a700-20261216a", "rf2-full-after-irx-deferred-20261216a"}
Q = ROOT/"runs/ops/training-queue"
SCRIPT = ROOT/"runs/research/ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py"
PY = ROOT/"runs/ops/r45-production-20261207/prodenv/bin/python"
TERMINAL = {"done", "skipped", "cancelled"}
ENV = dict(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
           OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
           NUMEXPR_NUM_THREADS="1")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def dump(p, data):
    with p.with_suffix(".tmp").open("x") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n"); f.flush(); os.fsync(f.fileno())
    p.with_suffix(".tmp").rename(p)


def source():
    proof = read(SRC/"ready.json")
    assert proof["approval"]==APPROVAL and len(proof["git_commit"])==40
    assert set(proof["files_sha256"])=={"survey.py","fifo.py"}
    assert all(sha(SRC/n)==h for n,h in proof["files_sha256"].items())
    assert JOB==ROOT/"runs/research"/ID and PY.is_file()
    return proof


def before(s, pos, terminal=False):
    positions = {t["spec"]["id"]:(j,t["status"]) for j,t in enumerate(s["tasks"])}
    assert not s["paused"]
    assert HOLDS <= s.get("task_holds",{}).keys()
    # Original FIFO retains a cancelled stage-0 marker when moving a task to hold.
    assert all(t["status"]=="cancelled" and t["stage"]==0 and not t.get("pid")
               for t in s["tasks"] if t["spec"]["id"] in HOLDS)
    for k in PROD:
        assert k in positions and positions[k][0] < pos
        assert positions[k][1] in (TERMINAL if terminal else TERMINAL|{"running","queued"})
    return {k:positions[k][1] for k in PROD}


def append():
    proof = source()
    assert not (JOB/"invoked").exists()
    spec = importlib.util.spec_from_file_location("original_fifo",SCRIPT)
    fifo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fifo)
    assert Path(fifo.DEFAULT)==Q
    argv = ["/usr/bin/python3","-IBu",str(SRC/"fifo.py"),"execute"]
    job = dict(id=ID, directory=str(JOB/"fifo"), cwd=str(ROOT), gpu=False, authorized=True,
               stages=[dict(name="da0", argv=argv, resume_argv=argv)], env=ENV)
    fifo.validate(job)
    with fifo.state(Q) as s:
        assert all(t["spec"]["id"]!=ID for t in s["tasks"])
        prev = before(s, len(s["tasks"]))
        for t in s["tasks"]:
            if t["spec"]["id"].startswith("e-side-realhs-"):
                assert t["status"] in TERMINAL|{"running","queued"}
        s["tasks"].append(dict(spec=job,status="queued",stage=0,added=time.time()))
    dump(JOB/"queue.json",dict(id=ID,approval=APPROVAL,source=proof["git_commit"], production_ahead=prev,
                              required_holds_untouched=sorted(HOLDS),gpu=False))
    print("queued",ID,prev,flush=True)


def service_values():
    keys = ("ActiveState","SubState","Result","MainPID","ExecMainStatus","CPUUsageNSec",
            "MemoryPeak","MemorySwapMax","ExecMainStartTimestampMonotonic","ExecMainExitTimestampMonotonic",
            "InvocationID","RuntimeMaxUSec","CPUAffinity","StandardOutput")
    info = subprocess.check_output(["systemctl","--user","show",UNIT,*["-p"+k for k in keys]],
                                   text=True,timeout=6)
    return dict(line.split("=",1) for line in info.splitlines() if "=" in line)


def execute():
    start = time.monotonic()
    if (JOB/"service.json").exists():
        print("Existing one-shot receipt preserved")
        return
    out = dict(approval=APPROVAL, decision="ENGINEERING_STOP", max_gpu_s=0, max_cpu_s=180,
               max_wall_s=300, max_ram=2*2**30, max_disk=50*2**20)
    try:
        proof = source()
        s = read(Q/"state.json")
        pos = next(j for j,t in enumerate(s["tasks"]) if t["spec"]["id"]==ID and t["status"]=="running")
        assert "MMD_GPU_LOCK_FD" not in os.environ
        with (JOB/"invoked").open("x") as marker:
            marker.write(proof["git_commit"]+"\n")
        out.update(source=proof["git_commit"], terminal_production_ahead=before(s,pos,True),
                   required_holds_untouched=sorted(HOLDS))
        occupied = subprocess.check_output(["systemctl","--user","list-units","--type=service",
            "--state=running,activating","--no-legend","--no-pager"], text=True, timeout=5)
        assert not any(t.split()[0].startswith("mmd-") and t.split()[0]!="mmd-training-queue.service"
                       for t in occupied.splitlines() if t.strip()), "untracked workspace incumbent"
        cpu = min(os.sched_getaffinity(0))
        log = JOB/"service.log"
        prop = ["RuntimeMaxSec=290s","TimeoutStopSec=2s","CPUAccounting=yes",
                "MemoryAccounting=yes","CPUQuota=100%","MemoryMax=2G","MemorySwapMax=0",
                f"CPUAffinity={cpu}","Nice=19","IOSchedulingClass=idle","UMask=0077",
                "TasksMax=4","KillMode=control-group","LimitFSIZE=20M",
                "LimitCPU=171:173",f"StandardOutput=append:{log}",f"StandardError=append:{log}"]
        command = ["systemd-run","--user","--remain-after-exit","--unit="+UNIT,
                   "--working-directory="+str(ROOT),"--property=Type=exec",
                   *["--property="+p for p in prop],
                   *[f"--setenv={k}={v}" for k,v in dict(ENV,FROZEN_SHA=proof["git_commit"]).items()],
                   str(PY),"-IBu",str(SRC/"survey.py")]
        # By design systemd-run cannot combine --wait and --remain-after-exit.
        # Remain keeps the real accounting available after the detached process ends.
        launched = subprocess.run(command,capture_output=True,text=True,timeout=12)
        out.update(called_unit=UNIT, stdout=launched.stdout,stderr=launched.stderr,
                   start_exit_code=launched.returncode)
        assert launched.returncode==0
        while True:
            vals = service_values()
            if vals["MainPID"]=="0" and vals["SubState"] in {"exited","failed","dead"}:
                break
            if time.monotonic()-start>=296:
                raise subprocess.TimeoutExpired(command,296)
            time.sleep(.5)
        p = JOB/"survey.result.json"
        used = int(vals["CPUUsageNSec"])/1e9
        elapsed = (int(vals["ExecMainExitTimestampMonotonic"])-int(vals["ExecMainStartTimestampMonotonic"]))/1e6
        disk = sum(f.stat().st_size for f in JOB.rglob("*") if f.is_file())
        out.update(exit_code=int(vals["ExecMainStatus"]), systemd=vals, cpu_s=used,wall_s=elapsed,
                   disk_bytes_before_final_receipt=disk, selected_cpu=cpu, gpu_s=0)
        assert vals["ExecMainStatus"]=="0" and vals["MainPID"]=="0" and vals["Result"]=="success"
        assert 0 < used <= 175 and 0 < elapsed <= 293 and time.monotonic()-start<=300
        assert int(vals["MemoryPeak"]) <= 2*2**30 and vals["MemorySwapMax"]=="0" and disk<49*2**20
        result=read(p)
        assert result["source"]==proof["git_commit"]
        assert result["decision"] in {"PASS_PROPOSAL_ONLY","STOP_B_SUPPORT","STOP_A_SUPPORT","STOP_COST"}
        out.update(decision=result["decision"], result_sha256=sha(p), new_forward=False,
                   child_terminal_verified=True, second_run_authorized=False)
    except Exception as exc:
        out.update(error=repr(exc), second_run_authorized=False)
        if isinstance(exc,subprocess.TimeoutExpired):
            subprocess.run(["systemctl","--user","stop",UNIT],timeout=8,check=True)
    finally:
        out["wrapper_elapsed_s"]=time.monotonic()-start
        dump(JOB/"service.json",out)
        print(json.dumps(out),flush=True)


if __name__=="__main__":
    {"append":append,"execute":execute}[sys.argv[1]]()
