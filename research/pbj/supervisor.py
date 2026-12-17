"""One-shot PBJ-X0 service, launched only by the existing persistent GPU FIFO."""
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path
import signal
import subprocess as sp
import sys
import time

M = time.monotonic
JOB = Path(__file__).resolve().parents[3]
ROOT = JOB.parents[2]
SRC = JOB / "source"
ME = Path(__file__).resolve()
Q = ROOT / "runs/ops/training-queue"
LOCK = ROOT / "runs/ops/mmd-next-stage-20261209.gpu.lock"
ENGINE = ROOT / ".r45-envs/ltdetr/bin/python"
ID = "pbj-x0-20261217a"
UNIT = "mmd-" + ID + ".service"
AUTH = "Sentinel_968c1c904c248191a20cdd88081a9277"
PROTOCOL = "5e0f34878c06e4ea95f1c4d3d6a4cb1f530a3fb4"
CPU_ENGINE = ROOT / "runs/ops/r45-production-20261207/prodenv/bin/python"
CAP = dict(gpu_seconds=600, cpu_seconds=1500, wall_seconds=2100,
           ram=8 << 30, swap=0, reserved=int(6.5 * 2**30), disk=2 << 30)
RECEIPT = JOB / "complete.json"


def check(ok, why):
    if not ok:
        raise RuntimeError(why)


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    with tmp.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def sha(p):
    with p.open("rb") as f:
        h = hashlib.sha256()
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
        return h.hexdigest()


def verify_source(expected):
    man = SRC / "manifest.json"
    check(JOB.name == ID and JOB.parent == ROOT / "runs/research", "deployment path")
    check(sha(man) == expected, "manifest sha")
    book = read(man)
    check(book["approval"] == AUTH and book["frozen_protocol"] == PROTOCOL, "authorization identity")
    check(all(sha(SRC / p) == h for p, h in book["sha256"].items()), "source sha")
    check(all(p.is_file() for p in (ENGINE, CPU_ENGINE, LOCK)), "missing interpreter or lock")


def current():
    return [t["spec"]["id"] for t in read(Q / "state.json")["tasks"] if t["status"] == "running"]


def plan(tag):
    verify_source(tag)
    check(not any((JOB / x).exists() for x in ("dispatch.claim", "attempt", "complete.json")), "not a fresh job")
    argv = ["/usr/bin/python3", "-Bu", str(ME), "dispatch", tag]
    print(json.dumps(dict(id=ID,directory=str(JOB/"fifo"),cwd=str(ROOT),gpu=False,authorized=True,
        terminal_receipt=str(RECEIPT),resource_envelope=CAP,
        stages=[dict(name="pbj_x0_folded_pairwise",argv=argv,resume_argv=argv)],
        env=dict(CUDA_VISIBLE_DEVICES=""),shared_lock_held_by="PBJ systemd feature extraction only"),indent=2))


def unit_state():
    p = sp.run(["systemctl", "--user", "show", UNIT, "-p", "ActiveState", "-p", "SubState",
                "-p", "MainPID", "-p", "ControlGroup", "-p", "Result", "-p", "ExecMainCode",
                "-p", "ExecMainStatus"], capture_output=True, text=True, timeout=5)
    return dict(a.split("=", 1) for a in p.stdout.splitlines() if "=" in a)


def stopped(info):
    if info.get("ActiveState") not in ("inactive", "failed") or info.get("MainPID", "0") != "0":
        return False
    gp = info.get("ControlGroup", "").lstrip("/")
    if not gp:
        return True
    events = Path("/sys/fs/cgroup") / gp / "cgroup.events"
    return not events.exists() or "populated 0" in events.read_text()


def dispatch(tag):
    record = dict(unit=UNIT, manifest=tag, approval=AUTH, started=time.time())
    try:
        check(current() == [ID] and "MMD_GPU_LOCK_FD" not in os.environ,"not current lock-delegated FIFO task")
        verify_source(tag)
        if not RECEIPT.exists() and not (JOB / "dispatch.claim").exists():
            (JOB / "dispatch.claim").touch(exist_ok=False)
            props = ["Type=exec", "RuntimeMaxSec=2090s", "TimeoutStopSec=4s", "Restart=no",
                     "KillMode=control-group", "CPUAffinity=2", "CPUQuota=100%", "Nice=19",
                     "IOSchedulingClass=idle", "CPUAccounting=yes", "MemoryAccounting=yes",
                     "MemoryMax=8G", "MemorySwapMax=0", "UMask=0077", "TasksMax=55",
                     "LimitFSIZE=1900M", "StandardOutput=append:"+str(JOB/"service.log"),
                     "StandardError=append:"+str(JOB/"service.log")]
            # No --collect: the final systemd result remains queryable after failure.
            p = sp.run(["systemd-run","--user","--wait","--unit="+UNIT,"--working-directory="+str(ROOT),
                        *["--property="+s for s in props],
                        "/usr/bin/python3","-Bu",str(ME),"service",tag],
                       capture_output=True,text=True,timeout=2115)
            record.update(wait_exit=p.returncode, stdout=p.stdout[-9000:], stderr=p.stderr[-9000:])
        else:
            # Worker recovered while the one-shot unit may still be running.
            deadline=M()+2115
            while not stopped(unit_state()) and M()<deadline:
                time.sleep(2)
    except (OSError, RuntimeError, sp.SubprocessError) as e:
        record["dispatch_error"] = repr(e)
    info = unit_state()
    check(stopped(info),"unit or children not verified stopped; FIFO must not advance")
    record["systemd"] = info
    if not RECEIPT.exists():
        check(info.get("Result") in {"exit-code","timeout","signal","oom-kill","resources","core-dump","start-limit-hit"}
              and info.get("ActiveState") == "failed",
              "missing authoritative terminal and unclassified systemd result; FIFO must not advance")
        write(RECEIPT, dict(outcome="ENGINEERING_STOP", exit_code=1, stage="service_dispatch_or_kill",
                           manifest=tag, unit=UNIT, details=record))
    r = read(RECEIPT)
    check(r["manifest"] == tag, "terminal belongs to different implementation")
    check(r["outcome"] in ("COMPLETE","ENGINEERING_STOP","SUPPORT_STOP"), "terminal result unknown")
    if r["outcome"] in {"COMPLETE","SUPPORT_STOP"}:
        check(info.get("Result") == "success" and info.get("ExecMainStatus") == "0",
              "result claimed complete but service failed; do not automatically advance")
        check(all(sha(JOB / p) == h for p, h in r["outputs_sha256"].items()), "terminal output drift")
    record.update(receipt_sha256=sha(RECEIPT),outcome=r["outcome"],finished=time.time())
    if not (JOB/"dispatch.json").exists():
        write(JOB/"dispatch.json", record)
    print("PBJ-X0 clean FIFO handoff", json.dumps(record), flush=True)
    # Engineering stop may flow through only when unit has verifiably stopped.


def service(tag):
    started = M()
    (JOB/"attempt").touch(exist_ok=False)
    rel = next(x.removeprefix("0::").lstrip("/") for x in Path("/proc/self/cgroup").read_text().splitlines()
               if x.startswith("0::"))
    group = Path("/sys/fs/cgroup") / rel
    prep=re.fullmatch(r"user_s=([0-9.]+) system_s=([0-9.]+) wall_s=([0-9.]+) rss_kib=(\d+) exit=0\s*",
                      (JOB/"deployment-smoke.time").read_text())
    check(prep is not None,"required deployment CPU fixture receipt missing")
    prep_cpu=float(prep[1])+float(prep[2]); prep_wall=float(prep[3])
    def cpu():
        return prep_cpu+int(dict(x.split() for x in (group/"cpu.stat").read_text().splitlines())["usage_usec"])/1e6
    def cg(key):
        return int((group/key).read_text())
    def disk():
        total=0
        for p in JOB.rglob("*"):
            try:
                if p.is_file() and not p.is_symlink():
                    st=p.stat();total+=max(st.st_size,st.st_blocks*512)
            except FileNotFoundError:
                pass
        return total
    def charge():
        return dict(cpu_core_seconds=cpu(),wall_seconds=M()-started+prep_wall,
                    service_wall_seconds=M()-started,deployment_smoke_cpu_seconds=prep_cpu,
                    deployment_smoke_wall_seconds=prep_wall,
                    memory_peak_bytes=max(cg("memory.peak"),int(prep[4])*1024),
                    swap_current_bytes=cg("memory.swap.current"),new_disk_bytes=disk())
    def limits(end):
        check(M()<end-4 and M()-started+prep_wall < CAP["wall_seconds"]-8
              and cpu() < CAP["cpu_seconds"]-8,"CPU/GPU wall allowance exhausted")
        check(disk() < CAP["disk"]-(48<<20),"remaining 48 MiB to cumulative disk limit")
    def trap(_sig,_frame):
        raise RuntimeError("systemd signaled stop")
    def stop_child(p):
        for sig in (signal.SIGTERM,signal.SIGKILL):
            try:os.killpg(p.pid,sig)
            except ProcessLookupError:pass
            try:p.wait(timeout=1 if sig==signal.SIGTERM else 2)
            except sp.TimeoutExpired:pass
        check(p.poll() is not None,"persistent child after TERM/KILL")
    signal.signal(signal.SIGTERM,trap)
    stages=[];stage="initial";outcome="ENGINEERING_STOP";reason=None;outputs={};hold_sec=0.;verdict=None
    wallend=started+CAP["wall_seconds"]-prep_wall
    def run(name, script, end, gpu=False):
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="0" if gpu else "", OMP_NUM_THREADS="1",
                 MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",NUMBA_NUM_THREADS="1",
                 PYTHONDONTWRITEBYTECODE="1",NUMBA_CACHE_DIR=str(JOB/"cache"),PBJ_OUT=str(JOB),
                 PBJ_GPU_DEADLINE=str(end),PBJ_GPU_CAP=str(CAP["gpu_seconds"]), PBJ_CUDA_CAP=str(CAP["reserved"]),
                 HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",LIGHTLY_TRAIN_EVENTS_DISABLED="1",
                 NO_ALBUMENTATIONS_UPDATE="1")
        t,c=M(),cpu();p=None
        try:
            limits(end)
            with (JOB/(name+".log")).open("xb") as log:
                p=sp.Popen([str(ENGINE if gpu else CPU_ENGINE),"-Bu",str(ME.parent/script)],cwd=ROOT,
                           env=env,stdout=log,stderr=sp.STDOUT,start_new_session=True)
                while p.poll() is None:
                    limits(end)
                    time.sleep(.2)
                check(p.returncode==0,f"{name} exit code {p.returncode}")
        finally:
            if p and p.poll() is None:stop_child(p)
            stages.append(dict(stage=name,exit_code=p.returncode if p else None,
                               wall_seconds=M()-t,cpu_core_seconds=cpu()-c))
    try:
        verify_source(tag)
        check(current()==[ID],"not sole running FIFO task")
        check(cg("memory.max")==CAP["ram"] and cg("memory.swap.max")==0, "cgroup did not apply limits")
        stage="R20_original_W0_and_true_matching"
        run(stage,"prep.py",wallend)
        if not read(JOB/"prep.json")["support_pass"]:
            outcome="SUPPORT_STOP"
            verdict="INSUFFICIENT_BOTH_DIRECTION_FOLD_SUPPORT"
            outputs={p:sha(JOB/p) for p in ("prep.json","extract-geometry.json")}
        else:
            stage="frozen_COCO_identity"
            wt=ROOT/"weights/pretrained/ltdetr/dinov3_convnext_large_ltdetr_coco_251218_03fe6750.pt"
            wt0=wt.stat()
            h=sha(wt);s=wt.stat()
            check(h=="03fe6750392daf3ecd32bbab3f144bd5c4d6cdc8bd75635f9e1c5e296e7dd8b0" and
                 wt0.st_mtime_ns==s.st_mtime_ns and wt0.st_ino==s.st_ino,"frozen asset identity drift")
            write(JOB/"weight-identity.json",dict(sha256=h,size=s.st_size,inode=s.st_ino,mtime_ns=s.st_mtime_ns))
            stage="GPU_frozen_visual_extraction"
            with LOCK.open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                hold=M()
                try:
                    apps=sp.check_output(["/usr/bin/nvidia-smi","--query-compute-apps=pid",
                                          "--format=csv,noheader,nounits"],text=True,timeout=4).strip()
                    check(not apps, "external CUDA compute context on shared lock")
                    run(stage,"extract.py",hold+CAP["gpu_seconds"],True)
                finally:
                    hold_sec=M()-hold
            stage="five_scene_folds_and_official_E05"
            run(stage,"score.py",wallend)
            stage="seal"
            rep=read(JOB/"report.json")
            check(set(rep["fixed_readouts"])=={"PBJ","ROI","GEOM","ROI-EQ","GEOM-EQ","W0"}, "incomplete formal report")
            verdict=rep["verdict"]
            keys=("prep.json","prep.pkl.gz","extract-geometry.json","vision.json","vision.npy","admission.json",
                  "report.json","oof.npz","decision.json","paired.npz","predictions.pkl.gz")
            outputs={p:sha(JOB/p) for p in keys}
            check(read(JOB/"vision.json")["max_cuda_reserved_bytes"]<=CAP["reserved"],"GPU reserved hard limit")
            outcome="COMPLETE"
        facts=charge()
        check(facts["cpu_core_seconds"]<=CAP["cpu_seconds"] and facts["wall_seconds"]<=CAP["wall_seconds"] and
              facts["new_disk_bytes"]<=CAP["disk"] and hold_sec<=CAP["gpu_seconds"], "cumulative resource hard limit")
    except Exception as e:
        reason=repr(e)
        outcome="ENGINEERING_STOP";verdict=None
        print("PBJ-X0 engineering stop",stage,reason,flush=True)
    code=int(outcome=="ENGINEERING_STOP")
    write(RECEIPT,dict(outcome=outcome,scientific_verdict=verdict,exit_code=code,last_phase=stage,
                       error=reason,manifest=tag,unit=UNIT,charged=charge(),gpu_lock_seconds=hold_sec,
                       resource_envelope=CAP,stages=stages,outputs_sha256=outputs))
    return code


if __name__=="__main__":
    mode,tag=sys.argv[1:]
    if mode=="plan":plan(tag)
    elif mode=="dispatch":dispatch(tag)
    elif mode=="service":sys.exit(service(tag))
    else:raise ValueError(mode)
