"""Existing MMD FIFO → one isolated HPR-DC systemd unit. 'plan' never enqueues."""
from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import json
import os
import shutil
import signal
import subprocess as sp
import sys
import time
import traceback
from pathlib import Path, PureWindowsPath

ID = "hpr-dc-20261217a"
AUTH = "Sentinel_27e4ed2cb0088191bce6290d00975ecc"
UNIT = "mmd-" + ID + ".service"
SRC = Path(__file__).resolve().parents[2]
JOB = SRC.parent
ROOT = JOB.parents[2]
Q = ROOT/"runs/ops/training-queue"
FIFO = ROOT/"runs/research/ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py"
LOCK = ROOT/"runs/ops/mmd-next-stage-20261209.gpu.lock"
GPU = ROOT/".r45-envs/ltdetr/bin/python"
CPU = ROOT/"runs/ops/r45-production-20261207/prodenv/bin/python"
C3 = "runs/ops/r38-c3/"
REPLAY = "runs/research/mature-replay-20261217a/joint/core.py"
BANK = "runs/research/irx-r12-20261213a/train/fixed_pool/"
C3_ROWS = C3+"endpoint/candidates.json.gz"
ARCHIVE = "runs/ops/r15-research/deimv2/DEIMv2-f005f50ce565e63f6c298feccb51901a98c3d035.zip"
CAP = dict(gpu_s=2100,cpu_core_s=3600,service_wall_s=3300,memory_bytes=9<<30,
           reserved_bytes=int(6.6*2**30),disk_bytes=2<<30,swap_max=0)
BIND = {
    C3+"train/final100-ema.pth":"cb8e887c7579c86ac440701591efd98abe182de867f286fae692eb06d43841be",
    C3+"train/effective_config.yml":"68892c5af15958de287252dfae6845eb48c1eb3f60e7e6d2e96edc3f92d1ed99",
    C3+"train/complete.json":"a2808475f080ca9b070372d7e6047a557851409935f86c1e0d855f3ea2ac350a",
    C3_ROWS:"168e1c920eed4ef801ebb4ce8435debaf43f839ab4abf1fce173bd291466d9cc",
    C3+"endpoint/report.json":"57069c4d69c61ba2081f42e8e64e65358d642faa73831a39c0a4c992ed233d7b",
    REPLAY:"59890746152df9d25786f367b4cd44c51ad08b572ca02e684729448d17a5ebea",
    ARCHIVE:"cb9ad7c72b25ab22388c30631ded5a2ffaf54e897bdd421777d3a482923e5a9e",
    "runs/data/mmd-r11-coco/train.json":"c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694",
    "runs/data/mmd-r11-coco/val.json":"0c57974a0a4e56f102a8da8deffcb10e99875bccddc73449291139133ade304d",
    ".e02-split/multimodal_val_30.txt":"eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa",
    "mmd_r38_r39_v16.json":"9a80707eaff8d22007a1c7c0338c7a54c408504f4eabde336ce18b680d0bf986",
    BANK+"P2E2/predictions.json.gz":"144c048edc8a3fc6a792388f67d4cee9efaa34fa4108efcb5139acd34e402388",
    BANK+"P13E2/predictions.json.gz":"21a645b25f94d324d23c1e4cb213c709d511d945eae00b23e01967a927876db2",
}
REG_SRC = ROOT/"runs/research/reg-ir8-20261217a/src"
C3_REPORT = "runs/ops/rpsb-final60-pool-20261208/attempt-06/results/manifest.json"
ARMS = ("T","V")


def load(path): return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20), b""):
            h.update(block)
    return h.hexdigest()


def save(path, doc):
    tmp=path.with_suffix(".part")
    with tmp.open("x") as f:
        json.dump(doc,f,allow_nan=False,indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def check(ok, message):
    if not ok: raise RuntimeError(message)


def ownership():
    running=[t["spec"]["id"] for t in load(Q/"state.json")["tasks"] if t["status"]=="running"]
    check(running==[ID],f"not current sole FIFO task: {running}")


def sources():
    package=load(SRC/"deployment-manifest.json")
    check(JOB==ROOT/"runs/research"/ID and package["approval"]==AUTH,"wrong deployment binding")
    for name, h in package["files"].items():
        check(sha(SRC/name)==h,f"source hash mismatch: {name}")
    return sha(SRC/"deployment-manifest.json")


def verify_assets():
    for name,h in BIND.items(): check(sha(ROOT/name)==h,f"protected asset SHA mismatch: {name}")
    # Strictly annotation metadata and filename identity; no image opens.
    train,val=(load(ROOT/f"runs/data/mmd-r11-coco/{part}.json") for part in ("train","val"))
    a={Path(i["file_name"]).stem for i in train["images"]}
    b={Path(i["file_name"]).stem for i in val["images"]}
    h={PureWindowsPath(s.strip()).stem for s in (ROOT/".e02-split/multimodal_val_30.txt").read_text(
        encoding="utf-8-sig").splitlines() if s.strip()}
    check(len(a)==len(train["images"])==1400 and len(h)==len(b)==len(val["images"])==600 and h==b
          and not a&b and len(train["categories"])==len(val["categories"])==12,
          "C3 Train1400/H600 identity mismatch")
    r=load(ROOT/(C3+"endpoint/report.json"))
    check(r["checkpoint_sha256"]==BIND[C3+"train/final100-ema.pth"] and r["candidate_sha256"]==BIND[C3_ROWS]
          and r["split"]=="H600" and set(r["image_stems"])==b and r["h600_training_overlap"] is False,
          "original C3 native report mismatch")
    bank=load(ROOT/C3_REPORT)["inputs"]["C3"]
    check(bank["path"] == C3_ROWS and bank["sha256"] == BIND[C3_ROWS],"mature pool uses a different C3 parent")
    spec=load(ROOT/"mmd_r38_r39_v16.json")
    for entry in [spec["folds"],*spec["heads"]]:
        check(sha(ROOT/entry["path"])==entry["sha256"],f"fold/RealCredit asset mismatch: {entry['path']}")
    check(len(spec["heads"])==5,"expected the five sealed fold heads")
    return {"train1400":1400,"h600":600,"image_overlap":0,"fold_heads":5,"asset_sha256":BIND}


def template(tag):
    argv=["/usr/bin/python3","-Bu",str(Path(__file__).resolve()),"dispatch",tag]
    return dict(id=ID,directory=str(JOB/"fifo"),cwd=str(ROOT),gpu=False,authorized=True,
                terminal_receipt=str(JOB/"complete.json"),
                stages=[dict(name="hpr_dc_frozen",argv=argv,resume_argv=argv)],
                env=dict(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1"),
                resource_envelope=CAP,shared_lock_held_by="systemd child, GPU phase only")


def plan():
    tag=sources()
    a=load(JOB/"cpu-admission.json")
    check(a["ok"] and a["native_exact"] and a["DN"] and a["mother_sha256"]==BIND[C3+"train/final100-ema.pth"] and not a["gpu"],"real C3 CPU admission missing")
    check(not (JOB/"attempt").exists(),"preexisting formal run")
    check(all(p.is_file() for p in (FIFO,LOCK,GPU,CPU)),"missing FIFO/GPU lock/interpreters")
    check(sp.check_output(["systemctl","--user","is-active","mmd-training-queue.service"],text=True).strip()=="active",
          "existing FIFO systemd worker is not active")
    check(sp.check_output(["loginctl","show-user",str(os.getuid()),"-p","Linger","--value"],text=True).strip()=="yes",
          "user service cannot persist beyond session")
    mod=importlib.util.spec_from_file_location("mmd_queue",FIFO)
    q=importlib.util.module_from_spec(mod);mod.loader.exec_module(q)
    check(q.DEFAULT == str(Q) and q.GPU_LOCK==str(LOCK),"FIFO GPU lock identity changed")
    task=template(tag);q.validate(task)
    # Use the already admitted Reg-IR8 identity for the read-only queue plan.
    # Formal service revalidates the same pinned files before acquiring the lock.
    old=load(REG_SRC.parent/"plan.json")
    assets=old["asset_admission"]
    bound=assets["asset_sha256"]
    check(assets["train1400"]==1400 and assets["h600"]==600 and assets["image_overlap"]==0
          and all(bound.get(p)==h for p,h in BIND.items()), "old C3 admission does not bind the same identities")
    print(json.dumps(dict(task=task,manifest=tag,unit=UNIT,approval=AUTH,
         asset_admission=assets,admission="historical identity reused; real first20 inside service budget",
         scheduling="append tail using existing FIFO; no start or insertion here"),indent=2))


def active():
    return sp.run(["systemctl","--user","is-active","--quiet",UNIT]).returncode==0


def dispatch(tag):
    terminal=JOB/"complete.json"
    note=dict(unit=UNIT,start=time.time(),manifest=tag)
    try:
        ownership()
        check(tag==sources() and "MMD_GPU_LOCK_FD" not in os.environ,"dispatch source/lock ownership changed")
        if not terminal.exists():
            if (JOB/"dispatch.claim").exists():
                while active():time.sleep(2)
            else:
                (JOB/"dispatch.claim").touch(exist_ok=False)
                p=["Type=exec","TimeoutStopSec=4","RuntimeMaxSec=3290s","CPUAccounting=yes","MemoryAccounting=yes",
                   "MemoryMax=9G","MemorySwapMax=0","CPUQuota=200%","CPUAffinity=2 3 6","Nice=19",
                   "IOSchedulingClass=idle","UMask=0077","TasksMax=65","KillMode=control-group","Restart=no",
                   "StandardOutput=append:"+str(JOB/"service.log"),"StandardError=append:"+str(JOB/"service.log")]
                argv=["systemd-run","--user","--wait","--unit="+UNIT,"--working-directory="+str(ROOT),
                       *["--property="+s for s in p],"--setenv=CUDA_VISIBLE_DEVICES=","--setenv=PYTHONDONTWRITEBYTECODE=1",
                       "--setenv=HF_HUB_OFFLINE=1","--setenv=TRANSFORMERS_OFFLINE=1",
                       "/usr/bin/python3","-Bu",str(Path(__file__).resolve()),"service",tag]
                out=sp.run(argv,capture_output=True,text=True,timeout=3310)
                note.update(service_exit=out.returncode,stderr=out.stderr,stdout=out.stdout)
        r=load(terminal)
        check(r["manifest"]==tag,"terminal receipt identity mismatch")
        note.update(receipt_sha256=sha(terminal),outcome=r["outcome"])
    except BaseException as exc:
        note["error"]=repr(exc)
        if not active() and not terminal.exists():
            save(terminal,dict(outcome="ENGINEERING_STOP",unit=UNIT,error=repr(exc),exit_code=1,manifest=tag))
    finally:
        check(not active(),"child still active; cannot advance FIFO")
        note["end"]=time.time()
        if not (JOB/"dispatch.json").exists():save(JOB/"dispatch.json",note)
        print("FIFO terminal handoff",note,flush=True)
    # Failed research does not block the next independent task; receipt is authoritative.


def run_service(tag):
    start=time.monotonic()
    (JOB/"attempt").touch(exist_ok=False)
    cg=Path("/sys/fs/cgroup")/next(s[3:].lstrip("/") for s in Path("/proc/self/cgroup").read_text().splitlines()
                                  if s.startswith("0::"))
    cpu_admit=load(JOB/"cpu-admission.json")["cpu_core_seconds"]
    def mem(key):return int((cg/key).read_text().strip())
    def cpu():return cpu_admit+int(dict(line.split() for line in (cg/"cpu.stat").read_text().splitlines())["usage_usec"])/1e6
    def disk():return sum(max(p.stat().st_size,p.stat().st_blocks*512) for p in JOB.rglob("*")
                           if p.is_file() and not p.is_symlink())
    def remain():return CAP["service_wall_s"]-(time.monotonic()-start)
    def event(kind,**kw):
        print(json.dumps(dict(event=kind,cpu=cpu(),wall=time.monotonic()-start,**kw)),flush=True)
    def budget(check_disk=False):
        if remain() < 9 or cpu() > CAP["cpu_core_s"]-10 or (check_disk and disk()>CAP["disk_bytes"]-(32<<20)):
            raise TimeoutError("remaining wall/CPU/disk envelope exhausted")
    phases=[];gpu_s=0.;failure=None;verdict=None;outcome="ENGINEERING_STOP"
    def launch(name,argv,deadline=None):
        budget(True)
        env=os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES="" if deadline is None else "0",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1",NUMBA_NUM_THREADS="1",NUMBA_CACHE_DIR=str(JOB/"cache"),
                   PYTHONPATH=f"{SRC}:{REG_SRC}:{ROOT}",PYTHONDONTWRITEBYTECODE="1")
        t,c=time.monotonic(),cpu()
        event("stage_started",stage=name)
        with (JOB/(name+".log")).open("xb") as log:
            child=sp.Popen(argv,cwd=ROOT,env=env,start_new_session=True,stdout=log,stderr=sp.STDOUT)
            try:
                while child.poll() is None:
                    budget()
                    if deadline is not None and time.monotonic()>deadline-3:
                        raise TimeoutError("remaining shared GPU-lock envelope exhausted")
                    if int(time.monotonic()-t)%5==0:
                        budget(True)
                    time.sleep(.5)
            finally:
                if child.poll() is None:
                    os.killpg(child.pid,signal.SIGTERM)
                    try:child.wait(timeout=.75)
                    except sp.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=1)
                phase=dict(stage=name,exit=child.returncode,seconds=time.monotonic()-t,cpu=cpu()-c)
                phases.append(phase);event("stage_terminal",**phase)
        check(child.returncode==0,f"{name} exit {child.returncode}; see {name}.log")
    def terminate(sig,_frame):raise InterruptedError(sig)
    signal.signal(signal.SIGTERM,terminate)
    try:
        check(UNIT in str(cg) and sources()==tag,"wrong unit/manifest")
        ownership()
        check(mem("memory.max")<=CAP["memory_bytes"] and mem("memory.swap.max")==0,"cgroup resources not active")
        event("input",approval=AUTH,limits=CAP)
        check(shutil.disk_usage(JOB).free>CAP["disk_bytes"]+(128<<20),"disk capacity admission failed")
        with LOCK.open("r+") as lock:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            t=time.monotonic()
            try:
                foreign=sp.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],text=True).strip()
                check(not foreign,"external CUDA compute process at launch")
                deadline=t+CAP["gpu_s"]
                for phase in ("train","export-h600"):
                    if phase=="export-h600":event("locked_evaluation_assets",assets=verify_assets())
                    for arm in ARMS:
                        left=deadline-time.monotonic()
                        launch(phase+"-"+arm,[str(GPU),"-Bu","-m","research.hprdc.run","--authorized-execution",
                            "--root",str(ROOT),"--run-dir",str(JOB),"--arm",arm,"--phase",phase,
                            "--gpu-remaining-seconds",str(left),"--cpu-remaining-seconds",str(CAP["cpu_core_s"]-cpu())],
                            deadline)
            finally:
                gpu_s=time.monotonic()-t
                fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
                event("lock_released",gpu_s=gpu_s)
        manifests={arm:{k:sha(JOB/arm/k) for k in ("adapter.pth","trained.json")} for arm in ARMS}
        for arm in ARMS:
            manifests[arm]["h600_candidates"]=sha(JOB/(arm+"-h600")/"candidates.json.gz")
        save(JOB/"gpu-sealed.json",dict(outcome="GPU_ASSETS_SEALED",gpu_lock_seconds=gpu_s,manifest=tag,assets=manifests))
        launch("score",["taskset","-c","6",str(CPU),"-Bu","-m","research.hprdc.score_h600",
            "--authorized-execution","--replay-core",str(ROOT/REPLAY),"--original-c3-h600-raw",str(ROOT/C3_ROWS),
            "--run-dir",str(JOB)])
        results=load(JOB/"score-h600/results.json")
        main={p:results["pools"][p]["T-minus"] for p in ("P2E2","P13E2")}
        verdict="REVIEW_ONLY" if all(x[c]["delta"][0]>0 for x in main.values() for c in ("REF","V")) else "SCIENTIFIC_STOP"
        peak=max(load(JOB/(arm+suffix)/"receipt.json")["peak_reserved_bytes"]
                 for arm in ARMS for suffix in ("","-h600"))
        check(peak<=CAP["reserved_bytes"],"reported CUDA reserved exceeds cap")
        files={str(p.relative_to(JOB)):sha(p) for p in sorted(JOB.rglob("*")) if p.is_file()
               and p.suffix in (".pth",".gz",".json",".npz") and not any(s in p.parts for s in ("src","source","cache","fifo"))}
        budget(True)
        save(JOB/"report.json",dict(results=results,approval=AUTH,manifest=tag,scientific_verdict=verdict,
            paired_deltas=main,peak_reserved_bytes=peak,
            evaluation="same H600, true OOF RealCredit, no SAM/Agree20/HS, no Test1000 or production",
            output_sha256=files))
        outcome="COMPLETE"
    except BaseException as exc:
        failure=repr(exc)
        traceback.print_exc()
    terminal=dict(outcome=outcome,scientific_verdict=verdict,approval=AUTH,error=failure,unit=UNIT,manifest=tag,
         exit_code=0 if outcome=="COMPLETE" else 1,budget=CAP,phases=phases,gpu_lock_seconds=gpu_s,
         cpu_core_seconds=cpu(),wall_seconds=time.monotonic()-start,memory_peak=mem("memory.peak"),
         swap_peak=mem("memory.swap.peak"),new_bytes=disk(),
         report_sha256=sha(JOB/"report.json") if (JOB/"report.json").exists() else None)
    save(JOB/"complete.json",terminal)
    event("terminal",receipt=terminal)
    return terminal["exit_code"]


if __name__=="__main__":
    os.umask(0o077)
    mode,*a=sys.argv[1:]
    if mode=="plan" and not a:plan()
    elif mode=="dispatch" and len(a)==1:dispatch(a[0])
    elif mode=="service" and len(a)==1:sys.exit(run_service(a[0]))
    else:raise SystemExit("usage: dispatch.py plan | dispatch manifest-sha | service manifest-sha")


