"""One persistent CPU-score-only continuation of the authentic trained V2 endpoints."""
import ast
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT=Path.cwd()
OLD=ROOT/"runs/research/v2-train1400-stage-t-dref-reader-20261219a"
ME=Path(__file__).resolve().parent
ID="v2-train1400-stage-t-score-only-index-20261219a"
SOURCE_SHA="24edfc11c8fe51ce13d95462d478a7d930aff49441d8f8b0ce1626900cba4eb8"
PLAN_SHA="d4be673beb9676b5b5cfcebbdc12e5f673792370b15d3c6de34bc85c99c6ea3b"
TERMINAL_SHA="1a8fb3df831e1f06ace19bc6596a85288b107e829c8da5fe5a670ebfc519550a"
INTERMEDIATE_STOP="34d09c7e26d5a6fea7d4f5b2127081f8175120cfd2d710e8863ae859b9440ab8"
BEFORE=b"0c57974a0a4e56f102a8da8deffcb10e99875bccddc73449291133ade304d"
CANONICAL=b"0c57974a0a4e56f102a8da8deffcb10e99875bccddc73449291139133ade304d"
REPLAY_SHA="a074de6cf661f7af010f9d96f2587db69cc79f81fb1bb58ad88e511d317b9e8e"
INPUTS={
 "H_eval.json":"cdec4d9f6674f0f6b2fb51802bdd5f3312b3d106e5d81196900d9232f88637b2",
 "H_predictions.json.gz":"81409ca829a919f12773827e1d7ebdf50e4e4f987e3b6d20afde2c43a05b1cb7",
 "H_selection.json.gz":"e5fd3c699eddda034b888780a6ade4c8008985035d615dc29d722351591da57f",
 "train_complete.json":"730b7c5b2d022e77a4ae540cac2f7411be8944f7787029441f791027e155791a",
 "A_to_B.pth":"45e6cbf87471d200def4ab9c1f9e6819b8f5d93c10f5fa71f162cd5435efb767",
 "B_only.pth":"a87bf405e0b073c0ab4561aa29d99ec97ab24a6d59400cfbccafec16f5d01352",
}


def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def read(p):
    return json.loads(Path(p).read_bytes())


def write(p,obj):
    tmp=p.with_suffix(".tmp")
    with tmp.open("x") as f:
        json.dump(obj,f,allow_nan=False,indent=2)
        f.write("\n");f.flush();os.fsync(f.fileno())
    tmp.rename(p)


def cgroup():
    b=next(s[3:] for s in Path("/proc/self/cgroup").read_text().splitlines() if s.startswith("0::"))
    return Path("/sys/fs/cgroup")/b.lstrip("/")


def cpu(g):
    return int(dict(line.split() for line in (g/"cpu.stat").read_text().splitlines())["usage_usec"])/1e6


def main():
    g=cgroup()
    assert f"mmd-{ID}.service" in str(g) and (g/"memory.swap.max").read_text().strip()=="0"
    assert int((g/"memory.max").read_text())==7<<30 and os.environ["CUDA_VISIBLE_DEVICES"]==""
    assert os.sched_getaffinity(0)=={6}
    t=time.monotonic();c=cpu(g);p=OLD/"run_plan.json";r=OLD/"complete.json"
    before=read(r);error=None;ret=None;new=ME/"result";new.mkdir(exist_ok=False)
    def on_term(n,_):raise InterruptedError(n)
    signal.signal(signal.SIGTERM,on_term)
    interrupted=ROOT/"runs/research/v2-train1400-stage-t-score-only-affinity-20261219a"
    intermediate=read(interrupted/"complete.json")
    assert sha(interrupted/"complete.json")==INTERMEDIATE_STOP and intermediate["gpu_lock_s"]==0
    assert intermediate["output_sha256"] is None and intermediate["score_exit_code"]==1
    ac=intermediate["charged_cpu_core_s"]+3.0
    aw=intermediate["charged_wall_s"]+7.0
    disk_prev=intermediate["cumulative_T_disk_bytes"]
    record={}
    try:
        assert sha(p)==PLAN_SHA and sha(r)==TERMINAL_SHA
        assert before["plan"]==PLAN_SHA and before["stages"]["train"]["exit_code"]==0
        assert before["stages"]["eval"]["exit_code"]==0 and before["stages"]["score"]["exit_code"]==1
        plans=read(p)
        truth=Path(plans["splits"]["H"]["coco"])
        assert sha(truth)==CANONICAL.decode() and sha(plans["mature_s0"]["replay_receipt"])==REPLAY_SHA
        cross=ROOT/"runs/research/v2-train1400-mature-h600-dref-r-20261219a/export.py"
        h_pin=next(v for v in ast.parse(cross.read_text()).body if isinstance(v,ast.Assign)
                    and isinstance(v.targets[0],ast.Name) and v.targets[0].id=="ANN")
        asserted={e.value:entry.elts[1].value for e,entry in zip(h_pin.value.keys,h_pin.value.values)}
        assert asserted["H"]==CANONICAL.decode()
        orig=OLD/"source/train_open_set_v2.py";sc=ME/"train_open_set_v2_score.py"
        b=orig.read_bytes();assert sha(orig)==SOURCE_SHA and b.count(BEFORE)==1
        ord_old=b'scored={arm:{s:_boxes(pred[arm][s]) for s in cohort} for arm in members}'
        ord_new=b'scored={arm:{s:_boxes(members[arm][s]) for s in cohort} for arm in members}'
        assert b.count(ord_old)==1 and sc.read_bytes()==b.replace(BEFORE,CANONICAL,1).replace(ord_old,ord_new,1)
        for name,digest in INPUTS.items():
            src=OLD/"result"/name
            assert sha(src)==digest
            if name in ("H_eval.json","H_predictions.json.gz","H_selection.json.gz"):(new/name).symlink_to(src)
        assert read(OLD/"result/train_complete.json")["updates"]=={"A_to_B":2100,"B_only":2100}
        assert read(OLD/"result/H_eval.json")["plan_sha256"]==PLAN_SHA
        record=dict(original_plan_sha256=PLAN_SHA,old_terminal_sha256=TERMINAL_SHA,intermediate_score_stop_sha256=INTERMEDIATE_STOP,
           annotation_sha256=sha(truth),scorer_sha256=sha(sc),original_replay_receipt_sha256=REPLAY_SHA,inputs_sha256=INPUTS)
        write(ME/"score_admission.json",record)
        with (ROOT/"runs/ops/cpu-sidecar-guard-20261217a/replay-heavy.lock").open("r+") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            env=dict(os.environ,PYTHONPATH=str(OLD/"source"),NUMBA_CACHE_DIR=str(ME/"cache"))
            cmd=[str(ROOT/".r45-envs/ltdetr/bin/python"),"-Bu",str(sc),"score",str(p),str(new)]
            cp0=before["cumulative_T_cpu_core_s"]+ac;ww0=before["cumulative_T_wall_s"]+aw
            done=0
            x=subprocess.Popen(cmd,env=env)
            try:
                while x.poll() is None:
                    if cpu(g)-c+cp0>3896 or time.monotonic()-t+ww0>4495:
                        raise TimeoutError("remaining authorized stage-T budget exhausted")
                    time.sleep(.20)
            finally:
                if x.poll() is None:
                    x.terminate()
                    try:x.wait(timeout=1.)
                    except subprocess.TimeoutExpired:x.kill();x.wait()
                ret=x.returncode
            if ret or not (new/"H_results.json").is_file():
                raise RuntimeError(f"frozen scoring entry point exited {ret} without a complete result")
    except BaseException as e:
        error=repr(e)
    finally:
        ds=sum(v.stat().st_size for v in ME.rglob("*") if v.is_file() and not v.is_symlink())
        rss=int((g/"memory.peak").read_text())
        used=cpu(g)-c+ac;elapsed=time.monotonic()-t+aw
        d=dict(outcome="COMPLETE" if error is None else "ENGINEERING_STOP",error=error,
            exit_code=int(error is not None),score_exit_code=ret,
            previous_terminal_sha256=TERMINAL_SHA,observed_cpu_core_s=cpu(g)-c,charged_cpu_core_s=used,
            observed_wall_s=elapsed-aw,charged_wall_s=elapsed,
            cumulative_T_cpu_core_s=before["cumulative_T_cpu_core_s"]+used,
            cumulative_T_wall_s=before["cumulative_T_wall_s"]+elapsed,
            cumulative_T_gpu_s=before["cumulative_T_gpu_s"],full_chain_gpu_s=before["cumulative_gpu_s"],
            gpu_lock_s=0.,memory_peak=rss,swap_peak=int((g/"memory.swap.peak").read_text()),
            output_sha256=sha(new/"H_results.json") if (new/"H_results.json").is_file() else None,
            cumulative_T_disk_bytes=disk_prev+ds)
        write(ME/"complete.json",d)
        print(json.dumps(d),flush=True)
    return int(error is not None)


if __name__=="__main__":raise SystemExit(main())
