"""Resume the one preupdate T reader stop without replaying authorized S0 assets."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import sys
import time

from service_open_set_v2 import ID, PREVIOUS_ID, PREVIOUS_PLAN, PREVIOUS_STOP
from service_open_set_v2 import GPU_TOTAL_S, LIM, _read, _sha, _write, make_spec

ROOT=Path.cwd().resolve()
RUNS=ROOT/"runs/research"
OLD=RUNS/PREVIOUS_ID
JOB=RUNS/ID
Q=ROOT/"runs/ops/training-queue"
QPY=RUNS/"ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py"


def original():
    p=OLD/"run_plan.json"
    r=OLD/"complete.json"
    if _sha(p)!=PREVIOUS_PLAN or _sha(r)!=PREVIOUS_STOP:
        raise ValueError("not the original qualified replay and stopped T")
    old,stop=_read(p),_read(r)
    if stop["stages"]["real_s0_replay"]["exit_code"]!=0 or stop["stages"]["train"]["exit_code"]!=1:
        raise ValueError("only proven preupdate reader-stop recovery")
    replay=Path(old["mature_s0"]["replay_receipt"])
    rr=_read(replay)
    if rr["plan_sha256"]!=PREVIOUS_PLAN or any(x["exact_equality_images"]!=600 or
       x["marked_D_E_R_endpoint_changed_images"]!=600 for x in rr["pools"].values()):
        raise ValueError("original reference replay was not admitted")
    return old,stop,rr,_sha(replay)


def witness():
    t=time.monotonic();c=time.process_time()
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise RuntimeError("CPU-only identity verification")
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    from train_open_set_v2 import Split, _mature
    old,_,rr,sha=original()
    meta=_read(old["archive_admission"])["archives"]
    checks={}; counts={}; dev=torch.device("cpu")
    for origin in "ABH":
        if origin=="H":
            item=Split(old["splits"][origin],origin,meta,supervised=False,
                 endpoints=old["mature_s0"]["endpoint"],sealed_stems=rr["stems"])
            assert item.gt is None
            pools=_mature(old,item.stems,PREVIOUS_PLAN)
            checks[origin]=[int(item.frame(item.stems[0],dev,pools[k]["REF_endpoint"][item.stems[0]])["rows"].shape[0])
                            for k in ("P2E2","P13E2")]
        else:
            item=Split(old["splits"][origin],origin,meta)
            one=item.frame(item.stems[0],dev)
            checks[origin]=int(one[0]["rows"].shape[0])
        counts[origin]=len(item.stems)
        del item
    if torch.cuda.is_initialized() or counts!={"A":700,"B":700,"H":600}:
        raise RuntimeError("trusted cohort counts or CPU-only requirement failed")
    disk=_sha(JOB/"source/train_open_set_v2.py")
    result=dict(passed=True,cohort_images=counts,feature_rows_sample=checks,cuda_initialized=False,updates=0,
      gpu_s=0,old_replay_sha256=sha,reader_sha256=disk,cpu_core_s=time.process_time()-c,
      wall_s=time.monotonic()-t)
    _write(JOB/"cpu_identity_witness.json",result)
    print(json.dumps(result),flush=True)


def enroll():
    old,stop,rr,replay_sha=original()
    w=JOB/"cpu_identity_witness.json"
    verified=_read(w)
    if not verified["passed"] or verified["reader_sha256"]!=_sha(JOB/"source/train_open_set_v2.py")        or verified["old_replay_sha256"]!=replay_sha:
        raise ValueError("CPU verification not from the actual recovery code")
    p=JOB/"run_plan.json"
    old["mature_s0"]["accepted_replay_plan_sha256"]=PREVIOUS_PLAN
    old["reader_recovery"]=dict(plan_sha256=PREVIOUS_PLAN,stop_sha256=PREVIOUS_STOP,
        replay_sha256=replay_sha,cpu_witness_sha256=_sha(w),already_gpu_s=stop["gpu_hold_s"],
        already_cpu_s=stop["cpu_core_s"]+verified["cpu_core_s"]+4.,
        already_wall_s=stop["wall_s"]+verified["wall_s"]+10.,
        already_disk_bytes=stop["disk_bytes"])
    old["source_files"]={x:_sha(JOB/"source"/x) for x in (*old["source_files"],Path(__file__).name)}
    bind=old["cumulative_gpu_binding"]
    prev=stop["gpu_hold_s"]
    cap=math.floor(min(LIM["gpu_s"]-prev,GPU_TOTAL_S-sum(bind["prior_A_H_s"].values())-prev))
    bind["prior_T_s"]=prev;bind["stage_T_gpu_s"]=cap
    for k in ("train","eval"):
        old["limits"][k]["gpu_s"]=cap
    _write(p,old)
    tag=_sha(p)
    make_spec(JOB,tag)
    row=_read(JOB/"spec.json")
    ctl=runpy.run_path(str(QPY))
    ctl["validate"](row)
    with ctl["state"](Q) as q:
        idx={x["spec"]["id"]:i for i,x in enumerate(q["tasks"])}
        if ID in idx or q["tasks"][idx[PREVIOUS_ID]]["status"]!="done":
            raise ValueError("cannot duplicate or supersede a live T task")
        preceding=[idx[PREVIOUS_ID]]
        for i,x in enumerate(q["tasks"]):
            k=x["spec"]["id"]
            p0=str(x["spec"].get("priority","")).lower()=="p0"
            v1="v2" not in k and any(y in k for y in ("der-native","der-set","der-v1"))
            if x["status"]=="running" or x["status"]=="queued" and (p0 or v1):
                preceding.append(i)
        at=max(preceding)+1
        backup=Q/f"pre-v2-T-reader-{time.time_ns()}.json"
        _write(backup,q)
        q["tasks"].insert(at,dict(spec=row,status="queued",stage=0,added=time.time()))
    q=_read(Q/"state.json")
    i,x=next((i,x) for i,x in enumerate(q["tasks"],1) if x["spec"]["id"]==ID)
    receipt=dict(id=ID,position=i,status=x["status"],queue_paused=q["paused"],
       plan_sha256=tag,spec_sha256=_sha(JOB/"spec.json"),old_T_stop_sha256=PREVIOUS_STOP,
       reuse_S0_receipt_sha256=replay_sha,remaining_T_gpu_s=cap,old_queue_backup=str(backup))
    _write(JOB/"queue-registered.json",receipt)
    print(json.dumps(receipt),flush=True)


if __name__=="__main__":
    q=argparse.ArgumentParser()
    q.add_argument("action",choices=("witness","enroll"))
    {"witness":witness,"enroll":enroll}[q.parse_args().action]()
