"""Prepared conditional repair: only consume a completed, sealed e_side_s0 after reporting STOP.

No detector/WBF/load of ECDet candidates or SAM before the prior failure and recovery approval are proven.
"""
import fcntl
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import time
from collections import Counter

import run as R
from sealed import ROOT,RUN,SOURCE,LEFT,ANCHOR,sha,atomic
R.UNIT="mmd-e-side-realhs-20261216a-resume.service"
PRIOR=RUN/"failure.json"
START=RUN/"resume.started"

def take():
    auth=R.rec(SOURCE/"resume-release.json")
    assert auth["original_approval"]==R.PLAN["approval"] and auth["continuation_approval"] == "Sentinel_79047dffdbe08191809ab2d52aa9e6b3","Missing distinct authorized repair release"
    assert auth["failure_sha256"]==sha(PRIOR)
    orig=RUN/"source"
    assert auth["original_source_manifest_sha256"]==sha(orig/"SHA256SUMS")
    sp.run(["sha256sum","-c","--quiet","SHA256SUMS"],cwd=orig,check=True)
    for part in ("geometry.py","run.py","sealed.py","owner-release.json","frozen-plan.json","inputs.json","sam-contracts.json"):
        assert sha(orig/part)==sha(SOURCE/part),f"Unmodified frozen source: {part}"

    prior=R.rec(PRIOR)
    stats=prior["resources"]
    assert prior["status"]=="failed" and set(stats["stages"])=={"anchor","fusion"}
    assert stats["stages"]["anchor"]["exit_code"]==0 and stats["stages"]["fusion"]["exit_code"]!=0
    assert prior["error"]=="RuntimeError('fusion exit 1')" and stats["gpu_lock_seconds"]==0
    assert (RUN/"service.exit_code").read_text().strip()!="0"
    raw=RUN/"e_side_s0.json.gz"
    log=RUN/"fusion.log"
    assert sha(log)==auth["fusion_log_sha256"] and sha(raw)==auth["s0_sha256"]
    s=log.read_text()
    assert "anchor original full WBF and S0 matched 1000" in s and "E-SIDE native swap through RealCredit/NMS90/Top100 1000" in s
    assert "atomic(out/'fusion.json'" in s and "TypeError: Object of type int64 is not JSON serializable" in s
    assert not any((RUN/p).exists() for p in ("fusion.json","sam.json","package.json","complete.json","geometry-cache","delivery"))
    return auth,stats

def recover_fusion_receipt(auth,stats):
    anchor=RUN/"anchor.json"
    assert sha(anchor)==auth["anchor_receipt_sha256"]
    R.need(R.rec(anchor)["anchor_exact"] and R.rec(anchor)["images"]==1000 and R.rec(anchor)["anchor_sha256"]==ANCHOR,"Anchor receipt mismatch")
    donor=ROOT/"runs/production/full-inference-20261213a/ECDetFull"
    assert sha(donor/"report.json")==R.PLAN["ecdet_export_report_sha"]
    assert sha(donor/"candidates.json.gz")==R.PLAN["ecdet_native_sha"]
    assert sha(ROOT/LEFT["zip_hs"])==ANCHOR
    old_path=ROOT/LEFT["s0"]
    assert sha(old_path)==LEFT["s0_sha"]
    with gzip.open(old_path,"rt") as f:old=json.load(f)
    path=RUN/"e_side_s0.json.gz"
    with gzip.open(path,"rt") as f:bank=json.load(f)
    assert type(bank) is dict and len(bank)==1000 and set(bank)==set(old)
    assert (sum(map(len,old.values())),sum(map(len,bank.values())))==(99980,99990)
    assert all(len(v)<=100 and all(len(b)==6 and isinstance(b[0],int) and 0<=b[0]<12 for b in v) for v in bank.values())
    counts=Counter()
    for s,rows in bank.items():
        counts["changed_images"]+=int(rows!=old[s])
        counts["s0_same_geometry_rows"]+=sum((Counter(tuple(x[:5]) for x in rows)&Counter(tuple(x[:5]) for x in old[s])).values())
        counts["s0_identical_rows"]+=sum((Counter(tuple(x) for x in rows)&Counter(tuple(x) for x in old[s])).values())
    assert (counts["changed_images"],counts["s0_same_geometry_rows"],counts["s0_identical_rows"])==(1000,94848,89364)
    assert sha(path)==auth["s0_sha256"]
    plan=R.PLAN
    record=dict(exit_code=0,original_s0_exact_images=1000,same_wbf_pre200_and_c4_bypass=True,
        source_count=26,pool_weight=46.5,design_sha=plan["design_sha"],
        donor_candidate_sha256=plan["ecdet_native_sha"],donor_checkpoint_sha256=plan["ecdet_checkpoint_sha"],
        donor_report_sha256=plan["ecdet_export_report_sha"],native_bypass_coefficients=[4/46.5,4/46.5],
        original_native="Best79",treatment_native="ECDetFull",donor_class_nms=.7,donor_pre_top100=False,
        counts=dict(counts),images=len(bank),boxes=sum(map(len,bank.values())),prediction_sha256=auth["s0_sha256"],
        receipt_recovered=True,coarse_stage_runtime_seconds=stats["stages"]["fusion"]["wall_seconds"],
        exact_proposal_attribution_counts="unavailable: original aggregate scalar values lost when receipt serialization failed; not inferred or rerun",
        original_failure_sha256=auth["failure_sha256"],original_fusion_log_sha256=auth["fusion_log_sha256"],
        anchor_receipt_sha256=sha(RUN/"anchor.json"))
    atomic(RUN/"fusion.json",record)

def main():
    # Parent run.handoff reads the original production authorization, which is independently preserved.
    R.handoff()
    auth,stats=take()
    R.BUDGET_CPU-=stats["cpu_core_seconds"]+0.49
    R.BUDGET_GPU-=stats["gpu_lock_seconds"]
    R.BUDGET_WALL-=stats["service_wall_seconds"]+0.50
    assert R.BUDGET_CPU>0 and R.BUDGET_WALL>0 and R.BUDGET_GPU>0
    assert shutil.disk_usage(RUN).free >= R.BUDGET_DISK+512*2**20, "No production disk margin"
    assert int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024>=8*2**30, "Insufficient host memory margin"
    START.touch(exist_ok=False)
    print("Verifying sealed S0 and original anchor; no WBF or detector rerun",flush=True)
    recover_fusion_receipt(auth,stats)
    with R.LOCK.open("r+") as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        tg=time.monotonic()
        try:
            assert "RTX 5050" in sp.check_output(["nvidia-smi","--id=0","--query-gpu=name","--format=csv,noheader"],text=True,timeout=5)
            assert not sp.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],text=True,timeout=5).strip()
            R.stage("sam",R.SAM,"geometry.py","sam",fd=lk.fileno(),deadline=tg+R.BUDGET_GPU)
        finally:
            fcntl.flock(lk,fcntl.LOCK_UN)
            R.gpu=time.monotonic()-tg
    assert R.gpu<=R.BUDGET_GPU,"GPU lock hard limit"
    R.stage("emit",R.SAM,"geometry.py","emit")
    pkg=R.rec(RUN/"package.json")
    assert pkg["images"]==1000 and pkg["crc_pass"] and pkg["max_rows"]<=100 and pkg["zip_sha256"]==sha(Path(pkg["zip_path"]))
    r=R.resources()
    r["stages"]={**stats["stages"],**r["stages"]}
    for k in ("cpu_core_seconds","gpu_lock_seconds","service_wall_seconds"):r[k]+=stats[k]
    r["cpu_core_seconds"]+=0.49
    r["service_wall_seconds"]+=0.50
    r["memory_peak_bytes"]=max(stats["memory_peak_bytes"],r["memory_peak_bytes"])
    for k in ("cpu_core_seconds","gpu_lock_seconds","service_wall_seconds","disk_bytes"):
        assert r[k]<=R.PLAN[k],k
    atomic(RUN/"complete.json",dict(**pkg,status="complete",anchor_sha256=ANCHOR,anchor_exact=True,
           resources=r,gpu_lock_released=True,no_test_training=True,no_test_tuning=True,
           sam=R.rec(RUN/"sam.json"),fusion=R.rec(RUN/"fusion.json"),receipt_only_continuation=True,
           source_sha256=sha(SOURCE/"SHA256SUMS"),production_release=auth))
    print("Verified original anchor/fusion and completed the sole E-SIDE",pkg["zip_sha256"],flush=True)

if __name__=="__main__":
    try:
        assert __debug__ and not START.exists()
        sp.run(["sha256sum","-c","--quiet","SHA256SUMS"],cwd=SOURCE,check=True)
        main()
    except BaseException as exc:
        if not (RUN/"resume.failure.json").exists():
            atomic(RUN/"resume.failure.json",dict(error=repr(exc),exit_code=1,resources=R.resources()))
        raise

