"""Rebuild only the two verified mature S0 references from the original core.

Run separately with GPU hidden and inherited P2E2/P13E2 replay CPU affinity.
No detector, labels, model fitting, SAM/Agree/HS, competition files or queue.
"""
import argparse
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

CORE = Path("runs/research/mature-replay-20261217a/joint/core.py")
CORE_SHA = "59890746152df9d25786f367b4cd44c51ad08b572ca02e684729448d17a5ebea"
ANCHORS = {
    "P2E2":"144c048edc8a3fc6a792388f67d4cee9efaa34fa4108efcb5139acd34e402388",
    "P13E2":"21a645b25f94d324d23c1e4cb213c709d511d945eae00b23e01967a927876db2",
}
ENDS = {"D":("R28_XFinal","FP32","592ccd9c"),
        "E":("IRX_Train1400_Real","FP32","1eb8c454"),
        "R":("RF_Native_Final","FP16","ba464af6")}


def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):
            h.update(block)
    return h.hexdigest()


def _read(p):
    p=Path(p)
    with (gzip.open if p.suffix==".gz" else open)(p,"rt") as f:
        return json.load(f)


def _record(x):
    return [x.category,*map(float,x.xywh),float(x.confidence)]


def _seal_json(p,data,compressed=False):
    tmp=p.with_name(p.name+".tmp")
    with (gzip.open if compressed else open)(tmp,"xt") as f:
        json.dump(data,f,allow_nan=False,separators=(",",":"))
        f.write("\n")
    tmp.replace(p)


def replay(plan, dest, plan_sha256):
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="" or os.sched_getaffinity(0)!={6}:
        raise ValueError("reuse the original replay CPU affinity and hide GPU")
    if plan.get("evaluation_scope")!="mature_dual_S0" or not plan["sealed"] or not plan["authorization"]:
        raise ValueError("no implicit evaluation authorization")
    upstream=plan["mature_s0"]
    endpoint=upstream["endpoint"]
    if set(endpoint)!=set(ENDS):
        raise ValueError("exactly the three reviewed eligible mature endpoint identities required")
    for k,(eid,prec,weight_pre) in ENDS.items():
        e=endpoint[k]
        if e["endpoint_id"]!=eid or e["native_forward_prec"]!=prec \
           or not e["weights"].startswith(weight_pre) or len(e["weights"])!=64:
            raise ValueError(f"{k}: not the approved mature slot")
    # All three current geometry banks carry the same-forward export seals.
    # The separately exact historical snapshot never lends features.
    slots={"D":"XFinal","E":"ECDet","R":"RF-native-Final"}
    replace=upstream["native_replacements"]
    if set(replace)!=set(slots):
        raise ValueError("the approved new mature endpoint changes exactly three same-weight slots")
    for k,f in replace.items():
        if f["weights"]!=endpoint[k]["weights"] or f["native_forward_prec"]!=ENDS[k][1] \
           or f["slot"]!=slots[k] or f["same_forward_feature_sealed"] is not True or sha(f["path"])!=f["sha256"]:
            raise ValueError(f"{k} is not the approved same-forward FP32 slot")
    if sha(CORE)!=CORE_SHA:
        raise ValueError("pinned mature replay source changed")
    spec=importlib.util.spec_from_file_location("v2_exact_mature_core",CORE)
    core=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    from e05_competition_eval import valid_box
    replacements={}
    for k,f in replace.items():
        doc=_read(f["path"])
        if k in "DR":
            r=[row for row in core.records if row["name"]==slots[k]]
            if len(r)!=1 or r[0]["nms"]!=.7:
                raise ValueError(f"original {slots[k]} native ingress changed")
            # Match the original D/R bank ingress, not E's distinct prefilter.
            replacements[k]=core.take(doc,thr=r[0]["nms"],minp=0.)
        else:
            replacements[k]=core.take(doc,thr=.7,minp=.001)
        if set(replacements[k])!=set(core.stems) or len(replacements[k])!=600:
            raise ValueError(f"{k} does not exactly cover H600")
    if len(core.streams)!=25:
        raise ValueError("incomplete mature 25-stream H600 coverage")
    # Core has already verified the five files via Ev.checked. Record each
    # identity rather than treating a new head or new witness as compatible.
    rc=[sha(core.Ev.checked(core.ROOT,r)) for r in core.spec["heads"]]
    head=hashlib.sha256(json.dumps(rc,separators=(",",":")).encode()).hexdigest()
    result={}
    for pool,anchor in ANCHORS.items():
        old_path=core.DATA/"fixed_pool"/pool/"predictions.json.gz"
        if sha(old_path)!=anchor:
            raise ValueError(f"{pool}: changed old BF16 S0")
        core.switch(pool)
        pp_fixed=core.streams
        indices={k:core.ix["RF" if k=="R" else v] for k,v in slots.items()}
        assert core.ww[indices["D"]]==4. and core.ww[indices["E"]]==2. and core.ww[indices["R"]]==4.
        keep_fingerprint=hashlib.sha256((CORE_SHA+anchor+head+str([
            (n,float(core.ww[i])) for i,(n,_,_) in enumerate(pp_fixed) if i not in indices.values()
        ])).encode()).hexdigest()
        pred, changed = {},0
        for j,stem in enumerate(core.stems):
            if j%50==0:
                core.memcheck()
            pp=[rows[stem] for _,rows,_ in pp_fixed]
            old=core.compose(pp,stem,"REF")["REF"]
            if old!=core.refs[pool][stem]:
                raise ValueError(f"{pool}/{stem}: old BF16 S0 exact replay failure")
            # The other 22 candidates, weights and witnesses are untouched.
            for k,i in indices.items():
                pp[i]=replacements[k][stem]
            fixed=core.compose(pp,stem,"REF")["REF"]
            if len(fixed)>100 or not all(valid_box(b) and b.confidence>=.001 for b in fixed):
                raise ValueError("unusable REF* S0 rows")
            changed+=fixed!=old
            pred[stem]=[_record(x) for x in fixed]
        dest_path=(dest/f"{pool}-REF_star.json.gz").resolve()
        if dest_path.exists():
            raise FileExistsError(dest_path)
        _seal_json(dest_path,pred,compressed=True)
        result[pool]=dict(old_anchor_path=str(old_path),old_anchor_sha256=anchor,
            old_replayed_sha256=anchor,old_anchor_exact=True,exact_equality_images=600,
            same_endpoint_path=str(dest_path),same_endpoint_sha256=sha(dest_path),
            actual_realcredit_sha256=head,realcredit_artifact_shas=rc,marked_D_E_R_endpoint_changed_images=changed,
            nonreplaced_slots_digest=keep_fingerprint,slot_count=25,total_weight=float(core.ww.sum()))
    _seal_json(dest/"mature_s0_replay.json",dict(scope="mature_dual_S0",pools=result,endpoint=endpoint,
               other_slots_and_credit_frozen=True,only_coordinate_endpoint_change="D_E_R_same_forward_native",source_sha=CORE_SHA,
               historical_R_geometry_comparison=replace["R"]["historical_geometry_comparison"],
               plan_sha256=plan_sha256,stems=sorted(core.stems)))


def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument("plan",type=Path)
    ap.add_argument("output",type=Path)
    args=ap.parse_args()
    replay(_read(args.plan),args.output,sha(args.plan))


if __name__=="__main__":
    main()
