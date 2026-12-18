"""Build the one approved stage T plan once all real receipts exist.

It never makes a queue mutation. Use the existing queue CLI only after this
returns a validated spec and after checking the running job/production order.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

from service_open_set_v2 import APPROVAL, GPU_TOTAL_S, ID, LIM, LOCK, PROTOCOL, SRC, _read, _sha, _write

ROOT=Path.cwd().resolve()
RR=ROOT/"runs/research"
W={"D":"00659103c74f26b7fcf16f10e2eb4400d18f80350c67ce6c5664a345d13866a6",
   "E":"4d6a247891b5fdbb8d9916d27ef0c31b3bbe1e0b75b3602d25ef62cd5f495748",
   "R":"debae63b7ca21c4446818547ad22c0ec1416c63d9d2eefeb9bb5d59d4bdc43e0"}
PRE={"D":"FP32","E":"FP32","R":"FP16"}
MATURE={"D":"R28_XFinal","E":"IRX_Train1400_Real","R":"RF_Native_Final"}
MATURE_W={
    "D":"592ccd9ca0c2e9bb4d7418f5854584cef18e0416050490514aad0b9271c136ff",
    "E":"1eb8c4543b8855915ea87bd4a901809acdcffc7fb95d0d6aa43d67ccb6ebb826",
    "R":"ba464af687a5f6738c31817462f98e9d407ac4db3390b416a22be0232d313896",
}
B_BASE=RR/"hybrid-qf-a-dr457-prep-20261218a"
B_REPAIR=RR/"hybrid-qf-dr457-r-only-recovery-20261218a"
B_ADMISSION=RR/"v2-train1400-b700-admission-20261218a"
RECOVERY="Sentinel_382906d35a9481919d21da1f91a08d52"
MATURE_R_APPROVAL="Sentinel_facc2030a4008191a922bed087afcb0c"
SLOTS={"D":"XFinal","E":"ECDet","R":"RF-native-Final"}
ENDPOINTS={"D":"D_current_FP32_same_weight","E":"E_FP32_same_weight","R":"locked_R_exact"}
B243={"D":"b4c0d2248004e2d2283fe173f4ae51f9c5c5e49850468a0b70a2203c81aaed49",
      "R":"2fe6fe1e26837c173bf11fe2e230bf211cbe3b835218aef07a5c011d6db169ab"}
E_R25="2ec3187e93e60dc80f1b5a9f586aec4c314714e7b600a6cc0531950ead0220ea"
SPLIT={k:RR/f"c3r-20261214a/{k}.json" for k in "AB"}
SPLIT["H"]=ROOT/"runs/data/mmd-r11-coco/val.json"


def _file(entry, base):
    file=Path(entry)
    return (file if file.is_absolute() else base/file).resolve()


def assemble(job, a, b, h):
    path={"A700":a.resolve().parent.parent/"complete.json","B700":b.resolve(),
          "H600":h.resolve().parent.parent/"complete.json"}
    receipt={k:_read(v) for k,v in path.items()}
    if not all(x["outcome"]=="COMPLETE" for x in receipt.values()):
        raise ValueError("three completely admitted native data cohorts required")
    earlier_gpu_s={k:float(receipt[k]["cumulative_gpu_lock_seconds"]) for k in ("A700","H600")}
    cap_A,cap_H=660.,600.
    if not (0<earlier_gpu_s["A700"]<=cap_A and 0<earlier_gpu_s["H600"]<=cap_H):
        raise ValueError("cumulative A/H actual GPU receipt exceeds the approved interval")
    remaining_t_gpu_s=min(LIM["gpu_s"],math.floor(GPU_TOTAL_S-sum(earlier_gpu_s.values())))
    if remaining_t_gpu_s<=0:
        raise ValueError("no GPU entitlement remains from the owner's 63-minute cumulative cap")
    B=receipt["B700"]
    bp={k:job0/"complete.json" for k,job0 in (("D",B_BASE),("R",B_REPAIR))}
    actual_exits={k:_read(v) for k,v in bp.items()}
    b_id=path["B700"].parent/"identity.json"
    witness=_read(b_id)
    if path["B700"].parent!=B_ADMISSION or B["exit_code"]!=0 or B["identity_sha256"]!=_sha(b_id) \
       or witness["outcome"]!="V2_NATIVE_PRECISION_BANKS_VERIFIED" or witness["official_B700_images"]!=700 \
       or witness["F_A_E_FP32"]["fdr_rehashed_sha256"]!=E_R25:
        raise ValueError("unified B700 true bank identity receipt mismatch")
    if actual_exits["D"]["outcome"]!="ENGINEERING_STOP" or actual_exits["D"]["exit_code"]!=1 \
       or actual_exits["R"]["outcome"]!="COMPLETE" or actual_exits["R"]["exit_code"]!=0 \
       or actual_exits["R"]["original_receipt_sha256"]!=_sha(bp["D"]):
        raise ValueError("B457 recovered export chain not exact")
    b_source={}
    for k,x in actual_exits.items():
        cert=x["certified_exports"][k]
        if set(x["certified_exports"])!={k} or witness["D_R"][k]["source_receipt_sha256"]!=_sha(bp[k]) \
           or witness["D_R"][k]["B457_receipt_rows"]!=cert["rows"] or not witness["D_R"][k]["B457_available"]:
            raise ValueError("B457 individual exact certified export receipt missing")
        b_source[k]=cert
    if b_source["D"]["cohort"]!=b_source["R"]["cohort"]:
        raise ValueError("B457 certified sources differ in cohort")
    planned={k:dict(coco=str(v),banks={j:[] for j in "DER"}) for k,v in SPLIT.items()}
    seen={}
    native_replacements={}
    endpoint={}

    def add(s,k,p,hash_value,weights,identity=None,size=None):
        p=p.resolve()
        if int(p.stat().st_size)==0 or (size is not None and p.stat().st_size!=size) or len(hash_value)!=64:
            raise ValueError(f"{s}/{k}: unresolved seal bytes")
        named=str(p)
        if named in seen:
            raise ValueError("two apparently distinct native banks are the same file")
        seen[named]=dict(kind=k,split=s,weights=weights,native_forward_prec=PRE[k],
                         size=p.stat().st_size,sha256=hash_value,endpoint_id=identity)
        planned[s]["banks"][k].append(dict(path=named,sha256=hash_value))

    for s,k0,manifest in (("A","A700",a.resolve()),("H","H600",h.resolve())):
        doc=_read(manifest)
        rr=receipt[k0]
        if rr["manifest_sha256"]!=_sha(manifest) or rr["exit_code"]!=0:
            raise ValueError(f"{s}: manifest not bound by actual terminal")
        if doc["schema"]!="mmd-v2-same-forward-native-bank-v1" or doc["split"]!=s \
           or doc["images"]!=(700 if s=="A" else 600) or doc["protocol"]!=PROTOCOL \
           or set(doc["sources"])!=set(PRE) or set(rr["qualified_sources"])!=set(PRE) \
           or rr["seal"]!=doc["source_seal"] or doc["recovery_authorization"]!=RECOVERY \
           or doc["native_D_endpoint"]!="same_weight_current_FP32_no_archive_join" \
           or (s=="H" and doc["mature_R_endpoint_approval"]!=MATURE_R_APPROVAL):
            raise ValueError(f"{s}: changed same-forward export contract")
        for k,x in doc["sources"].items():
            expected=(W if s=="A" else MATURE_W)[k]
            identity=None if s=="A" else MATURE[k]
            contract="R_current_FP16_same_weight" if (s,k)==("H","R") else ENDPOINTS[k]
            if x["checkpoint_sha256"]!=expected or x["precision"]!=PRE[k].lower()+"-native" \
               or x["view"]!="native-whole-no-flip" or x["candidate_dtype"]!="float64" \
               or x["split"]!=s or x["kind"]!=k or x["images"]!=doc["images"] \
               or x["slot"]!=(k+"_A" if s=="A" else SLOTS[k]) or x["endpoint_contract"]!=contract \
               or x["same_forward_query_row"] is not True:
                raise ValueError(f"{s}/{k}: altered model, provenance or precision")
            if (s,k)==("A","R"):
                if x["archive_exact_all_images"]!=doc["images"] or x["historical_archive_role"]!="unchanged-exact":
                    raise ValueError(f"{s}/{k}: unchanged native geometry not exact")
            elif x["archive_exact_all_images"] is not None or x["historical_archive_role"]!="separate_anchor_no_feature_join":
                raise ValueError(f"{s}/{k}: old archive used as same-forward rows")
            add(s,k,_file(x["filename"],manifest.parent),x["sha256"],expected,identity)
            if s=="H":
                endpoint[k]=dict(weights=x["checkpoint_sha256"],endpoint_id=identity,native_forward_prec=PRE[k])
                native_replacements[k]=dict(path=str(_file(x["geometry_file"],manifest.parent)),sha256=x["geometry_sha256"],
                   same_forward_feature_sealed=True,weights=endpoint[k]["weights"],native_forward_prec=PRE[k],slot=SLOTS[k])
                if k=="R":
                    compare=x["independent_historical_geometry_comparison"]
                    if compare["images"]!=600 or compare["current_rows"]!=x["rows"]:
                        raise ValueError("mature R independent historical comparison incomplete")
                    native_replacements[k]["historical_geometry_comparison"]=compare

    for k in "DR":
        cert=b_source[k]
        if cert["images"]!=457 or cert["weights"]!=W[k]:
            raise ValueError("B457 export identity or count difference")
        add("B",k,RR/f"nrf-20261217a/features-{k}B.pt",B243[k],W[k])
        add("B",k,bp[k].parent/f"features-{k}B457.pt",cert["sha"],W[k])
    add("B","E",RR/"r25-b-mh-20261215/fdr.npz",E_R25,W["E"])

    admission=job/"archive_admission.json"
    plan=job/"run_plan.json"
    if admission.exists() or plan.exists():
        raise FileExistsError("preserve preexisting signed plan")
    _write(admission,dict(archives=seen))
    source_files=["train_open_set_v2.py","replay_open_set_v2_mature.py","service_open_set_v2.py",
                  "open_set_v2.py","der_set/setfusion.py","prepare_open_set_v2_t.py"]
    receipts={k:dict(path=str(v),sha256=_sha(v),outcome=receipt[k]["outcome"]) for k,v in path.items()}
    receipts.update({f"B457_{k}":dict(path=str(v),sha256=_sha(v),outcome=actual_exits[k]["outcome"]) for k,v in bp.items()})
    _write(plan,dict(authorization=APPROVAL,recovery_authorization=RECOVERY,
        mature_R_endpoint_approval=MATURE_R_APPROVAL,protocol=PROTOCOL,sealed=True,
        evaluation_scope="mature_dual_S0",gpu_lock=str(LOCK),service_limits=LIM,
        cumulative_gpu_binding=dict(cap_s=GPU_TOTAL_S,prior_A_H_s=earlier_gpu_s,stage_T_gpu_s=remaining_t_gpu_s),
        splits=planned,archive_admission=str(admission),archive_admission_sha256=_sha(admission),
        prerequisite_receipts=receipts,
        source_files={f:_sha(SRC/f) for f in source_files},
        scene_manifest=str(ROOT/"runs/val/mmd-r4a-scene-reviewed.json"),
        mature_s0=dict(endpoint=endpoint,native_replacements=native_replacements,replay_receipt=str(job/"result/mature_s0_replay.json")),
        training=dict(seed=372,warm_passes=4,fine_passes=8,microbatch=4,warm_lr=3e-4,fine_lr=3e-4,wd=1e-4,clip=1.),
        limits={k:dict(gpu_s=remaining_t_gpu_s,reserved_bytes=LIM["reserved"]) for k in ("train","eval")}))
    subprocess.run([sys.executable,"-Bu",str(SRC/"service_open_set_v2.py"),
                    "freeze",str(job),_sha(plan)],check=True)
    print(json.dumps(dict(id=ID,spec=str(job/"spec.json"),spec_sha256=_sha(job/"spec.json"),
                          plan_sha256=_sha(plan),queued=False)))


if __name__=="__main__":
    t=argparse.ArgumentParser(__doc__)
    t.add_argument("job",type=Path)
    t.add_argument("--a",type=Path,required=True)
    t.add_argument("--b",type=Path,required=True)
    t.add_argument("--h",type=Path,required=True)
    q=t.parse_args()
    assemble(q.job.resolve(),q.a,q.b,q.h)
