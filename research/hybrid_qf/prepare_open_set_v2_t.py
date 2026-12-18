"""Build the one approved stage T plan once all real receipts exist.

It never makes a queue mutation. Use the existing queue CLI only after this
returns a validated spec and after checking the running job/production order.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from service_open_set_v2 import APPROVAL, ID, LIM, LOCK, PROTOCOL, SRC, _read, _sha, _write

ROOT=Path.cwd().resolve()
RR=ROOT/"runs/research"
W={"D":"00659103c74f26b7fcf16f10e2eb4400d18f80350c67ce6c5664a345d13866a6",
   "E":"4d6a247891b5fdbb8d9916d27ef0c31b3bbe1e0b75b3602d25ef62cd5f495748",
   "R":"debae63b7ca21c4446818547ad22c0ec1416c63d9d2eefeb9bb5d59d4bdc43e0"}
PRE={"D":"FP32","E":"FP32","R":"FP16"}
MATURE={"D":"R28_XFinal","E":"IRX_Train1400_Real","R":"RF_Native_Final"}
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
    B=receipt["B700"]
    if B["exit_code"]!=0 or set(B["certified_exports"])!={"D","R"}:
        raise ValueError("B457 did not terminally seal both real exports")
    planned={k:dict(coco=str(v),banks={j:[] for j in "DER"}) for k,v in SPLIT.items()}
    seen={}
    e_native=None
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
           or set(doc["sources"])!=set(PRE):
            raise ValueError(f"{s}: changed same-forward export contract")
        for k,x in doc["sources"].items():
            expected=W[k] if s=="A" else x["checkpoint_sha256"]
            identity=None if s=="A" else MATURE[k]
            if x["checkpoint_sha256"]!=expected or x["precision"]!=PRE[k].lower()+"-native" \
               or x["view"]!="native-whole-no-flip" or x["candidate_dtype"]!="float64" \
               or x["split"]!=s or x["kind"]!=k or x["images"]!=doc["images"]:
                raise ValueError(f"{s}/{k}: altered model, provenance or precision")
            if k in "DR" and x["archive_exact_all_images"]!=doc["images"]:
                raise ValueError(f"H/{k}: old mature native geometry not exact")
            add(s,k,_file(x["filename"],manifest.parent),x["sha256"],expected,identity)
            if s=="H":
                endpoint[k]=dict(weights=x["checkpoint_sha256"],endpoint_id=identity,native_forward_prec=PRE[k])
        if s=="H":
            e=doc["sources"]["E"]
            e_native=dict(path=str(_file(e["geometry_file"],manifest.parent)),sha256=e["geometry_sha256"],
                same_forward_feature_sealed=True,weights=endpoint["E"]["weights"],native_forward_prec=PRE["E"])

    for k in "DR":
        cert=B["certified_exports"][k]
        if cert["images"]!=457 or cert["weights"]!=W[k]:
            raise ValueError("B457 export identity or count difference")
        add("B",k,RR/f"nrf-20261217a/features-{k}B.pt",B243[k],W[k])
        add("B",k,path["B700"].parent/f"features-{k}B457.pt",cert["sha"],W[k])
    add("B","E",RR/"r25-b-mh-20261215/fdr.npz",E_R25,W["E"])

    admission=job/"archive_admission.json"
    plan=job/"run_plan.json"
    if admission.exists() or plan.exists():
        raise FileExistsError("preserve preexisting signed plan")
    _write(admission,dict(archives=seen))
    source_files=["train_open_set_v2.py","replay_open_set_v2_mature.py","service_open_set_v2.py",
                  "open_set_v2.py","der_set/setfusion.py","prepare_open_set_v2_t.py"]
    _write(plan,dict(authorization=APPROVAL,protocol=PROTOCOL,sealed=True,
        evaluation_scope="mature_dual_S0",gpu_lock=str(LOCK),service_limits=LIM,
        splits=planned,archive_admission=str(admission),archive_admission_sha256=_sha(admission),
        prerequisite_receipts={k:dict(path=str(v),sha256=_sha(v),outcome="COMPLETE") for k,v in path.items()},
        source_files={f:_sha(SRC/f) for f in source_files},
        scene_manifest=str(ROOT/"runs/val/mmd-r4a-scene-reviewed.json"),
        mature_s0=dict(endpoint=endpoint,native_E=e_native,replay_receipt=str(job/"result/mature_s0_replay.json")),
        training=dict(seed=372,warm_passes=4,fine_passes=8,microbatch=4,warm_lr=3e-4,fine_lr=3e-4,wd=1e-4,clip=1.),
        limits={k:dict(gpu_s=LIM["gpu_s"],reserved_bytes=LIM["reserved"]) for k in ("train","eval")}))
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
