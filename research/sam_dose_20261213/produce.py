"""Single frozen P13-swap3 + restricted SAM S2 at 33%; offline, no labels."""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from zipfile import ZipFile

root = Path.cwd()
stage = Path(__file__).resolve().parent
out = stage.parent
g1 = root / "runs/research/sam-geometry-20261212/src/research/sam_geometry_20261212"
replay_dir = root / "runs/research/sam-geometry-20261212/strength-47bb080/research/sam_geometry_20261212"
sys.path[:0] = [str(g1), str(replay_dir), str(root)]
import numpy as np
import torch
from PIL import Image
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
import common as C
from extract import extract_image, gpu_guard, sam2_commit
from production_strength import interpolate
from r32_production import text
from r32_cross_package import results_audit
from make_results_zip import write_archive

start = time.monotonic()
plan_path = stage / "frozen.json"
plan = json.loads(plan_path.read_text())
assert plan["production_alphas"] == [.25,.5,.66]
parent = root / plan["parent"]
weights = root / plan["weights"]
id_file = root / "runs/data/mmd-test1000-identity/identity.json"
identity = json.loads(id_file.read_text())
bank_file = parent / "fused_predictions.json.gz"
base_zip = parent / "results.zip"
for p, key in [(weights, "weights_sha"), (C.PROTOCOL, "g1_protocol_sha"),
               (base_zip, "base_zip_sha"), (bank_file, "base_predictions_sha"), (id_file, "identity_sha")]:
    assert C.sha(p) == plan[key], (p, key)
import r15_score as P
import r38_r39_evaluate as E
rows = E.unpack(P.read(bank_file))
ids = {Path(n).stem: n for n in identity["official_visible_ids"]}
assert len(ids) == len(rows) == 1000 and set(ids) == set(rows)
with ZipFile(base_zip) as z:
    assert set(z.namelist()) == {s + ".txt" for s in rows}
    assert all(z.read(s + ".txt") == text(r) for s,r in rows.items())
protocol = C.load_protocol()
ext = protocol["extraction"]
a = argparse.ArgumentParser()
a.add_argument("stage",choices=["extract","emit"])
a=a.parse_args()
cache = out / "geometry-cache"
old33 = root / "runs/production/sam-p13-swap3-33-20261213/delivery/results.zip"
assert C.sha(old33) == plan["sam33_zip_sha256"]
identity_meta = root / "runs/production/full-inference-20261213a/ECDetFull/report.json"
assert C.sha(identity_meta) == plan["dimensions_report_sha256"]
dimensions = json.loads(identity_meta.read_text())["dimensions"]
assert set(dimensions) == set(rows)
if a.stage == "extract":
    assert sam2_commit() == protocol["model"]["commit"]
    lock = gpu_guard(ext["gpu_lock"], ext["min_free_gib"])
    torch.cuda.reset_peak_memory_stats()
    model = build_sam2(protocol["model"]["config"], str(weights), device="cuda")
    predictor = SAM2ImagePredictor(model)
    structure = np.ones((3,3), int) if ext["component_connectivity"] == 8 else None
    cache.mkdir(exist_ok=False)
    prompts=empty=0
    for i,(stem,boxes) in enumerate(rows.items(),1):
        name=ids[stem]
        file=root/"datasets/Test1000"/name
        ref=identity["files"][name]
        assert file.stat().st_size==ref["bytes"] and C.sha(file)==ref["sha256"]
        with Image.open(file) as im:
            size=im.size
            image=np.array(im.convert("RGB"))
        assert list(size)==dimensions[stem]
        fields, t=extract_image(predictor,image,{"base":C.to_pixel(boxes,size)},size,
                                ext["chunk"],ext["stability_offset"],structure)
        C.save_evidence(C.evidence_path(cache,stem),size,fields,t)
        prompts+=int(t["prompts"]); empty+=int((fields["base"]["area"]==0).sum())
        if i%50==0: print(i,"/1000",round(time.monotonic()-start,1),flush=True)
    C.write_json(cache/"receipt.json",{"images":len(rows),"unique_prompts":prompts,"empty_masks":empty,
                 "peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20,
                 "peak_reserved_mib":torch.cuda.max_memory_reserved()/2**20,
                 "sam2_commit":sam2_commit(),"wall_seconds":time.monotonic()-start,
                 "source_sha256":C.sha(__file__),"plan_sha256":C.sha(plan_path),"exit_code":0})
    sys.exit(0)
ex=json.loads((cache/"receipt.json").read_text())
assert ex["exit_code"]==0 and ex["images"]==1000 and ex["source_sha256"]==C.sha(__file__) and ex["plan_sha256"]==C.sha(plan_path)
params=protocol["strategies"]["S2"]
alphas=plan["production_alphas"]
banks={v:{} for v in alphas}
import hashlib
digest=hashlib.sha256()
with ZipFile(old33) as verified:
    for s,b in rows.items():
        size=dimensions[s]
        ev=C.read_evidence(cache,s,{"base":rows},size)["base"]
        digest.update(bytes.fromhex(C.sha(C.evidence_path(cache,s))))
        # Exact 33% byte replay is verified from the newly saved mask geometry.
        assert text(interpolate(b,ev,size,params,33))==verified.read(s+".txt")
        target,_,_=C.apply(b,ev,size,"S2",params)
        for alpha in alphas:
            banks[alpha][s]=[x if x is y else C.Box(x.category,
                  tuple(i+alpha*(j-i) for i,j in zip(x.xywh,y.xywh)),x.confidence) for x,y in zip(b,target)]
delivery=out/"delivery"
delivery.mkdir(exist_ok=False)
for alpha,bank in banks.items():
    tag=f"P13-swap3-SAM{round(alpha*100)}"
    dest=delivery/tag; dest.mkdir()
    path=dest/"results.zip"
    write_archive(bank,path)
    audit=results_audit(path,list(rows))
    with ZipFile(base_zip) as b, ZipFile(path) as z:
        assert z.testzip() is None
        for s in rows:
            name=s+".txt"
            old_lines=[r.split() for r in b.read(name).splitlines()]
            new_lines=[r.split() for r in z.read(name).splitlines()]
            assert len(new_lines)==len(old_lines)
            assert [(r[0],r[5]) for r in old_lines]==[(r[0],r[5]) for r in new_lines]
    report={"recipe":tag,"alpha":alpha,"base_zip_sha256":C.sha(base_zip),
            "sam33_reference_sha256":C.sha(old33),"sam33_all_1000_txt_replayed":True,
            "plan_sha256":C.sha(plan_path),"source_sha256":C.sha(__file__),
            "cache_digest_in_bank_order":digest.hexdigest(),"cache_path":str(cache.relative_to(root)),
            "cache_receipt":ex,"audit":audit,"results_sha256":C.sha(path),
            "rows_class_confidence_order_unchanged":True,"labels_read":False,"submitted":False,"exit_code":0}
    C.write_json(dest/"manifest.json",report)
    print(json.dumps(report),flush=True)
