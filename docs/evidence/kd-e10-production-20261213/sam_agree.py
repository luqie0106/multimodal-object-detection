"""One frozen multi-pool SAM33 + Agree20 pass. Run from TX project root."""
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

root=Path.cwd()
source=Path(__file__).resolve().parent
out=source.parent
g1=root/"runs/research/sam-geometry-20261212/src/research/sam_geometry_20261212"
strength=root/"runs/research/sam-geometry-20261212/strength-47bb080/research/sam_geometry_20261212"
sys.path[:0]=[str(g1),str(strength),str(root)]
import numpy as np
from PIL import Image
import common as C
from extract import extract_image,gpu_guard,sam2_commit
from production_strength import interpolate
import r15_score as P
import r38_r39_evaluate as E
from r32_production import text
from r32_cross_package import results_audit
from make_results_zip import write_archive

p=P.read(source/"frozen.json")
c=p["contracts"]
params=C.load_protocol()
ext=params["extraction"]
assert C.sha(C.PROTOCOL)==c["protocol_sha"] and C.sha(C.__file__)==c["common_sha"]
assert (p["alpha"],p["agree"],p["floor"])==(.33,.20,.001)
id_path=root/"runs/data/mmd-test1000-identity/identity.json"
dim_path=root/"runs/production/full-inference-20261213a/ECDetFull/report.json"
assert C.sha(id_path)==c["identity_sha"] and C.sha(dim_path)==c["dimensions_sha"]
identity=P.read(id_path)
ids={Path(n).stem:n for n in identity["official_visible_ids"]}
dims=P.read(dim_path)["dimensions"]
assert len(ids)==1000 and set(ids)==set(dims)
old_cache=root/"runs/production/sam-dose-20261213/geometry-cache"
old_bank_path=root/"runs/production/full-fusion-20261213a/delivery/P13-swap3/fused_predictions.json.gz"
old_zip=root/"runs/production/historical-sam-consistency-20261213/delivery/P13-swap3-SAM33-Agree20/results.zip"
assert C.sha(old_bank_path)==c["old_prompt_sha"] and C.sha(old_zip)==p["anchor"]["results_sha256"]
old=E.unpack(P.read(old_bank_path))

def adjust(boxes,ev,size):
    geometry=interpolate(boxes,ev,size,params["strategies"]["S2"],33)
    q=C.iou_pairs(ev["prompt"],ev["sam"])
    q[ev["area"]==0]=1.
    assert np.isfinite(q).all()
    result=[]
    for b,v in zip(geometry,q):
        s=b.confidence
        u=s-.20*max(s-.001,0)*(1-float(np.clip(v,0,1)))
        result.append(C.Box(b.category,b.xywh,u))
    return sorted(result,key=lambda b:-b.confidence),q

def inputs():
    banks={}
    for name,a in p["arms"].items():
        path=root/a["parent"]
        bank=path/"fused_predictions.json.gz"
        archive=path/"results.zip"
        new_manifest=P.read(path/"manifest.json")
        assert C.sha(bank)==new_manifest["prediction_sha256"] and C.sha(archive)==new_manifest["results_sha256"]
        assert new_manifest["extra_input"]["ema_updates"]==7000
        b=E.unpack(P.read(bank))
        with ZipFile(archive) as z:
            assert len(b)==1000 and set(b)==set(ids) and len(z.namelist())==1000
            assert all(z.read(s+".txt")==text(boxes) for s,boxes in b.items())
        banks[name]=b
    return banks

def preflight():
    inputs()
    digest=hashlib.sha256()
    with ZipFile(old_zip) as z:
        for s,boxes in old.items():
            ev=C.read_evidence(old_cache,s,{"base":old},dims[s])["base"]
            digest.update(bytes.fromhex(C.sha(C.evidence_path(old_cache,s))))
            assert text(adjust(boxes,ev,dims[s])[0])==z.read(s+".txt"),s
    assert digest.hexdigest()==c["old_cache_digest"]
    ref=p["rgb60_anchor"]
    a=p["historical_reuse"][ref["prefix"]]
    assert C.sha(ref["zip"])==ref["sha"] and C.sha(a["bank"])==a["bank_sha"]
    rgb=E.unpack(P.read(a["bank"]))
    with ZipFile(ref["zip"]) as z:
        assert len(z.namelist())==1000
        for s,boxes in rgb.items():
            ev=C.read_evidence(a["cache"],s,{"base":rgb},dims[s])["base"]
            assert text(adjust(boxes,ev,dims[s])[0])==z.read(s+".txt"),s
    C.write_json(out/"preflight.json",dict(anchor_txt_exact=1000,input_txt_exact_per_arm=1000,rgb60_sam33_agree20_exact=1000,
           scope="CPU-only verifies frozen input and exact 61.2% anchor replay",arms=list(p["arms"]),exit_code=0))

def extract():
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    start=time.monotonic()
    assert P.read(out/"preflight.json")["anchor_txt_exact"]==1000
    banks=inputs()
    weights=root/"weights/sam2.1_hiera_large.pt"
    assert C.sha(weights)==c["weights_sha"] and sam2_commit()==params["model"]["commit"]
    lock=gpu_guard(ext["gpu_lock"],ext["min_free_gib"])
    torch.cuda.reset_peak_memory_stats()
    predictor=SAM2ImagePredictor(build_sam2(params["model"]["config"],str(weights),device="cuda"))
    structure=np.ones((3,3),int) if ext["component_connectivity"]==8 else None
    cache=out/"geometry-cache"
    cache.mkdir(exist_ok=False)
    histories={}
    for key,a in p["historical_reuse"].items():
        assert C.sha(a["bank"])==a["bank_sha"]
        histories[key]=E.unpack(P.read(a["bank"]))
    counts={n:Counter() for n in banks}
    sums=Counter()
    for i,(s,name) in enumerate(ids.items(),1):
        size=dims[s]
        prior=C.read_evidence(old_cache,s,{"base":old},size)["base"]
        lookup={tuple(r):(prior,j,"base") for j,r in enumerate(prior["prompt"])}
        for key,bank in histories.items():
            ev=C.read_evidence(p["historical_reuse"][key]["cache"],s,{"base":bank},size)["base"]
            for j,r in enumerate(ev["prompt"]):
                lookup.setdefault(tuple(r),(ev,j,key))
        rows={n:C.to_pixel(b[s],size) for n,b in banks.items()}
        missing={}
        for points in rows.values():
            for r in points:
                k=tuple(r)
                if k not in lookup and k not in missing:
                    missing[k]=len(missing)
        if missing:
            file=root/"datasets/Test1000"/name
            ref=identity["files"][name]
            assert file.stat().st_size==ref["bytes"] and C.sha(file)==ref["sha256"]
            with Image.open(file) as im:
                assert list(im.size)==size
                image=np.array(im.convert("RGB"))
            new,t=extract_image(predictor,image,{"missing":np.array(list(missing),dtype=np.float64)},size,
                            ext["chunk"],ext["stability_offset"],structure)
            fresh=new["missing"]
            assert int(t["prompts"])==len(missing)
            sums["images_encoded"]+=1
            sums["new_unique_prompts"]+=len(missing)
        for n,points in rows.items():
            lru=[lookup.get(tuple(r)) for r in points]
            ev={"prompt":points}
            for key in C.FIELDS:
                if key!="prompt":
                    ev[key]=np.array([j[0][key][j[1]] if j is not None else fresh[key][missing[tuple(r)]]
                              for j,r in zip(lru,points)],dtype=prior[key].dtype).reshape((-1,*prior[key].shape[1:]))
            counts[n]["rows"]+=len(points)
            counts[n]["old_exact_rows"]+=sum(j is not None for j in lru)
            counts[n]["new_rows"]+=sum(j is None for j in lru)
            for hit in lru:
                if hit is not None: sums["reuse_"+hit[2]]+=1
            counts[n]["empty_masks"]+=int((ev["area"]==0).sum())
            ag=C.iou_pairs(ev["prompt"],ev["sam"])
            ag[ev["area"]==0]=1.
            assert np.isfinite(ag).all()
            C.save_evidence(C.evidence_path(cache/n,s),size,{"base":ev},{})
            path=C.evidence_path(cache/n,s)
            # Preserve explicit per-row consistency alongside the original geometry evidence.
            np.save(path.with_suffix(".agree.npy"),ag,allow_pickle=False)
        if i%100==0: print(f"{i}/1000 unique={sums['new_unique_prompts']} elapsed={time.monotonic()-start:.1f}s",flush=True)
    C.write_json(cache/"receipt.json",dict(counts=counts,shared=sums,model_commit=sam2_commit(),
        peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
        wall_seconds=time.monotonic()-start,plan_sha256=C.sha(source/"frozen.json"),exit_code=0))
    os.close(lock)

def emit():
    start=time.monotonic()
    cache=out/"geometry-cache"
    r=P.read(cache/"receipt.json")
    assert r["exit_code"]==0 and r["plan_sha256"]==C.sha(source/"frozen.json")
    for n,b in inputs().items():
        result={}
        cnt=Counter()
        digest=hashlib.sha256()
        for s,boxes in b.items():
            f=C.evidence_path(cache/n,s)
            ev=C.read_evidence(cache/n,s,{"base":b},dims[s])["base"]
            result[s],q=adjust(boxes,ev,dims[s])
            agree=f.with_suffix(".agree.npy")
            assert np.array_equal(np.load(agree,allow_pickle=False),q)
            for path in (f,agree): digest.update(bytes.fromhex(C.sha(path)))
            assert Counter(x.category for x in result[s])==Counter(x.category for x in boxes)
            cnt["changed_score"]+=sum(f"{x.confidence:.8f}"!=f"{y.confidence:.8f}"
                    for x,y in zip(sorted(result[s],key=lambda k:k.confidence),sorted(boxes,key=lambda k:k.confidence)))
        d=out/"delivery"/(n+"-SAM33-Agree20")
        d.mkdir(parents=True,exist_ok=False)
        zpath=d/"results.zip"
        write_archive(result,zpath)
        audit=results_audit(zpath,list(b))
        with ZipFile(zpath) as z:
            assert z.testzip() is None and len(z.namelist())==1000
            assert all(z.read(s+".txt")==text(boxes) for s,boxes in result.items())
        C.write_json(d/"manifest.json",dict(id=d.name,parent=n,parent_zip_sha256=C.sha(Path(p["arms"][n]["parent"])/"results.zip"),
            parent_bank_sha256=C.sha(Path(p["arms"][n]["parent"])/"fused_predictions.json.gz"),parent_online=None,result_score=None,
            sam_alpha=.33,agree_strength=.20,agree_floor=.001,anchor_1000_txt_exact=True,
            plan_sha256=C.sha(source/"frozen.json"),source_sha256=C.sha(__file__),
            cache_sha256=digest.hexdigest(),cache_directory=str((cache/n).relative_to(root)),cache_counts=r["counts"][n],
            results_sha256=C.sha(zpath),audit=audit,emission_elapsed_seconds=time.monotonic()-start,
            labels_read=False,submitted=False,exit_code=0))
        print(d.name,C.sha(zpath),flush=True)

if __name__=="__main__":
    {"preflight":preflight,"extract":extract,"emit":emit}[sys.argv[1]]()
