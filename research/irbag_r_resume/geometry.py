"""Replay original IRX HS, then exact-cache SAM plus the same geometry/Agree20/HS."""
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import hashlib
import json
import os
import sys

import numpy as np
from PIL import Image
from sealed import ROOT, RUN, SOURCE, PRIOR, LEFT, CONTRACTS as c, LIM, sha, atomic
g1=ROOT/"runs/research/sam-geometry-20261212/src/research/sam_geometry_20261212"
strength=ROOT/"runs/research/sam-geometry-20261212/strength-47bb080/research/sam_geometry_20261212"
hg=ROOT/"runs/production/kiro-hg1-20261213a/research/kiro/hedge"
sys.path[:0]=[str(g1),str(strength),str(hg),str(ROOT)]
import common as C
from production_strength import interpolate
from r15_score import read
from r38_r39_evaluate import unpack
from e05_competition_eval import top_predictions, valid_box
from r32_production import text
from make_results_zip import check_archive, write_archive
import hedge as H
_,_,R,_=H.setup(g1)

params=C.load_protocol()
ext=params["extraction"]
IDENTITY=ROOT/"runs/data/mmd-test1000-identity/identity.json"
DIMENSIONS=ROOT/"runs/production/full-inference-20261213a/ECDetFull/report.json"
BASE_S0=ROOT/"runs/production/full-fusion-20261213a/delivery/P13-swap3/fused_predictions.json.gz"
BASE_CACHE=ROOT/"runs/production/sam-dose-20261213/geometry-cache"
CACHE=RUN/"geometry-cache"
hp=H.config()["hedge"]
assert (hp["min_iou_to_primary"],hp["max_iou_to_primary"],hp["lambda"])==(.50,.995,.03)
for p,h in [(IDENTITY,c["identity_sha"]),(DIMENSIONS,c["dimensions_sha"]),
            (Path(C.__file__),c["common_sha"]),(Path(C.PROTOCOL),c["protocol_sha"]),
            (Path(H.__file__),"775c64197222b8f89f104a9245fe2b113b8b663e0d0bf2498b8839ae927ee6b1"),
            (Path(H.PROTOCOL),"a80d70130cd7cfa399927840607e2db9e7a48c54b40d3aa1ee114c8091a5d104"),
            (Path(R.__file__),"07728110597f482daae015675b1d4b11e720c3476010dd3c877feb5a64c494da")]:
    assert sha(p)==h,f"Frozen implementation {p.name}"
identity=read(IDENTITY)
ids={Path(n).stem:n for n in identity["official_visible_ids"]}
dims=read(DIMENSIONS)["dimensions"]
assert len(ids)==1000 and set(ids)==set(dims)

def load_bank(path,digest):
    assert sha(path)==digest,"S0 identity"
    b=unpack(read(path))
    assert set(b)==set(ids)
    return b

def adjusted(boxes,ev,size):
    geometry=interpolate(boxes,ev,size,params["strategies"]["S2"],33)
    q=C.iou_pairs(ev["prompt"],ev["sam"])
    q[ev["area"]==0]=1.
    result=[]
    for box,v in zip(geometry,q):
        s=box.confidence
        u=s-.20*max(s-.001,0)*(1-float(np.clip(v,0,1)))
        # Match the historical Agree20 TXT round trip before consuming HS.
        result.append(C.Box(box.category,box.xywh,u))
    return sorted(result,key=lambda b:-b.confidence)

def do_hs(s0,ev,size,prim):
    ref=R.apply_rows(s0,ev,size,{"intensity":.33,"groups":"global"})[0]
    idx=H.align(ref,prim,tol=1e-8)
    assert idx is not None and len(idx)==len(ref),"Missing HS correspondence"
    extra=H.hedges(prim,H.sam_alt(ev)[idx],size,.03,.50,.995)
    final,flags=H.assemble(prim,extra)
    assert final==top_predictions(prim+extra) and all(valid_box(b) for b in final)
    return final,flags

def replay():
    b=load_bank(ROOT/LEFT["s0"],LEFT["s0_sha"])
    anc=ROOT/LEFT["zip_hs"]
    pure=anc.parent.parent/(anc.parent.name.removesuffix("-HS"))/"results.zip"
    assert sha(anc)==LEFT["zip_sha"]
    rec=read(anc.parent.parent.parent/"complete.json")["arms"]["real"]["agree"]
    assert sha(pure)==rec["results_sha256"]
    prim=check_archive(pure,ids)
    digest=hashlib.sha256()
    with ZipFile(pure) as zbase, ZipFile(anc) as zhs:
        for s,boxes in b.items():
            path=C.evidence_path(ROOT/LEFT["cache"],s)
            for f in (path,path.with_suffix(".agree.npy")):
                digest.update(bytes.fromhex(sha(f)))
            ev=C.read_evidence(ROOT/LEFT["cache"],s,{"base":b},dims[s])["base"]
            assert text(adjusted(boxes,ev,dims[s]))==zbase.read(s+".txt")
            out,_=do_hs(boxes,ev,dims[s],prim[s])
            assert text(out)==zhs.read(s+".txt"),"Baseline HS exact TXT replay"
    assert digest.hexdigest()==LEFT["cache_sha"]
    atomic(RUN/"anchor.json",dict(exit_code=0,anchor_exact=True,images=1000,anchor_sha256=LEFT["zip_sha"],
                                   pre_hs_sha256=rec["results_sha256"],cache_sha256=digest.hexdigest()))

def donor_lookup(s, donors):
    hit={}
    for label,bank,cache in donors:
        ev=C.read_evidence(cache,s,{"base":bank},dims[s])["base"]
        for i,p in enumerate(ev["prompt"]):
            hit.setdefault(tuple(p),(ev,i,label))
    return hit

def donors_verified():
    ds=[]
    p=ROOT/LEFT["detector"]
    owner=p.parents[1]
    old=read(owner/"source/frozen.json")
    receipt=read(owner/"geometry-cache/receipt.json")
    assert receipt["exit_code"]==0 and receipt["plan_sha256"]==sha(owner/"source/frozen.json")
    assert receipt["model_commit"]==params["model"]["commit"]
    assert all(old["contracts"][k]==c[k] for k in ("weights_sha","protocol_sha","identity_sha","dimensions_sha","extract_sha"))
    b=load_bank(ROOT/LEFT["s0"],LEFT["s0_sha"])
    assert read(RUN/"anchor.json")["cache_sha256"]==LEFT["cache_sha"]
    return [("anchor",b,ROOT/LEFT["cache"])]

def partial(b):
    pin=read(SOURCE/"recovery.json")
    old=read(PRIOR/"complete.json")
    assert sha(PRIOR/"complete.json")==pin["prior_sha"] and old["outcome"]=="ENGINEERING_STOP"
    assert old["assets"]["irbag_s0.json.gz"]==read(RUN/"fusion.json")["prediction_sha256"]
    assert len(pin["prefix"])==32 and list(pin["prefix"])==list(ids)[:32]
    for stem,digest in pin["prefix"].items():
        original=C.evidence_path(PRIOR/"geometry-cache",stem)
        assert sha(original)==digest and sha(C.evidence_path(CACHE,stem))==digest
        C.read_evidence(CACHE,stem,{"base":b},dims[stem])
    return pin

def preflight():
    b=load_bank(RUN/"irbag_s0.json.gz",read(RUN/"fusion.json")["prediction_sha256"])
    p=partial(b)
    assert read(RUN/"anchor.json")["anchor_exact"] and read(RUN/"anchor_fusion.json")["original_s0_exact_images"]==1000
    assert sha(ROOT/LEFT["zip_hs"])==LEFT["zip_sha"]
    print("Exact prefix and anchor preserved",len(p["prefix"]),flush=True)

def sam():
    import fcntl
    import torch
    from extract import extract_image,sam2_commit
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    import time
    assert read(RUN/"anchor.json")["anchor_exact"] and read(RUN/"fusion.json")["original_s0_exact_images"]==1000
    b=load_bank(RUN/"irbag_s0.json.gz",read(RUN/"fusion.json")["prediction_sha256"])
    ds=donors_verified()
    weights=ROOT/"weights/sam2.1_hiera_large.pt"
    assert sha(weights)==c["weights_sha"] and sam2_commit()==params["model"]["commit"] and sha(g1/"extract.py")==c["extract_sha"]
    fd=int(os.environ["MMD_GPU_LOCK_FD"])
    assert os.path.samestat(os.fstat(fd),os.stat(ext["gpu_lock"]))
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    free,total=torch.cuda.mem_get_info()
    assert free >= max(ext["min_free_gib"],LIM['reserved']/2**30)*2**30
    torch.cuda.set_per_process_memory_fraction(min(1.0,LIM['reserved']/total))
    torch.cuda.reset_peak_memory_stats()
    p=partial(b)
    assert {x.stem for x in (CACHE/"images").glob("*.npz")}==set(p["prefix"])
    child_deadline=float(os.environ["K_SAM_DEADLINE"])
    extra=LIM["gpu_total_s"]-(read(PRIOR/"complete.json")["limits"]["gpu_total_s"])
    original_deadline=child_deadline-extra
    admission_deadline=child_deadline
    predictor=None
    structure=np.ones((3,3),int) if ext["component_connectivity"]==8 else None
    counts=Counter()
    start=time.monotonic()
    counts.update(reused_images=32,reused_rows=sum(len(b[s]) for s in p["prefix"]))
    for idx,(s,name) in enumerate(list(ids.items())[32:],1):
        assert time.monotonic()<admission_deadline-3, "Accepted SAM deadline"
        size=dims[s]
        lookup=donor_lookup(s,ds)
        prior=next(iter(lookup.values()))[0] if lookup else C.read_evidence(ds[0][2],s,{"base":ds[0][1]},size)["base"]
        points=C.to_pixel(b[s],size)
        missing={k:None for x in points if (k:=tuple(x)) not in lookup}
        if missing:
            if predictor is None:
                predictor=SAM2ImagePredictor(build_sam2(params["model"]["config"],str(weights),device="cuda"))
            file=ROOT/"datasets/Test1000"/name
            ref=identity["files"][name]
            assert file.stat().st_size==ref["bytes"] and sha(file)==ref["sha256"]
            with Image.open(file) as im:
                assert list(im.size)==size
                image=np.array(im.convert("RGB"))
            new,t=extract_image(predictor,image,{"missing":np.array(list(missing),dtype=np.float64)},size,
                                ext["chunk"],ext["stability_offset"],structure)
            for i,k in enumerate(missing):lookup[k]=(new["missing"],i,"new")
            assert int(t["prompts"])==len(missing)
            counts["images_encoded"]+=1
            counts["new_unique_prompts"]+=len(missing)
        aligned=[lookup[tuple(x)] for x in points]
        ev={"prompt":points}
        for field in C.FIELDS:
            if field!="prompt":
                ev[field]=np.array([e[field][j] for e,j,_ in aligned],dtype=prior[field].dtype).reshape((-1,*prior[field].shape[1:]))
        assert (reserve:=torch.cuda.max_memory_reserved())<=LIM['reserved'],"Reserved CUDA memory"
        counts.update("rows_"+src for _,_,src in aligned)
        C.save_evidence(C.evidence_path(CACHE,s),size,{"base":ev},{})
        if idx==32:
            elapsed=time.monotonic()-start
            now=time.monotonic()
            rem=child_deadline-now
            rem_original=original_deadline-now
            projected=elapsed*(968-idx)/idx*1.2+15
            original_pass=projected<rem_original
            admission_deadline=original_deadline if original_pass else child_deadline
            pr=dict(images=idx,elapsed_s=elapsed,remaining_s=rem,remaining_original_s=rem_original,projected_s=projected,
                    original_budget_gate_pass=original_pass,used_extension_for_admission=not original_pass and projected<rem,
                    counts=dict(counts),passed=projected<rem)
            atomic(RUN/"sam_admission.json",pr)
            assert pr["passed"],"SAM projected beyond fixed hard budget"
        if idx%100==0: print("SAM",idx,dict(counts),flush=True)
    atomic(RUN/"sam.json",dict(counts=dict(counts),peak_reserved_bytes=reserve,wall_s=time.monotonic()-start,
                              exit_code=0,model_commit=sam2_commit()))

def emit():
    b=load_bank(RUN/"irbag_s0.json.gz",read(RUN/"fusion.json")["prediction_sha256"])
    result={}
    counts=Counter()
    for s,boxes in b.items():
        ev=C.read_evidence(CACHE,s,{"base":b},dims[s])["base"]
        prim=[C.Box(row.category,tuple(float(f"{x:.8f}") for x in row.xywh),float(f"{row.confidence:.8f}"))
              for row in adjusted(boxes,ev,dims[s])]
        result[s],flags=do_hs(boxes,ev,dims[s],prim)
        counts["hedges_in_top100"]+=sum(flags)
        counts["primaries_displaced"]+=len(prim)-(len(flags)-sum(flags))
    dest=RUN/"delivery"
    dest.mkdir(exist_ok=False)
    tmp=dest/"pending.zip"
    write_archive(result,tmp)
    parsed=check_archive(tmp,ids)
    with ZipFile(tmp) as z:
        assert z.testzip() is None and all(z.read(s+".txt")==text(rows) for s,rows in result.items())
    assert set(parsed)==set(ids) and len(parsed)==1000
    with ZipFile(ROOT/LEFT["zip_hs"]) as original:
        for s,b in parsed.items():
            o=original.read(s+".txt")
            rows0=[x.split() for x in o.splitlines() if x.strip()]
            rows1=[x.split() for x in text(b).splitlines() if x.strip()]
            counts["changed_final_images"]+=int(rows0!=rows1)
            counts["shared_final_class_geometry_rows"]+=sum((Counter(tuple(x[:5]) for x in rows0)&Counter(tuple(x[:5]) for x in rows1)).values())
            counts["shared_final_all_fields_rows"]+=sum((Counter(tuple(x) for x in rows0)&Counter(tuple(x) for x in rows1)).values())
    if not counts["changed_final_images"]:
        tmp.unlink()
        raise RuntimeError("Treatment TXT is identical to the incumbent; no production package.")
    tmp.replace(dest/"results.zip")
    atomic(RUN/"package.json",dict(**counts,exit_code=0,images=1000,classes=12,crc_pass=True,
            zip_path=str(dest/"results.zip"),zip_sha256=sha(dest/"results.zip"),
            boxes=sum(map(len,parsed.values())),max_rows=max(map(len,parsed.values())),submitted=False))

{"preflight":preflight,"sam":sam,"emit":emit}[sys.argv[1]]()
