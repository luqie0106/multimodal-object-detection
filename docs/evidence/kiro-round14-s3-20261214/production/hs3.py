"""Single offline HS3 production. Keep the HG1 production ZIP precision and tie order.
S3.cmd_produce reassembles primaries in S0 order; here only the HS mask source changes.
"""
import fcntl, json, os, sys, time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile
import numpy as np

root=Path.cwd()
out=Path(__file__).resolve().parent.parent
p=root/"runs/research/kiro-round14-s3-20261213a"
prod=root/"runs/production"
g1=Path(os.environ["SAMG1"])
s0=prod/"full-fusion-20261213a/delivery/P13-swap3/fused_predictions.json.gz"
package=prod/"historical-sam-consistency-20261213/delivery/P13-swap3-SAM33-Agree20/results.zip"
hs=prod/"kiro-hg1-20261213a/delivery/P13-swap3-SAM33-Agree20-HS/results.zip"
e2=prod/"sam-dose-20261213/geometry-cache"
e3=out/"geometry-cache"
irx=prod/"irx-fixed-20261214b"
images=root/"datasets/Test1000/visible"
source=(out/"source/PROD_COMMIT").read_text().strip()
sys.path.insert(0,str(p/"research/kiro/sam3"))
import s3 as S
G=S.G
C,V,R,B=G.setup(g1)
import r15_score as P
import r38_r39_evaluate as E
hp=S.config()["hedge"]
params=hp["lambda"],hp["min_iou_to_primary"],hp["max_iou_to_primary"]
assert params==(.03,.5,.995)
pin=P.read(root/"runs/research/kiro-s3/evidence/config.json")
assert C.sha(S.__file__)==pin["s3_sha256"] and C.sha(S.PROTOCOL)==pin["protocol_sha256"]
assert pin["checkpoint_sha256"]=="9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"
assert C.sha(G.__file__)=="775c64197222b8f89f104a9245fe2b113b8b663e0d0bf2498b8839ae927ee6b1"
assert C.sha(R.__file__)=="07728110597f482daae015675b1d4b11e720c3476010dd3c877feb5a64c494da"
inputs=dict(s0=C.sha(s0),ref=C.sha(package),hs=C.sha(hs))
assert inputs==dict(s0="1536903f2f77b5f666da2b650ec664fae8b478cb54f1d6d46b89966b355417c7",
                    ref="d05dc4d4adef491d44f687dcb5e2a7b679e654a889246cefd35f0779a6c20f62",
                    hs="ddd8b273b3ff76f8f998a9e189de15573fba55bca66bb7937d7aa146cda0dcda")


def extract():
    import torch
    import extract as X
    import subprocess
    prior=P.read(irx/"complete.json")
    assert prior["exit_code"]==0 and prior["status"]=="complete" and len(prior["packages"])==4
    q=P.read(root/"runs/ops/training-queue/state.json")
    prev=next(t for t in q["tasks"] if t["spec"]["id"]==irx.name)
    assert prev["status"]=="done" and prev["exit_code"]==0
    assert P.read(out/"preflight.json")["hs_txt_exact"]==1000
    assert "RTX 5050" in subprocess.check_output(["nvidia-smi","--id=0","--query-gpu=name","--format=csv,noheader"],text=True)
    assert not subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],text=True).strip()
    def inherited_guard(path,min_free_gib):
        fd=int(os.environ["MMD_GPU_LOCK_FD"])
        assert os.path.samestat(os.fstat(fd),os.stat(path))
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert torch.cuda.mem_get_info()[0]>=min_free_gib*2**30
        return fd
    X.gpu_guard=inherited_guard
    # concepts() runs only after geometry has been decoded and is unused by HS3.
    S.concepts=lambda *args,**kwargs:{}
    stamp=time.monotonic()
    checkpoint=Path(os.environ["SAM3_CKPT"])
    native_build=S.build
    def pinned_build(path,device):
        assert P.read(e3/"config.json")["checkpoint_sha256"]==pin["checkpoint_sha256"]
        return native_build(path,device)
    S.build=pinned_build
    S.cmd_extract(SimpleNamespace(root=root,samg1=g1,rows=s0,images=images,source_name="base",
        stage="test1000",out=e3,device="cuda",precision="bf16",gpu_lock=None,min_free_gib=None,checkpoint=checkpoint))
    rc=P.read(e3/"stage-test1000.json")
    assert rc["images"]==1000 and rc["gpu_lock_held"] and rc["exit_code"]==0
    rc.pop("stems")
    rc.update(wall_s_including_load=time.monotonic()-stamp,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        concepts_run=False,concept_detection_passes=0,scope="SAM3 PVS geometry only; no PCS fields")
    C.write_json(out/"gpu.json",rc)


def produce(preflight):
    from make_results_zip import check_archive,write_archive
    from r32_cross_package import results_audit
    from r32_production import text
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    start=time.monotonic()
    frozen=E.unpack(P.read(s0))
    stems=sorted(frozen)
    prim=check_archive(package,stems)
    identity=root/"runs/data/mmd-test1000-identity/identity.json"
    assert C.sha(identity)=="247dc78ba0ae15b9653ab25dec60cef3ef8b2efdd58acbc272852609dd971931"
    official=P.read(identity)
    by_stem={Path(n).stem:n for n in official["official_visible_ids"]}
    assert len(by_stem)==1000 and sorted(by_stem)==stems
    if preflight:
        assert {str(f.relative_to(images.parent)) for f in images.iterdir() if f.suffix in (".png",".jpg",".jpeg")}==set(by_stem.values())
    counts=Counter()
    output={}
    with ZipFile(hs) as old, ZipFile(package) as original:
        for s in stems:
            with np.load(C.evidence_path(e2,s)) as z:
                size=int(z["W"]),int(z["H"])
            sam2=C.read_evidence(e2,s,{"base":frozen},size)["base"]
            ref=R.apply_rows(frozen[s],sam2,size,{"intensity":.33,"groups":"global"})[0]
            idx=G.align(ref,prim[s],tol=1e-8)
            assert idx is not None and len(idx)==len(ref)
            if preflight:
                assert C.sha(images.parent/by_stem[s])==official["files"][by_stem[s]]["sha256"]
                evidence=sam2
            else:
                evidence=C.read_evidence(e3,s,{"base":frozen},size)["base"]
                with np.load(C.evidence_path(e3,s)) as z:
                    assert z["t__tracker_resolution"]==1008 and not any(k.startswith("pcs__") for k in z.files)
                    counts["unique_prompts"]+=int(z["t__prompts"])
                ok=evidence["area"]>0
                assert np.isfinite(evidence["sam"][ok]).all() and np.isfinite(evidence["iou_pred"]).all()
                counts["positive_masks"]+=int(ok.sum())
            # Exact HG1 producer: do NOT reconstruct primary coordinates or reorder score ties.
            extra=G.hedges(prim[s],G.sam_alt(evidence)[idx],size,*params)
            pred,flags=G.assemble(prim[s],extra,100)
            kept=[b for b,f in zip(pred,flags) if not f]
            assert kept==prim[s][:len(kept)] and len(pred)<=100
            assert text(kept).splitlines()==original.read(s+".txt").splitlines()[:len(kept)]
            if preflight:
                assert text(pred)==old.read(s+".txt"),s
            counts.update(primaries=len(prim[s]),hedges_built=len(extra),hedges_in_top100=sum(flags),
                primaries_displaced=len(prim[s])-len(kept),images_with_hedges=int(any(flags)),
                retained_primaries=len(kept),archive_boxes=len(pred))
            output[s]=pred
    if preflight:
        assert (counts["hedges_in_top100"],counts["primaries_displaced"])==(5424,5402)
        C.write_json(out/"preflight.json",dict(hs_txt_exact=1000,counts=counts,inputs=inputs,source=source,
            test_images_verified=1000,elapsed_s=time.monotonic()-start,labels_read=False,exit_code=0))
        print("Original HG1 HS 1000 TXT exactly replayed.",flush=True)
        return
    gpu=P.read(out/"gpu.json")
    assert counts["positive_masks"]>0 and counts["archive_boxes"]==counts["primaries"]-counts["primaries_displaced"]+counts["hedges_in_top100"]
    target=out/"delivery/P13-swap3-SAM33-Agree20-HS3"
    target.mkdir(parents=True,exist_ok=False)
    E.save_bank(target/"predictions.json.gz",output)
    archive=target/"results.zip"
    write_archive(output,archive)
    audit=results_audit(archive,stems)
    assert audit["boxes"]==counts["archive_boxes"]
    with ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist())==1000
        assert all(z.read(s+".txt")==text(output[s]) for s in stems)
    job=P.read(out/"job/extract.result.json")
    assert job["exit_code"]==0
    rc=dict(status="complete",arm="HS3",results_zip=str(archive),results_zip_sha256=C.sha(archive),zip_bytes=archive.stat().st_size,
        images=1000,counts=counts,crc_ok=True,audit=audit,inputs_sha256=inputs,source=source,source_sha256=C.sha(__file__),
        pins=(p/"pin.txt").read_text().splitlines()[:2],gpu=gpu,gpu_stage_seconds=job["finished"]-job["started"],
        preflight=P.read(out/"preflight.json"),iou_window=list(params[1:]),lambda_hedge=params[0],
        receipt_scope="Original HG1 producer using frozen eight-decimal REF rows and stable tie order. HS3 only replaces SAM2.1 raw alternate by SAM3 raw alternate aligned via S0. No PCS, no HSD.",
        reused=dict(detector_images=1000,sam2_images=1000,s0_rows=counts["primaries"],ref_rows=counts["primaries"]),
        detector_forwards=0,sam2_forwards=0,rows_changed=0,retained_primary_txt_exact=True,sam3_cache=str(e3),
        sam2_cache=str(e2),ref_path=str(package),s0_path=str(s0),cpu_assembly_s=time.monotonic()-start,
        labels_read=False,submitted=False,online_score=None,exit_code=0)
    C.write_json(target/"receipt.json",rc)
    C.write_json(out/"complete.json",rc)
    print(archive,rc["results_zip_sha256"],counts,flush=True)


if __name__=="__main__":
    action=sys.argv[1]
    assert __debug__ and action in ("preflight","extract","emit")
    if action=="extract":
        extract()
    else:
        produce(action=="preflight")
