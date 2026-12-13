"""Production adapter around the frozen N2 extraction, aggregation and SAM33 rule."""
import hashlib
import os
from pathlib import Path
import resource
import sys
import time
from zipfile import ZipFile

start = time.monotonic()
root = Path.cwd()
o = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(root/"runs/research/kiro-sam-n/src-n2/research/kiro/sam_next"),
                str(root/"runs/research/sam-geometry-20261212/src/research/sam_geometry_20261212"), str(root)]
import numpy as np
import aggregate as A
import common as C
import extract as X
import extract_v2 as V
import rule as R
import r15_score as P
import r38_r39_evaluate as E
from make_results_zip import write_archive
from r32_cross_package import results_audit
from r32_production import text

p = P.read(o/"source/freeze.json")
prior = root/"runs/production/historical-sam-consistency-20261213"
assert C.sha(prior/"source/frozen.json") == p["historical_plan_sha256"]
b = P.read(prior/"source/frozen.json")
contracts = P.read(root/"runs/production/historical-sam-agree-20261213/source/frozen.json")["contracts"]
cfg = C.load_protocol()
ext = cfg["extraction"]
assert p["s2"] == R.S2 == {k:cfg["strategies"]["S2"][k] for k in R.S2}
assert C.sha(C.__file__) == b["g1_common_sha256"] and C.sha(C.PROTOCOL) == contracts["protocol_sha"]
for key, m in (("extract", V), ("aggregate", A), ("rule", R)):
    assert C.sha(m.__file__) == p[key+"_sha256"]
weights = root/"weights/sam2.1_hiera_large.pt"
identity_path = root/"runs/data/mmd-test1000-identity/identity.json"
dims_path = root/"runs/production/full-inference-20261213a/ECDetFull/report.json"
assert C.sha(identity_path) == contracts["identity_sha"] and C.sha(dims_path) == contracts["dimensions_sha"]
identity = P.read(identity_path)
ids = {Path(n).stem: n for n in identity["official_visible_ids"]}
dims = P.read(dims_path)["dimensions"]
assert C.sha(b["prompt_bank"]) == b["prompt_sha256"]
rows = E.unpack(P.read(b["prompt_bank"]))
stems = sorted(ids)
assert len(stems) == 1000 and set(stems) == set(dims) == set(rows)
anchor = prior/"delivery"/b["id"]/"results.zip"
assert C.sha(anchor) == p["anchor_zip_sha256"]
base_cache = Path(b["geometry"])
spec = {"intensity": p["alpha"], "groups": "global"}
raw = o/"raw"
ag = o/"aggregated"

def old_evidence(s):
    return C.read_evidence(base_cache, s, {"base": rows}, dims[s])["base"]

def fixed_scores(s, ev):
    q = C.iou_pairs(ev["prompt"], ev["sam"])
    q[ev["area"] == 0] = 1.
    assert np.isfinite(q).all()
    scores = [v.confidence - .20*max(v.confidence - .001, 0.)*(1.-float(np.clip(z,0,1)))
              for v, z in zip(rows[s], q)]
    return scores, sorted(range(len(scores)), key=lambda i: -scores[i])

def ordered(geo, scores, order):
    return [C.Box(geo[i].category, geo[i].xywh, scores[i]) for i in order]

def preflight():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    digest = hashlib.sha256()
    with ZipFile(anchor) as z:
        assert set(z.namelist()) == {s+'.txt' for s in stems}
        for s in rows:  # Original replay digest uses the candidate bank's insertion order.
            ev = old_evidence(s)
            digest.update(bytes.fromhex(C.sha(C.evidence_path(base_cache,s))))
            old_geo, _ = R.apply_rows(rows[s], ev, dims[s], spec)
            assert text(ordered(old_geo, *fixed_scores(s, ev))) == z.read(s+'.txt'), s
    assert digest.hexdigest() == b["geometry_digest"]
    assert C.sha(weights) == contracts["weights_sha"]
    C.write_json(o/"preflight.json", {"images":1000,"anchor_txt_byte_exact":1000,"old_cache_digest":digest.hexdigest(),
                                     "anchor_sha256":C.sha(anchor),"weights_sha256":C.sha(weights),"exit_code":0})

def extract():
    assert P.read(o/"preflight.json")["anchor_txt_byte_exact"] == 1000
    import torch
    from PIL import Image
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    lock = X.gpu_guard(ext["gpu_lock"], ext["min_free_gib"])
    gpu_started = time.monotonic()
    assert X.sam2_commit() == cfg["model"]["commit"]
    predictor = SAM2ImagePredictor(build_sam2(cfg["model"]["config"], str(weights), device="cuda"))
    torch.cuda.reset_peak_memory_stats()
    structure = np.ones((3, 3), int) if ext["component_connectivity"] == 8 else None
    stats = dict(encoded_views=0, decoded_prompts=0, reused_view_prompt_rows=0, original_rows=0)
    raw.mkdir(exist_ok=False)
    for i, s in enumerate(stems, 1):
        name, size = ids[s], tuple(dims[s])
        src = root/"datasets/Test1000"/name
        f = identity["files"][name]
        assert src.stat().st_size == f["bytes"] and C.sha(src) == f["sha256"]
        with Image.open(src) as im:
            assert im.size == size
            rgb = np.asarray(im.convert("RGB"))
        old = old_evidence(s)
        reuse = {tuple(r): j for j,r in enumerate(old["prompt"])}
        stats["original_rows"] += len(old["prompt"])
        def runner(image, prompts, view_size):
            # extract_views calls full first, then mirror and tiles. Only the full image
            # matches the provenance of the historic prompt cache.
            nonlocal call_no
            is_full = call_no == 0
            call_no += 1
            if not is_full:
                fields, elapsed = X.extract_image(predictor,image,prompts,view_size,ext["chunk"],ext["stability_offset"],structure)
                stats["encoded_views"] += 1
                stats["decoded_prompts"] += int(elapsed["prompts"])
                return fields, elapsed
            assert np.array_equal(prompts["base|orig"], old["prompt"])
            missing = {k: np.array([tuple(row) not in reuse for row in arr],dtype=bool)
                       for k,arr in prompts.items()}
            work = {k: arr[missing[k]] for k,arr in prompts.items()}
            if any(len(v) for v in work.values()):
                fresh, elapsed = X.extract_image(predictor,image,work,view_size,ext["chunk"],ext["stability_offset"],structure)
                stats["encoded_views"] += 1
                stats["decoded_prompts"] += int(elapsed["prompts"])
            else:
                fresh, elapsed = {}, dict(encode=0.,decode=0.,prompts=0.,passes=0.)
            fields = {}
            for k, arr in prompts.items():
                mask = missing[k]
                old_ix = [reuse[tuple(row)] for row in arr[~mask]]
                stats["reused_view_prompt_rows"] += len(old_ix)
                d = {"prompt": arr}
                for key in C.FIELDS:
                    if key == "prompt": continue
                    v = old[key]
                    a = np.empty((len(arr), *v.shape[1:]), dtype=v.dtype)
                    a[~mask] = v[old_ix]
                    if mask.any(): a[mask] = fresh[k][key]
                    d[key] = a
                fields[k] = d
            return fields, elapsed
        call_no = 0
        out, timing = V.extract_views(runner, rgb, {"base":old["prompt"]}, size)
        assert all(np.array_equal(out["base"]["base"][k],old[k],equal_nan=True) for k in C.FIELDS)
        V.save(C.evidence_path(raw,s), size, out, timing, C.FIELDS)
        if i % 25 == 0:
            print(f"extract {i}/1000 elapsed={time.monotonic()-gpu_started:.1f}s",flush=True)
    C.write_json(o/"gpu.json", {**stats,"images":1000,"model_commit":X.sam2_commit(),
                 "chunk":ext["chunk"],"precision":"BF16 autocast","lock":ext["gpu_lock"],
                 "stage_wall_s":time.monotonic()-start,"locked_wall_s":time.monotonic()-gpu_started,
                 "peak_reserved_mib":torch.cuda.max_memory_reserved()/2**20,
                 "peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20,"exit_code":0})
    os.close(lock)

def emit():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    gpu = P.read(o/"gpu.json")
    assert gpu["exit_code"] == 0 and gpu["images"] == 1000
    all_rows = {a:{} for a in p["arms"]}
    changes = {a:0 for a in p["arms"]}
    status = np.zeros((len(V.LABELS),4),np.int64)
    for s in stems:
        with np.load(C.evidence_path(raw,s)) as z:
            assert tuple(z["labels"]) == V.LABELS and (int(z["W"]),int(z["H"])) == tuple(dims[s])
            native = {k:z[f"base__{k}"] for k in C.FIELDS}
            est, codes = z["base__est"], z["base__est_status"]
        assert np.array_equal(native["prompt"], C.to_pixel(rows[s],dims[s]))
        assert codes.shape == (len(rows[s]),12) and set(np.unique(codes)) <= {0,1,2,3}
        for c in range(4): status[:,c] += (codes==c).sum(0)
        scores, order = fixed_scores(s,native)
        for a in p["arms"]:
            box, valid = A.aggregate(est,codes,native["area"],a)
            ev = {**native, "sam":box, "area":np.where(valid,native["area"],0)}
            C.save_evidence(C.evidence_path(ag/a,s),dims[s],{"base":ev},{"status0_rows":int(valid.sum())})
            geo, flags = R.apply_rows(rows[s],ev,dims[s],spec)
            all_rows[a][s] = ordered(geo,scores,order)
    out = {}
    with ZipFile(anchor) as old_zip:
        for a in p["arms"]:
            name = b["id"]+"-N2-"+a
            dest = o/"delivery"/name
            dest.mkdir(parents=True,exist_ok=False)
            zip_path = dest/"results.zip"
            write_archive(all_rows[a],zip_path)
            audit = results_audit(zip_path,stems)
            with ZipFile(zip_path) as new:
                for s in stems:
                    x = s+".txt"
                    old_lines = [line.split() for line in old_zip.read(x).splitlines()]
                    new_lines = [line.split() for line in new.read(x).splitlines()]
                    assert len(old_lines) == len(new_lines) and all(
                        (u[0],u[5])==(v[0],v[5]) for u,v in zip(old_lines,new_lines)), (a,s)
                    changes[a] += sum(u[1:5]!=v[1:5] for u,v in zip(old_lines,new_lines))
            out[a] = {"id":name,"zip_sha256":C.sha(zip_path),"changed_coordinates_8dp":changes[a],
                      "members":A.SETS[a][0],"fallback":A.SETS[a][1],"audit":audit,"submitted":False,"online_score":None}
    C.write_json(o/"delivery.json",{"arms":out,"status_counts_by_view":dict(zip(V.LABELS,status.tolist())),
                 "raw_receipt_sha256":C.sha(o/"gpu.json"),"source_sha256":C.sha(__file__),
                 "freeze_sha256":C.sha(o/"source/freeze.json"),"wall_s":time.monotonic()-start,
                 "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                 "test_labels_read":False,"detector_runs":0,"score_changes":0,"exit_code":0})
    print(out,flush=True)

{"preflight":preflight,"extract":extract,"emit":emit}[sys.argv[1]]()
