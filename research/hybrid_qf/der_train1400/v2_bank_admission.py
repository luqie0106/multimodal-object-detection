#!/usr/bin/env python3
"""Read-only identity receipt. No model, GT, CUDA, AP, worker mutation, or output to TX."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import resource
import struct
import time
from zipfile import ZipFile, ZIP_STORED

import numpy as np

ROOT = Path("runs/research")
E_PIN = "2ec3187e93e60dc80f1b5a9f586aec4c314714e7b600a6cc0531950ead0220ea"
W = {"D": "00659103c74f26b7fcf16f10e2eb4400d18f80350c67ce6c5664a345d13866a6",
     "E": "4d6a247891b5fdbb8d9916d27ef0c31b3bbe1e0b75b3602d25ef62cd5f495748",
     "R": "debae63b7ca21c4446818547ad22c0ec1416c63d9d2eefeb9bb5d59d4bdc43e0"}
OLD = {"D": "b4c0d2248004e2d2283fe173f4ae51f9c5c5e49850468a0b70a2203c81aaed49",
       "R": "2fe6fe1e26837c173bf11fe2e230bf211cbe3b835218aef07a5c011d6db169ab"}
B_ANN = "3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a"
CAPTURE = "132ed8a37cc5c69137f1e2a18d325a79b417ed06694a86a2a653b2a4c4e157dc"
ORIGINAL_PARTIAL = "62db8101bd65edfbffce41df5bfc63bff48630a8bd18565a1774fc83cd3e5062"
RECOVERY_R = ROOT / "hybrid-qf-dr457-r-only-recovery-20261218a"
BF_PIN = "75abddeb667e48ec0f2065b59aae091b17f530c2e5cbe535092d7d3c433f0ddc"

def sha(path):
    x = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            x.update(b)
    return x.hexdigest()

def load(path):
    return json.loads(path.read_bytes())

def readonly_memmaps(path, names):
    """Use NPZ local ZIP/NPY headers; no member decompression or array hydration."""
    results = {}
    with ZipFile(path) as z, path.open("rb") as f:
        for name in names:
            zi = z.getinfo(name + ".npy")
            assert zi.compress_type == ZIP_STORED and not zi.flag_bits & 1
            f.seek(zi.header_offset)
            tag, _, _, _, _, _, _, _, _, nl, el = struct.unpack("<4s5H3I2H", f.read(30))
            assert tag == b"PK\x03\x04"
            f.seek(nl + el, 1)
            begin = f.tell()
            version = np.lib.format.read_magic(f)
            reader = {(1,0): np.lib.format.read_array_header_1_0,
                      (2,0): np.lib.format.read_array_header_2_0}[version]
            shape, fortran, dtype = reader(f)
            end = f.tell()
            assert not dtype.hasobject and not fortran
            assert zi.file_size == end - begin + int(np.prod(shape)) * dtype.itemsize
            results[name] = np.memmap(path, dtype=dtype, mode="r", offset=end, shape=shape)
    return results

def first_bf_image(path):
    # The first serialized frame as an independent deterministic mismatch witness.
    with path.open("rt") as f:
        head = f.read(131072)
    if not head.startswith('{"rows":{'):
        raise ValueError("old BF16 header changed")
    decoder = json.JSONDecoder()
    stem, off = decoder.raw_decode(head, len('{"rows":{'))
    assert head[off] == ":"
    records, _ = decoder.raw_decode(head, off+1)
    return stem, np.asarray(records, dtype=np.float64)

def e_bank(official, full_sha):
    d = ROOT / "r25-b-mh-20261215"
    src = d / "capture.py"
    fdr = d / "fdr.npz"
    assert sha(src) == CAPTURE and fdr.stat().st_size == 348683888
    receipt = load(d / "capture.json")
    assert receipt["n"] == 700 and receipt["queries"] == 210000
    assert receipt["checkpoint"] == W["E"] and receipt["max_error"] == 0.0
    independently_sha = sha(fdr) if full_sha else None
    if full_sha:
        assert independently_sha == E_PIN
    keys = ("stems", "top_flat", "native", "logits", "hidden", "boxes")
    b = readonly_memmaps(fdr, keys)
    exp = {"stems": (700,), "top_flat": (700,300), "native": (700,300,6),
           "logits": (700,300,12), "hidden": (700,300,256), "boxes": (700,300,4)}
    assert {k:x.shape for k,x in b.items()} == exp
    assert all(b[k].dtype == np.float32 for k in ("native","logits","hidden","boxes"))
    assert b["top_flat"].dtype == np.int32 and b["stems"].dtype.kind in "US"
    stems = [s.decode() if isinstance(s,bytes) else str(s) for s in b["stems"]]
    assert len(set(stems)) == 700 and set(stems) == official
    validate_indices = range(700) if full_sha else [0,1,86,175,349,524,698,699]
    counts = Counter()
    for i in validate_indices:
        fl = b["top_flat"][i].astype(np.int64)
        rows = b["native"][i]
        keep = (rows[:,3] > 0) & (rows[:,4] > 0)
        labels = fl[keep] % 12
        assert ((0 <= fl) & (fl < 3600)).all() and len(np.unique(fl)) == 300
        assert (rows[~keep] == 0).all() and keep.any()
        assert np.array_equal(rows[keep,0], labels)
        assert np.isfinite(rows[keep]).all() and np.isfinite(b["hidden"][i][fl[keep]//12]).all()
        assert np.isfinite(b["logits"][i]).all() and np.isfinite(b["boxes"][i]).all()
        s = rows[keep,5]
        assert ((s > 0) & (s <= 1)).all() and (s[1:] <= s[:-1]).all()
        counts["images"] += 1
        counts["valid_rows"] += int(keep.sum())
        counts["zero_pad_rows"] += int((~keep).sum())
    old = ROOT / "r19-lf-e0-20261215a/inputs/B.json"
    old_receipt = load(old.parent / "receipt.json")
    assert old_receipt["weights"] == W["E"] and old_receipt["raw"]["B"]["sha"] == BF_PIN
    stem, bf = first_bf_image(old)
    fp = b["native"][stems.index(stem)]
    fp = fp[(fp[:,3] > 0) & (fp[:,4] > 0)].astype(np.float64)
    n = min(len(bf),len(fp))
    diff = np.abs(bf[:n] - fp[:n])
    geom = np.max(diff[:,1:5],axis=1)
    assert (len(bf) != len(fp)) or not np.array_equal(bf,fp), "unexpected equality in BF16 mismatch witness"
    return {"fdr_pinned_sha256":E_PIN,"fdr_rehashed_sha256":independently_sha,"source_prec":"FP32/FP32",
            "native_saved_dtype":"float32","hidden_saved_dtype":"float32","images":700,"witness":counts,
            "read_only_BF16_comparison_first_frame":{"rows_fp32":len(fp),"rows_bf16":len(bf),
              "same_rank_exact_rows":int((diff==0).all(1).sum()),"same_rank_class_diff":int((diff[:,0]!=0).sum()),
              "same_rank_geometry_diff":int((geom!=0).sum()),"same_rank_score_diff":int((diff[:,5]!=0).sum()),
              "score_max_abs_rank_witness":float(diff[:,5].max()),"frame_identity_private":True}}

def d_r_bank(official, full_sha):
    nrf = ROOT / "nrf-20261217a"
    dr = ROOT / "hybrid-qf-a-dr457-prep-20261218a"
    prep = load(dr/"prep.json")
    terminal = load(dr/"complete.json") if (dr/"complete.json").exists() else None
    roots = {"D":dr,"R":dr}
    receipts = {"D":terminal,"R":terminal}
    if terminal and terminal["outcome"] == "ENGINEERING_STOP":
        assert terminal["exit_code"] != 0 and set(terminal["certified_exports"]) == {"D"}
        assert sha(dr/"complete.json") == ORIGINAL_PARTIAL
        r_seal = RECOVERY_R/"complete.json"
        r_data = load(r_seal) if r_seal.is_file() else None
        if r_data:
            assert (r_data["outcome"],r_data["exit_code"],r_data["original_receipt_sha256"]) == ("COMPLETE",0,ORIGINAL_PARTIAL)
            assert set(r_data["certified_exports"]) == {"R"}
        roots["R"] = RECOVERY_R
        receipts["R"] = r_data
    elif terminal:
        assert (terminal["outcome"],terminal["exit_code"]) == ("COMPLETE",0)
    if full_sha:
        assert all(receipts.values()), "waiting for both true D/R terminal receipts"
    assert prep["weights"] == {k:W[k] for k in "DR"} and prep["old_banks_sha"] == OLD
    sources, banks = {}, {}
    for k in "DR":
        hist = next(json.loads(l) for l in (nrf/f"export-{k}B.log").read_text().splitlines()
                    if l.startswith('{"kind"'))
        assert hist["weights"] == W[k] and hist["sha256"] == OLD[k] and hist["images"] == 243
        rd = roots[k]; new = rd/f"features-{k}B457.pt"; new_doc = rd/f"export-{k}.json"
        d = {"B243_sealed_receipt_rows":hist["rows"],"B457_available":new.is_file() and new_doc.is_file(),
             "query_storage_dtype":"float16","geometry_storage_dtype":"float64",
             "native_forward_prec":"FP32" if k == "D" else "FP16 autocast"}
        sources[k] = d
        if not d["B457_available"]:
            continue
        r = load(new_doc)
        assert r["images"] == 457 and r["weights"] == W[k] and r["cohort"] == prep["cohort_sha"]
        d["B457_receipt_rows"] = r["rows"]
        if full_sha:
            assert receipts[k]["certified_exports"][k] == r
            d["source_receipt_sha256"] = sha(rd/"complete.json")
            import torch
            torch.set_num_threads(1)
            old = nrf/f"features-{k}B.pt"
            assert sha(old) == OLD[k] and sha(new) == r["sha"]
            a,b = (torch.load(x,map_location="cpu",mmap=True,weights_only=True) for x in (old,new))
            assert len(a) == 243 and len(b) == 457 and a.keys().isdisjoint(b) and set(a)|set(b) == official
            banks[k] = (set(a),set(b))
            for dataset, count in [(a,hist["rows"]), (b,r["rows"])]:
                nr = 0
                for f in dataset.values():
                    g, i, h, l = (f[name] for name in ("rows","query_id","native_feature","native_logits"))
                    z = g.shape[0]; nr += z
                    assert 0 < z <= 300 and g.shape == (z,6) and h.shape == (z,256) and i.shape == (z,)
                    assert g.dtype == torch.float64 and h.dtype == l.dtype == torch.float16
                    assert i.dtype == torch.int64 and i.min() >= 0 and i.max() < 300
                    native_class = g[:,0].to(torch.int64)
                    assert torch.equal(g[:,0], native_class.to(g.dtype))
                    assert int(native_class.min())>=0 and int(native_class.max())<12
                    assert torch.unique(i*12+native_class).numel() == z
                    assert g.isfinite().all() and h.isfinite().all() and l.isfinite().all()
                    assert (g[:,3:5]>0).all() and (g[:,5]>0).all() and (g[:,5]<=1).all()
                    assert (g[1:,5]<=g[:-1,5]).all()
                assert nr == count
    if len(banks) == 2:
        assert banks["D"] == banks["R"]
    return sources, len(banks) == 2

def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    arg = argparse.ArgumentParser(__doc__)
    arg.add_argument("--full-sha",action="store_true",help="Verify full archives/arrays after the frozen #122 receipt; makes fuller disk reads.")
    mode = arg.parse_args()
    start = time.monotonic()
    source = ROOT / "c3r-20261214a/B.json"
    assert sha(source) == B_ANN
    official = {Path(f["file_name"]).stem for f in load(source)["images"]}
    assert len(official) == 700
    dr, all_dr = d_r_bank(official, mode.full_sha)
    if mode.full_sha:
        assert all_dr, "D/R full admission unavailable: wait for genuine DR457 receipt"
    e = e_bank(official, mode.full_sha)
    r = resource.getrusage(resource.RUSAGE_SELF)
    print(json.dumps({"scope":"B700 input identity only; no detector/AP/GT fitting",
        "outcome":"V2_NATIVE_PRECISION_BANKS_VERIFIED" if all_dr else "METADATA_AND_E_WITNESS_ONLY",
        "F_A_E_FP32":e,"D_R":dr,"official_B700_images":700,
        "wall_s":time.monotonic()-start,"cpu_core_s":r.ru_utime+r.ru_stime,
        "max_rss_kib":r.ru_maxrss},indent=2))
if __name__ == "__main__":
    main()
