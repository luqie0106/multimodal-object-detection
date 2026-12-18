"""One native+GUIDANCE Test1000 export; frozen B2; no label or training path."""
import fcntl
import gzip
import json
import math
import os
from pathlib import Path
import sys
import time

from sealed import ROOT, RUN, CONTRACTS, LIM, atomic, read, sha

IDENT = ROOT / "runs/data/mmd-test1000-identity/identity.json"
TEST = ROOT / "datasets/Test1000"
OLD_GUIDES = ROOT / "runs/production/r25-a-b1t-realhs-20261215"
OLD_DENSE = ROOT / "runs/production/dense1400-combos-realhs-20261217a/native"
B2 = ROOT / "runs/research/hybrid-qf-b2-20261218a/src"
QF = ROOT / "runs/research/qf-detr-20261217a/src"
HELP = ROOT / "runs/research/hybrid-qf-b2-guidance-h600-prep-20261218a"
CK = "3bf95f4ecb9bbb246d15d86327c722045d16b6c7e49a269c677162f46303669c"
DENSE = "cd1ac78325ac1179583565c111bae5a23468daef5369c4aa0835ab30b5a95d1a"
GUIDES = {
    "E": ("F", "4d6a247891b5fdbb8d9916d27ef0c31b3bbe1e0b75b3602d25ef62cd5f495748",
          "4825e837865d1178d66e4bf5888f77af35362a09541b732ee97562c5863c57cd"),
    "R": ("R", "debae63b7ca21c4446818547ad22c0ec1416c63d9d2eefeb9bb5d59d4bdc43e0",
          "44137273e8f65569e603e5dc4fe6c63d309c8f60d16cf6a422bd7acb6c957a0b"),
    "D": ("D", "00659103c74f26b7fcf16f10e2eb4400d18f80350c67ce6c5664a345d13866a6",
          "a5e4c945d7178ad74947debd91a58986f64b1598f361d1d04cf34ce2d6f7f98a"),
}
SOURCE_PINS = {
    QF / "qf.py": "5eb2f7f461c777af6d6e2eb6a9fa00f42fac5dd6e8f9cd3903d1864259cecac4",
    B2 / "stage_b2.py": "69805ec44322d9c519ed5e4402e2aacf3c906abceed4f646b67af4151fa15d84",
    B2 / "eval_b2.py": "51540db4a48d4d7a10356cb00ef97d46f665d28476a92e53fb3077c0cdfac0e8",
    HELP / "guidance_only.py": "e63ab64f625ba3158a0f1b739be9b07acc0351e517ffc551ff3213cdfc413622",
}


def checked(path, pin):
    assert sha(path) == pin, ("asset identity", path.name)
    return path


def load_rows(path, pin, keys, declared):
    with gzip.open(checked(path, pin), "rt") as f:
        out = json.load(f)
    assert out.keys() == keys and sum(map(len, out.values())) == declared, ("coverage", path.name)
    # File hash is the identity certificate; the producers already validate rows.
    # Check only the bounds on a source that could violate future interfaces.
    assert all(0 < len(v) <= 300 for v in out.values())
    return out


def checked_inputs():
    ident = read(checked(IDENT, CONTRACTS["identity_sha"]))
    names = ident["official_visible_ids"]
    keys = [Path(n).stem for n in names]
    assert len(keys) == len(set(keys)) == 1000
    dims = read(checked(ROOT / "runs/production/full-inference-20261213a/ECDetFull/report.json",
                        CONTRACTS["dimensions_sha"]))["dimensions"]
    dense = read(OLD_DENSE / "report.json")
    assert dense["split"] == "Test1000" and dense["images"] == 1000
    assert dense["checkpoint_sha256"] == CK and dense["candidate_sha256"] == DENSE
    assert dense["identity_sha256"] == CONTRACTS["identity_sha"] and dense["dimensions"] == dims
    assert dense["ema_used"] and dense["ema_updates"] == 35000 and dense["labels_read"] is False
    assert dense["candidate_contract"]["input_size"] == [1024, 1024] and not dense["candidate_contract"]["nms"]
    out = dict(DENSE=load_rows(OLD_DENSE / "candidates.json.gz", DENSE, set(keys), dense["rows_total"]))
    for family, (tag, endpoint, pin) in GUIDES.items():
        rec = read(OLD_GUIDES / (tag + ".json"))
        assert (rec["checkpoint_sha"], rec["native_sha"]) == (endpoint, pin)
        assert rec["test_manifest_sha"] == CONTRACTS["identity_sha"] and rec["images"] == 1000
        assert rec["nms_at_export"] is False and rec["consumes_test_annotation"] is False
        out[family] = load_rows(OLD_GUIDES / (tag + "-native.json.gz"), pin, set(keys), rec["rows"])
    return ident, names, dims, out


def write_gzip(path, obj):
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "xt", compresslevel=2, encoding="utf-8") as stream:
        json.dump(obj, stream, separators=(",", ":"), allow_nan=False)
        stream.write("\n")
    tmp.replace(path)


def novel_pairs(n, g):
    exact = {tuple(row) for row in n}
    geos = {row[:5] for row in exact}
    seen, new = set(), set()
    out, stats = [], {"retained_exact": 0, "score_only": 0}
    for i, row in enumerate(g):
        z = tuple(row)
        if z in exact:
            stats["retained_exact"] += 1
            seen.add(z)
        elif z[:5] in geos:
            stats["score_only"] += 1
        else:
            assert z[:5] not in new, "ambiguous duplicate novel geometry"
            assert len(row) == 6 and row[0] == int(row[0]) and 0 <= row[0] < 12
            assert all(math.isfinite(x) for x in row) and row[3] > 0 and row[4] > 0 and .001 <= row[5] <= 1
            new.add(z[:5])
            out.append([i, row])
    stats["original_absent_from_guidance"] = len(exact - seen)
    return out, stats


def export():
    from collections import Counter

    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    deadline = float(os.environ["K_STAGE_DEADLINE"])
    fd = int(os.environ["MMD_GPU_LOCK_FD"])
    lock = ROOT / "runs/ops/mmd-next-stage-20261209.gpu.lock"
    assert os.path.samestat(os.fstat(fd), lock.stat())
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for p, h in SOURCE_PINS.items():
        checked(p, h)
    ident, files, dims, banks = checked_inputs()
    sys.path[:0] = [str(HELP), str(B2), str(QF), str(ROOT)]
    import torch
    import qf
    import stage_b2
    import eval_b2
    from guidance_only import geometry_guide
    from PIL import Image

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    gpu = torch.cuda.get_device_properties(0)
    assert torch.cuda.device_count() == 1 and "5050" in gpu.name
    torch.cuda.set_per_process_memory_fraction(min(1., LIM["native_reserved"] / gpu.total_memory))
    torch.cuda.reset_peak_memory_stats()
    assert qf.PINS[qf.CK] == CK
    model, post, tf = qf.load("cuda")
    from ecdet_adapter import native_to_rows, nms_top100

    n_all, g_all, b_all = {}, {}, {}
    stats = Counter()
    start = time.monotonic()
    with torch.no_grad():
        for i, file in enumerate(files, 1):
            name = Path(file)
            assert name.parts == ("visible", name.name)
            s = name.stem
            p = (TEST / name).resolve(strict=True)
            assert p.parent == (TEST / "visible").resolve()
            meta = ident["files"][name.as_posix()]
            assert p.stat().st_size == meta["bytes"] and sha(p) == meta["sha256"], ("Test1000 identity", i)
            w, h = dims[s]
            frame = dict(width=w, height=h, file_name=name.name)
            guide = geometry_guide({k: banks[k][s] for k in GUIDES}, "cuda")
            with Image.open(p) as im:
                assert im.size == (w, h)
                x = tf(im.convert("RGB")).unsqueeze(0).to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                native, aux = stage_b2.frozen_branches(model, x, guide)
            z = {k: native[k].float() for k in ("pred_logits", "pred_boxes")}
            r = post(z, torch.tensor([[w, h]], dtype=torch.float32, device="cuda"))[0]
            raw = native_to_rows(r, w, h)
            assert raw == banks["DENSE"][s], ("exact Dense pre-NMS parity class/geometry/score/order", i, s)
            n = nms_top100([row for row in raw if row[5] >= .001], torch)
            extra = eval_b2.prediction_rows(qf, post, frame, aux["boxes"], aux["logits"])
            g = eval_b2.union(n, extra)
            assert len(n) <= 100 and len(g) <= 100
            novel, item_stats = novel_pairs(n, g)
            stats.update(item_stats)
            stats.update(new_rows=len(novel), active_images=int(bool(novel)))
            n_all[s], g_all[s], b_all[s] = n, g, novel
            assert torch.cuda.max_memory_reserved() <= LIM["native_reserved"]
            if i == 8:
                t8 = time.monotonic()
            if i == 32:
                remain = deadline - time.monotonic()
                projected = (time.monotonic() - t8) * (len(files) - i) * 1.2 / 24 + 12
                atomic(RUN / "native_admission.json", dict(images=i, exact_raw=i, tested_all_fields=True,
                       pass_margin=projected < remain, remaining_seconds=remain, projected_seconds=projected))
                assert projected < remain, "B2 4-minute projection"
            assert time.monotonic() + 5 < deadline, "B2 remaining GPU lock"
            if i % 100 == 0:
                print("B2_NATIVE_EXACT", i, flush=True)
    assert n_all.keys() == g_all.keys() == b_all.keys()
    result = RUN / "b2_pair.json.gz"
    write_gzip(result, dict(NATIVE=n_all, GUIDANCE=g_all, provenance=dict(parent=CK, identity=CONTRACTS["identity_sha"],
               source={k: v[-1] for k, v in GUIDES.items()}, native_witness=DENSE, learned_head=False)))
    reserve = RUN / "b2_strict_reserve.json.gz"
    write_gzip(reserve, dict(guidance_sha=sha(result), rows=b_all))
    atomic(RUN / "reserve-receipt.json", dict(images=len(n_all), exact_raw=len(n_all), test_labels_read=False,
           pair_sha=sha(result), reserve_sha=sha(reserve), count=dict(stats),
           parent=CK, native_test_sha=DENSE, guide_shas={k: v[-1] for k, v in GUIDES.items()}, learned_head=False,
           cuda_reserved=torch.cuda.max_memory_reserved(), elapsed_seconds=time.monotonic()-start))


if __name__ == "__main__":
    export()
