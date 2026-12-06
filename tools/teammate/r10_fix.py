"""R10 corrected re-score (server CPU python). Reuses the existing A-1 / A0 / A1 caches and the 991,800 raw tile rows; no GPU, no new inference.

Fixes over r10_score.py (which is kept unchanged as the historical record):
 1. fallback images (A1 == reused A0) get no extra slice vote: A0+A1 is A0 alone on them, A-1+A1 is A-1 alone (tile_geometry.merge_without_fallback);
    the fallback cache sidecar contract (checkpoint, size, holdout, image list, candidate hash) is verified first and any mismatch raises.
 2. standard COCO-style area-stratified AP with ignore handling (area_ap.py), stated next to the old own-size-filter numbers.
 3. fixed boundary controls on the raw rows (no threshold search; association IoU 0.5 is the usual COCO match threshold, margin 2 px is the R2 definition):
      B0 all rows (current)            B1 drop an internal-boundary-touching row only if a same-class row from ANOTHER window that does not
                                          touch an internal boundary overlaps it (IoU >= .5): the complete version exists, so the cut one is redundant
      B2 drop every internal-touching row (crude ablation / upper bound on what boundary handling can do; not a production candidate)
 4. stage-wise loss of ground-truth coverage: raw rows -> cross-window NMS -> top-300 cache -> final top-100 after fusion.
Historical600 only, no Test1000.
"""

import argparse
import gzip
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

import area_ap
import dfine_localization as loc
import tile_geometry as tg
from dfine_bootstrap import Prepared
from e05_competition_eval import Box, read_labels, validation_images
from postproc_eval import fuse, submit

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--dataset", type=Path, required=True)
p.add_argument("--val-list", type=Path, required=True)
p.add_argument("--scene-file", type=Path, required=True)
p.add_argument("--a-1", type=Path, required=True)
p.add_argument("--a0", type=Path, required=True)
p.add_argument("--a1", type=Path, required=True)
p.add_argument("--a1-raw", type=Path, required=True)
p.add_argument("--draws", type=int, default=600)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def sidecar(path):
    return json.loads(Path(str(path)[:-len(".gz")] if str(path).endswith(".gz") else path).read_text(encoding="utf-8"))


# ---- contract checks (fail loudly) ----
s_a0, s_a1, s_am1 = sidecar(a.a0), sidecar(a.a1), sidecar(a.a_1)
tg.check_fallback_contract(s_a0, {"checkpoint_sha256": s_a1["checkpoint_sha256"], "imgsz": s_a1["tile"], "holdout_sha256": s_a1["holdout_sha256"],
                                  "image_list_sha256": s_a1["image_list_sha256"], "candidate_sha256": digest(a.a0)})
assert s_a1["fallback_source"].endswith(Path(a.a0).name) and digest(a.a0) == s_a0["candidate_sha256"]
assert s_am1["checkpoint_sha256"] == s_a1["checkpoint_sha256"] and s_am1["holdout_sha256"] == s_a1["holdout_sha256"], "A-1 is a different checkpoint/holdout"
assert digest(a.a1) == s_a1["candidate_sha256"] and digest(a.a1_raw) == s_a1["raw_sha256"]
print("contract ok: A-1/A0/A1 share checkpoint", s_a1["checkpoint_sha256"][:12], "holdout", s_a1["holdout_sha256"][:12], flush=True)

images = validation_images(a.val_list, a.dataset)
stems = [i.stem for i in images]
truth = {s: read_labels(a.dataset / "labels" / f"{s}.txt")[0] for s in stems}
with gzip.open(a.a1_raw, "rt", encoding="utf-8") as f:
    raw = json.load(f)
size = {s: tuple(raw["images"][s]["size"]) for s in stems}
fallback = {s for s in stems if raw["images"][s]["fallback"]}
tiled = [s for s in stems if s not in fallback]
assert len(fallback) == s_a1["fallback_images"] == 49

caches = {k: loc.read_cache(v) for k, v in (("A-1", a.a_1), ("A0", a.a0), ("A1", a.a1))}


def view(cache):
    return {s: loc.nms([b for b in cache[s] if b.confidence > loc.CUT], 0.70) for s in stems}


def fused(views, names):
    return {s: submit(fuse([views[n][s] for n in names], 0.75, None), 0) for s in stems}


# ---- boundary controls from raw rows ----
def rows_to_boxes(rows, w, h, mode):
    if mode != "B0":
        arr = np.array([r[7:11] for r in rows], float)
        lab = np.array([r[1] for r in rows])
        tile = np.array([r[0] for r in rows])
        inner = np.array([r[11] for r in rows], bool)
        keep = np.ones(len(rows), bool)
        if mode == "B2":
            keep = ~inner
        else:  # B1
            comp = ~inner
            m = loc.iou_mat(arr[inner], arr[comp]) if inner.any() and comp.any() else None
            if m is not None:
                ok = (m >= 0.5) & (lab[inner][:, None] == lab[comp][None, :]) & (tile[inner][:, None] != tile[comp][None, :])
                keep[np.where(inner)[0][ok.any(1)]] = False
        rows = [r for r, k in zip(rows, keep) if k]
    out = []
    for r in rows:
        x1, y1, x2, y2 = (min(w, max(0.0, r[7])), min(h, max(0.0, r[8])), min(w, max(0.0, r[9])), min(h, max(0.0, r[10])))
        if x2 > x1 and y2 > y1:
            out.append(Box(r[1], ((x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h), r[2]))
    return out


def variant(mode, stage="top300"):
    out = {}
    for s in stems:
        if s in fallback:
            out[s] = caches["A0"][s]
            continue
        w, h = size[s]
        boxes = rows_to_boxes(raw["images"][s]["rows"], w, h, mode)
        if stage == "nms":
            out[s] = loc.nms([b for b in boxes if b.confidence > loc.CUT], 0.70)
        else:
            out[s] = sorted(loc.nms([b for b in boxes if b.confidence > loc.CUT], 0.70), key=lambda b: -b.confidence)[:300]
    return out


for mode in ("B0", "B1", "B2"):
    caches["A1" + mode] = variant(mode)
    n = sum(len(v) for v in caches["A1" + mode].values())
    print(mode, "merged boxes", n, flush=True)
views = {k: view(v) for k, v in caches.items()}
for_final = {"A-1": loc.clean_all(caches["A-1"]), "A0": loc.clean_all(caches["A0"]), "A1": loc.clean_all(caches["A1"])}
preds = dict(for_final)
base_of = {"A0+A1": "A0", "A-1+A1": "A-1"}
for tag, key in (("", "A1"), ("[B0raw]", "A1B0"), ("[B1]", "A1B1"), ("[B2]", "A1B2")):
    if tag:
        preds["A1" + tag] = loc.clean_all(caches[key])
    for combo in ("A0+A1", "A-1+A1"):
        names = [combo.split("+")[0], key]
        naive = fused(views, names)
        preds[combo + tag + ("" if tag else "[fixed]")] = tg.merge_without_fallback(fused(views, [base_of[combo]]) if False else
            {s: submit(fuse([views[base_of[combo]][s]], 0.75, None), 0) for s in stems}, naive, fallback)
        if not tag:
            preds[combo + "[naive]"] = naive  # the historical (double-voting) numbers, kept for comparison
names = list(preds)
LABELS = ["mAP50-95", "AP50", "AP75", "AP90", "AP95"]
IDX = {"AP50": 0, "AP75": 5, "AP90": 8, "AP95": 9}
res = {"contract": {"checkpoint_sha256": s_a1["checkpoint_sha256"], "fallback_images": len(fallback)}, "systems": {}, "std_area": {}, "pairs": {}}
ones = np.ones(len(stems), np.int64)
prep = {}
for n in names:
    prep[n] = Prepared(preds[n], truth, stems)
    got = prep[n].evaluate(ones)
    res["systems"][n] = {"mAP50-95": 100 * float(got.mean()), **{k: 100 * float(got[i]) for k, i in IDX.items()}}
    print(n, " ".join(f"{k} {res['systems'][n][k]:.2f}" for k in LABELS), flush=True)

# regression: fallback images identical to the base arm in the fixed fusions
for combo, base in base_of.items():
    ref = {s: submit(fuse([views[base][s]], 0.75, None), 0) for s in fallback}
    assert all(preds[combo + "[fixed]"][s] == ref[s] for s in fallback), combo
res["fallback_regression_ok"] = True

# ---- standard area-stratified AP ----
STD = ["A-1", "A0", "A1", "A0+A1[fixed]", "A-1+A1[fixed]", "A1[B1]", "A1[B2]", "A0+A1[B1]", "A0+A1[B2]"]
for n in STD:
    res["std_area"][n] = {}
    for ar in ("all", "small", "medium", "large"):
        r = area_ap.evaluate(preds[n], truth, size, ar)
        res["std_area"][n][ar] = {"mAP50-95": 100 * r["mAP50-95"], "AP75": 100 * r["by_iou"]["0.75"], "AP90": 100 * r["by_iou"]["0.90"], "n_gt": r["n_gt"]}
    print("std", n, {k: round(v["mAP50-95"], 2) for k, v in res["std_area"][n].items()}, flush=True)

# ---- stage-wise GT coverage (IoU>=.75, same class, tiled images only) ----
gts = {s: (np.array([b.category for b in truth[s]]), np.array([b.xyxy for b in truth[s]], float).reshape(-1, 4)) for s in tiled}


def coverage(boxes_by_stem, thr=0.75):
    hit = tot = 0
    for s in tiled:
        gc, gxy = gts[s]
        if not len(gc):
            continue
        c, xy, _ = loc.arr(boxes_by_stem[s])
        hit += int((loc.same_class(c, xy, gc, gxy).max(0) >= thr).sum()) if len(c) else 0
        tot += len(gc)
    return hit, tot


raw_boxes = {}
for s in tiled:
    w, h = size[s]
    raw_boxes[s] = [Box(r[1], ((r[7] + r[9]) / 2 / w, (r[8] + r[10]) / 2 / h, (r[9] - r[7]) / w, (r[10] - r[8]) / h), r[2])
                    for r in raw["images"][s]["rows"] if r[9] > r[7] and r[10] > r[8]]
stages = {"raw_rows(all 6 windows, unclipped)": raw_boxes, "after_cross_window_NMS": variant("B0", "nms"), "after_top300 (A1 cache)": caches["A1"],
          "final_top100 A0+A1[fixed]": preds["A0+A1[fixed]"], "final_top100 A0": preds["A0"]}
res["gt_coverage_iou75_tiled_images"] = {}
for k, v in stages.items():
    hit, tot = coverage(v)
    res["gt_coverage_iou75_tiled_images"][k] = {"hit": hit, "n_gt": tot, "rate": hit / tot}
    print("coverage", k, hit, tot, round(hit / tot, 4), flush=True)

# ---- touching vs non-touching: error rate and localization on raw rows ----
cat = {"internal_touch": [], "border_only": [], "interior": []}
for s in tiled:
    gc, gxy = gts[s]
    for r in raw["images"][s]["rows"]:
        if r[2] < 0.3:
            continue
        iou = 0.0
        if len(gc):
            m = loc.iou_mat(np.array([r[7:11]], float), gxy * np.array([*size[s], *size[s]]))[0]
            m = np.where(gc == r[1], m, 0.0)
            iou = float(m.max())
        cat["internal_touch" if r[11] else "border_only" if r[12] else "interior"].append(iou)
res["touch_quality_conf_ge_0.3"] = {k: {"rows": len(v), "fp_rate_iou_lt_.5": float(np.mean(np.array(v) < 0.5)), "mean_iou_of_tp": float(np.mean([x for x in v if x >= 0.5])),
                                       "share_iou_ge_.75": float(np.mean(np.array(v) >= 0.75))} for k, v in cat.items()}
print(json.dumps(res["touch_quality_conf_ge_0.3"]), flush=True)

# ---- scene bootstrap for the fixed / control arms ----
groups = json.loads(a.scene_file.read_text(encoding="utf-8"))["scene_groups"]
scenes = sorted({groups[s] for s in stems})
sid = np.array([scenes.index(groups[s]) for s in stems])
rng = np.random.default_rng(20261206)
draws = rng.multinomial(len(scenes), np.full(len(scenes), 1 / len(scenes)), size=a.draws)[:, sid]
PAIRS = [("A0+A1[fixed]", "A0"), ("A0+A1[naive]", "A0"), ("A-1+A1[fixed]", "A-1"), ("A0+A1[B1]", "A0"), ("A0+A1[B2]", "A0"), ("A1[B1]", "A1"), ("A1[B2]", "A1")]
need = sorted({x for pr in PAIRS for x in pr})
vals = {n: np.zeros((a.draws, 10)) for n in need}
for d in range(a.draws):
    for n in need:
        vals[n][d] = prep[n].evaluate(draws[d])
for x, y in PAIRS:
    out = {}
    for k in LABELS:
        va = vals[x].mean(1) if k == "mAP50-95" else vals[x][:, IDX[k]]
        vb = vals[y].mean(1) if k == "mAP50-95" else vals[y][:, IDX[k]]
        lo, hi = np.percentile(100 * (va - vb), [2.5, 97.5])
        out[k] = {"point": res["systems"][x][k] - res["systems"][y][k], "ci": [float(lo), float(hi)]}
    res["pairs"][f"{x}-{y}"] = out
    print(f"{x}-{y}", " ".join(f"{k} {out[k]['point']:+.2f} [{out[k]['ci'][0]:+.2f},{out[k]['ci'][1]:+.2f}]" for k in LABELS), flush=True)
a.out.mkdir(parents=True, exist_ok=True)
(a.out / "r10_fix.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print("DONE", flush=True)
