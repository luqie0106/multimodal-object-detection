"""R10 Phase 1 CPU scoring (server miniconda python): A-1 whole-640, A0 whole-768, A1 native 768 tiles, and fixed-parameter fusions.

Fixed before looking at results (no search): per-view class-aware NMS 0.70 -> WBF iou 0.75, equal weights, skip < 0.001 -> submit top 100
(same recipe as route2_v10_proxy). Contest scorer (IoU .50-.95, 101-pt AP, <=100 boxes) through dfine_bootstrap.Prepared, which is asserted
equal to score_competition. Size strata use original-pixel areas: area-defined small = w*h < 1024, medium 1024..9216; short-side small = min(w,h) < 32,
medium 32..96. Stratum AP keeps ground truths and predictions whose own box falls in the stratum (a prediction is judged by its predicted size).
Raw tile rows (<name>.raw.json.gz) give tile-boundary statistics: 'internal' = box edge within 2 px of an internal tile boundary, 'border' = the
original image border. A false positive here = no same-class ground truth with IoU >= 0.5 against the mapped (pre-clip) box.
Historical600 only, no Test1000.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

import dfine_localization as loc
from dfine_bootstrap import Prepared
from e05_competition_eval import read_labels, validation_images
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

images = validation_images(a.val_list, a.dataset)
stems = [i.stem for i in images]
truth = {s: read_labels(a.dataset / "labels" / f"{s}.txt")[0] for s in stems}
with gzip.open(a.a1_raw, "rt", encoding="utf-8") as f:
    raw = json.load(f)
size = {s: raw["images"][s]["size"] for s in stems}
fallback = {s for s in stems if raw["images"][s]["fallback"]}
tiled = [s for s in stems if s not in fallback]
print(f"images {len(stems)} tiled {len(tiled)} fallback {len(fallback)}", flush=True)

caches = {"A-1": loc.read_cache(a.a_1), "A0": loc.read_cache(a.a0), "A1": loc.read_cache(a.a1)}
unclean = {k: v for k, v in caches.items()}


def view(cache):
    return {s: loc.nms([b for b in cache[s] if b.confidence > loc.CUT], 0.70) for s in stems}


views = {k: view(v) for k, v in caches.items()}


def fused(names):
    out = {}
    for s in stems:
        rows = fuse([views[n][s] for n in names], 0.75, None)
        out[s] = submit(rows, 0)
    return out


preds = {"A-1": loc.clean_all(caches["A-1"]), "A0": loc.clean_all(caches["A0"]), "A1": loc.clean_all(caches["A1"]),
         "A0+A1": fused(["A0", "A1"]), "A-1+A1": fused(["A-1", "A1"]), "A-1+A0": fused(["A-1", "A0"])}
names = list(preds)
LABELS = ["mAP50-95", "AP50", "AP75", "AP90", "AP95"]
IDX = {"AP50": 0, "AP75": 5, "AP90": 8, "AP95": 9}


def point_of(got):
    return {"mAP50-95": float(got.mean()), **{k: float(got[i]) for k, i in IDX.items()}}


def px_area_short(box, s):
    w, h = size[s]
    return box.xywh[2] * w * box.xywh[3] * h, min(box.xywh[2] * w, box.xywh[3] * h)


STRATA = {
    "area_small": lambda ar, sh: ar < 1024, "area_medium": lambda ar, sh: 1024 <= ar < 9216,
    "short_small": lambda ar, sh: sh < 32, "short_medium": lambda ar, sh: 32 <= sh < 96,
}


def subset(pred, tru, keep_stems, rule=None):
    ps, ts = {}, {}
    for s in keep_stems:
        if rule is None:
            ps[s], ts[s] = pred[s], tru[s]
        else:
            ps[s] = [b for b in pred[s] if rule(*px_area_short(b, s))]
            ts[s] = [b for b in tru[s] if rule(*px_area_short(b, s))]
    return ps, ts


res = {"images": {"all": len(stems), "tiled": len(tiled), "fallback": len(fallback)}, "systems": {}, "strata": {}, "subsets": {}, "pairs": {}}
ones = np.ones(len(stems), np.int64)
prep = {}
for n in names:
    s = loc.score(preds[n], truth)
    prep[n] = Prepared(preds[n], truth, stems)
    got = prep[n].evaluate(ones)
    assert abs(float(got.mean()) - s["mAP"]) < 1e-9, n
    res["systems"][n] = {k: 100 * v for k, v in point_of(got).items()}
    cnt = [len(preds[n][s_]) for s_ in stems]
    res["systems"][n]["boxes_per_image_mean"] = float(np.mean(cnt))
    res["systems"][n]["images_at_100"] = int(sum(c >= 100 for c in cnt))
    print(n, " ".join(f"{k} {res['systems'][n][k]:.2f}" for k in LABELS), flush=True)

# actual-tile vs fallback images, and size strata
for tag, keep in (("tiled_images", tiled), ("fallback_images", sorted(fallback))):
    res["subsets"][tag] = {}
    for n in names:
        ps, ts = subset(preds[n], truth, keep)
        got = Prepared(ps, ts, keep).evaluate(np.ones(len(keep), np.int64))
        res["subsets"][tag][n] = {k: 100 * v for k, v in point_of(got).items()}
for sname, rule in STRATA.items():
    res["strata"][sname] = {}
    for tag, keep in (("all", stems), ("tiled_images", tiled)):
        res["strata"][sname][tag] = {"n_gt": sum(1 for s in keep for b in truth[s] if rule(*px_area_short(b, s)))}
        for n in names:
            ps, ts = subset(preds[n], truth, keep, rule)
            got = Prepared(ps, ts, keep).evaluate(np.ones(len(keep), np.int64))
            res["strata"][sname][tag][n] = {k: 100 * v for k, v in point_of(got).items()}
    print(sname, {n: round(res["strata"][sname]["all"][n]["mAP50-95"], 2) for n in names}, "n_gt", res["strata"][sname]["all"]["n_gt"], flush=True)

# per-GT best IoU, high-IoU coverage by stratum and unique coverage
gts = {s: (np.array([b.category for b in truth[s]]), np.array([b.xyxy for b in truth[s]], float).reshape(-1, 4)) for s in stems}


def best_iou(n):
    out = []
    for s in stems:
        gc, gxy = gts[s]
        if len(gc) == 0:
            out.append(np.zeros(0))
            continue
        c, xy, _ = loc.arr(preds[n][s])
        out.append(loc.same_class(c, xy, gc, gxy).max(0) if len(c) else np.zeros(len(gc)))
    return out


bi = {n: np.concatenate(best_iou(n)) for n in names}
gt_flags = {sn: np.array([rule(*px_area_short(b, s)) for s in stems for b in truth[s]]) for sn, rule in STRATA.items()}
res["coverage"] = {}
for n in names:
    res["coverage"][n] = {"all": {f"iou>={t}": float((bi[n] >= t).mean()) for t in (0.5, 0.75, 0.9)}}
    for sn, m in gt_flags.items():
        res["coverage"][n][sn] = {f"iou>={t}": float((bi[n][m] >= t).mean()) for t in (0.5, 0.75, 0.9)}
PAIRS = [("A1", "A0"), ("A0+A1", "A0"), ("A-1+A1", "A-1"), ("A0+A1", "A-1"), ("A-1+A1", "A0+A1"), ("A1", "A-1")]
res["unique"] = {}
for x, y in PAIRS:
    cx, cy = bi[x], bi[y]
    res["unique"][f"{x}-{y}"] = {"n_gt": int(len(cx)), **{f"{k}_{t}": int(v.sum()) for t, (xm, ym) in
        {"75": (.75, .75), "90": (.9, .9)}.items() for k, v in (("x_only", (cx >= xm) & (cy < ym)), ("y_only", (cx < xm) & (cy >= ym)))}}

# scene-level paired bootstrap (364 scenes, whole scenes resampled)
groups = json.loads(a.scene_file.read_text(encoding="utf-8"))["scene_groups"]
scenes = sorted({groups[s] for s in stems})
sid = np.array([scenes.index(groups[s]) for s in stems])
rng = np.random.default_rng(20261206)
draws = rng.multinomial(len(scenes), np.full(len(scenes), 1 / len(scenes)), size=a.draws)[:, sid]
vals = {n: np.zeros((a.draws, 10)) for n in names}
for d in range(a.draws):
    for n in names:
        vals[n][d] = prep[n].evaluate(draws[d])
    if (d + 1) % 100 == 0:
        print("draw", d + 1, flush=True)
for x, y in PAIRS:
    out = {}
    for k in LABELS:
        va = vals[x].mean(1) if k == "mAP50-95" else vals[x][:, IDX[k]]
        vb = vals[y].mean(1) if k == "mAP50-95" else vals[y][:, IDX[k]]
        delta = 100 * (va - vb)
        lo, hi = np.percentile(delta, [2.5, 97.5])
        out[k] = {"point": res["systems"][x][k] - res["systems"][y][k], "ci": [float(lo), float(hi)]}
    res["pairs"][f"{x}-{y}"] = out
    print(f"{x}-{y}", " ".join(f"{k} {out[k]['point']:+.2f} [{out[k]['ci'][0]:+.2f},{out[k]['ci'][1]:+.2f}]" for k in LABELS), flush=True)

# raw tile statistics: boundary touching and false positives
res["raw_tiles"] = {"fields": raw["fields"], "by_conf": {}}
rows_all = []
for s in tiled:
    w, h = size[s]
    g = gts[s]
    gxy = g[1] * np.array([w, h, w, h]) if len(g[0]) else np.zeros((0, 4))
    for r in raw["images"][s]["rows"]:
        rows_all.append((s, r, gxy, g[0]))
for thr in (0.001, 0.3, 0.5):
    sel = [x for x in rows_all if x[1][2] >= thr]
    inner = np.array([x[1][11] for x in sel], bool)
    border = np.array([x[1][12] for x in sel], bool)
    fp = []
    for s, r, gxy, gc in sel:
        if len(gc) == 0:
            fp.append(True)
            continue
        m = loc.iou_mat(np.array([r[7:11]], float), gxy)[0]
        fp.append(not bool(((gc == r[1]) & (m >= 0.5)).any()))
    fp = np.array(fp, bool)
    per_img = {}
    for (s, r, _, _), i in zip(sel, inner):
        t = per_img.setdefault(s, [0, 0]); t[0] += 1; t[1] += int(i)
    res["raw_tiles"]["by_conf"][str(thr)] = {
        "raw_rows": len(sel), "internal_touch_share": float(inner.mean()), "image_border_touch_share": float(border.mean()),
        "per_image_internal_share_mean": float(np.mean([b / a_ for a_, b in per_img.values()])),
        "fp_rate_internal_touch": float(fp[inner].mean()) if inner.any() else None,
        "fp_rate_not_touching": float(fp[~inner].mean()) if (~inner).any() else None,
        "fp_rate_all": float(fp.mean())}
    print("raw conf>=", thr, json.dumps(res["raw_tiles"]["by_conf"][str(thr)]), flush=True)
res["raw_tiles"]["raw_rows_total"] = sum(len(raw["images"][s]["rows"]) for s in tiled)
res["raw_tiles"]["raw_rows_per_tiled_image"] = res["raw_tiles"]["raw_rows_total"] / len(tiled)
res["raw_tiles"]["merged_per_tiled_image"] = float(np.mean([len(caches["A1"][s]) for s in tiled]))
a.out.mkdir(parents=True, exist_ok=True)
(a.out / "r10_score.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print("DONE", flush=True)
