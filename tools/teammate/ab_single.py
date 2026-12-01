"""A vs B (RGB vs RGB+IR D-FINE-L, 640, batch 8, seed 0) single-model comparison on Historical600 with the contest scorer (CPU, server).

For every system the candidate cache is cleaned like the contest does (conf > .001, top 100 per image). Reported: mAP50-95 / AP50 / AP75 / AP90 / AP95, per-class AP50-95,
scene-level paired bootstrap of the differences (reviewed scene groups, whole scenes resampled together), per-image IoU>=.75 hit-rate gain by RGB-sharpness quartile
(Laplacian variance of the visible image, 640 px wide) and the ground truths that one model hits at IoU>=.75 / .90 and the other does not.
Historical600 exploratory: the best checkpoints were selected on these 600 images.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

import dfine_localization as loc
from dfine_bootstrap import Prepared
from e05_competition_eval import read_labels, validation_images

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--dataset", type=Path, required=True)
p.add_argument("--val-list", type=Path, required=True)
p.add_argument("--scene-file", type=Path, required=True)
p.add_argument("--system", action="append", required=True, metavar="LABEL=CACHE")
p.add_argument("--pair", action="append", required=True, metavar="X-Y", help="paired difference X minus Y")
p.add_argument("--draws", type=int, default=600)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()

images = validation_images(a.val_list, a.dataset)
stems = [i.stem for i in images]
truth = {s: read_labels(a.dataset / "labels" / f"{s}.txt")[0] for s in stems}
gts = {s: (np.array([b.category for b in truth[s]]), np.array([b.xyxy for b in truth[s]], float).reshape(-1, 4)) for s in stems}
preds = {}
for item in a.system:
    label, path = item.split("=", 1)
    preds[label] = loc.clean_all(loc.read_cache(Path(path)))
names = list(preds)
res = {"systems": {}, "pairs": {}}
LABELS = ["mAP50-95", "AP50", "AP75", "AP90", "AP95"]


def summary(by_iou):
    return {"mAP50-95": float(np.mean([by_iou[f"{t:.2f}"] for t in np.arange(0.5, 0.96, 0.05)])), "AP50": by_iou["0.50"], "AP75": by_iou["0.75"],
            "AP90": by_iou["0.90"], "AP95": by_iou["0.95"]}


prep, point = {}, {}
ones = np.ones(len(stems), np.int64)
for n in names:
    s = loc.score(preds[n], truth)
    prep[n] = Prepared(preds[n], truth, stems)
    got = prep[n].evaluate(ones)
    point[n] = {"mAP50-95": float(got.mean()), "AP50": float(got[0]), "AP75": float(got[5]), "AP90": float(got[8]), "AP95": float(got[9])}
    assert abs(point[n]["mAP50-95"] - s["mAP"]) < 1e-9, n
    res["systems"][n] = {**{k: 100 * v for k, v in point[n].items()}, "per_class": {k: 100 * v for k, v in s["per_class"].items()}}
    print(n, " ".join(f"{k} {100 * point[n][k]:.2f}" for k in LABELS), flush=True)

groups = json.loads(a.scene_file.read_text(encoding="utf-8"))["scene_groups"]
scenes = sorted({groups[s] for s in stems})
sid = np.array([scenes.index(groups[s]) for s in stems])
rng = np.random.default_rng(20261201)
draws = rng.multinomial(len(scenes), np.full(len(scenes), 1 / len(scenes)), size=a.draws)[:, sid]
need = sorted({x for pair in a.pair for x in pair.split("-", 1)} & set(names))
vals = {n: np.zeros((a.draws, 10)) for n in need}
for d in range(a.draws):
    for n in need:
        vals[n][d] = prep[n].evaluate(draws[d])
    if (d + 1) % 100 == 0:
        print("draw", d + 1, flush=True)
IDX = {"AP50": 0, "AP75": 5, "AP90": 8, "AP95": 9}
for pair in a.pair:
    x, y = pair.split("-", 1)
    out = {}
    for k in LABELS:
        va = vals[x].mean(1) if k == "mAP50-95" else vals[x][:, IDX[k]]
        vb = vals[y].mean(1) if k == "mAP50-95" else vals[y][:, IDX[k]]
        delta = 100 * (va - vb)
        lo, hi = np.percentile(delta, [2.5, 97.5])
        out[k] = {"point": 100 * (point[x][k] - point[y][k]), "ci": [float(lo), float(hi)], "p_positive": float((delta > 0).mean())}
    res["pairs"][pair] = out
    print(pair, " ".join(f"{k} {out[k]['point']:+.2f} [{out[k]['ci'][0]:+.2f},{out[k]['ci'][1]:+.2f}]" for k in LABELS), flush=True)

# per-image hit rate at IoU >= .75 and blur strata
sharp = []
for im in images:
    g = Image.open(im).convert("L")
    g = np.asarray(g.resize((640, round(640 * g.height / g.width)), Image.BOX), dtype=np.float64)
    sharp.append(float((g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4 * g[1:-1, 1:-1]).var()))
quart = np.digitize(sharp, np.percentile(sharp, [25, 50, 75]))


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


bi = {n: best_iou(n) for n in names}
res["strata_and_unique"] = {}
for pair in a.pair:
    x, y = pair.split("-", 1)
    per = []
    for s_i in range(len(stems)):
        if len(gts[stems[s_i]][0]):
            per.append(((bi[x][s_i] >= .75).mean() - (bi[y][s_i] >= .75).mean(), quart[s_i]))
    gain = np.array([g for g, _ in per]); qq = np.array([q for _, q in per])
    cx, cy = np.concatenate(bi[x]), np.concatenate(bi[y])
    res["strata_and_unique"][pair] = {
        "hit75_gain_pp_by_sharpness_quartile(Q1=blurriest)": [100 * float(gain[qq == k].mean()) for k in range(4)], "hit75_gain_pp_all": 100 * float(gain.mean()),
        "n_gt": int(len(cx)), "x_only_75": int(((cx >= .75) & (cy < .75)).sum()), "y_only_75": int(((cx < .75) & (cy >= .75)).sum()),
        "x_only_90": int(((cx >= .9) & (cy < .9)).sum()), "y_only_90": int(((cx < .9) & (cy >= .9)).sum())}
    print(pair, json.dumps(res["strata_and_unique"][pair]), flush=True)
a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
print("DONE", flush=True)
