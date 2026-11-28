"""Do inference-time observable image features predict where a modality model beats the matching RGB model? (CPU, Historical600)

Per image: gain = (share of GTs with a same-class box at IoU>=.75, top-100 after NMS .70) of model minus the same for RGB E1 (same seed 0).
Features (new this round, none is mean brightness): blur = variance of the Laplacian of the visible image (lower = blurrier),
ir_std (IR contrast), depth_invalid (from the earlier diagnostic table). Spearman rank correlation, 95% interval by resampling whole
reviewed scenes (1000 draws). Quartile means are shown for the blur feature. No fitting, so no leakage; exploratory.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

import dfine_localization as loc
from e05_competition_eval import read_labels, validation_images


def rank(a):
    return np.argsort(np.argsort(a)).astype(float)


def spearman(x, y):
    if np.std(x) == 0 or np.std(y) == 0:
        return 0.0
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


def hit_rate(pred, gts, stems, thr=0.75):
    out = []
    for s in stems:
        gc, gxy = gts[s]
        if len(gc) == 0:
            out.append(np.nan)
            continue
        pc, pxy, _ = pred[s]
        out.append(float((loc.same_class(pc, pxy, gc, gxy).max(0) >= thr).mean()) if len(pc) else 0.0)
    return np.array(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=Path("D:/mmd-data"))
    p.add_argument("--val-list", type=Path, default=Path(".e02-split/multimodal_val_30.txt"))
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--scene-file", type=Path, required=True)
    p.add_argument("--rgb", type=Path, required=True)
    p.add_argument("--model", action="append", required=True, metavar="LABEL=CACHE")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    imgs = validation_images(a.val_list, a.dataset)
    stems = [i.stem for i in imgs]
    truth = {s: read_labels(a.dataset / "labels" / f"{s}.txt")[0] for s in stems}
    gts = {s: (np.array([b.category for b in truth[s]]), np.array([b.xyxy for b in truth[s]], float).reshape(-1, 4)) for s in stems}
    blur = []
    for i in imgs:
        im = Image.open(i).convert("L")
        im = im.resize((640, round(640 * im.height / im.width)), Image.BOX)
        g = np.asarray(im, dtype=np.float64)
        lap = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4 * g[1:-1, 1:-1]
        blur.append(float(lap.var()))
    table = {r["name"].rsplit(".", 1)[0]: r for r in csv.DictReader(open(a.features, encoding="utf-8"))}
    feats = {"blur(Laplacian var)": np.array(blur), "ir_std": np.array([float(table[s]["ir_std"]) for s in stems]),
             "depth_invalid": np.array([float(table[s]["depth_invalid"]) for s in stems]),
             "rgb_grad": np.array([float(table[s]["rgb_grad"]) for s in stems])}
    groups = json.loads(a.scene_file.read_text(encoding="utf-8"))["scene_groups"]
    names = sorted({groups[s] for s in stems})
    sid = np.array([names.index(groups[s]) for s in stems])
    rng = np.random.default_rng(20261128)
    rgb = hit_rate({s: loc.arr(loc.nms(r)) for s, r in loc.read_cache(a.rgb).items()}, gts, stems)
    lines = ["# 多模态可观测特征与模态增益（Historical600，seed 0，CPU，探索性）", "",
             "增益 = 该模型相对同种子 RGB(E1) 的每图 IoU≥0.75 命中率之差。Spearman 相关，95% 区间按场景重采样 1000 次。无拟合，不泄漏。", "",
             "| 模型 | 特征 | ρ | 95% CI |", "|---|---|---:|---|"]
    result = {}
    for item in a.model:
        label, cache = item.split("=", 1)
        hit = hit_rate({s: loc.arr(loc.nms(r)) for s, r in loc.read_cache(Path(cache)).items()}, gts, stems)
        gain = hit - rgb
        ok = ~np.isnan(gain)
        result[label] = {"mean_gain": float(np.nanmean(gain))}
        for fname, f in feats.items():
            rho = spearman(f[ok], gain[ok])
            boots = []
            for _ in range(1000):
                pick = rng.integers(0, len(names), len(names))
                idx = np.concatenate([np.flatnonzero((sid == k) & ok) for k in pick])
                boots.append(spearman(f[idx], gain[idx]))
            lo, hi = np.percentile(boots, [2.5, 97.5])
            result[label][fname] = {"rho": rho, "ci": [float(lo), float(hi)]}
            lines.append(f"| {label} | {fname} | {rho:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
        q = np.digitize(feats["blur(Laplacian var)"], np.percentile(feats["blur(Laplacian var)"], [25, 50, 75]))
        result[label]["blur_quartile_gain_pp"] = [100 * float(np.nanmean(gain[(q == k) & ok])) for k in range(4)]
    lines += ["", "按模糊度四分位（Q1 最模糊）的平均命中率增益（pp）：", "", "| 模型 | Q1 | Q2 | Q3 | Q4 | 总体 |", "|---|---:|---:|---:|---:|---:|"]
    for label, r in result.items():
        lines.append(f"| {label} | " + " | ".join(f"{v:+.2f}" for v in r["blur_quartile_gain_pp"]) + f" | {100 * r['mean_gain']:+.2f} |")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "modality_blur.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (a.out / "modality_blur.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
