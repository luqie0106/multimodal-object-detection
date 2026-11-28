"""Target-region modality diagnostic (CPU, Historical600): per GT, does an IR/Depth model reach IoU>=.75 where RGB E1 (same seed) does not,
and is that predicted by REGION features (box-local contrast, depth validity)? gt_features.csv rows are in label-file order per image.
Spearman rho with scene-resampled 95% CI. Descriptive, no fitting."""
import argparse, csv, json
from pathlib import Path
import numpy as np
import dfine_localization as loc
from e05_competition_eval import read_labels, validation_images
from modality_blur import spearman

def best_iou(pred, gts, stems):
    out = []
    for s in stems:
        gc, gxy = gts[s]
        if len(gc) == 0: continue
        pc, pxy, _ = pred[s]
        out.append(loc.same_class(pc, pxy, gc, gxy).max(0) if len(pc) else np.zeros(len(gc)))
    return np.concatenate(out)

def main():
    p = argparse.ArgumentParser(); p.add_argument("--features", type=Path, required=True); p.add_argument("--scene-file", type=Path, required=True)
    p.add_argument("--rgb", type=Path, required=True); p.add_argument("--model", action="append", required=True); p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(); D = Path("D:/mmd-data")
    stems = [i.stem for i in validation_images(Path(".e02-split/multimodal_val_30.txt"), D)]
    gts = {}
    for s in stems:
        b = read_labels(D / "labels" / f"{s}.txt")[0]
        gts[s] = (np.array([x.category for x in b]), np.array([x.xyxy for x in b], float).reshape(-1, 4))
    rows = {}
    for r in csv.DictReader(open(a.features, encoding="utf-8")): rows.setdefault(r["name"].rsplit(".", 1)[0], []).append(r)
    keep = [s for s in stems if len(gts[s][0])]
    assert all(len(rows[s]) == len(gts[s][0]) for s in keep), "feature rows do not align with labels"
    f = lambda k: np.array([float(r[k]) for s in keep for r in rows[s]])
    eps = 1e-3
    feats = {"ir_contrast": f("ir_contrast"), "rgb_contrast": f("rgb_contrast"), "log(ir/rgb contrast)": np.log((f("ir_contrast") + eps) / (f("rgb_contrast") + eps)),
             "d_core(depth valid)": f("d_core"), "log size": np.log(f("size_px"))}
    scene = json.loads(a.scene_file.read_text(encoding="utf-8"))["scene_groups"]
    names = sorted({scene[s] for s in keep}); sid_img = {n: i for i, n in enumerate(names)}
    sid = np.array([sid_img[scene[s]] for s in keep for _ in rows[s]])
    clean = lambda c: {s: loc.arr(loc.nms(r)) for s, r in loc.read_cache(c).items()}
    rgb = best_iou(clean(a.rgb), gts, stems) >= 0.75
    rng = np.random.default_rng(1); lines = ["| 模型 | 特征 | ρ(特征, 该模型命中而 RGB 未命中 − RGB 命中而该模型未命中) | 95% CI |", "|---|---|---:|---|"]
    for item in a.model:
        label, c = item.split("=", 1)
        gain = (best_iou(clean(Path(c)), gts, stems) >= 0.75).astype(float) - rgb
        lines.append(f"| {label} (净增 {100 * gain.mean():+.2f} pp 命中率) | | | |")
        for k, v in feats.items():
            rho = spearman(v, gain); bs = []
            for _ in range(300):
                pick = rng.integers(0, len(names), len(names)); idx = np.concatenate([np.flatnonzero(sid == q) for q in pick]); bs.append(spearman(v[idx], gain[idx]))
            lo, hi = np.percentile(bs, [2.5, 97.5]); lines.append(f"| | {k} | {rho:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    a.out.write_text("\n".join(lines) + "\n", encoding="utf-8"); print("\n".join(lines))
main()
