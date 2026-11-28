"""Localization-quality-aware rescoring of the strong baseline with cross-model agreement features (CPU, Historical600).

Question: do the other models' boxes tell us which baseline boxes are well localized, so that re-ranking by predicted quality lifts
mAP50-95 (the contest metric, all IoU thresholds) and not just AP90?

Design (everything fixed before looking at results; no search):
  * unit = one box of the F1+RT4 Top-100 archive; target = mean over the ten IoU thresholds of "one-to-one matched" (the contest TP label)
  * feature set A (calibration only): baseline confidence, within-image rank, class, log area, aspect
  * feature set B = A + per-source agreement (best same-class IoU, that box's confidence, number of source boxes with IoU>=0.5) for the
    sources listed by --source (D-FINE seeds, RT views, YOLO RGB); source boxes are class-aware NMS .70 first
  * model: sklearn HistGradientBoostingRegressor, fixed hyper-parameters, 5-fold GroupKFold over reviewed SCENES (364 scenes), 3 fold
    assignments (shuffles of the scene order); out-of-fold predictions only. Rescored confidence = q (mode "q") or sqrt(conf*q) (mode "geo").
  * B - A isolates the value of cross-model agreement; A alone is the calibration control (the captain's R9-B found calibration alone helps).
Source models that selected a checkpoint on these 600 images (D-FINE best) are NOT used; only last / fixed-recipe views are.
Nothing here uses Test1000; the 600 images are the same holdout the members were selected on, so all gains stay exploratory.
"""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

import dfine_localization as loc
from e05_competition_eval import IOU_THRESHOLDS, read_labels, validation_images


def write_zip(preds, path):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for stem, rows in preds.items():
            z.writestr(f"{stem}.txt", "".join(f"{b.category} {b.xywh[0]:.8f} {b.xywh[1]:.8f} {b.xywh[2]:.8f} {b.xywh[3]:.8f} "
                                              f"{b.confidence:.8f}\n" for b in rows))


def labels_for(pc, pxy, gc, gxy):
    """Mean over thresholds of the contest's greedy one-to-one match flag, boxes in the given (confidence) order."""
    out = np.zeros(len(pc))
    if len(pc) == 0 or len(gc) == 0:
        return out
    m = loc.same_class(pc, pxy, gc, gxy)
    for thr in IOU_THRESHOLDS:
        used = np.zeros(len(gc), bool)
        for i in range(len(pc)):
            cand = np.where(used, -1.0, m[i])
            j = int(np.argmax(cand))
            if cand[j] >= thr:
                used[j] = True
                out[i] += 1
    return out / len(IOU_THRESHOLDS)


def features(stem_rows, sources, use_sources):
    c, xy, s = loc.arr(stem_rows)
    n = len(c)
    wh = np.clip(xy[:, 2:] - xy[:, :2], 1e-6, None) if n else np.zeros((0, 2))
    cols = [s, np.arange(n) / 100.0, c.astype(float), np.log(wh[:, 0] * wh[:, 1]) if n else s, np.log(wh[:, 0] / wh[:, 1]) if n else s]
    if use_sources:
        for src in sources:
            sc, sxy, ss = src
            if n and len(sc):
                m = loc.same_class(c, xy, sc, sxy)
                best = m.argmax(1)
                cols += [m.max(1), np.where(m.max(1) > 0, ss[best], 0.0), (m >= 0.5).sum(1).astype(float)]
            else:
                cols += [np.zeros(n)] * 3
    return np.stack(cols, 1) if n else np.zeros((0, len(cols)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("D:/mmd-data"))
    parser.add_argument("--val-list", type=Path, default=Path(".e02-split/multimodal_val_30.txt"))
    parser.add_argument("--base-zip", type=Path, required=True, help="Top-100 archive (.zip of txt) or prediction cache (.json.gz)")
    parser.add_argument("--expect", type=float, default=loc.EXPECT["base"], help="mAP the base must reproduce (fraction)")
    parser.add_argument("--scene-file", type=Path, required=True)
    parser.add_argument("--source", action="append", default=[], metavar="LABEL=CACHE")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--folds", type=int, default=3, help="number of scene-fold shuffles (default 3)")
    args = parser.parse_args()
    images = validation_images(args.val_list, args.dataset)
    stems = [p.stem for p in images]
    truth = {s: read_labels(args.dataset / "labels" / f"{s}.txt")[0] for s in stems}
    gts = {s: (np.array([b.category for b in truth[s]]), np.array([b.xyxy for b in truth[s]], float).reshape(-1, 4)) for s in stems}
    base = loc.read_cache(args.base_zip) if str(args.base_zip).endswith(".gz") else loc.read_zip(args.base_zip)
    b = loc.score(base, truth)
    if abs(b["mAP"] - args.expect) > 1e-5:
        raise ValueError(f"baseline does not reproduce {args.expect}: {b['mAP']}")
    labels_src = [x.split("=", 1)[0] for x in args.source]
    caches = {l: loc.read_cache(Path(x.split("=", 1)[1])) for l, x in zip(labels_src, args.source)}
    src_by_stem = {s: [loc.arr(loc.nms(caches[l][s])) for l in labels_src] for s in stems}

    ordered = {s: loc.arr(base[s]) for s in stems}
    X = {k: [] for k in ("A", "B")}
    y, owner = [], []
    for i, s in enumerate(stems):
        c, xy, _ = ordered[s]
        y.append(labels_for(c, xy, *gts[s]))
        for k in X:
            X[k].append(features(base[s], src_by_stem[s], k == "B"))
        owner.append(np.full(len(c), i))
    y, owner = np.concatenate(y), np.concatenate(owner)
    X = {k: np.concatenate(v) for k, v in X.items()}
    conf = X["A"][:, 0]

    groups = json.loads(args.scene_file.read_text(encoding="utf-8"))["scene_groups"]
    scene_names = sorted({groups[s] for s in stems})
    scene_of = np.array([scene_names.index(groups[s]) for s in stems])
    keys = [f"{t:.2f}" for t in IOU_THRESHOLDS]
    show = ("0.50", "0.75", "0.80", "0.85", "0.90", "0.95")
    result = {"baseline": {"mAP": b["mAP"], "by_iou": b["by_iou"]}, "runs": {}, "n_boxes": int(len(y)), "mean_label": float(y.mean())}
    lines = [f"# 定位质量感知重排（{args.tag}，F1+RT4，Historical600，场景分折 OOF，CPU，探索性）", "",
             f"基线 mAP {100 * b['mAP']:.4f}%，{len(y)} 个 Top-100 框，平均标签 {y.mean():.4f}。来源：{', '.join(labels_src) or '无'}。"
             "A=仅基线置信度/排名/类别/尺寸（校准对照），B=A+跨模型一致性特征。5 折 GroupKFold（按场景），3 种折划分，全部为折外预测。Δ 为相对基线的 pp。", "",
             "| 特征 | 模式 | 折划分 | mAP | " + " | ".join(f"AP{k[2:]}" for k in show) + " | 负阈值数 |", "|---|---|---|---|" + "---|" * len(show) + "---|"]
    for fold_seed in range(args.folds):
        rng = np.random.default_rng(1000 + fold_seed)
        perm = rng.permutation(len(scene_names))
        fold_of_scene = np.empty(len(scene_names), int)
        for k, idx in enumerate(np.array_split(perm, 5)):
            fold_of_scene[idx] = k
        fold_box = fold_of_scene[scene_of][owner]
        for name in ("A", "B"):
            q = np.zeros(len(y))
            for k in range(5):
                tr, te = fold_box != k, fold_box == k
                model = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
                                                      l2_regularization=1.0, random_state=0, categorical_features=[2])
                model.fit(X[name][tr], y[tr])
                q[te] = np.clip(model.predict(X[name][te]), 1e-4, 1.0)
            for mode in ("q", "geo"):
                new_conf = q if mode == "q" else np.sqrt(conf * q)
                preds, pos = {}, 0
                for i, s in enumerate(stems):
                    c, xy, _ = ordered[s]
                    preds[s] = [loc.to_box(cc, x, v) for cc, x, v in zip(c, xy, new_conf[pos:pos + len(c)])]
                    pos += len(c)
                sc = loc.score(preds, truth)
                d = {k: 100 * (sc["by_iou"][k] - b["by_iou"][k]) for k in keys}
                neg = sum(v < -1e-9 for v in d.values())
                tag = f"{name}|{mode}|f{fold_seed}"
                result["runs"][tag] = {"dmAP_pp": 100 * (sc["mAP"] - b["mAP"]), "d_by_iou_pp": d, "neg": neg}
                lines.append(f"| {name} | {mode} | {fold_seed} | {100 * (sc['mAP'] - b['mAP']):+.3f} | " + " | ".join(f"{d[k]:+.2f}" for k in show) + f" | {neg} |")
                if fold_seed == 0:
                    args.out.mkdir(parents=True, exist_ok=True)
                    write_zip(preds, args.out / f"rescore_{args.tag}_{name}_{mode}.zip")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"rescore_{args.tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (args.out / f"rescore_{args.tag}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
