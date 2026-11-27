"""CPU localization study: what does a D-FINE candidate set add to the strong baseline (F1 + RT-DETR-1400) in high-IoU terms?

Reads local copies only (candidate caches and the Top-100 archives written by route2_baseline_replace.py). No GPU, no WBF,
no Test1000, no search: every threshold below is fixed before looking at results.

Sections: (1) AP at every IoU threshold, (2) IoU of the reported detection per ground truth, (3) paired comparison on
ground truths both models detect, (4) unique coverage, (5) recall / ranking / geometry decomposition of the fused result,
(6) coordinate refinement of baseline boxes from a source model (confidence kept) and Oracle ceilings.
Refinement and decomposition constants: association IoU 0.5 / pairing IoU 0.6, mix 0.5 and 1.0 (not searched).
"""

import argparse
import gzip
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from e05_competition_eval import Box, CLASSES, read_labels, score_competition, top_predictions, validation_images

CUT = 0.001          # same confidence cutoff as postproc_eval.CUTOFF
ASSOC, PAIR = 0.5, 0.6
SIX = ("0.50", "0.75", "0.80", "0.85", "0.90", "0.95")
BANDS = ("small", "medium", "large")
EXPECT = {"base": 0.529839, "fused_last": 0.532193}


def read_cache(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        raw = json.load(stream)
    return {s: [Box(int(r[0]), tuple(r[1:5]), float(r[5])) for r in rows] for s, rows in raw.items()}


def read_zip(path):
    out = {}
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            rows = []
            for line in archive.read(name).decode("utf-8").splitlines():
                f = line.split()
                if len(f) == 6:
                    rows.append(Box(int(f[0]), tuple(map(float, f[1:5])), float(f[5])))
            out[Path(name).stem] = rows
    return out


def clean(rows):
    return top_predictions([b for b in rows if b.confidence > CUT])


def arr(boxes):
    boxes = sorted(boxes, key=lambda b: -b.confidence)
    if not boxes:
        return np.zeros(0, int), np.zeros((0, 4)), np.zeros(0)
    return (np.array([b.category for b in boxes]), np.array([b.xyxy for b in boxes], float),
            np.array([b.confidence for b in boxes], float))


def to_box(c, xy, s):
    x1, y1, x2, y2 = (float(v) for v in xy)
    return Box(int(c), ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1), float(s))


def iou_mat(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = aa[:, None] + ab[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def same_class(pc, pxy, gc, gxy):
    return np.where(pc[:, None] == gc[None, :], iou_mat(pxy, gxy), 0.0)


def nms(rows, thr=0.7):
    kept = []
    for category in {b.category for b in rows}:
        ranked = sorted((b for b in rows if b.category == category), key=lambda b: -b.confidence)
        xy = np.array([b.xyxy for b in ranked])
        m = iou_mat(xy, xy)
        alive = np.ones(len(ranked), bool)
        for i in range(len(ranked)):
            if alive[i]:
                alive[i + 1:] &= ~(m[i, i + 1:] > thr)
                kept.append(ranked[i])
    return sorted(kept, key=lambda b: -b.confidence)


def score(preds, truth):
    s = score_competition(truth, preds)
    return {"mAP": s["mAP50-95"], "by_iou": s["by_iou"],
            "per_class": {k: v["AP50-95"] for k, v in s["per_class"].items()}}


def per_gt(pred, gts, stems):
    """IoU of the top-scored same-class box overlapping >= 0.5 ('reported'), and the best IoU of any box, per ground truth."""
    rep, best, img = [], [], []
    for k, stem in enumerate(stems):
        pc, pxy, _ = pred[stem]
        gc, gxy = gts[stem]
        if len(gc) == 0:
            continue
        if len(pc) == 0:
            rep.append(np.full(len(gc), np.nan)); best.append(np.zeros(len(gc)))
        else:
            m = same_class(pc, pxy, gc, gxy)
            ok = m >= 0.5
            first = np.argmax(ok, axis=0)
            rep.append(np.where(ok.any(0), m[first, np.arange(len(gc))], np.nan)); best.append(m.max(0))
        img.append(np.full(len(gc), k))
    return np.concatenate(rep), np.concatenate(best), np.concatenate(img)


def paired(a, b, img, n_img, rng, boots=2000):
    ok = ~np.isnan(a) & ~np.isnan(b)
    d = (a - b)[ok]
    n_i = np.bincount(img[ok], minlength=n_img)
    s_i = np.bincount(img[ok], weights=d, minlength=n_img)
    idx = rng.integers(0, n_img, (boots, n_img))
    means = s_i[idx].sum(1) / np.maximum(n_i[idx].sum(1), 1)
    return {"n": int(ok.sum()), "mean_a": float(a[ok].mean()), "mean_b": float(b[ok].mean()), "diff": float(d.mean()),
            "ci": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
            "a_higher": float((d > 0).mean()), "b_higher": float((d < 0).mean()),
            "a_ge90": float((a[ok] >= .9).mean()), "b_ge90": float((b[ok] >= .9).mean())}


def refine(base, source, lam):
    """Keep each baseline box's confidence; move its coordinates toward the top-scored same-class source box (IoU >= ASSOC)."""
    out = {}
    for stem, rows in base.items():
        bc, bxy, bs = arr(rows)
        sc, sxy, _ = source[stem]
        new = bxy.copy()
        if len(bc) and len(sc):
            ok = same_class(bc, bxy, sc, sxy) >= ASSOC
            has = ok.any(1)
            new[has] = (1 - lam) * bxy[has] + lam * sxy[np.argmax(ok, 1)][has]
        out[stem] = [to_box(c, x, s) for c, x, s in zip(bc, new, bs)]
    return out


def oracle(base, source, gts, snap=False):
    """GT-using ceiling: replace a matched baseline box by the associated source box with the highest IoU to its GT."""
    out = {}
    for stem, rows in base.items():
        bc, bxy, bs = arr(rows)
        gc, gxy = gts[stem]
        new = bxy.copy()
        if len(bc) and len(gc):
            mg = same_class(bc, bxy, gc, gxy)
            gstar = np.argmax(mg, 1)
            gi = mg[np.arange(len(bc)), gstar]
            matched = gi >= 0.5
            if snap:
                new[matched] = gxy[gstar][matched]
            else:
                sc, sxy, _ = source[stem]
                if len(sc):
                    assoc = same_class(bc, bxy, sc, sxy) >= ASSOC
                    cand = np.where(assoc, same_class(sc, sxy, gc, gxy)[:, gstar].T, -1.0)
                    j = np.argmax(cand, 1)
                    repl = matched & (cand[np.arange(len(bc)), j] > gi)
                    new[repl] = sxy[j][repl]
        out[stem] = [to_box(c, x, s) for c, x, s in zip(bc, new, bs)]
    return out


def decompose(base, fused):
    """Pair baseline and fused boxes one-to-one by IoU >= PAIR (same class); isolate geometry, ranking and new boxes."""
    geometry, ranking, new_only = {}, {}, {}
    for stem in base:
        bc, bxy, bs = arr(base[stem])
        fc, fxy, fs = arr(fused[stem])
        m = same_class(bc, bxy, fc, fxy) if len(bc) and len(fc) else np.zeros((len(bc), len(fc)))
        pairs, ub, uf = [], set(), set()
        if m.size:
            for flat in np.argsort(-m, axis=None):
                i, j = divmod(int(flat), m.shape[1])
                if m[i, j] < PAIR:
                    break
                if i not in ub and j not in uf:
                    ub.add(i); uf.add(j); pairs.append((i, j))
        gxy, gs = bxy.copy(), bs.copy()
        g_rows, r_rows = [], []
        gx, rs = bxy.copy(), bs.copy()
        for i, j in pairs:
            gx[i] = fxy[j]
            rs[i] = fs[j]
        geometry[stem] = [to_box(c, x, s) for c, x, s in zip(bc, gx, bs)]
        ranking[stem] = [to_box(c, x, s) for c, x, s in zip(bc, bxy, rs)]
        extra = [to_box(fc[j], fxy[j], fs[j]) for j in range(len(fc)) if j not in uf]
        new_only[stem] = [to_box(c, x, s) for c, x, s in zip(bc, bxy, bs)] + extra
        decompose.stats = getattr(decompose, "stats", {"paired": 0, "base": 0, "fused": 0})
        decompose.stats["paired"] += len(pairs); decompose.stats["base"] += len(bc); decompose.stats["fused"] += len(fc)
    return geometry, ranking, new_only


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("D:/mmd-data"))
    parser.add_argument("--val-list", type=Path, default=Path(".e02-split/multimodal_val_30.txt"))
    parser.add_argument("--base-zip", type=Path, required=True, help="F1+RT4 Top-100 archive")
    parser.add_argument("--rt", type=Path, required=True)
    parser.add_argument("--yolo", type=Path, required=True)
    parser.add_argument("--variant", action="append", required=True, metavar="LABEL=CACHE,FUSED_ZIP")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    images = validation_images(args.val_list, args.dataset)
    stems = [p.stem for p in images]
    truth_boxes = {s: read_labels(args.dataset / "labels" / f"{s}.txt")[0] for s in stems}
    gts = {s: (np.array([b.category for b in truth_boxes[s]]), np.array([b.xyxy for b in truth_boxes[s]], float).reshape(-1, 4))
           for s in stems}
    sizes = {p.stem: Image.open(p).size for p in images}
    rng = np.random.default_rng(20261128)
    report, result = [f"# D-FINE 定位专项（{args.tag}，Historical600，CPU）", "",
                      "探索性结果：F1 成员、RT 权重和 D-FINE 的 best 检查点都与这 600 张图有选择关系。所有常数事先固定，没有搜索。", ""], {}

    base = read_zip(args.base_zip)
    sets = {"F1+RT4 (baseline)": base, "RT-DETR-1400 (alone)": clean_all(read_cache(args.rt)),
            "YOLO11s RGB E1 (alone)": clean_all(read_cache(args.yolo))}
    raw = {"RT-DETR-1400": read_cache(args.rt), "YOLO11s RGB E1": read_cache(args.yolo)}
    variants = {}
    for item in args.variant:
        label, _, rest = item.partition("=")
        cache, fused = rest.split(",")
        rows = read_cache(cache)
        variants[label] = {"raw": rows, "fused": read_zip(fused)}
        sets[f"D-FINE {label} (alone)"] = clean_all(rows)
        sets[f"F1+RT4+D-FINE {label} (NMS) fused"] = variants[label]["fused"]
        raw[f"D-FINE {label}"] = rows

    # (1) AP table + replay checks
    scores = {name: score(p, truth_boxes) for name, p in sets.items()}
    if abs(scores["F1+RT4 (baseline)"]["mAP"] - EXPECT["base"]) > 1e-5:
        raise ValueError("Baseline archive does not reproduce 52.9839")
    first = next(iter(variants))
    if abs(scores[f"F1+RT4+D-FINE {first} (NMS) fused"]["mAP"] - EXPECT["fused_last"]) > 1e-5 and args.tag == "s0":
        raise ValueError("Fused archive does not reproduce 53.2193")
    report += ["## 1. 各 IoU 阈值下的 AP（比赛评分器，Top-100，%）", ""]
    report += table(["系统", "mAP50–95"] + [f"AP{int(float(k) * 100)}" for k in SIX],
                    [[n, f"{100 * s['mAP']:.2f}"] + [f"{100 * s['by_iou'][k]:.2f}" for k in SIX] for n, s in scores.items()])
    report += ["", "相对基线的变化（pp）：", ""]
    b = scores["F1+RT4 (baseline)"]
    report += table(["融合系统", "mAP50–95"] + [f"AP{int(float(k) * 100)}" for k in SIX],
                    [[n, f"{100 * (s['mAP'] - b['mAP']):+.3f}"] + [f"{100 * (s['by_iou'][k] - b['by_iou'][k]):+.2f}" for k in SIX]
                     for n, s in scores.items() if "fused" in n])
    result["scores"] = scores

    # (1b) do the single-model high-IoU numbers survive de-duplication? (Top-100 of raw candidates lets several near-identical
    # boxes of one object each try a threshold; class-aware NMS .70 first removes that extra chance.)
    dedup_src = {"RT-DETR-1400": read_cache(args.rt), "YOLO11s RGB E1": read_cache(args.yolo)}
    for label, v in variants.items():
        dedup_src[f"D-FINE {label}"] = v["raw"]
    dedup = {n: {s: nms([b for b in rows[s] if b.confidence > CUT]) for s in stems} for n, rows in dedup_src.items()}
    dscores = {n: score(p, truth_boxes) for n, p in dedup.items()}
    report += ["", "单模型原始候选 vs 去重后（类感知 NMS 0.70，再取 Top-100），AP（%）：", ""]
    rows = []
    for n, sc in dscores.items():
        raw_sc = scores[n + " (alone)"]
        rows.append([n, "原始"] + [f"{100 * raw_sc['mAP']:.2f}"] + [f"{100 * raw_sc['by_iou'][k]:.2f}" for k in SIX])
        rows.append([n, "去重后"] + [f"{100 * sc['mAP']:.2f}"] + [f"{100 * sc['by_iou'][k]:.2f}" for k in SIX])
        rows.append([n, "变化"] + [f"{100 * (sc['mAP'] - raw_sc['mAP']):+.2f}"] + [f"{100 * (sc['by_iou'][k] - raw_sc['by_iou'][k]):+.2f}" for k in SIX])
    report += table(["模型", "候选", "mAP50–95"] + [f"AP{int(float(k) * 100)}" for k in SIX], rows)
    result["dedup_scores"] = dscores

    # (2) per-GT IoU of reported detections, (3) paired comparison, (4) unique coverage
    top = {n: {s: arr(p[s]) for s in stems} for n, p in sets.items()}
    cand = {n: {s: arr([b for b in rows[s] if b.confidence > CUT]) for s in stems} for n, rows in raw.items()}
    rep, bst = {}, {}
    for n in top:
        rep[n], bst[n], img = per_gt(top[n], gts, stems)
    pre_best = {n: per_gt(cand[n], gts, stems)[1] for n in cand}
    n_gt = len(img)
    bins = [(.5, .6), (.6, .7), (.7, .8), (.8, .9), (.9, .95), (.95, 1.01)]
    report += ["", f"## 2. 报告检测的 IoU 分布（{n_gt} 个真值；报告检测 = Top-100 中与真值 IoU≥0.5 的最高分同类框）", ""]
    rows = []
    for n in top:
        r = rep[n]
        det = ~np.isnan(r)
        rows.append([n, f"{100 * det.mean():.1f}%", f"{np.nanmean(r):.3f}"] + [f"{100 * ((r >= lo) & (r < hi)).sum() / n_gt:.1f}" for lo, hi in bins])
    report += table(["系统", "召回@0.5", "已检出的平均IoU"] + [f"[{lo:.2f},{min(hi, 1):.2f})占全部真值%" for lo, hi in bins], rows)

    dname = [n for n in top if n.startswith("D-FINE")]
    report += ["", "## 3. 共同检出真值上的定位差异（报告检测的 IoU 之差，真值配对，按图像重采样 2000 次的 95% 区间）", ""]
    comp, rows = {}, []
    for d in dname:
        for o in ("RT-DETR-1400 (alone)", "YOLO11s RGB E1 (alone)", "F1+RT4 (baseline)"):
            p = paired(rep[d], rep[o], img, len(stems), rng)
            comp[f"{d} vs {o}"] = p
            rows.append([d, o, p["n"], f"{p['mean_a']:.3f}", f"{p['mean_b']:.3f}", f"{p['diff']:+.4f} [{p['ci'][0]:+.4f},{p['ci'][1]:+.4f}]",
                         f"{100 * p['a_higher']:.0f}% / {100 * p['b_higher']:.0f}%", f"{100 * p['a_ge90']:.1f}% / {100 * p['b_ge90']:.1f}%"])
    report += table(["A", "B", "共同检出", "A 平均IoU", "B 平均IoU", "A−B", "A更高/B更高", "IoU≥0.9：A/B"], rows)
    result["common"] = comp
    band = []
    for s in stems:
        for gt_box in truth_boxes[s]:
            side = (gt_box.xywh[2] * sizes[s][0] * gt_box.xywh[3] * sizes[s][1]) ** .5
            band.append(0 if side < 32 else 1 if side < 96 else 2)
    band = np.array(band)
    cls = np.array([gt_box.category for s in stems for gt_box in truth_boxes[s]])
    d0 = dname[0]
    report += ["", f"{d0} 对 RT-DETR 与对基线，按目标尺寸和类别拆分（报告检测 IoU 之差的均值，共同检出数 n）：", ""]
    rows = []
    for label, mask in [(f"尺寸 {BANDS[i]}", band == i) for i in range(3)] + [(f"类别 {CLASSES[c]}", cls == c) for c in range(12)]:
        cells = [label]
        for o in ("RT-DETR-1400 (alone)", "F1+RT4 (baseline)"):
            ok = mask & ~np.isnan(rep[d0]) & ~np.isnan(rep[o])
            cells.append(f"{(rep[d0][ok] - rep[o][ok]).mean():+.4f} (n={int(ok.sum())})" if ok.sum() else "n/a")
        rows.append(cells)
    report += table(["分组", f"{d0} − RT-DETR", f"{d0} − 基线"], rows)

    report += ["", "## 4. 真值覆盖与独有覆盖（任意框的最佳 IoU ≥ 阈值）", "",
               "“Top-100”按竞赛口径；“全候选”是未截断的全部候选（conf>0.001），说明 D-FINE 的潜力和被 Top-100 丢掉的部分。", ""]
    rows = []
    for n in top:
        rows.append([f"{n}（Top-100）"] + [f"{100 * (bst[n] >= t).mean():.1f}%" for t in (.5, .75, .9)])
    for n in cand:
        rows.append([f"{n}（全候选）"] + [f"{100 * (pre_best[n] >= t).mean():.1f}%" for t in (.5, .75, .9)])
    report += table(["系统", "覆盖@0.5", "覆盖@0.75", "覆盖@0.9"], rows)
    report += ["", f"D-FINE（Top-100）覆盖、基线 Top-100 未覆盖的真值数（独有）与反向：", ""]
    rows = []
    for d in dname:
        for t in (.5, .75, .9):
            a, bb = bst[d] >= t, bst["F1+RT4 (baseline)"] >= t
            rows.append([d, t, int((a & ~bb).sum()), int((bb & ~a).sum()), int((a & bb).sum())])
    report += table(["D-FINE", "IoU阈值", "仅D-FINE覆盖", "仅基线覆盖", "两者都覆盖"], rows)

    # (5) decomposition
    report += ["", "## 5. 融合结果的拆分：新增框（召回）/ 置信度重排 / 框几何", "",
               f"把基线框与融合后的框按同类 IoU≥{PAIR} 一对一配对。几何 = 基线框换成配对的融合框坐标、保留基线置信度；排序 = 保留基线坐标、换成融合置信度；新增 = 基线加上融合里没有配对的框。变化相对基线（pp），三项不一定相加。", ""]
    rows, result["decomposition"] = [], {}
    for label, v in variants.items():
        decompose.stats = {"paired": 0, "base": 0, "fused": 0}
        g, r, nw = decompose(base, v["fused"])
        st = dict(decompose.stats)
        full = scores[f"F1+RT4+D-FINE {label} (NMS) fused"]
        res = {"几何": score(g, truth_boxes), "排序": score(r, truth_boxes), "新增": score(nw, truth_boxes), "完整融合": full}
        result["decomposition"][label] = {"pairs": st, **res}
        for k, s in res.items():
            rows.append([label, k] + [f"{100 * (s['by_iou'][t] - b['by_iou'][t]):+.2f}" for t in SIX[:1] + SIX[1:]] + [f"{100 * (s['mAP'] - b['mAP']):+.3f}"])
        rows.append([label, "配对", f"{st['paired']}/{st['base']}基线框", f"{st['fused']}融合框", "", "", "", "", ""])
    report += table(["D-FINE", "变化来源"] + [f"AP{int(float(k) * 100)}" for k in SIX] + ["mAP50–95"], rows)

    # (6) refinement + oracle
    report += ["", "## 6. 解耦：基线框保留置信度，坐标向来源模型的同类最高分框靠拢（IoU≥0.5），及 Oracle 上限", "",
               "来源框先做类感知 NMS 0.70。λ 是坐标混合权重（0.125、0.25、0.5、1.0 四个事先固定的点，不是搜索；1.0 = 完全换成来源框）。Oracle 用真值挑选，是上限，不是可部署结果。", ""]
    sources = {n: {s: arr(nms(rows[s])) for s in stems} for n, rows in raw.items()}
    sources["三来源并集"] = {s: tuple(np.concatenate([sources[n][s][i] for n in raw]) for i in range(3)) for s in stems}
    rows, result["refine"] = [], {}
    for n, src in sources.items():
        for lam in (0.125, 0.25, 0.5, 1.0):
            if n == "三来源并集":
                continue
            sc = score(refine(base, src, lam), truth_boxes)
            result["refine"][f"{n} λ={lam}"] = sc
            rows.append([f"{n} 非Oracle λ={lam}"] + [f"{100 * (sc['by_iou'][t] - b['by_iou'][t]):+.2f}" for t in SIX] + [f"{100 * (sc['mAP'] - b['mAP']):+.3f}"])
    for n, src in sources.items():
        sc = score(oracle(base, src, gts), truth_boxes)
        result["refine"][f"{n} Oracle"] = sc
        rows.append([f"{n} Oracle 上限"] + [f"{100 * (sc['by_iou'][t] - b['by_iou'][t]):+.2f}" for t in SIX] + [f"{100 * (sc['mAP'] - b['mAP']):+.3f}"])
    sc = score(oracle(base, None, gts, snap=True), truth_boxes)
    result["refine"]["GT-snap"] = sc
    rows.append(["真值吸附（匹配框坐标=真值，完美定位上限）"] + [f"{100 * (sc['by_iou'][t] - b['by_iou'][t]):+.2f}" for t in SIX] + [f"{100 * (sc['mAP'] - b['mAP']):+.3f}"])
    report += table(["操作"] + [f"AP{int(float(k) * 100)}" for k in SIX] + ["mAP50–95"], rows)

    # (7) can the confidence identify the better box? (the identification problem decides whether any selection / refinement can work)
    from scipy.stats import spearmanr

    report += ["", "## 7. 置信度能否识别更准的框", "",
               "每个真值取同类、IoU≥0.5 的候选框（类感知 NMS 0.70 之后，conf>0.001）。“最高分框”= 其中置信度最高者；“最准框”= 其中与真值 IoU 最高者。"
               "差距大说明高分不等于准；“最高分即最准”的比例和逐真值的置信度–IoU 秩相关（候选≥3 个的真值）说明置信度对定位质量的区分力。", ""]
    rows, result["identify"] = [], {}
    for n, src in sources.items():
        if n == "三来源并集":
            continue
        top_iou, best_iou, same, rhos = [], [], 0, []
        for stem in stems:
            sc, sxy, ss = src[stem]
            gc, gxy = gts[stem]
            if len(sc) == 0 or len(gc) == 0:
                continue
            m = same_class(sc, sxy, gc, gxy)
            for g in range(len(gc)):
                idx = np.flatnonzero(m[:, g] >= 0.5)
                if idx.size == 0:
                    continue
                best = idx[np.argmax(m[idx, g])]
                top_iou.append(m[idx[0], g]); best_iou.append(m[best, g]); same += int(idx[0] == best)
                if idx.size >= 3 and np.ptp(ss[idx]) > 0 and np.ptp(m[idx, g]) > 0:
                    rhos.append(spearmanr(ss[idx], m[idx, g])[0])
        top_iou, best_iou = np.array(top_iou), np.array(best_iou)
        result["identify"][n] = {"n_gt": int(top_iou.size), "top_iou": float(top_iou.mean()), "best_iou": float(best_iou.mean()),
                                 "top_is_best": same / top_iou.size, "mean_rho": float(np.mean(rhos)), "frac_positive_rho": float(np.mean(np.array(rhos) > 0)), "n_rho": len(rhos)}
        rows.append([n, top_iou.size, f"{top_iou.mean():.3f}", f"{best_iou.mean():.3f}", f"{best_iou.mean() - top_iou.mean():.3f}",
                     f"{100 * same / top_iou.size:.1f}%", f"{np.mean(rhos):+.3f}, {100 * np.mean(np.array(rhos) > 0):.0f}% positive (n={len(rhos)})"])
    report += table(["候选来源", "有候选的真值", "最高分框的平均IoU", "最准框的平均IoU", "差距", "最高分即最准", "置信度–IoU 秩相关均值"], rows)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"localization_{args.tag}.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    (args.out / f"localization_{args.tag}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("\n".join(report))


def clean_all(cache):
    return {s: clean(rows) for s, rows in cache.items()}


if __name__ == "__main__":
    main()
