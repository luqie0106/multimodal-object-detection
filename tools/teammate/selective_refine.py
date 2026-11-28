"""Selective coordinate refinement of the strong baseline from a D-FINE candidate set (CPU, Historical600, exploratory).

Hypothesis (new in this round): the earlier unconditional pull (lambda=0.125) raised AP90/AP95 but cost AP75. If the pull is applied
only to baseline boxes whose top-scored same-class D-FINE box already overlaps them at IoU >= G (i.e. both models agree on the object
and the geometry is near), the AP75 loss should shrink while the high-IoU gain stays.

Protocol: fixed 3x3 grid G in {0.7, 0.8, 0.9} x LAMBDA in {0.125, 0.25, 0.5} (nothing else is searched). The grid is READ on seed-0 last,
and the same 9 cells are then evaluated unchanged on seed-1 last/best and seed-0 best (different trained models, same 600 images, so this
is a cross-model replication, NOT an independent-image test). Every IoU threshold is reported. Confidence is never changed.
No Test1000, no training.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import dfine_localization as loc
from e05_competition_eval import IOU_THRESHOLDS, read_labels, validation_images

GATES = (0.7, 0.8, 0.9)
LAMBDAS = (0.125, 0.25, 0.5)


def selective(base, source, lam, gate):
    out = {}
    for stem, rows in base.items():
        bc, bxy, bs = loc.arr(rows)
        sc, sxy, _ = source[stem]
        new = bxy.copy()
        if len(bc) and len(sc):
            ok = loc.same_class(bc, bxy, sc, sxy) >= gate
            has = ok.any(1)
            new[has] = (1 - lam) * bxy[has] + lam * sxy[np.argmax(ok, 1)][has]
        out[stem] = [loc.to_box(c, x, s) for c, x, s in zip(bc, new, bs)]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("D:/mmd-data"))
    parser.add_argument("--val-list", type=Path, default=Path(".e02-split/multimodal_val_30.txt"))
    parser.add_argument("--base-zip", type=Path, required=True)
    parser.add_argument("--source", action="append", required=True, metavar="LABEL=CACHE")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    images = validation_images(args.val_list, args.dataset)
    stems = [p.stem for p in images]
    truth = {s: read_labels(args.dataset / "labels" / f"{s}.txt")[0] for s in stems}
    base = loc.read_zip(args.base_zip)
    b = loc.score(base, truth)
    if abs(b["mAP"] - loc.EXPECT["base"]) > 1e-5:
        raise ValueError("baseline archive does not reproduce 52.9839")
    keys = [f"{t:.2f}" for t in IOU_THRESHOLDS]
    result = {"baseline": {"mAP": b["mAP"], "by_iou": b["by_iou"]}, "cells": {}}
    lines = ["# 选择性坐标修正（F1+RT4，Historical600，CPU，探索性）", "",
             f"基线 mAP {100 * b['mAP']:.4f}%。网格 G∈{GATES} × λ∈{LAMBDAS}，共 9 格，事先固定，没有其它搜索。置信度不变。"
             "表中 Δ 为相对基线的百分点；\"负阈值数\"指十个 IoU 阈值里 AP 下降的个数。", ""]
    for item in args.source:
        label, cache = item.split("=", 1)
        src = {s: loc.arr(loc.nms(rows)) for s, rows in loc.read_cache(Path(cache)).items()}
        lines += [f"## 来源 {label}", "", "| G | λ | mAP | AP50 | AP75 | AP80 | AP85 | AP90 | AP95 | 负阈值数 | 覆盖的框占比 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for gate in GATES:
            for lam in LAMBDAS:
                fused = selective(base, src, lam, gate)
                s = loc.score(fused, truth)
                d = {k: 100 * (s["by_iou"][k] - b["by_iou"][k]) for k in keys}
                neg = sum(v < -1e-9 for v in d.values())
                result["cells"][f"{label}|G{gate}|L{lam}"] = {"dmAP_pp": 100 * (s["mAP"] - b["mAP"]), "d_by_iou_pp": d, "neg": neg}
                lines.append(f"| {gate} | {lam} | {100 * (s['mAP'] - b['mAP']):+.3f} | " +
                             " | ".join(f"{d[k]:+.2f}" for k in ("0.50", "0.75", "0.80", "0.85", "0.90", "0.95")) + f" | {neg} | - |")
        lines.append("")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "selective_refine.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (args.out / "selective_refine.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
