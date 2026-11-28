"""Global Oracle diagnostics on a fixed baseline (CPU, Historical600). GT-using ceilings, diagnostic only, NOT deployable results.

For a baseline Top-100 set B and source candidate sets S_k (class-aware NMS .70):
  geometry : each baseline box matched to a GT (IoU>=.5) is replaced by the associated source box (IoU>=.5 with it) closest to that GT
  ranking  : baseline boxes keep their coordinates, confidence := true quality (mean one-to-one TP flag over the ten thresholds) + 1e-3*conf
  recall   : GTs not covered at IoU>=.5 by any baseline box get the best source box covering them added (confidence = 0.5*source conf)
  geo+rank, all three : cumulative combinations
Sources are scored one at a time and as a union (all boxes pooled, NMS .70). Constants fixed in advance, no search.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import dfine_localization as loc
from e05_competition_eval import IOU_THRESHOLDS, read_labels, validation_images
from quality_rescore import labels_for


def apply_ranking(base, gts):
    out = {}
    for stem, rows in base.items():
        c, xy, s = loc.arr(rows)
        q = labels_for(c, xy, *gts[stem]) if len(c) else np.zeros(0)
        out[stem] = [loc.to_box(cc, x, 1e-3 * v + qq) for cc, x, v, qq in zip(c, xy, s, q)]
    return out


def add_missed(base, source, gts):
    out, added = {}, 0
    for stem, rows in base.items():
        c, xy, s = loc.arr(rows)
        gc, gxy = gts[stem]
        boxes = [loc.to_box(cc, x, v) for cc, x, v in zip(c, xy, s)]
        sc, sxy, ss = source[stem]
        if len(gc) and len(sc):
            covered = (loc.same_class(c, xy, gc, gxy) >= 0.5).any(0) if len(c) else np.zeros(len(gc), bool)
            ms = loc.same_class(sc, sxy, gc, gxy)
            for g in np.flatnonzero(~covered):
                j = int(np.argmax(ms[:, g]))
                if ms[j, g] >= 0.5:
                    boxes.append(loc.to_box(sc[j], sxy[j], 0.5 * ss[j]))
                    added += 1
        out[stem] = boxes
    return out, added


def union(sources):
    out = {}
    for stem in sources[0]:
        rows = [loc.to_box(c, x, s) for src in sources for c, x, s in zip(src[stem][0], src[stem][1], src[stem][2])]
        out[stem] = loc.arr(loc.nms(rows))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("D:/mmd-data"))
    parser.add_argument("--val-list", type=Path, default=Path(".e02-split/multimodal_val_30.txt"))
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--expect", type=float, required=True)
    parser.add_argument("--source", action="append", required=True, metavar="LABEL=CACHE")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    stems = [p.stem for p in validation_images(args.val_list, args.dataset)]
    truth = {s: read_labels(args.dataset / "labels" / f"{s}.txt")[0] for s in stems}
    gts = {s: (np.array([b.category for b in truth[s]]), np.array([b.xyxy for b in truth[s]], float).reshape(-1, 4)) for s in stems}
    base = loc.read_cache(args.base) if str(args.base).endswith(".gz") else loc.read_zip(args.base)
    b = loc.score(base, truth)
    if abs(b["mAP"] - args.expect) > 1e-5:
        raise ValueError(f"baseline does not reproduce {args.expect}: {b['mAP']}")
    srcs = {}
    for item in args.source:
        label, cache = item.split("=", 1)
        srcs[label] = {s: loc.arr(loc.nms(r)) for s, r in loc.read_cache(Path(cache)).items()}
    srcs["UNION(all)"] = union(list(srcs.values()))
    show = ("0.50", "0.75", "0.90", "0.95")
    lines = [f"# 全局 Oracle 诊断（{args.tag}，Historical600，用真值，仅诊断上限，不可部署）", "",
             f"基线 mAP {100 * b['mAP']:.4f}%。Δ 为相对基线的 pp。", ""]
    result = {"baseline": b["mAP"], "cells": {}}
    ranked = apply_ranking(base, gts)
    sr = loc.score(ranked, truth)
    lines += [f"**排序 Oracle（只重排基线的现有框，与来源无关）：mAP {100 * (sr['mAP'] - b['mAP']):+.2f}，AP90 {100 * (sr['by_iou']['0.90'] - b['by_iou']['0.90']):+.2f}**", "",
              "| 来源 | 几何 | 召回(补框数) | 几何+排序 | 几何+召回+排序 |", "|---|---|---|---|---|"]
    result["ranking"] = 100 * (sr["mAP"] - b["mAP"])
    for name, src in srcs.items():
        geo = loc.oracle(base, src, gts)
        rec, n_added = add_missed(base, src, gts)
        both = apply_ranking(geo, gts)
        full, _ = add_missed(geo, src, gts)
        full = apply_ranking(full, gts)
        vals = {k: loc.score(v, truth) for k, v in (("geo", geo), ("rec", rec), ("geo+rank", both), ("all", full))}
        d = {k: 100 * (v["mAP"] - b["mAP"]) for k, v in vals.items()}
        result["cells"][name] = {**d, "added": n_added, "AP90": {k: 100 * (v["by_iou"]["0.90"] - b["by_iou"]["0.90"]) for k, v in vals.items()}}
        lines.append(f"| {name} | {d['geo']:+.2f} (AP90 {result['cells'][name]['AP90']['geo']:+.2f}) | {d['rec']:+.2f} ({n_added}) | {d['geo+rank']:+.2f} | {d['all']:+.2f} |")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"oracle_{args.tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (args.out / f"oracle_{args.tag}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
