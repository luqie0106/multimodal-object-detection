"""Paired image-level bootstrap of AP differences between a baseline and variants.

The contest AP matches detections to ground truths per image and class, so each detection's true-positive flag can be computed
once per image. A bootstrap draw only re-sorts the flags of the sampled images by confidence and recomputes the interpolated AP.
The re-implementation is checked against e05_competition_eval.score_competition on the unresampled set (abort if it differs).
Resampling is by IMAGE because the reviewed scene groups are not available here, so intervals are optimistic when neighbouring
frames share a scene. All draws are shared across systems (paired). No search, no Test1000.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import dfine_localization as loc
from e05_competition_eval import IOU_THRESHOLDS, iou, read_labels, score_competition, top_predictions, validation_images

NC, NT = 12, len(IOU_THRESHOLDS)
LABELS = ["mAP50-95", "AP50", "AP75", "AP80", "AP85", "AP90", "AP95"]
INDEX = {"AP50": 0, "AP75": 5, "AP80": 6, "AP85": 7, "AP90": 8, "AP95": 9}


def ap101(flags, gt):
    """Same interpolation as e05_competition_eval.ap101, vectorised."""
    matched = np.flatnonzero(flags)
    if gt == 0 or matched.size == 0:
        return 0.0
    tp = np.arange(1, matched.size + 1)
    envelope = np.append(np.maximum.accumulate((tp / (matched + 1))[::-1])[::-1], 0.0)
    return float(envelope[np.searchsorted(100 * tp, np.arange(101) * gt, side="right")].mean())


class Prepared:
    def __init__(self, preds, truth_boxes, stems):
        self.gt = np.zeros((len(stems), NC), np.int64)
        conf = [[] for _ in range(NC)]
        img = [[] for _ in range(NC)]
        flag = [[[] for _ in range(NT)] for _ in range(NC)]
        position = {stem: i for i, stem in enumerate(stems)}
        gts_by_stem = {}
        for i, stem in enumerate(stems):
            gts = defaultdict(list)
            for box in truth_boxes[stem]:
                gts[box.category].append(box.xyxy)
            gts_by_stem[stem] = gts
            for c, boxes in gts.items():
                self.gt[i, c] = len(boxes)
        # score_competition ranks in the prediction dict's order, so equal confidences across images resolve by that order
        for stem in [s for s in preds if s in position]:
            i, gts = position[stem], gts_by_stem[stem]
            by_class = defaultdict(list)
            for box in top_predictions(preds.get(stem, [])):
                by_class[box.category].append(box)
            for c, rows in by_class.items():
                g = gts.get(c, [])
                cands = []
                for box in rows:
                    overlap = [iou(box.xyxy, x) for x in g]
                    cands.append([(j, overlap[j]) for j in sorted(range(len(g)), key=lambda j: -overlap[j])])
                for t, threshold in enumerate(IOU_THRESHOLDS):
                    used = set()
                    for cand in cands:
                        match = next((j for j, o in cand if o >= threshold and j not in used), None)
                        if match is not None:
                            used.add(match)
                        flag[c][t].append(match is not None)
                for box in rows:
                    conf[c].append(box.confidence)
                    img[c].append(i)
        self.conf = [np.array(x, float) for x in conf]
        self.img = [np.array(x, np.int64) for x in img]
        self.flag = [[np.array(f, bool) for f in per_class] for per_class in flag]

    def evaluate(self, counts):
        out = np.zeros(NT)
        for c in range(NC):
            gt = int((counts * self.gt[:, c]).sum())
            if gt == 0 or self.conf[c].size == 0:
                continue
            rep = np.repeat(np.arange(self.conf[c].size), counts[self.img[c]])
            if rep.size == 0:
                continue
            chosen = rep[np.argsort(-self.conf[c][rep], kind="stable")]
            for t in range(NT):
                out[t] += ap101(self.flag[c][t][chosen], gt)
        return out / NC


def summarize(by_threshold):
    return {"mAP50-95": float(by_threshold.mean()), **{k: float(by_threshold[i]) for k, i in INDEX.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("D:/mmd-data"))
    parser.add_argument("--val-list", type=Path, default=Path(".e02-split/multimodal_val_30.txt"))
    parser.add_argument("--base-zip", type=Path, required=True)
    parser.add_argument("--system", action="append", default=[], metavar="LABEL=ZIP")
    parser.add_argument("--refine", action="append", default=[], metavar="LABEL=CACHE:LAMBDA")
    parser.add_argument("--stems-file", type=Path, help="Restrict the evaluation to the listed image stems (a stratum)")
    parser.add_argument("--scene-file", type=Path, help="mmd-r4a-scene-reviewed.json; resample whole SCENES instead of images")
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    images = validation_images(args.val_list, args.dataset)
    stems = [p.stem for p in images]
    if args.stems_file:
        stems = [s for s in stems if s in set(args.stems_file.read_text().split())]
    keep = set(stems)
    truth = {s: read_labels(args.dataset / "labels" / f"{s}.txt")[0] for s in stems}
    base = {s: v for s, v in loc.read_zip(args.base_zip).items() if s in keep}
    systems = {"baseline": base}
    for item in args.system:
        label, path = item.split("=", 1)
        systems[label] = {s: v for s, v in loc.read_zip(Path(path)).items() if s in keep}
    for item in args.refine:
        label, rest = item.split("=", 1)
        cache, lam = rest.rsplit(":", 1)
        rows = loc.read_cache(Path(cache))
        systems[label] = loc.refine(base, {s: loc.arr(loc.nms(rows[s])) for s in stems}, float(lam))

    prepared, point = {}, {}
    ones = np.ones(len(stems), np.int64)
    for name, preds in systems.items():
        prepared[name] = Prepared(preds, truth, stems)
        got = prepared[name].evaluate(ones)
        ref = score_competition(truth, preds)["by_iou"]
        err = max(abs(got[i] - ref[f"{t:.2f}"]) for i, t in enumerate(IOU_THRESHOLDS))
        if err > 1e-9:
            raise ValueError(f"Fast AP differs from the contest scorer for {name}: {err:.3e}")
        point[name] = summarize(got)
        print(f"{name}: verified against the contest scorer (max |diff| {err:.1e}), mAP {100 * point[name]['mAP50-95']:.4f}", flush=True)

    rng = np.random.default_rng(args.seed)
    if args.scene_file:
        groups = json.loads(args.scene_file.read_text(encoding="utf-8"))["scene_groups"]
        names = sorted({groups[s] for s in stems})
        sid = np.array([names.index(groups[s]) for s in stems])
        scene_draws = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=args.draws)
        draws = scene_draws[:, sid]  # every image inherits its scene's multiplicity
        print(f"scene-level resampling: {len(names)} scenes", flush=True)
    else:
        draws = rng.multinomial(len(stems), np.full(len(stems), 1 / len(stems)), size=args.draws)
    values = {name: np.zeros((args.draws, NT)) for name in prepared}
    for d in range(args.draws):
        for name, prep in prepared.items():
            values[name][d] = prep.evaluate(draws[d])
        if (d + 1) % 100 == 0:
            print(f"draw {d + 1}/{args.draws}", flush=True)

    lines = [f"# 配对图像级 bootstrap（{args.tag}，{args.draws} 次，种子 {args.seed}）", "",
             ("按**场景**有放回重采样（mmd-r4a-scene-reviewed.json，同场景图像一起进出）。" if args.scene_file else "按**图像**有放回重采样 600 张留出图（相邻帧共享场景时区间偏乐观）。") + "所有系统共用同一批抽样（配对）。"
             "快速 AP 实现已对照比赛评分器验证，差距小于 1e-9。Δ 是相对基线的百分点变化；CI 为 2.5% 到 97.5% 分位；P(Δ>0) 为抽样中 Δ 为正的比例。",
             "", "全样本点估计（%）：", "",
             "| 系统 | " + " | ".join(LABELS) + " |", "|---|" + "---:|" * len(LABELS)]
    for name, p in point.items():
        lines.append(f"| {name} | " + " | ".join(f"{100 * p[k]:.2f}" for k in LABELS) + " |")
    result = {"point": point, "draws": args.draws, "seed": args.seed, "delta": {}}
    lines += ["", "相对基线的配对差（pp）：", "", "| 系统 | 指标 | 点估计 | bootstrap 95% CI | P(Δ>0) |", "|---|---|---:|---|---:|"]
    for name in prepared:
        if name == "baseline":
            continue
        result["delta"][name] = {}
        for label in LABELS:
            if label == "mAP50-95":
                a, b = values[name].mean(1), values["baseline"].mean(1)
            else:
                a, b = values[name][:, INDEX[label]], values["baseline"][:, INDEX[label]]
            delta = 100 * (a - b)
            low, high = np.percentile(delta, [2.5, 97.5])
            est = 100 * (point[name][label] - point["baseline"][label])
            result["delta"][name][label] = {"point": est, "ci": [float(low), float(high)], "p_positive": float((delta > 0).mean())}
            lines.append(f"| {name} | {label} | {est:+.3f} | [{low:+.3f}, {high:+.3f}] | {(delta > 0).mean():.2f} |")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"bootstrap_{args.tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (args.out / f"bootstrap_{args.tag}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
