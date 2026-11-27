"""Latest strong baseline replay (R9-B enhanced: frozen F1 12 members + RT-DETR-1400 with class-aware NMS 0.70, weight 4)
and independent-increment checks for a new member.

The replay must reproduce the captain's recorded 0.5298393701059879 (mmd_r9b_enhanced.json, h600_evidence) within 1e-7,
otherwise nothing else is scored. Members, order, weights, WBF IoU 0.75, avg, Top-100 come from the frozen config through
route2_f1_replace helpers; the RT cache is hash-pinned. The new member is added as one extra view with a single
pre-registered weight (no search). Controls add a plain YOLO RGB model with the same treatment.
"""

import argparse
from importlib.metadata import version
from math import isclose
from pathlib import Path
from subprocess import check_output

import numpy as np

from e05_competition_eval import write_json
from r3_evaluate import read_gzip, read_truth, unpack
from r4b_collect_candidates import HOLDOUT_HASH, digest, inputs
from r5a_f1_replacement import frozen_state, historical_inputs
from route2_f1_replace import deltas, evaluate, missing_files

RT_CACHE = Path("runs/val/rt_baseline/rt1400_candidates.json.gz")
RT_SHA = "4263af9034293d800b2ba76678bde7eef52f5bec89c295a3ac9c9357a4237725"  # pinned in the captain's r9_cpu/base.py
RT_NMS_IOU, RT_WEIGHT = 0.70, 4.0
EXPECTED = 0.5298393701059879  # F1 + RT-1400 NMS .70 weight 4, recorded in mmd_r9b_enhanced.json
NEW_WEIGHT = 1.0  # pre-registered; not tuned


def nms(rows, threshold):
    """Class-aware greedy NMS, suppressing IoU > threshold (same rule as the captain's replay)."""
    kept = []
    for category in {box.category for box in rows}:
        ranked = sorted((b for b in rows if b.category == category), key=lambda b: -b.confidence)
        xyxy = np.array([b.xyxy for b in ranked], float)
        x1 = np.maximum(xyxy[:, None, 0], xyxy[None, :, 0])
        y1 = np.maximum(xyxy[:, None, 1], xyxy[None, :, 1])
        x2 = np.minimum(xyxy[:, None, 2], xyxy[None, :, 2])
        y2 = np.minimum(xyxy[:, None, 3], xyxy[None, :, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        area = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
        union = area[:, None] + area[None, :] - inter
        iou = np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)
        alive = np.ones(len(ranked), bool)
        for i in range(len(ranked)):
            if alive[i]:
                alive[i + 1:] &= ~(iou[i, i + 1:] > threshold)
                kept.append(ranked[i])
    return kept


def load_candidates(name, root, images, image_hash):
    """Same identity checks as route2_f1_replace.load_route2, but any input size (D-FINE uses 640, YOLO 1024)."""
    import json

    sidecar = json.loads((root / f"{name}.json").read_text(encoding="utf-8"))
    path = root / f"{name}.json.gz"
    if (sidecar.get("status") != "complete" or sidecar["holdout_sha256"] != HOLDOUT_HASH
            or sidecar["image_list_sha256"] != image_hash or digest(path) != sidecar["candidate_sha256"]):
        raise ValueError(f"Candidate cache does not match the frozen holdout run: {path}")
    rows = unpack(read_gzip(path))
    if rows.keys() != {image.stem for image in images}:
        raise ValueError(f"Candidate IDs differ from the 600 holdout images: {path}")
    return sidecar, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, default=Path("runs/route2_f1/candidates"))
    parser.add_argument("--new", action="append", default=[], metavar="NAME[:nms]",
                        help="Route 2 candidate cache to add as one extra view; ':nms' applies class-aware NMS .70 first")
    parser.add_argument("--control", action="append", default=[], metavar="NAME", help="Plain YOLO control added the same way")
    parser.add_argument("--new-weight", type=float, default=NEW_WEIGHT, help="WBF weight of the added view (default 1, pre-registered)")
    parser.add_argument("--dataset", type=Path, default=Path("datasets/Train2000"))
    args = parser.parse_args()
    missing = missing_files()
    if missing:
        raise FileNotFoundError("Missing historical F1 inputs: " + ", ".join(missing))
    if digest(RT_CACHE) != RT_SHA:
        raise ValueError("RT-DETR-1400 candidate cache hash differs from the pinned value")
    dataset = args.dataset.resolve(strict=True)
    images, image_hash = inputs("holdout", dataset)
    recipe, channels, weights, report = frozen_state()
    members, provenance = historical_inputs(images, channels, report)
    stems = [image.stem for image in images]
    rt = unpack(read_gzip(RT_CACHE))
    if rt.keys() != set(stems):
        raise ValueError("RT cache image IDs differ from the 600 holdout images")
    members = {**members, "RT": {s: nms(rt[s], RT_NMS_IOU) for s in stems}}

    extras, used = {}, []
    for item in [*args.new, *args.control]:
        name, _, flag = item.partition(":")
        sidecar, rows = load_candidates(name, args.candidates, images, image_hash)
        extras[item] = (sidecar, {s: nms(r, RT_NMS_IOU) for s, r in rows.items()} if flag == "nms" else rows)  # keyed by item: X and X:nms are different inputs
        used.append((item, name))
    truth, dimensions = read_truth(images)
    args.output.mkdir(parents=True, exist_ok=False)

    base_channels, base_weights = (*channels, "RT"), [*weights, RT_WEIGHT]
    records = {"F1": evaluate("F1", truth, dimensions, channels, weights, members, args.output, members["r0_1024"])}
    records["F1+RT4"] = evaluate("F1+RT4", truth, dimensions, base_channels, base_weights, members, args.output, members["RT"])
    got = records["F1+RT4"]["score"]["mAP50-95"]
    if not isclose(got, EXPECTED, abs_tol=1e-7):
        write_json(args.output / "replay_mismatch.json", {"replayed": got, "expected": EXPECTED})
        raise ValueError(f"F1+RT4 replay {100 * got:.6f}% differs from the recorded {100 * EXPECTED:.6f}%; stopped")
    print(f"strong-baseline replay reproduces {100 * EXPECTED:.6f}% (|diff| {abs(got - EXPECTED):.2e})", flush=True)
    for item, name in used:
        sidecar, rows = extras[item]
        case = f"F1+RT4+{name}" + ("(nms)" if item.endswith(":nms") else "") + ("" if args.new_weight == NEW_WEIGHT else f"[w{args.new_weight:g}]")
        records[case] = evaluate(case, truth, dimensions, (*base_channels, "NEW"), [*base_weights, args.new_weight],
                                 {**members, "NEW": rows}, args.output, rows)
    for name in records:
        if name not in ("F1", "F1+RT4"):
            records[name]["delta_vs_strong_baseline"] = deltas(records[name], records["F1+RT4"])
    write_json(args.output / "comparison.json", {
        "protocol": "route2-strong-baseline-v1", "expected_baseline": EXPECTED, "rt_cache_sha256": RT_SHA,
        "rt_nms_iou": RT_NMS_IOU, "rt_weight": RT_WEIGHT, "new_member_weight": args.new_weight, "holdout_sha256": HOLDOUT_HASH,
        "channels": list(base_channels), "weights": base_weights, "cases": records,
        "candidate_records": {item: extras[item][0] for item, _ in used},
        "versions": {pkg: version(pkg) for pkg in ("numpy", "numba", "ensemble_boxes")},
        "git_commit": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "interpretation": "Historical600 exploratory; F1 members and the RT weight were selected on this holdout",
    })
    lines = ["| case | mAP50-95 | AP50 | AP75 | AP90 | AP95 | d vs F1+RT4 (pp) |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, record in records.items():
        s = record["score"]
        delta = record.get("delta_vs_strong_baseline", {}).get("metrics_pp", {}).get("mAP50-95")
        lines.append(f"| {name} | {100 * s['mAP50-95']:.4f} | {100 * s['mAP50']:.4f} | {100 * s['AP75']:.4f} | "
                     f"{100 * s['by_iou']['0.90']:.4f} | {100 * s['by_iou']['0.95']:.4f} | "
                     f"{'' if delta is None else f'{delta:+.4f}'} |")
    (args.output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
