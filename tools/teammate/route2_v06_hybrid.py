"""V06-compatible HYBRID baseline on Historical600 (CPU).

V06 = frozen F1 layout with FULL (Train2000) r0/r1/b2long members + RTfull. Only the r1 family has a Historical600 candidate cache
for the full-data model (r1full_1280 / _1280_flip / _1536 / _tiles_2x2, pulled read-only from the captain's runs). The other full
members (b2long_full, r0_full) and RTfull exist only for Test1000, so they cannot be replayed. Hybrid = frozen F1 with the four r1
channels replaced by r1full + RT-DETR-1400 (class-aware NMS .70, weight 4). It is NOT V06; r1full was trained on all 2000 images, so
the 600 holdout are inside its training set: use for compatibility / complementarity / mechanism diagnostics only, never as an
independent score. Optional extra views are added exactly like route2_baseline_replace (NMS .70, one pre-registered weight).
"""

import argparse
from importlib.metadata import version
from pathlib import Path
from subprocess import check_output

from e05_competition_eval import write_json
from r3_evaluate import read_gzip, read_truth, unpack
from r4b_collect_candidates import HOLDOUT_HASH, digest, inputs
from r5a_f1_replacement import frozen_state, historical_inputs
from route2_baseline_replace import NEW_WEIGHT, RT_CACHE, RT_NMS_IOU, RT_SHA, RT_WEIGHT, load_candidates, nms
from route2_f1_replace import deltas, evaluate, missing_files

R1_CHANNELS = ("r1_1280", "r1_1280_flip", "r1_1536", "r1_tiles_2x2")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--r1full", type=Path, required=True, help="directory with r1full_<channel>.json(.gz) pulled from the captain")
    p.add_argument("--candidates", type=Path, default=Path("runs/route2_f1/candidates"))
    p.add_argument("--new", action="append", default=[], metavar="NAME[:nms]")
    p.add_argument("--new-weight", type=float, default=NEW_WEIGHT)
    p.add_argument("--dataset", type=Path, default=Path("datasets/Train2000"))
    a = p.parse_args()
    if missing_files():
        raise FileNotFoundError("Missing historical F1 inputs")
    if digest(RT_CACHE) != RT_SHA:
        raise ValueError("RT-DETR-1400 cache hash differs")
    dataset = a.dataset.resolve(strict=True)
    images, image_hash = inputs("holdout", dataset)
    stems = [i.stem for i in images]
    recipe, channels, weights, report = frozen_state()
    members, _ = historical_inputs(images, channels, report)
    provenance = {}
    for ch in R1_CHANNELS:
        import json
        sidecar = json.loads((a.r1full / f"r1full_{ch[3:]}.json").read_text(encoding="utf-8"))
        path = a.r1full / f"r1full_{ch[3:]}.json.gz"
        if (sidecar["status"] != "complete" or sidecar["holdout_sha256"] != HOLDOUT_HASH or sidecar["image_list_sha256"] != image_hash
                or digest(path) != sidecar["candidate_sha256"]):
            raise ValueError(f"r1full cache does not match the frozen holdout: {path}")
        rows = unpack(read_gzip(path))
        if rows.keys() != set(stems):
            raise ValueError(f"r1full image IDs differ: {path}")
        members[ch] = rows
        provenance[ch] = {"candidate_sha256": sidecar["candidate_sha256"], "checkpoint_sha256": sidecar["checkpoint_sha256"]}
    rt = unpack(read_gzip(RT_CACHE))
    members["RT"] = {s: nms(rt[s], RT_NMS_IOU) for s in stems}
    extras = {}
    for item in a.new:
        name, _, flag = item.partition(":")
        sidecar, rows = load_candidates(name, a.candidates, images, image_hash)
        extras[item] = (sidecar, {s: nms(r, RT_NMS_IOU) for s, r in rows.items()} if flag == "nms" else rows)
    truth, dimensions = read_truth(images)
    a.output.mkdir(parents=True, exist_ok=False)
    base_ch, base_w = (*channels, "RT"), [*weights, RT_WEIGHT]
    records = {"HYB:F1h": evaluate("HYB-F1h", truth, dimensions, channels, weights, members, a.output, members["r1_1280"])}
    records["HYB:F1h+RT4"] = evaluate("HYB-F1h-RT4", truth, dimensions, base_ch, base_w, members, a.output, members["RT"])
    for item, (sidecar, rows) in extras.items():
        case = f"HYB:F1h+RT4+{item}"
        records[case] = evaluate(f"HYB-{item.replace(':', '_')}", truth, dimensions, (*base_ch, "NEW"), [*base_w, a.new_weight],
                                 {**members, "NEW": rows}, a.output, rows)
        records[case]["delta_vs_hybrid"] = deltas(records[case], records["HYB:F1h+RT4"])
    write_json(a.output / "comparison.json", {
        "protocol": "route2-v06-hybrid-v1", "rt_cache_sha256": RT_SHA, "rt_nms_iou": RT_NMS_IOU, "rt_weight": RT_WEIGHT,
        "new_member_weight": a.new_weight, "holdout_sha256": HOLDOUT_HASH, "r1full": provenance, "cases": records,
        "candidate_records": {k: v[0] for k, v in extras.items()}, "versions": {k: version(k) for k in ("numpy", "numba", "ensemble_boxes")},
        "git_commit": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "interpretation": "r1full saw the 600 holdout images in training; compatibility/mechanism diagnostics only, not independent"})
    lines = ["| case | mAP50-95 | AP75 | AP90 | AP95 | d vs hybrid (pp) |", "|---|---:|---:|---:|---:|---:|"]
    for name, r in records.items():
        s = r["score"]
        d = r.get("delta_vs_hybrid", {}).get("metrics_pp", {}).get("mAP50-95")
        lines.append(f"| {name} | {100 * s['mAP50-95']:.4f} | {100 * s['AP75']:.4f} | {100 * s['by_iou']['0.90']:.4f} | "
                     f"{100 * s['by_iou']['0.95']:.4f} | {'' if d is None else f'{d:+.4f}'} |")
    (a.output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
