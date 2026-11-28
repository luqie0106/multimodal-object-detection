"""Added-view complementarity on the V07-proxy baseline (frozen F1 + RT-DETR-1400 at 1024 and 1280, class-aware NMS .70 each, weights 2/2).

Replay must reproduce the captain's recorded 0.53327756 (R12 rt1024_2_highres1280_2) within 1e-6, and the strong baseline 0.5298393701 within 1e-7,
otherwise nothing is scored. Each extra view is added once (NMS .70, weight 1 unless --new-weight), pre-registered, no search.
Historical600 exploratory: the F1 members and RT weights were selected on these images.
"""

import argparse
import json
from importlib.metadata import version
from math import isclose
from pathlib import Path
from subprocess import check_output

from e05_competition_eval import write_json
from r3_evaluate import read_gzip, read_truth, unpack
from r4b_collect_candidates import HOLDOUT_HASH, digest, inputs
from r5a_f1_replacement import frozen_state, historical_inputs
from route2_baseline_replace import EXPECTED, NEW_WEIGHT, RT_CACHE, RT_NMS_IOU, RT_SHA, load_candidates, nms
from route2_f1_replace import deltas, evaluate, missing_files

EXPECTED_V07 = 0.53327756


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rt1280", type=Path, required=True, help="captain's R12 highres1280 candidates.json.gz (H600)")
    p.add_argument("--rt1280-sha", required=True)
    p.add_argument("--candidates", type=Path, default=Path("runs/route2_f1/candidates"))
    p.add_argument("--new", action="append", default=[], metavar="NAME[:nms]")
    p.add_argument("--new-weight", type=float, default=NEW_WEIGHT)
    p.add_argument("--dataset", type=Path, default=Path("datasets/Train2000"))
    a = p.parse_args()
    if missing_files():
        raise FileNotFoundError("Missing historical F1 inputs")
    if digest(RT_CACHE) != RT_SHA or digest(a.rt1280) != a.rt1280_sha:
        raise ValueError("RT cache hash differs from the pinned value")
    images, image_hash = inputs("holdout", a.dataset.resolve(strict=True))
    stems = [i.stem for i in images]
    recipe, channels, weights, report = frozen_state()
    members, _ = historical_inputs(images, channels, report)
    rt, rt80 = unpack(read_gzip(RT_CACHE)), unpack(read_gzip(a.rt1280))
    members["RT"] = {s: nms(rt[s], RT_NMS_IOU) for s in stems}
    members["RT1280"] = {s: nms(rt80[s], RT_NMS_IOU) for s in stems}
    extras = {}
    for item in a.new:
        name, _, flag = item.partition(":")
        sidecar, rows = load_candidates(name, a.candidates, images, image_hash)
        extras[item] = (sidecar, {s: nms(r, RT_NMS_IOU) for s, r in rows.items()} if flag == "nms" else rows)
    truth, dimensions = read_truth(images)
    a.output.mkdir(parents=True, exist_ok=False)
    c4, w4 = (*channels, "RT"), [*weights, 4.0]
    c7, w7 = (*channels, "RT", "RT1280"), [*weights, 2.0, 2.0]
    records = {"F1+RT4": evaluate("F1+RT4", truth, dimensions, c4, w4, members, a.output, members["RT"])}
    if not isclose(records["F1+RT4"]["score"]["mAP50-95"], EXPECTED, abs_tol=1e-7):
        raise ValueError("F1+RT4 replay does not reproduce the recorded 0.5298393701")
    records["V07proxy"] = evaluate("V07proxy", truth, dimensions, c7, w7, members, a.output, members["RT1280"])
    got = records["V07proxy"]["score"]["mAP50-95"]
    if not isclose(got, EXPECTED_V07, abs_tol=1e-6):
        raise ValueError(f"V07-proxy replay {100 * got:.6f}% differs from the recorded 53.327756%")
    print(f"replay ok: F1+RT4 {100 * EXPECTED:.6f}%, V07-proxy {100 * got:.6f}%", flush=True)
    for item, (sidecar, rows) in extras.items():
        case = f"V07proxy+{item}" + ("" if a.new_weight == NEW_WEIGHT else f"[w{a.new_weight:g}]")
        records[case] = evaluate(f"V07-{item.replace(':', '_')}", truth, dimensions, (*c7, "NEW"), [*w7, a.new_weight],
                                 {**members, "NEW": rows}, a.output, rows)
        records[case]["delta_vs_v07proxy"] = deltas(records[case], records["V07proxy"])
    write_json(a.output / "comparison.json", {
        "protocol": "route2-v07proxy-v1", "expected": EXPECTED_V07, "holdout_sha256": HOLDOUT_HASH, "rt1280_sha256": a.rt1280_sha,
        "new_member_weight": a.new_weight, "cases": records, "candidate_records": {k: v[0] for k, v in extras.items()},
        "versions": {k: version(k) for k in ("numpy", "numba", "ensemble_boxes")},
        "git_commit": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "interpretation": "Historical600 exploratory; F1 members and RT weights were selected on this holdout"})
    lines = ["| case | mAP50-95 | AP75 | AP90 | AP95 | d vs V07proxy (pp) |", "|---|---:|---:|---:|---:|---:|"]
    for name, r in records.items():
        s = r["score"]
        d = r.get("delta_vs_v07proxy", {}).get("metrics_pp", {}).get("mAP50-95")
        lines.append(f"| {name} | {100 * s['mAP50-95']:.4f} | {100 * s['AP75']:.4f} | {100 * s['by_iou']['0.90']:.4f} | "
                     f"{100 * s['by_iou']['0.95']:.4f} | {'' if d is None else f'{d:+.4f}'} |")
    (a.output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
