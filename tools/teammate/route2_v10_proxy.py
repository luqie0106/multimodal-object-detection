"""V10 frozen H600 proxy replay (CPU), and the paired DEIMv2-slot comparison used to value an RGB+IR DEIMv2.

Recipe (mmd_r20_v10.json / mmd_r14_v09.json on origin/main, read-only): the 12 frozen F1 YOLO members with their F1 weights x 0.3181818181818182
(total 3.5), RT-DETR-1400 (NMS .70, w2), DEIM Native Final (NMS .70, w2), RF-DETR Medium Final (NMS .70, w4), and for V10 the DEIMv2-L Best87
(NMS .70, w4); WBF IoU .75, avg, no overflow, conf > .001, top 100. The replay must reproduce the recorded V09 proxy 56.859911% and V10 proxy
58.462119% or nothing else is scored.

--swap LABEL=PATH   replace the DEIMv2 slot (same NMS .70, same weight 4) by another candidate cache: the paired comparison
                    "DEIMv2 RGB control vs DEIMv2 RGB+IR in the same slot".
--add  LABEL=PATH[:W]  add one more view on top of V10 (default weight 1, NMS .70).
Historical600 exploratory: F1 members, member weights and the DEIMv2 checkpoint (Best87) were all selected on these 600 images.
"""

import argparse
from importlib.metadata import version
from math import isclose
from pathlib import Path
from subprocess import check_output

from e05_competition_eval import write_json
from r3_evaluate import read_gzip, read_truth, unpack
from r4b_collect_candidates import HOLDOUT_HASH, digest, inputs
from r5a_f1_replacement import frozen_state, historical_inputs
from route2_baseline_replace import RT_CACHE, RT_SHA, nms
from route2_f1_replace import deltas, evaluate, missing_files

SCALE = 0.3181818181818182
NMS = 0.70
EXPECT = {"V09": 0.5685991135610517, "V10": 0.58462119}
TOL = {"V09": 1e-9, "V10": 1e-8}


def load(path, stems):
    rows = unpack(read_gzip(path))
    if rows.keys() != set(stems):
        raise ValueError(f"candidate image IDs differ from the 600 holdout images: {path}")
    return {s: nms(rows[s], NMS) for s in stems}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rf", type=Path, required=True)
    p.add_argument("--deim", type=Path, required=True)
    p.add_argument("--deimv2", type=Path, required=True)
    p.add_argument("--swap", action="append", default=[], metavar="LABEL=PATH")
    p.add_argument("--add", action="append", default=[], metavar="LABEL=PATH[:W]")
    p.add_argument("--dataset", type=Path, default=Path("datasets/Train2000"))
    a = p.parse_args()
    if missing_files():
        raise FileNotFoundError("Missing historical F1 inputs")
    if digest(RT_CACHE) != RT_SHA:
        raise ValueError("RT-DETR-1400 cache hash differs from the pinned value")
    images, _ = inputs("holdout", a.dataset.resolve(strict=True))
    stems = [i.stem for i in images]
    recipe, channels, weights, report = frozen_state()
    members, _ = historical_inputs(images, channels, report)
    members["RT"] = load(RT_CACHE, stems)
    members["DEIM"] = load(a.deim, stems)
    members["RF"] = load(a.rf, stems)
    members["DEIMV2"] = load(a.deimv2, stems)
    f1w = [w * SCALE for w in weights]
    truth, dimensions = read_truth(images)
    a.output.mkdir(parents=True, exist_ok=False)
    c9, w9 = (*channels, "RT", "DEIM", "RF"), [*f1w, 2.0, 2.0, 4.0]
    c10, w10 = (*c9, "DEIMV2"), [*w9, 4.0]
    records = {"V09": evaluate("V09", truth, dimensions, c9, w9, members, a.output, members["RF"])}
    records["V10"] = evaluate("V10", truth, dimensions, c10, w10, members, a.output, members["DEIMV2"])
    for name in ("V09", "V10"):
        got = records[name]["score"]["mAP50-95"]
        if not isclose(got, EXPECT[name], abs_tol=TOL[name]):
            raise ValueError(f"{name} replay {100 * got:.6f}% differs from the recorded {100 * EXPECT[name]:.6f}%; stopped")
    print(f"replay ok: V09 {100 * records['V09']['score']['mAP50-95']:.6f}%, V10 {100 * records['V10']['score']['mAP50-95']:.6f}%", flush=True)
    for item in a.swap:
        label, path = item.split("=", 1)
        rows = load(Path(path), stems)
        case = f"V10[DEIMv2<-{label}]"
        records[case] = evaluate(case, truth, dimensions, c10, w10, {**members, "DEIMV2": rows}, a.output, rows)
        records[case]["delta_vs_v10"] = deltas(records[case], records["V10"])
    for item in a.add:
        label, rest = item.split("=", 1)
        path, _, weight = rest.partition(":")
        rows = load(Path(path), stems)
        case = f"V10+{label}[w{weight or '1'}]"
        records[case] = evaluate(case, truth, dimensions, (*c10, "NEW"), [*w10, float(weight or 1)], {**members, "NEW": rows}, a.output, rows)
        records[case]["delta_vs_v10"] = deltas(records[case], records["V10"])
    write_json(a.output / "comparison.json", {
        "protocol": "route2-v10-proxy-v1", "expected": EXPECT, "holdout_sha256": HOLDOUT_HASH, "f1_scale": SCALE, "nms": NMS,
        "inputs": {k: {"path": str(v), "sha256": digest(v)} for k, v in (("rf", a.rf), ("deim", a.deim), ("deimv2", a.deimv2))},
        "cases": records, "versions": {k: version(k) for k in ("numpy", "numba", "ensemble_boxes")},
        "git_commit": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "interpretation": "Historical600 exploratory; F1 members, member weights and the DEIMv2 Best87 checkpoint were selected on this holdout"})
    lines = ["| case | mAP50-95 | AP75 | AP90 | AP95 | d vs V10 (pp) |", "|---|---:|---:|---:|---:|---:|"]
    for name, r in records.items():
        s = r["score"]
        d = r.get("delta_vs_v10", {}).get("metrics_pp", {}).get("mAP50-95")
        lines.append(f"| {name} | {100 * s['mAP50-95']:.4f} | {100 * s['AP75']:.4f} | {100 * s['by_iou']['0.90']:.4f} | "
                     f"{100 * s['by_iou']['0.95']:.4f} | {'' if d is None else f'{d:+.4f}'} |")
    (a.output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
