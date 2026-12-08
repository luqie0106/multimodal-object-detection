"""Score C4 H600 candidates: frozen historical cache vs same-GPU square vs 768x1344 rectangle (single model).

CPU only. Each bank is scored as raw top100 and class-NMS .70 top100 (submit(rows, 0)); scene bootstrap shares the
draws of research/spatial_edge/rescore_pools.py (seed 20261207, 600 draws). Pairs: rect-square, square-frozen.
H600 only, no Test1000, no parameter search.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def main(a):
    root = a.root.resolve(strict=True)
    os.chdir(root)
    sys.path[:0] = [str(root), str(root / "runs/ops/spatial-edge-20261207/inputs/source")]
    sys.dont_write_bytecode = True
    import numpy as np
    import r15_score as P
    import r38_r39_evaluate as E
    from dfine_bootstrap import Prepared
    from postproc_eval import submit
    from r9_cpu.d2_rt_duplicates_lib import nms
    from research.r45 import evaluate as Eval

    t0 = time.monotonic()
    spec = P.read(root / "mmd_r38_r39_v16.json")
    stems = [p.stem for p in Eval.validation_images(Eval.checked(root, spec["manifest"]), root)]
    folds = P.read(Eval.checked(root, spec["folds"]))["folds"]
    scene = {r["stem"]: r["scene"] for rows in folds for r in rows}
    truth, _ = E.truth_inputs(root, spec, stems)
    banks = {"frozen": root / "runs/incoming/r43-c4/endpoint/candidates.json.gz",
             "square": a.run / "square_gpu.json.gz", "rect": a.run / "rect_gpu.json.gz"}
    arms = {}
    for name, path in banks.items():
        raw = P.read(path)
        if set(raw) != set(stems):
            raise ValueError(f"{name}: stems differ from H600")
        bank = E.unpack({s: raw[s] for s in stems})
        arms[f"{name}/raw"] = {s: submit(bank[s], 0) for s in stems}
        arms[f"{name}/nms70"] = {s: submit(nms(bank[s], .7), 0) for s in stems}
    scenes = sorted({scene[s] for s in stems})
    sid = np.array([scenes.index(scene[s]) for s in stems])
    draws = np.random.default_rng(20261207).multinomial(len(scenes), np.full(len(scenes), 1 / len(scenes)),
                                                        size=600)[:, sid]
    ones = np.ones(len(stems), np.int64)
    idx = {"AP50": 0, "AP75": 5, "AP90": 8, "AP95": 9}
    prep = {k: Prepared(v, truth, stems) for k, v in arms.items()}
    point = {k: p.evaluate(ones) for k, p in prep.items()}
    dv = {k: np.array([p.evaluate(d) for d in draws]) for k, p in prep.items()}
    met = {k: E.metrics(truth, v) for k, v in arms.items()}

    def stat(x, y, key):
        f = (lambda v: v.mean(1)) if key == "mAP50-95" else (lambda v, i=idx[key]: v[:, i])
        pf = (lambda v: v.mean()) if key == "mAP50-95" else (lambda v, i=idx[key]: v[i])
        lo, hi = np.percentile(100 * (f(dv[x]) - f(dv[y])), [2.5, 97.5])
        return {"delta_pp": 100 * float(pf(point[x]) - pf(point[y])), "ci95_pp": [float(lo), float(hi)]}

    out = {"schema": "mmd-c4-rect-h600-score-v1", "scope": "H600 only; CPU; no Test1000",
           "bootstrap": {"scenes": len(scenes), "draws": 600, "seed": 20261207},
           "metrics": {k: {m: met[k][m] for m in P.KEYS} for k in arms},
           "bank_sha256": {n: P.sha(p) for n, p in banks.items()}, "pairs": {}}
    for kind in ("raw", "nms70"):
        for x, y in (("rect", "square"), ("square", "frozen"), ("rect", "frozen")):
            out["pairs"][f"{x}-{y}/{kind}"] = {k: stat(f"{x}/{kind}", f"{y}/{kind}", k) for k in ("mAP50-95", *idx)}
    out["seconds"] = time.monotonic() - t0
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, indent=1))
    for k in arms:
        print(f"{k:14s} mAP {100 * met[k]['mAP50-95']:.3f}  AP75 {100 * met[k]['AP75']:.2f}  AP90 {100 * met[k]['AP90']:.2f}  AP95 {100 * met[k]['AP95']:.2f}")
    for k, v in out["pairs"].items():
        m = v["mAP50-95"]
        print(f"{k:22s} {m['delta_pp']:+.3f} [{m['ci95_pp'][0]:+.2f},{m['ci95_pp'][1]:+.2f}]  AP90 {v['AP90']['delta_pp']:+.2f}  AP95 {v['AP95']['delta_pp']:+.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True, help="results dir of gpu_h600.py")
    ap.add_argument("--output", type=Path, required=True)
    main(ap.parse_args())
