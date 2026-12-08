"""Minimal H600 score for P0: one diagnostic bank vs RGB Final60 only.

This preserves the v2 score contract (NMS .70, seed 20261207, 600 paired
scene-bootstrap draws) and the same evaluator primitives, while avoiding extra
reference banks that are not needed for the EMA/BN attribution question.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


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

    started = time.monotonic()
    spec = P.read(root / "mmd_r38_r39_v16.json")
    stems = [p.stem for p in Eval.validation_images(Eval.checked(root, spec["manifest"]), root)]
    folds = P.read(Eval.checked(root, spec["folds"]))["folds"]
    scene = {r["stem"]: r["scene"] for rows in folds for r in rows}
    truth, _ = E.truth_inputs(root, spec, stems)

    def bank(path):
        raw = P.read(path)
        if set(raw) != set(stems):
            raise ValueError(f"{path}: candidate stems differ from H600")
        packed = E.unpack({s: raw[s] for s in stems})
        return {s: packed[s] for s in stems}

    current_path = a.exports / "real/candidates.json.gz"
    current = bank(current_path)
    reference = bank(a.reference)
    arms = {f"{a.arm}/raw": {s: submit(current[s], 0) for s in stems},
            f"{a.arm}/nms70": {s: submit(nms(current[s], .7), 0) for s in stems},
            "rgb60/raw": {s: submit(reference[s], 0) for s in stems},
            "rgb60/nms70": {s: submit(nms(reference[s], .7), 0) for s in stems}}
    scenes = sorted({scene[s] for s in stems})
    sid = np.array([scenes.index(scene[s]) for s in stems])
    draws = np.random.default_rng(20261207).multinomial(len(scenes), np.full(len(scenes), 1 / len(scenes)), size=600)[:, sid]
    ones = np.ones(len(stems), np.int64)
    idx = {"AP50": 0, "AP75": 5, "AP90": 8, "AP95": 9}
    prep = {k: Prepared(v, truth, stems) for k, v in arms.items()}
    point = {k: p.evaluate(ones) for k, p in prep.items()}
    boot = {k: np.array([p.evaluate(d) for d in draws]) for k, p in prep.items()}
    metrics = {k: E.metrics(truth, v) for k, v in arms.items()}

    def stat(metric):
        f = (lambda v: v.mean(1)) if metric == "mAP50-95" else (lambda v: v[:, idx[metric]])
        pf = (lambda v: v.mean()) if metric == "mAP50-95" else (lambda v: v[idx[metric]])
        lo, hi = np.percentile(100 * (f(boot[f"{a.arm}/nms70"]) - f(boot["rgb60/nms70"])), [2.5, 97.5])
        return {"delta_pp": 100 * float(pf(point[f"{a.arm}/nms70"]) - pf(point["rgb60/nms70"])),
                "ci95_pp": [float(lo), float(hi)]}

    report = {"schema": "mmd-align-p0-h600-score-v1", "arm": a.arm,
              "scope": "H600 diagnostic; CPU score; no Test1000", "nms_iou": .7,
              "bootstrap": {"method": "paired scene multinomial", "scenes": len(scenes), "draws": 600, "seed": 20261207},
              "source_scorer_sha256": sha(root / "research/rpsb_v2/score.py"),
              "banks": {f"{a.arm}_real": sha(current_path), "rgb60": sha(a.reference)},
              "metrics": {k: {m: metrics[k][m] for m in P.KEYS} for k in metrics},
              "pairs": {f"{a.arm}_real-rgb60/nms70": {k: stat(k) for k in ("mAP50-95", *idx)}},
              "seconds": time.monotonic() - started}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1))
    m = report["pairs"][f"{a.arm}_real-rgb60/nms70"]["mAP50-95"]
    print(json.dumps({"arm": a.arm, "delta_pp": m["delta_pp"], "ci95_pp": m["ci95_pp"],
                      "seconds": report["seconds"]}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--exports", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args())
