"""Paired H600 scene-bootstrap comparisons between already exported P0 banks."""
import argparse
import gzip
import hashlib
import json
import os
import sys
import time
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def parse_named(items):
    out = {}
    for item in items:
        key, path = item.split("=", 1)
        if key in out:
            raise ValueError(f"duplicate bank name: {key}")
        out[key] = Path(path)
    return out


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

    banks, digests = {}, {}
    for name, path in parse_named(a.bank).items():
        if path.name.endswith(".gz"):
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                raw = json.load(stream)
        else:
            raw = json.loads(path.read_text())
        if set(raw) != set(stems):
            raise ValueError(f"{name}: candidate stems differ from H600")
        packed = E.unpack({s: raw[s] for s in stems})
        banks[name] = {s: submit(nms(packed[s], .7), 0) for s in stems}
        digests[name] = sha(path)

    names = sorted(banks)
    if len(names) < 2:
        raise ValueError("at least two candidate banks are required")
    scenes = sorted({scene[s] for s in stems})
    sid = np.array([scenes.index(scene[s]) for s in stems])
    draws = np.random.default_rng(20261207).multinomial(len(scenes), np.full(len(scenes), 1 / len(scenes)), size=600)[:, sid]
    ones = np.ones(len(stems), np.int64)
    idx = {"AP50": 0, "AP75": 5, "AP90": 8, "AP95": 9}
    prep = {name: Prepared(bank, truth, stems) for name, bank in banks.items()}
    point = {name: prepared.evaluate(ones) for name, prepared in prep.items()}
    boot = {name: np.array([prepared.evaluate(draw) for draw in draws]) for name, prepared in prep.items()}
    metrics = {name: E.metrics(truth, bank) for name, bank in banks.items()}

    def stat(left, right, metric):
        fn = (lambda values: values.mean(1)) if metric == "mAP50-95" else (lambda values: values[:, idx[metric]])
        pfn = (lambda values: values.mean()) if metric == "mAP50-95" else (lambda values: values[idx[metric]])
        lo, hi = np.percentile(100 * (fn(boot[left]) - fn(boot[right])), [2.5, 97.5])
        return {"delta_pp": 100 * float(pfn(point[left]) - pfn(point[right])),
                "ci95_pp": [float(lo), float(hi)]}

    requested = a.pair or [f"{names[0]}={names[1]}"]
    pairs = {}
    for pair in requested:
        left, right = pair.split("=", 1)
        if left not in banks or right not in banks:
            raise ValueError(f"unknown requested pair: {pair}")
        pairs[f"{left}-{right}/nms70"] = {metric: stat(left, right, metric) for metric in ("mAP50-95", *idx)}
    result = {"schema": "mmd-align-p0-paired-score-v1", "scope": "H600 diagnostic; CPU only; no Test1000",
              "nms_iou": .7, "bootstrap": {"method": "paired scene multinomial", "scenes": len(scenes),
                                               "draws": 600, "seed": 20261207},
              "source_scorer_sha256": sha(root / "research/rpsb_v2/score.py"),
              "candidate_sha256": digests,
              "metrics": {name: {metric: metrics[name][metric] for metric in P.KEYS} for name in names},
              "pairs": pairs, "seconds": time.monotonic() - started}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1))
    print(json.dumps({"pairs": {name: value["mAP50-95"] for name, value in pairs.items()},
                      "seconds": result["seconds"]}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--bank", action="append", default=[], help="name=path (repeatable)")
    p.add_argument("--pair", action="append", default=[], help="left=right (repeatable)")
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args())
