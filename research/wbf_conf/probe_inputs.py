"""Read-only probe of the frozen H600 candidate caches used by V35-V38 (names, weights, NMS, confidence floor, caps).

Run on tianxuan via stdin. Writes one JSON file; prints only its path. No GPU, no Test1000, no labels.
"""
import importlib.metadata as md
import inspect
import json
import os
import sys
import time
from pathlib import Path

root = Path("/home/luqie/projects/mmd")
os.chdir(root)
sys.dont_write_bytecode = True
sys.path[:0] = [str(root), str(root / "runs/ops/spatial-edge-20261207/inputs/source")]
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import ensemble_boxes
import ensemble_boxes.ensemble_boxes_wbf as W

import r15_score as P
from research.r45 import evaluate as Eval

started = time.monotonic()
out = {"ensemble_boxes": {"version": md.version("ensemble_boxes"), "file": ensemble_boxes.__file__,
                          "has_absent_model_aware": "absent_model_aware_avg" in inspect.getsource(W.weighted_boxes_fusion),
                          "get_weighted_box_src_sha": __import__("hashlib").sha256(
                              inspect.getsource(W.get_weighted_box).encode()).hexdigest()}}
recipe, _ = Eval.frozen_assets(root)
spec = P.read(root / "mmd_r38_r39_v16.json")
stems = [p.stem for p in Eval.validation_images(Eval.checked(root, spec["manifest"]), root)]
base_records, extras = Eval.source_records(root, spec)
desc = P.read(root / "research/round8/box_inputs.json")
final_record = {**next(r for r in desc["banks"] if r["name"] == "Final"), "name": "Final"}
c3_record = {"name": "C3", "path": "runs/ops/r38-c3/endpoint/candidates.json.gz",
             "sha256": "168e1c920eed4ef801ebb4ce8435debaf43f839ab4abf1fce173bd291466d9cc"}
records = [*base_records, extras["Best"], extras["C4"], c3_record, final_record]
THR = (0.001, 0.003, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25)
rows = []
for rec in records:
    bank = Eval.load_bank(root, rec, stems)
    counts = np.array([len(bank[s]) for s in stems])
    conf = np.concatenate([[b.confidence for b in bank[s]] for s in stems]) if counts.sum() else np.zeros(0)
    raw = P.read(Eval.checked(root, rec))
    for key in rec.get("selector", "").replace("\\", ".").split("."):
        if key:
            raw = raw[key]
    raw_counts = np.array([len(raw[s]) for s in stems])
    rows.append({
        "name": rec["name"], "weight": rec.get("weight"), "nms": rec.get("nms"), "path": rec["path"],
        "boxes_after_nms": int(counts.sum()), "boxes_raw_cache": int(raw_counts.sum()),
        "per_image_max_after_nms": int(counts.max()), "per_image_max_raw": int(raw_counts.max()),
        "images_raw_ge_300": int((raw_counts >= 300).sum()), "images_raw_ge_1000": int((raw_counts >= 1000).sum()),
        "min_conf": float(conf.min()), "quantiles": {q: float(np.quantile(conf, q)) for q in (.01, .1, .5, .9, .99)},
        "frac_ge": {str(t): float((conf >= t).mean()) for t in THR},
        "count_ge": {str(t): int((conf >= t).sum()) for t in THR},
    })
out["streams"] = rows
out["n_base_records"] = len(base_records)
out["base_names"] = [r["name"] for r in base_records]
out["witnesses"] = spec["witnesses"]
out["seconds"] = time.monotonic() - started
dest = root / "runs/ops/wbf-conf-20261207/probe/inputs.json"
dest.write_text(json.dumps(out, indent=1))
print(dest)
