"""Complementarity diagnostic on SAVED R44 rescoring banks (no refusion). GT is used for offline diagnosis only.

For each (context bank dir, method, candidate): final Top100 GT coverage gained / lost vs the frozen baseline at IoU .50/.75/.90/.95
(same-class max IoU, not one-to-one AP matching), per-class gains, and how concentrated the IoU>=.75 coverage gain is across scenes
(per-image hit-rate difference; share from top-10 scenes). Pre-Top100 pool stages were not saved, so displacement of baseline candidates
inside WBF / rerank / Top100 is NOT measured here.
Run from the repo-layout work tree with PYTHONPATH=.
"""

import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
import r15_score as P  # noqa: E402
import r38_r39_evaluate as E  # noqa: E402

TS = (0.5, 0.75, 0.9, 0.95)
JOBS = [("out_V32b", "V32", "TransferExpanded", "V36", c) for c in ("L1024last", "WH768")]
spec = P.read("mmd_r38_r39_v16.json")
stems = [p.stem for p in E.validation_images(E.checked(Path("."), spec["manifest"]), Path("."))]
truth, _ = E.truth_inputs(Path("."), spec, stems)


def bank(path):
    return E.unpack(json.loads(gzip.decompress(Path(path).read_bytes())))


def best_iou(rows_by_stem):
    return {s: np.asarray(E.quality(truth[s], rows_by_stem[s]), float) for s in stems if len(truth[s])}


out = {}
for folder, ctx, method, version, label in JOBS:
    meta = json.loads(Path(folder, f"{ctx}.json").read_text(encoding="utf-8"))
    scene = meta["scene"]
    qb = best_iou(bank(Path(folder, f"{ctx}-{method}-baseline.json.gz")))
    qc = best_iou(bank(Path(folder, f"{ctx}-{method}-{label}.json.gz")))
    cls = {s: np.array([b.category for b in truth[s]]) for s in qb}
    rec = {"n_gt": int(sum(len(v) for v in qb.values()))}
    for t in TS:
        gain = lost = 0
        per_class = defaultdict(lambda: [0, 0])
        for s in qb:
            g, l = (qc[s] >= t) & (qb[s] < t), (qb[s] >= t) & (qc[s] < t)
            gain += int(g.sum())
            lost += int(l.sum())
            for c in np.unique(cls[s]):
                m = cls[s] == c
                per_class[int(c)][0] += int(g[m].sum())
                per_class[int(c)][1] += int(l[m].sum())
        rec[f"iou>={t}"] = {"gained": gain, "lost": lost, "net": gain - lost,
                            "per_class_gain_lost": {str(k): v for k, v in sorted(per_class.items())}}
    # scene concentration of the IoU>=.75 hit-rate change
    by_scene = defaultdict(float)
    for s in qb:
        if len(qb[s]):
            by_scene[scene[s]] += float((qc[s] >= 0.75).sum() - (qb[s] >= 0.75).sum())
    vals = sorted(by_scene.values(), reverse=True)
    pos = [v for v in vals if v > 0]
    neg = [v for v in vals if v < 0]
    rec["scene_iou75_net_change"] = {"scenes": len(vals), "scenes_up": len(pos), "scenes_down": len(neg), "sum_up": sum(pos), "sum_down": sum(neg),
                                     "top10_up_share_of_gross_up": (sum(pos[:10]) / sum(pos)) if pos else None}
    out[f"{version}+{label}"] = rec
    print(version, label, {k: (v["gained"], v["lost"]) for k, v in rec.items() if k.startswith("iou")}, rec["scene_iou75_net_change"], flush=True)
Path(sys.argv[1]).parent.mkdir(parents=True, exist_ok=True)
Path(sys.argv[1]).write_text(json.dumps(out, indent=1), encoding="utf-8")
print("DONE", flush=True)
