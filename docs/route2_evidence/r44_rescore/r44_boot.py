"""Scene-level paired bootstrap and per-class AP deltas for the saved R44 rescoring banks (CPU, serial, saves after every combo).

Reads out_<ctx>[b]/<ctx>-<method>-<label>.json.gz banks written by r44_rescore.py and the per-candidate numbers in the matching JSON.
Whole scenes (364) are resampled together; 600 draws, fixed seed; each candidate is compared with its own frozen-proxy baseline.
Run from the repo-layout work tree: PYTHONPATH=.:<this dir>.
"""

import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
import r15_score as P  # noqa: E402
import r38_r39_evaluate as E  # noqa: E402
from dfine_bootstrap import Prepared  # noqa: E402

COMBOS = [("V28", "TransferExpanded", "out_V28", "V38"), ("V30", "ExpandedContext", "out_V30", "V35"),
          ("V32", "TransferExpanded", "out_V32b", "V36"), ("V32", "ExpandedContext", "out_V32b", "V37")]
LABELS = ["L640best", "L640last", "L1024best", "L1024last", "WH768", "R10A1"]
IDX = {"AP50": 0, "AP75": 5, "AP90": 8, "AP95": 9}
DRAWS = 600

spec = P.read("mmd_r38_r39_v16.json")
stems = [p.stem for p in E.validation_images(E.checked(Path("."), spec["manifest"]), Path("."))]
truth, _ = E.truth_inputs(Path("."), spec, stems)
out_dir = Path(sys.argv[1])
out_dir.mkdir(parents=True, exist_ok=True)


def bank(path):
    return E.unpack(json.loads(gzip.decompress(Path(path).read_bytes())))


result = {}
for ctx, method, folder, version in COMBOS:
    meta = json.loads(Path(folder, f"{ctx}.json").read_text(encoding="utf-8"))
    scene = meta["scene"]
    scenes = sorted({scene[s] for s in stems})
    sid = np.array([scenes.index(scene[s]) for s in stems])
    rng = np.random.default_rng(20261207)
    draws = rng.multinomial(len(scenes), np.full(len(scenes), 1 / len(scenes)), size=DRAWS)[:, sid]
    base = Prepared(bank(Path(folder, f"{ctx}-{method}-baseline.json.gz")), truth, stems)
    bv = np.array([base.evaluate(d) for d in draws])
    point_b = base.evaluate(np.ones(len(stems), np.int64))
    for label in LABELS:
        cand = Prepared(bank(Path(folder, f"{ctx}-{method}-{label}.json.gz")), truth, stems)
        cv = np.array([cand.evaluate(d) for d in draws])
        point_c = cand.evaluate(np.ones(len(stems), np.int64))
        rec = {}
        for k in ["mAP50-95", *IDX]:
            f = (lambda v: v.mean(1)) if k == "mAP50-95" else (lambda v, i=IDX[k]: v[:, i])
            pc, pb = (point_c.mean(), point_b.mean()) if k == "mAP50-95" else (point_c[IDX[k]], point_b[IDX[k]])
            lo, hi = np.percentile(100 * (f(cv) - f(bv)), [2.5, 97.5])
            rec[k] = {"delta_pp": 100 * float(pc - pb), "ci": [float(lo), float(hi)], "abs_pct": 100 * float(pc)}
        cj = meta["candidates"][f"{label}|{method}"]
        bj = meta["baseline"][method]
        if bj.get("per_class") and cj.get("per_class"):
            rec["per_class_delta_pp"] = {c: 100 * (cj["per_class"][c]["AP50-95"] if isinstance(cj["per_class"][c], dict) else cj["per_class"][c])
                                         - 100 * (bj["per_class"][c]["AP50-95"] if isinstance(bj["per_class"][c], dict) else bj["per_class"][c])
                                         for c in cj["per_class"]}
        rec["seconds_scoring"] = cj.get("seconds")
        result[f"{version}+{label}"] = rec
        print(f"{version}+{label}", " ".join(f"{k} {v['delta_pp']:+.3f}[{v['ci'][0]:+.3f},{v['ci'][1]:+.3f}]" for k, v in rec.items() if k in ("mAP50-95", "AP90", "AP95")), flush=True)
        (out_dir / "boot.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
print("DONE", flush=True)
