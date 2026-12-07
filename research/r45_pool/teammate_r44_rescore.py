"""Re-score existing candidates inside the frozen R44 no-Full proxies (V35-V38) through the production chain, CPU only.

Run from the repo-layout work tree (cwd = tree that holds research/r44_production, runs/..., mmd_r38_r39_v16.json) with the venv that has
sklearn 1.7.2. Mapping (research/r44_production/recipes.json): V35 = V30 ExpandedContext, V36 = V32 TransferExpanded,
V37 = V32 ExpandedContext, V38 = V28 TransferExpanded.

Per context: rebuild the frozen proxy streams (same code path as adapt.build_context_shard), reproduce the recorded baseline and STOP on any mismatch
(tolerance 2e-8 in mAP fraction), then add ONE candidate as an extra WBF stream (class-aware NMS .70, weight 1, no grid search, never aliased as
C4/Best/Final). The WBF total weight becomes base+1, so the native C4/Best alternative scores (score*source_weight/total) and the 32/35-d pool features
change accordingly. Heads are the scene-fold models (ExpandedContext V30-fold-j / V32-fold-j, TransferExpanded RealCredit-j) applied to the fold of each
image's scene, i.e. OOF, never the all-600 deployment head.
"""

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path.cwd()))
sys.dont_write_bytecode = True
import r15_score as P  # noqa: E402
import r38_r39_evaluate as E  # noqa: E402
from postproc_eval import fuse  # noqa: E402
from r38_r39_credit import credited  # noqa: E402
from r9_cpu.d2_rt_duplicates_lib import nms  # noqa: E402
from research.r43.analyze import load  # noqa: E402
from research.r44.run import targets  # noqa: E402
from research.r44_production.adapt import source_records  # noqa: E402
from research.r44_production.fusion import make_pool, pool_features, rerank_pool  # noqa: E402

REFERENCE = {("V30", "ExpandedContext"): 0.59807044, ("V32", "TransferExpanded"): 0.59983360,
             ("V32", "ExpandedContext"): 0.59947048, ("V28", "TransferExpanded"): 0.60025514}
VERSION = {("V30", "ExpandedContext"): "V35", ("V32", "TransferExpanded"): "V36", ("V32", "ExpandedContext"): "V37", ("V28", "TransferExpanded"): "V38"}
RECIPE = Path("research/r44_production/recipes.json")
ADAPT = Path("runs/ops/r44-production/adaptation")


class Context:
    def __init__(self, name, stems, truth, fold_by_stem, spec, recipe):
        t0 = time.time()
        desc = P.read("research/round8/box_inputs.json")
        base_records, extras = source_records(name, spec, recipe, desc)
        self.name, self.stems, self.truth, self.fold = name, stems, truth, fold_by_stem
        cfg = recipe["contexts"][name]
        self.cfg = cfg
        banks = [load(r, stems) for r in base_records]
        weights = [float(r["weight"]) for r in base_records]
        extra_banks = {n: load(r, stems) for n, r in extras.items()}
        for n, w in cfg["additions"].items():
            banks.append({s: nms(extra_banks[n][s], cfg["c4_nms"] if n == "C4" else .7) for s in stems})
            weights.append(float(w))
        names = [r["name"] for r in base_records] + list(cfg["additions"])
        assert abs(sum(weights) - cfg["proxy_total_weight"]) < 1e-9 and len(names) == cfg["streams"] - 1
        self.banks, self.weights, self.r6, self.r7 = banks, weights, names.index("R6"), names.index("R7")
        self.c4_90 = {s: nms(extra_banks["C4"][s], .9) for s in stems}
        self.best_70 = {s: nms(extra_banks["Best"][s], .7) for s in stems}
        self.credit = [joblib.load(h["path"]) for h in spec["heads"]]
        self.fold_heads = [joblib.load(ADAPT / "models" / f"{name}-fold-{j}.joblib") for j in range(5)] if (ADAPT / "models" / f"{name}-fold-0.joblib").exists() else None
        print(f"{name}: {len(banks)} streams loaded in {time.time() - t0:.0f}s", flush=True)

    def run(self, method, new_bank=None, new_weight=1.0, skip=frozenset()):
        out, fused_all, stats = {}, {}, {"pool_rows": 0}
        for s in self.stems:
            per = [b[s] for b in self.banks]
            ww = list(self.weights)
            if new_bank is not None and s not in skip:
                per.append(new_bank[s])
                ww.append(new_weight)
            fused = fuse(per, .75, ww)
            fused_all[s] = fused
            pool, kinds = make_pool(fused, self.c4_90[s], self.best_70[s], sum(ww), self.cfg["best_weight"])
            stats["pool_rows"] += len(pool)
            if method == "TransferExpanded":
                head = self.credit[self.fold[s]]
            else:
                head = self.fold_heads[self.fold[s]]
            out[s] = rerank_pool(pool, per[self.r6], per[self.r7], kinds, head, method)
        return out, fused_all, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--context", required=True, choices=("V28", "V30", "V32"))
    ap.add_argument("--candidate", action="append", default=[], metavar="LABEL=PATH")
    ap.add_argument("--fallback-list", type=Path, help="stems that get NO extra vote from candidates whose label starts with 'R10'")
    ap.add_argument("--tol", type=float, default=1e-7, help="baseline admission tolerance (mAP fraction); raw difference is always recorded")
    ap.add_argument("--weight", type=float, default=1.0, help="fixed WBF weight of the added stream (no search); R45 first round: 4.0, same as C4/Best")
    ap.add_argument("--r45-report", type=Path, help="R45 report.json: run research.r45.evaluate.validate_candidate (identity, 3600 rows/image, order, SHA) before use")
    ap.add_argument("--only-method", choices=("TransferExpanded", "ExpandedContext"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    spec = P.read("mmd_r38_r39_v16.json")
    recipe = P.read(RECIPE)
    stems = [p.stem for p in E.validation_images(E.checked(Path("."), spec["manifest"]), Path("."))]
    truth, _ = E.truth_inputs(Path("."), spec, stems)
    folds = P.read(E.checked(Path("."), spec["folds"]))["folds"]
    fold_by_stem = {r["stem"]: i for i, rows in enumerate(folds) for r in rows}
    scene = {r["stem"]: r["scene"] for rows in folds for r in rows}
    ctx = Context(a.context, stems, truth, fold_by_stem, spec, recipe)
    methods = [m for (c, m) in REFERENCE if c == a.context and (not a.only_method or m == a.only_method)]
    a.out.mkdir(parents=True, exist_ok=True)
    result = {"context": a.context, "scene": scene, "baseline": {}, "candidates": {}}
    base = {}
    for m in methods:
        t0 = time.time()
        pred, _, st = ctx.run(m)
        met = E.metrics(truth, pred)
        ref = REFERENCE[(a.context, m)]
        print(f"{VERSION[(a.context, m)]} {a.context}/{m}: {100 * met['mAP50-95']:.6f}% (reference {100 * ref:.6f}%) {time.time() - t0:.0f}s", flush=True)
        diff = met["mAP50-95"] - ref
        if abs(diff) > a.tol:
            result["baseline"][m] = {"mAP50-95": met["mAP50-95"], "reference": ref, "raw_diff": diff, "reproduced": False}
            (a.out / f"{a.context}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
            sys.exit(3)
        base[m] = pred
        result["baseline"][m] = {"version": VERSION[(a.context, m)], "reproduced": True, "reference": ref, "raw_diff": diff, "tol": a.tol, **{k: met[k] for k in P.KEYS}, "per_class": met["per_class"] if "per_class" in met else None, **st}
        E.save_bank(a.out / f"{a.context}-{m}-baseline.json.gz", pred)
    for item in a.candidate:
        label, path = item.split("=", 1)
        if a.r45_report and label.startswith("R45"):
            from research.r45.evaluate import validate_candidate
            _report, bank = validate_candidate(Path(path), a.r45_report, stems)
        else:
            bank = load({"path": path}, stems)
        bank = {s: nms(bank[s], .7) for s in stems}
        skip = frozenset(a.fallback_list.read_text().split()) if (a.fallback_list and label.startswith("R10")) else frozenset()
        for m in methods:
            t0 = time.time()
            pred, _, st = ctx.run(m, bank, a.weight, skip)
            met = E.metrics(truth, pred)
            E.save_bank(a.out / f"{a.context}-{m}-{label}.json.gz", pred)
            result["candidates"][f"{label}|{m}"] = {"version": VERSION[(a.context, m)], **{k: met[k] for k in P.KEYS}, "per_class": met.get("per_class"),
                                                     "delta_pp": {k: 100 * (met[k] - result["baseline"][m][k]) for k in P.KEYS}, "seconds": time.time() - t0, **st}
            print(f"{VERSION[(a.context, m)]}+{label}: {100 * met['mAP50-95']:.4f}% d={result['candidates'][f'{label}|{m}']['delta_pp']['mAP50-95']:+.4f} pp ({time.time() - t0:.0f}s)", flush=True)
        (a.out / f"{a.context}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    (a.out / f"{a.context}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
