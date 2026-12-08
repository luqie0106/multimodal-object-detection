#!/usr/bin/env python3
"""CPU rescoring of persisted R10 B3 banks as ONE extra WBF stream in the frozen R44 no-Full pools (V35-V38).

Wiring follows the teammate-verified tools/teammate/r44_rescore.py (route2-teammate): rebuild the frozen proxy
streams, reproduce the recorded baseline and stop on mismatch, then append one candidate as an extra WBF stream
(class-aware NMS 0.70, fixed weight 1, never aliased as C4/Best/Final/C3). The WBF total weight becomes base+1, so
native C4/Best alternative scores and the 32/35-D pool features change exactly as in the teammate runs. Heads are the
frozen scene-fold OOF heads (no refit). The portable R47 loading path (research.r45.evaluate) replaces the
Windows-only research.r44_production.adapt imports. This is a NEW WBF STREAM; a new native alternative pool source
(which would need a 35-D one-hot kind) is deliberately not attempted.

Arms per version: baseline, A0 (whole 768), A1 (tile 768 cache; no vote on the 49 fallback images, as in the
teammate R10A1 run), B0raw, B3dropOnly, B3 (persisted fused A0+tile banks; they equal A0 on fallback images, so no
skipping). H600 only, no Test1000, no GPU, no weight search.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

REFERENCE = {"V35": 0.59807044, "V36": 0.59983360, "V37": 0.59947048, "V38": 0.60025514}  # teammate-reproduced
TOL = 1e-7
DRAWS, SEED = 600, 20261207  # same scene bootstrap as the teammate r44_boot.py
IDX = {"AP50": 0, "AP75": 5, "AP90": 8, "AP95": 9}
THRESHOLDS = (0.75, 0.90, 0.95)
PAIRS = (("B3", "B3dropOnly"), ("B3", "B0raw"), ("B3dropOnly", "B0raw"), ("B3", "A0"), ("B3", "A1"),
         ("B0raw", "A0"), ("A0", "A1"))


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main(a: argparse.Namespace) -> None:
    started = time.monotonic()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    root = a.root.resolve(strict=True)
    os.chdir(root)
    sys.path.insert(0, str(root))
    sys.dont_write_bytecode = True

    import joblib
    import numpy as np
    from threadpoolctl import threadpool_limits

    import r15_score as P
    import r38_r39_evaluate as E
    from dfine_bootstrap import Prepared
    from e05_competition_eval import CLASSES
    from postproc_eval import fuse
    from r9_cpu.d2_rt_duplicates_lib import nms
    from r9_cpu.util import same_class_iou
    from research.r44_production import common as R44
    from research.r44_production.fusion import make_pool, rerank_pool
    from research.r45 import evaluate as Eval

    versions = a.versions.split(",")
    if any(v not in REFERENCE for v in versions):
        raise ValueError("--versions accepts V35,V36,V37,V38")
    a.output.mkdir(parents=True, exist_ok=False)

    recipe, _freeze = Eval.frozen_assets(root)
    adaptation = R44.read(R44.OPS / "adaptation/report.json")
    spec = P.read(root / "mmd_r38_r39_v16.json")
    stems = [p.stem for p in Eval.validation_images(Eval.checked(root, spec["manifest"]), root)]
    if len(stems) != 600 or len(set(stems)) != 600:
        raise ValueError("Expected the pinned 600-image H600 manifest")
    folds = P.read(Eval.checked(root, spec["folds"]))["folds"]
    fold_by_stem = {r["stem"]: i for i, rows in enumerate(folds) for r in rows}
    scene = {r["stem"]: r["scene"] for rows in folds for r in rows}
    if set(fold_by_stem) != set(stems):
        raise ValueError("Frozen OOF folds do not cover H600 exactly once")
    truth, _ = E.truth_inputs(root, spec, stems)

    base_records, extras = Eval.source_records(root, spec)
    if len(base_records) != 19:
        raise ValueError("Frozen H600 no-Full parent contract changed")
    weights = [float(r["weight"]) for r in base_records]
    base_names = [r["name"] for r in base_records]
    r6_index, r7_index = (base_names.index(n) for n in spec["witnesses"])
    desc = P.read(root / "research/round8/box_inputs.json")
    final_record = next(r for r in desc["banks"] if r["name"] == "Final")
    c3_record = {"name": "C3", "path": "runs/ops/r38-c3/endpoint/candidates.json.gz",
                 "sha256": "168e1c920eed4ef801ebb4ce8435debaf43f839ab4abf1fce173bd291466d9cc"}
    with threadpool_limits(limits=1):
        base_banks = [Eval.load_bank(root, r, stems) for r in base_records]
        src = {"Best": Eval.load_bank(root, extras["Best"], stems), "C4": Eval.load_bank(root, extras["C4"], stems),
               "C3": Eval.load_bank(root, c3_record, stems), "Final": Eval.load_bank(root, final_record, stems)}
    c4_90 = {s: nms(src["C4"][s], .9) for s in stems}
    best_70 = {s: nms(src["Best"][s], .7) for s in stems}

    heads35 = {}
    for context in ("V30", "V32"):
        recs = {r["held_fold"]: r for r in adaptation["oof_models"] if r.get("context") == context}
        if sorted(recs) != list(range(5)):
            raise ValueError(f"Missing five frozen {context} OOF heads")
        heads35[context] = {f: joblib.load(Eval.checked(root, r)) for f, r in recs.items()}
        if any(h.n_features_in_ != 35 for h in heads35[context].values()):
            raise ValueError(f"{context} head is not 35-D")
    heads32 = [joblib.load(Eval.checked(root, r)) for r in spec["heads"]]
    if len(heads32) != 5 or any(h.n_features_in_ != 32 for h in heads32):
        raise ValueError("Frozen RealCredit OOF heads are not five 32-D models")

    fallback = set(a.fallback_list.read_text().split())
    arms = [("A0", a.inputs / "route2-r10-a0-whole768.json.gz", False),
            ("A1", a.inputs / "route2-r10-a1-tile768.json.gz", True),
            ("B0raw", a.dump / "B0raw-candidates.json.gz", False),
            ("B3dropOnly", a.dump / "B3dropOnly-candidates.json.gz", False),
            ("B3", a.dump / "B3-candidates.json.gz", False)]
    expected_dump = json.loads((a.dump / "b3_results.json").read_text())["candidate_banks_sha256"]
    candidates, candidate_sha = {}, {}
    for label, path, skip_fallback in arms:
        candidate_sha[label] = sha(path)
        if label in expected_dump and expected_dump[label] != candidate_sha[label]:
            raise ValueError(f"{label} bank SHA differs from the dump run record")
        raw = P.read(path)
        if set(raw) != set(stems):
            raise ValueError(f"{label} does not cover the H600 stems exactly")
        bank = E.unpack({s: raw[s] for s in stems})
        candidates[label] = ({s: nms(bank[s], .7) for s in stems}, fallback if skip_fallback else frozenset())
    print(f"loaded sources and {len(candidates)} candidates in {time.monotonic() - started:.0f}s", flush=True)

    cases = R44.cases(recipe)
    scenes = sorted({scene[s] for s in stems})
    sid = np.array([scenes.index(scene[s]) for s in stems])
    rng = np.random.default_rng(SEED)
    draws = rng.multinomial(len(scenes), np.full(len(scenes), 1 / len(scenes)), size=DRAWS)[:, sid]
    ones = np.ones(len(stems), np.int64)

    def run(version, extra=None, skip=frozenset()):
        case = cases[version]
        context, method = case["base_version"], case["method"]
        out = {}
        for stem in stems:
            per, ww = [b[stem] for b in base_banks], list(weights)
            for name, w in case["additions"].items():
                per.append(nms(src[name][stem], case["c4_nms"] if name == "C4" else .7))
                ww.append(float(w))
            if len(per) != case["streams"] - 1 or abs(sum(ww) - float(case["proxy_total_weight"])) > 1e-8:
                raise ValueError(f"Frozen {version} no-Full stream/weight contract changed")
            if extra is not None and stem not in skip:
                per.append(extra[stem])
                ww.append(1.0)
            fused = fuse(per, .75, ww)
            pool, kinds = make_pool(fused, c4_90[stem], best_70[stem], sum(ww), float(case["best_weight"]))
            head = heads32[fold_by_stem[stem]] if method == "TransferExpanded" else heads35[context][fold_by_stem[stem]]
            rows = rerank_pool(pool, per[r6_index], per[r7_index], kinds, head, method)
            if len(rows) > 100:
                raise AssertionError("Frozen R44 output exceeds top100")
            out[stem] = rows
        return out

    def coverage_change(base, other):
        counts = {str(t): {"new_top100_hits": 0, "lost_top100_hits": 0, "base_covered": 0, "arm_covered": 0}
                  for t in THRESHOLDS}
        for stem, gt in truth.items():
            b_iou, o_iou = same_class_iou(gt, base[stem]).T, same_class_iou(gt, other[stem]).T
            for t in THRESHOLDS:
                bh, oh = (b_iou >= t).any(axis=1), (o_iou >= t).any(axis=1)
                c = counts[str(t)]
                c["new_top100_hits"] += int((~bh & oh).sum())
                c["lost_top100_hits"] += int((bh & ~oh).sum())
                c["base_covered"] += int(bh.sum())
                c["arm_covered"] += int(oh.sum())
        return counts

    report = {"schema": "mmd-spatial-b3-pool-rescore-v1", "experiment_id": "spatial-edge-20261207-b3-pool-rescore",
              "scope": "H600 only; one extra WBF stream weight 1; frozen OOF heads; no Test1000/GPU/refit/weight search",
              "teammate_script": "tools/teammate/r44_rescore.py (route2-teammate)", "candidate_sha256": candidate_sha,
              "fallback_images": len(fallback), "bootstrap": {"scenes": len(scenes), "draws": DRAWS, "seed": SEED},
              "versions": {}}
    for version in versions:
        v0 = time.monotonic()
        case = cases[version]
        preds = {"baseline": run(version)}
        with threadpool_limits(limits=1):
            met = {"baseline": E.metrics(truth, preds["baseline"])}
        diff = met["baseline"]["mAP50-95"] - REFERENCE[version]
        rec = {"context": case["base_version"], "method": case["method"], "reference_mAP": REFERENCE[version],
               "baseline_raw_diff": diff, "baseline_reproduced": abs(diff) <= TOL, "arms": {}}
        report["versions"][version] = rec
        P.write(a.output / "score.json", report)
        print(f"{version} baseline {100 * met['baseline']['mAP50-95']:.6f}% ref {100 * REFERENCE[version]:.6f}% "
              f"diff {diff:+.2e}", flush=True)
        if abs(diff) > TOL:
            raise SystemExit(f"{version} frozen baseline not reproduced (diff {diff:+.3e}); stopping")
        E.save_bank(a.output / f"{version}-baseline-predictions.json.gz", preds["baseline"])
        for label, (bank, skip) in candidates.items():
            preds[label] = run(version, bank, skip)
            with threadpool_limits(limits=1):
                met[label] = E.metrics(truth, preds[label])
            E.save_bank(a.output / f"{version}-{label}-predictions.json.gz", preds[label])
            print(f"{version}+{label}: {100 * met[label]['mAP50-95']:.4f}% "
                  f"({100 * (met[label]['mAP50-95'] - met['baseline']['mAP50-95']):+.4f} pp)", flush=True)
        prepared = {n: Prepared(p, truth, stems) for n, p in preds.items()}
        point = {n: pr.evaluate(ones) for n, pr in prepared.items()}
        dv = {n: np.array([pr.evaluate(d) for d in draws]) for n, pr in prepared.items()}

        def stat(x, y, key):
            f = (lambda v: v.mean(1)) if key == "mAP50-95" else (lambda v, i=IDX[key]: v[:, i])
            pf = (lambda v: v.mean()) if key == "mAP50-95" else (lambda v, i=IDX[key]: v[i])
            lo, hi = np.percentile(100 * (f(dv[x]) - f(dv[y])), [2.5, 97.5])
            return {"delta_pp": 100 * float(pf(point[x]) - pf(point[y])), "ci95_pp": [float(lo), float(hi)]}

        for label in candidates:
            m = met[label]
            rec["arms"][label] = {
                "metrics": {k: m[k] for k in P.KEYS},
                "vs_baseline": {k: stat(label, "baseline", k) for k in ("mAP50-95", *IDX)},
                "per_class_AP50-95_delta_pp": {c: 100 * (m["per_class"][c]["AP50-95"]
                                                        - met["baseline"]["per_class"][c]["AP50-95"])
                                               for c in CLASSES},
                "top100_gt_coverage_vs_baseline": coverage_change(preds["baseline"], preds[label]),
                "output_rows": sum(len(r) for r in preds[label].values())}
        rec["baseline_metrics"] = {k: met["baseline"][k] for k in P.KEYS}
        rec["paired_between_arms"] = {f"{x}-{y}": {k: stat(x, y, k) for k in ("mAP50-95", *IDX)} for x, y in PAIRS}
        rec["seconds"] = time.monotonic() - v0
        P.write(a.output / "score.json", report)
        mp = {k: v["vs_baseline"]["mAP50-95"]["delta_pp"] for k, v in rec["arms"].items()}
        print(f"{version} done in {rec['seconds']:.0f}s  vs-baseline mAP pp: "
              + json.dumps({k: round(v, 4) for k, v in mp.items()}), flush=True)

    report["runtime"] = {"seconds": time.monotonic() - started,
                         "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "exit_code": 0}
    P.write(a.output / "score.json", report)
    P.write(a.output / "complete.json", {"exit_code": 0, "score_sha256": sha(a.output / "score.json"), **report["runtime"]})
    print("DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, required=True, help="R10 inputs dir (A0/A1 caches)")
    ap.add_argument("--dump", type=Path, required=True, help="b3-02-dump/results with the persisted banks")
    ap.add_argument("--fallback-list", type=Path, required=True)
    ap.add_argument("--versions", default="V36,V38,V35,V37")
    ap.add_argument("--output", type=Path, required=True)
    main(ap.parse_args())
