"""R16 Sonnet final deliverable: acceptance re-scoring of every saved prediction file, scene-paired statistics for the
pre-registered candidates, consolidated experiment ledger and file manifest. No new experiment, no fitting, no search.

  python r16_sonnet_final.py stats    -> statistics.json, acceptance.json
  python r16_sonnet_final.py ledger   -> experiment_ledger.json, manifest.json
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import time

for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np

import r14_astra_research as research
import r15_score
import r15_sonnet_research as lib
import r16_sonnet_research as r16
from e05_competition_eval import valid_box

OUT = r16.OUT
KEYS = research.KEYS
N5 = ["mAP50-95", "AP50", "AP75", "AP90", "AP95"]
# (prediction stem, ledger json, key in that json)
FILES = [("soft_gauss_s0.5", "soft.json", "gauss_s0.5"), ("soft_linear_t0.5", "soft.json", "linear_t0.5"),
         ("soft_linear_t0.7", "soft.json", "linear_t0.7"),
         ("multi_top_member_l0.1", "multi.json", "top_member_l0.1"), ("multi_top_member_l0.3", "multi.json", "top_member_l0.3"),
         ("multi_rf_member_l0.1", "multi.json", "rf_member_l0.1"), ("multi_ORACLE_best_member_l0.1", "multi.json", "ORACLE_best_member_l0.1"),
         ("full_M1_flat75_nms75", "mode.json", "M1_flat75_nms75"), ("full_M1_flat75_nms90", "mode.json", "M1_flat75_nms90"),
         ("full_M2_flat75_nms75_topgeom", "mode.json", "M2_flat75_nms75_topgeom"),
         ("full_C1_M1_with_wbf_confidence", "mode2.json", "C1_M1_with_wbf_confidence"),
         ("full_C2_M1_one_step_geometry", "mode2.json", "C2_M1_one_step_geometry"),
         ("pool2_raw_hetero_l0.1", "pool2.json", "raw_hetero_l0.1"), ("pool2_raw_hetero_l0.03", "pool2.json", "raw_hetero_l0.03")]
STAT_SET = ["pool2_raw_hetero_l0.03", "pool2_raw_hetero_l0.1", "full_M1_flat75_nms75", "multi_top_member_l0.1"]  # frozen before running
NO_PRED = {"raw_all15_l0.1": "pool.json", "grad_alpha1.0": "grad.json", "grad_alpha0.5": "grad.json", "probs_geo": "probs.json", "probs_logit": "probs.json"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def jload(name):
    return json.loads((OUT / name).read_text())


def phase_stats():
    from r4b_evaluate import rank_diagnostics, scene_resamples
    from r9_validate_cpu import weighted_metrics
    from r15_sonnet_learn import scene_blocks
    t0 = time.monotonic()
    d = research.load(members=False)
    stems, truth, dims = d["stems"], d["truth"], d["dims"]
    packed = r16.pickle.loads(r16.CLUSTERS.read_bytes())
    v09 = r16.packed_rows(packed, stems)
    base = research.metrics(truth, v09)
    assert max(abs(base[k] - r15_score.V09_METRICS[k]) for k in KEYS) < 1e-9
    # ---- acceptance: every saved full-H600 prediction file re-scored from disk
    acc = {"V09": {"metrics_match_frozen": True}, "files": {}}
    rows_of = {}
    for stem, jn, key in FILES:
        path = OUT / "predictions" / f"{stem}.json.gz"
        rows = research.unpack(research.read(path))
        rows_of[stem] = rows
        sc = research.metrics(truth, rows)
        ledger_m = jload(jn)[key]["metrics"]
        diff = max(abs(sc[k] - ledger_m[k]) for k in KEYS)
        boxes = [b for r in rows.values() for b in r]
        acc["files"][stem] = {"sha256": sha(path), "images": len(rows), "image_set_equals_h600": set(rows) == set(stems),
                              "max_boxes_per_image": max(len(r) for r in rows.values()), "boxes": len(boxes),
                              "all_valid": all(valid_box(b) for b in boxes), "min_conf": min(b.confidence for b in boxes),
                              "above_cutoff": all(b.confidence > lib.CUTOFF for b in boxes),
                              "max_abs_metric_diff_vs_ledger": diff, "pass": bool(diff < 1e-9 and set(rows) == set(stems)
                              and max(len(r) for r in rows.values()) <= 100 and all(valid_box(b) for b in boxes))}
    acc["all_pass"] = all(v["pass"] for v in acc["files"].values())
    acc["no_prediction_file_saved"] = NO_PRED
    r16.save("acceptance.json", acc)
    print("acceptance all_pass", acc["all_pass"], flush=True)
    # ---- statistics (scene-paired bootstrap 300, seed 20261124, 5 scene folds as stability slices, 8 largest-scene omissions)
    groups = scene_blocks(stems)
    samples = scene_resamples(list(groups.values()), len(stems), 300)
    fold_of, _ = lib.folds_for(stems)
    fold_vecs = [np.array([1 if fold_of[s] == f else 0 for s in stems]) for f in range(5)]
    largest = sorted(groups, key=lambda g: -len(groups[g]))[:8]
    omit = []
    for g in largest:
        v = np.ones(len(stems), int); v[groups[g]] = 0; omit.append(v)
    vecs = [np.ones(len(stems), int), *samples, *fold_vecs, *omit]
    rk, ct, _ = rank_diagnostics(truth, v09, dims)
    tb = weighted_metrics(rk, ct, vecs)
    assert max(abs(tb[0, i] - base[k]) for i, k in enumerate(N5)) < 1e-9
    stats = {"_meta": {"scenes": len(groups), "bootstrap_repeats": 300, "seed": 20261124, "folds": "5 scene-disjoint slices (candidates have no fitted parameters, so these are stability slices, not OOF)",
                       "caveat": "conditional on the registered configs; H600 historically reused; lambda=0.03 was added after lambda=0.1 was scored (two points only); no multiplicity correction"}}
    for stem in STAT_SET:
        sc = research.metrics(truth, rows_of[stem])
        rk, ct, _ = rank_diagnostics(truth, rows_of[stem], dims)
        tn = weighted_metrics(rk, ct, vecs)
        assert max(abs(tn[0, i] - sc[k]) for i, k in enumerate(N5)) < 1e-9
        dl = 100 * (tn - tb)
        nb = 300
        rare = {k: (100 * ((sc["per_class"]["ball"]["by_iou"][t] - base["per_class"]["ball"]["by_iou"][t]) +
                           (sc["per_class"]["tricycle"]["by_iou"][t] - base["per_class"]["tricycle"]["by_iou"][t])) / 12)
                for k, t in (("AP90", "0.90"), ("AP95", "0.95"))}
        rare["mAP"] = 100 * ((sc["per_class"]["ball"]["AP50-95"] - base["per_class"]["ball"]["AP50-95"]) +
                             (sc["per_class"]["tricycle"]["AP50-95"] - base["per_class"]["tricycle"]["AP50-95"])) / 12
        stats[stem] = {"point_delta_pp": {k: float(dl[0, i]) for i, k in enumerate(N5)},
                       "bootstrap_ci95_pp": {k: np.quantile(dl[1:1 + nb, i], [.025, .975]).tolist() for i, k in enumerate(N5)},
                       "bootstrap_positive_fraction": {k: float((dl[1:1 + nb, i] > 0).mean()) for i, k in enumerate(N5)},
                       "fold_mAP_delta_pp": [float(x) for x in dl[1 + nb:1 + nb + 5, 0]],
                       "largest8_scene_omission_mAP_delta_pp": {str(g): float(dl[1 + nb + 5 + j, 0]) for j, g in enumerate(largest)},
                       "ball_tricycle_contribution_pp": rare,
                       "per_class_mAP_delta_pp": {c: 100 * (sc["per_class"][c]["AP50-95"] - base["per_class"][c]["AP50-95"]) for c in lib.CLASSES}}
        print(stem, stats[stem]["point_delta_pp"]["mAP50-95"], stats[stem]["bootstrap_ci95_pp"]["mAP50-95"], stats[stem]["fold_mAP_delta_pp"], flush=True)
    stats["_meta"]["seconds"] = time.monotonic() - t0
    stats["_meta"]["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    r16.save("statistics.json", stats)


def phase_ledger():
    def get(jn, key):
        return jload(jn)[key]
    L = []

    def add(id_, phase, kind, desc, jn=None, key=None, pred=None, decision="", extra=None):
        e = {"id": id_, "phase": phase, "kind": kind, "description": desc, "exit_code": 0, "decision": decision}
        if jn:
            r = get(jn, key)
            e["metrics"] = r.get("metrics")
            e["delta_v09_pp"] = r.get("delta_v09_pp")
        if pred:
            p = OUT / "predictions" / f"{pred}.json.gz"
            e["prediction_path"] = str(p); e["prediction_sha256"] = sha(p)
        else:
            e["prediction_path"] = None
        e.update(extra or {})
        L.append(e)
    add("R16-S00a", "repro", "failure", "first launch used python -I; repo modules not importable", extra={"exit_code": 1}, decision="relaunched without -I, same arguments")
    add("R16-S00b", "repro", "baseline", "V09 from cached R15 cluster pickle; frozen-metric parity (diff 0.0)", decision="baseline accepted",
        extra={"metrics": jload("repro.json")["metrics"], "delta_v09_pp": {k: 0.0 for k in KEYS}})
    a = jload("assoc.json")
    add("R16-S01", "assoc", "diagnostic", "association audit of V09 top-100 clusters (label-aware, not deployable)", decision="wrong merges and same-source repeats are rare; splits common at IoU .5 only",
        extra={"counts": {k: a[k] for k in ("clusters", "multi_member", "same_source", "mixed", "gt", "dup_clusters_50", "dup_highconf")}, "rates": a["rates"]})
    du = jload("dup.json")
    add("R16-S02", "dup", "diagnostic", "scorer-defined duplicate audit of the 60000 final boxes + ORACLE duplicate removal", decision="duplicate ceiling +0.27 pp (ORACLE); not the main bottleneck",
        extra={"duplicate_FP_by_iou": {t: v["duplicate_FP"] for t, v in du["by_iou"].items()}, "ORACLE_remove_duplicates_delta_pp": du["ORACLE_remove_duplicates_delta_pp"]})
    for k, v in (("gauss_s0.5", "gaussian sigma^2=.5"), ("linear_t0.5", "linear IoU>=.5"), ("linear_t0.7", "linear IoU>=.7")):
        add(f"R16-S03-{k}", "soft", "control", f"cluster-level soft decay, {v}", "soft.json", k, f"soft_{k}", "negative; only these three configurations are excluded")
    for k, kind in (("top_member_l0.1", "deployable-form"), ("top_member_l0.3", "sensitivity"), ("rf_member_l0.1", "deployable-form"), ("ORACLE_best_member_l0.1", "ORACLE")):
        add(f"R16-S04-{k}", "multi", kind, "within-cluster second geometry hypothesis at conf*lambda" + (" (GT picks the member; run before the instruction to avoid cluster oracles)" if kind == "ORACLE" else ""),
            "multi.json", k, f"multi_{k}", "within-WBF-cluster hypotheses: no deployable gain", {"secondary_boxes": get("multi.json", k)["secondary_boxes_in_300_clusters"]})
    c = jload("cov.json")
    add("R16-S05", "cov", "prerequisite", "source error covariance / BLUE fusion, GT-assisted association, 5-fold scene OOF, GTs with >=3 sources", decision="prerequisite failed: BLUE <= V09-like weighting",
        extra={"error_corr": {"yolo_yolo": c["error_corr"]["yolo_yolo_mean"], "yolo_hetero": c["error_corr"]["yolo_hetero_mean"]}, "oof": c["oof_fusion_given_correct_association"]})
    for k in ("M1_flat75_nms75", "M1_flat75_nms90", "M2_flat75_nms75_topgeom"):
        add(f"R16-S06-{k}", "mode", "architecture", "cluster-free flat-kernel mean-shift fuser on RAW candidates, one-vote-per-source confidence, mode NMS", "mode.json", k, f"full_{k}", "negative", {"cfg": get("mode.json", k)["cfg"]})
    add("R16-S06-smoke20", "mode", "smoke", "20-image smoke of the three mode configs (not scored as evidence)", decision="superseded by full H600", extra={"file": "mode_limit20.json"})
    for k in ("C1_M1_with_wbf_confidence", "C2_M1_one_step_geometry"):
        add(f"R16-S07-{k}", "mode2", "attribution-control", "attribution control on M1", "mode2.json", k, f"full_{k}", "see report", {"cfg": get("mode2.json", k)["cfg"]})
    g = jload("grad.json")
    add("R16-S08-prereq", "grad", "prerequisite", "Sobel edge-peak offset vs true edge error on V09 boxes (visible grayscale)", decision="prerequisite failed (|r|<=0.05)",
        extra={"prerequisite": g["prerequisite"], "oof_r2_vs_zero_shift": g["oof_r2_vs_zero_shift"]})
    for k in ("grad_alpha1.0", "grad_alpha0.5"):
        r = g["cases"][k]
        L.append({"id": f"R16-S08-{k}", "phase": "grad", "kind": "learned-refinement", "description": "scene-OOF HGB edge regressor, shift V09 boxes", "exit_code": 0,
                  "metrics": r["metrics"], "delta_v09_pp": r["delta_v09_pp"], "prediction_path": None, "decision": "negative",
                  "note": "no prediction file saved; per-box OOF predictions in grad_oof.npz"})
    for k in ("probs_geo", "probs_logit"):
        r = jload("probs.json")[k]
        L.append({"id": f"R16-S09-{k}", "phase": "probs", "kind": "control", "description": "ProbEn-style per-source score pooling on V09 clusters (own re-implementation of the idea)", "exit_code": 0,
                  "metrics": r["metrics"], "delta_v09_pp": r["delta_v09_pp"], "prediction_path": None, "decision": "negative", "note": "no prediction file saved"})
    r = jload("pool.json")["raw_all15_l0.1"]
    L.append({"id": "R16-S10-raw_all15_l0.1", "phase": "pool", "kind": "architecture-additive", "description": "V09 plus ALL raw candidates (15 sources) not already covered, at score*0.1", "exit_code": 0,
              "metrics": r["metrics"], "delta_v09_pp": r["delta_v09_pp"], "prediction_path": None, "added_boxes": r["added_boxes"], "decision": "negative", "note": "no prediction file saved"})
    for k in ("raw_hetero_l0.1", "raw_hetero_l0.03"):
        add(f"R16-S11-{k}", "pool2", "architecture-additive", "V09 plus raw RT/DEIM/RF candidates not within IoU .98 of a V09 box, appended at score*lambda",
            "pool2.json", k, f"pool2_{k}", "not promoted (below +0.5 pp reference, lambda added post hoc, H600 reused)",
            {"added_boxes_in_pool": get("pool2.json", k)["added_boxes_in_pool"], "v09_boxes_displaced_from_top100": get("pool2.json", k)["v09_boxes_displaced_from_top100"]})
    L.append({"id": "R16-S11-pool_first_pass", "phase": "pool", "kind": "architecture-additive", "description": "first pool pass; raw_hetero_l0.1 value reproduced exactly by pool2", "exit_code": 0, "prediction_path": None,
              "metrics": jload("pool.json")["raw_hetero_l0.1"]["metrics"], "delta_v09_pp": jload("pool.json")["raw_hetero_l0.1"]["delta_v09_pp"], "decision": "duplicate of R16-S11-raw_hetero_l0.1"})
    L.append({"id": "R16-env-1", "phase": "tooling", "kind": "failure", "description": "`timeout` is not available on macOS; load smoke test did not execute", "exit_code": 127, "prediction_path": None, "decision": "re-ran without timeout"})
    stats = jload("statistics.json")
    r16.save("experiment_ledger.json", {"protocol": "mmd-r16-sonnet-v1", "baseline": r15_score.V09_METRICS, "entries": L, "statistics_file": "statistics.json", "acceptance_file": "acceptance.json",
                                        "not_executed": ["Hungarian / source-constrained one-to-one association", "learned set/graph fusion (Deep Sets, set-to-set)", "learned image-feature box-quality estimator (ROI IoU regression)",
                                                         "NWD-based matching", "learned (non-Sobel) edge localisation", "cross-class conflict resolution", "per-class/scale reliability weighting",
                                                         "DEIMv2 integration (training in progress, artefacts not read)"], "stats_meta": stats["_meta"]})
    files = {}
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and p.name != "manifest.json":
            files[str(p)] = {"bytes": p.stat().st_size, "sha256": sha(p)}
    for s in ("r16_sonnet_research.py", "r16_sonnet_arch.py", "r16_sonnet_final.py"):
        files[s] = {"bytes": Path(s).stat().st_size, "sha256": sha(s)}
    r16.save("manifest.json", files)
    print("ledger entries", len(L), "manifest files", len(files))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("stats", "ledger"))
    args = ap.parse_args()
    {"stats": phase_stats, "ledger": phase_ledger}[args.phase]()
