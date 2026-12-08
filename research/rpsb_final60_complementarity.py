#!/usr/bin/env python3
"""CPU-only H600 comparison of C3, RGB-only Final60 and RPSB Final60 banks.

Uses already exported prediction rows, frozen H600 truth and the production
NMS70 / confidence-cut / Top100 contract. Coverage is GT-wise maximum same-class
IoU, not one-to-one matching. No model, GPU, training or Test1000 is used.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_key] = "1"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def memory_available_kib() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1])
    except OSError:
        pass
    return None


def corr(x, y) -> float | None:
    import numpy as np
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 3 or float(np.std(x)) == 0 or float(np.std(y)) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def quantiles(values):
    import numpy as np
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {"mean": None, "median": None, "p90": None}
    return {"mean": float(values.mean()), "median": float(np.median(values)),
            "p90": float(np.percentile(values, 90))}


def load_inputs(root: Path, stems: list[str], P, E, Eval, expected_c3_sha: str):
    from r9_cpu.d2_rt_duplicates_lib import nms
    from postproc_eval import submit

    specs = {
        "C3": {"path": root / "runs/ops/r38-c3/endpoint/candidates.json.gz",
               "expected_sha256": expected_c3_sha, "report": None},
        "RGB-only Final60": {"path": root / "runs/ops/rpsb-train-20261208/post-rgb/current/export/real/candidates.json.gz",
                             "report": root / "runs/ops/rpsb-train-20261208/post-rgb/current/export/real/report.json"},
        "RPSB Final60": {"path": root / "runs/ops/rpsb-train-20261208/post-rpsb/current/export/real/candidates.json.gz",
                         "report": root / "runs/ops/rpsb-train-20261208/post-rpsb/current/export/real/report.json"},
    }
    raw_banks, nms_banks, final_banks, source_rows = {}, {}, {}, {}
    for name, spec in specs.items():
        path = spec["path"].resolve(strict=True)
        digest = sha(path)
        if spec.get("expected_sha256") and digest != spec["expected_sha256"]:
            raise ValueError(f"{name} source SHA differs from the frozen C3 record")
        report = None
        if spec.get("report"):
            report_path = spec["report"].resolve(strict=True)
            report = P.read(report_path)
            required = (report.get("split") == "H600" and report.get("images") == 600
                        and report.get("h600_training_overlap") is False
                        and report.get("labels_read") is False
                        and report.get("ir_mode") == "real"
                        and report.get("selection") == "fixed Final60 EMA, no H600 best selection"
                        and report.get("candidate_sha256") == digest
                        and report.get("candidate_contract", {}).get("topk") == 300
                        and report.get("candidate_contract", {}).get("nms") is False)
            if not required or set(report.get("image_stems", [])) != set(stems):
                raise ValueError(f"{name} export report violates the fixed H600/Final60 contract")
            spec["report_sha256"] = sha(report_path)
            spec["checkpoint_sha256"] = report.get("final_ema_sha256")
        raw = P.read_candidate_rows(path, stems, max_rows=300)
        if any(len(rows) > 300 for rows in raw.values()):
            raise ValueError(f"{name} candidate bank exceeds its declared top-300 export")
        filtered = {s: nms(raw[s], .70) for s in stems}
        submitted = {s: submit(filtered[s], 0) for s in stems}
        raw_banks[name] = raw
        nms_banks[name] = filtered
        final_banks[name] = submitted
        source_rows[name] = {"path": str(path), "sha256": digest,
                             "rows": sum(map(len, raw.values())),
                             "rows_after_nms70": sum(map(len, filtered.values())),
                             "rows_after_cutoff_top100": sum(map(len, submitted.values())),
                             "report_path": str(spec["report"].resolve()) if spec.get("report") else None,
                             "report_sha256": spec.get("report_sha256"),
                             "checkpoint_sha256": spec.get("checkpoint_sha256")}
    return raw_banks, nms_banks, final_banks, source_rows


def best_per_gt(truth, bank, stems, E):
    from r9_cpu.util import same_class_iou
    best = {}
    for stem in stems:
        gt, pred = truth[stem], bank[stem]
        q = E.quality(gt, pred)
        matrix = same_class_iou(gt, pred)
        selected = []
        for j, target in enumerate(gt):
            ids = [i for i, row in enumerate(pred) if row.category == target.category]
            selected.append(pred[ids[int(matrix[ids, j].argmax())]] if ids else None)
        best[stem] = {"iou": q, "box": selected}
    return best


def coverage_report(truth, stems, names, stages, E, classes, thresholds=(.50, .75, .90, .95)):
    import numpy as np
    gt_count = {c: 0 for c in classes}
    for rows in truth.values():
        for b in rows:
            gt_count[classes[int(b.category)]] += 1
    result = {}
    pair_names = (("C3", "RGB-only Final60"), ("C3", "RPSB Final60"),
                  ("RGB-only Final60", "RPSB Final60"))
    for stage_name, stage in stages.items():
        best = {n: best_per_gt(truth, stage[n], stems, E) for n in names}
        stage_out = {"rows": {n: sum(map(len, stage[n].values())) for n in names}, "thresholds": {}}
        for threshold in thresholds:
            per_class = {cls: {"gt": gt_count[cls], "covered": {n: 0 for n in names}, "pairs": {}}
                         for cls in classes}
            global_covered = {n: 0 for n in names}
            global_pairs = {f"{a}__vs__{b}": {"both": 0, "neither": 0, "first_only": 0,
                                             "second_only": 0, "union": 0}
                            for a, b in pair_names}
            for stem in stems:
                gt = truth[stem]
                hit = {n: best[n][stem]["iou"] >= threshold for n in names}
                for j, target in enumerate(gt):
                    cls = classes[int(target.category)]
                    for name in names:
                        if bool(hit[name][j]):
                            global_covered[name] += 1
                            per_class[cls]["covered"][name] += 1
                    for a, b in pair_names:
                        key = f"{a}__vs__{b}"
                        ha, hb = bool(hit[a][j]), bool(hit[b][j])
                        state = "both" if ha and hb else "first_only" if ha else "second_only" if hb else "neither"
                        global_pairs[key][state] += 1
                        if state != "neither":
                            global_pairs[key]["union"] += 1
                        p = per_class[cls]["pairs"].setdefault(key, {"both": 0, "neither": 0,
                                                                         "first_only": 0, "second_only": 0,
                                                                         "union": 0})
                        p[state] += 1
                        if state != "neither":
                            p["union"] += 1
            stage_out["thresholds"][f"{threshold:.2f}"] = {
                "gt": sum(gt_count.values()),
                "covered": global_covered,
                "pairs": global_pairs,
                "per_class": per_class,
            }
        result[stage_name] = stage_out
    return result


def box_errors(target, pred):
    gx, gy, gw, gh = target.xywh
    px, py, pw, ph = pred.xywh
    return {"dx_gtw": (px - gx) / max(gw, 1e-9),
            "dy_gth": (py - gy) / max(gh, 1e-9),
            "log_width_ratio": math.log(max(pw, 1e-9) / max(gw, 1e-9)),
            "log_height_ratio": math.log(max(ph, 1e-9) / max(gh, 1e-9)),
            "confidence": float(pred.confidence)}


def localization_report(truth, stems, names, bank, E):
    import numpy as np
    from r9_cpu.util import iou_matrix
    pairs = (("C3", "RGB-only Final60"), ("C3", "RPSB Final60"),
             ("RGB-only Final60", "RPSB Final60"))
    best = {n: best_per_gt(truth, bank[n], stems, E) for n in names}
    output = {"rule": "GT-wise best same-class box; localization statistics include GTs covered by both members at IoU >= 0.50; repeated use of a prediction across GTs is possible and this is not one-to-one recall.",
              "threshold": .50, "pairs": {}}
    fields = ("dx_gtw", "dy_gth", "log_width_ratio", "log_height_ratio")
    for a, b in pairs:
        iou_a, iou_b, inter_box_iou, conf_a, conf_b = [], [], [], [], []
        errors_a, errors_b = {k: [] for k in fields}, {k: [] for k in fields}
        deltas = {k: [] for k in fields}
        for stem in stems:
            gt = truth[stem]
            aa, bb = best[a][stem], best[b][stem]
            for j, target in enumerate(gt):
                pa, pb = aa["box"][j], bb["box"][j]
                if aa["iou"][j] < .5 or bb["iou"][j] < .5 or pa is None or pb is None:
                    continue
                ea, eb = box_errors(target, pa), box_errors(target, pb)
                iou_a.append(float(aa["iou"][j])); iou_b.append(float(bb["iou"][j]))
                conf_a.append(ea["confidence"]); conf_b.append(eb["confidence"])
                inter_box_iou.append(float(iou_matrix(np.array([pa.xyxy]), np.array([pb.xyxy]))[0, 0]))
                for key in fields:
                    errors_a[key].append(ea[key]); errors_b[key].append(eb[key])
                    deltas[key].append(ea[key] - eb[key])
        residual = {}
        for key in fields:
            x, y = errors_a[key], errors_b[key]
            residual[key] = {"pearson_signed_error_correlation": corr(x, y),
                             "first_mean_signed_error": float(np.mean(x)) if x else None,
                             "second_mean_signed_error": float(np.mean(y)) if y else None,
                             "first_abs_error": quantiles(np.abs(x)),
                             "second_abs_error": quantiles(np.abs(y)),
                             "mean_absolute_between_model_error_difference": float(np.mean(np.abs(deltas[key]))) if deltas[key] else None}
        output["pairs"][f"{a}__vs__{b}"] = {
            "common_matched_gt_count": len(iou_a),
            "per_gt_best_iou_first": quantiles(iou_a),
            "per_gt_best_iou_second": quantiles(iou_b),
            "iou_correlation_pearson": corr(iou_a, iou_b),
            "mean_iou_difference_first_minus_second": float(np.mean(np.asarray(iou_a) - np.asarray(iou_b))) if iou_a else None,
            "selected_box_pair_iou": quantiles(inter_box_iou),
            "confidence_first": quantiles(conf_a), "confidence_second": quantiles(conf_b),
            "confidence_correlation_pearson": corr(conf_a, conf_b),
            "shared_localization_residual": residual,
        }
    # The two continued parents' residuals from the common C3 parent are correlated
    # only within GTs that both new parents cover at the declared matching threshold.
    rpsb_iou, rgb_iou = [], []
    for stem in stems:
        c3, rgb, rpsb = (best[n][stem]["iou"] for n in names)
        mask = (rgb >= .5) & (rpsb >= .5)
        rpsb_iou.extend((rpsb[mask] - c3[mask]).tolist())
        rgb_iou.extend((rgb[mask] - c3[mask]).tolist())
    output["shared_c3_residual_on_joint_new_hits"] = {
        "gt_count": len(rpsb_iou),
        "rpsb_delta_iou_vs_c3": quantiles(rpsb_iou),
        "rgb_delta_iou_vs_c3": quantiles(rgb_iou),
        "delta_iou_correlation_pearson": corr(rpsb_iou, rgb_iou),
        "definition": "Per-GT best-IoU deltas versus C3, restricted to GTs where both new models achieve IoU >= 0.50; GT-wise maxima can reuse predicted boxes."
    }
    return output


def make_markdown(report):
    names = report["models"]
    overall = report["metrics"]
    coverage = report["coverage"]["official_top100"]["thresholds"]
    lines = ["# H600 prediction complementarity: C3 and Final60 parents", "",
             "This analysis reads the fixed H600 exports from C3 Final100, RGB-only Final60 and RPSB Final60. All banks use the same NMS 0.70, competition confidence cutoff and official per-image Top100 before coverage/AP. It does not run model inference. Source hashes and full per-class tables are in `report.json`.", "",
             "## AP after the production single-model contract", "",
             "| Model | mAP50–95 | AP50 | AP75 | AP90 | AP95 |", "|---|---:|---:|---:|---:|---:|"]
    for name in names:
        m = overall[name]
        lines.append(f"| {name} | {100*m['mAP50-95']:.4f} | {100*m['AP50']:.4f} | {100*m['AP75']:.4f} | {100*m['AP90']:.4f} | {100*m['AP95']:.4f} |")
    lines += ["", "## GT coverage after Top100", "",
              "Coverage is each GT's maximum IoU with a same-class retained box. Rows do not represent one-to-one recall. `RPSB only` and `RGB only` are unique GT hits against one another at the indicated threshold.", ""]
    for threshold in ("0.50", "0.75", "0.90", "0.95"):
        d = coverage[threshold]
        p = d["pairs"]["RGB-only Final60__vs__RPSB Final60"]
        lines.append(f"At IoU {threshold}: C3 {d['covered']['C3']}/{d['gt']}; RGB-only {d['covered']['RGB-only Final60']}/{d['gt']}; RPSB {d['covered']['RPSB Final60']}/{d['gt']}; shared new-parent hits {p['both']}; RGB-only unique {p['first_only']}; RPSB unique {p['second_only']}; shared misses {p['neither']}.")
    lines += ["", "### Per-class unique hits at IoU 0.75", "",
              "| Class | GT | C3 covered | RGB covered | RPSB covered | RGB-only unique vs RPSB | RPSB-only unique vs RGB | Both new | Both miss |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    d = coverage["0.75"]["per_class"]
    key = "RGB-only Final60__vs__RPSB Final60"
    for cls in report["classes"]:
        row = d[cls]; pair = row["pairs"][key]
        lines.append(f"| {cls} | {row['gt']} | {row['covered']['C3']} | {row['covered']['RGB-only Final60']} | {row['covered']['RPSB Final60']} | {pair['first_only']} | {pair['second_only']} | {pair['both']} | {pair['neither']} |")
    lines += ["", "## Localization and shared residuals", "",
              "For each GT, each model contributes its highest-IoU same-class prediction. Statistics below include only GTs for which both models have IoU ≥0.50; a prediction may be selected for more than one GT, so these are GT-wise localization diagnostics rather than one-to-one object matches. Center residuals are normalized by GT width/height and size residuals are log(predicted/GT).", ""]
    for pair, d in report["localization"]["pairs"].items():
        lines.append(f"- `{pair}`: {d['common_matched_gt_count']} jointly matched GT; selected-box IoU median {d['selected_box_pair_iou']['median']:.3f}; best-IoU correlation {d['iou_correlation_pearson'] if d['iou_correlation_pearson'] is not None else 'n/a'}; confidence correlation {d['confidence_correlation_pearson'] if d['confidence_correlation_pearson'] is not None else 'n/a'}.")
        for field, item in d["shared_localization_residual"].items():
            lines.append(f"  - {field}: signed-error correlation {item['pearson_signed_error_correlation'] if item['pearson_signed_error_correlation'] is not None else 'n/a'}, mean absolute residual gap {item['mean_absolute_between_model_error_difference'] if item['mean_absolute_between_model_error_difference'] is not None else 'n/a'}.")
    shared = report["localization"]["shared_c3_residual_on_joint_new_hits"]
    lines += ["", f"On {shared['gt_count']} GTs jointly covered by both new parents at IoU≥0.50, their IoU improvements over C3 correlate at {shared['delta_iou_correlation_pearson'] if shared['delta_iou_correlation_pearson'] is not None else 'n/a'}. The JSON provides each parent’s gain distribution and all IoU-threshold class counts.", "",
              "## Interpretation boundary", "",
              "This report describes H600 prediction overlap and localization. It does not establish a production-fusion gain or statistical generalization; fused-pool AP and scene bootstrap belong to the separate strong-pool report. Shared GT-wise residuals are evidence about prediction dependence, not proof that the models learned identical internal features.", ""]
    return "\n".join(lines)


def main(args):
    start = time.monotonic()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if memory_available_kib() is not None and memory_available_kib() < args.min_mem_kib:
        raise RuntimeError(f"MemAvailable below guard: {memory_available_kib()} KiB < {args.min_mem_kib} KiB")
    import numpy as np
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        root = args.root.resolve(strict=True)
        os.chdir(root)
        sys.path.insert(0, str(root))
        import r15_score as P
        import r38_r39_evaluate as E
        from e05_competition_eval import CLASSES
        from research.r45 import evaluate as Eval

        spec = P.read(root / "mmd_r38_r39_v16.json")
        stems = [p.stem for p in Eval.validation_images(Eval.checked(root, spec["manifest"]), root)]
        if len(stems) != 600 or len(set(stems)) != 600:
            raise ValueError("Pinned H600 must contain 600 unique images")
        folds = P.read(Eval.checked(root, spec["folds"]))["folds"]
        scene_by_stem = {r["stem"]: r["scene"] for rows in folds for r in rows}
        if set(scene_by_stem) != set(stems):
            raise ValueError("Pinned scene-fold manifest differs from H600")
        truth, dims = E.truth_inputs(root, spec, stems)
        raw, after_nms, final, source_rows = load_inputs(root, stems, P, E, Eval,
                                                         "168e1c920eed4ef801ebb4ce8435debaf43f839ab4abf1fce173bd291466d9cc")
        names = ("C3", "RGB-only Final60", "RPSB Final60")
        rows = {}
        for name in names:
            rows[name] = final[name]
        metrics = {name: E.metrics(truth, rows[name]) for name in names}
        # Reconcile the two newly scored banks against their formal scoring receipts.
        parity = {}
        for arm, model_name in (("rgb", "RGB-only Final60"), ("rpsb", "RPSB Final60")):
            prior = P.read(root / f"runs/ops/rpsb-train-20261208/post-{arm}/current/score/score.json")
            key = f"{arm}_real/nms70"
            # Older receipts use arm-prefixed names; find the sole matching real/NMS70 record if schema naming differs.
            candidates = [k for k in prior["metrics"] if k.endswith("real/nms70") and k.startswith(arm)]
            if key in prior["metrics"]: candidates = [key]
            if not candidates:
                raise ValueError(f"Formal H600 score receipt lacks {arm} real/nms70 metrics")
            old = prior["metrics"][candidates[0]]
            fields = ("mAP50-95", "AP50", "AP75", "AP90", "AP95")
            parity[model_name] = {k: {"formal": old[k], "recomputed": metrics[model_name][k],
                                      "abs_diff": abs(old[k] - metrics[model_name][k])}
                                  for k in fields}
            if any(v["abs_diff"] > 1e-10 for v in parity[model_name].values()):
                raise ValueError(f"Recomputed NMS70 score differs from formal {arm} receipt")
        coverage = coverage_report(truth, stems, names,
                                   {"after_nms70": after_nms, "official_top100": final}, E, CLASSES)
        localization = localization_report(truth, stems, names, final, E)
        report = {
            "schema": "mmd-rpsb-final60-h600-complementarity-v1",
            "exit_code": 0,
            "scope": "CPU analysis of cached H600 predictions; no detector forward, no training, no Test1000",
            "protocol": {"input": "FP32 normalized original-image cxcywh, top300 per image before NMS",
                         "nms_iou": .70, "confidence_cutoff": "postproc_eval.PRIMARY as float32; postproc_eval.submit applies official cutoff and Top100",
                         "bootstrap": "not computed in this prediction-overlap study; no new inferential claim",
                         "gt_count": sum(map(len, truth.values())), "image_count": len(stems),
                         "gt_matching": "independent per-GT max same-class IoU; predictions may be reused across GTs"},
            "models": list(names), "classes": list(CLASSES), "sources": source_rows,
            "metrics": metrics, "score_receipt_parity": parity,
            "coverage": coverage, "localization": localization,
            "runtime": {"python": platform.python_version(), "platform": platform.platform(),
                        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                        "numeric_threads": 1, "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                        "mem_available_kib_start": memory_available_kib(),
                        "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                        "seconds": time.monotonic() - start,
                        "runner_source_sha256": args.source_sha256},
        }
        (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        (out / "summary.md").write_text(make_markdown(report))
        receipt = {"schema": "mmd-rpsb-final60-complementarity-exit-v1", "exit_code": 0,
                   "report_sha256": sha(out / "report.json"), "summary_sha256": sha(out / "summary.md"),
                   "runner_source_sha256": args.source_sha256, "finished_unix": time.time()}
        (out / "exit_code.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps({"exit_code": 0, "report": str(out / "report.json"),
                          "seconds": report["runtime"]["seconds"], "peak_rss_kib": report["runtime"]["peak_rss_kib"],
                          "mem_available_kib": report["runtime"]["mem_available_kib_start"],
                          "mAP50-95": {n: metrics[n]["mAP50-95"] for n in names},
                          "score_parity_max_abs_diff": max(v["abs_diff"] for row in parity.values() for v in row.values())},
                         ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--min-mem-kib", type=int, default=5 * 1024 * 1024)
    args = parser.parse_args()
    try:
        main(args)
    except Exception as exc:
        args.output.mkdir(parents=True, exist_ok=True)
        failure = {"schema": "mmd-rpsb-final60-complementarity-failure-v1", "exit_code": 1,
                   "error_type": type(exc).__name__, "error": str(exc),
                   "runner_source_sha256": args.source_sha256, "failed_unix": time.time()}
        (args.output / "failure.json").write_text(json.dumps(failure, ensure_ascii=False, indent=2) + "\n")
        raise
