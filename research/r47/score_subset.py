#!/usr/bin/env python3
"""Score one completed R47 CPU arm against frozen V30 assets.

This reads candidate exports produced by R47 diagnose.py and scores the exact
selected H600 stems. It does not import torch, run detector inference, fit an
OOF head, tune weights, or read Test1000.

Example on tx:
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python3 -B research/r47/score_subset.py \
      --root /home/luqie/projects/mmd \
      --diagnostics /home/luqie/projects/mmd/runs/ops/r47-prep-01/h600-final-off8/results \
      --output /home/luqie/projects/mmd/runs/ops/r47-prep-01/h600-final-off8-score/results \
      --role Final100 --mode off8 --actual-score /home/luqie/projects/mmd/runs/ops/r47-prep-01/h600-final-actual-score/results/score_subset.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def parse_rows(rows, where, max_rows=300, legacy=False):
    from e05_competition_eval import Box, CLASSES, valid_box

    if not isinstance(rows, list) or len(rows) > max_rows:
        raise ValueError(f"Invalid row list or row cap exceeded: {where}")
    parsed = []
    for row in rows:
        if (not isinstance(row, list) or len(row) != 6
                or isinstance(row[0], bool) or not isinstance(row[0], (int, float))
                or int(row[0]) != row[0] or not 0 <= int(row[0]) < len(CLASSES)):
            raise ValueError(f"Invalid class/row shape: {where}")
        vals = row[1:]
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in vals):
            raise ValueError(f"Non-numeric candidate value: {where}")
        box = Box(int(row[0]), tuple(float(v) for v in vals[:4]), float(vals[4]))
        if not legacy and (not valid_box(box) or any(v < -1e-7 or v > 1 + 1e-7 for v in box.xyxy)):
            raise ValueError(f"Invalid normalized candidate geometry/score: {where}")
        parsed.append(box)
    return parsed


def selected_bank(raw, all_stems, selected, where, selector="", nms_iou=None):
    from r9_cpu.d2_rt_duplicates_lib import nms

    for key in selector.replace("\\", ".").split("."):
        if key:
            raw = raw[key]
    if not isinstance(raw, dict) or set(raw) != set(all_stems):
        raise ValueError(f"Asset H600 coverage differs: {where}")
    # Match E.asset_bank: retain original legacy geometry. The frozen fusion
    # applies its own valid_box/cutoff filters; do not silently clip old assets.
    bank = {stem: parse_rows(raw[stem], f"{where}:{stem}", max_rows=10000, legacy=True) for stem in selected}
    if nms_iou is not None:
        bank = {stem: nms(rows, float(nms_iou)) for stem, rows in bank.items()}
    return bank


def load_selected(root, record, all_stems, selected, P, Eval):
    path = Eval.checked(root, record)
    raw = P.read(path)
    bank = selected_bank(raw, all_stems, selected, str(path),
                         record.get("selector", ""), record.get("nms"))
    return bank, {"name": record["name"], "path": record["path"],
                  "sha256": record["sha256"], "selected_images": len(bank)}


def diagnostic_bank(path, selected, role, expected_mode):
    import r15_score as P

    raw = P.read(path)
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"Empty/invalid diagnostic candidate file: {path}")
    if expected_mode not in raw:
        raise ValueError(f"Unexpected {role} modes: {sorted(raw)}")
    result = {}
    for mode in (expected_mode,):
        rows_by_stem = raw[mode]
        if set(rows_by_stem) != set(selected):
            raise ValueError(f"{role}/{mode} stems differ from diagnostics/inputs.json")
        result[mode] = {stem: parse_rows(rows_by_stem[stem], f"{role}/{mode}:{stem}")
                        for stem in selected}
    return result


def matching_comparison(cpu, historical):
    """Maximum-total-IoU one-to-one class match, then summarize row deltas."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    from r9_cpu.util import iou_matrix

    summaries = []
    total_cpu = total_history = total_matches = 0
    all_ious, abs_xywh, abs_scores = [], [], []
    for stem in cpu:
        crows, hrows = cpu[stem], historical[stem]
        total_cpu += len(crows)
        total_history += len(hrows)
        image_ious, image_xywh, image_scores = [], [], []
        matched = 0
        for cls in sorted({b.category for b in crows} | {b.category for b in hrows}):
            ci = [i for i, b in enumerate(crows) if b.category == cls]
            hi = [i for i, b in enumerate(hrows) if b.category == cls]
            if not ci or not hi:
                continue
            cxy = np.asarray([crows[i].xyxy for i in ci], dtype=np.float64)
            hxy = np.asarray([hrows[i].xyxy for i in hi], dtype=np.float64)
            overlap = iou_matrix(cxy, hxy)
            rr, cc = linear_sum_assignment(-overlap)
            for a, b in zip(rr.tolist(), cc.tolist()):
                cr, hr = crows[ci[a]], hrows[hi[b]]
                image_ious.append(float(overlap[a, b]))
                image_xywh.append(max(abs(x - y) for x, y in zip(cr.xywh, hr.xywh)))
                image_scores.append(abs(cr.confidence - hr.confidence))
                matched += 1
        total_matches += matched
        all_ious.extend(image_ious)
        abs_xywh.extend(image_xywh)
        abs_scores.extend(image_scores)
        summaries.append({
            "stem": stem,
            "cpu_rows": len(crows),
            "historical_rows": len(hrows),
            "same_class_matches": matched,
            "max_abs_normalized_xywh": max(image_xywh, default=0.0),
            "max_abs_score": max(image_scores, default=0.0),
            "min_matched_iou": min(image_ious, default=None),
            "median_matched_iou": float(np.median(image_ious)) if image_ious else None,
        })
    return {
        "matching": "per-class one-to-one assignment maximizing total IoU",
        "cpu_rows": total_cpu,
        "historical_rows": total_history,
        "same_class_matches": total_matches,
        "unmatched_cpu_rows": total_cpu - total_matches,
        "unmatched_historical_rows": total_history - total_matches,
        "max_abs_normalized_xywh": max(abs_xywh, default=0.0),
        "max_abs_score": max(abs_scores, default=0.0),
        "min_matched_iou": min(all_ious, default=None),
        "median_matched_iou": float(np.median(all_ious)) if all_ious else None,
        "per_image": summaries,
    }


def metric_delta(current, actual):
    fields=("mAP50-95","AP50","AP75","AP90","AP95")
    return {key: float(current[key])-float(actual[key]) for key in fields}


def main(args):
    started = time.monotonic()
    sys.path.insert(0, str(args.root.resolve()))
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[key] = "1"

    import numpy as np
    from threadpoolctl import threadpool_limits
    import r15_score as P
    import r38_r39_evaluate as E
    import r38_r39_credit as Credit
    from e05_competition_eval import validation_images
    from postproc_eval import fuse
    from r9_cpu.d2_rt_duplicates_lib import nms
    import joblib
    from importlib.metadata import version
    import research.r45.evaluate as Eval

    root = args.root.resolve(strict=True)
    if root != Eval.ROOT.resolve():
        raise ValueError("--root must be the repository containing this script and frozen evaluate.py")
    os.chdir(root)
    diagnostics = args.diagnostics.resolve(strict=True)
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite output: {output}")

    inputs_path = diagnostics / f"{args.role}-inputs.json"
    complete_path = diagnostics / f"{args.role}-complete.json"
    inputs = P.read(inputs_path)
    complete = P.read(complete_path)
    if complete.get("exit_code") != 0:
        raise ValueError("R47 intervention arm did not complete successfully")
    spec = P.read(root / "mmd_r38_r39_v16.json")
    manifest_path = Eval.checked(root, spec["manifest"])
    all_stems = [p.stem for p in validation_images(manifest_path, Path("."))]
    selected_files = inputs.get("selected")
    if not isinstance(selected_files, list) or not 1 <= len(selected_files) <= 600:
        raise ValueError("Expected 1-600 selected H600 stems from diagnose.py")
    selected = [Path(n).stem for n in selected_files]
    if len(set(selected)) != len(selected) or not set(selected) <= set(all_stems):
        raise ValueError("Diagnostic stems are duplicated or outside frozen H600")
    if inputs.get("manifest_sha256") != spec["manifest"]["sha256"]:
        raise ValueError("Diagnostic selection belongs to a different H600 manifest")

    role = args.role
    mode = args.mode
    checkpoint_hashes = {
        "Best79": "0f271d57ebcec623ee73eb173cfd2bece4e149db4068676477512fe12d58d5f7",
        "Final100": "e888d72ed1cb1cf7751d115a7648e0059b95c6fca63f933c7f52c10a8b0d45ed",
    }
    expected_checkpoints = {role: checkpoint_hashes[role]}
    if (complete.get("role") != role or complete.get("exit_code") != 0
            or complete.get("checkpoint_sha256") != checkpoint_hashes[role]
            or mode not in complete.get("modes", [])):
        raise ValueError(f"Diagnostic checkpoint/mode identity mismatch: {role}/{mode}")
    if inputs.get("checkpoint") != role or inputs.get("checkpoint_sha256") != checkpoint_hashes[role]:
        raise ValueError("Input manifest checkpoint identity mismatch")

    recipe, seal = Eval.frozen_assets(root)
    if recipe["contexts"]["V30"]["additions"] != {"Best": 4, "C4": 4}:
        raise ValueError("Frozen V30 no-Full recipe differs from Best4+C4_4")
    adaptation = P.read(Eval.ADAPTATION)
    if (adaptation.get("exit_code") != 0 or adaptation.get("recipe_sha256") != P.sha(Eval.RECIPE)
            or adaptation.get("scene_disjoint") is not True or adaptation.get("folds") != 5):
        raise ValueError("Frozen R44 OOF adaptation receipt is incomplete or changed")
    by_fold = dict(enumerate(spec["heads"]))
    if sorted(by_fold) != list(range(5)):
        raise ValueError("Frozen original 32-D OOF head manifest is incomplete")
    heads32 = {}
    for fold, record in by_fold.items():
        path = Eval.checked(root, record)
        head = joblib.load(path)
        if getattr(head, "n_features_in_", None) != 32 or P.sha(path) != record["sha256"]:
            raise ValueError(f"V30 frozen OOF head schema/SHA mismatch: fold {fold}")
        heads32[fold] = head

    folds_path = Eval.checked(root, spec["folds"])
    folds = P.read(folds_path)["folds"]
    fold_id = {row["stem"]: i for i, fold in enumerate(folds) for row in fold}
    if len(fold_id) != 600 or set(fold_id) != set(all_stems):
        raise ValueError("Frozen RealCredit OOF folds do not cover H600 exactly once")
    truth_all, _dims = E.truth_inputs(root, spec, all_stems)
    truth = {s: truth_all[s] for s in selected}

    records, extras = Eval.source_records(root, spec)
    if len(records) != 19 or set(extras) != {"Best", "C4"}:
        raise ValueError("Expected fixed V30 19 old streams plus historical Best and C4")
    base_banks, asset_receipts = [], []
    with threadpool_limits(limits=1):
        for record in records:
            bank, receipt = load_selected(root, record, all_stems, selected, P, Eval)
            base_banks.append(bank)
            asset_receipts.append(receipt)
        historical_best, receipt = load_selected(root, extras["Best"], all_stems, selected, P, Eval)
        asset_receipts.append(receipt)
        c4_raw, receipt = load_selected(root, extras["C4"], all_stems, selected, P, Eval)
        asset_receipts.append(receipt)
        historical_best_nms = {s: nms(historical_best[s], .7) for s in selected}
        c4_nms = {s: nms(c4_raw[s], .7) for s in selected}
        base_names = [r["name"] for r in records]
        base_weights = [float(r["weight"]) for r in records]
        if abs(sum(base_weights) - 20.5) > 1e-8:
            raise ValueError(f"Expected 19 old streams with total weight 20.5, got {sum(base_weights)}")
        r6_index, r7_index = (base_names.index(n) for n in spec["witnesses"])

        # Post-source-NMS input pools define the two explicit uniqueness references.
        current21 = {s: sum([b[s] for b in base_banks], []) + historical_best_nms[s] + c4_nms[s]
                     for s in selected}
        leave_best_out20 = {s: sum([b[s] for b in base_banks], []) + c4_nms[s]
                            for s in selected}
        current21_per, current21_weights = [], [*base_weights, 4.0, 4.0]
        leave20_per, leave20_weights = [], [*base_weights, 4.0]
        for stem in selected:
            current21_per.append([*(b[stem] for b in base_banks), historical_best_nms[stem], c4_nms[stem]])
            leave20_per.append([*(b[stem] for b in base_banks), c4_nms[stem]])
        if abs(sum(current21_weights) - 28.5) > 1e-8 or abs(sum(leave20_weights) - 24.5) > 1e-8:
            raise ValueError("Frozen V30 source weight totals changed")

        def credited_output(per, weights, stem):
            fused = fuse(per, .75, weights)
            old_streams = [bank[stem] for bank in base_banks]
            r6, r7 = old_streams[r6_index], old_streams[r7_index]
            return Credit.credited(fused, r6, r7, heads32[fold_id[stem]])

        baseline_rows = {"current21": {}, "leave_best_out20": {}}
        for i, stem in enumerate(selected):
            baseline_rows["current21"][stem] = credited_output(current21_per[i], current21_weights, stem)
            baseline_rows["leave_best_out20"][stem] = credited_output(leave20_per[i], leave20_weights, stem)

        diagnostic_files = {}
        for checkpoint_role in expected_checkpoints:
            path = diagnostics / f"{checkpoint_role}-candidates.json"
            diagnostic_files[checkpoint_role] = diagnostic_bank(path, selected, checkpoint_role, mode)

        # Compare current CPU actual rows to the SHA-pinned historical actual cache.
        parity = {}
        historical_records = {r["name"]: r for r in P.read(Eval.BOX_INPUTS)["banks"]}
        cache_role = "Best" if role == "Best79" else "Final"
        if cache_role not in historical_records:
            raise ValueError(f"Missing historical {cache_role} candidate record")
        cache_record = historical_records[cache_role]
        historical_actual, cache_receipt = load_selected(root, cache_record, all_stems, selected, P, Eval)
        if mode == "actual":
            cpu_actual = diagnostic_files[role]["actual"]
            parity[role] = {
                "historical_asset": cache_receipt,
                "same_image_actual": matching_comparison(cpu_actual, historical_actual),
                "cpu_actual_sample_metrics": Eval.validate_metric_schema(E.metrics(truth, cpu_actual)),
                "historical_actual_sample_metrics": Eval.validate_metric_schema(E.metrics(truth, historical_actual)),
            }

        actual_report=None;actual_path=None
        if args.actual_score:
            actual_path=args.actual_score.resolve(strict=True);actual_report=P.read(actual_path)
            if (actual_report.get("role")!=role or actual_report.get("mode")!="actual"
                    or actual_report.get("selected_stems")!=selected):
                raise ValueError("--actual-score must be same-role actual metrics for identical selected H600 stems")
        if mode!="actual" and actual_report:
            reused_historical_controls=actual_report.get("reused_historical_controls",{})
            if set(reused_historical_controls)!={"actual","zero","prev"}:
                raise ValueError("Paired actual score lacks the reused actual/zero/prev controls")
        else:
            # Reuse existing full-H600 actual/zero/prev exports; score only
            # selected images and place each into the fixed Best slot.
            reused_historical_controls = {}
            control_prefix = "Best" if role == "Best79" else "Final"
            for control in ("actual", "zero", "prev"):
                control_role = control_prefix if control == "actual" else f"{control_prefix}_{control}"
                if control_role not in historical_records:
                    raise ValueError(f"Missing previously exported control candidates: {control_role}")
                record = historical_records[control_role]
                control_bank, receipt = load_selected(root, record, all_stems, selected, P, Eval)
                control_nms = {s:nms(control_bank[s],.7) for s in selected}
                control_final = {}
                for stem in selected:
                    per=[*(bank[stem] for bank in base_banks),control_nms[stem],c4_nms[stem]]
                    control_final[stem]=credited_output(per,current21_weights,stem)
                high_iou={}
                for threshold in (.90,.95):
                    raw_unique=after_nms=retained=0
                    for stem in selected:
                        ref_q=E.quality(truth[stem],leave_best_out20[stem])
                        raw_q=E.quality(truth[stem],control_bank[stem])
                        nms_q=E.quality(truth[stem],control_nms[stem])
                        final_q=E.quality(truth[stem],control_final[stem])
                        unique=(ref_q<threshold)&(raw_q>=threshold)
                        raw_unique+=int(unique.sum());after_nms+=int((unique&(nms_q>=threshold)).sum())
                        retained+=int((unique&(final_q>=threshold)).sum())
                    high_iou[str(threshold)]={"raw_unique_vs_leave_best_out20":raw_unique,
                        "after_candidate_nms":after_nms,"retained_after_wbf_credited_final100":retained}
                reused_historical_controls[control]={"asset":receipt,
                    "native_metrics":Eval.validate_metric_schema(E.metrics(truth,control_bank)),
                    "fused_metrics":Eval.validate_metric_schema(E.metrics(truth,control_final)),
                    "high_iou_unique_retention":high_iou}

        # Fixed 19 + (new candidate replaces historical Best) + C4, same weight 4.
        all_outputs = {}
        coverage = {}
        thresholds = (.75, .90, .95)
        refs = {"current21": current21, "leave_best_out20": leave_best_out20}
        for score_role, arm_banks in diagnostic_files.items():
            all_outputs[score_role] = {}
            coverage[score_role] = {}
            for arm_mode, candidate in arm_banks.items():
                candidate_nms = {s: nms(candidate[s], .7) for s in selected}
                final = {}
                for i, stem in enumerate(selected):
                    replacement_per = [*(b[stem] for b in base_banks), candidate_nms[stem], c4_nms[stem]]
                    final[stem] = credited_output(replacement_per, current21_weights, stem)
                final_metrics = Eval.validate_metric_schema(E.metrics(truth, final))
                all_outputs[score_role][arm_mode] = {
                    "slot_policy": "replace historical Best slot with this checkpoint/mode at weight 4; keep C4 at weight 4",
                    "is_production_approval": False if score_role == "Final100" else None,
                    "native_metrics": Eval.validate_metric_schema(E.metrics(truth, candidate)),
                    "fused_metrics": final_metrics,
                    "metrics_scope": "Full fixed H600 (600 images)" if len(selected)==600 else "Selected H600 subset; descriptive only",
                }
                mode_coverage = {}
                for reference_name, reference_pool in refs.items():
                    counters = {str(t): {"reference_coverage": 0, "raw_unique": 0,
                                        "after_candidate_nms": 0, "retained_after_wbf_credited_final100": 0}
                                for t in thresholds}
                    for stem in selected:
                        ref_q = E.quality(truth[stem], reference_pool[stem])
                        raw_q = E.quality(truth[stem], candidate[stem])
                        nms_q = E.quality(truth[stem], candidate_nms[stem])
                        final_q = E.quality(truth[stem], final[stem])
                        for threshold in thresholds:
                            row = counters[str(threshold)]
                            unique = (ref_q < threshold) & (raw_q >= threshold)
                            row["reference_coverage"] += int((ref_q >= threshold).sum())
                            row["raw_unique"] += int(unique.sum())
                            row["after_candidate_nms"] += int((unique & (nms_q >= threshold)).sum())
                            row["retained_after_wbf_credited_final100"] += int((unique & (final_q >= threshold)).sum())
                    mode_coverage[reference_name] = counters
                coverage[score_role][arm_mode] = mode_coverage

    if "torch" in sys.modules:
        raise RuntimeError("CPU scoring unexpectedly imported torch")

    output.mkdir(parents=True, exist_ok=False)
    source_paths = [
        Path(__file__).resolve(), Path("research/r47/diagnose.py"), Path("research/r45/evaluate.py"), Path("r38_r39_evaluate.py"),
        Path("r38_r39_credit.py"), Path("postproc_eval.py"), Path("r15_score.py"),
        Path("r9_cpu/d2_rt_duplicates_lib.py"), Path("r9_cpu/util.py"),
        Path("e05_competition_eval.py"), Path("research/r44_production/fusion.py"),
        Path("research/r44_production/recipes.json"), Path("runs/ops/r44-production/freeze.json"),
        Path("runs/ops/r44-production/adaptation/report.json"), Path("mmd_r38_r39_v16.json"),
        Path("research/round8/box_inputs.json"),
    ]
    source_sha = {str(p): P.sha(root / p) for p in source_paths}
    candidate_sha = {role: P.sha(diagnostics / f"{role}-candidates.json") for role in expected_checkpoints}
    selected_gt = sum(map(len, truth.values()))
    report = {
        "schema": "mmd-r47-score-v1",
        "role": role,
        "mode": mode,
        "protocol": "fixed-V30-no-Full-v1",
        "diagnostics": str(diagnostics),
        "root": str(root),
        "selected_files": selected_files,
        "selected_stems": selected,
        "selected_images": len(selected),
        "selected_gt_instances": selected_gt,
        "metrics_scope": "Full fixed H600" if len(selected)==600 else "Selected H600 subset; do not extrapolate to the full H600 or Test1000.",
        "candidate_source_sha256": candidate_sha,
        "diagnostics_sha256": {
            "inputs.json": P.sha(inputs_path),
            complete_path.name: P.sha(complete_path),
        },
        "historical_cpu_actual_parity": parity,
        "reused_historical_controls": reused_historical_controls,
        "v30_pool": {
            "old_streams": [{"name": r["name"], "weight": r["weight"], "path": r["path"], "sha256": r["sha256"], "nms": r.get("nms")}
                            for r in records],
            "old_stream_count": len(records),
            "old_weight_sum": sum(base_weights),
            "current21": "19 old streams + historical Best NMS .70 at weight 4 + C4 NMS .70 at weight 4",
            "leave_best_out20": "19 old streams + C4 NMS .70 at weight 4",
            "replacement": "19 old streams + current Best79 or exploratory Final100 candidate NMS .70 at weight 4 + C4 NMS .70 at weight 4; WBF .75",
            "current21_total_weight": sum(current21_weights),
            "leave_best_out20_total_weight": sum(leave20_weights),
            "head": "Frozen scene-fold RealCredit 32-feature OOF head chosen by image stem; r6/r7 witnesses remain the original base streams.",
            "asset_records": asset_receipts,
            "recipe_sha256": P.sha(Eval.RECIPE),
            "freeze_sha256": P.sha(root / "runs/ops/r44-production/freeze.json"),
            "adaptation_report_sha256": P.sha(root / "runs/ops/r44-production/adaptation/report.json"),
            "oof_head_sha256": {str(fold): P.sha(Eval.checked(root, record)) for fold, record in by_fold.items()},
            "unique_unit": "GT-wise same-class maximum IoU coverage; not AP, one-to-one recall, or causal gain.",
            "thresholds": list(thresholds),
        },
        "baseline_subset_metrics": {
            name: Eval.validate_metric_schema(E.metrics(truth, rows))
            for name, rows in baseline_rows.items()
        },
        "replacement_subset_metrics": all_outputs,
        "replacement_metrics": all_outputs,
        "gt_unique_coverage_and_final100_retention": coverage,
        "source_sha256": source_sha,
        "versions": {name: version(name) for name in ("numpy", "scikit-learn", "joblib", "ensemble-boxes", "scipy")},
        "score_cpu_only": True,
        "torch_imported": "torch" in sys.modules,
        "workers": 0,
        "numeric_threads": 1,
        "head_fits": 0,
        "test_reads": 0,
        "seconds": time.monotonic() - started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "exit_code": 0,
    }
    if actual_report:
        actual_values=actual_report["replacement_metrics"][role]["actual"]
        current_values=all_outputs[role][mode]
        current_values["native_metric_delta_vs_actual"]=metric_delta(current_values["native_metrics"],actual_values["native_metrics"])
        current_values["fused_metric_delta_vs_actual"]=metric_delta(current_values["fused_metrics"],actual_values["fused_metrics"])
        report["actual_score_source"]={"path":str(actual_path),"sha256":P.sha(actual_path)}
    P.write(output / "score_subset.json", report)
    print(output / "score_subset.json", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Repository root on the Linux scoring host")
    parser.add_argument("--diagnostics", type=Path, required=True, help="One completed R47 arm output directory")
    parser.add_argument("--output", type=Path, required=True, help="New, empty result destination")
    parser.add_argument("--role", choices=("Final100", "Best79"), required=True)
    parser.add_argument("--mode", choices=("actual", "off8", "off16", "off32", "biasfix"), required=True)
    parser.add_argument("--actual-score", type=Path, help="Completed same-role actual score used for paired metric deltas")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
