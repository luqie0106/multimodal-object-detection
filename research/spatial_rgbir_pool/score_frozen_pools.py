#!/usr/bin/env python3
"""Score cached R47 Final100 arms inside frozen R44 H600 no-Full pools.

The four V35--V38 recipes are replayed from their frozen sources and OOF
heads.  The script changes only the declared donor slot: V36/V37 replace
Final2; V35/V38 use the R47 Final100 candidate as an explicitly labelled
Best-slot donor because those recipes have no Final member.  No head or
weight fitting is performed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main(args: argparse.Namespace) -> None:
    started = time.monotonic()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[key] = "1"

    import joblib
    import numpy as np
    from threadpoolctl import threadpool_limits

    import r15_score as P
    import r38_r39_evaluate as E
    from e05_competition_eval import Box, CLASSES, valid_box
    from postproc_eval import fuse
    from r38_r39_credit import credited
    from r9_cpu.d2_rt_duplicates_lib import nms
    from r9_cpu.util import same_class_iou
    from research.r44_production import common as R44
    from research.r44_production.fusion import make_pool, rerank_pool
    from research.r45 import evaluate as Eval
    from research.r47.score_subset import parse_rows

    root = args.root.resolve(strict=True)
    os.chdir(root)
    if root != ROOT.resolve():
        raise ValueError("--root must be this repository's scoring root")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)

    # The ordinary R44 common gate assumes the historical Windows path layout;
    # the R45 evaluator's portable gate verifies the same immutable seals on TX.
    recipe, freeze = Eval.frozen_assets(root)
    adaptation = R44.read(R44.OPS / "adaptation/report.json")
    spec = P.read(root / "mmd_r38_r39_v16.json")
    all_stems = [p.stem for p in Eval.validation_images(
        Eval.checked(root, spec["manifest"]), root)]
    if len(all_stems) != 600 or len(set(all_stems)) != 600:
        raise ValueError("Expected the pinned 600-image H600 manifest")
    folds = P.read(Eval.checked(root, spec["folds"]))["folds"]
    fold_by_stem = {r["stem"]: i for i, fold in enumerate(folds) for r in fold}
    if len(fold_by_stem) != 600 or set(fold_by_stem) != set(all_stems):
        raise ValueError("Frozen OOF folds do not cover H600 exactly once")
    truth, _dims = E.truth_inputs(root, spec, all_stems)

    # Load the same 19 immutable no-Full streams and original Best/C4 banks
    # used by the frozen R44 context preparation.
    base_records, extras = Eval.source_records(root, spec)
    if len(base_records) != 19 or set(extras) != {"Best", "C4"}:
        raise ValueError("Frozen H600 no-Full parent contract changed")
    with threadpool_limits(limits=1):
        base_banks = [Eval.load_bank(root, rec, all_stems) for rec in base_records]
        best_bank = Eval.load_bank(root, extras["Best"], all_stems)
        c4_bank = Eval.load_bank(root, extras["C4"], all_stems)
        desc = P.read(root / "research/round8/box_inputs.json")
        final_record = next(r for r in desc["banks"] if r["name"] == "Final")
        c3_record = {
            "name": "C3",
            "path": "runs/ops/r38-c3/endpoint/candidates.json.gz",
            "sha256": "168e1c920eed4ef801ebb4ce8435debaf43f839ab4abf1fce173bd291466d9cc",
        }
        c3_bank = Eval.load_bank(root, c3_record, all_stems)

    weights = [float(r["weight"]) for r in base_records]
    if abs(sum(weights) - 20.5) > 1e-8:
        raise ValueError(f"Expected no-Full baseline source weight 20.5, got {sum(weights)}")
    base_names = [r["name"] for r in base_records]
    r6_index, r7_index = (base_names.index(name) for name in spec["witnesses"])

    expected_candidate_sha = ""
    expected_checkpoint_sha = "e888d72ed1cb1cf7751d115a7648e0059b95c6fca63f933c7f52c10a8b0d45ed"
    arm_receipts = {}
    for arm in ("actual", "off8", "off16", "off32", "biasfix"):
        folder = root / f"runs/ops/r47-prep-04/h600-final-{arm}/results"
        candidate_path = folder / "Final100-candidates.json"
        complete_path = folder / "Final100-complete.json"
        complete = P.read(complete_path)
        if (complete.get("role") != "Final100" or complete.get("exit_code") != 0
                or complete.get("checkpoint_sha256") != expected_checkpoint_sha
                or arm not in complete.get("modes", [])):
            raise ValueError(f"R47 checkpoint/mode completion differs for {arm}")
        current_sha = sha(candidate_path)
        scored = P.read(root / f"runs/ops/r47-prep-04/h600-final-{arm}-score/results/score_subset.json")
        scored_sha = scored["candidate_source_sha256"]["Final100"]
        if scored_sha != current_sha:
            raise ValueError(f"R47 candidate SHA differs from its successful H600 score for {arm}")
        if arm == "actual":
            expected_candidate_sha = current_sha
        arm_receipts[arm] = {"candidate": str(candidate_path.relative_to(root)),
                             "candidate_sha256": current_sha,
                             "complete_sha256": sha(complete_path),
                             "checkpoint_sha256": complete["checkpoint_sha256"]}

    heads_by_context: dict[str, dict[int, object]] = {}
    head_records: dict[str, dict[str, str]] = {}
    for context in ("V30", "V32"):
        records = {r["held_fold"]: r for r in adaptation["oof_models"]
                   if r.get("context") == context}
        if sorted(records) != list(range(5)):
            raise ValueError(f"Missing five frozen {context} OOF heads")
        heads_by_context[context] = {}
        head_records[context] = {}
        for fold, rec in records.items():
            path = Eval.checked(root, rec)
            head = joblib.load(path)
            if getattr(head, "n_features_in_", None) != 35:
                raise ValueError(f"{context} fold {fold} head is not 35-D")
            heads_by_context[context][fold] = head
            head_records[context][str(fold)] = rec["sha256"]
    heads32 = []
    for rec in spec["heads"]:
        path = Eval.checked(root, rec)
        head = joblib.load(path)
        if getattr(head, "n_features_in_", None) != 32:
            raise ValueError("Frozen RealCredit OOF head is not 32-D")
        heads32.append(head)
    if len(heads32) != 5:
        raise ValueError("Expected five frozen original 32-D OOF heads")

    version_names = tuple(args.versions.split(","))
    if not version_names or any(v not in ("V35", "V36", "V37", "V38") for v in version_names):
        raise ValueError("--versions accepts V35,V36,V37,V38")
    results: dict[str, dict[str, object]] = {}

    def one_image(version: str, donor_bank: dict[str, list[Box]], stem: str) -> list[Box]:
        case = R44.cases(recipe)[version]
        context = case["base_version"]
        method = case["method"]
        mutated_slot = "Final" if version in ("V36", "V37") else "Best"
        per = [bank[stem] for bank in base_banks]
        all_weights = list(weights)
        source_banks = {"Best": best_bank, "C4": c4_bank, "C3": c3_bank}
        source_banks[mutated_slot] = donor_bank
        additions = case["additions"]
        for name, weight in additions.items():
            bank = source_banks[name]
            threshold = case["c4_nms"] if name == "C4" else .7
            per.append(nms(bank[stem], threshold))
            all_weights.append(float(weight))
        expected_weight = float(case["proxy_total_weight"])
        if len(per) != case["streams"] - 1 or abs(sum(all_weights) - expected_weight) > 1e-8:
            raise ValueError(f"Frozen {version} no-Full stream/weight contract changed")

        fused = fuse(per, .75, all_weights)
        native_best = source_banks["Best"][stem]
        pool, kinds = make_pool(fused, nms(c4_bank[stem], .9),
                                nms(native_best, .7), sum(all_weights),
                                float(case["best_weight"]))
        r6, r7 = per[r6_index], per[r7_index]
        head = (heads32[fold_by_stem[stem]] if method == "TransferExpanded"
                else heads_by_context[context][fold_by_stem[stem]])
        output_rows = rerank_pool(pool, r6, r7, kinds, head, method)
        if len(output_rows) > 100:
            raise AssertionError("Frozen R44 output exceeds top100")
        if any(not valid_box(b) for b in output_rows):
            raise ValueError(f"Invalid final prediction in {version}/{arm}/{stem}")
        return output_rows

    source_identity = {
        "old_streams": [{"name": r["name"], "path": r["path"],
                         "sha256": r["sha256"], "weight": r["weight"]}
                        for r in base_records],
        "Best": {"path": extras["Best"]["path"], "sha256": extras["Best"]["sha256"]},
        "C4": {"path": extras["C4"]["path"], "sha256": extras["C4"]["sha256"]},
        "Final": {"path": final_record["path"], "sha256": final_record["sha256"]},
        "C3": c3_record,
    }
    version_cases = R44.cases(recipe)
    for version in version_names:
        results[version] = {}

    def persist_progress(version: str, arm: str) -> None:
        out_dir = output / version
        results[version][arm]["seconds_at_score"] = time.monotonic() - started
        P.write(out_dir / f"{arm}-score.json", results[version][arm])
        P.write(output / "progress.json", {
            "schema": "mmd-r47-r44-frozen-pool-progress-v1",
            "status": "running",
            "versions": results,
            "completed_arms": {v: list(rows) for v, rows in results.items()},
            "runtime": {"seconds": time.monotonic() - started,
                        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
        })

    def recall(bank: dict[str, list[Box]]) -> dict[str, object]:
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import maximum_bipartite_matching
        summary = {str(t): {"matched_gt": 0, "gt": 0,
                            "per_class": {c: {"matched_gt": 0, "gt": 0}
                                          for c in CLASSES}}
                   for t in (.5, .75, .9)}
        for stem, gt in truth.items():
            pred = bank[stem]
            mat = same_class_iou(gt, pred).T
            for threshold in (.5, .75, .9):
                rec = summary[str(threshold)]
                for cls_id, cls_name in enumerate(CLASSES):
                    gi = [i for i, b in enumerate(gt) if b.category == cls_id]
                    pi = [i for i, b in enumerate(pred) if b.category == cls_id]
                    if not gi:
                        continue
                    binary = mat[np.ix_(gi, pi)] >= threshold
                    matched = (int(np.count_nonzero(maximum_bipartite_matching(
                        csr_matrix(binary.astype(np.int8)), perm_type="column") >= 0))
                               if binary.size else 0)
                    rec["matched_gt"] += matched
                    rec["gt"] += len(gi)
                    rec["per_class"][cls_name]["matched_gt"] += matched
                    rec["per_class"][cls_name]["gt"] += len(gi)
        for rec in summary.values():
            rec["recall"] = rec["matched_gt"] / rec["gt"] if rec["gt"] else None
            for values in rec["per_class"].values():
                values["recall"] = values["matched_gt"] / values["gt"] if values["gt"] else None
        return {"definition": "top100 maximum-cardinality one-to-one same-class coverage; diagnostic, not official confidence-ordered contest recall",
                "thresholds": summary}

    # Stream one candidate arm at a time.  The H600 source banks dominate RSS;
    # retaining five additional 300-row caches would only increase memory use.
    for arm in ("actual", "off8", "off16", "off32", "biasfix"):
        candidate_path = root / arm_receipts[arm]["candidate"]
        raw = P.read(candidate_path)
        if arm not in raw or set(raw[arm]) != set(all_stems):
            raise ValueError(f"R47 candidate coverage differs for {arm}")
        donor_bank = {s: parse_rows(raw[arm][s], f"{arm}:{s}") for s in all_stems}
        del raw
        for version in version_names:
            case = version_cases[version]
            bank = {stem: one_image(version, donor_bank, stem) for stem in all_stems}
            with threadpool_limits(limits=1):
                metrics = Eval.validate_metric_schema(E.metrics(truth, bank))
            out_dir = output / version
            out_dir.mkdir(exist_ok=True)
            prediction_path = out_dir / f"{arm}-predictions.json.gz"
            E.save_bank(prediction_path, bank)
            slot = "Final" if version in ("V36", "V37") else "Best"
            results[version][arm] = {
                "slot_policy": ("replace frozen Final2 with R47 Final100 donor"
                                if slot == "Final" else
                                "replace frozen Best slot with R47 Final100 donor; exploratory donor comparison"),
                "donor_slot": slot,
                "method": case["method"],
                "context": case["base_version"],
                "proxy_total_weight": case["proxy_total_weight"],
                "mutated_source_weight": case["additions"][slot],
                "metrics": metrics,
                "predictions_path": str(prediction_path.relative_to(root)),
                "predictions_sha256": sha(prediction_path),
                "output_rows": sum(len(rows) for rows in bank.values()),
                "one_to_one_recall": recall(bank),
                "exit_code": 0,
            }
            print(f"{version}/{arm} scored: mAP={100*metrics['mAP50-95']:.5f}%",
                  flush=True)

            if arm == "actual":
                persist_progress(version, arm)
                del bank
                continue

            actual = results[version]["actual"]["metrics"]
            results[version][arm]["delta_vs_actual_pp"] = {
                key: 100 * (metrics[key] - actual[key])
                for key in ("mAP50-95", "AP50", "AP75", "AP90", "AP95")
            }
            results[version][arm]["per_class_delta_pp"] = {
                cls: {thr: 100 * (metrics["per_class"][cls]["by_iou"][thr]
                                  - actual["per_class"][cls]["by_iou"][thr])
                      for thr in ("0.50", "0.75", "0.90")}
                for cls in CLASSES
            }

            # Per-image paired comparison of the final top100 GT coverage.
            actual_path = out_dir / "actual-predictions.json.gz"
            actual_bank = E.unpack(P.read(actual_path))
            arm_counts = {str(t): {"new_top100_hits": 0, "lost_top100_hits": 0,
                                    "actual_covered": 0, "arm_covered": 0}
                          for t in (.75, .9, .95)}
            arm_class_counts = {name: {str(t): {"new": 0, "lost": 0,
                                                "gt": 0, "actual": 0, "arm": 0}
                                       for t in (.75, .9, .95)} for name in CLASSES}
            for stem, gt in truth.items():
                a_iou = same_class_iou(gt, actual_bank[stem]).T
                b_iou = same_class_iou(gt, bank[stem]).T
                for threshold in (.75, .9, .95):
                    a_cover, b_cover = a_iou >= threshold, b_iou >= threshold
                    a_hit = a_cover.any(axis=1)
                    b_hit = b_cover.any(axis=1)
                    key = str(threshold)
                    arm_counts[key]["new_top100_hits"] += int((~a_hit & b_hit).sum())
                    arm_counts[key]["lost_top100_hits"] += int((a_hit & ~b_hit).sum())
                    arm_counts[key]["actual_covered"] += int(a_hit.sum())
                    arm_counts[key]["arm_covered"] += int(b_hit.sum())
                    for cls_id, cls_name in enumerate(CLASSES):
                        idx = [i for i, box in enumerate(gt) if box.category == cls_id]
                        ah = a_hit[idx]
                        bh = b_hit[idx]
                        row = arm_class_counts[cls_name][key]
                        row["new"] += int((~ah & bh).sum())
                        row["lost"] += int((ah & ~bh).sum())
                        row["gt"] += len(idx)
                        row["actual"] += int(ah.sum())
                        row["arm"] += int(bh.sum())
            results[version][arm]["top100_gt_coverage_change"] = {
                "definition": "same-class maximum-IoU coverage; not one-to-one recall",
                "overall": arm_counts,
                "per_class": arm_class_counts,
            }
            persist_progress(version, arm)
            del actual_bank, bank
        del donor_bank

    report = {
        "schema": "mmd-r47-r44-frozen-pool-score-v1",
        "experiment_id": "spatial-rgbir-strongpool-20261207",
        "root": str(root),
        "git_commit": __import__("subprocess").check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "r47_checkpoint_sha256": expected_checkpoint_sha,
        "r47_candidate_sha256": {arm: record["candidate_sha256"]
                                 for arm, record in arm_receipts.items()},
        "candidate_arms": arm_receipts,
        "versions": results,
        "scope": "600 fixed H600 images; frozen R44 no-Full proxy; no Test1000 reads; diagnostic intervention only",
        "protocol": {
            "recipes_sha256": sha(root / "research/r44_production/recipes.json"),
            "freeze_sha256": sha(root / "runs/ops/r44-production/freeze.json"),
            "adaptation_sha256": sha(root / "runs/ops/r44-production/adaptation/report.json"),
            "baseline_spec_sha256": sha(root / "mmd_r38_r39_v16.json"),
            "source_banks": source_identity,
            "heads": {"original_32d": [r["sha256"] for r in spec["heads"]],
                      "V30_35d": head_records["V30"], "V32_35d": head_records["V32"]},
            "fold_manifest": spec["folds"],
            "fold_sha256": sha(Eval.checked(root, spec["folds"])),
            "candidate_slot_policy": "V36/V37 replace Final2 exactly; V35/V38 use Final100 as a Best-slot donor (exploratory only)",
            "wbf_iou": 0.75,
            "source_nms_iou": 0.70,
            "pool_contract": recipe["pool_contract"],
            "test_reads": 0,
            "head_fits": 0,
            "weight_search": 0,
            "numeric_threads": 1,
        },
        "runtime": {"seconds": time.monotonic() - started,
                    "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
                    "exit_code": 0},
    }
    P.write(output / "score.json", report)
    P.write(output / "complete.json", {"exit_code": 0, "score_sha256": sha(output / "score.json"),
                                       "seconds": report["runtime"]["seconds"],
                                       "peak_rss_kib": report["runtime"]["peak_rss_kib"]})
    print(output / "score.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--versions", default="V36,V37,V35,V38")
    main(parser.parse_args())
