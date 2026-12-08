#!/usr/bin/env python3
"""Bind the saved TX R47 strong-pool scores to frozen R44 proxy baselines."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
METRICS = ("mAP50-95", "AP50", "AP75", "AP90", "AP95")
CLASSES = ("person", "boat", "animal", "seat", "sign", "bicycle", "car",
           "ball", "light", "garbage can", "uav", "tricycle")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pct_metrics(metrics: dict) -> dict:
    return {key: 100 * float(metrics[key]) for key in METRICS}


def main(args: argparse.Namespace) -> None:
    score_path = args.run / "score/score.json"
    report = json.loads(score_path.read_text())
    r44_path = ROOT / "docs/evidence/r44_production/adaptation.json"
    r44 = json.loads(r44_path.read_text())
    recipe = json.loads((ROOT / "research/r44_production/recipes.json").read_text())
    r47_review_path = ROOT / "docs/evidence/spatial_rgbir_20261207/r47-reviewed-results.json"
    r47_review = json.loads(r47_review_path.read_text())
    r47_complete = r47_review["r47_complete"]
    r47_parity_source = (ROOT / "runs/ops/spatial-rgbir-20261207/evidence/runs/ops/"
                         "r47-prep-04/h600-final-actual-score/results/score_subset.json")
    r47_dir = r47_parity_source.parents[2]
    r47_parity_report = json.loads(r47_parity_source.read_text())
    for arm in ("actual", "off8", "off16", "off32", "biasfix"):
        expected_sha = r47_review["r47_scores"][arm]["original_score_sha256"]
        if expected_sha != sha(r47_dir / f"h600-final-{arm}-score/results/score_subset.json"):
            raise ValueError(f"R47 reviewed score SHA mismatch for {arm}")
    r47_parity = r47_parity_report["historical_cpu_actual_parity"]["Final100"]["same_image_actual"]
    r47_parity_receipt = {
        "schema": "mmd-r47-h600-cpu-actual-parity-v1",
        "source_score_sha256": sha(r47_parity_source),
        "same_image_actual": r47_parity,
        "interpretation": "Cross-backend candidate similarity only; not a full same-backend H600 re-export replay.",
    }
    (ROOT / "docs/evidence/spatial_rgbir_20261207/r47-actual-parity.json").write_text(
        json.dumps(r47_parity_receipt, indent=2, ensure_ascii=False) + "\n")
    r47_arms = {}
    r47_actual = None
    for arm in ("actual", "off8", "off16", "off32", "biasfix"):
        report_r47 = r47_review["r47_scores"][arm]
        item = report_r47["replacement_metrics"]["Final100"][arm]
        native = item["native_metrics"]
        fused = item["fused_metrics"]
        if arm == "actual":
            r47_actual = fused
        coverage = report_r47["gt_unique_coverage_and_final100_retention"]["Final100"][arm]
        row = {
            "score_sha256": report_r47.get("original_score_sha256"),
            "score_path_remote": report_r47.get("original_score_path"),
            "native_metrics_percent": pct_metrics(native),
            "v30_fixed_pool_metrics_percent": pct_metrics(fused),
            "native_per_class_metrics_percent": {
                cls: {"AP50-95": 100 * native["per_class"][cls]["AP50-95"],
                      "AP50": 100 * native["per_class"][cls]["AP50"],
                      "AP75": 100 * native["per_class"][cls]["AP75"],
                      "AP90": 100 * native["per_class"][cls]["by_iou"]["0.90"],
                      "AP95": 100 * native["per_class"][cls]["by_iou"]["0.95"]}
                for cls in CLASSES
            },
            "v30_pool_per_class_metrics_percent": {
                cls: {"AP50-95": 100 * fused["per_class"][cls]["AP50-95"],
                      "AP50": 100 * fused["per_class"][cls]["AP50"],
                      "AP75": 100 * fused["per_class"][cls]["AP75"],
                      "AP90": 100 * fused["per_class"][cls]["by_iou"]["0.90"],
                      "AP95": 100 * fused["per_class"][cls]["by_iou"]["0.95"]}
                for cls in CLASSES
            },
            "leave_best_out20_gt_unique_coverage_retention": {
                threshold: coverage["leave_best_out20"][threshold]
                for threshold in ("0.75", "0.9", "0.95")
            },
            "seconds": report_r47["seconds"],
            "peak_rss_kib": report_r47["peak_rss_kib"],
        }
        if arm != "actual":
            row["v30_pool_delta_vs_actual_pp"] = {
                key: 100 * (fused[key] - r47_actual[key]) for key in METRICS
            }
        r47_arms[arm] = row

    variants = {}
    for version, arms in report["versions"].items():
        recipe_row = recipe["versions"][version]
        context = recipe_row["base_version"]
        method = recipe_row["method"]
        baseline_kind = "transfer_metrics" if method == "TransferExpanded" else "oof_metrics"
        original = r44["results"][context][baseline_kind]
        version_row = {
            "base_context": context,
            "method": method,
            "donor_slot": "Final" if version in ("V36", "V37") else "Best",
            "slot_policy": arms["actual"]["slot_policy"],
            "original_frozen_proxy": {
                "source": "docs/evidence/r44_production/adaptation.json",
                "context": context,
                "metric_kind": baseline_kind,
                "metrics_percent": pct_metrics(original),
                "per_class_metrics_percent": {
                    cls: {"AP50-95": 100 * original["per_class"][cls]["AP50-95"],
                          "AP50": 100 * original["per_class"][cls]["AP50"],
                          "AP75": 100 * original["per_class"][cls]["AP75"],
                          "AP90": 100 * original["per_class"][cls]["by_iou"]["0.90"],
                          "AP95": 100 * original["per_class"][cls]["by_iou"]["0.95"]}
                    for cls in CLASSES
                },
            },
            "arms": {},
        }
        donor_actual = arms["actual"]["metrics"]
        for arm, result in arms.items():
            metrics = result["metrics"]
            delta_actual = {
                key: 100 * (metrics[key] - donor_actual[key]) for key in METRICS
            }
            delta_original = {
                key: 100 * (metrics[key] - original[key]) for key in METRICS
            }
            per_class = {}
            for cls in CLASSES:
                values = metrics["per_class"][cls]
                actual_values = donor_actual["per_class"][cls]
                original_values = original["per_class"][cls]
                per_class[cls] = {
                    "metrics_percent": {
                        "AP50-95": 100 * values["AP50-95"],
                        "AP50": 100 * values["AP50"],
                        "AP75": 100 * values["AP75"],
                        "AP90": 100 * values["by_iou"]["0.90"],
                        "AP95": 100 * values["by_iou"]["0.95"],
                    },
                    "delta_vs_same_cpu_actual_donor_pp": {
                        "AP50-95": 100 * (values["AP50-95"] - actual_values["AP50-95"]),
                        "AP50": 100 * (values["AP50"] - actual_values["AP50"]),
                        "AP75": 100 * (values["AP75"] - actual_values["AP75"]),
                        "AP90": 100 * (values["by_iou"]["0.90"] - actual_values["by_iou"]["0.90"]),
                        "AP95": 100 * (values["by_iou"]["0.95"] - actual_values["by_iou"]["0.95"]),
                    },
                    "delta_vs_original_frozen_proxy_pp": {
                        "AP50-95": 100 * (values["AP50-95"] - original_values["AP50-95"]),
                        "AP50": 100 * (values["AP50"] - original_values["AP50"]),
                        "AP75": 100 * (values["AP75"] - original_values["AP75"]),
                        "AP90": 100 * (values["by_iou"]["0.90"] - original_values["by_iou"]["0.90"]),
                        "AP95": 100 * (values["by_iou"]["0.95"] - original_values["by_iou"]["0.95"]),
                    },
                }
            version_row["arms"][arm] = {
                "metrics_percent": pct_metrics(metrics),
                "delta_vs_same_cpu_actual_donor_pp": delta_actual,
                "delta_vs_original_frozen_proxy_pp": delta_original,
                "per_class": per_class,
                "one_to_one_recall": result["one_to_one_recall"],
                "top100_gt_coverage_change": result.get("top100_gt_coverage_change"),
                "predictions_path_tx": result["predictions_path"],
                "predictions_sha256": result["predictions_sha256"],
            }
        version_row["interpretation_boundary"] = (
            "V36/V37 replace the frozen Final2 slot; original-proxy delta also includes CPU-vs-historical-cache donor differences. "
            "V35/V38 place the R47 Final100 donor in the Best slot because no Best79 H600 intervention cache exists; "
            "their original-proxy delta is donor-confounded and is not a production net-gain estimate."
            if version in ("V35", "V38") else
            "V36/V37 replace the frozen Final2 slot. The donor-vs-original proxy difference includes CPU-vs-historical-cache numerical differences; intervention deltas against same-CPU actual are paired."
        )
        variants[version] = version_row

    remote_hashes = {}
    for name in ("score_frozen_pools.py", "supervise_tx.py"):
        path = ROOT / "research/spatial_rgbir_pool" / name
        remote_hashes[name] = sha(path)
    complete_path = args.run / "score/complete.json"
    exit_code = int((args.run / "exit_code.txt").read_text().strip())
    launch = json.loads((args.run / "launch.json").read_text())
    supervisor_exit = json.loads((args.run / "supervisor-exit.json").read_text())
    started = datetime.fromisoformat(launch["started_utc"])
    finished = started + timedelta(seconds=float(supervisor_exit["elapsed_seconds"]))
    output = {
        "schema": "mmd-r47-strong-pool-summary-v1",
        "experiment_id": "spatial-rgbir-strongpool-20261207",
        "git_commit_tx": report["git_commit"],
        "scope": report["scope"],
        "score_source_sha256": sha(score_path),
        "r44_adaptation_sha256": sha(r44_path),
        "r47_reviewed_results_sha256": sha(r47_review_path),
        "r47_actual_parity_sha256": sha(ROOT / "docs/evidence/spatial_rgbir_20261207/r47-actual-parity.json"),
        "r44_recipe_sha256": sha(ROOT / "research/r44_production/recipes.json"),
        "tx_source_sha256": remote_hashes,
        "candidate_sha256": report["r47_candidate_sha256"],
        "r47_checkpoint_sha256": report["r47_checkpoint_sha256"],
        "exit_code": exit_code,
        "started_utc": started.isoformat(),
        "finished_utc_estimated_from_monotonic_elapsed": finished.isoformat(),
        "complete_receipt": json.loads(complete_path.read_text()),
        "metadata": report["protocol"],
        "runtime": report["runtime"],
        "r47_full_h600": {
            "complete_exit_code": r47_complete["exit_code"],
            "total_seconds": r47_complete["seconds"],
            "stage_receipts": r47_complete["results"],
            "arms": r47_arms,
            "cpu_actual_vs_historical_backend_parity": r47_parity_receipt,
            "parity_boundary": "179,956 rows in each bank; 179,453 same-class matches and 503 unmatched. Median matched IoU 0.999920; this is approximate CPU/GPU candidate similarity, not a full same-backend 600-image re-export replay.",
        },
        "versions": variants,
        "unrun": {
            "exact_fixed8_replay_of_pool_construction_against_R44_saved_proxy_predictions": True,
            "paired_bootstrap_confidence_intervals": True,
            "V35_V38_original_Best79_H600_intervention": True,
        },
        "evidence_limit": "The full V36/V37 and donor-slot V35/V38 H600 arms were scored on fixed CPU caches. No exact prediction replay against the original R44 proxy output, bootstrap CI, or true Best79 H600 intervention was executed. R45 throughput monitoring is observational and does not establish zero causal impact.",
    }
    out = args.run / "analysis.json"
    out.write_text(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False) + "\n")

    lines = [
        "# R47 RGBIR干预进入V35–V38冻结no-Full代理评分",
        "",
        "本报告复用R47 Final100在天选CPU上缓存的H600 actual/off8/off16/off32/biasfix候选；不重跑模型、不拟合头、不搜权重。R44现有19路基础候选、C3/Best/C4、冻结32/35维逐折OOF头与源权重被固定。每个版本对五臂逐一评分，Top100仍按冻结R44池契约生成。完整逐类AP、逐阈值AP、Recall诊断、Top100 GT高IoU新命中/损失及逐图候选预测SHA见机器报告和评分JSON。",
        "",
        "## 结果",
        "",
        "AP数值均为百分比，delta为百分点。‘原冻结proxy delta’对照R44 adaptation中对应亲本的scene-fold OOF输出；它包括R47 donor与历史GPU缓存来源之间的数值差异。V35/V38把Final100 donor放进Best槽，不能解读为其正式Best生产候选收益。",
        "",
        "| 版本/槽 | arm | mAP50–95 | AP50 | AP75 | AP90 | AP95 | Δ同CPU actual | Δ原冻结proxy | Top100 IoU.90 新/失 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for version, row in variants.items():
        for arm, result in row["arms"].items():
            m = result["metrics_percent"]
            da = result["delta_vs_same_cpu_actual_donor_pp"]["mAP50-95"]
            do = result["delta_vs_original_frozen_proxy_pp"]["mAP50-95"]
            coverage = result["top100_gt_coverage_change"]
            hi = coverage["overall"]["0.9"] if coverage else None
            new_lost = f"{hi['new_top100_hits']}/{hi['lost_top100_hits']}" if hi else "—"
            slot = "Final2" if version in ("V36", "V37") else "Best donor"
            lines.append(f"| {version} {slot} | {arm} | {m['mAP50-95']:.4f} | {m['AP50']:.4f} | {m['AP75']:.4f} | {m['AP90']:.4f} | {m['AP95']:.4f} | {da:+.4f} | {do:+.4f} | {new_lost} |")
    lines += [
        "",
        "## R47 Final100 H600结果",
        "",
        "R47原实验将Final100候选替换进旧V30 no-Full池的Best4槽，C4保持4；这不是下方V35–V38配方。AP为百分比，delta为百分点。IoU唯一覆盖按GT最大同类IoU统计，不代表预测身份或一对一Recall。",
        "",
        "| R47 arm | 单模型 mAP50–95 | V30池 mAP50–95 | 池 AP50 / AP75 / AP90 / AP95 | Δ池 mAP vs actual | LOO IoU.90 raw→NMS→final100 | LOO IoU.95 raw→NMS→final100 |",
        "|---|---:|---:|---|---:|---:|---:|",
    ]
    for arm in ("actual", "off8", "off16", "off32", "biasfix"):
        row = r47_arms[arm]
        native = row["native_metrics_percent"]
        pool = row["v30_fixed_pool_metrics_percent"]
        delta = row.get("v30_pool_delta_vs_actual_pp", {}).get("mAP50-95", 0.0)
        hi90 = row["leave_best_out20_gt_unique_coverage_retention"]["0.9"]
        hi95 = row["leave_best_out20_gt_unique_coverage_retention"]["0.95"]
        ap = f"{pool['AP50']:.4f} / {pool['AP75']:.4f} / {pool['AP90']:.4f} / {pool['AP95']:.4f}"
        h90 = f"{hi90['raw_unique']}→{hi90['after_candidate_nms']}→{hi90['retained_after_wbf_credited_final100']}"
        h95 = f"{hi95['raw_unique']}→{hi95['after_candidate_nms']}→{hi95['retained_after_wbf_credited_final100']}"
        lines.append(f"| {arm} | {native['mAP50-95']:.4f} | {pool['mAP50-95']:.4f} | {ap} | {delta:+.4f}pp | {h90} | {h95} |")
    lines += [
        "",
        "R47各arm 12类AP和单模型完整AP见机器结果。旧V30池mAP变动落在−0.0786至+0.1024pp；新增IoU.90候选经NMS后多未进入Top100融合覆盖。完整数据和score SHA见[已提交R47 reviewed-results](evidence/spatial_rgbir_20261207/r47-reviewed-results.json)。",
        "",
        "R47 actual与历史候选的600图匹配回执见 [parity JSON](evidence/spatial_rgbir_20261207/r47-actual-parity.json)：双方各179,956行，其中179,453同类匹配，503行未匹配；已匹配中位IoU为0.999920。首个固定样本原生输出与插桩actual maxdiff=0；跨后端候选近似相似不等于完整H600同后端重导出逐框复现。",
        "",
        "本轮固定修复和单尺度关闭配方在V36/V37强池未显示稳定改善；这不否定其他IR侧路修复或训练路线。V35/V38 Final100 donor放入Best槽，只作候选敏感性诊断。",
        "",
        "## 复现边界与资源",
        "",
        f"天选Linux任务unit为`mmd-spatial-r47-pool-20261207-attempt02.service`，开始UTC {started.isoformat()}、结束UTC约{finished.isoformat()}、exit={exit_code}，评分用时{report['runtime']['seconds']:.1f}s，峰值RSS {report['runtime']['peak_rss_kib']/1024:.1f}MiB，数值线程1、CPU亲和6、nice19。数据、完整预测与日志保存在TX路径`runs/ops/spatial-r47-pool-20261207/attempt-02/`；Mac保留小型日志、回执、摘要JSON和完整AP结果。",
        "",
        "本轮未做R44固定8图预测逐框重放检查，因此pool construction的独立exact replay为NOT RUN。",
        "",
        "R45保持active train；守护采样到的5-step更新中位约30.12–30.14秒，启动基线中位30.07秒，观察到的单步间隔最高30.28秒，MemAvailable最低约8.25GiB，评分峰值RSS为1,380,868KiB（1348.5MiB）。守护未暂停任务；这些观测不证明吞吐没有因果影响。",
        "",
        "未计算bootstrap置信区间，未执行Best79完整H600干预臂。V35/V38不存在同源Best79完整H600干预，所以Final100 donor结果只作槽位敏感性诊断。",
        "",
        "## 机器证据",
        "",
        "- [20臂评分JSON](evidence/spatial_rgbir_20261207/r47-strongpool-20arms.json)和[基准对照/分析JSON](evidence/spatial_rgbir_20261207/r47-strongpool-analysis.json)保留完整overall/per-class AP、AP50/75/90/95、同CPU配对delta、原冻结proxy delta、Top100 coverage/recall计数、源/预测SHA；[R47 parity JSON](evidence/spatial_rgbir_20261207/r47-actual-parity.json)记录CPU/GPU候选匹配摘要。上述JSON不包含预测框或GT图像。",
        "- TX保留逐arm预测JSON与stdout/stderr、monitor和complete回执：`/home/luqie/projects/mmd/runs/ops/spatial-r47-pool-20261207/attempt-02/`。本机小型回执位于`runs/ops/spatial-r47-pool-20261207/attempt-02/`。attempt01解释器路径失败exit1的日志也在`runs/ops/spatial-r47-pool-20261207/attempt-01/`保留；未计算任何评分。",
        f"- R44原始noFull比较输入：[adaptation evidence](evidence/r44_production/adaptation.json)，sha256 `{sha(r44_path)}`。",
    ]
    args.doc.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out)
    print(args.doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/ops/spatial-r47-pool-20261207/attempt-02")
    parser.add_argument("--doc", type=Path, default=ROOT / "docs/MMD_spatial_rgbir_r47_review.md")
    main(parser.parse_args())
