#!/usr/bin/env python3
"""Render the small per-arm receipts into an H600 comparison report (on tx)."""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    records = {}
    for p in sorted(a.results.glob("*/*/result.json")):
        row = json.loads(p.read_text())
        records[(row["version"], row["arm"])] = row
    assert len(records) == 12, f"Expected 12 completed groups, found {len(records)}"
    for p in a.results.glob("*/*/exit_code.json"):
        assert json.loads(p.read_text())["exit_code"] == 0, str(p)
    assert json.loads((a.results / "complete.json").read_text())["exit_code"] == 0
    lines = ["# R45 强池融合：H600 CPU 固定对照", "",
             "固定新增流权重 4、候选 NMS 0.70、WBF 0.75，冻结原场景 OOF 质量头。"
             "V35/V37 为 35 维 ExpandedContext，V36/V38 为 32 维 TransferExpanded。"
             "R45 仅通过 WBF 接入。每组完成后立即评分并写入结果、哈希和退出码。", "",
             "复用 route2-teammate 的接入计划与生产链；Linux 加载采用现有 R45 哈希校验入口。"
             "V35 已有统一评分在精确重建输出与哈希验证后复用；其他组使用同一统一评分器。", "",
             "## mAP 对照", "", "单位：百分比；增量：百分点（pp）。所有正向结果均保留。", "",
             "|版本|冻结基线|+Final|ΔFinal pp|+Best|ΔBest pp|", "|---|---:|---:|---:|---:|---:|"]
    for v in ("V35", "V36", "V37", "V38"):
        base, final, best = (records[(v, arm)] for arm in ("baseline", "R45Final", "R45Best"))
        assert base["baseline_reproduced"]
        vals = [100 * x["metrics"]["mAP50-95"] for x in (base, final, best)]
        lines.append(f"|{v}|{vals[0]:.6f}|{vals[1]:.6f}|{vals[1]-vals[0]:+.6f}|{vals[2]:.6f}|{vals[2]-vals[0]:+.6f}|")
    arms = [r for (_, arm), r in records.items() if arm != "baseline"]
    positive = [r for r in arms if r["delta_pp_vs_baseline"]["mAP50-95"] > 0]
    best = max(arms, key=lambda r: r["metrics"]["mAP50-95"])
    lines += ["", f"8 个新增流对照中 {len(positive)} 个 mAP 正向；最高分为 {best['version']}/{best['arm']}，"
              f"{100*best['metrics']['mAP50-95']:.6f}%，相对自身基线 {best['delta_pp_vs_baseline']['mAP50-95']:+.6f} pp。"
              "微弱正向与负向结果均保留，不以本轮结果删除候选或改配方。", "",
              f"AP75 正向 {sum(r['delta_pp_vs_baseline']['AP75'] > 0 for r in arms)}/8，"
              f"AP90 正向 {sum(r['delta_pp_vs_baseline']['AP90'] > 0 for r in arms)}/8，"
              f"AP95 正向 {sum(r['delta_pp_vs_baseline']['AP95'] > 0 for r in arms)}/8。"
              "mAP 增益、特定 IoU 的排序精度与几何覆盖分别判断，不能相互替代。"]
    lines += ["", "## 逐 IoU AP 增量", "",
              "|版本/端点|" + "|".join(f"AP{int(t*100)}" for t in (.5,.55,.6,.65,.7,.75,.8,.85,.9,.95)) + "|",
              "|---|" + "---:|" * 10]
    for (v, arm), row in records.items():
        if arm == "baseline":
            continue
        d = row["delta_pp_vs_baseline"]
        lines.append(f"|{v}/{arm}|" + "|".join(f"{x:+.4f}" for x in d["by_iou"].values()) + "|")
    lines += ["", "## 逐类 mAP 增量", "",
              "每类 AP50–95 的差值为 pp；其除以 12 即该类对总体 mAP 增量的贡献。完整逐类逐 IoU AP 保留在各组 result.json。", ""]
    names = list(records[("V35", "baseline")]["metrics"]["per_class"])
    lines += ["|版本/端点|" + "|".join(names) + "|", "|---|" + "---:|" * len(names)]
    for (v, arm), row in records.items():
        if arm != "baseline":
            d = row["delta_pp_vs_baseline"]["per_class"]
            lines.append(f"|{v}/{arm}|" + "|".join(f"{d[n]['AP50-95']:+.4f}" for n in names) + "|")
    lines += ["", "## 高 IoU 独有覆盖与阶段留存", "",
              "单位为 GT 数：同类最大 IoU 覆盖，非一对一 AP 匹配。此表原始缓存含全部 query×class，包括低于 WBF 入池分数阈值的行；不能将这些原始覆盖全部当作可用定位证据。独有指 R45 达到阈值而冻结旧输入流并集未达到；"
              "后续列跟踪经 NMS70 后独有 GT 在实际融合各阶段是否仍被覆盖，并非原候选行的身份留存。", "",
              "|版本/端点|IoU|原始独有|NMS70独有|WBF覆盖|池覆盖|质量/NMS90覆盖|Top100覆盖|最终新增/丢失|",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for (v, arm), row in records.items():
        if arm == "baseline":
            continue
        for t in ("0.75", "0.90", "0.95"):
            c = row["coverage"]["thresholds"][t]
            g = row["coverage"]["final_top100_gain_lost"][t]
            keys = ("raw_candidate_unique_vs_old_input", "after_nms70_unique_vs_old_input", "after_wbf_covered",
                    "after_expanded_pool_covered", "after_quality_nms90_pre_top100_covered", "after_top100_covered")
            lines.append(f"|{v}/{arm}|{t}|" + "|".join(str(c[k]) for k in keys) + f"|{g['gained']}/{g['lost']}|")
    eligible_path = a.results / "eligible_coverage.json"
    if eligible_path.is_file():
        eligible = json.loads(eligible_path.read_text())
        lines += ["", "### 达到 WBF 入池分数阈值后的独有覆盖", "",
                  "R45 先按实际 WBF skip_box_thr=0.001 筛分，再做 NMS70。仍与旧流全量并集比较，因旧侧包含低分行，这一独有计数较保守。它将低分 query 几何覆盖与实际可入池覆盖区分开，不更改融合输入或参数。", "",
                  "|版本/端点|IoU|分数准入后独有|WBF|池|质量/NMS90|Top100|", "|---|---:|---:|---:|---:|---:|---:|"]
        for group, record in eligible["groups"].items():
            for t in ("0.75", "0.90", "0.95"):
                c = record["by_iou"][t]
                lines.append(f"|{group}|{t}|" + "|".join(str(c[k]) for k in
                    ("admitted_nms_unique", "wbf_added", "pool_added", "quality_nms_pre_top100_added", "top100_added")) + "|")
    lines += ["", "## Top100 候选竞争", "",
              "精确行按类别与坐标相等匹配；WBF 坐标改变也会形成丢失/新增，不能将其直接解释为因果替换。"
              "明确被 Top100 裁切的旧行指：它在新增流之后仍存在于质量头和 NMS90 后、Top100 前，最终被裁切。", "",
              "|版本/端点|精确保留行|精确丢失行|精确新增行|基线裁切行|新增后裁切行|旧Top100仍在preTop但被裁切|其独占GT损失@.75/.90/.95|",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for (v, arm), row in records.items():
        if arm == "baseline":
            continue
        c = row["top100_competition"]
        counts = [c["exact_row_counts"][k].get("total", 0) for k in ("retained", "lost", "new")]
        cuts = [sum(c["pretop_truncated_per_class"][k].values()) for k in ("baseline", "added")]
        displaced = sum(c["baseline_rows_displaced_by_added_top100_per_class"].values())
        lost = [c["displaced_rows_gt_coverage_loss"][t]["gt_covered_by_displaced_rows_but_not_added_top100"] for t in ("0.75", "0.90", "0.95")]
        lines.append(f"|{v}/{arm}|" + "|".join(map(str, counts + cuts + [displaced])) + "|" + "/".join(map(str, lost)) + "|")
    lines += ["", "## 证据与边界", "",
              "- 12/12 组完成且退出码为 0，四套冻结基线均满足 mAP fraction 1e-7 的复现容差。每图最终输出与冻结 rerank_pool 校验一致。",
              "- 每组 result.json 保留完整指标、输入/头/代码/预测哈希、资源读数和阶段计数；per_image_competition.jsonl.gz 及阶段 GT 质量证据保留在天选。",
              "- 初始天选 CPU2 单线程、nice19、idle I/O、禁用 CUDA。Claude 同期使用 CPU5/6/7，未修改其任务；后续按用户更新的资源政策解除本任务绑核和单核配额。完整退出码及资源快照另行归档。",
              "- 初始 MemoryHigh=4GiB/MemoryMax=5GiB 触发本任务 cgroup 回收压力；10:15:37Z 核实整机 MemAvailable 约7.32GiB 后，仅将本任务在线调整为5GiB/6GiB，无重启、无 OOM。前后读数见 resource_adjustment.json 及 runtime.json。",
              "- 10:18:59Z 按用户新政策将 CPUQuota 解除、所有现有线程允许 Linux 在0–15核调度，内存限额放宽为8GiB/9GiB；nice19与idle I/O不变，无重启。现有已初始化的单线程数值环境不作侵入式修改，数值协议不变。见 resource_policy_update.json。",
              "- Final 为固定第72轮/6300步；Best 为第5244步，使用 H600 选择，存在选择偏差。H600 曾用于多轮诊断且与训练共享场景，不是新的泛化检验。",
              "- 此处为无 Full 历史代理，生产还包含 Full，不能直接推断线上收益。本轮未读取 Test1000、未拟合头、未做 GPU 前向或训练。",
              "- 源分支 cddda20d3b4315d69fc2dd1d12a39a5cb71c737b；runner 和部署脚本位于 research/r45_pool/。", ""]
    a.output.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
