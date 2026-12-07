#!/usr/bin/env python3
"""Summarize measured joint gains and freeze a small set of production recipes on tx."""
import argparse
import hashlib
import json
import sys
from importlib.metadata import version
from datetime import datetime, timezone
from pathlib import Path


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    for name in ("results", "plan", "production-base", "output"):
        ap.add_argument("--" + name, type=Path, required=True)
    a = ap.parse_args()
    if sys.platform != "linux":
        raise RuntimeError("Run result analysis on tx")
    a.output.mkdir(parents=True, exist_ok=False)
    plan, production = read(a.plan), read(a.production_base)
    selection = read(a.results / "selection.json")["versions"]
    records, old = {}, {}
    for p in sorted(a.results.glob("*/*/result.json")):
        r, ex = read(p), read(p.with_name("exit_code.json"))
        assert ex["exit_code"] == 0 and ex["result_sha256"] == sha(p)
        r["result_path"], r["result_sha256"] = str(p), sha(p)
        records[(r["version"], r["arm"])] = r
    assert len(records) == 22, f"Expected 22 new groups, found {len(records)}"
    adds = {"R45Final4": [["R45Final", 4.]], "R45Best4": [["R45Best", 4.]],
            "dual22": [["R45Final", 2.], ["R45Best", 2.]],
            "dual44": [["R45Final", 4.], ["R45Best", 4.]]}
    for v in ("V35", "V36", "V37", "V38"):
        for label in ("baseline", "R45Final", "R45Best"):
            p = Path(plan["reuse_root"]) / v / label / "result.json"
            r = read(p)
            assert read(p.with_name("exit_code.json"))["result_sha256"] == sha(p)
            old[(v, label)] = r
    metrics = lambda v, label: records[(v, label)]["metrics"]
    base = lambda v: old[(v, "baseline")]["metrics"]
    control = lambda v: selection[v]["metrics"]
    dp = lambda left, right, k="mAP50-95": 100 * (right[k] - left[k])
    lines = ["# R45 联合生产候选复评", "", "22/22 个新增对照完成；上一轮12组哈希校验后复用。"
             "H600 无 Full 代理、冻结场景 OOF 质量头、NMS70/WBF75/AVG、cut=.001。"
             "四个基底均参与；没有额外权重或阈值网格，没有新模型前向、拟合或 Test1000 调参。", "",
             "## 双检查点与家族总预算", "",
             "dual22 对照单检查点 add4 保持 R45 家族预算为4；dual44 的预算为8，增益包含提高家族权重的影响。", "",
             "|基底|Final4 %|Best4 %|F2+B2 %|F4+B4 %|dual22较佳单路 Δpp|选定R45对照|",
             "|---|---:|---:|---:|---:|---:|---|"]
    for v in selection:
        fm, bm = old[(v, "R45Final")]["metrics"], old[(v, "R45Best")]["metrics"]
        d22, d44 = metrics(v, "dual22"), metrics(v, "dual44")
        better = max((fm, bm), key=lambda m: m["mAP50-95"])
        lines.append(f"|{v}|{100*fm['mAP50-95']:.6f}|{100*bm['mAP50-95']:.6f}|{100*d22['mAP50-95']:.6f}|"
                     f"{100*d44['mAP50-95']:.6f}|{dp(better,d22):+.6f}|{selection[v]['arm']}|")
    lines += ["", "## 实测联合收益", "",
              "Legacy=1024 Last1+A0_1；Geo=1024 Last1+B3_1，二者额外预算均为2。"
              "这些视图来自同一个 D-FINE RGB 检查点；B3已包含A0信息，没有将A0和B3重复加票。"
              "以下增量直接来自完整联合输出，不累加历史单项收益。", "",
              "|基底|R45对照 %|Legacy %|Δ对R45 pp|Geo %|Δ对R45 pp|Geo−Legacy pp|",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for v in selection:
        c, le, ge = control(v), metrics(v, "Legacy"), metrics(v, "Geo")
        lines.append(f"|{v}|{100*c['mAP50-95']:.6f}|{100*le['mAP50-95']:.6f}|{dp(c,le):+.6f}|"
                     f"{100*ge['mAP50-95']:.6f}|{dp(c,ge):+.6f}|{dp(le,ge):+.6f}|")
    lines += ["", "## biasfix 同源配对与固定 tau 检查", "",
              "|基底|Geo原缓存 %|Geo CPU actual %|Geo biasfix %|actual−原缓存 pp|fix−actual pp|",
              "|---|---:|---:|---:|---:|---:|"]
    for v in ("V36", "V37"):
        ge, act, fix = (metrics(v, label) for label in ("Geo", "GeoActual", "GeoBiasfix"))
        lines.append(f"|{v}|{100*ge['mAP50-95']:.6f}|{100*act['mAP50-95']:.6f}|{100*fix['mAP50-95']:.6f}|"
                     f"{dp(ge,act):+.6f}|{dp(act,fix):+.6f}|")
    lines += ["", "biasfix 只替换 V36/V37 原 Final2 源，native Best 与 R6/R7 不变。"
              "不把 V35/V38 旧 Final-to-Best donor 敏感性实验当作 Best 的正式修复。", "",
              "|V35固定配方|tau=.001 %|tau=.05 %|Δpp|", "|---|---:|---:|---:|"]
    for (v, label), r in records.items():
        if not label.startswith("Tau005"):
            continue
        parent = control(v) if label == "Tau005R45" else metrics(v, label.removeprefix("Tau005"))
        lines.append(f"|{label}|{100*parent['mAP50-95']:.6f}|{100*r['metrics']['mAP50-95']:.6f}|{dp(parent,r['metrics']):+.6f}|")
    lines += ["", "## 全部新增对照", "",
              "|基底/对照|mAP %|Δ基线 pp|Δ选定R45 pp|ΔAP75 pp|ΔAP90 pp|ΔAP95 pp|",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for (v, label), r in records.items():
        m = r["metrics"]
        lines.append(f"|{v}/{label}|{100*m['mAP50-95']:.6f}|{dp(base(v),m):+.6f}|{dp(control(v),m):+.6f}|"
                     f"{dp(base(v),m,'AP75'):+.4f}|{dp(base(v),m,'AP90'):+.4f}|{dp(base(v),m,'AP95'):+.4f}|")
    candidates = list(records.values())
    for (v, label), r in old.items():
        if label != "baseline":
            candidates.append({**r, "arm": label+"4", "recipe": {"adds": adds[label+"4"], "tau": .001},
                               "result_path": str(Path(plan["reuse_root"])/v/label/"result.json"),
                               "result_sha256": sha(Path(plan["reuse_root"])/v/label/"result.json")})
    candidates = [r for r in candidates if dp(base(r["version"]), r["metrics"]) > 0]
    candidates.sort(key=lambda r: (-r["metrics"]["mAP50-95"], sum(w for _,w in r["recipe"]["adds"])))
    chosen = [candidates[0]]
    first_context = production["versions"][chosen[0]["version"]]["context"]
    different = next((r for r in candidates if production["versions"][r["version"]]["context"] != first_context), None)
    if different:
        chosen.append(different)
    final_only = next((r for r in candidates if not any(n == "R45Best" for n,_ in r["recipe"]["adds"])
                       and all((r["version"],r["arm"]) != (c["version"],c["arm"]) for c in chosen)), None)
    if final_only:
        chosen.append(final_only)
    elif len(chosen) < 3:
        alternative = next((r for r in candidates if r["arm"].startswith("Tau005")
                            and all((r["version"],r["arm"]) != (c["version"],c["arm"]) for c in chosen)), None)
        if alternative:
            chosen.append(alternative)
    frozen = {"schema": "mmd-r45-joint-production-proposals-v1", "state": "recipes-frozen-before-Test1000-export",
              "created_utc": datetime.now(timezone.utc).isoformat(), "plan_sha256": sha(a.plan),
              "environment": {name: version(name) for name in ("numpy", "scikit-learn", "joblib", "ensemble-boxes")},
              "report_source_sha256": sha(Path(__file__).resolve()), "production_base": production,
              "selection_rule": "priority profiles: highest point, different original context, Final-only; deliver all measured positive recipes as authorized",
              "limits": ["H600 Best checkpoint and all recipe choices carry selection bias", "H600 scores use no-Full OOF proxies",
                         "production restores Full4 and existing all600 head; no production score inferred",
                         "new component Test caches were not admitted; generate matching split caches before actual ZIP packaging"],
              "candidates": []}
    lines += ["", "## 生产候选配方", "",
              "以下为冻结配方，尚不是生成完毕的 results.zip。优先级覆盖最高点、其他原始池组成和不使用 R45 Best 的取舍；"
              "按用户追加授权，同时交付其余全部实测对冻结基线正向的配方。相对R45对照为负的组合明确标注为探索性，不描述成联合增益。", ""]
    priority_keys = {(r["version"],r["arm"]) for r in chosen}
    delivery = chosen + [r for r in candidates if (r["version"],r["arm"]) not in priority_keys]
    for i, r in enumerate(delivery, 1):
        v, recipe = r["version"], r["recipe"]
        pb = production["versions"][v]
        new_assets = {name: plan["assets"][name] for name,_ in recipe["adds"]}
        if recipe.get("replace_final"):
            new_assets[recipe["replace_final"]] = plan["assets"][recipe["replace_final"]]
        priority = (v,r["arm"]) in priority_keys
        rec = {"id":f"R45J-P{i}","priority":"primary" if priority else "exploratory-positive", "base_version":v,"diagnostic_arm":r["arm"],"recipe":recipe,
               "h600_metrics":r["metrics"],"delta_vs_frozen_baseline_pp":dp(base(v),r["metrics"]),
               "delta_vs_selected_R45_pp":dp(control(v),r["metrics"]),"h600_result_path":r["result_path"],
               "h600_result_sha256":r["result_sha256"],"head":pb["head"],"native_best_weight":pb["best_weight"],
               "proxy_total_weight":pb["base_proxy_weight"]+sum(w for _,w in recipe["adds"]),
               "production_total_weight":pb["base_production_weight"]+sum(w for _,w in recipe["adds"]),
               "components":new_assets,"wbf_iou":.75,"confidence_type":"avg","cut":0.0010000000474974513,"candidate_nms":.7,
               "cut_policy":"postproc_eval.CUTOFF (float32 .001)","native_c4_weight":4,"quality_nms":.9,"top_k":100,
               "txt_decimal_places":8,"kind_policy":"new streams enter WBF only; native C4/Best kinds unchanged",
               "r45_best_h600_selection_bias":any(n=="R45Best" for n,_ in recipe["adds"])}
        frozen["candidates"].append(rec)
        text = ", ".join(f"{name}×{weight:g}" for name,weight in recipe["adds"])
        if recipe.get("replace_final"):
            text += "; Final2→"+recipe["replace_final"]
        lines += [f"- **R45J-P{i}: {v}/{r['arm']}**（{'优先' if priority else '探索性正向'}）：{text}；tau={recipe.get('tau',.001):g}。"
                  f"H600 {100*r['metrics']['mAP50-95']:.6f}%，Δ基线 {dp(base(v),r['metrics']):+.6f} pp，Δ选定R45 {dp(control(v),r['metrics']):+.6f} pp。"]
    lines += ["", "## 生产与证据边界", "",
              "- 已核验四基底既有 all600 部署头及 SHA；H600 评分始终使用原 OOF 头。生产恢复原 Full4，重新按实际总权重归一化，native C4/Best 的权重和 kind 定义保持原合同。",
              "- 已核实目录中只有新增组件的 H600 候选，未准入 Test1000 缓存/侧车。正式 ZIP 需按已冻结检查点、view、biasfix/B3操作生成对应 Test 缓存，再执行固定配方；没有用 Test 内容选择配方。",
              "- Best 由 H600 选择；双检查点、组合、V35 tau=.05 的选择也使用同一历史 H600。结果不是新的泛化验证，微弱正向不能表述为稳定收益。",
              "- Last+A0/Last+B3 是联合包对照，未额外搜索每个弱组件在 R45 条件下的独立最优权重。biasfix 的同CPU差异和历史缓存差异分别保留。",
              "- 新对照、配方、源/头/预测哈希、逐类逐IoU AP及退出码均归档；候选、处理缓存与预测留在天选。", ""]
    (a.output/"production-recipes.json").write_text(json.dumps(frozen,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    (a.output/"REPORT.md").write_text("\n".join(lines))
    print(json.dumps({"new_arms":22,"priority":len(chosen),"delivered":len(delivery),"report":str(a.output/"REPORT.md")}))


if __name__ == "__main__":
    main()
