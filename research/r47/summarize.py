"""Summarize completed R47 score_subset.json reports without importing detector code."""
from __future__ import annotations
import argparse, hashlib, json, os
from pathlib import Path

FIELDS=("mAP50-95","AP50","AP75","AP90","AP95")
THRESHOLDS=("0.9","0.95")


def read(path):
    return json.loads(path.read_text())


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--run",type=Path,required=True,help="R47 output root containing per-arm score directories")
    args=ap.parse_args();root=args.run.resolve(strict=True)
    found={}
    for path in root.rglob("score_subset.json"):
        try: report=read(path)
        except (OSError,ValueError): continue
        if report.get("schema")!="mmd-r47-score-v1": continue
        role,mode=report.get("role"),report.get("mode")
        if role not in ("Final100","Best79") or mode not in ("actual","off8","off16","off32","biasfix"): continue
        key=(role,mode,int(report.get("selected_images",0)))
        prior=found.get(key)
        if prior is None or path.stat().st_mtime_ns>prior["mtime_ns"]:
            metrics=report.get("replacement_metrics",{}).get(role,{}).get(mode,{})
            counters=report.get("gt_unique_coverage_and_final100_retention",{}).get(role,{}).get(mode,{})
            retention={}
            for reference in ("leave_best_out20","current21"):
                retention[reference]={}
                for threshold in THRESHOLDS:
                    row=counters.get(reference,{}).get(threshold,{})
                    retention[reference][threshold]={k:row.get(k) for k in
                        ("reference_coverage","raw_unique","after_candidate_nms","retained_after_wbf_credited_final100")}
            controls=report.get("reused_historical_controls",{})
            found[key]={"mtime_ns":path.stat().st_mtime_ns,"path":str(path),"report_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                "scope":report.get("metrics_scope"),"selected_gt_instances":report.get("selected_gt_instances"),
                "native_metrics":{f:metrics.get("native_metrics",{}).get(f) for f in FIELDS},
                "fused_metrics":{f:metrics.get("fused_metrics",{}).get(f) for f in FIELDS},
                "native_metric_delta_vs_actual":metrics.get("native_metric_delta_vs_actual"),
                "fused_metric_delta_vs_actual":metrics.get("fused_metric_delta_vs_actual"),
                "reused_historical_controls":{name:{"native_metrics":{f:obj.get("native_metrics",{}).get(f) for f in FIELDS},
                    "fused_metrics":{f:obj.get("fused_metrics",{}).get(f) for f in FIELDS},
                    "high_iou_unique_retention":obj.get("high_iou_unique_retention",{})} for name,obj in controls.items()},
                "high_iou_unique_retention":retention}
    # Backfill paired deltas when both actual and an intervention have been scored.
    for role in ("Final100","Best79"):
        for n in (600,8):
            actual=found.get((role,"actual",n))
            if not actual: continue
            for candidate_mode in ("off8","off16","off32","biasfix"):
                item=found.get((role,candidate_mode,n))
                if not item: continue
                for field in ("native","fused"):
                    if item.get(field+"_metric_delta_vs_actual") is None:
                        item[field+"_metric_delta_vs_actual"]={k:
                            (item[field+"_metrics"][k]-actual[field+"_metrics"][k]) if item[field+"_metrics"][k] is not None and actual[field+"_metrics"][k] is not None else None
                            for k in FIELDS}
    rows=[]
    for (role,mode,n),item in sorted(found.items(),key=lambda kv:(kv[0][2],kv[0][0],kv[0][1])):
        rows.append(dict(role=role,mode=mode,selected_images=n,**{k:v for k,v in item.items() if k!="mtime_ns"}))
    plan_path=root/"plan.json";planned=set()
    if plan_path.is_file():
        plan=read(plan_path)
        stages=plan.get("stages",[]);by_name={s.get("name"):s for s in stages}
        def option(argv,key):
            try:return argv[argv.index(key)+1]
            except (ValueError,IndexError):return None
        for stage in stages:
            argv=stage.get("argv",[])
            if not any("score_subset.py" in x for x in argv):continue
            role,mode=option(argv,"--role"),option(argv,"--mode")
            diag=option(argv,"--diagnostics")
            if role not in ("Final100","Best79") or mode not in ("actual","off8","off16","off32","biasfix") or not diag:continue
            infer_name=Path(diag).parent.name
            infer=by_name.get(infer_name)
            if not infer:continue
            selection=option(infer.get("argv",[]),"--selection")
            if selection in ("fixed8","h600"):
                planned.add((role,mode,8 if selection=="fixed8" else 600))
    output={"schema":"mmd-r47-summary-v1","run_root":str(root),"scored_arms":rows,
        "metric_units":{"native_metrics":"fraction, range 0..1 (Markdown renders percent)",
            "fused_metrics":"fraction, range 0..1 (Markdown renders percent)",
            "metric_deltas_vs_actual":"fraction, range -1..1 (Markdown renders percentage points)",
            "markdown_percent_conversion":"fraction * 100; percentage-point delta = fraction delta * 100"},
        "not_yet_scored_planned_arms":[{"role":r,"mode":m,"selected_images":n} for r,m,n in sorted(planned) if (r,m,n) not in found],
        "not_queued_optional_arms":[{"role":r,"mode":m,"selected_images":n} for r in ("Final100","Best79")
            for m in ("actual","off8","off16","off32","biasfix") for n in (8,600) if (r,m,n) not in planned],
        "scope_note":"8-image admission is descriptive only. Full-H600 metrics use only matching 600-image exports. No Test1000 reads.",
        "exit_code":0}
    out_json=root/"r47-summary.json";tmp=out_json.with_suffix(".json.tmp");tmp.write_text(json.dumps(output,indent=2,allow_nan=False));os.replace(tmp,out_json)
    lines=["# R47 scored-arm summary","","Metrics in JSON remain fractions in [0,1]. This table multiplies AP values and paired deltas by 100, so AP columns are percent (%) and deltas are percentage points (pp). Results are grouped by image count; 8-image admission metrics do not estimate H600.","",
        "| Images | Checkpoint | Arm | Native mAP (%) | Native AP75 / AP90 / AP95 (%) | Fixed-pool mAP (%) | Pool AP75 / AP90 / AP95 (%) | Δ pool mAP vs actual (pp) | LOO .90 raw→retained | LOO .95 raw→retained |",
        "|---:|---|---|---:|---|---:|---|---:|---:|---:|"]
    for row in rows:
        nm=row["native_metrics"];fm=row["fused_metrics"];d=row.get("fused_metric_delta_vs_actual") or {}
        cov=row["high_iou_unique_retention"].get("leave_best_out20",{})
        loo90=cov.get("0.9",{});loo95=cov.get("0.95",{})
        def pct(v):return "—" if v is None else f"{100*v:.2f}"
        def pp(v):return "—" if v is None else f"{100*v:+.2f}"
        lines.append(f"| {row['selected_images']} | {row['role']} | {row['mode']} | {pct(nm.get('mAP50-95'))} | {pct(nm.get('AP75'))} / {pct(nm.get('AP90'))} / {pct(nm.get('AP95'))} | {pct(fm.get('mAP50-95'))} | {pct(fm.get('AP75'))} / {pct(fm.get('AP90'))} / {pct(fm.get('AP95'))} | {pp(d.get('mAP50-95'))} | {loo90.get('raw_unique','—')}→{loo90.get('retained_after_wbf_credited_final100','—')} | {loo95.get('raw_unique','—')}→{loo95.get('retained_after_wbf_credited_final100','—')} |")
    lines += ["","Missing arms are listed in `r47-summary.json`; they are not interpreted as zero or as completed.",""]
    md=root/"r47-summary.md";tmp=md.with_suffix(".md.tmp");tmp.write_text("\n".join(lines));os.replace(tmp,md)
    print(out_json)

if __name__=="__main__":main()
