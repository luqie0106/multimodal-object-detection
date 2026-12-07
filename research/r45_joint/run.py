#!/usr/bin/env python3
"""Joint frozen R45/weak-parent rescoring in V35-V38 H600 pools.

Only cached H600 boxes and frozen scene-fold heads are read. No model forwards,
head fitting, Test1000 access, or parameter grids. Linux/tx execution only.
"""
from __future__ import annotations
import argparse, concurrent.futures, gzip, hashlib, json, os, platform, resource, sys, time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

REF = {"V35": .59807044, "V36": .59983360, "V37": .59947048, "V38": .60025514}
CTX = {"V35": ("V30", "ExpandedContext"), "V36": ("V32", "TransferExpanded"),
       "V37": ("V32", "ExpandedContext"), "V38": ("V28", "TransferExpanded")}
R45_LABELS = ("R45Final", "R45Best")
R45_ADDS = {"R45Final4": [("R45Final", 4.)], "R45Best4": [("R45Best", 4.)],
            "dual22": [("R45Final", 2.), ("R45Best", 2.)],
            "dual44": [("R45Final", 4.), ("R45Best", 4.)]}
_STATE = None

def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def atomic(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)

def bank_write(E, path, bank):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.gz"); E.save_bank(tmp, bank); os.replace(tmp, path)
    return sha(path)

def exact(b): return (int(b.category), tuple(b.xywh), float(b.confidence))
def exact_equal(a, b, stems): return all([exact(x) for x in a[s]] == [exact(x) for x in b[s]] for s in stems)

def delta(a, b):
    fields = ("mAP50-95", "mAP50", "AP50", "AP75", "AP90", "AP95")
    out = {k: 100 * (b[k] - a[k]) for k in fields if k in a and k in b}
    out["by_iou"] = {k: 100 * (v - a["by_iou"][k]) for k, v in b["by_iou"].items()}
    out["per_class"] = {c: {**{k: 100 * (r[k] - a["per_class"][c][k]) for k in ("AP50-95", "AP50", "AP75")},
                              "by_iou": {k: 100 * (v - a["per_class"][c]["by_iou"][k]) for k, v in r["by_iou"].items()}}
                         for c, r in b["per_class"].items()}
    return out

def report_metric(E, m):
    required = ("mAP50-95", "AP50", "AP75", "AP90", "AP95", "by_iou", "per_class")
    if any(k not in m for k in required): raise ValueError(f"Incomplete unified metric schema: {required}")
    return m

def _init_worker():
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1)

def _fuse_tau(per, weights, tau):
    from postproc_eval import fuse
    if abs(tau - .001) < 1e-12: return fuse(per, .75, weights)
    from ensemble_boxes import weighted_boxes_fusion
    from e05_competition_eval import Box
    xy = [[[min(max(float(v), 0.), 1.) for v in b.xyxy] for b in rows] for rows in per]
    scores = [[b.confidence for b in rows] for rows in per]
    labels = [[b.category for b in rows] for rows in per]
    boxes, conf, cls = weighted_boxes_fusion(xy, scores, labels, weights=weights, iou_thr=.75,
                                              skip_box_thr=float(tau))
    return [Box(int(c), ((x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1), min(float(s), 1.))
            for (x1,y1,x2,y2), s, c in zip(boxes, conf, cls)]

def _predict(task):
    stem, recipe = task; st = _STATE
    from research.r44_production.fusion import make_pool, rerank_pool
    per, weights = [], []
    for name, bank, weight in st["streams"]:
        if name == "Final" and recipe.get("replace_final"):
            per.append(st["cand"][recipe["replace_final"]][stem])
        else: per.append(bank[stem])
        weights.append(weight)
    for name, weight in recipe.get("adds", []):
        per.append(st["cand"][name][stem]); weights.append(weight)
    fused = _fuse_tau(per, weights, float(recipe.get("tau", .001)))
    pool, kinds = make_pool(fused, st["c4_90"][stem], st["best_70"][stem], sum(weights), st["best_weight"])
    head = st["heads"][st["fold"][stem]]
    pred = rerank_pool(pool, per[st["r6"]], per[st["r7"]], kinds, head, st["method"])
    return stem, pred

def run_predictions(pool, stems, recipe):
    rows = dict(pool.map(_predict, ((s, recipe) for s in stems), chunksize=max(1, len(stems)//32)))
    return {s: rows[s] for s in stems}

def reuse_result(E, P, reuse, version, arm, expected):
    folder = reuse / version / arm; rp = folder / "result.json"; ep = folder / "exit_code.json"
    predp = folder / "predictions.json.gz"
    if not (rp.is_file() and ep.is_file() and predp.is_file()): raise FileNotFoundError(f"Missing reusable group: {folder}")
    r, e = P.read(rp), P.read(ep)
    if e.get("exit_code") != 0 or e.get("result_sha256") != sha(rp) or r.get("prediction_sha256") != sha(predp):
        raise ValueError(f"Reuse result receipt/hash failed: {folder}")
    if (r.get("recipe_sha256") != expected["recipe_sha256"] or r.get("freeze_sha256") != expected["freeze_sha256"]
            or any(r.get("source_sha256", {}).get(k) != v for k, v in expected["source_sha256"].items())
            or r.get("head_sha256") != expected["head_sha256"]):
        raise ValueError(f"Reuse frozen source/head receipt mismatch: {folder}")
    if arm in R45_LABELS and (r.get("candidate") or {}).get("candidate_sha256") != expected["candidate_sha256"][arm]:
        raise ValueError(f"Reuse candidate identity mismatch: {folder}")
    m = report_metric(E, r["metrics"])
    if arm == "baseline" and abs(m["mAP50-95"] - REF[version]) > 1e-7:
        raise ValueError(f"Frozen baseline reference mismatch: {version}")
    return r, E.unpack(P.read(predp)), predp

def prepared_asset(name, spec, root, out, stems, Eval, P, E, nms, parse_rows, code_sha):
    src = root / spec["path"] if not Path(spec["path"]).is_absolute() else Path(spec["path"])
    if sha(src) != spec["sha256"]: raise ValueError(f"{name} asset SHA mismatch: {src}")
    rep = spec.get("report") or {}; report_path = None
    if rep:
        report_path = root / rep["path"] if not Path(rep["path"]).is_absolute() else Path(rep["path"])
        if sha(report_path) != rep["sha256"]: raise ValueError(f"{name} report SHA mismatch")
    cache = out / "prepared" / f"{name}-nms70.json.gz"
    receipt_path = cache.with_suffix(".receipt.json")
    if cache.exists() or receipt_path.exists():
        receipt = P.read(receipt_path)
        if (not cache.is_file() or receipt.get("source_sha256") != spec["sha256"]
                or receipt.get("report_sha256") != (rep.get("sha256") if rep else None)
                or receipt.get("format") != spec["format"]
                or receipt.get("cache_sha256") != sha(cache) or receipt.get("nms_iou") != .7
                or receipt.get("score_floor") != .001 or receipt.get("code_sha256") != code_sha
                or (spec["format"] == "r45-candidates" and receipt.get("full_r45_contract_validated") is not True)):
            raise ValueError(f"Prepared cache receipt mismatch: {name}")
        return E.unpack(P.read(cache)), receipt
    fmt = spec["format"]
    if fmt == "r45-candidates":
        rec, raw = Eval.validate_candidate(src, report_path, stems)
        if rec.get("candidate_sha256") != spec["sha256"]: raise ValueError(f"{name} export receipt differs")
    elif fmt == "r47-score-subset":
        if not rep or rep.get("role") not in ("Final100", "Best79") or rep.get("mode") not in ("actual", "biasfix"):
            raise ValueError(f"{name} requires a role and actual/biasfix mode in its report entry")
        r = P.read(report_path)
        if (r.get("role") != rep["role"] or r.get("mode") != rep["mode"] or r.get("exit_code") != 0
                or r.get("selected_images") != 600
                or r.get("candidate_source_sha256", {}).get(rep["role"]) != spec["sha256"]):
            raise ValueError(f"{name} score report candidate identity differs")
        raw = P.read(src)[rep["mode"]]
        if set(raw) != set(stems): raise ValueError(f"{name} does not cover H600 exactly")
        raw = {s: parse_rows(rows, f"{name}:{s}") for s, rows in raw.items()}
    elif fmt == "candidate-bank":
        record = {"name": name, "path": str(src), "sha256": spec["sha256"], "selector": spec.get("selector", "")}
        raw = Eval.load_bank(root, record, stems)
    else: raise ValueError(f"Unsupported asset format for {name}: {fmt}")
    cutoff = .001
    bank = {s: nms([b for b in raw[s] if b.confidence >= cutoff], .7) for s in stems}
    del raw
    h = bank_write(E, cache, bank)
    receipt = {"name": name, "format": fmt, "source_path": str(src), "source_sha256": spec["sha256"],
               "report_path": str(report_path) if report_path else None, "report_sha256": rep.get("sha256") if rep else None,
               "cache_sha256": h, "nms_iou": .7, "score_floor": cutoff, "rows": sum(map(len, bank.values())),
               "full_r45_contract_validated": fmt == "r45-candidates", "runner_sha256": code_sha["runner"], "code_sha256": code_sha}
    atomic(receipt_path, receipt)
    return bank, receipt

def completed_group(E, P, out, version, arm, recipe_sha, expected):
    folder = out / version / arm
    if not folder.exists(): return None
    rp, ep, pred = folder/"result.json", folder/"exit_code.json", folder/"predictions.json.gz"
    if not (rp.is_file() and ep.is_file() and pred.is_file()): raise RuntimeError(f"Incomplete group exists; no retry: {folder}")
    r, e = P.read(rp), P.read(ep)
    if (e.get("exit_code") != 0 or e.get("result_sha256") != sha(rp) or r.get("prediction_sha256") != sha(pred)
            or r.get("recipe_sha256") != recipe_sha or r.get("plan_sha256") != expected["plan_sha256"]
            or r.get("code_sha256") != expected["code_sha256"]
            or any(r.get("source_sha256", {}).get(k) != v for k,v in expected.get("source_sha256",{}).items())
            or r.get("head_sha256") != expected.get("head_sha256")
            or any(expected["available_prepared"].get(k) != v for k,v in r.get("prepared_sha256",{}).items())):
        raise ValueError(f"Completed group receipt mismatch: {folder}")
    report_metric(E, r["metrics"])
    return r

def save_arm(E, P, out, version, label, recipe, preds, truth, ref_metrics, control_metrics, meta, begun=False):
    folder = out / version / label
    if not begun:
        old = completed_group(E, P, out, version, label, meta["recipe_sha256"], meta["expected"])
        if old: return old
        folder.mkdir(parents=True, exist_ok=False); atomic(folder/"started.json", {"started_unix":time.time(), "recipe":recipe})
    try:
        metrics = report_metric(E, E.metrics(truth, preds))
        ph = bank_write(E, folder/"predictions.json.gz", preds)
        ordered = []
        for name, bank, weight in meta["streams"]:
            ordered.append((recipe.get("replace_final") if name == "Final" and recipe.get("replace_final") else name, weight))
        ordered.extend((name, weight) for name, weight in recipe.get("adds", []))
        result = {"schema":"mmd-r45-joint-group-v1", "version":version, "arm":label, "recipe":recipe,
                  "metrics":metrics, "delta_vs_frozen_baseline_pp":delta(ref_metrics, metrics),
                  "delta_vs_control_pp":delta(control_metrics, metrics) if control_metrics else None,
                  "prediction_sha256":ph, "recipe_sha256":meta["recipe_sha256"], "freeze_sha256":meta["freeze_sha256"],
                  "source_sha256":meta["source_sha256"], "head_sha256":meta["head_sha256"],
                  "prepared_sha256":{k:meta["prepared_receipts"][k]["cache_sha256"]
                                     for k in sorted({n for n,_ in recipe.get("adds",[])} | ({recipe["replace_final"]} if recipe.get("replace_final") else set()))},
                  "control_arm":meta.get("control_arm"),
                  "plan_sha256":meta["plan_sha256"], "code_sha256":meta["code_sha256"],
                  "ordered_stream_names":[n for n,_ in ordered],"ordered_stream_weights":[w for _,w in ordered],
                  "actual_total_weight":sum(w for _,w in ordered),
                  "workers":meta["workers"], "numeric_threads_per_worker":1,
                  "runtime":{"python":platform.python_version(),"platform":platform.platform(),"max_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                              "load_average":list(os.getloadavg())},"seconds":meta["seconds"],"test_reads":0,"gpu_forwards":0,"head_fits":0}
        atomic(folder/"result.json", result)
        atomic(folder/"exit_code.json", {"exit_code":0,"result_sha256":sha(folder/"result.json"),"finished_unix":time.time()})
        return result
    except Exception as exc:
        atomic(folder/"failure.json", {"error":repr(exc),"finished_unix":time.time()})
        atomic(folder/"exit_code.json", {"exit_code":1,"error":repr(exc),"finished_unix":time.time()})
        raise

def compute_arm(pool, E, P, out, version, label, recipe_spec, stems, truth, baseline, control, meta):
    old=completed_group(E,P,out,version,label,meta["recipe_sha256"],meta["expected"])
    if old: return old
    folder=out/version/label
    folder.mkdir(parents=True,exist_ok=False); atomic(folder/"started.json",{"started_unix":time.time(),"recipe":recipe_spec})
    try:
        t=time.time(); preds=run_predictions(pool,stems,recipe_spec)
        return save_arm(E,P,out,version,label,recipe_spec,preds,truth,baseline,control,
                        {**meta,"seconds":time.time()-t},begun=True)
    except Exception as exc:
        atomic(folder/"failure.json",{"error":repr(exc),"finished_unix":time.time()})
        atomic(folder/"exit_code.json",{"exit_code":1,"error":repr(exc),"finished_unix":time.time()})
        raise

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage",choices=("all","core","joint","tau"),default="all")
    ap.add_argument("--versions",default="V35,V36,V37,V38")
    ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("--root",type=Path,required=True); ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--plan",type=Path,required=True)
    a=ap.parse_args()
    if not sys.platform.startswith("linux"): raise RuntimeError("Run numeric scoring on Tianxuan Linux only")
    if not 1 <= a.workers <= 4: raise ValueError("workers must be between 1 and 4")
    versions=[v.strip() for v in a.versions.split(",") if v.strip()]
    if not versions or len(set(versions))!=len(versions) or any(v not in CTX for v in versions): raise ValueError("Invalid V35-V38 version list")
    root=a.root.resolve(strict=True); plan_path=a.plan.resolve(strict=True); plan=json.loads(plan_path.read_text())
    out=a.output.resolve(); out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(root)); os.chdir(root); sys.dont_write_bytecode=True
    import numpy as np, joblib, r15_score as P, r38_r39_evaluate as E
    from threadpoolctl import threadpool_limits
    from e05_competition_eval import CLASSES
    from r9_cpu.d2_rt_duplicates_lib import nms
    from research.r45 import evaluate as Eval
    from research.r44_production import fusion as F
    from research.r47.score_subset import parse_rows
    recipe,seal=Eval.frozen_assets(root); adapt=P.read(root/"runs/ops/r44-production/adaptation/report.json")
    if adapt.get("exit_code")!=0 or adapt.get("recipe_sha256")!=P.sha(root/"research/r44_production/recipes.json"):
        raise ValueError("Frozen R44 adaptation receipt mismatch")
    spec=P.read(root/"mmd_r38_r39_v16.json"); stems=[p.stem for p in Eval.validation_images(Eval.checked(root,spec["manifest"]),root)]
    if len(stems)!=600 or len(set(stems))!=600: raise ValueError("Expected fixed H600 manifest")
    truth,_=E.truth_inputs(root,spec,stems); fold_rows=P.read(Eval.checked(root,spec["folds"]))["folds"]
    fold={r["stem"]:j for j,rows in enumerate(fold_rows) for r in rows}
    if set(fold)!=set(stems): raise ValueError("OOF fold map differs from H600")
    reuse=Path(plan.get("reuse_root","/home/luqie/projects/mmd"))
    if not reuse.is_absolute(): reuse=root/reuse
    if (reuse/"V35"/"baseline").is_dir(): pass
    elif (reuse/"runs/ops/r45-strong-pool-20261207/attempt-01/results/V35/baseline").is_dir():
        reuse=reuse/"runs/ops/r45-strong-pool-20261207/attempt-01/results"
    else: raise FileNotFoundError(f"Cannot resolve reusable attempt-01 results from {reuse}")
    assets=plan["assets"]
    required={"R45Final","R45Best"}
    if a.stage in ("all","joint","tau"): required |= {"L1024","A0","B3"}
    if a.stage in ("all","joint") and set(versions)&{"V36","V37"}: required |= {"bias_actual","biasfix"}
    if not required<=set(assets): raise ValueError(f"Plan lacks assets {sorted(required-set(assets))}")
    code_files=("research/r45/evaluate.py","research/r44_production/fusion.py","research/r44_production/recipes.json",
                "research/r44_production/adapt.py","research/r47/score_subset.py","r38_r39_evaluate.py",
                "r38_r39_credit.py","postproc_eval.py","r15_score.py","e05_competition_eval.py",
                "r9_cpu/d2_rt_duplicates_lib.py")
    code_sha={p:P.sha(root/p) for p in code_files}; code_sha["runner"]=sha(Path(__file__).resolve())
    recipe_sha=P.sha(root/"research/r44_production/recipes.json"); freeze_sha=P.sha(root/"runs/ops/r44-production/freeze.json")
    meta0={"plan_sha256":sha(plan_path),"recipe_sha256":recipe_sha,"freeze_sha256":freeze_sha,"code_sha256":code_sha,
           "data_spec_sha256":sha(root/"mmd_r38_r39_v16.json"),"manifest_sha256":spec["manifest"]["sha256"],
           "folds_sha256":spec["folds"]["sha256"],
           "versions":versions,"workers":a.workers,"started_unix":time.time()}
    manifest=out/"manifest.json"
    if manifest.exists():
        old=P.read(manifest)
        if any(old.get(k)!=v for k,v in meta0.items() if k!="started_unix"): raise ValueError("Output manifest differs; use the original plan/runner")
    else: atomic(manifest,meta0)
    prep_receipts={}; need=set(required)
    for name in sorted(need):
        _bank,rec=prepared_asset(name,assets[name],root,out,stems,Eval,P,E,nms,parse_rows,code_sha); prep_receipts[name]=rec
        del _bank
    meta0["prepared_sha256"]={k:v["cache_sha256"] for k,v in prep_receipts.items()}
    expected_stamp={"plan_sha256":meta0["plan_sha256"],"code_sha256":code_sha,
                    "available_prepared":meta0["prepared_sha256"]}
    # Resolve and hash every old source before accepting any reusable prediction/score group.
    base_records,base_extra=Eval.source_records(root,spec); desc=P.read(root/"research/round8/box_inputs.json")
    desc_by_name={r["name"]:r for r in desc["banks"]}
    c3={"name":"C3","path":"runs/ops/r38-c3/endpoint/candidates.json.gz","sha256":"168e1c920eed4ef801ebb4ce8435debaf43f839ab4abf1fce173bd291466d9cc"}
    sources={}
    with threadpool_limits(limits=1):
        for r in base_records: sources[r["name"]]=(Eval.load_bank(root,r,stems),float(r["weight"]),r["sha256"])
    source_receipts={r["name"]:r["sha256"] for r in base_records}
    source_receipts.update({"C3":c3["sha256"]})
    source_receipts.update({"Best":base_extra["Best"]["sha256"],"C4":base_extra["C4"]["sha256"],"Final":desc_by_name["Final"]["sha256"]})
    head_records={}
    for ctx in ("V30","V32"):
        rs={r["held_fold"]:r for r in adapt["oof_models"] if r.get("context")==ctx}
        if sorted(rs)!=list(range(5)): raise ValueError(f"Missing frozen {ctx} OOF context heads")
        head_records[ctx]=rs
    reuse_heads={}
    for v in versions:
        context,method=CTX[v]
        records_h=spec["heads"] if method=="TransferExpanded" else [head_records[context][i] for i in range(5)]
        reuse_heads[v]={str(i):P.sha(Eval.checked(root,r)) for i,r in enumerate(records_h)}
    reuse_expected={}
    for v in versions:
        context,_=CTX[v]; expected_sources={r["name"]:r["sha256"] for r in base_records}
        for name in recipe["contexts"][context]["additions"]:
            rec=base_extra[name] if name in base_extra else c3 if name=="C3" else desc_by_name[name]
            Eval.checked(root,rec)
            expected_sources[name]=rec["sha256"]
        reuse_expected[v]={"recipe_sha256":recipe_sha,"freeze_sha256":freeze_sha,
                           "source_sha256":expected_sources,"head_sha256":reuse_heads[v],
                           "candidate_sha256":{n:assets[n]["sha256"] for n in R45_LABELS}}
    def reused(v,arm): return reuse_result(E,P,reuse,v,arm,reuse_expected[v])
    reuse_receipts={}
    for v in versions:
        reuse_receipts[v]={}
        for arm in ("baseline","R45Final","R45Best"):
            reuse_receipts[v][arm]=reused(v,arm)[0]["prediction_sha256"]
    out_selection={}; group_expected={}

    def load_asset_cache(name): return E.unpack(P.read(out/"prepared"/f"{name}-nms70.json.gz"))

    def context_state(version,candidate_names):
        global _STATE
        context,method=CTX[version]; cfg=recipe["contexts"][context]; streams=[]; names=[]
        for name,(bank,w,sh) in sources.items(): streams.append((name,bank,w)); names.append(name)
        extra={}
        for name in cfg["additions"]:
            if name in base_extra: rec=base_extra[name]
            elif name=="Final": rec={**desc_by_name[name],"name":name}
            elif name=="C3": rec=c3
            else: raise ValueError(f"Missing frozen source {context}/{name}")
            if name in extra: continue
            extra[name]=Eval.load_bank(root,rec,stems); source_receipts[name]=rec["sha256"]
            threshold=cfg["c4_nms"] if name=="C4" else .7
            streams.append((name,{s:nms(extra[name][s],threshold) for s in stems},float(cfg["additions"][name])))
            names.append(name)
        if len(names)!=cfg["streams"]-1 or abs(sum(w for _,_,w in streams)-cfg["proxy_total_weight"])>1e-8:
            raise ValueError(f"Frozen {context} proxy composition/weight changed")
        if method=="TransferExpanded":
            heads=[]
            for foldid,r in enumerate(spec["heads"]):
                p=Eval.checked(root,r); h=joblib.load(p)
                if getattr(h,"n_features_in_",None)!=32: raise ValueError("Frozen transfer head must be 32-D")
                heads.append(h); head_records.setdefault("Transfer",{})[foldid]={"sha256":P.sha(p)}
        else:
            heads=[]
            for i in range(5):
                r=head_records[context][i]; p=Eval.checked(root,r); h=joblib.load(p)
                if getattr(h,"n_features_in_",None)!=35: raise ValueError("Frozen context head must be 35-D")
                heads.append(h)
        all_candidates={k:load_asset_cache(k) for k in candidate_names}
        _STATE={"streams":streams,"cand":all_candidates,"best_weight":float(cfg["best_weight"]),"method":method,
                "heads":heads,"fold":fold,"r6":names.index("R6"),"r7":names.index("R7"),
                "c4_90":{s:nms(extra["C4"][s],.9) for s in stems},"best_70":{s:nms(extra["Best"][s],.7) for s in stems}}
        hh={"transfer" if method=="TransferExpanded" else context:{str(i):P.sha(Eval.checked(root,spec["heads"][i])) if method=="TransferExpanded" else head_records[context][i]["sha256"] for i in range(5)}}
        group_expected[version]={**expected_stamp,"source_sha256":dict(source_receipts),"head_sha256":hh}
        meta={**meta0,"source_sha256":dict(source_receipts),"head_sha256":hh,"streams":streams,
              "expected":group_expected[version],"prepared_sha256":meta0["prepared_sha256"],"prepared_receipts":prep_receipts}
        return _STATE,meta

    def compare_subset(pool, recipe_spec, cached, selected):
        fresh=run_predictions(pool,selected,recipe_spec)
        return exact_equal(fresh,cached,selected)

    preflight_path=out/"preflight.json"
    if preflight_path.exists():
        pf=P.read(preflight_path)
        if (pf.get("plan_sha256")!=meta0["plan_sha256"] or pf.get("runner_sha256")!=code_sha["runner"]
                or pf.get("prediction_sha256")!=reuse_receipts or pf.get("source_sha256")!=source_receipts
                or pf.get("head_sha256")!=reuse_heads):
            raise ValueError("8-image replay receipt does not match this plan/runner")
    else:
        gates={}; subset=stems[:8]
        for v in versions:
            rbase,bbase,_=reused(v,"baseline"); rf,bf,_=reused(v,"R45Final"); rb,bb,_=reused(v,"R45Best")
            names=["R45Final","R45Best"]
            state,_=context_state(v,names)
            with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=__import__("multiprocessing").get_context("fork"),initializer=_init_worker) as pool:
                checks={"baseline":compare_subset(pool,{"adds":[]},bbase,subset),
                        "R45Final":compare_subset(pool,{"adds":[("R45Final",4.)]},bf,subset),
                        "R45Best":compare_subset(pool,{"adds":[("R45Best",4.)]},bb,subset)}
            gates[v]={"stems":subset,"prediction_sha256":{"baseline":rbase["prediction_sha256"],"R45Final":rf["prediction_sha256"],"R45Best":rb["prediction_sha256"]},"exact_row_replay":checks}
            if not all(checks.values()): raise ValueError(f"8-image baseline/single replay differs: {v}")
            del state
        atomic(preflight_path,{"schema":"r45-joint-eight-image-gate-v1","plan_sha256":meta0["plan_sha256"],"runner_sha256":code_sha["runner"],
                               "prediction_sha256":reuse_receipts,"source_sha256":source_receipts,"head_sha256":reuse_heads,
                               "images":8,"versions":gates,"exit_code":0})

    def selected_control(v):
        choices=[]
        for name,weight,src in (("R45Final4",4.,reuse/v/"R45Final"),("R45Best4",4.,reuse/v/"R45Best"),
                                ("dual22",4.,out/v/"dual22"),("dual44",8.,out/v/"dual44")):
            if name.startswith("R45"):
                r,_,_=reused(v,name.replace("4","")); m=r["metrics"]
            else:
                r=completed_group(E,P,out,v,name,recipe_sha,group_expected[v])
                if r is None: raise FileNotFoundError(f"Run core stage before selection: {v}/{name}")
                m=r["metrics"]
            choices.append((name,weight,m))
        choices.sort(key=lambda x:(-x[2]["mAP50-95"],x[1],("R45Final4","R45Best4","dual22","dual44").index(x[0])))
        return {"arm":choices[0][0],"added_weight":choices[0][1],"metrics":choices[0][2]}

    active_versions=["V35"] if a.stage=="tau" else versions
    for v in active_versions:
        want=set({"core":{"R45Final","R45Best"},"joint":{"R45Final","R45Best","L1024","A0","B3","bias_actual","biasfix"},
                  "tau":{"R45Final","R45Best","L1024","A0","B3"},"all":required}[a.stage])
        if v not in ("V36","V37"): want -= {"bias_actual","biasfix"}
        state,meta=context_state(v,want)
        base_result,_,_=reused(v,"baseline"); base_metrics=base_result["metrics"]
        single_results={}
        for name in R45_LABELS: single_results[name]=reused(v,name)[0]["metrics"]
        with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=__import__("multiprocessing").get_context("fork"),initializer=_init_worker) as pool:
            core_metrics={}
            if a.stage in ("all","core"):
                for label in ("dual22","dual44"):
                    spec_arm={"adds":R45_ADDS[label],"wbf_iou":.75,"tau":.001}
                    r=compute_arm(pool,E,P,out,v,label,spec_arm,stems,truth,base_metrics,None,meta)
                    core_metrics[label]=r["metrics"]
            if a.stage in ("all","core"):
                for label in ("dual22","dual44"):
                    if label not in core_metrics:
                        core_metrics[label]=completed_group(E,P,out,v,label,recipe_sha,group_expected[v])["metrics"]
                options=[("R45Final4",4.,single_results["R45Final"]),("R45Best4",4.,single_results["R45Best"]),
                         ("dual22",4.,core_metrics["dual22"]),("dual44",8.,core_metrics["dual44"])]
                options.sort(key=lambda x:(-x[2]["mAP50-95"],x[1],("R45Final4","R45Best4","dual22","dual44").index(x[0])))
                sel={"arm":options[0][0],"added_weight":options[0][1],"metrics":options[0][2]}
                sel["tie_break"]="max H600 mAP50-95, then minimum added R45 weight, then Final4,Best4,dual22,dual44"
                out_selection[v]=sel; atomic(out/"selection.json",{"schema":"r45-joint-selection-v1","versions":out_selection})
            else: sel=selected_control(v); out_selection[v]=sel
            if a.stage in ("all","joint"):
                if v not in out_selection: out_selection[v]=selected_control(v); sel=out_selection[v]
                adds=R45_ADDS[sel["arm"]]
                for label,weak in (("Legacy","A0"),("Geo","B3")):
                    pspec={"adds":[*adds,("L1024",1.),(weak,1.)],"tau":.001}
                    compute_arm(pool,E,P,out,v,label,pspec,stems,truth,base_metrics,sel["metrics"],{**meta,"control_arm":sel["arm"]})
                if v in ("V36","V37"):
                    for label,rep in (("GeoActual","bias_actual"),("GeoBiasfix","biasfix")):
                        pspec={"adds":[*adds,("L1024",1.),("B3",1.)],"replace_final":rep,"tau":.001}
                        compute_arm(pool,E,P,out,v,label,pspec,stems,truth,base_metrics,sel["metrics"],{**meta,"control_arm":sel["arm"]})
            if a.stage in ("all","tau") and v=="V35":
                sel=out_selection.get(v) or selected_control(v); adds=R45_ADDS[sel["arm"]]
                tau_r45={"adds":adds,"tau":.05,"compare_to":"selected R45 recipe at tau=.001"}
                compute_arm(pool,E,P,out,v,"Tau005R45",tau_r45,stems,truth,base_metrics,sel["metrics"],{**meta,"control_arm":sel["arm"]})
                joint=[(x,completed_group(E,P,out,v,x,recipe_sha,group_expected[v])) for x in ("Legacy","Geo")]
                joint=[(x,r) for x,r in joint if r]
                if not joint: raise FileNotFoundError("Run joint stage before tau stage")
                joint.sort(key=lambda x:(-x[1]["metrics"]["mAP50-95"],("Legacy","Geo").index(x[0])))
                exact_label,exact_result=joint[0]
                seladds=R45_ADDS[sel["arm"]]
                chosen_weak="A0" if exact_label=="Legacy" else "B3"
                tau_recipe={"adds":[*seladds,("L1024",1.),(chosen_weak,1.)],"tau":.05}
                label="Tau005"+exact_label
                tau_recipe={**tau_recipe,"compare_to":exact_label+" at tau=.001"}
                compute_arm(pool,E,P,out,v,label,tau_recipe,stems,truth,base_metrics,exact_result["metrics"],{**meta,"control_arm":exact_label})
            out_selection[v]=out_selection.get(v) or selected_control(v)
        atomic(out/"selection.json",{"schema":"r45-joint-selection-v1","versions":out_selection})
        del state
        print(f"DONE_VERSION {v} stage={a.stage}",flush=True)
    atomic(out/"stage-complete.json",{"stage":a.stage,"versions":active_versions,"exit_code":0,"finished_unix":time.time()})
    print("DONE",flush=True)

if __name__=="__main__": main()
