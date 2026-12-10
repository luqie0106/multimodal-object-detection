"""ECDet2 production assembly on the frozen Final60/R45 production framework (Test1000, no head fits, no weight search).

Modes:  --freeze  : build frozen-plan.json from the ECDet evidence (production-recipes.json, results.json); reads no Test1000.
        (default) : verify the frozen plan SHA, load the shared ECDet raw Top300 cache once, and for every recipe
                    1) rebuild the matching ECDet-free control and require byte equality with the already delivered results.zip,
                    2) build the ECDet2 recipe (stream order = frozen base, context additions, R45, then family list incl. ECDet),
                    3) validate/audit/hash. A control mismatch fails that recipe closed.
"""
import argparse, json, multiprocessing as mp, sys, time, traceback
from pathlib import Path
from zipfile import ZipFile

import research.rpsb_final60_production.produce as F  # noqa: E402  (repo root must be on PYTHONPATH)
ROOT = F.ROOT
P = F.P

MAIN = [("V37-dual22-familyRGB4-ECDet2", "V37-dual22-familyRGB4", "final60:V37-dual22-familyRGB4"),
        ("V36-dual22-addRGB2-ECDet2", "V36-dual22-addRGB2", "final60:V36-dual22-addRGB2")]
P5 = [("P2", "V38-dual22-control-ECDet2", "R45J-P2"), ("P3", "V36-Final4-control-ECDet2", "R45J-P3"),
      ("P4", "V36-Best4-control-ECDet2", "R45J-P4"), ("P13", "V38-dual44-control-ECDet2", "R45J-P13"),
      ("P23", "V35-tau05-control-ECDet2", "R45J-P23")]
DELIV = {"final60": "runs/ops/rpsb-final60-production-20261208/delivery", "R45J": "runs/ops/r45-production-20261207/delivery"}


def delivered(ref):
    kind, _, name = ref.partition(":") if ":" in ref else ("R45J", "", ref)
    return ROOT / DELIV[kind] / name / "results.zip"


def freeze(a):
    ev = a.evidence
    rec = json.loads((ev / "production-recipes.json").read_text())
    res = json.loads((ev / "results.json").read_text())
    res = res.get("results", res)
    by = {r["id"]: r for r in rec["recipes"]}
    items = []
    for rid, ctrl, ref in MAIN:
        r = by[rid]
        items.append(dict(name=rid, source_id=rid, job=r["job"], control_ref=ref, expected_total=r["production_total_weight"],
                          deployment_head=r["deployment_head"], h600_mAP50_95=r["metrics"]["mAP50-95"]))
    for pname, sid, ref in P5:
        j = res[sid]
        items.append(dict(name=f"{pname}+ECDet2", source_id=sid, job={k: j["job"][k] for k in ("version", "r45", "tau", "family", "replace_c3")},
                          control_ref=ref, expected_total=j["wbf_total_weight"] + 4.0, deployment_head=None,
                          h600_mAP50_95=j["metrics"]["mAP50-95"]))
    keys = [json.dumps([i["job"]["version"], i["job"]["r45"], i["job"]["tau"], i["job"]["family"]]) for i in items]
    assert len(set(keys)) == len(keys), "equivalent duplicate recipes"
    for i in items:
        assert i["job"]["family"][-1] == ["ECDet", 2.0] and i["job"]["replace_c3"] is False, i["name"]
    plan = dict(schema="ecdet-production-frozen-plan-v1", items=items,
                protocol=dict(ecdet_input="raw Top300 -> conf>=.001 -> class-aware NMS .70, no Top100 before WBF", wbf=dict(iou=.75, conf="avg"),
                              final="make_pool/rerank_pool, quality NMS .90, Top100, restored Full4 (R34), frozen all-600 deployment heads"),
                inputs_sha256={"production-recipes.json": P.sha(ev / "production-recipes.json"), "results.json": P.sha(ev / "results.json")},
                test1000_read=False, head_fits=0, weight_search=0)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "frozen-plan.json").write_text(json.dumps(plan, indent=1))
    print(P.sha(a.out / "frozen-plan.json"), len(items), "recipes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--evidence", type=Path)
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--plan-sha256")
    ap.add_argument("--ecdet-root", type=Path)
    ap.add_argument("--f60-root", type=Path)
    ap.add_argument("--r45-root", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.freeze:
        return freeze(a)
    t0 = time.time()
    import joblib
    from r38_round8_production_contracts import read, checked
    from research.r44_production.common import RECIPE, cases
    from make_results_zip import write_archive
    from r24_data import write_predictions
    from r32_cross_package import results_audit
    from r32_production import text
    from r9_cpu.d2_rt_duplicates_lib import nms
    import r15_score as Pr
    from r38_r39_evaluate import unpack

    planp = a.out / "frozen-plan.json"
    assert P.sha(planp) == a.plan_sha256, "frozen plan changed"
    plan = json.loads(planp.read_text())
    fplan = json.loads((ROOT / "docs/evidence/rpsb_final60_pool/production-recipes.json").read_text())
    base_path = ROOT / "runs/ops/r45-production-20261207/inputs/production_base.json"
    assert P.sha(base_path) == fplan["frozen_deployment_base"]["sha256"]
    assert P.sha(ROOT / "research/r44_production/recipes.json") == fplan["frozen_recipe_sha256"]
    pbase = json.loads(base_path.read_text())
    stems, native, ww, prepared = P.load_base()
    r45, r45_rc = P.load_r45(a.r45_root, stems)
    f60, f60_rc = F.load_f60(a.f60_root, stems, fplan["inputs"])
    assert "RGB" in f60
    d = a.ecdet_root
    rep = json.loads((d / "report.json").read_text())
    assert rep["split"] == "Test1000" and rep["images"] == 1000 and rep["image_stems"] == stems and rep["exit_code"] == 0
    assert rep["labels_read"] is False and rep["ema_used"] is True and rep["ema_updates"] == 35000
    assert rep["checkpoint_sha256"] == "3359122db844dfe45df396a72304b51831f56e6c7722b888bd6e5a176f0ece4b"
    assert P.sha(d / "candidates.json.gz") == rep["candidate_sha256"]
    raw = unpack(Pr.read(d / "candidates.json.gz"))
    assert set(raw) == set(stems) and all(len(v) <= 300 for v in raw.values())
    ecd = {s: nms([b for b in raw[s] if b.confidence >= .001], .7) for s in stems}
    cand = {**r45, **f60, "ECDet": ecd, "C3": {s: nms(native["C3"][s], .7) for s in stems}}
    ecdet_rc = dict(candidate_sha256=rep["candidate_sha256"], checkpoint_sha256=rep["checkpoint_sha256"], report_sha256=P.sha(d / "report.json"),
                    nms70_rows=sum(map(len, ecd.values())))
    F._S.update(native=native, ww=ww, prepared=prepared, cand=cand, jobs={})
    rcases = cases(read(RECIPE))
    heads = {}

    def head(v):
        h = pbase["versions"][v]["head"]
        if v not in heads:
            heads[v] = joblib.load(checked(ROOT / h["path"], h["sha256"]))
            assert heads[v].n_features_in_ == h["n_features"]
        return heads[v]

    def build(key, job):
        case = rcases[job["version"]]
        F._S["jobs"][key] = (case, job, float(job["tau"]), head(job["version"]))
        total = sum(ww) + sum(float(w) for w in case["additions"].values()) + sum(float(w) for _, w in job["r45"]) + sum(float(w) for _, w in job["family"])
        if a.workers <= 1:  # in-process, no fork: avoids copy-on-write duplication of the candidate banks (attempt 02 OOM)
            from threadpoolctl import threadpool_limits
            with threadpool_limits(limits=1):
                out = dict(F.predict((s, key)) for s in stems)
        else:
            with mp.get_context("fork").Pool(a.workers, initializer=lambda: __import__("threadpoolctl").threadpool_limits(limits=1)) as pool:
                out = dict(pool.map(F.predict, [(s, key) for s in stems], chunksize=16))
        import resource
        print(f"  built {key} maxrss_self={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f}GiB", flush=True)
        return out, total

    print(f"base+caches loaded {time.time() - t0:.0f}s", flush=True)
    reg_path = a.out / "registry.json"
    registry = json.loads(reg_path.read_text()) if reg_path.exists() else {}
    for it in plan["items"]:
        name, job = it["name"], json.loads(json.dumps(it["job"]))
        if registry.get(name, {}).get("status") == "delivered":
            continue
        od = a.out / name
        try:
            od.mkdir(exist_ok=True)
            t1 = time.time()
            cjob = json.loads(json.dumps(job))
            cjob["family"] = [f for f in cjob["family"] if f[0] != "ECDet"]
            cbank, ctotal = build("c:" + name, cjob)
            write_archive(cbank, od / "control.zip")
            ref = delivered(it["control_ref"])
            with ZipFile(od / "control.zip") as x, ZipFile(ref) as y:
                same = set(x.namelist()) == set(y.namelist()) and all(x.read(n) == y.read(n) for n in x.namelist())
            ctrl = dict(control_ref=str(ref.relative_to(ROOT)), control_byte_identical=same, control_sha256=P.sha(od / "control.zip"), reference_sha256=P.sha(ref))
            if not same:
                raise RuntimeError(f"ECDet-free control differs from delivered {ref}")
            bank, total = build(name, job)
            assert abs(total - it["expected_total"]) < 1e-9, f"{name}: total {total} != {it['expected_total']}"  # base ww already includes restored Full4 (R34, last slot)
            if it["deployment_head"]:
                hh = pbase["versions"][job["version"]]["head"]
                assert hh["sha256"] == it["deployment_head"]["sha256"], name
            write_archive(bank, od / "results.zip")
            audit = results_audit(od / "results.zip", stems)
            with ZipFile(od / "results.zip") as z:
                assert all(z.read(s + ".txt") == text(bank[s]) for s in stems) and len(z.namelist()) == 1000
            assert sum(1 for s in stems if bank[s] != cbank[s]) > 0 and all(len(bank[s]) <= 100 for s in stems)
            write_predictions(od / "fused_predictions.json.gz", bank)
            (od / "control.zip").unlink()
            entry = dict(status="delivered", exit_code=0, id=name, source_id=it["source_id"], job=job, version=job["version"], tau=job["tau"],
                         members=dict(base_streams=len(ww), base_weights=list(ww), context_additions=dict(rcases[job["version"]]["additions"]),
                                      r45=job["r45"], family=job["family"]),
                         production_total_weight=total, full4_in_base=(ww[-1] == 4.0 and len(ww) == 20), expected_total_weight=it["expected_total"], h600_proxy_mAP50_95=it["h600_mAP50_95"],
                         results_sha256=P.sha(od / "results.zip"), results_bytes=(od / "results.zip").stat().st_size,
                         prediction_sha256=P.sha(od / "fused_predictions.json.gz"), head=pbase["versions"][job["version"]]["head"],
                         full_parent=pbase["full_parent"], control=ctrl, ecdet=ecdet_rc, r45_candidates=r45_rc, final60_candidates=f60_rc,
                         frozen_plan_sha256=a.plan_sha256, detector_forwards_in_this_stage=0, test_parameter_selection=False,
                         seconds=time.time() - t1, **audit)
            (od / "manifest.json").write_text(json.dumps(entry, indent=2))
            (od / "exit_code.txt").write_text("0\n")
            registry[name] = entry
            print(name, "DELIVERED", entry["results_sha256"][:16], audit["boxes"], "boxes", f"{entry['seconds']:.0f}s", flush=True)
        except Exception as exc:
            (od / "failure.json").write_text(json.dumps(dict(error=repr(exc), traceback=traceback.format_exc()), indent=2))
            (od / "exit_code.txt").write_text("1\n")
            registry[name] = dict(status="failed", id=name, error=repr(exc), exit_code=1)
            print(name, "FAILED", repr(exc), flush=True)
        reg_path.write_text(json.dumps(registry, indent=2))
    sys.exit(0 if all(v.get("status") == "delivered" for v in registry.values()) and len(registry) == len(plan["items"]) else 1)


if __name__ == "__main__":
    main()
