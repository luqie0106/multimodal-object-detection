"""Linux production assembly of the 66 frozen Final60 recipes (docs/evidence/rpsb_final60_pool/production-recipes.json).

Reuses research/r45_production/produce.py (accepted pinned-env pipeline): base loading, R45 Test1000 caches, WBF, quality pool,
all-600 deployment heads, restored Full4 (R34). Stream order follows research/rpsb_final60_pool.py: base streams, context additions
(C3 replaced in place by the family when replace_c3), R45 streams, family streams. No detector inference, no head fitting,
no parameter choice from Test1000. A recipe whose components are missing is recorded as pending and does not block the others.
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
import traceback
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import research.r45_production.produce as P  # noqa: E402  (installs the Linux sha() normalisation)

_S = P._S
F60 = {"RGB": "rgb", "RPSB": "rpsb"}


def predict(task):
    stem, key = task
    from research.r44_production.fusion import make_pool, rerank_pool
    from r9_cpu.d2_rt_duplicates_lib import nms
    S = _S
    case, job, tau, head = S["jobs"][key]
    per, w = list(S["prepared"][stem]), list(S["ww"])

    def family():
        for n, wt in job["family"]:
            per.append(S["cand"][n][stem])
            w.append(float(wt))

    for name, wt in case["additions"].items():
        if name == "C3" and job["replace_c3"]:
            family()
        else:
            per.append(nms(S["native"][name][stem], case["c4_nms"] if name == "C4" else .7))
            w.append(float(wt))
    for n, wt in job["r45"]:
        per.append(S["cand"][n][stem])
        w.append(float(wt))
    if not job["replace_c3"]:
        family()
    fused = P.fuse_tau(per, w, tau)
    pool, kinds = make_pool(fused, nms(S["native"]["C4"][stem], .9), nms(S["native"]["Best"][stem], .7), sum(w), case["best_weight"])
    return stem, rerank_pool(pool, S["prepared"][stem][16], S["prepared"][stem][17], kinds, head, case["method"])


def load_f60(att, stems, inputs):
    import r15_score as Pr
    from r38_r39_evaluate import unpack
    from r9_cpu.d2_rt_duplicates_lib import nms
    out, receipts = {}, {}
    for name, arm in F60.items():
        d = Path(att) / arm / "real"
        if not (d / "report.json").is_file():
            continue
        rep = json.loads((d / "report.json").read_text())
        assert rep["split"] == "Test1000" and rep["images"] == 1000 and rep["image_stems"] == stems, name
        assert rep["arm"] == arm and rep["ir_mode"] == "real" and rep["exit_code"] == 0 and rep["labels_read"] is False, name
        assert rep["final_ema_sha256"] == inputs[name]["checkpoint_sha256"], f"{name}: checkpoint differs from the frozen recipe input"
        assert P.sha(d / "candidates.json.gz") == rep["candidate_sha256"], name
        raw = unpack(Pr.read(d / "candidates.json.gz"))
        out[name] = {s: nms([b for b in raw[s] if b.confidence >= .001], .7) for s in stems}
        receipts[name] = dict(candidate_sha256=rep["candidate_sha256"], checkpoint_sha256=rep["final_ema_sha256"],
                              report_sha256=P.sha(d / "report.json"))
    return out, receipts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--f60-root", type=Path, required=True, help="export attempt dir containing rpsb/real and rgb/real")
    ap.add_argument("--r45-root", type=Path, required=True)
    ap.add_argument("--recipes", default="")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    import joblib
    from r38_round8_production_contracts import read, checked
    from research.r44_production.common import RECIPE, cases
    from make_results_zip import write_archive
    from r24_data import write_predictions
    from r32_cross_package import results_audit
    from r32_production import text

    plan_path = ROOT / "docs/evidence/rpsb_final60_pool/production-recipes.json"
    plan = json.loads(plan_path.read_text())
    by_id = {r["id"]: r for r in plan["recipes"]}
    assert len(by_id) == len(plan["recipes"]) == 66
    base_path = ROOT / "runs/ops/r45-production-20261207/inputs/production_base.json"
    assert P.sha(base_path) == plan["frozen_deployment_base"]["sha256"], "production_base.json differs from the frozen deployment base"
    assert P.sha(ROOT / "research/r44_production/recipes.json") == plan["frozen_recipe_sha256"], "r44 recipes differ from the frozen recipe seal"
    pbase = json.loads(base_path.read_text())
    ids = [i for i in a.recipes.split(",") if i] or list(by_id)
    a.out.mkdir(parents=True, exist_ok=True)

    stems, native, ww, prepared = P.load_base()
    r45, r45_rc = P.load_r45(a.r45_root, stems)
    f60, f60_rc = load_f60(a.f60_root, stems, plan["inputs"])
    cand = {**r45, **f60, "C3": {s: __import__("r9_cpu.d2_rt_duplicates_lib", fromlist=["nms"]).nms(native["C3"][s], .7) for s in stems}}
    _S.update(native=native, ww=ww, prepared=prepared, cand=cand, jobs={})
    print(f"base loaded {time.time() - t0:.0f}s; Final60 caches: {sorted(f60)}", flush=True)
    rcases = cases(read(RECIPE))
    heads = {}

    def head(version):
        h = pbase["versions"][version]["head"]
        if version not in heads:
            heads[version] = joblib.load(checked(ROOT / h["path"], h["sha256"]))
            assert heads[version].n_features_in_ == h["n_features"]
        return heads[version]

    registry_path = a.out / "registry.json"
    registry = json.loads(registry_path.read_text()) if registry_path.exists() else {}
    for rid in ids:
        rec = by_id[rid]
        job = json.loads(json.dumps(rec["job"]))
        need = {n for n, _ in job["r45"] + job["family"]}
        missing = sorted(n for n in need if n not in cand)
        if missing:
            registry[rid] = dict(status="pending-components", id=rid, missing=missing, exit_code=None)
            print(rid, "pending: missing", missing, flush=True)
            continue
        if registry.get(rid, {}).get("status") == "delivered":
            continue
        d = a.out / rid
        try:
            t1 = time.time()
            case = rcases[job["version"]]
            fc = rec["frozen_production_context"]
            assert dict(case["additions"]) == dict(fc["old_additions"]) and case["best_weight"] == fc["best_weight"], rid
            assert rec["deployment_head"]["sha256"] == pbase["versions"][job["version"]]["head"]["sha256"], rid
            total = (sum(ww) + sum(float(w) for w in case["additions"].values()) - (4. if job["replace_c3"] else 0.)
                     + sum(float(w) for _, w in job["r45"]) + sum(float(w) for _, w in job["family"]))
            assert abs(total - rec["production_total_weight_with_restored_Full4"]) < 1e-9, f"{rid}: total weight {total}"
            _S["jobs"][rid] = (case, job, float(job["tau"]), head(job["version"]))
            with mp.get_context("fork").Pool(a.workers, initializer=lambda: __import__("threadpoolctl").threadpool_limits(limits=1)) as pool:
                bank = dict(pool.map(predict, [(s, rid) for s in stems], chunksize=16))
            d.mkdir(exist_ok=True)
            write_archive(bank, d / "results.zip")
            audit = results_audit(d / "results.zip", stems)
            with ZipFile(d / "results.zip") as z:
                assert all(z.read(s + ".txt") == text(bank[s]) for s in stems)
                assert len(z.namelist()) == 1000
            write_predictions(d / "fused_predictions.json.gz", bank)
            entry = dict(status="delivered", exit_code=0, id=rid, h600_mAP50_95=rec["h600_metrics"]["mAP50-95"],
                         delta_pp_vs_matching_frozen=rec["delta_pp_vs_matching_frozen"], job=job,
                         production_total_weight=rec["production_total_weight_with_restored_Full4"],
                         results_sha256=P.sha(d / "results.zip"), results_bytes=(d / "results.zip").stat().st_size,
                         prediction_sha256=P.sha(d / "fused_predictions.json.gz"), head=rec["deployment_head"],
                         full_parent=pbase["full_parent"], r45_candidates=r45_rc, final60_candidates=f60_rc,
                         recipes_sha256=P.sha(plan_path), detector_forwards_in_this_stage=0, test_parameter_selection=False,
                         seconds=time.time() - t1, **audit)
            (d / "manifest.json").write_text(json.dumps(entry, indent=2))
            (d / "exit_code.txt").write_text("0\n")
            registry[rid] = entry
            print(rid, "DELIVERED", entry["results_sha256"][:16], audit["boxes"], "boxes", f'{entry["seconds"]:.0f}s', flush=True)
        except Exception as exc:  # per-recipe failure must not block the batch
            d.mkdir(exist_ok=True)
            (d / "failure.json").write_text(json.dumps(dict(error=repr(exc), traceback=traceback.format_exc()), indent=2))
            (d / "exit_code.txt").write_text("1\n")
            registry[rid] = dict(status="failed", id=rid, error=repr(exc), exit_code=1)
            print(rid, "FAILED", repr(exc), flush=True)
        registry_path.write_text(json.dumps(registry, indent=2))
    registry_path.write_text(json.dumps(registry, indent=2))


if __name__ == "__main__":
    t0 = time.time()
    main()
