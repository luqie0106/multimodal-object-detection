"""R27 Claude: quality-aware rescoring of the frozen V10 top100 (ranking only; coordinates/classes/top100 set unchanged).
Scene-isolated 5-fold OOF HGB, fixed hyper-parameters, no selection on held-out folds.
Controls: M0 cluster-geometry only; M1 = M0 + non-distribution DEIM features; M2 = M1 + native distribution; M3 = M1 + shuffled distribution.
Run on Windows (cwd=repo root, 4 threads)."""
import os, sys, json, time
os.environ["OMP_NUM_THREADS"] = "4"
sys.path.insert(0, ".")
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from r24_data import read, unpack
from r24_refine import metric_record
from r26_a import strict_permutation
from r4b_evaluate import rank_diagnostics, scene_resamples
from r9_validate_cpu import weighted_metrics
from e05_competition_eval import Box

OUT = "runs/research/mmd-r27-claude"
man = read("runs/val/mmd-r26/data/manifest.json")
base = unpack(read("runs/val/mmd-r26/data/baseline.json.gz"))
truth = unpack(read("runs/val/mmd-r26/data/truth.json.gz"))
T = dict(np.load(f"{OUT}/table.npz", allow_pickle=True))
n = len(T["score"])

M0 = ["logit", "n_mem", "wsum", "n_fam", "spread_mean", "spread_max", "min_mem_iou", "mean_mem_iou", "logw", "aspect",
      "band", "rank", "border", "dup", "dup_n", "cat"]
NOND = ["has_deim", "deim_n", "deim_score", "deim_geo_mean", "deim_geo_max", "deim_lqe", "deim_wfrac"]
DIST = ["std_mean", "std_max", "std_e0", "std_e1", "std_e2", "std_e3", "w80_mean", "ent_mean", "conc_mean", "maxp_mean", "logstd_px"]

# shuffled distribution among DEIM-bearing rows: same class x size, cross-scene donor
has = np.where(T["has_deim"] > 0)[0]
recs = [dict(category=int(T["cat"][i]), band=int(T["band"][i]), scene=str(T["scene"][i])) for i in has]
perm = strict_permutation(recs, 20261201)
shuf = {k: T[k].copy() for k in DIST}
for k in DIST:
    shuf[k][has] = T[k][has[perm]]

def matrix(cols, dist=None):
    return np.column_stack([(dist or {}).get(c, T[c]).astype(float) for c in cols])

FEATS = {"M0": matrix(M0), "M1": matrix(M0 + NOND), "M2": matrix(M0 + NOND + DIST), "M3": matrix(M0 + NOND + DIST, shuf)}
cat_idx = M0.index("cat")
y = T["y_target"].astype(float)
scenes = T["scene"].astype(str)
folds = list(GroupKFold(5).split(np.zeros(n), groups=scenes))

def oof(X, target):
    p = np.zeros(n)
    for tr, te in folds:
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=.05, max_depth=4, min_samples_leaf=60,
                                          l2_regularization=1., categorical_features=[cat_idx], random_state=0)
        m.fit(X[tr], target[tr]); p[te] = m.predict(X[te])
    return p

t0 = time.time()
Q, fit_stats = {}, {}
for tname, target in (("target", y), ("iou", T["y_iou"].astype(float))):
    for k, X in FEATS.items():
        Q[(k, tname)] = oof(X, target)
        r2 = 1 - ((target - Q[(k, tname)]) ** 2).sum() / ((target - target.mean()) ** 2).sum()
        fit_stats[f"{k}/{tname}"] = dict(oof_r2=r2, corr=float(np.corrcoef(Q[(k, tname)], target)[0, 1]))
        print(k, tname, fit_stats[f"{k}/{tname}"], round(time.time() - t0), flush=True)

def build(q, lam):
    pred = {s: [] for s in base}
    qc = np.clip(q, .01, 1.)
    new = np.clip(T["score"] ** (1 - lam) * qc ** lam, 1e-6, 1.)
    for s in base:
        pred[s] = list(base[s])
    for i in range(n):
        s = str(T["stem"][i]); j = int(T["idx"][i])
        b = base[s][j]
        pred[s][j] = Box(b.category, b.xywh, float(new[i]))
    return pred

def score_pred(pred):
    sc = metric_record(truth, pred)
    return sc

base_sc = metric_record(truth, base)
assert abs(base_sc["mAP50-95"] - .5846211900083598) < 1e-12
results = {"Identity": dict(mAP=base_sc["mAP50-95"], AP50=base_sc["AP50"], AP90=base_sc["AP90"], AP95=base_sc["AP95"])}
preds = {"Identity": base}
for tname in ("target", "iou"):
    for k in FEATS:
        for lam in (.5, 1.):
            name = f"{k}/{tname}/lam{lam}"
            pr = build(Q[(k, tname)], lam); sc = score_pred(pr)
            preds[name] = pr
            results[name] = dict(mAP=sc["mAP50-95"], dpp=100 * (sc["mAP50-95"] - base_sc["mAP50-95"]), AP50=sc["AP50"], AP75=sc["by_iou"]["0.75"],
                                 AP90=sc["AP90"], AP95=sc["AP95"],
                                 class_dpp={c: 100 * (v["AP50-95"] - base_sc["per_class"][c]["AP50-95"]) for c, v in sc["per_class"].items()})
            print(name, round(results[name]["dpp"], 4), round(time.time() - t0), flush=True)

# paired scene bootstrap for every scored candidate vs Identity and vs matched controls
stems = man["holdout"]
groups = {}
for i, s in enumerate(stems):
    groups.setdefault(man["scenes"][s], []).append(i)
keys = sorted(groups)
draws = [np.ones(len(stems), int), *scene_resamples([groups[s] for s in keys], len(stems), 300)]
tables = {}
for name, pr in preds.items():
    rank, counts, _ = rank_diagnostics(truth, pr, man["dims"])
    tables[name] = weighted_metrics(rank, counts, draws)
def cmp(a, b):
    d = 100 * (tables[a] - tables[b])
    return dict(point_pp=d[0, :5].tolist(), mAP_ci95=np.quantile(d[1:, 0], [.025, .975]).tolist())
stats = {}
for tname in ("target", "iou"):
    for lam in (.5, 1.):
        for a, b in (("M0", "Identity"), ("M1", "Identity"), ("M2", "Identity"), ("M3", "Identity"), ("M2", "M1"), ("M2", "M3"), ("M2", "M0")):
            an = f"{a}/{tname}/lam{lam}"; bn = b if b == "Identity" else f"{b}/{tname}/lam{lam}"
            stats[f"{an} - {bn}"] = cmp(an, bn)
json.dump(dict(fit=fit_stats, results=results, stats=stats, features=dict(M0=M0, NOND=NOND, DIST=DIST),
               note="OOF scene-isolated HGB fixed hyperparams; rank-only; lambda in {.5,1} pre-frozen"),
          open(f"{OUT}/rescore.json", "w"), indent=1, default=float)
print("done", round(time.time() - t0))
