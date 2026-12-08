"""R25 Claude: CPU diagnostics (run on tianxuan). GT is used ONLY for post-hoc diagnosis / linear-probe
feasibility on H600; nothing here selects a production recipe. Linear probes use scene-grouped OOF."""
import gzip, hashlib, json, os, sys, glob
from pathlib import Path
import numpy as np
os.chdir("C:/Users/96451/projects/mmd"); sys.path.insert(0, ".")
import torch
from r9_cpu.util import iou_matrix
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold

DATA = Path("runs/cache/mmd-r24-v1/data")
OUT = Path("runs/research/mmd-r25-claude"); OUT.mkdir(parents=True, exist_ok=True)
rd = lambda p: json.loads(gzip.decompress(Path(p).read_bytes()) if str(p).endswith(".gz") else Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
xyxy = lambda r: np.array([r[1]-r[3]/2, r[2]-r[4]/2, r[1]+r[3]/2, r[2]+r[4]/2])

man = rd(DATA/"manifest.json"); truth = rd(DATA/"truth.json.gz"); stems = man["holdout"]
res = {}

# ---------------------------------------------------------------- 1. real groups with GT binding
rows = []  # per group
for s in stems:
    for j, r in enumerate(rd(DATA/"records"/f"{s}.json")):
        opts = np.asarray(r["options"]); gts = np.asarray([xyxy(g) for g in truth[s] if g[0] == r["category"]]).reshape(-1, 4)
        gt = None; q = np.zeros(len(opts))
        if len(gts):
            q0 = iou_matrix(opts[:1], gts)[0]
            if q0.max() > 0:
                gt = gts[int(q0.argmax())]; q = iou_matrix(opts, gt[None])[:, 0]
        rows.append(dict(stem=s, scene=r["scene"], j=j, cat=r["category"], opts=opts, gt=gt, q=q))
match = np.array([r["gt"] is not None and r["q"][0] >= .5 for r in rows])
print("groups", len(rows), "matched", int(match.sum()), flush=True)

# ---------------------------------------------------------------- 2. real vs synthetic distribution
def stats_from(group_list, name):
    qa = np.array([g["q"][0] for g in group_list])
    gain = np.array([g["q"].max()-g["q"][0] for g in group_list])
    mem = np.array([np.mean(g["q"][1:]-g["q"][0]) for g in group_list if len(g["q"]) > 1])
    fm = np.array([np.mean(g["q"][1:] > g["q"][0]) for g in group_list if len(g["q"]) > 1])
    spread = np.array([np.std(g["q"]) for g in group_list])
    nopt = np.array([len(g["q"]) for g in group_list])
    rel = []
    for g in group_list:
        a = g["opts"][0]; wh = np.tile(np.maximum(a[2:]-a[:2], 1e-9), 2); rel.append(np.abs((g["gt"]-a)/wh))
    rel = np.array(rel)
    return dict(n=len(group_list), n_options_mean=float(nopt.mean()), anchor_iou_mean=float(qa.mean()),
                anchor_iou_q={str(p): float(np.quantile(qa, p)) for p in (.1, .25, .5, .75, .9)},
                identity_best_frac=float((gain <= 1e-9).mean()), best_gain_mean=float(gain.mean()),
                member_minus_anchor_mean=float(mem.mean()), frac_member_better=float(fm.mean()),
                within_group_q_std_median=float(np.median(spread)),
                anchor_edge_abs_rel_resid_median=float(np.median(rel)), anchor_edge_abs_rel_resid_mean=float(rel.mean()),
                frac_edges_abs_resid_gt_005=float((rel > .05).mean()))
real = [r for r, m in zip(rows, match) if m]
res["real_matched"] = stats_from(real, "real")
# by anchor IoU bin (identity prior strength)
bins = {}
for lo, hi in ((.5, .7), (.7, .8), (.8, .9), (.9, .95), (.95, 1.01)):
    g = [r for r in real if lo <= r["q"][0] < hi and len(r["q"]) > 1]
    if g:
        d = np.array([r["q"].max()-r["q"][0] for r in g]); mem = np.array([np.mean(r["q"][1:]-r["q"][0]) for r in g])
        bins[f"{lo}-{hi}"] = dict(n=len(g), identity_best_frac=float((d <= 1e-9).mean()), best_gain=float(d.mean()), member_minus_anchor=float(mem.mean()))
res["real_by_anchor_iou_bin"] = bins

train = [s for s in man["train"] if man["partition"][s] == "train"]
syn = []
for s in train:
    for r in rd(DATA/"records"/f"{s}.json"):
        if r.get("kind") == "positive":
            syn.append(dict(opts=np.asarray(r["options"]), gt=np.asarray(r["target"]), q=np.asarray(r["quality"])))
syn = [g for g in syn if g["q"][0] >= .5]
res["synthetic_positive_anchor_ge_.5"] = stats_from(syn, "syn")
print("dist done", flush=True)

# ---------------------------------------------------------------- 3. B residual diagnostics (pred vs needed)
def need_and_pred(case):
    pred = rd(f"runs/val/{case}/predictions.json.gz"); out = []; k = 0
    for s in stems:
        for j, p in enumerate(pred[s]):
            g = rows[k]; k += 1
            if g["gt"] is None or g["q"][0] < .5: continue
            a = g["opts"][0]; wh = np.tile(np.maximum(a[2:]-a[:2], 1e-9), 2)
            out.append(((xyxy(p)-a)/wh, (g["gt"]-a)/wh, a, g["gt"], xyxy(p)))
    return out
B = {}
for mode in ("G", "I", "GI", "GI-shuffle"):
    o = need_and_pred(f"mmd-r24-b/cases/B-{mode}-s23")
    pr = np.array([x[0] for x in o]); nd = np.clip(np.array([x[1] for x in o]), -.25, .25)
    big = np.abs(nd) > .01
    slope = float((pr*nd).sum()/max((pr*pr).sum(), 1e-12))
    qa = np.array([iou_matrix(x[2][None], x[3][None])[0, 0] for x in o]); qp = np.array([iou_matrix(x[4][None], x[3][None])[0, 0] for x in o])
    B[mode] = dict(n_matched=len(o), corr=float(np.corrcoef(pr.ravel(), nd.ravel())[0, 1]),
                   sign_acc_need_gt_01=float((np.sign(pr[big]) == np.sign(nd[big])).mean()),
                   mean_abs_pred=float(np.abs(pr).mean()), mean_abs_need=float(np.abs(nd).mean()),
                   frac_abs_pred_lt_002=float((np.abs(pr) < .002).mean()),
                   ols_slope_need_on_pred=slope, pred_mean_signed=pr.mean(0).tolist(), need_mean_signed=nd.mean(0).tolist(),
                   iou_gain_mean=float((qp-qa).mean()), improved=int((qp-qa > 1e-6).sum()), worsened=int((qp-qa < -1e-6).sum()))
res["B_pred_vs_need"] = B
# capacity oracle (GT; diagnostic): if the exact residual were applied but clipped to the B bound (+-.05 wh)
o = need_and_pred("mmd-r24-b/cases/B-GI-s23"); nd = np.array([x[1] for x in o]); a = np.array([x[2] for x in o]); gt = np.array([x[3] for x in o])
wh = np.tile(np.maximum(a[:, 2:]-a[:, :2], 1e-9), 2)
def iou_pairs(p, g):
    return np.array([iou_matrix(p[i][None], g[i][None])[0, 0] for i in range(len(p))])
q0 = iou_pairs(a, gt)
cap = {"q0_mean": float(q0.mean())}
for bound in (.05, .1, 1.0):
    p = a + np.clip(nd, -bound, bound)*wh; qb = iou_pairs(p, gt); cap[f"exact_clipped_{bound}"] = dict(iou_mean=float(qb.mean()), ge_90=int((qb >= .9).sum()), ge_95=int((qb >= .95).sum()))
cap["frac_groups_any_edge_need_gt_05"] = float((np.abs(nd).max(1) > .05).mean())
cap["q0_ge_.9"] = int((q0 >= .9).sum()); cap["q0_ge_.95"] = int((q0 >= .95).sum())
res["B_capacity_oracle_GT"] = cap
print("B diag done", flush=True)

# ---------------------------------------------------------------- 4. frozen-feature linear probes (GT labels, H600, scene OOF)
def feature_dir(arch, idx_sha):
    for d in glob.glob(f"runs/cache/mmd-r24-v1/data-features-{arch}/*/"):
        if sha(Path(d)/"index.json") == idx_sha: return Path(d)
    raise FileNotFoundError(arch)
dirA = feature_dir("A", "7af6f9528576fcae07d5008266297cb02f2b30e732b5248260227c1bc6d0ad9f")
dirB = feature_dir("B", "d0239e62744af8e8277d9136ee0b58f5f0871f41d530714dc583b5064735151f")
VA, VB, GA = [], [], []   # matched groups only
k = 0; midx = []
for s in stems:
    nrec = len(rd(DATA/"records"/f"{s}.json"))
    sel = [i for i in range(nrec) if match[k+i]]
    if sel:
        pa = torch.load(dirA/f"{s}.pt", map_location="cpu", weights_only=False); pb = torch.load(dirB/f"{s}.pt", map_location="cpu", weights_only=False)
        for i in sel:
            VA.append(pa["visual"][i].float().numpy()); VB.append(pb["visual"][i].float().numpy())
    k += nrec
M = [r for r, m in zip(rows, match) if m]
assert len(VA) == len(M)
scenes = np.array([r["scene"] for r in M]); folds = list(GroupKFold(5).split(np.zeros(len(M)), groups=scenes))
rng = np.random.default_rng(20261201)

def ridge_oof(X, y):
    pred = np.zeros_like(y)
    for tr, te in folds:
        mu, sd = X[tr].mean(0), X[tr].std(0)+1e-6
        m = RidgeCV(alphas=(1e2, 1e3, 1e4, 1e5)).fit((X[tr]-mu)/sd, y[tr]); pred[te] = np.asarray(m.predict((X[te]-mu)/sd)).reshape(pred[te].shape)
    return pred
def r2(y, p): return float(1-((y-p)**2).sum()/((y-y.mean(0))**2).sum())

def gfeat(r):  # detector-context geometry (GT-free): size/class + member offset summary
    a = r["opts"][0]; wh = np.maximum(a[2:]-a[:2], 1e-9); m = (r["opts"][1:]-a)/np.tile(wh, 2)
    f = [np.log1p(wh*1000), np.eye(12)[r["cat"]], [len(m)]]
    f += [m.mean(0), m.std(0)] if len(m) else [np.zeros(4), np.zeros(4)]
    return np.concatenate([np.ravel(x) for x in f])
GF = np.array([gfeat(r) for r in M])

# --- B: per-edge needed residual
NEED = np.clip(np.array([(r["gt"]-r["opts"][0])/np.tile(np.maximum(r["opts"][0][2:]-r["opts"][0][:2], 1e-9), 2) for r in M]), -.25, .25)
probeB = {}
perm = rng.permutation(len(M))
for name, fn in (("G", lambda e: GF), ("V", lambda e: np.stack([v[e].ravel() for v in VB])), ("V+G", lambda e: np.c_[np.stack([v[e].ravel() for v in VB]), GF]),
                 ("Vshuf+G", lambda e: np.c_[np.stack([v[e].ravel() for v in VB])[perm], GF])):
    P = np.zeros_like(NEED)
    for e in range(4): P[:, e] = ridge_oof(fn(e), NEED[:, e:e+1])[:, 0]
    sizeband = np.array([0 if np.sqrt(np.prod((r["opts"][0][2:]-r["opts"][0][:2])*np.array([1920, 1080])))<32 else 1 for r in M])
    probeB[name] = dict(R2_pooled=r2(NEED, P), R2_per_edge=[r2(NEED[:, e:e+1], P[:, e:e+1]) for e in range(4)],
                        corr=float(np.corrcoef(P.ravel(), NEED.ravel())[0, 1]), sign_acc_need_gt_01=float((np.sign(P)[np.abs(NEED) > .01] == np.sign(NEED)[np.abs(NEED) > .01]).mean()))
    print("B probe", name, probeB[name]["R2_pooled"], flush=True)
res["B_linear_probe_scene_OOF"] = probeB

# --- A: within-group option ranking (demeaned), pairs with |dq|>.02
def pair_acc(score_list, q_list):
    hit = tot = 0
    for s, q in zip(score_list, q_list):
        n = len(q)
        for i in range(n):
            for j in range(i+1, n):
                if abs(q[i]-q[j]) > .02:
                    tot += 1; hit += int((s[i]-s[j])*(q[i]-q[j]) > 0)
    return hit/max(tot, 1), tot
qlist = [r["q"] for r in M]; nlist = [len(q) for q in qlist]
def flat(f): return np.concatenate([f(i) for i in range(len(M))])
def demean(x): return x-x.mean(0, keepdims=True)
Vflat = lambda i: demean(VA[i][:nlist[i]].reshape(nlist[i], -1))
Gflat = lambda i: demean(np.c_[(M[i]["opts"]-M[i]["opts"][0])/np.tile(np.maximum(M[i]["opts"][0][2:]-M[i]["opts"][0][:2], 1e-9), 2)])
Y = np.concatenate([q-q.mean() for q in qlist]); gid = np.concatenate([[i]*n for i, n in enumerate(nlist)])
def ridge_oof_opt(X):
    pred = np.zeros(len(Y))
    for tr, te in folds:
        trm = np.isin(gid, tr); tem = np.isin(gid, te)
        mu, sd = X[trm].mean(0), X[trm].std(0)+1e-6
        m = RidgeCV(alphas=(1e1, 1e2, 1e3, 1e4)).fit((X[trm]-mu)/sd, Y[trm]); pred[tem] = m.predict((X[tem]-mu)/sd)
    return pred
def split(p): return np.split(p, np.cumsum(nlist)[:-1])
XV, XG = flat(Vflat), flat(Gflat)
# donor shuffle: permute visual among groups with same option count
vs = [None]*len(M)
for n in set(nlist):
    ids = [i for i, m in enumerate(nlist) if m == n]; pm = rng.permutation(ids)
    for i, d in zip(ids, pm): vs[i] = Vflat(d)
XVs = np.concatenate(vs)
# centrality baseline: -L1 distance to coordinate-wise median of the group's options (no image, no GT)
cent = [-np.abs(M[i]["opts"][:nlist[i]]-np.median(M[i]["opts"][:nlist[i]], 0)).sum(1) for i in range(len(M))]
probeA = {"identity_prior_option0": pair_acc([-np.arange(n) for n in nlist], qlist), "centrality_median": pair_acc(cent, qlist)}
for name, X in (("G", XG), ("V", XV), ("V+G", np.c_[XV, XG]), ("Vshuf+G", np.c_[XVs, XG])):
    probeA[name] = pair_acc(split(ridge_oof_opt(X)), qlist)
    print("A probe", name, probeA[name], flush=True)
res["A_pairwise_rank_acc_scene_OOF(acc,pairs)"] = {k: [float(v[0]), int(v[1])] for k, v in probeA.items()}
json.dump(res, open(OUT/"r25_claude_diag.json", "w"), indent=1)
print("RESULT_JSON_BEGIN"); print(json.dumps(res)); print("RESULT_JSON_END")
