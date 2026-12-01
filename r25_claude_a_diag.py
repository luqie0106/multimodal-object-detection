"""R25 Claude: CPU-only diagnostics on R24 A/B predictions. GT is used only for post-hoc diagnosis."""
import gzip, json, os, sys
from pathlib import Path
import numpy as np
os.chdir("C:/Users/96451/projects/mmd"); sys.path.insert(0, ".")
from r9_cpu.util import iou_matrix

DATA = Path("runs/cache/mmd-r24-v1/data")
OUT = Path("runs/research/mmd-r25-claude"); OUT.mkdir(parents=True, exist_ok=True)

def rd(p):
    raw = Path(p).read_bytes()
    return json.loads(gzip.decompress(raw) if str(p).endswith(".gz") else raw)

def xyxy(row):  # packed [cat,cx,cy,w,h,conf]
    return np.array([row[1]-row[3]/2, row[2]-row[4]/2, row[1]+row[3]/2, row[2]+row[4]/2])

man = rd(DATA/"manifest.json")
truth = rd(DATA/"truth.json.gz")
base = rd("runs/val/mmd-r24-a/cases/A-Identity-s23/predictions.json.gz")
stems = man["holdout"]

def load_pred(case):
    return rd(f"runs/val/{case}/predictions.json.gz")

def build():
    """Per-group arrays for H600: option IoUs to bound GT, bound GT, anchor."""
    G = []
    for s in stems:
        recs = rd(DATA/"records"/f"{s}.json")
        gt = truth[s]
        for j, r in enumerate(recs):
            opts = np.asarray(r["options"]); n = len(opts)
            gts = np.asarray([xyxy(g) for g in gt if g[0] == r["category"]]).reshape(-1, 4)
            if len(gts):
                q0 = iou_matrix(opts[:1], gts)[0]
                k = int(q0.argmax()); g = gts[k]; q = iou_matrix(opts, g[None])[:, 0]
                bound = q0.max() > 0
            else:
                q = np.zeros(n); bound = False
            G.append((s, j, r["category"], opts, q, bound))
    return G

G = build()
print("groups", len(G))
Q = np.full((len(G), 9), np.nan)
for i, g in enumerate(G): Q[i, :len(g[4])] = g[4]
nopt = np.array([len(g[4]) for g in G])
bound = np.array([g[5] for g in G])
q0 = Q[:, 0]
res = dict(groups=len(G), bound_groups=int(bound.sum()), options_hist={int(k): int((nopt == k).sum()) for k in np.unique(nopt)})

# real-candidate structure (identity-anchored)
m = q0 >= .5
res["matched_q0_ge_.5"] = int(m.sum())
Qm = Q[m]; nm = nopt[m]
best = np.nanmax(Qm, 1); gain = best - Qm[:, 0]
res["real_group"] = dict(
    identity_best_frac=float((gain <= 1e-9).mean()),
    identity_within_005_of_best=float((gain <= .005).mean()),
    best_gain_mean=float(gain.mean()), best_gain_median=float(np.median(gain)),
    mean_member_minus_identity=float(np.nanmean([np.mean(Qm[i, 1:nm[i]] - Qm[i, 0]) for i in range(len(Qm)) if nm[i] > 1])),
    frac_member_better_than_identity=float(np.nanmean([np.mean(Qm[i, 1:nm[i]] > Qm[i, 0]) for i in range(len(Qm)) if nm[i] > 1])),
    q0_quantiles={str(p): float(np.quantile(Qm[:, 0], p)) for p in (.1, .25, .5, .75, .9)},
    option_q_std_within_group_median=float(np.median(np.nanstd(Qm, 1))),
)

# selection analysis
def choice_index(case):
    pred = load_pred(case); idx = []; k = 0
    for s in stems:
        for j, r in enumerate(rd(DATA/"records"/f"{s}.json")):
            pass
    return None

cache_opts = {}
def chosen(case):
    pred = load_pred(case)
    out = np.zeros(len(G), int); k = 0
    for s in stems:
        for j, p in enumerate(pred[s]):
            g = G[k]; assert g[0] == s and g[1] == j
            d = np.abs(g[3] - xyxy(p)).sum(1)
            out[k] = int(d.argmin()); assert d.min() < 1e-5, (case, s, j, d.min())
            k += 1
    return out

sel = {}
for mode in ("G", "I", "GI", "GI-shuffle"):
    c = chosen(f"mmd-r24-a/cases/A-{mode}-s23")
    ch = Q[np.arange(len(G)), c]
    d = ch - q0
    mm = m
    ident = (c == 0)
    rank = np.array([(np.nansum(Q[i, :nopt[i]] > ch[i] + 1e-12)) for i in range(len(G))])
    entry = dict(
        identity_frac_all=float(ident.mean()), identity_frac_matched=float(ident[mm].mean()),
        chosen_index_hist={int(k): int(v) for k, v in zip(*np.unique(c, return_counts=True))},
        matched=dict(
            improved=int((d[mm] > 1e-6).sum()), worsened=int((d[mm] < -1e-6).sum()), unchanged=int((np.abs(d[mm]) <= 1e-6).sum()),
            mean_iou_gain=float(d[mm].mean()), sum_iou_gain=float(d[mm].sum()),
            mean_gain_when_improved=float(d[mm][d[mm] > 1e-6].mean()), mean_loss_when_worsened=float(d[mm][d[mm] < -1e-6].mean()),
            true_rank_of_chosen_mean=float(rank[mm].mean()), true_rank_of_chosen_hist={int(k): int(v) for k, v in zip(*np.unique(rank[mm], return_counts=True))},
            random_expected_rank=float(np.mean([(nopt[i] - 1) / 2 for i in np.where(mm)[0]])),
        ),
    )
    # threshold crossings (matched at identity or after)
    cross = {}
    for t in (.5, .75, .9, .95):
        b, a = q0 >= t, ch >= t
        cross[str(t)] = dict(before=int(b.sum()), after=int(a.sum()), lost=int((b & ~a).sum()), gained=int((~b & a).sum()))
    entry["crossings_all_groups"] = cross
    # losses by cause (matched groups)
    gain_avail = best - Qm[:, 0]
    imp_avail = gain_avail > .01
    chm = ident[mm]
    entry["loss_decomposition_matched"] = dict(
        improvable_groups=int(imp_avail.sum()),
        improvable_missed_identity_kept=int((imp_avail & chm).sum()),
        improvable_replaced_by_better=int((imp_avail & ~chm & (d[mm] > 1e-6)).sum()),
        improvable_replaced_by_worse=int((imp_avail & ~chm & (d[mm] < -1e-6)).sum()),
        unimprovable_groups=int((~imp_avail).sum()),
        unimprovable_replaced_worse=int((~imp_avail & ~chm & (d[mm] < -1e-6)).sum()),
        sum_gain_captured=float(d[mm][d[mm] > 0].sum()), sum_loss_incurred=float(d[mm][d[mm] < 0].sum()), sum_best_possible=float(gain_avail.sum()),
    )
    sel[mode] = entry
res["A"] = sel
json.dump(res, open(OUT/"a_selection.json", "w"), indent=1)
print(json.dumps(res, indent=1))
np.save(OUT/"Q_h600.npy", Q.astype(np.float32))
