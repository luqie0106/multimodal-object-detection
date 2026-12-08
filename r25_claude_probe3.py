"""R25 Claude probe3 (tianxuan CPU): do the saved R24 heads work in-domain (synthetic internal-val) vs real H600 groups?
Uses frozen model.pt + cached features. GT only for post-hoc diagnosis."""
import gzip, hashlib, json, os, sys, glob
from pathlib import Path
import numpy as np
os.chdir("C:/Users/96451/projects/mmd"); sys.path.insert(0, ".")
import torch
from r9_cpu.util import iou_matrix
from r24_model import Head

DATA = Path("runs/cache/mmd-r24-v1/data")
rd = lambda p: json.loads(gzip.decompress(Path(p).read_bytes()) if str(p).endswith(".gz") else Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
xyxy = lambda r: np.array([r[1]-r[3]/2, r[2]-r[4]/2, r[1]+r[3]/2, r[2]+r[4]/2])
print("windows data manifest sha", sha(DATA/"manifest.json"), flush=True)
man = rd(DATA/"manifest.json"); truth = rd(DATA/"truth.json.gz")
cfg = man["config"]; BOUND = cfg["residual_bound"]
def fdir(arch, h):
    for d in glob.glob(f"runs/cache/mmd-r24-v1/data-features-{arch}/*/"):
        if sha(Path(d)/"index.json") == h: return Path(d)
dirs = {"A": fdir("A", "7af6f9528576fcae07d5008266297cb02f2b30e732b5248260227c1bc6d0ad9f"), "B": fdir("B", "d0239e62744af8e8277d9136ee0b58f5f0871f41d530714dc583b5064735151f")}
val_stems = [s for s in man["train"] if man["partition"][s] == "val"]

def load(arch, stems):
    out = []
    for s in stems:
        p = torch.load(dirs[arch]/f"{s}.pt", map_location="cpu", weights_only=False); out.append((s, p))
    return out
def heads(arch, mode):
    ck = torch.load(f"runs/val/mmd-r24-{arch.lower()}/cases/{arch}-{mode}-s23/model.pt", map_location="cpu", weights_only=False)
    h = Head(arch, mode); h.load_state_dict(ck["model"]); h.eval(); return h, ck["epoch"]

def pair_acc(S, Q, mask):
    hit = tot = 0
    for s, q, m in zip(S, Q, mask):
        n = int(m.sum()); s, q = s[:n], q[:n]
        d = q[:, None]-q[None]; sc = s[:, None]-s[None]; sel = np.triu(np.abs(d) > .02, 1)
        tot += sel.sum(); hit += ((d*sc > 0) & sel).sum()
    return float(hit/max(tot, 1)), int(tot)

res = {"val_stems": len(val_stems)}
# ---------------- A: synthetic val (positives) vs real H600 matched
Aval = load("A", val_stems)
def a_collect(shards, real):
    V, G, Q, Mk, O = [], [], [], [], []
    for s, p in shards:
        pos = p["positive"].numpy() if not real else None
        if real:
            recs = rd(DATA/"records"/f"{s}.json"); gts = None
            idx = []
            for j, r in enumerate(recs):
                opts = np.asarray(r["options"]); g = np.asarray([xyxy(x) for x in truth[s] if x[0] == r["category"]]).reshape(-1, 4)
                if not len(g): continue
                q0 = iou_matrix(opts[:1], g)[0]
                if q0.max() < .5: continue
                gt = g[int(q0.argmax())]; q = iou_matrix(opts, gt[None])[:, 0]
                idx.append(j); qq = np.zeros(9, np.float32); qq[:len(q)] = q; Q.append(qq)
            idx = np.array(idx, int)
            if not len(idx): continue
        else:
            idx = np.where(pos & (p["quality"][:, 0].numpy() >= .5))[0]
            for j in idx: Q.append(p["quality"][j].numpy())
        V.append(p["visual"][idx]); G.append(p["geo"][idx]); Mk.append(p["mask"][idx])
    return torch.cat(V), torch.cat(G), np.array(Q), torch.cat(Mk).numpy()
Aval_d = a_collect(Aval, False); print("A syn val groups", len(Aval_d[2]), flush=True)
Areal = load("A", man["holdout"]); Areal_d = a_collect(Areal, True); print("A real groups", len(Areal_d[2]), flush=True)
A = {}
for mode in ("G", "I", "GI"):
    h, ep = heads("A", mode); row = {"epoch": ep}
    for name, d in (("synthetic_val", Aval_d), ("real_H600", Areal_d)):
        V, G, Q, Mk = d
        with torch.no_grad():
            sc = h(V, G).sigmoid().mean(-1).numpy()
        acc, n = pair_acc(sc, Q, Mk)
        sc2 = np.where(Mk, sc, -1e9); ch = sc2.argmax(1)
        Qm = np.where(Mk, Q, -1.); true_best = Qm.argmax(1)
        row[name] = dict(pair_acc=acc, pairs=n, groups=len(Q), top1_is_true_best=float((ch == true_best).mean()), chosen_identity=float((ch == 0).mean()),
                         mean_chosen_minus_identity=float((Q[np.arange(len(Q)), ch]-Q[:, 0]).mean()), mean_best_minus_identity=float((Qm.max(1)-Q[:, 0]).mean()))
    A[mode] = row; print("A", mode, row, flush=True)
# trivial baselines on both domains: identity prior, centrality is not defined on cached rows; identity prior only
for name, d in (("synthetic_val", Aval_d), ("real_H600", Areal_d)):
    V, G, Q, Mk = d
    A.setdefault("identity_prior", {})[name] = dict(zip(("pair_acc", "pairs"), pair_acc([-np.arange(9, dtype=float)]*len(Q), Q, Mk)))
res["A"] = A

# ---------------- B: predicted vs desired residual, synthetic val vs real H600
Bval = load("B", val_stems)
def b_collect(shards, real):
    V, G, T, An, Pm = [], [], [], [], []
    for s, p in shards:
        opts = p["options"];
        if real:
            recs = rd(DATA/"records"/f"{s}.json"); idx = []; tg = []
            for j, r in enumerate(recs):
                o = np.asarray(r["options"]); g = np.asarray([xyxy(x) for x in truth[s] if x[0] == r["category"]]).reshape(-1, 4)
                if not len(g): continue
                q0 = iou_matrix(o[:1], g)[0]
                if q0.max() < .5: continue
                idx.append(j); tg.append(g[int(q0.argmax())])
            if not idx: continue
            idx = np.array(idx, int); tgt = torch.tensor(np.array(tg), dtype=torch.float32)
        else:
            idx = np.where(p["positive"].numpy() & (p["quality"][:, 0].numpy() >= .5))[0]; tgt = p["target"][idx]
            if not len(idx): continue
        V.append(p["visual"][idx]); G.append(p["geo"][idx]); T.append(tgt); An.append(p["options"][idx, 0])
    return torch.cat(V), torch.cat(G), torch.cat(T), torch.cat(An)
B = {}
bs = {"synthetic_val": b_collect(Bval, False), "real_H600": b_collect(load("B", man["holdout"]), True)}
for mode in ("G", "I", "GI"):
    h, ep = heads("B", mode); row = {"epoch": ep}
    for name, (V, G, T, An) in bs.items():
        wh = (An[:, 2:]-An[:, :2]).repeat(1, 2).clamp_min(1e-6)
        need = ((T-An)/wh).clamp(-BOUND, BOUND).numpy()
        with torch.no_grad(): pr = (torch.tanh(h(V, G))*BOUND).numpy()
        big = np.abs(need) > .01
        row[name] = dict(n=len(need), corr=float(np.corrcoef(pr.ravel(), need.ravel())[0, 1]) if pr.std() > 0 else 0.0,
                         R2=float(1-((need-pr)**2).sum()/((need-need.mean(0))**2).sum()), mean_abs_pred=float(np.abs(pr).mean()), mean_abs_need=float(np.abs(need).mean()),
                         sign_acc_need_gt_01=float((np.sign(pr)[big] == np.sign(need)[big]).mean()))
    B[mode] = row; print("B", mode, row, flush=True)
res["B"] = B
print("RESULT_JSON_BEGIN"); print(json.dumps(res)); print("RESULT_JSON_END")
