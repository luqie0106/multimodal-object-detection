"""R25 Claude probe4 (tianxuan CPU): is B under-optimized, or is the synthetic->real transfer the bottleneck?
Train B-style heads on the cached Train1400 SYNTHETIC features only (no H600 labels), with a properly scaled loss and a PRESET
60 epochs / lr 1e-3 / select by synthetic internal-val only. H600 evaluated once, post hoc. Diagnostic; not a production recipe."""
import gzip, hashlib, json, os, sys, glob
from pathlib import Path
import numpy as np
os.chdir("C:/Users/96451/projects/mmd"); sys.path.insert(0, ".")
import torch
from torch.nn import functional as F
from r9_cpu.util import iou_matrix
from r24_model import Head

torch.set_num_threads(6)
DATA = Path("runs/cache/mmd-r24-v1/data")
rd = lambda p: json.loads(gzip.decompress(Path(p).read_bytes()) if str(p).endswith(".gz") else Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
xyxy = lambda r: np.array([r[1]-r[3]/2, r[2]-r[4]/2, r[1]+r[3]/2, r[2]+r[4]/2])
man = rd(DATA/"manifest.json"); truth = rd(DATA/"truth.json.gz"); BOUND = .1
for d in glob.glob("runs/cache/mmd-r24-v1/data-features-B/*/"):
    if sha(Path(d)/"index.json") == "d0239e62744af8e8277d9136ee0b58f5f0871f41d530714dc583b5064735151f": dirB = Path(d)

def synth(part):
    V, G, T, An, P = [], [], [], [], []
    for s in [s for s in man["train"] if man["partition"][s] == part]:
        p = torch.load(dirB/f"{s}.pt", map_location="cpu", weights_only=False)
        V.append(p["visual"]); G.append(p["geo"][:, 0]); T.append(p["target"]); An.append(p["options"][:, 0]); P.append(p["positive"])
    return [torch.cat(x) for x in (V, G, T, An, P)]
tr, va = synth("train"), synth("val")
def need_of(T, An, P):
    wh = (An[:, 2:]-An[:, :2]).repeat(1, 2).clamp_min(1e-6)
    n = ((T-An)/wh).clamp(-BOUND, BOUND)/BOUND
    return torch.where(P[:, None], n, torch.zeros_like(n))
Ntr, Nva = need_of(tr[2], tr[3], tr[4]), need_of(va[2], va[3], va[4])
print("train", len(Ntr), "val", len(Nva), "pos frac", float(tr[4].float().mean()), flush=True)

# real H600 matched groups (diagnostic only)
VR, GR, TR, AR = [], [], [], []
for s in man["holdout"]:
    recs = rd(DATA/"records"/f"{s}.json"); keep = []; tg = []
    for j, r in enumerate(recs):
        o = np.asarray(r["options"]); g = np.asarray([xyxy(x) for x in truth[s] if x[0] == r["category"]]).reshape(-1, 4)
        if not len(g): continue
        q0 = iou_matrix(o[:1], g)[0]
        if q0.max() < .5: continue
        keep.append(j); tg.append(g[int(q0.argmax())])
    if keep:
        p = torch.load(dirB/f"{s}.pt", map_location="cpu", weights_only=False); k = torch.tensor(keep)
        VR.append(p["visual"][k]); GR.append(p["geo"][k, 0]); AR.append(p["options"][k, 0]); TR.append(torch.tensor(np.array(tg), dtype=torch.float32))
VR, GR, AR, TR = torch.cat(VR), torch.cat(GR), torch.cat(AR), torch.cat(TR)
NR = need_of(TR, AR, torch.ones(len(TR), dtype=torch.bool)); print("real", len(NR), flush=True)
def iou_pairs(p, g): return np.array([iou_matrix(p[i][None], g[i][None])[0, 0] for i in range(len(p))])
q0r = iou_pairs(AR.numpy(), TR.numpy())
whR = (AR[:, 2:]-AR[:, :2]).repeat(1, 2)
def r2(y, p): return float(1-((y-p)**2).sum()/((y-y.mean(0))**2).sum())

res = {}
for mode in ("G", "I", "GI"):
    torch.manual_seed(23); h = Head("B", mode)
    opt = torch.optim.AdamW(h.parameters(), 1e-3, weight_decay=1e-2); best = (1e9, None, 0); hist = []
    for ep in range(60):
        h.train(); perm = torch.randperm(len(Ntr))
        for i in range(0, len(perm), 128):
            b = perm[i:i+128]; opt.zero_grad()
            F.smooth_l1_loss(h(tr[0][b], tr[1][b][:, None].expand(-1, 4, -1)), Ntr[b], beta=.1).backward(); opt.step()
        h.eval()
        with torch.no_grad(): vl = float(F.smooth_l1_loss(h(va[0], va[1][:, None].expand(-1, 4, -1)), Nva, beta=.1))
        hist.append(vl)
        if vl < best[0]: best = (vl, {k: v.clone() for k, v in h.state_dict().items()}, ep+1)
    h.load_state_dict(best[1]); h.eval(); row = dict(best_epoch=best[2], val_curve=[round(x, 5) for x in hist[::6]])
    with torch.no_grad():
        pv = h(va[0], va[1][:, None].expand(-1, 4, -1)); pr = h(VR, GR[:, None].expand(-1, 4, -1))
    posm = va[4]
    row["synthetic_val_pos"] = dict(R2=r2(Nva[posm].numpy(), pv[posm].numpy()), corr=float(np.corrcoef(pv[posm].numpy().ravel(), Nva[posm].numpy().ravel())[0, 1]), mean_abs_pred=float(pv[posm].abs().mean()*BOUND), mean_abs_need=float(Nva[posm].abs().mean()*BOUND))
    big = (NR.abs() > .1)
    row["real_H600"] = dict(R2=r2(NR.numpy(), pr.numpy()), corr=float(np.corrcoef(pr.numpy().ravel(), NR.numpy().ravel())[0, 1]),
                            sign_acc=float((np.sign(pr.numpy())[big.numpy()] == np.sign(NR.numpy())[big.numpy()]).mean()), mean_abs_pred=float(pr.abs().mean()*BOUND), mean_abs_need=float(NR.abs().mean()*BOUND))
    for k in (1.0, .5):
        box = (AR+torch.clamp(pr, -1, 1)*BOUND*k*whR).clamp(0, 1).numpy(); d = iou_pairs(box, TR.numpy())-q0r
        row["real_H600"][f"k{k}"] = dict(mean_iou_gain=float(d.mean()), improved=int((d > 1e-6).sum()), worsened=int((d < -1e-6).sum()))
    res[mode] = row; print(mode, json.dumps(row), flush=True)
print("RESULT_JSON_BEGIN"); print(json.dumps(res)); print("RESULT_JSON_END")
