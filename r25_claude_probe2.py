"""R25 Claude probe2 (run on tianxuan, CPU). GT-labelled in-domain probes on H600 real residuals, scene-grouped 5-fold OOF.
Diagnostic only: H600 labels are used for diagnosis, never to select a production recipe."""
import gzip, hashlib, json, os, sys, glob
from pathlib import Path
import numpy as np
os.chdir("C:/Users/96451/projects/mmd"); sys.path.insert(0, ".")
import torch
from torch import nn
from sklearn.model_selection import GroupKFold
from r9_cpu.util import iou_matrix
from r24_data import crop_extent, to_crop

torch.set_num_threads(4)
DATA = Path("runs/cache/mmd-r24-v1/data")
rd = lambda p: json.loads(gzip.decompress(Path(p).read_bytes()) if str(p).endswith(".gz") else Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
xyxy = lambda r: np.array([r[1]-r[3]/2, r[2]-r[4]/2, r[1]+r[3]/2, r[2]+r[4]/2])
man = rd(DATA/"manifest.json"); truth = rd(DATA/"truth.json.gz"); stems = man["holdout"]; dims = man["dims"]

def fdir(arch, h):
    for d in glob.glob(f"runs/cache/mmd-r24-v1/data-features-{arch}/*/"):
        if sha(Path(d)/"index.json") == h: return Path(d)
    raise FileNotFoundError(arch)
dirB = fdir("B", "d0239e62744af8e8277d9136ee0b58f5f0871f41d530714dc583b5064735151f")

M, VB = [], []
for s in stems:
    recs = rd(DATA/"records"/f"{s}.json"); pb = None
    for j, r in enumerate(recs):
        opts = np.asarray(r["options"]); gts = np.asarray([xyxy(g) for g in truth[s] if g[0] == r["category"]]).reshape(-1, 4)
        if not len(gts): continue
        q0 = iou_matrix(opts[:1], gts)[0]
        if q0.max() < .5: continue
        if pb is None: pb = torch.load(dirB/f"{s}.pt", map_location="cpu", weights_only=False)
        M.append(dict(scene=r["scene"], opts=opts, gt=gts[int(q0.argmax())], stem=s)); VB.append(pb["visual"][j].float().numpy())
VB = np.stack(VB)  # n,4,32,4,16
print("matched", len(M), VB.shape, flush=True)
res = {}

# ---- 1. resolution accounting (A: option spread in stride-8 cells; B: anchor edge error in stride-4 cells)
def spread_cells(opts, dim_unused=None):
    ext = crop_extent(opts, 1.2); c = to_crop(opts, ext, 224)
    d = np.abs(c[1:]-c[0]).max(1) if len(c) > 1 else np.zeros(1)
    return d/8
real_sp = np.array([np.median(spread_cells(m["opts"])) for m in M if len(m["opts"]) > 1])
res["A_real_median_option_edge_offset_in_stride8_cells"] = dict(median=float(np.median(real_sp)), p25=float(np.quantile(real_sp, .25)), p75=float(np.quantile(real_sp, .75)), frac_lt_0p5_cell=float((real_sp < .5).mean()))
syn = []
for s in [s for s in man["train"] if man["partition"][s] == "train"][:400]:
    for r in rd(DATA/"records"/f"{s}.json"):
        if r.get("kind") == "positive": syn.append(np.median(spread_cells(np.asarray(r["options"]))))
syn = np.array(syn)
res["A_synthetic_median_option_edge_offset_in_stride8_cells"] = dict(median=float(np.median(syn)), p25=float(np.quantile(syn, .25)), p75=float(np.quantile(syn, .75)), frac_lt_0p5_cell=float((syn < .5).mean()))
b_err = []
for m in M:
    a = m["opts"][0]; ext = crop_extent(a[None], 1.2); ca = to_crop(a, ext, 224); cg = to_crop(m["gt"], ext, 224)
    b_err.append(np.abs(cg-ca)/4)
b_err = np.array(b_err)
res["B_real_edge_error_in_stride4_cells"] = dict(median=float(np.median(b_err)), p75=float(np.quantile(b_err, .75)), frac_lt_0p5_cell=float((b_err < .5).mean()))

# ---- 2. nonlinear in-domain probe (B-style head), real residual targets, scene OOF
NEED = np.clip(np.array([(m["gt"]-m["opts"][0])/np.tile(np.maximum(m["opts"][0][2:]-m["opts"][0][:2], 1e-9), 2) for m in M]), -.25, .25).astype(np.float32)
scenes = np.array([m["scene"] for m in M]); folds = list(GroupKFold(5).split(NEED, groups=scenes))
sd_t = NEED.std(0)
class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.edge = nn.Sequential(nn.Conv2d(32, 16, 3, padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(16*4*16, 32), nn.ReLU(), nn.Dropout(.3))
        s.out = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(.3), nn.Linear(64, 4))
    def forward(s, v):
        n = len(v); return s.out(s.edge(v.flatten(0, 1)).reshape(n, -1))
def fit_oof(V, seed=0, epochs=40):
    pred = np.zeros_like(NEED); T = torch.from_numpy(NEED/sd_t); X = torch.from_numpy(V)
    for fi, (tr, te) in enumerate(folds):
        torch.manual_seed(seed+fi); net = Net(); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
        mu, sd = X[tr].mean((0, 3, 4), keepdim=True), X[tr].std((0, 3, 4), keepdim=True)+1e-6
        Xn = (X-mu)/sd
        for ep in range(epochs):
            net.train(); perm = torch.randperm(len(tr))
            for i in range(0, len(tr), 128):
                b = torch.from_numpy(tr[perm[i:i+128].numpy()]); opt.zero_grad()
                nn.functional.smooth_l1_loss(net(Xn[b]), T[b]).backward(); opt.step()
        net.eval()
        with torch.no_grad(): pred[te] = net(Xn[te]).numpy()*sd_t
    return pred
def r2(y, p): return float(1-((y-p)**2).sum()/((y-y.mean(0))**2).sum())
def iou_gain(P, k):
    a = np.array([m["opts"][0] for m in M]); g = np.array([m["gt"] for m in M]); wh = np.tile(np.maximum(a[:, 2:]-a[:, :2], 1e-9), 2)
    p = np.clip(a+k*P*wh, 0, 1)
    f = lambda x: np.array([iou_matrix(x[i][None], g[i][None])[0, 0] for i in range(len(x))])
    d = f(p)-f(a); return dict(mean_iou_gain=float(d.mean()), improved=int((d > 1e-6).sum()), worsened=int((d < -1e-6).sum()))
rng = np.random.default_rng(20261201); perm = rng.permutation(len(M))
out = {}
for name, V in (("real_V", VB), ("shuffled_V", VB[perm])):
    P = fit_oof(V)
    out[name] = dict(R2_pooled=r2(NEED, P), R2_per_edge=[r2(NEED[:, e:e+1], P[:, e:e+1]) for e in range(4)], corr=float(np.corrcoef(P.ravel(), NEED.ravel())[0, 1]),
                     mean_abs_pred=float(np.abs(P).mean()), gain_k1=iou_gain(P, 1.0), gain_k05=iou_gain(P, .5))
    print(name, out[name]["R2_pooled"], out[name]["gain_k1"], flush=True)
res["B_nonlinear_probe_real_labels_scene_OOF"] = out
# size-band split of anchor IoU: is there signal for hard (q0<.75) vs easy groups
q0 = np.array([iou_matrix(m["opts"][:1], m["gt"][None])[0, 0] for m in M])
res["anchor_iou_hist_matched"] = {"lt_.75": int((q0 < .75).sum()), "ge_.75_lt_.9": int(((q0 >= .75) & (q0 < .9)).sum()), "ge_.9": int((q0 >= .9).sum())}
print("RESULT_JSON_BEGIN"); print(json.dumps(res)); print("RESULT_JSON_END")
