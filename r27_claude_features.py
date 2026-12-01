"""R27 Claude: cluster-level table (top100 V10 clusters x features x GT-derived labels). Read-only on R26-A assets.
Run on Windows: cwd=repo root, 4 threads. Output: runs/research/mmd-r27-claude/table.npz"""
import os, sys
os.environ["OMP_NUM_THREADS"] = "4"
sys.path.insert(0, ".")
import numpy as np, torch
torch.set_num_threads(4)
from r24_data import read, unpack
from r9_cpu.util import iou_matrix

A = "runs/val/mmd-r26/A"
OUT = "runs/research/mmd-r27-claude"
os.makedirs(OUT, exist_ok=True)
man = read("runs/val/mmd-r26/data/manifest.json")
base = unpack(read("runs/val/mmd-r26/data/baseline.json.gz"))
truth = unpack(read("runs/val/mmd-r26/data/truth.json.gz"))
W = read(f"{A}/associations/index.json")["W_index"]

cols = {}
def add(**kw):
    for k, v in kw.items():
        cols.setdefault(k, []).append(v)

nan = float("nan")
for s in man["holdout"]:
    dims = np.asarray(man["dims"][s], float)
    wh2 = np.tile(dims, 2)
    nat = torch.load(f"{A}/native/{s}.pt", map_location="cpu", weights_only=False)
    rows = read(f"{A}/associations/{s}.json.gz")["rows"]
    boxes = base[s]
    assert len(rows) == len(boxes)
    anchors = np.asarray([r["anchor"] for r in rows])
    scores = np.asarray([b.confidence for b in boxes])
    cats = np.asarray([b.category for b in boxes])
    order = np.argsort(-scores, kind="stable")
    ov = iou_matrix(anchors, anchors)
    gts = [(g.category, g.xyxy) for g in truth[s]]
    # label: best same-class GT; first-matcher flag
    best_iou = np.zeros(len(rows)); best_gt = -np.ones(len(rows), int)
    for i in range(len(rows)):
        idx = [j for j, (c, _) in enumerate(gts) if c == cats[i]]
        if idx:
            q = iou_matrix(anchors[i][None], np.asarray([gts[j][1] for j in idx]))[0]
            best_iou[i] = q.max(); best_gt[i] = idx[int(q.argmax())]
    first = np.zeros(len(rows), bool); seen = set()
    for i in order:
        if best_iou[i] >= .5 and best_gt[i] not in seen:
            first[i] = True; seen.add(best_gt[i])
    for i, r in enumerate(rows):
        a = anchors[i]; wh = np.tile(a[2:] - a[:2], 2)
        m = np.asarray(r["members"]); w = m[:, 1]
        xy = m[:, 4:8]
        mu = (xy * w[:, None]).sum(0) / w.sum()
        spread = np.sqrt((w[:, None] * (xy - mu) ** 2).sum(0) / w.sum()) / wh
        mi = iou_matrix(a[None], xy)[0]
        hi = [j for j in order if scores[j] > scores[i] and cats[j] == cats[i]]
        dup = max([ov[i, j] for j in hi], default=0.0)
        dup_n = sum(ov[i, j] > .5 for j in hi)
        side = np.sqrt(np.prod((a[2:] - a[:2]) * dims))
        row = dict(scene=man["scenes"][s], stem=s, idx=i, cat=int(cats[i]), score=scores[i],
                   logit=np.log(np.clip(scores[i], 1e-6, 1 - 1e-6) / (1 - np.clip(scores[i], 1e-6, 1 - 1e-6))),
                   n_mem=len(m), wsum=m[:, 2].sum(), n_fam=len(set(m[:, 3])), spread_mean=spread.mean(),
                   spread_max=spread.max(), min_mem_iou=mi.min(), mean_mem_iou=float((mi * w).sum() / w.sum()),
                   logw=np.log(side + 1), aspect=np.log((a[2] - a[0]) * dims[0] / ((a[3] - a[1]) * dims[1]) + 1e-6),
                   band=0 if side < 32 else 1 if side < 96 else 2, rank=int(np.where(order == i)[0][0]),
                   border=float(min(a[0], a[1], 1 - a[2], 1 - a[3])), dup=dup, dup_n=dup_n,
                   y_iou=best_iou[i], y_first=float(first[i]), y_target=best_iou[i] * first[i],
                   anc_err=nan, deim_err=nan)
        # anchor edge error (pixels) for matched boxes
        if best_iou[i] >= .5:
            g = np.asarray(gts[best_gt[i]][1])
            row["anc_err"] = float(np.mean(np.abs(a - g) * wh2))
        d = [(int(rid), j) for j, rid in enumerate(r["raw_ids"]) if rid >= 0]
        names_d = ["has_deim", "deim_n", "deim_score", "deim_geo_mean", "deim_geo_max", "deim_lqe", "deim_wfrac",
                   "std_mean", "std_max", "std_e0", "std_e1", "std_e2", "std_e3", "w80_mean", "ent_mean",
                   "conc_mean", "maxp_mean", "logstd_px"]
        for k in names_d:
            row[k] = nan
        row["has_deim"] = float(len(d) > 0); row["deim_n"] = float(len(d))
        row["q_key"] = -1
        if d:
            rid, j = max(d, key=lambda t: nat["rows"][t[0]][5])
            top = nat["candidate_top300_index"][rid]
            q = int(nat["top300_query"][top]); c = int(nat["top300_category"][top])
            assert c == cats[i]
            st = {k: v[q].numpy().astype(float) for k, v in nat["stats"].items()}
            geo = np.abs(xy[j] - mu) / wh   # vs weighted member mean (incl. itself)
            ga = np.abs(xy[j] - a) / wh
            row.update(deim_score=float(nat["rows"][rid][5]), deim_geo_mean=ga.mean(), deim_geo_max=ga.max(),
                       deim_lqe=float(nat["lqe_delta"][q, c]), deim_wfrac=float(w[[t[1] for t in d]].sum() / w.sum()),
                       std_mean=(st["std"] / wh).mean(), std_max=(st["std"] / wh).max(),
                       w80_mean=(st["width80"] / wh).mean(), ent_mean=st["entropy"].mean(),
                       conc_mean=st["concentration"].mean(), maxp_mean=st["max_probability"].mean(),
                       logstd_px=float(np.log(st["std"] * wh2 + .5).mean()))
            for e in range(4):
                row[f"std_e{e}"] = float(st["std"][e] / wh[e])
            row["deim_err"] = float(np.mean(np.abs(xy[j] - (gts[best_gt[i]][1] if best_gt[i] >= 0 else a)) * wh2)) if best_iou[i] >= .5 else nan
            row["q_key"] = q * 100 + c
        add(**row)

tbl = {k: np.asarray(v) for k, v in cols.items()}
np.savez_compressed(f"{OUT}/table.npz", **tbl)
print("rows", len(tbl["score"]), "has_deim", tbl["has_deim"].mean(), "matched>=.5", (tbl["y_iou"] >= .5).mean(),
      "first", tbl["y_first"].mean())
