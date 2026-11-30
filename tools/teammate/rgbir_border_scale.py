"""IR black-border statistics and per-image global scale+shift fit (CPU, Train2000, descriptive; no GT/Test1000 use).
Border: columns/rows at the IR edges whose mean grey < 8. Fit: on images with a right/left border, search horizontal/vertical scale
s in [0.80,1.00] (IR content resized about the image centre-left anchor) + integer shift maximising gradient NCC against the RGB (downscaled to <=320 px).
Only the NCC gain over the identity transform is reported, never a registration claim."""
import argparse, json
from pathlib import Path
import numpy as np
from PIL import Image

def grad(im):
    g = np.asarray(im.convert("L"), dtype=np.float32); gx, gy = np.gradient(g); return np.hypot(gx, gy)

def ncc(a, b):
    a = a - a.mean(); b = b - b.mean(); d = np.sqrt((a * a).sum() * (b * b).sum()); return float((a * b).sum() / d) if d > 0 else 0.0

def borders(ir):
    g = np.asarray(ir.convert("L"), dtype=np.float32); H, W = g.shape
    col = g.mean(0) < 8; row = g.mean(1) < 8
    def run(v):
        n = 0
        for x in v:
            if not x: break
            n += 1
        return n
    return run(col) / W, run(col[::-1]) / W, run(row) / H, run(row[::-1]) / H

def main():
    p = argparse.ArgumentParser(); p.add_argument("--dataset", type=Path, default=Path("D:/mmd-data")); p.add_argument("--out", type=Path, required=True); a = p.parse_args()
    D = a.dataset; names = sorted(x.name for x in (D / "infrared").iterdir())
    rows = []
    for n in names:
        ir = Image.open(D / "infrared" / n).convert("RGB"); l, r, t, b = borders(ir)
        rows.append((n, ir.size, l, r, t, b))
    any_b = [x for x in rows if max(x[2:]) > 0.02]
    out = {"n_images": len(rows), "share_with_border>2%": len(any_b) / len(rows),
           "left_share": float(np.mean([x[2] > .02 for x in rows])), "right_share": float(np.mean([x[3] > .02 for x in rows])),
           "top_share": float(np.mean([x[4] > .02 for x in rows])), "bottom_share": float(np.mean([x[5] > .02 for x in rows]))}
    rb = [x[3] for x in rows if x[3] > .02]
    out["right_border_width_quantiles"] = {q: float(np.percentile(rb, q)) for q in (10, 50, 90)} if rb else None
    rng = np.random.default_rng(1); pick = [x for x in any_b if x[3] > .02]; rng.shuffle(pick); pick = pick[:60]
    ctrl = [x for x in rows if max(x[2:]) <= 0.02]; rng.shuffle(ctrl); ctrl = ctrl[:60]
    def fit(n, size):
        vis = next((D / "visible" / (Path(n).stem + e) for e in (".jpg", ".png") if (D / "visible" / (Path(n).stem + e)).exists()), None)
        v = Image.open(vis).convert("RGB"); i = Image.open(D / "infrared" / n).convert("RGB")
        s = 320 / max(v.size); sz = (round(v.width * s), round(v.height * s)); v = v.resize(sz); i = i.resize(sz)
        gv, gi = grad(v), grad(i); base = ncc(gv, gi); best = (base, 1.0, 0)
        W = gi.shape[1]
        for sx in np.arange(0.80, 1.001, 0.02):
            nw = max(8, round(W * sx)); sc = np.asarray(Image.fromarray(gi).resize((nw, gi.shape[0])))
            for dx in range(-8, 9, 2):
                canvas = np.zeros_like(gi); x0 = max(0, dx); w = min(nw, W - x0)
                if w <= 0: continue
                canvas[:, x0:x0 + w] = sc[:, :w]
                c = ncc(gv, canvas)
                if c > best[0]: best = (c, float(sx), dx)
        return base, best
    res = {}
    for tag, grp in (("border_right", pick), ("no_border", ctrl)):
        f = [fit(x[0], x[1]) for x in grp]
        res[tag] = {"n": len(f), "ncc_identity_median": float(np.median([a_[0] for a_ in f])), "ncc_best_median": float(np.median([a_[1][0] for a_ in f])),
                    "best_scale_x_median": float(np.median([a_[1][1] for a_ in f])), "share_best_scale_lt_0.98": float(np.mean([a_[1][1] < .98 for a_ in f])),
                    "scale_x_quantiles": {q: float(np.percentile([a_[1][1] for a_ in f], q)) for q in (10, 50, 90)}}
    out["fit"] = res
    a.out.mkdir(parents=True, exist_ok=True); (a.out / "border_scale.json").write_text(json.dumps(out, indent=1), encoding="utf-8"); print(json.dumps(out, indent=1))
main()
