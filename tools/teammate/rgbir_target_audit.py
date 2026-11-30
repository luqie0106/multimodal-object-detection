"""Target-level RGB-IR registration audit (CPU, Train2000 train split only, no Test1000, no GT change).

For each sampled GT box: take a window of 2.5x the box (min 48 px) around the RGB-GT centre, compute gradient-magnitude maps of the RGB and IR
images, and search the integer shift (|dx|,|dy| <= 3*box width, capped) of the IR window that maximises zero-mean normalised cross-correlation
with the RGB window. Reports the shift, its size relative to the box width, the NCC peak and the margin over the median correlation
(a low margin means the estimate is not trustworthy). Descriptive only: the sample is stratified, NOT a random sample, so no dataset-wide
misalignment rate may be read from it. Output: csv + json + montage of the strongest-evidence targets (RGB left, IR right, GT box in red,
IR-shifted box in green).
"""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.signal import fftconvolve

NAMES = ["person", "boat", "animal", "seat", "sign", "bicycle", "car", "ball", "light", "garbage can", "uav", "tricycle"]


def grad(img):
    g = np.asarray(img.convert("L"), dtype=np.float32)
    gx, gy = np.gradient(g)
    return np.hypot(gx, gy)


def best_shift(rgb_g, ir_g, box, max_shift):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    pad = max(24.0, 0.75 * max(w, h))
    H, W = rgb_g.shape
    wx1, wy1 = int(max(0, x1 - pad)), int(max(0, y1 - pad))
    wx2, wy2 = int(min(W, x2 + pad)), int(min(H, y2 + pad))
    tpl = rgb_g[wy1:wy2, wx1:wx2]
    sx1, sy1 = int(max(0, wx1 - max_shift)), int(max(0, wy1 - max_shift))
    sx2, sy2 = int(min(W, wx2 + max_shift)), int(min(H, wy2 + max_shift))
    sea = ir_g[sy1:sy2, sx1:sx2]
    th, tw = tpl.shape
    if sea.shape[0] < th or sea.shape[1] < tw or tpl.std() < 1e-3:
        return None
    t = tpl - tpl.mean()
    num = fftconvolve(sea, t[::-1, ::-1], mode="valid")
    ones = np.ones_like(t)
    s1 = fftconvolve(sea, ones[::-1, ::-1], mode="valid")
    s2 = fftconvolve(sea * sea, ones[::-1, ::-1], mode="valid")
    n = th * tw
    var = np.maximum(s2 - s1 * s1 / n, 1e-6)
    ncc = num / (np.sqrt(var) * np.sqrt((t * t).sum()) + 1e-9)
    iy, ix = np.unravel_index(np.argmax(ncc), ncc.shape)
    # offset of the best IR window relative to the RGB window position
    dx = (sx1 + ix) - wx1
    dy = (sy1 + iy) - wy1
    return dx, dy, float(ncc[iy, ix]), float(ncc[iy, ix] - np.median(ncc))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=Path("D:/mmd-data"))
    p.add_argument("--train-list", type=Path, default=Path(".e02-split/multimodal_train_70.txt"))
    p.add_argument("--per-stratum", type=int, default=6)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    D = a.dataset
    train = {Path(x.strip().replace("\\", "/")).stem for x in a.train_list.read_text(encoding="utf-8-sig").splitlines() if x.strip()}
    rng = random.Random(20261130)
    cands = []
    for lab in sorted((D / "labels").glob("*.txt")):
        if lab.stem not in train:
            continue
        vis = next((D / "visible" / f"{lab.stem}{e}" for e in (".jpg", ".png") if (D / "visible" / f"{lab.stem}{e}").exists()), None)
        if vis is None:
            continue
        W, H = Image.open(vis).size
        for i, line in enumerate(lab.read_text(encoding="utf-8").splitlines()):
            f = line.split()
            if len(f) < 5:
                continue
            c, cx, cy, bw, bh = int(f[0]), *map(float, f[1:5])
            box = ((cx - bw / 2) * W, (cy - bh / 2) * H, (cx + bw / 2) * W, (cy + bh / 2) * H)
            size = (bw * W * bh * H) ** 0.5
            cands.append({"stem": lab.stem, "vis": vis, "idx": i, "cls": c, "box": box, "size": size, "W": W, "H": H})
    # strata: size band x (class group). 3 size bands x 4 class groups, fixed seed
    group = {0: "person", 2: "animal", 10: "uav", 1: "other", 3: "other", 4: "other", 5: "other", 6: "car", 7: "other", 8: "other", 9: "other", 11: "other"}
    strata = {}
    for c in cands:
        band = "small" if c["size"] < 32 else "medium" if c["size"] < 96 else "large"
        strata.setdefault((band, group[c["cls"]]), []).append(c)
    sample = []
    for key in sorted(strata):
        pool = strata[key]
        rng.shuffle(pool)
        sample += [dict(c, band=key[0], group=key[1]) for c in pool[: a.per_stratum]]
    rows = []
    for c in sample:
        vis = Image.open(c["vis"]).convert("RGB")
        ir = Image.open(D / "infrared" / c["vis"].name).convert("RGB")
        if ir.size != vis.size:
            continue
        x1, y1, x2, y2 = c["box"]
        w = x2 - x1
        res = best_shift(grad(vis), grad(ir), c["box"], max_shift=int(min(3 * max(w, 24), 120)))
        if res is None:
            continue
        dx, dy, peak, margin = res
        black = float((np.asarray(ir.convert("L"))[int(max(y1, 0)):int(y2), int(max(x1, 0)):int(x2)] < 5).mean()) if x2 > x1 else 0.0
        rows.append({"stem": c["stem"], "idx": c["idx"], "cls": NAMES[c["cls"]], "band": c["band"], "size_px": round(c["size"], 1), "box_w": round(w, 1),
                     "dx": dx, "dy": dy, "shift_px": round(float(np.hypot(dx, dy)), 1), "shift_over_w": round(float(np.hypot(dx, dy)) / max(w, 1), 2),
                     "ncc_peak": round(peak, 3), "ncc_margin": round(margin, 3), "ir_black_frac_in_box": round(black, 2), "W": c["W"]})
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "target_offsets.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    ok = [r for r in rows if r["ncc_margin"] >= 0.15]
    summ = {"n_sampled": len(rows), "n_reliable(margin>=0.15)": len(ok),
            "reliable_shift_over_w_quantiles": {q: float(np.percentile([r["shift_over_w"] for r in ok], q)) for q in (10, 50, 90)} if ok else None,
            "reliable_share_shift_ge_1px": float(np.mean([r["shift_px"] >= 1 for r in ok])) if ok else None,
            "reliable_share_shift_over_w_ge_0.25": float(np.mean([r["shift_over_w"] >= 0.25 for r in ok])) if ok else None,
            "reliable_share_shift_over_w_ge_1": float(np.mean([r["shift_over_w"] >= 1 for r in ok])) if ok else None,
            "note": "stratified sample, not random; low-margin estimates are not reliable; no dataset-wide rate may be inferred"}
    (a.out / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))
    top = sorted(ok, key=lambda r: -r["shift_over_w"])[:6] + sorted(ok, key=lambda r: r["shift_over_w"])[:6]
    tiles = []
    for r in top:
        c = next(x for x in sample if x["stem"] == r["stem"] and x["idx"] == r["idx"])
        vis = Image.open(c["vis"]).convert("RGB")
        ir = Image.open(D / "infrared" / c["vis"].name).convert("RGB")
        x1, y1, x2, y2 = c["box"]
        pad = max(40, 1.5 * max(x2 - x1, y2 - y1))
        crop = (int(max(0, x1 - pad)), int(max(0, y1 - pad)), int(min(c["W"], x2 + pad)), int(min(c["H"], y2 + pad)))
        pair = []
        for img, shifted in ((vis, False), (ir, True)):
            t = img.crop(crop)
            d = ImageDraw.Draw(t)
            d.rectangle([x1 - crop[0], y1 - crop[1], x2 - crop[0], y2 - crop[1]], outline=(255, 0, 0), width=2)
            if shifted:
                d.rectangle([x1 - crop[0] - r["dx"] + 0, y1 - crop[1] - r["dy"], x2 - crop[0] - r["dx"], y2 - crop[1] - r["dy"]], outline=(0, 255, 0), width=1)
            t = t.resize((220, int(220 * t.height / max(t.width, 1))))
            pair.append(t)
        tile = Image.new("RGB", (440, max(p_.height for p_ in pair) + 14), (30, 30, 30))
        tile.paste(pair[0], (0, 14)); tile.paste(pair[1], (220, 14))
        ImageDraw.Draw(tile).text((2, 1), f"{r['stem']} #{r['idx']} {r['cls']} w={r['box_w']} shift={r['shift_px']}px ({r['shift_over_w']}w) ncc={r['ncc_peak']}", fill=(255, 255, 0))
        tiles.append(tile)
    cols = 2
    rows_n = (len(tiles) + cols - 1) // cols
    th = max(t.height for t in tiles)
    sheet = Image.new("RGB", (440 * cols, th * rows_n), (0, 0, 0))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * 440, (i // cols) * th))
    sheet.save(a.out / "offset_montage.jpg", quality=80)


if __name__ == "__main__":
    main()
