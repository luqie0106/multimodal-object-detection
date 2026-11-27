"""CPU-only modality reliability diagnostics on Train2000 (no model, no GPU, no Test1000).

features: per image and per ground-truth box, measure Depth validity (inside the box core, the inner border ring, the
          adjacent outer ring and far background), local RGB/IR contrast and gradient, and RGB-IR / RGB-Depth edge
          registration (template match of gradient maps over a +-16 work-pixel window).
report:   aggregate by class, size band, resolution/scene proxy; then relate the per-image RGBDT-minus-RGB difference
          of Route 2's own holdout predictions to those image features, with a same-config seed-pair null for scale.

Depth "valid" is what the network sees: value > 0 after the training loader's 16-bit >> 8 conversion.
Scene is a proxy (filename prefix before the final numeric frame), not the reviewed scene groups.
"""

import argparse
import csv
import math
import re
from multiprocessing import Pool
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from e05_competition_eval import CLASSES

DATASET = Path("datasets/Train2000")
OUT = Path("runs/route2_diag")
MARGIN = 16  # +-16 work pixels of registration search
RING = 0.2   # core shrink / outer ring expansion, as a fraction of box width and height
BANDS = ("small", "medium", "large")
IMAGE_FIELDS = ["name", "scene", "style", "res", "depth_kind", "depth_raw_zero", "depth_invalid", "depth_far_valid",
                "rgb_lum", "ir_mean", "ir_std", "ir_sat", "ir_gray_equal", "rgb_grad", "ir_grad", "n_gt",
                "ir_dx", "ir_dy", "ir_peak", "ir_center", "d_dx", "d_dy", "d_peak", "d_center", "scale"]
GT_FIELDS = ["name", "cls", "size_px", "band", "d_core", "d_ringin", "d_ringout", "rgb_contrast", "ir_contrast",
             "rgb_grad_box", "ir_grad_box", "rgb_grad_out", "ir_grad_out"]


def sequence(stem):
    return re.sub(r"_\d+$", "", stem) if re.search(r"_\d+$", stem) else None


def style(stem):
    return "named_sequence" if sequence(stem) else (f"numeric{len(stem)}" if stem.isdigit() else "other")


def gradient(gray):
    blurred = cv2.GaussianBlur(gray, (0, 0), 1.2)
    return np.hypot(cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3))


def shift_search(ref, mov):
    """Best (dx, dy) of mov's centre crop inside ref, plus the peak and zero-shift normalized correlation."""
    h, w = mov.shape
    template = mov[MARGIN:h - MARGIN, MARGIN:w - MARGIN]
    if template.std() < 1e-6 or ref.std() < 1e-6:
        return (math.nan,) * 4
    result = cv2.matchTemplate(ref, template, cv2.TM_CCOEFF_NORMED)
    _, peak, _, loc = cv2.minMaxLoc(result)
    return loc[0] - MARGIN, loc[1] - MARGIN, float(peak), float(result[MARGIN, MARGIN])


def read_depth(path):
    d = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if d is None:
        raise ValueError(f"Cannot decode depth {path}")
    if d.ndim == 3:
        d = cv2.cvtColor(d, cv2.COLOR_BGRA2GRAY if d.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
    kind = "u16" if d.dtype == np.uint16 else "u8"
    return ((d >> 8).astype(np.uint8) if kind == "u16" else d), kind, float((d == 0).mean())


def clip_rect(box, w, h):
    return (int(max(0, min(w, math.floor(box[0])))), int(max(0, min(h, math.floor(box[1])))),
            int(max(0, min(w, math.ceil(box[2])))), int(max(0, min(h, math.ceil(box[3])))))


def rect_sum(ii, r):
    return ii[r[3], r[2]] - ii[r[1], r[2]] - ii[r[3], r[0]] + ii[r[1], r[0]]


def rect_area(r):
    return max(0, r[2] - r[0]) * max(0, r[3] - r[1])


def mean_in(ii, r):
    area = rect_area(r)
    return rect_sum(ii, r) / area if area else math.nan


def ring_mean(ii, outer, inner):
    area = rect_area(outer) - rect_area(inner)
    return (rect_sum(ii, outer) - rect_sum(ii, inner)) / area if area > 0 else math.nan


def features(name):
    stem = Path(name).stem
    vis = cv2.imread(str(DATASET / "visible" / name), cv2.IMREAD_COLOR)
    ir = cv2.imread(str(DATASET / "infrared" / name), cv2.IMREAD_COLOR)
    d8, kind, raw_zero = read_depth(DATASET / "depth" / name)
    if vis is None or ir is None:
        raise ValueError(f"Cannot decode {name}")
    H, W = vis.shape[:2]
    if ir.shape[:2] != (H, W) or d8.shape[:2] != (H, W):
        raise ValueError(f"Modalities differ in size: {name}")
    scale = 0.5 if max(H, W) > 1000 else 1.0
    w, h = round(W * scale), round(H * scale)
    vis_s, ir_s = (cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA) for x in (vis, ir))
    valid = cv2.resize(d8, (w, h), interpolation=cv2.INTER_NEAREST) > 0
    gv, gi = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32) for x in (vis_s, ir_s))
    mv, mi = gradient(gv), gradient(gi)
    ii = {key: cv2.integral(arr.astype(np.float64), sdepth=cv2.CV_64F)
          for key, arr in (("valid", valid), ("gv", gv), ("gi", gi), ("mv", mv), ("mi", mi))}

    labels = (DATASET / "labels" / f"{stem}.txt").read_text(encoding="utf-8").splitlines()
    rows, painted = [], np.zeros((h, w), dtype=bool)
    for line in filter(str.strip, labels):
        cls, cx, cy, bw, bh = line.split()[:5]
        cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
        box = clip_rect((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2), w, h)
        core = clip_rect((cx - bw / 2 + RING * bw, cy - bh / 2 + RING * bh, cx + bw / 2 - RING * bw, cy + bh / 2 - RING * bh), w, h)
        ext = clip_rect((cx - bw / 2 - RING * bw, cy - bh / 2 - RING * bh, cx + bw / 2 + RING * bw, cy + bh / 2 + RING * bh), w, h)
        painted[ext[1]:ext[3], ext[0]:ext[2]] = True
        size = math.sqrt(float(line.split()[3]) * W * float(line.split()[4]) * H)
        contrast = {key: abs(mean_in(ii[key], box) - ring_mean(ii[key], ext, box)) / 255 for key in ("gv", "gi")}
        rows.append({
            "name": name, "cls": int(cls), "size_px": size, "band": BANDS[0 if size < 32 else 1 if size < 96 else 2],
            "d_core": mean_in(ii["valid"], core), "d_ringin": ring_mean(ii["valid"], box, core),
            "d_ringout": ring_mean(ii["valid"], ext, box), "rgb_contrast": contrast["gv"], "ir_contrast": contrast["gi"],
            "rgb_grad_box": mean_in(ii["mv"], box), "ir_grad_box": mean_in(ii["mi"], box),
            "rgb_grad_out": ring_mean(ii["mv"], ext, box), "ir_grad_out": ring_mean(ii["mi"], ext, box),
        })

    ir_shift = shift_search(mv, mi)
    d_shift = (math.nan,) * 4
    if kind == "u16" and valid.mean() > 0.3:
        eroded = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
        d_shift = shift_search(mv, gradient(cv2.resize(d8, (w, h), interpolation=cv2.INTER_NEAREST).astype(np.float32)) * eroded)
    far = valid[~painted]
    image = {
        "name": name, "scene": sequence(stem) or "", "style": style(stem), "res": "1080p" if scale == 0.5 else "360p",
        "depth_kind": kind, "depth_raw_zero": raw_zero, "depth_invalid": 1 - float(valid.mean()),
        "depth_far_valid": float(far.mean()) if far.size else math.nan, "rgb_lum": float(gv.mean()),
        "ir_mean": float(gi.mean()), "ir_std": float(gi.std()), "ir_sat": float((gi >= 250).mean()),
        "ir_gray_equal": int(np.array_equal(ir[..., 0], ir[..., 1]) and np.array_equal(ir[..., 1], ir[..., 2])),
        "rgb_grad": float(mv.mean()), "ir_grad": float(mi.mean()), "n_gt": len(rows),
        "ir_dx": ir_shift[0] / scale, "ir_dy": ir_shift[1] / scale, "ir_peak": ir_shift[2], "ir_center": ir_shift[3],
        "d_dx": d_shift[0] / scale, "d_dy": d_shift[1] / scale, "d_peak": d_shift[2], "d_center": d_shift[3], "scale": scale,
    }
    return image, rows


def run_features(limit, procs):
    cv2.setNumThreads(1)
    names = sorted(p.name for p in (DATASET / "visible").iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    names = names[:limit] if limit else names
    OUT.mkdir(parents=True, exist_ok=True)
    images, gts = [], []
    with Pool(procs) as pool:
        for index, (image, rows) in enumerate(pool.imap(features, names, chunksize=8), 1):
            images.append(image)
            gts += rows
            if index % 200 == 0:
                print(f"{index}/{len(names)}", flush=True)
    for fields, rows, file in ((IMAGE_FIELDS, images, "image_features.csv"), (GT_FIELDS, gts, "gt_features.csv")):
        with open(OUT / file, "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    print(f"{len(images)} images, {len(gts)} boxes -> {OUT}", flush=True)


# ---------------------------------------------------------------- report

def load(path):
    with open(path, encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def num(rows, key):
    out = []
    for row in rows:
        try:
            out.append(float(row[key]))
        except ValueError:
            out.append(math.nan)
    return np.array(out)


def pct(a):
    a = a[~np.isnan(a)]
    if not a.size:
        return "-"
    q = np.percentile(a, [5, 25, 50, 75, 95])
    return f"n={a.size} mean={a.mean():.3f} p5/25/50/75/95={'/'.join(f'{v:.3f}' for v in q)}"


def table(headers, rows):
    return ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def med(a):
    a = a[~np.isnan(a)]
    return f"{np.median(a):.3f}" if a.size else "-"


def frac(mask, base):
    return f"{np.mean(mask[base]):.3f}" if base.any() else "-"


def eta_squared(values, groups):
    ok = ~np.isnan(values)
    values, groups = values[ok], np.array(groups)[ok]
    total = ((values - values.mean()) ** 2).sum()
    between = sum(len(values[groups == g]) * (values[groups == g].mean() - values.mean()) ** 2 for g in set(groups))
    return between / total if total else math.nan


def group_table(gt, by, order):
    d_core, d_out = num(gt, "d_core"), num(gt, "d_ringout")
    irc, rgbc = num(gt, "ir_contrast"), num(gt, "rgb_contrast")
    ratio = num(gt, "ir_grad_box") / np.maximum(num(gt, "rgb_grad_box"), 1e-6)
    rows = []
    for key in order:
        m = np.array([by(r) == key for r in gt])
        if m.sum() == 0:
            continue
        rows.append([key, int(m.sum()), med(d_core[m]), frac(d_core < 0.5, m & ~np.isnan(d_core)), med(d_out[m]),
                     med(rgbc[m]), med(irc[m]), frac(irc > rgbc, m), med(ratio[m])])
    return table(["group", "GT", "depth valid core (med)", "core<0.5", "depth valid outer ring (med)",
                  "RGB contrast (med)", "IR contrast (med)", "IR>RGB contrast", "IR/RGB grad (med)"], rows)


def hits(zip_path, truth, stems, conf=0.25):
    from e05_competition_eval import Box, iou

    out = {}
    with ZipFile(zip_path) as z:
        for stem in stems:
            preds = []
            for line in z.read(f"{stem}.txt").decode("utf-8").splitlines():
                f = line.split()
                if len(f) == 6 and float(f[5]) >= conf:
                    preds.append(Box(int(f[0]), tuple(map(float, f[1:5])), float(f[5])))
            count = {}
            for thr in (0.5, 0.75):
                used, tp = set(), 0
                for p in sorted(preds, key=lambda b: -b.confidence):
                    best = None
                    for i, g in enumerate(truth[stem]):
                        if g.category != p.category or i in used:
                            continue
                        o = iou(p.xyxy, g.xyxy)
                        if o >= thr and (best is None or o > best[1]):
                            best = (i, o)
                    if best:
                        used.add(best[0])
                        tp += 1
                count[thr] = tp
            out[stem] = (len(truth[stem]), count[0.5], count[0.75], len(preds))
    return out


def image_delta(a, b, stems):
    """Per-image (a - b) recall at IoU .75 and false-positive count at IoU .5, on images with ground truth."""
    r75 = np.array([(a[s][2] - b[s][2]) / a[s][0] if a[s][0] else math.nan for s in stems])
    fp = np.array([(a[s][3] - a[s][1]) - (b[s][3] - b[s][1]) for s in stems], dtype=float)
    return r75, fp


def own_data_section(images):
    from scipy.stats import spearmanr

    from e05_competition_eval import read_labels, validation_images

    dataset = DATASET.resolve(strict=True)
    stems = [p.stem for p in validation_images(Path(".e02-split/multimodal_val_30.txt"), dataset)]
    truth = {s: read_labels(dataset / "labels" / f"{s}.txt")[0] for s in stems}
    base = Path("runs/val/route2")
    names = {"rgb0": "route2-e1-rgb-b8-w4-1024", "rgbdt0": "route2-e1-rgbdt-b8-w4-1024",
             "rgb1": "route2-e1s1-rgb-b8-w4-1024", "rgbdt1": "route2-e1s1-rgbdt-b8-w4-1024"}
    h = {k: hits(base / v / "results.zip", truth, stems) for k, v in names.items()}
    by_stem = {Path(r["name"]).stem: r for r in images}
    feat = {key: np.array([float(by_stem[s][key]) for s in stems]) for key in ("depth_invalid", "rgb_lum", "ir_std", "ir_sat", "n_gt")}
    feat["ir_shift"] = np.array([math.hypot(float(by_stem[s]["ir_dx"]), float(by_stem[s]["ir_dy"])) for s in stems])
    feat["ir_gain"] = np.array([float(by_stem[s]["ir_peak"]) - float(by_stem[s]["ir_center"]) for s in stems])
    feat["ir_grad_ratio"] = np.array([float(by_stem[s]["ir_grad"]) / max(float(by_stem[s]["rgb_grad"]), 1e-6) for s in stems])
    pairs = {"RGBDT-RGB seed0": ("rgbdt0", "rgb0"), "RGBDT-RGB seed1": ("rgbdt1", "rgb1"),
             "NULL RGB seed1-seed0": ("rgb1", "rgb0"), "NULL RGBDT seed1-seed0": ("rgbdt1", "rgbdt0")}
    delta = {name: image_delta(h[a], h[b], stems) for name, (a, b) in pairs.items()}
    lines = ["Per-image recall@IoU.75 (conf>=0.25) difference, 600 holdout images with ground truth. The two NULL rows compare the "
             "same configuration across seeds and give the scale of pure seed noise.", ""]
    lines += table(["pair", "mean d recall75", "SD of per-image d", "mean d FP@.5", "n"], [
        [name, f"{np.nanmean(v[0]):+.4f}", f"{np.nanstd(v[0]):.3f}", f"{np.nanmean(v[1]):+.2f}", int((~np.isnan(v[0])).sum())]
        for name, v in delta.items()])
    mean_delta = np.nanmean([delta["RGBDT-RGB seed0"][0], delta["RGBDT-RGB seed1"][0]], axis=0)
    null_delta = np.nanmean([delta["NULL RGB seed1-seed0"][0], delta["NULL RGBDT seed1-seed0"][0]], axis=0)
    lines += ["", "Spearman correlation of the per-image delta with image features (RGBDT-RGB averaged over two seed pairs vs the "
              "averaged null; |rho| of the null shows what noise alone produces):", ""]
    rows = []
    for key, values in feat.items():
        ok = ~np.isnan(mean_delta) & ~np.isnan(null_delta)
        r1, p1 = spearmanr(values[ok], mean_delta[ok])
        r0, p0 = spearmanr(values[ok], null_delta[ok])
        rows.append([key, f"{r1:+.3f}", f"{p1:.3f}", f"{r0:+.3f}", f"{p0:.3f}"])
    lines += table(["feature", "rho (RGBDT-RGB)", "p", "rho (null)", "p"], rows)
    lines += ["", "Mean per-image delta by feature tertile (RGBDT-RGB, two seed pairs averaged; null in brackets, SE about SD/sqrt(n)):", ""]
    rows = []
    for key in ("depth_invalid", "rgb_lum", "ir_std", "ir_shift", "ir_gain"):
        cuts = np.nanpercentile(feat[key], [33.3, 66.7])
        bins = np.digitize(feat[key], cuts)
        for b, label in enumerate(("low", "mid", "high")):
            m = (bins == b) & ~np.isnan(mean_delta)
            se = np.nanstd(mean_delta[m]) / math.sqrt(m.sum())
            rows.append([key, label, int(m.sum()), f"{np.nanmean(mean_delta[m]):+.4f} ({np.nanmean(null_delta[m]):+.4f})", f"{se:.4f}"])
    lines += table(["feature", "tertile", "n", "mean delta (null)", "SE"], rows)
    return lines


def run_report():
    images, gt = load(OUT / "image_features.csv"), load(OUT / "gt_features.csv")
    for r in gt:
        r["cls_name"] = CLASSES[int(r["cls"])]
    img = {r["name"]: r for r in images}
    for r in gt:
        r["style"], r["res"] = img[r["name"]]["style"], img[r["name"]]["res"]
    inv = num(images, "depth_invalid")
    res = np.array([r["res"] for r in images])
    out = [f"# Modality reliability diagnostics (Train2000, {len(images)} images, {len(gt)} boxes)", "",
           "## 1. Depth invalid fraction per image (value 0 after the loader's 16-bit >> 8)", ""]
    out += table(["group", "invalid fraction"], [[g, pct(inv[res == g])] for g in ("1080p", "360p")] + [["all", pct(inv)]])
    hist = np.histogram(inv, bins=np.linspace(0, 1, 11))[0]
    out += ["", "Histogram of invalid fraction, bins of 0.1 from 0 to 1: " + " ".join(map(str, hist)), ""]
    named = [(r["scene"], float(r["depth_invalid"])) for r in images if r["style"] == "named_sequence"]
    counts = {s: sum(1 for x, _ in named if x == s) for s in {x for x, _ in named}}
    keep = [(s, v) for s, v in named if counts[s] >= 5]
    out.append(f"Between-sequence share of variance (eta^2) over named sequences with >=5 images "
               f"({len({s for s, _ in keep})} sequences, {len(keep)} images): "
               f"{eta_squared(np.array([v for _, v in keep]), [s for s, _ in keep]):.3f}")
    out.append("Image-level depth invalid fraction by style: " + "; ".join(
        f"{s}: median {med(inv[np.array([r['style'] == s for r in images])])}" for s in sorted({r['style'] for r in images})))
    out += ["", "## 2. Depth validity inside the box, at its border and in the background", ""]
    d_core, d_in, d_out = num(gt, "d_core"), num(gt, "d_ringin"), num(gt, "d_ringout")
    far = num([r for r in images if int(r["n_gt"]) > 0], "depth_far_valid")
    whole = 1 - num([r for r in images if int(r["n_gt"]) > 0], "depth_invalid")
    out += table(["region", "valid fraction"], [["box core (central 60%)", pct(d_core)], ["box inner border ring", pct(d_in)],
                                                 ["outer ring (+20%)", pct(d_out)], ["far background (images with GT)", pct(far)],
                                                 ["whole image (images with GT)", pct(whole)]])
    ok = ~np.isnan(d_core) & ~np.isnan(d_out)
    out.append(f"\nPaired per box: median(core - outer ring) = {np.median(d_core[ok] - d_out[ok]):+.3f}; "
               f"core valid < 0.5 for {np.mean(d_core[ok] < 0.5):.3f} of boxes; outer ring < 0.5 for {np.mean(d_out[ok] < 0.5):.3f}; "
               f"core < 0.8 for {np.mean(d_core[ok] < 0.8):.3f}.")
    out += ["", "## 3. By class", ""] + group_table(gt, lambda r: r["cls_name"], CLASSES)
    out += ["", "## 3b. By target size (sqrt of pixel area: small <32, medium 32-96, large >=96)", ""] + group_table(gt, lambda r: r["band"], BANDS)
    out += ["", "## 3c. By resolution group and scene-style proxy", ""] + group_table(gt, lambda r: r["res"], ("1080p", "360p"))
    out += [""] + group_table(gt, lambda r: r["style"], sorted({r["style"] for r in gt}))
    lum = np.array([float(img[r["name"]]["rgb_lum"]) for r in gt])
    cuts = np.percentile(lum, [33.3, 66.7])
    bins = np.digitize(lum, cuts)
    irc, rgbc = num(gt, "ir_contrast"), num(gt, "rgb_contrast")
    out += ["", "## 4. RGB vs IR local contrast by RGB brightness tertile (does IR help where RGB is weak?)", ""]
    out += table(["RGB brightness", "GT", "RGB contrast (med)", "IR contrast (med)", "IR>RGB"], [
        [label, int((bins == b).sum()), med(rgbc[bins == b]), med(irc[bins == b]), frac(irc > rgbc, bins == b)]
        for b, label in enumerate(("dark", "mid", "bright"))])
    out.append(f"\nIR gray-equal (all three IR channels identical) in {np.mean([int(r['ir_gray_equal']) for r in images]):.3f} of images.")
    out += ["", "## 5. Registration (best shift of the gradient map inside +-16 work px; pixels at original scale)", ""]
    rows = []
    for label, dx, dy, peak, center in (("RGB-IR", "ir_dx", "ir_dy", "ir_peak", "ir_center"), ("RGB-Depth", "d_dx", "d_dy", "d_peak", "d_center")):
        for g in ("1080p", "360p"):
            m = res == g
            shift = np.hypot(num(images, dx), num(images, dy))[m]
            ok = ~np.isnan(shift)
            if not ok.any():
                rows.append([label, g, 0, "-", "-", "-", "-", "-"])
                continue
            gain = (num(images, peak) - num(images, center))[m][ok]
            rows.append([label, g, int(ok.sum()), f"{np.median(shift[ok]):.1f}", f"{np.mean(shift[ok] > 4):.3f}",
                         f"{np.mean(shift[ok] > 16):.3f}", f"{np.median(num(images, peak)[m][ok]):.3f}", f"{np.median(gain):.4f}"])
    out += table(["pair", "group", "n", "median |shift| px", "|shift|>4 px", ">16 px", "median peak NCC", "median gain (peak-zero shift)"], rows)
    out.append("\nA small |shift| with a high peak means the edge maps agree. A low peak means the check is uninformative for that image. "
               "RGB-Depth edges are physically different signals, so this is only a coarse alignment check.")
    out += ["", "## 6. Own holdout data: where does adding IR and Depth change per-image results?", ""]
    out += own_data_section(images)
    text = "\n".join(out) + "\n"
    (OUT / "report.md").write_text(text, encoding="utf-8")
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("features", "report"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--procs", type=int, default=8)
    args = parser.parse_args()
    run_features(args.limit, args.procs) if args.mode == "features" else run_report()


if __name__ == "__main__":
    main()
