"""R16 Sonnet architecture experiments (CPU, one thread, no CUDA, no Test1000, no GT in deployed features).

  mode  - clustering-free fusion on RAW candidates: global flat-kernel mean-shift modes (every candidate is a seed),
          one-vote-per-source confidence, mode NMS. No greedy cluster, no WBF.
  grad  - image-gradient edge localisation: prerequisite correlation test + scene-disjoint OOF edge refinement of V09 boxes.

Usage (repo root):  nice -n 10 python r16_sonnet_arch.py mode [--limit N]   |   python r16_sonnet_arch.py grad
"""
import argparse
import json
import os
from pathlib import Path
import pickle
import time

for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np

import r14_astra_research as research
import r15_score
import r15_sonnet_research as lib
import r16_sonnet_research as r16
from r9_cpu.util import iou_matrix

OUT = r16.OUT
KEYS = research.KEYS
CUT = lib.CUTOFF


# ----------------------------------------------------------------------------- mode-seeking fusion on raw candidates
def mode_fuse(per_model, weights, rad=.75, nms_iou=.75, geom="all", iters=8, conf_mode="onevote"):
    """per_model: list (source) of Box lists. Returns list of (label, conf, xyxy). Frozen design:
    seeds = all candidates; mean-shift with a flat kernel IoU>=rad weighted by score*source_weight; confidence =
    sum over sources of that source's best member score*weight / total weight (== WBF avg when no source repeats);
    greedy NMS among modes at nms_iou."""
    W = float(np.sum(weights))
    lab, sc, bx, src = [], [], [], []
    for k, m in enumerate(per_model):
        for b in m:
            x1, y1, x2, y2 = (min(max(v, 0.0), 1.0) for v in b.xyxy)
            if b.confidence < CUT or (x2 - x1) * (y2 - y1) == 0:
                continue
            lab.append(b.category); sc.append(b.confidence * weights[k]); bx.append((x1, y1, x2, y2)); src.append(k)
    if not lab:
        return []
    lab, sc, bx, src = np.array(lab), np.array(sc), np.array(bx), np.array(src)
    out = []
    for c in np.unique(lab):
        sel = lab == c
        B, s, sr = bx[sel], sc[sel], src[sel]
        M = B.copy()
        for _ in range(iters):
            A = iou_matrix(M, B) >= rad
            w = A * s[None]
            tot = w.sum(1, keepdims=True)
            Mn = np.where(tot > 0, (w @ B) / np.maximum(tot, 1e-12), M)
            done = np.abs(Mn - M).max() < 1e-5
            M = Mn
            if done:
                break
        A = iou_matrix(M, B) >= rad
        best = np.zeros((len(M), 15)); arg = np.zeros((len(M), 15), int)
        for k in np.unique(sr):
            cols = np.flatnonzero(sr == k)
            v = A[:, cols] * s[cols][None]
            best[:, k] = v.max(1); arg[:, k] = cols[v.argmax(1)]
        conf = best.sum(1) / W
        if conf_mode == "wbf":   # WBF-style: all members in the neighbourhood vote, scaled by min(15, n)/W
            n = A.sum(1)
            conf = (A * s[None]).sum(1) / np.maximum(n, 1) * np.minimum(15, n) / W
        if geom == "top":   # geometry from each source's single best member only
            wk = best[:, :, None]
            M = (wk * B[arg]).sum(1) / np.maximum(best.sum(1)[:, None], 1e-12)
        order = np.argsort(-conf, kind="stable")[:300]
        M, conf = M[order], conf[order]
        keep = _greedy(iou_matrix(M, M), nms_iou, len(M)) if len(M) else []
        out += [(int(c), float(conf[i]), M[i]) for i in keep]
    out.sort(key=lambda t: -t[1])
    return out


def _greedy(I, thr, n):
    keep, dead = [], np.zeros(n, bool)
    for i in range(n):
        if dead[i]:
            continue
        keep.append(i)
        dead |= I[i] >= thr
    return keep


def to_rows(out):
    return lib.submit([r16.box_of(l, c, b) for l, c, b in out], 0)


MODE_CASES = {  # frozen before any score; first is the primary
    "M1_flat75_nms75": dict(rad=.75, nms_iou=.75, geom="all"),
    "M1_flat75_nms90": dict(rad=.75, nms_iou=.90, geom="all"),
    "M2_flat75_nms75_topgeom": dict(rad=.75, nms_iou=.75, geom="top"),
}


def phase_mode(args):
    d = lib.load_all(args.limit)
    stems = d["stems"]
    base_rows = {}
    packed = pickle.loads(r16.CLUSTERS.read_bytes())
    base_rows = r16.packed_rows(packed, stems)
    base = research.metrics(d["truth"], base_rows)
    ledger = {"V09": {k: base[k] for k in KEYS}, "images": len(stems)}
    for name, cfg in MODE_CASES.items():
        t0 = time.monotonic()
        rows = {}
        for i, s in enumerate(stems):
            rows[s] = to_rows(mode_fuse(lib.per_model_lists(d, s, d["names"]), d["weights"], **cfg))
            if i % 100 == 0:
                print(name, i, f"{time.monotonic() - t0:.0f}s", flush=True)
        sc = research.metrics(d["truth"], rows)
        tag = "limit" if args.limit else "full"
        research.cache(OUT / "predictions" / f"{tag}_{name}.json.gz", rows)
        ledger[name] = {"cfg": cfg, "metrics": {k: sc[k] for k in KEYS}, "delta_v09_pp": {k: 100 * (sc[k] - base[k]) for k in KEYS},
                        "seconds": time.monotonic() - t0}
        print(name, {k: round(v, 3) for k, v in ledger[name]["delta_v09_pp"].items()}, flush=True)
    r16.save(("mode_limit%d.json" % args.limit) if args.limit else "mode.json", ledger)



# ----------------------------------------------------------------------------- image-gradient edge localisation
IMG = Path("runs/data/r11-ir-uint8/Train2000/visible")


def read_gray(stem):
    import cv2
    for ext in (".png", ".jpg"):
        f = IMG / (stem + ext)
        if f.exists():
            im = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
            assert im is not None, f
            return im
    raise FileNotFoundError(stem)


def edge_features(im, box):
    """box normalized xyxy -> per-edge (peak offset / size, peak strength) for x1,y1,x2,y2 using |Sobel| profiles
    perpendicular to the edge. Uses only the image and the candidate box (deployable)."""
    import cv2
    H, W = im.shape
    gx = np.abs(cv2.Sobel(im, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(im, cv2.CV_32F, 0, 1, ksize=3))
    x1, y1, x2, y2 = box[0] * W, box[1] * H, box[2] * W, box[3] * H
    w, h = max(x2 - x1, 2.0), max(y2 - y1, 2.0)
    out = []
    for e in range(4):
        vert = e in (0, 2)
        pos = (x1, y1, x2, y2)[e]
        size = w if vert else h
        r = int(min(40, max(2, round(.2 * size))))
        lo, hi = (y1 + .2 * h, y2 - .2 * h) if vert else (x1 + .2 * w, x2 - .2 * w)
        a, b = int(np.clip(round(lo), 0, (H if vert else W) - 1)), int(np.clip(round(hi), 1, H if vert else W))
        if b <= a:
            b = a + 1
        idx = np.clip(int(round(pos)) + np.arange(-r, r + 1), 0, (W if vert else H) - 1)
        prof = (gx[a:b][:, idx] if vert else gy[idx][:, a:b].T).mean(0)
        prof = np.convolve(prof, [1 / 3] * 3, mode="same")
        k = int(np.argmax(prof))
        out += [(k - r) / size, prof[k] / (prof.mean() + 1e-6)]
    return out


def phase_grad(args):
    from sklearn.ensemble import HistGradientBoostingRegressor
    d, packed = r16.load_packed()
    stems = d["stems"]
    base_rows = r16.packed_rows(packed, stems)
    base = research.metrics(d["truth"], base_rows)
    fold_of, _ = lib.folds_for(stems)
    X, Y, M, meta = [], [], [], []   # features, edge errors (nan if unmatched), matched flag, (image, row)
    t0 = time.monotonic()
    for n, s in enumerate(stems):
        im = read_gray(s)
        gl = np.array([b.category for b in d["truth"][s]], int)
        gx = np.array([b.xyxy for b in d["truth"][s]], float).reshape(-1, 4)
        for r_, b in enumerate(base_rows[s]):
            box = np.array(b.xyxy)
            f = edge_features(im, box)
            w, h = box[2] - box[0], box[3] - box[1]
            err, ok = np.full(4, np.nan), False
            if len(gl):
                m = iou_matrix(box[None], gx)[0] * (gl == b.category)
                j = int(m.argmax())
                if m[j] >= .5:
                    err = (gx[j] - box) / np.array([w, h, w, h]); ok = True
            X.append([*f, np.log(w * h), np.log(w / h), b.confidence, b.category]); Y.append(err); M.append(ok); meta.append((n, r_))
        if n % 100 == 0:
            print("grad feats", n, f"{time.monotonic() - t0:.0f}s", flush=True)
    X, Y, M = np.array(X), np.array(Y), np.array(M)
    img = np.array([m[0] for m in meta]); fold = np.array([fold_of[stems[i]] for i in img])
    res = {"boxes": len(X), "matched_iou50": int(M.sum()), "scope": "V09 top-100 boxes; image = visible PNG/JPG; |Sobel| edge profiles"}
    # prerequisite: does the gradient peak offset predict the true edge error? (pooled over the 4 edges, per edge, by strength tercile)
    pre = {}
    for e, name in enumerate(("x1", "y1", "x2", "y2")):
        po, st, y = X[M, 2 * e], X[M, 2 * e + 1], Y[M, e]
        ok = np.abs(y) < .5
        hi = st > np.median(st)
        pre[name] = {"pearson_all": float(np.corrcoef(po[ok], y[ok])[0, 1]), "pearson_high_strength": float(np.corrcoef(po[ok & hi], y[ok & hi])[0, 1]),
                     "std_true_err": float(y[ok].std()), "std_peak_offset": float(po[ok].std())}
    res["prerequisite"] = pre
    # scene-disjoint OOF regression of the true edge error
    pred = np.zeros((len(X), 4)); r2 = {}
    P = dict(max_iter=100, learning_rate=.08, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=1.0, early_stopping=False, random_state=0)
    for f in range(5):
        tr, te = (fold != f) & M, fold == f
        for e in range(4):
            ok = tr & (np.abs(Y[:, e]) < .5)
            m = HistGradientBoostingRegressor(categorical_features=[X.shape[1] - 1], **P).fit(X[ok], Y[ok, e])
            pred[te, e] = m.predict(X[te])
    for e, name in enumerate(("x1", "y1", "x2", "y2")):
        ev = M & (np.abs(Y[:, e]) < .5)
        r2[name] = float(1 - ((Y[ev, e] - pred[ev, e]) ** 2).sum() / (Y[ev, e] ** 2).sum())   # vs predicting zero shift
    res["oof_r2_vs_zero_shift"] = r2
    ledger = {"V09": {k: base[k] for k in KEYS}}
    for name, alpha in (("grad_alpha1.0", 1.0), ("grad_alpha0.5", .5)):   # pre-registered
        rows = {s: [] for s in stems}
        for k, (i, r_) in enumerate(meta):
            b = base_rows[stems[i]][r_]
            box = np.array(b.xyxy); w, h = box[2] - box[0], box[3] - box[1]
            nb = np.clip(box + alpha * pred[k] * np.array([w, h, w, h]), 0, 1)
            rows[stems[i]].append(r16.box_of(b.category, b.confidence, nb) if nb[2] > nb[0] and nb[3] > nb[1] else b)
        sc = research.metrics(d["truth"], {s: lib.submit(v, 0) for s, v in rows.items()})
        ledger[name] = {"metrics": {k_: sc[k_] for k_ in KEYS}, "delta_v09_pp": {k_: 100 * (sc[k_] - base[k_]) for k_ in KEYS}}
        print(name, {k_: round(v, 3) for k_, v in ledger[name]["delta_v09_pp"].items()}, flush=True)
    res["cases"] = ledger
    print(json.dumps({"prerequisite": pre, "oof_r2": r2}, indent=1))
    np.savez_compressed(OUT / "grad_oof.npz", X=X, Y=Y, M=M, pred=pred, fold=fold, img=img)
    r16.save("grad.json", res)


# ----------------------------------------------------------------------------- ProbEn-style confidence pools (no labels)
EPS = float(CUT)  # absent source = the score floor (pre-registered, not tuned)


def probs_pool(packed, kind):
    """ProbEn-inspired (Chen et al., ECCV 2022) very-late fusion of scores: per-source best score s_k (absent -> EPS),
    pooled with weights w_k/W as a geometric mean ('geo') or in log-odds space ('logit'). Geometry/clusters stay V09."""
    new = {}
    for s, p in packed.items():
        conf = np.zeros(len(p["conf"]))
        for i, M in enumerate(p["members"]):
            sc = M[:, 1] / M[:, 2]; src = M[:, 3].astype(int); w = M[:, 2]
            best = np.full(15, EPS); wk = np.zeros(15)
            for k in np.unique(src):
                best[k] = max(sc[src == k].max(), EPS)
            wk_all = np.zeros(15)
            wk_all[src] = w
            W = 11.5
            wn = wk_all.copy()
            # absent sources carry their registered weight too
            for k in range(15):
                if wn[k] == 0:
                    wn[k] = (3.5 * (np.array([.5, 1, .5, 1, 1, .5, 1, 2, 1, 1, .5, 1])[k] / 11) if k < 12 else (2, 2, 4)[k - 12])
            wn = wn / wn.sum()
            if kind == "geo":
                conf[i] = float(np.exp((wn * np.log(best)).sum()))
            else:
                lg = np.log(best / (1 - np.minimum(best, 1 - 1e-6)))
                conf[i] = float(1 / (1 + np.exp(-(wn * lg).sum())))
        new[s] = conf
    return new


def phase_probs(args):
    d, packed = r16.load_packed()
    stems = d["stems"]
    base = research.metrics(d["truth"], r16.packed_rows(packed, stems))
    ledger = {"V09": {k: base[k] for k in KEYS}}
    for name in ("geo", "logit"):
        conf = probs_pool(packed, name)
        rows = {s: lib.submit([r16.box_of(l, c, b) for l, c, b in zip(packed[s]["label"], conf[s], packed[s]["box"])], 0) for s in stems}
        sc = research.metrics(d["truth"], rows)
        ledger["probs_" + name] = {"metrics": {k: sc[k] for k in KEYS}, "delta_v09_pp": {k: 100 * (sc[k] - base[k]) for k in KEYS},
                                   "note": "clusters limited to cached top-300 by V09 confidence"}
        print(name, {k: round(v, 3) for k, v in ledger["probs_" + name]["delta_v09_pp"].items()}, flush=True)
    r16.save("probs.json", ledger)


# ----------------------------------------------------------------------------- cluster-free geometry hypotheses from the RAW pool
POOL_CASES = {"raw_all15_l0.1": (tuple(range(15)), .1), "raw_hetero_l0.1": ((12, 13, 14), .1)}   # pre-registered
POOL_DUP_IOU = .98


def phase_pool(args):
    d = lib.load_all(args.limit)
    stems = d["stems"]
    packed = pickle.loads(r16.CLUSTERS.read_bytes())
    base_rows = r16.packed_rows(packed, stems)
    base = research.metrics(d["truth"], base_rows)
    ledger = {"V09": {k: base[k] for k in KEYS}}
    for name, (srcs, lam) in POOL_CASES.items():
        t0 = time.monotonic(); rows, added = {}, 0
        for s in stems:
            p = packed[s]
            boxes = [r16.box_of(l, c, b) for l, c, b in zip(p["label"], p["conf"], p["box"])]
            per = lib.per_model_lists(d, s, d["names"])
            for k in srcs:
                cand = [b for b in per[k] if b.confidence >= CUT]
                if not cand:
                    continue
                cl = np.array([b.category for b in cand]); cx = np.array([[min(max(v, 0.0), 1.0) for v in b.xyxy] for b in cand])
                cs = np.array([b.confidence for b in cand])
                m = iou_matrix(cx, p["box"]) * (cl[:, None] == p["label"][None, :]) if len(p["box"]) else np.zeros((len(cand), 0))
                far = (m.max(1) if m.shape[1] else np.zeros(len(cand))) < POOL_DUP_IOU
                for i in np.flatnonzero(far & ((cx[:, 2] - cx[:, 0]) * (cx[:, 3] - cx[:, 1]) > 0)):
                    boxes.append(r16.box_of(cl[i], cs[i] * lam, cx[i])); added += 1
            rows[s] = lib.submit(boxes, 0)
        sc = research.metrics(d["truth"], rows)
        ledger[name] = {"sources": list(srcs), "lam": lam, "added_boxes": added, "metrics": {k: sc[k] for k in KEYS},
                        "delta_v09_pp": {k: 100 * (sc[k] - base[k]) for k in KEYS}, "seconds": time.monotonic() - t0}
        print(name, {k: round(v, 3) for k, v in ledger[name]["delta_v09_pp"].items()}, "added", added, flush=True)
    r16.save(("pool_limit%d.json" % args.limit) if args.limit else "pool.json", ledger)


# ----------------------------------------------------------------------------- pool2: lam sensitivity + displacement + bootstrap
POOL2_CASES = {"raw_hetero_l0.1": ((12, 13, 14), .1), "raw_hetero_l0.03": ((12, 13, 14), .03)}   # one added point, registered now


def phase_pool2(args):
    from r4b_evaluate import rank_diagnostics, scene_resamples
    from r9_validate_cpu import weighted_metrics
    from r15_sonnet_learn import scene_blocks
    d = lib.load_all(0)
    stems = d["stems"]
    packed = pickle.loads(r16.CLUSTERS.read_bytes())
    base_rows = r16.packed_rows(packed, stems)
    base = research.metrics(d["truth"], base_rows)
    base_keys = {s: {(b.category, tuple(round(v, 9) for v in b.xywh)) for b in base_rows[s]} for s in stems}
    groups = scene_blocks(stems)
    samples = scene_resamples(list(groups.values()), len(stems), 300)
    ident = np.ones(len(stems), int)
    names5 = ["mAP50-95", "AP50", "AP75", "AP90", "AP95"]
    rk, ct, _ = rank_diagnostics(d["truth"], base_rows, d["dims"])
    tb = weighted_metrics(rk, ct, [ident, *samples])
    ledger = {"V09": {k: base[k] for k in KEYS}}
    for name, (srcs, lam) in POOL2_CASES.items():
        rows, added, displaced = {}, 0, 0
        for s in stems:
            p = packed[s]
            boxes = [r16.box_of(l, c, b) for l, c, b in zip(p["label"], p["conf"], p["box"])]
            per = lib.per_model_lists(d, s, d["names"])
            for k in srcs:
                cand = [b for b in per[k] if b.confidence >= CUT]
                if not cand:
                    continue
                cl = np.array([b.category for b in cand]); cx = np.array([[min(max(v, 0.0), 1.0) for v in b.xyxy] for b in cand])
                cs = np.array([b.confidence for b in cand])
                m = iou_matrix(cx, p["box"]) * (cl[:, None] == p["label"][None, :])
                for i in np.flatnonzero((m.max(1) < POOL_DUP_IOU) & ((cx[:, 2] - cx[:, 0]) * (cx[:, 3] - cx[:, 1]) > 0)):
                    boxes.append(r16.box_of(cl[i], cs[i] * lam, cx[i])); added += 1
            rows[s] = lib.submit(boxes, 0)
            kept = {(b.category, tuple(round(v, 9) for v in b.xywh)) for b in rows[s]}
            displaced += len(base_keys[s] - kept)
        sc = research.metrics(d["truth"], rows)
        research.cache(OUT / "predictions" / f"pool2_{name}.json.gz", rows)
        rk, ct, _ = rank_diagnostics(d["truth"], rows, d["dims"])
        tn = weighted_metrics(rk, ct, [ident, *samples])
        assert max(abs(tn[0, i] - sc[k]) for i, k in enumerate(names5)) < 1e-9
        delta = 100 * (tn - tb)
        ledger[name] = {"lam": lam, "sources": list(srcs), "added_boxes_in_pool": added, "v09_boxes_displaced_from_top100": displaced,
                        "metrics": {k: sc[k] for k in KEYS}, "delta_v09_pp": {k: 100 * (sc[k] - base[k]) for k in KEYS},
                        "bootstrap": {k: {"ci95_pp": np.quantile(delta[1:, i], [.025, .975]).tolist(), "positive_fraction": float((delta[1:, i] > 0).mean())}
                                      for i, k in enumerate(names5)},
                        "per_class_delta_pp": {c: {"mAP": 100 * (sc["per_class"][c]["AP50-95"] - base["per_class"][c]["AP50-95"]),
                                                   "AP95": 100 * (sc["per_class"][c]["by_iou"]["0.95"] - base["per_class"][c]["by_iou"]["0.95"])} for c in lib.CLASSES}}
        print(name, {k: round(v, 3) for k, v in ledger[name]["delta_v09_pp"].items()}, "displaced", displaced,
              {k: [round(x, 3) for x in v["ci95_pp"]] for k, v in ledger[name]["bootstrap"].items()}, flush=True)
    r16.save("pool2.json", ledger)


# Two attribution controls on the mode-seeking fuser, registered after M1 was scored (user-approved, final).
MODE2_CASES = {"C1_M1_with_wbf_confidence": dict(rad=.75, nms_iou=.75, geom="all", conf_mode="wbf"),
               "C2_M1_one_step_geometry": dict(rad=.75, nms_iou=.75, geom="all", iters=1)}


def phase_mode2(args):
    d = lib.load_all(0)
    stems = d["stems"]
    packed = pickle.loads(r16.CLUSTERS.read_bytes())
    base = research.metrics(d["truth"], r16.packed_rows(packed, stems))
    ledger = {"V09": {k: base[k] for k in KEYS}}
    for name, cfg in MODE2_CASES.items():
        t0 = time.monotonic()
        rows = {s: to_rows(mode_fuse(lib.per_model_lists(d, s, d["names"]), d["weights"], **cfg)) for s in stems}
        sc = research.metrics(d["truth"], rows)
        research.cache(OUT / "predictions" / f"full_{name}.json.gz", rows)
        ledger[name] = {"cfg": cfg, "metrics": {k: sc[k] for k in KEYS}, "delta_v09_pp": {k: 100 * (sc[k] - base[k]) for k in KEYS},
                        "seconds": time.monotonic() - t0}
        print(name, {k: round(v, 3) for k, v in ledger[name]["delta_v09_pp"].items()}, flush=True)
    r16.save("mode2.json", ledger)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("mode", "grad", "probs", "pool", "pool2", "mode2"))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"mode": phase_mode, "grad": phase_grad, "probs": phase_probs, "pool": phase_pool, "pool2": phase_pool2, "mode2": phase_mode2}[args.phase](args)
