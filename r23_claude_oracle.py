"""R23 Claude: Oracle ladder between the V10 candidate pool and the final top-100 output (H600, CPU only).

Every number printed here that uses GT-selected boxes is an IDEALISED ORACLE, not a deployable gain.
No Test1000, no detector inference/training, no CUDA.  Run from the repo root on Windows (fusion env):
  python r23_claude_oracle.py --output runs/val/mmd-r23-claude/oracle-full   [--limit N for smoke only]
The V10 replay must reproduce the frozen R20/R22 prediction hash and AP, otherwise the run aborts before any oracle.
"""
import argparse, gzip, hashlib, json, sys, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np
from ensemble_boxes.ensemble_boxes_wbf import prefilter_boxes, get_weighted_box, find_matching_box_fast
import r22_claude_research as Q
import e05_competition_eval as E
from e05_competition_eval import Box
from e06_inference_eval import PRIMARY
from postproc_eval import submit
from r9_cpu.util import iou_matrix

THR = np.array(E.IOU_THRESHOLDS)
FROZEN_V10_SHA = "4740185dd498b7d49db210f8f525d863cd9b6fdddc11183b4eb7ddeee1943e8e"   # R20/R22 V10 H600 prediction blob
FROZEN_V10_MAP = .58462119
STATE = {}


# ------------------------------------------------------------------------------------ V10 with cluster tracking
def fuse_track(per, iou, ws, thr):
    """Replica of ensemble_boxes.weighted_boxes_fusion(conf_type='avg') that also returns each cluster's member rows.
    Uses the library's own prefilter/matching/weighting functions so the output is bit-identical (checked against the frozen hash)."""
    boxes = [[[min(max(v, 0.0), 1.0) for v in b.xyxy] for b in m] for m in per]
    scores = [[b.confidence for b in m] for m in per]
    labels = [[b.category for b in m] for m in per]
    weights = np.array(ws)
    filt = prefilter_boxes(boxes, scores, labels, weights, thr)
    if not filt:
        return dict(xyxy=np.zeros((0, 4)), score=np.zeros(0), label=np.zeros(0, int), members=[])
    rows, members = [], []
    for label in filt:
        bx = filt[label]
        new, wb = [], np.empty((0, 8))
        for j in range(len(bx)):
            idx, _ = find_matching_box_fast(wb, bx[j], iou)
            if idx != -1:
                new[idx].append(bx[j]); wb[idx] = get_weighted_box(new[idx], "avg")
            else:
                new.append([bx[j].copy()]); wb = np.vstack((wb, bx[j].copy()))
        for i in range(len(new)):
            wb[i, 1] = wb[i, 1] * min(len(weights), len(new[i])) / weights.sum()
        rows.append(wb); members += [np.array(n) for n in new]
    allb = np.concatenate(rows, axis=0)
    order = allb[:, 1].argsort()[::-1]
    return dict(xyxy=allb[order, 4:], score=allb[order, 1], label=allb[order, 0].astype(int), members=[members[i] for i in order])


def emit(xyxy, score, label):
    return [Box(int(c), ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1), min(float(s), 1.0))
            for (x1, y1, x2, y2), s, c in zip(xyxy, score, label)]


def blob_sha(rows):
    raw = {s: [[int(b.category), *map(float, b.xywh), float(b.confidence)] for b in r] for s, r in rows.items()}
    return hashlib.sha256(gzip.compress(json.dumps(raw, allow_nan=False).encode(), mtime=0)).hexdigest()


# ------------------------------------------------------------------------------------ exact-equivalent fast scorer
def prep_gt():
    D = Q.D
    gid = 0
    by, allg, band, cls_of = {}, {}, [], []
    for s in D["stems"]:
        W, H = D["dims"][s]
        allg[s] = []
        for g in D["truth"][s]:
            side = (g.xywh[2] * W * g.xywh[3] * H) ** .5
            band.append(0 if side < 32 else 1 if side < 96 else 2); cls_of.append(g.category)
            by.setdefault((s, g.category), []).append((gid, g.xyxy)); allg[s].append((g.category, g.xyxy)); gid += 1
    STATE.update(gt_by=by, gt_all=allg, gt_band=np.array(band), gt_cls=np.array(cls_of))


def score_table(preds, cap=100, anatomy=False):
    """Same greedy one-to-one matching / strict-recall AP101 as e05_competition_eval.score_competition, plus
    GT-size-stratified AP (a prediction matched to an out-of-band GT is ignored) and FP anatomy."""
    by, band, gcls = STATE["gt_by"], STATE["gt_band"], STATE["gt_cls"]
    counts = np.bincount(gcls, minlength=12)
    ap = np.zeros((12, 10)); apb = np.full((3, 12, 10), np.nan)
    ana = {"0.5": {}, "0.75": {}} if anatomy else None
    for c in range(12):
        items = []
        for s, boxes in preds.items():
            bl = E.top_predictions(boxes) if cap else sorted(filter(E.valid_box, boxes), key=lambda b: -b.confidence)
            items += [(s, b.confidence, b.xyxy) for b in bl if b.category == c]
        items.sort(key=lambda r: -r[1])
        cands = []
        for s, _, xy in items:
            cs = [(g, E.iou(xy, gxy)) for g, gxy in by.get((s, c), ())]
            cs.sort(key=lambda p: -p[1]); cands.append(cs)
        ids = np.full((10, len(items)), -1)
        for ti, t in enumerate(THR):
            used = set()
            for k, cs in enumerate(cands):
                for g, ov in cs:
                    if ov >= t and g not in used:
                        used.add(g); ids[ti, k] = g; break
        inb = [(band == b) & (gcls == c) for b in range(3)]
        for ti in range(10):
            ap[c, ti] = E.ap101([g >= 0 for g in ids[ti]], counts[c])
            for b in range(3):
                if inb[b].sum():
                    seq = [True if (g >= 0 and inb[b][g]) else False for g in ids[ti] if not (g >= 0 and not inb[b][g])]
                    apb[b, c, ti] = E.ap101(seq, int(inb[b].sum()))
        if anatomy:
            qs = np.array([max([E.iou(xy, gxy) for _, gxy in by.get((s, c), ())] + [0.0]) for s, _, xy in items])
            qo = np.array([max([E.iou(xy, gxy) for cc, gxy in STATE["gt_all"][s] if cc != c] + [0.0]) for s, _, xy in items])
            for tname, ti in (("0.5", 0), ("0.75", 5)):
                t = THR[ti]; m = ids[ti] >= 0
                last_tp = np.where(m)[0].max() if m.any() else -1
                fp = ~m
                cat = np.where(qs >= t, "duplicate", np.where(qo >= t, "class_confusion",
                       np.where(qs >= .5, "loc_near_miss", np.where(qs >= .1, "weak_overlap", "background"))))
                for k in np.where(fp)[0]:
                    d = ana[tname].setdefault(str(cat[k]), [0, 0]); d[0] += 1; d[1] += int(k < last_tp)
                ana[tname].setdefault("TP", [0, 0]); ana[tname]["TP"][0] += int(m.sum())
    with np.errstate(all="ignore"):
        bandmap = [float(np.nanmean(np.nanmean(apb[b], axis=1))) for b in range(3)]
        band_by_iou = [[float(np.nanmean(apb[b][:, ti])) for ti in range(10)] for b in range(3)]
    out = {"mAP": float(ap.mean()), "by_iou": [float(x) for x in ap.mean(0)], "per_class": [float(x) for x in ap.mean(1)],
           "band_mAP": bandmap, "band_by_iou": band_by_iou}
    if anatomy:
        out["anatomy"] = ana
    return out


# ------------------------------------------------------------------------------------ association / oracle variants
def attach_gt(T):
    D = Q.D
    for s, t in T.items():
        g = D["truth"][s]
        gx = np.array([b.xyxy for b in g]).reshape(-1, 4); gc = np.array([b.category for b in g], int)
        n = len(t["score"]); t["gx"], t["gc"] = gx, gc
        if len(g) and n:
            m = iou_matrix(t["xyxy"], gx)
            same = (t["label"][:, None] == gc[None, :]); ms = m * same
            t["q"], t["g"] = ms.max(1), ms.argmax(1)
            ma = np.where(same, -1.0, m)
            t["qo"], t["go"] = ma.max(1), ma.argmax(1)       # best IoU against a GT of ANOTHER class
        else:
            t["q"], t["g"], t["qo"], t["go"] = np.zeros(n), -np.ones(n, int), np.zeros(n), -np.ones(n, int)
        t["g"] = np.where(t["q"] > 0, t["g"], -1)
        bm = t["xyxy"].copy(); bq = t["q"].copy()
        for f in np.where(t["q"] > 0)[0]:
            mem = t["members"][f][:, 4:8]; gg = gx[t["g"][f]]
            mi = iou_matrix(mem, gg[None, :])[:, 0]; j = mi.argmax()
            if mi[j] > bq[f]:
                bm[f], bq[f] = mem[j], mi[j]
        t["mem_xyxy"], t["mem_q"] = bm, bq


def dedup_scores(score, q, g, thr=.5):
    """Quality oracle with duplicate suppression: per GT only the best-IoU box is promoted above everything else."""
    s2 = .01 * score; best = {}
    for f in np.where((q >= thr) & (g >= 0))[0]:
        k = int(g[f])
        if k not in best or q[f] > q[best[k]]:
            best[k] = f
    for f in best.values():
        s2[f] = .5 + .5 * q[f]
    return s2


def variant(T, kind):
    out = {}
    for s, t in T.items():
        xy, sc, lb = t["xyxy"].copy(), t["score"].copy(), t["label"].copy()
        q, g = t["q"], t["g"]
        keep = np.ones(len(sc), bool)
        if kind == "base":
            pass
        elif kind == "A1_coord_member_oracle":
            hit = t["mem_q"] > q; xy[hit] = t["mem_xyxy"][hit]
        elif kind in ("A3_coord_perfect_q50", "A4_coord_perfect_q75"):
            tau = .5 if kind.endswith("q50") else .75
            hit = (q >= tau) & (g >= 0); xy[hit] = t["gx"][g[hit]]
        elif kind == "B1_rank_quality_dedup_oracle":
            sc = dedup_scores(sc, q, g)
        elif kind == "B2_dedup_only_oracle":
            best = {}
            for f in np.where((q >= .5) & (g >= 0))[0]:
                k = int(g[f])
                if k not in best or sc[f] > sc[best[k]]:
                    best[k] = f
            keep = np.ones(len(sc), bool)
            for f in np.where((q >= .5) & (g >= 0))[0]:
                keep[f] = best[int(g[f])] == f
        elif kind == "B3_class_fix_oracle":
            hit = (q < .5) & (t["qo"] >= .5) & (t["go"] >= 0); lb[hit] = t["gc"][t["go"][hit]]
        elif kind == "C1_joint_member_rank":
            hit = t["mem_q"] > q; xy[hit] = t["mem_xyxy"][hit]
            sc = dedup_scores(sc, t["mem_q"], g)
        elif kind == "C2_joint_perfect_coord_rank":
            hit = (q >= .5) & (g >= 0); xy[hit] = t["gx"][g[hit]]
            q2 = q.copy(); q2[hit] = 1.0
            sc = dedup_scores(sc, q2, g)
        elif kind == "C3_perfect_coord_only_dedup_keepscore":
            hit = (q >= .5) & (g >= 0); xy[hit] = t["gx"][g[hit]]
            best = {}
            for f in np.where(hit)[0]:
                k = int(g[f])
                if k not in best or sc[f] > sc[best[k]]:
                    best[k] = f
            keep = np.array([(not hit[f]) or best[int(g[f])] == f for f in range(len(sc))])
        else:
            raise KeyError(kind)
        out[s] = emit(xy[keep], sc[keep], lb[keep])
    return out


# ------------------------------------------------------------------------------------ coverage layers
def best_iou_per_gt(rows_by_stem):
    return np.concatenate([Q.best_ious(rows_by_stem[s], Q.D["truth"][s]) for s in Q.D["stems"]])


def coverage_layers(T, banks, final):
    D = Q.D
    raw_names = list(D["yolo"]) + ["R", "D", "F", "W"]
    raw = np.max(np.stack([best_iou_per_gt(D["banks"][n]) for n in raw_names]), axis=0)
    post = np.max(np.stack([best_iou_per_gt({s: b[s] for s in D["stems"]}) for b in banks]), axis=0)
    bank = {}   # fused boxes passing the production score cutoff, before the top-100 cut
    for s in D["stems"]:
        t = T[s]; keep = t["score"] > np.float32(float(PRIMARY))
        bank[s] = emit(t["xyxy"][keep], t["score"][keep], t["label"][keep])
    bank = best_iou_per_gt(bank)
    top = best_iou_per_gt(final)
    # cluster-consistent coverage: a member >= t exists in a cluster whose FUSED box also overlaps the GT >= .5 (cluster represents that GT)
    cc = {t_: np.zeros(len(raw), bool) for t_ in (.5, .75, .9, .95)}
    gi = 0; offs = {}
    for s in D["stems"]:
        offs[s] = gi; gi += len(D["truth"][s])
    for s in D["stems"]:
        t = T[s]
        for f in np.where(t["q"] >= .5)[0]:
            gg = t["g"][f]; mi = iou_matrix(t["members"][f][:, 4:8], t["gx"][gg][None, :])[:, 0].max()
            for t_ in cc:
                if mi >= t_:
                    cc[t_][offs[s] + gg] = True
    out = {"n_gt": int(len(raw)), "layers": {}}
    for name, v in (("raw_union_16sources", raw), ("post_member_union", post), ("fusion_bank", bank), ("final_top100", top)):
        out["layers"][name] = {str(t_): int((v >= t_).sum()) for t_ in (.5, .75, .9, .95)}
        out["layers"][name]["mean_best_iou"] = float(v.mean())
    out["layers"]["cluster_consistent_member"] = {str(t_): int(cc[t_].sum()) for t_ in cc}
    band, cls = STATE["gt_band"], STATE["gt_cls"]
    out["by_band_at_0.9"] = {nm: {ln: int(((v >= .9) & (band == b)).sum()) for ln, v in
                                  (("raw", raw), ("post", post), ("bank", bank), ("final", top))} | {"n_gt": int((band == b).sum())}
                             for b, nm in enumerate(("small<32", "medium32-96", "large>=96"))}
    out["by_class_at_0.9"] = {E.CLASSES[c]: {ln: int(((v >= .9) & (cls == c)).sum()) for ln, v in
                                             (("raw", raw), ("post", post), ("bank", bank), ("final", top))} | {"n_gt": int((cls == c).sum())}
                              for c in range(12)}
    # stage-attributed GT loss counts (>= t): NMS/post-process, association (member good but its cluster does not represent GT),
    # coordinate averaging (cluster-consistent member good but fused box worse), top100 truncation.
    out["stage_loss_counts"] = {}
    for t_ in (.5, .75, .9, .95):
        r, p, c_, b_, f_ = (int((raw >= t_).sum()), int((post >= t_).sum()), int(cc[t_].sum()), int((bank >= t_).sum()), int((top >= t_).sum()))
        out["stage_loss_counts"][str(t_)] = {"raw": r, "post_member": p, "cluster_consistent_member": c_, "fusion_bank": b_, "final_top100": f_,
                                            "loss_postprocess": r - p, "loss_association": p - c_, "loss_bank_vs_member_consistent": c_ - b_,
                                            "loss_truncation": b_ - f_,
                                            "fused_hit_member_not_consistent": int(((bank >= t_) & ~cc[t_]).sum())}
    return out, raw, post, bank, top


def residual_stats(final):
    D = Q.D; rec = {0: [], 1: [], 2: []}
    for s in D["stems"]:
        W, H = D["dims"][s]; rows = final[s]
        for g in D["truth"][s]:
            best, bi = 0, None
            for b in rows:
                if b.category == g.category:
                    v = E.iou(b.xyxy, g.xyxy)
                    if v > best: best, bi = v, b
            if bi is None or best < .5: continue
            side = (g.xywh[2] * W * g.xywh[3] * H) ** .5; bnd = 0 if side < 32 else 1 if side < 96 else 2
            d = np.array(bi.xyxy) - np.array(g.xyxy)
            rec[bnd].append([best, *(d * np.array([W, H, W, H])), g.xywh[2] * W, g.xywh[3] * H])
    out = {}
    for b, nm in enumerate(("small<32", "medium32-96", "large>=96")):
        a = np.array(rec[b])
        if not len(a): continue
        px = a[:, 1:5]
        out[nm] = {"n": int(len(a)), "mean_iou": float(a[:, 0].mean()), "frac_iou>=.9": float((a[:, 0] >= .9).mean()),
                   "median_abs_edge_err_px": [float(np.median(np.abs(px[:, i]))) for i in range(4)],
                   "mean_signed_edge_err_px(x1,y1,x2,y2)": [float(px[:, i].mean()) for i in range(4)],
                   "std_edge_err_px": [float(px[:, i].std()) for i in range(4)],
                   "median_gt_w_px": float(np.median(a[:, 5])), "median_gt_h_px": float(np.median(a[:, 6])),
                   "median_abs_err_over_size": [float(np.median(np.abs(px[:, 0] / a[:, 5]))), float(np.median(np.abs(px[:, 1] / a[:, 6])))]}
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("phase", choices=["oracle"]); ap.add_argument("--output", required=True); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.output)
    assert not (out / "oracle.json").exists(), "refuse to overwrite an existing result"
    out.mkdir(parents=True, exist_ok=True)
    Q.LIMIT = a.limit
    t0 = time.monotonic()
    D = Q.load_all(); prep_gt()
    names, ws, thr = Q.build(Q.V10_SPEC)
    banks = [Q.get_bank(n, t) for n, t in zip(names, thr)]
    print("sources", len(names), "total weight", sum(ws), flush=True)
    T = {s: fuse_track([b[s] for b in banks], .75, ws, float(PRIMARY)) for s in D["stems"]}
    base = {s: submit(emit(T[s]["xyxy"], T[s]["score"], T[s]["label"]), 0) for s in D["stems"]}
    sha = blob_sha(base)
    ref = score_table(base, anatomy=True)
    off = E.score_competition(D["truth"], base)["mAP50-95"]
    print(f"V10 replay: sha={sha} fastAP={ref['mAP']:.10f} officialAP={off:.10f}", flush=True)
    assert abs(ref["mAP"] - off) < 1e-12, "fast scorer disagrees with the official scorer"
    if not a.limit:
        assert sha == FROZEN_V10_SHA, "V10 replay hash differs from the frozen R20/R22 prediction"
        assert abs(off - FROZEN_V10_MAP) < 5e-8
    attach_gt(T)
    res = {"limit": a.limit, "v10_sha256": sha, "frozen_sha256": FROZEN_V10_SHA, "v10_official_map": off, "variants": {"base": ref},
           "n_images": len(D["stems"]), "total_weight": float(sum(ws)), "n_sources": len(names)}
    cov, raw, post, bank, top = coverage_layers(T, banks, base)
    res["coverage"] = cov; res["residual_v10_final"] = residual_stats(base)
    print("coverage", json.dumps(cov["stage_loss_counts"]), flush=True)
    kinds = ["A1_coord_member_oracle", "A3_coord_perfect_q50", "A4_coord_perfect_q75", "B1_rank_quality_dedup_oracle", "B2_dedup_only_oracle",
             "B3_class_fix_oracle", "C1_joint_member_rank", "C2_joint_perfect_coord_rank", "C3_perfect_coord_only_dedup_keepscore"]
    for k in kinds:
        t1 = time.monotonic(); r = score_table(variant(T, k)); res["variants"][k] = r
        print(f"{k:42s} mAP {100*r['mAP']:.3f} (d {100*(r['mAP']-ref['mAP']):+.3f}) AP75 {100*r['by_iou'][5]:.2f} AP90 {100*r['by_iou'][8]:.2f} "
              f"AP95 {100*r['by_iou'][9]:.2f}  {time.monotonic()-t1:.0f}s", flush=True)
    # top-100 truncation effect of the production output (diagnostic only; the contest scorer always truncates)
    nocap = {s: [b for b in emit(T[s]["xyxy"], T[s]["score"], T[s]["label"]) if b.confidence > np.float32(float(PRIMARY))] for s in D["stems"]}
    res["variants"]["E1_no_top100_cap_diagnostic"] = score_table(nocap, cap=0)
    print("E1 no-cap mAP", res["variants"]["E1_no_top100_cap_diagnostic"]["mAP"], flush=True)
    res["seconds"] = time.monotonic() - t0
    (out / "oracle.json").write_text(json.dumps(res, indent=1) + "\n")
    print("done", f"{res['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
