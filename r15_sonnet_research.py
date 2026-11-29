"""R15 Sonnet: localization-quality-aware / decoupled fusion study on the frozen H600 pool.

CPU only, single thread, no Test1000, no CUDA. Reuses the R14 public loaders, the
competition scorer and the stock ensemble_boxes WBF matcher. Phases:

  repro  - rebuild V09 with a cluster tracer and prove bit-exact parity with postproc_eval.fuse
  diag   - pool coverage + oracle potential + pre-registered non-learned decoupling controls
  (later phases are added only if diag shows potential)

Usage (repo root):  python r15_sonnet_research.py <phase> --output runs/val/mmd-r15-sonnet [--limit N]
"""
import argparse
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time

for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
from ensemble_boxes.ensemble_boxes_wbf import find_matching_box_fast, get_weighted_box, prefilter_boxes

import r14_astra_research as research
from e05_competition_eval import Box, CLASSES, valid_box
from e06_inference_eval import PRIMARY
from postproc_eval import submit
from r9_cpu.d2_rt_duplicates_lib import nms
from r9_cpu.util import iou_matrix

V09 = {"Y": 3.5, "R": 2, "D": 2, "F": 4, "rf_nms": .70, "iou": .75}
CUTOFF = float(np.float32(PRIMARY))
LARGE = Path("runs/val/mmd-r15-jobs/job-20261129-003315/rf-large-1400")
KEEP = 300  # clusters stored per image (top100 is what is scored; the rest feeds rank diagnostics)
KEYS = research.KEYS
IOUS = (.5, .75, .9, .95)
SCENES = Path("runs/val/mmd-r4a-scene-reviewed.json")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    research.save(Path(path), value)


# ----------------------------------------------------------------------------- tracer
def trace(per_model, weights, iou_thr=.75):
    """WBF identical to ensemble_boxes.weighted_boxes_fusion(conf_type='avg', allows_overflow=False)
    that also returns the members of every cluster. Uses the library's own matcher/box functions."""
    boxes = [[[min(max(v, 0.0), 1.0) for v in b.xyxy] for b in m] for m in per_model]
    scores = [[b.confidence for b in m] for m in per_model]
    labels = [[b.category for b in m] for m in per_model]
    weights = np.array(weights)
    filtered = prefilter_boxes(boxes, scores, labels, weights, float(PRIMARY))
    if not filtered:
        return []
    groups, stacks = [], []
    for label in filtered:
        arr = filtered[label]
        new_boxes, wbox = [], np.empty((0, 8))
        for j in range(len(arr)):
            idx, _ = find_matching_box_fast(wbox, arr[j], iou_thr)
            if idx != -1:
                new_boxes[idx].append(arr[j])
                wbox[idx] = get_weighted_box(new_boxes[idx], "avg")
            else:
                new_boxes.append([arr[j].copy()])
                wbox = np.vstack((wbox, arr[j].copy()))
        for i, members in enumerate(new_boxes):
            wbox[i, 1] = wbox[i, 1] * min(len(weights), len(members)) / weights.sum()
        groups += [np.array(m) for m in new_boxes]
        stacks.append(wbox)
    overall = np.concatenate(stacks, axis=0)
    order = overall[:, 1].argsort()[::-1]
    return [{"label": int(overall[i, 0]), "conf": float(overall[i, 1]), "box": overall[i, 4:].copy(),
             "members": groups[i]} for i in order]


def cluster_to_box(c, xyxy=None, conf=None):
    x1, y1, x2, y2 = c["box"] if xyxy is None else xyxy
    s = c["conf"] if conf is None else conf
    return Box(int(c["label"]), ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1), min(float(s), 1.0))


def per_model_lists(d, stem, names):
    out = []
    for n in names:
        rows = d["banks"][n][stem]
        out.append(nms(rows, V09["rf_nms"]) if n == "F" else rows)
    return out


# ----------------------------------------------------------------------------- data
def load_all(limit=None):
    d = research.load()
    if limit:
        keep = d["stems"][:limit]
        d["stems"] = keep
        d["truth"] = {s: d["truth"][s] for s in keep}
    names, weights = research.components(d, V09)
    sys.path.insert(0, ".")
    import r15_score
    stems_all = d["stems"]
    large = {}
    for tag in ("final", "best"):
        rep = r15_score.read(LARGE / tag / "report.json")
        assert rep["training_images"] == 1400 and not rep["h600_training_overlap"]
        assert r15_score.sha(LARGE / tag / "candidates.json.gz") == rep["candidate_sha256"]
        bank = r15_score.read_candidate_rows(LARGE / tag / "candidates.json.gz", research.load(members=False)["stems"])
        large[tag] = {s: bank[s] for s in stems_all}
    d["large"] = large
    d["names"], d["weights"] = names, np.array(weights)
    return d


def folds_for(stems, n=5):
    groups = json.loads(SCENES.read_bytes())["scene_groups"]
    sizes = {}
    for s in stems:
        sizes.setdefault(groups[s], []).append(s)
    # deterministic greedy balancing by image count; ties broken by scene id
    fold_of, load = {}, [0] * n
    for scene in sorted(sizes, key=lambda g: (-len(sizes[g]), str(g))):
        k = min(range(n), key=lambda i: (load[i], i))
        fold_of[scene] = k
        load[k] += len(sizes[scene])
    return {s: fold_of[groups[s]] for s in stems}, load


# ----------------------------------------------------------------------------- scoring helpers
def rows_from_clusters(clusters, k=100):
    boxes = [cluster_to_box(c) for c in clusters]
    return submit(boxes, 0)


def score(d, rows):
    return research.metrics(d["truth"], rows)


def pp(a, b, key):
    return 100 * (a[key] - b[key])


def entry(base, sc):
    return {"metrics": {k: sc[k] for k in KEYS}, "delta_v09_pp": {k: pp(sc, base, k) for k in KEYS},
            "per_class_AP95_delta_pp": {c: 100 * (sc["per_class"][c]["by_iou"]["0.95"] - base["per_class"][c]["by_iou"]["0.95"]) for c in CLASSES},
            "per_class_mAP_delta_pp": {c: 100 * (sc["per_class"][c]["AP50-95"] - base["per_class"][c]["AP50-95"]) for c in CLASSES}}


def gt_arrays(d, stem):
    gt = d["truth"][stem]
    return (np.array([b.category for b in gt], int), np.array([b.xyxy for b in gt], float).reshape(-1, 4))


def pool_arrays(rows):
    if not rows:
        return np.zeros(0, int), np.zeros((0, 4)), np.zeros(0)
    return (np.array([b.category for b in rows], int), np.array([b.xyxy for b in rows], float),
            np.array([b.confidence for b in rows], float))


# ----------------------------------------------------------------------------- phases
def build_clusters(d, out):
    clusters, t0 = {}, time.monotonic()
    for i, s in enumerate(d["stems"]):
        # clusters are conf-sorted; top KEEP is enough because the scorer keeps the best 100 per image
        clusters[s] = trace(per_model_lists(d, s, d["names"]), d["weights"], V09["iou"])[:KEEP]
        if i % 100 == 0:
            print("trace", i, f"{time.monotonic() - t0:.0f}s", flush=True)
    return clusters


def phase_repro(args, out):
    d = load_all(args.limit)
    ref = research.fused(d, V09)
    base = score(d, ref)
    clusters = build_clusters(d, out)
    mine = {s: rows_from_clusters(c) for s, c in clusters.items()}
    exact = all(mine[s] == ref[s] for s in d["stems"])
    sc = score(d, mine)
    full = not args.limit
    record = {"images": len(d["stems"]), "box_parity_exact": exact, "metrics_ref": {k: base[k] for k in KEYS},
              "metrics_trace": {k: sc[k] for k in KEYS}, "n_clusters_total": sum(map(len, clusters.values())),
              "full_h600": full}
    if full:
        import r15_score
        record["v09_frozen_metrics"] = r15_score.V09_METRICS
        record["max_abs_diff_vs_frozen"] = max(abs(base[k] - r15_score.V09_METRICS[k]) for k in KEYS)
    save_json(out / ("repro.json" if full else "repro_limit.json"), record)
    print(json.dumps(record, indent=1))
    assert exact, "tracer does not reproduce postproc_eval.fuse"


def trim(clusters):
    """Keep the top KEEP clusters per image; stored as arrays for compact pickling."""
    packed = {}
    for s, cl in clusters.items():
        cl = cl[:KEEP]
        packed[s] = {"label": np.array([c["label"] for c in cl], int), "conf": np.array([c["conf"] for c in cl]),
                     "box": np.array([c["box"] for c in cl]).reshape(-1, 4),
                     "members": [c["members"] for c in cl]}
    return packed


def best_gt(d, stem, label, box_xyxy):
    gc_, gx = gt_arrays(d, stem)
    if not len(gc_):
        return -1, 0.0
    m = iou_matrix(np.asarray(box_xyxy, float).reshape(1, 4), gx)[0] * (gc_ == label)
    j = int(m.argmax())
    return j, float(m[j])


def with_geometry(clusters, new_xyxy):
    """new_xyxy[stem] -> array (n,4) aligned with cluster order; conf/label unchanged."""
    rows = {}
    for s, cl in clusters.items():
        boxes = [cluster_to_box(c, new_xyxy[s][i]) for i, c in enumerate(cl)]
        rows[s] = submit(boxes, 0)
    return rows


def large_matches(d, clusters, tag, thr=.5):
    """For every cluster: Large raw candidate (same class, IoU>=thr) with highest confidence, and all of them."""
    top, allm = {}, {}
    for s, cl in clusters.items():
        lc, lx, ls = pool_arrays(d["large"][tag][s])
        t, a = [], []
        for c in cl:
            if not len(lc):
                t.append(None); a.append(np.zeros((0, 6))); continue
            m = iou_matrix(np.asarray(c["box"], float).reshape(1, 4), lx)[0] * (lc == c["label"])
            idx = np.where(m >= thr)[0]
            if len(idx) == 0:
                t.append(None); a.append(np.zeros((0, 6))); continue
            sel = idx[np.argsort(-ls[idx], kind="stable")]
            rec = np.column_stack([lx[sel], ls[sel], m[sel]])
            a.append(rec)
            t.append(rec[0])
        top[s], allm[s] = t, a
    return top, allm


def phase_diag(args, out):
    ledger_path = out / "ledger.json"
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {}
    d = load_all(args.limit)
    t0 = time.monotonic()
    clusters = build_clusters(d, out)
    print(f"traced in {time.monotonic() - t0:.0f}s", flush=True)
    v09_rows = {s: rows_from_clusters(c) for s, c in clusters.items()}
    base = score(d, v09_rows)
    ref = research.fused(d, V09)
    assert all(v09_rows[s] == ref[s] for s in d["stems"]), "V09 trace differs from fuse (top-%d truncation)" % KEEP
    if not args.limit:
        import r15_score
        gap = max(abs(base[k] - r15_score.V09_METRICS[k]) for k in KEYS)
        assert gap <= 1e-12, f"V09 not reproduced: {gap}"
    res = {"V09": {k: base[k] for k in KEYS}}
    cases = {}

    def record(name, rows, note):
        sc = score(d, rows)
        cases[name] = {**entry(base, sc), "note": note}
        print(f"{name:34s} " + " ".join(f"{k}={100*sc[k]:.3f}" for k in KEYS) +
              f"  d_mAP={pp(sc,base,'mAP50-95'):+.3f}", flush=True)
        return sc

    # ---------------- A. pool coverage (GT-level best IoU, same class)
    pools = {"V09_members(15 src raw)": [], "V09_clusters(all)": [], "V09_top100": [],
             "Large_final_raw": [], "Large_best_raw": [], "RF_final_raw": [], "pool+LargeF": []}
    cover = {k: [] for k in pools}
    for s in d["stems"]:
        gc_, gx = gt_arrays(d, s)
        if not len(gc_):
            continue
        mem = [b for name in d["names"] for b in d["banks"][name][s]]  # raw (RT/DEIM already NMS'd by loader)
        sets = {
            "V09_members(15 src raw)": mem,
            "V09_clusters(all)": [cluster_to_box(c) for c in clusters[s]],
            "V09_top100": v09_rows[s],
            "Large_final_raw": d["large"]["final"][s],
            "Large_best_raw": d["large"]["best"][s],
            "RF_final_raw": d["banks"]["F"][s],
            "pool+LargeF": mem + d["large"]["final"][s],
        }
        for k, rows in sets.items():
            pc, px, _ = pool_arrays(rows)
            if not len(pc):
                cover[k].append(np.zeros(len(gc_))); continue
            m = iou_matrix(gx, px) * (gc_[:, None] == pc[None, :])
            cover[k].append(m.max(1))
    coverage = {}
    for k, v in cover.items():
        v = np.concatenate(v)
        coverage[k] = {f"recall@{t}": float((v >= t).mean()) for t in IOUS} | {"mean_best_iou": float(v.mean()), "n_gt": int(len(v))}
    res["pool_coverage"] = coverage

    # ---------------- B. controls (no GT) and oracles (GT, upper bounds only)
    record("V09_rebuilt", v09_rows, "tracer parity")
    # rank/top100 truncation: score with the whole stored top300
    full_rows = {s: sorted([cluster_to_box(c) for c in clusters[s]], key=lambda b: -b.confidence) for s in clusters}
    sc_top300 = score(d, full_rows)  # scorer itself truncates to 100 per image, so equals V09 -> sanity only
    res["sanity_top300_equals_top100"] = abs(sc_top300["mAP50-95"] - base["mAP50-95"]) < 1e-12

    # B1 deployable single-source geometry controls
    def member_geo(c, how):
        m = c["members"]
        if how == "top_single":      # highest weighted score member, no averaging
            return m[int(np.argmax(m[:, 1])), 4:]
        if how == "rf_if_present":   # RF Final slot index 14 else fused
            r = m[m[:, 3] == 14]
            return r[0, 4:] if len(r) else c["box"]
        if how == "hetero_mean":     # mean of RT/DEIM/RF members only, unweighted by score
            r = m[m[:, 3] >= 12]
            return r[:, 4:].mean(0) if len(r) else c["box"]
        if how == "median":
            return np.median(m[:, 4:], axis=0)
        raise KeyError(how)

    for how in ("top_single", "rf_if_present", "hetero_mean", "median"):
        geo = {s: np.array([member_geo(c, how) for c in cl]) for s, cl in clusters.items()}
        record(f"geo_{how}", with_geometry(clusters, geo), "V09 class/conf/rank kept; geometry replaced")

    for tag in ("final", "best"):
        top, allm = large_matches(d, clusters, tag)
        n_match = sum(x is not None for s in top for x in top[s])
        res[f"large_{tag}_cluster_match_rate_iou50"] = n_match / sum(len(v) for v in top.values())
        g1 = {s: np.array([(t[:4] if t is not None else c["box"]) for t, c in zip(top[s], clusters[s])]) for s in clusters}
        g2 = {s: np.array([(0.5 * (t[:4] + c["box"]) if t is not None else c["box"]) for t, c in zip(top[s], clusters[s])]) for s in clusters}
        record(f"geo_Large{tag}_topconf", with_geometry(clusters, g1), "geometry := highest-conf Large raw box (IoU>=.5, same class)")
        record(f"geo_Large{tag}_avg50", with_geometry(clusters, g2), "geometry := 0.5*(V09 fused + Large matched)")

    # B2 oracles (use GT: upper bounds, not deployable)
    top_f, all_f = large_matches(d, clusters, "final")
    og = {"members": {}, "members+Large": {}, "Large_only": {}}
    for s, cl in clusters.items():
        og_m, og_ml, og_l = [], [], []
        for i, c in enumerate(cl):
            j, iou0 = best_gt(d, s, c["label"], c["box"])
            if j < 0 or iou0 < .3:
                og_m.append(c["box"]); og_ml.append(c["box"]); og_l.append(c["box"]); continue
            gx = gt_arrays(d, s)[1][j]
            def best_of(options):
                options = np.asarray(options, float).reshape(-1, 4)
                v = iou_matrix(options, gx.reshape(1, 4))[:, 0]
                return options[int(v.argmax())]
            mem = c["members"][:, 4:]
            og_m.append(best_of(np.vstack([c["box"], mem])))
            lg = all_f[s][i][:, :4] if len(all_f[s][i]) else np.zeros((0, 4))
            og_ml.append(best_of(np.vstack([c["box"], mem, lg])))
            og_l.append(best_of(np.vstack([c["box"], lg])))
        og["members"][s], og["members+Large"][s], og["Large_only"][s] = np.array(og_m), np.array(og_ml), np.array(og_l)
    for k in og:
        record(f"ORACLE_geo_{k}", with_geometry(clusters, og[k]), "UPPER BOUND: GT-chosen geometry among options")

    # rank oracle: confidence := true IoU with best same-class GT (keeps V09 geometry/class), top100 re-selected
    rank_rows = {}
    for s, cl in clusters.items():
        boxes = []
        for c in cl:
            _, iou0 = best_gt(d, s, c["label"], c["box"])
            boxes.append(cluster_to_box(c, conf=max(min(iou0, 1.0), 1e-3) if iou0 >= .5 else 1e-3 * c["conf"]))
        rank_rows[s] = submit(boxes, 0)
    record("ORACLE_rank_true_iou", rank_rows, "UPPER BOUND: conf := true IoU (>=.5) else tiny; geometry unchanged")
    both = {}
    for s, cl in clusters.items():
        boxes = []
        for i, c in enumerate(cl):
            _, iou0 = best_gt(d, s, c["label"], c["box"])
            g = og["members+Large"][s][i]
            _, iou1 = best_gt(d, s, c["label"], g)
            boxes.append(cluster_to_box(c, g, max(min(iou1, 1.0), 1e-3) if iou1 >= .5 else 1e-3 * c["conf"]))
        both[s] = submit(boxes, 0)
    record("ORACLE_geo_and_rank", both, "UPPER BOUND: oracle geometry + oracle rank")
    # AP95 attribution: add Large final as a vote at several weights is already in R15; here, per-GT top-ranked match IoU
    res["cases"] = cases
    res["timing_seconds"] = time.monotonic() - t0
    save_json(out / ("diag.json" if not args.limit else "diag_limit.json"), res)
    with (out / ("v09_clusters_top300.pkl" if not args.limit else "v09_clusters_limit.pkl")).open("wb") as f:
        pickle.dump(trim({s: [dict(c) for c in cl] for s, cl in clusters.items()}), f, protocol=4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("repro", "diag"))
    parser.add_argument("--output", type=Path, default=Path("runs/val/mmd-r15-sonnet"))
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    assert str(out).replace("\\", "/").startswith("runs/val/mmd-r15-sonnet"), "Sonnet-only output"
    {"repro": phase_repro, "diag": phase_diag}[args.phase](args, out)


if __name__ == "__main__":
    main()
