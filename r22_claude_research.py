"""R22 Claude: independent fusion-architecture study on the frozen Train1400/H600 pool (+ Cascade export candidates).

CPU only, one process, no Test1000, no training/inference of detectors. Run from the repo root on Windows:
  python r22_claude_research.py <phase>   env: R22_OUT (default runs/val/mmd-r22-claude), R22_LIMIT (smoke: first N images)
Phases: repro, cascade, diag, calib, classw, stats, all.
Every case is frozen in this file before scores are read; the ledger is append-only (existing names are skipped).
"""
import argparse, gc, gzip, hashlib, json, os, sys, time
from collections import defaultdict
from pathlib import Path
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
from ensemble_boxes import weighted_boxes_fusion
import r14_astra_research as R
import r15_score
import r18_score
from e05_competition_eval import Box
from e06_inference_eval import PRIMARY
from postproc_eval import submit
from r9_cpu.d2_rt_duplicates_lib import nms
from r9_cpu.util import iou_matrix

OUT = Path(os.environ.get("R22_OUT", "runs/val/mmd-r22-claude"))
LIMIT = int(os.environ.get("R22_LIMIT", "0"))
KEYS = R.KEYS
JOB = Path("runs/val/mmd-r15-jobs/job-20261129-003315")
CASCADE = Path("runs/ops/r18-jobs/r18-night-01/cascade-train")
SCENES = Path("runs/val/mmd-r4a-scene-reviewed.json")
NEW = {"V": ("deimv2-large-1400", "final"), "W": ("deimv2-large-1400", "best")}
CAS = {"C26": "validation-epoch026", "C24": "validation-epoch024", "C10": "validation-epoch010"}
FROZEN_V09 = .5685991135610517          # R14/R15 frozen H600 proxy
FROZEN_V10 = .58462119                  # mmd_r20_v10.json h600_proxy_percent (6 decimals)
FROZEN_V11 = .58233696                  # R20 cross review table
IOUS = (.5, .75, .9, .95)
D = None
_NMS = {}
LEDGER = None


# --------------------------------------------------------------------------- data
def load_all():
    global D
    if D is not None:
        return D
    d = R.load()
    for k, (job, tag) in NEW.items():
        rep = r15_score.read(JOB / job / tag / "report.json")
        assert rep["training_images"] == 1400 and not rep.get("h600_training_overlap")
        assert r15_score.sha(JOB / job / tag / "candidates.json.gz") == rep["candidate_sha256"]
        d["banks"][k] = r15_score.read_candidate_rows(JOB / job / tag / "candidates.json.gz", d["stems"])
    if LIMIT:
        keep = d["stems"][:LIMIT]
        d["stems"] = keep
        d["truth"] = {s: d["truth"][s] for s in keep}
    D = d
    return d


def ensure_cascade():
    d = load_all()
    full = R.load(members=False)["stems"]
    for name, folder in CAS.items():
        if name in d["banks"]:
            continue
        path = CASCADE / folder
        rep = r15_score.read(path / "report.json")
        assert rep["candidate_family"] == "cascade" and rep["scope"] == "holdout" and rep["training_images"] == 1400
        assert not rep.get("preview") and not rep.get("cpu_probe") and not rep.get("health_only")
        assert not rep.get("h600_training_overlap", False)
        assert r15_score.sha(path / "fusion-candidates.json.gz") == rep["fusion_sha256"]
        bank = r18_score.read_candidate_rows(path / "fusion-candidates.json.gz", full, "fusion")
        d["banks"][name] = {s: bank[s] for s in d["stems"]}
        d["banks"][name + "f05"] = {s: [b for b in bank[s] if b.confidence >= .05] for s in d["stems"]}
        d.setdefault("cascade_identity", {})[name] = {"checkpoint_sha256": rep["checkpoint_sha256"],
                                                      "fusion_sha256": rep["fusion_sha256"], "candidate_sha256": rep["candidate_sha256"]}
        gc.collect()
    return d


def get_bank(name, thr, bankset=None):
    if bankset is not None and name in bankset:
        return bankset[name]
    key = (name, thr)
    if key not in _NMS:
        b = D["banks"][name]
        _NMS[key] = b if thr is None else {s: nms(r, thr) for s, r in b.items()}
    return _NMS[key]


# --------------------------------------------------------------------------- fusion
def build(spec):
    """spec: Y (YOLO budget, F1 weights rescaled), w {member: weight}. Non-YOLO members: class-aware NMS .70 except Cascade (.50 export)."""
    names, ws, thr = [], [], []
    if spec.get("Y", 0):
        f1 = D["f1_weights"]
        for c, w in zip(D["yolo"], f1):
            names.append(c); ws.append(w * spec["Y"] / sum(f1)); thr.append(None)
    for k, w in spec.get("w", {}).items():
        if w:
            names.append(k); ws.append(float(w)); thr.append(None if k.startswith("C") else .7)
    return names, ws, thr


def wbf(per, iou, ws):
    boxes = [[[min(max(v, 0.0), 1.0) for v in b.xyxy] for b in m] for m in per]
    scores = [[b.confidence for b in m] for m in per]
    labels = [[b.category for b in m] for m in per]
    fb, fs, fl = weighted_boxes_fusion(boxes, scores, labels, weights=ws, iou_thr=iou, skip_box_thr=float(PRIMARY),
                                       conf_type="avg")
    return [Box(int(c), ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1), min(float(s), 1.0))
            for (x1, y1, x2, y2), s, c in zip(fb, fs, fl)]


def fuse_all(spec, bankset=None, iou=.75):
    names, ws, thr = build(spec)
    banks = [get_bank(n, t, bankset) for n, t in zip(names, thr)]
    return {s: wbf([b[s] for b in banks], iou, ws) for s in D["stems"]}, ws


def finish(pre):
    return {s: submit(r, 0) for s, r in pre.items()}


# --------------------------------------------------------------------------- ledger
def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def ledger():
    global LEDGER
    if LEDGER is None:
        p = OUT / "ledger.json"
        LEDGER = json.loads(p.read_text()) if p.exists() else {}
    return LEDGER


def save_pred(name, rows):
    raw = {s: [[int(b.category), *map(float, b.xywh), float(b.confidence)] for b in r] for s, r in rows.items()}
    blob = gzip.compress(json.dumps(raw, allow_nan=False).encode(), mtime=0)
    (OUT / "predictions").mkdir(parents=True, exist_ok=True)
    (OUT / "predictions" / f"{name}.json.gz").write_bytes(blob)
    return sha_bytes(blob)


def read_pred(name):
    return R.unpack(R.read(OUT / "predictions" / f"{name}.json.gz"))


def record(name, config, rows, note="", t0=None, extra=None):
    L = ledger()
    assert name not in L, f"refuse to replace {name}"
    m = R.metrics(D["truth"], rows)
    L[name] = {"config": config, "note": note, "metrics": {k: m[k] for k in KEYS},
               "per_class": {c: v["AP50-95"] for c, v in m["per_class"].items()},
               "prediction_sha256": save_pred(name, rows), "seconds": (time.monotonic() - t0) if t0 else None, **(extra or {})}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ledger.json").write_text(json.dumps(L, indent=1) + "\n")
    base = L.get("V10", {}).get("metrics", {}).get("mAP50-95")
    delta = f" dV10={100*(m['mAP50-95']-base):+.3f}" if base else ""
    print(f"{name:34s} {100*m['mAP50-95']:.4f}{delta} AP75 {100*m['AP75']:.2f} AP90 {100*m['AP90']:.2f} AP95 {100*m['AP95']:.2f}", flush=True)
    return m


def run_spec(name, spec, note=""):
    if name in ledger():
        return
    t0 = time.monotonic()
    pre, ws = fuse_all(spec)
    record(name, spec, finish(pre), note, t0, {"total_weight": float(sum(ws))})


def run_single(name, member, thr):
    if name in ledger():
        return
    t0 = time.monotonic()
    bank = get_bank(member, thr)
    record(name, {"single": member, "nms": thr}, {s: submit(bank[s], 0) for s in D["stems"]}, "single source, same scorer/top100", t0)


V09_SPEC = dict(Y=3.5, w=dict(R=2, D=2, F=4))
V10_SPEC = dict(Y=3.5, w=dict(R=2, D=2, F=4, W=4))
V11_SPEC = dict(Y=3.5, w=dict(R=2, D=2, F=4, V=4))


# --------------------------------------------------------------------------- phases
def phase_repro():
    load_all()
    for name, spec in (("V09", V09_SPEC), ("V10", V10_SPEC), ("V11", V11_SPEC)):
        run_spec(name, spec, "frozen production recipe replay")
    L = ledger()
    rep = {}
    for name, ref in (("V09", FROZEN_V09), ("V10", FROZEN_V10), ("V11", FROZEN_V11)):
        got = L[name]["metrics"]["mAP50-95"]
        rep[name] = {"got": got, "frozen": ref, "abs_diff": abs(got - ref), "tolerance": 5e-8 if name != "V09" else 1e-12}
        if not LIMIT:
            assert rep[name]["abs_diff"] < rep[name]["tolerance"], (name, rep[name])
    rep["total_weight_V10"] = L["V10"]["total_weight"]
    (OUT / "reproduction.json").write_text(json.dumps({"passed": True, "limit": LIMIT, **rep}, indent=1) + "\n")
    print("reproduction", json.dumps(rep))


def best_ious(rows, truth_rows):
    """best same-class IoU of each GT against rows (array over GT)."""
    out = np.zeros(len(truth_rows))
    if truth_rows and rows:
        m = iou_matrix(np.array([g.xyxy for g in truth_rows]), np.array([b.xyxy for b in rows]))
        same = np.array([[g.category == b.category for b in rows] for g in truth_rows])
        out = (m * same).max(1)
    return out


def cover(rows_by_stem):
    return np.concatenate([best_ious(rows_by_stem[s], D["truth"][s]) for s in D["stems"]])


def hit_table(a, b):
    return {str(t): {"only_a": int(((a >= t) & (b < t)).sum()), "only_b": int(((a < t) & (b >= t)).sum()),
                     "both": int(((a >= t) & (b >= t)).sum()), "neither": int(((a < t) & (b < t)).sum())} for t in IOUS}


def phase_cascade():
    ensure_cascade()
    phase_repro()
    # single sources (same scorer, top100) -------------------------------------------------
    for n in ("V", "W", "F", "D", "R"):
        run_single(f"single_{n}", n, .7)
    for n in CAS:
        run_single(f"single_{n}", n, None)
    # frozen fusion cases ---------------------------------------------------------------------
    w10 = dict(R=2, D=2, F=4, W=4)
    cases = {
        "V10_addC26_w1": dict(Y=3.5, w={**w10, "C26": 1}),
        "V10_addC26_w2": dict(Y=3.5, w={**w10, "C26": 2}),
        "V10_addC26_w4": dict(Y=3.5, w={**w10, "C26": 4}),
        "V10_addC24_w2": dict(Y=3.5, w={**w10, "C24": 2}),
        "V10_addC10_w2": dict(Y=3.5, w={**w10, "C10": 2}),
        "V10_addC26f05_w2": dict(Y=3.5, w={**w10, "C26f05": 2}),
        "V10_replD_C26_w2": dict(Y=3.5, w=dict(R=2, F=4, W=4, C26=2)),
        "V10_replR_C26_w2": dict(Y=3.5, w=dict(D=2, F=4, W=4, C26=2)),
        "V09_addC26_w2": dict(Y=3.5, w=dict(R=2, D=2, F=4, C26=2)),
    }
    for n, s in cases.items():
        run_spec(n, s, "Cascade frozen case")
    # coverage / unique detection value at equal top100 budget -----------------------------
    L = ledger()
    cov = {n: cover(read_pred(n)) for n in ["V10", "single_V", "single_W", "single_F", "single_D", "single_R",
                                           "single_C26", "single_C24", "single_C10"]}
    out = {"n_gt": int(len(cov["V10"])), "mean_best_iou": {n: float(v.mean()) for n, v in cov.items()},
           "recall": {n: {str(t): float((v >= t).mean()) for t in IOUS} for n, v in cov.items()},
           "mean_iou_when_hit50": {n: float(v[v >= .5].mean()) for n, v in cov.items()},
           "unique_vs_V10_fused": {n: hit_table(cov[n], cov["V10"]) for n in cov if n != "V10"},
           "identity": D.get("cascade_identity")}
    members = ["single_V", "single_W", "single_F", "single_D", "single_R"]
    out["unique_C26_vs_member"] = {m: hit_table(cov["single_C26"], cov[m]) for m in members}
    union = np.max(np.stack([cov[m] for m in members]), axis=0)
    out["unique_C26_vs_union_of_5_detectors"] = hit_table(cov["single_C26"], union)
    # per class and size band, GT hit at .75 only by Cascade vs V10 fused
    cls = np.concatenate([[g.category for g in D["truth"][s]] for s in D["stems"]])
    out["cascade_only_hits_at_0.75_by_class"] = {int(c): int(((cov["single_C26"] >= .75) & (cov["V10"] < .75) & (cls == c)).sum())
                                                 for c in range(12)}
    out["native_ap_by_epoch_single"] = {n: L[f"single_{n}"]["metrics"] for n in CAS}
    (OUT / "cascade_coverage.json").write_text(json.dumps(out, indent=1) + "\n")
    print("cascade coverage written")


def phase_diag():
    load_all(); phase_repro()
    # leave-one-family-out around V10
    for k in ("Y", "R", "D", "F", "W"):
        s = dict(Y=3.5, w=dict(R=2, D=2, F=4, W=4))
        if k == "Y":
            s["Y"] = 0
        else:
            del s["w"][k]
        run_spec(f"V10_no{k}", s, "leave-one-family-out")
    for n in ("V", "W", "F", "D", "R"):
        run_single(f"single_{n}", n, .7)
    # YOLO12-only (WBF .75) as one family
    run_spec("Y12_only", dict(Y=3.5, w={}), "YOLO twelve-stream WBF only")
    v10 = read_pred("V10")
    fam = {"V": read_pred("single_V"), "W": read_pred("single_W"), "F": read_pred("single_F"), "D": read_pred("single_D"),
           "R": read_pred("single_R"), "Y": read_pred("Y12_only")}
    cov = {k: cover(v) for k, v in fam.items()}
    fused = cover(v10)
    names = list(cov)
    pool = np.max(np.stack([cov[k] for k in ("W", "F", "D", "R", "Y")]), axis=0)  # V10 members (W stands for the DEIMv2 slot)
    out = {"n_gt": int(len(fused)), "families": {"Y": "YOLO12 WBF", "W": "DEIMv2 Best87", "F": "RF Final", "D": "old DEIM", "R": "RT-DETR", "V": "DEIMv2 Final (not in V10)"}}
    out["recall"] = {k: {str(t): float((v >= t).mean()) for t in IOUS} for k, v in {**cov, "V10_fused": fused, "pool_union": pool}.items()}
    out["fusion_vs_pool"] = {str(t): {"pool_hit_fused_miss": int(((pool >= t) & (fused < t)).sum()),
                                      "fused_hit_pool_miss": int(((pool < t) & (fused >= t)).sum()),
                                      "both": int(((pool >= t) & (fused >= t)).sum()), "neither": int(((pool < t) & (fused < t)).sum())}
                             for t in IOUS}
    out["pairwise_hit_tables"] = {f"{a}-{b}": hit_table(cov[a], cov[b]) for i, a in enumerate(names) for b in names[i + 1:]}
    out["pairwise_corr_best_iou"] = {f"{a}-{b}": float(np.corrcoef(cov[a], cov[b])[0, 1]) for i, a in enumerate(names) for b in names[i + 1:]}
    # size-band localisation: fused vs oracle best member
    dims = D["dims"]
    side = np.concatenate([[(g.xywh[2] * dims[s][0] * g.xywh[3] * dims[s][1]) ** .5 for g in D["truth"][s]] for s in D["stems"]])
    band = np.where(side < 32, 0, np.where(side < 96, 1, 2))
    out["size_band"] = {}
    for b, nm in enumerate(("small<32", "medium32-96", "large>=96")):
        mk = band == b
        out["size_band"][nm] = {"n_gt": int(mk.sum()), "fused_mean_iou": float(fused[mk].mean()), "oracle_member_mean_iou": float(pool[mk].mean()),
                                "fused_recall90": float((fused[mk] >= .9).mean()), "pool_recall90": float((pool[mk] >= .9).mean())}
    # confidence reliability of V10 fused boxes (best same-class IoU of each output box)
    sc, qi = [], []
    for s in D["stems"]:
        rows = v10[s]
        gt = D["truth"][s]
        if not rows:
            continue
        sc += [b.confidence for b in rows]
        if gt:
            m = iou_matrix(np.array([b.xyxy for b in rows]), np.array([g.xyxy for g in gt]))
            same = np.array([[b.category == g.category for g in gt] for b in rows])
            qi += list((m * same).max(1))
        else:
            qi += [0.0] * len(rows)
    sc, qi = np.array(sc), np.array(qi)
    from scipy.stats import spearmanr
    edges = np.quantile(sc, np.linspace(0, 1, 11))
    dec = np.clip(np.searchsorted(edges, sc, side="right") - 1, 0, 9)
    out["confidence_reliability_V10"] = {
        "n_boxes": int(len(sc)), "spearman_score_vs_best_iou": float(spearmanr(sc, qi).correlation),
        "spearman_score_vs_best_iou_among_iou>=.5": float(spearmanr(sc[qi >= .5], qi[qi >= .5]).correlation),
        "deciles": [{"decile": int(i), "mean_score": float(sc[dec == i].mean()), "frac_iou50": float((qi[dec == i] >= .5).mean()),
                     "frac_iou75": float((qi[dec == i] >= .75).mean()), "frac_iou90": float((qi[dec == i] >= .9).mean()),
                     "mean_iou": float(qi[dec == i].mean())} for i in range(10)]}
    (OUT / "diagnostics.json").write_text(json.dumps(out, indent=1) + "\n")
    print("diagnostics written")


# --- E3a: nested OOF IoU-aware per-member score calibration, then standard WBF ------------------
def scene_folds(n=5):
    groups = defaultdict(list)
    scene = json.loads(SCENES.read_bytes())["scene_groups"]
    for i, s in enumerate(D["stems"]):
        groups[scene[s]].append(i)
    order = sorted(groups, key=str)
    perm = np.random.default_rng(20261201).permutation(len(order))
    fold_of = np.empty(len(D["stems"]), int)
    for k, gi in enumerate(perm):
        fold_of[groups[order[gi]]] = k % n
    return fold_of, groups


CALIB_TARGETS = {"cal_iou": lambda q: q, "cal_p50": lambda q: (q >= .5).astype(float), "cal_p75": lambda q: (q >= .75).astype(float)}


def phase_calib():
    from sklearn.isotonic import IsotonicRegression
    load_all(); phase_repro()
    names, ws, thr = build(V10_SPEC)
    fold_of, _ = scene_folds()
    stem_fold = {s: int(fold_of[i]) for i, s in enumerate(D["stems"])}
    # per member: arrays of score, best same-class IoU, fold id for every row of the (NMS'd) member bank
    arrays = {}
    t0 = time.monotonic()
    for n, t in zip(names, thr):
        bank = get_bank(n, t)
        sc, q, fd = [], [], []
        for s in D["stems"]:
            rows = bank[s]
            sc.append(np.array([b.confidence for b in rows])); fd.append(np.full(len(rows), stem_fold[s]))
            q.append(best_ious_rows(rows, D["truth"][s]))
        arrays[n] = (np.concatenate(sc), np.concatenate(q), np.concatenate(fd))
    print("quality arrays", f"{time.monotonic()-t0:.0f}s rows={sum(len(v[0]) for v in arrays.values())}", flush=True)
    summary = {}
    for variant, tf in CALIB_TARGETS.items():
        for mode in ("oof", "insample"):
            name = f"{variant}_{mode}"
            if name in ledger():
                continue
            t1 = time.monotonic()
            cal = {}
            for n in names:
                sc, q, fd = arrays[n]
                y = tf(q)
                out_sc = np.empty_like(sc)
                folds = range(5) if mode == "oof" else [None]
                for k in folds:
                    tr = np.ones(len(sc), bool) if k is None else fd != k
                    iso = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip").fit(sc[tr], y[tr])
                    te = np.ones(len(sc), bool) if k is None else fd == k
                    out_sc[te] = iso.predict(sc[te])
                cal[n] = np.maximum(out_sc, .002) + 1e-6 * sc          # monotone tie-break; keep above the WBF skip threshold
            bankset = {}
            for n, t in zip(names, thr):
                bank = get_bank(n, t)
                pos, nb = 0, {}
                for s in D["stems"]:
                    rows = bank[s]
                    nb[s] = [Box(b.category, b.xywh, float(min(c, 1.0))) for b, c in zip(rows, cal[n][pos:pos + len(rows)])]
                    pos += len(rows)
                bankset[n] = nb
            pre, ws_ = fuse_all(V10_SPEC, bankset)
            record(name, {"base": V10_SPEC, "target": variant, "mode": mode, "estimator": "IsotonicRegression per member (12 YOLO views, R, D, F, W)",
                          "folds": "5 scene folds seed 20261201; oof = fit on other 4 folds"},
                   finish(pre), "IoU-aware score calibration then WBF .75 avg", t1)
            summary[name] = ledger()[name]["metrics"]
    (OUT / "calibration_summary.json").write_text(json.dumps(summary, indent=1) + "\n")


def best_ious_rows(rows, gt):
    """best same-class IoU of each ROW against the GT of its image."""
    if not rows:
        return np.zeros(0)
    if not gt:
        return np.zeros(len(rows))
    m = iou_matrix(np.array([b.xyxy for b in rows]), np.array([g.xyxy for g in gt]))
    same = np.array([[b.category == g.category for g in gt] for b in rows])
    return (m * same).max(1)


# --- E3b: class-conditional family weights, nested scene-fold selection ---------------------------
CLASSW_GRID = {"base": {}, "Yx.5": {"Y": .5}, "Yx2": {"Y": 2}, "Rx0": {"R": 0}, "Rx2": {"R": 2}, "Dx0": {"D": 0}, "Dx2": {"D": 2},
               "Fx.5": {"F": .5}, "Fx2": {"F": 2}, "Wx.5": {"W": .5}, "Wx2": {"W": 2}}


def classw_spec(mult):
    return dict(Y=3.5 * mult.get("Y", 1), w={"R": 2 * mult.get("R", 1), "D": 2 * mult.get("D", 1), "F": 4 * mult.get("F", 1), "W": 4 * mult.get("W", 1)})


def phase_classw():
    load_all(); phase_repro()
    fold_of, _ = scene_folds()
    stems = D["stems"]
    out_rows, pre_rows = {}, {}
    for gname, mult in CLASSW_GRID.items():
        pre, _ = fuse_all(classw_spec(mult))
        pre_rows[gname] = pre                      # before top100, so merged classes are re-ranked on the full list
        out_rows[gname] = finish(pre)
        print("grid", gname, flush=True)
    grid = list(CLASSW_GRID)
    full_pc = {g: R.metrics(D["truth"], out_rows[g])["per_class"] for g in grid}
    classes = list(full_pc["base"])
    fold_pc = {}
    for k in range(5):
        tr = [s for i, s in enumerate(stems) if fold_of[i] != k]
        for g in grid:
            m = R.metrics({s: D["truth"][s] for s in tr}, {s: out_rows[g][s] for s in tr})
            fold_pc[(k, g)] = {c: v["AP50-95"] for c, v in m["per_class"].items()}
        print("fold", k, flush=True)
    sel, oof, insample = {}, {}, {}
    for k in range(5):
        sel[k] = {}
        for ci, c in enumerate(classes):
            sel[k][c] = max(grid, key=lambda g: (fold_pc[(k, g)][c], g == "base"))
    sel_all = {c: max(grid, key=lambda g: (full_pc[g][c]["AP50-95"], g == "base")) for c in classes}
    cname = {c: i for i, c in enumerate(classes)}
    for i, s in enumerate(stems):
        k = int(fold_of[i])
        oof[s] = submit([b for c in classes for b in pre_rows[sel[k][c]][s] if b.category == cname[c]], 0)
        insample[s] = submit([b for c in classes for b in pre_rows[sel_all[c]][s] if b.category == cname[c]], 0)
    for name, rows, note in (("classw_oof", oof, "class-conditional family weights, per-fold selection on the other 4 folds"),
                             ("classw_insample", insample, "same grid selected on all H600 (NOT out-of-fold; upper bound)")):
        record(name, {"grid": CLASSW_GRID, "selection": {str(k): v for k, v in sel.items()} if name == "classw_oof" else sel_all}, rows, note)
    ctrl = {s: submit([b for c in classes for b in pre_rows["base"][s] if b.category == cname[c]], 0) for s in stems}
    record("classw_control_allbase", {"grid": "base"}, ctrl, "merge path with every class on base; must equal V10")
    freq = defaultdict(lambda: defaultdict(int))
    for k in range(5):
        for c, g in sel[k].items():
            freq[c][g] += 1
    (OUT / "classw_selection.json").write_text(json.dumps({"fold_selection": {str(k): v for k, v in sel.items()},
                                                           "all_h600_selection": sel_all, "frequency": {c: dict(v) for c, v in freq.items()},
                                                           "grid_per_class_ap_all": {g: {c: full_pc[g][c]["AP50-95"] for c in classes} for g in grid}}, indent=1) + "\n")
    for g in grid:
        if g != "base" and f"classw_grid_{g}" not in ledger():
            record(f"classw_grid_{g}", {"mult": CLASSW_GRID[g]}, out_rows[g], "global family-weight multiplier, single factor")


# --- statistics: scene-paired bootstrap, fixed pair list -----------------------------------------
def phase_stats():
    from r4b_evaluate import rank_diagnostics, scene_resamples
    from r9_validate_cpu import weighted_metrics
    load_all()
    fold_of, groups = scene_folds()
    scene = json.loads(SCENES.read_bytes())["scene_groups"]
    blocks = defaultdict(list)
    for i, s in enumerate(D["stems"]):
        blocks[scene[s]].append(i)
    samples = scene_resamples(list(blocks.values()), len(D["stems"]), 200)
    largest = sorted(blocks, key=lambda g: -len(blocks[g]))[:8]
    om = []
    for g in largest:
        v = np.ones(len(D["stems"]), int); v[blocks[g]] = 0; om.append(v)
    resamples = [np.ones(len(D["stems"]), int), *samples, *om]
    L = ledger()
    wanted = [n for n in ("V09", "V10", "V11", "V10_noY", "V10_noR", "V10_noD", "V10_noF", "V10_noW", "V10_addC26_w1", "V10_addC26_w2",
                          "V10_addC26_w4", "V10_addC24_w2", "V10_addC10_w2", "V10_addC26f05_w2", "V10_replD_C26_w2", "V10_replR_C26_w2",
                          "V09_addC26_w2", "cal_iou_oof", "cal_p50_oof", "cal_p75_oof", "classw_oof") if n in L]
    tab = {}
    for n in wanted:
        rows = read_pred(n)
        rank, counts, _ = rank_diagnostics(D["truth"], {s: rows[s] for s in D["stems"]}, D["dims"])
        tab[n] = weighted_metrics(rank, counts, resamples)
        print("boot", n, flush=True)
    res = {"scene_blocks": len(blocks), "repeats": 200, "pairs": {}}
    keys = ["mAP50-95", "mAP50", "AP75", "AP90", "AP95"]
    for n in wanted:
        if n == "V10":
            continue
        ref = "V10"                       # every pair is measured against the frozen production recipe
        dd = 100 * (tab[n] - tab[ref])
        lo, hi = np.quantile(dd[1:201, 0], [.025, .975])
        res["pairs"][f"{n} - {ref}"] = {"point_pp": dict(zip(keys, dd[0].tolist())), "ci95_mAP_pp": [float(lo), float(hi)],
                                         "positive_fraction": float((dd[1:201, 0] > 0).mean()),
                                         "ci95_pp": {k: np.quantile(dd[1:201, i], [.025, .975]).tolist() for i, k in enumerate(keys)},
                                         "largest8_omission_min_pp": float(dd[201:, 0].min())}
        print(f"{n:22s} - {ref} {dd[0,0]:+.3f} [{lo:+.3f},{hi:+.3f}] pos={res['pairs'][f'{n} - {ref}']['positive_fraction']:.2f} "
              f"AP90 {dd[0,3]:+.2f} AP95 {dd[0,4]:+.2f}", flush=True)
    (OUT / "statistics.json").write_text(json.dumps(res, indent=1) + "\n")


def phase_all():
    phase_repro(); phase_cascade(); phase_diag(); phase_calib(); phase_classw(); phase_stats()


PHASES = {"repro": phase_repro, "cascade": phase_cascade, "diag": phase_diag, "calib": phase_calib, "classw": phase_classw,
          "stats": phase_stats, "all": phase_all}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("phase", choices=list(PHASES)); ap.add_argument("--output", default=None)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N H600 images only (never use for results)")
    a = ap.parse_args()
    if a.output:
        OUT = Path(a.output)
    if a.limit:
        LIMIT = a.limit
    OUT.mkdir(parents=True, exist_ok=True)
    t = time.monotonic()
    PHASES[a.phase]()
    print(f"phase {a.phase} done {time.monotonic()-t:.0f}s", flush=True)
