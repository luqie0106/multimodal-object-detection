"""R20 Claude: detector-system organisation study on the frozen Train1400/H600 pool + R15 DEIMv2/RF-Large candidates.

CPU only (Mac), no Test1000, no inference/training. Run from repo root:
  python r20_claude_research.py <phase>      env: R20_OUT (default runs/val/mmd-r20-claude), R20_PROCS (default 3)
Ledger is append-only per case name; every prediction is saved for later statistics.
"""
import argparse, gc, gzip, hashlib, json, multiprocessing as mp, os, sys, time
from pathlib import Path
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
from ensemble_boxes import weighted_boxes_fusion
import r14_astra_research as R
from e05_competition_eval import Box
from e06_inference_eval import PRIMARY
from postproc_eval import submit
from r9_cpu.d2_rt_duplicates_lib import nms
import r15_score

OUT = Path(os.environ.get("R20_OUT", "runs/val/mmd-r20-claude"))
PROCS = int(os.environ.get("R20_PROCS", "3"))
JOB = Path("runs/val/mmd-r15-jobs/job-20261129-003315")
NEW = {"V": ("deimv2-large-1400", "final"), "W": ("deimv2-large-1400", "best"),
       "L": ("rf-large-1400", "final"), "M": ("rf-large-1400", "best")}
V09 = dict(Y=3.5, w={"R": 2, "D": 2, "F": 4})
KEYS = R.KEYS
D = None
_NMS = {}


def load_all():
    d = R.load()
    for k, (job, tag) in NEW.items():
        rep = r15_score.read(JOB / job / tag / "report.json")
        assert rep["training_images"] == 1400 and not rep.get("h600_training_overlap")
        assert r15_score.sha(JOB / job / tag / "candidates.json.gz") == rep["candidate_sha256"]
        bank = r15_score.read_candidate_rows(JOB / job / tag / "candidates.json.gz", d["stems"])
        d["banks"][k] = bank
    return d


def init_worker():
    global D
    D = load_all()


def bank(name, thr):
    key = (name, thr)
    if key not in _NMS:
        b = D["banks"][name]
        _NMS[key] = b if thr is None else {s: nms(r, thr) for s, r in b.items()}
    return _NMS[key]


def build(cfg):
    """-> names, weights, nms thr per member. Weights: YOLO F1 weights rescaled to budget Y; others explicit."""
    names, ws, thr = [], [], []
    ych = cfg.get("yolo_channels", D["yolo"])
    if cfg.get("Y", 0) and ych:
        f1 = [D["f1_weights"][D["yolo"].index(c)] for c in ych]
        for c, w in zip(ych, f1):
            names.append(c); ws.append(w * cfg["Y"] / sum(f1)); thr.append(None)
    for k, w in cfg.get("w", {}).items():
        names.append(k); ws.append(w); thr.append(None if k in D["yolo"] else cfg.get("nms", {}).get(k, .7))
    return names, ws, thr


def wbf(per, iou, ws, conf_type="avg"):
    boxes = [[[min(max(v, 0.0), 1.0) for v in b.xyxy] for b in m] for m in per]
    scores = [[b.confidence for b in m] for m in per]
    labels = [[b.category for b in m] for m in per]
    fb, fs, fl = weighted_boxes_fusion(boxes, scores, labels, weights=ws, iou_thr=iou, skip_box_thr=float(PRIMARY),
                                       conf_type=conf_type)
    return [Box(int(c), ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1), min(float(s), 1.0))
            for (x1, y1, x2, y2), s, c in zip(fb, fs, fl)]


def run_case(item):
    name, cfg = item
    t = time.monotonic()
    names, ws, thr = build(cfg)
    banks = [bank(n, h) for n, h in zip(names, thr)]
    out = {}
    for s in D["stems"]:
        per = [b[s] for b in banks]
        out[s] = submit(wbf(per, cfg.get("iou", .75), ws, cfg.get("conf_type", "avg")) if len(per) > 1 else per[0], 0)
    m = R.metrics(D["truth"], out)
    return name, {"config": cfg, "metrics": {k: m[k] for k in KEYS},
                  "per_class": {c: v["AP50-95"] for c, v in m["per_class"].items()},
                  "total_weight": float(sum(ws)), "seconds": time.monotonic() - t}, out


def save_pred(name, rows):
    raw = {s: [[int(b.category), *map(float, b.xywh), float(b.confidence)] for b in r] for s, r in rows.items()}
    (OUT / "predictions").mkdir(parents=True, exist_ok=True)
    (OUT / "predictions" / f"{name}.json.gz").write_bytes(gzip.compress(json.dumps(raw, allow_nan=False).encode(), mtime=0))


def run_cases(cases, tag):
    OUT.mkdir(parents=True, exist_ok=True)
    lp = OUT / "ledger.json"
    ledger = json.loads(lp.read_text()) if lp.exists() else {}
    (OUT / f"{tag}_plan.json").write_text(json.dumps(cases, indent=1))
    todo = [(n, c) for n, c in cases.items() if n not in ledger]
    base = 0.5685991135610517
    with mp.get_context("spawn").Pool(min(PROCS, max(1, len(todo))), initializer=init_worker) as pool:
        for name, rec, rows in pool.imap_unordered(run_case, todo):
            save_pred(name, rows)
            ledger[name] = rec
            lp.write_text(json.dumps(ledger, indent=1) + "\n")
            m = rec["metrics"]
            print(f"{name:42s} {100*m['mAP50-95']:.3f} d={100*(m['mAP50-95']-base):+.3f} AP75 {100*m['AP75']:.2f} "
                  f"AP90 {100*m['AP90']:.2f} AP95 {100*m['AP95']:.2f} W={rec['total_weight']:.1f} {rec['seconds']:.0f}s", flush=True)
    return ledger


def phase_e1():
    """Strong-detector organisation. Fixed before scores. nms .7 on every non-YOLO member (V09 convention)."""
    c = {"V09": dict(**V09)}
    def case(n, Y, **w): c[n] = dict(Y=Y, w=w)
    case("V09", 3.5, R=2, D=2, F=4)
    for w in (1, 2, 3, 4):
        case(f"add_V{w}", 3.5, R=2, D=2, F=4, V=w)
        case(f"addBest_W{w}", 3.5, R=2, D=2, F=4, W=w)
    for w in (2, 4):
        case(f"repD_V{w}", 3.5, R=2, F=4, V=w)
        case(f"repD_W{w}", 3.5, R=2, F=4, W=w)
    case("repR_V2", 3.5, D=2, F=4, V=2)
    case("repDR_V4_F4", 3.5, F=4, V=4)
    case("repDR_V4_F2", 3.5, F=2, V=4)
    case("repDR_V6_F4", 3.5, F=4, V=6)
    case("repDRF_V6", 3.5, V=6)
    case("repDRF_V8", 3.5, V=8)
    case("noRF_R2_D2_V4", 3.5, R=2, D=2, V=4)
    for Y in (0, 1.75, 7):
        case(f"Y{Y}_R2_D2_F4_V2", Y, R=2, D=2, F=4, V=2)
        case(f"Y{Y}_R2_F4_V4", Y, R=2, F=4, V=4)
    case("both_V2_W2_repD", 3.5, R=2, F=4, V=2, W=2)
    case("both_V2_W2_add", 3.5, R=2, D=2, F=4, V=2, W=2)
    case("hetero_only_R1_F2_V2", 0, R=1, F=2, V=2)
    case("hetero_only_R1_D1_F2_V2", 0, R=1, D=1, F=2, V=2)
    run_cases(c, "e1")

def phase_e2():
    """Around B=V09+DEIMv2-Final w4. Fixed before scores. Final is primary (Best carries selection bias)."""
    c = {}
    def case(n, Y=3.5, nms=None, **kw):
        w = {k: v for k, v in kw.items() if k in "RDFVWLM"}
        o = {k: v for k, v in kw.items() if k not in "RDFVWLM"}
        c[n] = dict(Y=Y, w=w, **o, **({"nms": nms} if nms else {}))
    case("B", R=2, D=2, F=4, V=4)
    for w in (6, 8): case(f"B_V{w}", R=2, D=2, F=4, V=w)
    # leave-one-out around B
    case("B_noY", Y=0, R=2, D=2, F=4, V=4)
    case("B_noR", D=2, F=4, V=4); case("B_noD", R=2, F=4, V=4); case("B_noF", R=2, D=2, V=4)
    fam = {"A": ["a1024", "a1152", "a1024_flip"], "Bf": ["b1152", "b1024_flip"], "B2": ["b2long_1024", "b2long_1280"],
           "R0": ["r0_1024"], "R1": ["r1_1280", "r1_1280_flip", "r1_1536", "r1_tiles_2x2"]}
    allc = ["a1024", "b2long_1024", "a1152", "b1152", "b1024_flip", "a1024_flip", "r0_1024", "r1_1280", "r1_1280_flip",
            "r1_1536", "r1_tiles_2x2", "b2long_1280"]
    for f, drop in fam.items():
        case(f"B_noYfam_{f}", R=2, D=2, F=4, V=4, yolo_channels=[x for x in allc if x not in drop])
    # Y budget x hetero weights
    for Y in (1.75, 2.5):
        case(f"B_Y{Y}", Y=Y, R=2, D=2, F=4, V=4)
        case(f"B_Y{Y}_V6", Y=Y, R=2, D=2, F=4, V=6)
    case("B_R1_D1_F4_V4", R=1, D=1, F=4, V=4); case("B_R2_D1_F4_V4", R=2, D=1, F=4, V=4)
    case("B_R2_D2_F2_V4", R=2, D=2, F=2, V=4); case("B_R2_D2_F4_V4_L2", R=2, D=2, F=4, V=4, L=2)
    case("B_R2_D2_F4_V4_W2", R=2, D=2, F=4, V=4, W=2)
    case("B_R2_D2_F4_V4_W4", R=2, D=2, F=4, V=4, W=4)
    case("B_Vbest_instead", R=2, D=2, F=4, W=4)
    # WBF knobs
    for ct in ("max", "box_and_model_avg", "absent_model_aware_avg"):
        case(f"B_conf_{ct}", R=2, D=2, F=4, V=4, conf_type=ct)
    for iou in (.65, .70, .80):
        case(f"B_iou{iou}", R=2, D=2, F=4, V=4, iou=iou)
    for t in (None, .5, .6, .8):
        case(f"B_Vnms{t}", R=2, D=2, F=4, V=4, nms={"V": t, "R": .7, "D": .7, "F": .7})
    run_cases(c, "e2")

def phase_e3():
    """Slim recipes around B (fixed before scores): drop RT / R1 family / both, Y budget 2.5."""
    c = {}
    allc = ["a1024", "b2long_1024", "a1152", "b1152", "b1024_flip", "a1024_flip", "r0_1024", "r1_1280", "r1_1280_flip",
            "r1_1536", "r1_tiles_2x2", "b2long_1280"]
    noR1 = [x for x in allc if not x.startswith("r1_")]
    c["S1_Y2.5_noRT"] = dict(Y=2.5, w=dict(D=2, F=4, V=4))
    c["S2_Y2.5_noR1fam_noRT"] = dict(Y=2.5, yolo_channels=noR1, w=dict(D=2, F=4, V=4))
    c["S3_Y3.5_noR1fam"] = dict(Y=3.5, yolo_channels=noR1, w=dict(R=2, D=2, F=4, V=4))
    c["S4_Y2.5_noR1fam"] = dict(Y=2.5, yolo_channels=noR1, w=dict(R=2, D=2, F=4, V=4))
    c["S5_Y2.5_R1_D1_F4_V4"] = dict(Y=2.5, w=dict(R=1, D=1, F=4, V=4))
    c["S6_Y2.5_noRT_V5"] = dict(Y=2.5, w=dict(D=2, F=4, V=5))
    c["S7_Y2.5_RT2_D2_F4_V4_Wbest2"] = dict(Y=2.5, w=dict(R=2, D=2, F=4, V=4, W=2))
    run_cases(c, "e3")

def phase_e4():
    """Single / pair organisation: can strong detectors replace the YOLO ensemble? Fixed before scores."""
    c = {}
    c["single_V"] = dict(Y=0, w=dict(V=1)); c["single_W"] = dict(Y=0, w=dict(W=1))
    c["single_F"] = dict(Y=0, w=dict(F=1)); c["single_D"] = dict(Y=0, w=dict(D=1))
    c["yolo12_only"] = dict(Y=3.5, w={})
    c["pair_V1_W1"] = dict(Y=0, w=dict(V=1, W=1))
    c["pair_V1_F1"] = dict(Y=0, w=dict(V=1, F=1))
    c["pair_V1_D1"] = dict(Y=0, w=dict(V=1, D=1))
    c["pair_F1_D1"] = dict(Y=0, w=dict(F=1, D=1))
    c["hetero4_R1_D1_F1_V1"] = dict(Y=0, w=dict(R=1, D=1, F=1, V=1))
    c["hetero5_R1_D1_F1_V1_W1"] = dict(Y=0, w=dict(R=1, D=1, F=1, V=1, W=1))
    c["hetero6_+L1"] = dict(Y=0, w=dict(R=1, D=1, F=1, V=1, W=1, L=1))
    c["yolo_V2"] = dict(Y=3.5, w=dict(V=2))
    c["yolo_V4"] = dict(Y=3.5, w=dict(V=4))
    run_cases(c, "e4")

def _setup_stats():
    from collections import defaultdict
    d = R.load(members=False)
    stems = d["stems"]
    scene = json.loads(Path("runs/val/mmd-r4a-scene-reviewed.json").read_bytes())["scene_groups"]
    groups = defaultdict(list)
    for i, s_ in enumerate(stems):
        groups[scene[s_]].append(i)
    return d, stems, groups


def read_pred(name):
    return R.unpack(R.read(OUT / "predictions" / f"{name}.json.gz"))


def phase_stats():
    """Scene-paired bootstrap (200 draws) for a frozen pair list. No fitting."""
    from r4b_evaluate import rank_diagnostics, scene_resamples
    from r9_validate_cpu import weighted_metrics
    d, stems, groups = _setup_stats()
    truth, dims = d["truth"], d["dims"]
    samples = scene_resamples(list(groups.values()), len(stems), 200)
    largest = sorted(groups, key=lambda g: -len(groups[g]))[:8]
    om = []
    for g in largest:
        v = np.ones(len(stems), int); v[groups[g]] = 0; om.append(v)
    resamples = [np.ones(len(stems), int), *samples, *om]
    names = ["V09", "B", "addBest_W4", "S4_Y2.5_noR1fam", "B_Y2.5", "B_noYfam_R1", "B_noR", "B_noD", "B_noF", "B_noY",
             "B_R2_D2_F4_V4_W2", "hetero5_R1_D1_F1_V1_W1", "repD_V4", "repD_W4", "B_noYfam_A", "B_noYfam_Bf", "B_noYfam_B2",
             "B_noYfam_R0", "B_R2_D2_F4_V4_L2"]
    tab = {}
    for n in names:
        rows = read_pred(n)
        rank, counts, _ = rank_diagnostics(truth, {s_: rows[s_] for s_ in stems}, dims)
        tab[n] = weighted_metrics(rank, counts, resamples)
    pairs = [("B", "V09"), ("addBest_W4", "V09"), ("addBest_W4", "B"), ("S4_Y2.5_noR1fam", "B"), ("B_Y2.5", "B"),
             ("B_noYfam_R1", "B"), ("B_noR", "B"), ("B_noD", "B"), ("B_noF", "B"), ("B_noY", "B"),
             ("B_noYfam_A", "B"), ("B_noYfam_Bf", "B"), ("B_noYfam_B2", "B"), ("B_noYfam_R0", "B"),
             ("B_R2_D2_F4_V4_W2", "B"), ("B_R2_D2_F4_V4_L2", "B"), ("hetero5_R1_D1_F1_V1_W1", "B"),
             ("repD_V4", "V09"), ("repD_W4", "V09"), ("B", "repD_V4")]
    keys = ["mAP50-95", "mAP50", "AP75", "AP90", "AP95"]
    out = {"scene_groups": len(groups), "repeats": 200, "pairs": {}}
    for a, b in pairs:
        dd = 100 * (tab[a] - tab[b])
        lo, hi = np.quantile(dd[1:201, 0], [.025, .975])
        out["pairs"][f"{a} - {b}"] = {"point_pp": dict(zip(keys, dd[0].tolist())),
            "ci95_mAP_pp": [float(lo), float(hi)], "positive_fraction": float((dd[1:201, 0] > 0).mean()),
            "ci95_pp": {k: np.quantile(dd[1:201, i], [.025, .975]).tolist() for i, k in enumerate(keys)},
            "largest8_omission_min_pp": float(dd[201:, 0].min())}
        print(f"{a:26s} - {b:10s} {dd[0,0]:+.3f} [{lo:+.3f},{hi:+.3f}] pos={out['pairs'][f'{a} - {b}']['positive_fraction']:.2f} "
              f"AP90 {dd[0,3]:+.2f} AP95 {dd[0,4]:+.2f} omit-min {dd[201:,0].min():+.2f}", flush=True)
    (OUT / "statistics.json").write_text(json.dumps(out, indent=1) + "\n")


def phase_nested():
    """Nested scene-fold selection over every pooled mixture config containing a new detector (V/W)."""
    from r4b_evaluate import rank_diagnostics
    from r9_validate_cpu import weighted_metrics
    d, stems, groups = _setup_stats()
    truth, dims = d["truth"], d["dims"]
    ledger = json.loads((OUT / "ledger.json").read_text())
    final_only = os.environ.get("R20_POOL") == "final"
    allowed = set("V") if final_only else set("VW")

    def eligible(r):
        c = r["config"]
        w = c["w"]
        if c.get("Y", 0) <= 0 or c.get("conf_type", "avg") != "avg" or len(w) < 3:
            return False
        if not (set(w) & allowed):
            return False
        return not (final_only and set(w) & set("WLM"))
    pool = [n for n, r in ledger.items() if eligible(r) and not n.startswith("single")]
    order = sorted(groups)
    perm = np.random.default_rng(20261130).permutation(len(order))
    fold_of = np.empty(len(stems), int)
    for k_, gi in enumerate(perm):
        fold_of[groups[order[gi]]] = k_ % 5
    masks = []
    for k in range(5):
        masks += [(fold_of != k).astype(int), (fold_of == k).astype(int)]
    tab = {}
    for n in pool + ["V09"]:
        rows = read_pred(n)
        rank, counts, _ = rank_diagnostics(truth, {s_: rows[s_] for s_ in stems}, dims)
        tab[n] = weighted_metrics(rank, counts, masks)[:, 0]
    res = {"pool_size": len(pool), "pool": pool, "folds": []}
    oof, base_oof = {}, {}
    for k in range(5):
        tr = {n: tab[n][2 * k] for n in pool}
        best = max(tr, key=tr.get)
        res["folds"].append({"fold": k, "selected": best, "in_sample_delta_pp": 100 * (tr[best] - tab["V09"][2 * k]),
                             "test_delta_pp": 100 * (tab[best][2 * k + 1] - tab["V09"][2 * k + 1]),
                             "images": int((fold_of == k).sum())})
        rows = read_pred(best)
        for i, s_ in enumerate(stems):
            if fold_of[i] == k:
                oof[s_] = rows[s_]
    m = R.metrics(truth, oof)
    b = R.metrics(truth, read_pred("V09"))
    res["pooled_oof"] = {k: m[k] for k in KEYS}
    res["pooled_oof_delta_pp_vs_V09"] = 100 * (m["mAP50-95"] - b["mAP50-95"])
    (OUT / ("nested_final_only.json" if os.environ.get("R20_POOL") == "final" else "nested.json")).write_text(json.dumps(res, indent=1) + "\n")
    for f in res["folds"]:
        print(f"fold {f['fold']} n={f['images']} sel={f['selected']:30s} in {f['in_sample_delta_pp']:+.2f} held-out {f['test_delta_pp']:+.2f}")
    print(f"pool {len(pool)}  pooled OOF {100*m['mAP50-95']:.3f} ({res['pooled_oof_delta_pp_vs_V09']:+.3f}pp vs V09)")

def phase_comp():
    """Final vs Best DEIMv2 (and RF/DEIM-old) hit complementarity per IoU + per-fold gain of fixed recipes. No fitting."""
    from r9_cpu.util import iou_matrix
    from r4b_evaluate import rank_diagnostics
    from r9_validate_cpu import weighted_metrics
    d, stems, groups = _setup_stats()
    truth, dims = d["truth"], d["dims"]
    src = {"V": JOB / "deimv2-large-1400/final/candidates.json.gz", "W": JOB / "deimv2-large-1400/best/candidates.json.gz",
           "Dold": Path("runs/val/mmd-r12-jobs/job-20261127-221714/deim-candidates/native/candidates.json.gz"),
           "F": Path("runs/val/mmd-r12-rf-native/job-20261128-210723/result/candidates.json.gz")}
    best = {}
    for k, pth in src.items():
        bank = R.unpack(R.read(pth))
        best[k] = {}
        for s_ in stems:
            rows = nms([b for b in bank[s_] if b.confidence >= .05], .7)
            gt = truth[s_]
            iou = np.zeros(len(gt))
            if gt and rows:
                m = iou_matrix(np.array([g.xyxy for g in gt]), np.array([b.xyxy for b in rows]))
                same = np.array([[g.category == b.category for b in rows] for g in gt])
                iou = (m * same).max(1)
            best[k][s_] = iou
    thr = (.5, .75, .9, .95)
    out = {"n_gt": int(sum(len(v) for v in best["V"].values())), "pairs": {}}
    for a, b in (("V", "W"), ("V", "Dold"), ("V", "F"), ("W", "F"), ("Dold", "F")):
        ia = np.concatenate([best[a][s_] for s_ in stems]); ib = np.concatenate([best[b][s_] for s_ in stems])
        out["pairs"][f"{a}-{b}"] = {str(t): {"only_a": int(((ia >= t) & (ib < t)).sum()), "only_b": int(((ia < t) & (ib >= t)).sum()),
                                             "both": int(((ia >= t) & (ib >= t)).sum()), "neither": int(((ia < t) & (ib < t)).sum())} for t in thr}
    out["mean_best_iou"] = {k: float(np.concatenate([v[s_] for s_ in stems]).mean()) for k, v in best.items()}
    out["recall_at"] = {k: {str(t): float((np.concatenate([v[s_] for s_ in stems]) >= t).mean()) for t in thr} for k, v in best.items()}
    ia = np.concatenate([best["V"][s_] for s_ in stems]); ib = np.concatenate([best["W"][s_] for s_ in stems])
    out["corr_V_W_best_iou"] = float(np.corrcoef(ia, ib)[0, 1])
    # per-fold (5 scene folds, same seed as nested) gain of fixed recipes vs V09
    order = sorted(groups); perm = np.random.default_rng(20261130).permutation(len(order))
    fold_of = np.empty(len(stems), int)
    for k_, gi in enumerate(perm):
        fold_of[groups[order[gi]]] = k_ % 5
    masks = [(fold_of == k).astype(int) for k in range(5)]
    out["per_fold_pp"] = {}
    tab = {}
    for n in ("V09", "B", "S4_Y2.5_noR1fam", "addBest_W4", "repD_W4", "B_noYfam_R1"):
        rows = read_pred(n)
        rank, counts, _ = rank_diagnostics(truth, {s_: rows[s_] for s_ in stems}, dims)
        tab[n] = weighted_metrics(rank, counts, masks)[:, 0]
    for n in tab:
        if n != "V09":
            out["per_fold_pp"][n] = [float(100 * (tab[n][k] - tab["V09"][k])) for k in range(5)]
    (OUT / "complement.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))

def phase_geom():
    """Geometry-only test on config B (clusters and cluster scores unchanged): the V (DEIMv2-Final) members' weight in the
    coordinate average is multiplied by g in {1,3,10}, or 'pin' = V-members' mean box when present. g=1 must equal B exactly.
    Frozen before scores; Final only (Best carries selection bias)."""
    import r15_sonnet_research as r15
    global D
    D = load_all()
    cfg = dict(Y=3.5, w=dict(R=2, D=2, F=4, V=4))
    names, ws, thr = build(cfg)
    banks = [bank(n, h) for n, h in zip(names, thr)]
    iV = names.index("V")
    variants = {"g1": 1.0, "g3": 3.0, "g10": 10.0, "pin": None}
    out = {k: {} for k in variants}
    t0 = time.monotonic()
    for i, s_ in enumerate(D["stems"]):
        cl = r15.trace([b[s_] for b in banks], ws, .75)[:300]
        for k, g in variants.items():
            boxes = []
            for c in cl:
                M = c["members"]
                if g is None:
                    v = M[M[:, 3] == iV]
                    w = v[:, 1] if len(v) else M[:, 1]
                    xyxy = (w[:, None] * (v if len(v) else M)[:, 4:8]).sum(0) / w.sum()
                else:
                    w = M[:, 1] * np.where(M[:, 3] == iV, g, 1.0)
                    xyxy = (w[:, None] * M[:, 4:8]).sum(0) / w.sum()
                boxes.append(r15.cluster_to_box(c, xyxy))
            out[k][s_] = submit(boxes, 0)
        if i % 150 == 0:
            print("trace", i, f"{time.monotonic()-t0:.0f}s", flush=True)
    res, base = {}, json.loads((OUT / "ledger.json").read_text())["B"]["metrics"]
    for k in variants:
        m = R.metrics(D["truth"], out[k])
        save_pred(f"geom_{k}", out[k])
        res[k] = {kk: m[kk] for kk in KEYS}
        print(f"geom_{k:5s} {100*m['mAP50-95']:.3f} dB={100*(m['mAP50-95']-base['mAP50-95']):+.3f} "
              f"AP75 {100*m['AP75']:.2f} AP90 {100*m['AP90']:.2f} AP95 {100*m['AP95']:.2f}", flush=True)
    res["g1_equals_B_max_abs_diff"] = max(abs(res["g1"][kk] - base[kk]) for kk in KEYS)
    (OUT / "geom.json").write_text(json.dumps(res, indent=1) + "\n")
    print("g1 parity vs B:", res["g1_equals_B_max_abs_diff"])


PHASES = {"geom": phase_geom, "comp": phase_comp, "e1": phase_e1, "e2": phase_e2, "e3": phase_e3, "e4": phase_e4, "stats": phase_stats, "nested": phase_nested}
if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("phase", choices=list(PHASES)); a = p.parse_args()
    PHASES[a.phase]()
