"""R41 (Claude) read-only CPU attribution diagnostics. No CUDA, no training, no model load.

Run on the Windows host through stdin (see docs/MMD_R41_claude_attribution.md):
  ssh tianxuan "& 'C:\\Users\\96451\\.conda\\envs\\fusion\\python.exe' -W ignore -" < r41_claude_attribution.py

Parts
  A  training telemetry (R28 / R33 / R34 originals): loss vs held-out AP, tail-recipe state.
  B  H600 GT coverage per parent (seen vs unseen) and label-free confidence / pairwise agreement
     on H600 and Test1000 candidates. Test1000 candidates are used ONLY for descriptive,
     label-free statistics; nothing here selects a recipe, weight, threshold or checkpoint.
  C  arithmetic between historical H600 proxies and reported online scores.
Writes runs/research/mmd-r41/diag.json and prints one status line.
"""
import gzip
import json
import os
import sys
import time

os.chdir("C:/Users/96451/projects/mmd")
sys.path.insert(0, ".")
import r15_score as P  # stdlib-only at import

P.configure_cpu_environment()
import numpy as np
import psutil

psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
T0 = time.time()
OUT = "runs/research/mmd-r41"
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(41)
BOOT = 400


def rj(path):
    return json.loads(gzip.open(path, "rb").read())


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ra, rb = a.argsort().argsort().astype(float), b.argsort().argsort().astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


# ------------------------------------------------------------------ A telemetry
def part_a():
    r28 = [json.loads(l) for l in open("runs/rgbdt/mmd-r28-x-1024-cpu3/epochs.jsonl")]
    ap28 = {e["epoch"]: e["native"]["coco_eval_bbox"][0] * 100 for e in r28}
    loss28 = {e["epoch"]: e["train"]["loss"] for e in r28}
    sec28 = {e["epoch"]: e["epoch_seconds"] for e in r28}
    r33 = {}
    for e in range(94, 101):
        d = json.load(open(f"runs/ops/r33-best93/train/epoch-{e:03d}.json"))
        r33[e] = dict(loss=d["train"]["loss"], ap=d["native"]["coco_eval_bbox"][0] * 100, sec=d["epoch_seconds"],
                      opt=d["optimizer_steps"], ema=d["ema_updates"])
    r34 = {}
    for e in range(1, 101):
        d = json.load(open(f"runs/ops/r34-x-full/train/epoch-{e:03d}.json"))
        r34[e] = dict(loss=d["train"]["loss"], sec=d["seconds"], opt=d["optimizer_steps"], ema=d["ema_updates"],
                      peak=d["peak_reserved_mib"])
    marks = (1, 10, 25, 50, 75, 85, 90, 92, 93, 95, 98, 99, 100)
    out = dict(
        r28={e: dict(loss=loss28[e], ap=ap28[e]) for e in marks},
        r34={e: dict(loss=r34[e]["loss"]) for e in marks},
        r33=r33,
        r28_best_epoch=int(max(ap28, key=ap28.get)), r28_best_ap=max(ap28.values()),
        r28_spearman_loss_ap_ep1_100=spearman([loss28[e] for e in range(1, 101)], [ap28[e] for e in range(1, 101)]),
        r28_spearman_loss_ap_ep60_100=spearman([loss28[e] for e in range(60, 101)], [ap28[e] for e in range(60, 101)]),
        r28_spearman_loss_ap_ep93_100=spearman([loss28[e] for e in range(93, 101)], [ap28[e] for e in range(93, 101)]),
        r28_ap_93_to_100_delta=ap28[100] - ap28[93], r28_loss_93_to_100_delta=loss28[100] - loss28[93],
        r33_spearman_loss_ap_ep94_100=spearman([r33[e]["loss"] for e in r33], [r33[e]["ap"] for e in r33]),
        r28_median_epoch_seconds=float(np.median(list(sec28.values()))),
        r34_median_epoch_seconds=float(np.median([r34[e]["sec"] for e in r34])),
        r34_total_hours=sum(r34[e]["sec"] for e in r34) / 3600,
        r28_total_hours=sum(sec28.values()) / 3600,
        r34_loss_ep95_to_99_mean=float(np.mean([r34[e]["loss"] for e in range(95, 100)])),
        r28_loss_ep85_to_92_mean=float(np.mean([loss28[e] for e in range(85, 93)])),
        r34_loss_ep99_to_100=[r34[99]["loss"], r34[100]["loss"]],
        r34_ema_minus_opt_final=r34[100]["ema"] - r34[100]["opt"], r34_peak_mib=max(v["peak"] for v in r34.values()),
        r28_ap_ep85_to_100=[ap28[e] for e in range(85, 101)],
    )
    return out


# ------------------------------------------------------------------ B candidates
def to_arr(rows):
    if not rows:
        return np.zeros(0, int), np.zeros((0, 4)), np.zeros(0)
    a = np.asarray(rows, float)
    w, h = a[:, 3], a[:, 4]
    return a[:, 0].astype(int), np.stack([a[:, 1] - w / 2, a[:, 2] - h / 2, a[:, 1] + w / 2, a[:, 2] + h / 2], 1), a[:, 5]


def iou_m(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    u = aa[:, None] + ab[None, :] - inter
    return np.where(u > 0, inter / np.maximum(u, 1e-12), 0.0)


def nms(c, xy, s, thr=.7):
    keep = []
    order = np.argsort(-s, kind="stable")
    for k in np.unique(c):
        idx = order[c[order] == k]
        m = iou_m(xy[idx], xy[idx])
        alive = np.ones(len(idx), bool)
        for i in range(len(idx)):
            if alive[i]:
                keep.append(idx[i])
                alive[i + 1:] &= ~(m[i, i + 1:] > thr)
    keep = np.array(sorted(keep, key=lambda i: -s[i]), int)
    return c[keep], xy[keep], s[keep]


def same_class_best(ac, axy, bc, bxy):
    """For each row of A, max same-class IoU against B rows (0 if none)."""
    if len(ac) == 0:
        return np.zeros(0)
    if len(bc) == 0:
        return np.zeros(len(ac))
    return (iou_m(axy, bxy) * (ac[:, None] == bc[None, :])).max(1)


H600 = dict(
    oldX="runs/ops/r28-jobs/mmd-r28-x-1024-cpu3/managed/final/candidates.json.gz",
    oldXbest93="runs/ops/r28-jobs/mmd-r28-x-1024-cpu3/managed/best/candidates.json.gz",
    R33="runs/ops/r33-best93/endpoint/candidates.json.gz",
    Full="runs/ops/r34-x-full/endpoint/candidates.json.gz",
    R6="runs/research/mmd-r31-astra/input/round6/route2-dfine-rgbir-s0-bestAP.json.gz",
    R7="runs/research/mmd-r31-astra/input/round7/route2-deimv2l-rgbir-1024-final.json.gz")
TEST = dict(
    oldX="runs/ops/r32-production/v14-v15-01/cache/XFinal/candidates.json.gz",
    Full="runs/ops/r34-delivery/cache/R34-Final100-Test1000/candidates.json.gz",
    R6="runs/ops/r32-cross/cache/R6/candidates.json.gz",
    R7="runs/ops/r32-cross/cache/R7/candidates.json.gz")
THR = (.5, .75, .9)
TAU, TAU_B = .3, .05


def load_split(paths, stems=None):
    bank = {}
    for name, p in paths.items():
        raw = rj(p)
        ss = stems if stems is not None else sorted(raw)
        if set(raw) != set(ss):
            raise ValueError(f"stem mismatch {name}")
        bank[name] = [nms(*to_arr(raw[s])) for s in ss]
    return bank, (list(stems) if stems is not None else ss)


def conf_arrays(rows):
    return np.array([[(s >= .5).sum(), (s >= .8).sum(), s.max() if len(s) else 0.0] for _, _, s in rows])


def agree_arrays(A, B):
    out = np.zeros((len(A), 1 + len(THR)))
    for i, ((ac, axy, as_), (bc, bxy, bs_)) in enumerate(zip(A, B)):
        ha = as_ >= TAU
        hb = bs_ >= TAU_B
        best = same_class_best(ac[ha], axy[ha], bc[hb], bxy[hb])
        out[i, 0] = len(best)
        for j, t in enumerate(THR):
            out[i, 1 + j] = (best >= t).sum()
    return out


def gt_cov(rows, truth_arr):
    out = np.zeros((len(rows), 5))  # n_gt, >=.5 .75 .9 .95
    for i, ((c, xy, s), (gc, gxy)) in enumerate(zip(rows, truth_arr)):
        out[i, 0] = len(gc)
        if len(gc) == 0:
            continue
        q = (iou_m(gxy, xy) * (gc[:, None] == c[None, :])).max(1) if len(c) else np.zeros(len(gc))
        for j, t in enumerate((.5, .75, .9, .95)):
            out[i, 1 + j] = (q >= t).sum()
    return out


def ratio(arr, idx=None):
    a = arr if idx is None else arr[idx]
    s = a.sum(0)
    return s[1:] / max(s[0], 1)


def boot_ci(arr_dict, n, fn):
    """Image-cluster bootstrap of fn(resample_idx) -> dict[str, np.ndarray]."""
    draws = [fn(RNG.integers(0, n, n)) for _ in range(BOOT)]
    keys = draws[0].keys()
    return {k: dict(lo=np.percentile([d[k] for d in draws], 2.5, 0).tolist(),
                    hi=np.percentile([d[k] for d in draws], 97.5, 0).tolist()) for k in keys}


def part_b():
    index, stems = P.manifest_context()
    truth, _ = P.health_truth(index, stems)
    tarr = [(np.array([b.category for b in truth[s]], int), np.array([b.xyxy for b in truth[s]], float).reshape(-1, 4))
            for s in stems]
    hb, _ = load_split(H600, stems)
    tb, tstems = load_split(TEST)
    res = dict(h600_images=len(stems), test_images=len(tstems), tau_a=TAU, tau_b=TAU_B, nms=.7)
    # GT coverage on H600 (labels): seen (Full) vs unseen parents
    cov = {k: gt_cov(v, tarr) for k, v in hb.items()}
    res["h600_gt_coverage_frac"] = {k: dict(n_gt=int(v[:, 0].sum()), frac=(v[:, 1:].sum(0) / v[:, 0].sum()).tolist())
                                    for k, v in cov.items()}
    res["h600_gt_coverage_cols"] = [">=.50", ">=.75", ">=.90", ">=.95"]
    # confidence statistics
    ch = {k: conf_arrays(v) for k, v in hb.items()}
    ct = {k: conf_arrays(v) for k, v in tb.items()}
    res["conf_cols"] = ["rows>=.5/img", "rows>=.8/img", "mean image max conf"]
    res["conf_h600"] = {k: v.mean(0).tolist() for k, v in ch.items()}
    res["conf_test"] = {k: v.mean(0).tolist() for k, v in ct.items()}
    # pairwise agreement
    names_h = list(hb)
    names_t = list(tb)
    ah = {(a, b): agree_arrays(hb[a], hb[b]) for a in names_h for b in names_h if a != b}
    at = {(a, b): agree_arrays(tb[a], tb[b]) for a in names_t for b in names_t if a != b}
    res["agree_cols"] = ["frac>=.50", "frac>=.75", "frac>=.90"]
    res["agree_h600"] = {f"{a}->{b}": dict(n=int(v[:, 0].sum()), frac=ratio(v).tolist()) for (a, b), v in ah.items()}
    res["agree_test"] = {f"{a}->{b}": dict(n=int(v[:, 0].sum()), frac=ratio(v).tolist()) for (a, b), v in at.items()}
    # bootstrap CIs (image clusters) and difference-in-differences H600 - Test
    nh, nt = len(stems), len(tstems)
    focus = [("Full", "oldX"), ("oldX", "Full"), ("R7", "oldX"), ("oldX", "R7"), ("R6", "oldX"), ("oldX", "R6"),
             ("Full", "R7"), ("R7", "Full"), ("Full", "R6"), ("R6", "Full"), ("R7", "R6"), ("R6", "R7")]
    draws = []
    for _ in range(BOOT):
        ih, it = RNG.integers(0, nh, nh), RNG.integers(0, nt, nt)
        d = {}
        for p in focus:
            d["H-T " + "->".join(p)] = ratio(ah[p], ih) - ratio(at[p], it)
        for ctrl in (("R7", "oldX"), ("R6", "oldX")):
            d["DiD Full->oldX vs " + "->".join(ctrl)] = (d["H-T Full->oldX"] - d["H-T " + "->".join(ctrl)])
        for ctrl in (("oldX", "R7"), ("oldX", "R6")):
            d["DiD oldX->Full vs " + "->".join(ctrl)] = (d["H-T oldX->Full"] - d["H-T " + "->".join(ctrl)])
        draws.append(d)
    point = {}
    for p in focus:
        point["H-T " + "->".join(p)] = ratio(ah[p]) - ratio(at[p])
    for ctrl in (("R7", "oldX"), ("R6", "oldX")):
        point["DiD Full->oldX vs " + "->".join(ctrl)] = point["H-T Full->oldX"] - point["H-T " + "->".join(ctrl)]
    for ctrl in (("oldX", "R7"), ("oldX", "R6")):
        point["DiD oldX->Full vs " + "->".join(ctrl)] = point["H-T oldX->Full"] - point["H-T " + "->".join(ctrl)]
    res["diff_h600_minus_test"] = {k: dict(point=v.tolist(), lo=np.percentile([d[k] for d in draws], 2.5, 0).tolist(),
                                           hi=np.percentile([d[k] for d in draws], 97.5, 0).tolist())
                                   for k, v in point.items()}
    # confidence H600 - Test difference-in-differences (means per image)
    cd = []
    for _ in range(BOOT):
        ih, it = RNG.integers(0, nh, nh), RNG.integers(0, nt, nt)
        row = {k: ch[k][ih].mean(0) - ct[k][it].mean(0) for k in names_t}
        row["DiD Full-R7"] = row["Full"] - row["R7"]; row["DiD Full-oldX"] = row["Full"] - row["oldX"]
        cd.append(row)
    cpoint = {k: ch[k].mean(0) - ct[k].mean(0) for k in names_t}
    cpoint["DiD Full-R7"] = cpoint["Full"] - cpoint["R7"]; cpoint["DiD Full-oldX"] = cpoint["Full"] - cpoint["oldX"]
    res["conf_h600_minus_test"] = {k: dict(point=v.tolist(), lo=np.percentile([d[k] for d in cd], 2.5, 0).tolist(),
                                           hi=np.percentile([d[k] for d in cd], 97.5, 0).tolist())
                                   for k, v in cpoint.items()}
    return res


# ------------------------------------------------------------------ C arithmetic
def part_c():
    # (H600 held-out proxy %, reported online %). Sources: docs/MMD_current_status.md, R29/R31/R32/R14/R20 reports.
    clean = {"V09": (56.8599114, 56.6), "V10": (58.462119, 57.5), "V11": (58.233696, 57.3), "V12": (58.550738, 57.7),
             "V13": (58.572860, 57.6), "V14": (58.862027, 58.4), "V15": (58.820731, 58.3), "V16": (59.432479, 59.1),
             "V17": (59.316770, 58.7)}
    off = np.array([o - h for h, o in clean.values()])
    r34 = {"V19": (65.932533, 59.3, 4 / 20.5), "V20": (65.199623, 59.6, 4 / 24.5), "V21": (63.253672, 59.3, 2 / 20.5),
           "V22": (77.959071, 56.1, 1.0), "V23": (77.638992, 56.0, 1.0)}
    v16h, v16o = clean["V16"]
    mean_off = float(off.mean())
    rows = {}
    for k, (h, o, share) in r34.items():
        inflation = h - (o - mean_off)
        rows[k] = dict(h600_in_train=h, online=o, gap=h - o, in_train_gain_vs_V16=h - v16h, online_gain_vs_V16=o - v16o,
                       online_over_h600_gain=(o - v16o) / (h - v16h) if k not in ("V22", "V23") else None,
                       inflation_vs_clean_offset=inflation, full_weight_share=share, inflation_per_share=inflation / share)
    single = dict(
        r28_final_raw=54.390363, r33_raw=55.725879, v22_online=56.1,
        v22_minus_r28=56.1 - 54.390363, v22_minus_r33=56.1 - 55.725879,
        v22_plus_offset_minus_r28=56.1 - mean_off - 54.390363, v22_plus_offset_minus_r33=56.1 - mean_off - 55.725879)
    return dict(clean_offsets={k: o - h for k, (h, o) in clean.items()}, clean_offset_mean=mean_off,
                clean_offset_min=float(off.min()), clean_offset_max=float(off.max()), clean_offset_sd=float(off.std(ddof=1)),
                r34_versions=rows, single_model_bracket=single)


if __name__ == "__main__":
    out = dict(schema="mmd-r41-claude-attribution-v1", cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"),
               a=part_a(), c=part_c())
    out["b"] = part_b()
    out["seconds"] = time.time() - T0
    out["peak_wset_mib"] = psutil.Process().memory_info().peak_wset / 2**20
    out["torch_imported"] = "torch" in sys.modules
    json.dump(out, open(f"{OUT}/diag.json", "w"), indent=1)
    print("OK", f"{OUT}/diag.json", round(out["seconds"], 1), "s", round(out["peak_wset_mib"]), "MiB")
