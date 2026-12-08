"""P0-C: H600 diagnostic statistics for the RPSB-v2 short-training degradation (CPU only, read-only on runs/ops).

Run on tx with the r45 prodenv python (numpy/scipy, no torch):
  nice -n 10 ionice -c3 prodenv/bin/python -B p0c_stats.py --root ~/projects/mmd --out /tmp/align_p0c/out/p0c_stats.json

Contents (H600 is used for DIAGNOSIS only, never to select a parameter):
  * point table (NMS0.7 and raw) for rgb60, rpsb60, C0, B0..B5, X1 (real + off), C3 Final100;
  * reproduction check against the arms' own score.json (same seed 20261207 / 600 draws);
  * paired scene bootstrap (364 scenes) with a NEW seed and more draws, for C0-vs-mother and B-vs-C0 contrasts;
  * per-class and per-IoU decomposition of C0 - rgb60;
  * leave-one-scene-out (jackknife) influence of the C0 - rgb60 delta;
  * between-arm spread of the RGB-only ("off") detectors as an empirical training-variation proxy.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ARMS = ["B0", "B1", "B2", "B3", "B4", "B5", "X1"]


def main(a):
    root = a.root.resolve(strict=True)
    os.chdir(root)
    sys.path[:0] = [str(root), str(root / "runs/ops/spatial-edge-20261207/inputs/source")]
    sys.dont_write_bytecode = True
    import numpy as np
    import r15_score as P
    import r38_r39_evaluate as E
    from dfine_bootstrap import Prepared, ap101, NC, NT
    from postproc_eval import submit
    from r9_cpu.d2_rt_duplicates_lib import nms
    from research.r45 import evaluate as Eval

    t0 = time.monotonic()
    spec = P.read(root / "mmd_r38_r39_v16.json")
    stems = [p.stem for p in Eval.validation_images(Eval.checked(root, spec["manifest"]), root)]
    folds = P.read(Eval.checked(root, spec["folds"]))["folds"]
    scene = {r["stem"]: r["scene"] for rows in folds for r in rows}
    truth, _ = E.truth_inputs(root, spec, stems)

    def read_bank(path):
        raw = P.read(path)
        if set(raw) != set(stems):
            raise ValueError(f"{path}: stems differ from H600")
        bank = E.unpack({s: raw[s] for s in stems})
        return {s: bank[s] for s in stems}

    v2 = Path("runs/ops/rpsb-v2-20261208")
    train = Path("runs/ops/rpsb-train-20261208")
    paths = {"rgb60": train / "post-rgb/current/export/real/candidates.json.gz",
             "rpsb60": train / "post-rpsb/current/export/real/candidates.json.gz",
             "C0": v2 / "C0/export/real/candidates.json.gz"}
    for arm in ARMS:
        paths[f"{arm}_real"] = v2 / arm / "export/real/candidates.json.gz"
        paths[f"{arm}_off"] = v2 / arm / "export/off/candidates.json.gz"
    banks, sha = {}, {}
    for name, path in paths.items():
        banks[name], sha[name] = read_bank(path), P.sha(path)
    c3 = {"name": "C3", "path": "runs/ops/r38-c3/endpoint/candidates.json.gz",
          "sha256": "168e1c920eed4ef801ebb4ce8435debaf43f839ab4abf1fce173bd291466d9cc"}
    banks["c3_final100"], sha["c3_final100"] = Eval.load_bank(root, c3, stems), c3["sha256"]

    subs = {}
    for name, bank in banks.items():
        subs[f"{name}/nms70"] = {s: submit(nms(bank[s], .7), 0) for s in stems}
        if name in ("rgb60", "rpsb60", "C0", "c3_final100"):
            subs[f"{name}/raw"] = {s: submit(bank[s], 0) for s in stems}
    prep = {k: Prepared(v, truth, stems) for k, v in subs.items()}
    print(f"prepared {len(prep)} banks in {time.monotonic() - t0:.0f}s", flush=True)

    scenes = sorted({scene[s] for s in stems})
    sid = np.array([scenes.index(scene[s]) for s in stems])
    ones = np.ones(len(stems), np.int64)
    idx = {"AP50": 0, "AP75": 5, "AP90": 8, "AP95": 9}
    point = {k: p.evaluate(ones) for k, p in prep.items()}

    def scalar(v, key):
        return float(v.mean()) if key == "mAP50-95" else float(v[idx[key]])

    out = {"schema": "mmd-p0c-stats-v1", "scope": "H600 diagnostic only; CPU; no Test1000; no parameter selection",
           "n_images": len(stems), "n_scenes": len(scenes), "bank_sha256": sha}
    out["points_pp"] = {k: {m: 100 * scalar(v, m) for m in ("mAP50-95", *idx)} for k, v in point.items()}

    # ---- reproduction of score.json (seed 20261207, 600 draws) --------------------------------------------------
    def draws_for(seed, n):
        return np.random.default_rng(seed).multinomial(len(scenes), np.full(len(scenes), 1 / len(scenes)), size=n)[:, sid]

    def boot(names, seed, n):
        d = draws_for(seed, n)
        return {k: np.array([prep[k].evaluate(x) for x in d]) for k in names}

    def pair_stat(dv, x, y, key="mAP50-95"):
        f = (lambda v: v.mean(1)) if key == "mAP50-95" else (lambda v, i=idx[key]: v[:, i])
        delta = 100 * (f(dv[x]) - f(dv[y]))
        lo, hi = np.percentile(delta, [2.5, 97.5])
        return {"delta_pp": 100 * (scalar(point[x], key) - scalar(point[y], key)), "ci95_pp": [float(lo), float(hi)],
                "boot_mean_pp": float(delta.mean()), "boot_sd_pp": float(delta.std(ddof=1)),
                "frac_draws_lt0": float((delta < 0).mean()), "frac_draws_gt0": float((delta > 0).mean())}

    pairs = [("C0/nms70", "rgb60/nms70"), ("C0/nms70", "rpsb60/nms70"), ("rpsb60/nms70", "rgb60/nms70"),
             ("rgb60/nms70", "c3_final100/nms70"), ("C0/raw", "rgb60/raw")]
    for arm in ARMS:
        pairs += [(f"{arm}_real/nms70", "C0/nms70"), (f"{arm}_off/nms70", "C0/nms70"), (f"{arm}_real/nms70", "rgb60/nms70"),
                  (f"{arm}_off/nms70", "rgb60/nms70"), (f"{arm}_real/nms70", f"{arm}_off/nms70")]
    need = sorted({k for p in pairs for k in p})

    dv0 = boot(["C0/nms70", "rgb60/nms70", "rpsb60/nms70"], 20261207, 600)
    out["repro_seed20261207_600draws"] = {
        "C0-rgb60/nms70": pair_stat(dv0, "C0/nms70", "rgb60/nms70"), "C0-rpsb60/nms70": pair_stat(dv0, "C0/nms70", "rpsb60/nms70"),
        "note": "must equal the arm score.json: C0-rgb60 nms70 -1.0678 [-1.844,-0.594]"}
    print("repro done", flush=True)

    dv = boot(need, a.seed, a.draws)
    out["bootstrap"] = {"seed": a.seed, "draws": a.draws, "unit": "scene (364), paired, percentile 95%",
                        "pairs": {f"{x}-{y}": {m: pair_stat(dv, x, y, m) for m in ("mAP50-95", *idx)} for x, y in pairs}}
    print(f"bootstrap done {time.monotonic() - t0:.0f}s", flush=True)

    # ---- per-class / per-IoU decomposition -----------------------------------------------------------------------
    def per_class(p, counts):
        o = np.zeros((NC, NT))
        for c in range(NC):
            gt = int((counts * p.gt[:, c]).sum())
            if gt == 0 or p.conf[c].size == 0:
                continue
            rep = np.repeat(np.arange(p.conf[c].size), counts[p.img[c]])
            if rep.size == 0:
                continue
            chosen = rep[np.argsort(-p.conf[c][rep], kind="stable")]
            for t in range(NT):
                o[c, t] = ap101(p.flag[c][t][chosen], gt)
        return o

    classes = ["person", "boat", "animal", "seat", "sign", "bicycle", "car", "ball", "light", "garbage can", "uav", "tricycle"]
    gt_per_class = prep["rgb60/nms70"].gt.sum(0)
    pc = {k: per_class(prep[k], ones) for k in ("rgb60/nms70", "C0/nms70", "rpsb60/nms70")}
    d = 100 * (pc["C0/nms70"] - pc["rgb60/nms70"])
    # class-level paired bootstrap of the class mAP delta (same draws as the main bootstrap, first 1000 draws)
    dd = draws_for(a.seed, a.draws)[:1000]
    boot_cls = np.array([per_class(prep["C0/nms70"], x).mean(1) - per_class(prep["rgb60/nms70"], x).mean(1) for x in dd]) * 100
    out["per_class_C0_minus_rgb60_nms70"] = {
        "gt_count": {c: int(n) for c, n in zip(classes, gt_per_class)},
        "class_mAP5095_delta_pp": {c: float(d[i].mean()) for i, c in enumerate(classes)},
        "class_delta_ci95_pp_1000draws": {c: [float(np.percentile(boot_cls[:, i], 2.5)), float(np.percentile(boot_cls[:, i], 97.5))]
                                          for i, c in enumerate(classes)},
        "contribution_to_mAP_delta_pp": {c: float(d[i].mean() / NC) for i, c in enumerate(classes)}}
    # per-IoU delta of the overall mAP = mean over classes at that threshold
    out["per_class_C0_minus_rgb60_nms70"]["per_iou_delta_pp"] = {f"{.5 + .05 * t:.2f}": float(d[:, t].mean()) for t in range(NT)}
    out["per_class_C0_minus_rgb60_nms70"]["sum_abs_class_delta_pp"] = float(np.abs(d.mean(1)).sum() / NC)
    out["per_class_C0_minus_rgb60_nms70"]["n_classes_negative"] = int((d.mean(1) < 0).sum())

    # ---- leave-one-scene-out influence on C0 - rgb60 ---------------------------------------------------------------
    full = 100 * (point["C0/nms70"].mean() - point["rgb60/nms70"].mean())
    loo = []
    for j in range(len(scenes)):
        cnt = (sid != j).astype(np.int64)
        loo.append(100 * (prep["C0/nms70"].evaluate(cnt).mean() - prep["rgb60/nms70"].evaluate(cnt).mean()))
    loo = np.array(loo)
    infl = full - loo  # positive: scene pushes the delta up (toward 0 when delta<0 means scene supports less negative)
    order = np.argsort(loo)  # most negative leave-out delta first == scenes whose removal makes delta MORE negative
    n_img = np.bincount(sid)
    out["jackknife_scene_C0_minus_rgb60_nms70"] = {
        "full_delta_pp": float(full), "loo_min_pp": float(loo.min()), "loo_max_pp": float(loo.max()),
        "loo_sd_pp": float(loo.std(ddof=1)),
        "jackknife_se_pp": float(np.sqrt((len(loo) - 1) / len(loo) * ((loo - loo.mean()) ** 2).sum())),
        "n_loo_delta_ge0": int((loo >= 0).sum()),
        "top5_scenes_removal_most_toward_zero": [{"scene": scenes[j], "images": int(n_img[j]), "loo_delta_pp": float(loo[j])} for j in order[::-1][:5]],
        "top5_scenes_removal_most_negative": [{"scene": scenes[j], "images": int(n_img[j]), "loo_delta_pp": float(loo[j])} for j in order[:5]],
        "scene_image_count_max": int(n_img.max()), "scene_image_count_median": float(np.median(n_img))}
    # remove top-k most influential scenes together
    top = np.argsort(-loo)  # scenes whose removal gives the largest (least negative) delta
    out["jackknife_scene_C0_minus_rgb60_nms70"]["delta_after_removing_top_k_influential_scenes_pp"] = {}
    for k in (5, 10, 20, 40):
        cnt = np.ones(len(stems), np.int64)
        for j in top[:k]:
            cnt[sid == j] = 0
        out["jackknife_scene_C0_minus_rgb60_nms70"]["delta_after_removing_top_k_influential_scenes_pp"][str(k)] = float(
            100 * (prep["C0/nms70"].evaluate(cnt).mean() - prep["rgb60/nms70"].evaluate(cnt).mean()))
    print("jackknife done", flush=True)

    # ---- between-arm spread of the RGB-only (off) detectors --------------------------------------------------------
    off = {arm: out["points_pp"][f"{arm}_off/nms70"]["mAP50-95"] for arm in ARMS}
    real = {arm: out["points_pp"][f"{arm}_real/nms70"]["mAP50-95"] for arm in ARMS}
    c0, rgb = out["points_pp"]["C0/nms70"]["mAP50-95"], out["points_pp"]["rgb60/nms70"]["mAP50-95"]
    vals = np.array(list(off.values()) + [c0])
    out["rgb_only_spread_proxy"] = {
        "note": "7 bridge arms with the bridge switched OFF + C0: RGB-only detectors from the same mother/data/seed, different bridge gradients. "
                "Not independent seeds: a proxy, NOT a seed-variance estimate.",
        "off_mAP_pp": off, "real_mAP_pp": real, "C0_mAP_pp": c0, "rgb60_mAP_pp": rgb,
        "sd_of_8_rgb_only_pp": float(vals.std(ddof=1)), "range_pp": [float(vals.min()), float(vals.max())],
        "mean_of_8_minus_rgb60_pp": float(vals.mean() - rgb),
        "all_8_below_rgb60": bool((vals < rgb).all()),
        "real_minus_C0_pp": {k: v - c0 for k, v in real.items()}, "off_minus_C0_pp": {k: v - c0 for k, v in off.items()},
        "max_real_minus_C0_over_sd": float((max(real.values()) - c0) / vals.std(ddof=1))}

    # ---- reproduction against the arms' own score.json -------------------------------------------------------------
    rep = {}
    for arm, key in (("C0", "C0_real"), ("B4", "B4_real"), ("B0", "B0_real")):
        sj = json.loads((v2 / arm / "score/score.json").read_text())
        mine = out["points_pp"]["C0/nms70" if arm == "C0" else f"{arm}_real/nms70"]["mAP50-95"]
        rep[arm] = {"score_json_nms70_mAP_pp": 100 * sj["metrics"][f"{key}/nms70"]["mAP50-95"], "recomputed_pp": mine}
    out["reproduction_point_check"] = rep
    out["seconds"] = time.monotonic() - t0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print("DONE", f"{out['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--draws", type=int, default=2000)
    main(ap.parse_args())
