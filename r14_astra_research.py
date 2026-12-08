"""Bounded Astra R14 CPU study using only the public Train1400/H600 index.

All heavy phases run on Windows. No inference, training, or Test1000 inputs.
"""
import argparse
from collections import defaultdict
import gc
import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time

for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np

from e05_competition_eval import Box, CLASSES, score_competition, validation_images
from postproc_eval import fuse, submit
from r9_cpu.d2_rt_duplicates_lib import nms

INDEX = Path("docs/MMD_R14_assets.json")
OUT = Path("runs/val/mmd-r14-astra")
BASELINE = .5465620316777892
KEYS = ["mAP50-95", "AP50", "AP75", "AP90", "AP95"]
ALIASES = {"B": "RF-native-Best", "F": "RF-native-Final", "D": "DEIM-Native-Final", "R": "RT1400-1024"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False,
                              default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item()) + "\n", encoding="utf-8")


def read(path):
    path = Path(path)
    return json.loads(gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes())


def unpack(raw):
    return {s: [Box(int(r[0]), tuple(r[1:5]), float(r[5])) for r in rows] for s, rows in raw.items()}


def cache(path, bank):
    raw = {s: [[b.category, *map(float, b.xywh), float(b.confidence)] for b in rows] for s, rows in bank.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(json.dumps(raw, allow_nan=False).encode(), mtime=0))


def metrics(truth, rows):
    score = score_competition(truth, rows)
    return {**score, "AP50": score["mAP50"], "AP90": score["by_iou"]["0.90"], "AP95": score["by_iou"]["0.95"]}


def verify(record):
    assert sha(record["path"]) == record["sha256"], record["path"]


def load(members=True):
    index = read(INDEX)
    h = index["h600"]
    for key in ["manifest", "truth", "dimensions", "scene_groups", "scene_slices"]:
        verify(h[key])
    for record in index["tools"].values():
        # Only the directly reused scoring/fusion/statistics helpers are required.
        if record["path"] in ["e05_competition_eval.py", "postproc_eval.py", "r9_cpu/d2_rt_duplicates_lib.py", "r4b_evaluate.py", "r9_validate_cpu.py"]:
            verify(record)
    stems = [p.stem for p in validation_images(Path(h["manifest"]["path"]), Path("."))]
    truth = unpack(read(h["truth"]["path"])["truth"])
    assert set(stems) == set(truth) and sum(map(len, truth.values())) == 4028
    d = {"index": index, "stems": stems, "truth": {s: truth[s] for s in stems},
         "dims": read(h["dimensions"]["path"]), "banks": {}, "yolo": [], "f1_weights": [], "sources": {}}
    if not members:
        return d
    # Parse one file at a time; the only shared cache contains historical YOLO views.
    assets = [a for a in index["train1400_assets"] if a["id"].startswith("F1/") or a["id"] in ALIASES.values()]
    by_path = defaultdict(list)
    for a in assets:
        assert not a["h600_training_overlap"] and a["training_images"] == 1400
        by_path[a["candidate"]["path"]].append(a)
    for path, aa in by_path.items():
        verify(aa[0]["candidate"])
        raw = read(path)
        for a in aa:
            data = raw
            for key in (a.get("json_selector") or "").split("."):
                if key:
                    data = data[key]
            bank = unpack(data)
            assert set(bank) == set(stems), a["id"]
            name = a["id"].split("/", 1)[1] if a["id"].startswith("F1/") else next(k for k, v in ALIASES.items() if v == a["id"])
            d["banks"][name] = bank
            d["sources"][name] = a
        del raw, data, bank
        gc.collect()
    for a in assets:
        if a["id"].startswith("F1/"):
            d["yolo"].append(a["id"].split("/", 1)[1])
            d["f1_weights"].append(a["f1_weight"])
    for name in ["D", "R"]:
        d["banks"][name] = {s: nms(rows, .70) for s, rows in d["banks"][name].items()}
    return d


def components(d, cfg):
    names, weights = [], []
    if cfg.get("Y", 0):
        selected = cfg.get("yolo_channels", d["yolo"])
        ws = [d["f1_weights"][d["yolo"].index(c)] for c in selected]
        names += selected
        weights += [w * cfg["Y"] / sum(ws) for w in ws]
    for key in ["R", "D", "B", "F"]:
        if cfg.get(key, 0):
            names.append(key)
            weights.append(cfg[key])
    return names, weights


def fused(d, cfg):
    names, weights = components(d, cfg)
    result = {}
    for s in d["stems"]:
        per = [d["banks"][name][s] for name in names]
        if cfg.get("rf_nms") is not None:
            per = [nms(rows, cfg["rf_nms"]) if n in ["B", "F"] else rows for n, rows in zip(names, per)]
        result[s] = submit(per[0] if cfg.get("single") else fuse(per, cfg.get("iou", .75), weights), 0)
    return result


def evaluate(d, name, cfg, rows, elapsed=0):
    ledger_path = OUT / "ledger.json"
    ledger = read(ledger_path) if ledger_path.exists() else {}
    assert name not in ledger, f"Refuse to replace experiment {name}"
    start = time.monotonic()
    sc = metrics(d["truth"], rows)
    path = OUT / "predictions" / f"{name}.json.gz"
    cache(path, rows)
    ledger[name] = {"config": cfg, "metrics": sc, "delta_v08_pp": 100 * (sc["mAP50-95"] - BASELINE),
                    "prediction_path": str(path), "prediction_sha256": sha(path), "replay_seconds": elapsed,
                    "score_seconds": time.monotonic() - start, "exit_code": 0}
    save(OUT / "scores" / f"{name}.json", ledger[name])
    save(ledger_path, ledger)
    print(name, " ".join(f"{k}={sc[k]*100:.7f}" for k in KEYS), flush=True)
    return sc


def run_cases(d, phase, cases):
    plan = OUT / f"{phase}_plan.json"
    assert not plan.exists(), f"Use a new output or phase name: {plan}"
    save(plan, cases)
    for name, cfg in cases.items():
        t = time.monotonic()
        rows = fused(d, cfg)
        evaluate(d, name, cfg, rows, time.monotonic() - t)


def baseline():
    d = load()
    old = next(x for x in d["index"]["baselines"] if x["id"] == "native_nms0.7_w4")
    verify(old["predictions"])
    saved = unpack(read(old["predictions"]["path"]))
    sc = evaluate(d, "V08_saved", {"source": old["predictions"]}, saved)
    assert max(abs(sc[k] - old["score"][k]) for k in KEYS) < 1e-12
    t = time.monotonic()
    rows = fused(d, {"Y": 7, "R": 4, "D": 4})
    sc = evaluate(d, "V08", {"Y": 7, "R": 4, "D": 4}, rows, time.monotonic() - t)
    assert max(abs(sc[k] - old["score"][k]) for k in KEYS) < 1e-12
    # Serialized source rows can differ in formatting; require exact Box parity.
    assert rows == saved
    save(OUT / "reproduction.json", {"passed": True, "metrics": sc, "prediction_box_parity": True,
         "source_index_sha256": sha(INDEX), "sources": d["sources"], "h600": d["index"]["h600"],
         "versions": {p: importlib.metadata.version(p) for p in ["numpy", "scipy", "ensemble-boxes"]},
         "python": sys.version, "platform": platform.platform(), "logical_cpus": os.cpu_count(),
         "workers": 1, "numerical_threads": 1})


def simple():
    d = load()
    cases = {
        "RF_Best": {"B": 1, "single": True},
        "RF_Final": {"F": 1, "single": True},
        "RF_Best_Final": {"B": 1, "F": 1},
        "RF_Best_DEIM": {"B": 1, "D": 1},
        "RF_Best_RT": {"B": 1, "R": 1},
        "hetero3": {"B": 1, "D": 1, "R": 1},
        "V08_add_B4": {"Y": 7, "R": 4, "D": 4, "B": 4, "budget": "new member; total19"},
        "V08_add_F4": {"Y": 7, "R": 4, "D": 4, "F": 4, "budget": "new member; total19"},
        "fixed15_B4": {"Y": 3, "R": 4, "D": 4, "B": 4, "budget": "fixed weight15; new member"},
        "replace_RT_B4": {"Y": 7, "D": 4, "B": 4, "budget": "same member count; weight15"},
        "replace_DEIM_B4": {"Y": 7, "R": 4, "B": 4, "budget": "same member count; weight15"},
    }
    run_cases(d, "simple", cases)
    ledger = read(OUT / "ledger.json")
    for short, key in [("B", "RF_Best"), ("F", "RF_Final")]:
        expected = d["sources"][short]["score"]
        # Source RF files have sorted stem order. Quantized score ties can depend
        # on image order; retain the common manifest ordering for every R14 case.
        diff = {k: 100 * (ledger[key]["metrics"][k] - expected[k]) for k in KEYS}
        save(OUT / f"{key}_reference_order_delta.json", {"delta_pp": diff, "explanation": "common H600 manifest order vs RF export order"})


def statistics():
    from random import Random
    from r4b_evaluate import rank_diagnostics, scene_resamples
    from r9_validate_cpu import weighted_metrics

    d = load(members=False)
    selection = read(OUT / "selection.json")
    ledger = read(OUT / "ledger.json")
    names = selection["statistics_names"]
    stems = d["stems"]
    scene = read(d["index"]["h600"]["scene_groups"]["path"])["scene_groups"]
    blocks = defaultdict(list)
    for i, s in enumerate(stems):
        blocks[scene[s]].append(i)
    groups = sorted(blocks)
    samples = scene_resamples([blocks[g] for g in groups], len(stems), 300)
    identity = np.ones(len(stems), int)
    largest = sorted(groups, key=lambda g: -len(blocks[g]))[:8]
    omissions = []
    for g in largest:
        weights = identity.copy()
        weights[blocks[g]] = 0
        omissions.append(weights)
    ordering = groups.copy()
    Random(14).shuffle(ordering)
    ordering.sort(key=lambda g: -len(blocks[g]))
    folds = [[] for _ in range(5)]
    for g in ordering:
        folds[min(range(5), key=lambda f: len(folds[f]))].extend(blocks[g])
    novel = set(read(d["index"]["h600"]["scene_slices"]["path"])["novel"])
    slices = {"novel": [s for s in stems if s in novel], "shared": [s for s in stems if s not in novel]}
    slices.update({f"fold{f}": [stems[i] for i in indices] for f, indices in enumerate(folds)})
    tables, result = {}, {}
    for name in names:
        bank = unpack(read(ledger[name]["prediction_path"]))
        bank = {s: bank[s] for s in stems}
        rank, counts, sizes = rank_diagnostics(d["truth"], bank, d["dims"])
        table = weighted_metrics(rank, counts, [identity, *samples, *omissions])
        assert max(abs(table[0, i] - ledger[name]["metrics"][k]) for i, k in enumerate(KEYS)) < 1e-12
        tables[name] = table
        result[name] = {"size_diagnostic_AP": sizes, "slices": {},
            "sorted_image_order_metrics": metrics(d["truth"], {s: bank[s] for s in sorted(stems)})}
        for label, ss in slices.items():
            result[name]["slices"][label] = {"images": len(ss), "scene_groups": len({scene[s] for s in ss}),
                "metrics": metrics({s: d["truth"][s] for s in ss}, {s: bank[s] for s in ss})}
        print("statistics", name, flush=True)
    pairs = {}
    for candidate, reference in selection["pairs"]:
        delta = 100 * (tables[candidate] - tables[reference])
        pairs[candidate + "--" + reference] = {
            "paired_scene_bootstrap": {k: {"point_delta_pp": delta[0, i],
                "ci95_pp": np.quantile(delta[1:301, i], [.025, .975]),
                "positive_fraction": float((delta[1:301, i] > 0).mean())} for i, k in enumerate(KEYS)},
            "largest_scene_omissions": {str(g): dict(zip(KEYS, delta[301 + j])) for j, g in enumerate(largest)},
            "per_class_delta_pp": {c: 100 * (ledger[candidate]["metrics"]["per_class"][c]["AP50-95"] - ledger[reference]["metrics"]["per_class"][c]["AP50-95"]) for c in CLASSES}}
    common_classes = sorted(set.intersection(*[{b.category for s in ss for b in d["truth"][s]}
                                              for ss in [slices["novel"], slices["shared"]]]))
    for name in names:
        for label in ["novel", "shared"]:
            pc = result[name]["slices"][label]["metrics"]["per_class"]
            result[name]["slices"][label]["common_class_macro"] = float(np.mean([pc[CLASSES[c]]["AP50-95"] for c in common_classes]))
    count_matrix = np.zeros((12, len(stems)), int)
    for j, s in enumerate(stems):
        for b in d["truth"][s]:
            count_matrix[b.category, j] += 1
    absent = {CLASSES[c]: sum(int((count_matrix @ w)[c] == 0) for w in samples) for c in range(12)}
    save(OUT / "statistics.json", {"selected": selection, "scene_groups": len(groups), "repeats": 300,
         "seed": 20261124, "fold_seed": 14, "fold_by_stem": {stems[i]: f for f, ids in enumerate(folds) for i in ids},
         "results": result, "pairs": pairs, "novel_shared_common_classes": [CLASSES[c] for c in common_classes],
         "bootstrap_absent_class_draws": absent,
         "limitations": "Post-selection conditional intervals, no search correction. Fixed-method slices are not OOF. RF Best H600-selected; historical H600 reused and shared with training scenes."})


def dedup():
    d = load()
    cases = {
        "RF_Best_n70": {"B": 1, "single": True, "rf_nms": .7},
        "RF_Final_n70": {"F": 1, "single": True, "rf_nms": .7},
        "RF_Best_Final_n70": {"B": 1, "F": 1, "rf_nms": .7},
        "hetero3_n70": {"B": 1, "D": 1, "R": 1, "rf_nms": .7},
        "V08_add_B4_n70": {"Y": 7, "R": 4, "D": 4, "B": 4, "rf_nms": .7},
        "V08_add_F4_n70": {"Y": 7, "R": 4, "D": 4, "F": 4, "rf_nms": .7},
        "fixed15_B4_n70": {"Y": 3, "R": 4, "D": 4, "B": 4, "rf_nms": .7},
        "V08_split_B2F2_n70": {"Y": 7, "R": 4, "D": 4, "B": 2, "F": 2, "rf_nms": .7,
                              "budget": "same RF weight4 but two checkpoints/inference passes"},
    }
    run_cases(d, "dedup", cases)
    from r9_cpu.util import arr, iou_matrix
    census = {}
    for name in ["B", "F"]:
        raw, cleaned, pairs, cross = 0, 0, 0, 0
        for rows in d["banks"][name].values():
            cc, xx, _ = arr(rows)
            mm = iou_matrix(xx, xx)
            upper = np.triu(np.ones(mm.shape, bool), 1)
            raw += len(rows)
            cleaned += len(nms(rows, .7))
            pairs += int(((mm > .75) & (cc[:, None] == cc[None, :]) & upper).sum())
            cross += int(((mm > .99) & (cc[:, None] != cc[None, :]) & upper).sum())
        census[name] = {"raw_rows": raw, "nms70_rows": cleaned, "same_class_pairs_gt75": pairs, "cross_class_pairs_gt99": cross}
    save(OUT / "rf_duplicate_census.json", census)


def mechanism():
    """Same source budget: capped assignment, and separate score/geometry roles."""
    from ensemble_boxes.ensemble_boxes_wbf import prefilter_boxes, find_matching_box_fast, get_weighted_box
    from r9_cpu.util import iou_matrix

    d = load()
    cfg = read(OUT / "mechanism_config.json")
    names, weights = components(d, cfg)
    weights = np.array(weights)
    modes = ["trace_control", "source_exclusive", "geometry_consensus", "geometry_agreement_gate", "score_unique"]
    banks = {n: {} for n in modes}
    census = defaultdict(int)

    def box(label, xy, score):
        x1, y1, x2, y2 = map(float, xy)
        return Box(int(label), ((x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1), min(float(score), 1.))

    start = time.monotonic()
    for s in d["stems"]:
        per = [d["banks"][name][s] for name in names]
        per = [nms(rows, cfg["rf_nms"]) if n in ["B", "F"] else rows for n, rows in zip(names, per)]
        boxes, scores, labels = ([[f(b) for b in rows] for rows in per] for f in (
            lambda b: [min(max(x, 0.), 1.) for x in b.xyxy], lambda b: b.confidence, lambda b: b.category))
        filtered = prefilter_boxes(boxes, scores, labels, weights, .001)
        temp = {n: [] for n in modes}
        for label, rows in filtered.items():
            for exclusive in [False, True]:
                clusters, weighted = [], np.empty((0, 8))
                for row in rows:
                    eligible = weighted.copy() if exclusive else weighted
                    if exclusive:
                        for j, cluster in enumerate(clusters):
                            if any(r[3] == row[3] for r in cluster):
                                eligible[j, 0] = -1
                    ix, _ = find_matching_box_fast(eligible, row, .75)
                    if ix < 0:
                        clusters.append([row.copy()])
                        weighted = np.vstack((weighted, row.copy()))
                    else:
                        clusters[ix].append(row)
                        weighted[ix] = get_weighted_box(clusters[ix])
                for j, cluster in enumerate(clusters):
                    r = np.array(cluster)
                    sc = float(weighted[j, 1] * min(len(weights), len(r)) / weights.sum())
                    g = weighted[j, 4:]
                    if exclusive:
                        temp["source_exclusive"].append(box(label, g, sc))
                        continue
                    census["clusters"] += 1
                    census["repeated_source_clusters"] += int(len(set(r[:, 3])) < len(r))
                    temp["trace_control"].append(box(label, g, sc))
                    # Model confidence is not assumed to be localization quality.
                    # Pairwise agreement discounts outliers without selecting a model.
                    mat = iou_matrix(r[:, 4:], r[:, 4:])
                    agreement = mat @ r[:, 1] / r[:, 1].sum()
                    robust = np.average(r[:, 4:], axis=0, weights=r[:, 1] * agreement ** 2)
                    temp["geometry_consensus"].append(box(label, robust, sc))
                    # Preserve a strong consensus box when all sources tightly agree;
                    # otherwise shrink toward the same non-learned robust mean.
                    best = int(np.argmax(agreement))
                    gate = r[best, 4:] if len(r) > 1 and mat[best].min() >= .9 else robust
                    temp["geometry_agreement_gate"].append(box(label, gate, sc))
                    unique = sum(r[r[:, 3] == source, 1].max() for source in set(r[:, 3])) / weights.sum()
                    temp["score_unique"].append(box(label, g, unique))
        for name in modes:
            # Match ensemble-boxes' final NumPy reverse argsort, including ties.
            order = np.argsort([b.confidence for b in temp[name]])[::-1]
            banks[name][s] = submit([temp[name][i] for i in order], 0)
    elapsed = time.monotonic() - start
    standard = fused(d, cfg)
    traced_score, standard_score = metrics(d["truth"], banks["trace_control"]), metrics(d["truth"], standard)
    assert max(abs(traced_score[k] - standard_score[k]) for k in KEYS) < 1e-12
    for name in modes:
        evaluate(d, name, {"base": cfg, "algorithm": name, "fit": False,
            "geometry_consensus": "confidence*weight*(weighted mean pairwise IoU)^2",
            "gate": "choose agreement medoid only if min pairwise IoU>=.9"}, banks[name], elapsed / len(modes))
    save(OUT / "mechanism_census.json", {"census": dict(census), "trace_official_metric_parity": True})


def ablate():
    d = load()
    cfg = {"Y": 3, "R": 4, "D": 4, "B": 4, "rf_nms": .7}
    cases = {
        "fixed15_B4_n50": {**cfg, "rf_nms": .5},
        "fixed15_B4_n90": {**cfg, "rf_nms": .9},
        "fixed15_F4_n70": {"Y": 3, "R": 4, "D": 4, "F": 4, "rf_nms": .7},
        "fixed15_B2F2_n70": {"Y": 3, "R": 4, "D": 4, "B": 2, "F": 2, "rf_nms": .7},
        "minus_RF": {**cfg, "B": 0},
        "minus_DEIM": {**cfg, "D": 0},
        "minus_RT": {**cfg, "R": 0},
        "YOLO3_BDR": {**cfg, "yolo_channels": ["b2long_1024", "r0_1024", "r1_1280"]},
        "no_RGBDT_BDR": {**cfg, "yolo_channels": [c for c in d["yolo"] if not c.startswith("a")]},
    }
    run_cases(d, "ablate", cases)


def finalcheck():
    d = load()
    cfg = {"Y": 3, "R": 4, "D": 4, "F": 4, "rf_nms": .7}
    run_cases(d, "finalcheck", {
        "Final_no_RGBDT": {**cfg, "yolo_channels": [c for c in d["yolo"] if not c.startswith("a")]},
        "Final_YOLO3": {**cfg, "yolo_channels": ["b2long_1024", "r0_1024", "r1_1280"]},
        "Final_minus_DEIM": {**cfg, "D": 0},
        "Final_minus_RT": {**cfg, "R": 0},
        "Final_hetero3": {**cfg, "Y": 0},
    })


def families():
    d = load()
    cases = {}
    # Leave checkpoint out without redistributing its weight. This is different
    # from the earlier fixed-total no_RGBDT structural contrast.
    for family in ["a", "b", "b2long", "r0", "r1"]:
        channels = [c for c in d["yolo"] if d["sources"][c]["family"] != family]
        remaining = sum(d["f1_weights"][d["yolo"].index(c)] for c in channels)
        cases["Final_minus_" + family] = {"Y": 3 * remaining / 11, "R": 4, "D": 4, "F": 4,
            "rf_nms": .7, "yolo_channels": channels, "budget": "remove checkpoint, preserve all remaining weights"}
    run_cases(d, "families", cases)


def diagnose():
    from bt1ab_candidate_eval import maximum_matched_count
    from r9_cpu.util import same_class_iou, arr, iou_matrix

    d = load()
    order_audit = {}
    for name in ["B", "F"]:
        source_order = {s: submit(rows, 0) for s, rows in d["banks"][name].items()}
        score = metrics(d["truth"], source_order)
        expected = d["sources"][name]["score"]
        assert max(abs(score[k] - expected[k]) for k in KEYS) < 1e-12
        order_audit[name] = {"source_order_metrics": score, "original_report_parity": True}
    save(OUT / "rf_order_audit.json", order_audit)
    selection = read(OUT / "selection.json")
    ledger = read(OUT / "ledger.json")
    banks = {name: unpack(read(ledger[name]["prediction_path"])) for name in selection["diagnostic_names"]}
    banks.update({name: {s: submit(d["banks"][name][s], 0) for s in d["stems"]} for name in ["B", "F", "D", "R"]})
    ts = [.5, .75, .9, .95]
    hits, results = {}, {}
    for name, bank in banks.items():
        allhits = []
        errors = defaultdict(int)
        for s in d["stems"]:
            gt, rows = d["truth"][s], sorted(bank[s], key=lambda b: -b.confidence)
            m = same_class_iou(gt, rows)
            hit = np.zeros((len(gt), 4), bool)
            for ti, threshold in enumerate(ts):
                used = set()
                for pi in range(len(rows)):
                    eligible = [gi for gi in range(len(gt)) if gi not in used and m[pi, gi] >= threshold]
                    if eligible:
                        gi = max(eligible, key=lambda gi: m[pi, gi])
                        used.add(gi)
                        hit[gi, ti] = True
            allhits.extend(hit)
            _, px, _ = arr(rows)
            _, gx, _ = arr(gt)
            any_iou = iou_matrix(px, gx)
            for j, b in enumerate(rows):
                if b.confidence < .1:
                    continue
                q = m[j].max() if len(gt) else 0
                if q >= .5:
                    errors["same_class_iou50"] += 1
                elif len(gt) and any_iou[j].max() >= .5:
                    errors["class_error_iou50"] += 1
                elif q >= .1:
                    errors["localization_iou10_to50"] += 1
                else:
                    errors["background_or_severe_localization"] += 1
        hits[name] = np.array(allhits)
        results[name] = {"greedy_one_to_one_hits": hits[name].sum(0), "errors_conf_ge_0.1": dict(errors)}
    complements = {}
    for a, b in [("B", "F"), ("B", "D"), ("B", "R"), ("B", "V08")]:
        x, y = hits[a], hits[b]
        complements[a + "--" + b] = {"first_unique": (x & ~y).sum(0), "second_unique": (y & ~x).sum(0),
            "common_miss": (~x & ~y).sum(0), "hit_phi": [float(np.corrcoef(x[:, i], y[:, i])[0, 1]) for i in range(4)]}
    # Maximum-cardinality matching is a GT-access upper bound, not a scored recipe.
    pools = {"B": ["B"], "BDFR": ["B", "D", "F", "R"], "all_raw": list(d["banks"])}
    oracle = {}
    for name, sources in pools.items():
        counts = np.zeros(4, int)
        for s in d["stems"]:
            rows = []
            for n in sources:
                for b in d["banks"][n][s]:
                    if b.confidence < .001:
                        continue
                    x1, y1, x2, y2 = [min(max(v, 0.), 1.) for v in b.xyxy]
                    if x2 > x1 and y2 > y1:
                        rows.append(Box(b.category, ((x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1), b.confidence))
            m = same_class_iou(d["truth"][s], rows)
            for ti, threshold in enumerate(ts):
                counts[ti] += maximum_matched_count([np.flatnonzero(m[:, gi] >= threshold).tolist() for gi in range(m.shape[1])])
        oracle[name] = {"one_to_one_maximum_hits": counts, "fraction": counts / 4028}
    save(OUT / "diagnostics.json", {"thresholds": ts, "GT": 4028, "banks": results, "complements": complements,
         "candidate_pool_oracle": oracle, "oracle_limitations": "GT-access coverage only; ignores false positives, top100 and score ranking. D/R use .70 NMS. Not deployable AP."})


def finalize():
    import shutil
    import zipfile

    ledger = read(OUT / "ledger.json")
    delivery = OUT / "delivery"
    delivery.mkdir(exist_ok=True)
    for source in ["r14_astra_research.py", "run_mmd_r14_astra_windows.ps1", "mmd_r14_astra_candidate.json",
                   "docs/MMD_R14_independent_research_astra.md", "docs/MMD_R14_astra_experiment_ledger.md"]:
        shutil.copy2(source, delivery / Path(source).name)
    configs = {name: value["config"] for name, value in ledger.items()}
    for value in ledger.values():
        assert sha(value["prediction_path"]) == value["prediction_sha256"]
    save(OUT / "reproducible_configs.json", {"protocol": "astra-r14-h600-research-only-v1",
        "image_order": "H600 manifest order, preserved through final output and competition scorer",
        "coordinate_contract": "existing postproc_eval.fuse xyxy clip [0,1]; original GT retained",
        "common": {"DEIM": "Native final100; NMS .70", "RT": "Train1400 final100; NMS .70",
            "YOLO": "12 raw F1 views; never pre-top100", "rf_cache": "native AMP raw300", "wbf_iou": .75,
            "conf_type": "avg", "allows_overflow": False, "skip_box_thr": .001, "submit": "postproc_eval.submit(rows,0)",
            "RF_NMS": "class-aware strict IoU > threshold; only when configured", "Y": "sum of YOLO weights, original F1 proportions normalized over selected channels"},
        "cases": configs})
    files = {p.relative_to(OUT).as_posix(): {"sha256": sha(p), "bytes": p.stat().st_size}
             for p in sorted(OUT.rglob("*")) if p.is_file() and p.name != "artifact_manifest.json"
             and "logs/finalize/" not in p.as_posix()}
    save(OUT / "artifact_manifest.json", {"files": files, "index_sha256": sha(INDEX),
         "final_source_sha256": sha("r14_astra_research.py"), "launcher_sha256": sha("run_mmd_r14_astra_windows.ps1"),
         "experiments": len(ledger), "all_prediction_hashes_verified": True,
         "phase_source_snapshots": "logs/<phase>/source.py", "finalized_platform": platform.platform()})
    # gzip candidate files are already compressed. Bundle for one verified pull.
    target = OUT.parent / (OUT.name + "-artifacts.zip")
    assert not target.exists(), target
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_STORED) as z:
        for path in sorted(OUT.rglob("*")):
            if path.is_file() and "logs/finalize/" not in path.as_posix():
                z.write(path, path.relative_to(OUT))
    save(OUT / "bundle.json", {"path": str(target), "sha256": sha(target), "bytes": target.stat().st_size})
    print("finalized", len(ledger), "experiments", flush=True)


def main():
    global OUT
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["baseline", "baseline-retry", "simple", "dedup", "ablate", "finalcheck", "families", "mechanism", "statistics", "diagnose", "finalize"])
    p.add_argument("--output", type=Path, default=OUT)
    a = p.parse_args()
    OUT = a.output
    OUT.mkdir(parents=True, exist_ok=True)
    phase = a.phase.split("-")[0]
    if phase != "baseline":
        assert read(OUT / "reproduction.json")["passed"]
    globals()[phase]()


if __name__ == "__main__":
    main()
