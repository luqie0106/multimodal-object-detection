"""CPU replay of R10 B0raw versus B3 with the B0 WBF clusters frozen.

Run on Tianxuan with the transferred R10 H600 candidates and the frozen
Train2000 holdout. This is an exploratory single-parent H600 result, not a
V35-V38 production-pool score. No detector or GPU is used and GT never takes
part in candidate selection or coordinate fusion (GT is only read by scoring).

--b0-only runs the cheap adapter gate: the traced B0 WBF must equal the real
postproc_eval.fuse() output on every image, the reconstructed tile visibility
must agree with the stored internal-touch flag, raw geometry counts must match
asset-audit.json, and A0 / B0raw / B2 mAP must match the completed replay.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np

from area_ap import evaluate as area_evaluate
from dfine_bootstrap import Prepared
import dfine_localization as loc
from e05_competition_eval import Box, iou, read_labels, score_competition, validation_images
from ensemble_boxes.ensemble_boxes_wbf import find_matching_box_fast, get_weighted_box
from fusion import (
    EDGE_NAMES,
    EdgeMember,
    FrozenCluster,
    clip_r10_original_box,
    fuse_frozen_cluster,
    r10_raw_row_visibility,
    r10_windows,
)
from postproc_eval import PRIMARY, fuse, submit


RAW_SHA = "399e1da09c1004da3d4e3db0287d86884ad3bf804b4536ceb18f121fa43e7c78"
AUDIT_REVERSED, AUDIT_OUT_OF_IMAGE = 9, 77852  # asset-audit.json
IOU_THR = 0.75
NMS_THR = 0.70
FINAL_LIMIT = 100
WBF_SKIP = float(PRIMARY)
BOOTSTRAP_SEED = 20261206
BOOTSTRAP_DRAWS = 600
PARITY_TOL_PP = 0.01
METRIC_INDEX = {"AP50": 0, "AP75": 5, "AP90": 8, "AP95": 9}
IOU_THRESHOLDS = (0.75, 0.90, 0.95)
HISTORICAL_NAME = {"A0": "A0", "B0raw": "A0+A1[B0raw]", "B2": "A0+A1[B2]"}  # keys of r10_fix.json systems


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def clamp_px(xyxy_norm, width, height):
    """Normalized xyxy -> pixel xyxy with the [0,1] clamp that WBF applies."""
    return tuple(min(max(float(v), 0.0), 1.0) * s for v, s in zip(xyxy_norm, (width, height, width, height)))


def box_from_px(category, confidence, xyxy, width, height):
    x1, y1, x2, y2 = xyxy
    return Box(category, ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
                          (x2 - x1) / width, (y2 - y1) / height), confidence)


def tile_view(raw_rows, width, height, stem, drop_internal=False):
    """R10 raw -> original-pixel clip -> NMS70 -> top300 -> NMS70, keeping raw-row identity.

    Reproduces r10_fix.rows_to_boxes/variant("B0"). drop_internal=True is the
    historical B2 control (drop rows whose stored internal-touch flag is set).
    Visibility is decoded from the pre-clip tile coordinates of the raw row.
    """
    counts = {"raw_rows": len(raw_rows), "pre_clip_out_of_image": 0, "reversed_or_zero_area": 0,
              "collapsed_after_b0_clip": 0, "cutoff_dropped": 0, "visibility_flag_mismatch": 0,
              "visibility_rounding_resolved": 0, "b0_clipped_sides": {k: 0 for k in EDGE_NAMES}}
    boxes, row_by_box_id = [], {}
    for row_index, row in enumerate(raw_rows):
        if drop_internal and row[11]:
            continue
        x1, y1, x2, y2 = row[7:11]
        counts["pre_clip_out_of_image"] += int(x1 < 0 or y1 < 0 or x2 > width or y2 > height)
        if x2 <= x1 or y2 <= y1:  # historical B0 dropped these (clipping cannot repair them)
            counts["reversed_or_zero_area"] += 1
            continue
        clipped = clip_r10_original_box(row[7:11], (width, height))
        for side in clipped.clipped_sides:
            counts["b0_clipped_sides"][side] += 1
        if clipped.xyxy is None:
            counts["collapsed_after_b0_clip"] += 1
            continue
        if float(row[2]) <= loc.CUT:
            counts["cutoff_dropped"] += 1
            continue
        box = box_from_px(int(row[1]), float(row[2]), clipped.xyxy, width, height)
        boxes.append(box)
        row_by_box_id[id(box)] = (row_index, row, clipped.xyxy)

    first_nms = loc.nms(boxes, NMS_THR)
    top300 = sorted(first_nms, key=lambda b: -b.confidence)[:300]
    view = loc.nms([b for b in top300 if b.confidence > loc.CUT], NMS_THR)
    members = []
    for view_index, box in enumerate(view):
        if id(box) not in row_by_box_id:
            raise ValueError(f"NMS lost R10 raw-row identity: {stem}/{view_index}")
        row_index, row, clipped_xyxy = row_by_box_id[id(box)]
        visible = r10_raw_row_visibility(row, (width, height), tile=768, overlap=0.2, margin=2.0)
        if row[11] and all(visible):
            # The collector flagged x<2 / x>766 on unrounded values, then stored 2-decimal coordinates, so a
            # value of exactly 2.00 / 766.00 can be a rounded 1.996 / 766.004. Trust the stored flag only to
            # include that rounded boundary; rows with flag 0 keep the strict rule.
            visible = r10_raw_row_visibility(row, (width, height), tile=768, overlap=0.2, margin=2.000001)
            counts["visibility_rounding_resolved"] += 1
        counts["visibility_flag_mismatch"] += int((not all(visible)) != bool(row[11]))
        members.append(EdgeMember(
            source_id=f"A1:{stem}:row{row_index}:tile{int(row[0])}", category=box.category,
            score=float(box.confidence), source_weight=1.0, xyxy=tuple(clipped_xyxy),
            visible=visible, whole_image_anchor=False))
    counts.update({"first_nms_rows": len(first_nms), "top300_rows": len(top300),
                   "after_nms_top300_nms": len(view)})
    return view, members, counts


def full_image_view(rows, width, height, stem):
    view = loc.nms([b for b in rows if b.confidence > loc.CUT], NMS_THR)
    members = [EdgeMember(source_id=f"A0:{stem}:{i}", category=box.category, score=float(box.confidence),
                          source_weight=1.0, xyxy=clamp_px(box.xyxy, width, height),
                          visible=(True, True, True, True), whole_image_anchor=True)
               for i, box in enumerate(view)]
    return view, members


def trace_b0_wbf(members_by_source, box_views, image_wh):
    """Re-run the WBF association of postproc_eval.fuse() while keeping cluster members."""
    width, height = image_wh
    weights = np.ones(len(members_by_source), dtype=np.float64)
    filtered, provenance = {}, {}
    for model_index, members in enumerate(members_by_source):
        if len(members) != len(box_views[model_index]):
            raise ValueError("box/member count mismatch before WBF")
        for member, box in zip(members, box_views[model_index]):
            if member.score < WBF_SKIP:
                continue
            xyxy = [min(max(float(v), 0.0), 1.0) for v in box.xyxy]
            if (xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1]) == 0.0:  # prefilter_boxes skips these
                continue
            label = int(box.category)
            filtered.setdefault(label, []).append(
                [label, float(box.confidence) * weights[model_index], weights[model_index], model_index, *xyxy])
            provenance.setdefault(label, []).append(member)

    fused_rows, clusters = [], []
    for label, rows in filtered.items():
        array = np.asarray(rows)
        order = array[:, 1].argsort()[::-1]
        array = array[order]
        ordered = [provenance[label][int(i)] for i in order]
        new_boxes, new_members, weighted = [], [], np.empty((0, 8))
        for row, member in zip(array, ordered):
            index, _ = find_matching_box_fast(weighted, row, IOU_THR)
            if index != -1:
                new_boxes[index].append(row)
                new_members[index].append(member)
                weighted[index] = get_weighted_box(new_boxes[index], "avg")
            else:
                new_boxes.append([row.copy()])
                new_members.append([member])
                weighted = np.vstack((weighted, row.copy()))
        for index, cluster_members in enumerate(new_members):
            weighted[index, 1] *= min(len(weights), len(cluster_members)) / weights.sum()
            row = weighted[index]
            x1, y1, x2, y2 = (float(v) for v in row[4:8])
            score = min(float(row[1]), 1.0)
            fused_box = Box(int(row[0]), ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1), score)
            clusters.append(FrozenCluster(int(label), score, clamp_px(fused_box.xyxy, width, height),
                                          tuple(cluster_members)))
            fused_rows.append((float(row[1]), fused_box))

    order = np.asarray([score for score, _ in fused_rows]).argsort()[::-1]
    return [clusters[int(i)] for i in order], [fused_rows[int(i)][1] for i in order]


def assert_trace_parity(actual, traced_boxes):
    if len(actual) != len(traced_boxes):
        raise ValueError(f"WBF trace cluster count mismatch: traced={len(traced_boxes)} actual={len(actual)}")
    for index, (traced, real) in enumerate(zip(traced_boxes, actual)):
        if traced.category != real.category or abs(traced.confidence - real.confidence) > 1e-7:
            raise ValueError(f"WBF trace category/confidence mismatch at output {index}")
        if max(abs(a - b) for a, b in zip(traced.xyxy, real.xyxy)) > 1e-7:
            raise ValueError(f"WBF trace coordinate mismatch at output {index}")


def geometry_target_groups(truth, sizes):
    """Fixed descriptive GT cohorts from the R10 window geometry, size and aspect ratio."""
    names = ("all", "crosses_internal_window_edge", "does_not_cross_internal_window_edge",
             "small_area_lt_32px2", "medium_area_32_to_96px2", "large_area_gt_96px2",
             "tall_ar_lt_0_8", "balanced_ar_0_8_to_1_25", "wide_ar_gt_1_25")
    groups = {name: set() for name in names}
    for stem, boxes in truth.items():
        width, height = sizes[stem]
        windows = r10_windows(width, height, tile=768, overlap=0.2)
        x_edges = {x for x, _ in windows if x > 0} | {x + 768 for x, _ in windows if x + 768 < width}
        y_edges = {y for _, y in windows if y > 0} | {y + 768 for _, y in windows if y + 768 < height}
        for index, box in enumerate(boxes):
            target = (stem, index)
            x1, y1, x2, y2 = box.xyxy
            x1, x2, y1, y2 = x1 * width, x2 * width, y1 * height, y2 * height
            crosses = any(x1 < e < x2 for e in x_edges) or any(y1 < e < y2 for e in y_edges)
            area, aspect = (x2 - x1) * (y2 - y1), (x2 - x1) / max(y2 - y1, 1e-12)
            for name in ("all",
                         "crosses_internal_window_edge" if crosses else "does_not_cross_internal_window_edge",
                         "small_area_lt_32px2" if area < 32 ** 2 else
                         "medium_area_32_to_96px2" if area <= 96 ** 2 else "large_area_gt_96px2",
                         "tall_ar_lt_0_8" if aspect < 0.8 else
                         "wide_ar_gt_1_25" if aspect > 1.25 else "balanced_ar_0_8_to_1_25"):
                groups[name].add(target)
    return groups


def greedy_matches(predictions, truth, threshold):
    """Per-image/class greedy one-to-one match by score over ALL GT (diagnostic)."""
    matched = set()
    for stem, pred_rows in predictions.items():
        gt_rows = truth[stem]
        for category in {b.category for b in gt_rows}:
            gts = [(i, gt.xyxy) for i, gt in enumerate(gt_rows) if gt.category == category]
            used = set()
            for pred in sorted((p for p in pred_rows if p.category == category), key=lambda p: -p.confidence):
                overlaps = [(iou(pred.xyxy, g), gi) for gi, g in gts if gi not in used]
                if overlaps:
                    overlap, gi = max(overlaps)
                    if overlap >= threshold:
                        used.add(gi)
                        matched.add((stem, gi))
    return matched


def best_ious(predictions, truth):
    out = {}
    for stem, gt_rows in truth.items():
        for index, gt in enumerate(gt_rows):
            out[(stem, index)] = max((iou(p.xyxy, gt.xyxy) for p in predictions[stem]
                                      if p.category == gt.category), default=0.0)
    return out


def cohort_summary(system_stats, targets):
    best, matches = system_stats
    values = [best[t] for t in targets]
    return {"ground_truth": len(targets),
            "mean_best_iou": float(np.mean(values)) if values else None,
            "median_best_iou": float(np.median(values)) if values else None,
            "one_to_one_recall": {f"{t:.2f}": (len(matches[t] & targets) / len(targets) if targets else None)
                                  for t in IOU_THRESHOLDS},
            "matched_gt": {f"{t:.2f}": len(matches[t] & targets) for t in IOU_THRESHOLDS}}


def write_bank(path: Path, predictions) -> str:
    """Persist per-box predictions in the save_bank layout read by the R44 rescoring tools."""
    raw = {stem: [[b.category, *b.xywh, b.confidence] for b in boxes] for stem, boxes in predictions.items()}
    path.write_bytes(gzip.compress(json.dumps(raw, allow_nan=False).encode(), mtime=0))
    return digest(path)


def point_scores(prep, ones):
    m = prep.evaluate(ones)
    return {"mAP50-95": float(m.mean() * 100), **{k: float(m[i] * 100) for k, i in METRIC_INDEX.items()}}


def summarize(values):
    if not len(values):
        return {"n": 0}
    a = np.asarray(values, float)
    return {"n": int(a.size), "mean": float(a.mean()), "median": float(np.median(a)),
            "p95": float(np.percentile(a, 95)), "max": float(a.max())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--historical", type=Path, required=True, help="completed replay r10_fix.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--b0-only", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite output: {args.output}")

    started = monotonic()
    inputs = args.inputs.resolve(strict=True)
    historical = json.loads(args.historical.read_text(encoding="utf-8"))["systems"]
    raw_path = inputs / "route2-r10-a1-tile768.raw.json.gz"
    raw_sha = digest(raw_path)
    if raw_sha != RAW_SHA:
        raise ValueError(f"R10 raw cache SHA mismatch: {raw_sha}")
    with gzip.open(raw_path, "rt", encoding="utf-8") as stream:
        raw = json.load(stream)
    images = validation_images(args.manifest, args.dataset)
    stems = [image.stem for image in images]
    if set(stems) != set(raw["images"]):
        raise ValueError("manifest and raw cache image stems differ")
    truth = {stem: read_labels(args.dataset / "labels" / f"{stem}.txt")[0] for stem in stems}
    sizes = {stem: tuple(raw["images"][stem]["size"]) for stem in stems}
    a0_cache = loc.read_cache(inputs / "route2-r10-a0-whole768.json.gz")
    fallback = {stem for stem in stems if raw["images"][stem].get("fallback")}

    zero_sides = {k: 0 for k in EDGE_NAMES}
    audit = {"raw_rows": 0, "pre_clip_out_of_image": 0, "reversed_or_zero_area": 0,
             "collapsed_after_b0_clip": 0, "cutoff_dropped": 0, "visibility_flag_mismatch": 0,
             "visibility_rounding_resolved": 0, "first_nms_rows": 0, "top300_rows": 0, "after_nms_top300_nms": 0,
             "b0_clipped_sides": dict(zero_sides), "tiled_images": 0, "fallback_images": len(fallback),
             "wbf_clusters": 0, "wbf_trace_parity_images": 0}
    b3_audit = {"clusters_with_recomputed_edge": 0, "recomputed_edges": dict(zero_sides),
                "anchor_fallback_edges": dict(zero_sides), "dropped_clusters": 0,
                "dropped_by_missing_edge": dict(zero_sides), "dropped_in_b0_final_top100": 0,
                "images_with_dropped_cluster": 0}
    preds = {"A0": loc.clean_all(a0_cache)}
    for name in ("B0raw", "B2", "B3", "B3dropOnly"):
        preds[name] = {}
    edge_shift_px = {k: [] for k in EDGE_NAMES}
    box_iou_b0_b3, dropped_conf = [], []

    for image_index, stem in enumerate(stems, 1):
        width, height = sizes[stem]
        a0_view, a0_members = full_image_view(a0_cache[stem], width, height, stem)
        if stem in fallback:  # A0 alone, identical in every arm
            baseline = submit(fuse([a0_view], IOU_THR, None), 0)
            for name in ("B0raw", "B2", "B3", "B3dropOnly"):
                preds[name][stem] = baseline
            continue

        audit["tiled_images"] += 1
        view, members, counts = tile_view(raw["images"][stem]["rows"], width, height, stem)
        for key, value in counts.items():
            if key == "b0_clipped_sides":
                for side, n in value.items():
                    audit[key][side] += n
            else:
                audit[key] += value

        actual = fuse([a0_view, view], IOU_THR, None)
        preds["B0raw"][stem] = submit(actual, 0)
        clusters, traced = trace_b0_wbf([a0_members, members], [a0_view, view], (width, height))
        assert_trace_parity(actual, traced)
        audit["wbf_trace_parity_images"] += 1
        audit["wbf_clusters"] += len(clusters)

        b2_view, _, _ = tile_view(raw["images"][stem]["rows"], width, height, stem, drop_internal=True)
        preds["B2"][stem] = submit(fuse([a0_view, b2_view], IOU_THR, None), 0)

        b3_rows, drop_rows = [], []
        b0_final_ids = {id(b) for b in submit(traced, 0)}
        for cluster, b0_box in zip(clusters, traced):
            result = fuse_frozen_cluster(cluster, (width, height))
            if result.xyxy is None:
                b3_audit["dropped_clusters"] += 1
                b3_audit["dropped_in_b0_final_top100"] += int(id(b0_box) in b0_final_ids)
                dropped_conf.append(cluster.confidence)
                for side in result.drop_reason.split(":", 1)[1].split(","):
                    b3_audit["dropped_by_missing_edge"][side] += 1
                continue
            drop_rows.append(b0_box)
            if not result.recomputed_edges:
                b3_rows.append(b0_box)
                continue
            b3_audit["clusters_with_recomputed_edge"] += 1
            for side in result.recomputed_edges:
                b3_audit["recomputed_edges"][side] += 1
                edge = EDGE_NAMES.index(side)
                edge_shift_px[side].append(abs(result.xyxy[edge] - cluster.baseline_xyxy[edge]))
            for side in result.anchor_fallback_edges:
                b3_audit["anchor_fallback_edges"][side] += 1
            new_box = box_from_px(result.category, result.confidence, result.xyxy, width, height)
            box_iou_b0_b3.append(iou(b0_box.xyxy, new_box.xyxy))
            b3_rows.append(new_box)
        b3_audit["images_with_dropped_cluster"] += int(len(drop_rows) != len(clusters))
        preds["B3"][stem] = submit(b3_rows, 0)
        preds["B3dropOnly"][stem] = submit(drop_rows, 0)
        if image_index % 100 == 0:
            print(f"B3 {image_index}/{len(stems)}", flush=True)

    if audit["reversed_or_zero_area"] != AUDIT_REVERSED or audit["pre_clip_out_of_image"] != AUDIT_OUT_OF_IMAGE:
        raise ValueError(f"raw geometry counts differ from asset audit: reversed/zero="
                         f"{audit['reversed_or_zero_area']} out_of_image={audit['pre_clip_out_of_image']}")
    if audit["visibility_flag_mismatch"]:
        raise ValueError(f"reconstructed tile visibility disagrees with the stored internal-touch flag on "
                         f"{audit['visibility_flag_mismatch']} NMS survivors")

    # B3dropOnly is only an attribution control; it is meaningful only when clusters were dropped.
    if not b3_audit["dropped_clusters"]:
        del preds["B3dropOnly"]
    if args.b0_only:
        for name in ("B3", "B3dropOnly"):
            preds.pop(name, None)

    ones = np.ones(len(stems), np.int64)
    preps = {name: Prepared(p, truth, stems) for name, p in preds.items()}
    scores = {name: point_scores(prep, ones) for name, prep in preps.items()}
    parity = {}
    for name, hist_name in HISTORICAL_NAME.items():
        delta = scores[name]["mAP50-95"] - historical[hist_name]["mAP50-95"]  # both already in percent
        parity[name] = {"mAP50-95": scores[name]["mAP50-95"],
                        "completed_replay_mAP50-95": historical[hist_name]["mAP50-95"], "delta_pp": delta}
        if abs(delta) > PARITY_TOL_PP:
            raise ValueError(f"{name} replay differs from completed replay {hist_name} by {delta:+.6f} pp")

    common = {"experiment_id": "spatial-edge-20261207-r10-b3",
              "scope": "single D-FINE-L RGB A0 plus R10 raw A1; historical H600 only; no V35-V38 outer pool",
              "raw_sha256": raw_sha, "gt_used_for_fusion": False, "geometry_audit": audit,
              "b3_audit": b3_audit, "parity_vs_completed_replay": parity, "parity_tolerance_pp": PARITY_TOL_PP,
              "runner_sha256": digest(Path(__file__).resolve())}
    args.output.mkdir(parents=True, exist_ok=False)
    bank_sha = {}
    if not args.b0_only:
        for name in ("B0raw", "B3", "B3dropOnly"):
            if name in preds:
                bank_sha[name] = write_bank(args.output / f"{name}-candidates.json.gz", preds[name])
    common["candidate_banks_sha256"] = bank_sha
    if args.b0_only:
        common["seconds"] = monotonic() - started
        (args.output / "b0_adapter_check.json").write_text(json.dumps(common, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": "b0-adapter-ok", "parity": parity, "wbf_clusters": audit["wbf_clusters"],
                          "reversed_or_zero_area": audit["reversed_or_zero_area"],
                          "pre_clip_out_of_image": audit["pre_clip_out_of_image"],
                          "b3_dropped_clusters": b3_audit["dropped_clusters"]}), flush=True)
        return

    scene_groups = json.loads(args.scene.read_text(encoding="utf-8"))["scene_groups"]
    scene_ids = sorted({scene_groups[s] for s in stems})
    sid = np.array([scene_ids.index(scene_groups[s]) for s in stems])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.multinomial(len(scene_ids), np.full(len(scene_ids), 1 / len(scene_ids)),
                            size=BOOTSTRAP_DRAWS)[:, sid]
    draw_values = {name: np.zeros((BOOTSTRAP_DRAWS, 10)) for name in preps}
    for d, draw in enumerate(draws):
        for name, prep in preps.items():
            draw_values[name][d] = prep.evaluate(draw)

    def dist(name, key):
        return draw_values[name].mean(1) if key == "mAP50-95" else draw_values[name][:, METRIC_INDEX[key]]

    pair_list = [("B3", "B0raw"), ("B3", "A0"), ("B3", "B2")]
    if "B3dropOnly" in preps:
        pair_list += [("B3dropOnly", "B0raw"), ("B3", "B3dropOnly")]
    pairs = {}
    for x, y in pair_list:
        pairs[f"{x}-{y}"] = {}
        for key in ("mAP50-95", *METRIC_INDEX):
            lo, hi = np.percentile(100 * (dist(x, key) - dist(y, key)), [2.5, 97.5])
            pairs[f"{x}-{y}"][key] = {"point_pp": scores[x][key] - scores[y][key],
                                      "ci95_pp": [float(lo), float(hi)]}

    competition = {name: score_competition(truth, p) for name, p in preds.items()}
    class_ap = {name: {c: v["AP50-95"] * 100 for c, v in comp["per_class"].items()}
                for name, comp in competition.items()}
    size_ap = {}
    for name, p in preds.items():
        size_ap[name] = {}
        for area in ("all", "small", "medium", "large"):
            v = area_evaluate(p, truth, sizes, area)
            size_ap[name][area] = {"mAP50-95": 100 * v["mAP50-95"], "AP75": 100 * v["by_iou"]["0.75"],
                                   "AP90": 100 * v["by_iou"]["0.90"], "ground_truth": v["n_gt"]}

    stats = {name: (best_ious(p, truth), {t: greedy_matches(p, truth, t) for t in IOU_THRESHOLDS})
             for name, p in preds.items()}
    groups = {}
    for group, targets in geometry_target_groups(truth, sizes).items():
        groups[group] = {name: cohort_summary(stats[name], targets) for name in preds}
    hits = {f"{t:.2f}": {name: {"hits": len(stats[name][1][t]),
                                "gained_vs_B0raw": len(stats[name][1][t] - stats["B0raw"][1][t]),
                                "lost_vs_B0raw": len(stats["B0raw"][1][t] - stats[name][1][t])}
                         for name in preds} for t in IOU_THRESHOLDS}

    result = {
        **common,
        "checkpoint_sha256": json.loads((inputs / "route2-r10-a1-tile768.json").read_text())["checkpoint_sha256"],
        "holdout_sha256": json.loads((inputs / "route2-r10-a1-tile768.json").read_text())["holdout_sha256"],
        "protocol": {
            "raw_to_B0": "original-pixel clipping with side counts; reversed/zero-area rows dropped and counted; NMS 0.70; top300; same-view NMS 0.70",
            "inner_wbf": "A0+A1 weights 1+1, IoU 0.75, skip PRIMARY, avg, no overflow; fallback images use A0 once",
            "B3": "B0 WBF clusters, class and confidence frozen; edges recomputed only where a member is invisible, from visible members by score weight, whole-image anchor when no tile sees the edge; no anchor -> cluster dropped",
            "B3dropOnly": "same dropped clusters as B3, every other cluster keeps exact B0 coordinates (attribution control)",
            "B2": "historical control recomputed here: rows with stored internal-touch flag dropped, then A0+A1 WBF",
            "visibility": "pre-clip tile pixels, distance <2 px to an interior tile edge; real image borders stay visible",
            "geometry_cohorts": "one-to-one greedy matching is run once over all GT per system and intersected with each cohort; best IoU is per-GT max same-class IoU among final top100",
            "bootstrap": {"method": "scene multinomial paired bootstrap", "scene_count": len(scene_ids),
                          "draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED}},
        "scores_percent": scores,
        "paired_scene_bootstrap": pairs,
        "per_class_AP50-95_percent": class_ap,
        "standard_area_AP_percent": size_ap,
        "top100_geometry_cohorts": groups,
        "final_top100_greedy_matches_vs_B0raw": hits,
        "final_candidates": {"total_boxes": {n: sum(map(len, p.values())) for n, p in preds.items()},
                             "top100_saturated_images": {n: sum(len(v) == FINAL_LIMIT for v in p.values())
                                                         for n, p in preds.items()}},
        "dropped_cluster_confidence": summarize(dropped_conf),
        "coordinate_change": {"edge_shift_px": {k: summarize(v) for k, v in edge_shift_px.items()},
                              "iou_b0_vs_b3_changed_clusters": summarize(box_iou_b0_b3)},
        "seconds": monotonic() - started,
    }
    tmp = args.output / "b3_results.json.tmp"
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(args.output / "b3_results.json")
    print(json.dumps({"status": "complete", "scores": {k: v["mAP50-95"] for k, v in scores.items()},
                      "pairs_mAP": {k: v["mAP50-95"] for k, v in pairs.items()},
                      "dropped_clusters": b3_audit["dropped_clusters"], "seconds": result["seconds"]}), flush=True)


if __name__ == "__main__":
    main()
