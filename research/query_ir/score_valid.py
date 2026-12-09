"""Score frozen Train1400 scene-fold candidates on CPU using the contest AP protocol.

Only labels embedded in the fixed Train1400 plan are read. No images, H600 or
Test1000 assets are opened. Candidate banks are the existing query-ir export
format (mode/candidates.json.gz) with at most 300 raw rows per image.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def canonical_plan_sha(plan: dict) -> str:
    value = dict(plan)
    expected = value.pop("plan_sha256", None)
    normalized = json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
    actual = hashlib.sha256(json.dumps(normalized, sort_keys=True, separators=(",", ":"),
                                       ensure_ascii=False).encode()).hexdigest()
    if expected != actual:
        raise ValueError(f"P1 plan SHA mismatch: expected={expected} actual={actual}")
    return actual


def candidate_path(path: Path) -> Path:
    path = path.resolve(strict=True)
    return path / "candidates.json.gz" if path.is_dir() else path


def candidate_report(path: Path) -> dict:
    report_path = path.parent / "report.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"candidate export receipt missing: {report_path}")
    report = json.loads(report_path.read_text())
    if report.get("candidate_sha256") != sha(path):
        raise ValueError(f"candidate SHA differs from export receipt: {path}")
    if report.get("images") != len(report.get("image_stems", [])):
        # Current query-ir exporter records the count but not necessarily the names.
        # Exact bank coverage below is authoritative when image_stems is absent.
        if "image_stems" in report:
            raise ValueError(f"export image count differs from image_stems: {report_path}")
    return report


def main(a) -> dict:
    root = a.root.resolve(strict=True)
    os.chdir(root)
    sys.path[:0] = [str(root), str(root / "runs/ops/spatial-edge-20261207/inputs/source")]
    sys.dont_write_bytecode = True

    import numpy as np
    import r15_score as P
    import r38_r39_evaluate as E
    from dfine_bootstrap import Prepared
    from postproc_eval import submit
    from r9_cpu.d2_rt_duplicates_lib import nms
    from e05_competition_eval import Box

    t0 = time.monotonic()
    plan_path = a.plan.resolve(strict=True)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    plan_sha = canonical_plan_sha(plan)
    if len(plan.get("records", [])) != 1400 or plan.get("inputs", {}).get("train_images") != 1400:
        raise ValueError("Expected the frozen 1400-image Train1400 plan")
    records = plan["records"]
    if any(int(r["index"]) != i for i, r in enumerate(records)):
        raise ValueError("P1 records do not preserve their frozen image index")
    groups = {r["stem"]: r["group"] for r in records}
    if len(groups) != 1400:
        raise ValueError("Train1400 plan has duplicate image stems")
    group_fold = {}
    for r in records:
        group, fold = r["group"], int(r["valid_fold"])
        previous = group_fold.setdefault(group, fold)
        if previous != fold:
            raise ValueError(f"Reviewed scene/duplicate group crosses folds: {group}")

    fold_rows = {int(f["fold"]): f for f in plan["folds"]}
    if 0 not in fold_rows:
        raise ValueError("Frozen P1 plan does not contain fold 0")
    valid_ids = [int(i) for i in fold_rows[0]["valid_image_indices"]]
    if len(valid_ids) != 280 or len(set(valid_ids)) != 280 or any(i < 0 or i >= len(records) for i in valid_ids):
        raise ValueError("Fold 0 must have 280 unique in-range validation images")
    valid_stems = [records[i]["stem"] for i in valid_ids]
    if any(records[i].get("valid_fold") != 0 for i in valid_ids):
        raise ValueError("Fold 0 indices disagree with per-record valid_fold")
    valid_groups = {groups[s] for s in valid_stems}
    if valid_groups != set(fold_rows[0]["valid_scenes"]):
        raise ValueError("Fold 0 reviewed scene groups differ from its frozen manifest")
    # Ensure no reviewed group is split between fit and held-out images.
    valid_id_set = set(valid_ids)
    if any((i in valid_id_set) != (r.get("valid_fold") == 0) for i, r in enumerate(records)):
        raise ValueError("A scene group or image crosses fold 0")

    if a.smoke:
        import gzip
        with gzip.open(candidate_path(a.exports.resolve(strict=True) / "real"), "rt") as f:
            present = set(json.load(f))
        chosen = [(i, records[i]["stem"]) for i in valid_ids if records[i]["stem"] in present]
        if not chosen:
            raise ValueError("Smoke export contains no fold-0 validation images")
        selected_ids = [i for i, _ in chosen]
        stems = [s for _, s in chosen]
    else:
        selected_ids, stems = valid_ids, valid_stems
    selected_records = [records[i] for i in selected_ids]
    truth = {}
    for r in selected_records:
        w, h = float(r["width"]), float(r["height"])
        boxes = []
        for b in r["boxes"]:
            x1, y1, x2, y2 = map(float, b["xyxy"])
            x1, x2 = max(0., min(w, x1)), max(0., min(w, x2))
            y1, y2 = max(0., min(h, y1)), max(0., min(h, y2))
            if x2 <= x1 or y2 <= y1:
                continue
            boxes.append(Box(int(b["class_id"]), ((x1+x2)/(2*w), (y1+y2)/(2*h),
                                                     (x2-x1)/w, (y2-y1)/h)))
        truth[r["stem"]] = boxes
    if set(truth) != set(stems):
        raise RuntimeError("Truth labels do not exactly cover selected fold stems")

    expected_modes = ("real", "off", "zero_keepmask", "shuffle_keepmask")
    exports = a.exports.resolve(strict=True)
    raw_banks, hashes, reports = {}, {}, {}
    for mode in expected_modes:
        path = candidate_path(exports / mode)
        report = candidate_report(path)
        raw = P.read_candidate_rows(path, stems)
        if set(raw) != set(stems):
            raise ValueError(f"{mode} candidate bank does not exactly cover selected fold stems")
        if report.get("split") != "train-valid":
            raise ValueError(f"{mode} export is not the frozen train-valid split")
        if report.get("mode") not in (None, mode):
            raise ValueError(f"export mode mismatch for {mode}: {report.get('mode')}")
        raw_banks[f"{a.arm}_{mode}"] = raw
        hashes[f"{a.arm}_{mode}"] = sha(path)
        reports[f"{a.arm}_{mode}"] = {"report_sha256": sha(path.parent / "report.json"),
                                       "checkpoint_sha256": report.get("checkpoint_sha256"),
                                       "mother_sha256": report.get("mother_sha256"),
                                       "images": report.get("images"), "mode": report.get("mode")}

    for item in a.ref:
        if "=" not in item:
            raise ValueError(f"reference must be name=path: {item}")
        name, value = item.split("=", 1)
        if not name or name in raw_banks:
            raise ValueError(f"duplicate/empty reference name: {name}")
        path = candidate_path(Path(value))
        report = candidate_report(path)
        raw = P.read_candidate_rows(path, stems)
        if report.get("split") != "train-valid":
            raise ValueError(f"reference {name} is not a train-valid fold export")
        raw_banks[name] = raw
        hashes[name] = sha(path)
        reports[name] = {"report_sha256": sha(path.parent / "report.json"),
                         "checkpoint_sha256": report.get("checkpoint_sha256"),
                         "mother_sha256": report.get("mother_sha256"),
                         "images": report.get("images"), "mode": report.get("mode")}

    systems = {}
    for name, bank in raw_banks.items():
        systems[f"{name}/nms70"] = {s: submit(nms(bank[s], .7), 0) for s in stems}
    scenes = sorted(valid_groups if not a.smoke else {groups[s] for s in stems})
    scene_index = {s: i for i, s in enumerate(scenes)}
    sid = np.asarray([scene_index[groups[s]] for s in stems], dtype=np.int64)
    rng = np.random.default_rng(20261207)
    draws = rng.multinomial(len(scenes), np.full(len(scenes), 1. / len(scenes)), size=600)[:, sid]
    ones = np.ones(len(stems), dtype=np.int64)

    prepared, point, bootstrap = {}, {}, {}
    metric_names = ("mAP50-95", "AP50", "AP75", "AP90", "AP95")
    metric_indices = {"AP50": 0, "AP75": 5, "AP90": 8, "AP95": 9}
    for name, preds in systems.items():
        prep = Prepared(preds, truth, stems)
        value = prep.evaluate(ones)
        # Cross-check the prepared fast AP against the exact contest scorer.
        exact = E.metrics(truth, preds)
        exact_values = {"mAP50-95": exact["mAP50-95"], "AP50": exact["AP50"],
                        "AP75": exact["AP75"], "AP90": exact["AP90"], "AP95": exact["AP95"]}
        fast = {"mAP50-95": float(value.mean()), **{k: float(value[i]) for k, i in metric_indices.items()}}
        err = max(abs(fast[k] - exact_values[k]) for k in metric_names)
        if err > 1e-9:
            raise RuntimeError(f"Prepared differs from contest scoring for {name}: max_abs={err}")
        point[name] = fast
        bootstrap[name] = np.asarray([prep.evaluate(d) for d in draws], dtype=np.float64)
        prepared[name] = prep

    pairs = []
    real = f"{a.arm}_real/nms70"
    for ref in a.ref:
        ref_name = ref.split("=", 1)[0]
        pairs.append((real, f"{ref_name}/nms70"))
    for mode in ("off", "zero_keepmask", "shuffle_keepmask"):
        pairs.append((real, f"{a.arm}_{mode}/nms70"))

    pair_results = {}
    for left, right in pairs:
        if left not in point or right not in point:
            raise RuntimeError(f"Missing comparison bank: {left} vs {right}")
        deltas = bootstrap[left] - bootstrap[right]
        row = {}
        for key in metric_names:
            if key == "mAP50-95":
                point_delta = point[left][key] - point[right][key]
                samples = deltas.mean(axis=1)
            else:
                idx = metric_indices[key]
                point_delta = point[left][key] - point[right][key]
                samples = deltas[:, idx]
            lo, hi = np.percentile(100 * samples, [2.5, 97.5])
            row[key] = {"delta_pp": 100 * float(point_delta), "ci95_pp": [float(lo), float(hi)]}
        pair_results[f"{left.split('/')[0]}-{right.split('/')[0]}/nms70"] = row

    out = {"schema": "mmd-query-ir-train1400-scene-score-v1", "arm": a.arm, "smoke": bool(a.smoke),
           "scope": "Train1400 fold 0 validation only; labels sourced from the frozen Train1400 plan; no image/H600/Test1000 data",
           "fold": 0, "images": len(stems), "validation_scenes": len(scenes),
           "truth_boxes": sum(map(len, truth.values())), "plan_sha256": plan_sha,
           "bootstrap": {"unit": "reviewed scene", "scenes": len(scenes), "draws": 600, "seed": 20261207},
           "candidate_sha256": hashes, "export_receipts": reports,
           "metrics": point, "pairs": pair_results, "seconds": time.monotonic() - t0,
           "smoke_warning": "chain-only; never use this four-image result for a branch decision" if a.smoke else None}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(a.out.suffix + ".tmp")
    tmp.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, a.out)
    print(json.dumps({"out": str(a.out), "images": len(stems), "scenes": len(scenes),
                      "smoke": a.smoke, "seconds": out["seconds"]}, separators=(",", ":")), flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--exports", type=Path, required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--ref", action="append", default=[], help="name=path/to/candidates.json.gz (repeatable)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args())
