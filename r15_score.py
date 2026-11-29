"""CPU scoring of R15 exports against the frozen R14 H600/V09 protocol.

Run from the repository root on Windows. Candidate directories contain
report.json and candidates.json.gz (the save_candidates wire format).
"""

import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re


def configure_cpu_environment():
    """Call only on entry to a scoring process, before numerical helper imports."""
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


if __name__ == "__main__":
    configure_cpu_environment()

# This module is stdlib-only. Numerical/postprocessing helpers stay lazy so a
# GPU exporter can import validation helpers without changing its environment.
from e05_competition_eval import Box, CLASSES, read_labels, valid_box, validation_images


PROTOCOL = "mmd-r15-score-v1"
INDEX = Path("docs/MMD_R14_assets.json")
FROZEN = Path("mmd_r14_v09.json")
KEYS = ("mAP50-95", "AP50", "AP75", "AP90", "AP95")
V09_CONFIG = {"Y": 3.5, "R": 2, "D": 2, "F": 4, "rf_nms": .70, "iou": .75}
# Source B of the frozen R14 direct cross-review, in H600 manifest order.
V09_METRICS = {"mAP50-95": .5685991135610517, "AP50": .8239858891132201,
               "AP75": .6077446148364883, "AP90": .25553101866756056,
               "AP95": .07586016306948758}
V09_PREDICTION_SHA256 = "8d96c2cec0191bba04bd427d641344f9671dc13897634a6cc1ca2864468b9137"
V09_POLICY = {"f3_scale": 3.5 / 11, "yolo_budget": 3.5, "rt_weight": 2,
              "deim_weight": 2, "rf_weight": 4, "rt_nms_iou": .7,
              "deim_nms_iou": .7, "rf_nms_iou": .7, "wbf_iou": .75,
              "total_weight": 11.5, "conf_type": "avg", "allows_overflow": False,
              "top": 100, "confidence": .001}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as stream:
        return json.load(stream, object_pairs_hook=_unique_object)


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                          encoding="utf-8")


def verify(record):
    if sha(record["path"]) != record["sha256"]:
        raise ValueError(f"SHA-256 differs: {record['path']}")


def runtime():
    """Import CPU helpers only inside the scoring process, never an exporter import."""
    configure_cpu_environment()
    import r14_astra_research
    return r14_astra_research


def fuse(per_model, iou_thr, weights=None):
    from postproc_eval import fuse as implementation
    return implementation(per_model, iou_thr, weights)


def submit(boxes, k):
    from postproc_eval import submit as implementation
    return implementation(boxes, k)


def save_candidates(path, predictions):
    from r4b_collect_candidates import save_candidates as implementation
    return implementation(path, predictions)


def read_candidate_rows(path, stems, max_rows=300):
    """Validate raw rows before any integer conversion, filtering or top100."""
    raw = read(path)
    if not isinstance(raw, dict) or set(raw) != set(stems):
        raise ValueError("Candidate coverage differs from the declared H600 image set")
    bank = {}
    for stem in stems:
        rows = raw[stem]
        if not isinstance(rows, list) or len(rows) > max_rows:
            raise ValueError(f"Candidate raw row cap {max_rows} exceeded or invalid rows: {stem}")
        bank[stem] = []
        for row in rows:
            if not isinstance(row, list) or len(row) != 6:
                raise ValueError(f"Expected class, normalized xywh, confidence: {stem}")
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in row):
                raise ValueError(f"Candidate class/xywh/confidence must be finite numbers: {stem}")
            if row[0] != int(row[0]) or not 0 <= row[0] < len(CLASSES):
                raise ValueError(f"Invalid raw class ID: {stem}")
            box = Box(int(row[0]), tuple(map(float, row[1:5])), float(row[5]))
            # Exporters must clip xyxy before writing normalized xywh. Allow only
            # roundoff at the boundary; retain the exact serialized coordinates.
            if not valid_box(box) or any(v < -1e-7 or v > 1 + 1e-7 for v in box.xyxy):
                raise ValueError(f"Candidate must have normalized positive clipped geometry/confidence: {stem}")
            bank[stem].append(box)
    return bank


def eligibility(report, preview=False):
    """The same gate protects both CLI scoring and direct fusion helper calls."""
    training = report.get("training_images")
    if type(training) is not int or training not in (1400, 2000):
        raise ValueError("training_images must explicitly be 1400 or 2000")
    for key in ("preview", "h600_training_overlap"):
        if key in report and type(report[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    reasons = []
    if preview or report.get("preview", False):
        reasons.append("preview")
    if training == 2000:
        reasons.append("Train2000 contains H600 training overlap")
    elif report.get("h600_training_overlap", False):
        reasons.append("declared H600 training overlap")
    return {"health_only": bool(reasons), "fusion_eligible": not reasons,
            "rank_eligible": not reasons, "health_reasons": reasons}


def validate_candidate_dir(candidate_dir, manifest_stems, slot, preview=False):
    candidate_dir = Path(candidate_dir)
    if slot not in ("rf", "deim"):
        raise ValueError("slot must be rf or deim")
    report = read(candidate_dir / "report.json")
    required = ("training_images", "candidate_sha256", "checkpoint_sha256",
                "checkpoint_selection_bias", "images", "image_stems")
    if not isinstance(report, dict) or any(key not in report for key in required):
        raise ValueError("Candidate report is missing required R15 identity fields")
    gate = eligibility(report, preview)
    bias = report["checkpoint_selection_bias"]
    if not (type(bias) is bool or isinstance(bias, str) and bias.strip()):
        raise ValueError("checkpoint_selection_bias must be an explicit boolean or description")
    for key in ("candidate_sha256", "checkpoint_sha256"):
        if not isinstance(report[key], str) or not re.fullmatch(r"[0-9a-f]{64}", report[key]):
            raise ValueError(f"Invalid {key}")
    if report.get("scope", "holdout") != "holdout":
        raise ValueError("Only H600 holdout exports can be scored")
    if report.get("classes", list(CLASSES)) != list(CLASSES):
        raise ValueError("Candidate class order differs")
    if report.get("candidate_family", slot) != slot or report.get("slot", slot) != slot:
        raise ValueError("Candidate family differs from requested slot")
    if report.get("preview", False) and not preview:
        raise ValueError("Preview exports require --preview")
    declared = report["image_stems"]
    if (not isinstance(declared, list) or not all(isinstance(s, str) and s for s in declared)
            or len(set(s.casefold() for s in declared)) != len(declared)
            or type(report["images"]) is not int or report["images"] != len(declared)):
        raise ValueError("Invalid images/image_stems coverage declaration")
    expected_count = 24 if preview else 600
    declared_set = set(declared)
    if len(declared) != expected_count or not declared_set <= set(manifest_stems):
        raise ValueError(f"Expected exact H600 coverage ({expected_count} images)")
    if not preview and declared_set != set(manifest_stems):
        raise ValueError("Full candidate coverage differs from H600")
    # The export's ordering may differ; all scoring ties use the R14 manifest.
    stems = [s for s in manifest_stems if s in declared_set]
    cache = candidate_dir / "candidates.json.gz"
    if sha(cache) != report["candidate_sha256"]:
        raise ValueError("Candidate SHA-256 differs from report.json")
    checkpoint = report.get("checkpoint_path", report.get("checkpoint"))
    checkpoint_verified = False
    if isinstance(checkpoint, str):
        path = _artifact_path(candidate_dir, checkpoint)
        if not path.is_file():
            raise ValueError(f"Declared checkpoint is missing: {path}")
        if sha(path) != report["checkpoint_sha256"]:
            raise ValueError("Checkpoint SHA-256 differs from report.json")
        checkpoint_verified = True
    bank = read_candidate_rows(cache, stems)
    return report, bank, {**gate, "candidate_hash_verified": True,
                          "checkpoint_hash_verified": checkpoint_verified,
                          "checkpoint_hash_source": "checkpoint file" if checkpoint_verified else "export report",
                          "candidate_coverage_verified": True, "raw_max_rows": 300}


def _artifact_path(folder, name):
    path = Path(name)
    if path.is_absolute() or path.is_file():
        return path
    return Path(folder) / path


def manifest_context():
    index = read(INDEX)
    verify(index["h600"]["manifest"])
    stems = [p.stem for p in validation_images(Path(index["h600"]["manifest"]["path"]), Path("."))]
    return index, stems


def health_truth(index, stems):
    """Read original labels for the requested images, without full-H600 GT assertions."""
    h = index["h600"]
    label_dir = Path(h.get("windows_original_label_dir", "datasets/Train2000/labels"))
    if all((label_dir / f"{s}.txt").is_file() for s in stems):
        paths = {s: label_dir / f"{s}.txt" for s in stems}
        truth = {s: read_labels(path)[0] for s, path in paths.items()}
        return truth, {"kind": "original_labels", "directory": str(label_dir),
                       "sha256_by_stem": {s: sha(path) for s, path in paths.items()}}
    verify(h["truth"])
    raw = read(h["truth"]["path"])[h.get("truth_selector", "truth")]
    if not set(stems) <= set(raw):
        raise ValueError("Original R14 truth does not cover requested images")
    truth = {s: [Box(int(r[0]), tuple(r[1:5]), float(r[5])) for r in raw[s]] for s in stems}
    return truth, {"kind": "R14_original_truth", **h["truth"]}


def frozen_reference(stems):
    frozen = read(FROZEN)
    if (frozen.get("protocol") != "mmd-r14-v09-frozen-v1" or frozen.get("selected_candidate") != "B"
            or frozen.get("policy") != V09_POLICY or frozen.get("h600_map") != V09_METRICS["mAP50-95"]):
        raise ValueError("Frozen V09 recipe differs")
    review_path = Path(frozen["selection_evidence"])
    review = read(review_path)
    ref = review["sources"]["B"]
    expected_config = {"yolo": 3.5, "hetero": [["rt", None, 2], ["native", .7, 2], ["rf_final", .7, 4]]}
    if (ref["config"] != expected_config or ref["sha256"] != V09_PREDICTION_SHA256
            or any(ref["metrics"][k] != V09_METRICS[k] for k in KEYS)):
        raise ValueError("V09 cross-review identity or metrics differ")
    verify(ref)
    # This hash-pinned historical artifact predates the strict R15 export
    # contract. Preserve its original geometry for exact reconstruction parity.
    saved = runtime().unpack(read(ref["path"]))
    if set(saved) != set(stems):
        raise ValueError("Frozen V09 prediction coverage differs from H600")
    saved = {s: saved[s] for s in stems}
    return saved, {"recipe": {"path": str(FROZEN), "sha256": sha(FROZEN)},
                   "cross_review": {"path": str(review_path), "sha256": sha(review_path)},
                   "predictions": {"path": ref["path"], "sha256": ref["sha256"]},
                   "expected_metrics": V09_METRICS, "tolerance": 1e-12}


def score_metrics(research, truth, rows):
    score = research.metrics(truth, rows)
    # Retain the scorer's full IoU table and expose all five class metrics too.
    for values in score["per_class"].values():
        values.update({"mAP50-95": values["AP50-95"], "AP90": values["by_iou"]["0.90"],
                       "AP95": values["by_iou"]["0.95"]})
    return score


def check_reproduction(rows, saved, score):
    if rows != saved or any(abs(score[k] - V09_METRICS[k]) > 1e-12 for k in KEYS):
        raise ValueError("Reconstructed V09 failed exact prediction / five-metric reproduction")


def frozen_controls(d, candidate, slot, report, preview=False):
    """Yield exactly add-at-fixed-weight and replace-the-same-slot controls."""
    if not eligibility(report, preview)["fusion_eligible"]:
        raise ValueError("Health-only/overlapping candidates cannot enter fusion or ranking")
    if slot not in ("rf", "deim"):
        raise ValueError("slot must be rf or deim")
    if set(candidate) != set(d["stems"]):
        raise ValueError("Candidate coverage differs from frozen member coverage")
    research = runtime()
    new = {s: research.nms(candidate[s], .7) for s in d["stems"]}
    weight, key = (4, "F") if slot == "rf" else (2, "D")
    names, weights = research.components(d, V09_CONFIG)
    added = {}
    for s in d["stems"]:
        per = [research.nms(d["banks"][n][s], .7) if n == "F" else d["banks"][n][s] for n in names]
        added[s] = submit(fuse([*per, new[s]], .75, [*weights, weight]), 0)
    common = {"base": dict(V09_CONFIG), "slot": slot, "candidate_weight": weight,
              "candidate_nms_iou": .7, "wbf_iou": .75}
    yield "V09_add_candidate", {**common, "operation": "add", "total_weight": 11.5 + weight}, added
    # Keep the original component position and every other source/weight intact.
    replacement = {**d, "banks": {**d["banks"], key: new}}
    yield "V09_replace_slot", {**common, "operation": "replace", "replaced_slot": key,
                               "total_weight": 11.5}, research.fused(replacement, dict(V09_CONFIG))


def native_artifact(candidate_dir, report):
    """Reference the exporter's separate native result, if one was supplied."""
    value = report.get("native_score_artifact")
    if value is None:
        return None
    record = {"path": value} if isinstance(value, str) else dict(value)
    path = _artifact_path(candidate_dir, record["path"])
    actual = sha(path)
    if record.get("sha256", actual) != actual:
        raise ValueError("Native score artifact SHA-256 differs")
    return {**record, "path": str(path), "sha256": actual}


def evaluate(candidate_dir, output, slot, preview=False):
    """Write report.json plus one save_candidates-format gzip per scored case."""
    candidate_dir, output = Path(candidate_dir), Path(output)
    if output.exists():
        raise FileExistsError(output)
    index, all_stems = manifest_context()
    report, candidate, validation = validate_candidate_dir(candidate_dir, all_stems, slot, preview)
    native = native_artifact(candidate_dir, report)
    research = runtime()
    stems = list(candidate)
    reference = None
    baseline = None
    if validation["fusion_eligible"]:
        d = research.load(members=True)
        if d["stems"] != all_stems:
            raise ValueError("R14 member manifest order differs")
        truth = d["truth"]
        truth_source = {"kind": "R14_original_truth", **index["h600"]["truth"]}
        saved, reference = frozen_reference(stems)
        baseline = research.fused(d, dict(V09_CONFIG))
        baseline_score = score_metrics(research, truth, baseline)
        check_reproduction(baseline, saved, baseline_score)
        reference.update({"passed": True, "prediction_box_parity": True, "metrics": baseline_score})
    else:
        truth, truth_source = health_truth(index, stems)

    output.mkdir(parents=True)
    (output / "predictions").mkdir()
    results = {}

    def record_case(name, config, rows, score=None):
        if list(rows) != stems:
            raise ValueError(f"Scored prediction order differs from R14 manifest: {name}")
        score = score if score is not None else score_metrics(research, truth, rows)
        path = output / "predictions" / f"{name}.json.gz"
        save_candidates(path, rows)
        results[name] = {"config": config, "metrics": score, "prediction_path": str(path),
                         "prediction_sha256": sha(path), "images": len(rows),
                         "rows": sum(map(len, rows.values())), "health_only": validation["health_only"],
                         "rank_eligible": validation["rank_eligible"]}
        if baseline is not None:
            results[name]["delta_v09_pp"] = {k: 100 * (score[k] - baseline_score[k]) for k in KEYS}
            results[name]["per_class_delta_v09_pp"] = {
                c: {k: 100 * (score["per_class"][c][k] - baseline_score["per_class"][c][k]) for k in KEYS}
                for c in CLASSES}

    if baseline is not None:
        record_case("V09", dict(V09_CONFIG), baseline, baseline_score)
    record_case("candidate_raw", {"nms_iou": None, "submit": "postproc_eval.submit(rows, 0)"},
                {s: submit(candidate[s], 0) for s in stems})
    record_case("candidate_nms70", {"nms_iou": .7, "submit": "postproc_eval.submit(rows, 0)"},
                {s: submit(research.nms(candidate[s], .7), 0) for s in stems})
    if baseline is not None:
        for name, config, rows in frozen_controls(d, candidate, slot, report, preview):
            record_case(name, config, rows)
    result = {"protocol": PROTOCOL, "slot": slot, "scope": "health-only" if validation["health_only"] else "Train1400/H600",
              "preview": preview, "training_images": report["training_images"], "images": len(stems),
              "image_stems": stems, "classes": list(CLASSES), "image_order": "R14 H600 manifest order",
              "candidate_sha256": report["candidate_sha256"], "checkpoint_sha256": report["checkpoint_sha256"],
              "checkpoint_selection_bias": report["checkpoint_selection_bias"], **validation,
              "candidate_report": {"path": str(candidate_dir / "report.json"), "sha256": sha(candidate_dir / "report.json")},
              "candidate_provenance": report, "native_score_artifact": native,
              "source_index": {"path": str(INDEX), "sha256": sha(INDEX)},
              "manifest": index["h600"]["manifest"], "truth": truth_source,
              "v09_reproduction": reference, "results": results,
              "score_protocol": "competition AP101, strict recall > point; 12 classes; original GT; confidence > float32(.001); top100",
              "historical_selection_bias": "H600 reused for historical model, checkpoint and fusion selection",
              "execution": {"device": "cpu", "numerical_threads": 1}, "exit_code": 0}
    if baseline is not None:
        result["baseline_sources"] = d["sources"]
    write(output / "report.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--slot", choices=("rf", "deim"), required=True)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args(argv)
    result = evaluate(args.candidate_dir, args.output, args.slot, args.preview)
    print(json.dumps({"report": str(args.output / "report.json"), "health_only": result["health_only"],
                      "cases": list(result["results"]), "exit_code": 0}), flush=True)


if __name__ == "__main__":
    main()
