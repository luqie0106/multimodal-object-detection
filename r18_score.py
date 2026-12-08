"""CPU-only Cascade export scoring under the frozen Train1400/H600 V09 protocol.

Input: report.json plus native-final.json.gz, candidates.json.gz, and
fusion-candidates.json.gz. Rows are [class, original normalized cx, cy, w, h,
confidence]. Preview (24 images) and small CPU probes are health-only.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from struct import pack, unpack

import r15_score as r15

if __name__ == "__main__":
    r15.configure_cpu_environment()

from e05_competition_eval import CLASSES, iou


PROTOCOL = "mmd-r18-cascade-score-v1"
THRESHOLDS = (.75, .90, .95)
EXPORTS = {
    "raw": {"file": "candidates.json.gz", "hash": "candidate_sha256", "max_rows": 12000,
            "score_threshold": .001, "nms_iou": None, "max_proposals": 1000,
            "scores": "all 12 foreground classes above threshold, before final RCNN NMS"},
    "native": {"file": "native-final.json.gz", "hash": "native_sha256", "max_rows": 100,
               "score_threshold": .05, "nms_iou": .5},
    "fusion": {"file": "fusion-candidates.json.gz", "hash": "fusion_sha256", "max_rows": 1000,
               "score_threshold": .001, "nms_iou": .5},
}


def score_cutoff(kind):
    """MMDetection compares float32 scores to the threshold in tensor dtype."""
    return unpack("f", pack("f", EXPORTS[kind]["score_threshold"]))[0]


def eligibility(report, preview=False, cpu_probe=False):
    if type(report.get("training_images")) is not int or report["training_images"] != 1400:
        raise ValueError("Cascade scoring requires training_images = 1400")
    if preview and cpu_probe:
        raise ValueError("--preview and --cpu-probe are mutually exclusive")
    for key in ("preview", "cpu_probe", "h600_training_overlap", "health_only"):
        if key in report and type(report[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    reasons = []
    if preview or report.get("preview", False):
        reasons.append("24-image preview")
    if cpu_probe or report.get("cpu_probe", False):
        reasons.append("small CPU probe")
    if report.get("h600_training_overlap", False):
        reasons.append("declared H600 training overlap")
    if report.get("health_only", False):
        reasons.append("export declared health-only")
    return {"health_only": bool(reasons), "fusion_eligible": not reasons,
            "rank_eligible": not reasons, "health_reasons": reasons}


def read_candidate_rows(path, stems, kind="raw"):
    """Validate before score filtering or top100; raw permits 1000 rows/class."""
    if kind not in EXPORTS:
        raise ValueError(f"Unknown Cascade artifact kind: {kind}")
    contract = EXPORTS[kind]
    bank = r15.read_candidate_rows(path, stems, max_rows=contract["max_rows"])
    for stem, rows in bank.items():
        if any(b.confidence <= score_cutoff(kind) for b in rows):
            raise ValueError(f"{kind} confidence must be > {contract['score_threshold']}: {stem}")
        if kind == "raw" and max(Counter(b.category for b in rows).values(), default=0) > 1000:
            raise ValueError(f"Raw per-class cap 1000 exceeded: {stem}")
    return bank


def validate_postprocess(raw, kept, kind, stem):
    """Check native .50 NMS and cap completeness, including accidental cap100.

    Validate suppression rather than replay backend tie sorting. Float32 NMS
    implementations can differ at the .50 boundary after normalization.
    """
    contract = EXPORTS[kind]
    by_class = defaultdict(list)
    for box in kept:
        coords = box.xyxy
        if any(iou(coords, previous) > .5 + 1e-6 for previous, _ in by_class[box.category]):
            raise ValueError(f"{kind} violates class-aware NMS .5: {stem}")
        by_class[box.category].append((coords, box.confidence))
    selected = Counter(kept)
    lowest = min((b.confidence for b in kept), default=1.)
    capped = len(kept) == contract["max_rows"]
    for box in raw:
        if box.confidence <= score_cutoff(kind):
            continue
        if selected[box]:
            selected[box] -= 1
            continue
        # At the declared global cap, lower scores and tied scores may have
        # been dropped. Below the cap every other eligible row needs an NMS
        # explanation, so default max_per_img=100 cannot silently pass.
        if capped and box.confidence <= lowest:
            continue
        coords = box.xyxy
        if not any(score >= box.confidence and iou(coords, previous) >= .5 - 1e-6
                   for previous, score in by_class[box.category]):
            raise ValueError(f"{kind} is incomplete for score/NMS/cap {contract['max_rows']}: {stem}")


def validate_candidate_dir(candidate_dir, manifest_stems, preview=False, cpu_probe=False):
    """Return (export report, raw/native/fusion banks, verification and eligibility)."""
    folder = Path(candidate_dir)
    report = r15.read(folder / "report.json")
    required = ("training_images", "candidate_family", "image_stems", "images", "checkpoint_sha256",
                "checkpoint_selection_bias", "scope", "classes", "candidate_sha256", "native_sha256", "fusion_sha256")
    if not isinstance(report, dict) or any(key not in report for key in required):
        raise ValueError("Candidate report is missing required R18 identity fields")
    gate = eligibility(report, preview, cpu_probe)
    if report["candidate_family"] != "cascade":
        raise ValueError("candidate_family must be cascade")
    if report["scope"] != "holdout":
        raise ValueError("Only H600 holdout exports can be scored; never Test")
    if report["classes"] != list(CLASSES):
        raise ValueError("Candidate class order differs")
    bias = report["checkpoint_selection_bias"]
    if not (type(bias) is bool or isinstance(bias, str) and bias.strip()):
        raise ValueError("checkpoint_selection_bias must be an explicit boolean or description")
    for key in ("checkpoint_sha256", "candidate_sha256", "native_sha256", "fusion_sha256"):
        if not isinstance(report[key], str) or not re.fullmatch(r"[0-9a-f]{64}", report[key]):
            raise ValueError(f"Invalid {key}")
    if report.get("cpu_probe", False) and not cpu_probe:
        raise ValueError("CPU probe exports require --cpu-probe")
    if report.get("preview", False) and not (preview or cpu_probe):
        raise ValueError("Preview exports require --preview or --cpu-probe")
    declared = report["image_stems"]
    if (not isinstance(declared, list) or not all(isinstance(s, str) and s for s in declared)
            or len({s.casefold() for s in declared}) != len(declared)
            or type(report["images"]) is not int or report["images"] != len(declared)):
        raise ValueError("Invalid images/image_stems coverage declaration")
    if len(manifest_stems) != 600 or len(set(manifest_stems)) != 600:
        raise ValueError("Expected a complete 600-image H600 manifest")
    declared_set = set(declared)
    if not declared_set <= set(manifest_stems):
        raise ValueError("Candidate coverage contains images outside H600")
    if cpu_probe:
        if not 1 <= len(declared) <= 24:
            raise ValueError("CPU probe coverage must contain 1 to 24 H600 images")
    elif len(declared) != (24 if preview else 600):
        raise ValueError(f"Expected exact H600 coverage ({24 if preview else 600} images)")
    stems = [s for s in manifest_stems if s in declared_set]
    # Check every file before deserializing the potentially large raw bank.
    for kind, contract in EXPORTS.items():
        if r15.sha(folder / contract["file"]) != report[contract["hash"]]:
            raise ValueError(f"{kind} SHA-256 differs from report.json")
    checkpoint = report.get("checkpoint_path", report.get("checkpoint"))
    checkpoint_verified = False
    if checkpoint is not None:
        if not isinstance(checkpoint, str) or not checkpoint:
            raise ValueError("Declared checkpoint path must be a nonempty string")
        path = r15._artifact_path(folder, checkpoint)
        if not path.is_file() or r15.sha(path) != report["checkpoint_sha256"]:
            raise ValueError("Checkpoint is missing or its SHA-256 differs from report.json")
        checkpoint_verified = True
    banks = {kind: read_candidate_rows(folder / contract["file"], stems, kind)
             for kind, contract in EXPORTS.items()}
    # Native/fusion rows must retain the same class, geometry and confidence as
    # their pre-NMS export. Multiplicity is checked without assuming tie order.
    for stem in stems:
        raw_counts = Counter(banks["raw"][stem])
        for kind in ("native", "fusion"):
            if Counter(banks[kind][stem]) - raw_counts:
                raise ValueError(f"{kind} contains rows absent from the raw export: {stem}")
            validate_postprocess(banks["raw"][stem], banks[kind][stem], kind, stem)
    return report, banks, {**gate, "artifact_hashes_verified": True, "candidate_coverage_verified": True,
                           "native_fusion_raw_membership_verified": True,
                           "native_fusion_nms_cap_verified": True, "nms_boundary_tolerance": 1e-6,
                           "checkpoint_hash_verified": checkpoint_verified,
                           "checkpoint_hash_source": "checkpoint file" if checkpoint_verified else "export report",
                           "row_caps": {k: v["max_rows"] for k, v in EXPORTS.items()}}


def frozen_controls(d, candidate, report, preview=False, cpu_probe=False, replace_f=False):
    """Fixed add-w2 / replace-D-w2; optional pre-frozen replace-F-w4.

    candidate is the exporter's .50-NMS fusion bank, never the raw bank.
    Replacing F is deliberately not routed through research.fused(), whose
    F-name cleanup would incorrectly apply an additional .70 NMS to Cascade.
    """
    if not eligibility(report, preview, cpu_probe)["fusion_eligible"]:
        raise ValueError("Health-only candidates cannot enter fusion or ranking")
    if set(candidate) != set(d["stems"]) or len(candidate) != 600:
        raise ValueError("Candidate coverage differs from full H600 frozen member coverage")
    research = r15.runtime()
    names, weights = research.components(d, r15.V09_CONFIG)
    if "D" not in names or "F" not in names:
        raise ValueError("Frozen V09 must contain D and F")
    old = {n: {s: research.nms(d["banks"][n][s], .7) for s in d["stems"]}
           if n == "F" else d["banks"][n] for n in names}
    cases = [("V09_add_Cascade_w2", None, 2), ("V09_replace_D_Cascade_w2", "D", 2)]
    if replace_f:
        cases.append(("V09_replace_F_Cascade_w4", "F", 4))
    for name, replaced, weight in cases:
        rows = {}
        for stem in d["stems"]:
            per = [candidate[stem] if n == replaced else old[n][stem] for n in names]
            ws = list(weights)
            if replaced is None:
                per.append(candidate[stem])
                ws.append(weight)
            elif ws[names.index(replaced)] != weight:
                raise ValueError("Frozen replacement slot weight differs")
            rows[stem] = r15.submit(r15.fuse(per, .75, ws), 0)
        config = {"base": dict(r15.V09_CONFIG), "operation": "add" if replaced is None else "replace",
                  "replaced_slot": replaced, "candidate_weight": weight, "total_weight": sum(ws),
                  "candidate_source": EXPORTS["fusion"]["file"], "candidate_native_nms_iou": .5,
                  "candidate_additional_nms_iou": None, "candidate_cap_before_wbf": 1000,
                  "wbf_iou": .75, "submit": "postproc_eval.submit(rows, 0)"}
        yield name, config, rows


def old_raw_union(d):
    """Union only V09 members, before the extra R14 D/R/F .70 cleanup.

    These are stored native exports, not network logits: native source caps and
    NMS remain as exported. R14.load has already cleaned D/R, so reload those
    two hash-pinned artifacts rather than calling the cleaned banks 'raw'.
    """
    research = r15.runtime()
    names, _ = research.components(d, r15.V09_CONFIG)
    banks = {n: d["banks"][n] for n in names}
    for name in ("D", "R"):
        source = d["sources"][name]
        r15.verify(source["candidate"])
        data = r15.read(source["candidate"]["path"])
        for key in (source.get("json_selector") or "").split("."):
            if key:
                data = data[key]
        bank = research.unpack(data)
        if set(bank) != set(d["stems"]):
            raise ValueError(f"Old raw {name} coverage differs from H600")
        banks[name] = bank
    return {s: [b for n in names for b in banks[n][s]] for s in d["stems"]}, {
        "members": names, "sources": {n: d["sources"][n] for n in names},
        "semantics": "stored native candidates before extra R14 .70 NMS; source-native caps/NMS retained; no top100 or WBF",
    }


def coverage_report(truth, banks):
    """GT-access diagnostic: strict same-class maximum IoU, not ranked AP."""
    if any(set(bank) != set(truth) for bank in banks.values()):
        raise ValueError("Coverage bank image set differs from original truth")
    per_gt = [{"image_stem": stem, "gt_index": i, "class_id": b.category, "class": CLASSES[b.category],
               "xywh": list(b.xywh), "max_same_class_iou": {}}
              for stem, rows in truth.items() for i, b in enumerate(rows)]
    class_indices = {i: [j for j, g in enumerate(per_gt) if g["class_id"] == i] for i in range(len(CLASSES))}
    hits, counts = {}, {}

    def summarize(mask):
        total = len(per_gt)
        covered = sum(mask)
        return {"GT": total, "covered": covered, "fraction": covered / total if total else None,
                "per_class": {c: {"GT": len(class_indices[i]),
                                  "covered": sum(mask[j] for j in class_indices[i]),
                                  "fraction": (sum(mask[j] for j in class_indices[i]) / len(class_indices[i])
                                               if class_indices[i] else None)}
                              for i, c in enumerate(CLASSES)}}

    for name, bank in banks.items():
        best = []
        for stem, gt in truth.items():
            by_class = defaultdict(list)
            for box in bank[stem]:
                by_class[box.category].append(box.xyxy)
            for target in gt:
                coords = target.xyxy
                best.append(max((iou(coords, xy) for xy in by_class[target.category]), default=0.))
        for row, maximum in zip(per_gt, best):
            row["max_same_class_iou"][name] = maximum
        hits[name] = {f"{t:.2f}": [maximum > t for maximum in best] for t in THRESHOLDS}
        class_counts = Counter(b.category for rows in bank.values() for b in rows)
        counts[name] = {"candidate_rows": sum(map(len, bank.values())),
                        "max_rows_per_image": max(map(len, bank.values()), default=0),
                        "candidate_rows_per_class": {c: class_counts[i] for i, c in enumerate(CLASSES)},
                        "by_iou": {t: summarize(mask) for t, mask in hits[name].items()}}
    unique = {}
    for name in ("Cascade_raw", "Cascade_fusion_candidates"):
        if name not in hits:
            continue
        references = {n: hits[n] for n in ("V09", "old_raw_union") if n in hits}
        if len(references) == 2:
            references["V09_or_old_raw_union"] = {
                t: [a or b for a, b in zip(hits["V09"][t], hits["old_raw_union"][t])] for t in hits[name]}
        unique[name] = {reference: {t: summarize([a and not b for a, b in zip(mask, ref[t])])
                                  for t, mask in hits[name].items()}
                        for reference, ref in references.items()}
    return {"thresholds": list(THRESHOLDS), "comparison": "strict same-class IoU > threshold",
            "GT": len(per_gt), "banks": counts, "uniquely_added": unique, "per_gt": per_gt,
            "candidate_count_caveat": "Candidate pools have unequal sizes and source-native caps/NMS. Raw Cascade may have 12000 rows/image (1000 proposals x 12 foreground scores), versus 1000 fusion rows and 100 V09 rows. More candidates can increase coverage without improving AP.",
            "interpretation": "Each GT is covered independently by any same-class candidate; no one-to-one matching, score ranking, FP penalty, or diagnostic top100. Uniquely added counts are GT covered by Cascade and missed by the named reference, not counts of new detections or deployable AP."}


def evaluate(candidate_dir, output, preview=False, cpu_probe=False, replace_f=False):
    """Score native/raw/fusion candidates and the predeclared fixed controls."""
    r15.configure_cpu_environment()
    candidate_dir, output = Path(candidate_dir), Path(output)
    if output.exists():
        raise FileExistsError(output)
    index, all_stems = r15.manifest_context()
    report, banks, validation = validate_candidate_dir(candidate_dir, all_stems, preview, cpu_probe)
    research = r15.runtime()
    stems = list(banks["raw"])
    reference = baseline = baseline_score = old_source = None
    diagnostic_banks = {}
    if validation["fusion_eligible"]:
        d = research.load(members=True)
        if d["stems"] != all_stems:
            raise ValueError("R14 member manifest order differs")
        truth = d["truth"]
        truth_source = {"kind": "R14_original_truth", **index["h600"]["truth"]}
        saved, reference = r15.frozen_reference(stems)
        baseline = research.fused(d, dict(r15.V09_CONFIG))
        baseline_score = r15.score_metrics(research, truth, baseline)
        r15.check_reproduction(baseline, saved, baseline_score)
        reference.update({"passed": True, "prediction_box_parity": True, "metrics": baseline_score})
        old, old_source = old_raw_union(d)
        diagnostic_banks.update({"V09": baseline, "old_raw_union": old})
    else:
        truth, truth_source = r15.health_truth(index, stems)
    diagnostic_banks.update({"Cascade_raw": banks["raw"], "Cascade_fusion_candidates": banks["fusion"]})
    coverage = coverage_report(truth, diagnostic_banks)
    output.mkdir(parents=True)
    (output / "predictions").mkdir()
    results = {}

    def record_case(name, config, rows, score=None):
        if list(rows) != stems:
            raise ValueError(f"Scored prediction order differs from R14 manifest: {name}")
        score = r15.score_metrics(research, truth, rows) if score is None else score
        path = output / "predictions" / f"{name}.json.gz"
        r15.save_candidates(path, rows)
        results[name] = {"config": config, "metrics": score, "prediction_path": str(path),
                         "prediction_sha256": r15.sha(path), "images": len(rows),
                         "rows": sum(map(len, rows.values())), "health_only": validation["health_only"],
                         "rank_eligible": validation["rank_eligible"]}
        if baseline is not None:
            results[name]["delta_v09_pp"] = {k: 100 * (score[k] - baseline_score[k]) for k in r15.KEYS}
            results[name]["per_class_delta_v09_pp"] = {
                c: {k: 100 * (score["per_class"][c][k] - baseline_score["per_class"][c][k]) for k in r15.KEYS}
                for c in CLASSES}

    if baseline is not None:
        record_case("V09", dict(r15.V09_CONFIG), baseline, baseline_score)
    for kind, name in (("native", "Cascade_native"), ("raw", "Cascade_raw_top100"),
                       ("fusion", "Cascade_fusion_top100")):
        record_case(name, {**EXPORTS[kind], "additional_nms_iou": None,
                           "submit": "postproc_eval.submit(rows, 0)"},
                    {s: r15.submit(banks[kind][s], 0) for s in stems})
    if baseline is not None:
        for name, config, rows in frozen_controls(d, banks["fusion"], report, replace_f=replace_f):
            record_case(name, config, rows)
    result = {"protocol": PROTOCOL, "candidate_family": "cascade", "training_images": report["training_images"],
              "scope": "health-only" if validation["health_only"] else "Train1400/H600",
              "preview": preview, "cpu_probe": cpu_probe, "replace_f_requested": replace_f,
              "images": len(stems), "image_stems": stems, "classes": list(CLASSES), **validation,
              "image_order": "R14 H600 manifest order", "export_contract": EXPORTS,
              **{k: report[k] for k in ("candidate_sha256", "native_sha256", "fusion_sha256", "checkpoint_sha256",
                                       "checkpoint_selection_bias")},
              "candidate_report": {"path": str(candidate_dir / "report.json"),
                                   "sha256": r15.sha(candidate_dir / "report.json")},
              "candidate_provenance": report, "source_index": {"path": str(r15.INDEX), "sha256": r15.sha(r15.INDEX)},
              "manifest": index["h600"]["manifest"], "truth": truth_source, "v09_reproduction": reference,
              "results": results, "coverage": coverage, "old_raw_union_source": old_source,
              "score_protocol": "competition AP101, strict recall > point; 12 classes; original GT; confidence > float32(.001); top100; AP IoU >= threshold",
              "historical_selection_bias": "H600 reused for historical model, checkpoint and fusion selection",
              "execution": {"device": "cpu", "numerical_threads": 1}, "exit_code": 0}
    if baseline is not None:
        result["baseline_sources"] = d["sources"]
    r15.write(output / "report.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preview", action="store_true", help="Exactly 24 H600 images, health-only")
    mode.add_argument("--cpu-probe", action="store_true", help="1-24 H600 images, health-only; no fusion or ranking")
    parser.add_argument("--replace-f", action="store_true", help="Also run the pre-frozen optional F -> Cascade weight4 control")
    args = parser.parse_args(argv)
    result = evaluate(args.candidate_dir, args.output, args.preview, args.cpu_probe, args.replace_f)
    print(json.dumps({"report": str(args.output / "report.json"), "health_only": result["health_only"],
                      "cases": list(result["results"]), "exit_code": 0}), flush=True)


if __name__ == "__main__":
    main()
