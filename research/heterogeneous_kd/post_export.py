"""Export Final EMA candidates and run the frozen unified H600 single-model score."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def score_adapter_controls() -> dict:
    """Known positive and coordinate/class negative controls for this scorer adapter."""
    from e05_competition_eval import Box, score_competition
    truth = {"positive": [Box(0, (.5, .5, .2, .2))]}
    good = {"positive": [Box(0, (.5, .5, .2, .2), .9)]}
    wrong_xy = {"positive": [Box(0, (.1, .1, .2, .2), .9)]}
    wrong_class = {"positive": [Box(1, (.5, .5, .2, .2), .9)]}
    p = score_competition(truth, good)["per_class"]["person"]["AP50"]
    x = score_competition(truth, wrong_xy)["per_class"]["person"]["AP50"]
    c = score_competition(truth, wrong_class)["per_class"]["person"]["AP50"]
    # The frozen unified scorer samples recall with strict `>` semantics, so
    # one perfect GT/prediction pair reaches 100 of its 101 points.
    expected_positive = 100 / 101
    if p != expected_positive or x != 0.0 or c != 0.0:
        raise RuntimeError(f"Scoring adapter positive/negative controls failed: {p}, {x}, {c}")
    return {"positive_control_person_AP50": p, "wrong_coordinate_person_AP50": x,
            "wrong_class_person_AP50": c, "passed": True}


def adapt_candidates_for_competition(raw: dict, stems: list[str]) -> dict:
    """Apply the frozen candidate-to-scorer conversion used by the export path."""
    import r38_r39_evaluate as E
    from postproc_eval import submit
    from r9_cpu.d2_rt_duplicates_lib import nms
    bank = E.unpack(raw)
    if set(bank) != set(stems):
        raise ValueError("Candidate image coverage differs from the frozen H600 manifest")
    return {stem: submit(nms([box for box in bank[stem] if box.confidence >= .001], .70), 0)
            for stem in stems}


def score_candidate_file(root: Path, candidates_path: Path) -> dict:
    """CPU-only frozen H600 score for an existing candidate export."""
    import gzip
    from e05_competition_eval import score_competition, validation_images
    import r38_r39_evaluate as E
    import r15_score as P
    root, candidates_path = root.resolve(strict=True), candidates_path.resolve(strict=True)
    spec = P.read(root / "mmd_r38_r39_v16.json")
    stems = [path.stem for path in validation_images(E.checked(root, spec["manifest"]), root)]
    if len(stems) != 600 or len(set(stems)) != 600:
        raise ValueError("Frozen H600 manifest must contain 600 unique images")
    truth, _dims = E.truth_inputs(root, spec, stems)
    with gzip.open(candidates_path, "rt", encoding="utf-8") as stream:
        raw = json.load(stream)
    predictions = adapt_candidates_for_competition(raw, stems)
    return {"status": "scored", "split": "H600", "images": len(stems),
            "ground_truth": sum(map(len, truth.values())), "candidate_sha256": sha(candidates_path),
            "metrics": score_competition(truth, predictions),
            "adapter_controls": score_adapter_controls()}


def export_and_score(root: Path, run: Path, out: Path, *, device: str = "cuda", limit: int = 0) -> dict:
    root, run, out = root.resolve(strict=True), run.resolve(strict=True), out.resolve()
    complete_path, checkpoint = run / "complete.json", run / "final-ema.pth"
    complete = json.loads(complete_path.read_text(encoding="utf-8"))
    if complete.get("exit_code") != 0 or complete.get("arm") != "rgb":
        raise ValueError("Final EMA run is not complete for the RGB-only student")
    if sha(checkpoint) != complete.get("final_ema_sha256"):
        raise ValueError("Final EMA SHA differs from the completed training receipt")
    bounded = complete.get("status") == "bounded_admission"
    if bounded and (limit < 1 or limit > 4):
        raise ValueError("Bounded admission export is limited to 1..4 H600 images")
    if not bounded and limit:
        raise ValueError("A formal complete run exports all 600 H600 images")
    if out.exists():
        raise FileExistsError(f"refusing existing export directory: {out}")

    from research.rpsb_post_export import main as native_export
    old_argv = sys.argv
    try:
        sys.argv = ["rpsb_post_export.py", "--root", str(root), "--arm", "rgb", "--run", str(run),
                    "--out", str(out), "--device", device, "--allow-short"]
        if limit:
            sys.argv += ["--limit", str(limit)]
        native_export()
    finally:
        sys.argv = old_argv

    report_path = out / "real" / "report.json"
    candidates_path = out / "real" / "candidates.json.gz"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("final_ema_sha256") != sha(checkpoint) or report.get("candidate_sha256") != sha(candidates_path):
        raise ValueError("Native exporter receipt does not bind the Final EMA and candidate bytes")
    if bounded:
        if report.get("images") != limit or report.get("h600_training_overlap") is not False:
            raise ValueError("Bounded export does not match its H600 subset request")
        result = {"schema": "mmd-kd-export-v1", "status": "bounded_export_only",
                  "images": report["images"], "candidate_sha256": sha(candidates_path),
                  "checkpoint_sha256": sha(checkpoint), "score": "NOT RUN: bounded diagnostic"}
        (out / "score.json").write_text(json.dumps(result, indent=2) + "\n")
        return result

    return score_completed_export(root, run, out)


def validate_completed_export(root: Path, run: Path, out: Path):
    """Verify keyed H600 identity; native COCO iteration need not match manifest order."""
    from e05_competition_eval import validation_images
    import r38_r39_evaluate as E
    import r15_score as P
    from research.rpsb_detect_admission import CONFIG_REL, project_path
    complete_path, checkpoint = run / "complete.json", run / "final-ema.pth"
    report_path, candidates_path = out / "real/report.json", out / "real/candidates.json.gz"
    complete = json.loads(complete_path.read_text())
    report = json.loads(report_path.read_text())
    if complete.get("exit_code") != 0 or complete.get("arm") != "rgb":
        raise ValueError("Completed RGB Final EMA required")
    if (sha(checkpoint) != complete.get("final_ema_sha256") or
            report.get("final_ema_sha256") != sha(checkpoint) or
            report.get("candidate_sha256") != sha(candidates_path) or
            report.get("train_identity") != complete.get("identity") or
            report.get("ema_updates") != complete.get("ema_updates")):
        raise ValueError("Export/checkpoint/candidate identity mismatch")
    if report.get("split") != "H600" or report.get("images") != 600 or report.get("h600_training_overlap") is not False:
        raise ValueError("Complete formal export must cover the fixed 600-image H600")
    spec = P.read(root / "mmd_r38_r39_v16.json")
    stems = [p.stem for p in validation_images(E.checked(root, spec["manifest"]), root)]
    exported = report.get("image_stems", [])
    if len(stems) != 600 or len(exported) != 600 or len(set(exported)) != 600 or set(exported) != set(stems):
        raise ValueError("Exported H600 identities differ from the frozen validation manifest")
    def unique_keys(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate image key in candidate JSON")
        return result
    with gzip.open(candidates_path, "rt", encoding="utf-8") as stream:
        raw = json.load(stream, object_pairs_hook=unique_keys)
    if list(raw) != exported:
        raise ValueError("Candidate image keys differ from the native export report")
    truth, dims = E.truth_inputs(root, spec, stems)
    config = P.read(root / CONFIG_REL)
    coco = P.read(project_path(config["val_dataloader"]["dataset"]["ann_file"], root))
    images = coco["images"]
    native = {Path(im["file_name"]).stem: [im["width"], im["height"]] for im in images}
    if len(images) != 600 or len(native) != 600 or set(native) != set(stems):
        raise ValueError("Native validation annotation image identities differ from H600")
    if any(report.get("dimensions", {}).get(stem) != dims[stem] or native[stem] != dims[stem] for stem in stems):
        raise ValueError("Exported per-image dimensions differ from frozen H600 identities")
    identity = {"images": 600, "unique_images": len(raw), "missing": [], "extra": [],
                "report_candidate_key_order_equal": True, "manifest_order_equal": exported == stems,
                "dimensions_match_frozen_and_native": True,
                "candidate_sha256": sha(candidates_path), "checkpoint_sha256": sha(checkpoint),
                "export_report_sha256": sha(report_path), "manifest_sha256": sha(E.checked(root, spec["manifest"])),
                "native_annotation_sha256": sha(project_path(config["val_dataloader"]["dataset"]["ann_file"], root)),
                "prediction_binding": "Native exporter keys each prediction by ds.coco.loadImgs(ds.ids[i]).file_name; report and candidate key order agree; scoring selects by key in frozen manifest order."}
    return raw, stems, truth, identity


def score_completed_export(root: Path, run: Path, out: Path) -> dict:
    """CPU-only score of existing complete candidates; never calls inference."""
    from e05_competition_eval import score_competition
    root, run, out = root.resolve(strict=True), run.resolve(strict=True), out.resolve(strict=True)
    complete_path, checkpoint = run / "complete.json", run / "final-ema.pth"
    report_path, candidates_path = out / "real/report.json", out / "real/candidates.json.gz"
    complete = json.loads(complete_path.read_text())
    if (out / "score.json").exists():
        raise FileExistsError("Refusing to overwrite a score receipt")
    raw, stems, truth, identity = validate_completed_export(root, run, out)
    predictions = adapt_candidates_for_competition(raw, stems)
    controls = score_adapter_controls()
    score = score_competition(truth, predictions)
    result = {"schema": "mmd-kd-export-v1", "status": "scored", "split": "H600", "images": len(stems),
              "ground_truth": sum(map(len, truth.values())), "scorer": "e05_competition_eval.score_competition",
              "postprocess": {"class_aware_nms_iou": .70, "confidence_threshold": .001, "final_top100": True},
              "metrics": score, "adapter_controls": controls,
              "candidate_sha256": sha(candidates_path), "export_report_sha256": sha(report_path),
              "checkpoint_sha256": sha(checkpoint), "source_sha256": sha(Path(__file__)),
              "image_identity": identity, "scoring_order": "frozen H600 manifest; candidates looked up by stem"}
    score_path = out / "score.json"
    score_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    result["score_sha256"] = sha(score_path)
    complete["full_h600_export_and_score"] = True
    complete["h600_score_sha256"] = sha(score_path)
    tmp = complete_path.with_name(complete_path.name + ".tmp")
    tmp.write_text(json.dumps(complete, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, complete_path)
    return result


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--score-only", action="store_true", help="CPU score existing complete export; no inference")
    p.add_argument("--gpu-lock", type=Path, default=Path("/home/luqie/projects/mmd/runs/ops/mmd-next-stage-20261209.gpu.lock"))
    a = p.parse_args()
    if a.score_only:
        result = score_completed_export(a.root, a.run, a.out)
    else:
        from research.heterogeneous_kd.train import gpu_lease
        with gpu_lease(a.gpu_lock, a.device):
            result = export_and_score(a.root, a.run, a.out, device=a.device, limit=a.limit)
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
