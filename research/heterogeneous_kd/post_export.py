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

    if report.get("split") != "H600" or report.get("images") != 600 or report.get("h600_training_overlap") is not False:
        raise ValueError("Complete formal export must cover the fixed 600-image H600")
    from e05_competition_eval import score_competition, validation_images
    import r38_r39_evaluate as E
    import r15_score as P
    spec = P.read(root / "mmd_r38_r39_v16.json")
    stems = [p.stem for p in validation_images(E.checked(root, spec["manifest"]), root)]
    if report.get("image_stems") != stems or len(set(stems)) != 600:
        raise ValueError("Exported H600 stem order differs from the frozen validation manifest")
    truth, _dims = E.truth_inputs(root, spec, stems)
    with gzip.open(candidates_path, "rt", encoding="utf-8") as stream:
        raw = json.load(stream)
    if set(raw) != set(stems):
        raise ValueError("Candidate export image coverage differs from H600")
    predictions = adapt_candidates_for_competition(raw, stems)
    controls = score_adapter_controls()
    score = score_competition(truth, predictions)
    result = {"schema": "mmd-kd-export-v1", "status": "scored", "split": "H600", "images": len(stems),
              "ground_truth": sum(map(len, truth.values())), "scorer": "e05_competition_eval.score_competition",
              "postprocess": {"class_aware_nms_iou": .70, "confidence_threshold": .001, "final_top100": True},
              "metrics": score, "adapter_controls": controls,
              "candidate_sha256": sha(candidates_path), "export_report_sha256": sha(report_path),
              "checkpoint_sha256": sha(checkpoint), "source_sha256": sha(Path(__file__))}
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
    p.add_argument("--gpu-lock", type=Path, default=Path("/home/luqie/projects/mmd/runs/ops/mmd-next-stage-20261209.gpu.lock"))
    a = p.parse_args()
    from research.heterogeneous_kd.train import gpu_lease
    with gpu_lease(a.gpu_lock, a.device):
        result = export_and_score(a.root, a.run, a.out, device=a.device, limit=a.limit)
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
