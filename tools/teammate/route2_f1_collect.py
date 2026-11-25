"""Collect holdout candidates for one finished Route 2 run, for the controlled F1 replacement.

Same inference as the frozen F1 members (make_results_zip.collect: INFERENCE options, conf 0.001, max_det 1000, batch 1),
so nothing is cut to the final Top-100 before WBF. Refuses to overwrite and records hashes, timing and train/holdout proof.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path, PureWindowsPath
from subprocess import check_output
from time import perf_counter

from e05_competition_eval import write_json
from e06_inference_eval import INFERENCE
from make_results_zip import collect
from r4b_collect_candidates import HOLDOUT_HASH, VAL, digest, inputs, save_candidates


def stems(path):
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    return {PureWindowsPath(line.strip()).stem.casefold() for line in lines if line.strip()}


def disjoint_proof(run):
    """Training rows of this run must not contain any holdout image; return hashes as evidence."""
    train, holdout = stems(run / "data/train.txt"), stems(run / "data/val.txt")
    official = stems(VAL)
    overlap = sorted(train & official)
    if overlap or holdout != official:
        raise ValueError(f"Training rows overlap the 600 holdout or the run's val list differs: {overlap[:5]}")
    return {"train_unique_images": len(train), "holdout_images": len(official), "overlap": 0,
            "train_list_sha256": digest(run / "data/train.txt"), "run_val_list_sha256": digest(run / "data/val.txt"),
            "holdout_manifest_sha256": digest(VAL)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="runs/rgbdt/<name> with weights/best.pt")
    parser.add_argument("--output", type=Path, required=True, help="Candidate directory (new files only)")
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--dataset", type=Path, default=Path("datasets/Train2000"))
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    name = args.run.name
    candidate, sidecar = args.output / f"{name}.json.gz", args.output / f"{name}.json"
    if candidate.exists() or sidecar.exists():
        raise FileExistsError(candidate)
    if (args.run / "exit_code.txt").read_text().strip() != "0":
        raise ValueError(f"Training did not finish cleanly: {args.run}")
    checkpoint = (args.run / "weights/best.pt").resolve(strict=True)
    proof = disjoint_proof(args.run)
    images, image_hash = inputs("holdout", args.dataset.resolve(strict=True))
    import torch

    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(int(args.device))
    started = perf_counter()
    predictions = collect(checkpoint, images, args.imgsz, args.device)
    seconds = perf_counter() - started
    if predictions.keys() != {image.stem for image in images} or len(predictions) != 600:
        raise ValueError("Prediction IDs differ from the 600 holdout images")
    args.output.mkdir(parents=True, exist_ok=True)
    staged = candidate.with_suffix(".gz.tmp")
    save_candidates(staged, predictions)
    staged.replace(candidate)
    counts = [len(rows) for rows in predictions.values()]
    write_json(sidecar, {
        "status": "complete", "run": name, "checkpoint": checkpoint.as_posix(), "checkpoint_sha256": digest(checkpoint),
        "imgsz": args.imgsz, "inference_options": {**INFERENCE, "imgsz": args.imgsz}, "image_count": len(images),
        "image_list_sha256": image_hash, "holdout_sha256": HOLDOUT_HASH, "candidate_sha256": digest(candidate),
        "candidate_bytes": candidate.stat().st_size, "candidates_total": sum(counts),
        "candidates_mean_per_image": sum(counts) / len(counts), "candidates_max_per_image": max(counts),
        "inference_seconds": seconds, "peak_reserved_bytes": torch.cuda.max_memory_reserved(int(args.device)),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(int(args.device)),
        "git_commit": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "train_holdout_disjoint": proof,
    })
    print(f"{name}: {len(images)} images, {sum(counts)} candidates, max {max(counts)}/image, {seconds:.1f}s", flush=True)


if __name__ == "__main__":
    main()
